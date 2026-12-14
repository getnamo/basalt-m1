import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

struct ModelsComposeController: Sendable {
    static let bodyLimit = 256 * 1024

    let operations: ModelHubOperations

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/models/compose", use: composeAdapters)
    }

    @Sendable
    func composeAdapters(request: Request, context: BasicRequestContext) async throws -> Response {
        guard let composer = operations.composer else {
            return ProviderErrorResponse.response(
                status: .serviceUnavailable, message: "Adapter composition service is not configured.", shape: .openAI)
        }
        let buffer = try await request.body.collect(upTo: Self.bodyLimit)
        let data = Data(buffer.readableBytesView)
        let decoded: AdapterComposeRequest
        do {
            decoded = try JSONDecoder().decode(AdapterComposeRequest.self, from: data)
        } catch {
            return ProviderErrorResponse.response(
                status: .badRequest, message: "Invalid composition request JSON: \(error.localizedDescription)", shape: .openAI)
        }
        let normalized: AdapterComposeRequest
        switch Self.sanitizeRESTRequest(decoded) {
        case .success(let valid):
            normalized = valid
        case .failure(let message):
            return ProviderErrorResponse.response(status: .badRequest, message: message.text, shape: .openAI)
        }
        guard let jobId = await operations.conversionCoordinator.tryBegin() else {
            return ProviderErrorResponse.response(
                status: .conflict, message: "Another model conversion or composition job is currently running.", shape: .openAI)
        }
        return await runCompose(normalized, jobId: jobId, composer: composer)
    }

    private func runCompose(
        _ req: AdapterComposeRequest,
        jobId: UUID,
        composer: any AdapterCompositionService
    ) async -> Response {
        let coordinator = operations.conversionCoordinator
        let cacheRoot = operations.cacheRoot
        defer {
            await withTaskCancellationShield {
                await coordinator.finish(jobId)
            }
        }
        do {
            let result = try await composer.compose(req, cacheRoot: cacheRoot)
            let encoded = try JSONEncoder().encode(result)
            return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: ByteBuffer(bytes: encoded)))
        } catch let err as BasaltError {
            let status: HTTPResponse.Status = switch err {
            case .modelNotFound, .modelNotCached: .notFound
            case .invalidRequestStructure: .badRequest
            default: .unprocessableContent
            }
            return ProviderErrorResponse.response(status: status, message: ModelsController.publicMessage(for: err), shape: .openAI)
        } catch {
            return ProviderErrorResponse.response(status: .unprocessableContent, message: ModelsController.publicMessage(for: error), shape: .openAI)
        }
    }

    struct ValidationFailure: Error, Sendable {
        let text: String
    }

    static func sanitizeRESTRequest(_ req: AdapterComposeRequest) -> Result<AdapterComposeRequest, ValidationFailure> {
        guard let modelId = ModelsController.restModel(from: req.model).repoId else {
            return .failure(.init(text: ModelsController.repoIdRequired))
        }
        guard ModelsController.isRepoId(req.outputId) else {
            return .failure(.init(text: "output_id must be a valid repo id (org/name), e.g. local/composed-adapter."))
        }
        if let path = req.calibrationDatasetPath, !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return .failure(.init(text: "Local calibration_dataset_path is not permitted over REST; pass inline calibration_examples instead."))
        }
        var normalized = req
        normalized.model = modelId
        normalized.calibrationDatasetPath = nil
        var safeSources: [AdapterComposeSourceSpec] = []
        safeSources.reserveCapacity(req.sources.count)
        for source in req.sources {
            let trimmed = source.adapter.trimmingCharacters(in: .whitespacesAndNewlines)
            let stripped = trimmed.hasPrefix(ServedAdapterSource.repositoryPrefix)
                ? String(trimmed.dropFirst(ServedAdapterSource.repositoryPrefix.count))
                : trimmed
            guard let adapterId = ModelsController.restModel(from: stripped).repoId else {
                return .failure(.init(text: "Local adapter paths are not permitted over REST; pass cached repo ids (org/repo) for source '\(source.name)'."))
            }
            safeSources.append(AdapterComposeSourceSpec(
                name: source.name,
                adapter: ServedAdapterSource.repositoryPrefix + adapterId,
                weight: source.weight
            ))
        }
        normalized.sources = safeSources
        do {
            try normalized.validate(prefix: "compose")
        } catch {
            return .failure(.init(text: error.localizedDescription))
        }
        return .success(normalized)
    }
}
