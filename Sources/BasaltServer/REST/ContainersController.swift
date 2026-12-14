import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

package struct ContainerOperations: Sendable {
    package typealias ProgressCallback = @Sendable (ContainerTransferProgress) -> Void
    package typealias ListHubClosure = @Sendable (String?) async throws -> [HFContainerRepoInfo]
    package typealias InspectClosure = @Sendable (ContainerImageRef) async throws -> ContainerInspection
    package typealias PullClosure = @Sendable (ContainerImageRef, ContainerTransferOptions, ProgressCallback?) async throws -> ContainerPullOutcome
    package typealias PushClosure = @Sendable (URL, ContainerImageRef, Bool, ContainerTransferOptions, ProgressCallback?) async throws -> ContainerPushOutcome
    package typealias RemoveClosure = @Sendable (ContainerImageRef) async throws -> Void
    package typealias ProbeClosure = @Sendable () async -> [ContainerRuntimeProbeResult]

    package var hubRoot: URL
    package var listHub: ListHubClosure
    package var inspect: InspectClosure
    package var pull: PullClosure
    package var push: PushClosure
    package var removeRepo: RemoveClosure
    package var removeManifest: RemoveClosure
    package var probeRuntimes: ProbeClosure

    package init(
        hubRoot: URL = ModelCache.root,
        listHub: @escaping ListHubClosure,
        inspect: @escaping InspectClosure,
        pull: @escaping PullClosure,
        push: @escaping PushClosure
    ) {
        self.hubRoot = hubRoot
        self.listHub = listHub
        self.inspect = inspect
        self.pull = pull
        self.push = push
        self.removeRepo = { _ in }
        self.removeManifest = { _ in }
        self.probeRuntimes = { [] }
    }

    package func withRemoveHandlers(
        removeRepo: @escaping RemoveClosure,
        removeManifest: @escaping RemoveClosure,
        probeRuntimes: @escaping ProbeClosure
    ) -> ContainerOperations {
        var copy = self
        copy.removeRepo = removeRepo
        copy.removeManifest = removeManifest
        copy.probeRuntimes = probeRuntimes
        return copy
    }

    package static func live(
        client: HFContainerRegistryClient = HFContainerRegistryClient(),
        driver: ContainerRuntimeDriver = ContainerRuntimeDriver(),
        hubRoot: URL = ModelCache.root
    ) -> ContainerOperations {
        ContainerOperations(
            hubRoot: hubRoot,
            listHub: { org in try await client.listContainers(org: org) },
            inspect: { ref in try await client.inspect(ref) },
            pull: { ref, opts, onProgress in
                var options = opts
                options.hubRoot = hubRoot
                return try await ContainerTransferService.pull(client: client, ref: ref, options: options, onProgress: onProgress)
            },
            push: { sourceDir, ref, isPrivate, opts, onProgress in
                try await ContainerTransferService.push(
                    client: client, sourceDirectory: sourceDir, to: ref, privateRepo: isPrivate, options: opts, onProgress: onProgress
                )
            }
        ).withRemoveHandlers(
            removeRepo: { ref in try await client.deleteContainer(for: ref) },
            removeManifest: { ref in try await client.deleteManifest(for: ref) },
            probeRuntimes: { await driver.probe(requested: .auto) }
        )
    }
}

struct ContainersController: Sendable {
    static let bodyLimit = 64 * 1024

    struct PullRequest: Decodable {
        var ref: String
        var preserveDigests: Bool?
        var requireVerified: Bool?
        var xet: ContainerXetMode?
        var stream: Bool?

        enum CodingKeys: String, CodingKey {
            case ref, xet, stream
            case preserveDigests = "preserve_digests"
            case requireVerified = "require_verified"
        }
    }

    struct PushRequest: Decodable {
        var source: String
        var ref: String
        var `private`: Bool?
        var preserveDigests: Bool?
        var xet: ContainerXetMode?
        var stream: Bool?

        enum CodingKeys: String, CodingKey {
            case source, ref, `private`, xet, stream
            case preserveDigests = "preserve_digests"
        }
    }

    struct ProgressPayload: Encodable {
        var ref: String
        var layer: Int
        var totalLayers: Int
        var done: Int64
        var total: Int64
        var transferPath: String
    }

    let operations: ContainerOperations

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("/containers", use: listContainers)
        group.get("/containers/inspect", use: inspectContainer)
        group.post("/containers/pull", use: pullContainer)
        group.post("/containers/push", use: pushContainer)
        group.delete("/containers", use: deleteContainer)
    }

    @Sendable
    func listContainers(request: Request, context: BasicRequestContext) async throws -> Response {
        let org = request.uri.queryParameters.get("org")
        let scope = request.uri.queryParameters.get("scope") ?? "all"
        let local = scope == "hub" ? [] : ModelCache.listCachedContainers(hubRoot: operations.hubRoot)
        let runtimes = await operations.probeRuntimes()
        var hubRepos: [HFContainerRepoInfo] = []
        var hubError: String?
        if scope != "local" {
            do {
                hubRepos = try await operations.listHub(org)
            } catch {
                if scope == "hub" {
                    return ProviderErrorResponse.response(
                        status: .badGateway, message: (error as? LocalizedError)?.errorDescription ?? error.localizedDescription, shape: .openAI
                    )
                }
                hubError = error.localizedDescription
            }
        }
        struct ListPayload: Encodable {
            var local: [LocalContainerArtifact]
            var hub: [HFContainerRepoInfo]
            var runtimes: [ContainerRuntimeProbeResult]
            var hubError: String?
        }
        return Self.jsonResponse(ListPayload(local: local, hub: hubRepos, runtimes: runtimes, hubError: hubError))
    }

    @Sendable
    func inspectContainer(request: Request, context: BasicRequestContext) async throws -> Response {
        guard let rawRef = request.uri.queryParameters.get("ref"), !rawRef.isEmpty else {
            return ProviderErrorResponse.response(status: .badRequest, message: "Missing query parameter 'ref'.", shape: .openAI)
        }
        let ref: ContainerImageRef
        do {
            ref = try ContainerImageRef.parse(rawRef)
        } catch {
            return ProviderErrorResponse.response(status: .badRequest, message: error.localizedDescription, shape: .openAI)
        }
        do {
            return Self.jsonResponse(try await operations.inspect(ref))
        } catch {
            return mapRegistryError(error)
        }
    }

    @Sendable
    func deleteContainer(request: Request, context: BasicRequestContext) async throws -> Response {
        guard let rawRef = request.uri.queryParameters.get("ref"), !rawRef.isEmpty else {
            return ProviderErrorResponse.response(status: .badRequest, message: "Missing query parameter 'ref'.", shape: .openAI)
        }
        let ref: ContainerImageRef
        do {
            ref = try ContainerImageRef.parse(rawRef)
        } catch {
            return ProviderErrorResponse.response(status: .badRequest, message: error.localizedDescription, shape: .openAI)
        }
        let deleteRepo = request.uri.queryParameters.get("repo") == "true"
        do {
            if deleteRepo { try await operations.removeRepo(ref) } else { try await operations.removeManifest(ref) }
            return ModelsHubController.json(["ref": ref.canonical, "deleted": true])
        } catch {
            return mapRegistryError(error)
        }
    }

    func resolveSourceDirectory(_ raw: String) -> URL? {
        let expanded = NSString(string: raw).expandingTildeInPath
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: expanded, isDirectory: &isDir), isDir.boolValue {
            return URL(fileURLWithPath: expanded)
        }
        return ModelCache.resolve(repoId: raw, root: operations.hubRoot)
    }

    func mapRegistryError(_ error: Error) -> Response {
        let status: HTTPResponse.Status
        if let reg = error as? ContainerRegistryError {
            switch reg {
            case .unauthorized: status = .unauthorized
            case .notFound: status = .notFound
            case .insecureChallengeRealm, .verificationRequired, .digestMismatch: status = .unprocessableContent
            case .httpError(let code, _): status = HTTPResponse.Status(code: code)
            case .invalidResponse: status = .badGateway
            }
        } else {
            status = .badGateway
        }
        let message = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
        return ProviderErrorResponse.response(status: status, message: message, shape: .openAI)
    }

    static func jsonResponse<T: Encodable>(_ value: T) -> Response {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes]
        encoder.dateEncodingStrategy = .iso8601
        let data = (try? encoder.encode(value)) ?? Data()
        return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: ByteBuffer(bytes: data)))
    }
}
