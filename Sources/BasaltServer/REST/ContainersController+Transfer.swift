import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

extension ContainersController {
    @Sendable
    func pullContainer(request: Request, context: BasicRequestContext) async throws -> Response {
        let buffer = try await request.body.collect(upTo: Self.bodyLimit)
        let data = Data(buffer.readableBytesView)
        guard let dto = try? JSONDecoder().decode(PullRequest.self, from: data), !dto.ref.isEmpty else {
            return ProviderErrorResponse.response(status: .badRequest, message: "Body must be JSON with non-empty \"ref\".", shape: .openAI)
        }
        let ref: ContainerImageRef
        do { ref = try ContainerImageRef.parse(dto.ref) } catch {
            return ProviderErrorResponse.response(status: .badRequest, message: error.localizedDescription, shape: .openAI)
        }
        let opts = ContainerTransferOptions(
            preserveDigests: dto.preserveDigests ?? false,
            requireVerified: dto.requireVerified ?? false,
            xetMode: dto.xet ?? .auto,
            hubRoot: operations.hubRoot
        )
        if dto.stream == false {
            do { return Self.jsonResponse(try await operations.pull(ref, opts, nil)) } catch { return mapRegistryError(error) }
        }
        return streamPull(ref: ref, options: opts)
    }

    @Sendable
    func pushContainer(request: Request, context: BasicRequestContext) async throws -> Response {
        let buffer = try await request.body.collect(upTo: Self.bodyLimit)
        let data = Data(buffer.readableBytesView)
        guard let dto = try? JSONDecoder().decode(PushRequest.self, from: data),
              !dto.source.isEmpty, !dto.ref.isEmpty else {
            return ProviderErrorResponse.response(status: .badRequest, message: "Body must be JSON with \"source\" and \"ref\".", shape: .openAI)
        }
        guard let sourceURL = resolveSourceDirectory(dto.source) else {
            return ProviderErrorResponse.response(status: .notFound, message: "Source checkpoint '\(dto.source)' not found.", shape: .openAI)
        }
        let ref: ContainerImageRef
        do { ref = try ContainerImageRef.parse(dto.ref) } catch {
            return ProviderErrorResponse.response(status: .badRequest, message: error.localizedDescription, shape: .openAI)
        }
        let opts = ContainerTransferOptions(
            preserveDigests: dto.preserveDigests ?? false, xetMode: dto.xet ?? .auto, hubRoot: operations.hubRoot
        )
        let isPrivate = dto.private ?? false
        if dto.stream == false {
            do { return Self.jsonResponse(try await operations.push(sourceURL, ref, isPrivate, opts, nil)) } catch { return mapRegistryError(error) }
        }
        return streamPush(sourceURL: sourceURL, ref: ref, isPrivate: isPrivate, options: opts)
    }

    private func streamPull(ref: ContainerImageRef, options: ContainerTransferOptions) -> Response {
        let operations = operations
        return SSEStream.response { continuation in
            let encoder = JSONEncoder()
            do {
                let outcome = try await operations.pull(ref, options) { prog in
                    Self.emitProgress(prog, encoder: encoder, continuation: continuation)
                }
                guard !Task.isCancelled else { return }
                if let doneData = try? encoder.encode(outcome) {
                    SSEStream.yieldEvent("done", data: String(decoding: doneData, as: UTF8.self), to: continuation)
                }
            } catch {
                Self.emitStreamError(error, continuation: continuation)
            }
        }
    }

    private func streamPush(
        sourceURL: URL,
        ref: ContainerImageRef,
        isPrivate: Bool,
        options: ContainerTransferOptions
    ) -> Response {
        let operations = operations
        return SSEStream.response { continuation in
            let encoder = JSONEncoder()
            do {
                let outcome = try await operations.push(sourceURL, ref, isPrivate, options) { prog in
                    Self.emitProgress(prog, encoder: encoder, continuation: continuation)
                }
                guard !Task.isCancelled else { return }
                if let doneData = try? encoder.encode(outcome) {
                    SSEStream.yieldEvent("done", data: String(decoding: doneData, as: UTF8.self), to: continuation)
                }
            } catch {
                Self.emitStreamError(error, continuation: continuation)
            }
        }
    }

    private static func emitProgress(
        _ prog: ContainerTransferProgress,
        encoder: JSONEncoder,
        continuation: AsyncStream<ByteBuffer>.Continuation
    ) {
        let payload = ProgressPayload(
            ref: prog.ref, layer: prog.layerIndex, totalLayers: prog.totalLayers,
            done: prog.bytesDone, total: prog.bytesTotal, transferPath: prog.transferPath.rawValue
        )
        if let encoded = try? encoder.encode(payload) {
            SSEStream.yieldEvent("progress", data: String(decoding: encoded, as: UTF8.self), to: continuation)
        }
    }

    private static func emitStreamError(_ error: Error, continuation: AsyncStream<ByteBuffer>.Continuation) {
        guard !SSEStream.isCancellation(error) else { return }
        let msg = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
        let errData = (try? JSONSerialization.data(withJSONObject: ["error": ["message": msg]])) ?? Data()
        SSEStream.yieldEvent("error", data: String(decoding: errData, as: UTF8.self), to: continuation)
    }
}
