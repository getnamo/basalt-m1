import BasaltCore
import Foundation

extension LibraryClient {
    public typealias ContainerProgressHandler = @Sendable (ContainerTransferJob) -> Void

    public struct ContainerListResult: Sendable {
        public var local: [LibraryContainerRepo]
        public var hub: [LibraryContainerRepo]
        public var runtimes: [ContainerRuntimeProbeResult]

        public init(local: [LibraryContainerRepo], hub: [LibraryContainerRepo], runtimes: [ContainerRuntimeProbeResult]) {
            self.local = local
            self.hub = hub
            self.runtimes = runtimes
        }
    }

    static func liveListContainers(endpoint: EngineEndpoint, session: URLSession) async throws -> ContainerListResult {
        struct WireList: Decodable {
            var local: [LocalContainerArtifact]
            var hub: [HFContainerRepoInfo]
            var runtimes: [ContainerRuntimeProbeResult]
        }
        let (data, response) = try await session.data(for: endpoint.request("v1/containers"))
        try EngineClient.check(response, data)
        let decoded = try JSONDecoder().decode(WireList.self, from: data)
        let localRepos = decoded.local.map { item in
            var repo = LibraryContainerRepo(
                ref: item.canonicalRef, sizeBytes: item.sizeBytes, isModelPack: item.isModelPack, isLocal: true
            )
            repo.digest = item.digest
            return repo
        }
        let hubRepos = decoded.hub.map { item in
            let fullRef = "\(ContainerImageRef.defaultHuggingFaceRegistry)/\(item.id)"
            var repo = LibraryContainerRepo(
                ref: fullRef, sizeBytes: item.totalSize ?? 0, isModelPack: item.isModelPack ?? false, isLocal: false
            )
            repo.tags = item.tags
            repo.isPrivate = item.private
            return repo
        }
        return ContainerListResult(local: localRepos, hub: hubRepos, runtimes: decoded.runtimes)
    }

    private struct TransferTarget {
        var path: String
        var ref: String
        var kind: ContainerTransferJob.Kind
        var body: Data
    }

    static func livePullContainer(
        _ ref: String,
        endpoint: EngineEndpoint,
        session: URLSession,
        onProgress: @escaping ContainerProgressHandler
    ) async throws -> String {
        let body = try JSONSerialization.data(withJSONObject: ["ref": ref, "stream": true])
        let target = TransferTarget(path: "v1/containers/pull", ref: ref, kind: .pull, body: body)
        return try await streamContainerTransfer(target: target, endpoint: endpoint, session: session, onProgress: onProgress)
    }

    static func livePushContainer(
        source: String,
        ref: String,
        isPrivate: Bool,
        endpoint: EngineEndpoint,
        session: URLSession,
        onProgress: @escaping ContainerProgressHandler
    ) async throws -> String {
        let body = try JSONSerialization.data(withJSONObject: [
            "source": source, "ref": ref, "private": isPrivate, "stream": true,
        ])
        let target = TransferTarget(path: "v1/containers/push", ref: ref, kind: .push, body: body)
        return try await streamContainerTransfer(target: target, endpoint: endpoint, session: session, onProgress: onProgress)
    }

    private static func streamContainerTransfer(
        target: TransferTarget,
        endpoint: EngineEndpoint,
        session: URLSession,
        onProgress: @escaping ContainerProgressHandler
    ) async throws -> String {
        var request = endpoint.request(target.path, method: "POST", body: target.body)
        request.timeoutInterval = 7 * 24 * 3600
        let (bytes, response) = try await session.bytes(for: request)
        if let http = response as? HTTPURLResponse, http.statusCode != 200 {
            var errData = Data()
            for try await byte in bytes.prefix(4096) { errData.append(byte) }
            try EngineClient.check(response, errData)
        }
        var parser = SSEParser()
        var pending: [UInt8] = []
        for try await byte in bytes {
            pending.append(byte)
            guard byte == UInt8(ascii: "\n") else { continue }
            for event in parser.feed(pending) {
                if let digest = try handleContainerEvent(event, ref: target.ref, kind: target.kind, onProgress: onProgress) {
                    return digest
                }
            }
            pending.removeAll(keepingCapacity: true)
        }
        throw EngineError.transport("container transfer stream closed before completion")
    }

    private static func handleContainerEvent(
        _ event: SSEEvent,
        ref: String,
        kind: ContainerTransferJob.Kind,
        onProgress: @escaping ContainerProgressHandler
    ) throws -> String? {
        let data = Data(event.data.utf8)
        let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        switch event.name {
        case "progress":
            var job = ContainerTransferJob(ref: ref, kind: kind)
            job.done = (json?["done"] as? NSNumber)?.int64Value ?? 0
            job.total = (json?["total"] as? NSNumber)?.int64Value ?? 0
            job.layer = (json?["layer"] as? NSNumber)?.intValue ?? 0
            job.totalLayers = (json?["totalLayers"] as? NSNumber)?.intValue ?? 1
            job.transferPath = (json?["transferPath"] as? String) ?? "oci-v2"
            onProgress(job)
            return nil
        case "done":
            return (json?["digest"] as? String) ?? ""
        case "error":
            let msg = ((json?["error"] as? [String: Any])?["message"] as? String) ?? "Container transfer failed"
            throw EngineError.refused(status: 502, message: msg)
        default:
            return nil
        }
    }
}

extension LibraryEffects {
    static func containerEffect(_ effect: LibraryEffect, _ environment: LibraryEnvironment) -> EffectRun<LibraryAction> {
        switch effect {
        case .listContainers:
            return .run(id: "containers-list") { send in await runListContainers(environment, send) }
        case .pullContainer(let ref):
            return .run(id: "container:\(ref)") { send in await runPullContainer(ref, environment, send) }
        case .pushContainer(let src, let ref, let isPrivate):
            return .run(id: "container:\(ref)") { send in
                await runPushContainer(source: src, ref: ref, isPrivate: isPrivate, environment, send)
            }
        case .cancelContainerTransfer(let ref):
            return .cancel(id: "container:\(ref)")
        default:
            return .run(id: Self.id(effect)) { send in await call(effect, environment, send) }
        }
    }

    static func runListContainers(
        _ environment: LibraryEnvironment,
        _ send: @escaping @Sendable (LibraryAction) async -> Void
    ) async {
        guard let client = await environment.client() else { return }
        do {
            let result = try await client.listContainers()
            await send(.containersListed(result.local, result.hub, result.runtimes))
        } catch {
            await send(.failed(Self.describe(error)))
        }
    }

    static func runPullContainer(
        _ ref: String,
        _ environment: LibraryEnvironment,
        _ send: @escaping @Sendable (LibraryAction) async -> Void
    ) async {
        guard let client = await environment.client() else {
            return await send(.containerFailed(ref, "the engine is not running"))
        }
        let (updates, sink) = AsyncStream.makeStream(of: ContainerTransferJob.self, bufferingPolicy: .bufferingNewest(1))
        let relay = Task {
            for await prog in updates { await send(.containerProgressed(ref, prog)) }
        }
        defer { relay.cancel() }
        do {
            let digest = try await client.pullContainer(ref) { prog in sink.yield(prog) }
            sink.finish()
            await relay.value
            guard !Task.isCancelled else { return }
            await send(.containerCompleted(ref, digest))
        } catch {
            guard !Task.isCancelled else { return }
            await send(.containerFailed(ref, Self.describe(error)))
        }
    }

    static func runPushContainer(
        source: String,
        ref: String,
        isPrivate: Bool,
        _ environment: LibraryEnvironment,
        _ send: @escaping @Sendable (LibraryAction) async -> Void
    ) async {
        guard let client = await environment.client() else {
            return await send(.containerFailed(ref, "the engine is not running"))
        }
        let (updates, sink) = AsyncStream.makeStream(of: ContainerTransferJob.self, bufferingPolicy: .bufferingNewest(1))
        let relay = Task {
            for await prog in updates { await send(.containerProgressed(ref, prog)) }
        }
        defer { relay.cancel() }
        do {
            let digest = try await client.pushContainer(source, ref, isPrivate) { prog in sink.yield(prog) }
            sink.finish()
            await relay.value
            guard !Task.isCancelled else { return }
            await send(.containerCompleted(ref, digest))
        } catch {
            guard !Task.isCancelled else { return }
            await send(.containerFailed(ref, Self.describe(error)))
        }
    }
}
