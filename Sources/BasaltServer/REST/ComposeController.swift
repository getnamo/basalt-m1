import Foundation
import Hummingbird
import ServiceLifecycle
import BasaltCore

package struct ComposeApply: Codable, Sendable, Equatable {
    package var yaml: String
    package var base: String?
    package var variables: [String: String]?
    package var profiles: [String]?

    package init(yaml: String, base: String? = nil, variables: [String: String]? = nil, profiles: [String]? = nil) {
        (self.yaml, self.base, self.variables, self.profiles) = (yaml, base, variables, profiles)
    }
}

package struct ComposeControl: Sendable {
    package let status: @Sendable () async -> ComposeStatus
    package let apply: @Sendable (ComposeApply) async throws(BasaltError) -> ComposeDiff
    package var preview: @Sendable (ComposeApply) async throws(BasaltError) -> ComposeDiff = { _ throws(BasaltError) in throw .invalidRequestStructure(details: "compose diff is not available") }
    package var plan: @Sendable (ComposePlanRequest) async throws(BasaltError) -> ComposePlanResponse = { _ throws(BasaltError) in throw .invalidRequestStructure(details: "compose plan is not available") }
    package var parseSpec: (@Sendable (ComposeApply) async throws(BasaltError) -> ComposeSpec)?
    package var events: ComposeEvents?
    package var heartbeat = Duration.seconds(15)

    package init(status: @escaping @Sendable () async -> ComposeStatus, apply: @escaping @Sendable (ComposeApply) async throws(BasaltError) -> ComposeDiff) {
        (self.status, self.apply) = (status, apply)
    }
}

struct ComposeController: Sendable {
    static let bodyLimit = 256 << 10

    let control: ComposeControl
    var readModel: ReadModelSource?

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("/compose") { _, _ in
            if let readModel, let status = await readModel.snapshot().compose?.status {
                return Self.json(status)
            }
            return Self.json(await control.status())
        }
        group.post("/compose/apply") { request, _ in await Self.change(request, path: "/v1/compose/apply", control.apply) }
        group.post("/compose/diff") { request, _ in await Self.change(request, path: "/v1/compose/diff", control.preview) }
        group.post("/compose/plan") { request, _ in await Self.plan(request, control.plan) }
        group.get("/compose/events") { _, _ in Self.events(control.events, heartbeat: control.heartbeat) }
    }

    static func change(_ request: Request, path: String, _ run: @Sendable (ComposeApply) async throws(BasaltError) -> ComposeDiff) async -> Response {
        do {
            let data = Data(try await request.body.collect(upTo: Self.bodyLimit).readableBytesView)
            guard let request = try? JSONDecoder().decode(ComposeApply.self, from: data) else {
                throw BasaltError.invalidRequestStructure(details: "\(path) takes {\"yaml\": \"<compose file>\", \"base\", \"variables\", \"profiles\"}")
            }
            return Self.json(try await run(request))
        } catch {
            return ProviderErrorResponse.response(for: error, path: path)
        }
    }

    static func plan(_ request: Request, _ run: @Sendable (ComposePlanRequest) async throws(BasaltError) -> ComposePlanResponse) async -> Response {
        let path = "/v1/compose/plan"
        do {
            let data = Data(try await request.body.collect(upTo: Self.bodyLimit).readableBytesView)
            guard let parsed = try? JSONDecoder().decode(ComposePlanRequest.self, from: data) else {
                throw BasaltError.invalidRequestStructure(details: "\(path) takes {\"yaml\": \"<compose file>\", \"budget_gb\"?, \"assume_size_gb\"?}")
            }
            return Self.json(try await run(parsed))
        } catch {
            return ProviderErrorResponse.response(for: error, path: path)
        }
    }

    static func events(_ events: ComposeEvents?, heartbeat: Duration) -> Response {
        guard let events else { return ProviderErrorResponse.response(status: .notFound, message: "this system has no compose events", shape: .openAI) }
        let encoder = JSONEncoder()
        (encoder.dateEncodingStrategy, encoder.outputFormatting) = (.iso8601, [.sortedKeys])
        let body = AsyncStream<ByteBuffer>(bufferingPolicy: .bufferingNewest(ComposeEvents.kept)) { continuation in
            let heartbeatTask = Task {
                while !Task.isCancelled, (try? await Task.sleep(for: heartbeat)) != nil {
                    guard SSEStream.yield(ByteBuffer(string: ": keep-alive\n\n"), to: continuation) else { break }
                }
            }
            let task = Task {
                defer {
                    heartbeatTask.cancel()
                    continuation.finish()
                }
                for await event in await events.stream().cancelOnGracefulShutdown() {
                    guard !Task.isCancelled else { break }
                    guard let data = try? encoder.encode(event) else { continue }
                    guard SSEStream.yieldEvent(event.kind, data: String(decoding: data, as: UTF8.self), to: continuation) else { break }
                }
            }
            continuation.onTermination = { _ in
                task.cancel()
                heartbeatTask.cancel()
            }
        }
        return Response(status: .ok, headers: [.contentType: "text/event-stream", .cacheControl: "no-cache"], body: ResponseBody(asyncSequence: body))
    }

    static func json(_ value: some Encodable) -> Response {
        let encoder = JSONEncoder()
        (encoder.dateEncodingStrategy, encoder.outputFormatting) = (.iso8601, [.sortedKeys])
        var buffer = ByteBuffer()
        buffer.writeBytes((try? encoder.encode(value)) ?? Data())
        return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: buffer))
    }
}
