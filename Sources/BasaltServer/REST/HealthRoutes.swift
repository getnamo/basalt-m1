import Foundation
import Hummingbird
import HTTPTypes
import BasaltCore

struct HealthRoutes: Sendable {
    let orchestrator: any ModelOrchestrating
    let compose: ComposeControl?

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("/health/live") { _, _ in Self.json(.ok, ["status": "live"]) }
        group.get("/health/ready") { _, _ in
            let waiting = await waiting()
            return Self.json(waiting.isEmpty ? .ok : .serviceUnavailable, ["status": waiting.isEmpty ? "ready" : "loading", "waiting": waiting])
        }
    }

    func waiting() async -> [String] {
        if let compose { return await compose.status().waiting }
        return await orchestrator.isLoaded ? [] : ["chat (\(ComposeModelState.unloaded.rawValue))"]
    }

    static func json(_ status: HTTPResponse.Status, _ body: [String: any Sendable]) -> Response {
        let data = (try? JSONSerialization.data(withJSONObject: body, options: [.sortedKeys])) ?? Data()
        return Response(status: status, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: ByteBuffer(bytes: data)))
    }
}
