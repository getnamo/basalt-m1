import Foundation
import Hummingbird
import HTTPTypes
import ServiceLifecycle
import Logging
import BasaltCore

package struct ClusterWorkerController: Sendable {
    package let host: String
    package let port: Int
    package let allowInsecureWildcardBind: Bool
    package let operations: ClusterWorkerOperations
    package let handleSignals: Bool
    package let onReady: (@Sendable (Int) -> Void)?

    package init(
        host: String = "127.0.0.1",
        port: Int = 9420,
        allowInsecureWildcardBind: Bool = false,
        operations: ClusterWorkerOperations,
        handleSignals: Bool = true,
        onReady: (@Sendable (Int) -> Void)? = nil
    ) throws(ClusterError) {
        self.host = try Self.validateBindHost(host, allowWildcard: allowInsecureWildcardBind)
        guard (0 ... 65535).contains(port) else {
            throw .invalidEndpoint("cluster worker port \(port) must be in 0...65535")
        }
        self.port = port
        self.allowInsecureWildcardBind = allowInsecureWildcardBind
        self.operations = operations
        self.handleSignals = handleSignals
        self.onReady = onReady
    }

    package static func validateBindHost(_ rawHost: String, allowWildcard: Bool = false) throws(ClusterError) -> String {
        if !allowWildcard {
            return try ClusterFrameAuth.validateBindHost(rawHost)
        }
        let trimmed = rawHost.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.rangeOfCharacter(from: .whitespacesAndNewlines) == nil else {
            throw .invalidEndpoint("bind host must not be empty or contain whitespace")
        }
        return trimmed
    }

    package func makeRouter() -> Router<BasicRequestContext> {
        let router = Router(context: BasicRequestContext.self)
        let ops = operations
        router.get("/health/live") { _, _ in
            Self.jsonResponse(.ok, ["status": "live"])
        }
        let cluster = router.group("/v1/cluster")
        cluster.post("/handshake") { request, _ in
            await Self.handleHandshake(request: request, ops: ops)
        }
        cluster.post("/frame") { request, _ in
            await Self.handleFrame(request: request, ops: ops)
        }
        cluster.post("/disconnect") { request, _ in
            await Self.handleDisconnect(request: request, ops: ops)
        }
        return router
    }

    package func run() async throws {
        _ = try Self.validateBindHost(host, allowWildcard: allowInsecureWildcardBind)
        let router = makeRouter()
        var logger = Logger(label: "BasaltClusterWorker")
        logger.logLevel = .warning
        let app = Application(
            router: router,
            server: BasaltHTTPServer.http1(),
            configuration: ApplicationConfiguration(address: .hostname(host, port: port)),
            onServerRunning: { [onReady] channel in
                if let boundPort = channel.localAddress?.port {
                    onReady?(boundPort)
                }
            },
            logger: logger
        )
        let group = ServiceGroup(configuration: ServiceGroupConfiguration(
            services: [
                ServiceGroupConfiguration.ServiceConfiguration(service: app),
            ],
            gracefulShutdownSignals: handleSignals ? [.sigterm, .sigint] : [],
            logger: logger
        ))
        try await group.run()
    }

    private static func handleHandshake(
        request: Request,
        ops: ClusterWorkerOperations
    ) async -> Response {
        let bodyData: Data
        do {
            let buffer = try await request.body.collect(upTo: 256 * 1024)
            bodyData = Data(buffer: buffer)
        } catch {
            return errorResponse(.malformedFrame("failed to read handshake body"))
        }
        guard let challenge = try? JSONDecoder().decode(ClusterFrameAuth.HandshakeChallenge.self, from: bodyData) else {
            return errorResponse(.malformedFrame("invalid handshake challenge payload"))
        }
        do {
            let accept = try await ops.handshake(challenge)
            let data = try JSONEncoder().encode(accept)
            return Response(
                status: .ok,
                headers: [.contentType: "application/json"],
                body: ResponseBody(byteBuffer: ByteBuffer(bytes: data))
            )
        } catch let err as ClusterError {
            return errorResponse(err)
        } catch {
            return jsonResponse(.internalServerError, ["error": error.localizedDescription])
        }
    }

    private static func handleFrame(
        request: Request,
        ops: ClusterWorkerOperations
    ) async -> Response {
        let maxBytes = ClusterFrameAuth.maxPayloadByteCount + ClusterFrameAuth.envelopeOverheadBytes
        let bodyData: Data
        do {
            let buffer = try await request.body.collect(upTo: maxBytes)
            bodyData = Data(buffer: buffer)
        } catch {
            return errorResponse(.malformedFrame("frame exceeds limit or could not be collected"))
        }
        guard !bodyData.isEmpty else {
            return errorResponse(.unauthenticatedPeer(peerId: "unknown"))
        }
        do {
            let replyBytes = try await ops.handleFrame(bodyData)
            return Response(
                status: .ok,
                headers: [.contentType: "application/octet-stream"],
                body: ResponseBody(byteBuffer: ByteBuffer(bytes: replyBytes))
            )
        } catch let err {
            return errorResponse(err)
        }
    }

    private static func handleDisconnect(
        request: Request,
        ops: ClusterWorkerOperations
    ) async -> Response {
        let bodyData: Data
        do {
            let buffer = try await request.body.collect(upTo: 16 * 1024)
            bodyData = Data(buffer: buffer)
        } catch {
            return errorResponse(.malformedFrame("invalid disconnect body"))
        }
        let peerId = String(decoding: bodyData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        do {
            try await ops.disconnect(peerId)
            return Response(status: .noContent)
        } catch let err {
            return errorResponse(err)
        }
    }

    private static func errorResponse(_ error: ClusterError) -> Response {
        let status: HTTPResponse.Status
        switch error {
        case .replaySequenceRejected:
            status = .forbidden
        case .unauthenticatedPeer, .macMismatch, .signatureInvalid, .runMismatch, .emptySecret:
            status = .unauthorized
        case .malformedFrame, .truncatedFrame, .invalidEndpoint, .invalidTopology:
            status = .badRequest
        default:
            status = .internalServerError
        }
        return jsonResponse(status, ["error": error.localizedDescription])
    }

    private static func jsonResponse(_ status: HTTPResponse.Status, _ payload: [String: String]) -> Response {
        let data = (try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])) ?? Data()
        return Response(
            status: status,
            headers: [.contentType: "application/json"],
            body: ResponseBody(byteBuffer: ByteBuffer(bytes: data))
        )
    }
}
