import Foundation
import Hummingbird
import HTTPTypes
import NIOCore

enum SSEStream {
    static func response(
        headers: HTTPFields = [.contentType: "text/event-stream", .cacheControl: "no-cache"],
        bufferingPolicy: AsyncStream<ByteBuffer>.Continuation.BufferingPolicy = .unbounded,
        _ work: @Sendable @escaping (AsyncStream<ByteBuffer>.Continuation) async -> Void
    ) -> Response {
        let body = AsyncStream<ByteBuffer>(bufferingPolicy: bufferingPolicy) { continuation in
            let task = Task {
                await work(continuation)
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
        return Response(status: .ok, headers: headers, body: ResponseBody(asyncSequence: body))
    }

    static func throwingResponse(
        headers: HTTPFields,
        _ work: @Sendable @escaping (AsyncThrowingStream<ByteBuffer, any Error>.Continuation) async throws -> Void
    ) -> Response {
        let body = AsyncThrowingStream<ByteBuffer, any Error> { continuation in
            let task = Task {
                do {
                    try await work(continuation)
                    continuation.finish()
                } catch is CancellationError {
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
        return Response(status: .ok, headers: headers, body: ResponseBody(asyncSequence: body))
    }

    @discardableResult
    static func yield(_ buffer: ByteBuffer, to continuation: AsyncStream<ByteBuffer>.Continuation) -> Bool {
        guard !Task.isCancelled else { return false }
        if case .terminated = continuation.yield(buffer) {
            return false
        }
        return true
    }

    @discardableResult
    static func yield(_ buffer: ByteBuffer, to continuation: AsyncThrowingStream<ByteBuffer, any Error>.Continuation) -> Bool {
        guard !Task.isCancelled else { return false }
        if case .terminated = continuation.yield(buffer) {
            return false
        }
        return true
    }

    @discardableResult
    static func yieldEvent(
        _ name: String? = nil,
        data: String,
        to continuation: AsyncStream<ByteBuffer>.Continuation
    ) -> Bool {
        let frame = name.map { "event: \($0)\ndata: \(data)\n\n" } ?? "data: \(data)\n\n"
        return yield(ByteBuffer(string: frame), to: continuation)
    }

    static func isCancellation(_ error: any Error) -> Bool {
        error is CancellationError || Task.isCancelled
    }
}
