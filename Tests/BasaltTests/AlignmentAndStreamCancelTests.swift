import Foundation
import Hummingbird
import MLX
import NIOCore
import Synchronization
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private struct StubEventEncoder: EventStreamEncoder {
    func opening() -> [String] { ["data: open\n\n"] }
    func frames(for chunk: StreamChunk) -> [String] {
        if case .text(let text) = chunk { return ["data: \(text)\n\n"] }
        return []
    }
    func closing() -> [String] { ["data: [DONE]\n\n"] }
}

@Suite("Alignment-safe Span views and mid-stream cancellation slot release (#919)")
struct AlignmentAndStreamCancelTests {
    @Test("UnifiedMemoryBridge.withAlignedSpan handles aligned and deliberately misaligned buffers across scalar widths")
    func alignedAndMisalignedSpanSafety() throws {
        let floats: [Float] = [1.25, -2.5, 3.75, 4.5]
        let doubles: [Double] = [10.5, -20.25, 30.125]
        let ints: [Int64] = [11, -22, 33, -44]

        try assertMisalignedRoundTrip(floats, offset: 0)
        try assertMisalignedRoundTrip(floats, offset: 1)
        try assertMisalignedRoundTrip(floats, offset: 2)
        try assertMisalignedRoundTrip(doubles, offset: 1)
        try assertMisalignedRoundTrip(doubles, offset: 3)
        try assertMisalignedRoundTrip(ints, offset: 1)
        try assertMisalignedRoundTrip(ints, offset: 5)
    }

    private func assertMisalignedRoundTrip<T: BitwiseCopyable & Equatable>(_ values: [T], offset: Int) throws {
        let byteCount = values.count * MemoryLayout<T>.stride
        var backing = [UInt8](repeating: 0xAA, count: byteCount + offset + MemoryLayout<T>.alignment)
        values.withUnsafeBytes { src in
            backing.withUnsafeMutableBytes { dst in
                guard let dstBase = dst.baseAddress, let srcBase = src.baseAddress else { return }
                dstBase.advanced(by: offset).copyMemory(from: srcBase, byteCount: byteCount)
            }
        }
        let extracted: [T] = backing.withUnsafeBytes { full in
            let slice = UnsafeRawBufferPointer(start: full.baseAddress?.advanced(by: offset), count: byteCount)
            return UnifiedMemoryBridge.withAlignedSpan(raw: slice, as: T.self) { span in
                span.withUnsafeBufferPointer { Array($0) }
            }
        }
        #expect(extracted == values)
    }

    @Test("Small MLXArray snapshots (1-3 elements) read safely through MaterializedTensorSnapshot.withSpan")
    func smallMaterializedSnapshotsReadSafely() {
        for count in 1 ... 4 {
            let expected = (0 ..< count).map { Float($0) * 1.5 + 0.25 }
            let snap = MaterializedTensorSnapshot(freezing: MLXArray(expected))
            let got = snap.toArray(as: Float.self)
            #expect(got == expected)
        }
    }

    @Test("Cancelling an SSE consumer mid-stream exits immediately even with buffered chunks and releases the orchestrator gate")
    func midStreamDisconnectReleasesGateImmediately() async throws {
        let (source, continuation) = AsyncStream.makeStream(of: StreamChunk.self)
        for i in 0 ..< 50 {
            continuation.yield(.text("tok-\(i)"))
        }

        let response = StubEventEncoder().response(streaming: source)
        let (firstChunk, gotFirst) = AsyncStream.makeStream(of: Void.self)
        let writes = Mutex(0)
        let reader = Task {
            try await response.body.write(
                MockWriter { _ in
                    let n = writes.withLock { value -> Int in
                        value += 1
                        return value
                    }
                    if n == 1 { gotFirst.yield(); gotFirst.finish() }
                    if n >= 2 { throw CancellationError() }
                }
            )
        }
        var firstIt = firstChunk.makeAsyncIterator()
        _ = await firstIt.next()
        _ = try? await reader.value
        continuation.finish()

        let engine = MockInferenceEngine()
        try await engine.load(modelPath: "mock")
        let orchestrator = ModelOrchestratorActor(engine: engine, gate: GenerationGate(maxConcurrent: 1))
        let stream1 = try await orchestrator.generateStream(request: GenerationRequest(prompt: "hi", maxTokens: 40))
        var it1 = stream1.makeAsyncIterator()
        _ = await it1.next()
        let secondResponse = try await Task {
            it1 = AsyncStream<StreamChunk>.makeStream().stream.makeAsyncIterator()
            return try await orchestrator.generate(request: GenerationRequest(prompt: "second", maxTokens: 4))
        }.value
        #expect(!secondResponse.generatedText.isEmpty)
    }
}

private struct MockWriter: ResponseBodyWriter {
    let onWrite: @Sendable (ByteBuffer) async throws -> Void
    mutating func write(_ buffer: ByteBuffer) async throws { try await onWrite(buffer) }
    consuming func finish(_ trailingHeaders: HTTPFields?) async throws {}
}
