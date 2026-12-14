import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Synchronization
import Testing
@testable import BasaltCore
@testable import BasaltServer

@Suite("Daily Neon concurrency and SSE cancellation regressions")
struct NeonConcurrencyAndSSERegressionTests {
    private actor StubSpeechSynth: SpeechSynthesizer {
        let modelID = "Kokoro-82M-ANE"
        var voices: [VoiceSpec] {
            [VoiceSpec(id: "alloy", name: "Alloy", language: "en-US", model: modelID, compute: .ane)]
        }

        func resolveRoute(_ request: SpeechRequest) async -> SpeechRouteDecision {
            SpeechRouteDecision(selected: SpeechCandidate(id: modelID, model: modelID, compute: .ane, estimatedTTFAMs: 10))
        }

        func synthesize(_ request: SpeechRequest) async throws(BasaltError) -> AsyncThrowingStream<AudioChunk, any Error> {
            AsyncThrowingStream { $0.finish(throwing: CancellationError()) }
        }
    }

    private actor StubMusicSynth: MusicSynthesizer {
        let modelIdentifier = "stub/music"
        let descriptor = MusicModelDescriptor.aceStep15()

        func synthesize(_ request: MusicGenerationRequest) async throws -> AsyncThrowingStream<AudioChunk, any Error> {
            AsyncThrowingStream { $0.finish(throwing: CancellationError()) }
        }
    }

    private struct StubVideoGen: VideoSynthesizer {
        let modelIdentifier = "stub/video"
        let descriptor = VideoModelDescriptor(identifier: "stub/video", defaultSteps: 2, defaultFrames: 4, defaultFPS: 8)

        func generate(_ request: VideoGenerationRequest) async throws -> AsyncThrowingStream<VideoGenerationEvent, any Error> {
            AsyncThrowingStream { $0.finish(throwing: CancellationError()) }
        }
    }

    private actor StubImageSynth: ImageSynthesizer {
        nonisolated let modelIdentifier = "Tongyi-MAI/Z-Image-Turbo"
        nonisolated let descriptor = ImageModelDescriptor.detect(identifier: "Tongyi-MAI/Z-Image-Turbo")

        func generate(_ request: ImageGenerationRequest) async throws -> AsyncThrowingStream<ImageGenerationEvent, any Error> {
            AsyncThrowingStream { $0.finish(throwing: CancellationError()) }
        }
    }

    private struct CancellingConverter: ModelConversionService {
        func plan(source: String, target: QuantizationTarget, budgetGB: Double?, pvTune: Bool, qatRefine: Bool, cacheRoot: URL) async throws -> ModelConversionPlan {
            ModelConversionPlan(sourceId: source, sourceFormat: "mlx", target: target.specString, supportsPVTune: false)
        }

        func convert(_ request: ModelConversionRequest, cacheRoot: URL, onProgress: @escaping @Sendable (ModelConversionProgress) -> Void) async throws -> ModelConversionResult {
            throw CancellationError()
        }
    }

    private final class CapturingWriter: ResponseBodyWriter {
        let chunks = Mutex<[String]>([])
        func write(_ buffer: ByteBuffer) async throws {
            let text = String(buffer: buffer)
            chunks.withLock { $0.append(text) }
        }
        func finish(_ trailingHeaders: HTTPFields?) async throws {}
    }

    private static func makeHubOps(cacheRoot: URL) -> ModelHubOperations {
        ModelHubOperations(cacheRoot: cacheRoot, converter: CancellingConverter()) { _, _ in
            throw CancellationError()
        }.withCatalogAndPublish(
            search: { _, _ in [] },
            publish: { _, _, _ in throw CancellationError() }
        )
    }

    private static func makeFakeCacheSnapshot(repoId: String, in root: URL) throws {
        let sanitized = repoId.replacingOccurrences(of: "/", with: "--")
        let modelRoot = root.appending(path: "models--\(sanitized)")
        let refs = modelRoot.appending(path: "refs")
        let snap = modelRoot.appending(path: "snapshots/rev1")
        try FileManager.default.createDirectory(at: refs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snap, withIntermediateDirectories: true)
        try Data("rev1\n".utf8).write(to: refs.appending(path: "main"))
        try Data("{}".utf8).write(to: snap.appending(path: "config.json"))
    }

    @Test("HITLApprovalActor.awaitDecision called inside an already-cancelled task returns cancelled immediately")
    func hitlPreCancelledTaskReturnsImmediately() async throws {
        let actor = HITLApprovalActor(policy: HITLToolPolicy(defaultTimeoutSeconds: 300))
        _ = try await actor.enqueue(id: "req-precancel", toolName: "intervene", argumentsSummary: "{}", now: Date().timeIntervalSince1970)
        let started = AsyncStream<Void>.makeStream()
        let task = Task {
            for await _ in started.stream {}
            return await actor.awaitDecision(id: "req-precancel")
        }
        task.cancel()
        started.continuation.finish()
        let decision = await task.value
        #expect(!decision.approved)
        #expect(decision.reason == "cancelled")
    }

    @Test("SSEStream suppresses event: error on CancellationError across image, video, speech, music, and model controllers")
    func sseControllersSuppressCancellationError() async throws {
        let tempRoot = FileManager.default.temporaryDirectory.appending(path: "neon-sse-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempRoot) }
        try Self.makeFakeCacheSnapshot(repoId: "org/in", in: tempRoot)

        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: TelemetryTracker())
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "org/mock-model"))
            .withImageSynthesizer(StubImageSynth())
            .withSpeechSynthesizer(StubSpeechSynth())
            .withVideoSynthesizer(StubVideoGen())
            .withMusicSynthesizer(StubMusicSynth())
            .withModelHub(Self.makeHubOps(cacheRoot: tempRoot))
        let app = Application(router: server.makeRouter())
        let jsonHeaders: HTTPFields = [.contentType: "application/json"]
        let convertBody = String(decoding: try JSONEncoder().encode(
            ModelConversionRequest(source: "org/in", outputId: "org/out", target: .affine(bits: 4, groupSize: 64), stream: true)
        ), as: UTF8.self)
        try await app.test(.router) { client in
            let cases: [(String, String, String)] = [
                ("/v1/images/generations", #"{"prompt":"a cat","stream":true}"#, "[DONE]"),
                ("/v1/videos/generations", #"{"prompt":"a dog","stream":true}"#, "[DONE]"),
                ("/v1/audio/speech", #"{"input":"hello","stream_format":"sse"}"#, "audio.done"),
                ("/v1/audio/music", #"{"prompt":"ambient","stream_format":"sse"}"#, "music.done"),
                ("/v1/models/convert", convertBody, "event: done"),
                ("/v1/models/download", #"{"model":"org/in","stream":true}"#, "event: done"),
                ("/v1/models/publish", #"{"source":"org/in","repo":"org/pub","stream":true}"#, "event: done"),
            ]
            for (uri, body, terminalMarker) in cases {
                try await client.execute(uri: uri, method: .post, headers: jsonHeaders, body: ByteBuffer(string: body)) { res in
                    let text = String(buffer: res.body)
                    #expect(res.status == .ok)
                    #expect(!text.contains("event: error"))
                    #expect(!text.contains(terminalMarker))
                }
            }
            try await client.execute(
                uri: "/v1/audio/speech",
                method: .post,
                headers: jsonHeaders,
                body: ByteBuffer(string: #"{"input":"hello","response_format":"pcm_24k"}"#)
            ) { res in
                #expect(res.status == .ok && res.body.readableBytes == 0)
            }
        }
    }

    @Test("SSEStream detects downstream termination on early cancel and cancels upstream producer")
    func sseEarlyTerminationCancelsProducer() async throws {
        let delivered = Mutex(0)
        let (stoppedStream, stopped) = AsyncStream<Void>.makeStream()
        let (gateStream, gate) = AsyncStream<Void>.makeStream()
        let (firstReadyStream, firstReady) = AsyncStream<Void>.makeStream()
        let response = SSEStream.response { continuation in
            defer { stopped.finish() }
            guard SSEStream.yieldEvent("tick", data: "0", to: continuation) else { return }
            delivered.withLock { $0 += 1 }
            for await _ in gateStream {}
            if SSEStream.yieldEvent("tick", data: "1", to: continuation) {
                delivered.withLock { $0 += 1 }
            }
        }
        final class FirstChunkWriter: ResponseBodyWriter {
            let firstReady: AsyncStream<Void>.Continuation
            init(firstReady: AsyncStream<Void>.Continuation) { self.firstReady = firstReady }
            func write(_ buffer: ByteBuffer) async throws { firstReady.finish() }
            func finish(_ trailingHeaders: HTTPFields?) async throws {}
        }
        let writeTask = Task {
            try await response.body.write(FirstChunkWriter(firstReady: firstReady))
        }
        for await _ in firstReadyStream {}
        writeTask.cancel()
        _ = await writeTask.result
        for await _ in stoppedStream {}
        gate.finish()
        #expect(delivered.withLock { $0 == 1 })
    }

    @Test("ComposeController.events emits buffered event and exits cleanly on downstream disconnect")
    func composeEventsStopsCleanlyOnDisconnect() async throws {
        let events = ComposeEvents()
        await events.emit("unit", model: "chat", "started")
        let response = ComposeController.events(events, heartbeat: .seconds(60))
        final class StopAfterFirstWriter: ResponseBodyWriter {
            let chunks = Mutex<[String]>([])
            let firstReady: AsyncStream<Void>.Continuation
            init(firstReady: AsyncStream<Void>.Continuation) {
                self.firstReady = firstReady
            }
            func write(_ buffer: ByteBuffer) async throws {
                let text = String(buffer: buffer)
                chunks.withLock { $0.append(text) }
                firstReady.finish()
            }
            func finish(_ trailingHeaders: HTTPFields?) async throws {}
        }
        let (firstStream, firstReady) = AsyncStream<Void>.makeStream()
        let writer = StopAfterFirstWriter(firstReady: firstReady)
        let writeTask = Task { try await response.body.write(writer) }
        for await _ in firstStream {}
        writeTask.cancel()
        _ = await writeTask.result
        let joined = writer.chunks.withLock { $0.joined() }
        #expect(joined.contains("event: unit"))
        #expect(joined.contains("started"))
    }
}
