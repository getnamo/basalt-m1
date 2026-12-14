import Foundation
import Hummingbird
import HummingbirdTesting
import HTTPTypes
import MLX
import NIOCore
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer
@testable import BasaltSpeech

private actor GateSpeechSynthesizer: SpeechSynthesizer {
    let sampleRate: Int
    private var startedCont: CheckedContinuation<Void, Never>?
    private var releaseCont: CheckedContinuation<Void, Never>?
    private var started = false
    private var released = false

    init(sampleRate: Int = 16_000) {
        self.sampleRate = sampleRate
    }

    var voices: [VoiceSpec] {
        [VoiceSpec(id: "alloy", name: "Alloy", language: "en", model: ComposeSpec.appleSpeech, compute: .appleSpeech)]
    }

    func waitUntilStarted() async {
        if started { return }
        await withCheckedContinuation { cont in
            startedCont = cont
        }
    }

    func releaseSynthesis() {
        released = true
        releaseCont?.resume()
        releaseCont = nil
    }

    private func waitForRelease() async {
        if released { return }
        await withCheckedContinuation { cont in
            releaseCont = cont
        }
    }

    func synthesize(_ request: SpeechRequest) async throws(BasaltError) -> AsyncThrowingStream<AudioChunk, any Error> {
        started = true
        startedCont?.resume()
        startedCont = nil
        await waitForRelease()
        let rate = sampleRate
        return AsyncThrowingStream { continuation in
            continuation.yield(AudioChunk(samples: [Float](repeating: 0.25, count: 160), sampleRate: rate, isFinal: true))
            continuation.finish()
        }
    }
}

private actor TrackingDuplexSession: DuplexSpeechSession {
    let sampleRate: Int
    let frameSamples: Int
    let samplesPerFrame: Int
    private let onStepEnter: (@Sendable () async -> Void)?
    private let onClose: @Sendable () async -> Void
    private var stepGate: CheckedContinuation<Void, Never>?
    private var blockSteps: Bool
    private var closed = false
    private var count = 0

    init(
        sampleRate: Int = 24_000,
        frameSamples: Int = 1_920,
        samplesPerFrame: Int = 1_920,
        blockSteps: Bool = false,
        onStepEnter: (@Sendable () async -> Void)? = nil,
        onClose: @escaping @Sendable () async -> Void
    ) {
        self.sampleRate = sampleRate
        self.frameSamples = frameSamples
        self.samplesPerFrame = samplesPerFrame
        self.blockSteps = blockSteps
        self.onStepEnter = onStepEnter
        self.onClose = onClose
    }

    func step(_ input: DuplexFrameInput) async throws(BasaltError) -> DuplexFrameOutput {
        guard !closed else { throw .modelNotLoaded }
        if let onStepEnter {
            await onStepEnter()
        }
        if blockSteps {
            await withTaskCancellationHandler {
                await withCheckedContinuation { cont in
                    if closed || Task.isCancelled {
                        cont.resume()
                    } else {
                        stepGate = cont
                    }
                }
            } onCancel: {
                Task { await self.unblock() }
            }
            guard !closed, !Task.isCancelled else { throw .modelNotLoaded }
        }
        let idx = count
        count += 1
        return DuplexFrameOutput(
            frameIndex: idx,
            turnDecision: .listening,
            pcmSamples: Array(repeating: 0.1, count: samplesPerFrame),
            sampleRate: sampleRate,
            frameLatencyMs: 1.0
        )
    }

    func stream(_ input: AsyncThrowingStream<DuplexFrameInput, any Error>) -> AsyncThrowingStream<DuplexFrameOutput, any Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                defer {
                    await withTaskCancellationShield {
                        await close()
                    }
                }
                do {
                    for try await frame in input {
                        guard !Task.isCancelled else { break }
                        let out = try await step(frame)
                        continuation.yield(out)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    func reset() async throws(BasaltError) {
        guard !closed else { throw .modelNotLoaded }
        count = 0
    }

    func close() async {
        guard !closed else { return }
        closed = true
        unblock()
        await onClose()
    }

    private func unblock() {
        stepGate?.resume()
        stepGate = nil
    }
}

private actor TrackingDuplexProvider: DuplexSpeechProvider {
    let modelID: String
    let samplesPerFrame: Int
    let blockSteps: Bool
    private(set) var startedCount = 0
    private(set) var stepEnteredCount = 0
    private(set) var closedCount = 0
    private(set) var unloadCount = 0
    private var stepWaiter: CheckedContinuation<Void, Never>?
    private var closeWaiter: CheckedContinuation<Void, Never>?

    init(modelID: String = "kyutai/moshiko-test", samplesPerFrame: Int = 1_920, blockSteps: Bool = false) {
        self.modelID = modelID
        self.samplesPerFrame = samplesPerFrame
        self.blockSteps = blockSteps
    }

    var info: DuplexSpeechModelInfo {
        DuplexSpeechModelInfo(modelID: modelID, sampleRate: 24_000, frameSamples: 1_920, frameStrideMs: 80.0, available: true)
    }

    func startSession() async throws(BasaltError) -> any DuplexSpeechSession {
        startedCount += 1
        return TrackingDuplexSession(
            samplesPerFrame: samplesPerFrame,
            blockSteps: blockSteps,
            onStepEnter: { await self.recordStepEnter() },
            onClose: { await self.recordClose() }
        )
    }

    func unload() async {
        unloadCount += 1
    }

    func waitUntilStepEntered() async {
        if stepEnteredCount > 0 { return }
        await withCheckedContinuation { cont in
            stepWaiter = cont
        }
    }

    func waitUntilClosed() async {
        if closedCount > 0 { return }
        await withCheckedContinuation { cont in
            closeWaiter = cont
        }
    }

    private func recordStepEnter() {
        stepEnteredCount += 1
        stepWaiter?.resume()
        stepWaiter = nil
    }

    private func recordClose() {
        closedCount += 1
        closeWaiter?.resume()
        closeWaiter = nil
    }
}

@Suite("Wave 11 Domain 6: Duplex audio DoS protection, delay alignment, session lifecycle, and ServeConfigFile hardening", .serialized)
struct DuplexAudioSecurityAndSessionTests {
    static func makeWAV(samples: [Float], sampleRate: Int) -> Data {
        let payload = AudioChunk(samples: samples, sampleRate: max(1, sampleRate)).encodePCM16LE()
        let rate = UInt32(max(1, sampleRate))
        let dataBytes = UInt32(payload.count)
        var header: [UInt8] = []
        func put16(_ v: UInt16) {
            header.append(UInt8(truncatingIfNeeded: v))
            header.append(UInt8(truncatingIfNeeded: v >> 8))
        }
        func put32(_ v: UInt32) {
            put16(UInt16(truncatingIfNeeded: v))
            put16(UInt16(truncatingIfNeeded: v >> 16))
        }
        header.append(contentsOf: "RIFF".utf8)
        put32(36 &+ dataBytes)
        header.append(contentsOf: "WAVEfmt ".utf8)
        put32(16)
        put16(1)
        put16(1)
        put32(rate)
        put32(rate &* 2)
        put16(2)
        put16(16)
        header.append(contentsOf: "data".utf8)
        put32(dataBytes)
        var data = Data(header)
        data.append(payload)
        return data
    }

    @Test("Sample-rate=1 WAV and PCM amplification OOM attacks are rejected with HTTP 400 and AudioChunk.resampled stays bounded")
    func sampleRateAmplificationOOMRejected() async throws {
        let badWav = Self.makeWAV(samples: [Float](repeating: 0.1, count: 1_024), sampleRate: 1)
        let badJSON = #"{"audio":"\#(badWav.base64EncodedString())","format":"wav","stream_format":"audio"}"#
        #expect(throws: BasaltError.self) {
            _ = try AudioDuplexController.parseRequest(Data(badJSON.utf8))
        }

        let badPCM = AudioChunk(samples: [Float](repeating: 0.1, count: 512), sampleRate: 1).encodePCM16LE()
        let badPCMJSON = #"{"audio":"\#(badPCM.base64EncodedString())","format":"pcm","sample_rate":1,"stream_format":"audio"}"#
        #expect(throws: BasaltError.self) {
            _ = try AudioDuplexController.parseRequest(Data(badPCMJSON.utf8))
        }

        let highRateJSON = #"{"audio":"\#(badPCM.base64EncodedString())","format":"pcm","sample_rate":500000,"stream_format":"audio"}"#
        #expect(throws: BasaltError.self) {
            _ = try AudioDuplexController.parseRequest(Data(highRateJSON.utf8))
        }

        let unamplified = AudioChunk(samples: [0.25, .nan, .infinity, -0.5], sampleRate: 1).resampled(to: 24_000)
        #expect(unamplified.samples.count == 4)
        #expect(unamplified.samples.allSatisfy { $0.isFinite })

        var chunker = DuplexAudioFrameChunker(sampleRate: 24_000, frameSamples: 1_920)
        #expect(chunker.push([Float](repeating: 0.1, count: 100), sourceRate: 1).isEmpty)
        #expect(chunker.push([Float](repeating: 0.1, count: 100), sourceRate: 500_000).isEmpty)
        #expect(DuplexFrameInput(pcmSamples: [0.1], sampleRate: 1).sampleRate == 8_000)
        #expect(DuplexFrameInput(pcmSamples: [0.1], sampleRate: 999_999).sampleRate == 192_000)
        #expect(throws: BasaltError.self) {
            _ = try WAVEncoder.encodeChecked(samples: [0.1], sampleRate: 1)
        }

        let provider = TrackingDuplexProvider()
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: TelemetryTracker())
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "org/mock-model"))
            .withDuplexSpeech(provider)
        try await Application(router: server.makeRouter()).test(.router) { client in
            let res = try await client.execute(
                uri: "/v1/audio/duplex",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: badJSON)
            ) { r in r.status }
            #expect(res == .badRequest)
        }
        #expect(await provider.startedCount == 0)
    }

    @Test("AudioDuplexController rejects mismatched model, invalid overrides, pcm_24k rate mismatch, and excessive output")
    func controllerValidationAndOutputCap() async throws {
        let validWav = Self.makeWAV(samples: [Float](repeating: 0.1, count: 1_920), sampleRate: 24_000)
        let pcmBytes = AudioChunk(samples: [Float](repeating: 0.1, count: 1_920), sampleRate: 24_000).encodePCM16LE()
        let b64Wav = validWav.base64EncodedString()
        let b64PCM = pcmBytes.base64EncodedString()

        let invalidPayloads = [
            #"{"audio":"\#(b64Wav)","format":"wav","model":"   "}"#,
            #"{"audio":"\#(b64Wav)","format":"wav","vad_override":1.5}"#,
            #"{"audio":"\#(b64Wav)","format":"wav","eot_override":-0.1}"#,
            #"{"audio":"\#(b64PCM)","format":"pcm_24k","sample_rate":16000}"#,
        ]
        for payload in invalidPayloads {
            #expect(throws: BasaltError.self) {
                _ = try AudioDuplexController.parseRequest(Data(payload.utf8))
            }
        }

        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: TelemetryTracker())
        let provider = TrackingDuplexProvider(modelID: "kyutai/moshiko-expected")
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "org/mock-model"))
            .withDuplexSpeech(provider)
        try await Application(router: server.makeRouter()).test(.router) { client in
            let wrongModel = #"{"audio":"\#(b64Wav)","format":"wav","model":"wrong/model","stream_format":"audio"}"#
            let status = try await client.execute(
                uri: "/v1/audio/duplex",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: wrongModel)
            ) { r in r.status }
            #expect(status == .badRequest)
        }
        #expect(await provider.startedCount == 0)

        let hugeProvider = TrackingDuplexProvider(samplesPerFrame: 24_000 * 121)
        let cappedServer = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "org/mock-model"))
            .withDuplexSpeech(hugeProvider)
        try await Application(router: cappedServer.makeRouter()).test(.router) { client in
            let req = #"{"audio":"\#(b64Wav)","format":"wav","stream_format":"audio"}"#
            let status = try await client.execute(
                uri: "/v1/audio/duplex",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: req)
            ) { r in r.status }
            #expect(status == .badRequest)
        }
        #expect(await hugeProvider.closedCount == 1)
    }

    @Test("DuplexDelayState slices 17-element Kyutai delays, aligns semantic+acoustic codebooks to frame f, shifts user codes, and primes with silence instead of 2048")
    func duplexDelayAlignmentAndSilencePriming() async throws {
        let kyutaiDelays = [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1]
        var state = DuplexDelayState(
            numCodebooks: 8,
            numUserCodebooks: 8,
            delays: kyutaiDelays,
            initialTextToken: 1,
            initialAudioToken: 2_048
        )
        #expect(state.agentDelays == [0, 1, 1, 1, 1, 1, 1, 1])
        #expect(state.userDelays == [0, 1, 1, 1, 1, 1, 1, 1])
        #expect(state.maxAgentDelay == 1)
        #expect(DuplexDelayState.defaultCodebookDelays(count: 8) == [0, 1, 1, 1, 1, 1, 1, 1])

        let u1 = state.delayUserCodes([10, 11, 12, 13, 14, 15, 16, 17])
        #expect(u1 == [10, 2_048, 2_048, 2_048, 2_048, 2_048, 2_048, 2_048])
        let u2 = state.delayUserCodes([20, 21, 22, 23, 24, 25, 26, 27])
        #expect(u2 == [20, 11, 12, 13, 14, 15, 16, 17])

        let (step1Codes, _) = state.advance(
            nextText: 5,
            rawAgentCodes: [100, 2_048, 2_048, 2_048, 2_048, 2_048, 2_048, 2_048],
            vadProbability: 0.1,
            semanticEOTProbability: 0.1,
            speakerPosteriors: [],
            frameDurationSeconds: 0.08
        )
        #expect(step1Codes[0] == 2_048)
        #expect(!state.isAudioDecodable(step1Codes))

        let (step2Codes, _) = state.advance(
            nextText: 6,
            rawAgentCodes: [200, 101, 102, 103, 104, 105, 106, 107],
            vadProbability: 0.1,
            semanticEOTProbability: 0.1,
            speakerPosteriors: [],
            frameDurationSeconds: 0.08
        )
        #expect(step2Codes == [100, 101, 102, 103, 104, 105, 106, 107])
        #expect(state.isAudioDecodable(step2Codes))

        let (step3WithPad, _) = state.advance(
            nextText: 7,
            rawAgentCodes: [300, 201, 2_048, 203, 204, 205, 206, 207],
            vadProbability: 0.1,
            semanticEOTProbability: 0.1,
            speakerPosteriors: [],
            frameDurationSeconds: 0.08
        )
        #expect(step3WithPad[0] == 200)
        #expect(!state.isAudioDecodable(step3WithPad))

        let moshi = try #require(try TinyModel.make(.moshi) as? MoshiModel)
        let mimi = MimiStreamingCodec(config: .tinyReal, seed: 826)
        let provider = MoshiDuplexProvider(modelID: "kyutai/moshiko-tiny", moshi: moshi, mimi: mimi)
        let session = try await provider.startSession()
        let first = try await session.step(DuplexFrameInput(pcmSamples: Array(repeating: 0.1, count: 1_920), sampleRate: 24_000))
        #expect(first.pcmSamples.count == 1_920)
        #expect(first.pcmSamples.allSatisfy { $0 == 0 })
        await session.close()
    }
}

extension DuplexAudioSecurityAndSessionTests {
    @Test("SSE stream cancellation closes the duplex session deterministically via withTaskCancellationShield")
    func sseCancellationClosesSession() async throws {
        let provider = TrackingDuplexProvider(blockSteps: true)
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: TelemetryTracker())
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "org/mock-model"))
            .withDuplexSpeech(provider)
        let wav = Self.makeWAV(samples: [Float](repeating: 0.1, count: 1_920), sampleRate: 24_000)
        let sseBody = #"{"audio":"\#(wav.base64EncodedString())","format":"wav","stream_format":"sse"}"#

        let requestTask = Task {
            try await Application(router: server.makeRouter()).test(.router) { client in
                _ = try await client.execute(
                    uri: "/v1/audio/duplex",
                    method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(string: sseBody)
                ) { _ in }
            }
        }
        await provider.waitUntilStepEntered()
        requestTask.cancel()
        _ = await requestTask.result
        await provider.waitUntilClosed()
        #expect(await provider.closedCount == 1)
    }

    @Test("SpeechPipelineDuplexSession serializes concurrent steps, resamples synthesizer audio, and rejects step after close")
    func speechPipelineDuplexReentrancyAndResampling() async throws {
        let synth = GateSpeechSynthesizer(sampleRate: 16_000)
        let session = SpeechPipelineDuplexSession(sampleRate: 24_000, frameSamples: 1_920, synthesizer: synth)
        let pcm = Array(repeating: Float(0.2), count: 1_920)
        _ = try await session.step(DuplexFrameInput(pcmSamples: pcm, vadOverride: 0.9, eotOverride: 0.1))
        _ = try await session.step(DuplexFrameInput(pcmSamples: pcm, vadOverride: 0.9, eotOverride: 0.1))

        let commitTask = Task {
            try await session.step(DuplexFrameInput(pcmSamples: pcm, vadOverride: 0.05, eotOverride: 0.95))
        }
        await synth.waitUntilStarted()

        let concurrentTask = Task {
            try await session.step(DuplexFrameInput(pcmSamples: pcm, vadOverride: 0.1, eotOverride: 0.1))
        }
        await synth.releaseSynthesis()

        let commitOut = try await commitTask.value
        let secondOut = try await concurrentTask.value
        #expect(commitOut.frameIndex == 2)
        #expect(secondOut.frameIndex == 3)
        #expect(commitOut.sampleRate == 24_000)
        #expect(commitOut.pcmSamples.count == 240)

        let closeSynth = GateSpeechSynthesizer(sampleRate: 24_000)
        let closingSession = SpeechPipelineDuplexSession(sampleRate: 24_000, frameSamples: 1_920, synthesizer: closeSynth)
        _ = try await closingSession.step(DuplexFrameInput(pcmSamples: pcm, vadOverride: 0.9, eotOverride: 0.1))
        _ = try await closingSession.step(DuplexFrameInput(pcmSamples: pcm, vadOverride: 0.9, eotOverride: 0.1))
        let inFlight = Task {
            try await closingSession.step(DuplexFrameInput(pcmSamples: pcm, vadOverride: 0.05, eotOverride: 0.95))
        }
        await closeSynth.waitUntilStarted()
        await closingSession.close()
        await closeSynth.releaseSynthesis()
        await #expect(throws: BasaltError.self) {
            _ = try await inFlight.value
        }
    }

    @Test("MoshiDuplexProvider evicts oldest-idle sessions at cap and excludes standalone Mimi safetensors from Moshi shard fallback")
    func moshiProviderEvictionAndShardExclusion() async throws {
        let moshi = try #require(try TinyModel.make(.moshi) as? MoshiModel)
        let mimi = MimiStreamingCodec(config: .tinyReal, seed: 826)
        let provider = MoshiDuplexProvider(modelID: "kyutai/moshiko-cap", moshi: moshi, mimi: mimi)
        await provider.setMaxActiveSessions(2)

        let s1 = try await provider.startSession()
        let s2 = try await provider.startSession()
        #expect(await provider.activeSessionCount == 2)
        _ = try await s1.step(DuplexFrameInput(pcmSamples: Array(repeating: 0, count: 1_920), sampleRate: 24_000))
        let s3 = try await provider.startSession()
        #expect(await provider.activeSessionCount == 2)

        await #expect(throws: BasaltError.self) {
            _ = try await s2.step(DuplexFrameInput(pcmSamples: Array(repeating: 0, count: 1_920), sampleRate: 24_000))
        }
        _ = try await s1.step(DuplexFrameInput(pcmSamples: Array(repeating: 0, count: 1_920), sampleRate: 24_000))
        await s1.close()
        await s3.close()

        let dir = FileManager.default.temporaryDirectory.appending(path: "moshi-shards-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        for name in ["moshi-00001-of-00002.safetensors", "moshi-00002-of-00002.safetensors", "mimi.safetensors", "tokenizer-e351c8d8-checkpoint125.safetensors"] {
            try Data().write(to: dir.appending(component: name))
        }
        let fallback = MoshiDuplexProvider.moshiFallbackShardURLs(in: dir).map(\.lastPathComponent)
        #expect(fallback == ["moshi-00001-of-00002.safetensors", "moshi-00002-of-00002.safetensors"])
    }

    @Test("ServeConfigFile YAML suppresses ~/.basalt/config.json fallback, rejects duplicate --config and conflicting aliases, and wires serve.duplex_model")
    func serveConfigFileYAMLHardeningAndDuplexModel() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "serve-cfg-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let yamlURL = dir.appending(component: "basalt.yaml")
        try "version: 1\ndefaults:\n  serve:\n    port: 9091\n    duplex_model: kyutai/moshiko-mlx-q4\n".write(
            to: yamlURL,
            atomically: true,
            encoding: .utf8
        )

        let expanded = try ServeConfigFile.expand(["serve", "--config", yamlURL.path])
        #expect(expanded.contains(ServeConfigFile.noDefaultConfigFlag))
        let parsed = try ServeCommand.parse(Array(expanded.dropFirst()))
        #expect(parsed.network.noDefaultConfig)
        #expect(parsed.network.configPath == nil)
        #expect(parsed.duplexModel == "kyutai/moshiko-mlx-q4")

        #expect(throws: ServeConfigError.self) {
            _ = try ServeConfigFile.expand(["serve", "--config", yamlURL.path, "--config", yamlURL.path])
        }
        #expect(throws: ServeConfigError.self) {
            _ = try ServeConfigFile.expand(["serve", "--config", yamlURL.path, "--config=/tmp/other.json"])
        }

        let ringConflict = """
            version: 1
            defaults:
              serve:
                experimental_ring_attention: 2
                experimental_ring_kv: 4
            """
        #expect(throws: ServeConfigError.self) {
            _ = try ServeConfigFile.tokens(yaml: ringConflict, file: "basalt.yaml", cli: [])
        }

        let decideConflict = """
            version: 1
            defaults:
              serve:
                pipeline:
                  decide: org/model-a
                decisions:
                  model: org/model-b
            """
        #expect(throws: ServeConfigError.self) {
            _ = try ServeConfigFile.tokens(yaml: decideConflict, file: "basalt.yaml", cli: [])
        }

        let sameAlias = """
            version: 1
            defaults:
              serve:
                experimental_ring_attention: 2
                experimental_ring_kv: 2
            """
        let sameTokens = try ServeConfigFile.tokens(yaml: sameAlias, file: "basalt.yaml", cli: [])
        #expect(sameTokens == ["--experimental-ring-attention=2"])

        #expect(throws: (any Error).self) {
            _ = try ServeCommand.parse(["--duplex-model", "   "])
        }
    }

    @Test("ServeCommand.runServers unloads duplexSpeech provider on startup failure")
    func runServersUnloadsDuplexOnStartupFailure() async throws {
        let provider = TrackingDuplexProvider()
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: TelemetryTracker())
        let launch = ServerLaunch(
            config: try ServerConfig(modelPath: "org/mock-model"),
            startREST: false,
            mcpServer: nil,
            handleSignals: false,
            startup: { throw BasaltError.inferenceError("simulated startup failure") },
            duplexSpeech: provider
        )
        await #expect(throws: (any Error).self) {
            try await ServeCommand.runServers(launch, orchestrator: orchestrator)
        }
        #expect(await provider.unloadCount == 1)
    }
}
