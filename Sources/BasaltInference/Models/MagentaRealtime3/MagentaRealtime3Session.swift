import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

struct MagentaRealtime3DummyTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        throw MLXLMCommon.TokenizerError.missingChatTemplate
    }
}

struct MagentaRealtime3InputProcessor: UserInputProcessor {
    func prepare(input: UserInput) throws -> LMInput {
        throw BasaltError.invalidRequestStructure(
            details: "magenta_realtime_3 is an audio-to-audio music generation model; use the audio accompaniment session"
        )
    }
}

package enum MagentaRealtime3Loader {
    package static func isMagentaRealtime3Directory(_ directory: URL) -> Bool {
        if let cfg = ModelCache.config(at: directory),
           let rawType = cfg["model_type"] as? String,
           MagentaRealtime3Model.supportedModelTypes.contains(rawType.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()) {
            return true
        }
        return MagentaRealtime3Configuration.isUpstreamCheckpointDirectory(directory)
    }

    package static func loadContainer(from directory: URL) async throws -> ModelContainer? {
        guard isMagentaRealtime3Directory(directory) else { return nil }
        let config = try MagentaRealtime3Configuration.load(from: directory)
        let model = MagentaRealtime3Model(config)
        let shards = resolveWeightFiles(in: directory)
        guard !shards.isEmpty else {
            throw BasaltError.weightsCorrupted(path: directory.path, reason: "no .safetensors shards found for magenta_realtime_3")
        }
        try installQuantizationIfPresent(in: directory, model: model, shards: shards)
        var merged: [String: MLXArray] = [:]
        for shard in shards {
            let arrays = try MLX.loadArrays(url: shard)
            for (key, value) in arrays {
                merged[key] = value
            }
        }
        let sanitized = model.sanitize(weights: merged)
        model.update(parameters: ModuleParameters.unflattened(sanitized))
        try model.prepare()
        eval(model)
        let context = ModelContext(
            configuration: ModelConfiguration(directory: directory),
            model: model,
            processor: MagentaRealtime3InputProcessor(),
            tokenizer: MagentaRealtime3DummyTokenizer()
        )
        return ModelContainer(context: context)
    }

    package static func resolveWeightDirectory(in directory: URL) -> URL {
        if !safetensorsFiles(in: directory).isEmpty { return directory }
        let checkpoints = directory.appending(component: "checkpoints")
        if !safetensorsFiles(in: checkpoints).isEmpty { return checkpoints }
        return directory
    }

    static func resolveWeightFiles(in directory: URL) -> [URL] {
        let rootShards = safetensorsFiles(in: directory)
        if !rootShards.isEmpty { return rootShards }
        let checkpointShards = safetensorsFiles(in: directory.appending(component: "checkpoints"))
        if !checkpointShards.isEmpty { return checkpointShards }
        let encoderSidecar = directory.appending(path: "resources/spectrostream/encoder.safetensors")
        if FileManager.default.fileExists(atPath: encoderSidecar.path) {
            return [encoderSidecar]
        }
        return []
    }

    static func safetensorsFiles(in directory: URL) -> [URL] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        return names
            .filter { $0.hasSuffix(".safetensors") && !$0.hasPrefix(".") }
            .sorted()
            .map { directory.appending(component: $0) }
    }

    private static func installQuantizationIfPresent(
        in directory: URL,
        model: MagentaRealtime3Model,
        shards: [URL]
    ) throws {
        if let manifest = try MACaQNativeLoader.manifest(in: directory) {
            try MACaQNativeLoader.install(manifest.modules, in: model)
            return
        }
        let cfgURL = directory.appending(component: "config.json")
        guard let data = try? Data(contentsOf: cfgURL),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              json["quantization"] != nil || json["quantization_config"] != nil,
              let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: data),
              let perLayer = base.perLayerQuantization else {
            return
        }
        var scaleKeys: Set<String> = []
        for shard in shards {
            let resolved = shard.resolvingSymlinksInPath()
            let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
            if case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size) {
                scaleKeys.formUnion(header.tensors.keys.filter { $0.hasSuffix(".scales") })
            }
        }
        try MACaQNativeLoader.installUntouchedQuantized(perLayer: perLayer, scaleKeys: scaleKeys, in: model)
    }
}

public actor MagentaRealtime3DuplexProvider: DuplexSpeechProvider {
    private struct SessionEntry {
        var state: MagentaRealtime3StreamingState
        var styleTokens: [Int32]
        var role: MagentaRealtime3Role?
        var guidance: MagentaRealtime3GuidanceConfig
        var frameIndex: Int
        var epoch: UInt64
    }

    public nonisolated let modelID: String
    public nonisolated let sampleRate: Int
    public nonisolated let frameSamples: Int
    private var model: MagentaRealtime3Model?
    private let sampling: MagentaRealtime3Sampling
    private var sessions: [UInt64: SessionEntry] = [:]
    private var nextSessionID: UInt64 = 1
    private var providerEpoch: UInt64 = 0

    public init(
        modelID: String = "google/magenta-realtime-3",
        model: sending MagentaRealtime3Model,
        sampling: MagentaRealtime3Sampling = .recommendedA2A
    ) {
        self.modelID = modelID
        self.sampleRate = model.configuration.audio.sampleRate
        self.frameSamples = model.configuration.audio.frameSamples
        self.model = model
        self.sampling = sampling
    }

    public var info: DuplexSpeechModelInfo {
        DuplexSpeechModelInfo(
            modelID: modelID,
            sampleRate: sampleRate,
            frameSamples: frameSamples,
            frameStrideMs: Double(frameSamples) / Double(max(1, sampleRate)) * 1_000.0,
            available: model != nil
        )
    }

    public func startSession() async throws(BasaltError) -> any DuplexSpeechSession {
        guard let model else { throw .modelNotLoaded }
        let id = nextSessionID
        nextSessionID &+= 1
        sessions[id] = SessionEntry(
            state: model.newStreamingState(batchSize: 1),
            styleTokens: [],
            role: .other,
            guidance: .recommended,
            frameIndex: 0,
            epoch: providerEpoch
        )
        return MagentaRealtime3DuplexSession(
            sessionID: id,
            provider: self,
            sampleRate: sampleRate,
            frameSamples: frameSamples
        )
    }

    public func unload() async {
        providerEpoch &+= 1
        sessions.removeAll()
        model = nil
        Memory.clearCache()
    }

    fileprivate func executeStep(sessionID: UInt64, input: DuplexFrameInput) throws(BasaltError) -> DuplexFrameOutput {
        guard let model, var entry = sessions[sessionID], entry.epoch == providerEpoch else {
            throw .modelNotLoaded
        }
        let started = ContinuousClock.now
        var chunker = MagentaRealtime3AudioChunker(config: model.configuration.audio)
        let frames = try chunker.push(samples: input.pcmSamples, sourceRate: input.sampleRate, interleavedChannels: 1)
        let framePCM = frames.first ?? chunker.flush() ?? Array(repeating: Float(0), count: frameSamples * model.configuration.audio.channels)
        let inCodes = model.encodeAudioFrame(framePCM)
        let condFrame = MagentaRealtime3ConditioningFrame(
            styleTokens: entry.styleTokens,
            inputAudioTokens: inCodes,
            role: entry.role,
            guidance: entry.guidance
        )
        let condArr = MLXArray(condFrame.encodedChannels(config: model.configuration))
            .reshaped(1, 1, model.configuration.totalInputChannels)
        let stepOut = model.stepFrame(conditioningTokens: condArr, state: entry.state, sampling: sampling)
        eval(stepOut.codebookCodes)
        let outCodes = stepOut.codebookCodes.reshaped(-1).asArray(Int32.self)
        let outPCM = model.decodeAudioFrame(outCodes)
        let idx = entry.frameIndex
        entry.frameIndex += 1
        sessions[sessionID] = entry
        let elapsed = started.duration(to: .now)
        let ms = Double(elapsed.components.seconds) * 1_000.0 + Double(elapsed.components.attoseconds) / 1e15
        var output = DuplexFrameOutput(
            frameIndex: idx,
            turnDecision: .listening,
            pcmSamples: outPCM,
            sampleRate: sampleRate,
            frameLatencyMs: ms
        )
        output.userAudioCodes = inCodes
        output.agentAudioCodes = outCodes
        return output
    }

    fileprivate func resetSession(sessionID: UInt64) throws(BasaltError) {
        guard let model, var entry = sessions[sessionID], entry.epoch == providerEpoch else {
            throw .modelNotLoaded
        }
        entry.state = model.newStreamingState(batchSize: 1)
        entry.frameIndex = 0
        sessions[sessionID] = entry
    }

    fileprivate func closeSession(sessionID: UInt64) {
        sessions.removeValue(forKey: sessionID)
    }
}

public actor MagentaRealtime3DuplexSession: DuplexSpeechSession {
    public nonisolated let sampleRate: Int
    public nonisolated let frameSamples: Int
    private let sessionID: UInt64
    private let provider: MagentaRealtime3DuplexProvider
    private var closed = false

    init(sessionID: UInt64, provider: MagentaRealtime3DuplexProvider, sampleRate: Int, frameSamples: Int) {
        self.sessionID = sessionID
        self.provider = provider
        self.sampleRate = sampleRate
        self.frameSamples = frameSamples
    }

    public func step(_ input: DuplexFrameInput) async throws(BasaltError) -> DuplexFrameOutput {
        guard !closed else { throw .modelNotLoaded }
        return try await provider.executeStep(sessionID: sessionID, input: input)
    }

    public func stream(
        _ input: AsyncThrowingStream<DuplexFrameInput, any Error>
    ) -> AsyncThrowingStream<DuplexFrameOutput, any Error> {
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

    public func reset() async throws(BasaltError) {
        guard !closed else { throw .modelNotLoaded }
        try await provider.resetSession(sessionID: sessionID)
    }

    public func close() async {
        guard !closed else { return }
        closed = true
        await provider.closeSession(sessionID: sessionID)
    }
}
