import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Tokenizers
import BasaltCore

public actor MoshiDuplexProvider: DuplexSpeechProvider {
    public static let defaultMaxActiveSessions = 8

    private struct SessionBuffers {
        var temporalCache: [KVCache]
        var encodeState: MimiStreamingState
        var decodeState: MimiStreamingState
        var core: DuplexDelayState
        var epoch: UInt64
        var lastAccessSequence: UInt64
    }

    public nonisolated let modelID: String
    public nonisolated let sampleRate: Int
    public nonisolated let frameSamples: Int
    public nonisolated let loadedTensorCount: Int

    private var moshi: MoshiModel?
    private var mimi: MimiStreamingCodec?
    private let sampling: MoshiStepSampling
    private let turnConfig: VoiceTurnConfig
    private var maxActiveSessions: Int
    private let tokenizer: (any Tokenizers.Tokenizer)?
    private let textDecoder: (@Sendable (Int32) -> String?)?
    private var sessions: [UInt64: SessionBuffers] = [:]
    private var nextSessionID: UInt64 = 1
    private var accessCounter: UInt64 = 0
    private var providerEpoch: UInt64 = 0

    public var activeSessionCount: Int { sessions.count }

    public init(
        modelID: String = "kyutai/moshiko-mlx-q4",
        moshi: sending MoshiModel,
        mimi: sending MimiStreamingCodec,
        sampling: MoshiStepSampling = .greedy,
        turnConfig: VoiceTurnConfig = VoiceTurnConfig(),
        textDecoder: (@Sendable (Int32) -> String?)? = nil
    ) {
        self.modelID = modelID
        self.sampleRate = mimi.config.sampleRate
        self.frameSamples = mimi.config.frameSamples
        self.loadedTensorCount = mimi.loadedTensorCount
        self.moshi = moshi
        self.mimi = mimi
        self.sampling = sampling
        self.turnConfig = turnConfig
        self.maxActiveSessions = Self.defaultMaxActiveSessions
        self.tokenizer = nil
        self.textDecoder = textDecoder
    }

    public func setMaxActiveSessions(_ limit: Int) {
        maxActiveSessions = max(1, limit)
    }

    public init(
        directory: URL,
        modelID: String? = nil,
        sampling: MoshiStepSampling = .greedy,
        turnConfig: VoiceTurnConfig = VoiceTurnConfig(),
        maxActiveSessions: Int = MoshiDuplexProvider.defaultMaxActiveSessions
    ) async throws(BasaltError) {
        let resolvedID = modelID ?? directory.lastPathComponent
        let (builtMoshi, builtMimi, tensorCount) = try Self.loadModels(from: directory)
        let loadedTokenizer = try? await AutoTokenizer.from(modelFolder: directory)
        self.modelID = resolvedID
        self.sampleRate = builtMimi.config.sampleRate
        self.frameSamples = builtMimi.config.frameSamples
        self.loadedTensorCount = tensorCount
        self.moshi = builtMoshi
        self.mimi = builtMimi
        self.sampling = sampling
        self.turnConfig = turnConfig
        self.maxActiveSessions = max(1, maxActiveSessions)
        self.tokenizer = loadedTokenizer
        self.textDecoder = nil
    }

    public var info: DuplexSpeechModelInfo {
        DuplexSpeechModelInfo(
            modelID: modelID,
            sampleRate: sampleRate,
            frameSamples: frameSamples,
            frameStrideMs: Double(frameSamples) / Double(max(1, sampleRate)) * 1_000.0,
            available: moshi != nil && mimi != nil
        )
    }

    public func startSession() async throws(BasaltError) -> any DuplexSpeechSession {
        guard let moshi, let mimi else { throw .modelNotLoaded }
        evictIdleSessionsIfNeeded()
        let id = nextSessionID
        nextSessionID &+= 1
        let buffers = try Self.makeSessionBuffers(
            moshi: moshi,
            mimi: mimi,
            turnConfig: turnConfig,
            epoch: providerEpoch,
            accessSequence: nextAccessSequence()
        )
        sessions[id] = buffers
        return MoshiDuplexSession(
            sessionID: id,
            provider: self,
            sampleRate: mimi.config.sampleRate,
            frameSamples: mimi.config.frameSamples
        )
    }

    public func unload() {
        providerEpoch &+= 1
        sessions.removeAll()
        moshi = nil
        mimi = nil
        Memory.clearCache()
    }

    fileprivate func executeStep(sessionID: UInt64, input: DuplexFrameInput) throws(BasaltError) -> DuplexFrameOutput {
        guard let mimi, var session = sessions[sessionID] else {
            throw .modelNotLoaded
        }
        guard session.epoch == providerEpoch else { throw .modelNotLoaded }
        let started = ContinuousClock.now
        let framePCM = Self.normalizePCM(
            input.pcmSamples,
            sourceRate: input.sampleRate,
            targetRate: mimi.config.sampleRate,
            frameSamples: mimi.config.frameSamples
        )
        do throws(BasaltError) {
            let output = try runStepComputation(session: &session, framePCM: framePCM, input: input, started: started)
            guard session.epoch == providerEpoch, sessions[sessionID] != nil else { throw .modelNotLoaded }
            session.lastAccessSequence = nextAccessSequence()
            sessions[sessionID] = session
            return output
        } catch {
            sessions.removeValue(forKey: sessionID)
            Memory.clearCache()
            throw error
        }
    }

    fileprivate func resetSession(sessionID: UInt64) throws(BasaltError) {
        guard let moshi, let mimi, var session = sessions[sessionID] else {
            throw .modelNotLoaded
        }
        guard session.epoch == providerEpoch else { throw .modelNotLoaded }
        let freshCache: [KVCache]
        do {
            freshCache = try moshi.newCache(parameters: nil)
        } catch {
            sessions.removeValue(forKey: sessionID)
            Memory.clearCache()
            throw .inferenceHardwareFailure(reason: "moshi: failed to reset KV cache: \(error.localizedDescription)")
        }
        session.temporalCache = freshCache
        session.encodeState = mimi.newStreamingState()
        session.decodeState = mimi.newStreamingState()
        session.core.reset(
            initialTextToken: Int32(moshi.configuration.textStartId),
            initialAudioToken: Int32(moshi.configuration.audioPaddingId)
        )
        session.lastAccessSequence = nextAccessSequence()
        sessions[sessionID] = session
    }

    fileprivate func closeSession(sessionID: UInt64) {
        guard sessions.removeValue(forKey: sessionID) != nil else { return }
        Memory.clearCache()
    }
}

extension MoshiDuplexProvider {
    private func nextAccessSequence() -> UInt64 {
        accessCounter &+= 1
        return accessCounter
    }

    private func evictIdleSessionsIfNeeded() {
        var evicted = false
        while sessions.count >= maxActiveSessions {
            guard let oldest = sessions.min(by: { lhs, rhs in
                lhs.value.lastAccessSequence != rhs.value.lastAccessSequence
                    ? lhs.value.lastAccessSequence < rhs.value.lastAccessSequence
                    : lhs.key < rhs.key
            }) else { break }
            sessions.removeValue(forKey: oldest.key)
            evicted = true
        }
        if evicted {
            Memory.clearCache()
        }
    }

    private func runStepComputation(
        session: inout SessionBuffers,
        framePCM: [Float],
        input: DuplexFrameInput,
        started: ContinuousClock.Instant
    ) throws(BasaltError) -> DuplexFrameOutput {
        guard let moshi, let mimi else { throw .modelNotLoaded }
        let userCodes: [Int32]
        let nextText: Int32
        let rawAgent: [Int32]
        do {
            let encoded = try withError {
                mimi.encodeStreaming(framePCM, state: &session.encodeState).first
            }
            userCodes = encoded ?? Array(repeating: Int32(moshi.configuration.audioPaddingId), count: mimi.config.numCodebooks)
            let delayedUserCodes = session.core.delayUserCodes(userCodes)
            let stepResult = try withError {
                let result = moshi.stepFrame(
                    textToken: MLXArray([session.core.prevTextToken]),
                    agentAudioCodes: MLXArray(session.core.prevAgentCodes).reshaped(1, -1),
                    userAudioCodes: MLXArray(delayedUserCodes).reshaped(1, -1),
                    cache: session.temporalCache,
                    sampling: sampling
                )
                try checkedEval(result.textToken, result.agentAudioCodes)
                return result
            }
            nextText = stepResult.textToken.reshaped(-1).item(Int32.self)
            rawAgent = stepResult.agentAudioCodes.reshaped(-1).asArray(Int32.self)
        } catch {
            throw .inferenceHardwareFailure(reason: "moshi: step evaluation failed: \(error.localizedDescription)")
        }

        let vad = input.vadOverride ?? SileroVADScorer.score(framePCM, sampleRate: mimi.config.sampleRate)
        let eot = input.eotOverride ?? (vad < turnConfig.vadSpeechThreshold ? 0.8 : 0.1)
        let (delayedAgent, decision) = session.core.advance(
            nextText: nextText,
            rawAgentCodes: rawAgent,
            vadProbability: vad,
            semanticEOTProbability: eot,
            speakerPosteriors: input.speakerPosteriors,
            frameDurationSeconds: Double(framePCM.count) / Double(mimi.config.sampleRate)
        )
        let outPCM = try decodeAgentFrame(mimi: mimi, session: &session, delayedAgent: delayedAgent)
        let elapsed = started.duration(to: .now)
        let ms = Double(elapsed.components.seconds) * 1_000.0 + Double(elapsed.components.attoseconds) / 1e15
        var output = DuplexFrameOutput(
            frameIndex: session.core.stepIndex - 1,
            turnDecision: decision,
            pcmSamples: outPCM,
            sampleRate: mimi.config.sampleRate,
            frameLatencyMs: ms
        )
        let padId = Int32(moshi.configuration.textPaddingId)
        output.textToken = nextText
        output.textPiece = nextText == padId ? nil : decodeTextToken(nextText)
        output.userAudioCodes = userCodes
        output.agentAudioCodes = delayedAgent
        return output
    }

    private func decodeAgentFrame(
        mimi: MimiStreamingCodec,
        session: inout SessionBuffers,
        delayedAgent: [Int32]
    ) throws(BasaltError) -> [Float] {
        guard session.core.isAudioDecodable(delayedAgent) else {
            return Array(repeating: Float(0), count: mimi.config.frameSamples)
        }
        do {
            return try withError {
                mimi.decodeStreaming([delayedAgent], state: &session.decodeState, expectedSamples: mimi.config.frameSamples)
            }
        } catch {
            throw .inferenceHardwareFailure(reason: "moshi: mimi decode failed: \(error.localizedDescription)")
        }
    }

    private func decodeTextToken(_ token: Int32) -> String? {
        if let custom = textDecoder?(token) {
            return custom
        }
        guard let tokenizer else { return nil }
        let decoded = tokenizer.decode(tokens: [Int(token)])
        return decoded.isEmpty ? nil : decoded
    }
}

extension MoshiDuplexProvider {
    package static func isStandaloneMimiFilename(_ filename: String) -> Bool {
        let lower = filename.lowercased()
        return lower == "mimi.safetensors" || (lower.hasPrefix("tokenizer-") && lower.hasSuffix(".safetensors"))
    }

    package static func moshiFallbackShardURLs(in directory: URL) -> [URL] {
        let entries = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        return entries
            .filter {
                $0.pathExtension.lowercased() == "safetensors"
                    && TTSStrictWeightLoader.isRegularFile($0)
                    && !isStandaloneMimiFilename($0.lastPathComponent)
            }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    private static func makeSessionBuffers(
        moshi: MoshiModel,
        mimi: MimiStreamingCodec,
        turnConfig: VoiceTurnConfig,
        epoch: UInt64,
        accessSequence: UInt64
    ) throws(BasaltError) -> SessionBuffers {
        let cache: [KVCache]
        do {
            cache = try moshi.newCache(parameters: nil)
        } catch {
            throw .inferenceHardwareFailure(reason: "moshi: failed to initialize KV cache: \(error.localizedDescription)")
        }
        let core = DuplexDelayState(
            numCodebooks: moshi.configuration.numAgentCodebooks,
            numUserCodebooks: moshi.configuration.numUserCodebooks,
            delays: moshi.configuration.delays,
            initialTextToken: Int32(moshi.configuration.textStartId),
            initialAudioToken: Int32(moshi.configuration.audioPaddingId),
            turnConfig: turnConfig
        )
        return SessionBuffers(
            temporalCache: cache,
            encodeState: mimi.newStreamingState(),
            decodeState: mimi.newStreamingState(),
            core: core,
            epoch: epoch,
            lastAccessSequence: accessSequence
        )
    }

    private static func normalizePCM(_ samples: [Float], sourceRate: Int, targetRate: Int, frameSamples: Int) -> [Float] {
        let canResample = AudioChunk.validSampleRateRange.contains(sourceRate)
            && AudioChunk.validSampleRateRange.contains(targetRate)
            && sourceRate != targetRate
            && !samples.isEmpty
        let resampled = canResample
            ? AudioChunk(samples: samples, sampleRate: sourceRate).resampled(to: targetRate).samples
            : samples.map { $0.isFinite ? $0 : 0 }
        if resampled.count >= frameSamples {
            return Array(resampled.prefix(frameSamples))
        }
        return resampled + Array(repeating: Float(0), count: frameSamples - resampled.count)
    }

    private static func loadMoshiTensors(in directory: URL) throws(BasaltError) -> (tensors: [String: MLXArray], sourcePath: String) {
        let indexURL = directory.appending(component: "model.safetensors.index.json")
        if TTSStrictWeightLoader.isRegularFile(indexURL) {
            let tensors = try TTSStrictWeightLoader.loadShardedIndex(at: indexURL, in: directory, family: "moshi")
            return (tensors, indexURL.path)
        }
        for name in ["moshi.safetensors", "model.safetensors"] {
            let candidate = directory.appending(component: name)
            if TTSStrictWeightLoader.isRegularFile(candidate) {
                let tensors = try TTSStrictWeightLoader.loadSafetensors(at: candidate, family: "moshi")
                return (tensors, candidate.path)
            }
        }
        let shards = moshiFallbackShardURLs(in: directory)
        if !shards.isEmpty {
            let tensors = try TTSStrictWeightLoader.mergeSafetensors(files: shards, family: "moshi", sourcePath: directory.path)
            return (tensors, directory.path)
        }
        throw .weightsCorrupted(
            path: directory.path,
            reason: "moshi: missing safetensors checkpoint (refusing random initialization)"
        )
    }

    private static func loadModels(from directory: URL) throws(BasaltError) -> (MoshiModel, MimiStreamingCodec, Int) {
        let configURL = directory.appending(component: "config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "moshi: missing config.json")
        }
        let moshiConfig: MoshiConfiguration
        do {
            let data = try Data(contentsOf: configURL)
            moshiConfig = try JSONDecoder.json5().decode(MoshiConfiguration.self, from: data).validated(path: configURL.path)
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "moshi: invalid config.json: \(error.localizedDescription)")
        }
        let baseMimi: MimiCodecConfig = if let embedded = moshiConfig.mimiConfig { embedded } else { try MimiCodecConfig.from(directory: directory) }
        let mimiConfig = try baseMimi.validated(path: directory.path)
        let moshi = MoshiModel(moshiConfig)
        let mimi = MimiStreamingCodec(config: mimiConfig, seed: 575)
        let (raw, sourcePath) = try loadMoshiTensors(in: directory)
        let sanitizedMoshi = moshi.sanitize(weights: raw)
        let expectedMoshi = Dictionary(uniqueKeysWithValues: moshi.parameters().flattened())
        try TTSStrictWeightLoader.applyStrictUpdates(
            expected: expectedMoshi,
            mapped: sanitizedMoshi,
            into: moshi,
            family: "moshi",
            path: sourcePath
        )
        let mimiReport = try loadMimiFromDirectoryOrCombined(raw: raw, directory: directory, sourcePath: sourcePath, into: mimi)
        return (moshi, mimi, expectedMoshi.count + mimiReport.modelParameterCount)
    }

    private static func loadMimiFromDirectoryOrCombined(
        raw: [String: MLXArray],
        directory: URL,
        sourcePath: String,
        into mimi: MimiStreamingCodec
    ) throws(BasaltError) -> MimiWeightLoader.StrictLoadReport {
        if raw.keys.contains(where: { $0.hasPrefix("mimi.") }) {
            return try MimiWeightLoader.applyStrictDictionary(raw, path: sourcePath, into: mimi)
        }
        let standaloneCandidates = ["mimi.safetensors", "tokenizer-e351c8d8-checkpoint125.safetensors"]
        for file in standaloneCandidates {
            let url = directory.appending(component: file)
            if TTSStrictWeightLoader.isRegularFile(url) {
                return try MimiWeightLoader.loadStrict(from: url, into: mimi)
            }
        }
        let entries = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        if let tokenizerMimi = entries
            .filter({ isStandaloneMimiFilename($0.lastPathComponent) && TTSStrictWeightLoader.isRegularFile($0) })
            .sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            .first {
            return try MimiWeightLoader.loadStrict(from: tokenizerMimi, into: mimi)
        }
        throw .weightsCorrupted(
            path: directory.path,
            reason: "moshi: missing mimi codec weights (expected mimi.* tensors or mimi.safetensors)"
        )
    }
}

public actor MoshiDuplexSession: DuplexSpeechSession {
    private let sessionID: UInt64
    private let provider: MoshiDuplexProvider
    public let sampleRate: Int
    public let frameSamples: Int
    private var closed = false
    private var epoch: UInt64 = 0
    private var busy = false
    private var streaming = false
    private var waiters: [(id: UInt64, cont: CheckedContinuation<Void, any Error>)] = []
    private var nextWaiterID: UInt64 = 1

    init(sessionID: UInt64, provider: MoshiDuplexProvider, sampleRate: Int, frameSamples: Int) {
        self.sessionID = sessionID
        self.provider = provider
        self.sampleRate = sampleRate
        self.frameSamples = frameSamples
    }

    public func step(_ input: DuplexFrameInput) async throws(BasaltError) -> DuplexFrameOutput {
        guard !closed else { throw .modelNotLoaded }
        try await acquireTurn()
        defer { releaseTurn() }
        guard !closed else { throw .modelNotLoaded }
        let callEpoch = epoch
        let output = try await provider.executeStep(sessionID: sessionID, input: input)
        guard !closed, callEpoch == epoch else { throw .modelNotLoaded }
        return output
    }

    public func stream(
        _ input: AsyncThrowingStream<DuplexFrameInput, any Error>
    ) -> AsyncThrowingStream<DuplexFrameOutput, any Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                var ownsStream = false
                defer {
                    if ownsStream {
                        await withTaskCancellationShield {
                            await close()
                        }
                    }
                }
                do {
                    try beginStream()
                    ownsStream = true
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
        epoch &+= 1
        try await acquireTurn()
        defer { releaseTurn() }
        guard !closed else { throw .modelNotLoaded }
        try await provider.resetSession(sessionID: sessionID)
    }

    public func close() async {
        guard !closed else { return }
        closed = true
        streaming = false
        epoch &+= 1
        let pending = waiters
        waiters.removeAll()
        for (_, cont) in pending {
            cont.resume(throwing: BasaltError.modelNotLoaded)
        }
        await withTaskCancellationShield {
            await provider.closeSession(sessionID: sessionID)
        }
    }
}

extension MoshiDuplexSession {
    private func beginStream() throws(BasaltError) {
        guard !closed else { throw .modelNotLoaded }
        guard !streaming else { throw .serverBusy(retryAfterSeconds: 1) }
        streaming = true
    }

    private func acquireTurn() async throws(BasaltError) {
        if !busy {
            busy = true
            return
        }
        let id = nextWaiterID
        nextWaiterID &+= 1
        do {
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, any Error>) in
                    if closed {
                        cont.resume(throwing: BasaltError.modelNotLoaded)
                    } else if !busy {
                        busy = true
                        cont.resume()
                    } else {
                        waiters.append((id, cont))
                    }
                }
            } onCancel: {
                Task { await cancelWaiter(id: id) }
            }
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .inferenceError(error.localizedDescription)
        }
    }

    private func cancelWaiter(id: UInt64) {
        if let idx = waiters.firstIndex(where: { $0.id == id }) {
            let (_, cont) = waiters.remove(at: idx)
            cont.resume(throwing: CancellationError())
        }
    }

    private func releaseTurn() {
        while !waiters.isEmpty {
            let (_, cont) = waiters.removeFirst()
            if closed {
                cont.resume(throwing: BasaltError.modelNotLoaded)
            } else {
                cont.resume()
                return
            }
        }
        busy = false
    }
}
