import Foundation
import BasaltCore

public struct DuplexAudioFrameChunker: Sendable, Equatable {
    public let sampleRate: Int
    public let frameSamples: Int
    private var pending: [Float] = []

    public init(sampleRate: Int = SpeechRequest.defaultSampleRate, frameSamples: Int = 1_920) {
        self.sampleRate = min(
            max(AudioChunk.validSampleRateRange.lowerBound, sampleRate),
            AudioChunk.validSampleRateRange.upperBound
        )
        self.frameSamples = max(1, frameSamples)
    }

    public mutating func push(_ samples: [Float], sourceRate: Int) -> [DuplexFrameInput] {
        guard !samples.isEmpty,
              AudioChunk.validSampleRateRange.contains(sourceRate),
              let projected = AudioChunk.projectedSampleCount(inputSamples: samples.count, sourceRate: sourceRate, targetRate: sampleRate),
              projected <= AudioChunk.maxResampledSamples,
              pending.count + projected <= AudioChunk.maxResampledSamples else {
            return []
        }
        let normalized: [Float]
        if sourceRate != sampleRate {
            normalized = AudioChunk(samples: samples, sampleRate: sourceRate).resampled(to: sampleRate).samples
        } else {
            normalized = samples.map { $0.isFinite ? $0 : 0 }
        }
        pending.append(contentsOf: normalized)
        var frames: [DuplexFrameInput] = []
        var offset = 0
        while offset + frameSamples <= pending.count {
            let slice = Array(pending[offset ..< (offset + frameSamples)])
            frames.append(DuplexFrameInput(pcmSamples: slice, sampleRate: sampleRate))
            offset += frameSamples
        }
        if offset > 0 {
            pending.removeFirst(offset)
        }
        return frames
    }

    public mutating func flush() -> DuplexFrameInput? {
        guard !pending.isEmpty else { return nil }
        let padCount = max(0, frameSamples - pending.count)
        let frame = pending + Array(repeating: Float(0), count: padCount)
        pending.removeAll(keepingCapacity: false)
        return DuplexFrameInput(pcmSamples: frame, sampleRate: sampleRate)
    }

    public static func streamFrames(
        from samples: [Float],
        sourceRate: Int,
        targetRate: Int = SpeechRequest.defaultSampleRate,
        frameSamples: Int = 1_920
    ) -> AsyncThrowingStream<DuplexFrameInput, any Error> {
        AsyncThrowingStream { continuation in
            var chunker = DuplexAudioFrameChunker(sampleRate: targetRate, frameSamples: frameSamples)
            for frame in chunker.push(samples, sourceRate: sourceRate) {
                continuation.yield(frame)
            }
            if let tail = chunker.flush() {
                continuation.yield(tail)
            }
            continuation.finish()
        }
    }
}

public actor SpeechPipelineDuplexSession: DuplexSpeechSession {
    public let sampleRate: Int
    public let frameSamples: Int
    private let synthesizer: (any SpeechSynthesizer)?
    private var turnCore: VoiceTurnCore
    private var stepIndex = 0
    private var closed = false
    private var epoch: UInt64 = 0
    private var busy = false
    private var streaming = false
    private var waiters: [(id: UInt64, cont: CheckedContinuation<Void, any Error>)] = []
    private var nextWaiterID: UInt64 = 1

    public init(
        sampleRate: Int = SpeechRequest.defaultSampleRate,
        frameSamples: Int = 1_920,
        synthesizer: (any SpeechSynthesizer)? = nil,
        turnConfig: VoiceTurnConfig = VoiceTurnConfig()
    ) {
        self.sampleRate = min(
            max(AudioChunk.validSampleRateRange.lowerBound, sampleRate),
            AudioChunk.validSampleRateRange.upperBound
        )
        self.frameSamples = max(1, frameSamples)
        self.synthesizer = synthesizer
        self.turnCore = VoiceTurnCore(config: turnConfig)
    }

    public func step(_ input: DuplexFrameInput) async throws(BasaltError) -> DuplexFrameOutput {
        guard !closed else { throw .modelNotLoaded }
        try await acquireTurn()
        defer { releaseTurn() }
        guard !closed else { throw .modelNotLoaded }

        let callEpoch = epoch
        let frameIndex = stepIndex
        let started = ContinuousClock.now
        let vad = input.vadOverride ?? SileroVADScorer.score(input.pcmSamples, sampleRate: input.sampleRate)
        let eot = input.eotOverride ?? (vad < turnCore.config.vadSpeechThreshold ? 0.85 : 0.1)
        let duration = Double(max(1, input.pcmSamples.count)) / Double(max(1, input.sampleRate))
        let decision = turnCore.step(
            vadProbability: vad,
            semanticEOTProbability: eot,
            speakerPosteriors: input.speakerPosteriors,
            frameDurationSeconds: duration
        )
        stepIndex += 1
        let outputSamples = try await synthesizeCommitAudio(decision: decision, callEpoch: callEpoch)
        guard !closed, callEpoch == epoch else { throw .modelNotLoaded }
        let elapsed = started.duration(to: .now)
        let ms = Double(elapsed.components.seconds) * 1_000.0 + Double(elapsed.components.attoseconds) / 1e15
        return DuplexFrameOutput(
            frameIndex: frameIndex,
            turnDecision: decision,
            pcmSamples: outputSamples,
            sampleRate: sampleRate,
            frameLatencyMs: ms
        )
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
        stepIndex = 0
        turnCore.resetSession()
    }

    public func close() async {
        guard !closed else { return }
        closed = true
        streaming = false
        epoch &+= 1
        turnCore.resetSession()
        let pending = waiters
        waiters.removeAll()
        for (_, cont) in pending {
            cont.resume(throwing: BasaltError.modelNotLoaded)
        }
    }
}

extension SpeechPipelineDuplexSession {
    private func synthesizeCommitAudio(decision: TurnDecision, callEpoch: UInt64) async throws(BasaltError) -> [Float] {
        guard case .commitTurn = decision, let synthesizer else { return [] }
        let req = try SpeechRequest(model: ComposeSpec.appleSpeech, input: "OK", voice: "alloy")
        let stream = try await synthesizer.synthesize(req)
        guard !closed, callEpoch == epoch else { throw .modelNotLoaded }
        var outputSamples: [Float] = []
        do {
            for try await chunk in stream {
                guard !closed, callEpoch == epoch else { throw BasaltError.modelNotLoaded }
                let aligned = chunk.sampleRate == sampleRate ? chunk.samples : chunk.resampled(to: sampleRate).samples
                outputSamples.append(contentsOf: aligned)
            }
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .inferenceError(error.localizedDescription)
        }
        return outputSamples
    }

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
