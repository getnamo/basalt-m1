import Foundation

public struct DuplexFrameInput: Sendable, Codable, Equatable {
    public var pcmSamples: [Float]
    public var sampleRate: Int
    public var vadOverride: Float?
    public var eotOverride: Float?
    public var speakerPosteriors: [Float]

    public init(
        pcmSamples: [Float],
        sampleRate: Int = SpeechRequest.defaultSampleRate,
        vadOverride: Float? = nil,
        eotOverride: Float? = nil,
        speakerPosteriors: [Float] = []
    ) {
        self.pcmSamples = pcmSamples
        self.sampleRate = min(
            max(AudioChunk.validSampleRateRange.lowerBound, sampleRate),
            AudioChunk.validSampleRateRange.upperBound
        )
        self.vadOverride = vadOverride
        self.eotOverride = eotOverride
        self.speakerPosteriors = speakerPosteriors
    }
}

public struct DuplexFrameOutput: Sendable, Codable, Equatable {
    public let frameIndex: Int
    public var textToken: Int32?
    public var textPiece: String?
    public let turnDecision: TurnDecision
    public var userAudioCodes: [Int32]
    public var agentAudioCodes: [Int32]
    public var pcmSamples: [Float]
    public let sampleRate: Int
    public let frameLatencyMs: Double

    public init(
        frameIndex: Int,
        turnDecision: TurnDecision,
        pcmSamples: [Float],
        sampleRate: Int,
        frameLatencyMs: Double
    ) {
        self.frameIndex = frameIndex
        self.textToken = nil
        self.textPiece = nil
        self.turnDecision = turnDecision
        self.userAudioCodes = []
        self.agentAudioCodes = []
        self.pcmSamples = pcmSamples
        self.sampleRate = sampleRate
        self.frameLatencyMs = frameLatencyMs
    }
}

public struct DuplexSpeechModelInfo: Sendable, Codable, Equatable {
    public var modelID: String
    public var sampleRate: Int
    public var frameSamples: Int
    public var frameStrideMs: Double
    public var available: Bool

    public init(
        modelID: String,
        sampleRate: Int,
        frameSamples: Int,
        frameStrideMs: Double,
        available: Bool = true
    ) {
        self.modelID = modelID
        self.sampleRate = sampleRate
        self.frameSamples = frameSamples
        self.frameStrideMs = frameStrideMs
        self.available = available
    }

    enum CodingKeys: String, CodingKey {
        case modelID = "model_id"
        case sampleRate = "sample_rate"
        case frameSamples = "frame_samples"
        case frameStrideMs = "frame_stride_ms"
        case available
    }
}

public struct DuplexDelayState: Sendable, Equatable {
    public private(set) var stepIndex: Int = 0
    public private(set) var prevTextToken: Int32
    public private(set) var prevAgentCodes: [Int32]
    public private(set) var generatedTextTokens: [Int32] = []
    public private(set) var bargeInCount: Int = 0
    public var turnCore: VoiceTurnCore
    public let audioPaddingId: Int32
    public let agentDelays: [Int]
    public let userDelays: [Int]
    private var agentDelayQueues: [[Int32]]
    private var userDelayQueues: [[Int32]]

    public var maxAgentDelay: Int { agentDelays.max() ?? 0 }

    public init(
        numCodebooks: Int,
        numUserCodebooks: Int = 0,
        delays: [Int],
        initialTextToken: Int32 = 1,
        initialAudioToken: Int32 = 0,
        turnConfig: VoiceTurnConfig = VoiceTurnConfig()
    ) {
        let resolved = Self.resolveDelays(numAgent: numCodebooks, numUser: numUserCodebooks, delays: delays)
        self.prevTextToken = initialTextToken
        self.audioPaddingId = initialAudioToken
        self.prevAgentCodes = Array(repeating: initialAudioToken, count: resolved.agent.count)
        self.turnCore = VoiceTurnCore(config: turnConfig)
        self.agentDelays = resolved.agent
        self.userDelays = resolved.user
        let maxDelay = resolved.agent.max() ?? 0
        self.agentDelayQueues = resolved.agent.map { d in
            Array(repeating: initialAudioToken, count: max(0, maxDelay - d))
        }
        self.userDelayQueues = resolved.user.map { d in
            Array(repeating: initialAudioToken, count: d)
        }
    }

    public static func defaultCodebookDelays(count: Int) -> [Int] {
        (0 ..< max(0, count)).map { $0 == 0 ? 0 : 1 }
    }

    private static func resolveDelays(numAgent: Int, numUser: Int, delays: [Int]) -> (agent: [Int], user: [Int]) {
        let agentCount = max(1, numAgent)
        let userCount = max(0, numUser)
        let total = agentCount + userCount
        if delays.count == 1 + total {
            let agent = delays[1 ..< (1 + agentCount)].map { max(0, $0) }
            let user = delays[(1 + agentCount) ..< (1 + total)].map { max(0, $0) }
            return (agent, user)
        }
        if userCount > 0, delays.count == total {
            let agent = delays[0 ..< agentCount].map { max(0, $0) }
            let user = delays[agentCount ..< total].map { max(0, $0) }
            return (agent, user)
        }
        if delays.isEmpty {
            return (defaultCodebookDelays(count: agentCount), defaultCodebookDelays(count: userCount))
        }
        let agent = (0 ..< agentCount).map { idx in
            idx < delays.count ? max(0, delays[idx]) : (idx == 0 ? 0 : 1)
        }
        return (agent, defaultCodebookDelays(count: userCount))
    }

    public mutating func delayUserCodes(_ rawUserCodes: [Int32]) -> [Int32] {
        guard !userDelays.isEmpty else { return rawUserCodes }
        var delayed: [Int32] = []
        delayed.reserveCapacity(userDelays.count)
        for q in 0 ..< userDelays.count {
            let code = q < rawUserCodes.count ? rawUserCodes[q] : audioPaddingId
            if userDelays[q] == 0 {
                delayed.append(code)
            } else {
                userDelayQueues[q].append(code)
                delayed.append(userDelayQueues[q].removeFirst())
            }
        }
        return delayed
    }

    public func isAudioDecodable(_ alignedAgentCodes: [Int32]) -> Bool {
        stepIndex > maxAgentDelay && !alignedAgentCodes.contains(audioPaddingId)
    }

    public mutating func advance(
        nextText: Int32,
        rawAgentCodes: [Int32],
        vadProbability: Float,
        semanticEOTProbability: Float,
        speakerPosteriors: [Float],
        frameDurationSeconds: Double
    ) -> (delayedAgentCodes: [Int32], decision: TurnDecision) {
        stepIndex += 1
        prevTextToken = nextText
        generatedTextTokens.append(nextText)

        let maxDelay = maxAgentDelay
        var delayed: [Int32] = []
        delayed.reserveCapacity(agentDelays.count)
        for q in 0 ..< agentDelays.count {
            let emitted = q < rawAgentCodes.count ? rawAgentCodes[q] : audioPaddingId
            let bufferLen = max(0, maxDelay - agentDelays[q])
            if bufferLen == 0 {
                delayed.append(emitted)
            } else {
                agentDelayQueues[q].append(emitted)
                delayed.append(agentDelayQueues[q].removeFirst())
            }
        }
        prevAgentCodes = rawAgentCodes

        if vadProbability >= turnCore.config.vadSpeechThreshold && stepIndex > 1 {
            bargeInCount += 1
        }
        let decision = turnCore.step(
            vadProbability: vadProbability,
            semanticEOTProbability: semanticEOTProbability,
            speakerPosteriors: speakerPosteriors,
            frameDurationSeconds: frameDurationSeconds
        )
        return (delayed, decision)
    }

    public mutating func reset(initialTextToken: Int32 = 1, initialAudioToken: Int32 = 0) {
        stepIndex = 0
        prevTextToken = initialTextToken
        prevAgentCodes = Array(repeating: initialAudioToken, count: agentDelays.count)
        generatedTextTokens.removeAll()
        bargeInCount = 0
        let maxDelay = maxAgentDelay
        agentDelayQueues = agentDelays.map { Array(repeating: initialAudioToken, count: max(0, maxDelay - $0)) }
        userDelayQueues = userDelays.map { Array(repeating: initialAudioToken, count: $0) }
        turnCore.resetSession()
    }
}

public protocol DuplexSpeechSession: Actor {
    var sampleRate: Int { get async }
    var frameSamples: Int { get async }
    func step(_ input: DuplexFrameInput) async throws(BasaltError) -> DuplexFrameOutput
    func stream(_ input: AsyncThrowingStream<DuplexFrameInput, any Error>) -> AsyncThrowingStream<DuplexFrameOutput, any Error>
    func reset() async throws(BasaltError)
    func close() async
}

public protocol DuplexSpeechProvider: Sendable {
    var info: DuplexSpeechModelInfo { get async }
    func startSession() async throws(BasaltError) -> any DuplexSpeechSession
    func unload() async
}

public extension DuplexSpeechProvider {
    func unload() async {}
}
