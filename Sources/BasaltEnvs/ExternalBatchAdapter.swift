import Foundation

public enum ExternalEnvBackend: String, Sendable, Equatable, Codable {
    case nativeBatch
    case pgx
    case ludax
}

public struct ExternalEnvDescriptor: Sendable, Equatable, Codable {
    public let backend: ExternalEnvBackend
    public let gameId: String
    public let envToken: UInt8
    public let variantToken: UInt8
    public let spec: EnvSpec
    public let usesUnifiedChessActions: Bool

    public init(
        backend: ExternalEnvBackend, gameId: String, envToken: UInt8,
        variantToken: UInt8, spec: EnvSpec, usesUnifiedChessActions: Bool
    ) {
        self.backend = backend
        self.gameId = gameId
        self.envToken = envToken
        self.variantToken = variantToken
        self.spec = spec
        self.usesUnifiedChessActions = usesUnifiedChessActions
    }

    public static let pgxChess = ExternalEnvDescriptor(
        backend: .pgx, gameId: "chess", envToken: UnifiedSolverToken.envChess,
        variantToken: UnifiedSolverToken.varChessStandard, spec: UnifiedSolverToken.boardSpec, usesUnifiedChessActions: true)

    public static func pgx(
        gameId: String, variantToken: UInt8 = 0, spec: EnvSpec = UnifiedSolverToken.boardSpec
    ) -> ExternalEnvDescriptor {
        ExternalEnvDescriptor(
            backend: .pgx, gameId: gameId, envToken: UnifiedSolverToken.envExternalPgx,
            variantToken: variantToken, spec: spec, usesUnifiedChessActions: gameId == "chess")
    }

    public static func ludax(
        gameId: String, variantToken: UInt8 = 0, spec: EnvSpec = UnifiedSolverToken.boardSpec
    ) -> ExternalEnvDescriptor {
        ExternalEnvDescriptor(
            backend: .ludax, gameId: gameId, envToken: UnifiedSolverToken.envExternalLudax,
            variantToken: variantToken, spec: spec, usesUnifiedChessActions: false)
    }
}

public struct GPUBatchFrame: Sendable, Equatable {
    public struct Header: Sendable, Equatable {
        public let backend: ExternalEnvBackend
        public let batchSize: Int
        public let observationLength: Int
        public let goalLength: Int
        public let maskWords: Int

        public init(backend: ExternalEnvBackend, batchSize: Int, observationLength: Int, goalLength: Int, maskWords: Int) {
            self.backend = backend
            self.batchSize = batchSize
            self.observationLength = observationLength
            self.goalLength = goalLength
            self.maskWords = maskWords
        }
    }

    public let backend: ExternalEnvBackend
    public let batchSize: Int
    public let observationLength: Int
    public let goalLength: Int
    public let maskWords: Int
    public let observations: [UInt8]
    public let goals: [UInt8]
    public let legalMaskWords: [UInt64]
    public let outcomes: [EnvOutcome]
    public let rewards: [Float]

    public init(
        header: Header, observations: [UInt8], goals: [UInt8],
        legalMaskWords: [UInt64], outcomes: [EnvOutcome], rewards: [Float]
    ) {
        self.backend = header.backend
        self.batchSize = header.batchSize
        self.observationLength = header.observationLength
        self.goalLength = header.goalLength
        self.maskWords = header.maskWords
        self.observations = observations
        self.goals = goals
        self.legalMaskWords = legalMaskWords
        self.outcomes = outcomes
        self.rewards = rewards
    }

    public func validate() throws(EnvError) {
        guard batchSize >= 0, observationLength >= 0, goalLength >= 0, maskWords >= 0 else {
            throw .malformed("Negative GPUBatchFrame dimension")
        }
        guard observations.count == batchSize * observationLength else {
            throw .malformed("Expected \(batchSize * observationLength) observations, got \(observations.count)")
        }
        guard goals.count == batchSize * goalLength else {
            throw .malformed("Expected \(batchSize * goalLength) goals, got \(goals.count)")
        }
        guard legalMaskWords.count == batchSize * maskWords else {
            throw .malformed("Expected \(batchSize * maskWords) mask words, got \(legalMaskWords.count)")
        }
        guard outcomes.count == batchSize else {
            throw .malformed("Expected \(batchSize) outcomes, got \(outcomes.count)")
        }
        guard rewards.count == batchSize else {
            throw .malformed("Expected \(batchSize) rewards, got \(rewards.count)")
        }
    }

    public func legalActions(at batchIndex: Int) -> [Int] {
        guard batchIndex >= 0, batchIndex < batchSize, maskWords > 0 else { return [] }
        let base = batchIndex * maskWords
        var actions: [Int] = []
        for wordOffset in 0 ..< maskWords {
            var word = legalMaskWords[base + wordOffset]
            while word != 0 {
                actions.append((wordOffset << 6) | word.trailingZeroBitCount)
                word &= word - 1
            }
        }
        return actions
    }
}

public protocol ExternalBatchEnvironment: Sendable {
    var descriptor: ExternalEnvDescriptor { get }
    var batchSize: Int { get }
    func captureFrame(solverToMove: Bool) -> GPUBatchFrame
    mutating func stepBatch(_ actions: [Int]) throws(EnvError) -> GPUBatchFrame
}

extension EnvBatch {
    public func toGPUBatchFrame(backend: ExternalEnvBackend = .nativeBatch, solverToMove: Bool = true) -> GPUBatchFrame {
        let obsLength = Environment.spec.observationLength
        let goalLength = Environment.spec.goalLength
        let maskWidth = Environment.spec.maskWords
        var observations: [UInt8] = []
        writeObservations(into: &observations)
        var legalMaskWords: [UInt64] = []
        writeMasks(into: &legalMaskWords)
        var goals: [UInt8] = []
        goals.reserveCapacity(count * goalLength)
        var outcomes: [EnvOutcome] = []
        outcomes.reserveCapacity(count)
        var rewards: [Float] = []
        rewards.reserveCapacity(count)
        for env in environments {
            goals.append(contentsOf: env.goalTokens(solverToMove: solverToMove))
            let outcome = env.outcome
            outcomes.append(outcome)
            switch outcome {
            case .solved: rewards.append(1.0)
            case .sideToMoveLost: rewards.append(-1.0)
            case .draw, .ongoing: rewards.append(0.0)
            }
        }
        let header = GPUBatchFrame.Header(
            backend: backend, batchSize: count, observationLength: obsLength, goalLength: goalLength, maskWords: maskWidth)
        return GPUBatchFrame(
            header: header, observations: observations, goals: goals,
            legalMaskWords: legalMaskWords, outcomes: outcomes, rewards: rewards)
    }
}
