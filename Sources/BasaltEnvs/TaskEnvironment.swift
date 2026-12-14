public struct EnvSpec: Sendable, Equatable, Codable {
    public let actionCount: Int
    public let observationLength: Int
    public let vocabSize: Int
    public let goalLength: Int
    public let goalVocabSize: Int
    public let isTwoPlayer: Bool

    public init(
        actionCount: Int,
        observationLength: Int,
        vocabSize: Int,
        goalLength: Int,
        goalVocabSize: Int,
        isTwoPlayer: Bool
    ) {
        self.actionCount = actionCount
        self.observationLength = observationLength
        self.vocabSize = vocabSize
        self.goalLength = goalLength
        self.goalVocabSize = goalVocabSize
        self.isTwoPlayer = isTwoPlayer
    }

    public var maskWords: Int { (actionCount + 63) / 64 }
}

public enum EnvOutcome: UInt8, Sendable, Equatable {
    case ongoing
    case solved
    case sideToMoveLost
    case draw
}

public struct StepResult: Sendable, Equatable {
    public let outcome: EnvOutcome
    public let sideToMoveChanged: Bool

    public init(outcome: EnvOutcome, sideToMoveChanged: Bool) {
        self.outcome = outcome
        self.sideToMoveChanged = sideToMoveChanged
    }
}

public enum EnvError: Error, Sendable, Equatable {
    case illegalAction(Int)
    case episodeOver
    case malformed(String)
}

public protocol TaskEnvironment: Sendable {
    static var spec: EnvSpec { get }
    var outcome: EnvOutcome { get }
    var legalMask: ActionMask { get }
    var stateCycleHash: UInt64 { get }
    var isZugzwangProne: Bool { get }
    func writeObservation(into tokens: inout [UInt8], at offset: Int)
    func goalTokens(solverToMove: Bool) -> [UInt8]
    mutating func step(_ action: Int) throws(EnvError) -> StepResult
    func isTactical(_ action: Int) -> Bool
    static func isCanonicalRootAction(_ action: Int, after previous: Int?) -> Bool
}

extension TaskEnvironment {
    public func isTactical(_ action: Int) -> Bool { false }
    public static func isCanonicalRootAction(_ action: Int, after previous: Int?) -> Bool { true }

    public static func fnv1aHash(_ bytes: [UInt8]) -> UInt64 {
        var h: UInt64 = 14_695_981_039_346_656_037
        for byte in bytes {
            h ^= UInt64(byte)
            h &*= 1_099_511_628_211
        }
        return h
    }

    public var stateCycleHash: UInt64 {
        Self.fnv1aHash(observation)
    }

    public var isZugzwangProne: Bool { false }

    public var observation: [UInt8] {
        var tokens = [UInt8](repeating: 0, count: Self.spec.observationLength)
        writeObservation(into: &tokens, at: 0)
        return tokens
    }
}

public enum TwoPlayerGoal {
    public static let length = 4
    public static let vocabSize = 4

    public static func tokens(solverToMove: Bool) -> [UInt8] {
        [0, solverToMove ? 1 : 2, 3, 3]
    }
}

public struct EnvRNG: RandomNumberGenerator, Sendable {
    private var state: UInt64

    public init(seed: UInt64) {
        state = seed
    }

    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var mixed = state
        mixed = (mixed ^ (mixed >> 30)) &* 0xBF58_476D_1CE4_E5B9
        mixed = (mixed ^ (mixed >> 27)) &* 0x94D0_49BB_1331_11EB
        return mixed ^ (mixed >> 31)
    }
}

public struct ResourceBudget: Sendable, Equatable {
    public let maxSteps: Int
    public let maxFlops: Int
    public private(set) var steps = 0
    public private(set) var flops = 0

    public init(maxSteps: Int, maxFlops: Int) {
        self.maxSteps = max(0, maxSteps)
        self.maxFlops = max(0, maxFlops)
    }

    public mutating func charge(steps addedSteps: Int = 0, flops addedFlops: Int = 0) -> Bool {
        guard addedSteps >= 0, addedFlops >= 0,
            addedSteps <= maxSteps - steps, addedFlops <= maxFlops - flops
        else { return false }
        steps += addedSteps
        flops += addedFlops
        return true
    }
}
