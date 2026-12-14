import BasaltEnvs

public struct SolverModelConfig: Sendable, Equatable {
    public static let horizons = 1 ... 4

    public let vocabSize: Int
    public let observationLength: Int
    public let actionCount: Int
    public let goalLength: Int
    public let goalVocabSize: Int
    public let isTwoPlayer: Bool
    public var latentDimensions = 256
    public var operatorDimensions = 64
    public var attentionHeads = 8
    public var rolloutHorizon = 8

    public init(spec: EnvSpec) {
        vocabSize = spec.vocabSize
        observationLength = spec.observationLength
        actionCount = spec.actionCount
        goalLength = spec.goalLength
        goalVocabSize = spec.goalVocabSize
        isTwoPlayer = spec.isTwoPlayer
    }

    public func validate() throws(SolverConfigError) {
        guard vocabSize > 0, observationLength > 0, actionCount > 0, goalVocabSize > 0 else {
            throw .invalid("environment spec sizes must all be positive")
        }
        guard attentionHeads > 0, latentDimensions > 0, latentDimensions % attentionHeads == 0 else {
            throw .invalid("latent dimensions \(latentDimensions) must be a positive multiple of \(attentionHeads) positive heads")
        }
        guard operatorDimensions > 0, operatorDimensions < latentDimensions else {
            throw .invalid("operator dimensions \(operatorDimensions) must be positive and below \(latentDimensions)")
        }
        guard goalLength >= 4 else { throw .invalid("goal needs at least 4 tokens, got \(goalLength)") }
        guard rolloutHorizon >= Self.horizons.upperBound else {
            throw .invalid("rollout horizon \(rolloutHorizon) must cover the longest macro horizon \(Self.horizons.upperBound)")
        }
    }
}

public enum SolverConfigError: Error, Sendable, Equatable {
    case invalid(String)
}
