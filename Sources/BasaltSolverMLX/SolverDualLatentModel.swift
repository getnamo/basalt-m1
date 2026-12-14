import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN

public struct DualLatentBatchTensors {
    public let tokens: MLXArray
    public let actions: MLXArray
    public let turnChanged: MLXArray
    public let validTransition: MLXArray
    public let validMacro: MLXArray
    public let validTerminal: MLXArray
    public let terminalIndex: MLXArray
    public let winnerToMove: MLXArray
    public let loserToMove: MLXArray

    public init(_ batch: PhaseOneBatch) {
        let b = batch.batchSize
        let h = batch.horizon
        let l = batch.observationLength
        self.tokens = MLXArray(batch.tokens.map(Int32.init)).reshaped(b, h + 1, l)
        self.actions = MLXArray(batch.actions).reshaped(b, h)
        self.turnChanged = MLXArray(batch.turnChanged.map(Float.init)).reshaped(b, h)
        self.validTransition = MLXArray(batch.validTransition.map(Float.init)).reshaped(b, h)
        self.validMacro = MLXArray(batch.validMacro.map(Float.init)).reshaped(b, PhaseOneBatch.macroHorizons.count)
        self.validTerminal = MLXArray(batch.validTerminal.map(Float.init)).reshaped(b)
        self.terminalIndex = MLXArray(batch.terminalIndex).reshaped(b)
        self.winnerToMove = MLXArray(batch.winnerToMove.map(Float.init)).reshaped(b, h + 1)
        self.loserToMove = MLXArray(batch.loserToMove.map(Float.init)).reshaped(b, h + 1)
    }
}

public final class SolverDualLatentModel: Module {
    public let config: SolverModelConfig
    @ModuleInfo(key: "cond_encoder") public var condEncoder: SolverConditionEncoder
    @ModuleInfo(key: "ema_cond_encoder") public var emaCondEncoder: SolverConditionEncoder
    @ModuleInfo(key: "goal_encoder") public var goalEncoder: SolverGoalEncoder
    @ModuleInfo(key: "cross_synth") public var crossSynth: SolverCrossSynthesis
    @ModuleInfo(key: "inverse_model") public var inverseModel: SolverInverseModel
    @ModuleInfo(key: "action_encoder") public var actionEncoder: SolverActionEncoder
    @ModuleInfo(key: "action_classifier") public var actionClassifier: SolverActionClassifier
    @ModuleInfo(key: "turn_predictor") public var turnPredictor: SolverTurnPredictor
    @ModuleInfo(key: "predictor") public var predictor: SolverPredictor

    public init(config: SolverModelConfig, condLayers: Int = 4, goalLayers: Int = 2, seed: UInt64 = 1) {
        self.config = config
        _condEncoder.wrappedValue = SolverConditionEncoder(config: config, layers: condLayers, seed: seed)
        _emaCondEncoder.wrappedValue = SolverConditionEncoder(config: config, layers: condLayers, seed: seed)
        _goalEncoder.wrappedValue = SolverGoalEncoder(config: config, layers: goalLayers, seed: seed + 1)
        _crossSynth.wrappedValue = SolverCrossSynthesis(config: config)
        _inverseModel.wrappedValue = SolverInverseModel(config: config)
        _actionEncoder.wrappedValue = SolverActionEncoder(config: config)
        _actionClassifier.wrappedValue = SolverActionClassifier(config: config, seed: seed + 2)
        _turnPredictor.wrappedValue = SolverTurnPredictor(config: config)
        _predictor.wrappedValue = SolverPredictor(config: config)
        super.init()
        emaCondEncoder.freeze()
    }

    public func syncEMAFromOnline() {
        let onlineFlat = Dictionary(uniqueKeysWithValues: condEncoder.parameters().flattened())
        let updated = onlineFlat.map { ($0.key, stopGradient($0.value)) }
        emaCondEncoder.update(parameters: ModuleParameters.unflattened(updated))
    }

    public func updateEMA(momentum tau: Float) {
        let onlineFlat = Dictionary(uniqueKeysWithValues: condEncoder.parameters().flattened())
        let emaFlat = emaCondEncoder.parameters().flattened()
        let tauArr = MLXArray(tau)
        let oneMinusTau = MLXArray(1.0 - tau)
        let blended = emaFlat.compactMap { (key, targetVal) -> (String, MLXArray)? in
            guard let src = onlineFlat[key] else { return nil }
            return (key, stopGradient(tauArr * targetVal + oneMinusTau * src))
        }
        emaCondEncoder.update(parameters: ModuleParameters.unflattened(blended))
    }

    public func goalSubgoalTemplate(goalTokens: [UInt8]) -> MLXArray {
        let tokensArray = MLXArray(goalTokens.map(Int32.init)).reshaped(1, goalTokens.count)
        return goalEncoder.goalSubgoalSequence(from: goalEncoder.encodeGoalTokens(tokensArray))
    }

    public func deficit(fromEMACondition zBarCond: MLXArray, goalTemplate: MLXArray) -> MLXArray {
        crossSynth(zCond: stopGradient(zBarCond), hSubTemplate: goalTemplate).delta
    }

    public func saveInferenceCheckpoint(
        to url: URL,
        muError: Float,
        sigmaErrorSq: Float,
        regularizerName: String
    ) throws {
        let dir = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var tensors: [String: MLXArray] = [:]
        for (k, v) in parameters().flattened() where !k.hasPrefix("cond_encoder.") {
            tensors[k] = v
        }
        tensors["stats.mu_e"] = MLXArray([muError])
        tensors["stats.sigma_e2"] = MLXArray([sigmaErrorSq])
        let metadata: [String: String] = [
            "regularizer": regularizerName,
            "latent_dim": String(config.latentDimensions),
            "operator_dim": String(config.operatorDimensions),
            "attention_heads": String(config.attentionHeads),
        ]
        try MLX.save(arrays: tensors, metadata: metadata, url: url)
    }

    public static func loadInferenceParameters(into model: SolverDualLatentModel, from url: URL) throws -> (muError: Float, sigmaErrorSq: Float) {
        let loaded = try MLX.loadArrays(url: url)
        let moduleWeights = loaded.filter { $0.key != "stats.mu_e" && $0.key != "stats.sigma_e2" }
        model.update(parameters: ModuleParameters.unflattened(moduleWeights))
        model.condEncoder.freeze()
        let mu = loaded["stats.mu_e"]?.item(Float.self) ?? 0
        let sigSq = loaded["stats.sigma_e2"]?.item(Float.self) ?? 0
        return (mu, sigSq)
    }
}
