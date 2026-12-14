import BasaltCore
import BasaltSolver
import Foundation
import MLX
import MLXNN

public struct RouterOutput {
    public let logits: MLXArray
    public let cleanScores: MLXArray
    public let selectedIndices: MLXArray
    public let mixtureWeights: MLXArray
    public let entropy: MLXArray
    public let temperature: MLXArray
    public let batchUsage: [Float]
}

public struct SystemTwoRouterConfig: Sendable, Equatable {
    public var ksClusters: Int = 64
    public var tacticalCount: Int = 4
    public var structuralCount: Int = 2
    public var topK: Int = 2
    public var biasInsideSoftmax: Bool = false

    public init(
        ksClusters: Int = 64,
        tacticalCount: Int = 4,
        structuralCount: Int = 2,
        topK: Int = 2,
        biasInsideSoftmax: Bool = false
    ) {
        self.ksClusters = ksClusters
        self.tacticalCount = tacticalCount
        self.structuralCount = structuralCount
        self.topK = topK
        self.biasInsideSoftmax = biasInsideSoftmax
    }
}

public final class CognitiveRouter: Module {
    public static let maxLoadBias: Float = 0.25
    public static let familyFloor: Float = 0.05

    @ModuleInfo(key: "proj1") var proj1: Linear
    @ModuleInfo(key: "proj2") var proj2: Linear

    public let inputDimensions: Int
    public let tacticalCount: Int
    public let structuralCount: Int
    public let topK: Int
    public let tauMin: Float
    public let tauMax: Float
    public var biasInsideSoftmax: Bool
    public var loadBias: [Float]

    public var expertCount: Int { tacticalCount + structuralCount }

    public init(config: SolverModelConfig, routerConfig: SystemTwoRouterConfig = SystemTwoRouterConfig()) {
        let inDim = 3 * config.latentDimensions + routerConfig.ksClusters + 3
        let totalOps = routerConfig.tacticalCount + routerConfig.structuralCount
        let hidden = max(64, config.latentDimensions)
        self.inputDimensions = inDim
        self.tacticalCount = routerConfig.tacticalCount
        self.structuralCount = routerConfig.structuralCount
        self.topK = min(routerConfig.topK, totalOps)
        self.tauMin = 0.25
        self.tauMax = 1.5
        self.biasInsideSoftmax = routerConfig.biasInsideSoftmax
        self.loadBias = [Float](repeating: 0, count: totalOps)
        _proj1.wrappedValue = Linear(inDim, hidden)
        _proj2.wrappedValue = Linear(hidden, totalOps)
        super.init()
    }

    public func callAsFunction(_ routerInput: MLXArray, focus: MLXArray) -> RouterOutput {
        let x = routerInput.asType(.float32)
        let f = MLX.clip(focus.asType(.float32).reshaped(-1, 1), min: Float(0), max: Float(1))
        let tau = MLX.maximum(
            MLXArray(tauMin) + MLXArray(tauMax - tauMin) * (MLXArray(Float(1)) - f),
            MLXArray(Float(0.05)))
        let rawLogits = proj2(silu(proj1(x))).asType(.float32)
        let biasVec = MLXArray(loadBias).reshaped(1, expertCount)
        let cleanScaled = rawLogits / tau
        let cleanScores = softmax(cleanScaled, axis: -1)
        let entropy = -MLX.sum(cleanScores * MLX.log(MLX.maximum(cleanScores, MLXArray(Float(1e-12)))), axis: -1)

        let selectionScores: MLXArray
        let effectiveLogits: MLXArray
        if biasInsideSoftmax {
            effectiveLogits = cleanScaled + biasVec
            selectionScores = softmax(effectiveLogits, axis: -1)
        } else {
            effectiveLogits = cleanScaled
            selectionScores = cleanScores + biasVec
        }
        let selectedIndices = stopGradient(argSort(-selectionScores, axis: -1)[0..., ..<topK]).asType(.int32)
        let topLogits = takeAlong(effectiveLogits, selectedIndices, axis: -1)
        let mixtureWeights = softmax(topLogits, axis: -1)
        return RouterOutput(
            logits: rawLogits,
            cleanScores: cleanScores,
            selectedIndices: selectedIndices,
            mixtureWeights: mixtureWeights,
            entropy: entropy,
            temperature: tau,
            batchUsage: []
        )
    }
}
