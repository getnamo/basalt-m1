import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public enum SolverAdapterVariant: String, Sendable, Codable, Equatable {
    case lora
    case dora
}

public struct SolverAdapterScaling: Sendable, Codable, Equatable {
    public var useRsLoRA: Bool
    public var loraPlusRatio: Float

    public init(useRsLoRA: Bool = false, loraPlusRatio: Float = 1.0) {
        self.useRsLoRA = useRsLoRA
        self.loraPlusRatio = loraPlusRatio.isFinite && loraPlusRatio > 0 ? loraPlusRatio : 1.0
    }
}

public struct SolverAdapterPolicyLossOptions {
    public var softTargetProbs: MLXArray?
    public var basePolicyLogits: MLXArray?
    public var policyKLAnchorWeight: Float

    public init(
        softTargetProbs: MLXArray? = nil,
        basePolicyLogits: MLXArray? = nil,
        policyKLAnchorWeight: Float = 0.0
    ) {
        self.softTargetProbs = softTargetProbs
        self.basePolicyLogits = basePolicyLogits
        self.policyKLAnchorWeight = max(0.0, policyKLAnchorWeight)
    }
}

public struct SolverAdapterConfig: Sendable, Codable, Equatable {
    public let gameId: String
    public let variant: SolverAdapterVariant
    public let rank: Int
    public let alpha: Float
    public let localActionCount: Int
    public let unifiedActionOffset: Int
    public var useRsLoRA: Bool
    public var loraPlusRatio: Float

    public var scale: Float {
        useRsLoRA ? alpha / sqrt(Float(max(1, rank))) : alpha / Float(max(1, rank))
    }

    public init(
        gameId: String,
        variant: SolverAdapterVariant = .dora,
        rank: Int = 8,
        alpha: Float = 16.0,
        localActionCount: Int,
        unifiedActionOffset: Int = 0
    ) {
        self.gameId = gameId
        self.variant = variant
        self.rank = max(8, min(16, rank))
        self.alpha = alpha
        self.localActionCount = max(1, min(UnifiedSolverToken.actionCount, localActionCount))
        let maxOffset = max(0, UnifiedSolverToken.actionCount - self.localActionCount)
        self.unifiedActionOffset = max(0, min(maxOffset, unifiedActionOffset))
        self.useRsLoRA = false
        self.loraPlusRatio = 1.0
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let gameId = try c.decode(String.self, forKey: .gameId)
        let variant = try c.decode(SolverAdapterVariant.self, forKey: .variant)
        let rank = try c.decode(Int.self, forKey: .rank)
        let alpha = try c.decode(Float.self, forKey: .alpha)
        let localActionCount = try c.decode(Int.self, forKey: .localActionCount)
        let unifiedActionOffset = try c.decodeIfPresent(Int.self, forKey: .unifiedActionOffset) ?? 0
        self.init(gameId: gameId, variant: variant, rank: rank, alpha: alpha, localActionCount: localActionCount, unifiedActionOffset: unifiedActionOffset)
        self.useRsLoRA = try c.decodeIfPresent(Bool.self, forKey: .useRsLoRA) ?? false
        let rawRatio = try c.decodeIfPresent(Float.self, forKey: .loraPlusRatio) ?? 1.0
        self.loraPlusRatio = rawRatio.isFinite && rawRatio > 0 ? rawRatio : 1.0
    }

    public func withScaling(_ scaling: SolverAdapterScaling) -> SolverAdapterConfig {
        var copy = self
        copy.useRsLoRA = scaling.useRsLoRA
        copy.loraPlusRatio = scaling.loraPlusRatio
        return copy
    }
}

public final class SolverLoRADoRALinear: Module {
    public let baseWeight: MLXArray
    public let baseBias: MLXArray?
    public let variant: SolverAdapterVariant
    public let scale: Float

    @ModuleInfo(key: "lora_a") public var loraA: Linear
    @ModuleInfo(key: "lora_b") public var loraB: Linear
    @ParameterInfo(key: "dora_m") public var doraMagnitude: MLXArray

    public init(
        base: Linear,
        variant: SolverAdapterVariant = .dora,
        rank: Int = 8,
        alpha: Float = 16.0,
        useRsLoRA: Bool = false
    ) {
        let clampedRank = max(8, min(16, rank))
        let w = stopGradient(base.weight.asType(.float32))
        let outDim = w.dim(0)
        let inDim = w.dim(1)
        self.baseWeight = w
        self.baseBias = base.bias.map { stopGradient($0.asType(.float32)) }
        self.variant = variant
        self.scale = useRsLoRA ? alpha / sqrt(Float(clampedRank)) : alpha / Float(clampedRank)
        _loraA.wrappedValue = Linear(inDim, clampedRank, bias: false)
        let bLayer = Linear(clampedRank, outDim, bias: false)
        bLayer.update(parameters: ModuleParameters.unflattened([
            ("weight", MLXArray.zeros([outDim, clampedRank], dtype: .float32))
        ]))
        _loraB.wrappedValue = bLayer
        let rowNorms = MLX.sqrt(MLX.maximum(MLX.sum(w * w, axis: -1), MLXArray(Float(1e-12))))
        _doraMagnitude.wrappedValue = rowNorms
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xf = x.asType(.float32)
        let out: MLXArray
        switch variant {
        case .lora:
            let baseOut = matmul(xf, baseWeight.swappedAxes(-1, -2))
            let adapterOut = loraB(loraA(xf)) * MLXArray(scale)
            out = baseOut + adapterOut
        case .dora:
            let deltaW = matmul(loraB.weight.asType(.float32), loraA.weight.asType(.float32)) * MLXArray(scale)
            let combined = baseWeight + deltaW
            let norms = stopGradient(
                MLX.sqrt(MLX.maximum(MLX.sum(combined * combined, axis: -1, keepDims: true), MLXArray(Float(1e-12)))))
            let directed = (combined / norms) * doraMagnitude.expandedDimensions(axis: -1)
            out = matmul(xf, directed.swappedAxes(-1, -2))
        }
        return baseBias.map { out + $0 } ?? out
    }

    public static func scaleLoRAPlusGradients(gradients: ModuleParameters, ratio: Float) -> ModuleParameters {
        guard ratio.isFinite, ratio > 0, ratio != 1.0 else { return gradients }
        let factor = MLXArray(ratio)
        let scaled = gradients.flattened().map { key, grad in
            let isFastB = key.split(separator: ".").contains("lora_b")
            return (key, isFastB ? grad * factor : grad)
        }
        return ModuleParameters.unflattened(scaled)
    }
}

public final class GameActionMaskAdapter: Module {
    public let mapping: GameActionSpaceMapping
    public let totalActionCount: Int
    public let scale: Float

    @ModuleInfo(key: "down") public var down: Linear
    @ModuleInfo(key: "up") public var up: Linear

    public init(operatorDimensions: Int, config: SolverAdapterConfig) {
        self.mapping = GameActionSpaceMapping(
            localActionCount: config.localActionCount,
            unifiedActionOffset: config.unifiedActionOffset)
        self.totalActionCount = UnifiedSolverToken.actionCount
        self.scale = config.scale
        _down.wrappedValue = Linear(operatorDimensions, config.rank, bias: false)
        _up.wrappedValue = Linear(config.rank, mapping.localActionCount, bias: true)
        super.init()
    }

    func legalMaskTensor(batchSize: Int, legalLocalActions: [Int]) -> MLXArray {
        var mask = [Bool](repeating: false, count: batchSize * mapping.localActionCount)
        for row in 0 ..< batchSize {
            for act in legalLocalActions where act >= 0 && act < mapping.localActionCount {
                mask[row * mapping.localActionCount + act] = true
            }
        }
        return MLXArray(mask).reshaped(batchSize, mapping.localActionCount)
    }

    public func localLogits(operatorVector: MLXArray, legalLocalActions: [Int]) -> MLXArray {
        let raw = up(silu(down(operatorVector.asType(.float32)))) * MLXArray(scale)
        let boolTensor = legalMaskTensor(batchSize: operatorVector.dim(0), legalLocalActions: legalLocalActions)
        return MLX.where(boolTensor, raw, MLXArray(-Float.infinity, dtype: .float32))
    }

    public func policyLoss(
        logits: MLXArray,
        legalLocalActions: [Int],
        targetLocalActions: MLXArray,
        policyOptions: SolverAdapterPolicyLossOptions = SolverAdapterPolicyLossOptions()
    ) -> MLXArray {
        let legalBoolMask = legalMaskTensor(batchSize: logits.dim(0), legalLocalActions: legalLocalActions)
        let primaryLoss: MLXArray
        if let softProbs = policyOptions.softTargetProbs {
            let maskedProbs = MLX.where(legalBoolMask, softProbs.asType(.float32), MLXArray(Float(0)))
            let rowSum = MLX.maximum(MLX.sum(maskedProbs, axis: -1, keepDims: true), MLXArray(Float(1e-12)))
            let normalizedSoft = stopGradient(maskedProbs / rowSum)
            let logProbs = SolverPhaseTwoTrainer.maskedLogProbs(logits: logits, legalBoolMask: legalBoolMask)
            let cePerRow = -MLX.sum(MLX.where(legalBoolMask, normalizedSoft * logProbs, MLXArray(Float(0))), axis: -1)
            primaryLoss = MLX.mean(cePerRow)
        } else {
            primaryLoss = MLX.mean(crossEntropy(logits: logits, targets: targetLocalActions, reduction: .none))
        }
        guard policyOptions.policyKLAnchorWeight > 0, let rawBase = policyOptions.basePolicyLogits else {
            return primaryLoss
        }
        let baseLogits = rawBase.dim(-1) == totalActionCount && mapping.localActionCount < totalActionCount
            ? rawBase[0..., mapping.unifiedActionOffset ..< (mapping.unifiedActionOffset + mapping.localActionCount)]
            : rawBase
        let kl = SolverPhaseTwoTrainer.maskedPolicyKL(
            studentLogits: logits, teacherLogits: baseLogits, legalBoolMask: legalBoolMask)
        return primaryLoss + MLXArray(policyOptions.policyKLAnchorWeight) * kl
    }

    public func trainStep(
        operatorVector: MLXArray,
        legalLocalActions: [Int],
        targetLocalActions: MLXArray,
        optimizer: AdamW,
        policyOptions: SolverAdapterPolicyLossOptions = SolverAdapterPolicyLossOptions()
    ) -> Float {
        let frozenOp = stopGradient(operatorVector)
        let vg = valueAndGrad(model: self) { mod, _ -> [MLXArray] in
            let logits = mod.localLogits(operatorVector: frozenOp, legalLocalActions: legalLocalActions)
            return [mod.policyLoss(
                logits: logits,
                legalLocalActions: legalLocalActions,
                targetLocalActions: targetLocalActions,
                policyOptions: policyOptions)]
        }
        let (vals, grads) = vg(self, [])
        optimizer.update(model: self, gradients: grads)
        eval(vals, optimizer, parameters())
        return vals[0].item(Float.self)
    }
}

public final class FrozenBackboneGameAdapter: Module {
    public let config: SolverAdapterConfig
    @ModuleInfo(key: "trunk_adapter") public var trunkAdapter: SolverLoRADoRALinear
    @ModuleInfo(key: "action_mask_adapter") public var actionMaskAdapter: GameActionMaskAdapter

    public init(backbone: SolverSystemTwoModel, config: SolverAdapterConfig) {
        backbone.freeze()
        self.config = config
        _trunkAdapter.wrappedValue = SolverLoRADoRALinear(
            base: backbone.goalProjector,
            variant: config.variant,
            rank: config.rank,
            alpha: config.alpha,
            useRsLoRA: config.useRsLoRA)
        _actionMaskAdapter.wrappedValue = GameActionMaskAdapter(
            operatorDimensions: backbone.phase1.config.operatorDimensions,
            config: config)
        super.init()
    }

    public static func scaleLoRAPlusGradients(gradients: ModuleParameters, ratio: Float) -> ModuleParameters {
        SolverLoRADoRALinear.scaleLoRAPlusGradients(gradients: gradients, ratio: ratio)
    }

    public func trainAdaptationStep(
        latentGoal: MLXArray,
        operatorVector: MLXArray,
        legalLocalActions: [Int],
        targetLocalActions: MLXArray,
        optimizer: AdamW,
        policyOptions: SolverAdapterPolicyLossOptions = SolverAdapterPolicyLossOptions()
    ) -> Float {
        let stoppedGoal = stopGradient(latentGoal)
        let stoppedOp = stopGradient(operatorVector)
        let vg = valueAndGrad(model: self) { mod, _ -> [MLXArray] in
            let goalOut = mod.trunkAdapter(stoppedGoal)
            let reg = MLX.mean((goalOut - stoppedGoal).square()) * MLXArray(Float(0.05))
            let logits = mod.actionMaskAdapter.localLogits(operatorVector: stoppedOp, legalLocalActions: legalLocalActions)
            let policy = mod.actionMaskAdapter.policyLoss(
                logits: logits,
                legalLocalActions: legalLocalActions,
                targetLocalActions: targetLocalActions,
                policyOptions: policyOptions)
            return [policy + reg]
        }
        let (vals, grads) = vg(self, [])
        let scaled = Self.scaleLoRAPlusGradients(gradients: grads, ratio: config.loraPlusRatio)
        optimizer.update(model: self, gradients: scaled)
        eval(vals, optimizer, parameters())
        return vals[0].item(Float.self)
    }
}
