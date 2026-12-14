import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct PatchKVProjectionDelta {
    public let a: MLXArray
    public let scaledB: MLXArray

    public init(a: MLXArray, b: MLXArray, scale: Float = 1.0) {
        self.a = a
        self.scaledB = scale == 1.0 ? b : (b * scale)
    }

    public func delta(_ x: MLXArray) -> MLXArray {
        let dtype = x.dtype
        let hidden = matmul(x.asType(.float32), a.asType(.float32))
        return matmul(hidden, scaledB.asType(.float32)).asType(dtype)
    }

    public static func from(_ module: Module, defaultScale: Float = 20.0) -> PatchKVProjectionDelta? {
        let flat = Dictionary(uniqueKeysWithValues: module.parameters().flattened())
        guard let a = flat["lora_a"], let b = flat["lora_b"] else { return nil }
        let scale = (module as? ParameterEfficientLayer)?.adapterScale ?? defaultScale
        return PatchKVProjectionDelta(a: a, b: b, scale: scale)
    }
}

public struct PatchKVLowRankResidual: Sendable {
    public let u: MaterializedArray
    public let v: MaterializedArray

    public init(u: MLXArray, v: MLXArray) {
        self.u = MLX.materialize(contiguous(u.asType(.float32)))
        self.v = MLX.materialize(contiguous(v.asType(.float32)))
    }

    public var rank: Int { u.dim(1) }

    public var byteCount: Int { u.nbytes + v.nbytes }

    public func apply(to inputs: MLXArray) -> MLXArray {
        let z = inputs.asType(.float32)
        let projected = matmul(matmul(z, v), u.transposed())
        return projected.asType(inputs.dtype)
    }

    public func materializeDelta() -> MLXArray {
        let delta = matmul(u, v.transposed())
        eval(delta)
        return delta
    }
}

@available(*, deprecated, message: "Use non-mutating PatchKVLowRankResidual or LoRA overlays instead")
public struct CoDesignRestorableWeight {
    let linear: Linear
    let originalWeight: MLXArray

    public static func apply(deltaWeight: MLXArray, to linear: Linear) -> CoDesignRestorableWeight {
        precondition(!(linear is QuantizedLinear), "CoDesignRestorableWeight cannot mutate QuantizedLinear")
        let origClone = linear.weight + MLXArray(0, dtype: linear.weight.dtype)
        eval(origClone)
        let updated = (linear.weight.asType(.float32) + deltaWeight.asType(.float32)).asType(linear.weight.dtype)
        eval(updated)
        linear.update(parameters: ModuleParameters.unflattened(["weight": updated]))
        linear.invalidateCompiledTraces()
        return CoDesignRestorableWeight(linear: linear, originalWeight: origClone)
    }

    public func restore() {
        eval(originalWeight)
        linear.update(parameters: ModuleParameters.unflattened(["weight": originalWeight]))
        linear.invalidateCompiledTraces()
    }
}

public struct PatchKVLayerSnapshot {
    public let layerIndex: Int
    public let inputNormedH: MLXArray
    public let preNormK: MLXArray
    public let values: MLXArray
    public let postNormH: MLXArray

    public var byteCount: Int {
        inputNormedH.nbytes + preNormK.nbytes + values.nbytes + postNormH.nbytes
    }
}

public struct PatchKVPrefixSnapshot {
    public let prefixTokens: [Int]
    public let layers: [PatchKVLayerSnapshot]

    public var totalBytes: Int {
        layers.reduce(0) { $0 + $1.byteCount }
    }
}

public struct PatchKVComparison: Sendable, Equatable {
    public let maxAbsDiff: Float
    public let meanAbsDiff: Float
    public let relativeError: Float
    public let recomputedPrefixTokens: Int
    public let patchedLayers: Int
}

public enum PatchKVMath {
    public static func solveLowRankResidual(
        inputs: MLXArray, targetDelta: MLXArray, lambda: Float, rank: Int? = nil
    ) -> PatchKVLowRankResidual {
        let z = inputs.asType(.float32)
        let dy = targetDelta.asType(.float32)
        let n = z.dim(0)
        let dIn = z.dim(1)
        let reg = Float(max(lambda, 1e-7))
        if PatchKVConfig.strategy(sampleCount: n, inputDim: dIn) == .dualWoodbury {
            let gram = matmul(z, z.transposed()) + reg * MLXArray.eye(n, dtype: .float32)
            let coeff = MLXLinalg.solve(gram, dy, stream: .cpu)
            return factorDualWoodbury(uBase: coeff.transposed(), vBase: z.transposed(), rank: rank)
        }
        let cov = matmul(z.transposed(), z) + reg * MLXArray.eye(dIn, dtype: .float32)
        let sol = MLXLinalg.solve(cov, matmul(z.transposed(), dy), stream: .cpu)
        let deltaW = sol.transposed()
        let maxRank = min(deltaW.dim(0), deltaW.dim(1))
        if let rank, rank > 0, rank < maxRank {
            let (u, s, vt) = MLXLinalg.svd(deltaW, stream: .cpu)
            let scaledU = u[0..., ..<rank] * s[..<rank].expandedDimensions(axis: 0)
            return PatchKVLowRankResidual(u: scaledU, v: vt[..<rank, 0...].transposed())
        }
        return PatchKVLowRankResidual(u: deltaW, v: MLXArray.eye(dIn, dtype: .float32))
    }

    private static func factorDualWoodbury(uBase: MLXArray, vBase: MLXArray, rank: Int?) -> PatchKVLowRankResidual {
        let sampleRank = uBase.dim(1)
        guard let rank, rank > 0, rank < sampleRank, rank < min(uBase.dim(0), vBase.dim(0)) else {
            return PatchKVLowRankResidual(u: uBase, v: vBase)
        }
        let (qU, rU) = MLXLinalg.qr(uBase, stream: .cpu)
        let (qV, rV) = MLXLinalg.qr(vBase, stream: .cpu)
        let core = matmul(rU, rV.transposed())
        let (uC, sC, vtC) = MLXLinalg.svd(core, stream: .cpu)
        let keep = min(rank, min(uC.dim(1), vtC.dim(0)))
        let uFact = matmul(qU, uC[0..., ..<keep] * sC[..<keep].expandedDimensions(axis: 0))
        let vFact = matmul(qV, vtC[..<keep, 0...].transposed())
        return PatchKVLowRankResidual(u: uFact, v: vFact)
    }

    public static func solveRidgePatch(
        inputs: MLXArray, targetDelta: MLXArray, lambda: Float, rank: Int? = nil
    ) -> MLXArray {
        solveLowRankResidual(inputs: inputs, targetDelta: targetDelta, lambda: lambda, rank: rank).materializeDelta()
    }

    static func patchLayerKV(
        cached: PatchKVLayerSnapshot,
        kDelta: PatchKVProjectionDelta?,
        vDelta: PatchKVProjectionDelta?,
        layer: CoDesignAttentionLayer,
        prefixLen: Int
    ) -> (keys: MLXArray, values: MLXArray) {
        let batch = cached.inputNormedH.dim(0)
        var rawK = cached.preNormK
        if let kDelta {
            let dk = kDelta.delta(cached.inputNormedH)
                .reshaped(batch, prefixLen, layer.kvHeads, layer.headDim)
                .transposed(0, 2, 1, 3)
            rawK = rawK + dk
        }
        if let kNorm = layer.kNorm {
            rawK = kNorm(rawK.transposed(0, 2, 1, 3)).transposed(0, 2, 1, 3)
        }
        let rotatedK = layer.rope(rawK, offset: 0)
        var patchedV = cached.values
        if let vDelta {
            let dv = vDelta.delta(cached.inputNormedH)
                .reshaped(batch, prefixLen, layer.kvHeads, layer.headDim)
                .transposed(0, 2, 1, 3)
            patchedV = patchedV + dv
        }
        return (rotatedK, patchedV)
    }
}

public enum PatchKVEngine {
    public static func capturePrefix(
        model: any LanguageModel, tokens: [Int]
    ) throws(BasaltError) -> PatchKVPrefixSnapshot {
        guard !tokens.isEmpty, let graph = CoDesignModelGraph(model) else {
            throw .invalidRequestStructure(details: "patchkv: empty prefix or unsupported model architecture")
        }
        let tokenArray = MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)
        var hidden = graph.embedInput(tokenArray)
        let perLayer = graph.projectPerLayerInputs(tokenArray, hidden: hidden)
        var snapshots: [PatchKVLayerSnapshot] = []
        var sharedKV: [Int: (keys: MLXArray, values: MLXArray)] = [:]
        for idx in graph.layers.indices {
            let layer = graph.layers[idx]
            let prev = layer.kvSourceLayerIndex.flatMap { sharedKV[$0] }
            let step = layer.prefillSnapshot(
                hidden: hidden, seqLen: tokens.count,
                perLayerInput: perLayer.map { $0[0..., 0..., idx, 0...] },
                sharedKV: prev)
            sharedKV[idx] = (step.rotatedK, step.values)
            eval(step.xNorm, step.preNormK, step.values, step.postNormH, step.hiddenOut)
            snapshots.append(PatchKVLayerSnapshot(
                layerIndex: layer.index, inputNormedH: step.xNorm, preNormK: step.preNormK,
                values: step.values, postNormH: step.postNormH))
            hidden = step.hiddenOut
        }
        return PatchKVPrefixSnapshot(prefixTokens: tokens, layers: snapshots)
    }

    public static func computeLowRankPatches(
        layerResiduals: [Int: (inputs: MLXArray, targetDelta: MLXArray)],
        config: PatchKVConfig = PatchKVConfig()
    ) throws(BasaltError) -> [Int: PatchKVLowRankResidual] {
        try config.validate(prefix: "patchkv")
        var patches: [Int: PatchKVLowRankResidual] = [:]
        for idx in layerResiduals.keys.sorted() {
            guard let pair = layerResiduals[idx], pair.inputs.dim(0) > 0 else { continue }
            patches[idx] = PatchKVMath.solveLowRankResidual(
                inputs: pair.inputs, targetDelta: pair.targetDelta,
                lambda: config.ridgeLambda, rank: config.patchRank)
        }
        return patches
    }

    public static func evaluateWithPatches(
        model: any LanguageModel,
        tokens: [Int],
        patchResiduals: [Int: PatchKVLowRankResidual] = [:],
        config: PatchKVConfig = PatchKVConfig()
    ) throws(BasaltError) -> MLXArray {
        try config.validate(prefix: "patchkv")
        guard !tokens.isEmpty, let graph = CoDesignModelGraph(model) else {
            throw .invalidRequestStructure(details: "patchkv: empty tokens or unsupported model architecture")
        }
        let tokenArray = MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)
        let logits = graph.forward(tokens: tokenArray, cache: nil, patchResiduals: patchResiduals)
        eval(logits)
        return logits
    }

    public static func evaluatePatchedSuffix(
        model: any LanguageModel,
        snapshot: PatchKVPrefixSnapshot,
        suffixTokens: [Int],
        kvDeltas: [Int: (k: PatchKVProjectionDelta?, v: PatchKVProjectionDelta?)],
        patchResiduals: [Int: PatchKVLowRankResidual] = [:],
        config: PatchKVConfig = PatchKVConfig()
    ) throws(BasaltError) -> (logits: MLXArray, recomputedPrefixTokens: Int) {
        try config.validate(prefix: "patchkv")
        guard !suffixTokens.isEmpty, let graph = CoDesignModelGraph(model), graph.layers.count == snapshot.layers.count else {
            throw .invalidRequestStructure(details: "patchkv: invalid suffix tokens or snapshot layer mismatch")
        }
        let prefixLen = snapshot.prefixTokens.count
        let suffixArray = MLXArray(suffixTokens.map(Int32.init)).reshaped(1, suffixTokens.count)
        var hidden = graph.embedInput(suffixArray)
        let perLayer = graph.projectPerLayerInputs(suffixArray, hidden: hidden)
        var sharedKV: [Int: (keys: MLXArray, values: MLXArray)] = [:]
        for idx in graph.layers.indices {
            let layer = graph.layers[idx]
            let (prefixK, prefixV): (MLXArray, MLXArray)
            if let sourceIdx = layer.kvSourceLayerIndex, let prev = sharedKV[sourceIdx] {
                (prefixK, prefixV) = prev
            } else {
                let pair = kvDeltas[layer.index]
                (prefixK, prefixV) = PatchKVMath.patchLayerKV(
                    cached: snapshot.layers[layer.index], kDelta: pair?.k, vDelta: pair?.v, layer: layer, prefixLen: prefixLen)
            }
            var stepCtx = CoDesignStepContext()
            stepCtx.prefixKeys = prefixK
            stepCtx.prefixValues = prefixV
            stepCtx.offset = prefixLen
            stepCtx.patchResidual = patchResiduals[layer.index]
            stepCtx.perLayerInput = perLayer.map { $0[0..., 0..., idx, 0...] }
            stepCtx.sharedKV = layer.kvSourceLayerIndex.flatMap { s in sharedKV[s].map { .regular(keys: $0.keys, values: $0.values) } }
            let step = layer.causalLayerAttention(hidden: hidden, context: stepCtx)
            hidden = step.hiddenOut
            if layer.kvSourceLayerIndex == nil {
                sharedKV[idx] = (concatenated([prefixK, step.layerKeys], axis: 2), concatenated([prefixV, step.layerValues], axis: 2))
            }
        }
        let logits = graph.projectLogits(hidden)
        eval(logits)
        return (logits, 0)
    }

    public static func compareLogits(
        _ candidate: MLXArray,
        against reference: MLXArray,
        recomputedPrefixTokens: Int,
        patchedLayers: Int
    ) -> PatchKVComparison {
        let diff = abs(candidate.asType(.float32) - reference.asType(.float32))
        let refNorm = sqrt(reference.asType(.float32).square().sum()).item(Float.self)
        let errNorm = sqrt(diff.square().sum()).item(Float.self)
        let maxAbs = diff.max().item(Float.self)
        let meanAbs = diff.mean().item(Float.self)
        return PatchKVComparison(
            maxAbsDiff: maxAbs,
            meanAbsDiff: meanAbs,
            relativeError: errNorm / max(refNorm, 1e-8),
            recomputedPrefixTokens: recomputedPrefixTokens,
            patchedLayers: patchedLayers
        )
    }
}
