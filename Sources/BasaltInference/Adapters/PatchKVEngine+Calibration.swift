import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension PatchKVEngine {
    package static func calibrateCompressedKVPatch(
        model: any LanguageModel,
        hints: CoDesignModelHints?,
        tokens: [Int],
        kvBits: Int?,
        kvGroupSize: Int = 64,
        kvMode: QuantizationMode = .affine,
        config: PatchKVConfig = PatchKVConfig()
    ) throws(BasaltError) -> [Int: PatchKVLowRankResidual] {
        try config.validate(prefix: "patchkv")
        guard tokens.count >= 2, let graph = CoDesignModelGraph(model, hints: hints) else {
            throw .invalidRequestStructure(details: "patchkv: empty tokens or unsupported model architecture")
        }
        let calLen = min(tokens.count, max(8, min(96, config.maxChunkTokens)))
        let tokArr = MLXArray(tokens.prefix(calLen).map(Int32.init)).reshaped(1, calLen)
        var hiddenExact = graph.embedInput(tokArr)
        var hiddenComp = hiddenExact
        let perLayer = graph.projectPerLayerInputs(tokArr, hidden: hiddenExact)
        var sharedExact: [Int: (keys: MLXArray, values: MLXArray)] = [:]
        var sharedComp: [Int: (keys: MLXArray, values: MLXArray)] = [:]
        var patches: [Int: PatchKVLowRankResidual] = [:]
        let bits = kvBits ?? 4
        for idx in graph.layers.indices {
            let layer = graph.layers[idx]
            let pleSlice = perLayer.map { $0[0..., 0..., idx, 0...] }
            var exactCtx = CoDesignStepContext()
            exactCtx.perLayerInput = pleSlice
            exactCtx.sharedKV = layer.kvSourceLayerIndex.flatMap { s in sharedExact[s].map { .regular(keys: $0.keys, values: $0.values) } }
            let exact = layer.causalLayerAttention(hidden: hiddenExact, context: exactCtx)
            if case .regular(let kE, let vE) = exact.kvState { sharedExact[idx] = (kE, vE) }
            let (compKV, compAttnOut) = compressedAttentionStep(
                layer: layer, hidden: hiddenComp, seqLen: calLen,
                spec: CalKVSpec(bits: bits, groupSize: kvGroupSize, mode: kvMode),
                sharedKV: layer.kvSourceLayerIndex.flatMap { sharedComp[$0] }.map { CalKVState(keys: $0.keys, values: $0.values) })
            sharedComp[idx] = compKV
            let midComp = layer.architecture == .standard ? (hiddenComp + compAttnOut) : (hiddenComp + layer.postNorm(compAttnOut))
            let mlpInComp = (layer.architecture == .standard ? layer.postNorm : (layer.preFeedforwardNorm ?? layer.postNorm))(midComp)
            if let gate = layer.mlpGate, let up = layer.mlpUp, let down = layer.mlpDown {
                let exactShared = layer.kvSourceLayerIndex.flatMap { sharedExact[$0] }
                let exactMLP = layer.applyMLP(exactNormInput(layer: layer, hiddenBeforeAttn: hiddenExact, ple: pleSlice, sharedKV: exactShared), patchResidual: nil)
                let g = layer.architecture == .standard ? silu(gate(mlpInComp)) : geluApproximate(gate(mlpInComp))
                let z = g * up(mlpInComp)
                let baseMLP = down(z)
                let residual = PatchKVMath.solveLowRankResidual(
                    inputs: z.reshaped(calLen, -1),
                    targetDelta: (exactMLP - baseMLP).reshaped(calLen, -1),
                    lambda: config.ridgeLambda, rank: config.patchRank)
                patches[layer.index] = residual
                let fixedMLP = baseMLP + residual.apply(to: z)
                hiddenComp = completeResidual(layer: layer, mid: midComp, mlpOut: fixedMLP, ple: pleSlice)
            } else {
                hiddenComp = layer.finishLayer(hidden: hiddenComp, attnOut: compAttnOut, patchResidual: nil, perLayerInput: pleSlice)
            }
            hiddenExact = exact.hiddenOut
            if idx % 4 == 3 { eval(hiddenExact, hiddenComp) }
        }
        return patches
    }

    private static func exactNormInput(
        layer: CoDesignAttentionLayer, hiddenBeforeAttn: MLXArray, ple: MLXArray?, sharedKV: (keys: MLXArray, values: MLXArray)?
    ) -> MLXArray {
        layer.prefillSnapshot(hidden: hiddenBeforeAttn, seqLen: hiddenBeforeAttn.dim(1), perLayerInput: ple, sharedKV: sharedKV).postNormH
    }

    private static func completeResidual(
        layer: CoDesignAttentionLayer, mid: MLXArray, mlpOut: MLXArray, ple: MLXArray?
    ) -> MLXArray {
        var out = mid + (layer.architecture == .standard ? mlpOut : (layer.postFeedforwardNorm?(mlpOut) ?? mlpOut))
        if let gate = layer.perLayerGate, let proj = layer.perLayerProj, let norm = layer.postPerLayerNorm, let ple {
            out = out + norm(proj(geluApproximate(gate(out)) * ple))
        }
        if let scalar = layer.layerScalar { out = out * scalar.asType(out.dtype) }
        return out
    }

    private struct CalKVSpec {
        let bits: Int
        let groupSize: Int
        let mode: QuantizationMode
    }

    private struct CalKVState {
        let keys: MLXArray
        let values: MLXArray
    }

    private static func compressedAttentionStep(
        layer: CoDesignAttentionLayer, hidden: MLXArray, seqLen: Int,
        spec: CalKVSpec, sharedKV: CalKVState?
    ) -> (kv: (keys: MLXArray, values: MLXArray), attnOut: MLXArray) {
        let xNorm = layer.inputNorm(hidden)
        var queries = layer.q(xNorm).reshaped(1, seqLen, layer.attentionHeads, layer.headDim)
        if let qNorm = layer.qNorm { queries = qNorm(queries) }
        queries = layer.rope(queries.transposed(0, 2, 1, 3), offset: 0)
        let (kHat, vHat): (MLXArray, MLXArray)
        if let sharedKV {
            (kHat, vHat) = (sharedKV.keys, sharedKV.values)
        } else if let kProj = layer.k {
            let kHeads = kProj(xNorm).reshaped(1, seqLen, layer.kvHeads, layer.headDim)
            let kNormed = (layer.kNorm?(kHeads) ?? kHeads).transposed(0, 2, 1, 3)
            let rotK = layer.rope(kNormed, offset: 0)
            let rawV: MLXArray
            if layer.kEqV {
                rawV = layer.applyVNorm(kHeads).transposed(0, 2, 1, 3)
            } else if let vProj = layer.v {
                let vH = vProj(xNorm).reshaped(1, seqLen, layer.kvHeads, layer.headDim)
                rawV = layer.applyVNorm(vH).transposed(0, 2, 1, 3)
            } else {
                rawV = rotK
            }
            let effectiveGroup = [128, 64, 32].first(where: { $0 <= spec.groupSize && layer.headDim % $0 == 0 })
            if let effectiveGroup {
                let (kq, ks, kb) = MLX.quantized(rotK, groupSize: effectiveGroup, bits: spec.bits, mode: spec.mode)
                let (vq, vs, vb) = MLX.quantized(rawV, groupSize: effectiveGroup, bits: spec.bits, mode: spec.mode)
                kHat = MLX.dequantized(kq, scales: ks, biases: kb, groupSize: effectiveGroup, bits: spec.bits, mode: spec.mode, dtype: rotK.dtype)
                vHat = MLX.dequantized(vq, scales: vs, biases: vb, groupSize: effectiveGroup, bits: spec.bits, mode: spec.mode, dtype: rawV.dtype)
            } else {
                (kHat, vHat) = (rotK, rawV)
            }
        } else {
            let empty = MLXArray.zeros([1, layer.kvHeads, seqLen, layer.headDim], dtype: xNorm.dtype)
            (kHat, vHat) = (empty, empty)
        }
        let mask = layer.attentionMaskMode(seqLen: seqLen, keyLen: kHat.dim(2))
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries, keys: kHat, values: vHat, scale: layer.attentionScale, mask: mask)
        let attnOut = layer.o(attended.transposed(0, 2, 1, 3).reshaped(1, seqLen, -1))
        return ((kHat, vHat), attnOut)
    }
}
