import Foundation
import MLX
import MLXLMCommon
import MLXNN

private let compiledScaleRMSNorm: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile(
    shapeless: true
) { args in
    let (x, scale, weight, epsArr) = (args[0], args[1], args[2], args[3])
    let xs = x.asType(.float32) * scale
    let inv = rsqrt((xs * xs).mean(axis: -1, keepDims: true) + epsArr)
    return [(xs * inv * weight.asType(.float32)).asType(x.dtype)]
}

private let compiledScaleVector: @Sendable (MLXArray, MLXArray) -> MLXArray = MLX.compile(
    shapeless: true
) { x, scale in
    (x.asType(.float32) * scale).asType(x.dtype)
}

private let compiledMLAFinalizeGate: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile(
    shapeless: true
) { args in
    let (reshaped, gate, gateScale, outScale) = (args[0], args[1], args[2], args[3])
    let scaled = reshaped.asType(.float32) * sigmoid(gate.asType(.float32) * gateScale) * outScale
    return [scaled.asType(reshaped.dtype)]
}

private let compiledMLAFinalizeNoGate: @Sendable (MLXArray, MLXArray) -> MLXArray = MLX.compile(
    shapeless: true
) { reshaped, outScale in
    (reshaped.asType(.float32) * outScale).asType(reshaped.dtype)
}

package final class Raon1MLA: Module {
    private let unitScale = Raon1ScalarOne()

    package let numHeads: Int
    package let qkNopeHeadDim: Int
    package let qkRopeHeadDim: Int
    package let vHeadDim: Int
    package let kvLoraRank: Int
    package let qLoraRank: Int
    package let scale: Float
    package var useFusedDecodeKernel: Bool = true
    package var useFusedPrefillKernel: Bool = true
    package var useFusedProjections: Bool = true

    @ModuleInfo(key: "q_a_proj") package var qAProj: Linear
    @ModuleInfo(key: "q_a_layernorm") package var qALayerNorm: RMSNorm
    @ModuleInfo(key: "q_b_proj") package var qBProj: Linear
    @ModuleInfo(key: "kv_a_proj_with_mqa") package var kvAProjWithMqa: Linear
    @ModuleInfo(key: "kv_a_layernorm") package var kvALayerNorm: RMSNorm
    @ModuleInfo(key: "embed_q") package var embedQ: Module
    @ModuleInfo(key: "unembed_out") package var unembedOut: Module
    @ModuleInfo(key: "g_proj") package var gProj: Linear?
    @ModuleInfo(key: "o_proj") package var oProj: Linear
    private var cachedInProj: Raon1FusedLinear?
    private var inProjChecked = false

    package init(_ config: Raon1Configuration) {
        self.numHeads = config.numAttentionHeads
        self.qkNopeHeadDim = config.qkNopeHeadDim
        self.qkRopeHeadDim = config.qkRopeHeadDim
        self.vHeadDim = config.vHeadDim
        self.kvLoraRank = config.kvLoraRank
        self.qLoraRank = config.qLoraRank
        self.scale = pow(Float(config.qkNopeHeadDim + config.qkRopeHeadDim), -0.5)

        let hidden = config.hiddenSize
        self._qAProj.wrappedValue = Linear(hidden, config.qLoraRank, bias: false)
        self._qALayerNorm.wrappedValue = RMSNorm(dimensions: config.qLoraRank, eps: config.mlaLatentNormEps)
        self._qBProj.wrappedValue = Linear(config.qLoraRank, numHeads * config.qkHeadDim, bias: false)
        self._kvAProjWithMqa.wrappedValue = Linear(hidden, kvLoraRank + qkRopeHeadDim, bias: false)
        self._kvALayerNorm.wrappedValue = RMSNorm(dimensions: kvLoraRank, eps: config.mlaLatentNormEps)
        self._embedQ.wrappedValue = Raon1MultiLinear(
            inputDims: qkNopeHeadDim,
            outputDims: kvLoraRank,
            numHeads: numHeads
        )
        self._unembedOut.wrappedValue = Raon1MultiLinear(
            inputDims: kvLoraRank,
            outputDims: vHeadDim,
            numHeads: numHeads
        )
        self._gProj.wrappedValue = config.mlaUseOutputGate
            ? Linear(hidden, numHeads * vHeadDim, bias: false)
            : nil
        self._oProj.wrappedValue = Linear(numHeads * vHeadDim, hidden, bias: false)
        super.init()
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        cachedInProj = nil
        inProjChecked = false
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public override func updateModule(key: String, _ value: Any) throws {
        cachedInProj = nil
        inProjChecked = false
        try super.updateModule(key: key, value)
    }

    private func resolvedInProj() -> Raon1FusedLinear? {
        guard useFusedProjections, !training else { return nil }
        if inProjChecked { return cachedInProj }
        let targets: [Linear] = gProj.map { [qAProj, kvAProjWithMqa, $0] } ?? [qAProj, kvAProjWithMqa]
        cachedInProj = Raon1FusedLinear.build(targets)
        inProjChecked = true
        return cachedInProj
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode = .none,
        cache: KVCache? = nil
    ) -> MLXArray {
        let p = projectQueryAndKV(x)
        let out: MLXArray
        if let qCache = cache as? QuantizedKVCacheProtocol {
            out = attendQuantized(p, cache: qCache, mask: mask)
        } else {
            out = attendStandard(p, cache: cache, mask: mask)
        }
        return finalizeOutput(out, gate: p.gate, gateScale: p.gateScale, batch: p.batch, length: p.length)
    }

    private func projectQueryAndKV(_ x: MLXArray) -> Raon1MLAProjection {
        let batch = x.dim(0)
        let length = x.dim(1)
        if Device.defaultDevice() == .gpu && x.dtype != .float64 && !training,
           let fused = resolvedInProj() {
            return projectFusedQueryAndKV(x, fused: fused, batch: batch, length: length)
        }
        let qa = qAProj(x)
        let q = qBProj(qALayerNorm(qa))
            .reshaped(batch, length, numHeads, qkNopeHeadDim + qkRopeHeadDim)
            .transposed(0, 2, 1, 3)
        let qParts = split(q, indices: [qkNopeHeadDim], axis: -1)
        let kva = kvAProjWithMqa(x)
        let kvParts = split(kva, indices: [kvLoraRank], axis: -1)
        let latent = kvALayerNorm(kvParts[0]).expandedDimensions(axis: 1)
        let extra = kvParts[1].expandedDimensions(axis: 1)
        let gate = gProj.map { $0(x) }
        return Raon1MLAProjection(
            qNope: qParts[0],
            qExtra: qParts[1],
            latent: latent,
            extra: extra,
            gate: gate,
            gateScale: unitScale.array,
            batch: batch,
            length: length
        )
    }

    private func projectFusedQueryAndKV(
        _ x: MLXArray,
        fused: Raon1FusedLinear,
        batch: Int,
        length: Int
    ) -> Raon1MLAProjection {
        let stacked = fused.callUnscaled(x)
        let splitIndices = gProj != nil
            ? [qLoraRank, qLoraRank + kvLoraRank, qLoraRank + kvLoraRank + qkRopeHeadDim]
            : [qLoraRank, qLoraRank + kvLoraRank]
        let chunks = split(stacked, indices: splitIndices, axis: -1)
        let qNormed = compiledScaleRMSNorm([
            chunks[0],
            fused.scale(at: 0),
            qALayerNorm.weight,
            MLXArray(qALayerNorm.eps, dtype: .float32),
        ])[0]
        let q = qBProj(qNormed)
            .reshaped(batch, length, numHeads, qkNopeHeadDim + qkRopeHeadDim)
            .transposed(0, 2, 1, 3)
        let qParts = split(q, indices: [qkNopeHeadDim], axis: -1)
        let kvScale = fused.scale(at: 1)
        let latent = compiledScaleRMSNorm([
            chunks[1],
            kvScale,
            kvALayerNorm.weight,
            MLXArray(kvALayerNorm.eps, dtype: .float32),
        ])[0].expandedDimensions(axis: 1)
        let extraRaw = fused.globalScales[1].map { compiledScaleVector(chunks[2], $0) } ?? chunks[2]
        let gate = gProj != nil ? chunks[3] : nil
        return Raon1MLAProjection(
            qNope: qParts[0],
            qExtra: qParts[1],
            latent: latent,
            extra: extraRaw.expandedDimensions(axis: 1),
            gate: gate,
            gateScale: gProj != nil ? fused.scale(at: 2) : unitScale.array,
            batch: batch,
            length: length
        )
    }
}

private struct Raon1MLAProjection {
    let qNope: MLXArray
    let qExtra: MLXArray
    let latent: MLXArray
    let extra: MLXArray
    let gate: MLXArray?
    let gateScale: MLXArray
    let batch: Int
    let length: Int
}

extension Raon1MLA {
    private func attendStandard(
        _ p: Raon1MLAProjection,
        cache: KVCache?,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        var latent = p.latent
        var extra = p.extra
        if let cache {
            (latent, extra) = cache.update(keys: latent, values: extra)
        }
        let keyLength = latent.dim(2)
        if p.length == 1 && (cache == nil || keyLength == 1) {
            let latentHead = broadcast(latent, to: [p.batch, numHeads, 1, kvLoraRank])
            return Raon1MLAAbsorption.project(unembedOut, latentHead)
        }
        if let fusedOut = attendFusedStandard(p, latent: latent, extra: extra, mask: mask) {
            return fusedOut
        }
        let rawPe = matmul(p.qExtra * scale, extra.swappedAxes(-1, -2))
        let peScores = Self.applyMask(rawPe, mask: mask, queryLength: p.length, keyLength: keyLength)
        if p.length == 1 {
            let qAbs = Raon1MLAAbsorption.project(embedQ, p.qNope)
            let latentOut = MLXFast.scaledDotProductAttention(
                queries: qAbs, keys: latent, values: latent, scale: scale, mask: .array(peScores)
            )
            return Raon1MLAAbsorption.project(unembedOut, latentOut)
        }
        let key = Raon1MLAAbsorption.project(embedQ, latent, transpose: false)
        let value = Raon1MLAAbsorption.project(unembedOut, latent)
        return MLXFast.scaledDotProductAttention(
            queries: p.qNope, keys: key, values: value, scale: scale, mask: .array(peScores)
        )
    }

    private func attendFusedStandard(
        _ p: Raon1MLAProjection,
        latent: MLXArray,
        extra: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray? {
        guard !training, !Raon1MLAKernel.isDisabled else { return nil }
        if p.length == 1 && useFusedDecodeKernel && Self.maskIsNoneOrCausal(mask) {
            let qAbs = Raon1MLAAbsorption.project(embedQ, p.qNope)
            guard Raon1MLAKernel.canUseKernel(qAbs: qAbs, qExtra: p.qExtra, latent: latent, extra: extra) else {
                return nil
            }
            let latentOut = Raon1MLAKernel.run(qAbs: qAbs, qExtra: p.qExtra, latent: latent, extra: extra, scale: scale)
            return Raon1MLAAbsorption.project(unembedOut, latentOut)
        }
        let allowPrefill = (p.length > 1 && useFusedPrefillKernel) || (p.length == 1 && useFusedDecodeKernel)
        guard allowPrefill,
              Raon1MLAKernel.canUsePrefillKernel(
                  qShape: p.qNope.shape,
                  qExtraShape: p.qExtra.shape,
                  latentShape: latent.shape,
                  extraShape: extra.shape,
                  dtype: p.qNope.dtype,
                  mask: mask
              )
        else {
            return nil
        }
        let qAbs = Raon1MLAAbsorption.project(embedQ, p.qNope)
        guard let latentOut = Raon1MLAKernel.runPrefill(
            Raon1MLAPrefillInputs(
                qAbs: qAbs,
                qExtra: p.qExtra,
                latent: latent,
                extra: extra,
                scale: scale,
                mask: mask
            ).forcingCausalWithArrayMask(p.length > 1)
        ) else {
            return nil
        }
        return Raon1MLAAbsorption.project(unembedOut, latentOut)
    }

    private func attendQuantized(
        _ p: Raon1MLAProjection,
        cache: QuantizedKVCacheProtocol,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let (qLatent, qExtraCache) = cache.updateQuantized(keys: p.latent, values: p.extra)
        let keyLength = qExtraCache.0.dim(2)
        if p.length == 1 && keyLength == 1 {
            let deqLatent = dequantizeLatent(qLatent, cache: cache, dtype: p.qNope.dtype)
            let latentHead = broadcast(deqLatent, to: [p.batch, numHeads, 1, kvLoraRank])
            return Raon1MLAAbsorption.project(unembedOut, latentHead)
        }
        let rawPe = quantizedMM(
            p.qExtra * scale, qExtraCache.0, scales: qExtraCache.1, biases: qExtraCache.2,
            transpose: true, groupSize: cache.groupSize, bits: cache.bits, mode: cache.mode
        )
        let peScores = Self.applyMask(rawPe, mask: mask, queryLength: p.length, keyLength: keyLength)
        if p.length == 1 {
            let qAbs = Raon1MLAAbsorption.project(embedQ, p.qNope)
            var scores = quantizedMM(
                qAbs * scale, qLatent.0, scales: qLatent.1, biases: qLatent.2,
                transpose: true, groupSize: cache.groupSize, bits: cache.bits, mode: cache.mode
            )
            scores = softmax(scores + peScores, axis: -1, precise: true)
            let latentOut = quantizedMM(
                scores, qLatent.0, scales: qLatent.1, biases: qLatent.2,
                transpose: false, groupSize: cache.groupSize, bits: cache.bits, mode: cache.mode
            )
            return Raon1MLAAbsorption.project(unembedOut, latentOut)
        }
        let deqLatent = dequantizeLatent(qLatent, cache: cache, dtype: p.qNope.dtype)
        let key = Raon1MLAAbsorption.project(embedQ, deqLatent, transpose: false)
        let value = Raon1MLAAbsorption.project(unembedOut, deqLatent)
        return MLXFast.scaledDotProductAttention(
            queries: p.qNope, keys: key, values: value, scale: scale, mask: .array(peScores)
        )
    }

    private func dequantizeLatent(
        _ qLatent: (MLXArray, MLXArray, MLXArray?),
        cache: QuantizedKVCacheProtocol,
        dtype: DType
    ) -> MLXArray {
        dequantized(
            qLatent.0, scales: qLatent.1, biases: qLatent.2,
            groupSize: cache.groupSize, bits: cache.bits, mode: cache.mode
        ).asType(dtype)
    }
}

extension Raon1MLA {
    private func finalizeOutput(
        _ out: MLXArray,
        gate: MLXArray?,
        gateScale: MLXArray,
        batch: Int,
        length: Int
    ) -> MLXArray {
        var reshaped = out.transposed(0, 2, 1, 3).reshaped(batch, length, -1)
        let useCompiled = Device.defaultDevice() == .gpu && reshaped.dtype != .float64 && !training
        let foldO = useCompiled && Raon1GlobalScaledLinear.canFoldOutputScale(oProj, dtype: reshaped.dtype)
        let oScale = foldO ? (Raon1GlobalScaledLinear.globalScaleArray(for: oProj) ?? unitScale.array) : unitScale.array
        if useCompiled {
            if let gate {
                reshaped = compiledMLAFinalizeGate([reshaped, gate, gateScale, oScale])[0]
            } else if foldO {
                reshaped = compiledMLAFinalizeNoGate(reshaped, oScale)
            }
            return foldO ? (oProj as! Raon1GlobalScaledLinear).callUnscaled(reshaped) : oProj(reshaped)
        }
        if let gate {
            reshaped = reshaped * sigmoid(gate)
        }
        return oProj(reshaped)
    }

    private static func applyMask(
        _ peScores: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        queryLength: Int,
        keyLength: Int
    ) -> MLXArray {
        let extraMask: MLXArray?
        switch mask {
        case .none:
            return peScores
        case .causal:
            extraMask = nil
        case .array(let array):
            extraMask = array
        case .arrays(let arrays):
            extraMask = arrays.first
        }
        let withExtra = applyExtraMask(peScores, extraMask: extraMask)
        guard queryLength > 1 else { return withExtra }
        let qOffset = max(0, keyLength - queryLength)
        let qPos = MLXArray(Int32(qOffset) ..< Int32(qOffset + queryLength)).reshaped(1, 1, queryLength, 1)
        let kPos = MLXArray(Int32(0) ..< Int32(keyLength)).reshaped(1, 1, 1, keyLength)
        let causal = kPos .<= qPos
        return MLX.where(causal, withExtra, MLXArray.maskFill(for: peScores.dtype))
    }

    private static func maskIsNoneOrCausal(_ mask: MLXFast.ScaledDotProductAttentionMaskMode) -> Bool {
        switch mask {
        case .none, .causal: true
        case .array, .arrays: false
        }
    }

    private static func applyExtraMask(_ scores: MLXArray, extraMask: MLXArray?) -> MLXArray {
        guard let extraMask else { return scores }
        if extraMask.dtype == .bool {
            return MLX.where(extraMask, scores, MLXArray.maskFill(for: scores.dtype))
        }
        return scores + extraMask.asType(scores.dtype)
    }
}
