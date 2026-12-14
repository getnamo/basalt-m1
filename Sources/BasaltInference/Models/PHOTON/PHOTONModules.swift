import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package final class PHOTONAttention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    let maxSpan: Int?
    let rope: RoPE

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm?
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm?

    package init(_ config: PHOTONConfiguration, maxSpan: Int? = nil) {
        self.heads = config.numHeads
        self.kvHeads = config.numKVHeads
        self.headDim = config.headDim
        self.scale = 1.0 / Float(config.headDim).squareRoot()
        self.maxSpan = maxSpan
        self.rope = RoPE(dimensions: config.headDim, traditional: false, base: config.ropeTheta)
        self._wq.wrappedValue = Linear(config.hiddenDim, config.numHeads * config.headDim, bias: false)
        self._wk.wrappedValue = Linear(config.hiddenDim, config.numKVHeads * config.headDim, bias: false)
        self._wv.wrappedValue = Linear(config.hiddenDim, config.numKVHeads * config.headDim, bias: false)
        self._wo.wrappedValue = Linear(config.numHeads * config.headDim, config.hiddenDim, bias: false)
        if config.qkNorm {
            self._qNorm.wrappedValue = RMSNorm(dimensions: config.headDim, eps: config.rmsNormEps)
            self._kNorm.wrappedValue = RMSNorm(dimensions: config.headDim, eps: config.rmsNormEps)
        } else {
            self._qNorm.wrappedValue = nil
            self._kNorm.wrappedValue = nil
        }
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        if let maxSpan {
            let currentOffset = cache?.offset ?? 0
            precondition(
                currentOffset + l <= maxSpan,
                "PHOTON chunk-local attention span \(currentOffset + l) exceeds bound \(maxSpan)"
            )
        }
        var rawQueries = wq(x).reshaped(b, l, heads, headDim)
        if let qNorm { rawQueries = qNorm(rawQueries) }
        var rawKeys = wk(x).reshaped(b, l, kvHeads, headDim)
        if let kNorm { rawKeys = kNorm(rawKeys) }
        let offset = cache?.ropeOffset
        let queries = applyRotaryPosition(
            rope,
            to: rawQueries.transposed(0, 2, 1, 3),
            offset: offset
        )
        let keys = applyRotaryPosition(
            rope,
            to: rawKeys.transposed(0, 2, 1, 3),
            offset: offset
        )
        let values = wv(x).reshaped(b, l, kvHeads, headDim).transposed(0, 2, 1, 3)
        let attended = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )
        return wo(attended.transposed(0, 2, 1, 3).reshaped(b, l, -1))
    }
}

package final class PHOTONMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear

    package init(dimensions: Int, hiddenDimensions: Int) {
        self._gate.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        self._up.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        self._down.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(silu(gate(x)) * up(x))
    }
}

package final class PHOTONSparseMoEBlock: Module, UnaryLayer {
    let numExperts: Int
    let topK: Int
    let scoreFunction: PHOTONRouterScoreFunction
    let normTopkProb: Bool
    let routedScalingFactor: Float

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_expert") var sharedExpert: PHOTONMLP?

    package init(hiddenDim: Int, spec: PHOTONSparseMoELevelSpec) {
        self.numExperts = spec.numExperts
        self.topK = spec.numExpertsPerToken
        self.scoreFunction = spec.scoreFunction
        self.normTopkProb = spec.normTopkProb
        self.routedScalingFactor = spec.routedScalingFactor
        self._gate.wrappedValue = Linear(hiddenDim, spec.numExperts, bias: false)
        self._switchMLP.wrappedValue = SwitchGLU(
            inputDims: hiddenDim,
            hiddenDims: spec.moeIntermediateDim,
            numExperts: spec.numExperts
        )
        if spec.sharedExpertIntermediateDim > 0 {
            self._sharedExpert.wrappedValue = PHOTONMLP(
                dimensions: hiddenDim,
                hiddenDimensions: spec.sharedExpertIntermediateDim
            )
        } else {
            self._sharedExpert.wrappedValue = nil
        }
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let logits = gate(x).asType(.float32)
        let safeLogits = MLX.where(isNaN(logits), MLXArray(-Float.infinity), logits)
        let scores = scoreFunction == .sigmoid
            ? sigmoid(safeLogits)
            : softmax(safeLogits, axis: -1, precise: true)
        let indices = stopGradient(
            argPartition(-scores, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
        ).asType(.int32)
        var weights = takeAlong(scores, indices, axis: -1)
        if normTopkProb {
            weights = weights / MLX.maximum(weights.sum(axis: -1, keepDims: true), Float(1e-12))
        }
        if routedScalingFactor != 1.0 {
            weights = weights * routedScalingFactor
        }
        let expertOut = switchMLP(x, indices)
        let combined = (expertOut.asType(.float32) * weights.expandedDimensions(axis: -1))
            .sum(axis: -2)
            .asType(x.dtype)
        if let sharedExpert {
            return combined + sharedExpert(x)
        }
        return combined
    }
}

package final class PHOTONTransformerBlock: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: PHOTONAttention
    @ModuleInfo(key: "mlp") var mlp: UnaryLayer
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    package init(
        _ config: PHOTONConfiguration,
        maxSpan: Int? = nil,
        moeSpec: PHOTONSparseMoELevelSpec? = nil
    ) {
        self._selfAttn.wrappedValue = PHOTONAttention(config, maxSpan: maxSpan)
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenDim, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenDim, eps: config.rmsNormEps)
        if let moeSpec {
            self._mlp.wrappedValue = PHOTONSparseMoEBlock(hiddenDim: config.hiddenDim, spec: moeSpec)
        } else {
            self._mlp.wrappedValue = PHOTONMLP(dimensions: config.hiddenDim, hiddenDimensions: config.intermediateDim)
        }
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        let h = x + selfAttn(inputLayerNorm(x), mask: mask, cache: cache)
        return h + mlp(postAttentionLayerNorm(h))
    }
}

package final class PHOTONContextChunker: Module {
    let chunkFactor: Int
    let inputDim: Int
    let outputDim: Int
    let chunkerType: PHOTONChunkerType

    @ModuleInfo(key: "proj") var proj: Linear?
    @ModuleInfo(key: "conv") var conv: Conv1d?

    package init(
        chunkFactor: Int,
        inputDim: Int,
        outputDim: Int,
        chunkerType: PHOTONChunkerType
    ) {
        self.chunkFactor = chunkFactor
        self.inputDim = inputDim
        self.outputDim = outputDim
        self.chunkerType = chunkerType
        switch chunkerType {
        case .concatenate:
            self._proj.wrappedValue = (chunkFactor * inputDim == outputDim)
                ? nil
                : Linear(chunkFactor * inputDim, outputDim, bias: true)
            self._conv.wrappedValue = nil
        case .linear:
            self._proj.wrappedValue = Linear(chunkFactor * inputDim, outputDim, bias: true)
            self._conv.wrappedValue = nil
        case .meanPool:
            self._proj.wrappedValue = (inputDim == outputDim)
                ? nil
                : Linear(inputDim, outputDim, bias: false)
            self._conv.wrappedValue = nil
        case .conv1d:
            self._proj.wrappedValue = nil
            self._conv.wrappedValue = Conv1d(
                inputChannels: inputDim,
                outputChannels: outputDim,
                kernelSize: chunkFactor,
                stride: chunkFactor,
                padding: 0,
                bias: true
            )
        }
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let seqLen = x.dim(1)
        precondition(seqLen.isMultiple(of: chunkFactor), "PHOTON chunker input length \(seqLen) must be divisible by C_l=\(chunkFactor)")
        let chunks = seqLen / chunkFactor
        guard chunks > 0 else {
            return MLXArray.zeros([b, 0, outputDim], dtype: x.dtype)
        }
        switch chunkerType {
        case .concatenate:
            let packed = x.reshaped(b, chunks, chunkFactor * inputDim)
            return proj.map { $0(packed) } ?? packed
        case .linear:
            return proj!(x.reshaped(b, chunks, chunkFactor * inputDim))
        case .meanPool:
            let pooled = x.reshaped(b, chunks, chunkFactor, inputDim).mean(axis: 2)
            return proj.map { $0(pooled) } ?? pooled
        case .conv1d:
            return conv!(x)
        }
    }
}

package final class PHOTONCausalContextEncoder: Module {
    @ModuleInfo(key: "layers") var layers: [PHOTONTransformerBlock]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    package init(_ config: PHOTONConfiguration, moeSpec: PHOTONSparseMoELevelSpec?) {
        self._layers.wrappedValue = (0 ..< config.numLayers).map { _ in
            PHOTONTransformerBlock(config, maxSpan: nil, moeSpec: moeSpec)
        }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenDim, eps: config.rmsNormEps)
    }

    package func callAsFunction(_ x: MLXArray, caches: [KVCache]?) -> MLXArray {
        var h = x
        let mask = makeAttentionMask(n: x.dim(1), cache: caches?.first, windowSize: nil)
        for (idx, layer) in layers.enumerated() {
            let layerCache = caches.flatMap { idx < $0.count ? $0[idx] : nil }
            h = layer(h, mask: mask, cache: layerCache)
        }
        return norm(h)
    }
}

package final class PHOTONContextConverter: Module {
    let conditioningLength: Int
    let inputDim: Int
    let outputDim: Int
    let converterType: PHOTONConverterType

    @ModuleInfo(key: "conv") var conv: Conv1d?
    @ModuleInfo(key: "proj") var proj: Linear?
    @ModuleInfo(key: "up_proj") var upProj: Linear?

    package init(
        conditioningLength: Int,
        inputDim: Int,
        outputDim: Int,
        converterType: PHOTONConverterType
    ) {
        self.conditioningLength = conditioningLength
        self.inputDim = inputDim
        self.outputDim = outputDim
        self.converterType = converterType
        let expandedDim = conditioningLength * outputDim
        switch converterType {
        case .conv1d:
            self._conv.wrappedValue = Conv1d(
                inputChannels: inputDim,
                outputChannels: expandedDim,
                kernelSize: 1,
                stride: 1,
                padding: 0,
                bias: true
            )
            self._proj.wrappedValue = nil
            self._upProj.wrappedValue = nil
        case .linear:
            self._conv.wrappedValue = nil
            self._proj.wrappedValue = Linear(inputDim, expandedDim, bias: false)
            self._upProj.wrappedValue = nil
        case .mlp:
            self._conv.wrappedValue = nil
            self._proj.wrappedValue = Linear(inputDim, inputDim, bias: false)
            self._upProj.wrappedValue = Linear(inputDim, expandedDim, bias: false)
        }
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (b, m) = (x.dim(0), x.dim(1))
        let expanded: MLXArray
        switch converterType {
        case .conv1d:
            expanded = conv!(x)
        case .linear:
            expanded = proj!(x)
        case .mlp:
            expanded = upProj!(silu(proj!(x)))
        }
        return expanded.reshaped(b, m, conditioningLength, outputDim)
    }
}

package final class PHOTONChunkLocalDecoder: Module {
    let conditioningLength: Int
    let chunkFactor: Int
    let maxSpan: Int

    @ModuleInfo(key: "layers") var layers: [PHOTONTransformerBlock]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    package init(
        _ config: PHOTONConfiguration,
        levelIndex: Int,
        moeSpec: PHOTONSparseMoELevelSpec?
    ) {
        let condLen = config.conditioningLengths[levelIndex]
        let chunk = config.chunkFactors[levelIndex]
        let span = condLen + chunk
        self.conditioningLength = condLen
        self.chunkFactor = chunk
        self.maxSpan = span
        self._layers.wrappedValue = (0 ..< config.numLayers).map { _ in
            PHOTONTransformerBlock(config, maxSpan: span, moeSpec: moeSpec)
        }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenDim, eps: config.rmsNormEps)
    }

    package func callAsFunction(_ x: MLXArray, caches: [KVCache]?) -> MLXArray {
        var h = x
        let seqLen = x.dim(1)
        let currentOffset = caches?.first?.offset ?? 0
        precondition(
            currentOffset + seqLen <= maxSpan,
            "PHOTON local decoder sequence \(currentOffset + seqLen) exceeds bounded span \(maxSpan)"
        )
        let mask = makeAttentionMask(n: seqLen, cache: caches?.first, windowSize: maxSpan)
        for (idx, layer) in layers.enumerated() {
            let layerCache = caches.flatMap { idx < $0.count ? $0[idx] : nil }
            h = layer(h, mask: mask, cache: layerCache)
        }
        return norm(h)
    }

    package func decodeParallelChunks(
        conditioning: MLXArray,
        history: MLXArray?
    ) -> MLXArray {
        let (b, m, r, d) = (conditioning.dim(0), conditioning.dim(1), conditioning.dim(2), conditioning.dim(3))
        precondition(r == conditioningLength, "Conditioning length mismatch: expected \(conditioningLength), got \(r)")
        let sequence: MLXArray
        if let history, history.dim(2) > 0 {
            precondition(
                r + history.dim(2) <= maxSpan,
                "Parallel chunk length \(r + history.dim(2)) exceeds bound \(maxSpan)"
            )
            sequence = concatenated([conditioning, history], axis: 2)
        } else {
            sequence = conditioning
        }
        let totalLocal = sequence.dim(2)
        let flat = sequence.reshaped(b * m, totalLocal, d)
        let decoded = callAsFunction(flat, caches: nil).reshaped(b, m, totalLocal, d)
        return decoded[0..., 0..., (r - 1) ..< totalLocal, 0...]
    }
}

package final class PHOTONHierarchyLevel: Module {
    let levelIndex: Int
    let chunkFactor: Int
    let conditioningLength: Int

    @ModuleInfo(key: "chunker") var chunker: PHOTONContextChunker
    @ModuleInfo(key: "encoder") var encoder: PHOTONCausalContextEncoder
    @ModuleInfo(key: "converter") var converter: PHOTONContextConverter
    @ModuleInfo(key: "decoder") var decoder: PHOTONChunkLocalDecoder
    @ParameterInfo(key: "start_latent") var startLatent: MLXArray

    package init(_ config: PHOTONConfiguration, levelIndex: Int) {
        self.levelIndex = levelIndex
        let chunkFactor = config.chunkFactors[levelIndex]
        let condLen = config.conditioningLengths[levelIndex]
        let chunkerInputDim = levelIndex == 0 ? config.resolvedEncoderEmbedDim : config.hiddenDim
        let moeSpec = config.moeSpec(at: levelIndex)
        self.chunkFactor = chunkFactor
        self.conditioningLength = condLen
        self._chunker.wrappedValue = PHOTONContextChunker(
            chunkFactor: chunkFactor,
            inputDim: chunkerInputDim,
            outputDim: config.hiddenDim,
            chunkerType: config.chunkerType
        )
        self._encoder.wrappedValue = PHOTONCausalContextEncoder(config, moeSpec: moeSpec)
        self._converter.wrappedValue = PHOTONContextConverter(
            conditioningLength: condLen,
            inputDim: config.hiddenDim,
            outputDim: config.hiddenDim,
            converterType: config.converterType
        )
        self._decoder.wrappedValue = PHOTONChunkLocalDecoder(config, levelIndex: levelIndex, moeSpec: moeSpec)
        self._startLatent.wrappedValue = MLXRandom.normal([1, 1, config.hiddenDim]) * 0.02
    }
}

public struct PHOTONRuntimeKVSnapshot: Sendable, Equatable {
    public let encoderKVPositionsPerLevel: [Int]
    public let encoderKVBytesPerLevel: [Int64]
    public let decoderWindowPositionsPerLevel: [Int]
    public let decoderKVBytesPerLevel: [Int64]
    public let scratchBytes: Int64
    public let totalBytes: Int64
    public let lowerEncoderLevelsReleased: Bool
}

final class PHOTONSlotKVCache: KVCache {
    weak var owner: PHOTONLevelCache?
    let layerIndex: Int
    let isDecoder: Bool

    init(owner: PHOTONLevelCache, layerIndex: Int, isDecoder: Bool) {
        self.owner = owner
        self.layerIndex = layerIndex
        self.isDecoder = isDecoder
    }

    var offset: Int {
        get { owner?.layerKVLength(layerIndex: layerIndex, isDecoder: isDecoder) ?? 0 }
        set {}
    }

    var maxSize: Int? {
        isDecoder ? owner?.maxDecoderSpan : nil
    }

    var isTrimmable: Bool { false }
    func isTrimmable(after positions: Int) -> Bool { false }
    func innerState() -> [MLXArray] { [] }

    var state: [MLXArray] {
        get { [] }
        set {}
    }

    var metaState: [String] {
        get { [String(offset)] }
        set {}
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        guard let owner else { return (keys, values) }
        return owner.appendLayerKV(layerIndex: layerIndex, isDecoder: isDecoder, keys: keys, values: values)
    }

    @discardableResult
    func trim(_ n: Int) -> Int { 0 }

    func makeMask(
        n: Int,
        windowSize: Int?,
        returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if n == 1 { return .none }
        if returnArray || (windowSize != nil && n > windowSize!) {
            return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
        }
        return .causal
    }

    func copy() -> any KVCache {
        PHOTONSlotKVCache(
            owner: owner ?? PHOTONLevelCache(numLayers: 1, chunkFactor: 1, maxDecoderSpan: 2),
            layerIndex: layerIndex,
            isDecoder: isDecoder
        )
    }
}
