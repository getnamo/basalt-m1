import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

final class FLUNGRMSNorm: Module, UnaryLayer {
    @ParameterInfo(key: "scale") var scale: MLXArray
    let eps: Float

    init(dimensions: Int, eps: Float = 1e-6) {
        self._scale.wrappedValue = MLXArray.ones([dimensions], dtype: .float32)
        self.eps = eps
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xFloat = x.asType(.float32)
        let rrms = rsqrt(mean(xFloat * xFloat, axis: -1, keepDims: true) + eps)
        let normed = (xFloat * rrms).asType(x.dtype)
        let weight = scale.dtype == x.dtype ? scale : scale.asType(x.dtype)
        return normed * weight
    }
}

final class FLUNGGatedActivation: Module, UnaryLayer {
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let parts = x.split(parts: 2, axis: -1)
        return silu(parts[0]) * parts[1]
    }
}

final class FLUNGGELUActivation: Module, UnaryLayer {
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        gelu(x)
    }
}

final class FLUNGMLPEmbedder: Module {
    @ModuleInfo(key: "in_layer") var inLayer: Linear
    @ModuleInfo(key: "out_layer") var outLayer: Linear

    init(inDim: Int, hiddenDim: Int) {
        self._inLayer.wrappedValue = Linear(inDim, hiddenDim, bias: true)
        self._outLayer.wrappedValue = Linear(hiddenDim, hiddenDim, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        outLayer(silu(inLayer(x)))
    }
}

final class FLUNGTimeEmbedding: Module {
    let freqDim: Int
    @ModuleInfo(key: "mlp") var mlp: FLUNGMLPEmbedder

    init(dModel: Int, freqDim: Int) {
        let evenDim = max(2, freqDim - (freqDim % 2))
        self.freqDim = evenDim
        self._mlp.wrappedValue = FLUNGMLPEmbedder(inDim: evenDim, hiddenDim: dModel)
    }

    func callAsFunction(timestep: Float, dtype: DType) -> MLXArray {
        let half = freqDim / 2
        let logBase = Foundation.log(10_000.0)
        var features = [Float](repeating: 0, count: freqDim)
        for idx in 0 ..< half {
            let freq = Foundation.exp(-Double(idx) * logBase / Double(half))
            let angle = Double(timestep) * freq
            features[idx] = Float(Foundation.cos(angle))
            features[half + idx] = Float(Foundation.sin(angle))
        }
        let targetDType = mlp.inLayer.weight.dtype.isFloatingPoint ? mlp.inLayer.weight.dtype : dtype
        let emb = MLXArray(features, [1, 1, freqDim]).asType(targetDType)
        let out = mlp(emb)
        return out.dtype == dtype ? out : out.asType(dtype)
    }
}

final class FLUNGQKNorm: Module {
    @ModuleInfo(key: "query_norm") var queryNorm: FLUNGRMSNorm
    @ModuleInfo(key: "key_norm") var keyNorm: FLUNGRMSNorm

    init(headDim: Int, eps: Float) {
        self._queryNorm.wrappedValue = FLUNGRMSNorm(dimensions: headDim, eps: eps)
        self._keyNorm.wrappedValue = FLUNGRMSNorm(dimensions: headDim, eps: eps)
    }

    func callAsFunction(q: MLXArray, k: MLXArray, targetDType: DType) -> (MLXArray, MLXArray) {
        let qNormed = queryNorm(q)
        let kNormed = keyNorm(k)
        return (
            qNormed.dtype == targetDType ? qNormed : qNormed.asType(targetDType),
            kNormed.dtype == targetDType ? kNormed : kNormed.asType(targetDType)
        )
    }
}

final class FLUNGSelfAttention: Module {
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let queryDim: Int
    let kvDim: Int
    let scale: Float
    let rope: RoPE
    @ModuleInfo(key: "qkv") var qkv: Linear
    @ModuleInfo(key: "norm") var norm: FLUNGQKNorm
    @ModuleInfo(key: "proj") var proj: Linear

    init(_ config: FLUNGConfiguration) {
        self.numHeads = config.numAttentionHeads
        self.numKVHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.queryDim = config.queryDim
        self.kvDim = config.kvDim
        self.scale = pow(Float(config.headDim), -0.5)
        self.rope = RoPE(dimensions: config.headDim, traditional: config.ropeTraditional, base: config.ropeTheta)
        self._qkv.wrappedValue = Linear(config.hiddenSize, queryDim + 2 * kvDim, bias: config.attentionBias)
        self._norm.wrappedValue = FLUNGQKNorm(headDim: config.headDim, eps: config.rmsNormEps)
        self._proj.wrappedValue = Linear(queryDim, config.hiddenSize, bias: config.attentionBias)
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        commitToCache: Bool,
        positionOffset: Int? = nil
    ) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let offset: RoPEOffset? = positionOffset.map { .scalar($0) } ?? cache?.ropeOffset
        let fused = qkv(x)
        let qSplit = fused[0..., 0..., 0 ..< queryDim]
        let kSplit = fused[0..., 0..., queryDim ..< (queryDim + kvDim)]
        let vSplit = fused[0..., 0..., (queryDim + kvDim) ..< (queryDim + 2 * kvDim)]
        let qRaw = qSplit.reshaped(b, l, numHeads, headDim).transposed(0, 2, 1, 3)
        let kRaw = kSplit.reshaped(b, l, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let values = vSplit.reshaped(b, l, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let (qNormed, kNormed) = norm(q: qRaw, k: kRaw, targetDType: values.dtype)
        let queries = applyRotaryPosition(rope, to: qNormed, offset: offset)
        let keys = applyRotaryPosition(rope, to: kNormed, offset: offset)
        let output: MLXArray
        if commitToCache || cache == nil {
            output = attentionWithCacheUpdate(
                queries: queries, keys: keys, values: values,
                cache: cache, scale: scale, mask: mask
            )
        } else {
            let (allKeys, allValues) = Self.mergedReadOnlyPrefix(keys: keys, values: values, cache: cache)
            output = MLXFast.scaledDotProductAttention(
                queries: queries, keys: allKeys, values: allValues,
                scale: scale, mask: mask
            )
        }
        return proj(output.transposed(0, 2, 1, 3).reshaped(b, l, -1))
    }

    private static func mergedReadOnlyPrefix(
        keys: MLXArray,
        values: MLXArray,
        cache: KVCache?
    ) -> (MLXArray, MLXArray) {
        guard let cache, cache.offset > 0 else { return (keys, values) }
        if let qCache = cache as? any QuantizedKVCacheProtocol, let (qk, qv) = qCache.getQuantizedState() {
            let kPre = dequantized(qk.0, scales: qk.1, biases: qk.2, groupSize: qCache.groupSize, bits: qCache.bits, mode: qCache.mode).asType(keys.dtype)
            let vPre = dequantized(qv.0, scales: qv.1, biases: qv.2, groupSize: qCache.groupSize, bits: qCache.bits, mode: qCache.mode).asType(values.dtype)
            return (concatenated([kPre, keys], axis: 2), concatenated([vPre, values], axis: 2))
        }
        let state = cache.state
        guard state.count >= 2, state[0].ndim == 4, state[1].ndim == 4, state[0].dtype != .uint32 else {
            return (keys, values)
        }
        let prefixK = state[0].dtype == keys.dtype ? state[0] : state[0].asType(keys.dtype)
        let prefixV = state[1].dtype == values.dtype ? state[1] : state[1].asType(values.dtype)
        return (concatenated([prefixK, keys], axis: 2), concatenated([prefixV, values], axis: 2))
    }
}

final class FLUNGModulation: Module {
    @ModuleInfo(key: "lin") var lin: Linear

    init(hiddenSize: Int) {
        self._lin.wrappedValue = Linear(hiddenSize, 3 * hiddenSize, bias: false)
    }

    func callAsFunction(_ vec: MLXArray) -> (shift: MLXArray, scale: MLXArray, gate: MLXArray) {
        var out = lin(silu(vec))
        if out.ndim == 2 {
            out = out.expandedDimensions(axis: 1)
        }
        let parts = out.split(parts: 3, axis: -1)
        return (parts[0], parts[1], parts[2])
    }
}

final class FLUNGBlock: Module {
    let eps: Float
    @ModuleInfo(key: "mod1") var mod1: FLUNGModulation
    @ModuleInfo(key: "mod2") var mod2: FLUNGModulation
    @ModuleInfo(key: "attn") var attn: FLUNGSelfAttention
    @ModuleInfo(key: "mlp") var mlp: [Module]

    init(_ config: FLUNGConfiguration) {
        self.eps = config.rmsNormEps
        self._mod1.wrappedValue = FLUNGModulation(hiddenSize: config.hiddenSize)
        self._mod2.wrappedValue = FLUNGModulation(hiddenSize: config.hiddenSize)
        self._attn.wrappedValue = FLUNGSelfAttention(config)
        let inProjDim = config.mlpType == "swiglu" ? 2 * config.intermediateSize : config.intermediateSize
        let activation: Module = config.mlpType == "swiglu" ? FLUNGGatedActivation() : FLUNGGELUActivation()
        self._mlp.wrappedValue = [
            Linear(config.hiddenSize, inProjDim, bias: config.attentionBias),
            activation,
            Linear(config.intermediateSize, config.hiddenSize, bias: config.attentionBias),
        ]
    }

    func callAsFunction(
        _ x: MLXArray,
        tCond: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        commitToCache: Bool,
        positionOffset: Int? = nil
    ) -> MLXArray {
        let (shift1, scale1, gate1) = mod1(tCond)
        let one1 = MLXArray(Float(1), dtype: scale1.dtype)
        let attnIn = MLXFast.layerNorm(x, weight: nil, bias: nil, eps: eps) * (one1 + scale1) + shift1
        let h = x + gate1 * attn(
            attnIn, mask: mask, cache: cache, commitToCache: commitToCache, positionOffset: positionOffset)
        let (shift2, scale2, gate2) = mod2(tCond)
        let one2 = MLXArray(Float(1), dtype: scale2.dtype)
        let mlpIn = MLXFast.layerNorm(h, weight: nil, bias: nil, eps: eps) * (one2 + scale2) + shift2
        return h + gate2 * applyMLP(mlpIn)
    }

    private func applyMLP(_ x: MLXArray) -> MLXArray {
        var current = x
        for layer in mlp {
            if let unary = layer as? any UnaryLayer {
                current = unary(current)
            }
        }
        return current
    }
}

final class FLUNGTextInputHead: Module {
    @ModuleInfo(key: "proj") var proj: Linear

    init(inDim: Int, dModel: Int) {
        self._proj.wrappedValue = Linear(inDim, dModel, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        proj(x)
    }
}

final class FLUNGTextOutputHead: Module {
    let eps: Float
    @ModuleInfo(key: "proj") var proj: Linear

    init(dModel: Int, vocabSize: Int, eps: Float) {
        self.eps = eps
        self._proj.wrappedValue = Linear(dModel, vocabSize, bias: true)
    }

    func callAsFunction(_ h: MLXArray) -> MLXArray {
        proj(MLXFast.layerNorm(h, weight: nil, bias: nil, eps: eps))
    }
}

struct FLUNGForwardCondition {
    let timestep: Float
    let tRef: Float?
    let selfCond: MLXArray?

    init(timestep: Float, tRef: Float? = nil, selfCond: MLXArray? = nil) {
        self.timestep = timestep
        self.tRef = tRef
        self.selfCond = selfCond
    }
}

public final class FLUNGModel: Module, LLMModel, KVCacheDimensionProvider {
    public static let modelType = FLUNGConfiguration.modelType
    public static let supportedModelTypes = FLUNGConfiguration.supportedModelTypes

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: FLUNGConfiguration

    @ModuleInfo(key: "embed_table") var embedTable: Embedding?
    @ModuleInfo(key: "self_cond_proj") var selfCondProj: Linear?
    @ModuleInfo(key: "input_head") var inputHead: FLUNGTextInputHead?
    @ModuleInfo(key: "input_norm") var inputNorm: FLUNGRMSNorm?
    @ModuleInfo(key: "time_embed") var timeEmbed: FLUNGTimeEmbedding
    @ModuleInfo(key: "ref_time_embed") var refTimeEmbed: FLUNGTimeEmbedding?
    @ModuleInfo(key: "blocks") var blocks: [FLUNGBlock]
    @ModuleInfo(key: "output_head") var outputHead: FLUNGTextOutputHead?
    @ModuleInfo(key: "flow_velocity_head") var flowVelocityHead: Linear?

    public init(_ config: FLUNGConfiguration) {
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = Array(repeating: config.numKeyValueHeads, count: config.numHiddenLayers)
        if config.repMode == "embedding" {
            self._embedTable.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.embedRepDim)
        }
        if config.selfConditioning {
            self._selfCondProj.wrappedValue = Linear(config.inputDim * 2, config.inputDim, bias: true)
        }
        if config.inputDim != config.hiddenSize {
            self._inputHead.wrappedValue = FLUNGTextInputHead(inDim: config.inputDim, dModel: config.hiddenSize)
        }
        if config.inputNorm == "rmsnorm" {
            self._inputNorm.wrappedValue = FLUNGRMSNorm(dimensions: config.inputDim, eps: config.rmsNormEps)
        }
        self._timeEmbed.wrappedValue = FLUNGTimeEmbedding(dModel: config.hiddenSize, freqDim: config.timeEmbedDim)
        if config.flowMap {
            self._refTimeEmbed.wrappedValue = FLUNGTimeEmbedding(dModel: config.hiddenSize, freqDim: config.timeEmbedDim)
            self._flowVelocityHead.wrappedValue = Linear(config.hiddenSize, config.inputDim, bias: true)
        }
        self._blocks.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in FLUNGBlock(config) }
        if !config.tieWordEmbeddings {
            self._outputHead.wrappedValue = FLUNGTextOutputHead(
                dModel: config.hiddenSize, vocabSize: config.vocabSize, eps: config.rmsNormEps
            )
        }
    }

    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(FLUNGConfiguration.self, from: data).validated()
        self.init(config)
    }

    public var loraLayers: [Module] { blocks }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try (0 ..< configuration.numHiddenLayers).map { _ in
            try makeAttentionKVCache(parameters: parameters)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let batch = inputs.ndim == 1 ? inputs.reshaped(1, -1) : inputs
        let clean = cleanStateFromIds(batch)
        let cond = FLUNGForwardCondition(timestep: 0.0, selfCond: configuration.selfConditioning ? clean : nil)
        let hidden = forwardHidden(states: clean, condition: cond, mask: nil, cache: cache, commitToCache: true)
        return projectLogits(hidden)
    }

    public func projectLogits(_ hidden: MLXArray) -> MLXArray {
        if let outputHead { return outputHead(hidden) }
        let normed = MLXFast.layerNorm(hidden, weight: nil, bias: nil, eps: configuration.rmsNormEps)
        guard let embedTable else { return normed }
        return embedTable.asLinear(normed)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = FLUNGCheckpoint.sanitize(weights, config: configuration)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }
}

extension FLUNGModel {
    func cleanStateFromIds(_ tokenIds: MLXArray) -> MLXArray {
        if configuration.repMode == "embedding", let embedTable {
            let embedded = embedTable(tokenIds)
            let normalized = Self.l2Normalize(embedded)
            return configuration.embedScale == 1.0
                ? normalized
                : normalized * MLXArray(configuration.embedScale, dtype: normalized.dtype)
        }
        let ids = tokenIds.expandedDimensions(axis: -1)
        let vocab = MLXArray(Int32(0) ..< Int32(configuration.vocabSize))
        let oneHot = (ids .== vocab).asType(.float32)
        return configuration.onehotScale == 1.0
            ? oneHot
            : oneHot * MLXArray(configuration.onehotScale, dtype: oneHot.dtype)
    }

    func normalizedEmbeddingTable() -> MLXArray? {
        guard configuration.repMode == "embedding", let embedTable else { return nil }
        let dense = TokenRowSurgery.dequantizedRows(of: embedTable)
        let normalized = Self.l2Normalize(dense)
        return configuration.embedScale == 1.0
            ? normalized
            : normalized * MLXArray(configuration.embedScale, dtype: normalized.dtype)
    }

    func softEmbed(_ probabilities: MLXArray) -> MLXArray {
        guard let normalized = normalizedEmbeddingTable(), let embedTable else {
            return configuration.onehotScale == 1.0
                ? probabilities
                : probabilities * MLXArray(configuration.onehotScale, dtype: probabilities.dtype)
        }
        let targetDType = Self.weightDType(of: embedTable, fallback: probabilities.dtype)
        let mixed = matmul(probabilities.asType(targetDType), normalized.asType(targetDType))
        return mixed
    }

    func forwardHidden(
        states: MLXArray,
        condition: FLUNGForwardCondition,
        mask: MLXFast.ScaledDotProductAttentionMaskMode?,
        cache: [KVCache]?,
        commitToCache: Bool,
        positionOffset: Int? = nil
    ) -> MLXArray {
        var h = embedInputs(states, selfCond: condition.selfCond)
        let tCond = timeConditioning(timestep: condition.timestep, tRef: condition.tRef, dtype: h.dtype)
        let resolvedMask = mask ?? createAttentionMask(h: h, cache: cache?.first)
        for (index, block) in blocks.enumerated() {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            h = block(
                h, tCond: tCond, mask: resolvedMask,
                cache: layerCache, commitToCache: commitToCache, positionOffset: positionOffset)
        }
        return MLXFast.layerNorm(h, weight: nil, bias: nil, eps: configuration.rmsNormEps)
    }

    private func embedInputs(_ xT: MLXArray, selfCond: MLXArray?) -> MLXArray {
        var x = xT
        if let selfCondProj {
            let hint = (selfCond ?? MLXArray.zeros(like: x)).asType(x.dtype)
            x = selfCondProj(concatenated([x, hint], axis: -1))
        }
        if configuration.inputNorm == "layernorm" {
            x = MLXFast.layerNorm(x, weight: nil, bias: nil, eps: configuration.rmsNormEps)
        } else if let inputNorm {
            x = inputNorm(x)
        }
        if let inputHead {
            x = inputHead(x)
        }
        return x
    }

    private func timeConditioning(timestep: Float, tRef: Float?, dtype: DType) -> MLXArray {
        var cond = timeEmbed(timestep: timestep, dtype: dtype)
        if let tRef, let refTimeEmbed, timestep != 0.0 {
            cond = cond + refTimeEmbed(timestep: tRef, dtype: dtype)
        }
        return cond
    }

    private static func l2Normalize(_ x: MLXArray) -> MLXArray {
        let xFloat = x.asType(.float32)
        let norm = maximum(sqrt(sum(xFloat * xFloat, axis: -1, keepDims: true)), MLXArray(Float(1e-12)))
        return (xFloat / norm).asType(x.dtype)
    }

    private static func weightDType(of embedding: Embedding, fallback: DType) -> DType {
        if let quantized = embedding as? QuantizedEmbedding {
            return quantized.scales.dtype.isFloatingPoint ? quantized.scales.dtype : fallback
        }
        return embedding.weight.dtype.isFloatingPoint ? embedding.weight.dtype : fallback
    }
}

extension FLUNGModel: FLUNGBlockFlowPredictor {
    public var blockSize: Int { configuration.blockSize }

    public func newFlowCache() throws -> [any KVCache] {
        try newCache(parameters: nil)
    }

    public static func makeBlockBidirectionalMask(
        promptLength: Int,
        blockSize: Int,
        totalLength: Int
    ) -> MLXArray {
        guard totalLength > 0 else { return MLXArray.zeros([0, 0], type: Bool.self) }
        let clampedPrompt = min(max(0, promptLength), totalLength)
        let safeBlock = max(1, blockSize)
        var limits = [Int32](repeating: 0, count: totalLength)
        for row in 0 ..< totalLength {
            if row < clampedPrompt {
                limits[row] = Int32(row + 1)
            } else {
                let blockIdx = (row - clampedPrompt) / safeBlock
                limits[row] = Int32(min(totalLength, clampedPrompt + (blockIdx + 1) * safeBlock))
            }
        }
        let cols = MLXArray(Int32(0) ..< Int32(totalLength))[.newAxis, 0...]
        let rowLimits = MLXArray(limits)[0..., .newAxis]
        return cols .< rowLimits
    }

    public func prefillPrefix(tokens: MLXArray, cache: [any KVCache]) {
        prefillAlignedPrefix(tokens: tokens, cache: cache, positionOffset: nil)
    }

    public func prefillAlignedPrefix(tokens: MLXArray, cache: [any KVCache], positionOffset: Int?) {
        let batch = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        guard batch.dim(1) > 0 else { return }
        let clean = cleanStateFromIds(batch)
        let cond = FLUNGForwardCondition(timestep: 0.0, selfCond: configuration.selfConditioning ? clean : nil)
        _ = forwardHidden(
            states: clean, condition: cond, mask: nil, cache: cache, commitToCache: true, positionOffset: positionOffset)
        if !cache.isEmpty { eval(cache) }
    }

    public func commitBlock(tokens: MLXArray, cache: [any KVCache]) {
        commitAlignedBlock(tokens: tokens, cache: cache, positionOffset: nil)
    }

    public func commitAlignedBlock(tokens: MLXArray, cache: [any KVCache], positionOffset: Int?) {
        let batch = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        guard batch.dim(1) > 0 else { return }
        let clean = cleanStateFromIds(batch)
        let cond = FLUNGForwardCondition(timestep: 0.0, selfCond: configuration.selfConditioning ? clean : nil)
        _ = forwardHidden(
            states: clean, condition: cond,
            mask: MLXFast.ScaledDotProductAttentionMaskMode.none,
            cache: cache, commitToCache: true, positionOffset: positionOffset
        )
        if !cache.isEmpty { eval(cache) }
    }

    public func predictBlockLogits(
        probabilities: MLXArray,
        timestep: Float,
        cache: [any KVCache]?
    ) -> MLXArray {
        let probs = probabilities.ndim == 2 ? probabilities.expandedDimensions(axis: 0) : probabilities
        let hidden = forwardHidden(
            states: softEmbed(probs), condition: FLUNGForwardCondition(timestep: timestep),
            mask: MLXFast.ScaledDotProductAttentionMaskMode.none,
            cache: cache, commitToCache: false
        )
        return projectLogits(hidden)
    }

    public func predictBlockFlow(
        states: MLXArray,
        timestep: Float,
        tRef: Float? = nil,
        selfCond: MLXArray? = nil,
        cache: [any KVCache]?,
        positionOffset: Int? = nil
    ) -> (logits: MLXArray, flowResidual: MLXArray?) {
        let cond = FLUNGForwardCondition(timestep: timestep, tRef: tRef, selfCond: selfCond)
        let hidden = forwardHidden(
            states: states, condition: cond,
            mask: MLXFast.ScaledDotProductAttentionMaskMode.none,
            cache: cache, commitToCache: false, positionOffset: positionOffset
        )
        return (projectLogits(hidden), flowVelocityHead?(hidden))
    }

    public func forwardFullSequence(
        tokens: MLXArray,
        promptLength: Int,
        timestep: Float = 0.0,
        blockSize: Int? = nil
    ) -> MLXArray {
        let batch = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        let maskArray = Self.makeBlockBidirectionalMask(
            promptLength: promptLength,
            blockSize: blockSize ?? configuration.blockSize,
            totalLength: batch.dim(1)
        )
        let clean = cleanStateFromIds(batch)
        let cond = FLUNGForwardCondition(timestep: timestep, selfCond: configuration.selfConditioning ? clean : nil)
        let hidden = forwardHidden(
            states: clean, condition: cond,
            mask: .array(maskArray), cache: nil, commitToCache: false
        )
        return projectLogits(hidden)
    }
}

extension MLXInferenceEngine {
    static func registerFLUNGAliases() async {
        for type in FLUNGModel.supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try FLUNGModel(configurationData: data)
            }
        }
    }
}
