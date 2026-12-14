import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

public final class MirageModel: Module, VLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel {
    public static let modelType = MirageConfiguration.modelType
    public static let supportedModelTypes = MirageConfiguration.supportedModelTypes

    public let configuration: MirageConfiguration
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "embedding") public var embedding: Embedding
    @ModuleInfo(key: "vision_encoder") var visionEncoder: MirageVisionEncoder
    @ModuleInfo(key: "dense") var dense: MirageDenseHead
    @ModuleInfo(key: "reader") var reader: MirageTextReader
    @ParameterInfo(key: "pe_gate") var peGate: MLXArray
    @ModuleInfo(key: "slot_norm") var slotNorm: MirageZCRMSNorm
    @ModuleInfo(key: "slot_pool") var slotPool: Linear
    @ModuleInfo(key: "slot_proj") var slotProj: Linear
    @ModuleInfo(key: "name_head") var nameHead: Linear
    @ModuleInfo(key: "engrams") var engrams: [MirageEngram]
    @ModuleInfo(key: "decoder") var decoder: MirageDecoderStack
    @ModuleInfo(key: "mtp_emb_norm") var mtpEmbNorm: MirageZCRMSNorm
    @ModuleInfo(key: "mtp_combine") var mtpCombine: Linear
    @ModuleInfo(key: "mtp_block") var mtpBlock: MirageDecoderBlock
    @ModuleInfo(key: "mtp_final_norm") var mtpFinalNorm: MirageZCRMSNorm

    public var loraLayers: [Module] { decoder.layers }

    public init(_ config: MirageConfiguration) {
        let a = config.architecture
        self.configuration = config
        self.vocabularySize = a.vocabSize
        self.kvHeads = Array(repeating: a.kvHeads, count: a.decLayers)
        self._embedding.wrappedValue = Embedding(embeddingCount: a.vocabSize, dimensions: a.dim)
        self._visionEncoder.wrappedValue = MirageVisionEncoder(a)
        self._dense.wrappedValue = MirageDenseHead(a)
        self._reader.wrappedValue = MirageTextReader(a)
        self._peGate.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        self._slotNorm.wrappedValue = MirageZCRMSNorm(dimensions: a.dim, eps: a.rmsNormEps)
        self._slotPool.wrappedValue = Linear(a.dim, a.dim, bias: false)
        self._slotProj.wrappedValue = Linear(a.denseDim + 64, a.dim, bias: false)
        self._nameHead.wrappedValue = Linear(a.dim, a.dim, bias: false)
        self._engrams.wrappedValue = (0 ..< a.sites.count).map { _ in MirageEngram(a) }
        self._decoder.wrappedValue = MirageDecoderStack(a)
        self._mtpEmbNorm.wrappedValue = MirageZCRMSNorm(dimensions: a.dim, eps: a.rmsNormEps)
        self._mtpCombine.wrappedValue = Linear(a.dim * 2, a.dim, bias: false)
        self._mtpBlock.wrappedValue = MirageDecoderBlock(a)
        self._mtpFinalNorm.wrappedValue = MirageZCRMSNorm(dimensions: a.dim, eps: a.rmsNormEps)
        super.init()
    }

    public convenience init(configurationData data: Data) throws {
        let decoded = try JSONDecoder.json5().decode(MirageConfiguration.self, from: data).validated()
        self.init(decoded)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        (0 ..< configuration.architecture.decLayers).map { _ in MirageKVCache() }
            + [MirageEngramCache(siteCount: engrams.count)]
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        LMOutput(logits: forwardWithProbe(input.tokens, cache: cache, probe: currentBasaltForwardProbe), state: state)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        let engramCache = cache?.last as? MirageEngramCache
        let hidden = decodeHidden(
            tokens: ids,
            memory: engramCache?.crossMemory,
            memoryMask: engramCache?.crossMask,
            cache: cache,
            probe: probe ?? currentBasaltForwardProbe
        )
        return projectLogits(hidden)
    }

    public func prepare(
        _ input: LMInput,
        cache: [KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard let image = input.image, image.pixels.size > 0 else { return .tokens(input.text) }
        guard (cache.first?.offset ?? 0) == 0 else {
            throw BasaltError.invalidRequestStructure(details: "mirage reads an image only at the start of a prompt, not after a cached prefix")
        }
        let validSize = image.frames?.first.map { (height: $0.h, width: $0.w) }
        let encoded = encodeImageMemoryWithMask(pixels: image.pixels, validSize: validSize)
        if let engramCache = cache.last as? MirageEngramCache {
            engramCache.crossMemory = encoded.memory
            engramCache.crossMask = encoded.mask
        }
        let ids = input.text.tokens.ndim == 1 ? input.text.tokens[.newAxis] : input.text.tokens
        let hidden = decodeHidden(
            tokens: ids,
            memory: encoded.memory,
            memoryMask: encoded.mask,
            cache: cache,
            probe: currentBasaltForwardProbe
        )
        prefill.progress?(ids.dim(1), ids.dim(1))
        let lastLogits = projectLogits(hidden[0..., (hidden.dim(1) - 1)...])
        return .logits(LMOutput(logits: lastLogits, state: state))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = MirageCheckpoint.sanitize(weights, config: configuration)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }
}

extension MirageModel {
    func encodeImageMemory(pixels: MLXArray) -> MLXArray {
        encodeImageMemoryWithMask(pixels: pixels, validSize: nil).memory
    }

    func encodeImageMemoryWithMask(
        pixels: MLXArray,
        validSize: (height: Int, width: Int)?
    ) -> (memory: MLXArray, mask: MLXArray?) {
        let nhwc = normalizeCanvasImage(pixels)
        let enc = visionEncoder(nhwc, validSize: validSize)
        _ = dense(
            coarseMemory: enc.memory,
            stemOutputs: enc.stemOutputs,
            validSize: validSize,
            canvas: configuration.architecture.canvas
        )
        let (b, n, c) = (enc.memory.dim(0), enc.memory.dim(1), enc.memory.dim(2))
        let pe = sigmoid(peGate.asType(enc.memory.dtype)) * sinusoids2D(count: n, dim: c, dtype: enc.memory.dtype)
        let memory = enc.memory + broadcast(pe.expandedDimensions(axis: 0), to: [b, n, c])
        let crossMask = enc.validMask16.map { valid -> MLXArray in
            let flat = valid.reshaped(1, 1, 1, n)
            return which(flat .> Float(0), MLXArray(Float(0)), MLXArray(Float(-1e9)))
        }
        return (memory, crossMask)
    }

    func decodeHidden(
        tokens: MLXArray,
        memory: MLXArray?,
        memoryMask: MLXArray? = nil,
        cache: [KVCache]?,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        let a = configuration.architecture
        let x = embedding(tokens) * Float(a.dim).squareRoot()
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = tokens.dim(1) > 1 ? .causal : .none
        let engramCache = cache?.last as? MirageEngramCache
        let engramPairs = computeEngramPairs(tokens: tokens, engramCache: engramCache)
        let layerCaches = (0 ..< decoder.layers.count).map { idx -> MirageKVCache? in
            guard let cache, idx < cache.count else { return nil }
            return cache[idx] as? MirageKVCache
        }
        let (b, t, c) = (x.dim(0), x.dim(1), x.dim(2))
        var stream = broadcast(x.expandedDimensions(axis: 2), to: [b, t, decoder.lanes, c])
        for (idx, layer) in decoder.layers.enumerated() {
            stream = layer(
                stream,
                mask: mask,
                memory: memory,
                memoryMask: memoryMask,
                engramPair: engramPairs[idx],
                cache: layerCaches[idx]
            )
            if let probe {
                let collapsed = probe.residual(layer: idx, stream.mean(axis: 2))
                stream = stream + (collapsed - stream.mean(axis: 2)).expandedDimensions(axis: 2)
            }
        }
        return decoder.finalNorm(stream.mean(axis: 2))
    }

    func projectLogits(_ hidden: MLXArray) -> MLXArray {
        let logits = embedding.asLinear(hidden.asType(.float32))
        let slotStart = configuration.architecture.text + 11
        guard slotStart < vocabularySize else { return logits }
        let mask = (MLXArray(Int32(0) ..< Int32(vocabularySize)) .>= Int32(slotStart)).asType(.float32) * Float(-1e9)
        return logits + mask
    }

    private func computeEngramPairs(tokens: MLXArray, engramCache: MirageEngramCache?) -> [Int: (MLXArray, MLXArray)] {
        let a = configuration.architecture
        guard !engrams.isEmpty else { return [:] }
        let maxOrder = a.orders.max() ?? 1
        let startPosition = engramCache?.offset ?? 0
        let windowTokens = engramCache?.appendTokens(tokens, maxOrder: maxOrder) ?? tokens
        let indices = MirageMath.engramIndices(tokens: windowTokens, orders: a.orders, heads: a.hashes, slots: a.slots)
        var pairs: [Int: (MLXArray, MLXArray)] = [:]
        for (siteIdx, layerIdx) in a.sites.enumerated() where siteIdx < engrams.count {
            let ctx = MirageEngram.LookupContext(
                orders: a.orders, heads: a.hashes, startPosition: startPosition,
                site: siteIdx, dilation: maxOrder, queryLen: tokens.dim(1))
            pairs[layerIdx] = engrams[siteIdx].computeKV(indices: indices, context: ctx, engramCache: engramCache)
        }
        return pairs
    }

    private func normalizeCanvasImage(_ pixels: MLXArray) -> MLXArray {
        var img = pixels
        if img.ndim == 3 { img = img.expandedDimensions(axis: 0) }
        if img.dim(1) == 3 && img.dim(3) != 3 {
            img = img.transposed(0, 2, 3, 1)
        }
        return img.asType(.float32)
    }

    private func sinusoids2D(count: Int, dim: Int, dtype: DType) -> MLXArray {
        let half = max(1, dim / 2)
        let pos = MLXArray(0 ..< count).asType(.float32).expandedDimensions(axis: 1)
        let denom = max(1, half - 1)
        let scales = exp(MLXArray(0 ..< half).asType(.float32) * (-Float(log(10_000.0)) / Float(denom)))
        let angles = pos * scales.expandedDimensions(axis: 0)
        return concatenated([sin(angles), cos(angles)], axis: -1)[0..., ..<dim].asType(dtype)
    }
}

extension MirageModel {
    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try MirageModel(configurationData: data)
            }
            await VLMTypeRegistry.shared.registerModelType(type) { data in
                try MirageModel(configurationData: data)
            }
        }
    }

    package static var tinyConfigJSON: String {
        """
        {"model_type": "mirage", "architecture": {
          "text": 200, "dim": 64, "kv_heads": 2, "qk_dim": 12, "v_dim": 16,
          "dec_layers": 2, "taps": 3, "lanes": 4, "sites": [0, 1], "orders": [2, 3],
          "slots": 64, "hashes": 2, "rope": 100000.0, "canvas": 64,
          "stem": [8, 16, 32, 32, 64], "body_layers": 1, "hconv_kernel": 5, "mix_kernel": 3,
          "attn_layers": 1, "attn_heads": 2, "attn_kv_heads": 1, "attn_qk_dim": 16, "attn_v_dim": 32,
          "enc_rope": 10000.0, "registers": 2, "pooled_slots": true, "grn": true, "neck": true,
          "level_memory": true, "conv_norm": true, "max_tokens": 128, "detections": 16, "regions": 8,
          "reads": 4, "stride": 8, "dense_dim": 32, "reader_dim": 32, "reader_blocks": 1,
          "read_width": 64, "pad": 0, "eos": 1, "bos": 2, "dtype": "float32",
          "vocab_size": 256, "reader_vocab_size": 32, "mask_prototypes": 8, "dense_out_channels": 10
        }}
        """
    }
}
