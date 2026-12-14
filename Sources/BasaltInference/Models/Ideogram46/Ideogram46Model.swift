import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public final class Ideogram46Model: Module, LLMModel, KVCacheDimensionProvider {
    public static let modelType = Ideogram46Configuration.modelType
    public static let supportedModelTypes = Ideogram46Configuration.supportedModelTypes

    public let configuration: Ideogram46Configuration
    public var vocabularySize: Int { configuration.vocabSize }
    public var kvHeads: [Int] { Array(repeating: configuration.numAttentionHeads, count: configuration.totalBlocks) }
    public var loraLayers: [Module] { layers }

    @ModuleInfo(key: "embed_image_indicator") var embedImageIndicator: Embedding
    @ModuleInfo(key: "reference_latent_indicator") var referenceLatentIndicator: Embedding
    @ModuleInfo(key: "input_proj") var inputProj: Linear
    @ModuleInfo(key: "ref_latent_proj") var refLatentProj: Linear
    @ModuleInfo(key: "llm_cond_norm") var llmCondNorm: RMSNorm
    @ModuleInfo(key: "llm_cond_proj") var llmCondProj: Linear
    @ModuleInfo(key: "t_embedding") var tEmbedding: Ideogram46TimestepEmbedding
    @ModuleInfo(key: "adaln_proj") var adalnProj: Linear
    @ModuleInfo(key: "layers") var layers: [Ideogram46TransformerBlock]
    @ModuleInfo(key: "final_layer") var finalLayer: Ideogram46FinalLayer

    public init(_ configuration: Ideogram46Configuration) {
        let cfg = configuration.validated()
        self.configuration = cfg
        let d = cfg.hiddenSize
        self._embedImageIndicator.wrappedValue = Embedding(embeddingCount: 2, dimensions: d)
        self._referenceLatentIndicator.wrappedValue = Embedding(embeddingCount: 2, dimensions: d)
        self._inputProj.wrappedValue = Linear(cfg.inChannels, d, bias: true)
        self._refLatentProj.wrappedValue = Linear(cfg.refInChannels, d, bias: true)
        self._llmCondNorm.wrappedValue = RMSNorm(dimensions: cfg.llmFeaturesDim, eps: 1e-6)
        self._llmCondProj.wrappedValue = Linear(cfg.llmFeaturesDim, d, bias: true)
        self._tEmbedding.wrappedValue = Ideogram46TimestepEmbedding(dim: d)
        self._adalnProj.wrappedValue = Linear(d, cfg.adalnDim, bias: true)
        self._layers.wrappedValue = (0 ..< cfg.numLayers).map { _ in Ideogram46TransformerBlock(config: cfg) }
        self._finalLayer.wrappedValue = Ideogram46FinalLayer(
            hiddenSize: d, adalnDim: cfg.adalnDim, outChannels: cfg.outChannels, normEps: cfg.normEps
        )
        super.init()
        train(false)
    }

    public convenience init(configurationData data: Data) throws {
        let decoded = try JSONDecoder.json5().decode(Ideogram46Configuration.self, from: data).validated()
        self.init(decoded)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        []
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let modelDType = embedImageIndicator.weight.dtype
        let batch = inputs.ndim >= 2 ? inputs.dim(0) : 1
        let seqLen = inputs.ndim >= 2 ? inputs.dim(1) : inputs.dim(0)
        let latents: MLXArray
        if inputs.ndim == 3, inputs.dim(-1) == configuration.inChannels, inputs.dtype.isFloatingPoint {
            latents = inputs.asType(modelDType)
        } else {
            let ids = (inputs.ndim == 1 ? inputs.expandedDimensions(axis: 0) : inputs).asType(.float32)
            let norm = (ids / Float(max(1, configuration.vocabSize))).expandedDimensions(axis: -1)
            latents = broadcast(norm, to: [batch, seqLen, configuration.inChannels]).asType(modelDType)
        }
        let txt = MLXArray.zeros([batch, 1, configuration.llmFeaturesDim], dtype: modelDType)
        let t = MLXArray.ones([batch], dtype: .float32)
        return predictVelocity(
            Ideogram46ForwardRequest(hiddenStates: latents, textFeatures: txt, timestep: t, gridHeight: 1, gridWidth: seqLen)
        ).asType(.float32)
    }

    package func projectTextConditioning(_ textFeatures: MLXArray) -> MLXArray {
        let modelDType = embedImageIndicator.weight.dtype
        let txtIn = textFeatures.asType(modelDType)
        let txtFlag = embedImageIndicator(MLXArray([Int32(0)]).reshaped(1, 1)).asType(modelDType)
        let refOff = referenceLatentIndicator(MLXArray([Int32(0)]).reshaped(1, 1)).asType(modelDType)
        return llmCondProj(llmCondNorm(txtIn)) + txtFlag + refOff
    }

    public func predictVelocity(_ req: Ideogram46ForwardRequest) -> MLXArray {
        let modelDType = embedImageIndicator.weight.dtype
        let imgIn = req.hiddenStates.asType(modelDType)
        let txtFlag = embedImageIndicator(MLXArray([Int32(0)]).reshaped(1, 1)).asType(modelDType)
        let imgFlag = embedImageIndicator(MLXArray([Int32(1)]).reshaped(1, 1)).asType(modelDType)
        let refOff = referenceLatentIndicator(MLXArray([Int32(0)]).reshaped(1, 1)).asType(modelDType)
        let txtHidden = req.precomputedTextHidden?.asType(modelDType)
            ?? (llmCondProj(llmCondNorm(req.textFeatures.asType(modelDType))) + txtFlag + refOff)
        let imgHidden = inputProj(imgIn) + imgFlag + refOff
        let nTxt = txtHidden.dim(1)
        let nImg = imgHidden.dim(1)
        var seq: MLXArray
        let refLen: Int
        if let ref = req.referenceLatents {
            let refOn = referenceLatentIndicator(MLXArray([Int32(1)]).reshaped(1, 1)).asType(modelDType)
            let refHidden = refLatentProj(ref.asType(modelDType)) + txtFlag + refOn
            refLen = refHidden.dim(1)
            seq = concatenated([txtHidden, refHidden, imgHidden], axis: 1)
        } else {
            refLen = 0
            seq = concatenated([txtHidden, imgHidden], axis: 1)
        }
        let sinT = Ideogram46RoPE.timestepSinusoidal(req.timestep, dim: configuration.hiddenSize, dtype: modelDType)
        let adalnEmb = MLXNN.silu(adalnProj(tEmbedding(sinT)))
        let rope = Ideogram46RoPE.buildFrequencies(
            layout: .init(
                textLen: nTxt,
                gridH: req.gridHeight,
                gridW: req.gridWidth,
                refLen: refLen,
                refGrids: req.referenceGrids
            ),
            headDim: configuration.attentionHeadDim,
            mropeSection: configuration.mropeSection,
            theta: configuration.ropeTheta
        )
        for layer in layers {
            seq = layer(seq, adalnEmb: adalnEmb, cos: rope.cos, sin: rope.sin)
        }
        let imgStart = nTxt + refLen
        return finalLayer(seq[0..., imgStart ..< (imgStart + nImg), 0...], adalnEmb: adalnEmb)
    }

    public func predictFlowVelocity(
        latents: MLXArray,
        referenceLatents: MLXArray? = nil,
        textFeatures: MLXArray,
        timestep: Float
    ) -> MLXArray {
        let p = configuration.patchSize
        let packed = Self.packLatents(latents, patchSize: p)
        let gridH = max(1, latents.dim(1) / p)
        let gridW = max(1, latents.dim(2) / p)
        let packedRef = referenceLatents.map { adaptReferenceTokens(Self.packLatents($0, patchSize: p)) }
        let vel = predictVelocity(
            Ideogram46ForwardRequest(
                hiddenStates: packed,
                textFeatures: textFeatures,
                timestep: MLXArray([timestep], [1]),
                referenceLatents: packedRef,
                gridHeight: gridH,
                gridWidth: gridW
            )
        )
        return Self.unpackLatents(vel, height: gridH * p, width: gridW * p, patchSize: p)
    }

    public func eulerStep(
        latents: MLXArray,
        referenceLatents: MLXArray? = nil,
        textFeatures: MLXArray,
        timestep: Float,
        dt: Float
    ) -> MLXArray {
        let vel = predictFlowVelocity(
            latents: latents, referenceLatents: referenceLatents, textFeatures: textFeatures, timestep: timestep
        )
        return latents + dt * vel
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let sanitized = Ideogram46Sanitizer.sanitizeTransformerWeights(weights, config: configuration)
        let expected = Dictionary(parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var filtered: [String: MLXArray] = [:]
        filtered.reserveCapacity(sanitized.count)
        for (key, value) in sanitized where expected[key] != nil {
            filtered[key] = value
        }
        return filtered
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try Ideogram46Model(configurationData: data)
            }
        }
    }

    public static func packLatents(_ nhwc: MLXArray, patchSize: Int = 2) -> MLXArray {
        let b = nhwc.dim(0)
        let h = nhwc.dim(1)
        let w = nhwc.dim(2)
        let c = nhwc.dim(3)
        let p = max(1, patchSize)
        let ph = max(1, h / p)
        let pw = max(1, w / p)
        return nhwc
            .reshaped(b, ph, p, pw, p, c)
            .transposed(0, 1, 3, 2, 4, 5)
            .reshaped(b, ph * pw, p * p * c)
    }

    public static func unpackLatents(_ tokens: MLXArray, height: Int, width: Int, patchSize: Int = 2) -> MLXArray {
        let b = tokens.dim(0)
        let p = max(1, patchSize)
        let ph = max(1, height / p)
        let pw = max(1, width / p)
        let c = max(1, tokens.dim(2) / (p * p))
        return tokens
            .reshaped(b, ph, pw, p, p, c)
            .transposed(0, 1, 3, 2, 4, 5)
            .reshaped(b, ph * p, pw * p, c)
    }

    package func adaptReferenceTokens(_ packed: MLXArray) -> MLXArray {
        let dim = packed.dim(2)
        let target = configuration.refInChannels
        if dim == target { return packed }
        if dim < target {
            let repeats = (target + dim - 1) / dim
            return repeated(packed, count: repeats, axis: -1)[0..., 0..., ..<target]
        }
        return packed[0..., 0..., ..<target]
    }
}

package enum Ideogram46Sanitizer {
    package static func hasRealIdeogram46Keys<C: Collection>(_ keys: C) -> Bool where C.Element == String {
        var sawInputProj = false
        var sawAdalnMod = false
        var sawLLMCond = false
        for raw in keys {
            let k = stripOuterPrefix(raw)
            if k.hasPrefix("input_proj.") || k.hasPrefix("embed_image_indicator.") { sawInputProj = true }
            if k.contains(".adaln_modulation.") || k.hasPrefix("adaln_proj.") { sawAdalnMod = true }
            if k.hasPrefix("llm_cond_proj.") || k.hasPrefix("llm_cond_norm.") { sawLLMCond = true }
            if sawInputProj && (sawAdalnMod || sawLLMCond) { return true }
        }
        return false
    }

    package static func sanitizeTransformerWeights(
        _ weights: [String: MLXArray],
        config: Ideogram46Configuration
    ) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            if isIgnoredNonTransformerKey(rawKey) { continue }
            var key = stripOuterPrefix(rawKey)
            key = normalizeOutProjectionWeightKey(key)
            if isOutOfRangeLayerKey(key, config: config) { continue }
            out[key] = value
        }
        return out
    }

    package static func mapQuantizationModulePath(_ rawPath: String) -> String {
        var path = stripOuterPrefix(rawPath)
        if path.hasSuffix(".attention.to_out") || path.hasSuffix(".attn.to_out") {
            path += ".0"
        }
        return path
    }

    package static func stripOuterPrefix(_ raw: String) -> String {
        var key = raw
        let prefixes = ["transformer.", "model.", "dit."]
        var changed = true
        while changed {
            changed = false
            for prefix in prefixes where key.hasPrefix(prefix) {
                key = String(key.dropFirst(prefix.count))
                changed = true
                break
            }
        }
        return key
    }

    private static func normalizeOutProjectionWeightKey(_ key: String) -> String {
        for suffix in [".weight", ".bias", ".scales", ".biases", ".pre_scale", ".global_scale"] {
            let marker = ".attention.to_out" + suffix
            if key.hasSuffix(marker) {
                return String(key.dropLast(marker.count)) + ".attention.to_out.0" + suffix
            }
        }
        return key
    }

    private static func isIgnoredNonTransformerKey(_ rawKey: String) -> Bool {
        rawKey.hasSuffix(".inv_freq")
            || rawKey.hasSuffix(".position_ids")
            || rawKey.hasPrefix("vae.")
            || rawKey.hasPrefix("text_encoder.")
            || rawKey.hasPrefix("model.language_model.")
            || rawKey.hasPrefix("model.visual.")
            || rawKey == "initted"
            || rawKey == "step"
    }

    private static func isOutOfRangeLayerKey(_ key: String, config: Ideogram46Configuration) -> Bool {
        let parts = key.split(separator: ".")
        guard parts.count >= 2, parts[0] == "layers", let idx = Int(parts[1]) else { return false }
        return idx < 0 || idx >= config.numLayers
    }
}
