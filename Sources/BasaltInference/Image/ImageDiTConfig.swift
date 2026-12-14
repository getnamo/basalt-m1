import Foundation
import MLX
import BasaltCore

package struct ImageDiTConfig: Sendable, Codable, Equatable {
    package var modelID: String
    package var hiddenSize: Int
    package var numHeads: Int
    package var numLayers: Int
    package var numDualLayers: Int?
    package var numSingleLayers: Int?
    package var latentChannels: Int
    package var patchSize: Int
    package var vaeScale: Int
    package var decoderBaseChannels: Int {
        didSet {
            let ch = max(8, decoderBaseChannels.isMultiple(of: 2) ? decoderBaseChannels : decoderBaseChannels + 1)
            vaeConfig.blockOutChannels = [ch, ch, ch, ch]
            vaeConfig.normNumGroups = DiffusionVAEConfig.resolvedGroupCount(for: ch, requested: 6)
        }
    }
    package var textEmbedDim: Int
    package var quantizationBits: Int
    package var initSeed: UInt64
    package var flowShift: Float
    package var fluxBaseShift: Float
    package var fluxMaxShift: Float
    package var qwen3Text: Qwen3TextEncoderConfig
    package var clipText: CLIPTextEncoderConfig
    package var t5Text: T5TextEncoderConfig
    package var vaeConfig: DiffusionVAEConfig

    package var headDim: Int { hiddenSize / numHeads }

    package var resolvedDualLayers: Int {
        if let numDualLayers { return max(1, numDualLayers) }
        return max(1, numLayers / 2)
    }

    package var resolvedSingleLayers: Int {
        if let numSingleLayers { return max(1, numSingleLayers) }
        return max(1, numLayers - resolvedDualLayers + 1)
    }

    package init(
        modelID: String = "black-forest-labs/FLUX.2-klein-4B",
        hiddenSize: Int = 64,
        numHeads: Int = 4,
        numLayers: Int = 2,
        latentChannels: Int = 16,
        patchSize: Int = 2
    ) {
        let heads = max(1, numHeads)
        let rawHead = max(4, hiddenSize / heads)
        let alignedHead = ((rawHead + 3) / 4) * 4
        let alignedHidden = heads * alignedHead
        let latCh = max(4, latentChannels)
        self.modelID = modelID
        self.numHeads = heads
        self.hiddenSize = alignedHidden
        self.numLayers = max(1, numLayers)
        self.numDualLayers = nil
        self.numSingleLayers = nil
        self.latentChannels = latCh
        self.patchSize = max(1, patchSize)
        self.vaeScale = 8
        self.decoderBaseChannels = 24
        self.textEmbedDim = 256
        self.quantizationBits = 8
        self.initSeed = 517
        self.flowShift = 3.0
        self.fluxBaseShift = 0.5
        self.fluxMaxShift = 1.15
        self.qwen3Text = Qwen3TextEncoderConfig.tiny(hiddenSize: alignedHidden, numHeads: heads)
        self.clipText = CLIPTextEncoderConfig.tiny(hiddenSize: alignedHidden, numHeads: heads)
        self.t5Text = T5TextEncoderConfig.tiny(hiddenSize: alignedHidden, numHeads: heads)
        self.vaeConfig = DiffusionVAEConfig.tiny(latentChannels: latCh, decoderChannels: 24)
    }

    package static func tiny(modelID: String = "tiny-dit", hiddenSize: Int = 64) -> ImageDiTConfig {
        ImageDiTConfig(
            modelID: modelID,
            hiddenSize: hiddenSize,
            numHeads: 4,
            numLayers: 2,
            latentChannels: 16,
            patchSize: 2
        )
    }
}

package struct DiTStepContext {
    package let condVec: MLXArray
    package let ropeCos: MLXArray
    package let ropeSin: MLXArray
    package let timestep: Float
    package let guidance: Float

    package init(
        condVec: MLXArray,
        rope: (cos: MLXArray, sin: MLXArray),
        timestep: Float,
        guidance: Float
    ) {
        self.condVec = condVec
        self.ropeCos = rope.cos
        self.ropeSin = rope.sin
        self.timestep = timestep
        self.guidance = guidance
    }
}

extension ImageDiTConfig {
    package mutating func applyComponentConfigs(
        rootJSON: [String: Any]?,
        vaeJSON: [String: Any]?,
        textEncoderJSON: [String: Any]?,
        textEncoder2JSON: [String: Any]?,
        schedulerJSON: [String: Any]?,
        supportsNativeRGBA: Bool
    ) {
        applySchedulerConfig(rootJSON: rootJSON, schedulerJSON: schedulerJSON)
        applyQwen3TextConfig(raw: textEncoderJSON ?? (rootJSON?["qwen3_text"] as? [String: Any]))
        applyCLIPTextConfig(raw: textEncoderJSON ?? (rootJSON?["clip_text"] as? [String: Any]))
        applyT5TextConfig(raw: textEncoder2JSON ?? (rootJSON?["t5_text"] as? [String: Any]))
        applyVAEConfig(
            vaeJSON: vaeJSON ?? (rootJSON?["vae"] as? [String: Any]),
            rootJSON: rootJSON,
            supportsNativeRGBA: supportsNativeRGBA
        )
    }

    private mutating func applySchedulerConfig(rootJSON: [String: Any]?, schedulerJSON: [String: Any]?) {
        let src = schedulerJSON ?? rootJSON
        if let shift = Self.readFloat(src?["shift"] ?? rootJSON?["flow_shift"]), shift > 0 {
            flowShift = shift
        }
        if let base = Self.readFloat(src?["base_shift"] ?? rootJSON?["base_shift"]), base >= 0 {
            fluxBaseShift = base
        }
        if let maxS = Self.readFloat(src?["max_shift"] ?? rootJSON?["max_shift"]), maxS >= 0 {
            fluxMaxShift = maxS
        }
    }

    private mutating func applyQwen3TextConfig(raw: [String: Any]?) {
        guard let raw else { return }
        let hidden = raw["hidden_size"] as? Int ?? qwen3Text.hiddenSize
        let heads = raw["num_attention_heads"] as? Int ?? qwen3Text.numAttentionHeads
        let kvHeads = raw["num_key_value_heads"] as? Int ?? heads
        let inter = raw["intermediate_size"] as? Int ?? (hidden * 2)
        let layers = raw["num_hidden_layers"] as? Int ?? qwen3Text.numHiddenLayers
        let vocab = raw["vocab_size"] as? Int ?? qwen3Text.vocabSize
        var parsed = Qwen3TextEncoderConfig(
            vocabSize: vocab,
            hiddenSize: hidden,
            intermediateSize: inter,
            numHiddenLayers: layers,
            numAttentionHeads: heads,
            numKeyValueHeads: kvHeads
        )
        if let explicitHeadDim = raw["head_dim"] as? Int, explicitHeadDim >= 4 {
            parsed.headDim = explicitHeadDim
        }
        if let eps = Self.readFloat(raw["rms_norm_eps"]), eps > 0 { parsed.rmsNormEps = eps }
        if let theta = Self.readFloat(raw["rope_theta"]), theta > 0 { parsed.ropeTheta = theta }
        let rawMaxLen = (raw["max_sequence_length"] as? Int) ?? (raw["max_position_embeddings"] as? Int)
        if let maxLen = rawMaxLen, maxLen >= 4 { parsed.maxSequenceLength = min(512, maxLen) }
        qwen3Text = parsed
    }

    private mutating func applyCLIPTextConfig(raw: [String: Any]?) {
        guard let raw else { return }
        if let modelType = (raw["model_type"] as? String)?.lowercased(), modelType.contains("qwen") {
            return
        }
        let hidden = raw["hidden_size"] as? Int ?? clipText.hiddenSize
        let heads = raw["num_attention_heads"] as? Int ?? clipText.numAttentionHeads
        let inter = raw["intermediate_size"] as? Int ?? (hidden * 2)
        let layers = raw["num_hidden_layers"] as? Int ?? clipText.numHiddenLayers
        let vocab = raw["vocab_size"] as? Int ?? clipText.vocabSize
        let maxPos = raw["max_position_embeddings"] as? Int ?? clipText.maxPositionEmbeddings
        clipText = CLIPTextEncoderConfig(
            vocabSize: vocab,
            hiddenSize: hidden,
            intermediateSize: inter,
            numHiddenLayers: layers,
            numAttentionHeads: heads,
            maxPositionEmbeddings: maxPos
        )
    }

    private mutating func applyT5TextConfig(raw: [String: Any]?) {
        guard let raw else { return }
        let dModel = raw["d_model"] as? Int ?? raw["hidden_size"] as? Int ?? t5Text.dModel
        let dFF = raw["d_ff"] as? Int ?? raw["intermediate_size"] as? Int ?? (dModel * 2)
        let layers = raw["num_layers"] as? Int ?? raw["num_hidden_layers"] as? Int ?? t5Text.numLayers
        let heads = raw["num_heads"] as? Int ?? raw["num_attention_heads"] as? Int ?? t5Text.numHeads
        let vocab = raw["vocab_size"] as? Int ?? t5Text.vocabSize
        let buckets = raw["relative_attention_num_buckets"] as? Int ?? t5Text.relativeAttentionNumBuckets
        var parsed = T5TextEncoderConfig(
            vocabSize: vocab,
            dModel: dModel,
            dFF: dFF,
            numLayers: layers,
            numHeads: heads,
            relativeAttentionNumBuckets: buckets
        )
        let rawMaxLen = (raw["max_sequence_length"] as? Int) ?? (raw["max_position_embeddings"] as? Int)
        if let maxLen = rawMaxLen, maxLen >= 4 { parsed.maxSequenceLength = min(512, maxLen) }
        t5Text = parsed
    }
}

extension ImageDiTConfig {
    private mutating func applyVAEConfig(
        vaeJSON: [String: Any]?,
        rootJSON: [String: Any]?,
        supportsNativeRGBA: Bool
    ) {
        _ = supportsNativeRGBA
        reconcilePackedLatentChannels(vaeJSON: vaeJSON, rootJSON: rootJSON)
        let isDiffusersKL = (vaeJSON?["_class_name"] as? String)?.lowercased().contains("autoencoderkl") == true
            || vaeJSON?["up_block_types"] != nil
        if let blockOut = vaeJSON?["block_out_channels"] as? [Int], blockOut.count == 4 {
            let inCh = vaeJSON?["in_channels"] as? Int ?? 3
            let outCh = vaeJSON?["out_channels"] as? Int ?? 3
            let latCh = vaeJSON?["latent_channels"] as? Int ?? latentChannels
            let layers = vaeJSON?["layers_per_block"] as? Int ?? 1
            let groups = vaeJSON?["norm_num_groups"] as? Int ?? 32
            var parsed = DiffusionVAEConfig(
                inChannels: inCh,
                outChannels: outCh,
                latentChannels: latCh,
                blockOutChannels: blockOut,
                layersPerBlock: layers,
                normNumGroups: groups
            )
            applyVAEExtras(vaeJSON: vaeJSON, isDiffusersKL: isDiffusersKL, into: &parsed)
            vaeConfig = parsed
            return
        }
        let latCh = vaeJSON?["latent_channels"] as? Int ?? latentChannels
        var parsed = DiffusionVAEConfig.tiny(
            latentChannels: latCh,
            decoderChannels: decoderBaseChannels,
            includeAlphaChannel: false
        )
        if let inCh = vaeJSON?["in_channels"] as? Int { parsed.inChannels = max(3, min(4, inCh)) }
        if let outCh = vaeJSON?["out_channels"] as? Int { parsed.outChannels = max(3, min(4, outCh)) }
        applyVAEExtras(vaeJSON: vaeJSON, isDiffusersKL: false, into: &parsed)
        vaeConfig = parsed
    }

    private mutating func reconcilePackedLatentChannels(vaeJSON: [String: Any]?, rootJSON: [String: Any]?) {
        guard let vaeLat = vaeJSON?["latent_channels"] as? Int, vaeLat >= 4 else { return }
        let packed = vaeLat * patchSize * patchSize
        let rawIn = rootJSON?["in_channels"] as? Int
        if rootJSON?["latent_channels"] == nil, (rawIn == packed || latentChannels == packed) {
            latentChannels = vaeLat
        }
    }

    private func applyVAEExtras(
        vaeJSON: [String: Any]?,
        isDiffusersKL: Bool,
        into parsed: inout DiffusionVAEConfig
    ) {
        if let sf = Self.readFloat(vaeJSON?["scaling_factor"]), sf > 0 { parsed.scalingFactor = sf }
        if let sh = Self.readFloat(vaeJSON?["shift_factor"]) { parsed.shiftFactor = sh }
        if let explicitDoubleZ = vaeJSON?["double_z"] as? Bool {
            parsed.doubleZ = explicitDoubleZ
        } else if isDiffusersKL {
            parsed.doubleZ = true
        }
        if let decLayers = vaeJSON?["decoder_layers_per_block"] as? Int, decLayers >= 1 {
            parsed.decoderLayersPerBlock = decLayers
        } else if isDiffusersKL {
            parsed.decoderLayersPerBlock = parsed.layersPerBlock + 1
        }
    }

    private static func readFloat(_ raw: Any?) -> Float? {
        if let dbl = raw as? Double { return Float(dbl) }
        if let flt = raw as? Float { return flt }
        if let intVal = raw as? Int { return Float(intVal) }
        return nil
    }
}
