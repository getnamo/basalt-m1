import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

enum ImageDiTAuditTestHelpers {
    static func convertToBF16(_ arrays: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(arrays.count)
        for (key, val) in arrays {
            let converted = val.dtype.isFloatingPoint ? val.asType(.bfloat16) : val
            eval(converted)
            out[key] = converted
        }
        return out
    }

    static func rewriteToDiffusersQwen3Key(_ key: String) -> String {
        if key == "embed_tokens.weight" || key == "norm.weight" {
            return "model." + key
        }
        guard key.hasPrefix("layers.") else { return key }
        let parts = key.split(separator: ".", maxSplits: 2)
        guard parts.count == 3 else { return "model." + key }
        let idx = parts[1]
        let tail = String(parts[2])
        let attnPrefixes = ["q_proj.", "k_proj.", "v_proj.", "o_proj.", "q_norm.", "k_norm."]
        if attnPrefixes.contains(where: { tail.hasPrefix($0) }) {
            return "model.layers.\(idx).self_attn.\(tail)"
        }
        let mlpPrefixes = ["gate_proj.", "up_proj.", "down_proj."]
        if mlpPrefixes.contains(where: { tail.hasPrefix($0) }) {
            return "model.layers.\(idx).mlp.\(tail)"
        }
        return "model." + key
    }

    static func rewriteToDiffusersCLIPKey(_ key: String) -> String {
        if key.hasPrefix("token_embedding.") || key.hasPrefix("position_embedding.") {
            return "text_model.embeddings." + key
        }
        if key.hasPrefix("final_layer_norm.") {
            return "text_model." + key
        }
        guard key.hasPrefix("layers.") else { return "text_model." + key }
        let parts = key.split(separator: ".", maxSplits: 2)
        guard parts.count == 3 else { return "text_model.encoder." + key }
        let idx = parts[1]
        let tail = String(parts[2])
        if ["q_proj.", "k_proj.", "v_proj.", "out_proj."].contains(where: { tail.hasPrefix($0) }) {
            return "text_model.encoder.layers.\(idx).self_attn.\(tail)"
        }
        if ["fc1.", "fc2."].contains(where: { tail.hasPrefix($0) }) {
            return "text_model.encoder.layers.\(idx).mlp.\(tail)"
        }
        return "text_model.encoder." + key
    }

    static func rewriteToDiffusersT5Key(_ key: String) -> String {
        if key == "shared.weight" { return key }
        if key.hasPrefix("final_layer_norm.") { return "encoder." + key }
        guard key.hasPrefix("blocks.") else { return "encoder." + key }
        let parts = key.split(separator: ".", maxSplits: 2)
        guard parts.count == 3 else { return "encoder." + key }
        let idx = parts[1]
        let tail = String(parts[2])
        if ["q.", "k.", "v.", "o.", "relative_attention_bias."].contains(where: { tail.hasPrefix($0) }) {
            return "encoder.block.\(idx).layer.0.SelfAttention.\(tail)"
        }
        if tail.hasPrefix("attn_norm.") {
            return "encoder.block.\(idx).layer.0.layer_norm.\(tail.dropFirst("attn_norm.".count))"
        }
        if ["wi_0.", "wi_1.", "wo."].contains(where: { tail.hasPrefix($0) }) {
            return "encoder.block.\(idx).layer.1.DenseReluDense.\(tail)"
        }
        if tail.hasPrefix("ff_norm.") {
            return "encoder.block.\(idx).layer.1.layer_norm.\(tail.dropFirst("ff_norm.".count))"
        }
        return "encoder.block.\(idx).\(tail)"
    }

    static func rewriteToDiffusersVAEKey(_ key: String) -> String {
        let prefixMap: [(String, String)] = [
            ("enc_conv_in.", "encoder.conv_in."),
            ("down_blocks.", "encoder.down_blocks."),
            ("enc_mid_res1.", "encoder.mid_block.resnets.0."),
            ("enc_mid_res2.", "encoder.mid_block.resnets.1."),
            ("enc_mid_attn.", "encoder.mid_block.attentions.0."),
            ("enc_norm_out.", "encoder.conv_norm_out."),
            ("enc_conv_out.", "encoder.conv_out."),
            ("dec_conv_in.", "decoder.conv_in."),
            ("dec_mid_res1.", "decoder.mid_block.resnets.0."),
            ("dec_mid_res2.", "decoder.mid_block.resnets.1."),
            ("dec_mid_attn.", "decoder.mid_block.attentions.0."),
            ("up_blocks.", "decoder.up_blocks."),
            ("dec_norm_out.", "decoder.conv_norm_out."),
            ("dec_conv_out.", "decoder.conv_out."),
        ]
        var out = key
        for (from, to) in prefixMap where out.hasPrefix(from) {
            out = to + out.dropFirst(from.count)
            break
        }
        out = out.replacingOccurrences(of: ".downsample.", with: ".downsamplers.0.conv.")
        out = out.replacingOccurrences(of: ".upsample.", with: ".upsamplers.0.conv.")
        out = out.replacingOccurrences(of: ".to_out.", with: ".to_out.0.")
        return out
    }
}

extension ImageDiTAuditTestHelpers {
    static func writeDiffusersZImageFixture(in dir: URL, seed: UInt64 = 191) throws -> (ImageDiTConfig, Int) {
        var cfg = ImageDiTConfig(
            modelID: "Tongyi-MAI/Z-Image-Turbo",
            hiddenSize: 48,
            numHeads: 4,
            numLayers: 2,
            latentChannels: 16,
            patchSize: 2
        )
        cfg.qwen3Text = Qwen3TextEncoderConfig(
            vocabSize: 128,
            hiddenSize: 32,
            intermediateSize: 64,
            numHiddenLayers: 1,
            numAttentionHeads: 4,
            numKeyValueHeads: 2
        )
        cfg.vaeConfig = DiffusionVAEConfig(
            inChannels: 3,
            outChannels: 3,
            latentChannels: 16,
            blockOutChannels: [16, 16, 24, 24],
            layersPerBlock: 1,
            normNumGroups: 4
        )
        cfg.vaeConfig.doubleZ = true
        cfg.vaeConfig.decoderLayersPerBlock = 2
        let built = withRandomState(MLXRandom.RandomState(seed: seed)) {
            S3DiTModule(config: cfg, useReasonAdapter: false, supportsNativeRGBA: false)
        }
        eval(built)
        let rawFlat = Dictionary(uniqueKeysWithValues: built.parameters().flattened())
        let nchw = RealWeightImageFixture.convertConv2dToPyTorchNCHW(rawFlat)
        try writeDiffusersZImageComponents(nchw, cfg: cfg, in: dir)
        try RealWeightImageFixture.writeTokenizerJSON(to: dir.appending(component: "tokenizer"), clipStyle: false)
        return (cfg, rawFlat.count)
    }

    private static func writeDiffusersZImageComponents(
        _ nchw: [String: MLXArray],
        cfg: ImageDiTConfig,
        in dir: URL
    ) throws {
        var tf: [String: MLXArray] = [:]
        var te: [String: MLXArray] = [:]
        var vae: [String: MLXArray] = [:]
        for (key, val) in nchw {
            if key.hasPrefix("text_enc.") {
                let sub = String(key.dropFirst("text_enc.".count))
                te[rewriteToDiffusersQwen3Key(sub)] = val
            } else if key.hasPrefix("vae.") {
                let sub = String(key.dropFirst("vae.".count))
                vae[rewriteToDiffusersVAEKey(sub)] = val
            } else {
                tf[key] = val
            }
        }
        te["model.layers.0.self_attn.rotary_emb.inv_freq"] = MLXArray.ones([4], dtype: .float32)
        try RealWeightImageFixture.writeJSON([
            "model_id": cfg.modelID, "hidden_size": cfg.hiddenSize, "num_attention_heads": cfg.numHeads,
            "num_layers": cfg.numLayers, "latent_channels": cfg.latentChannels, "patch_size": cfg.patchSize,
        ], to: dir.appending(path: "transformer/config.json"))
        try RealWeightImageFixture.writeJSON([
            "model_type": "qwen3", "vocab_size": cfg.qwen3Text.vocabSize, "hidden_size": cfg.qwen3Text.hiddenSize,
            "intermediate_size": cfg.qwen3Text.intermediateSize, "num_hidden_layers": cfg.qwen3Text.numHiddenLayers,
            "num_attention_heads": cfg.qwen3Text.numAttentionHeads, "num_key_value_heads": cfg.qwen3Text.numKeyValueHeads,
            "max_sequence_length": cfg.qwen3Text.maxSequenceLength,
        ], to: dir.appending(path: "text_encoder/config.json"))
        try RealWeightImageFixture.writeJSON([
            "_class_name": "AutoencoderKL", "in_channels": 3, "out_channels": 3, "latent_channels": 16,
            "block_out_channels": [16, 16, 24, 24], "layers_per_block": 1, "norm_num_groups": 4,
            "scaling_factor": Double(cfg.vaeConfig.scalingFactor), "shift_factor": Double(cfg.vaeConfig.shiftFactor),
        ], to: dir.appending(path: "vae/config.json"))
        try MLX.save(arrays: tf, url: dir.appending(path: "transformer/diffusion_pytorch_model.safetensors"))
        try MLX.save(arrays: te, url: dir.appending(path: "text_encoder/model.safetensors"))
        try MLX.save(arrays: vae, url: dir.appending(path: "vae/diffusion_pytorch_model.safetensors"))
    }
}

extension ImageDiTAuditTestHelpers {
    static func writeDiffusersFluxFixture(in dir: URL, seed: UInt64 = 197) throws -> (ImageDiTConfig, Int) {
        var cfg = ImageDiTConfig(
            modelID: "black-forest-labs/FLUX.1-schnell",
            hiddenSize: 48,
            numHeads: 4,
            numLayers: 2,
            latentChannels: 16,
            patchSize: 2
        )
        cfg.numDualLayers = 1
        cfg.numSingleLayers = 2
        cfg.clipText = CLIPTextEncoderConfig(
            vocabSize: 128, hiddenSize: 32, intermediateSize: 64,
            numHiddenLayers: 1, numAttentionHeads: 4, maxPositionEmbeddings: 77
        )
        cfg.t5Text = T5TextEncoderConfig(
            vocabSize: 128, dModel: 32, dFF: 64,
            numLayers: 1, numHeads: 4, relativeAttentionNumBuckets: 16
        )
        cfg.vaeConfig = DiffusionVAEConfig(
            inChannels: 3, outChannels: 3, latentChannels: 16,
            blockOutChannels: [16, 16, 24, 24], layersPerBlock: 1, normNumGroups: 4
        )
        cfg.vaeConfig.doubleZ = true
        cfg.vaeConfig.decoderLayersPerBlock = 2
        let built = withRandomState(MLXRandom.RandomState(seed: seed)) {
            FluxKleinDiTModule(config: cfg, usePerceiver: false)
        }
        eval(built)
        let rawFlat = Dictionary(uniqueKeysWithValues: built.parameters().flattened())
        let nchw = RealWeightImageFixture.convertConv2dToPyTorchNCHW(rawFlat)
        try writeDiffusersFluxComponents(nchw, cfg: cfg, in: dir)
        try RealWeightImageFixture.writeTokenizerJSON(to: dir.appending(component: "tokenizer"), clipStyle: true)
        try RealWeightImageFixture.writeTokenizerJSON(to: dir.appending(component: "tokenizer_2"), clipStyle: false)
        return (cfg, rawFlat.count)
    }

    private static func writeDiffusersFluxComponents(
        _ nchw: [String: MLXArray],
        cfg: ImageDiTConfig,
        in dir: URL
    ) throws {
        var tf: [String: MLXArray] = [:]
        var clip: [String: MLXArray] = [:]
        var t5: [String: MLXArray] = [:]
        var vae: [String: MLXArray] = [:]
        for (key, val) in nchw {
            if key.hasPrefix("text_enc.clip.") {
                clip[rewriteToDiffusersCLIPKey(String(key.dropFirst("text_enc.clip.".count)))] = val
            } else if key.hasPrefix("text_enc.t5.") {
                t5[rewriteToDiffusersT5Key(String(key.dropFirst("text_enc.t5.".count)))] = val
            } else if key.hasPrefix("vae.") {
                vae[rewriteToDiffusersVAEKey(String(key.dropFirst("vae.".count)))] = val
            } else {
                tf[key] = val
            }
        }
        clip["text_model.embeddings.position_ids"] = MLXArray(0 ..< 77).asType(.int32)
        if let shared = t5["shared.weight"] {
            t5["encoder.embed_tokens.weight"] = shared
        }
        try writeDiffusersFluxConfigs(cfg: cfg, in: dir)
        try MLX.save(arrays: tf, url: dir.appending(path: "transformer/diffusion_pytorch_model.safetensors"))
        try MLX.save(arrays: clip, url: dir.appending(path: "text_encoder/model.safetensors"))
        try MLX.save(arrays: t5, url: dir.appending(path: "text_encoder_2/model.safetensors"))
        try MLX.save(arrays: vae, url: dir.appending(path: "vae/diffusion_pytorch_model.safetensors"))
    }

    private static func writeDiffusersFluxConfigs(cfg: ImageDiTConfig, in dir: URL) throws {
        try RealWeightImageFixture.writeJSON([
            "_class_name": "FluxTransformer2DModel", "model_id": cfg.modelID, "hidden_size": cfg.hiddenSize,
            "num_attention_heads": cfg.numHeads, "num_layers": cfg.numDualLayers ?? 1,
            "num_single_layers": cfg.numSingleLayers ?? 2, "in_channels": 64, "patch_size": 2,
        ], to: dir.appending(path: "transformer/config.json"))
        try RealWeightImageFixture.writeJSON([
            "model_type": "clip_text_model", "vocab_size": cfg.clipText.vocabSize, "hidden_size": cfg.clipText.hiddenSize,
            "intermediate_size": cfg.clipText.intermediateSize, "num_hidden_layers": cfg.clipText.numHiddenLayers,
            "num_attention_heads": cfg.clipText.numAttentionHeads, "max_position_embeddings": cfg.clipText.maxPositionEmbeddings,
        ], to: dir.appending(path: "text_encoder/config.json"))
        try RealWeightImageFixture.writeJSON([
            "model_type": "t5", "vocab_size": cfg.t5Text.vocabSize, "d_model": cfg.t5Text.dModel,
            "d_ff": cfg.t5Text.dFF, "num_layers": cfg.t5Text.numLayers, "num_heads": cfg.t5Text.numHeads,
            "relative_attention_num_buckets": cfg.t5Text.relativeAttentionNumBuckets,
            "max_sequence_length": cfg.t5Text.maxSequenceLength,
        ], to: dir.appending(path: "text_encoder_2/config.json"))
        try RealWeightImageFixture.writeJSON([
            "_class_name": "AutoencoderKL", "in_channels": 3, "out_channels": 3, "latent_channels": 16,
            "block_out_channels": [16, 16, 24, 24], "layers_per_block": 1, "norm_num_groups": 4,
            "scaling_factor": Double(cfg.vaeConfig.scalingFactor), "shift_factor": Double(cfg.vaeConfig.shiftFactor),
        ], to: dir.appending(path: "vae/config.json"))
    }
}

extension ImageDiTAuditTestHelpers {
    static func writeMLXQuantizedZImageFixture(in dir: URL, seed: UInt64 = 211) throws -> Int {
        var cfg = ImageDiTConfig(
            modelID: "Tongyi-MAI/Z-Image-Turbo",
            hiddenSize: 64,
            numHeads: 4,
            numLayers: 2,
            latentChannels: 16,
            patchSize: 2
        )
        cfg.qwen3Text = Qwen3TextEncoderConfig(
            vocabSize: 128, hiddenSize: 32, intermediateSize: 64,
            numHiddenLayers: 1, numAttentionHeads: 4, numKeyValueHeads: 2
        )
        cfg.vaeConfig = DiffusionVAEConfig(
            inChannels: 3, outChannels: 3, latentChannels: 16,
            blockOutChannels: [32, 32, 32, 32], layersPerBlock: 1, normNumGroups: 4
        )
        let built = withRandomState(MLXRandom.RandomState(seed: seed)) {
            S3DiTModule(config: cfg, useReasonAdapter: false, supportsNativeRGBA: false)
        }
        quantize(model: built, groupSize: 32, bits: 4, mode: .affine) { _, mod in
            guard let lin = mod as? Linear else { return false }
            return lin.weight.dim(-1).isMultiple(of: 32)
        }
        eval(built)
        let flat = Dictionary(uniqueKeysWithValues: built.parameters().flattened())
        try RealWeightImageFixture.writeJSON([
            "model_id": cfg.modelID, "hidden_size": cfg.hiddenSize, "num_attention_heads": cfg.numHeads,
            "num_layers": cfg.numLayers, "latent_channels": cfg.latentChannels, "patch_size": cfg.patchSize,
            "quantization_config": ["bits": 4, "group_size": 32, "mode": "affine"],
        ], to: dir.appending(component: "config.json"))
        try RealWeightImageFixture.writeJSON([
            "model_type": "qwen3", "vocab_size": 128, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2, "max_sequence_length": 32,
        ], to: dir.appending(path: "text_encoder/config.json"))
        try RealWeightImageFixture.writeJSON([
            "in_channels": 3, "out_channels": 3, "latent_channels": 16,
            "block_out_channels": [32, 32, 32, 32], "layers_per_block": 1, "norm_num_groups": 4,
            "scaling_factor": Double(cfg.vaeConfig.scalingFactor), "shift_factor": Double(cfg.vaeConfig.shiftFactor),
        ], to: dir.appending(path: "vae/config.json"))
        try MLX.save(arrays: flat, url: dir.appending(component: "model.safetensors"))
        try RealWeightImageFixture.writeTokenizerJSON(to: dir.appending(component: "tokenizer"), clipStyle: false)
        return flat.count
    }

    static func writeVAEMACaQZImageFixture(in dir: URL, seed: UInt64 = 223) throws -> Int {
        var cfg = ImageDiTConfig(
            modelID: "Tongyi-MAI/Z-Image-Turbo",
            hiddenSize: 48,
            numHeads: 4,
            numLayers: 2,
            latentChannels: 16,
            patchSize: 2
        )
        cfg.qwen3Text = Qwen3TextEncoderConfig(
            vocabSize: 128, hiddenSize: 32, intermediateSize: 64,
            numHiddenLayers: 1, numAttentionHeads: 4, numKeyValueHeads: 2
        )
        cfg.vaeConfig = DiffusionVAEConfig(
            inChannels: 3, outChannels: 3, latentChannels: 16,
            blockOutChannels: [32, 32, 32, 32], layersPerBlock: 1, normNumGroups: 4
        )
        let built = withRandomState(MLXRandom.RandomState(seed: seed)) {
            S3DiTModule(config: cfg, useReasonAdapter: false, supportsNativeRGBA: false)
        }
        var spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
        spec.hasBias = true
        try MACaQNativeLoader.install(["enc_mid_attn.to_q": spec], in: built.vae)
        eval(built)
        let flat = Dictionary(uniqueKeysWithValues: built.parameters().flattened())
        try RealWeightImageFixture.writeJSON([
            "model_id": cfg.modelID, "hidden_size": cfg.hiddenSize, "num_attention_heads": cfg.numHeads,
            "num_layers": cfg.numLayers, "latent_channels": cfg.latentChannels, "patch_size": cfg.patchSize,
        ], to: dir.appending(component: "config.json"))
        try RealWeightImageFixture.writeJSON([
            "model_type": "qwen3", "vocab_size": 128, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2, "max_sequence_length": 32,
        ], to: dir.appending(path: "text_encoder/config.json"))
        try RealWeightImageFixture.writeJSON([
            "in_channels": 3, "out_channels": 3, "latent_channels": 16,
            "block_out_channels": [32, 32, 32, 32], "layers_per_block": 1, "norm_num_groups": 4,
            "scaling_factor": Double(cfg.vaeConfig.scalingFactor), "shift_factor": Double(cfg.vaeConfig.shiftFactor),
            "macaq_quantization": [
                "version": 1, "alpha": 0.5,
                "modules": [
                    "enc_mid_attn.to_q": [
                        "bits": 4, "group_size": 32, "mode": "affine", "hadamard_block": 32, "has_bias": true,
                    ],
                ],
            ],
        ], to: dir.appending(path: "vae/config.json"))
        try MLX.save(arrays: flat, url: dir.appending(component: "model.safetensors"))
        try RealWeightImageFixture.writeTokenizerJSON(to: dir.appending(component: "tokenizer"), clipStyle: false)
        return flat.count
    }
}
