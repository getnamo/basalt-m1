import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

enum RealWeightImageFixture {
    static func writeJSON(_ object: [String: Any], to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        try data.write(to: url)
    }

    static func writeExtensionlessSymlink(
        arrays: [String: MLXArray],
        blobsDir: URL,
        blobName: String,
        linkURL: URL
    ) throws {
        try FileManager.default.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: linkURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        let staging = blobsDir.appending(component: blobName + ".tmp.safetensors")
        let blob = blobsDir.appending(component: blobName)
        try MLX.save(arrays: arrays, url: staging)
        if FileManager.default.fileExists(atPath: blob.path) {
            try FileManager.default.removeItem(at: blob)
        }
        try FileManager.default.moveItem(at: staging, to: blob)
        try FileManager.default.createSymbolicLink(at: linkURL, withDestinationURL: blob)
    }

    static func writeSharded(
        arrays: [String: MLXArray],
        in directory: URL,
        blobsDir: URL? = nil,
        indexName: String = "model.safetensors.index.json"
    ) throws {
        let keys = arrays.keys.sorted()
        let splitAt = max(1, keys.count / 2)
        var shard1: [String: MLXArray] = [:]
        var shard2: [String: MLXArray] = [:]
        var weightMap: [String: String] = [:]
        for (idx, key) in keys.enumerated() {
            guard let val = arrays[key] else { continue }
            if idx < splitAt {
                shard1[key] = val
                weightMap[key] = "model-00001-of-00002.safetensors"
            } else {
                shard2[key] = val
                weightMap[key] = "model-00002-of-00002.safetensors"
            }
        }
        let s1 = directory.appending(component: "model-00001-of-00002.safetensors")
        let s2 = directory.appending(component: "model-00002-of-00002.safetensors")
        if let blobsDir {
            try writeExtensionlessSymlink(arrays: shard1, blobsDir: blobsDir, blobName: "blob_img_1", linkURL: s1)
            try writeExtensionlessSymlink(arrays: shard2, blobsDir: blobsDir, blobName: "blob_img_2", linkURL: s2)
        } else {
            try MLX.save(arrays: shard1, url: s1)
            try MLX.save(arrays: shard2, url: s2)
        }
        try writeJSON(["metadata": [:], "weight_map": weightMap], to: directory.appending(component: indexName))
    }

    static func convertConv2dToPyTorchNCHW(_ arrays: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (key, tensor) in arrays {
            if key.hasSuffix(".weight") && tensor.ndim == 4 {
                out[key] = tensor.transposed(0, 3, 1, 2)
            } else {
                out[key] = tensor
            }
        }
        return out
    }

    static func writeTokenizerJSON(to directory: URL, clipStyle: Bool = false) throws {
        var vocab: [String: Int] = [
            "<pad>": 0,
            "<bos>": 1,
            "<eos>": 2,
            "<unk>": 3,
        ]
        let words = [
            "basalt", "volcanic", "ocean", "sunrise", "crimson", "emerald",
            "mountain", "glacier", "cathedral", "cyberpunk", "lantern", "forest",
            "desert", "aurora", "marble", "statue",
        ]
        for (idx, word) in words.enumerated() {
            let key = clipStyle ? (word + "</w>") : word
            vocab[key] = 10 + idx
            if !clipStyle {
                vocab["Ġ" + word] = 40 + idx
            }
        }
        try writeJSON(
            [
                "model": ["type": "BPE", "vocab": vocab],
                "added_tokens": [
                    ["id": 0, "content": "<pad>"],
                    ["id": 1, "content": "<bos>"],
                    ["id": 2, "content": "<eos>"],
                    ["id": 3, "content": "<unk>"],
                ],
            ],
            to: directory.appending(component: "tokenizer.json")
        )
        try writeJSON(
            [
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "pad_token": "<pad>",
                "unk_token": "<unk>",
            ],
            to: directory.appending(component: "tokenizer_config.json")
        )
    }

    static func collectCompleted(_ synth: any ImageSynthesizer, _ req: ImageGenerationRequest) async throws -> ImageCompletedArtifact {
        var finalArtifact: ImageCompletedArtifact?
        for try await event in try await synth.generate(req) {
            if case .completed(let artifact) = event {
                finalArtifact = artifact
            }
        }
        return try #require(finalArtifact)
    }

    static func assertCorruptedError(_ error: BasaltError?, contains needle: String) {
        guard case .weightsCorrupted(_, let reason) = error else {
            Issue.record("expected weightsCorrupted containing '\(needle)', got \(String(describing: error))")
            return
        }
        #expect(reason.contains(needle))
    }
}

extension RealWeightImageFixture {
    static func writeZImageFixture(
        in dir: URL,
        seed: UInt64 = 71,
        pytorchConvLayout: Bool = false,
        sharded: Bool = false,
        blobsDir: URL? = nil,
        multiComponent: Bool = false
    ) throws -> (config: ImageDiTConfig, expectedCount: Int) {
        var cfg = ImageDiTConfig(
            modelID: "Tongyi-MAI/Z-Image-Turbo",
            hiddenSize: 48,
            numHeads: 4,
            numLayers: 2,
            latentChannels: 16,
            patchSize: 2
        )
        cfg.flowShift = 3.0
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
        let built = withRandomState(MLXRandom.RandomState(seed: seed)) {
            S3DiTModule(config: cfg, useReasonAdapter: false, supportsNativeRGBA: false)
        }
        eval(built)
        let rawFlat = Dictionary(uniqueKeysWithValues: built.parameters().flattened())
        let exported = pytorchConvLayout ? convertConv2dToPyTorchNCHW(rawFlat) : rawFlat
        try writeZImageConfigs(cfg: cfg, in: dir, multiComponent: multiComponent)
        if multiComponent {
            try writeMultiComponentZImageWeights(exported, in: dir)
        } else if sharded {
            try writeSharded(arrays: exported, in: dir, blobsDir: blobsDir)
        } else {
            try MLX.save(arrays: exported, url: dir.appending(component: "model.safetensors"))
        }
        try writeTokenizerJSON(to: dir.appending(component: "tokenizer"), clipStyle: false)
        return (cfg, rawFlat.count)
    }

    private static func writeZImageConfigs(cfg: ImageDiTConfig, in dir: URL, multiComponent: Bool) throws {
        let tfCfg: [String: Any] = [
            "model_id": cfg.modelID,
            "hidden_size": cfg.hiddenSize,
            "num_attention_heads": cfg.numHeads,
            "num_layers": cfg.numLayers,
            "latent_channels": cfg.latentChannels,
            "patch_size": cfg.patchSize,
            "flow_shift": Double(cfg.flowShift),
        ]
        try writeJSON(tfCfg, to: dir.appending(path: multiComponent ? "transformer/config.json" : "config.json"))
        try writeJSON(
            [
                "model_type": "qwen3",
                "vocab_size": cfg.qwen3Text.vocabSize,
                "hidden_size": cfg.qwen3Text.hiddenSize,
                "intermediate_size": cfg.qwen3Text.intermediateSize,
                "num_hidden_layers": cfg.qwen3Text.numHiddenLayers,
                "num_attention_heads": cfg.qwen3Text.numAttentionHeads,
                "num_key_value_heads": cfg.qwen3Text.numKeyValueHeads,
                "max_sequence_length": cfg.qwen3Text.maxSequenceLength,
            ],
            to: dir.appending(path: "text_encoder/config.json")
        )
        try writeJSON(
            [
                "in_channels": cfg.vaeConfig.inChannels,
                "out_channels": cfg.vaeConfig.outChannels,
                "latent_channels": cfg.vaeConfig.latentChannels,
                "block_out_channels": cfg.vaeConfig.blockOutChannels,
                "layers_per_block": cfg.vaeConfig.layersPerBlock,
                "norm_num_groups": cfg.vaeConfig.normNumGroups,
                "scaling_factor": Double(cfg.vaeConfig.scalingFactor),
                "shift_factor": Double(cfg.vaeConfig.shiftFactor),
            ],
            to: dir.appending(path: "vae/config.json")
        )
        try writeJSON(["shift": Double(cfg.flowShift)], to: dir.appending(path: "scheduler/scheduler_config.json"))
    }

    private static func writeMultiComponentZImageWeights(_ arrays: [String: MLXArray], in dir: URL) throws {
        var tf: [String: MLXArray] = [:]
        var te: [String: MLXArray] = [:]
        var vae: [String: MLXArray] = [:]
        for (key, val) in arrays {
            if key.hasPrefix("text_enc.") {
                te[String(key.dropFirst("text_enc.".count))] = val
            } else if key.hasPrefix("vae.") {
                vae[String(key.dropFirst("vae.".count))] = val
            } else {
                tf[key] = val
            }
        }
        try FileManager.default.createDirectory(at: dir.appending(component: "transformer"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: dir.appending(component: "text_encoder"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: dir.appending(component: "vae"), withIntermediateDirectories: true)
        try MLX.save(arrays: tf, url: dir.appending(path: "transformer/diffusion_pytorch_model.safetensors"))
        try MLX.save(arrays: te, url: dir.appending(path: "text_encoder/model.safetensors"))
        try MLX.save(arrays: vae, url: dir.appending(path: "vae/diffusion_pytorch_model.safetensors"))
    }
}

extension RealWeightImageFixture {
    static func writeFluxFixture(
        in dir: URL,
        seed: UInt64 = 83,
        pytorchConvLayout: Bool = false,
        sharded: Bool = false,
        blobsDir: URL? = nil,
        multiComponent: Bool = false
    ) throws -> (config: ImageDiTConfig, expectedCount: Int) {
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
            vocabSize: 128,
            hiddenSize: 32,
            intermediateSize: 64,
            numHiddenLayers: 1,
            numAttentionHeads: 4,
            maxPositionEmbeddings: 77
        )
        cfg.t5Text = T5TextEncoderConfig(
            vocabSize: 128,
            dModel: 32,
            dFF: 64,
            numLayers: 1,
            numHeads: 4,
            relativeAttentionNumBuckets: 16
        )
        cfg.vaeConfig = DiffusionVAEConfig(
            inChannels: 3,
            outChannels: 3,
            latentChannels: 16,
            blockOutChannels: [16, 16, 24, 24],
            layersPerBlock: 1,
            normNumGroups: 4
        )
        let built = withRandomState(MLXRandom.RandomState(seed: seed)) {
            FluxKleinDiTModule(config: cfg, usePerceiver: false)
        }
        eval(built)
        let rawFlat = Dictionary(uniqueKeysWithValues: built.parameters().flattened())
        let exported = pytorchConvLayout ? convertConv2dToPyTorchNCHW(rawFlat) : rawFlat
        try writeFluxConfigs(cfg: cfg, in: dir, multiComponent: multiComponent)
        if multiComponent {
            try writeMultiComponentFluxWeights(exported, in: dir)
        } else if sharded {
            try writeSharded(arrays: exported, in: dir, blobsDir: blobsDir)
        } else {
            try MLX.save(arrays: exported, url: dir.appending(component: "model.safetensors"))
        }
        try writeTokenizerJSON(to: dir.appending(component: "tokenizer"), clipStyle: true)
        try writeTokenizerJSON(to: dir.appending(component: "tokenizer_2"), clipStyle: false)
        return (cfg, rawFlat.count)
    }

    private static func writeFluxConfigs(cfg: ImageDiTConfig, in dir: URL, multiComponent: Bool) throws {
        let tfCfg: [String: Any] = [
            "_class_name": "FluxTransformer2DModel",
            "model_id": cfg.modelID,
            "hidden_size": cfg.hiddenSize,
            "num_attention_heads": cfg.numHeads,
            "num_layers": cfg.numDualLayers ?? 1,
            "num_single_layers": cfg.numSingleLayers ?? 2,
            "latent_channels": cfg.latentChannels,
            "patch_size": cfg.patchSize,
        ]
        try writeJSON(tfCfg, to: dir.appending(path: multiComponent ? "transformer/config.json" : "config.json"))
        try writeJSON(
            [
                "model_type": "clip_text_model",
                "vocab_size": cfg.clipText.vocabSize,
                "hidden_size": cfg.clipText.hiddenSize,
                "intermediate_size": cfg.clipText.intermediateSize,
                "num_hidden_layers": cfg.clipText.numHiddenLayers,
                "num_attention_heads": cfg.clipText.numAttentionHeads,
                "max_position_embeddings": cfg.clipText.maxPositionEmbeddings,
            ],
            to: dir.appending(path: "text_encoder/config.json")
        )
        try writeJSON(
            [
                "model_type": "t5",
                "vocab_size": cfg.t5Text.vocabSize,
                "d_model": cfg.t5Text.dModel,
                "d_ff": cfg.t5Text.dFF,
                "num_layers": cfg.t5Text.numLayers,
                "num_heads": cfg.t5Text.numHeads,
                "relative_attention_num_buckets": cfg.t5Text.relativeAttentionNumBuckets,
                "max_sequence_length": cfg.t5Text.maxSequenceLength,
            ],
            to: dir.appending(path: "text_encoder_2/config.json")
        )
        try writeJSON(
            [
                "in_channels": cfg.vaeConfig.inChannels,
                "out_channels": cfg.vaeConfig.outChannels,
                "latent_channels": cfg.vaeConfig.latentChannels,
                "block_out_channels": cfg.vaeConfig.blockOutChannels,
                "layers_per_block": cfg.vaeConfig.layersPerBlock,
                "norm_num_groups": cfg.vaeConfig.normNumGroups,
                "scaling_factor": Double(cfg.vaeConfig.scalingFactor),
                "shift_factor": Double(cfg.vaeConfig.shiftFactor),
            ],
            to: dir.appending(path: "vae/config.json")
        )
        try writeJSON(["base_shift": 0.5, "max_shift": 1.15], to: dir.appending(path: "scheduler/scheduler_config.json"))
    }

    private static func writeMultiComponentFluxWeights(_ arrays: [String: MLXArray], in dir: URL) throws {
        var tf: [String: MLXArray] = [:]
        var clip: [String: MLXArray] = [:]
        var t5: [String: MLXArray] = [:]
        var vae: [String: MLXArray] = [:]
        for (key, val) in arrays {
            if key.hasPrefix("text_enc.clip.") {
                clip[String(key.dropFirst("text_enc.clip.".count))] = val
            } else if key.hasPrefix("text_enc.t5.") {
                t5[String(key.dropFirst("text_enc.t5.".count))] = val
            } else if key.hasPrefix("vae.") {
                vae[String(key.dropFirst("vae.".count))] = val
            } else {
                tf[key] = val
            }
        }
        try FileManager.default.createDirectory(at: dir.appending(component: "transformer"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: dir.appending(component: "text_encoder"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: dir.appending(component: "text_encoder_2"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: dir.appending(component: "vae"), withIntermediateDirectories: true)
        try MLX.save(arrays: tf, url: dir.appending(path: "transformer/diffusion_pytorch_model.safetensors"))
        try MLX.save(arrays: clip, url: dir.appending(path: "text_encoder/model.safetensors"))
        try MLX.save(arrays: t5, url: dir.appending(path: "text_encoder_2/model.safetensors"))
        try MLX.save(arrays: vae, url: dir.appending(path: "vae/diffusion_pytorch_model.safetensors"))
    }
}
