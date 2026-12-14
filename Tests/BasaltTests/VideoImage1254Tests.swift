import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("LTX-2.5 AV-DiT Real-Weight Promotion, Ideogram-4.6-dev & Vidu-S3 Scoping (#1254)", .serialized)
struct VideoImage1254Tests {
    @Test("LTX-2.5 real HF layout discovery, safetensors sanitization, and split-QKV fusion load cleanly")
    func ltx25RealLayoutDiscoveryAndSanitization() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "ltx25-1254-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let (cfgData, refModel) = try Self.writeLTX25SyntheticLayout(in: root)

        let layout = LTX25ComponentLayout.discover(in: root)
        #expect(layout.isLTX25Layout && layout.transformerFiles.count == 1)
        #expect(layout.textEncoderFiles.count == 1 && layout.videoVAEFiles.count == 1 && layout.audioVAEFiles.count == 1)
        #expect(layout.spatialUpscalerFiles.count == 1 && layout.durationHeadFiles.count == 1)
        #expect(VideoDiTCheckpointCompat.isVideoDiTDirectory(root))
        let detected = try UniversalSourceReader.detect(at: root)
        #expect(detected.format == "dense:bf16" && detected.totalBytes > 0)

        let loaded = try LTX25AVDiTModel(configurationData: cfgData)
        try VideoDiTCheckpointCompat.loadWeightsIfPresent(in: root, into: loaded)
        let vLat = MLXRandom.normal([1, 4, 16], dtype: .float32, key: MLXRandom.key(7))
        let aLat = MLXRandom.normal([1, 2, 8], dtype: .float32, key: MLXRandom.key(8))
        let txt = MLXRandom.normal([1, 3, 64], dtype: .float32, key: MLXRandom.key(9))
        let refOut = refModel.predictAudioVideoVelocity(videoLatents: vLat, audioLatents: aLat, textTokens: txt, timestep: 0.4)
        let loadOut = loaded.predictAudioVideoVelocity(videoLatents: vLat, audioLatents: aLat, textTokens: txt, timestep: 0.4)
        let diff = abs(refOut.videoVelocity - loadOut.videoVelocity).max()
        eval(diff)
        #expect(diff.item(Float.self) < 1e-5)

        let runner = try PhasedVideoRunnerActor(identifier: "Lightricks/LTX-2.5", options: .init(directory: root))
        #expect(runner.descriptor.defaultSteps == 40)
        #expect(VideoModelDescriptor.detect(identifier: "Lightricks/LTX-2.5-22B-Distilled").defaultSteps == 8)
        #expect(runner.discoveredComponentSummary["audio_vae"] == ["ltx-2.5-audio-vae-bf16.safetensors"])
        #expect(runner.discoveredComponentSummary["duration_head"] == ["ltx-2.5-duration-head-bf16.safetensors"])
    }

    @Test("Ideogram-4.6-dev model supports real transformer schema, image-to-image flow, checkpoint sanitization, and registry")
    func ideogram46ModelAndImagePipeline() async throws {
        let realJSON = Data("""
            {"_class_name":"Ideogram46Transformer2DModel","model_type":"ideogram_4_6","num_layers":2,"num_attention_heads":4,"attention_head_dim":16,"intermediate_size":128,"in_channels":16,"out_channels":16,"ref_in_channels":64,"adaln_dim":32,"llm_features_dim":64,"norm_eps":1e-5,"rope_theta":5000000.0,"mrope_section":[4,2,2],"patch_size":2,"vocab_size":256}
            """.utf8)
        let model = try withRandomState(MLXRandom.RandomState(seed: 12541)) {
            try Ideogram46Model(configurationData: realJSON)
        }
        eval(model)
        #expect(model.configuration.hiddenSize == 64)
        #expect(model.configuration.inChannels == 16)
        #expect(model.configuration.refInChannels == 64)

        let latents = MLXRandom.normal([1, 4, 4, 4], dtype: .float32, key: MLXRandom.key(11))
        let refLatents = MLXRandom.normal([1, 4, 4, 4], dtype: .float32, key: MLXRandom.key(12))
        let textFeatures = MLXRandom.normal([1, 4, 64], dtype: .float32, key: MLXRandom.key(13))
        let t2iVel = model.predictFlowVelocity(latents: latents, textFeatures: textFeatures, timestep: 0.5)
        let i2iVel = model.predictFlowVelocity(latents: latents, referenceLatents: refLatents, textFeatures: textFeatures, timestep: 0.5)
        let stepped = model.eulerStep(latents: latents, referenceLatents: refLatents, textFeatures: textFeatures, timestep: 0.5, dt: -0.25)
        eval(t2iVel, i2iVel, stepped)
        #expect(t2iVel.shape == [1, 4, 4, 4] && i2iVel.shape == [1, 4, 4, 4] && stepped.shape == [1, 4, 4, 4])
        let editDelta = abs(t2iVel - i2iVel).max()
        eval(editDelta)
        #expect(editDelta.item(Float.self) > 1e-5)

        let reloaded = try Self.reloadIdeogramViaRealWeights(from: model, configData: realJSON)
        let reloadedVel = reloaded.predictFlowVelocity(latents: latents, referenceLatents: refLatents, textFeatures: textFeatures, timestep: 0.5)
        let velDiff = abs(i2iVel - reloadedVel).max()
        eval(velDiff)
        #expect(velDiff.item(Float.self) < 1e-5)

        let desc = ImageModelDescriptor.detect(identifier: "ideogram-ai/Ideogram-4.6-dev", configJSON: ["_class_name": "Ideogram46Pipeline"])
        #expect(desc.family == .ideogram46 && desc.supportsMultiReferenceEdit && desc.supportsReferenceKVCache)

        await MLXInferenceEngine.registerAliases()
        for alias in ["ltx_2_5_av", "ltx-2.5", "ideogram_4_6", "ideogram-4.6"] {
            #expect(await LLMTypeRegistry.shared.contains(alias))
        }
    }

    @Test("Ideogram-4.6-dev directory loads strictly through ImageSynthesizerLoader")
    func ideogram46StrictImageDirectoryLoad() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "ideogram46-img-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root.appending(component: "transformer"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: root.appending(component: "tokenizer"), withIntermediateDirectories: true)
        let cfgData = Data(Ideogram46Configuration.tinyConfigJSON.utf8)
        try cfgData.write(to: root.appending(path: "transformer/config.json"))
        try RealWeightImageFixture.writeJSON(
            [
                "_class_name": "Ideogram46Pipeline",
                "transformer": ["diffusers", "Ideogram46Transformer2DModel"],
                "text_encoder": ["transformers", "Qwen3VLModel"],
                "vae": ["diffusers", "AutoencoderKLFlux2"],
            ],
            to: root.appending(component: "model_index.json")
        )
        let refModel = try withRandomState(MLXRandom.RandomState(seed: 12542)) {
            try Ideogram46Model(configurationData: cfgData)
        }
        eval(refModel)
        let expectedParams = Dictionary(uniqueKeysWithValues: refModel.parameters().flattened())
        try MLX.save(arrays: expectedParams, url: root.appending(path: "transformer/0.safetensors"))
        try RealWeightImageFixture.writeJSON(
            ["<pad>": 0, "<bos>": 1, "<eos>": 2, "cat": 3, "dog": 4],
            to: root.appending(path: "tokenizer/vocab.json")
        )
        #expect(DiTBlockQuantizer.isDiTCheckpoint(root))
        let synth = try await ImageSynthesizerLoader.load(
            identifier: "ideogram-ai/Ideogram-4.6-dev",
            directory: root,
            requireStrictTokenizers: true
        )
        let ideo = try #require(synth as? Ideogram46Synthesizer)
        #expect(ideo.descriptor.family == .ideogram46)
        #expect(ideo.strictLoadReport?.zeroRandomParameters == true)
        #expect(ideo.strictLoadReport?.loadedParameterCount == expectedParams.count)
    }

    @Test("Vidu-S3 metadata config parses real GensPI/Vidu-S3 schemas and fails closed on execution")
    func viduS3ScopingAndFailClosedDiagnostics() throws {
        let miniJSON = Data("""
            {"hidden_size":4096,"video_channels":48,"num_attention_heads":32,"num_layers":24,"ffn_hidden_size":10880,"gemm_backend":"bf16","task":"avatar","text_dim":3584,"caption_length":4096,"dac_channels":64,"rope_interpolate_factor":8.333333333333334,"speech_channels":768,"reference_embeddings":8}
            """.utf8)
        let miniCfg = try JSONDecoder().decode(ViduS3BackboneConfig.self, from: miniJSON)
        #expect(miniCfg.hiddenSize == 4096 && miniCfg.numLayers == 24 && !miniCfg.isMoEPro)

        let proJSON = Data("""
            {"hidden_size":4096,"video_channels":48,"num_attention_heads":32,"num_layers":29,"ffn_hidden_size":24576,"gemm_backend":"bf16","task":"editing","text_dim":3584,"caption_length":4096,"num_experts":256,"expert_hidden_size":1920,"top_k":8,"condition_ffn_hidden_size":16320}
            """.utf8)
        let proCfg = try JSONDecoder().decode(ViduS3BackboneConfig.self, from: proJSON)
        #expect(proCfg.numLayers == 29 && proCfg.numExperts == 256 && proCfg.topK == 8 && proCfg.isMoEPro)

        let detected = VideoModelDescriptor.detect(identifier: "GensPI/Vidu-S3", configJSON: ["_class_name": "ViduS3Pipeline"])
        #expect(detected.family == .viduS3 && detected.isUnsupportedForExecution)
        #expect(ModelCapabilities.of(modelType: "vidu_s3") == nil)

        let hfEntry = HFRepoSnapshotEntry(
            id: "GensPI/Vidu-S3",
            downloads: 500,
            metadata: HFRepoMetadata(pipelineTag: "image-to-video", modelType: "vidu_s3"),
            readiness: .go
        )
        let readiness = HFReadinessClassifier.classify(entry: hfEntry)
        #expect(readiness.blockedReason?.contains("Vidu-S3") == true)

        #expect(throws: BasaltError.self) {
            _ = try PhasedVideoRunnerActor(identifier: "GensPI/Vidu-S3")
        }
    }

    @Test("ArchitectureIntrospector recognizes LTX-2.5 AV-DiT, Ideogram-4.6, and Vidu-S3 topologies without BSL-401")
    func introspectorRecognizesMediaDiTAndViduS3() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "introspect-1254-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let scanner = TensorTopologyScanner()
        let introspector = ArchitectureIntrospector()

        let ltxDir = root.appending(component: "ltx25")
        try FileManager.default.createDirectory(at: ltxDir, withIntermediateDirectories: true)
        try MLX.save(arrays: Self.ltxTopologyTensors(), url: ltxDir.appending(component: "model.safetensors"))
        let ltxInferred = try introspector.validateFailClosed(try scanner.scan(directory: ltxDir))
        #expect(ltxInferred.dimensions.dModel == 64 && ltxInferred.dimensions.numLayers == 1)
        #expect(ltxInferred.multimodalTowers.first?.videoDiT?.hasAudioTrack == true)

        let ideoDir = root.appending(component: "ideogram46")
        try FileManager.default.createDirectory(at: ideoDir, withIntermediateDirectories: true)
        try MLX.save(arrays: Self.ideogramTopologyTensors(), url: ideoDir.appending(component: "model.safetensors"))
        let ideoInferred = try introspector.validateFailClosed(try scanner.scan(directory: ideoDir))
        #expect(ideoInferred.dimensions.dModel == 64 && ideoInferred.dimensions.numLayers == 1)

        let viduDir = root.appending(component: "vidu_s3")
        try FileManager.default.createDirectory(at: viduDir, withIntermediateDirectories: true)
        try MLX.save(arrays: Self.viduTopologyTensors(), url: viduDir.appending(component: "model.safetensors"))
        let viduInferred = try introspector.validateFailClosed(try scanner.scan(directory: viduDir))
        #expect(viduInferred.dimensions.dModel == 128 && viduInferred.dimensions.numLayers == 1)
        #expect(viduInferred.multimodalTowers.first?.videoDiT?.hasAdaLN == true)
        #expect(viduInferred.multimodalTowers.first?.videoDiT?.hasAudioTrack == true)
    }
}

extension VideoImage1254Tests {
    private static func writeLTX25SyntheticLayout(in root: URL) throws -> (Data, LTX25AVDiTModel) {
        for sub in ["diffusion_models", "text_encoders", "vae", "latent_upscale_models", "model_patches"] {
            try FileManager.default.createDirectory(at: root.appending(component: sub), withIntermediateDirectories: true)
        }
        let cfgData = Data("""
            {"model_type":"ltx_2_5_av","vocab_size":256,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"intermediate_size":128,"video_channels":16,"audio_channels":8}
            """.utf8)
        let refModel = try withRandomState(MLXRandom.RandomState(seed: 1254)) {
            try LTX25AVDiTModel(configurationData: cfgData)
        }
        eval(refModel)
        var rawCheckpoint: [String: MLXArray] = [:]
        for (key, tensor) in refModel.parameters().flattened() {
            appendSanitizedLTX25Key(key, tensor: tensor, into: &rawCheckpoint)
        }
        let tfFile = root.appending(path: "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors")
        try MLX.save(arrays: rawCheckpoint, url: tfFile)
        try MLX.save(arrays: ["dummy": MLXArray.zeros([2])], url: root.appending(path: "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"))
        try MLX.save(arrays: ["dummy": MLXArray.zeros([2])], url: root.appending(path: "vae/ltx-2.5-video-vae-bf16.safetensors"))
        try MLX.save(arrays: ["dummy": MLXArray.zeros([2])], url: root.appending(path: "vae/ltx-2.5-audio-vae-bf16.safetensors"))
        try MLX.save(arrays: ["dummy": MLXArray.zeros([2])], url: root.appending(path: "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"))
        try MLX.save(arrays: ["dummy": MLXArray.zeros([2])], url: root.appending(path: "model_patches/ltx-2.5-duration-head-bf16.safetensors"))
        return (cfgData, refModel)
    }

    private static func appendSanitizedLTX25Key(_ key: String, tensor: MLXArray, into dict: inout [String: MLXArray]) {
        if key == "video_in.weight" || key == "video_in.bias" {
            let suffix = key.hasSuffix(".bias") ? "bias" : "weight"
            dict["model.diffusion_model.patchify_proj.\(suffix)"] = tensor
        } else if key == "audio_in.weight" || key == "audio_in.bias" {
            let suffix = key.hasSuffix(".bias") ? "bias" : "weight"
            dict["model.diffusion_model.audio_patchify_proj.\(suffix)"] = tensor
        } else if key.hasPrefix("blocks."), key.hasSuffix(".qkv.weight") {
            let prefix = "model.diffusion_model.transformer_blocks." + key.dropFirst("blocks.".count).dropLast(".qkv.weight".count)
            let chunks = split(tensor, parts: 3, axis: 0)
            dict["\(prefix).attn1.to_q.weight"] = chunks[0]
            dict["\(prefix).attn1.to_k.weight"] = chunks[1]
            dict["\(prefix).attn1.to_v.weight"] = chunks[2]
        } else {
            dict["model.diffusion_model." + key] = tensor
        }
    }

    private static func reloadIdeogramViaRealWeights(from model: Ideogram46Model, configData: Data) throws -> Ideogram46Model {
        var weights: [String: MLXArray] = [:]
        for (key, tensor) in model.parameters().flattened() {
            weights["transformer." + key] = tensor
        }
        weights["transformer.rotary_emb.inv_freq"] = MLXArray.zeros([8], dtype: .float32)
        weights["vae.decoder.conv_in.weight"] = MLXArray.zeros([4, 3, 3, 4], dtype: .float32)
        weights["text_encoder.layers.0.self_attn.q_proj.weight"] = MLXArray.zeros([8, 8], dtype: .bfloat16)
        let reloaded = try Ideogram46Model(configurationData: configData)
        let sanitized = reloaded.sanitize(weights: weights)
        #expect(sanitized.count == model.parameters().flattened().count)
        reloaded.update(parameters: ModuleParameters.unflattened(Array(sanitized)))
        eval(reloaded)
        return reloaded
    }

    private static func ltxTopologyTensors() -> [String: MLXArray] {
        [
            "model.diffusion_model.patchify_proj.weight": MLXArray.zeros([64, 16], dtype: .bfloat16),
            "model.diffusion_model.audio_patchify_proj.weight": MLXArray.zeros([64, 8], dtype: .bfloat16),
            "model.diffusion_model.transformer_blocks.0.norm1.weight": MLXArray.zeros([64], dtype: .bfloat16),
            "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight": MLXArray.zeros([64, 64], dtype: .bfloat16),
            "model.diffusion_model.transformer_blocks.0.attn1.to_k.weight": MLXArray.zeros([64, 64], dtype: .bfloat16),
            "model.diffusion_model.transformer_blocks.0.attn1.to_v.weight": MLXArray.zeros([64, 64], dtype: .bfloat16),
            "model.diffusion_model.transformer_blocks.0.attn1.to_out.0.weight": MLXArray.zeros([64, 64], dtype: .bfloat16),
            "model.diffusion_model.transformer_blocks.0.ff.net.0.proj.weight": MLXArray.zeros([128, 64], dtype: .bfloat16),
            "model.diffusion_model.transformer_blocks.0.ff.net.2.weight": MLXArray.zeros([64, 128], dtype: .bfloat16),
            "model.diffusion_model.proj_out.weight": MLXArray.zeros([16, 64], dtype: .bfloat16),
            "model.diffusion_model.audio_proj_out.weight": MLXArray.zeros([8, 64], dtype: .bfloat16),
        ]
    }

    private static func ideogramTopologyTensors() -> [String: MLXArray] {
        [
            "embed_image_indicator.weight": MLXArray.zeros([2, 64], dtype: .bfloat16),
            "reference_latent_indicator.weight": MLXArray.zeros([2, 64], dtype: .bfloat16),
            "input_proj.weight": MLXArray.zeros([64, 16], dtype: .bfloat16),
            "input_proj.bias": MLXArray.zeros([64], dtype: .bfloat16),
            "ref_latent_proj.weight": MLXArray.zeros([64, 64], dtype: .bfloat16),
            "llm_cond_norm.weight": MLXArray.zeros([64], dtype: .bfloat16),
            "llm_cond_proj.weight": MLXArray.zeros([64, 64], dtype: .bfloat16),
            "t_embedding.mlp_in.weight": MLXArray.zeros([64, 64], dtype: .bfloat16),
            "t_embedding.mlp_out.weight": MLXArray.zeros([64, 64], dtype: .bfloat16),
            "adaln_proj.weight": MLXArray.zeros([32, 64], dtype: .bfloat16),
            "layers.0.adaln_modulation.weight": MLXArray.zeros([256, 32], dtype: .bfloat16),
            "layers.0.attention_norm1.weight": MLXArray.zeros([64], dtype: .bfloat16),
            "layers.0.attention.norm_q.weight": MLXArray.zeros([16], dtype: .bfloat16),
            "layers.0.attention.norm_k.weight": MLXArray.zeros([16], dtype: .bfloat16),
            "layers.0.attention.to_q.weight": MLXArray.zeros([64, 64], dtype: .bfloat16),
            "layers.0.attention.to_k.weight": MLXArray.zeros([64, 64], dtype: .bfloat16),
            "layers.0.attention.to_v.weight": MLXArray.zeros([64, 64], dtype: .bfloat16),
            "layers.0.attention.to_out.0.weight": MLXArray.zeros([64, 64], dtype: .bfloat16),
            "layers.0.attention_norm2.weight": MLXArray.zeros([64], dtype: .bfloat16),
            "layers.0.ffn_norm1.weight": MLXArray.zeros([64], dtype: .bfloat16),
            "layers.0.feed_forward.w1.weight": MLXArray.zeros([128, 64], dtype: .bfloat16),
            "layers.0.feed_forward.w2.weight": MLXArray.zeros([64, 128], dtype: .bfloat16),
            "layers.0.feed_forward.w3.weight": MLXArray.zeros([128, 64], dtype: .bfloat16),
            "layers.0.ffn_norm2.weight": MLXArray.zeros([64], dtype: .bfloat16),
            "final_layer.adaln_modulation.weight": MLXArray.zeros([64, 32], dtype: .bfloat16),
            "final_layer.linear.weight": MLXArray.zeros([16, 64], dtype: .bfloat16),
            "rotary_emb.inv_freq": MLXArray.zeros([8], dtype: .float32),
        ]
    }

    private static func viduTopologyTensors() -> [String: MLXArray] {
        [
            "patch_embed.0.weight": MLXArray.zeros([128, 48], dtype: .bfloat16),
            "a_embed.0.weight": MLXArray.zeros([128, 64], dtype: .bfloat16),
            "c_embed.y_proj.weight": MLXArray.zeros([128, 64], dtype: .bfloat16),
            "timestep_embed.linear1.weight": MLXArray.zeros([128, 32], dtype: .bfloat16),
            "vidu_blocks.0.a_adamod.modulate_proj.weight": MLXArray.zeros([768, 128], dtype: .bfloat16),
            "vidu_blocks.0.c_adamod.modulate_proj.weight": MLXArray.zeros([768, 128], dtype: .bfloat16),
            "vidu_blocks.0.self_attention.a_qkv.weight": MLXArray.zeros([384, 128], dtype: .bfloat16),
            "vidu_blocks.0.self_attention.a_proj.weight": MLXArray.zeros([128, 128], dtype: .bfloat16),
            "vidu_blocks.0.self_attention.c_qkv.weight": MLXArray.zeros([384, 128], dtype: .bfloat16),
            "vidu_blocks.0.self_attention.c_proj.weight": MLXArray.zeros([128, 128], dtype: .bfloat16),
            "vidu_blocks.0.a_mlp.linear_fc1.weight": MLXArray.zeros([256, 128], dtype: .bfloat16),
            "vidu_blocks.0.a_mlp.linear_fc2.weight": MLXArray.zeros([128, 256], dtype: .bfloat16),
            "final_layer.linear.weight": MLXArray.zeros([192, 128], dtype: .bfloat16),
        ]
    }
}

@Suite("VideoDiTCheckpointCompat MACaQ manifest remapping and filtering for LTX-2.5 (#1254)", .serialized)
struct VideoDiTMACaQCompatTests {
    private static func writeFixture(in root: URL) throws -> Data {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let specJSON: [String: Any] = [
            "bits": 4, "group_size": 64, "hadamard_block": 64,
            "has_bias": true, "mode": "affine", "scale_dtype": "bfloat16",
        ]
        let configJSON: [String: Any] = [
            "model_type": "ltx_2_5_av", "video_dit": true, "hidden_size": 64,
            "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 128,
            "video_channels": 8, "audio_channels": 64, "vocab_size": 64,
            "macaq_quantization": [
                "version": 1,
                "alpha": 0.5,
                "modules": [
                    "audio_proj_in": specJSON,
                    "prompt_adaln.linear": specJSON,
                    "proj_in": specJSON,
                    "transformer_blocks.0.attn1.to_q": specJSON,
                    "transformer_blocks.0.attn1.to_out.0": specJSON,
                    "transformer_blocks.0.ff.net.0.proj": specJSON,
                ],
            ],
        ]
        let cfgData = try JSONSerialization.data(withJSONObject: configJSON, options: [.sortedKeys])
        try cfgData.write(to: root.appending(component: "config.json"))
        let (outW, outS, outB) = MLX.quantized(
            MLXRandom.normal([64, 64], dtype: .bfloat16, key: MLXRandom.key(12545)),
            groupSize: 64, bits: 4, mode: .affine)
        let (audW, audS, audB) = MLX.quantized(
            MLXRandom.normal([64, 64], dtype: .bfloat16, key: MLXRandom.key(12546)),
            groupSize: 64, bits: 4, mode: .affine)
        let tensors: [String: MLXArray] = [
            "transformer_blocks.0.attn1.to_out.0.weight": outW,
            "transformer_blocks.0.attn1.to_out.0.scales": outS,
            "transformer_blocks.0.attn1.to_out.0.biases": try #require(outB),
            "transformer_blocks.0.attn1.to_out.0.pre_scale": MLXArray.ones([64], dtype: .bfloat16),
            "transformer_blocks.0.attn1.to_out.0.bias": MLXArray.zeros([64], dtype: .bfloat16),
            "transformer_blocks.0.ff.net.0.proj.weight": MLXArray.zeros([4096, 512], dtype: .uint32),
            "transformer_blocks.0.ff.net.0.proj.scales": MLXArray.ones([4096, 64], dtype: .bfloat16),
            "transformer_blocks.0.ff.net.0.proj.biases": MLXArray.zeros([4096, 64], dtype: .bfloat16),
            "transformer_blocks.0.ff.net.0.proj.pre_scale": MLXArray.ones([4096], dtype: .bfloat16),
            "audio_proj_in.weight": audW,
            "audio_proj_in.scales": audS,
            "audio_proj_in.biases": try #require(audB),
            "audio_proj_in.pre_scale": MLXArray.ones([64], dtype: .bfloat16),
            "audio_proj_in.bias": MLXArray.zeros([64], dtype: .bfloat16),
        ]
        try MLX.save(arrays: tensors, metadata: ["format": "mlx"], url: root.appending(component: "model.safetensors"))
        return cfgData
    }

    @Test("VideoDiTCheckpointCompat filters extra keys like audio_proj_in and mismatched shapes when loading CausalVideoDiTModule")
    func macaqManifestRemapAndFilterForCausalVideoDiT() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "ltx25-macaq-causal-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try Self.writeFixture(in: root)
        #expect(LTX25CheckpointSanitizer.mapCausalModulePath("proj_in") == "patch_in")

        let (_, ditCfg) = try VideoDiTConfig.load(from: root, identifier: "goodmai/LTX-2.5-PV-MACaQ-4bit-Affine-MLX")
        let causal = CausalVideoDiTModule(config: ditCfg)
        try VideoDiTCheckpointCompat.loadWeightsIfPresent(in: root, into: causal)
        let named = Dictionary(causal.namedModules(), uniquingKeysWith: { first, _ in first })
        #expect(named["blocks.0.out_proj"] is MACaQQuantizedLinear)
        #expect(named["blocks.0.mlp_in"] is Linear && !(named["blocks.0.mlp_in"] is any Quantized))
        #expect(named["patch_in"] is Linear && !(named["patch_in"] is any Quantized))

        let noise = MLXRandom.normal([1, 4, ditCfg.latentChannels], dtype: .float32, key: MLXRandom.key(12547))
        let cond = MLXRandom.normal([1, ditCfg.hiddenSize], dtype: .float32, key: MLXRandom.key(12548))
        let pred = causal.predictVelocity(causal.modulatedInput(noise, timestep: 0.5, pooledCond: cond), pooledCond: cond, staWindow: nil)
        eval(pred.velocity, pred.audio)
        #expect(pred.velocity.asArray(Float.self).allSatisfy { $0.isFinite })
    }

    @Test("VideoDiTCheckpointCompat remaps audio_proj_in and skips extra manifest keys when loading LTX25AVDiTModel")
    func macaqManifestRemapAndFilterForAVDiT() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "ltx25-macaq-avdit-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let cfgData = try Self.writeFixture(in: root)
        #expect(LTX25CheckpointSanitizer.mapAVDiTModulePath("audio_proj_in") == "audio_in")

        let avModel = try LTX25AVDiTModel(configurationData: cfgData)
        try VideoDiTCheckpointCompat.loadWeightsIfPresent(in: root, into: avModel)
        let named = Dictionary(avModel.namedModules(), uniquingKeysWith: { first, _ in first })
        #expect(named["blocks.0.out_proj"] is MACaQQuantizedLinear)
        #expect(named["audio_in"] is MACaQQuantizedLinear)

        let vLat = MLXRandom.normal([1, 4, 8], dtype: .float32, key: MLXRandom.key(12549))
        let aLat = MLXRandom.normal([1, 2, 64], dtype: .float32, key: MLXRandom.key(12550))
        let txt = MLXRandom.normal([1, 3, 64], dtype: .float32, key: MLXRandom.key(12551))
        let out = avModel.predictAudioVideoVelocity(videoLatents: vLat, audioLatents: aLat, textTokens: txt, timestep: 0.5)
        eval(out.videoVelocity, out.audioVelocity)
        #expect(out.videoVelocity.asArray(Float.self).allSatisfy { $0.isFinite })
    }

    @Test("LTX25RealTransformer loads strictly from diffusers layout and matches forward velocity")
    func ltx25RealTransformerStrictLoad() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "ltx25-real-tf-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        let tfCfg = LTX25RealConfig.tiny()
        let tfJSON: [String: Any] = [
            "_class_name": "LTX2VideoTransformer3DModel",
            "model_type": "ltx_2_5_av",
            "num_layers": tfCfg.numLayers,
            "num_attention_heads": tfCfg.numAttentionHeads,
            "attention_head_dim": tfCfg.attentionHeadDim,
            "in_channels": tfCfg.inChannels,
            "out_channels": tfCfg.outChannels,
            "cross_attention_dim": tfCfg.crossAttentionDim,
            "ff_bias": tfCfg.ffBias,
            "audio_num_attention_heads": tfCfg.audioNumAttentionHeads,
            "audio_attention_head_dim": tfCfg.audioAttentionHeadDim,
            "audio_in_channels": tfCfg.audioInChannels,
            "audio_out_channels": tfCfg.audioOutChannels,
            "audio_cross_attention_dim": tfCfg.audioCrossAttentionDim,
            "audio_ff_bias": tfCfg.audioFFBias,
            "cross_attn_mod": true,
            "gated_attn": true,
            "audio_gated_attn": true,
        ]
        try JSONSerialization.data(withJSONObject: tfJSON, options: [.sortedKeys])
            .write(to: root.appending(component: "config.json"))
        let refTF = withRandomState(MLXRandom.RandomState(seed: 12552)) { LTX25RealTransformer(tfCfg) }
        eval(refTF)
        try MLX.save(
            arrays: Dictionary(uniqueKeysWithValues: refTF.parameters().flattened()),
            metadata: ["format": "mlx"],
            url: root.appending(component: "model-00001-of-00001.safetensors")
        )
        #expect(LTX25RealLoader.isRealLTX25Directory(root))
        let loadedTF = try LTX25RealLoader.loadTransformer(in: root)
        let vLat = MLXRandom.normal([1, 4, tfCfg.inChannels], dtype: .float32, key: MLXRandom.key(12553))
        let aLat = MLXRandom.normal([1, 2, tfCfg.audioInChannels], dtype: .float32, key: MLXRandom.key(12554))
        let vCtx = MLXRandom.normal([1, 3, tfCfg.crossAttentionDim], dtype: .float32, key: MLXRandom.key(12555))
        let aCtx = MLXRandom.normal([1, 3, tfCfg.audioCrossAttentionDim], dtype: .float32, key: MLXRandom.key(12556))
        let refVel = refTF.predictVelocity(videoLatents: vLat, audioLatents: aLat, videoContext: vCtx, audioContext: aCtx, timestep: 0.5, grid: (1, 2, 2))
        let loadVel = loadedTF.predictVelocity(videoLatents: vLat, audioLatents: aLat, videoContext: vCtx, audioContext: aCtx, timestep: 0.5, grid: (1, 2, 2))
        let velDiff = Float(max(abs(refVel.video.asType(.float32) - loadVel.video.asType(.float32))).item(Float.self))
        #expect(velDiff < 1e-4)
    }

    @Test("LTX25RealVideoVAEDecoder transposes PyTorch 5D conv weights strictly and unpatchifies RGB frames")
    func ltx25RealVideoVAEStrictLoad() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "ltx25-real-vae-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root.appending(component: "vae"), withIntermediateDirectories: true)

        let vaeCfg = LTX25RealVideoVAEConfig.tiny()
        let vaeJSON: [String: Any] = [
            "_class_name": "AutoencoderKLLTX2Video",
            "latent_channels": vaeCfg.latentChannels,
            "out_channels": vaeCfg.outChannels,
            "patch_size": vaeCfg.patchSize,
            "decoder_block_out_channels": vaeCfg.decoderBlockOutChannels,
            "decoder_layers_per_block": vaeCfg.decoderLayersPerBlock,
            "upsample_type": vaeCfg.upsampleTypes,
            "resnet_norm_eps": 1e-6,
        ]
        try JSONSerialization.data(withJSONObject: vaeJSON, options: [.sortedKeys])
            .write(to: root.appending(path: "vae/config.json"))
        let refVAE = withRandomState(MLXRandom.RandomState(seed: 12557)) { LTX25RealVideoVAEDecoder(vaeCfg) }
        eval(refVAE)
        var ptVAETensors: [String: MLXArray] = [:]
        for (k, v) in refVAE.parameters().flattened() {
            ptVAETensors[k] = v.ndim == 5 ? v.transposed(0, 4, 1, 2, 3) : v
        }
        try MLX.save(
            arrays: ptVAETensors,
            metadata: ["format": "pt"],
            url: root.appending(path: "vae/diffusion_pytorch_model.safetensors")
        )
        let loadedVAE = try #require(try LTX25RealVideoVAEDecoder.loadIfPresent(in: root))
        let z = MLXRandom.normal([1, 1, 2, 2, vaeCfg.latentChannels], dtype: .float32, key: MLXRandom.key(12558))
        let refRGB = refVAE.decodeLatents(z)
        let loadRGB = loadedVAE.decodeLatents(z)
        eval(refRGB, loadRGB)
        #expect(loadRGB.shape == [1, 1, 32, 32, 3])
        let rgbDiff = Float(max(abs(refRGB - loadRGB)).item(Float.self))
        #expect(rgbDiff < 1e-4)
    }
}

extension VideoDiTMACaQCompatTests {
    @Test("PhasedVideoRunnerActor routes real LTX-2.5 directories through phased DiT and 3D VAE muxing")
    func ltx25RealPhasedRunnerEndToEnd() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "ltx25-real-phased-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root.appending(component: "vae"), withIntermediateDirectories: true)

        let tfCfg = LTX25RealConfig.tiny()
        let tfJSON: [String: Any] = [
            "_class_name": "LTX2VideoTransformer3DModel",
            "num_layers": tfCfg.numLayers, "num_attention_heads": tfCfg.numAttentionHeads,
            "attention_head_dim": tfCfg.attentionHeadDim, "in_channels": tfCfg.inChannels,
            "out_channels": tfCfg.outChannels, "cross_attention_dim": tfCfg.crossAttentionDim,
            "ff_bias": tfCfg.ffBias, "audio_num_attention_heads": tfCfg.audioNumAttentionHeads,
            "audio_attention_head_dim": tfCfg.audioAttentionHeadDim, "audio_in_channels": tfCfg.audioInChannels,
            "audio_out_channels": tfCfg.audioOutChannels, "audio_cross_attention_dim": tfCfg.audioCrossAttentionDim,
            "audio_ff_bias": tfCfg.audioFFBias, "cross_attn_mod": true, "gated_attn": true, "audio_gated_attn": true,
        ]
        try JSONSerialization.data(withJSONObject: tfJSON).write(to: root.appending(component: "config.json"))
        let refTF = withRandomState(MLXRandom.RandomState(seed: 12560)) { LTX25RealTransformer(tfCfg) }
        eval(refTF)
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: refTF.parameters().flattened()), url: root.appending(component: "model.safetensors"))

        let vaeCfg = LTX25RealVideoVAEConfig.tiny()
        let vaeJSON: [String: Any] = [
            "_class_name": "AutoencoderKLLTX2Video",
            "latent_channels": vaeCfg.latentChannels, "out_channels": vaeCfg.outChannels,
            "patch_size": vaeCfg.patchSize, "decoder_block_out_channels": vaeCfg.decoderBlockOutChannels,
            "decoder_layers_per_block": vaeCfg.decoderLayersPerBlock, "upsample_type": vaeCfg.upsampleTypes,
        ]
        try JSONSerialization.data(withJSONObject: vaeJSON).write(to: root.appending(path: "vae/config.json"))
        let refVAE = withRandomState(MLXRandom.RandomState(seed: 12561)) { LTX25RealVideoVAEDecoder(vaeCfg) }
        eval(refVAE)
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: refVAE.parameters().flattened()), url: root.appending(path: "vae/diffusion_pytorch_model.safetensors"))

        let runner = try PhasedVideoRunnerActor(identifier: "Lightricks/LTX-2.5", options: .init(directory: root))
        let req = try VideoGenerationRequest(
            model: "Lightricks/LTX-2.5",
            prompt: "tiny real ltx25 test",
            dimensions: VideoDimensions(width: 64, height: 64),
            temporal: VideoTemporalSpec(frames: 1, fps: 24, steps: 1),
            containerFormat: .mp4,
            config: VideoGenerationConfig(guidanceScale: 1.0, seed: 42, codec: .h264, includeAudio: false)
        )
        var finished: VideoGenerationResult?
        for try await event in try await runner.generate(req) {
            if case .completed(let res) = event { finished = res }
        }
        let result = try #require(finished)
        #expect(!result.videoData.isEmpty && result.frames == 1)
        let events = await runner.recordedPhaseEvents
        #expect(events.contains(.unloaded(.denoising)) && events.contains(.unloaded(.vaeAndAudioMuxing)))
    }
}
