import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum SAM3TestSupport {
    static func makeTempDirectory(prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func referenceLayerNorm(_ x: MLXArray, weight: MLXArray, bias: MLXArray, eps: Float = 1e-6) -> MLXArray {
        let f32 = x.asType(.float32)
        let m = mean(f32, axis: -1, keepDims: true)
        let diff = f32 - m
        let v = mean(diff * diff, axis: -1, keepDims: true)
        let norm = diff * rsqrt(v + eps)
        return (norm * weight.asType(.float32) + bias.asType(.float32)).asType(x.dtype)
    }

    static func reference2DRoPE(_ tensor: MLXArray, height: Int, width: Int, theta: Float) -> MLXArray {
        let headDim = tensor.dim(-1)
        let spatialDim = max(2, headDim / 2)
        let pairs = max(1, spatialDim / 2)
        let exps = (MLXArray(0 ..< pairs).asType(.float32) * 2.0) / Float(spatialDim)
        let invFreq = 1.0 / pow(MLXArray(theta), exps)
        let ch = broadcast(MLXArray(0 ..< height).asType(.float32)[0..., .newAxis], to: [height, width]).reshaped(height * width)
        let cw = broadcast(MLXArray(0 ..< width).asType(.float32)[.newAxis, 0...], to: [height, width]).reshaped(height * width)
        let comb = concatenated([ch[0..., .newAxis] * invFreq[.newAxis, 0...], cw[0..., .newAxis] * invFreq[.newAxis, 0...]], axis: -1)
        let dbl = concatenated([comb, comb], axis: -1)
        let cosV = MLX.cos(dbl).asType(tensor.dtype)[.newAxis, .newAxis, 0..., 0...]
        let sinV = MLX.sin(dbl).asType(tensor.dtype)[.newAxis, .newAxis, 0..., 0...]
        let half = headDim / 2
        let rot = concatenated([-tensor[.ellipsis, half...], tensor[.ellipsis, ..<half]], axis: -1)
        return tensor * cosV + rot * sinV
    }

    static func referenceGlobalViTLayer(_ layer: SAM3ViTLayer, x: MLXArray) -> MLXArray {
        let h1 = referenceLayerNorm(x, weight: layer.layerNorm1.weight!, bias: layer.layerNorm1.bias!)
        let (b, h, w, _) = (h1.dim(0), h1.dim(1), h1.dim(2), h1.dim(3))
        let nHeads = layer.attention.numHeads
        let headDim = layer.attention.headDim
        let q = reference2DRoPE(layer.attention.qProj(h1).reshaped(b, h * w, nHeads, headDim).transposed(0, 2, 1, 3), height: h, width: w, theta: layer.rope.ropeTheta)
        let k = reference2DRoPE(layer.attention.kProj(h1).reshaped(b, h * w, nHeads, headDim).transposed(0, 2, 1, 3), height: h, width: w, theta: layer.rope.ropeTheta)
        let v = layer.attention.vProj(h1).reshaped(b, h * w, nHeads, headDim).transposed(0, 2, 1, 3)
        let scores = matmul(q, k.transposed(0, 1, 3, 2)) * (1.0 / Float(headDim).squareRoot())
        let probs = softmax(scores.asType(.float32), axis: -1).asType(v.dtype)
        let attnOut = layer.attention.oProj(matmul(probs, v).transposed(0, 2, 1, 3).reshaped(b, h, w, nHeads * headDim))
        let mid = x + attnOut
        let h2 = referenceLayerNorm(mid, weight: layer.layerNorm2.weight!, bias: layer.layerNorm2.bias!)
        return mid + layer.mlp.fc2(gelu(layer.mlp.fc1(h2)))
    }
    static func reverseMapSAM3Key(_ key: String) -> String {
        if key.hasPrefix("vision_encoder.") {
            return "detector_model." + key
        }
        if key.hasPrefix("tracker_neck.") {
            return key
        }
        if key.hasPrefix("mask_decoder.transformer.") {
            var s = key + "."
            s = s.replacingOccurrences(of: ".out_proj.", with: ".o_proj.")
            return "tracker_model." + String(s.dropLast())
        }
        return "tracker_model." + key
    }

    static func sam3MACaQTinyConfigJSON() -> String {
        """
        {
          "model_type": "sam3_video",
          "detector_config": {
            "vision_config": {
              "fpn_hidden_size": 64,
              "scale_factors": [2.0, 1.0, 0.5],
              "backbone_config": {
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "image_size": 16,
                "patch_size": 4,
                "window_size": 2,
                "global_attn_indexes": [1],
                "pretrain_image_size": 16
              }
            }
          },
          "tracker_config": {
            "num_maskmem": 2,
            "memory_attention_hidden_size": 64,
            "memory_attention_num_layers": 1,
            "memory_attention_num_attention_heads": 2,
            "memory_attention_downsample_rate": 1,
            "memory_attention_feed_forward_hidden_size": 128,
            "memory_encoder_hidden_size": 64,
            "memory_encoder_output_channels": 64,
            "mask_downsampler_embed_dim": 64,
            "mask_downsampler_total_stride": 4,
            "memory_fuser_num_layers": 1,
            "memory_fuser_embed_dim": 64,
            "memory_fuser_intermediate_dim": 128,
            "memory_fuser_kernel_size": 3,
            "memory_fuser_padding": 1,
            "prompt_encoder_config": {
              "hidden_size": 64,
              "image_size": 16,
              "patch_size": 4,
              "mask_input_channels": 8
            },
            "mask_decoder_config": {
              "hidden_size": 64,
              "mlp_dim": 128,
              "num_hidden_layers": 1,
              "num_attention_heads": 4,
              "attention_downsample_rate": 1,
              "iou_head_hidden_dim": 64
            }
          }
        }
        """
    }

    static func writeSAM3MACaQFixture(
        in dir: URL,
        spec: MACaQLayerSpec,
        modeledPaths: [String]
    ) throws -> SAM3VideoModel {
        let cfgJSON = sam3MACaQTinyConfigJSON()
        let ref = try SAM3VideoModel(configurationData: Data(cfgJSON.utf8))
        try MACaQNativeLoader.install(Dictionary(uniqueKeysWithValues: modeledPaths.map { ($0, spec) }), in: ref)
        var rawModules: [String: MACaQLayerSpec] = [
            "detector_model.detr_decoder.box_head.layer1": spec,
            "detector_model.mask_decoder.prompt_cross_attn.q_proj": spec,
        ]
        for path in modeledPaths {
            rawModules[reverseMapSAM3Key(path)] = spec
        }
        let manifest = MACaQNativeLoader.Manifest(alpha: 0.75, modules: rawModules)
        var rootObj = try #require(try JSONSerialization.jsonObject(with: Data(cfgJSON.utf8)) as? [String: Any])
        rootObj[MACaQNativeLoader.configKey] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(manifest))
        try JSONSerialization.data(withJSONObject: rootObj, options: [.sortedKeys])
            .write(to: dir.appending(component: "config.json"))

        var rawArrays: [String: MLXArray] = [
            "detector_model.detr_decoder.box_head.layer1.weight": MLXArray.zeros([64, 8], dtype: .uint32),
            "detector_model.detr_decoder.box_head.layer1.scales": MLXArray.ones([64, 1], dtype: .bfloat16),
        ]
        for (k, v) in ref.parameters().flattened() {
            let val = k.hasSuffix(".scales") ? MLXArray.ones(v.shape, dtype: v.dtype) * Float(0.25) : v
            if k.hasSuffix(".scales") {
                ref.update(parameters: ModuleParameters.unflattened([(k, val)]))
            }
            rawArrays[reverseMapSAM3Key(k)] = val
        }
        eval(ref)
        try save(arrays: rawArrays, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        return ref
    }
}

@Suite("SAM3 Video model (facebook/sam3) config, sanitizer, parity, introspector, and converter (#1260)", .serialized)
struct SAM3VideoModelTests {
    @Test("SAM3Configuration decodes sam3_video and flat sam3 configs, pair image_size, and rejects invalid dimensions")
    func configurationDecodingAndValidation() throws {
        let videoJSON = """
        {
          "model_type": "sam3_video",
          "low_res_mask_size": 288,
          "hotstart_delay": 15,
          "hotstart_unmatch_thresh": 8,
          "hotstart_dup_thresh": 8,
          "detector_config": {
            "vision_config": {
              "fpn_hidden_size": 256,
              "backbone_config": {
                "hidden_size": 1024,
                "intermediate_size": 4736,
                "num_hidden_layers": 32,
                "num_attention_heads": 16,
                "image_size": [1008, 1008],
                "patch_size": [14, 14],
                "window_size": 24,
                "global_attn_indexes": [7, 15, 23, 31]
              }
            }
          },
          "tracker_config": {
            "num_maskmem": 7,
            "memory_attention_hidden_size": 256,
            "memory_attention_num_layers": 4,
            "memory_attention_num_attention_heads": 1,
            "memory_encoder_output_channels": 64
          }
        }
        """
        let videoCfg = try JSONDecoder.json5().decode(SAM3Configuration.self, from: Data(videoJSON.utf8)).validated()
        #expect(videoCfg.modelType == "sam3_video")
        #expect(videoCfg.visionConfig.backboneConfig.imageSize == 1008)
        #expect(videoCfg.visionConfig.backboneConfig.patchSize == 14)
        #expect(videoCfg.trackerConfig.numMaskmem == 7)

        let imageJSON = #"{"model_type":"sam3","vision_config":{"fpn_hidden_size":64,"backbone_config":{"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"image_size":32,"patch_size":8,"window_size":2}}}"#
        let imageCfg = try JSONDecoder.json5().decode(SAM3Configuration.self, from: Data(imageJSON.utf8)).validated()
        #expect(imageCfg.modelType == "sam3")
        #expect(imageCfg.visionConfig.fpnHiddenSize == 64)

        let badHotstart = videoJSON.replacingOccurrences(of: #""hotstart_dup_thresh": 8"#, with: #""hotstart_dup_thresh": 20"#)
        #expect(throws: BasaltError.self) {
            _ = try JSONDecoder.json5().decode(SAM3Configuration.self, from: Data(badHotstart.utf8)).validated()
        }
        let badPatch = imageJSON.replacingOccurrences(of: #""patch_size":8"#, with: #""patch_size":10"#)
        #expect(throws: BasaltError.self) {
            _ = try JSONDecoder.json5().decode(SAM3Configuration.self, from: Data(badPatch.utf8)).validated()
        }
    }

    @Test("SAM3Checkpoint sanitizes detector/tracker prefixes, transposes PyTorch NCHW Conv2d and ConvTranspose2d, and skips inv_freq")
    func checkpointSanitization() throws {
        let model = try #require(try TinyModel.make(.sam3Video) as? SAM3VideoModel)
        let rawWeights: [String: MLXArray] = [
            "detector_model.vision_encoder.backbone.embeddings.patch_embeddings.projection.weight": MLXArray.zeros([32, 3, 4, 4], dtype: .float32),
            "detector_model.vision_encoder.neck.fpn_layers.0.scale_layers.0.weight": MLXArray.zeros([32, 16, 2, 2], dtype: .float32),
            "tracker_model.mask_decoder.upscale_conv1.weight": MLXArray.zeros([32, 8, 2, 2], dtype: .float32),
            "tracker_model.memory_encoder.feature_projection.weight": MLXArray.zeros([32, 32, 1, 1], dtype: .float32),
            "detector_model.vision_encoder.backbone.layers.0.rotary_emb.inv_freq": MLXArray.zeros([8], dtype: .float32),
            "tracker_model.no_memory_embedding": MLXArray.ones([1, 1, 32], dtype: .float32),
        ]
        let sanitized = model.sanitize(weights: rawWeights)
        #expect(sanitized["vision_encoder.backbone.embeddings.patch_embeddings.projection.weight"]?.shape == [32, 4, 4, 3])
        #expect(sanitized["vision_encoder.neck.fpn_layers.0.scale_layers.0.weight"]?.shape == [16, 2, 2, 32])
        #expect(sanitized["mask_decoder.upscale_conv1.weight"]?.shape == [8, 2, 2, 32])
        #expect(sanitized["memory_encoder.feature_projection.weight"]?.shape == [32, 1, 1, 32])
        #expect(sanitized["no_memory_embedding"]?.shape == [1, 1, 32])
        #expect(!sanitized.keys.contains { $0.contains("inv_freq") })

        let mlxPreserved = model.sanitize(weights: [
            "vision_encoder.backbone.embeddings.patch_embeddings.projection.weight": MLXArray.zeros([32, 4, 4, 3], dtype: .float32),
            "mask_decoder.upscale_conv1.weight": MLXArray.zeros([8, 2, 2, 32], dtype: .float32),
        ], metadata: ["format": "mlx"])
        #expect(mlxPreserved["vision_encoder.backbone.embeddings.patch_embeddings.projection.weight"]?.shape == [32, 4, 4, 3])
        #expect(mlxPreserved["mask_decoder.upscale_conv1.weight"]?.shape == [8, 2, 2, 32])
    }

    @Test("#228 TinyModel.make(.sam3Video) matches reference math, deterministic seed, and multi-frame memory propagation")
    func tinyModelParityAndVideoSegmentation() throws {
        let model = try #require(try TinyModel.make(.sam3Video) as? SAM3VideoModel)
        let modelCopy = try #require(try TinyModel.make(.sam3Video) as? SAM3VideoModel)
        let keys = MLXRandom.split(key: MLXRandom.key(12601), into: 4)
        let frame0 = MLXRandom.normal([1, 16, 16, 3], dtype: .float32, key: keys[0])
        let frame1 = MLXRandom.normal([1, 16, 16, 3], dtype: .float32, key: keys[1])
        let patchIn = MLXRandom.normal([1, 4, 4, 32], dtype: .float32, key: keys[2])

        let globalLayer = model.visionEncoder.backbone.layers[1]
        let gotLayer = globalLayer(patchIn)
        let refLayer = SAM3TestSupport.referenceGlobalViTLayer(globalLayer, x: patchIn)
        eval(gotLayer, refLayer)
        let layerDiff = abs(gotLayer - refLayer).max().item(Float.self)
        #expect(layerDiff < 1e-4)

        let points = MLXArray([Float(8), Float(8)], [1, 1, 2])
        let labels = MLXArray([Int32(1)], [1, 1])
        let vidA = model.segmentVideo(frames: [frame0, frame1], pointCoords: points, pointLabels: labels, multimaskOutput: false)
        let vidB = modelCopy.segmentVideo(frames: [frame0, frame1], pointCoords: points, pointLabels: labels, multimaskOutput: false)
        #expect(vidA.count == 2)
        #expect(vidA[0].masks.shape == [1, 1, 16, 16])
        #expect(vidA[1].masks.shape == [1, 1, 16, 16])
        #expect(vidA[0].iouScores.shape == [1, 1])
        #expect(vidA[0].objectScores.shape == [1, 1])
        eval(vidA[0].masks, vidB[0].masks, vidA[1].masks, vidB[1].masks)
        let detDiff = abs(vidA[1].masks - vidB[1].masks).max().item(Float.self)
        #expect(detDiff < 1e-6)

        let uncondFrame1 = model.segmentVideo(frames: [frame1], pointCoords: nil, pointLabels: nil, multimaskOutput: false)[0]
        eval(uncondFrame1.masks)
        let memDelta = abs(vidA[1].masks - uncondFrame1.masks).max().item(Float.self)
        #expect(memDelta > 1e-6)
    }

    @Test("ArchitectureIntrospector, ModelCapabilities, and UniversalSourceReader handle sam3_video cleanly")
    func introspectorCapabilitiesAndUniversalReader() async throws {
        await MLXInferenceEngine.registerAliases()
        #expect(await LLMTypeRegistry.shared.contains("sam3_video"))
        #expect(await VLMTypeRegistry.shared.contains("sam3"))
        #expect(ModelCapabilities.of(modelType: "sam3_video")?.verified == [])
        #expect(ModelCapabilities.of(modelType: "sam3")?.verified == [])
        #expect(HFReadinessClassifier.knownGoTypes.contains("sam3_video"))
        #expect(throws: BasaltError.self) {
            try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: "sam3_video", path: "sam3")
        }

        let dir = try SAM3TestSupport.makeTempDirectory(prefix: "sam3-uconv")
        let outDir = try SAM3TestSupport.makeTempDirectory(prefix: "sam3-uconv-out")
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: outDir)
        }
        let model = try #require(try TinyModel.make(.sam3Video) as? SAM3VideoModel)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        try Data(TinyModel.Family.sam3Video.config.utf8).write(to: dir.appending(component: "config.json"))

        let topology = try TensorTopologyScanner().scan(directory: dir)
        let spec = try ArchitectureIntrospector().validateFailClosed(topology)
        #expect(spec.unmappedTensors.isEmpty)
        #expect(spec.outcome.confidence == 1.0)
        #expect(spec.outcome.resolvedExecutionPath == .composedNative)
        #expect(spec.multimodalTowers.contains { $0.modality == .vision })

        let detected = try UniversalSourceReader.detect(at: dir)
        #expect(detected.format == "dense:f32")
        let summary = try await UniversalSourceReader.exportCanonicalDense(from: dir, to: outDir, dtype: .bfloat16)
        #expect(summary.outputTensors == flat.count)
        #expect(FileManager.default.fileExists(atPath: outDir.appending(component: "config.json").path))
        #expect(try UniversalSourceReader.detect(at: outDir).format == "dense:bf16")
    }

    @Test("SAM3Loader maps and filters HF MACaQ 4-bit manifest keys and runs quantized forward pass (#1260, #1255)")
    func macaqManifestKeyMappingAndContainerLoad() async throws {
        let dir = try SAM3TestSupport.makeTempDirectory(prefix: "sam3-macaq")
        defer { try? FileManager.default.removeItem(at: dir) }

        let spec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
        let modeledPaths = [
            "vision_encoder.backbone.layers.0.attention.q_proj",
            "vision_encoder.backbone.layers.0.mlp.fc1",
            "memory_attention.layers.0.linear1",
            "memory_encoder.memory_fuser.layers.0.pointwise_conv1",
            "mask_decoder.transformer.layers.0.self_attn.out_proj",
        ]
        let ref = try SAM3TestSupport.writeSAM3MACaQFixture(in: dir, spec: spec, modeledPaths: modeledPaths)

        #expect(SAM3Checkpoint.mapKey("detector_model.vision_encoder.backbone.layers.0.attention.q_proj") == "vision_encoder.backbone.layers.0.attention.q_proj")
        #expect(SAM3Checkpoint.mapKey("tracker_model.mask_decoder.transformer.layers.0.self_attn.o_proj") == "mask_decoder.transformer.layers.0.self_attn.out_proj")

        let container = try #require(try await SAM3Loader.loadContainer(from: dir))
        let loadedFlat = await container.perform { context -> [Float] in
            let frames = MLXRandom.normal([1, 16, 16, 3], dtype: .float32, key: MLXRandom.key(12605))
            let loadedModel = context.model as! SAM3VideoModel
            let named = Dictionary(loadedModel.namedModules(), uniquingKeysWith: { first, _ in first })
            for path in modeledPaths {
                #expect(named[path] is MACaQQuantizedLinear)
            }
            let out = loadedModel(frames, cache: nil)
            eval(out)
            return out.asArray(Float.self)
        }
        let frames = MLXRandom.normal([1, 16, 16, 3], dtype: .float32, key: MLXRandom.key(12605))
        let refOut = ref(frames, cache: nil)
        eval(refOut)
        let refFlat = refOut.asArray(Float.self)
        #expect(loadedFlat.count == refFlat.count)
        #expect(loadedFlat.allSatisfy { !$0.isNaN && !$0.isInfinite })
        let maxDiff = zip(loadedFlat, refFlat).map { Swift.abs($0 - $1) }.max() ?? 0
        #expect(maxDiff < 1e-5)
    }
}

@Suite("SAM3Checkpoint MLX-metadata PyTorch OIHW Conv2d and ConvTransposed2d transposition (#1260)", .serialized)
struct SAM3MLXConvTranspositionTests {
    @Test("SAM3Checkpoint transposes PyTorch OIHW Conv2d and IOHW ConvTransposed2d weights even when metadata format is mlx and runs forward pass")
    func mlxFormatTransposesPyTorchConvsAndRunsForward() throws {
        let model = try #require(try TinyModel.make(.sam3Video) as? SAM3VideoModel)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())

        var mixedOIHW: [String: MLXArray] = [:]
        for (key, value) in flat {
            if value.ndim == 4, key.hasSuffix(".weight") {
                if key.hasSuffix("upscale_conv1.weight")
                    || key.hasSuffix("upscale_conv2.weight")
                    || key.hasSuffix("scale_layers.0.weight")
                    || key.hasSuffix("scale_layers.2.weight") {
                    mixedOIHW[key] = value.transposed(3, 0, 1, 2)
                } else {
                    mixedOIHW[key] = value.transposed(0, 3, 1, 2)
                }
            } else {
                mixedOIHW[key] = value
            }
        }

        let sanitized = model.sanitize(weights: mixedOIHW, metadata: ["format": "mlx"])
        for (key, expected) in flat where expected.ndim == 4 && key.hasSuffix(".weight") {
            let actual = try #require(sanitized[key], "missing \(key)")
            #expect(actual.shape == expected.shape, "shape mismatch for \(key)")
        }

        let target = try #require(try TinyModel.make(.sam3Video) as? SAM3VideoModel)
        target.update(parameters: ModuleParameters.unflattened(sanitized))
        let frames = MLXRandom.normal([1, 16, 16, 3], dtype: .float32, key: MLXRandom.key(12609))
        let out = target(frames, cache: nil)
        let refOut = model(frames, cache: nil)
        eval(out, refOut)
        #expect(out.shape == refOut.shape)
        #expect(abs(out - refOut).max().item(Float.self) < 1e-5)

        let preserved = model.sanitize(weights: flat, metadata: ["format": "mlx"])
        for (key, expected) in flat where expected.ndim == 4 && key.hasSuffix(".weight") {
            #expect(preserved[key]?.shape == expected.shape, "already-OHWI altered for \(key)")
        }
    }

    @Test("SAM3Checkpoint fallback shape disambiguation handles both PyTorch OIHW and MLX OHWI when metadata format is mlx without expectedShapes")
    func fallbackShapeDisambiguationWithMLXMetadata() throws {
        let model = try #require(try TinyModel.make(.sam3Video) as? SAM3VideoModel)
        let expectedKeys: Set<String> = [
            "vision_encoder.backbone.embeddings.patch_embeddings.projection.weight",
            "mask_decoder.upscale_conv1.weight",
            "vision_encoder.neck.fpn_layers.0.proj2.weight",
            "memory_encoder.feature_projection.weight",
        ]
        let oihwInputs: [String: MLXArray] = [
            "detector_model.vision_encoder.backbone.embeddings.patch_embeddings.projection.weight": MLXArray.zeros([32, 3, 4, 4], dtype: .float32),
            "tracker_model.mask_decoder.upscale_conv1.weight": MLXArray.zeros([32, 8, 2, 2], dtype: .float32),
            "detector_model.vision_encoder.neck.fpn_layers.0.proj2.weight": MLXArray.zeros([32, 32, 3, 3], dtype: .float32),
            "tracker_model.memory_encoder.feature_projection.weight": MLXArray.zeros([32, 32, 1, 1], dtype: .float32),
        ]
        let converted = SAM3Checkpoint.sanitize(oihwInputs, config: model.configuration, metadata: ["format": "mlx"], expectedKeys: expectedKeys)
        #expect(converted["vision_encoder.backbone.embeddings.patch_embeddings.projection.weight"]?.shape == [32, 4, 4, 3])
        #expect(converted["mask_decoder.upscale_conv1.weight"]?.shape == [8, 2, 2, 32])
        #expect(converted["vision_encoder.neck.fpn_layers.0.proj2.weight"]?.shape == [32, 3, 3, 32])
        #expect(converted["memory_encoder.feature_projection.weight"]?.shape == [32, 1, 1, 32])

        let preserved = SAM3Checkpoint.sanitize(converted, config: model.configuration, metadata: ["format": "mlx"], expectedKeys: expectedKeys)
        #expect(preserved["vision_encoder.backbone.embeddings.patch_embeddings.projection.weight"]?.shape == [32, 4, 4, 3])
        #expect(preserved["mask_decoder.upscale_conv1.weight"]?.shape == [8, 2, 2, 32])
        #expect(preserved["vision_encoder.neck.fpn_layers.0.proj2.weight"]?.shape == [32, 3, 3, 32])
        #expect(preserved["memory_encoder.feature_projection.weight"]?.shape == [32, 1, 1, 32])
    }

    @Test("SAM3FeedForward exposes proj_in/layers/proj_out keys and ViT tiles position embeddings periodically")
    func maskDecoderMLPKeysAndPeriodicTiling() throws {
        let model = try #require(try TinyModel.make(.sam3Video) as? SAM3VideoModel)
        let paramKeys = Set(model.parameters().flattened().map(\.0))
        #expect(paramKeys.contains("mask_decoder.iou_prediction_head.proj_in.weight"))
        #expect(paramKeys.contains("mask_decoder.iou_prediction_head.proj_out.weight"))
        #expect(paramKeys.contains("mask_decoder.transformer.layers.0.mlp.proj_in.weight"))
        #expect(paramKeys.contains("mask_decoder.transformer.layers.0.mlp.proj_out.weight"))

        var vitCfg = SAM3ViTConfiguration()
        vitCfg.hiddenSize = 4
        vitCfg.patchSize = 2
        vitCfg.pretrainImageSize = 4
        vitCfg.imageSize = 8
        let emb = SAM3ViTEmbeddings(vitCfg)
        let posVals = MLXArray([Float(1), 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0], [1, 4, 4])
        emb.update(parameters: ModuleParameters.unflattened([
            ("position_embeddings", posVals),
            ("patch_embeddings.projection.weight", MLXArray.zeros([4, 2, 2, 3])),
        ]))
        let out = emb(MLXArray.zeros([1, 8, 8, 3]))
        eval(out)
        #expect(abs(out[0, 0, 0, 0].item(Float.self) - 1.0) < 1e-5)
        #expect(abs(out[0, 0, 1, 0].item(Float.self) - 2.0) < 1e-5)
        #expect(abs(out[0, 0, 2, 0].item(Float.self) - 1.0) < 1e-5)
        #expect(abs(out[0, 2, 0, 0].item(Float.self) - 1.0) < 1e-5)
    }
}
