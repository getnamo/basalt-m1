import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum SAM3DBodyTestSupport {
    static let upstreamYAML = """
    TRAIN:
      USE_FP16: true
      FP16_TYPE: bfloat16

    MODEL:
      IMAGE_SIZE:
        - 512
        - 512
      IMAGE_MEAN:
        - 0.485
        - 0.456
        - 0.406
      IMAGE_STD:
        - 0.229
        - 0.224
        - 0.225

      BACKBONE:
        TYPE: dinov3_vith16plus
        DROP_PATH_RATE: 0.1

      DECODER:
        TYPE: sam
        DIM: 1024
        DEPTH: 6
        HEADS: 8
        MLP_DIM: 1024
        DIM_HEAD: 64
        ENABLE_TWOWAY: false
        REPEAT_PE: true
        CONDITION_TYPE: cliff
        DO_INTERM_PREDS: true
        DO_KEYPOINT_TOKENS: true
        DO_HAND_DETECT_TOKENS: true

      MASK_EMBED_TYPE: v2

      PERSON_HEAD:
        POSE_TYPE: mhr
    """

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
        return ((diff * rsqrt(v + eps)) * weight.asType(.float32) + bias.asType(.float32)).asType(x.dtype)
    }

    static func referenceFFN(_ ffn: SAM3DBodyFFN, x: MLXArray) -> MLXArray {
        var h = x
        for (idx, layer) in ffn.layers.enumerated() {
            h = idx < ffn.layers.count - 1 ? gelu(layer(h)) : layer(h)
        }
        return h
    }

    static func reverseMapSAM3DBodyKey(_ key: String) -> String {
        var mapped = key
        if mapped.hasPrefix("backbone.encoder.") {
            mapped = "backbone." + mapped.dropFirst("backbone.encoder.".count)
        }
        var s = mapped + "."
        s = s.replacingOccurrences(of: "backbone.layer.", with: "backbone.blocks.")
        s = s.replacingOccurrences(of: "backbone.embeddings.patch_embeddings.", with: "backbone.patch_embed.projection.")
        s = s.replacingOccurrences(of: "backbone.embeddings.cls_token.", with: "backbone.cls_token.")
        s = s.replacingOccurrences(of: "backbone.embeddings.register_tokens.", with: "backbone.storage_tokens.")
        s = s.replacingOccurrences(of: ".mlp.gate_proj.", with: ".mlp.w1.")
        s = s.replacingOccurrences(of: ".mlp.up_proj.", with: ".mlp.w2.")
        s = s.replacingOccurrences(of: ".mlp.down_proj.", with: ".mlp.w3.")
        s = s.replacingOccurrences(of: ".layer_scale1.lambda1.", with: ".ls1.gamma.")
        s = s.replacingOccurrences(of: ".layer_scale2.lambda1.", with: ".ls2.gamma.")
        s = s.replacingOccurrences(of: "attn.to_q.", with: "attn.q_proj.")
        s = s.replacingOccurrences(of: "attn.to_k.", with: "attn.k_proj.")
        s = s.replacingOccurrences(of: "attn.to_v.", with: "attn.v_proj.")
        s = s.replacingOccurrences(of: ".ffn.layers.0.", with: ".ffn.layers.0.0.")
        s = s.replacingOccurrences(of: ".proj.layers.0.", with: ".proj.layers.0.0.")
        return String(s.dropLast())
    }

    static func sam3DBodyMACaQTinyConfigJSON() -> String {
        """
        {
          "model_type": "sam3d_body_dinov3",
          "image_size": [32, 32],
          "backbone_config": {
            "type": "dinov3_vith16plus",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "patch_size": 8,
            "num_register_tokens": 2,
            "use_gated_mlp": true,
            "hidden_act": "silu"
          },
          "decoder_config": {
            "dim": 64,
            "depth": 2,
            "heads": 4,
            "mlp_dim": 64,
            "dim_head": 16,
            "num_keypoints": 8
          },
          "head_config": {
            "mlp_channel_div_factor": 1,
            "num_mesh_vertices": 16,
            "num_joints": 8
          }
        }
        """
    }

    static func writeSAM3DBodyMACaQFixture(
        in dir: URL,
        spec: MACaQLayerSpec,
        modeledPaths: [String]
    ) throws -> SAM3DBodyDINOv3Model {
        let cfgJSON = sam3DBodyMACaQTinyConfigJSON()
        let ref = try SAM3DBodyDINOv3Model(configurationData: Data(cfgJSON.utf8))
        try MACaQNativeLoader.install(Dictionary(uniqueKeysWithValues: modeledPaths.map { ($0, spec) }), in: ref)
        var rawModules: [String: MACaQLayerSpec] = [
            "decoder_hand.layers.0.self_attn.q_proj": spec,
            "keypoint_feat_linear": spec,
            "head_pose_hand.proj.layers.0.0": spec,
        ]
        for path in modeledPaths {
            rawModules[reverseMapSAM3DBodyKey(path)] = spec
        }
        let manifest = MACaQNativeLoader.Manifest(alpha: 0.75, modules: rawModules)
        var rootObj = try #require(try JSONSerialization.jsonObject(with: Data(cfgJSON.utf8)) as? [String: Any])
        rootObj[MACaQNativeLoader.configKey] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(manifest))
        try JSONSerialization.data(withJSONObject: rootObj, options: [.sortedKeys])
            .write(to: dir.appending(component: "config.json"))

        var rawArrays: [String: MLXArray] = [
            "decoder_hand.layers.0.self_attn.q_proj.weight": MLXArray.zeros([64, 8], dtype: .uint32),
            "keypoint_feat_linear.scales": MLXArray.ones([64, 1], dtype: .bfloat16),
        ]
        for (k, v) in ref.parameters().flattened() {
            let val = k.hasSuffix(".scales") ? MLXArray.ones(v.shape, dtype: v.dtype) * Float(0.25) : v
            if k.hasSuffix(".scales") {
                ref.update(parameters: ModuleParameters.unflattened([(k, val)]))
            }
            rawArrays[reverseMapSAM3DBodyKey(k)] = val
        }
        eval(ref)
        try save(arrays: rawArrays, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        return ref
    }
}

@Suite("SAM-3D-Body DINOv3 model (facebook/sam-3d-body-dinov3) config, sanitizer, parity, introspector, and converter (#1260)", .serialized)
struct SAM3DBodyDINOv3ModelTests {
    @Test("SAM3DBodyConfiguration parses upstream model_config.yaml, JSON configs, and rejects invalid shapes")
    func configurationYAMLAndValidation() throws {
        let yamlCfg = try SAM3DBodyConfiguration.fromModelConfigYAML(SAM3DBodyTestSupport.upstreamYAML)
        #expect(yamlCfg.modelType == "sam3d_body_dinov3")
        #expect(yamlCfg.imageSize == [512, 512])
        #expect(yamlCfg.backboneConfig.type == "dinov3_vith16plus")
        #expect(yamlCfg.backboneConfig.hiddenSize == 1280)
        #expect(yamlCfg.backboneConfig.numHiddenLayers == 32)
        #expect(yamlCfg.backboneConfig.numAttentionHeads == 20)
        #expect(yamlCfg.decoderConfig.dim == 1024)
        #expect(yamlCfg.decoderConfig.depth == 6)
        #expect(yamlCfg.headConfig.poseType == "mhr")
        #expect(yamlCfg.headConfig.numPoseParams == 519)
        #expect(yamlCfg.torchDType == "bfloat16")

        let badSize = TinyModel.Family.sam3DBody.config.replacingOccurrences(of: "[32,32]", with: "[32,16]")
        #expect(throws: BasaltError.self) {
            _ = try JSONDecoder.json5().decode(SAM3DBodyConfiguration.self, from: Data(badSize.utf8)).validated()
        }
        let badPatch = TinyModel.Family.sam3DBody.config.replacingOccurrences(of: #""patch_size":8"#, with: #""patch_size":7"#)
        #expect(throws: BasaltError.self) {
            _ = try JSONDecoder.json5().decode(SAM3DBodyConfiguration.self, from: Data(badPatch.utf8)).validated()
        }
    }

    @Test("SAM3DBodyCheckpoint maps PyTorch DINOv3, decoder, fused QKV, and NCHW conv weights to MLX")
    func checkpointSanitization() throws {
        let model = try #require(try TinyModel.make(.sam3DBody) as? SAM3DBodyDINOv3Model)
        let rawWeights: [String: MLXArray] = [
            "model.backbone.encoder.patch_embed.proj.weight": MLXArray.zeros([32, 3, 8, 8], dtype: .float32),
            "model.backbone.encoder.storage_tokens": MLXArray.zeros([1, 2, 32], dtype: .float32),
            "model.backbone.encoder.blocks.0.ls1.gamma": MLXArray.ones([32], dtype: .float32),
            "model.backbone.encoder.blocks.0.attn.qkv.weight": MLXArray.ones([96, 32], dtype: .float32),
            "model.backbone.encoder.blocks.0.mlp.w12.weight": MLXArray.zeros([64, 32], dtype: .float32),
            "model.backbone.encoder.blocks.0.mlp.w3.weight": MLXArray.zeros([32, 64], dtype: .float32),
            "model.decoder.layers.0.ffn.layers.0.0.weight": MLXArray.zeros([64, 32], dtype: .float32),
            "model.head_pose.proj.layers.0.0.weight": MLXArray.zeros([8, 32], dtype: .float32),
            "model.ray_cond_emb.conv.weight": MLXArray.zeros([32, 131, 1, 1], dtype: .float32),
            "model.backbone.encoder.rope_embeddings.periods": MLXArray.zeros([8], dtype: .float32),
            "model.head_pose.hand_pose_comps": MLXArray.eye(54),
        ]
        let sanitized = model.sanitize(weights: rawWeights)
        #expect(sanitized["backbone.encoder.embeddings.patch_embeddings.weight"]?.shape == [32, 8, 8, 3])
        #expect(sanitized["backbone.encoder.embeddings.register_tokens"]?.shape == [1, 2, 32])
        #expect(sanitized["backbone.encoder.layer.0.layer_scale1.lambda1"]?.shape == [32])
        #expect(sanitized["backbone.encoder.layer.0.attention.q_proj.weight"]?.shape == [32, 32])
        #expect(sanitized["backbone.encoder.layer.0.attention.k_proj.weight"]?.shape == [32, 32])
        #expect(sanitized["backbone.encoder.layer.0.attention.v_proj.weight"]?.shape == [32, 32])
        #expect(sanitized["backbone.encoder.layer.0.mlp.gate_proj.weight"]?.shape == [64, 32])
        #expect(sanitized["backbone.encoder.layer.0.mlp.down_proj.weight"]?.shape == [32, 64])
        #expect(sanitized["decoder.layers.0.ffn.layers.0.weight"]?.shape == [64, 32])
        #expect(sanitized["head_pose.proj.layers.0.weight"]?.shape == [8, 32])
        #expect(sanitized["ray_cond_emb.conv.weight"]?.shape == [32, 1, 1, 131])
        #expect(!sanitized.keys.contains { $0.contains("rope_embeddings") || $0.contains("hand_pose_comps") })
    }

    @Test("#228 TinyModel.make(.sam3DBody) predicts 519D MHR params, 3D vertices/joints, camera params, and matches reference math")
    func tinyModelParityAndMeshPrediction() throws {
        let model = try #require(try TinyModel.make(.sam3DBody) as? SAM3DBodyDINOv3Model)
        let modelCopy = try #require(try TinyModel.make(.sam3DBody) as? SAM3DBodyDINOv3Model)
        let keys = MLXRandom.split(key: MLXRandom.key(12602), into: 4)
        let pixels = MLXRandom.normal([1, 32, 32, 3], dtype: .float32, key: keys[0])
        let rays = MLXRandom.normal([1, 32, 32, 2], dtype: .float32, key: keys[1])
        let mask = MLXRandom.uniform(low: 0.0, high: 1.0, [1, 32, 32, 1], dtype: .float32, key: keys[2])
        let kpts = MLXArray([Float(16), Float(16), Float(8), Float(24)], [1, 2, 2])
        let kptLabels = MLXArray([Int32(0), Int32(5)], [1, 2])

        let predA = model.predict3DBody(pixelValues: pixels, camRays: rays, keypoints: kpts, keypointLabels: kptLabels, maskPrompt: mask)
        let predB = modelCopy.predict3DBody(pixelValues: pixels, camRays: rays, keypoints: kpts, keypointLabels: kptLabels, maskPrompt: mask)
        #expect(predA.poseParams.shape == [1, 519])
        #expect(predA.globalRot6D.shape == [1, 6])
        #expect(predA.bodyPose.shape == [1, 260])
        #expect(predA.shapeParams.shape == [1, 45])
        #expect(predA.scaleParams.shape == [1, 28])
        #expect(predA.handPose.shape == [1, 108])
        #expect(predA.faceExpr.shape == [1, 72])
        #expect(predA.cameraParams.shape == [1, 3])
        #expect(predA.vertices3D.shape == [1, 24, 3])
        #expect(predA.joints3D.shape == [1, 10, 3])
        #expect(predA.intermediatePoseParams.count == 1)
        #expect(predA.handClassLogits?.shape == [1, 2, 2])
        #expect(predA.handBBoxes?.shape == [1, 2, 4])
        eval(predA.poseParams, predB.poseParams, predA.vertices3D, predA.joints3D)
        let seedDiff = abs(predA.poseParams - predB.poseParams).max().item(Float.self)
        #expect(seedDiff < 1e-6)

        let tokIn = MLXRandom.normal([1, 32], dtype: .float32, key: keys[3])
        let refPose = SAM3DBodyTestSupport.referenceFFN(model.headPose.proj, x: tokIn)
        let gotPose = model.headPose(tokIn)
        eval(refPose, gotPose)
        #expect(abs(refPose - gotPose).max().item(Float.self) < 1e-5)

        let refVerts = matmul(predA.poseParams, model.headPose.vertexBasis).reshaped(1, 24, 3)
        eval(refVerts)
        #expect(abs(refVerts - predA.vertices3D).max().item(Float.self) < 1e-5)
    }

    @Test("ArchitectureIntrospector, ModelCapabilities, and UniversalSourceReader support model_config.yaml SAM-3D-Body directories")
    func introspectorCapabilitiesAndYAMLConverter() async throws {
        await MLXInferenceEngine.registerAliases()
        #expect(await LLMTypeRegistry.shared.contains("sam-3d-body"))
        #expect(await VLMTypeRegistry.shared.contains("sam3d_body_dinov3"))
        #expect(ModelCapabilities.of(modelType: "sam-3d-body")?.verified == [])
        #expect(ModelCapabilities.of(modelType: "sam3d_body_dinov3")?.verified == [])
        #expect(HFReadinessClassifier.knownGoTypes.contains("sam3d_body_dinov3"))
        #expect(throws: BasaltError.self) {
            try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: "sam3d_body_dinov3", path: "sam3d")
        }

        let dir = try SAM3DBodyTestSupport.makeTempDirectory(prefix: "sam3d-yaml")
        let outDir = try SAM3DBodyTestSupport.makeTempDirectory(prefix: "sam3d-yaml-out")
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: outDir)
        }
        let tinyYAML = """
        TRAIN:
          USE_FP16: true
          FP16_TYPE: bfloat16
        MODEL:
          IMAGE_SIZE:
            - 32
            - 32
          BACKBONE:
            TYPE: dinov3_vith16plus
            HIDDEN_SIZE: 32
            INTERMEDIATE_SIZE: 64
            NUM_HIDDEN_LAYERS: 2
            NUM_ATTENTION_HEADS: 4
            PATCH_SIZE: 8
          DECODER:
            TYPE: sam
            DIM: 32
            DEPTH: 2
            HEADS: 4
            MLP_DIM: 64
            DIM_HEAD: 8
            DO_INTERM_PREDS: true
            DO_KEYPOINT_TOKENS: true
            DO_HAND_DETECT_TOKENS: true
          MASK_EMBED_TYPE: v2
          PERSON_HEAD:
            POSE_TYPE: mhr
        """
        try Data(tinyYAML.utf8).write(to: dir.appending(component: "model_config.yaml"))
        let cfg = try SAM3DBodyConfiguration.fromModelConfigYAML(tinyYAML)
        let model = SAM3DBodyDINOv3Model(cfg)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))

        let topology = try TensorTopologyScanner().scan(directory: dir)
        let spec = try ArchitectureIntrospector().validateFailClosed(topology)
        #expect(spec.unmappedTensors.isEmpty)
        #expect(spec.outcome.confidence == 1.0)
        #expect(spec.outcome.resolvedExecutionPath == .composedNative)
        #expect(spec.multimodalTowers.contains { $0.modality == .vision })

        let detected = try UniversalSourceReader.detect(at: dir)
        #expect(detected.format == "dense:bf16")
        let summary = try await UniversalSourceReader.exportCanonicalDense(from: dir, to: outDir, dtype: .bfloat16)
        #expect(summary.outputTensors == flat.count)
        #expect(FileManager.default.fileExists(atPath: outDir.appending(component: "config.json").path))
        #expect(try UniversalSourceReader.detect(at: outDir).format == "dense:bf16")
    }

    @Test("SAM3Loader maps and filters SAM-3D-Body HF MACaQ 4-bit manifest keys including backbone.blocks and runs forward pass (#1260, #1255)")
    func macaqManifestKeyMappingAndContainerLoad() async throws {
        let dir = try SAM3DBodyTestSupport.makeTempDirectory(prefix: "sam3d-macaq")
        defer { try? FileManager.default.removeItem(at: dir) }

        let spec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
        let modeledPaths = [
            "backbone.encoder.layer.0.attention.k_proj",
            "backbone.encoder.layer.0.mlp.gate_proj",
            "backbone.encoder.layer.0.mlp.up_proj",
            "backbone.encoder.layer.0.mlp.down_proj",
            "decoder.layers.0.self_attn.to_q",
            "decoder.layers.0.ffn.layers.0",
            "head_pose.proj.layers.0",
        ]
        let ref = try SAM3DBodyTestSupport.writeSAM3DBodyMACaQFixture(in: dir, spec: spec, modeledPaths: modeledPaths)

        #expect(SAM3DBodyCheckpoint.mapKey("backbone.blocks.0.attention.k_proj") == "backbone.encoder.layer.0.attention.k_proj")
        #expect(SAM3DBodyCheckpoint.mapKey("backbone.blocks.0.mlp.w1") == "backbone.encoder.layer.0.mlp.gate_proj")
        #expect(SAM3DBodyCheckpoint.mapKey("decoder.layers.0.self_attn.q_proj") == "decoder.layers.0.self_attn.to_q")
        #expect(SAM3DBodyCheckpoint.mapKey("decoder.layers.0.ffn.layers.0.0") == "decoder.layers.0.ffn.layers.0")
        #expect(SAM3DBodyCheckpoint.mapKey("head_pose.proj.layers.0.0") == "head_pose.proj.layers.0")

        let container = try #require(try await SAM3Loader.loadContainer(from: dir))
        let loadedFlat = await container.perform { context -> [Float] in
            let pixels = MLXRandom.normal([1, 32, 32, 3], dtype: .float32, key: MLXRandom.key(12606))
            let loadedModel = context.model as! SAM3DBodyDINOv3Model
            let named = Dictionary(loadedModel.namedModules(), uniquingKeysWith: { first, _ in first })
            for path in modeledPaths {
                #expect(named[path] is MACaQQuantizedLinear)
            }
            let out = loadedModel(pixels, cache: nil)
            eval(out)
            return out.asArray(Float.self)
        }
        let pixels = MLXRandom.normal([1, 32, 32, 3], dtype: .float32, key: MLXRandom.key(12606))
        let refOut = ref(pixels, cache: nil)
        eval(refOut)
        let refFlat = refOut.asArray(Float.self)
        #expect(loadedFlat.count == refFlat.count)
        #expect(loadedFlat.allSatisfy { !$0.isNaN && !$0.isInfinite })
        let maxDiff = zip(loadedFlat, refFlat).map { Swift.abs($0 - $1) }.max() ?? 0
        #expect(maxDiff < 1e-5)
    }
}

extension SAM3DBodyDINOv3ModelTests {
    @Test("SAM3DBody flat config decodes mlp_channel_div_factor=1 and MHR body_model produces non-zero 3D mesh & joints")
    func flatConfigAndMHRBodyModelGeometry() throws {
        let flatJSON = Data("""
            {"model_type":"sam3d_body_dinov3","embed_dim":64,"depth":2,"num_heads":4,"patch_size":8,"image_size":[32,32],"decoder_dim":64,"decoder_depth":2,"decoder_heads":4,"decoder_head_dim":16,"decoder_mlp_dim":64,"num_joints":4,"num_vertices":6}
            """.utf8)
        let flatCfg = try JSONDecoder().decode(SAM3DBodyConfiguration.self, from: flatJSON).validated()
        #expect(flatCfg.backboneConfig.hiddenSize == 64 && flatCfg.headConfig.mlpChannelDivFactor == 1)
        #expect(flatCfg.headConfig.numMeshVertices == 6 && flatCfg.headConfig.numJoints == 4)

        #expect(SAM3DBodyCheckpoint.mapKey("prompt_encoder.pe_layer.positional_encoding_gaussian_matrix") == "prompt_encoder.pe_layer.positional_embedding")
        let flatModel = SAM3DBodyDINOv3Model(flatCfg)
        let bodyWeights: [String: MLXArray] = [
            "head_pose.body_model.base_shape": MLXArray.ones([6, 3], dtype: .float32) * Float(0.5),
            "head_pose.body_model.shape_vectors": MLXArray.ones([45, 6, 3], dtype: .float32) * Float(0.01),
            "head_pose.body_model.face_shape_vectors": MLXArray.ones([72, 6, 3], dtype: .float32) * Float(0.01),
            "head_pose.body_model.joint_parents": MLXArray([Int32(-1), 0, 1, 2], [4]),
            "head_pose.body_model.joint_translation_offsets": MLXArray.ones([4, 3], dtype: .float32) * Float(0.25),
        ]
        _ = flatModel.sanitize(weights: bodyWeights)
        let pred = flatModel.predict3DBody(pixelValues: MLXArray.zeros([1, 32, 32, 3], dtype: .float32))
        eval(pred.vertices3D, pred.joints3D)
        #expect(pred.vertices3D.shape == [1, 6, 3] && pred.joints3D.shape == [1, 4, 3])
        #expect(Float(abs(pred.vertices3D).max().item(Float.self)) > 0.1)
        #expect(Float(abs(pred.joints3D).max().item(Float.self)) > 0.1)
    }
}

@Suite("SAM3DBodyCheckpoint MLX-metadata PyTorch OIHW Conv2d transposition (#1260)", .serialized)
struct SAM3DBodyMLXConvTranspositionTests {
    @Test("SAM3DBodyCheckpoint transposes PyTorch OIHW Conv2d weights even when metadata format is mlx while leaving OHWI untouched and runs forward pass")
    func mlxFormatTransposesPyTorchConvsAndRunsForward() throws {
        let model = try #require(try TinyModel.make(.sam3DBody) as? SAM3DBodyDINOv3Model)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())

        var oihwWeights: [String: MLXArray] = [:]
        for (key, value) in flat {
            if value.ndim == 4, key.hasSuffix(".weight") {
                oihwWeights[key] = value.transposed(0, 3, 1, 2)
            } else {
                oihwWeights[key] = value
            }
        }

        let sanitized = model.sanitize(weights: oihwWeights, metadata: ["format": "mlx"])
        for (key, expected) in flat where expected.ndim == 4 && key.hasSuffix(".weight") {
            let actual = try #require(sanitized[key], "missing \(key)")
            #expect(actual.shape == expected.shape, "shape mismatch for \(key)")
        }

        let target = try #require(try TinyModel.make(.sam3DBody) as? SAM3DBodyDINOv3Model)
        target.update(parameters: ModuleParameters.unflattened(sanitized))
        let pixels = MLXRandom.normal([1, 32, 32, 3], dtype: .float32, key: MLXRandom.key(12610))
        let out = target(pixels, cache: nil)
        let refOut = model(pixels, cache: nil)
        eval(out, refOut)
        #expect(out.shape == refOut.shape)
        #expect(abs(out - refOut).max().item(Float.self) < 1e-5)

        let preserved = model.sanitize(weights: flat, metadata: ["format": "mlx"])
        for (key, expected) in flat where expected.ndim == 4 && key.hasSuffix(".weight") {
            #expect(preserved[key]?.shape == expected.shape, "already-OHWI altered for \(key)")
        }
    }

    @Test("SAM3DBodyCheckpoint fallback shape disambiguation handles PyTorch OIHW and MLX OHWI when metadata format is mlx without expectedShapes")
    func fallbackShapeDisambiguationWithMLXMetadata() throws {
        let model = try #require(try TinyModel.make(.sam3DBody) as? SAM3DBodyDINOv3Model)
        let expectedKeys: Set<String> = [
            "backbone.encoder.embeddings.patch_embeddings.weight",
            "ray_cond_emb.conv.weight",
            "prompt_encoder.mask_downscaling.0.weight",
        ]
        let oihwInputs: [String: MLXArray] = [
            "backbone.patch_embed.projection.weight": MLXArray.zeros([32, 3, 8, 8], dtype: .float32),
            "ray_cond_emb.conv.weight": MLXArray.zeros([32, 131, 1, 1], dtype: .float32),
            "prompt_encoder.mask_downscaling.0.weight": MLXArray.zeros([4, 1, 2, 2], dtype: .float32),
        ]
        let converted = SAM3DBodyCheckpoint.sanitize(oihwInputs, config: model.configuration, metadata: ["format": "mlx"], expectedKeys: expectedKeys)
        #expect(converted["backbone.encoder.embeddings.patch_embeddings.weight"]?.shape == [32, 8, 8, 3])
        #expect(converted["ray_cond_emb.conv.weight"]?.shape == [32, 1, 1, 131])
        #expect(converted["prompt_encoder.mask_downscaling.0.weight"]?.shape == [4, 2, 2, 1])

        let preserved = SAM3DBodyCheckpoint.sanitize(converted, config: model.configuration, metadata: ["format": "mlx"], expectedKeys: expectedKeys)
        #expect(preserved["backbone.encoder.embeddings.patch_embeddings.weight"]?.shape == [32, 8, 8, 3])
        #expect(preserved["ray_cond_emb.conv.weight"]?.shape == [32, 1, 1, 131])
        #expect(preserved["prompt_encoder.mask_downscaling.0.weight"]?.shape == [4, 2, 2, 1])
    }
}
