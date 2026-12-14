import BasaltCore
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference
@testable import BasaltServer

@Suite("Ideogram46RealWeight", .serialized)
struct Ideogram46RealWeightTests {
    @Test("Configuration parses real HF Ideogram46Transformer2DModel schema and TinyModel builds")
    func configurationAndTinyFixture() throws {
        let realJSON = Data("""
            {"_class_name":"Ideogram46Transformer2DModel","_diffusers_version":"0.40.0.dev0","adaln_dim":512,"attention_head_dim":256,"in_channels":128,"intermediate_size":12288,"llm_features_dim":53248,"model_type":"ideogram_4_6","mrope_section":[24,20,20],"norm_eps":1e-05,"num_attention_heads":18,"num_layers":34,"ref_in_channels":512,"rope_theta":5000000,"torch_dtype":"bfloat16"}
            """.utf8)
        let cfg = try JSONDecoder().decode(Ideogram46Configuration.self, from: realJSON).validated()
        #expect(cfg.hiddenSize == 4608)
        #expect(cfg.numLayers == 34)
        #expect(cfg.numAttentionHeads == 18)
        #expect(cfg.attentionHeadDim == 256)
        #expect(cfg.intermediateSize == 12288)
        #expect(cfg.inChannels == 128)
        #expect(cfg.outChannels == 128)
        #expect(cfg.refInChannels == 512)
        #expect(cfg.adalnDim == 512)
        #expect(cfg.llmFeaturesDim == 53248)
        #expect(cfg.mropeSection == [24, 20, 20])
        #expect(cfg.ropeTheta == 5_000_000)

        let tiny = try TinyModel.make(.ideogram46)
        let out = tiny(MLXArray([Int32(1), Int32(2)]).reshaped(1, 2), cache: nil)
        eval(out)
        #expect(out.shape == [1, 2, 16])
    }

    @Test("Sanitizer strips prefixes normalizes to_out drops ignored and out-of-range keys")
    func sanitizerBehavior() {
        let cfg = Ideogram46TestFixtures.tinyConfig()
        let raw: [String: MLXArray] = [
            "transformer.input_proj.weight": MLXArray.zeros([64, 64]),
            "model.layers.0.attention.to_out.weight": MLXArray.zeros([64, 64]),
            "layers.0.adaln_modulation.weight": MLXArray.zeros([64, 64]),
            "layers.2.attention.to_q.weight": MLXArray.zeros([64, 64]),
            "rotary_emb.inv_freq": MLXArray.zeros([8]),
            "vae.decoder.conv_in.weight": MLXArray.zeros([4, 3, 3, 4]),
            "text_encoder.layers.0.self_attn.q_proj.weight": MLXArray.zeros([8, 8]),
        ]
        #expect(Ideogram46Sanitizer.hasRealIdeogram46Keys(raw.keys))
        let sanitized = Ideogram46Sanitizer.sanitizeTransformerWeights(raw, config: cfg)
        #expect(sanitized["input_proj.weight"] != nil)
        #expect(sanitized["layers.0.attention.to_out.0.weight"] != nil)
        #expect(sanitized["layers.2.attention.to_q.weight"] == nil)
        #expect(sanitized["rotary_emb.inv_freq"] == nil)
        #expect(sanitized["vae.decoder.conv_in.weight"] == nil)
        #expect(sanitized["text_encoder.layers.0.self_attn.q_proj.weight"] == nil)
        #expect(Ideogram46Sanitizer.mapQuantizationModulePath("transformer.layers.0.attention.to_out") == "layers.0.attention.to_out.0")
    }

    @Test("Forward T2I and I2I velocity matches independent reference math and pack round-trip")
    func forwardReferenceParity() {
        let cfg = Ideogram46TestFixtures.tinyConfig()
        let model = withRandomState(MLXRandom.RandomState(seed: 12541)) { Ideogram46Model(cfg) }
        eval(model)
        let x = MLXArray(Array(0 ..< 256).map { Float($0) * 0.01 - 0.5 }).reshaped(1, 4, 64)
        let txt = MLXArray(Array(0 ..< 128).map { Float($0) * 0.015 - 0.3 }).reshaped(1, 2, 64)
        let ref = MLXArray(Array(0 ..< 128).map { Float($0) * 0.01 + 0.1 }).reshaped(1, 2, 64)
        let reqT2I = Ideogram46ForwardRequest(
            hiddenStates: x, textFeatures: txt, timestep: MLXArray([Float(0.6)]), gridHeight: 2, gridWidth: 2
        )
        let reqI2I = Ideogram46ForwardRequest(
            hiddenStates: x, textFeatures: txt, timestep: MLXArray([Float(0.6)]),
            referenceLatents: ref, gridHeight: 2, gridWidth: 2
        )
        verifyParity(model: model, config: cfg, req: reqT2I)
        verifyParity(model: model, config: cfg, req: reqI2I)

        let grid = MLXArray(Array(0 ..< 64).map { Float($0) }).reshaped(1, 4, 4, 4)
        let unpacked = Ideogram46Model.unpackLatents(Ideogram46Model.packLatents(grid), height: 4, width: 4)
        #expect(Float(max(abs(unpacked - grid)).item(Float.self)) < 1e-6)
    }

    private func verifyParity(model: Ideogram46Model, config: Ideogram46Configuration, req: Ideogram46ForwardRequest) {
        let actual = model.predictVelocity(req).asType(.float32)
        let expected = Ideogram46ReferenceMath.predictVelocity(model: model, config: config, req: req)
        eval(actual, expected)
        #expect(Float(max(abs(actual - expected)).item(Float.self)) < 1e-4)
    }

    @Test("Dense pipeline directory loads via Ideogram46Loader, MLXInferenceEngine, and UniversalSourceReader")
    func densePipelineLoadAndEngine() async throws {
        let dir = try Ideogram46TestFixtures.writeDensePipelineDirectory(includeRootConfig: false)
        defer { try? FileManager.default.removeItem(at: dir) }

        #expect(Ideogram46Loader.isIdeogram46Directory(dir))
        let cfg = try Ideogram46Configuration.load(from: dir)
        let (model, report) = try Ideogram46Loader.loadTransformer(directory: dir, config: cfg)
        #expect(report.zeroRandomParameters)
        #expect(model(MLXArray([Int32(1), Int32(2)]).reshaped(1, 2), cache: nil).dim(-1) == cfg.outChannels)

        let container = try await Ideogram46Loader.loadContainer(from: dir)
        #expect(container != nil)

        let engine = MLXInferenceEngine()
        try await engine.load(modelPath: dir.path)
        #expect(await engine.isLoaded)
        await engine.unloadCurrentModel()

        let detected = try UniversalSourceReader.detect(at: dir)
        #expect(detected.format == "dense:bf16" || detected.format == "dense:f32")
        let outDir = dir.appending(component: "dense_export")
        let summary = try await UniversalSourceReader.exportCanonicalDense(from: dir, to: outDir, dtype: .bfloat16)
        #expect(summary.outputTensors == report.modelParameterCount)
    }

    @Test("MACaQ 4-bit affine and perLayerQuantization directories load without failing on non-linear weights")
    func macaqAndPerLayerQuantizedLoad() async throws {
        let (macaqDir, refModel) = try Ideogram46TestFixtures.writeMACaQDirectory()
        defer { try? FileManager.default.removeItem(at: macaqDir) }

        let cfg = try Ideogram46Configuration.load(from: macaqDir)
        let (loaded, report) = try Ideogram46Loader.loadTransformer(directory: macaqDir, config: cfg)
        #expect(report.zeroRandomParameters)
        let x = MLXRandom.normal([1, 4, cfg.inChannels], dtype: .bfloat16, key: MLXRandom.key(21))
        let txt = MLXRandom.normal([1, 2, cfg.llmFeaturesDim], dtype: .bfloat16, key: MLXRandom.key(22))
        let ref = MLXRandom.normal([1, 2, cfg.refInChannels], dtype: .bfloat16, key: MLXRandom.key(23))
        let req = Ideogram46ForwardRequest(
            hiddenStates: x, textFeatures: txt, timestep: MLXArray([Float(0.4)]), referenceLatents: ref, gridHeight: 2, gridWidth: 2
        )
        let diff = max(abs(loaded.predictVelocity(req).asType(.float32) - refModel.predictVelocity(req).asType(.float32)))
        eval(diff)
        #expect(diff.item(Float.self) < 1e-4)

        let perLayerDir = try Ideogram46TestFixtures.writePerLayerQuantizedDirectory()
        defer { try? FileManager.default.removeItem(at: perLayerDir) }
        let plCfg = try Ideogram46Configuration.load(from: perLayerDir)
        let (plModel, plReport) = try Ideogram46Loader.loadTransformer(directory: perLayerDir, config: plCfg)
        #expect(plReport.zeroRandomParameters)
        let plOut = plModel.predictVelocity(req)
        eval(plOut)
        #expect(plOut.shape == [1, 4, plCfg.outChannels])
    }

    @Test("Ideogram46Synthesizer handles Flux2 VAE, isolated load, and ImagesController generations and edits")
    func synthesizerAndImagesControllerE2E() async throws {
        let dir = try Ideogram46TestFixtures.writeDensePipelineDirectory(includeRootConfig: true, includeFlux2VAE: true, includeTextEncoder: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let synth = try await ImageSynthesizerLoader.load(identifier: "ideogram-ai/Ideogram-4.6-dev", directory: dir)
        let ideoSynth = try #require(synth as? Ideogram46Synthesizer)
        #expect(await ideoSynth.hasLoadedTextEncoder)
        let probe = try await ImageSynthesizerLoader.probeImageSynthesizer(synth)
        #expect(!probe.imageData.isEmpty)

        let controller = ImagesController(synthesizer: synth)
        let router = Router()
        controller.add(to: router.group("/v1"))
        let app = Application(router: router)
        try await app.test(.router) { client in
            let modelsRes = try await client.execute(uri: "/v1/images/models", method: .get)
            #expect(modelsRes.status == .ok)
            let genBody = #"{"model":"ideogram-ai/Ideogram-4.6-dev","prompt":"neon owl","size":"64x64","steps":2}"#
            let genRes = try await client.execute(
                uri: "/v1/images/generations",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: genBody)
            )
            #expect(genRes.status == .ok)
            let editPayload = try JSONSerialization.data(withJSONObject: [
                "model": "ideogram-ai/Ideogram-4.6-dev",
                "prompt": "add sunglasses",
                "size": "64x64",
                "steps": 2,
                "image": probe.imageData.base64EncodedString(),
            ])
            let editRes = try await client.execute(
                uri: "/v1/images/edits",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(data: editPayload)
            )
            #expect(editRes.status == .ok)
        }
    }

    @Test("ArchitectureIntrospector inspects real MACaQ Ideogram46 layout with zero unmapped tensors")
    func introspectorZeroUnmappedOnRealMACaQLayout() async throws {
        let (macaqDir, _) = try Ideogram46TestFixtures.writeMACaQDirectory()
        defer { try? FileManager.default.removeItem(at: macaqDir) }

        let topology = try TensorTopologyScanner().scan(directory: macaqDir)
        let spec = try ArchitectureIntrospector().validateFailClosed(topology)
        #expect(spec.outcome.unmappedTensors.isEmpty)
        #expect(spec.outcome.confidence == 1.0)
        #expect(spec.outcome.resolvedExecutionPath == .composedNative)
        #expect(spec.backbone.dimensions.dModel == 64)
        #expect(spec.backbone.dimensions.numLayers == 2)
        #expect(spec.components.attention?.geometry.nHeads == 4)
        #expect(spec.components.attention?.geometry.headDim == 16)
        #expect(spec.components.attention?.features.positionalEncoding.kind == .mrope)
        #expect(spec.quantization.primaryScheme == .macaq)

        let fullTopology = Ideogram46TestFixtures.real1370TensorTopology()
        let fullSpec = try ArchitectureIntrospector().validateFailClosed(fullTopology)
        #expect(fullSpec.outcome.unmappedTensors.isEmpty)
        #expect(fullSpec.outcome.confidence == 1.0)
        #expect(fullSpec.backbone.dimensions.dModel == 4608)
        #expect(fullSpec.backbone.dimensions.numLayers == 34)
        #expect(fullSpec.backbone.dimensions.intermediateSize == 12288)
        #expect(fullSpec.components.attention?.geometry.nHeads == 18)
        #expect(fullSpec.components.attention?.geometry.headDim == 256)
        #expect(fullSpec.components.attention?.features.positionalEncoding.mropeSection == [24, 20, 20])
        #expect(fullSpec.quantization.primaryScheme == .macaq)
    }
}

extension Ideogram46RealWeightTests {
    @Test("Schedule ascends from noise to clean, Qwen3 text encoder loads MACaQ & interleaves taps, and precomputed textHidden matches")
    func scheduleTextEncoderAndPrecomputedParity() async throws {
        let sig512 = Ideogram46Schedule.sigmas(steps: 12, height: 512, width: 512)
        let sig1024 = Ideogram46Schedule.sigmas(steps: 12, height: 1024, width: 1024)
        #expect(sig512.count == 13 && sig1024.count == 13)
        #expect(abs(sig512[0] - 0.0001234) < 1e-5)
        #expect(abs(sig512[12] - 0.9994472) < 1e-5)
        for idx in 0 ..< 12 {
            #expect(sig512[idx + 1] > sig512[idx])
        }
        #expect(sig1024[6] < sig512[6])

        let formattedT2I = Ideogram46TextEncoderLoader.formatChatMLPrompt("red mug", hasReferences: false)
        let formattedI2I = Ideogram46TextEncoderLoader.formatChatMLPrompt("red mug", hasReferences: true)
        #expect(formattedT2I == "<|im_start|>user\nred mug<|im_end|>\n<|im_start|>assistant\n")
        #expect(formattedI2I == "<|im_start|>user\nred mug<|im_end|>\n")

        let (teDir, refEnc) = try Ideogram46TestFixtures.writeMACaQTextEncoderDirectory()
        defer { try? FileManager.default.removeItem(at: teDir) }
        let loadedEnc = try #require(try Ideogram46TextEncoderLoader.loadIfPresent(in: teDir))
        let ids: [Int32] = [1, 5, 12, 3]
        let refOut = refEnc.extractInterleavedFeatures(tokenIDs: ids, expectedFeatureDim: 128)
        let loadOut = loadedEnc.extractInterleavedFeatures(tokenIDs: ids, expectedFeatureDim: 128)
        #expect(loadOut.features.shape == [1, 4, 128])
        let encDiff = Float(max(abs(refOut.features - loadOut.features)).item(Float.self))
        #expect(encDiff < 1e-4)

        let cfg = Ideogram46TestFixtures.tinyConfig()
        let model = withRandomState(MLXRandom.RandomState(seed: 12549)) { Ideogram46Model(cfg) }
        eval(model)
        let x = MLXRandom.normal([1, 4, cfg.inChannels], dtype: .float32, key: MLXRandom.key(31))
        let txt = MLXRandom.normal([1, 3, cfg.llmFeaturesDim], dtype: .float32, key: MLXRandom.key(32))
        let pre = model.projectTextConditioning(txt)
        let baseReq = Ideogram46ForwardRequest(
            hiddenStates: x, textFeatures: txt, timestep: MLXArray([Float(0.45)]), gridHeight: 2, gridWidth: 2
        )
        let vInline = model.predictVelocity(baseReq)
        let vPre = model.predictVelocity(baseReq.withConditioning(precomputedTextHidden: pre))
        let preDiff = Float(max(abs(vInline.asType(.float32) - vPre.asType(.float32))).item(Float.self))
        #expect(preDiff < 1e-5)
    }
}

private enum Ideogram46TestFixtures {
    static func tinyConfig() -> Ideogram46Configuration {
        Ideogram46Configuration {
            $0.numLayers = 2
            $0.numAttentionHeads = 4
            $0.attentionHeadDim = 16
            $0.intermediateSize = 128
            $0.inChannels = 64
            $0.outChannels = 64
            $0.refInChannels = 64
            $0.adalnDim = 64
            $0.llmFeaturesDim = 64
            $0.mropeSection = [4, 2, 2]
        }
    }

    static func writeDensePipelineDirectory(
        includeRootConfig: Bool,
        includeFlux2VAE: Bool = false,
        includeTextEncoder: Bool = false
    ) throws -> URL {
        let root = FileManager.default.temporaryDirectory.appending(path: "ideogram46-dense-\(UUID().uuidString)")
        let tfDir = root.appending(component: "transformer")
        try FileManager.default.createDirectory(at: tfDir, withIntermediateDirectories: true)
        let cfg = tinyConfig()
        let cfgData = try JSONEncoder().encode(cfg)
        try cfgData.write(to: tfDir.appending(component: "config.json"))
        if includeRootConfig {
            try cfgData.write(to: root.appending(component: "config.json"))
        }
        try RealWeightImageFixture.writeJSON(
            [
                "_class_name": "Ideogram46Pipeline",
                "transformer": ["diffusers", "Ideogram46Transformer2DModel"],
                "text_encoder": ["transformers", "Qwen3VLModel"],
                "vae": ["diffusers", "AutoencoderKLFlux2"],
            ],
            to: root.appending(component: "model_index.json")
        )
        let teDir = root.appending(component: "text_encoder")
        try FileManager.default.createDirectory(at: teDir, withIntermediateDirectories: true)
        if includeTextEncoder {
            try writeDenseTextEncoderFixture(in: teDir, hiddenSize: 32, layers: 2)
        } else {
            try RealWeightImageFixture.writeJSON(["model_type": "qwen3_vl"], to: teDir.appending(component: "config.json"))
        }
        let model = withRandomState(MLXRandom.RandomState(seed: 12543)) { Ideogram46Model(cfg) }
        eval(model)
        var arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        arrays["rotary_emb.inv_freq"] = MLXArray.zeros([8], dtype: .float32)
        try MLX.save(arrays: arrays, metadata: ["format": "mlx"], url: tfDir.appending(component: "0.safetensors"))
        if includeFlux2VAE {
            let latCh = max(4, cfg.inChannels / (cfg.patchSize * cfg.patchSize))
            try writeFlux2VAEFixture(in: root, latCh: latCh)
        }
        return root
    }

    private static func writeFlux2VAEFixture(in root: URL, latCh: Int) throws {
        let vaeDir = root.appending(component: "vae")
        try FileManager.default.createDirectory(at: vaeDir, withIntermediateDirectories: true)
        let vaeCfgJSON: [String: Any] = [
            "_class_name": "AutoencoderKLFlux2",
            "block_out_channels": [16, 24, 24, 24],
            "in_channels": 3,
            "out_channels": 3,
            "latent_channels": latCh,
            "layers_per_block": 1,
            "norm_num_groups": 4,
            "batch_norm_eps": 0.0001,
            "use_quant_conv": true,
            "use_post_quant_conv": true,
        ]
        try RealWeightImageFixture.writeJSON(vaeCfgJSON, to: vaeDir.appending(component: "config.json"))
        var dVaeCfg = DiffusionVAEConfig(
            inChannels: 3, outChannels: 3, latentChannels: latCh,
            blockOutChannels: [16, 24, 24, 24], layersPerBlock: 1, normNumGroups: 4
        )
        dVaeCfg.doubleZ = true
        dVaeCfg.decoderLayersPerBlock = 2
        dVaeCfg.useQuantConv = true
        dVaeCfg.usePostQuantConv = true
        dVaeCfg.asymmetricDownsamplePadding = true
        let vae = DiffusionAutoencoderKL(dVaeCfg)
        eval(vae)
        var vaeArrays: [String: MLXArray] = [:]
        for (k, v) in vae.parameters().flattened() {
            vaeArrays[ImageDiTAuditTestHelpers.rewriteToDiffusersVAEKey(k)] = v
        }
        vaeArrays["bn.running_mean"] = MLXArray.zeros([latCh * 4], dtype: .float32)
        vaeArrays["bn.running_var"] = MLXArray.ones([latCh * 4], dtype: .float32)
        try MLX.save(arrays: vaeArrays, url: vaeDir.appending(component: "0.safetensors"))
    }

    static func writeMACaQDirectory() throws -> (url: URL, model: Ideogram46Model) {
        let root = FileManager.default.temporaryDirectory.appending(path: "ideogram46-macaq-\(UUID().uuidString)")
        let tfDir = root.appending(component: "transformer")
        try FileManager.default.createDirectory(at: tfDir, withIntermediateDirectories: true)
        let cfg = tinyConfig()
        let model = withRandomState(MLXRandom.RandomState(seed: 12544)) { Ideogram46Model(cfg) }
        let spec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
        var manifestModules: [String: MACaQLayerSpec] = [:]
        for (path, module) in model.namedModules() where module is Linear {
            var entry = spec
            entry.hasBias = (module as? Linear)?.bias != nil
            manifestModules[path] = entry
        }
        manifestModules["embed_image_indicator"] = spec
        manifestModules["llm_cond_norm"] = spec
        let cleanModules = manifestModules.filter { path, _ in
            model.namedModules().first(where: { $0.0 == path })?.1 is Linear
        }
        try MACaQNativeLoader.install(cleanModules, in: model)
        eval(model)
        let manifest = MACaQNativeLoader.Manifest(version: 1, alpha: 0.75, modules: manifestModules)
        let cfgData = try JSONEncoder().encode(cfg)
        var cfgJSON = try JSONSerialization.jsonObject(with: cfgData) as? [String: Any] ?? [:]
        cfgJSON[MACaQNativeLoader.configKey] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(manifest))
        try JSONSerialization.data(withJSONObject: cfgJSON, options: [.sortedKeys])
            .write(to: tfDir.appending(component: "config.json"))
        var arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        arrays["rotary_emb.inv_freq"] = MLXArray.zeros([8], dtype: .float32)
        try MLX.save(arrays: arrays, metadata: ["format": "mlx"], url: tfDir.appending(component: "0.safetensors"))
        return (root, model)
    }

    static func writePerLayerQuantizedDirectory() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appending(path: "ideogram46-perlayer-\(UUID().uuidString)")
        let tfDir = root.appending(component: "transformer")
        try FileManager.default.createDirectory(at: tfDir, withIntermediateDirectories: true)
        let cfg = tinyConfig()
        let model = withRandomState(MLXRandom.RandomState(seed: 12545)) { Ideogram46Model(cfg) }
        quantize(model: model, groupSize: 64, bits: 4, mode: .affine) { _, mod in mod is Linear }
        eval(model)
        let cfgData = try JSONEncoder().encode(cfg)
        var cfgJSON = try JSONSerialization.jsonObject(with: cfgData) as? [String: Any] ?? [:]
        cfgJSON["quantization"] = ["bits": 4, "group_size": 64, "mode": "affine"]
        try JSONSerialization.data(withJSONObject: cfgJSON, options: [.sortedKeys])
            .write(to: tfDir.appending(component: "config.json"))
        var arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        arrays["rotary_emb.inv_freq"] = MLXArray.zeros([8], dtype: .float32)
        try MLX.save(arrays: arrays, metadata: ["format": "mlx"], url: tfDir.appending(component: "0.safetensors"))
        return root
    }
}

extension Ideogram46TestFixtures {
    static func writeDenseTextEncoderFixture(in teDir: URL, hiddenSize: Int, layers: Int) throws {
        var teCfg = Ideogram46TextEncoderConfig()
        teCfg.vocabSize = 320
        teCfg.hiddenSize = hiddenSize
        teCfg.intermediateSize = hiddenSize * 2
        teCfg.numHiddenLayers = layers
        teCfg.numAttentionHeads = 4
        teCfg.numKeyValueHeads = 2
        teCfg.headDim = max(4, hiddenSize / 4)
        teCfg.ropeTheta = 5_000_000.0
        let teJSON: [String: Any] = [
            "model_type": "qwen3_vl",
            "text_config": [
                "vocab_size": teCfg.vocabSize,
                "hidden_size": teCfg.hiddenSize,
                "intermediate_size": teCfg.intermediateSize,
                "num_hidden_layers": teCfg.numHiddenLayers,
                "num_attention_heads": teCfg.numAttentionHeads,
                "num_key_value_heads": teCfg.numKeyValueHeads,
                "head_dim": teCfg.headDim,
                "rms_norm_eps": 1e-6,
                "rope_parameters": ["rope_theta": 5_000_000.0],
            ],
        ]
        try RealWeightImageFixture.writeJSON(teJSON, to: teDir.appending(component: "config.json"))
        let encoder = withRandomState(MLXRandom.RandomState(seed: 12548)) { Ideogram46Qwen3TextEncoder(teCfg) }
        eval(encoder)
        var teArrays = Dictionary(uniqueKeysWithValues: encoder.parameters().flattened())
        teArrays["rotary_emb.inv_freq"] = MLXArray.zeros([teCfg.headDim / 2], dtype: .float32)
        try MLX.save(arrays: teArrays, metadata: ["format": "mlx"], url: teDir.appending(component: "0.safetensors"))
    }

    static func writeMACaQTextEncoderDirectory() throws -> (url: URL, encoder: Ideogram46Qwen3TextEncoder) {
        let root = FileManager.default.temporaryDirectory.appending(path: "ideogram46-te-macaq-\(UUID().uuidString)")
        let teDir = root.appending(component: "text_encoder")
        try FileManager.default.createDirectory(at: teDir, withIntermediateDirectories: true)
        var teCfg = Ideogram46TextEncoderConfig()
        teCfg.vocabSize = 320
        teCfg.hiddenSize = 64
        teCfg.intermediateSize = 128
        teCfg.numHiddenLayers = 2
        teCfg.numAttentionHeads = 4
        teCfg.numKeyValueHeads = 2
        teCfg.headDim = 16
        teCfg.ropeTheta = 5_000_000.0
        let encoder = withRandomState(MLXRandom.RandomState(seed: 12547)) { Ideogram46Qwen3TextEncoder(teCfg) }
        let spec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
        var manifestModules: [String: MACaQLayerSpec] = [:]
        for (path, module) in encoder.namedModules() where module is Linear {
            manifestModules[path] = spec
        }
        try MACaQNativeLoader.install(manifestModules, in: encoder)
        eval(encoder)
        let manifest = MACaQNativeLoader.Manifest(version: 1, alpha: 0.75, modules: manifestModules)
        let teJSON: [String: Any] = [
            "model_type": "qwen3_vl",
            "text_config": [
                "vocab_size": teCfg.vocabSize,
                "hidden_size": teCfg.hiddenSize,
                "intermediate_size": teCfg.intermediateSize,
                "num_hidden_layers": teCfg.numHiddenLayers,
                "num_attention_heads": teCfg.numAttentionHeads,
                "num_key_value_heads": teCfg.numKeyValueHeads,
                "head_dim": teCfg.headDim,
                "rms_norm_eps": 1e-6,
                "rope_parameters": ["rope_theta": 5_000_000.0],
            ],
            MACaQNativeLoader.configKey: try JSONSerialization.jsonObject(with: JSONEncoder().encode(manifest)),
        ]
        try RealWeightImageFixture.writeJSON(teJSON, to: teDir.appending(component: "config.json"))
        var teArrays = Dictionary(uniqueKeysWithValues: encoder.parameters().flattened())
        teArrays["rotary_emb.inv_freq"] = MLXArray.zeros([8], dtype: .float32)
        try MLX.save(arrays: teArrays, metadata: ["format": "mlx"], url: teDir.appending(component: "0.safetensors"))
        return (root, encoder)
    }
}

extension Ideogram46TestFixtures {
    static func real1370TensorTopology() -> CheckpointTopology {
        var specs: [(String, [Int], String)] = [
            ("embed_image_indicator.weight", [2, 4608], "BF16"),
            ("reference_latent_indicator.weight", [2, 4608], "BF16"),
            ("llm_cond_norm.weight", [53248], "BF16"),
            ("rotary_emb.inv_freq", [128], "F32"),
        ]
        for (name, outF, inF) in [
            ("adaln_proj", 512, 4608), ("final_layer.adaln_modulation", 4608, 512), ("final_layer.linear", 128, 4608),
            ("input_proj", 4608, 128), ("llm_cond_proj", 4608, 53248), ("ref_latent_proj", 4608, 512),
            ("t_embedding.mlp_in", 4608, 4608), ("t_embedding.mlp_out", 4608, 4608),
        ] {
            specs.append(("\(name).weight", [outF, inF / 8], "U32"))
            specs.append(("\(name).scales", [outF, inF / 64], "BF16"))
            specs.append(("\(name).biases", [outF, inF / 64], "BF16"))
            specs.append(("\(name).pre_scale", [inF], "BF16"))
            specs.append(("\(name).bias", [outF], "BF16"))
        }
        for idx in 0 ..< 34 {
            appendLayerSpecs(layerIndex: idx, into: &specs)
        }
        let descriptors = specs.enumerated().map { idx, item in
            TensorDescriptor(name: item.0, shape: item.1, dtype: item.2, byteOffset: Int64(idx * 64), byteLength: 64, shardID: "0.safetensors")
        }
        var layers: [Int: [TensorDescriptor]] = [:]
        var aux: [TensorDescriptor] = []
        for d in descriptors {
            let parts = d.normalizedPath.split(separator: ".")
            if parts.count >= 2, parts[0] == "layers", let idx = Int(parts[1]) {
                layers[idx, default: []].append(d)
            } else {
                aux.append(d)
            }
        }
        let cfg = ConfigSnapshot(rawFields: [
            "model_type": .string("ideogram_4_6"),
            "num_layers": .int(34),
            "num_attention_heads": .int(18),
            "attention_head_dim": .int(256),
            "intermediate_size": .int(12288),
            "mrope_section": .array([.int(24), .int(20), .int(20)]),
            "rope_theta": .int(5_000_000),
            "norm_eps": .double(1e-5),
            "macaq_quantization": .object(["alpha": .double(0.75)]),
        ])
        let quant = TensorTopologyScanner.detectQuantization(tensors: descriptors, config: cfg)
        return CheckpointTopology(
            summary: CheckpointTopology.SourceSummary(
                sourcePath: "/synthetic/ideogram-4.6-dev-macaq",
                shardNames: ["0.safetensors", "1.safetensors", "2.safetensors"],
                totalFileBytes: 4_870_000_000,
                tensorCount: descriptors.count,
                metadata: [:]
            ),
            partitions: CheckpointTopology.Partitions(layers: layers, embeddingsAndHeads: [], multimodalTowers: [], auxiliaryBuffers: aux),
            quantization: quant,
            config: cfg
        )
    }

    private static func appendLayerSpecs(layerIndex idx: Int, into specs: inout [(String, [Int], String)]) {
        let p = "layers.\(idx)"
        specs.append(("\(p).adaln_modulation.weight", [18432, 64], "U32"))
        specs.append(("\(p).adaln_modulation.scales", [18432, 8], "BF16"))
        specs.append(("\(p).adaln_modulation.biases", [18432, 8], "BF16"))
        specs.append(("\(p).adaln_modulation.pre_scale", [512], "BF16"))
        specs.append(("\(p).adaln_modulation.bias", [18432], "BF16"))
        for norm in ["attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"] {
            specs.append(("\(p).\(norm).weight", [4608], "BF16"))
        }
        for qk in ["attention.norm_q", "attention.norm_k"] {
            specs.append(("\(p).\(qk).weight", [256], "BF16"))
        }
        for attn in ["attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0"] {
            specs.append(("\(p).\(attn).weight", [4608, 576], "U32"))
            specs.append(("\(p).\(attn).scales", [4608, 72], "BF16"))
            specs.append(("\(p).\(attn).biases", [4608, 72], "BF16"))
            specs.append(("\(p).\(attn).pre_scale", [4608], "BF16"))
        }
        for (mlp, outF, inF) in [("feed_forward.w1", 12288, 4608), ("feed_forward.w2", 4608, 12288), ("feed_forward.w3", 12288, 4608)] {
            specs.append(("\(p).\(mlp).weight", [outF, inF / 8], "U32"))
            specs.append(("\(p).\(mlp).scales", [outF, inF / 64], "BF16"))
            specs.append(("\(p).\(mlp).biases", [outF, inF / 64], "BF16"))
            specs.append(("\(p).\(mlp).pre_scale", [inF], "BF16"))
        }
    }
}

private enum Ideogram46ReferenceMath {
    private struct LayerContext {
        let p: [String: MLXArray]
        let cfg: Ideogram46Configuration
        let rope: (cos: MLXArray, sin: MLXArray)
        let adaln: MLXArray
    }

    static func predictVelocity(
        model: Ideogram46Model,
        config: Ideogram46Configuration,
        req: Ideogram46ForwardRequest
    ) -> MLXArray {
        let p = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let dtype = p["embed_image_indicator.weight"]!.dtype
        let txtFlag = p["embed_image_indicator.weight"]![0 ..< 1].expandedDimensions(axis: 0)
        let imgFlag = p["embed_image_indicator.weight"]![1 ..< 2].expandedDimensions(axis: 0)
        let refOff = p["reference_latent_indicator.weight"]![0 ..< 1].expandedDimensions(axis: 0)
        let refOn = p["reference_latent_indicator.weight"]![1 ..< 2].expandedDimensions(axis: 0)
        let txtNorm = MLXFast.rmsNorm(req.textFeatures.asType(dtype), weight: p["llm_cond_norm.weight"]!, eps: 1e-6)
        let txtH = linear(txtNorm, weight: p["llm_cond_proj.weight"]!, bias: p["llm_cond_proj.bias"]!) + txtFlag + refOff
        let imgH = linear(req.hiddenStates.asType(dtype), weight: p["input_proj.weight"]!, bias: p["input_proj.bias"]!) + imgFlag + refOff
        var seq: MLXArray
        let refLen: Int
        if let ref = req.referenceLatents {
            let refH = linear(ref.asType(dtype), weight: p["ref_latent_proj.weight"]!, bias: p["ref_latent_proj.bias"]!) + txtFlag + refOn
            refLen = refH.dim(1)
            seq = concatenated([txtH, refH, imgH], axis: 1)
        } else {
            refLen = 0
            seq = concatenated([txtH, imgH], axis: 1)
        }
        let sinT = Ideogram46RoPE.timestepSinusoidal(req.timestep, dim: config.hiddenSize, dtype: dtype)
        let t1 = MLXNN.silu(linear(sinT, weight: p["t_embedding.mlp_in.weight"]!, bias: p["t_embedding.mlp_in.bias"]!))
        let t2 = linear(t1, weight: p["t_embedding.mlp_out.weight"]!, bias: p["t_embedding.mlp_out.bias"]!)
        let adaln = MLXNN.silu(linear(t2, weight: p["adaln_proj.weight"]!, bias: p["adaln_proj.bias"]!))
        let rope = Ideogram46RoPE.buildFrequencies(
            layout: .init(textLen: txtH.dim(1), gridH: req.gridHeight, gridW: req.gridWidth, refLen: refLen, refGrids: req.referenceGrids),
            headDim: config.attentionHeadDim, mropeSection: config.mropeSection, theta: config.ropeTheta
        )
        let ctx = LayerContext(p: p, cfg: config, rope: rope, adaln: adaln)
        for idx in 0 ..< config.numLayers {
            seq = forwardLayer(idx: idx, x: seq, ctx: ctx)
        }
        let imgStart = txtH.dim(1) + refLen
        let imgOut = seq[0..., imgStart ..< (imgStart + imgH.dim(1)), 0...]
        let finalScale = (1.0 + linear(MLXNN.silu(adaln), weight: p["final_layer.adaln_modulation.weight"]!, bias: p["final_layer.adaln_modulation.bias"]!)).expandedDimensions(axis: 1)
        let normOut = MLXFast.layerNorm(imgOut.asType(.float32), weight: nil, bias: nil, eps: 1e-6).asType(imgOut.dtype) * finalScale
        return linear(normOut, weight: p["final_layer.linear.weight"]!, bias: p["final_layer.linear.bias"]!)
    }

    private static func forwardLayer(idx: Int, x: MLXArray, ctx: LayerContext) -> MLXArray {
        let lp = "layers.\(idx)"
        let (p, cfg, rope, adaln) = (ctx.p, ctx.cfg, ctx.rope, ctx.adaln)
        let chunks = linear(adaln, weight: p["\(lp).adaln_modulation.weight"]!, bias: p["\(lp).adaln_modulation.bias"]!)
            .expandedDimensions(axis: 1).split(parts: 4, axis: -1)
        let attnIn = MLXFast.rmsNorm(x, weight: p["\(lp).attention_norm1.weight"]!, eps: cfg.normEps) * (1.0 + chunks[0])
        let b = x.dim(0), n = x.dim(1), h = cfg.numAttentionHeads, hd = cfg.attentionHeadDim
        let q = Ideogram46RoPE.apply(
            MLXFast.rmsNorm(linear(attnIn, weight: p["\(lp).attention.to_q.weight"]!, bias: nil).reshaped(b, n, h, hd).transposed(0, 2, 1, 3), weight: p["\(lp).attention.norm_q.weight"]!, eps: cfg.normEps),
            cos: rope.cos, sin: rope.sin
        )
        let k = Ideogram46RoPE.apply(
            MLXFast.rmsNorm(linear(attnIn, weight: p["\(lp).attention.to_k.weight"]!, bias: nil).reshaped(b, n, h, hd).transposed(0, 2, 1, 3), weight: p["\(lp).attention.norm_k.weight"]!, eps: cfg.normEps),
            cos: rope.cos, sin: rope.sin
        )
        let v = linear(attnIn, weight: p["\(lp).attention.to_v.weight"]!, bias: nil).reshaped(b, n, h, hd).transposed(0, 2, 1, 3)
        let attnOut = linear(
            MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1.0 / Float(hd).squareRoot(), mask: .none)
                .transposed(0, 2, 1, 3).reshaped(b, n, h * hd),
            weight: p["\(lp).attention.to_out.0.weight"]!, bias: nil
        )
        let h1 = x + tanh(chunks[1]) * MLXFast.rmsNorm(attnOut, weight: p["\(lp).attention_norm2.weight"]!, eps: cfg.normEps)
        let ffnIn = MLXFast.rmsNorm(h1, weight: p["\(lp).ffn_norm1.weight"]!, eps: cfg.normEps) * (1.0 + chunks[2])
        let gate = MLXNN.silu(linear(ffnIn, weight: p["\(lp).feed_forward.w1.weight"]!, bias: nil))
        let up = linear(ffnIn, weight: p["\(lp).feed_forward.w3.weight"]!, bias: nil)
        let ffnOut = linear(gate * up, weight: p["\(lp).feed_forward.w2.weight"]!, bias: nil)
        return h1 + tanh(chunks[3]) * MLXFast.rmsNorm(ffnOut, weight: p["\(lp).ffn_norm2.weight"]!, eps: cfg.normEps)
    }

    private static func linear(_ x: MLXArray, weight: MLXArray, bias: MLXArray?) -> MLXArray {
        let y = matmul(x, weight.T)
        return bias.map { y + $0 } ?? y
    }
}
