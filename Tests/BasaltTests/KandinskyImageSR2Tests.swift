import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("KandinskyImageSR2")
struct KandinskyImageSR2Tests {
    @Test("Configuration defaults timestep helpers and validation guards")
    func configurationAndTimesteps() throws {
        let cfg = KandinskyImageSR2Configuration()
        #expect(cfg.modelType == "kandinsky_image_sr_2")
        #expect(cfg.bakedTimesteps.count == 26)
        #expect(cfg.headDim == 128)
        #expect(cfg.numAttentionHeads == 20)
        #expect(cfg.defaultTimestep(for: 2) == 0.15)
        #expect(cfg.defaultTimestep(for: 4) == 0.244)
        #expect(try cfg.validated().numVisualBlocks == 50)

        var badBlocks = cfg
        badBlocks.numVisualBlocks = 0
        #expect(throws: BasaltError.self) { _ = try badBlocks.validated() }

        var badBaked = cfg
        badBaked.bakedTimesteps = []
        #expect(throws: BasaltError.self) { _ = try badBaked.validated() }

        let detected = ImageModelDescriptor.detect(identifier: "kandinskylab/Kandinsky-ImageSR-2.0")
        #expect(detected.family == .kandinskyImageSR2)
    }

    @Test("Sanitizer filters VAE, buffers, out-of-range blocks, and modulation mode keys")
    func sanitizerBehavior() {
        let cfgBaked = KandinskySR2TestFixtures.tinyConfig(baked: true, visualCond: false)
        let raw: [String: MLXArray] = [
            "transformer.time_embed_table": MLXArray.zeros([3, 16]),
            "model.visual_embeddings.in_layer.weight": MLXArray.zeros([32, 16]),
            "visual_transformer_blocks.0.visual_modulation_table": MLXArray.zeros([3, 192]),
            "visual_transformer_blocks.0.visual_modulation.out_layer.weight": MLXArray.zeros([288, 16]),
            "visual_transformer_blocks.2.self_attention.to_query.weight": MLXArray.zeros([32, 32]),
            "vae.encoder.conv_in.weight": MLXArray.zeros([16, 3, 3, 3]),
            "visual_rope_embeddings.freqs": MLXArray.zeros([16]),
            "rope.inv_freq": MLXArray.zeros([8]),
        ]
        let bakedOut = KandinskyImageSR2Checkpoint.sanitize(raw, config: cfgBaked)
        #expect(bakedOut["time_embed_table"] != nil)
        #expect(bakedOut["visual_embeddings.in_layer.weight"] != nil)
        #expect(bakedOut["visual_transformer_blocks.0.visual_modulation_table"] != nil)
        #expect(bakedOut["visual_transformer_blocks.0.visual_modulation.out_layer.weight"] == nil)
        #expect(bakedOut["visual_transformer_blocks.2.self_attention.to_query.weight"] == nil)
        #expect(bakedOut["vae.encoder.conv_in.weight"] == nil)
        #expect(bakedOut["visual_rope_embeddings.freqs"] == nil)
        #expect(bakedOut["rope.inv_freq"] == nil)

        let cfgUnbaked = KandinskySR2TestFixtures.tinyConfig(baked: false, visualCond: false)
        let unbakedOut = KandinskyImageSR2Checkpoint.sanitize(raw, config: cfgUnbaked)
        #expect(unbakedOut["visual_transformer_blocks.0.visual_modulation_table"] == nil)
        #expect(unbakedOut["visual_transformer_blocks.0.visual_modulation.out_layer.weight"] != nil)
    }

    @Test("Baked and unbaked forward and superResolveLatents match independent reference math")
    func forwardReferenceParity() throws {
        try verifyParity(baked: true, visualCond: false)
        try verifyParity(baked: false, visualCond: true)
    }

    private func verifyParity(baked: Bool, visualCond: Bool) throws {
        let cfg = KandinskySR2TestFixtures.tinyConfig(baked: baked, visualCond: visualCond)
        let model = withRandomState(MLXRandom.RandomState(seed: 12592)) { KandinskyImageSR2Model(cfg) }
        let lq = MLXArray(Array(0 ..< 64).map { Float($0) * 0.02 - 0.5 }).reshaped(1, 4, 4, 4)
        let actualCorrected = try model.superResolveLatents(lq: lq, timestep: 0.15).asType(.float32)

        let lq5 = lq.expandedDimensions(axis: 1)
        let mask = MLXArray.ones([1, 1, 4, 4, 1], dtype: .float32)
        let refInput = visualCond ? concatenated([lq5, lq5, mask], axis: -1) : lq5
        let refPred = KandinskySR2ReferenceMath.predict(model: model, config: cfg, hiddenStates5D: refInput, timestepIndex: 1)
        let refCorrected = (lq5 - 0.15 * refPred).squeezed(axis: 1)
        eval(actualCorrected, refCorrected)
        #expect(Float(max(abs(actualCorrected - refCorrected)).item(Float.self)) < 1e-4)

        #expect(throws: BasaltError.self) { _ = try model.resolveTimestepIndex(0.99) }
        #expect(throws: BasaltError.self) { _ = try model.resolveTimestep(upscaleFactor: 2, oneStepT: 0.15, creativity: 3) }
        let resolved = try model.resolveTimestep(upscaleFactor: 4, creativity: 4)
        #expect(abs(resolved.timestep - 0.244) < 1e-5)
    }

    @Test("Tiler positions boundary window and padding invariants")
    func tilingUtilities() {
        let positions = KandinskyImageSR2Tiler.tilePositions(length: 20, tile: 8, stride: 6)
        #expect(positions == [0, 6, 12])
        let win = KandinskyImageSR2Tiler.boundaryAwareWindow(
            height: 8, width: 8,
            edges: SeedVR2TileBlender.TileEdgeMask(top: true, bottom: false, left: true, right: false)
        )
        eval(win)
        #expect(win.shape == [1, 8, 8, 1])
        #expect(abs(win[0, 0, 0, 0].item(Float.self) - 1.0) < 1e-5)

        let small = MLXArray.ones([1, 4, 6, 3], dtype: .float32)
        let padded = KandinskyImageSR2Tiler.padToMinTile(small, tile: 8)
        #expect(padded.origH == 4 && padded.origW == 6)
        #expect(padded.padded.shape == [1, 8, 8, 3])
    }

    @Test("Strict loading, synthesizer, engine container, UniversalSourceReader, and Introspector")
    func strictLoadAndPlatformIntegration() async throws {
        let dir = try KandinskySR2TestFixtures.writeTinyDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        #expect(KandinskyImageSR2Loader.isKandinskySR2Directory(dir))
        let cfg = try KandinskyImageSR2Configuration.load(from: dir)
        let (model, report) = try KandinskyImageSR2Loader.loadTransformer(directory: dir, config: cfg)
        #expect(report.loadedParameterCount == report.modelParameterCount)
        #expect(report.loadedParameterCount > 0)
        #expect(model(MLXArray([Int32(1), Int32(2)]).reshaped(1, 2), cache: nil).shape == [1, 2, cfg.outVisualDim])

        let container = try await KandinskyImageSR2Loader.loadContainer(from: dir)
        #expect(container != nil)
        await KandinskyImageSR2Model.registerAliases()
        #expect(DiTBlockQuantizer.isDiTCheckpoint(dir))

        let synth = try await ImageSynthesizerLoader.load(identifier: "kandinskylab/Kandinsky-ImageSR-2.0", directory: dir)
        #expect((synth as? KandinskyImageSR2Synthesizer) != nil)
        let probe = try await ImageSynthesizerLoader.probeImageSynthesizer(synth)
        #expect(!probe.imageData.isEmpty)

        let detected = try UniversalSourceReader.detect(at: dir)
        #expect(detected.format == "dense:bf16" || detected.format == "dense:f32")
        let outDir = dir.appending(component: "dense_export")
        let summary = try await UniversalSourceReader.exportCanonicalDense(from: dir, to: outDir, dtype: .bfloat16)
        #expect(summary.outputTensors == report.modelParameterCount)

        let topology = try TensorTopologyScanner().scan(directory: dir)
        let spec = try ArchitectureIntrospector().validateFailClosed(topology)
        #expect(spec.outcome.unmappedTensors.isEmpty)
        #expect(spec.backbone.dimensions.dModel == cfg.modelDim)
        #expect(ModelCapabilities.of(modelType: "kandinsky_image_sr_2")?.verified.isEmpty == true)
        let hf = HFReadinessClassifier.classify(
            entry: HFRepoSnapshotEntry(
                id: "kandinskylab/Kandinsky-ImageSR-2.0",
                metadata: HFRepoMetadata(modelType: "kandinsky_image_sr_2", tags: ["safetensors"])
            )
        )
        #expect(hf == .go)

        try Data(#"{"_class_name":"KandinskyImageSRPipeline","transformer":["diffusers","KandinskyImageSRBakedTransformer3DModel"]}"#.utf8)
            .write(to: dir.appending(component: "model_index.json"))
        let engine = MLXInferenceEngine()
        try await engine.load(modelPath: dir.path)
        #expect(await engine.isLoaded)
        await engine.unloadCurrentModel()
    }
}

extension KandinskyImageSR2Tests {
    @Test("Diffusers split transformer and VAE checkpoints load strictly with NCHW Conv2d transposition")
    func diffusersSplitVAELoadAndUpscale() async throws {
        let fixture = try KandinskySR2TestFixtures.writeDiffusersWithVAE()
        defer { try? FileManager.default.removeItem(at: fixture.dir) }

        let synth = try KandinskyImageSR2Synthesizer(
            directory: fixture.dir,
            identifier: "kandinskylab/Kandinsky-ImageSR-2.0"
        )
        #expect(synth.strictLoadReport?.zeroRandomParameters == true)
        let vaeReport = try #require(synth.vaeStrictLoadReport)
        #expect(vaeReport.zeroRandomParameters == true)
        #expect(vaeReport.loadedParameterCount == fixture.expectedVAECount)
        #expect(vaeReport.transposedConv2dCount == fixture.expectedConv4DCount)

        let (pixels, shape) = try await synth.upscalePixels(
            Array(repeating: Float(0.5), count: 8 * 8 * 3),
            shape: [8, 8, 3],
            scaleFactor: 2
        )
        #expect(shape == [16, 16, 3])
        #expect(pixels.count == 16 * 16 * 3)
        let allFinite = pixels.allSatisfy { $0.isFinite }
        #expect(allFinite)
    }

    @Test("Unified checkpoint with transformer and vae-prefixed tensors loads strictly and generates")
    func unifiedCheckpointVAELoadAndGenerate() async throws {
        let fixture = try KandinskySR2TestFixtures.writeUnifiedCheckpoint()
        defer { try? FileManager.default.removeItem(at: fixture.dir) }

        let synth = try KandinskyImageSR2Synthesizer(
            directory: fixture.dir,
            identifier: "kandinskylab/Kandinsky-ImageSR-2.0"
        )
        #expect(synth.strictLoadReport?.zeroRandomParameters == true)
        let vaeReport = try #require(synth.vaeStrictLoadReport)
        #expect(vaeReport.zeroRandomParameters == true)
        #expect(vaeReport.loadedParameterCount == fixture.expectedVAECount)
        #expect(vaeReport.transposedConv2dCount == fixture.expectedConv4DCount)

        let probe = try await ImageSynthesizerLoader.probeImageSynthesizer(synth)
        #expect(!probe.imageData.isEmpty)
        #expect(probe.dimensions.width > 0 && probe.dimensions.height > 0)
    }

    @Test("VAE sanitizer handles OHWI unified shards and rejects duplicates, mixed layouts, and extra VAE keys")
    func vaeSanitizerEdgeCases() throws {
        let vae = withRandomState(MLXRandom.RandomState(seed: 12593)) {
            DiffusionAutoencoderKL(KandinskySR2TestFixtures.tinyVAEConfig())
        }
        let expected = Dictionary(uniqueKeysWithValues: vae.parameters().flattened())
        var unifiedOHWI: [String: MLXArray] = [
            "out_layer.out_layer.weight": MLXArray.zeros([16, 32]),
            "out_layer.modulation.out_layer.bias": MLXArray.zeros([64]),
            "time_embed_table": MLXArray.zeros([3, 16]),
            "vae.step": MLXArray(Int32(0)),
        ]
        for (key, value) in expected {
            unifiedOHWI["vae.\(key)"] = value
        }
        let clean = try KandinskyImageSR2Checkpoint.sanitizeVAE(unifiedOHWI, expected: expected)
        #expect(clean.mapped.count == expected.count)
        #expect(clean.transposedConv2dCount == 0)

        let emptyPrefixed = try KandinskyImageSR2Checkpoint.sanitizeVAE(
            ["time_embed_table": MLXArray.zeros([3, 16])],
            expected: expected,
            requireVAEPrefix: true
        )
        #expect(emptyPrefixed.mapped.isEmpty)

        var duplicateWeights = unifiedOHWI
        duplicateWeights["vae.decoder.conv_in.weight"] = expected["dec_conv_in.weight"]!
        #expect(throws: BasaltError.self) {
            _ = try KandinskyImageSR2Checkpoint.sanitizeVAE(duplicateWeights, expected: expected)
        }

        var mixedLayout = unifiedOHWI
        mixedLayout["vae.dec_conv_in.weight"] = expected["dec_conv_in.weight"]!.transposed(0, 3, 1, 2)
        #expect(throws: BasaltError.self) {
            _ = try KandinskyImageSR2Checkpoint.sanitizeVAE(mixedLayout, expected: expected)
        }

        let dir = FileManager.default.temporaryDirectory.appending(component: "kandinsky-sr2-badvae-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var extraVAE = unifiedOHWI
        extraVAE["vae.unexpected_extra.weight"] = MLXArray.zeros([4])
        try MLX.save(arrays: extraVAE, url: dir.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try KandinskyImageSR2Loader.loadVAEIfPresent(
                directory: dir,
                vaeDir: dir.appending(component: "vae"),
                into: vae
            )
        }
    }
}

private enum KandinskySR2ReferenceMath {
    private struct BlockContext {
        let timestepIndex: Int
        let timeEmbed: MLXArray
        let params: [String: MLXArray]
        let rope: (cos: MLXArray, sin: MLXArray)
        let config: KandinskyImageSR2Configuration
    }

    static func predict(
        model: KandinskyImageSR2Model,
        config: KandinskyImageSR2Configuration,
        hiddenStates5D: MLXArray,
        timestepIndex: Int
    ) -> MLXArray {
        let params = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let (b, t, h, w, c) = (hiddenStates5D.dim(0), hiddenStates5D.dim(1), hiddenStates5D.dim(2), hiddenStates5D.dim(3), hiddenStates5D.dim(4))
        let (pt, ph, pw) = (config.patchSize[0], config.patchSize[1], config.patchSize[2])
        let patched = hiddenStates5D.asType(.float32)
            .reshaped(b, t / pt, pt, h / ph, ph, w / pw, pw, c)
            .transposed(0, 1, 3, 5, 2, 4, 6, 7)
            .reshaped(b, t / pt, h / ph, w / pw, pt * ph * pw * c)
        var tokens = affine(patched, weight: params["visual_embeddings.in_layer.weight"]!, bias: params["visual_embeddings.in_layer.bias"]!)
            .reshaped(b, (t / pt) * (h / ph) * (w / pw), config.modelDim)
        let timeEmbed = params["time_embed_table"]![timestepIndex].asType(.float32).reshaped(1, config.timeDim)
        let rope = Kandinsky5RoPE3D.frequencies(
            duration: t / pt, height: h / ph, width: w / pw, axesDims: config.axesDims, scaleFactor: config.scaleFactor
        )
        let ctx = BlockContext(timestepIndex: timestepIndex, timeEmbed: timeEmbed, params: params, rope: rope, config: config)
        for idx in 0 ..< config.numVisualBlocks {
            tokens = runBlock(tokens, idx: idx, ctx: ctx)
        }
        let unflat = tokens.reshaped(b, t / pt, h / ph, w / pw, config.modelDim)
        let outMod = affine(MLXNN.silu(timeEmbed), weight: params["out_layer.modulation.out_layer.weight"]!, bias: params["out_layer.modulation.out_layer.bias"]!)
            .reshaped(1, 1, 1, 1, 2 * config.modelDim)
            .split(parts: 2, axis: -1)
        let normed = layerNorm(unflat, eps: 1e-5) * (outMod[1] + 1.0) + outMod[0]
        let proj = affine(normed, weight: params["out_layer.out_layer.weight"]!, bias: params["out_layer.out_layer.bias"]!)
        return proj.reshaped(b, t / pt, h / ph, w / pw, pt, ph, pw, config.outVisualDim)
            .transposed(0, 1, 4, 2, 5, 3, 6, 7)
            .reshaped(b, t, h, w, config.outVisualDim)
    }

    private static func runBlock(_ x: MLXArray, idx: Int, ctx: BlockContext) -> MLXArray {
        let prefix = "visual_transformer_blocks.\(idx)"
        let (attnMod, ffMod) = resolveBlockModulation(prefix: prefix, ctx: ctx)
        let aParts = attnMod.split(parts: 3, axis: -1)
        let mod1 = layerNorm(x, eps: 1e-5) * (aParts[1] + 1.0) + aParts[0]
        let attnOut = runSelfAttention(mod1, prefix: prefix, ctx: ctx)
        let xattnBias = ctx.params["\(prefix).xattn_bias_table"]![ctx.timestepIndex].asType(.float32).reshaped(1, 1, ctx.config.modelDim)
        let res = x + aParts[2] * attnOut + xattnBias

        let fParts = ffMod.split(parts: 3, axis: -1)
        let mod2 = layerNorm(res, eps: 1e-5) * (fParts[1] + 1.0) + fParts[0]
        let ffIn = MLXNN.gelu(matmul(mod2, ctx.params["\(prefix).feed_forward.in_layer.weight"]!.asType(.float32).transposed(1, 0)))
        let ffOut = matmul(ffIn, ctx.params["\(prefix).feed_forward.out_layer.weight"]!.asType(.float32).transposed(1, 0))
        return res + fParts[2] * ffOut
    }

    private static func resolveBlockModulation(prefix: String, ctx: BlockContext) -> (MLXArray, MLXArray) {
        if ctx.config.bakedVisualModulation {
            let row = ctx.params["\(prefix).visual_modulation_table"]![ctx.timestepIndex].asType(.float32).reshaped(1, 1, 6 * ctx.config.modelDim)
            let split = row.split(parts: 2, axis: -1)
            return (split[0], split[1])
        }
        let mod = affine(
            MLXNN.silu(ctx.timeEmbed),
            weight: ctx.params["\(prefix).visual_modulation.out_layer.weight"]!,
            bias: ctx.params["\(prefix).visual_modulation.out_layer.bias"]!
        ).expandedDimensions(axis: 1).split(parts: 3, axis: -1)
        return (mod[0], mod[2])
    }

    private static func runSelfAttention(_ mod1: MLXArray, prefix: String, ctx: BlockContext) -> MLXArray {
        let b = mod1.dim(0)
        let s = mod1.dim(1)
        let heads = ctx.config.numAttentionHeads
        let hd = ctx.config.headDim
        let q = Kandinsky5RoPE3D.apply(
            rmsNorm(affine(mod1, weight: ctx.params["\(prefix).self_attention.to_query.weight"]!, bias: ctx.params["\(prefix).self_attention.to_query.bias"]!).reshaped(b, s, heads, hd).transposed(0, 2, 1, 3), weight: ctx.params["\(prefix).self_attention.query_norm.weight"]!, eps: 1e-6),
            cos: ctx.rope.cos, sin: ctx.rope.sin
        )
        let k = Kandinsky5RoPE3D.apply(
            rmsNorm(affine(mod1, weight: ctx.params["\(prefix).self_attention.to_key.weight"]!, bias: ctx.params["\(prefix).self_attention.to_key.bias"]!).reshaped(b, s, heads, hd).transposed(0, 2, 1, 3), weight: ctx.params["\(prefix).self_attention.key_norm.weight"]!, eps: 1e-6),
            cos: ctx.rope.cos, sin: ctx.rope.sin
        )
        let v = affine(mod1, weight: ctx.params["\(prefix).self_attention.to_value.weight"]!, bias: ctx.params["\(prefix).self_attention.to_value.bias"]!).reshaped(b, s, heads, hd).transposed(0, 2, 1, 3)
        let scores = softmax(matmul(q, k.transposed(0, 1, 3, 2)) / Float(hd).squareRoot(), axis: -1)
        return affine(matmul(scores, v).transposed(0, 2, 1, 3).reshaped(b, s, heads * hd), weight: ctx.params["\(prefix).self_attention.out_layer.weight"]!, bias: ctx.params["\(prefix).self_attention.out_layer.bias"]!)
    }

    private static func affine(_ x: MLXArray, weight: MLXArray, bias: MLXArray) -> MLXArray {
        matmul(x, weight.asType(.float32).transposed(1, 0)) + bias.asType(.float32)
    }

    private static func layerNorm(_ x: MLXArray, eps: Float) -> MLXArray {
        let m = mean(x, axis: -1, keepDims: true)
        let centered = x - m
        let v = mean(centered * centered, axis: -1, keepDims: true)
        return centered / sqrt(v + eps)
    }

    private static func rmsNorm(_ x: MLXArray, weight: MLXArray, eps: Float) -> MLXArray {
        let v = mean(x * x, axis: -1, keepDims: true)
        return (x / sqrt(v + eps)) * weight.asType(.float32)
    }
}

private enum KandinskySR2TestFixtures {
    static func tinyConfig(baked: Bool, visualCond: Bool) -> KandinskyImageSR2Configuration {
        KandinskyImageSR2Configuration {
            $0.inVisualDim = 4
            $0.outVisualDim = 4
            $0.timeDim = 16
            $0.patchSize = [1, 2, 2]
            $0.modelDim = 32
            $0.ffDim = 64
            $0.numVisualBlocks = 2
            $0.axesDims = [4, 6, 6]
            $0.bakedVisualModulation = baked
            $0.visualCond = visualCond
            $0.bakedTimesteps = [0.05, 0.15, 0.244]
            $0.upscaleFactors = [1, 2, 4]
            $0.oneStepTByFactor = ["1": 0.05, "2": 0.15, "4": 0.244]
            $0.tileSize = 16
            $0.overlap = 0.25
        }
    }

    static func writeTinyDirectory() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appending(component: "kandinsky-sr2-\(UUID().uuidString)")
        let tfDir = root.appending(component: "transformer")
        let vaeDir = root.appending(component: "vae")
        try FileManager.default.createDirectory(at: tfDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: vaeDir, withIntermediateDirectories: true)
        let cfg = tinyConfig(baked: true, visualCond: false)
        try JSONEncoder().encode(cfg).write(to: tfDir.appending(component: "config.json"))
        let model = withRandomState(MLXRandom.RandomState(seed: 12592)) { KandinskyImageSR2Model(cfg) }
        let params = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let keys = Array(params.keys.sorted())
        let mid = keys.count / 2
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: keys[..<mid].map { ($0, params[$0]!) }), url: tfDir.appending(component: "diffusion_pytorch_model-00001-of-00002.safetensors"))
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: keys[mid...].map { ($0, params[$0]!) }), url: tfDir.appending(component: "diffusion_pytorch_model-00002-of-00002.safetensors"))
        var weightMap: [String: String] = [:]
        for k in keys[..<mid] { weightMap[k] = "diffusion_pytorch_model-00001-of-00002.safetensors" }
        for k in keys[mid...] { weightMap[k] = "diffusion_pytorch_model-00002-of-00002.safetensors" }
        try JSONSerialization.data(withJSONObject: ["weight_map": weightMap], options: [.sortedKeys])
            .write(to: tfDir.appending(component: "diffusion_pytorch_model.safetensors.index.json"))
        let vaeJSON = Data(#"{"in_channels":3,"out_channels":3,"latent_channels":4,"block_out_channels":[16,16,16,16],"layers_per_block":1,"norm_num_groups":4,"double_z":true,"scaling_factor":0.3611,"shift_factor":0.1159}"#.utf8)
        try vaeJSON.write(to: vaeDir.appending(component: "config.json"))
        return root
    }

    static func tinyVAEConfig() -> DiffusionVAEConfig {
        var cfg = DiffusionVAEConfig(
            inChannels: 3,
            outChannels: 3,
            latentChannels: 4,
            blockOutChannels: [16, 16, 16, 16],
            layersPerBlock: 1,
            normNumGroups: 4
        )
        cfg.doubleZ = true
        cfg.decoderLayersPerBlock = 2
        cfg.scalingFactor = 0.3611
        cfg.shiftFactor = 0.1159
        return cfg
    }

    static func writeDiffusersWithVAE() throws -> (dir: URL, expectedVAECount: Int, expectedConv4DCount: Int) {
        let root = try writeTinyDirectory()
        let vae = withRandomState(MLXRandom.RandomState(seed: 12593)) { DiffusionAutoencoderKL(tinyVAEConfig()) }
        let (diffusersTensors, conv4DCount) = exportDiffusersVAETensors(from: vae, prefix: "")
        try MLX.save(
            arrays: diffusersTensors,
            url: root.appending(path: "vae/diffusion_pytorch_model.safetensors")
        )
        return (root, diffusersTensors.count, conv4DCount)
    }

    static func writeUnifiedCheckpoint() throws -> (dir: URL, expectedVAECount: Int, expectedConv4DCount: Int) {
        let root = FileManager.default.temporaryDirectory.appending(component: "kandinsky-sr2-unified-\(UUID().uuidString)")
        let vaeDir = root.appending(component: "vae")
        try FileManager.default.createDirectory(at: vaeDir, withIntermediateDirectories: true)
        let cfg = tinyConfig(baked: true, visualCond: false)
        try JSONEncoder().encode(cfg).write(to: root.appending(component: "config.json"))
        let vaeJSON = Data(#"{"in_channels":3,"out_channels":3,"latent_channels":4,"block_out_channels":[16,16,16,16],"layers_per_block":1,"norm_num_groups":4,"double_z":true,"scaling_factor":0.3611,"shift_factor":0.1159}"#.utf8)
        try vaeJSON.write(to: vaeDir.appending(component: "config.json"))

        let model = withRandomState(MLXRandom.RandomState(seed: 12592)) { KandinskyImageSR2Model(cfg) }
        let vae = withRandomState(MLXRandom.RandomState(seed: 12593)) { DiffusionAutoencoderKL(tinyVAEConfig()) }
        var combined = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let (prefixedVAE, conv4DCount) = exportDiffusersVAETensors(from: vae, prefix: "vae.")
        for (key, value) in prefixedVAE {
            combined[key] = value
        }
        combined["initted"] = MLXArray(Int32(1))
        combined["vae.step"] = MLXArray(Int32(0))
        try MLX.save(arrays: combined, url: root.appending(component: "model.safetensors"))
        return (root, prefixedVAE.count, conv4DCount)
    }

    private static func exportDiffusersVAETensors(
        from vae: DiffusionAutoencoderKL,
        prefix: String
    ) -> (tensors: [String: MLXArray], conv4DCount: Int) {
        let params = Dictionary(uniqueKeysWithValues: vae.parameters().flattened())
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(params.count)
        var conv4DCount = 0
        for (mlxKey, tensor) in params {
            let diffKey = prefix + toDiffusersVAEKey(mlxKey)
            if mlxKey.hasSuffix(".weight") && tensor.ndim == 4 {
                out[diffKey] = tensor.transposed(0, 3, 1, 2).asType(.bfloat16)
                conv4DCount += 1
            } else {
                out[diffKey] = tensor.asType(.bfloat16)
            }
        }
        return (out, conv4DCount)
    }

    private static func toDiffusersVAEKey(_ mlxKey: String) -> String {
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
        var key = mlxKey
        for (from, to) in prefixMap where key.hasPrefix(from) {
            key = to + key.dropFirst(from.count)
            break
        }
        key = key.replacingOccurrences(of: ".downsample.", with: ".downsamplers.0.conv.")
        key = key.replacingOccurrences(of: ".upsample.", with: ".upsamplers.0.conv.")
        key = key.replacingOccurrences(of: ".to_out.", with: ".to_out.0.")
        return key
    }
}
