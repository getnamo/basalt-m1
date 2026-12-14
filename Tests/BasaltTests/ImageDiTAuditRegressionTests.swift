import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Image DiT Wave 9 audit regression tests (#824)", .serialized)
struct ImageDiTAuditRegressionTests {
    @Test("Shape-ambiguous Conv2d NCHW enc_conv_in matches MLX OHWI on vae.encode and rejects mixed layouts")
    func vaeEncodeMatchesPyTorchNCHWAndMLXOHWIAndRejectsMixedLayout() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "img-conv2d-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let ohwiDir = root.appending(component: "ohwi")
        let nchwDir = root.appending(component: "nchw")
        let mixedDir = root.appending(component: "mixed")

        let (cfg, _) = try RealWeightImageFixture.writeZImageFixture(in: ohwiDir, seed: 131, pytorchConvLayout: false)
        _ = try RealWeightImageFixture.writeZImageFixture(in: nchwDir, seed: 131, pytorchConvLayout: true)
        _ = try RealWeightImageFixture.writeZImageFixture(in: mixedDir, seed: 131, pytorchConvLayout: false)

        let mixedURL = mixedDir.appending(component: "model.safetensors")
        var mixedTensors = try MLX.loadArrays(url: mixedURL)
        let patchW = try #require(mixedTensors["patch_in.weight"])
        mixedTensors["patch_in.weight"] = patchW.transposed(0, 3, 1, 2)
        try MLX.save(arrays: mixedTensors, url: mixedURL)

        let modOHWI = S3DiTModule(config: cfg, useReasonAdapter: false, supportsNativeRGBA: false)
        let modNCHW = S3DiTModule(config: cfg, useReasonAdapter: false, supportsNativeRGBA: false)
        let rOHWI = try ImageStrictWeightLoader.loadStrict(directory: ohwiDir, into: modOHWI, vaeModule: modOHWI.vae, family: "z_image_turbo")
        let rNCHW = try ImageStrictWeightLoader.loadStrict(directory: nchwDir, into: modNCHW, vaeModule: modNCHW.vae, family: "z_image_turbo")
        #expect(rOHWI.transposedConv2dCount == 0 && rNCHW.transposedConv2dCount > 0)

        let probeImg = MLXRandom.uniform(low: 0.0, high: 1.0, [1, 32, 32, 3], key: MLXRandom.key(777))
        let latOHWI = modOHWI.vae.encode(probeImg)
        let latNCHW = modNCHW.vae.encode(probeImg)
        let maxDiff = max(abs(latOHWI - latNCHW))
        eval(maxDiff)
        #expect(maxDiff.item(Float.self) < 1e-5)

        var caught: BasaltError?
        do { _ = try S3DiTSynthesizer(directory: mixedDir, identifier: "Tongyi-MAI/Z-Image-Turbo") } catch { caught = error }
        RealWeightImageFixture.assertCorruptedError(caught, contains: "mixed Conv2d layouts")
    }

    @Test("T5 encoder uses unscaled attention (scale = 1.0) rather than 1/sqrt(headDim)")
    func t5EncoderUsesUnscaledAttention() throws {
        let cfg = T5TextEncoderConfig(
            vocabSize: 64,
            dModel: 64,
            dFF: 128,
            numLayers: 1,
            numHeads: 4,
            relativeAttentionNumBuckets: 8
        )
        let encoder = withRandomState(MLXRandom.RandomState(seed: 141)) {
            T5TextEncoderModule(cfg)
        }
        eval(encoder)
        let block = try #require(encoder.blocks.first)
        #expect(block.scale == 1.0)

        let tokenized = TokenizedPrompt(ids: [5, 11, 17, 1, 0, 0], attentionMask: [1, 1, 1, 1, 0, 0], eosIndex: 3)
        let actual = encoder.encodeSequence(tokenized)
        let x0 = encoder.shared(MLXArray(tokenized.ids).reshaped(1, 6))
        let n1 = block.attnNorm(x0)
        let q = block.qProj(n1).reshaped(1, 6, 4, 16).transposed(0, 2, 1, 3)
        let k = block.kProj(n1).reshaped(1, 6, 4, 16).transposed(0, 2, 1, 3)
        let v = block.vProj(n1).reshaped(1, 6, 4, 16).transposed(0, 2, 1, 3)
        let rel = try #require(block.computePositionBias(seqLen: 6))
        var pad = [Float](repeating: 0, count: 36)
        for r in 0 ..< 6 {
            for c in 0 ..< 6 where c != r && tokenized.attentionMask[c] <= 0 { pad[r * 6 + c] = -1e9 }
        }
        let bias = rel + MLXArray(pad, [1, 1, 6, 6])
        let unscaled = matmul(softmax(matmul(q, k.transposed(0, 1, 3, 2)) + bias, axis: -1), v)
            .transposed(0, 2, 1, 3).reshaped(1, 6, 64)
        let hUnscaled = x0 + block.oProj(unscaled)
        let ffnIn = block.ffNorm(hUnscaled)
        let expected = encoder.finalLayerNorm(hUnscaled + block.wo(geluApproximate(block.wi0(ffnIn)) * block.wi1(ffnIn)))
        let diff = max(abs(actual - expected))
        eval(diff)
        #expect(diff.item(Float.self) < 1e-4)
    }

    @Test("Qwen3TextEncoderConfig parses explicit head_dim for Qwen3-4B shapes and runs forward")
    func qwen3ExplicitHeadDimProducesExactShapes() throws {
        var bigCfg = ImageDiTConfig.tiny()
        bigCfg.applyComponentConfigs(
            rootJSON: nil,
            vaeJSON: nil,
            textEncoderJSON: [
                "model_type": "qwen3",
                "vocab_size": 151_936,
                "hidden_size": 2_560,
                "intermediate_size": 9_728,
                "num_hidden_layers": 36,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
            ],
            textEncoder2JSON: nil,
            schedulerJSON: nil,
            supportsNativeRGBA: false
        )
        #expect(bigCfg.qwen3Text.hiddenSize == 2_560)
        #expect(bigCfg.qwen3Text.headDim == 128)
        #expect(bigCfg.qwen3Text.resolvedHeadDim == 128)

        var tinyCfg = Qwen3TextEncoderConfig(
            vocabSize: 64,
            hiddenSize: 40,
            intermediateSize: 80,
            numHiddenLayers: 1,
            numAttentionHeads: 4,
            numKeyValueHeads: 2
        )
        tinyCfg.headDim = 16
        let mod = Qwen3TextEncoderModule(config: tinyCfg, outputDim: 48)
        let params = Dictionary(uniqueKeysWithValues: mod.parameters().flattened())
        #expect(params["layers.0.q_proj.weight"]?.shape == [64, 40])
        #expect(params["layers.0.k_proj.weight"]?.shape == [32, 40])
        #expect(params["layers.0.v_proj.weight"]?.shape == [32, 40])
        #expect(params["layers.0.o_proj.weight"]?.shape == [40, 64])
        #expect(params["layers.0.q_norm.weight"]?.shape == [16])
        #expect(params["layers.0.k_norm.weight"]?.shape == [16])
        let (toks, pooled) = mod.encode(TokenizedPrompt(ids: [1, 5, 9, 2], attentionMask: [1, 1, 1, 1], eosIndex: 3))
        eval(toks, pooled)
        #expect(toks.shape == [1, 4, 48] && pooled.shape == [1, 48])
    }
}

extension ImageDiTAuditRegressionTests {
    @Test("BF16 checkpoints preserve native bfloat16 dtype on strict load and run clean forward passes")
    func bf16StrictLoadPreservesNativeDTypeAndRunsForwardPass() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "img-bf16-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let zDir = root.appending(component: "z-bf16")
        let fDir = root.appending(component: "f-bf16")

        let (zCfg, _) = try RealWeightImageFixture.writeZImageFixture(in: zDir, seed: 171)
        let zWeightsURL = zDir.appending(component: "model.safetensors")
        try MLX.save(arrays: ImageDiTAuditTestHelpers.convertToBF16(try MLX.loadArrays(url: zWeightsURL)), url: zWeightsURL)

        let (fCfg, _) = try RealWeightImageFixture.writeFluxFixture(in: fDir, seed: 183)
        let fWeightsURL = fDir.appending(component: "model.safetensors")
        try MLX.save(arrays: ImageDiTAuditTestHelpers.convertToBF16(try MLX.loadArrays(url: fWeightsURL)), url: fWeightsURL)

        let zMod = S3DiTModule(config: zCfg, useReasonAdapter: false, supportsNativeRGBA: false)
        let fMod = FluxKleinDiTModule(config: fCfg, usePerceiver: false)
        _ = try ImageStrictWeightLoader.loadStrict(directory: zDir, into: zMod, vaeModule: zMod.vae, family: "z_image_turbo")
        _ = try ImageStrictWeightLoader.loadStrict(directory: fDir, into: fMod, vaeModule: fMod.vae, family: "flux")
        let zAllBF16 = zMod.parameters().flattened().allSatisfy { !$0.1.dtype.isFloatingPoint || $0.1.dtype == .bfloat16 }
        let fAllBF16 = fMod.parameters().flattened().allSatisfy { !$0.1.dtype.isFloatingPoint || $0.1.dtype == .bfloat16 }
        #expect(zAllBF16 && fAllBF16)

        let (cosArr, sinArr) = RoPE2D.frequencies(gridH: 2, gridW: 2, headDim: 16)
        let bf16X = MLXArray.ones([1, 2, 4, 16], dtype: .bfloat16)
        #expect(RoPE2D.apply(bf16X, cos: cosArr, sin: sinArr).dtype == .bfloat16)
        #expect(AdaLNZeroModulation.sinusoidalPair(timestep: 0.5, guidance: 2.0, dtype: .bfloat16).dtype == .bfloat16)

        let zSynth = try S3DiTSynthesizer(directory: zDir, identifier: "Tongyi-MAI/Z-Image-Turbo")
        let fSynth = try FluxKleinSynthesizer(directory: fDir, identifier: "black-forest-labs/FLUX.1-schnell")
        let reqZ = try ImageGenerationRequest(
            model: zSynth.modelIdentifier, prompt: "volcanic basalt sunrise",
            dimensions: ImageDimensions(width: 64, height: 64), steps: 2,
            config: ImageGenerationConfig(guidanceScale: 2.0, seed: 11)
        )
        let reqF = try ImageGenerationRequest(
            model: fSynth.modelIdentifier, prompt: "emerald glacier aurora",
            dimensions: ImageDimensions(width: 64, height: 64), steps: 2,
            config: ImageGenerationConfig(guidanceScale: 2.5, seed: 13)
        )
        let decZ = try ImagePNGCodec.decodePixels(try await RealWeightImageFixture.collectCompleted(zSynth, reqZ).imageData)
        let decF = try ImagePNGCodec.decodePixels(try await RealWeightImageFixture.collectCompleted(fSynth, reqF).imageData)
        #expect(decZ.width == 64 && decZ.height == 64 && decZ.pixels.allSatisfy { $0.isFinite })
        #expect(decF.width == 64 && decF.height == 64 && decF.pixels.allSatisfy { $0.isFinite })
    }

    @Test("HF FLUX packed in_channels=64 reconciles with vae.latent_channels=16 and fails closed on mismatch")
    func fluxPackedInChannelsReconcilesAndFailsClosedOnMismatch() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "img-lat-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let okDir = root.appending(component: "ok")
        let badDir = root.appending(component: "bad")

        try RealWeightImageFixture.writeJSON([
            "_class_name": "FluxTransformer2DModel", "hidden_size": 48, "num_attention_heads": 4,
            "num_layers": 1, "num_single_layers": 1, "in_channels": 64, "patch_size": 2,
        ], to: okDir.appending(path: "transformer/config.json"))
        try RealWeightImageFixture.writeJSON([
            "latent_channels": 16, "block_out_channels": [16, 16, 24, 24], "layers_per_block": 1,
        ], to: okDir.appending(path: "vae/config.json"))

        let (_, okCfg) = try ImageRunnerCore.parseDirectoryConfig(
            directory: okDir,
            identifier: "black-forest-labs/FLUX.1-schnell"
        )
        #expect(okCfg.latentChannels == 16 && okCfg.vaeConfig.latentChannels == 16)

        try RealWeightImageFixture.writeJSON([
            "_class_name": "FluxTransformer2DModel", "hidden_size": 48, "num_attention_heads": 4,
            "num_layers": 1, "num_single_layers": 1, "in_channels": 32, "patch_size": 2,
        ], to: badDir.appending(path: "transformer/config.json"))
        try RealWeightImageFixture.writeJSON([
            "latent_channels": 16, "block_out_channels": [16, 16, 24, 24], "layers_per_block": 1,
        ], to: badDir.appending(path: "vae/config.json"))

        var caught: BasaltError?
        do {
            _ = try ImageRunnerCore.parseDirectoryConfig(
                directory: badDir,
                identifier: "black-forest-labs/FLUX.1-schnell"
            )
        } catch {
            caught = error
        }
        guard case .modelConfigurationInvalid(_, let reason) = caught else {
            Issue.record("expected modelConfigurationInvalid, got \(String(describing: caught))")
            return
        }
        #expect(reason.contains("latent channel mismatch"))
    }
}

extension ImageDiTAuditRegressionTests {
    @Test("Strict loader remaps HF diffusers Qwen3, CLIP, T5, and AutoencoderKL double_z + decoder resnet keys")
    func strictLoadSupportsDiffusersSubkeysDoubleZAndDecoderResnets() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "img-diffusers-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let zDir = root.appending(component: "z-diffusers")
        let fDir = root.appending(component: "f-diffusers")

        let (_, expectedZ) = try ImageDiTAuditTestHelpers.writeDiffusersZImageFixture(in: zDir, seed: 191)
        let (_, expectedF) = try ImageDiTAuditTestHelpers.writeDiffusersFluxFixture(in: fDir, seed: 197)

        let (_, parsedZCfg) = try ImageRunnerCore.parseDirectoryConfig(directory: zDir, identifier: "Tongyi-MAI/Z-Image-Turbo")
        let zMod = S3DiTModule(config: parsedZCfg, useReasonAdapter: false, supportsNativeRGBA: false)
        let rZDirect = try ImageStrictWeightLoader.loadStrict(directory: zDir, into: zMod, vaeModule: zMod.vae, family: "z_image_turbo")
        #expect(rZDirect.loadedParameterCount == expectedZ && rZDirect.modelParameterCount == expectedZ)
        #expect(zMod.vae.config.doubleZ == true && zMod.vae.config.resolvedDecoderLayersPerBlock == 2)
        #expect(zMod.vae.upBlocks[0].resnets.count == 2)
        let encodedLatent = zMod.vae.encode(MLXArray.zeros([1, 32, 32, 3], dtype: .float32))
        eval(encodedLatent)
        #expect(encodedLatent.shape == [1, 4, 4, 16])

        let zSynth = try S3DiTSynthesizer(directory: zDir, identifier: "Tongyi-MAI/Z-Image-Turbo")
        let fSynth = try FluxKleinSynthesizer(directory: fDir, identifier: "black-forest-labs/FLUX.1-schnell")
        let rZ = try #require(zSynth.strictLoadReport)
        let rF = try #require(fSynth.strictLoadReport)
        #expect(rZ.loadedParameterCount == expectedZ && rF.loadedParameterCount == expectedF)

        let req = try ImageGenerationRequest(
            model: fSynth.modelIdentifier, prompt: "volcanic basalt sunrise",
            dimensions: ImageDimensions(width: 64, height: 64), steps: 2,
            config: ImageGenerationConfig(guidanceScale: 2.0, seed: 31)
        )
        let decoded = try ImagePNGCodec.decodePixels(try await RealWeightImageFixture.collectCompleted(fSynth, req).imageData)
        #expect(decoded.width == 64 && decoded.height == 64 && decoded.pixels.allSatisfy { $0.isFinite })
    }

    @Test("DiffusionPromptTokenizer handles null BOS, CLIP lowercasing, OOV byte/unk fallback, and no T5 CLIP fallback")
    func diffusionTokenizerNullBOSCLIPLowercaseOOVAndNoT5Fallback() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "img-tok-fix-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let nullBosDir = root.appending(component: "null-bos")
        try RealWeightImageFixture.writeJSON([
            "model": ["type": "BPE", "vocab": ["<pad>": 0, "<eos>": 2, "<unk>": 3, "basalt": 10, "<0xF0>": 20, "<0x9F>": 21, "<0x8C>": 22, "<0x8B>": 23]],
        ], to: nullBosDir.appending(component: "tokenizer.json"))
        try RealWeightImageFixture.writeJSON([
            "bos_token": NSNull(), "eos_token": "<eos>", "pad_token": "<pad>", "unk_token": "<unk>",
        ], to: nullBosDir.appending(component: "tokenizer_config.json"))
        let loadedNullBOS = DiffusionPromptTokenizer.load(in: nullBosDir, subdirectories: [], fallbackVocabSize: 64)
        #expect(loadedNullBOS.bosTokenID == nil)
        let encByteFallback = loadedNullBOS.encode("basalt 🌋", maxLength: 10)
        #expect(Array(encByteFallback.ids.prefix(6)) == [10, 20, 21, 22, 23, 2])

        let clipTok = DiffusionPromptTokenizer(
            vocabSize: 64,
            specials: DiffusionPromptTokenizer.SpecialTokens(bos: 1, eos: 2, pad: 0, unk: 3),
            pieceToID: ["volcanic</w>": 11, "basalt</w>": 12],
            usesCLIPWordSuffix: true
        )
        let encCLIP = clipTok.encode("Volcanic BASALT İstanbul 🌋", maxLength: 16)
        #expect(encCLIP.ids[0] == 1 && encCLIP.ids[1] == 11 && encCLIP.ids[2] == 12)
        let bodyBeforeEOS = Array(encCLIP.ids[3 ..< encCLIP.eosIndex])
        #expect(!bodyBeforeEOS.isEmpty && bodyBeforeEOS.allSatisfy { $0 == 3 })

        let fluxDir = root.appending(component: "flux-no-t5-tok")
        _ = try RealWeightImageFixture.writeFluxFixture(in: fluxDir, seed: 205)
        try FileManager.default.removeItem(at: fluxDir.appending(component: "tokenizer_2"))
        let loadedFlux = try FluxKleinSynthesizer(directory: fluxDir, identifier: "black-forest-labs/FLUX.1-schnell")
        let fluxClipTok = await loadedFlux.clipTokenizer
        let fluxT5Tok = await loadedFlux.t5Tokenizer
        #expect(fluxClipTok.usesCLIPWordSuffix == true)
        #expect(fluxT5Tok.usesCLIPWordSuffix == false)
        #expect(fluxT5Tok.pieceToID.isEmpty)
    }
}

extension ImageDiTAuditRegressionTests {
    @Test("Tiled VAE decode, max_position_embeddings cap at 512, and patchSize>2 decode crop")
    func tiledVAEDecodeMaxPosCapAndPatchCrop() async throws {
        let vae = withRandomState(MLXRandom.RandomState(seed: 209)) {
            DiffusionAutoencoderKL(DiffusionVAEConfig.tiny(latentChannels: 16, decoderChannels: 16))
        }
        eval(vae)
        let lat = MLXRandom.normal([1, 16, 16, 16], key: MLXRandom.key(209))
        let untiled = vae.decode(lat, includeAlpha: false, tileLatentSize: 32)
        let tiled = vae.decode(lat, includeAlpha: false, tileLatentSize: 8)
        eval(untiled, tiled)
        #expect(tiled.shape == untiled.shape)
        let tiledValues = tiled.asType(.float32).reshaped(-1).asArray(Float.self)
        #expect(tiledValues.allSatisfy { $0.isFinite })

        var capCfg = ImageDiTConfig.tiny()
        capCfg.applyComponentConfigs(
            rootJSON: nil, vaeJSON: nil,
            textEncoderJSON: ["model_type": "qwen3", "hidden_size": 64, "num_attention_heads": 4, "max_position_embeddings": 40_960],
            textEncoder2JSON: ["model_type": "t5", "d_model": 64, "num_heads": 4, "max_position_embeddings": 2_048],
            schedulerJSON: nil, supportsNativeRGBA: false
        )
        #expect(capCfg.qwen3Text.maxSequenceLength == 512 && capCfg.t5Text.maxSequenceLength == 512)

        let p4Cfg = ImageDiTConfig(modelID: "patch4-test", hiddenSize: 48, numHeads: 4, numLayers: 1, latentChannels: 16, patchSize: 4)
        let sP4 = S3DiTSynthesizer(config: p4Cfg)
        let fP4 = FluxKleinSynthesizer(config: p4Cfg)
        let cropReq = try ImageGenerationRequest(
            model: "patch4-test", prompt: "volcanic basalt",
            dimensions: ImageDimensions(width: 80, height: 80), steps: 2,
            config: ImageGenerationConfig(guidanceScale: 2.0, seed: 44)
        )
        let outSP4 = try await RealWeightImageFixture.collectCompleted(sP4, cropReq)
        let outFP4 = try await RealWeightImageFixture.collectCompleted(fP4, cropReq)
        #expect(try ImagePNGCodec.decodePixels(outSP4.imageData).width == 80)
        #expect(try ImagePNGCodec.decodePixels(outFP4.imageData).height == 80)
    }

    @Test("Strict weight loader verifies regular files, installs MLX quantization_config and vae/ MACaQ manifests")
    func isRegularFileAndQuantizedVAEMACaQStrictLoad() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "img-quant-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let sampleFile = root.appending(component: "sample.bin")
        try Data([1, 2, 3]).write(to: sampleFile)
        #expect(ImageStrictWeightLoader.isRegularFile(sampleFile) == true)
        #expect(ImageStrictWeightLoader.isRegularFile(root) == false)
        #expect(ImageStrictWeightLoader.isRegularFile(root.appending(component: "missing.bin")) == false)

        let mlxQDir = root.appending(component: "mlx-q4")
        let expectedMLX = try ImageDiTAuditTestHelpers.writeMLXQuantizedZImageFixture(in: mlxQDir, seed: 211)
        let mlxQSynth = try S3DiTSynthesizer(directory: mlxQDir, identifier: "Tongyi-MAI/Z-Image-Turbo")
        #expect(mlxQSynth.strictLoadReport?.loadedParameterCount == expectedMLX)
        let qReq = try ImageGenerationRequest(
            model: mlxQSynth.modelIdentifier, prompt: "basalt ocean",
            dimensions: ImageDimensions(width: 64, height: 64), steps: 2,
            config: ImageGenerationConfig(guidanceScale: 2.0, seed: 55)
        )
        let qOut = try await RealWeightImageFixture.collectCompleted(mlxQSynth, qReq)
        #expect(try ImagePNGCodec.decodePixels(qOut.imageData).pixels.allSatisfy { $0.isFinite })

        let vaeMacaqDir = root.appending(component: "vae-macaq")
        let expectedMACaQ = try ImageDiTAuditTestHelpers.writeVAEMACaQZImageFixture(in: vaeMacaqDir, seed: 223)
        let (_, macaqCfg) = try ImageRunnerCore.parseDirectoryConfig(directory: vaeMacaqDir, identifier: "Tongyi-MAI/Z-Image-Turbo")
        let macaqMod = S3DiTModule(config: macaqCfg, useReasonAdapter: false, supportsNativeRGBA: false)
        let macaqRep = try ImageStrictWeightLoader.loadStrict(directory: vaeMacaqDir, into: macaqMod, vaeModule: macaqMod.vae, family: "z_image_turbo")
        #expect(macaqRep.loadedParameterCount == expectedMACaQ)
        #expect(macaqMod.vae.encMidAttn.toQ is MACaQQuantizedLinear)
    }
}
