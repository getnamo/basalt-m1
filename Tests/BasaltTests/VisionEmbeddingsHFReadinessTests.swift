import Testing
import Foundation
import MLX
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

private struct StubVocabTokenizer: MLXLMCommon.Tokenizer {
    let vocab: [String: Int]
    let unk: String?
    let eos: String?

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { vocab[token] ?? unk.flatMap { vocab[$0] } }
    func convertIdToToken(_ id: Int) -> String? { vocab.first(where: { $0.value == id })?.key }
    var bosToken: String? { nil }
    var eosToken: String? { eos }
    var unknownToken: String? { unk }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

@Suite("Real HF checkpoint readiness for DINOv3 and SigLIP 2 (#827)")
struct VisionEmbeddingsHFReadinessTests {
    @Test("Real Hugging Face SigLIP 2 and SigLIP config.json + preprocessor_config.json decode with exact shapes")
    func realHFSigLIP2ConfigMatrix() throws {
        let base224Data = Data(#"{"model_type":"siglip","vision_config":{"model_type":"siglip_vision_model"},"text_config":{"model_type":"siglip_text_model","vocab_size":256000}}"#.utf8)
        let base224 = try SigLIP2Configuration.decode(from: base224Data, path: "siglip2-base-patch16-224", kind: .siglip)
        #expect(base224.vision.positionCount == 196)
        #expect(base224.vision.gridSide == 14)
        #expect(base224.text?.vocabSize == 256_000)

        let naflexData = Data(#"{"model_type":"siglip2","vision_config":{"model_type":"siglip2_vision_model"},"text_config":{"model_type":"siglip2_text_model","vocab_size":256000}}"#.utf8)
        let naflex = try SigLIP2Configuration.decode(from: naflexData, path: "siglip2-base-patch16-naflex", kind: .siglip2)
        #expect(naflex.vision.numPatches == 256)
        #expect(naflex.vision.positionCount == 256)
        #expect(naflex.vision.gridSide == 16)
        let naflexPreproc = try VisionPreprocessorConfig.decode(
            data: Data(#"{"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"max_num_patches":256,"patch_size":16,"resample":2}"#.utf8),
            path: "naflex",
            defaults: .defaultSigLIP(naflex))
        #expect(naflexPreproc.isNaFlex)
        #expect(naflexPreproc.maxNumPatches == 256)

        let so400mData = Data(#"{"model_type":"siglip","vision_config":{"hidden_size":1152,"image_size":384,"intermediate_size":4304,"model_type":"siglip_vision_model","num_attention_heads":16,"num_hidden_layers":27,"patch_size":14},"text_config":{"hidden_size":1152,"intermediate_size":4304,"model_type":"siglip_text_model","num_attention_heads":16,"num_hidden_layers":27,"projection_size":1152,"vocab_size":256000}}"#.utf8)
        let so400m = try SigLIP2Configuration.decode(from: so400mData, path: "siglip2-so400m-patch14-384", kind: .siglip)
        #expect(so400m.vision.gridSide == 27)
        #expect(so400m.vision.positionCount == 729)
        let so400mPreproc = try VisionPreprocessorConfig.decode(
            data: Data(#"{"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"resample":2,"size":{"height":384,"width":384}}"#.utf8),
            path: "so400m",
            defaults: .defaultSigLIP(so400m))
        #expect(!so400mPreproc.isNaFlex)
        #expect(so400mPreproc.targetHeight == 384 && so400mPreproc.targetWidth == 384)

        let giantData = Data(#"{"model_type":"siglip","vision_config":{"hidden_size":1536,"image_size":384,"intermediate_size":6144,"num_attention_heads":16,"num_hidden_layers":40},"text_config":{"hidden_size":1152,"intermediate_size":4304,"num_attention_heads":16,"num_hidden_layers":27,"projection_size":1536,"vocab_size":256000,"eos_token_id":[1,49407]}}"#.utf8)
        let giant = try SigLIP2Configuration.decode(from: giantData, path: "siglip2-giant", kind: .siglip)
        #expect(giant.vision.positionCount == 576)
        #expect(giant.text?.effectiveProjectionSize == 1536)
    }

    @Test("SigLIPTextRuntimeConfig matches HF pad_token and attention_mask contracts for SigLIP 2, SigLIP 1, and opt-in mask")
    func siglipTextRuntimeResolution() throws {
        let siglip2Data = Data(#"{"model_type":"siglip","vision_config":{"model_type":"siglip_vision_model"},"text_config":{"model_type":"siglip_text_model","vocab_size":256000}}"#.utf8)
        let siglip2Text = try #require(try SigLIP2Configuration.decode(from: siglip2Data, path: "s2", kind: .siglip).text)
        let gemmaTok = StubVocabTokenizer(vocab: ["<pad>": 0, "<eos>": 1, "<unk>": 3], unk: "<unk>", eos: "<eos>")
        let rtSigLIP2 = SigLIPTextRuntimeConfig.resolve(
            textConfig: siglip2Text,
            kind: .siglip,
            tokenizer: gemmaTok,
            tokenizerConfigObject: ["pad_token": "<pad>", "eos_token": "<eos>", "model_input_names": ["input_ids"]])
        #expect(rtSigLIP2.padTokenId == 0)
        #expect(!rtSigLIP2.useAttentionMask)

        let rtOptInMask = SigLIPTextRuntimeConfig.resolve(
            textConfig: siglip2Text,
            kind: .siglip2,
            tokenizer: gemmaTok,
            tokenizerConfigObject: ["pad_token": "<pad>", "eos_token": "<eos>", "model_input_names": ["input_ids", "attention_mask"]])
        #expect(rtOptInMask.padTokenId == 0)
        #expect(rtOptInMask.useAttentionMask)

        let siglip1Data = Data(#"{"model_type":"siglip","vision_config":{"patch_size":16},"text_config":{"vocab_size":32000,"eos_token_id":49407}}"#.utf8)
        let siglip1Text = try #require(try SigLIP2Configuration.decode(from: siglip1Data, path: "s1", kind: .siglip).text)
        let spTok = StubVocabTokenizer(vocab: ["</s>": 1, "<unk>": 2], unk: "<unk>", eos: "</s>")
        let rtSigLIP1 = SigLIPTextRuntimeConfig.resolve(
            textConfig: siglip1Text,
            kind: .siglip,
            tokenizer: spTok,
            tokenizerConfigObject: ["pad_token": "</s>", "eos_token": "</s>", "model_input_names": ["input_ids"]])
        #expect(rtSigLIP1.padTokenId == 1)
        #expect(!rtSigLIP1.useAttentionMask)

        let rtSigLIP1NoConfig = SigLIPTextRuntimeConfig.resolve(
            textConfig: siglip1Text,
            kind: .siglip,
            tokenizer: spTok,
            tokenizerConfigObject: nil)
        #expect(rtSigLIP1NoConfig.padTokenId == 1)
        #expect(!rtSigLIP1NoConfig.useAttentionMask)
    }

    @Test("NaFlex targetImageSize matches transformers get_image_size_for_max_num_patches",
          arguments: [
            (224, 224, 16, 256, 256, 256),
            (384, 384, 16, 256, 256, 256),
            (480, 640, 16, 256, 224, 288),
            (1080, 1920, 16, 256, 192, 336),
            (64, 64, 16, 256, 256, 256),
            (100, 1000, 16, 256, 80, 800),
            (16000, 16, 16, 256, 4096, 16),
            (8, 12, 4, 16, 12, 20),
          ])
    func naFlexTargetImageSizeMatchesHF(
        origH: Int,
        origW: Int,
        patchSize: Int,
        maxPatches: Int,
        expectedH: Int,
        expectedW: Int
    ) {
        let cfg = VisionPreprocessorConfig(
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            scaleBeforeNormalize: 1.0,
            targetHeight: 224,
            targetWidth: 224,
            patchSize: patchSize,
            maxNumPatches: maxPatches,
            isNaFlex: true,
            resample: .bilinear)
        let (h, w) = cfg.targetImageSize(originalWidth: origW, originalHeight: origH)
        #expect(h == expectedH)
        #expect(w == expectedW)
    }

    @Test("DINOv3 loads transformers 5.x model.layer.* keys, empty register_tokens, and SwiGLU [H,W] configs strictly")
    func dinov3RealHFCheckpointFormatsAndSwiGLU() async throws {
        let tf5Dir = try Self.makeTempDir("dinov3-tf5")
        let swigluDir = try Self.makeTempDir("dinov3-swiglu")
        defer {
            try? FileManager.default.removeItem(at: tf5Dir)
            try? FileManager.default.removeItem(at: swigluDir)
        }
        let fixture = try DINOv3ParityFixture.create(at: tf5Dir, numRegisterTokens: 0, useGatedMlp: false)
        try Self.repackDINOv3AsTransformers5(at: tf5Dir)
        let tf5Service = try await EmbeddingService(embeddingModel: (id: "hf/dinov3-tf5", directory: tf5Dir), rerankModel: nil)
        let red = try VisionParityReference.solidPNG(width: 8, height: 8, rgb: (0.85, 0.15, 0.10))
        let tf5Out = try await tf5Service.embed([.image(try ImageInput(url: red.url))], dimensions: nil, yieldingTo: nil)
        let ref = try fixture.referenceForward(imageData: red.data)
        #expect(Self.maxAbsDiff(tf5Out.vectors[0], ref) < 1e-4)

        try Self.writeSwiGLUDINOv3Fixture(at: swigluDir)
        let swService = try await EmbeddingService(embeddingModel: (id: "hf/dinov3-swiglu", directory: swigluDir), rerankModel: nil)
        let swFirst = try await swService.embed([.image(try ImageInput(url: red.url))], dimensions: nil, yieldingTo: nil)
        let swSecond = try await swService.embed([.image(try ImageInput(url: red.url))], dimensions: nil, yieldingTo: nil)
        #expect(swFirst.vectors[0].count == 16)
        #expect(swFirst.vectors[0].allSatisfy { $0.isFinite })
        #expect(Self.maxAbsDiff(swFirst.vectors[0], swSecond.vectors[0]) < 1e-6)
    }
}

extension VisionEmbeddingsHFReadinessTests {
    @Test("SigLIP 2 non-divisible FixRes (so400m-patch14-384 pattern) and SiglipTokenizer Unigram fallback match reference")
    func siglip2NonDivisibleFixResAndUnigramTokenizer() async throws {
        let dir = try Self.makeTempDir("siglip2-nondiv-unigram")
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try SigLIP2ParityFixture.create(at: dir, naFlex: false)
        try Self.rewriteForNonDivisibleAndUnigram(at: dir)

        let service = try await EmbeddingService(embeddingModel: (id: "hf/siglip2-so400m-mini", directory: dir), rerankModel: nil)
        let img10 = try Self.makeTopLeftMatchingPNG(fullSide: 10, activeSide: 8, rgb: (0.8, 0.2, 0.3))
        let img8 = try Self.makeTopLeftMatchingPNG(fullSide: 8, activeSide: 8, rgb: (0.8, 0.2, 0.3))
        let imgInput = try ImageInput(url: img10.url)

        let embedOut = try await service.embed([.image(imgInput), .text("ab")], dimensions: nil, yieldingTo: nil)
        let refImg = try fixture.referenceImageEmbedding(imageData: img8.data)
        let refTxt = fixture.referenceTextEmbedding(tokens: [4, 1])
        #expect(embedOut.vectors.count == 2)
        #expect(Self.maxAbsDiff(embedOut.vectors[0], refImg) < 1e-4)
        #expect(Self.maxAbsDiff(embedOut.vectors[1], refTxt) < 1e-4)

        let sim = try await service.similarity(images: [imgInput], texts: ["ab"])
        let expectedCos = EmbeddingMath.cosineSimilarity(refImg, refTxt)
        let scale = fixture.raw["logit_scale"]?.first ?? 0
        let bias = fixture.raw["logit_bias"]?.first ?? 0
        let (expectedLogit, expectedProb) = EmbeddingMath.calibratedSimilarity(cosine: expectedCos, logitScale: scale, logitBias: bias)
        #expect(abs(sim.cosines[0][0] - expectedCos) < 1e-4)
        #expect(abs(sim.logits[0][0] - expectedLogit) < 1e-3)
        #expect(abs(sim.probabilities[0][0] - expectedProb) < 1e-4)
    }

    @Test("SigLIPTextRuntimeConfig prefers tokenizer_config pad_token over stale text_config pad_token_id")
    func siglip2TokenizerConfigPadPrecedesTextConfigPadId() throws {
        let resavedData = Data(#"{"model_type":"siglip","vision_config":{"model_type":"siglip_vision_model"},"text_config":{"model_type":"siglip_text_model","vocab_size":256000,"pad_token_id":1,"eos_token_id":1}}"#.utf8)
        let textConfig = try #require(try SigLIP2Configuration.decode(from: resavedData, path: "resaved-siglip2", kind: .siglip).text)
        let gemmaTok = StubVocabTokenizer(vocab: ["<pad>": 0, "<eos>": 1, "<unk>": 3], unk: "<unk>", eos: "<eos>")
        let resolved = SigLIPTextRuntimeConfig.resolve(
            textConfig: textConfig,
            kind: .siglip,
            tokenizer: gemmaTok,
            tokenizerConfigObject: ["pad_token": "<pad>", "eos_token": "<eos>", "model_input_names": ["input_ids", "attention_mask"]])
        #expect(resolved.padTokenId == 0)
        #expect(resolved.useAttentionMask)

        let fallback = SigLIPTextRuntimeConfig.resolve(
            textConfig: textConfig,
            kind: .siglip,
            tokenizer: gemmaTok,
            tokenizerConfigObject: ["eos_token": "<eos>", "model_input_names": ["input_ids"]])
        #expect(fallback.padTokenId == 1)
        #expect(!fallback.useAttentionMask)
    }

    @Test("SentencePiece-only SigLIP 1 loads for image and token embeddings while corrupt paired tokenizer files fail closed")
    func sentencePieceOnlyTokenizerAndCorruptTokenizerPair() async throws {
        let spDir = try Self.makeTempDir("siglip1-spiece-only")
        let corruptDir = try Self.makeTempDir("siglip1-corrupt-tok")
        defer {
            try? FileManager.default.removeItem(at: spDir)
            try? FileManager.default.removeItem(at: corruptDir)
        }
        let fixture = try SigLIP2ParityFixture.create(at: spDir, naFlex: false)
        try FileManager.default.removeItem(at: spDir.appending(component: "tokenizer.json"))
        try Data([0x0A, 0x00]).write(to: spDir.appending(component: "spiece.model"))
        try Data(#"{"tokenizer_class":"SiglipTokenizer","eos_token":"</s>","pad_token":"</s>"}"#.utf8)
            .write(to: spDir.appending(component: "tokenizer_config.json"))

        let service = try await EmbeddingService(embeddingModel: (id: "hf/siglip1-spiece", directory: spDir), rerankModel: nil)
        let red = try VisionParityReference.solidPNG(width: 8, height: 8, rgb: (0.85, 0.10, 0.15))
        let out = try await service.embed([.image(try ImageInput(url: red.url)), .tokens([2, 1])], dimensions: nil, yieldingTo: nil)
        #expect(out.vectors.count == 2)
        #expect(Self.maxAbsDiff(out.vectors[0], try fixture.referenceImageEmbedding(imageData: red.data)) < 1e-4)
        #expect(Self.maxAbsDiff(out.vectors[1], fixture.referenceTextEmbedding(tokens: [2, 1])) < 1e-4)
        await Self.expectBasaltError(matching: { if case .invalidRequestStructure = $0 { true } else { false } }) {
            _ = try await service.embed([.text("a")], dimensions: nil, yieldingTo: nil)
        }

        _ = try SigLIP2ParityFixture.create(at: corruptDir, naFlex: false)
        try Data("{not-valid-json".utf8).write(to: corruptDir.appending(component: "tokenizer.json"))
        await Self.expectBasaltError(matching: { if case .modelConfigurationInvalid = $0 { true } else { false } }) {
            _ = try await EmbeddingService(embeddingModel: (id: "hf/siglip1-corrupt-tok", directory: corruptDir), rerankModel: nil)
        }
    }

    @Test("DINOv3 rejects non-empty register_tokens when num_register_tokens is zero and rejects prefix collisions")
    func dinov3NonEmptyRegistersAndPrefixCollisionFailClosed() async throws {
        let regDir = try Self.makeTempDir("dinov3-nonempty-reg")
        let colDir = try Self.makeTempDir("dinov3-prefix-collision")
        defer {
            try? FileManager.default.removeItem(at: regDir)
            try? FileManager.default.removeItem(at: colDir)
        }
        _ = try DINOv3ParityFixture.create(at: regDir, numRegisterTokens: 0, useGatedMlp: false)
        let regWeightsURL = regDir.appending(component: "model.safetensors")
        var regTensors = try MLX.loadArrays(url: regWeightsURL, stream: .cpu)
        regTensors["embeddings.register_tokens"] = zeros([1, 4, 16])
        try MLX.save(arrays: regTensors, url: regWeightsURL)
        await Self.expectBasaltError(matching: { if case .weightsCorrupted = $0 { true } else { false } }) {
            _ = try await EmbeddingService(embeddingModel: (id: "hf/dinov3-nonempty-reg", directory: regDir), rerankModel: nil)
        }

        _ = try DINOv3ParityFixture.create(at: colDir, numRegisterTokens: 0, useGatedMlp: false)
        let colWeightsURL = colDir.appending(component: "model.safetensors")
        var colTensors = try MLX.loadArrays(url: colWeightsURL, stream: .cpu)
        colTensors["model.norm.weight"] = ones([16])
        try MLX.save(arrays: colTensors, url: colWeightsURL)
        let cfgData = try Data(contentsOf: colDir.appending(component: "config.json"))
        let dinoConfig = try VisionEmbeddingContainer.decodeDINOv3Config(cfgData, path: "config.json")
        let sanitized = DINOv3ViTModel(dinoConfig).sanitize(weights: colTensors)
        #expect(sanitized["__collision__.norm.weight"] != nil)
        await Self.expectBasaltError(matching: { if case .weightsCorrupted = $0 { true } else { false } }) {
            _ = try await EmbeddingService(embeddingModel: (id: "hf/dinov3-collision", directory: colDir), rerankModel: nil)
        }
    }

    @Test("SigLIP 2 split-attention key collision fails closed and malformed quantization config throws modelConfigurationInvalid")
    func siglip2CollisionAndMalformedQuantizationFailClosed() async throws {
        let colDir = try Self.makeTempDir("siglip2-attn-collision")
        let badQuantDir = try Self.makeTempDir("dinov3-bad-quant")
        defer {
            try? FileManager.default.removeItem(at: colDir)
            try? FileManager.default.removeItem(at: badQuantDir)
        }
        _ = try SigLIP2ParityFixture.create(at: colDir, naFlex: false)
        let colWeightsURL = colDir.appending(component: "model.safetensors")
        var colTensors = try MLX.loadArrays(url: colWeightsURL, stream: .cpu)
        colTensors["vision_model.head.attention.q_proj.weight"] = ones([16, 16])
        try MLX.save(arrays: colTensors, url: colWeightsURL)
        let sanitized = SigLIP2Sanitizer.sanitize(colTensors, metadata: [:], visionOnly: false)
        #expect(sanitized["__collision__.vision_model.head.attention.q_proj.weight"] != nil)
        await Self.expectBasaltError(matching: { if case .weightsCorrupted = $0 { true } else { false } }) {
            _ = try await EmbeddingService(embeddingModel: (id: "hf/siglip2-collision", directory: colDir), rerankModel: nil)
        }

        _ = try DINOv3ParityFixture.create(at: badQuantDir, numRegisterTokens: 0, useGatedMlp: false)
        let cfgURL = badQuantDir.appending(component: "config.json")
        let rawCfgData = try Data(contentsOf: cfgURL)
        let parsedCfg = try JSONSerialization.jsonObject(with: rawCfgData)
        var cfgObj = try #require(parsedCfg as? [String: Any])
        cfgObj["quantization"] = ["group_size": 32, "bits": "invalid"]
        try JSONSerialization.data(withJSONObject: cfgObj).write(to: cfgURL)
        await Self.expectBasaltError(matching: { if case .modelConfigurationInvalid = $0 { true } else { false } }) {
            _ = try await EmbeddingService(embeddingModel: (id: "hf/dinov3-bad-quant", directory: badQuantDir), rerankModel: nil)
        }
    }
}

private extension VisionEmbeddingsHFReadinessTests {
    static func repackDINOv3AsTransformers5(at dir: URL) throws {
        let weightsURL = dir.appending(component: "model.safetensors")
        let tensors = try MLX.loadArrays(url: weightsURL, stream: .cpu)
        var remapped: [String: MLXArray] = [:]
        for (k, v) in tensors {
            remapped[k.hasPrefix("layer.") ? "model." + k : k] = v
        }
        remapped["embeddings.register_tokens"] = zeros([1, 0, 16])
        remapped["model.rope_embeddings.inv_freq"] = MLXArray([Float(1.0), Float(0.1)], [2])
        try MLX.save(arrays: remapped, url: weightsURL)
    }

    static func writeSwiGLUDINOv3Fixture(at dir: URL) throws {
        _ = try DINOv3ParityFixture.create(at: dir, numRegisterTokens: 4, useGatedMlp: true)
        let swigluCfg: [String: Any] = [
            "model_type": "dinov3_vit",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_channels": 3,
            "image_size": [8, 8],
            "patch_size": [4, 4],
            "hidden_act": "silu",
            "layer_norm_eps": 1e-5,
            "layerscale_value": 1.0,
            "num_register_tokens": 4,
            "rope_theta": 100.0,
            "query_bias": true,
            "key_bias": false,
            "value_bias": true,
            "proj_bias": true,
            "mlp_bias": true,
            "use_gated_mlp": true,
        ]
        try JSONSerialization.data(withJSONObject: swigluCfg).write(to: dir.appending(component: "config.json"))
        let swURL = dir.appending(component: "model.safetensors")
        let tensors = try MLX.loadArrays(url: swURL, stream: .cpu)
        var prefixed: [String: MLXArray] = [:]
        for (k, v) in tensors { prefixed["dinov3.model." + k] = v }
        try MLX.save(arrays: prefixed, url: swURL)
    }
    static func rewriteForNonDivisibleAndUnigram(at dir: URL) throws {
        let cfg: [String: Any] = [
            "model_type": "siglip",
            "vision_config": [
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_channels": 3,
                "image_size": 10,
                "patch_size": 4,
                "hidden_act": "gelu_pytorch_tanh",
                "layer_norm_eps": 1e-6,
            ],
            "text_config": [
                "vocab_size": 16,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "max_position_embeddings": 8,
                "hidden_act": "gelu_pytorch_tanh",
                "layer_norm_eps": 1e-6,
                "projection_size": 16,
            ],
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appending(component: "config.json"))
        let preproc: [String: Any] = [
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "size": ["height": 10, "width": 10],
            "resample": 2,
        ]
        try JSONSerialization.data(withJSONObject: preproc).write(to: dir.appending(component: "preprocessor_config.json"))
        let tokCfg = #"{"tokenizer_class":"SiglipTokenizer","eos_token":"</s>","pad_token":"</s>","unk_token":"<unk>","model_input_names":["input_ids"]}"#
        try Data(tokCfg.utf8).write(to: dir.appending(component: "tokenizer_config.json"))
        let tokJSON = #"{"normalizer":{"type":"Lowercase"},"pre_tokenizer":null,"post_processor":{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],"pair":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}},{"Sequence":{"id":"B","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],"special_tokens":{"</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}}},"model":{"type":"Unigram","unk_id":2,"vocab":[["<pad>",0.0],["</s>",0.0],["<unk>",0.0],["a",-1.0],["ab",-0.5],["b",-1.0]]},"added_tokens":[{"id":1,"content":"</s>","special":true},{"id":2,"content":"<unk>","special":true}]}"#
        try Data(tokJSON.utf8).write(to: dir.appending(component: "tokenizer.json"))
    }

    static func makeTopLeftMatchingPNG(fullSide: Int, activeSide: Int, rgb: (Float, Float, Float)) throws -> (data: Data, url: String) {
        var pixels = [Float](repeating: 0.0, count: fullSide * fullSide * 3)
        for y in 0 ..< fullSide {
            for x in 0 ..< fullSide {
                let idx = (y * fullSide + x) * 3
                if y < activeSide && x < activeSide {
                    let delta = Float(x + y) / Float(max(1, activeSide * 2)) * 0.15
                    pixels[idx] = min(1.0, max(0.0, rgb.0 + delta))
                    pixels[idx + 1] = min(1.0, max(0.0, rgb.1 - delta * 0.5))
                    pixels[idx + 2] = min(1.0, max(0.0, rgb.2 + delta * 0.25))
                } else {
                    pixels[idx] = 0.05
                    pixels[idx + 1] = 0.95
                    pixels[idx + 2] = 0.05
                }
            }
        }
        let encoded = try ImagePNGCodec.encodePixels(pixels, dimensions: ImageDimensions(width: fullSide, height: fullSide), channels: 3, format: .png)
        return (encoded.data, "data:image/png;base64,\(encoded.data.base64EncodedString())")
    }

    static func makeTempDir(_ tag: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "basalt-vision-hf-\(tag)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        zip(a, b).map { abs($0 - $1) }.max() ?? .infinity
    }

    static func expectBasaltError(
        matching predicate: (BasaltError) -> Bool,
        _ operation: () async throws -> Void
    ) async {
        do {
            try await operation()
            Issue.record("expected BasaltError")
        } catch let error as BasaltError {
            #expect(predicate(error), "unexpected BasaltError: \(error)")
        } catch {
            Issue.record("expected BasaltError, got \(error)")
        }
    }
}
