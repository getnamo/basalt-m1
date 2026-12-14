@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing

@Suite("Qwen4-35B-A3B (qwen4_moe) config, Engram PLE, sanitize, SSD NGramRowStore, VLM & converter (#1205, #228, #546)", .serialized)
struct Qwen4MoeModelTests {
    @Test("Decodes exact live HF Qwen/Qwen4-35B-A3B and mlx-community 4bit/3bit-text config.json payloads")
    func realHFConfigsDecodeCleanly() throws {
        let hf = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(Self.hfQwen4MoeConfigJSON.utf8)).validated()
        #expect(hf.base.modelType == "qwen4_moe")
        #expect(hf.base.eosTokenId == 248_044)
        #expect(hf.base.visionConfig?.modelType == "qwen4_moe_vision")
        #expect(hf.numExperts == 256)
        #expect(hf.numExpertsPerToken == 8)
        #expect(hf.pleMode == .engramMultiHead)
        #expect(hf.pleLayerIds == [2])
        #expect(hf.pleLayerIdx == 1)
        #expect(hf.hasPLE(at: 1) && !hf.hasPLE(at: 0) && !hf.hasPLE(at: 2))
        #expect(hf.pleEmbeddingDim == 2048)
        #expect(hf.ngramVocabSizeBase == 10_000_000)
        #expect(hf.makeNGramVocabSizeDivisibleBy == 512)
        #expect(hf.pleNGramSize == 3)
        #expect(hf.headsPerNGram == 8)
        #expect(hf.totalEngramHeads == 16)
        #expect(hf.pleNumShards == 128)
        #expect(hf.pleConvKernelSize == 4)
        #expect(hf.mtpConfig?.numHiddenLayers == 1)
        #expect(hf.mtpConfig?.useDedicatedEmbeddings == false)
        #expect(!hf.languageModelOnly)

        let mlx4 = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(Self.mlxCommunity4BitConfigJSON.utf8)).validated()
        #expect(mlx4.base.modelType == "qwen4_moe")
        #expect(mlx4.base.eosTokenId == 248_044)
        #expect(mlx4.base.visionConfig?.modelType == "qwen4_moe_vision")

        let mlx3 = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(Self.mlxCommunity3BitTextConfigJSON.utf8)).validated()
        #expect(mlx3.base.modelType == "qwen4_moe")
        #expect(mlx3.base.eosTokenId == 248_044)
        #expect(mlx3.base.visionConfig == nil)
    }

    @Test("KVCacheGeometry, MemoryEvaluator, MACaQ exclusions, and VLM processor resolver recognize qwen4_moe")
    func metadataGeometryExclusionsAndProcessorResolver() throws {
        let jsonObj = try #require(try JSONSerialization.jsonObject(with: Data(Self.hfQwen4MoeConfigJSON.utf8)) as? [String: Any])
        let geom = try #require(KVCacheGeometry(config: jsonObj))
        #expect(geom.fixedStateBytes > 0)
        var stripped = jsonObj
        if var text = stripped["text_config"] as? [String: Any] {
            text.removeValue(forKey: "ple_layer_ids")
            stripped["text_config"] = text
        }
        let withoutPLE = try #require(KVCacheGeometry(config: stripped))
        let convStateBytes: Int64 = 9 * 4 * 2048 * 2
        let expectedPLEFixed = convStateBytes + 16
        #expect(geom.fixedStateBytes - withoutPLE.fixedStateBytes == expectedPLEFixed)

        let rec24 = MemoryEvaluator.qwen4Moe35BRecommendation(for: .gb24)
        let rec128 = MemoryEvaluator.qwen4Moe35BRecommendation(for: .gb128)
        #expect(!rec24.ngramResident && rec128.ngramResident)
        #expect(rec24.primaryPack.contains("Qwen4-35B-A3B"))

        #expect(MACaQRefiner.isExcludedTargetPath("model.layers.0.attn_hyper_connection.block_inject_weight"))
        #expect(MACaQRefiner.isExcludedTargetPath("model.layers.0.mlp.shared_expert_gate"))
        #expect(MACaQRefiner.isExcludedTargetPath("model.layers.1.ple.ple_embedding.ngram_embedding.0"))
        #expect(MACaQRefiner.isExcludedTargetPath("vision_tower.blocks.0.attn.qkv"))
        #expect(MACaQRefiner.isExcludedTargetPath("model.visual.blocks.0.mlp.linear_fc1"))
        #expect(!MACaQRefiner.isExcludedTargetPath("model.layers.1.ple.key_proj"))

        let resolver = Qwen4ProcessorLoadingResolver()
        let ctx = VLMProcessorLoadingContext(modelId: "Qwen/Qwen4-35B-A3B", modelType: "qwen4_moe", configurationData: Data(Self.hfQwen4MoeConfigJSON.utf8))
        let fallback = try #require(try resolver.fallbackProcessorConfiguration(for: ctx))
        #expect(fallback.processorType == "Qwen3VLProcessor")
        #expect(try resolver.processorType(for: ctx, declaredProcessorType: nil) == "Qwen3VLProcessor")
        #expect(ModelProbe.perplexityCeiling(family: "qwen4_moe") == 30)
        #expect(PolarGeometry.halfSplitRoPE.contains("qwen4_moe"))
    }

    @Test("Qwen4PLEHashCore SplitMix64, prime progression, and multipliers are exact and deterministic")
    func pleHashCoreExactness() {
        #expect(Qwen4PLEHashCore.isPrime(10_000_019))
        #expect(!Qwen4PLEHashCore.isPrime(10_000_000))
        let sizes = Qwen4PLEHashCore.headVocabSizes(ngramVocabSizeBase: 10_000_000, totalHeads: 16, pleLayerIndex: 0)
        #expect(sizes.count == 16)
        #expect(sizes[0] == 10_000_019)
        #expect(sizes.allSatisfy(Qwen4PLEHashCore.isPrime))
        for idx in 1 ..< sizes.count { #expect(sizes[idx] > sizes[idx - 1]) }
        let offsets = Qwen4PLEHashCore.headOffsets(headVocabSizes: sizes)
        #expect(offsets[0] == 0 && offsets[1] == sizes[0])
        let mults = Qwen4PLEHashCore.layerMultipliers(vocabSize: 248_320, ngramSize: 3, pleLayerIndex: 0, seed: 1234)
        #expect(mults.count == 3)
        #expect(mults.allSatisfy { $0 > 0 && ($0 & 1) == 1 })
        #expect(mults == Qwen4PLEHashCore.layerMultipliers(vocabSize: 248_320, ngramSize: 3, pleLayerIndex: 0, seed: 1234))
    }

    @Test("HF raw vs mlx-lm pre-folded norms, fused 260-row HC, fused 3D experts, shard_* PLE, and 2D patch_embed sanitize to identical logits")
    func sanitizeHFAndMLXLMParity() throws {
        let baseModel = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let cfg = baseModel.configuration
        let canonical = Dictionary(uniqueKeysWithValues: baseModel.parameters().flattened())
        eval(Array(canonical.values))

        let hfRaw = Self.makeHFRawWeights(from: canonical, config: cfg)
        let mlxPreFolded = Self.makeMLXLMPreFoldedWeights(from: canonical, config: cfg)
        #expect(!Qwen4Checkpoint.isPreFoldedMLXLMCheckpoint(hfRaw, config: cfg.base))
        #expect(Qwen4Checkpoint.isPreFoldedMLXLMCheckpoint(mlxPreFolded, config: cfg.base))

        let fromHF = Qwen4ExpModel(cfg)
        let sanHF = fromHF.sanitize(weights: hfRaw)
        try fromHF.update(parameters: ModuleParameters.unflattened(sanHF), verify: [.all])

        let fromMLX = Qwen4ExpModel(cfg)
        let sanMLX = fromMLX.sanitize(weights: mlxPreFolded)
        try fromMLX.update(parameters: ModuleParameters.unflattened(sanMLX), verify: [.all])

        let gdnNormRef = canonical["model.layers.0.linear_attn.norm.weight"]!
        let gdnNormMLX = sanMLX["model.layers.0.linear_attn.norm.weight"]!
        eval(gdnNormRef, gdnNormMLX)
        #expect(abs(gdnNormRef - gdnNormMLX).max().item(Float.self) < 1e-6)

        let prompt = MLXArray([Int32(4), Int32(17), Int32(255), Int32(9), Int32(31), Int32(12)]).reshaped(1, 6)
        let refLogits = baseModel(prompt, cache: nil)
        let hfLogits = fromHF(prompt, cache: nil)
        let mlxLogits = fromMLX(prompt, cache: nil)
        eval(refLogits, hfLogits, mlxLogits)
        #expect(abs(refLogits.asType(.float32) - hfLogits.asType(.float32)).max().item(Float.self) < 1e-4)
        #expect(abs(refLogits.asType(.float32) - mlxLogits.asType(.float32)).max().item(Float.self) < 1e-4)

        try Self.verifyMultimodalPatchEmbedAndVisionTowerSanitize(textConfig: cfg)
    }
}

extension Qwen4MoeModelTests {
    @Test("Grouped array-indexed leaf swap quantizes all 16 ngram_embedding heads and preserves siblings on partial swap")
    func groupedArrayIndexedEmbeddingSwap() throws {
        let cfg16JSON = TinyModel.Family.qwen4MoeConfig
            .replacingOccurrences(of: "\"ple_embed_dim\": 256", with: "\"ple_embed_dim\": 1024")
            .replacingOccurrences(of: "\"heads_per_ngram\": 2", with: "\"heads_per_ngram\": 8")
            .replacingOccurrences(of: "\"ngram_vocab_size_base\": 31", with: "\"ngram_vocab_size_base\": 17")
        let cfg16 = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(cfg16JSON.utf8)).validated()
        let model = Qwen4ExpModel(cfg16)
        let ple = try #require(model.model.layers[1].ple as? Qwen4MoePLEBlock)
        #expect(ple.pleEmbedding.ngramEmbedding.count == 16)

        let partial = ple.pleEmbedding.ngramEmbedding[5].toQuantized(groupSize: 64, bits: 4, mode: .affine)
        try FlintModel.applyLeafModuleUpdatesChecked(
            [("model.layers.1.ple.ple_embedding.ngram_embedding.5", partial)],
            in: model
        )
        #expect(ple.pleEmbedding.ngramEmbedding.count == 16)
        #expect(ple.pleEmbedding.ngramEmbedding[5] is QuantizedEmbedding)
        #expect(!(ple.pleEmbedding.ngramEmbedding[0] is QuantizedEmbedding))

        var scaleKeys: Set<String> = []
        for h in 0 ..< 16 {
            scaleKeys.insert("model.layers.1.ple.ple_embedding.ngram_embedding.\(h).scales")
        }
        let perLayer = BaseConfiguration.PerLayerQuantization(
            quantization: BaseConfiguration.Quantization(groupSize: 64, bits: 4, mode: .affine),
            perLayerQuantization: [:]
        )
        try MACaQNativeLoader.installUntouchedQuantized(perLayer: perLayer, scaleKeys: scaleKeys, in: model)
        #expect(ple.pleEmbedding.ngramEmbedding.count == 16)
        #expect(ple.pleEmbedding.ngramEmbedding.allSatisfy { $0 is QuantizedEmbedding })
    }

    @Test("Resident vs SSD NGramRowStore parity holds across 3bit g64, 4bit g64, 4bit g32, and BF16 shard_* layouts")
    func residentVsSSDNGramParityMatrix() throws {
        try Self.verifySSDParity(bits: 3, groupSize: 64, useHFShardNames: false)
        try Self.verifySSDParity(bits: 4, groupSize: 64, useHFShardNames: false)
        try Self.verifySSDParity(bits: 4, groupSize: 32, useHFShardNames: false)
        try Self.verifySSDParity(bits: nil, groupSize: nil, useHFShardNames: true)
    }

    @Test("EOS-bounded prefill and token-by-token decode through Qwen4GDNCache match bit-for-bit within float tolerance")
    func eosBoundaryPrefillVsSteppedCacheParity() throws {
        let model = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let caches = try model.newCache(parameters: nil)
        #expect(caches[1] is Qwen4GDNCache)
        #expect(caches[0] is Qwen4GDNCache)
        #expect(caches[3] is Qwen4QSACache)

        let eos: Int32 = 255
        let seq: [Int32] = [11, 22, eos, 33, 44, 55, eos, eos, 66, 77]
        let ple = try #require(model.model.layers[1].ple as? Qwen4MoePLEBlock)
        let hyperProbe = withRandomState(MLXRandom.RandomState(seed: 77)) {
            MLXRandom.normal([1, seq.count, model.configuration.base.hcCount * model.configuration.base.hiddenSize], dtype: .float32) * 0.2
        }
        let plePrefillCache = Qwen4GDNCache()
        let plePrefillOut = ple(hyperProbe, tokenIds: MLXArray(seq).reshaped(1, seq.count), cache: plePrefillCache)
        let pleStepCache = Qwen4GDNCache()
        var pleSteps: [MLXArray] = []
        for (i, token) in seq.enumerated() {
            pleSteps.append(ple(hyperProbe[0..., i ..< (i + 1), 0...], tokenIds: MLXArray([token]).reshaped(1, 1), cache: pleStepCache))
        }
        let pleSteppedOut = concatenated(pleSteps, axis: 1)
        eval(plePrefillOut, pleSteppedOut)
        let pleDiff = abs(plePrefillOut.asType(.float32) - pleSteppedOut.asType(.float32)).max().item(Float.self)
        #expect(pleDiff < 1e-5)

        let prefillCache = try model.newCache(parameters: nil)
        let prefillOut = model(MLXArray(seq).reshaped(1, seq.count), cache: prefillCache)

        let stepCache = try model.newCache(parameters: nil)
        var stepPieces: [MLXArray] = []
        for token in seq {
            stepPieces.append(model(MLXArray([token]).reshaped(1, 1), cache: stepCache))
        }
        let steppedOut = concatenated(stepPieces, axis: 1)
        eval(prefillOut, steppedOut)
        let maxDiff = abs(prefillOut.asType(.float32) - steppedOut.asType(.float32)).max().item(Float.self)
        #expect(maxDiff < 1e-4)

        let pGdn = try #require(prefillCache[1] as? Qwen4GDNCache)
        let sGdn = try #require(stepCache[1] as? Qwen4GDNCache)
        let pTok = try #require(pGdn[3])
        let sTok = try #require(sGdn[3])
        eval(pTok, sTok)
        #expect(pTok.asArray(Int64.self) == sTok.asArray(Int64.self))
    }
}

extension Qwen4MoeModelTests {
    @Test("Qwen4MoeVLModel forwards merged image embeddings and pleInputIds identically across chunked and full prefill")
    func vlmForwardAndChunkedPrefillSmoke() throws {
        let vlmCfg = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(Self.tinyVLMConfigJSON.utf8)).validated()
        let model = withRandomState(MLXRandom.RandomState(seed: 1205)) { Qwen4MoeVLModel(vlmCfg) }
        eval(model)

        let tokens = MLXArray([Int32(5), Int32(250), Int32(250), Int32(250), Int32(250), Int32(19), Int32(7)]).reshaped(1, 7)
        let vision = vlmCfg.base.visionConfig!
        let pixels = withRandomState(MLXRandom.RandomState(seed: 99)) {
            MLXRandom.normal([16, vision.inChannels * vision.temporalPatchSize * vision.patchSize * vision.patchSize], dtype: .float32) * 0.1
        }
        let frames = [THW(1, 4, 4)]
        let lmInput = LMInput(text: LMInput.Text(tokens: tokens), image: LMInput.ProcessedImage(pixels: pixels, frames: frames))

        let fullCache = try model.newCache(parameters: nil)
        let fullRes = try model.prepare(lmInput, cache: fullCache, state: nil, prefill: PrefillParameters(stepSize: 64))
        let chunkCache = try model.newCache(parameters: nil)
        let chunkRes = try model.prepare(lmInput, cache: chunkCache, state: nil, prefill: PrefillParameters(stepSize: 3))

        guard case .logits(let fullOut) = fullRes, case .logits(let chunkOut) = chunkRes else {
            Issue.record("Expected .logits from Qwen4MoeVLModel.prepare")
            return
        }
        let fullLast = fullOut.logits[0, -1, 0...].asType(.float32)
        let chunkLast = chunkOut.logits[0, -1, 0...].asType(.float32)
        eval(fullLast, chunkLast)
        let fullFinite = fullLast.asArray(Float.self).allSatisfy(\.isFinite)
        #expect(fullFinite)
        #expect(abs(fullLast - chunkLast).max().item(Float.self) < 1e-4)
    }

    @Test("UniversalModelConverter round-trips TinyModel.Family.qwen4Moe Dense -> affine:4:64 -> Dense BF16 (#546)")
    func universalConverterRoundTrip() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "qwen4moe-conv-\(UUID().uuidString)")
        let denseDir = root.appending(component: "dense")
        let q4Dir = root.appending(component: "q4")
        let backDir = root.appending(component: "back")
        try FileManager.default.createDirectory(at: denseDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let model = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        eval(Array(flat.values))
        try MLX.save(arrays: flat, url: denseDir.appending(component: "model.safetensors"))
        try Data(TinyModel.Family.qwen4MoeConfig.utf8).write(to: denseDir.appending(component: "config.json"))

        let target = try QuantizationTarget.parse("affine:4:64")
        let reqQ4 = ModelConversionRequest(source: denseDir.path, outputId: "local/qwen4moe-q4", target: target, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: reqQ4, sourceURL: denseDir, outputURL: q4Dir) { _ in }
        let detected = try UniversalSourceReader.detect(at: q4Dir)
        #expect(detected.format.contains("4:64") || detected.format.contains("affine"))

        let reloaded = Qwen4ExpModel(model.configuration)
        let q4Weights = try MLX.loadArrays(url: q4Dir.appending(component: "model.safetensors"))
        let sanitized = reloaded.sanitize(weights: q4Weights)
        try reloaded.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(reloaded)
        let logits = reloaded(MLXArray([Int32(4), Int32(12), Int32(25)]).reshaped(1, 3), cache: nil)
        eval(logits)
        let reloadedFinite = logits.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
        #expect(reloadedFinite)

        let reqBack = ModelConversionRequest(source: q4Dir.path, outputId: "local/qwen4moe-bf16", target: .denseBF16, stream: false)
        let resBack = try await UniversalModelConverter.convertToDirectory(request: reqBack, sourceURL: q4Dir, outputURL: backDir) { _ in }
        #expect(resBack.shards >= 1 && resBack.bytesAfter > 0)
    }

    @Test("Env-gated Python PyTorch parity check via BASALT_QWEN4_MOE_PARITY_DIR")
    func pythonParityFixtureWhenPresent() throws {
        guard let dirPath = ProcessInfo.processInfo.environment["BASALT_QWEN4_MOE_PARITY_DIR"], !dirPath.isEmpty else {
            return
        }
        let dir = URL(fileURLWithPath: dirPath)
        let cfgData = try Data(contentsOf: dir.appending(component: "config.json"))
        let model = try Qwen4ExpModel(configurationData: cfgData)
        let rawWeights = try MLX.loadArrays(url: dir.appending(component: "model.safetensors"))
        let sanitized = model.sanitize(weights: rawWeights)
        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.noUnusedKeys, .shapeMismatch])
        eval(model)

        let golden = try MLX.loadArrays(url: dir.appending(component: "golden.safetensors"))
        let inputIds = try #require(golden["input_ids"])
        let expectedPLE = try #require(golden["ple_output"])
        let hyperIn = try #require(golden["hyper_in"])
        let ple = try #require(model.model.layers[model.configuration.pleLayerIdx].ple as? Qwen4MoePLEBlock)
        let actualPLE = ple(hyperIn, tokenIds: inputIds, cache: nil)
        eval(actualPLE, expectedPLE)
        let pleDiff = abs(actualPLE.asType(.float32) - expectedPLE.asType(.float32)).max().item(Float.self)
        #expect(pleDiff < 1e-4)
    }
}

extension Qwen4MoeModelTests {
    static func makeHFRawWeights(
        from canonical: [String: MLXArray],
        config: Qwen4ExpConfiguration
    ) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        var headTables: [Int: MLXArray] = [:]
        for (key, value) in canonical {
            if key.hasPrefix("lm_head.") {
                out[key] = value
                continue
            }
            let suffix = key.hasPrefix("model.") ? String(key.dropFirst("model.".count)) : key
            if let range = suffix.range(of: ".ple.ple_embedding.ngram_embedding."),
               let dot = suffix[range.upperBound...].firstIndex(of: "."),
               let headIdx = Int(suffix[range.upperBound ..< dot]) {
                headTables[headIdx] = value
                continue
            }
            if suffix.hasSuffix(".conv1d.weight"), value.ndim == 3, value.dim(2) == 1 {
                out["model.language_model.\(suffix)"] = value.swappedAxes(1, 2)
                continue
            }
            out["model.language_model.\(suffix)"] = value
        }
        for layerIdx in 0 ..< config.base.numHiddenLayers where config.isMoELayer(layerIdx) {
            let mlp = "model.language_model.layers.\(layerIdx).mlp"
            if let g = out.removeValue(forKey: "\(mlp).switch_mlp.gate_proj.weight"),
               let u = out.removeValue(forKey: "\(mlp).switch_mlp.up_proj.weight") {
                out["\(mlp).experts.gate_up_proj"] = concatenated([g, u], axis: 1)
            }
            if let d = out.removeValue(forKey: "\(mlp).switch_mlp.down_proj.weight") {
                out["\(mlp).experts.down_proj"] = d
            }
        }
        let ordered = (0 ..< headTables.count).compactMap { headTables[$0] }
        let full = concatenated(ordered, axis: 0)
        let parts = 4
        let baseChunk = full.dim(0) / parts
        for p in 0 ..< parts {
            let start = p * baseChunk
            let end = p == parts - 1 ? full.dim(0) : start + baseChunk
            out["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_\(p).weight"] = full[start ..< end]
        }
        out["model.language_model.layers.1.ple.ple_embedding.layer_multipliers"] = MLXArray([Int64(1), 2, 3])
        out["mtp.layers.0.fc.weight"] = MLXArray.zeros([1, 1])
        return out
    }

    static func makeMLXLMPreFoldedWeights(
        from canonical: [String: MLXArray],
        config: Qwen4ExpConfiguration
    ) -> [String: MLXArray] {
        let foldSuffixes = [
            ".q_layernorm.weight", ".k_layernorm.weight", ".q_norm.weight", ".k_norm.weight",
            ".hc_norm.weight", ".norm_key.weight", ".norm_query.weight", ".norm_conv.weight",
        ]
        var out: [String: MLXArray] = [:]
        for (key, value) in canonical {
            if foldSuffixes.contains(where: { key.hasSuffix($0) }) {
                out[key] = (value.asType(.float32) + Float(1.0)).asType(value.dtype)
            } else {
                out[key] = value
            }
        }
        for layerIdx in 0 ..< config.base.numHiddenLayers {
            for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
                let prefix = "model.layers.\(layerIdx).\(hc)"
                if let down = out.removeValue(forKey: "\(prefix).input_mix_weight_down.weight"),
                   let inject = out.removeValue(forKey: "\(prefix).block_inject_weight.weight") {
                    out["\(prefix).input_mix_weight_down.weight"] = concatenated([down, inject], axis: 0)
                }
            }
        }
        return out
    }

    private static func verifyMultimodalPatchEmbedAndVisionTowerSanitize(textConfig: Qwen4ExpConfiguration) throws {
        let vlmCfg = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(Self.tinyVLMConfigJSON.utf8)).validated()
        let v = vlmCfg.base.visionConfig!
        let flatPatch = MLXRandom.normal([v.hiddenSize, v.inChannels * v.temporalPatchSize * v.patchSize * v.patchSize], dtype: .float32)
        let visionNorm = MLXArray.ones([v.hiddenSize], dtype: .float32) * 2.0
        let raw: [String: MLXArray] = [
            "vision_tower.patch_embed.proj.weight": flatPatch,
            "vision_tower.blocks.0.norm1.weight": visionNorm,
            "model.layers.0.attn_hyper_connection.hc_norm.weight": MLXArray.ones([vlmCfg.base.hcCount * vlmCfg.base.hiddenSize]),
            "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight": MLXArray.zeros([vlmCfg.base.hcLowrank + vlmCfg.base.hcCount, 4]),
            "model.layers.0.attn_hyper_connection.input_mix_weight_down.scales": MLXArray.ones([vlmCfg.base.hcLowrank + vlmCfg.base.hcCount, 1]),
            "model.layers.0.attn_hyper_connection.input_mix_weight_down.biases": MLXArray.zeros([vlmCfg.base.hcLowrank + vlmCfg.base.hcCount, 1]),
            "model.layers.0.attn_hyper_connection.input_mix_weight_down.global_scale": MLXArray([Float(1.5)]),
        ]
        let san = Qwen4Checkpoint.sanitizeMultimodal(raw, config: vlmCfg.base, pleConvKernelSize: textConfig.pleConvKernelSize)
        #expect(san["model.visual.patch_embed.proj.weight"]?.shape == [v.hiddenSize, v.temporalPatchSize, v.patchSize, v.patchSize, v.inChannels])
        let preservedNorm = try #require(san["model.visual.blocks.0.norm1.weight"])
        eval(preservedNorm)
        #expect(abs(preservedNorm - visionNorm).max().item(Float.self) < 1e-6)
        #expect(san["model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight"]?.dim(0) == vlmCfg.base.hcCount)
        #expect(san["model.language_model.layers.0.attn_hyper_connection.block_inject_weight.scales"]?.dim(0) == vlmCfg.base.hcCount)
        #expect(san["model.language_model.layers.0.attn_hyper_connection.block_inject_weight.biases"]?.dim(0) == vlmCfg.base.hcCount)
        #expect(san["model.language_model.layers.0.attn_hyper_connection.block_inject_weight.global_scale"] != nil)
    }

    private static func verifySSDParity(bits: Int?, groupSize: Int?, useHFShardNames: Bool) throws {
        let resident = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let ssd = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let pleResident = try #require(resident.model.layers[1].ple as? Qwen4MoePLEBlock)
        let pleSSD = try #require(ssd.model.layers[1].ple as? Qwen4MoePLEBlock)

        var shardTensors: [String: MLXArray] = [:]
        let baseKey = "model.layers.1.ple.ple_embedding.ngram_embedding"
        if let bits, let groupSize {
            var qUpdates: [(String, Module)] = []
            for (h, emb) in pleResident.pleEmbedding.ngramEmbedding.enumerated() {
                let qEmb = try #require(emb.toQuantized(groupSize: groupSize, bits: bits, mode: .affine) as? QuantizedEmbedding)
                qUpdates.append(("\(baseKey).\(h)", qEmb))
                shardTensors["\(baseKey).\(h).weight"] = qEmb.weight
                shardTensors["\(baseKey).\(h).scales"] = qEmb.scales
                if let b = qEmb.biases { shardTensors["\(baseKey).\(h).biases"] = b }
            }
            try FlintModel.applyLeafModuleUpdatesChecked(qUpdates, in: resident)
        } else if useHFShardNames {
            let full = concatenated(pleResident.pleEmbedding.ngramEmbedding.map(\.weight), axis: 0).asType(.bfloat16)
            for emb in pleResident.pleEmbedding.ngramEmbedding {
                emb.update(parameters: ModuleParameters.unflattened([("weight", emb.weight.asType(.bfloat16))]))
            }
            let chunk = full.dim(0) / 4
            for s in 0 ..< 4 {
                let start = s * chunk
                let end = s == 3 ? full.dim(0) : start + chunk
                shardTensors["\(baseKey).shard_\(s).weight"] = full[start ..< end]
            }
        }
        eval(Array(shardTensors.values))
        let dir = FileManager.default.temporaryDirectory.appending(path: "qwen4moe-ssd-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let shardURL = dir.appending(component: "model.safetensors")
        try MLX.save(arrays: shardTensors, url: shardURL)

        let store = try NGramRowStore(shards: [shardURL], config: NGramRowStoreConfig(layerID: 1))
        defer { store.close() }
        for (h, emb) in pleSSD.pleEmbedding.ngramEmbedding.enumerated() {
            emb.update(parameters: ModuleParameters.unflattened([("weight", MLXArray.zeros(like: emb.weight))]))
            _ = h
        }
        ssd.attachNGramRowStore(store, layerIdx: 1)

        let prompt = MLXArray([Int32(3), Int32(19), Int32(255), Int32(41), Int32(7), Int32(128)]).reshaped(1, 6)
        let rLogits = resident(prompt, cache: nil)
        let sLogits = ssd(prompt, cache: nil)
        eval(rLogits, sLogits)
        #expect(abs(rLogits.asType(.float32) - sLogits.asType(.float32)).max().item(Float.self) < 1e-5)
    }
}

extension Qwen4MoeModelTests {
    static let tinyVLMConfigJSON = """
        {"model_type": "qwen4_moe", "image_token_id": 250, "video_token_id": 251,
         "vision_start_token_id": 252, "vision_end_token_id": 253, "language_model_only": false,
         "text_config": \(TinyModel.Family.qwen4MoeConfig),
         "vision_config": {"model_type": "qwen4_moe", "depth": 2, "hidden_size": 32, "intermediate_size": 64,
          "num_heads": 4, "in_channels": 3, "patch_size": 2, "temporal_patch_size": 2,
          "spatial_merge_size": 2, "num_position_embeddings": 16, "out_hidden_size": 64}}
        """

    private static let hfQwen4MoeConfigJSON = """
        {
          "architectures": ["Qwen4MoeForConditionalGeneration"],
          "image_token_id": 248056, "language_model_only": false, "model_type": "qwen4_moe",
          "text_config": {
            "attention_bias": false, "bos_token_id": 248044, "dtype": "bfloat16", "eos_token_id": 248044,
            "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 256, "head_dim": 256,
            "heads_per_ngram": 8, "hidden_act": "silu", "hidden_size": 2048, "indexer_budget": 2048,
            "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1, "indexer_n_heads": 4,
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
            "linear_num_value_heads": 32, "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 512,
            "max_position_embeddings": 1048576, "model_type": "qwen4_moe_text", "moe_intermediate_size": 512,
            "mtp": {"hybrid": true, "layer_types": ["full_attention"], "num_hidden_layers": 1, "rope_theta": 10000000},
            "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false,
            "ngram_size": 3, "ngram_vocab_size_base": 10000000, "num_attention_heads": 16, "num_experts": 256,
            "num_experts_per_tok": 8, "num_hidden_layers": 40, "num_key_value_heads": 2,
            "output_gate_type": "sigmoid", "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048, "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
            "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
            "shared_expert_intermediate_size": 512, "split_ngram_parts": 128, "tie_word_embeddings": false, "vocab_size": 248320
          },
          "tie_word_embeddings": false, "video_token_id": 248057,
          "vision_config": {
            "depth": 27, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152, "in_channels": 3,
            "intermediate_size": 4304, "model_type": "qwen4_moe", "num_heads": 16,
            "num_position_embeddings": 2304, "out_hidden_size": 2048, "patch_size": 16,
            "spatial_merge_size": 2, "temporal_patch_size": 2
          },
          "vision_end_token_id": 248054, "vision_start_token_id": 248053
        }
        """

    private static let mlxCommunity4BitConfigJSON = """
        {
          "architectures": ["Qwen4MoeForConditionalGeneration"],
          "eos_token_id": [248046, 248044], "image_token_id": 248056, "language_model_only": false,
          "model_type": "qwen4_moe",
          "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
          "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"},
          "text_config": {
            "attention_bias": false, "bos_token_id": 248044, "eos_token_id": 248044,
            "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 256, "head_dim": 256,
            "heads_per_ngram": 8, "hidden_act": "silu", "hidden_size": 2048, "indexer_budget": 2048,
            "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1, "indexer_n_heads": 4,
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
            "linear_num_value_heads": 32, "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 512,
            "model_type": "qwen4_moe_text", "moe_intermediate_size": 512, "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": false, "ngram_size": 3, "ngram_vocab_size_base": 10000000,
            "num_attention_heads": 16, "num_experts": 256, "num_experts_per_tok": 8, "num_hidden_layers": 40,
            "num_key_value_heads": 2, "output_gate_type": "sigmoid", "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048, "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
            "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
            "shared_expert_intermediate_size": 512, "split_ngram_parts": 128, "tie_word_embeddings": false, "vocab_size": 248320
          },
          "vision_config": {
            "depth": 27, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152, "in_channels": 3,
            "intermediate_size": 4304, "model_type": "qwen4_moe_vision", "num_heads": 16,
            "num_position_embeddings": 2304, "out_hidden_size": 2048, "patch_size": 16,
            "spatial_merge_size": 2, "temporal_patch_size": 2
          }
        }
        """

    private static let mlxCommunity3BitTextConfigJSON = """
        {
          "architectures": ["Qwen4MoeForConditionalGeneration"],
          "eos_token_id": [248046, 248044], "language_model_only": false, "model_type": "qwen4_moe",
          "quantization": {"group_size": 64, "bits": 3, "mode": "affine"},
          "quantization_config": {"group_size": 64, "bits": 3, "mode": "affine"},
          "text_config": {
            "attention_bias": false, "bos_token_id": 248044, "eos_token_id": 248044,
            "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 256, "head_dim": 256,
            "heads_per_ngram": 8, "hidden_act": "silu", "hidden_size": 2048, "indexer_budget": 2048,
            "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1, "indexer_n_heads": 4,
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
            "linear_num_value_heads": 32, "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 512,
            "model_type": "qwen4_moe_text", "moe_intermediate_size": 512, "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": false, "ngram_size": 3, "ngram_vocab_size_base": 10000000,
            "num_attention_heads": 16, "num_experts": 256, "num_experts_per_tok": 8, "num_hidden_layers": 40,
            "num_key_value_heads": 2, "output_gate_type": "sigmoid", "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048, "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
            "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
            "shared_expert_intermediate_size": 512, "split_ngram_parts": 128, "tie_word_embeddings": false, "vocab_size": 248320
          }
        }
        """
}
