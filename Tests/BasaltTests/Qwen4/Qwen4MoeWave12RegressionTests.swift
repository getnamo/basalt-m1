@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

enum Qwen4MoeWave12Fixtures {
    static func writeMinimalTokenizer(to directory: URL) throws {
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: directory.appending(component: "tokenizer_config.json"))
        try Data(#"{"model": {"type": "BPE", "vocab": {"<unk>": 0, "a": 1, "b": 2, "ab": 3, " ": 4}, "merges": ["a b"], "unk_token": "<unk>"}, "added_tokens": []}"#.utf8)
            .write(to: directory.appending(component: "tokenizer.json"))
    }

    static func writeMACaQQwen4MoeFixture(from model: Qwen4ExpModel, to directory: URL, packExperts: Bool = false) throws {
        try writeMinimalTokenizer(to: directory)
        var tensors = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        eval(Array(tensors.values))
        let targetKey = "model.layers.0.mlp.shared_expert.gate_proj"
        let rawWeight = tensors.removeValue(forKey: "\(targetKey).weight")
        let weight = try #require(rawWeight)
        let spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
        let preScale = MLXArray.ones([weight.dim(1)], dtype: .bfloat16)
        let rotated = MACaQMath.rotateBlocks(weight.asType(.float32), blockSize: spec.hadamardBlock).asType(.bfloat16)
        let (wq, scales, biases) = MLX.quantized(rotated, groupSize: spec.groupSize, bits: spec.bits, mode: .affine)
        tensors["\(targetKey).weight"] = wq
        tensors["\(targetKey).scales"] = scales
        tensors["\(targetKey).biases"] = biases
        tensors["\(targetKey).pre_scale"] = preScale

        var quantEntries: [String: Any] = ["bits": 4, "group_size": 32, "mode": "affine"]
        let ple = try #require(model.model.layers[1].ple as? Qwen4MoePLEBlock)
        let pleBase = "model.layers.1.ple.ple_embedding.ngram_embedding"
        for h in 0 ..< ple.pleEmbedding.ngramEmbedding.count {
            let rawW = tensors.removeValue(forKey: "\(pleBase).\(h).weight")
            let w = try #require(rawW)
            let (pw, ps, pb) = MLX.quantized(w.asType(.bfloat16), groupSize: 64, bits: 4, mode: .affine)
            tensors["\(pleBase).\(h).weight"] = pw
            tensors["\(pleBase).\(h).scales"] = ps
            tensors["\(pleBase).\(h).biases"] = pb
            quantEntries["\(pleBase).\(h)"] = ["bits": 4, "group_size": 64, "mode": "affine"]
        }
        let experts = packExperts ? quantizeExperts(&tensors, spec: spec) : []
        eval(Array(tensors.values))
        try MLX.save(arrays: tensors, url: directory.appending(component: "model.safetensors"))

        var cfgObj = try #require(try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen4MoeConfig.utf8)) as? [String: Any])
        cfgObj["quantization"] = quantEntries
        cfgObj["quantization_config"] = quantEntries
        let specDict: [String: Any] = [
            "bits": spec.bits, "group_size": spec.groupSize, "mode": spec.mode, "hadamard_block": spec.hadamardBlock,
        ]
        let modules = Dictionary(uniqueKeysWithValues: ([targetKey] + experts).map { ($0, specDict) })
        cfgObj[MACaQNativeLoader.configKey] = ["version": 1, "alpha": 0.5, "modules": modules]
        try JSONSerialization.data(withJSONObject: cfgObj, options: [.sortedKeys])
            .write(to: directory.appending(component: "config.json"))
    }
}

@Suite("Qwen4-35B-A3B Wave 12 self-fix regressions: Disk PLE, ExpertStreaming, MACaQ & PreFolded/Converter (#1205, #1213)", .serialized)
struct Qwen4MoeWave12LoaderAndConverterTests {
    @Test("E2E ExpertStreamingLoader and NGramRowStore disk PLE match resident logits")
    func e2eDiskPLEResidentAndStreamingLoaders() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "qwen4moe-e2e-ple-\(UUID().uuidString)")
        let denseDir = root.appending(component: "dense")
        let q4Dir = root.appending(component: "q4")
        try FileManager.default.createDirectory(at: denseDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let resident = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let flat = Dictionary(uniqueKeysWithValues: resident.parameters().flattened())
        eval(Array(flat.values))
        try MLX.save(arrays: flat, url: denseDir.appending(component: "model.safetensors"))
        try Data(TinyModel.Family.qwen4MoeConfig.utf8).write(to: denseDir.appending(component: "config.json"))
        try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: denseDir)

        let req = ModelConversionRequest(
            source: denseDir.path, outputId: "local/qwen4moe-q4", target: try QuantizationTarget.parse("affine:4:64"), stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: denseDir, outputURL: q4Dir) { _ in }

        let promptIDs: [Int32] = [4, 19, 255, 31]
        let prompt = MLXArray(promptIDs).reshaped(1, 4)
        let refLogits = resident(prompt, cache: nil).asType(.float32)
        eval(refLogits)
        let refValues = refLogits.asArray(Float.self)

        let diskContainer = try #require(await NGramRowStore.loadDiskPLEContainer(from: denseDir, tokenizerLoader: DefaultTokenizerLoader()))
        let diskValues = await diskContainer.perform { context -> [Float] in
            let qwen = context.model as! Qwen4ExpModel
            let ple = qwen.model.layers[1].ple as! Qwen4MoePLEBlock
            #expect(qwen.hasAttachedNGramRowStore && ple.pleEmbedding.ngramEmbedding.allSatisfy { $0.weight.shape == [1] })
            let out = qwen(MLXArray(promptIDs).reshaped(1, 4), cache: nil).asType(.float32)
            eval(out)
            return out.asArray(Float.self)
        }
        #expect(zip(refValues, diskValues).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) } < 1e-5)

        let q4Weights = try MLX.loadArrays(url: q4Dir.appending(component: "model.safetensors"))
        let q4Resident = try Qwen4ExpModel(configurationData: Data(contentsOf: q4Dir.appending(component: "config.json")))
        try q4Resident.update(parameters: ModuleParameters.unflattened(q4Resident.sanitize(weights: q4Weights)), verify: [.all])
        let q4RefLogits = q4Resident(prompt, cache: nil).asType(.float32)
        eval(q4RefLogits)
        let q4RefValues = q4RefLogits.asArray(Float.self)

        let streamContainer = try #require(await ExpertStreamingLoader.loadContainer(
            from: q4Dir, streaming: ExpertStreaming(), tokenizerLoader: DefaultTokenizerLoader()))
        let streamValues = await streamContainer.perform { context -> [Float] in
            let qwen = context.model as! Qwen4ExpModel
            let ple = qwen.model.layers[1].ple as! Qwen4MoePLEBlock
            #expect(ExpertStreamingLoader.isStreamingModel(qwen) && qwen.hasAttachedNGramRowStore)
            #expect(ple.pleEmbedding.ngramEmbedding.allSatisfy { $0.weight.shape == [1] })
            let out = qwen(MLXArray(promptIDs).reshaped(1, 4), cache: nil).asType(.float32)
            eval(out)
            return out.asArray(Float.self)
        }
        #expect(zip(q4RefValues, streamValues).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) } < 1e-4)
    }

    @Test("E2E MACaQ pleOnDisk and ModelFitAnalyzer.shouldAutoEnablePLEOnDisk match resident logits")
    func e2eMACaQDiskPLEAndAutoFitParity() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "qwen4moe-e2e-macaq-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let resident = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        try Qwen4MoeWave12Fixtures.writeMACaQQwen4MoeFixture(from: resident, to: root)
        let macaqTotal = try #require(FileManager.default.attributesOfItem(atPath: root.appending(component: "model.safetensors").path)[.size] as? Int64)
        let macaqPLE = ModelFitAnalyzer.ssdResidentBytes(in: root).rawValue
        let kvFloor = ModelFitAnalyzer.estimatedKVBytes(directory: root).rawValue
        #expect(macaqPLE > 0 && macaqPLE < macaqTotal)
        #expect(ModelFitAnalyzer.shouldAutoEnablePLEOnDisk(directory: root, workingSetBudget: ByteCount(macaqTotal + 2 * kvFloor - macaqPLE / 2)))
        #expect(!ModelFitAnalyzer.shouldAutoEnablePLEOnDisk(directory: root, workingSetBudget: ByteCount(macaqTotal * 3 + 2 * kvFloor)))

        let macaqResident = try #require(await MACaQNativeLoader.loadContainer(
            from: root, tokenizerLoader: DefaultTokenizerLoader(), pleOnDisk: false))
        let macaqDisk = try #require(await MACaQNativeLoader.loadContainer(
            from: root, tokenizerLoader: DefaultTokenizerLoader(), pleOnDisk: true))
        let promptIDs: [Int32] = [4, 19, 255, 31]
        let mrValues = await macaqResident.perform { context -> [Float] in
            let out = (context.model as! Qwen4ExpModel)(MLXArray(promptIDs).reshaped(1, 4), cache: nil).asType(.float32)
            eval(out)
            return out.asArray(Float.self)
        }
        let mdValues = await macaqDisk.perform { context -> [Float] in
            let qwen = context.model as! Qwen4ExpModel
            let ple = qwen.model.layers[1].ple as! Qwen4MoePLEBlock
            #expect(qwen.hasAttachedNGramRowStore && ple.pleEmbedding.ngramEmbedding.allSatisfy { $0.weight.shape == [1] })
            let out = qwen(MLXArray(promptIDs).reshaped(1, 4), cache: nil).asType(.float32)
            eval(out)
            return out.asArray(Float.self)
        }
        #expect(zip(mrValues, mdValues).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) } < 1e-5)
    }

    @Test("isPreFoldedMLXLMCheckpoint matrix and sliceEngramPLEShards .shards. + global_scale behave accurately")
    func preFoldedDetectionMatrixAndEngramShardSlicing() throws {
        let baseModel = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let cfg = baseModel.configuration
        let canonical = Dictionary(uniqueKeysWithValues: baseModel.parameters().flattened())
        eval(Array(canonical.values))

        let hfRaw = Qwen4MoeModelTests.makeHFRawWeights(from: canonical, config: cfg)
        let mlxText = Qwen4MoeModelTests.makeMLXLMPreFoldedWeights(from: canonical, config: cfg)
        var mlxMultimodal: [String: MLXArray] = [:]
        for (k, v) in mlxText {
            mlxMultimodal[k.hasPrefix("model.") ? "model.language_model." + k.dropFirst("model.".count) : k] = v
        }
        var pvMACaQ: [String: MLXArray] = [:]
        for (k, v) in canonical {
            pvMACaQ[k.hasPrefix("model.") ? "model.language_model." + k.dropFirst("model.".count) : k] = v
        }

        #expect(!Qwen4Checkpoint.isPreFoldedMLXLMCheckpoint(hfRaw, config: cfg.base))
        #expect(!Qwen4Checkpoint.isPreFoldedMLXLMCheckpoint(pvMACaQ, config: cfg.base))
        #expect(Qwen4Checkpoint.isPreFoldedMLXLMCheckpoint(mlxText, config: cfg.base))
        #expect(Qwen4Checkpoint.isPreFoldedMLXLMCheckpoint(mlxMultimodal, config: cfg.base))

        let sizes = Qwen4PLEHashCore.headVocabSizes(
            ngramVocabSizeBase: cfg.ngramVocabSizeBase!, totalHeads: cfg.totalEngramHeads, pleLayerIndex: 0)
        let totalRows = sizes.reduce(0, +)
        let headDim = cfg.pleEmbeddingDim / cfg.totalEngramHeads
        let half = totalRows / 2
        let baseKey = "model.layers.1.ple.ple_embedding.ngram_embedding"
        var sharded: [String: MLXArray] = [
            "\(baseKey).shards.0.weight": MLXArray.zeros([half, headDim], dtype: .uint32),
            "\(baseKey).shards.1.weight": MLXArray.ones([totalRows - half, headDim], dtype: .uint32),
            "\(baseKey).shards.0.scales": MLXArray.ones([half, 1], dtype: .uint8),
            "\(baseKey).shards.1.scales": MLXArray.ones([totalRows - half, 1], dtype: .uint8),
            "\(baseKey).shards.0.global_scale": MLXArray(Float(2.5)),
        ]
        Qwen4Checkpoint.sanitizeMoEAndPLE(&sharded, config: cfg, textPrefix: "model")
        #expect(sharded["\(baseKey).shards.0.weight"] == nil)
        for h in 0 ..< cfg.totalEngramHeads {
            #expect(sharded["\(baseKey).\(h).weight"]?.dim(0) == sizes[h])
            #expect(sharded["\(baseKey).\(h).scales"]?.dim(0) == sizes[h])
            let gs = try #require(sharded["\(baseKey).\(h).global_scale"])
            eval(gs)
            #expect(abs(gs.item(Float.self) - 2.5) < 1e-6)
        }
    }

    @Test("UniversalModelConverter converts HF bare 3D experts.gate_up_proj / down_proj on qwen4_moe end-to-end (#546)")
    func hfBare3DExpertUniversalConverter() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "qwen4moe-hf3d-\(UUID().uuidString)")
        let (hfDir, q4Dir, bf16Dir) = (root.appending(component: "hf"), root.appending(component: "q4"), root.appending(component: "bf16"))
        try FileManager.default.createDirectory(at: hfDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let baseModel = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let cfg = baseModel.configuration
        let canonical = Dictionary(uniqueKeysWithValues: baseModel.parameters().flattened())
        eval(Array(canonical.values))
        try MLX.save(arrays: Qwen4MoeModelTests.makeHFRawWeights(from: canonical, config: cfg), url: hfDir.appending(component: "model.safetensors"))
        try Data(TinyModel.Family.qwen4MoeConfig.utf8).write(to: hfDir.appending(component: "config.json"))

        let reqQ4 = ModelConversionRequest(
            source: hfDir.path, outputId: "local/qwen4moe-hf-q4", target: try QuantizationTarget.parse("affine:4:64"), stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: reqQ4, sourceURL: hfDir, outputURL: q4Dir) { _ in }
        let q4Weights = try MLX.loadArrays(url: q4Dir.appending(component: "model.safetensors"))
        #expect(q4Weights["model.language_model.layers.0.mlp.experts.gate_up_proj.weight"]?.dtype == .uint32)
        #expect(q4Weights["model.language_model.layers.0.mlp.experts.down_proj.weight"]?.dtype == .uint32)

        let reloaded = Qwen4ExpModel(cfg)
        try reloaded.update(parameters: ModuleParameters.unflattened(reloaded.sanitize(weights: q4Weights)), verify: [.all])
        eval(reloaded)
        let logits = reloaded(MLXArray([Int32(4), Int32(12), Int32(25)]).reshaped(1, 3), cache: nil)
        eval(logits)
        let allFinite = logits.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
        #expect(allFinite)

        let reqBack = ModelConversionRequest(source: q4Dir.path, outputId: "local/qwen4moe-hf-bf16", target: .denseBF16, stream: false)
        let resBack = try await UniversalModelConverter.convertToDirectory(request: reqBack, sourceURL: q4Dir, outputURL: bf16Dir) { _ in }
        #expect(resBack.shards >= 1 && resBack.bytesAfter > 0)
        let backWeights = try MLX.loadArrays(url: bf16Dir.appending(component: "model.safetensors"))
        #expect(backWeights["model.language_model.layers.0.mlp.experts.gate_up_proj.weight"]?.dtype == .bfloat16)
        let bf16Reloaded = Qwen4ExpModel(cfg)
        try bf16Reloaded.update(parameters: ModuleParameters.unflattened(bf16Reloaded.sanitize(weights: backWeights)), verify: [.all])
    }
}

@Suite("Qwen4-35B-A3B Wave 12 self-fix regressions: GDNCache rewind, MTP, NGramRowStore & Multi-PLE (#1205, #1213)", .serialized)
struct Qwen4MoeWave12SpeculativeAndGuardTests {
    @Test("Qwen4GDNCache Engram PLE speculative trim/rewind matches plain forward across all 4 slots")
    func qwen4GDNCacheEngramRewindParity() throws {
        let model = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let (prompt, accepted, rejected, probe): ([Int32], [Int32], [Int32], [Int32]) = ([3, 12, 27, 8], [19, 41], [77, 88], [15])
        let refCache = try model.newCache(parameters: nil)
        _ = model(MLXArray(prompt)[.newAxis], cache: refCache)
        _ = model(MLXArray(accepted)[.newAxis], cache: refCache)
        let refLogits = model(MLXArray(probe)[.newAxis], cache: refCache).asType(.float32)

        let specCache = try model.newCache(parameters: nil)
        _ = model(MLXArray(prompt)[.newAxis], cache: specCache)
        _ = model(MLXArray(accepted + rejected)[.newAxis], cache: specCache)
        for layer in specCache { #expect(layer.trim(rejected.count) == rejected.count) }
        let specLogits = model(MLXArray(probe)[.newAxis], cache: specCache).asType(.float32)
        eval(refLogits, specLogits)
        #expect(abs(refLogits - specLogits).max().item(Float.self) < 1e-4)

        let refGdn = try #require(refCache[1] as? Qwen4GDNCache)
        let specGdn = try #require(specCache[1] as? Qwen4GDNCache)
        #expect(refGdn.offset == specGdn.offset)
        for slot in 0 ..< 4 {
            let (r, s) = (try #require(refGdn[slot]).asType(.float32), try #require(specGdn[slot]).asType(.float32))
            eval(r, s)
            #expect(abs(r - s).max().item(Float.self) < 1e-4)
        }
    }

    @Test("MTPSpeculativeTokenIterator matches plain greedy decode on TinyModel qwen4Moe")
    func qwen4MTPSpeculativeParity() throws {
        let model = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let prompt: [Int32] = [3, 12, 27, 8]
        let drafter = withRandomState(MLXRandom.RandomState(seed: 1205)) {
            GreedyDraftingMTPDrafter(Qwen4ExpMTPDraftModel(model.configuration))
        }
        eval(drafter.inner.parameters())
        let plainCaches = try model.newCache(parameters: nil)
        var logits = model(MLXArray(prompt)[.newAxis], cache: plainCaches)
        var expectedTokens: [Int] = []
        for _ in 0 ..< 12 {
            let next = argMax(logits[0, -1, 0...], axis: -1)
            eval(next)
            let tok = Int(next.item(Int32.self))
            expectedTokens.append(tok)
            logits = model(MLXArray([Int32(tok)])[.newAxis], cache: plainCaches)
        }
        for blockSize in [2, 4] {
            var iterator = try MTPSpeculativeTokenIterator(
                input: LMInput(tokens: MLXArray(prompt)),
                mainModel: model,
                drafter: drafter,
                parameters: GenerateParameters(maxTokens: 12, temperature: 0),
                blockSize: blockSize
            )
            var actualTokens: [Int] = []
            while let tok = iterator.next() { actualTokens.append(tok) }
            #expect(actualTokens == expectedTokens)
        }
    }

    @Test("NGramRowStore normalizes prefixes and rejects nvfp4, global_scale, and FIFO paths")
    func ngramFailClosedNVFP4GlobalScaleAndFIFO() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "qwen4moe-guards-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let shardURL = dir.appending(component: "model.safetensors")
        let baseKey = "model.layers.1.ple.ple_embedding.ngram_embedding"
        let (wq, scales, biases) = MLX.quantized(MLXArray.ones([8, 64], dtype: .bfloat16), groupSize: 64, bits: 4, mode: .affine)
        eval(wq, scales, biases!)
        try MLX.save(arrays: ["\(baseKey).0.weight": wq, "\(baseKey).0.scales": scales, "\(baseKey).0.biases": biases!], url: shardURL)

        let normConfig: [String: Any] = [
            "model_type": "qwen4_moe_text",
            "quantization": ["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.0": ["bits": 4, "group_size": 64, "mode": "affine"]],
        ]
        try JSONSerialization.data(withJSONObject: normConfig).write(to: dir.appending(component: "config.json"))
        let okStore = try NGramRowStore(shards: [shardURL])
        #expect(okStore.index.quantization == NGramQuantization(groupSize: 64, bits: 4, mode: .affine))
        okStore.close()

        #expect(throws: BasaltError.self) {
            _ = try NGramRowStore(shards: [shardURL], config: NGramRowStoreConfig(quantization: NGramQuantization(groupSize: 16, bits: 4, mode: .nvfp4)))
        }
        let nvfp4Config: [String: Any] = [
            "model_type": "qwen4_moe_text",
            "quantization": ["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.0": ["bits": 4, "group_size": 16, "mode": "nvfp4"]],
        ]
        try JSONSerialization.data(withJSONObject: nvfp4Config).write(to: dir.appending(component: "config.json"))
        #expect(throws: BasaltError.self) { _ = try NGramRowStore(shards: [shardURL]) }

        let gsURL = dir.appending(component: "gs.safetensors")
        try MLX.save(arrays: ["\(baseKey).0.weight": wq, "\(baseKey).0.scales": scales, "\(baseKey).0.global_scale": MLXArray(Float(1.0))], url: gsURL)
        #expect(throws: BasaltError.self) { _ = try NGramRowStore(shards: [gsURL]) }

        let fifoURL = dir.appending(component: "pipe.safetensors")
        #expect(Darwin.mkfifo(fifoURL.path, 0o600) == 0)
        #expect(throws: BasaltError.self) { _ = try OwnedFileDescriptor(opening: fifoURL) }
    }

    @Test("Qwen4Configuration encodes VLM fields, capabilities subtract .mtp on VLM, and multi-layer PLE attaches cleanly")
    func qwen4ConfigVisionRoundTripAndMultiLayerPLE() throws {
        let vlmCfg = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(Qwen4MoeModelTests.tinyVLMConfigJSON.utf8)).validated()
        let decodedBase = try JSONDecoder().decode(Qwen4Configuration.self, from: try JSONEncoder().encode(vlmCfg.base))
        #expect(decodedBase.visionConfig == vlmCfg.base.visionConfig)
        #expect(decodedBase.imageTokenId == vlmCfg.base.imageTokenId && decodedBase.videoTokenId == vlmCfg.base.videoTokenId)
        #expect(decodedBase.visionStartTokenId == vlmCfg.base.visionStartTokenId && decodedBase.visionEndTokenId == vlmCfg.base.visionEndTokenId)

        let multiJSON = TinyModel.Family.qwen4MoeConfig.replacingOccurrences(of: "\"ple_layer_ids\": [2]", with: "\"ple_layer_ids\": [1, 2]")
        let multiCfg = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(multiJSON.utf8)).validated()
        let multiModel = Qwen4ExpModel(multiCfg)
        let vlmModel = Qwen4MoeVLModel(vlmCfg)
        #expect(ModelCapabilities.of(modelType: "qwen4_moe")?.resolving(for: vlmModel).allows(.mtp) == false)
        #expect(ModelCapabilities.of(modelType: "qwen4_moe_text")?.resolving(for: multiModel).allows(.mtp) == true)

        let dir = FileManager.default.temporaryDirectory.appending(path: "qwen4moe-multi-ple-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let shardURL = dir.appending(component: "model.safetensors")
        let baseKey = "model.layers.1.ple.ple_embedding.ngram_embedding"
        let (wq, scales, biases) = MLX.quantized(MLXArray.ones([8, 64], dtype: .bfloat16), groupSize: 64, bits: 4, mode: .affine)
        eval(wq, scales, biases!)
        try MLX.save(arrays: ["\(baseKey).0.weight": wq, "\(baseKey).0.scales": scales, "\(baseKey).0.biases": biases!], url: shardURL)
        let store0 = try NGramRowStore(shards: [shardURL], config: NGramRowStoreConfig(layerID: 0))
        let store1 = try NGramRowStore(shards: [shardURL], config: NGramRowStoreConfig(layerID: 1))
        defer { store0.close(); store1.close() }
        multiModel.attachNGramRowStore(store0, layerIdx: 0)
        multiModel.attachNGramRowStore(store1, layerIdx: 1)
        #expect(multiModel.hasAttachedNGramRowStore)
        multiModel.attachNGramRowStore(nil, layerIdx: nil)
        #expect(!multiModel.hasAttachedNGramRowStore)
    }

    @Test("ServeCommand.chatResidentBytes subtracts on-disk PLE shards from resident plan without --expert-streaming")
    func serveCommandChatResidentBytesSubtractsDiskPLE() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "qwen4moe-serve-plan-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let resident = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        try Qwen4MoeWave12Fixtures.writeMACaQQwen4MoeFixture(from: resident, to: root)
        let weights = ByteCount(ServeCommand.weightBytes(root.path))
        let pleBytes = ModelFitAnalyzer.ssdResidentBytes(in: root, perLayerTableOnDisk: true)
        let kvFloor = ModelFitAnalyzer.estimatedKVBytes(directory: root).rawValue
        #expect(pleBytes > .zero && pleBytes < weights)

        let pleOnlyBudget = ByteCount(weights.rawValue + 2 * kvFloor - pleBytes.rawValue / 2)
        let host = ExpertArenaHost(totalRAMBytes: pleOnlyBudget, availableMemoryBytes: pleOnlyBudget, metalWorkingSetBytes: pleOnlyBudget)
        let autoCmd = try ServeCommand.parse(["--model-path", root.path])
        let autoPlanned = autoCmd.chatResidentBytes(chatDirectory: root, weights: weights, budget: pleOnlyBudget.rawValue, kvBytes: .zero, host: host)
        #expect(autoPlanned == weights - pleBytes && autoPlanned < pleOnlyBudget)

        let tightBudget = weights - pleBytes / 2
        let explicitCmd = try ServeCommand.parse(["--model-path", root.path, "--experimental-ple-on-disk", "--no-expert-streaming"])
        let explicitPlanned = explicitCmd.chatResidentBytes(chatDirectory: root, weights: weights, budget: tightBudget.rawValue, kvBytes: .zero, host: host)
        #expect(explicitPlanned == weights - pleBytes && explicitPlanned < tightBudget)

        let relaxed = autoCmd.chatResidentBytes(chatDirectory: root, weights: weights, budget: weights.rawValue * 4 + 2 * kvFloor, kvBytes: .zero, host: host)
        #expect(relaxed == weights)
    }

    @Test("Qwen4ExpModel and ProbedTokenIterator handle rank-2 VLMProcessor tokens without triple-rank [1,1,N] reshape crash")
    func qwen4MoeRank2TokensPrefillAndDecodeParity() throws {
        let cfg = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(TinyModel.Family.qwen4MoeConfig.utf8)).validated()
        let model = Qwen4ExpModel(cfg)
        let promptIds = (0 ..< 38).map { Int32(1 + ($0 % 20)) }
        let rank1 = MLXArray(promptIds)
        let rank2 = rank1.expandedDimensions(axis: 0)

        let baselineIter = try ProbedTokenIterator(
            input: LMInput(tokens: rank1),
            model: model,
            parameters: GenerateParameters(maxTokens: 4, temperature: 0, prefill: .init(stepSize: 16))
        )
        let rank2ProbedIter = try ProbedTokenIterator(
            input: LMInput(tokens: rank2),
            model: model,
            parameters: GenerateParameters(maxTokens: 4, temperature: 0, prefill: .init(stepSize: 16))
        )
        let rank2StockIter = try TokenIterator(
            input: LMInput(tokens: rank2),
            model: model,
            parameters: GenerateParameters(maxTokens: 4, temperature: 0, prefill: .init(stepSize: 16))
        )
        let unchunkedProbedIter = try ProbedTokenIterator(
            input: LMInput(tokens: rank2),
            model: model,
            parameters: GenerateParameters(maxTokens: 4, temperature: 0, prefill: .init(stepSize: 512))
        )

        let expected = Array(baselineIter)
        #expect(expected.count == 4)
        #expect(Array(rank2ProbedIter) == expected)
        #expect(Array(rank2StockIter) == expected)
        #expect(Array(unchunkedProbedIter) == expected)
        #expect(LMInput.Text(tokens: rank1).batchedForForward.tokens.shape == [1, 38])
        #expect(LMInput.Text(tokens: rank2).batchedForForward.tokens.shape == [1, 38])
    }
}
