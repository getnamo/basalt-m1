@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing

private enum MirageTestFixtures {
    static let officialConfigJSON = """
        {
          "model_type": "mirage",
          "architecture": {
            "text": 8192,
            "dim": 512,
            "kv_heads": 2,
            "qk_dim": 48,
            "v_dim": 64,
            "dec_layers": 8,
            "taps": 3,
            "lanes": 4,
            "sites": [3, 7],
            "orders": [2, 3],
            "slots": 18432,
            "hashes": 2,
            "rope": 100000.0,
            "canvas": 512,
            "stem": [32, 64, 128, 256, 512],
            "body_layers": 16,
            "hconv_kernel": 65,
            "mix_kernel": 3,
            "attn_layers": 12,
            "attn_heads": 4,
            "attn_kv_heads": 1,
            "attn_qk_dim": 32,
            "attn_v_dim": 64,
            "enc_rope": 10000.0,
            "registers": 4,
            "pooled_slots": true,
            "grn": true,
            "neck": true,
            "level_memory": true,
            "conv_norm": true,
            "max_tokens": 1536,
            "buckets": [512, 1024, 1536],
            "detections": 64,
            "regions": 32,
            "reads": 8,
            "stride": 8,
            "dense_dim": 128,
            "reader_dim": 384,
            "reader_blocks": 4,
            "read_width": 320,
            "pad": 0,
            "eos": 1,
            "bos": 2,
            "dtype": "float32"
          },
          "training_step": 1100000,
          "cact_bits": 2,
          "cact_bits_map": {"embedding": 4, "mhc": 4, "default": 2}
        }
        """

    static let conv4DWKeys: Set<String> = [
        "w0", "dw_1", "dw_2", "dw_3", "dw_4",
        "dw_gate", "dw_value", "dw_down",
        "dw_0", "neck_dw", "proto_dw_0", "proto_dw_1", "coef_dw_0", "coef_dw_1",
        "mix_0", "mix_1", "mix_2", "mix_3",
    ]

    static func makeRawCactusWeights(from model: MirageModel, decLayers: Int) -> [String: MLXArray] {
        eval(model)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        var raw: [String: MLXArray] = [:]
        var stackBlockBuckets: [String: [Int: MLXArray]] = [:]
        var mhcBuckets: [String: [Int: MLXArray]] = [:]
        for (key, value) in flat {
            if key == "embedding.weight" {
                raw["embedding/embedding"] = value
            } else if key == "vision_encoder.registers" || key == "vision_encoder.level_gates" {
                raw[String(key.dropFirst("vision_encoder.".count))] = value
            } else if key == "vision_encoder.enc_norm.scale" {
                raw["enc_norm/scale"] = value
            } else if key == "decoder.final_norm.scale" {
                raw["stack/final_norm/scale"] = value
            } else if key.hasPrefix("decoder.layers.") {
                collectDecoderBucket(key: key, value: value, blockBuckets: &stackBlockBuckets, mhcBuckets: &mhcBuckets)
            } else {
                raw[rawKeyFromMLX(key)] = rawValueFromMLX(key: key, value: value)
            }
        }
        flushBuckets(stackBlockBuckets, prefix: "stack/layers/block/", decLayers: decLayers, into: &raw)
        flushBuckets(mhcBuckets, prefix: "stack/", decLayers: decLayers, into: &raw)
        eval(Array(raw.values))
        return raw
    }

    private static func collectDecoderBucket(
        key: String,
        value: MLXArray,
        blockBuckets: inout [String: [Int: MLXArray]],
        mhcBuckets: inout [String: [Int: MLXArray]]
    ) {
        let rest = String(key.dropFirst("decoder.layers.".count))
        guard let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]) else { return }
        let tail = String(rest[rest.index(after: dot)...])
        if tail.hasPrefix("block.") {
            let sub = String(tail.dropFirst("block.".count))
            if sub.hasSuffix(".weight") {
                let rawSub = String(sub.dropLast(".weight".count)).replacingOccurrences(of: ".", with: "/") + "/kernel"
                blockBuckets[rawSub, default: [:]][idx] = value.ndim == 2 ? value.transposed(1, 0) : value
            } else {
                let rawSub = sub.replacingOccurrences(of: ".", with: "/")
                let squeezed = (rawSub == "attn_gate" || rawSub == "cross_gate") ? value.squeezed(axis: 0) : value
                blockBuckets[rawSub, default: [:]][idx] = squeezed
            }
        } else {
            let squeezed = (tail == "mhc_a_pre" || tail == "mhc_a_post" || tail == "mhc_a_res") ? value.squeezed(axis: 0) : value
            mhcBuckets[tail, default: [:]][idx] = squeezed
        }
    }

    private static func flushBuckets(
        _ buckets: [String: [Int: MLXArray]], prefix: String, decLayers: Int, into raw: inout [String: MLXArray]
    ) {
        for (subKey, slices) in buckets {
            let ordered = (0 ..< decLayers).compactMap { slices[$0] }
            if ordered.count == decLayers {
                raw[prefix + subKey] = stacked(ordered, axis: 0)
            }
        }
    }

    private static func rawKeyFromMLX(_ key: String) -> String {
        var stripped = key
        if stripped.hasPrefix("vision_encoder.") {
            stripped = String(stripped.dropFirst("vision_encoder.".count))
        }
        let parts = stripped.split(separator: ".").map(String.init)
        var remapped: [String] = []
        var i = 0
        while i < parts.count {
            if ["body", "top", "engrams", "level_norm"].contains(parts[i]), i + 1 < parts.count, Int(parts[i + 1]) != nil {
                remapped.append("\(parts[i])_\(parts[i + 1])")
                i += 2
            } else {
                remapped.append(parts[i])
                i += 1
            }
        }
        if remapped.last == "weight" {
            let stem = remapped.dropLast()
            if let last = stem.last, conv4DWKeys.contains(last) {
                return stem.joined(separator: "/")
            }
            return stem.joined(separator: "/") + "/kernel"
        }
        return remapped.joined(separator: "/")
    }

    private static func rawValueFromMLX(key: String, value: MLXArray) -> MLXArray {
        guard key.hasSuffix(".weight") else { return value }
        if value.ndim == 4 { return value.transposed(1, 2, 3, 0) }
        if value.ndim == 2 { return value.transposed(1, 0) }
        return value
    }

    static func explicitSequencyWalsh(size n: Int) -> [[Float]] {
        let bits = Int(log2(Double(n)).rounded())
        let scale = 1.0 / Float(n).squareRoot()
        func bitRev(_ v: Int) -> Int {
            var x = v
            var r = 0
            for _ in 0 ..< bits {
                r = (r << 1) | (x & 1)
                x >>= 1
            }
            return r
        }
        return (0 ..< n).map { j in
            let s = bitRev(j ^ (j >> 1))
            return (0 ..< n).map { k in
                (s & k).nonzeroBitCount.isMultiple(of: 2) ? scale : -scale
            }
        }
    }
}

@Suite("Cactus-Compute/mirage architecture, math, checkpoint sanitize, and TinyModel parity (#1258)", .serialized)
struct MirageModelTests {
    @Test("Official Cactus-Compute/mirage config.json decodes and validates, and invalid configs throw BasaltError")
    func configurationDecodeAndValidation() throws {
        let decoder = JSONDecoder.json5()
        let full = try decoder.decode(MirageConfiguration.self, from: Data(MirageTestFixtures.officialConfigJSON.utf8)).validated()
        #expect(full.modelType == "mirage")
        #expect(full.architecture.dim == 512)
        #expect(full.architecture.numHeads == 8)
        #expect(full.architecture.kvHeads == 2)
        #expect(full.architecture.qkDim == 48)
        #expect(full.architecture.vDim == 64)
        #expect(full.architecture.decLayers == 8)
        #expect(full.architecture.vocabSize == 8299)
        #expect(full.architecture.engramSubDim == 128)
        #expect(full.architecture.hadamardBlockDims == (16, 32))

        let badKernel = MirageTestFixtures.officialConfigJSON.replacingOccurrences(of: "\"hconv_kernel\": 65", with: "\"hconv_kernel\": 64")
        let badLayers = MirageTestFixtures.officialConfigJSON.replacingOccurrences(of: "\"dec_layers\": 8", with: "\"dec_layers\": 0")
        let badSites = MirageTestFixtures.officialConfigJSON.replacingOccurrences(of: "\"sites\": [3, 7]", with: "\"sites\": [3, 9]")
        for invalid in [badKernel, badLayers, badSites] {
            #expect(throws: BasaltError.self) {
                let decoded = try decoder.decode(MirageConfiguration.self, from: Data(invalid.utf8))
                _ = try decoded.validated()
            }
        }
    }

    @Test("Sequency Walsh butterfly matches explicit Gray-code matrix, banded conv zero-pads edges, Sinkhorn is doubly stochastic, and CTC collapses across seams")
    func mathPrimitivesAndCTC() {
        let vec = MLXArray((0 ..< 16).map { Float($0) * 0.25 - 1.5 }).reshaped(1, 16)
        let fast = MirageMath.walshSequency(vec)
        let explicit = MirageTestFixtures.explicitSequencyWalsh(size: 16)
        let mat = MLXArray(explicit.flatMap { $0 }).reshaped(16, 16)
        let ref = matmul(vec, mat.T)
        #expect(MLX.abs(fast - ref).max().item(Float.self) < 1e-5)
        #expect(MLX.abs(MirageMath.walshSequency(fast) - vec).max().item(Float.self) < 1e-5)

        let grid = MirageMath.bandedIndexGrid(dim: 4, kernel: 3)
        let u = MLXArray([Float(1), 2, 3, 4]).reshaped(1, 4)
        let w = MLXArray([Float(1), 1, 1]).reshaped(1, 3)
        let weights = broadcast(w, to: [4, 3])
        let banded = MirageMath.bandedApply(u, weights: weights, indexGrid: grid, radius: 1).asArray(Float.self)
        #expect(zip(banded, [Float(3), 6, 9, 7]).allSatisfy { Swift.abs($0 - $1) < 1e-5 })

        let logits = MLXArray([Float(0.2), -0.4, 0.8, 0.1, 0.5, -0.1, 0.3, -0.7, 0.0, 0.9, -0.2, 0.4, -0.5, 0.2, 0.6, 0.3]).reshaped(1, 1, 4, 4)
        let ds = MirageMath.sinkhorn(logits, iterations: 20)
        #expect(MLX.abs(ds.sum(axis: -1) - Float(1)).max().item(Float.self) < 1e-4)
        #expect(MLX.abs(ds.sum(axis: -2) - Float(1)).max().item(Float.self) < 1e-4)

        let perm = MirageMath.numpyPermutation(n: 64, seed: 11)
        #expect(perm.count == 64 && Set(perm) == Set(0 ..< 64))
        #expect(MirageTextReader.collapseCTC([1, 1, 0, 1, 2, 2, 0, 2, 0, 3]) == [1, 1, 2, 2, 3])
    }

    @Test("TinyModel mirage forward, cached vs uncached decode, vision prepare, and text reader match shapes and parity (#228)")
    func tinyMirageForwardAndMultimodalPrepare() throws {
        let model = try #require(try TinyModel.make(.mirage) as? MirageModel)
        let prompt = [Int32(2), 14, 27, 45, 88, 12, 33]
        let input = MLXArray(prompt).reshaped(1, -1)
        let uncached = model(input, cache: nil)
        #expect(uncached.shape == [1, prompt.count, 256])
        #expect(MLX.isNaN(uncached).any().item(Bool.self) == false)

        let caches = try model.newCache(parameters: nil)
        var stepLogits: [MLXArray] = []
        for token in prompt {
            let out = model(MLXArray([token]).reshaped(1, 1), cache: caches)
            stepLogits.append(out)
        }
        let catSteps = concatenated(stepLogits, axis: 1)
        #expect(MLX.abs(uncached - catSteps).max().item(Float.self) < 1e-4)

        let nhwcImg = MLXArray.ones([1, 64, 64, 3], dtype: .float32) * Float(0.25)
        let nchwImg = nhwcImg.transposed(0, 3, 1, 2)
        let mmCache = try model.newCache(parameters: nil)
        let lmIn = LMInput(text: LMInput.Text(tokens: input), image: LMInput.ProcessedImage(pixels: nchwImg))
        let prep = try model.prepare(lmIn, cache: mmCache, state: nil, prefill: PrefillParameters(stepSize: 64))
        guard case .logits(let mmOut) = prep else {
            Issue.record("expected .logits from MirageModel.prepare")
            return
        }
        #expect(mmOut.logits.shape == [1, 1, 256])
        #expect(MLX.isNaN(mmOut.logits).any().item(Bool.self) == false)
        let nextOut = model(LMInput.Text(tokens: MLXArray([Int32(9)]).reshaped(1, 1)), cache: mmCache, state: mmOut.state)
        #expect(nextOut.logits.shape == [1, 1, 256])

        let crop = MLXArray.ones([1, 48, 64, 3], dtype: .float32) * Float(0.1)
        let ctc = model.reader(crop)
        #expect(ctc.shape == [1, 16, 32])
    }

    @Test("Raw Cactus-Compute/mirage safetensors keys sanitize cleanly to MirageModel and match MLX forward output")
    func rawCheckpointSanitizeRoundTrip() throws {
        let base = try #require(try TinyModel.make(.mirage) as? MirageModel)
        let rawWeights = MirageTestFixtures.makeRawCactusWeights(from: base, decLayers: base.configuration.architecture.decLayers)
        let reloaded = try MirageModel(configurationData: Data(MirageModel.tinyConfigJSON.utf8))
        let mapped = reloaded.sanitize(weights: rawWeights)
        try reloaded.update(parameters: ModuleParameters.unflattened(mapped), verify: [.all])
        eval(reloaded)

        let tokens = MLXArray([Int32(2), 19, 44, 71, 8]).reshaped(1, -1)
        let refOut = base(tokens, cache: nil)
        let relOut = reloaded(tokens, cache: nil)
        #expect(MLX.abs(refOut - relOut).max().item(Float.self) < 1e-5)

        let img = MLXArray.ones([1, 64, 64, 3], dtype: .float32) * Float(0.3)
        let diffVision = MLX.abs(base.encodeImageMemory(pixels: img) - reloaded.encodeImageMemory(pixels: img)).max().item(Float.self)
        #expect(diffVision < 1e-5)
    }

    @Test("mirage is registered across LLM/VLM registries, ModelCapabilities, HFCoverage, and UniversalSourceReader")
    func registryCapabilitiesAndSourceDetection() async throws {
        await MLXInferenceEngine.registerAliases()
        #expect(await LLMTypeRegistry.shared.contains(MirageModel.modelType))
        #expect(await VLMTypeRegistry.shared.contains(MirageModel.modelType))

        let caps = try #require(ModelCapabilities.of(modelType: MirageModel.modelType))
        #expect(caps.allows(.promptCacheReuse))
        #expect(caps.allows(.speculativeLookup))
        #expect(!caps.allows(.kvQuantization))
        #expect(throws: BasaltError.self) {
            try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: MirageModel.modelType, path: "mirage")
        }

        #expect(HFSupportedModalities.classify(pipelineTag: nil, modelType: "mirage") == .imageTextToText)
        let entry = HFRepoSnapshotEntry(
            id: "Cactus-Compute/mirage",
            metadata: HFRepoMetadata(pipelineTag: "image-text-to-text", modelType: "mirage", tags: ["safetensors"])
        )
        #expect(HFReadinessClassifier.classify(entry: entry, loadableModelTypes: ["mirage"]) == .go)

        let dir = FileManager.default.temporaryDirectory.appending(path: "mirage-detect-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(MirageTestFixtures.officialConfigJSON.utf8).write(to: dir.appending(component: "config.json"))
        try Data(repeating: 0, count: 64).write(to: dir.appending(component: "mirage.safetensors"))
        let detected = try UniversalSourceReader.detect(at: dir)
        #expect(detected.format == "dense:bf16")
        #expect(detected.totalBytes == 64)
    }

    @Test("MirageLoader loads mirage.safetensors without tokenizer.json, falls back to byte tokenizer, and runs forward/decode (#1258)")
    func mirageLoaderWithoutTokenizerAndEngineLoad() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "mirage-loader-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let base = try #require(try TinyModel.make(.mirage) as? MirageModel)
        let rawWeights = MirageTestFixtures.makeRawCactusWeights(from: base, decLayers: base.configuration.architecture.decLayers)
        try Data(MirageModel.tinyConfigJSON.utf8).write(to: dir.appending(component: "config.json"))
        try save(arrays: rawWeights, metadata: ["format": "mirage"], url: dir.appending(component: "mirage.safetensors"))

        let nonMirageDir = dir.appending(component: "other")
        try FileManager.default.createDirectory(at: nonMirageDir, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen3"}"#.utf8).write(to: nonMirageDir.appending(component: "config.json"))
        #expect(try await MirageLoader.loadContainer(from: nonMirageDir) == nil)

        let container = try #require(try await MirageLoader.loadContainer(from: dir))
        let bosId = base.configuration.architecture.bos
        let eosId = base.configuration.architecture.eos
        let vocabSize = base.vocabularySize
        let (tokens, loadedLogits) = try await container.perform { context in
            let ids = context.tokenizer.encode(text: "hello", addSpecialTokens: true)
            #expect(ids.first == bosId)
            #expect(ids.allSatisfy { $0 >= 0 && $0 < vocabSize })
            #expect(context.tokenizer.decode(tokenIds: ids, skipSpecialTokens: true) == "hello")
            #expect(context.tokenizer.convertTokenToId("<eos>") == eosId)
            #expect(context.tokenizer.convertIdToToken(bosId) == "<bos>")
            let lmInput = try await context.processor.prepare(input: UserInput(prompt: "hi"))
            let caches = try context.model.newCache(parameters: nil)
            let out = context.model(lmInput.text, cache: caches, state: nil).logits
            eval(out)
            return (lmInput.text.tokens.asArray(Int32.self), out.asArray(Float.self))
        }
        let refOut = base(MLXArray(tokens).reshaped(1, -1), cache: nil)
        eval(refOut)
        let refLogits = refOut.asArray(Float.self)
        #expect(loadedLogits.count == refLogits.count)
        let maxDiff = zip(refLogits, loadedLogits).map { Swift.abs($0 - $1) }.max() ?? 0
        #expect(maxDiff < 1e-5)

        let engine = MLXInferenceEngine()
        try await engine.load(modelPath: dir.path)
        #expect(await engine.isLoaded)
        await engine.unloadCurrentModel()
    }
}
