import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

enum LatentMLA {
    enum Variant: String, CaseIterable, Sendable {
        case base, lowRankQuery, noYarn, wideValue, quantizedPerHead, combined, quantizedCombined
    }

    struct Prompt: Sendable, CustomTestStringConvertible {
        let length: Int
        let cuts: [Int]
        var testDescription: String { "\(length) tokens cut at \(cuts)" }
    }

    struct Decoded {
        let tokens: [Int32]
        let logits: MLXArray
    }

    static let layers = 3

    static func prompt(_ length: Int) -> [Int32] {
        (0 ..< length).map { DeepseekV3Tests.tokens[$0 % DeepseekV3Tests.tokens.count] }
    }

    static func config(_ variant: Variant) throws -> Data {
        var config = try #require(JSONSerialization.jsonObject(with: Data(TinyModel.Family.deepseekV3.config.utf8)) as? [String: Any])
        switch variant {
        case .lowRankQuery: config["q_lora_rank"] = 16
        case .noYarn: config["rope_scaling"] = NSNull()
        case .wideValue: config["v_head_dim"] = 48
        case .quantizedPerHead: config["qk_nope_head_dim"] = 32
        case .base, .combined, .quantizedCombined: break
        }
        return try JSONSerialization.data(withJSONObject: config)
    }

    static func fresh(_ data: Data) throws -> DeepseekV3Model {
        let built = try withRandomState(MLXRandom.RandomState(seed: 924)) {
            let model = try TinyModel.Family.deepseekV3.model(data)
            TinyModel.seedSpecialParameters(model, family: .deepseekV3)
            return model
        }
        return try #require(built as? DeepseekV3Model)
    }

    static func model(_ variant: Variant) throws -> DeepseekV3Model {
        let data = try config(variant)
        var model = try fresh(data)
        switch variant {
        case .quantizedPerHead:
            quantize(model: model, groupSize: 32, bits: 4, mode: .affine) { path, _ in path.hasSuffix("embed_q") || path.hasSuffix("unembed_out") }
        case .combined, .quantizedCombined:
            model = try combined(from: model, data: data)
            if variant == .quantizedCombined {
                quantize(model: model, groupSize: 32, bits: 4, mode: .affine) { path, module in path.hasSuffix("kv_b_proj") && module is Linear }
            }
        case .base, .lowRankQuery, .noYarn, .wideValue: break
        }
        try model.prepare()
        eval(model)
        return model
    }

    static func combined(from source: DeepseekV3Model, data: Data) throws -> DeepseekV3Model {
        var weights = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
        for layer in 0 ..< layers {
            let prefix = "model.layers.\(layer).self_attn"
            let rawKeys = weights.removeValue(forKey: "\(prefix).embed_q.weight")
            let rawValues = weights.removeValue(forKey: "\(prefix).unembed_out.weight")
            let keys = try #require(rawKeys).swappedAxes(-1, -2)
            let values = try #require(rawValues)
            weights["\(prefix).kv_b_proj.weight"] = concatenated([keys, values], axis: 1).reshaped(-1, keys.dim(-1))
        }
        let model = try fresh(data)
        try model.update(parameters: ModuleParameters.unflattened(model.sanitize(weights: weights)), verify: .all)
        return model
    }

    static func prefill(_ model: DeepseekV3Model, _ prompt: [Int32], cuts: [Int], cache: [KVCache]) -> MLXArray {
        let bounds = [0] + cuts + [prompt.count]
        let chunks = zip(bounds, bounds.dropFirst()).map { start, end in
            model(MLXArray(Array(prompt[start ..< end]))[.newAxis], cache: cache).asType(.float32)
        }
        return concatenated(chunks, axis: 1)
    }

    static func greedy(_ model: DeepseekV3Model, after logits: MLXArray, cache: [KVCache], steps: Int) -> Decoded {
        var last = logits
        var tokens: [Int32] = []
        var rows: [MLXArray] = []
        for _ in 0 ..< steps {
            let token = argMax(last[0, -1], axis: -1).item(Int32.self)
            tokens.append(token)
            last = model(MLXArray([token])[.newAxis], cache: cache).asType(.float32)
            rows.append(last)
        }
        return Decoded(tokens: tokens, logits: concatenated(rows, axis: 1))
    }

    static func decode(_ model: DeepseekV3Model, latent: Bool, prompt: Prompt, steps: Int = 32) throws -> (Decoded, [KVCache]) {
        model.latentKVCache = latent
        defer { model.latentKVCache = true }
        let cache = try model.newCache(parameters: nil)
        let prefilled = prefill(model, Self.prompt(prompt.length), cuts: prompt.cuts, cache: cache)
        let decoded = greedy(model, after: prefilled, cache: cache, steps: steps)
        let firstToken = argMax(prefilled[0, -1], axis: -1).item(Int32.self)
        return (Decoded(tokens: [firstToken] + decoded.tokens, logits: concatenated([prefilled, decoded.logits], axis: 1)), cache)
    }

    static func relativeGap(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a - b).max().item(Float.self) / abs(b).max().item(Float.self)
    }

    static func bytes(_ cache: [KVCache]) -> Int {
        cache.flatMap { $0.state }.reduce(0) { $0 + $1.nbytes }
    }

    static func prefilled(_ model: DeepseekV3Model, latent: Bool, length: Int) throws -> [KVCache] {
        model.latentKVCache = latent
        defer { model.latentKVCache = true }
        let cache = try model.newCache(parameters: nil)
        eval(prefill(model, prompt(length), cuts: [], cache: cache))
        return cache
    }
}

@Suite("deepseek_v3 latent MLA (#924): the cache holds c_kv and the shared k_pe; one query attends in the absorbed form, a chunk expands the latent per head, and both match the per-head expanded cache of earlier releases on the tiny fixture", .serialized)
struct DeepseekV3LatentMLATests {
    static let prompts = [
        LatentMLA.Prompt(length: 20, cuts: []), LatentMLA.Prompt(length: 20, cuts: [3, 11]),
        LatentMLA.Prompt(length: 20, cuts: [1, 7, 8, 19]), LatentMLA.Prompt(length: 80, cuts: [70]),
    ]

    @Test("Against the expanded cache, the latent cache gives the same greedy token at every prompt position and over 32 decode steps, and logits within max|Δ|/max|ref| < 1e-4 in float32, for q_lora_rank null and 16, YaRN on and off, v_head_dim below and above qk_nope_head_dim, and float, quantized per-head and float or quantized kv_b_proj weights",
          arguments: LatentMLA.Variant.allCases, DeepseekV3LatentMLATests.prompts)
    func latentMatchesExpanded(variant: LatentMLA.Variant, prompt: LatentMLA.Prompt) throws {
        let model = try LatentMLA.model(variant)
        let (expanded, _) = try LatentMLA.decode(model, latent: false, prompt: prompt)
        let (latent, cache) = try LatentMLA.decode(model, latent: true, prompt: prompt)
        let gap = LatentMLA.relativeGap(latent.logits, expanded.logits)
        #expect(gap < 1e-4, "\(variant) \(prompt.testDescription): relative gap \(gap)")
        #expect(latent.tokens == expanded.tokens)
        #expect(argMax(latent.logits, axis: -1).asArray(Int32.self) == argMax(expanded.logits, axis: -1).asArray(Int32.self))
        #expect(cache.allSatisfy { $0.state.first?.dim(1) == 1 && $0.offset == prompt.length + 32 })
    }

    @Test("A kv_b_proj checkpoint is kept as one Linear and sliced per head: its logits match the same weights split into embed_q and unembed_out within 1e-5, and prepare refuses a kv_b_proj with a bias")
    func combinedMatchesPerHead() throws {
        let prompt = LatentMLA.Prompt(length: 20, cuts: [3])
        let (perHead, _) = try LatentMLA.decode(try LatentMLA.model(.base), latent: true, prompt: prompt, steps: 8)
        let combined = try LatentMLA.model(.combined)
        let (sliced, _) = try LatentMLA.decode(combined, latent: true, prompt: prompt, steps: 8)
        #expect(LatentMLA.relativeGap(sliced.logits, perHead.logits) < 1e-5)
        #expect(sliced.tokens == perHead.tokens)
        let names = Set(combined.parameters().flattened().map(\.0))
        #expect(names.contains("model.layers.0.self_attn.kv_b_proj.weight") && !names.contains("model.layers.0.self_attn.embed_q.weight"))
        let mla = MLAConfig(heads: 4, kvLoraRank: 32, qkNopeHeadDim: 24, qkRopeHeadDim: 8, vHeadDim: 16, ropeScaling: nil)
        #expect(throws: (any Error).self) { try MLAProjections.combined(Linear(32, 160, bias: true)).validate(mla, context: "test") }
    }

    @Test("A latent cache saved to a prompt-cache file and stored in the prompt-cache tree comes back as [1, 1, n, 32] latents and [1, 1, n, 8] RoPE keys and decodes the same 32 greedy tokens with bitwise-equal logits")
    func promptCacheRoundTrips() throws {
        let model = try LatentMLA.model(.base)
        let tokens = LatentMLA.prompt(40)
        let cache = try model.newCache(parameters: nil)
        let last = LatentMLA.prefill(model, tokens, cuts: [], cache: cache)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("latent-mla-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try savePromptCache(url: url, cache: cache)
        let (restored, _) = try loadPromptCache(url: url)
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 30))
        tree.checkedStore("ns", tokens: tokens.map(Int.init), cache: PromptCache(cache.map { $0.copy() }))
        let lease = try tree.required("ns", for: tokens.map(Int.init) + [0])
        let shapes = Array(repeating: [[1, 1, 40, 32], [1, 1, 40, 8]], count: LatentMLA.layers)
        #expect(restored.map { $0.state.map { $0.shape } } == shapes)
        #expect(lease.cache.layers.map { $0.state.map { $0.shape } } == shapes)
        let original = LatentMLA.greedy(model, after: last, cache: cache, steps: 32)
        for copy in [restored, lease.cache.layers] {
            let replayed = LatentMLA.greedy(model, after: last, cache: copy, steps: 32)
            #expect(replayed.tokens == original.tokens)
            #expect(DiskFixture.identical(replayed.logits, original.logits))
        }
        _ = consume lease
    }

    @Test("Rewinding k drafted tokens with trim(k) leaves the latent at the prompt length, and the k tokens verified again as one chunk (the expanded form) give the logits of the k absorbed single steps within 1e-4 and the same greedy tokens",
          arguments: [2, 4, 8])
    func trimRewindsTheLatent(drafted k: Int) throws {
        let model = try LatentMLA.model(.wideValue)
        let tokens = LatentMLA.prompt(24)
        let cache = try model.newCache(parameters: nil)
        let last = LatentMLA.prefill(model, tokens, cuts: [], cache: cache)
        let drafted = LatentMLA.greedy(model, after: last, cache: cache, steps: k)
        #expect(cache.map { $0.trim(k) } == Array(repeating: k, count: LatentMLA.layers))
        #expect(cache.allSatisfy { $0.offset == tokens.count && $0.state.first?.dim(2) == tokens.count })
        let verified = model(MLXArray(drafted.tokens)[.newAxis], cache: cache).asType(.float32)
        #expect(LatentMLA.relativeGap(verified, drafted.logits) < 1e-4)
        #expect(argMax(verified, axis: -1).asArray(Int32.self) == argMax(drafted.logits, axis: -1).asArray(Int32.self))
    }

    @Test("Batched decode joins latent caches of different lengths into BatchKVCache rows with left padding, and each row's next-token logits match its solo decode within 1e-4")
    func batchedDecodeJoinsLatentRows() throws {
        let model = try LatentMLA.model(.base)
        let rows = [LatentMLA.prompt(20), Array(LatentMLA.prompt(31).dropFirst(19))].map { MLXArray($0) }
        for (index, row) in rows.enumerated() {
            let batched = try BatchProbe.row(model, rows, target: index)
            let solo = try BatchProbe.solo(model, row)
            #expect(LatentMLA.relativeGap(batched, solo) < 1e-4, "row \(index)")
        }
    }

    @Test("The latent cache stores 3 layers × (32 + 8) float32 values per token, what KVCacheGeometry reads from the fixture config, against 3 layers × 4 heads × (32 + 16) in the expanded form")
    func cacheBytesPerToken() throws {
        let model = try LatentMLA.model(.base)
        let latent = try LatentMLA.prefilled(model, latent: true, length: 20)
        let expanded = try LatentMLA.prefilled(model, latent: false, length: 20)
        let config = try #require(JSONSerialization.jsonObject(with: Data(TinyModel.Family.deepseekV3.config.utf8)) as? [String: Any])
        let geometry = try #require(KVCacheGeometry(config: config))
        #expect(LatentMLA.bytes(latent) == 3 * (32 + 8) * 4 * 20)
        #expect(Double(LatentMLA.bytes(latent)) == geometry.elementsPerToken * 4 * 20)
        #expect(LatentMLA.bytes(expanded) == 3 * 4 * (32 + 16) * 4 * 20)
    }

    @Test("--kv-bits on deepseek_v3 is refused before load with a message that names the latent cache; the family no longer verifies Quest; a config with an odd qk_rope_head_dim is refused by validation")
    func refusals() throws {
        for modelType in ["deepseek_v3", "deepseek-v3"] {
            do {
                try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: modelType, path: "gigachat")
                Issue.record("expected a --kv-bits refusal on \(modelType)")
            } catch {
                #expect(error.localizedDescription.contains("MLA latent"))
            }
            #expect(ModelCapabilities.of(modelType: modelType)?.allows(.quest) == false)
        }
        try JSONDecoder.json5().decode(DeepseekV3Configuration.self, from: LatentMLA.config(.base)).validateModelConfiguration()
        let odd = try JSONDecoder.json5().decode(
            DeepseekV3Configuration.self, from: Data(TinyModel.Family.deepseekV3.config.replacingOccurrences(of: "\"qk_rope_head_dim\": 8", with: "\"qk_rope_head_dim\": 7").utf8))
        #expect(throws: (any Error).self) { try odd.validateModelConfiguration() }
        let validModel = try LatentMLA.model(.base)
        try MLXInferenceEngine.validateLoadedModel(validModel, modelPath: "gigachat")
        let badModel = try LatentMLA.model(.combined)
        badModel.update(parameters: ModuleParameters.unflattened([
            ("model.layers.0.self_attn.kv_b_proj.weight", MLXArray.zeros([16, 32], dtype: .float32)),
        ]))
        let err = #expect(throws: BasaltError.self) { try MLXInferenceEngine.validateLoadedModel(badModel, modelPath: "gigachat") }
        if case .modelConfigurationInvalid(let path, let reason) = err {
            #expect(path == "gigachat" && reason.contains("deepseek_v3"))
        } else {
            Issue.record("expected modelConfigurationInvalid, got \(String(describing: err))")
        }
    }
}
