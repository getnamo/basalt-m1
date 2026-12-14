import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private struct RetNetReference {
    let weights: [String: MLXArray]
    let config: RetNetConfiguration

    init(_ model: RetNetModel) {
        weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.asType(.float32)) })
        config = model.configuration
    }

    func forward(_ tokens: [Int32]) throws -> MLXArray {
        var h = try weight("model.embeddings.weight")[MLXArray(tokens)]
        for layer in 0 ..< config.numHiddenLayers {
            let p = "model.layers.\(layer)."
            h = h + (try retention(try rmsNorm(h, p + "attn_norm.weight"), prefix: p + "attn."))
            let x = try rmsNorm(h, p + "mlp_norm.weight")
            let gated = silu(try linear(x, p + "mlp.gate_proj")) * (try linear(x, p + "mlp.up_proj"))
            h = h + (try linear(gated, p + "mlp.down_proj"))
        }
        return matmul(try rmsNorm(h, "model.norm.weight"), try weight("lm_head.weight").T)[.newAxis]
    }

    private func retention(_ x: MLXArray, prefix p: String) throws -> MLXArray {
        let (t, heads, dk, dv) = (x.dim(0), config.numHeads, config.headKDim, config.headVDim)
        let q = rotate(try linear(x, p + "q_proj").reshaped(t, heads, dk)) / Float(dk).squareRoot()
        let k = rotate(try linear(x, p + "k_proj").reshaped(t, heads, dk))
        let v = try linear(x, p + "v_proj").reshaped(t, heads, dv)
        let n = MLXArray((0 ..< t).map { Float($0) })
        let gammas = MLXArray((0 ..< heads).map { Float(1 - Foundation.pow(2.0, -5.0 - Double($0))) })
        let distance = n.reshaped(t, 1) - n.reshaped(1, t)
        let decay = MLX.pow(gammas.reshaped(heads, 1, 1), MLX.maximum(distance, MLXArray(Float(0)))) * tril(MLXArray.ones([t, t]))
        let scores = matmul(q.transposed(1, 0, 2), k.transposed(1, 2, 0)) * decay
        let o = matmul(scores, v.transposed(1, 0, 2)).transposed(1, 0, 2)
        let normed = o * rsqrt(mean(o * o, axis: -1, keepDims: true) + config.normEps) * (try weight(p + "g_norm_swish_gate.weight"))
        let g = try linear(x, p + "g_proj").reshaped(t, heads, dv)
        return try linear((normed * g * sigmoid(g)).reshaped(t, heads * dv), p + "o_proj")
    }

    private func rotate(_ x: MLXArray) -> MLXArray {
        let (t, d) = (x.dim(0), x.dim(2))
        let half = d / 2
        let inverse = MLXArray((0 ..< half).map { Float(1 / Foundation.pow(10_000.0, Double(2 * $0) / Double(d))) })
        let angles = MLXArray((0 ..< t).map { Float($0) }).reshaped(t, 1) * inverse.reshaped(1, half)
        let (cosine, sine) = (MLX.cos(angles).reshaped(t, 1, half), MLX.sin(angles).reshaped(t, 1, half))
        let (x1, x2) = (x[0..., 0..., ..<half], x[0..., 0..., half...])
        return concatenated([x1 * cosine - x2 * sine, x2 * cosine + x1 * sine], axis: -1)
    }

    private func rmsNorm(_ x: MLXArray, _ key: String) throws -> MLXArray {
        x * rsqrt(mean(x * x, axis: -1, keepDims: true) + config.normEps) * (try weight(key))
    }

    private func weight(_ key: String) throws -> MLXArray {
        try #require(weights[key], "Missing reference weight \(key)")
    }

    private func linear(_ x: MLXArray, _ key: String) throws -> MLXArray {
        matmul(x, try weight(key + ".weight").T)
    }
}

private struct ScalarRetention {
    let heads, steps, dk, dv: Int
    let q, k, v: [Float]

    func gamma(_ head: Int) -> Double { 1 - Foundation.pow(2.0, -5.0 - Double(head)) }

    func dot(_ head: Int, _ t: Int, _ s: Int) -> Double {
        (0 ..< dk).reduce(0.0) { $0 + Double(q[(head * steps + t) * dk + $1]) * Double(k[(head * steps + s) * dk + $1]) }
    }

    func output() -> [Float] {
        var out = [Float](repeating: 0, count: heads * steps * dv)
        for head in 0 ..< heads {
            for t in 0 ..< steps {
                for j in 0 ..< dv {
                    let sum = (0 ... t).reduce(0.0) { acc, s in
                        acc + Foundation.pow(gamma(head), Double(t - s)) * dot(head, t, s) * Double(v[(head * steps + s) * dv + j])
                    }
                    out[(head * steps + t) * dv + j] = Float(sum)
                }
            }
        }
        return out
    }

    func finalState() -> [Float] {
        var state = [Float](repeating: 0, count: heads * dk * dv)
        for head in 0 ..< heads {
            for d in 0 ..< dk {
                for j in 0 ..< dv {
                    let sum = (0 ..< steps).reduce(0.0) { acc, s in
                        acc + Foundation.pow(gamma(head), Double(steps - 1 - s))
                            * Double(k[(head * steps + s) * dk + d]) * Double(v[(head * steps + s) * dv + j])
                    }
                    state[(head * dk + d) * dv + j] = Float(sum)
                }
            }
        }
        return state
    }
}

@Suite("RetNet (fla-hub layout, MultiScaleRetention) model, retention op, recurrent cache, and registration (#816)", .serialized)
struct RetNetModelTests {
    static let tokens: [Int32] = [5, 19, 42, 7, 88, 13, 64, 21]
    static let longTokens: [Int32] = (0 ..< 72).map { Int32(($0 * 37 + 11) % 256) }

    static func model(adding extra: String = "") throws -> RetNetModel {
        try #require(try TinyModel.make(.retnet, adding: extra) as? RetNetModel)
    }

    static func relativeGap(_ got: MLXArray, _ reference: MLXArray) -> Float {
        MLX.abs(got - reference).max().item(Float.self) / max(MLX.abs(reference).max().item(Float.self), 1e-12)
    }

    @Test("The tiny fixture carries exactly the fla-hub checkpoint key set with the real layout's shapes scaled down, and the real retnet-1.3B-100B config resolves to its 2048/4096/2816 widths")
    func parameterShapesMirrorCheckpointKeys() throws {
        let model = try Self.model()
        let shapes = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        var expected: [String: [Int]] = ["model.embeddings.weight": [256, 64], "model.norm.weight": [64], "lm_head.weight": [256, 64]]
        for layer in 0 ..< 3 {
            let p = "model.layers.\(layer)."
            expected[p + "attn_norm.weight"] = [64]
            expected[p + "mlp_norm.weight"] = [64]
            expected[p + "attn.q_proj.weight"] = [64, 64]
            expected[p + "attn.k_proj.weight"] = [64, 64]
            expected[p + "attn.v_proj.weight"] = [128, 64]
            expected[p + "attn.g_proj.weight"] = [128, 64]
            expected[p + "attn.o_proj.weight"] = [64, 128]
            expected[p + "attn.g_norm_swish_gate.weight"] = [32]
            expected[p + "mlp.gate_proj.weight"] = [128, 64]
            expected[p + "mlp.up_proj.weight"] = [128, 64]
            expected[p + "mlp.down_proj.weight"] = [64, 128]
        }
        #expect(shapes == expected)

        let real = """
            {"model_type": "retnet", "hidden_size": 2048, "num_hidden_layers": 24, "num_heads": 8, "num_kv_heads": null,
             "expand_k": 1, "expand_v": 2, "hidden_ratio": 2, "intermediate_size": null, "hidden_act": "swish",
             "use_output_gate": true, "use_short_conv": false, "conv_size": 4, "share_conv_kernel": true, "feature_map": null,
             "elementwise_affine": true, "norm_eps": 1e-06, "rms_norm_eps": 1e-06, "fuse_norm": true, "tie_word_embeddings": false,
             "vocab_size": 32000, "bos_token_id": 1, "eos_token_id": 2, "max_position_embeddings": 2048, "attn": null, "attn_mode": "chunk"}
            """
        let config = try JSONDecoder.json5().decode(RetNetConfiguration.self, from: Data(real.utf8))
        #expect(config.keyDim == 2048 && config.valueDim == 4096 && config.headKDim == 256 && config.headVDim == 512)
        #expect(config.intermediateSize == 2816 && config.normEps == 1e-6 && !config.tieWordEmbeddings)
    }

    @Test("Full forward matches an independent quadratic-mask retention reference with hand-written rotate-half RoPE within 1e-4 relative and identical argmax ids (#228)")
    func matchesPlainMathReference() throws {
        let model = try Self.model()
        let logits = model(MLXArray(Self.longTokens)[.newAxis], cache: nil).asType(.float32)
        let reference = try RetNetReference(model).forward(Self.longTokens)
        #expect(Self.relativeGap(logits, reference) < 1e-4)
        #expect(argMax(logits, axis: -1).asArray(Int32.self) == argMax(reference, axis: -1).asArray(Int32.self))
    }

    @Test("Chunked prefill up to a cut point followed by one-token recurrent decode matches the single-pass forward within 1e-4 relative, across the 64-token chunk boundary", arguments: [1, 5, 63, 64, 70])
    func prefillThenDecodeMatchesSinglePass(cut: Int) throws {
        let model = try Self.model()
        let full = model(MLXArray(Self.longTokens)[.newAxis], cache: nil).asType(.float32)
        let cache = model.newCache(parameters: nil)
        var pieces = [model(MLXArray(Array(Self.longTokens[..<cut]))[.newAxis], cache: cache).asType(.float32)]
        pieces += Self.longTokens[cut...].map { model(MLXArray([$0])[.newAxis], cache: cache).asType(.float32) }
        let stepped = concatenated(pieces, axis: 1)
        #expect(Self.relativeGap(stepped, full) < 1e-4)
        #expect(argMax(stepped, axis: -1).asArray(Int32.self) == argMax(full, axis: -1).asArray(Int32.self))
        let config = model.configuration
        for layerCache in cache {
            let layer = try #require(layerCache as? RWKV7LayerCache)
            #expect(layer.offset == Self.longTokens.count)
            #expect(layer.stateMatrix?.shape == [1, config.numHeads, config.headKDim, config.headVDim])
            #expect(layer.prevTimeX == nil && layer.prevChannelX == nil)
        }
    }

    @Test("The retention op equals a plain-Swift scalar loop of o_t = sum over s <= t of gamma_h^(t-s) (q_t . k_s) v_s with gamma_h = 1 - 2^(-5-h), chunked, split and stepped, outputs and final state")
    func retentionMatchesScalarReference() throws {
        let (heads, steps, dk, dv) = (2, 70, 4, 3)
        let (q, k, v) = withRandomState(MLXRandom.RandomState(seed: 816)) {
            (MLXRandom.normal([1, heads, steps, dk]), MLXRandom.normal([1, heads, steps, dk]), MLXRandom.normal([1, heads, steps, dv]))
        }
        let scalar = ScalarRetention(heads: heads, steps: steps, dk: dk, dv: dv, q: q.asArray(Float.self), k: k.asArray(Float.self), v: v.asArray(Float.self))
        let expectedOut = MLXArray(scalar.output(), [1, heads, steps, dv])
        let expectedState = MLXArray(scalar.finalState(), [1, heads, dk, dv])
        let decay = RetNetOps.logDecay(heads: heads)
        let whole = RetNetOps.retention(q: q, k: k, v: v, state: nil, logDecay: decay)
        #expect(Self.relativeGap(whole.output, expectedOut) < 1e-4)
        #expect(Self.relativeGap(whole.state, expectedState) < 1e-4)

        let first = RetNetOps.retention(q: q[0..., 0..., ..<5], k: k[0..., 0..., ..<5], v: v[0..., 0..., ..<5], state: nil, logDecay: decay)
        let stepped = RetNetOps.retention(q: q[0..., 0..., 5 ..< 6], k: k[0..., 0..., 5 ..< 6], v: v[0..., 0..., 5 ..< 6], state: first.state, logDecay: decay)
        let rest = RetNetOps.retention(q: q[0..., 0..., 6...], k: k[0..., 0..., 6...], v: v[0..., 0..., 6...], state: stepped.state, logDecay: decay)
        #expect(Self.relativeGap(concatenated([first.output, stepped.output, rest.output], axis: 2), expectedOut) < 1e-4)
        #expect(Self.relativeGap(rest.state, expectedState) < 1e-4)
    }
}

extension RetNetModelTests {
    @Test("Cache copy isolates branches, state/metaState round-trips, a HybridPrefixSnapshot replays the suffix like a full prefill, and PromptCacheDiskStore skips the recurrent cache")
    func cacheCopyHybridSnapshotAndDiskStore() throws {
        let model = try Self.model()
        let prefix = Array(Self.tokens[..<5])
        let cache = model.newCache(parameters: nil)
        _ = model(MLXArray(prefix)[.newAxis], cache: cache)
        let cloned = cache.map { $0.copy() }
        let branchA = model(MLXArray([Int32(91)])[.newAxis], cache: cache).asType(.float32)
        let branchB = model(MLXArray([Int32(44)])[.newAxis], cache: cloned).asType(.float32)
        let referenceB = model(MLXArray(prefix + [44])[.newAxis], cache: nil)[0..., 5..., 0...].asType(.float32)
        #expect(Self.relativeGap(branchB, referenceB) < 1e-4)
        #expect(MLX.abs(branchA - branchB).max().item(Float.self) > 1e-4)

        let restored = cloned.map { source -> any KVCache in
            let target = RWKV7LayerCache()
            target.metaState = source.metaState
            target.state = source.state
            return target
        }
        let nextCloned = model(MLXArray([Int32(12)])[.newAxis], cache: cloned).asType(.float32)
        let nextRestored = model(MLXArray([Int32(12)])[.newAxis], cache: restored).asType(.float32)
        #expect(MLX.abs(nextCloned - nextRestored).max().item(Float.self) == 0)

        let longPrompt = Array(Self.longTokens[..<13])
        let promptCache = PromptCache(model.newCache(parameters: nil))
        #expect(promptCache.isHybrid)
        let head = try HybridPrefixSnapshot.prefillHead(
            MLXArray(longPrompt), into: promptCache, plan: CachedPrompt(boundary: 5), model: model, prefill: GenerateParameters().prefill
        )
        let kept = try #require(head.kept)
        #expect(kept.isSnapshot(of: 5))
        let suffix = model(MLXArray(Array(longPrompt[5...]))[.newAxis], cache: kept.layers).asType(.float32)
        let direct = model(MLXArray(longPrompt)[.newAxis], cache: nil)[0..., 5..., 0...].asType(.float32)
        #expect(Self.relativeGap(suffix, direct) < 1e-4)

        let directory = FileManager.default.temporaryDirectory.appending(path: "retnet-disk-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        var store = PromptCacheDiskStore(directory: directory, byteQuota: 1 << 30, retentionDays: 1)
        #expect(store.store(fingerprint: "fp", model: "tiny-retnet", namespace: "ns", tokens: prefix.map(Int.init), cache: kept) == nil)
    }

    @Test("Invalid or unsupported RetNet configs are refused with DecodingError", arguments: [
        #"{"vocab_size": 0, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 4}"#,
        #"{"vocab_size": 256, "hidden_size": 0, "num_hidden_layers": 2, "num_heads": 4}"#,
        #"{"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 0, "num_heads": 4}"#,
        #"{"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 0}"#,
        #"{"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 5}"#,
        #"{"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 64}"#,
        #"{"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 4, "expand_k": 1e300}"#,
        #"{"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 4, "expand_v": 0.01}"#,
        #"{"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 4, "hidden_ratio": -1}"#,
        #"{"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 4, "intermediate_size": 0}"#,
        #"{"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 4, "norm_eps": 0}"#,
        #"{"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 4, "num_kv_heads": 2}"#,
        #"{"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 4, "use_short_conv": true}"#,
        #"{"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 4, "feature_map": "swish"}"#,
        #"{"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 4, "use_output_gate": false}"#,
        #"{"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 4, "hidden_act": "powlu"}"#,
        #"{"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 4, "attn": {"layers": [1]}}"#,
        #"{"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2, "num_heads": 4, "attnres_block_size": 2}"#,
    ])
    func invalidConfigRefused(_ json: String) {
        #expect(throws: DecodingError.self) {
            _ = try RetNetModel(configurationData: Data(json.utf8))
        }
    }

    @Test("hidden_ratio follows fla GatedMLP: absent means 2, explicit null means 4, both rounded up to a multiple of 256")
    func hiddenRatioDefaultsFollowGatedMLP() throws {
        let absent = try JSONDecoder.json5().decode(RetNetConfiguration.self, from: Data(#"{"vocab_size": 8, "hidden_size": 2048}"#.utf8))
        let null = try JSONDecoder.json5().decode(RetNetConfiguration.self, from: Data(#"{"vocab_size": 8, "hidden_size": 2048, "hidden_ratio": null}"#.utf8))
        #expect(absent.intermediateSize == 2816)
        #expect(null.intermediateSize == 5632)
    }

    @Test("sanitize drops lm_head when embeddings are tied and maps the unfused g_norm key onto g_norm_swish_gate")
    func sanitizeHandlesTiedHeadAndUnfusedNorm() throws {
        let tied = try Self.model(adding: #""tie_word_embeddings": true, "#)
        #expect(tied.lmHead == nil)
        let sanitized = tied.sanitize(weights: [
            "lm_head.weight": MLXArray.ones([256, 64]),
            "model.layers.0.attn.g_norm.weight": MLXArray.ones([32]),
            "model.norm.weight": MLXArray.ones([64]),
        ])
        #expect(Set(sanitized.keys) == ["model.layers.0.attn.g_norm_swish_gate.weight", "model.norm.weight"])
        let logits = tied(MLXArray(Self.tokens)[.newAxis], cache: nil)
        #expect(logits.shape == [1, Self.tokens.count, 256])
    }

    @Test("LLMTypeRegistry registers retnet, basalt models types reports it loadable, ModelCapabilities classifies it as recurrent, and KVCacheGeometry declines it like rwkv7")
    func registryCapabilitiesAndGeometry() async throws {
        await MLXInferenceEngine.registerAliases()
        #expect(await LLMTypeRegistry.shared.contains("retnet"))
        let loadable = await MLXInferenceEngine.loadableModelTypes(among: ["retnet", "not_a_model"])
        #expect(loadable == ["retnet"])
        let created = try await LLMTypeRegistry.shared.createModel(configuration: Data(TinyModel.Family.retnet.config.utf8), modelType: "retnet")
        #expect(created is RetNetModel)
        let capabilities = try #require(ModelCapabilities.of(modelType: "retnet"))
        #expect(capabilities.allows(.promptCacheReuse))
        #expect(capabilities.allows(.grammarJumpForward))
        #expect(!capabilities.allows(.kvQuantization))
        #expect(throws: BasaltError.self) {
            try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: "retnet", path: "tiny-retnet")
        }
        let raw = try #require(JSONSerialization.jsonObject(with: Data(TinyModel.Family.retnet.config.utf8)) as? [String: Any])
        #expect(KVCacheGeometry(config: raw) == nil)
    }
}
