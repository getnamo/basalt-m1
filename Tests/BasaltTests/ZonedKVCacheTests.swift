import Foundation
import Testing
import MLX
import MLXLMCommon
import MLXLLM
import MLXNN
@testable import BasaltCore
@testable import BasaltInference

@Suite("Zoned KV cache")
struct ZonedKVCacheTests {
    static let zones = KVZones(sinkTokens: 4, windowTokens: 8, migrationStep: 4)
    static let (kvHeads, heads, dim) = (2, 4, 64)

    static func tokens(_ count: Int, seed: UInt64) -> MLXArray {
        MLXRandom.normal([1, kvHeads, count, dim], key: MLXRandom.key(seed)).asType(.float16)
    }

    static func queries(_ count: Int, seed: UInt64) -> MLXArray {
        MLXRandom.normal([1, heads, count, dim], key: MLXRandom.key(seed)).asType(.float16)
    }

    static let precisions = [KVPrecision.q8, .q4, .k8v4, .k8v4h]

    static func roundTripped(_ x: MLXArray, bits: Int) -> MLXArray {
        let q = quantized(x, groupSize: 64, bits: bits)
        return dequantized(q.wq, scales: q.scales, biases: q.biases, groupSize: 64, bits: bits)
    }

    static func rotated(_ x: MLXArray) -> MLXArray {
        hadamardTransform(x.asType(.float32)).asType(x.dtype)
    }

    static func roundTrippedValues(_ x: MLXArray, _ precision: KVPrecision) -> MLXArray {
        precision.rotatesValues
            ? rotated(roundTripped(rotated(x), bits: precision.valueBits))
            : roundTripped(x, bits: precision.valueBits)
    }

    static func middleBytes(_ cache: ZonedKVCache) -> Int {
        cache.state.dropFirst(2).reduce(0) { $0 + $1.nbytes }
    }

    static func counts(_ cache: ZonedKVCache) -> [Int] {
        [cache.sinkCount, cache.quantizedCount, cache.windowCount]
    }

    static func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    @Test("The first sink tokens and the last window tokens stay exact; the tokens between them are quantized, moved one step at a time")
    func zonesFillInOrder() {
        let cache = ZonedKVCache(zones: Self.zones, precision: .q4)
        _ = cache.update(keys: Self.tokens(3, seed: 1), values: Self.tokens(3, seed: 2))
        #expect(Self.counts(cache) == [3, 0, 0] as [Int])
        _ = cache.update(keys: Self.tokens(12, seed: 3), values: Self.tokens(12, seed: 4))
        #expect(Self.counts(cache) == [4, 0, 11] as [Int])
        _ = cache.update(keys: Self.tokens(1, seed: 5), values: Self.tokens(1, seed: 6))
        #expect(Self.counts(cache) == [4, 4, 8] as [Int])
        _ = cache.update(keys: Self.tokens(30, seed: 7), values: Self.tokens(30, seed: 8))
        #expect(Self.counts(cache) == [4, 34, 8] as [Int])
        #expect(cache.offset == 46)
        #expect(cache.windowCount <= Self.zones.maxFullPrecisionTokens - Self.zones.sinkTokens)
    }

    @Test("update returns every token in position order: the sink and window bit-exact, the middle as its quantize round trip")
    func updateReturnsPositionOrder() {
        let cache = ZonedKVCache(zones: Self.zones, precision: .q8)
        let keys = Self.tokens(20, seed: 11)
        let values = Self.tokens(20, seed: 12)
        let (k, v) = cache.update(keys: keys, values: values)
        #expect(k.shape == keys.shape && v.shape == values.shape)
        #expect(Self.maxDifference(k[.ellipsis, ..<4, 0...], keys[.ellipsis, ..<4, 0...]) == 0)
        #expect(Self.maxDifference(k[.ellipsis, 12..., 0...], keys[.ellipsis, 12..., 0...]) == 0)
        let middle = Self.roundTripped(keys[.ellipsis, 4..<12, 0...], bits: 8)
        #expect(Self.maxDifference(k[.ellipsis, 4..<12, 0...], middle) == 0)
        #expect(Self.maxDifference(v[.ellipsis, 4..<12, 0...], values[.ellipsis, 4..<12, 0...]) > 0)
    }

    @Test("update returns the middle keys at the key bits and the middle values at the value bits, k8v4h values rotated, quantized and rotated back",
          arguments: precisions)
    func middleRoundTripsKeysAndValuesAtTheirOwnBits(precision: KVPrecision) {
        let cache = ZonedKVCache(zones: Self.zones, precision: precision)
        let (keys, values) = (Self.tokens(20, seed: 13), Self.tokens(20, seed: 14))
        let (k, v) = cache.update(keys: keys, values: values)
        let middle = (keys[.ellipsis, 4..<12, 0...], values[.ellipsis, 4..<12, 0...])
        #expect(Self.maxDifference(k[.ellipsis, 4..<12, 0...], Self.roundTripped(middle.0, bits: precision.keyBits)) == 0)
        #expect(Self.maxDifference(v[.ellipsis, 4..<12, 0...], Self.roundTrippedValues(middle.1, precision)) == 0)
        #expect(cache.rotatesValues == precision.rotatesValues)
    }

    @Test("Decode attention over the split zones equals fused attention over the same dequantized keys and values, for every precision",
          arguments: precisions)
    func decodeMatchesFusedReference(precision: KVPrecision) {
        let cache = ZonedKVCache(zones: Self.zones, precision: precision)
        _ = cache.update(keys: Self.tokens(37, seed: 21), values: Self.tokens(37, seed: 22))
        let (newKey, newValue) = (Self.tokens(1, seed: 23), Self.tokens(1, seed: 24))
        let reference = cache.copy()
        let (allKeys, allValues) = reference.update(keys: newKey, values: newValue)
        let q = Self.queries(1, seed: 25)
        let expected = MLXFast.scaledDotProductAttention(queries: q, keys: allKeys, values: allValues, scale: 0.125, mask: .none)
        let got = cache.updateAndAttend(queries: q, keys: newKey, values: newValue, scale: 0.125, mask: .none)
        #expect(cache.quantizedCount > 0)
        #expect(got.shape == expected.shape)
        #expect(Self.maxDifference(got, expected) < 2e-3)
    }

    @Test("Without sinks, the window is the only exact zone and the oldest tokens are the quantized ones")
    func noSinks() {
        let cache = ZonedKVCache(zones: KVZones(sinkTokens: 0, windowTokens: 8, migrationStep: 4), precision: .q8)
        let keys = Self.tokens(20, seed: 91)
        let (k, _) = cache.update(keys: keys, values: keys)
        #expect(Self.counts(cache) == [0, 12, 8] as [Int])
        #expect(Self.maxDifference(k[.ellipsis, 12..., 0...], keys[.ellipsis, 12..., 0...]) == 0)
        #expect(Self.maxDifference(k[.ellipsis, ..<12, 0...], Self.roundTripped(keys[.ellipsis, ..<12, 0...], bits: 8)) == 0)
        let q = Self.queries(1, seed: 92)
        let (newKey, reference) = (Self.tokens(1, seed: 93), cache.copy())
        let (allKeys, allValues) = reference.update(keys: newKey, values: newKey)
        let expected = MLXFast.scaledDotProductAttention(queries: q, keys: allKeys, values: allValues, scale: 0.125, mask: .none)
        let got = cache.updateAndAttend(queries: q, keys: newKey, values: newKey, scale: 0.125, mask: .none)
        #expect(Self.maxDifference(got, expected) < 2e-3)
    }

    @Test("Prefill attention with a causal mask equals fused attention over the dequantized keys", arguments: precisions)
    func prefillMatchesFusedReference(precision: KVPrecision) {
        let cache = ZonedKVCache(zones: Self.zones, precision: precision)
        _ = cache.update(keys: Self.tokens(10, seed: 31), values: Self.tokens(10, seed: 32))
        let (keys, values, q) = (Self.tokens(9, seed: 33), Self.tokens(9, seed: 34), Self.queries(9, seed: 35))
        let reference = cache.copy()
        let (allKeys, allValues) = reference.update(keys: keys, values: values)
        let expected = MLXFast.scaledDotProductAttention(queries: q, keys: allKeys, values: allValues, scale: 0.125, mask: .causal)
        let got = cache.updateAndAttend(queries: q, keys: keys, values: values, scale: 0.125, mask: .causal)
        #expect(Self.maxDifference(got, expected) == 0)
    }

    @Test("Before anything is quantized, attention is exactly fp16 attention")
    func shortContextIsExact() {
        let cache = ZonedKVCache(zones: Self.zones, precision: .q4)
        let (keys, values) = (Self.tokens(10, seed: 41), Self.tokens(10, seed: 42))
        _ = cache.update(keys: keys[.ellipsis, ..<9, 0...], values: values[.ellipsis, ..<9, 0...])
        let q = Self.queries(1, seed: 43)
        let got = cache.updateAndAttend(queries: q, keys: keys[.ellipsis, 9..., 0...], values: values[.ellipsis, 9..., 0...], scale: 0.125, mask: .none)
        let expected = MLXFast.scaledDotProductAttention(queries: q, keys: keys, values: values, scale: 0.125, mask: .none)
        #expect(cache.quantizedCount == 0)
        #expect(Self.maxDifference(got, expected) == 0)
    }

    @Test("trim removes the newest tokens across the window, middle and sink, and appending after it refills from the trimmed end",
          arguments: [KVPrecision.q4, .k8v4])
    func trimCrossesZones(precision: KVPrecision) {
        let cache = ZonedKVCache(zones: Self.zones, precision: precision)
        _ = cache.update(keys: Self.tokens(30, seed: 51), values: Self.tokens(30, seed: 52))
        #expect(Self.counts(cache) == [4, 18, 8] as [Int])
        #expect(cache.trim(10) == 10)
        #expect(Self.counts(cache) == [4, 16, 0] as [Int])
        #expect(cache.trim(18) == 18)
        #expect(Self.counts(cache) == [2, 0, 0] as [Int])
        let (k, _) = cache.update(keys: Self.tokens(3, seed: 53), values: Self.tokens(3, seed: 54))
        #expect(Self.counts(cache) == [4, 0, 1] as [Int])
        #expect(k.dim(2) == 5)
        #expect(cache.trim(99) == 5)
        #expect(cache.offset == 0)
    }

    @Test("A head dimension no quantization group divides stays in fp16 instead of crashing in QuantizedKVCache")
    func unquantizableHeadsStayExact() {
        let cache = ZonedKVCache(zones: Self.zones, precision: .q4)
        let keys = MLXRandom.normal([1, 2, 40, 16], key: MLXRandom.key(81)).asType(.float16)
        let (k, _) = cache.update(keys: keys, values: keys)
        #expect(Self.counts(cache) == [4, 0, 36] as [Int])
        #expect(Self.maxDifference(k, keys) == 0)
    }

    @Test("Head dimension 96 quantizes in groups of 32 past the window, and attention still matches the dequantized reference",
          arguments: [96, 160], [KVPrecision.q4, .k8v4, .k8v4h])
    func groupThirtyTwoHeads(dim: Int, precision: KVPrecision) {
        let cache = ZonedKVCache(zones: Self.zones, precision: precision)
        let keys = MLXRandom.normal([1, 2, 30, dim], key: MLXRandom.key(101)).asType(.float16)
        _ = cache.update(keys: keys, values: keys)
        #expect(Self.counts(cache) == [4, 18, 8] as [Int])
        let q = MLXRandom.normal([1, 4, 1, dim], key: MLXRandom.key(102)).asType(.float16)
        let newKey = MLXRandom.normal([1, 2, 1, dim], key: MLXRandom.key(103)).asType(.float16)
        let (allKeys, allValues) = cache.copy().update(keys: newKey, values: newKey)
        let expected = MLXFast.scaledDotProductAttention(queries: q, keys: allKeys, values: allValues, scale: 0.125, mask: .none)
        let got = cache.updateAndAttend(queries: q, keys: newKey, values: newKey, scale: 0.125, mask: .none)
        #expect(Self.maxDifference(got, expected) < 2e-3)
    }

    @Test("k8v4h's 4-bit middle reconstructs values with four x20 outlier channels closer than plain k8v4")
    func rotationLowersValueErrorOnOutlierChannels() {
        let outliers = MLXArray((0..<Self.dim).map { [3, 17, 40, 61].contains($0) ? Float(20) : 1 })
        let values = (MLXRandom.normal([1, Self.kvHeads, 40, Self.dim], key: MLXRandom.key(71)) * outliers).asType(.float16)
        let keys = Self.tokens(40, seed: 72)
        let errors = [KVPrecision.k8v4, .k8v4h].map { precision in
            let (_, v) = ZonedKVCache(zones: Self.zones, precision: precision).update(keys: keys, values: values)
            let (got, want) = (v[.ellipsis, 4..<32, 0...].asType(.float32), values[.ellipsis, 4..<32, 0...].asType(.float32))
            return (sqrt(((got - want) * (got - want)).sum()) / sqrt((want * want).sum())).item(Float.self)
        }
        #expect(errors[1] < errors[0], "rotated \(errors[1]) vs plain \(errors[0])")
    }

    @Test("k8v4h rotates head dimensions 2^k and 12·2^k, where the Hadamard transform is its own inverse, and not 20·2^k or 28·2^k, where it is not",
          arguments: [64, 96, 128, 160, 192, 256, 320, 448])
    func rotationIsItsOwnInverse(dim: Int) {
        let x = MLXRandom.normal([2, 3, dim], key: MLXRandom.key(131))
        let involution = Self.maxDifference(hadamardTransform(hadamardTransform(x)), x) < 1e-4
        #expect(ZonedKVCache.rotationApplies(toHeadDim: dim) == involution)
        #expect(involution == ![160, 320, 448].contains(dim))
    }

    @Test("A head dimension the Hadamard transform cannot rotate keeps k8v4h values unrotated, bit-exact with k8v4")
    func unrotatableHeadsStoreValuesPlain() {
        let keys = MLXRandom.normal([1, 2, 30, 160], key: MLXRandom.key(111)).asType(.float16)
        let values = MLXRandom.normal([1, 2, 30, 160], key: MLXRandom.key(112)).asType(.float16)
        let rotated = ZonedKVCache(zones: Self.zones, precision: .k8v4h)
        let plain = ZonedKVCache(zones: Self.zones, precision: .k8v4)
        let (a, b) = (rotated.update(keys: keys, values: values), plain.update(keys: keys, values: values))
        #expect(!rotated.rotatesValues)
        #expect(rotated.quantizedCount == 18)
        #expect(Self.maxDifference(a.1, b.1) == 0)
    }

    @Test("The k8v4 middle holds 13 bits per K+V element pair: its arrays weigh exactly what the geometry charges per quantized token")
    func middleBytesMatchGeometry() {
        let (heads, dim, count) = (8, 128, 4_096)
        let geometry = KVCacheGeometry(config: [
            "num_hidden_layers": 1, "num_attention_heads": 32, "num_key_value_heads": heads, "head_dim": dim,
        ])!
        for precision in [KVPrecision.q8, .k8v4, .q4] {
            let cache = ZonedKVCache(zones: .standard, precision: precision)
            let tokens = MLXRandom.normal([1, heads, count, dim], key: MLXRandom.key(121)).asType(.float16)
            _ = cache.update(keys: tokens, values: tokens)
            let measured = Double(Self.middleBytes(cache))
            let charged = Double(cache.quantizedCount) * geometry.bytesPerToken(precision)
            #expect(cache.quantizedCount == count - KVZones.standard.sinkTokens - KVZones.standard.windowTokens)
            #expect(abs(measured / charged - 1) < 0.01, "\(precision): \(measured) B held, \(charged) B charged")
        }
    }

    @Test("copy is independent of the original")
    func copyIsIndependent() {
        let cache = ZonedKVCache(zones: Self.zones, precision: .q4)
        _ = cache.update(keys: Self.tokens(20, seed: 61), values: Self.tokens(20, seed: 62))
        let copy = cache.copy()
        _ = cache.update(keys: Self.tokens(5, seed: 63), values: Self.tokens(5, seed: 64))
        #expect(copy.offset == 20)
        #expect(cache.offset == 25)
    }

    @Test("Only full-attention simple caches are replaced; sliding-window, chunked and recurrent caches are kept")
    func replacesOnlyFullAttentionLayers() {
        let layers: [any KVCache] = [KVCacheSimple(), RotatingKVCache(maxSize: 16), ChunkedKVCache(chunkSize: 32), MambaCache()]
        let replaced = ZonedKVCache.replacingFullAttention(layers, zones: Self.zones, precision: .q8)
        #expect(replaced[0] is ZonedKVCache)
        #expect(replaced[1] is RotatingKVCache)
        #expect(replaced[2] is ChunkedKVCache)
        #expect(replaced[3] is MambaCache)
    }
}

@Suite("Zoned KV cache in the engine")
struct ZonedKVCacheEngineTests {
    static let zones = KVZones(sinkTokens: 4, windowTokens: 16, migrationStep: 8)
    static let prompt = (0..<200).map { 1 + ($0 * 97 + 13) % 250 }

    static func container() throws -> ModelContainer {
        let config = """
            {"hidden_size": 128, "num_hidden_layers": 2, "intermediate_size": 256,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "rms_norm_eps": 1e-5,
             "vocab_size": 256, "rope_theta": 10000.0, "tie_word_embeddings": false}
            """
        let model = try withRandomState(MLXRandom.RandomState(seed: 7)) {
            Qwen3Model(try JSONDecoder().decode(Qwen3Configuration.self, from: Data(config.utf8)))
        }
        model.update(parameters: model.parameters().mapValues { $0 * TinyModel.weightScale })
        eval(model)
        return ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen3-32"), model: model,
            processor: ByteInputProcessor(), tokenizer: ByteTokenizer()))
    }

    static func headDim80Model() throws -> Qwen3Model {
        let config = """
            {"hidden_size": 320, "num_hidden_layers": 1, "intermediate_size": 64,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 80, "rms_norm_eps": 1e-5,
             "vocab_size": 256, "rope_theta": 10000.0, "tie_word_embeddings": false}
            """
        return Qwen3Model(try JSONDecoder().decode(Qwen3Configuration.self, from: Data(config.utf8)))
    }

    static func qwen3(hiddenSize: Int, variedKeyNorm: Bool = false) throws -> Qwen3Model {
        let headDim = hiddenSize / 4
        let config = """
            {"hidden_size": \(hiddenSize), "num_hidden_layers": 1, "intermediate_size": 64,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": \(headDim), "rms_norm_eps": 1e-5,
             "vocab_size": 256, "rope_theta": 10000.0, "tie_word_embeddings": false}
            """
        let model = Qwen3Model(try JSONDecoder().decode(Qwen3Configuration.self, from: Data(config.utf8)))
        if variedKeyNorm {
            let weights = (0 ..< headDim).map { Float(0.7 + 0.6 * Double($0) / Double(max(1, headDim - 1))) }
            let kNormUpdates = model.parameters().flattened().compactMap { key, _ -> (String, MLXArray)? in
                key.hasSuffix("k_norm.weight") ? (key, MLXArray(weights)) : nil
            }
            model.update(parameters: ModuleParameters.unflattened(Dictionary(uniqueKeysWithValues: kNormUpdates)))
            eval(model)
        }
        return model
    }

    static func text(_ stream: AsyncStream<Generation>) async -> String {
        var text = ""
        for await generation in stream {
            if case .chunk(let chunk) = generation { text += chunk }
        }
        return text
    }

    @Test("The probe accepts a model whose attention goes through attentionWithCacheUpdate and rejects one that reads the cache with update(), as Gemma 4 does")
    func probeTellsHowAttentionReadsTheCache() async throws {
        let dense = try Self.container()
        #expect(try await dense.perform { try ZonedKVCache.modelAttendsThroughCache($0.model) })
        #expect(try !ZonedKVCache.modelAttendsThroughCache(SelfAttendingModel()))
        #expect(try !ZonedKVCache.modelAttendsThroughCache(Self.headDim80Model()))
    }

    @Test("k8v4h on a model whose value heads it cannot rotate (head dim 160) is found at load and flagged, so serve logs that it runs as k8v4")
    func loadFlagsUnrotatableValueHeads() async throws {
        #expect(try ZonedKVCache.probe(Self.qwen3(hiddenSize: 640), precision: .k8v4h) == (true, false, false))
        #expect(try ZonedKVCache.probe(Self.qwen3(hiddenSize: 512), precision: .k8v4h) == (true, true, false))
        #expect(try ZonedKVCache.probe(Self.qwen3(hiddenSize: 512), precision: .k8v4) == (true, false, false))
        for (hiddenSize, precision, flagged) in [(640, KVPrecision.k8v4h, true), (512, .k8v4h, false), (640, .k8v4, false)] {
            let engine = MLXInferenceEngine(EngineConfiguration(kvPrecision: precision, kvZones: .standard))
            let model = try Self.qwen3(hiddenSize: hiddenSize)
            await engine.attach(ModelContainer(context: ModelContext(
                configuration: ModelConfiguration(id: "tiny-qwen3-\(hiddenSize)"), model: model,
                processor: ByteInputProcessor(), tokenizer: ByteTokenizer())))
            await engine.probeKVZones()
            #expect(await engine.supportsKVZones)
            #expect(await engine.valueRotationUnavailable == flagged)
        }
    }

    @Test("At load the engine reports eviction only when key norms vary and default prefill chunks fit the recent window; without --kv-evict it never does",
          arguments: [(KVZones.standard.evicting(0.5), true), (KVZones(sinkTokens: 4, windowTokens: 16, migrationStep: 8, evictedMiddleFraction: 0.5), false), (KVZones.standard, false)])
    func loadReportsWhetherEvictionApplies(zones: KVZones, applies: Bool) async throws {
        let engine = MLXInferenceEngine(EngineConfiguration(kvPrecision: .k8v4, kvZones: zones))
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen3-evict"), model: try Self.qwen3(hiddenSize: 128, variedKeyNorm: true),
            processor: ByteInputProcessor(), tokenizer: ByteTokenizer())))
        await engine.probeKVZones()
        #expect(await engine.supportsKVZones)
        #expect(await engine.supportsKVEviction == applies)
    }

    @Test("Uniform full-attention k_norm scales refuse --kv-evict at load while keeping --kv-zones intact (#1013)")
    func uniformKeyNormRefusesEvictionAtLoad() async throws {
        let engine = MLXInferenceEngine(EngineConfiguration(kvPrecision: .k8v4, kvZones: KVZones.standard.evicting(0.5)))
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen3-uniform-knorm"), model: try Self.qwen3(hiddenSize: 128),
            processor: ByteInputProcessor(), tokenizer: ByteTokenizer())))
        await engine.probeKVZones()
        #expect(await engine.supportsKVZones)
        #expect(await !engine.supportsKVEviction)
    }

    @Test("A quantized launch with zones generates on the zoned cache: the text of a direct zoned run, not the uniform-quantized one")
    func launchGeneratesOnZonedCache() async throws {
        let container = try Self.container()
        var quantized = GenerateParameters(maxTokens: 24, temperature: 0)
        quantized.kvBits = 4
        quantized.quantizedKVStart = 0
        let params = quantized
        let streams = try await container.perform { (context: ModelContext) -> [AsyncStream<Generation>] in
            let input = LMInput(tokens: MLXArray(Self.prompt.map(Int32.init)))
            var exact = params
            exact.kvBits = nil
            let reference = try MLXLMCommon.generate(
                input: input,
                cache: ZonedKVCache.replacingFullAttention(try context.model.newCache(parameters: exact), zones: Self.zones, precision: .q4),
                parameters: exact, context: context)
            return try [Self.zones, nil].map { zones in
                try MLXInferenceEngine.launch(
                    input: input, prompt: CachedPrompt(boundary: Self.prompt.count - 1),
                    options: LaunchOptions(params: params, kvZones: zones, kvPrecision: zones == nil ? nil : .q4), context: context).stream
            } + [reference]
        }
        var texts = [String]()
        for stream in streams { texts.append(await Self.text(stream)) }
        let (zoned, uniform, reference) = (texts[0], texts[1], texts[2])
        #expect(!zoned.isEmpty)
        #expect(zoned == reference)
        #expect(zoned != uniform, "the fixture must tell the two layouts apart")
    }
}

extension ZonedKVCacheTests {
    static let evicting = zones.evicting(0.5)

    static func scaledTokens(_ count: Int, seed: UInt64, scales: [[Float]]) -> MLXArray {
        let perToken = MLXArray(scales.flatMap { $0 }, [1, kvHeads, count, 1]).asType(.float16)
        return tokens(count, seed: seed) * perToken
    }

    @discardableResult
    static func fed(_ cache: ZonedKVCache, keys: MLXArray, values: MLXArray, chunk: Int = 4) -> (MLXArray, MLXArray) {
        var last = (keys, values)
        for start in stride(from: 0, to: keys.dim(2), by: chunk) {
            let rows = start..<min(keys.dim(2), start + chunk)
            last = cache.update(keys: keys[.ellipsis, rows, 0...], values: values[.ellipsis, rows, 0...])
        }
        return last
    }

    @discardableResult
    static func fed(_ cache: ZonedKVCache, _ count: Int, seed: UInt64) -> (MLXArray, MLXArray) {
        fed(cache, keys: tokens(count, seed: seed), values: tokens(count, seed: seed + 1))
    }

    static func lowestNormRows(_ keys: MLXArray, head: Int, among rows: Range<Int>, keeping kept: Int) -> [Int] {
        let norms = (keys[0, head, rows, 0...].asType(.float32).square().sum(axis: -1)).asArray(Float.self)
        return Array(norms.indices.sorted { norms[$0] < norms[$1] }.prefix(kept)).sorted().map { $0 + rows.lowerBound }
    }

    @Test("Eviction keeps, per KV head and per migration step, the middle tokens whose keys have the lowest L2 norm, in position order, and quantizes only them")
    func evictionKeepsLowestKeyNormRowsPerHead() {
        let cache = ZonedKVCache(zones: Self.evicting, precision: .q8)
        let scales: [[Float]] = [
            (0..<20).map { Float(1 + ($0 * 7) % 20) / 4 },
            (0..<20).map { Float(20 - ($0 * 3) % 20) / 4 },
        ]
        let keys = Self.scaledTokens(20, seed: 101, scales: scales)
        let values = Self.tokens(20, seed: 102)
        let (k, v) = Self.fed(cache, keys: keys, values: values)
        #expect(Self.counts(cache) == [4, 4, 8] as [Int])
        #expect(cache.evictedCount == 4)
        #expect(cache.storedCount == 16)
        #expect(cache.offset == 20)
        #expect(k.shape == [1, Self.kvHeads, 16, Self.dim] && v.shape == k.shape)
        var keptSets = [[Int]]()
        for head in 0..<Self.kvHeads {
            let kept = Self.lowestNormRows(keys, head: head, among: 4..<8, keeping: 2)
                + Self.lowestNormRows(keys, head: head, among: 8..<12, keeping: 2)
            keptSets.append(kept)
            let rows = MLXArray(kept.map(Int32.init))
            let expectedKeys = Self.roundTripped(keys[0..., head..<(head + 1), 0..., 0...].take(rows, axis: 2), bits: 8)
            let expectedValues = Self.roundTripped(values[0..., head..<(head + 1), 0..., 0...].take(rows, axis: 2), bits: 8)
            #expect(Self.maxDifference(k[0..., head..<(head + 1), 4..<8, 0...], expectedKeys) == 0)
            #expect(Self.maxDifference(v[0..., head..<(head + 1), 4..<8, 0...], expectedValues) == 0)
        }
        #expect(keptSets[0] != keptSets[1], "the fixture must give the two heads different keep sets")
        #expect(Self.maxDifference(k[.ellipsis, ..<4, 0...], keys[.ellipsis, ..<4, 0...]) == 0)
        #expect(Self.maxDifference(k[.ellipsis, 8..., 0...], keys[.ellipsis, 12..., 0...]) == 0)
    }

    @Test("The evicted share of the middle stays exactly the configured fraction across uneven migrations, and offset counts every token seen",
          arguments: [0.25, 0.5, 0.9])
    func evictedShareIsExactAcrossMigrations(fraction: Double) {
        let zones = Self.zones.evicting(fraction)
        let cache = ZonedKVCache(zones: zones, precision: .q4)
        var seen = 0
        for (step, count) in [3, 8, 4, 1, 8, 5, 7, 8, 2, 6, 8, 8, 4].enumerated() {
            _ = cache.update(keys: Self.tokens(count, seed: UInt64(200 + step)), values: Self.tokens(count, seed: UInt64(300 + step)))
            seen += count
            let middleSeen = cache.quantizedCount + cache.evictedCount
            #expect(cache.quantizedCount == zones.keptMiddleTokens(middleSeen))
            #expect(cache.offset == seen)
            #expect(cache.storedCount == seen - cache.evictedCount)
        }
        #expect(cache.evictedCount == Int((Double(cache.quantizedCount + cache.evictedCount) * fraction).rounded(.down)))
        #expect(cache.evictedCount > 0)
    }

    @Test("A chunk longer than the recent window lands in position order with none of its tokens evicted, so the causal mask over the chunk lines up")
    func chunkLongerThanWindowKeepsItsOwnTokens() {
        let cache = ZonedKVCache(zones: Self.evicting, precision: .q8)
        Self.fed(cache, 30, seed: 171)
        let chunk = Self.tokens(20, seed: 173)
        let (k, _) = cache.update(keys: chunk, values: chunk)
        #expect(cache.offset == 50)
        #expect(cache.evictionRefused)
        let chunkInMiddle = 20 - cache.windowCount
        #expect(chunkInMiddle > 0, "the fixture must push part of the chunk into the middle")
        let stored = k.dim(2)
        let chunkRows = k[.ellipsis, (stored - 20)..., 0...]
        let expected = concatenated([
            Self.roundTripped(chunk[.ellipsis, ..<chunkInMiddle, 0...], bits: 8), chunk[.ellipsis, chunkInMiddle..., 0...],
        ], axis: 2)
        #expect(Self.maxDifference(chunkRows, expected) == 0)
    }

    @Test("After an update longer than the window the cache stops evicting for good, so decode never drops the newest middle wholesale to catch up")
    func updateLongerThanWindowRefusesEvictionForGood() {
        let cache = ZonedKVCache(zones: Self.evicting, precision: .q8)
        Self.fed(cache, 30, seed: 181)
        let evicted = cache.evictedCount
        #expect(evicted > 0 && !cache.evictionRefused)
        let chunk = Self.tokens(20, seed: 183)
        _ = cache.update(keys: chunk, values: chunk)
        #expect(cache.evictionRefused)
        let middle = cache.quantizedCount
        for step in 0..<24 {
            _ = cache.update(keys: Self.tokens(1, seed: UInt64(190 + step)), values: Self.tokens(1, seed: UInt64(290 + step)))
        }
        #expect(cache.evictedCount == evicted)
        #expect(cache.quantizedCount > middle)
        #expect(cache.offset == 74)
        #expect((cache.copy() as? ZonedKVCache)?.evictionRefused == true)
    }

    @Test("A long first update on an empty cache is refused too: the whole prompt stays, as the F = 0 room assumes")
    func unchunkedPrefillKeepsEveryToken() {
        let cache = ZonedKVCache(zones: Self.evicting, precision: .q8)
        let prompt = Self.tokens(40, seed: 187)
        _ = cache.update(keys: prompt, values: prompt)
        _ = cache.update(keys: Self.tokens(8, seed: 188), values: Self.tokens(8, seed: 189))
        #expect(cache.evictedCount == 0)
        #expect(cache.storedCount == 48)
    }

    @Test("The load probe finds whether the model prefills a long prompt in chunks no longer than the recent window")
    func probeFindsWhetherPrefillChunksFitTheWindow() throws {
        let model = try ZonedKVCacheEngineTests.qwen3(hiddenSize: 128)
        let zones = KVZones(sinkTokens: 4, windowTokens: 16, migrationStep: 8, evictedMiddleFraction: 0.5)
        #expect(try ZonedKVCache.prefillsWithinWindow(model, zones: zones, precision: .q8, prefill: PrefillParameters(stepSize: 8)))
        #expect(try !ZonedKVCache.prefillsWithinWindow(model, zones: zones, precision: .q8, prefill: PrefillParameters(stepSize: 64)))
    }

    @Test("With eviction off the cache keeps every token, as before")
    func zeroFractionEvictsNothing() {
        let cache = ZonedKVCache(zones: Self.zones.evicting(0), precision: .q8)
        Self.fed(cache, 46, seed: 111)
        #expect(Self.counts(cache) == [4, 32, 10] as [Int])
        #expect(cache.storedCount == cache.offset)
        #expect(cache.evictedCount == 0)
        #expect(cache.isTrimmable)
    }

    @Test("After eviction, decode attention over the kept tokens equals fused attention over the same kept keys and values", arguments: precisions)
    func decodeAfterEvictionMatchesFusedReference(precision: KVPrecision) {
        let cache = ZonedKVCache(zones: Self.evicting, precision: precision)
        Self.fed(cache, 37, seed: 121)
        let (newKey, newValue) = (Self.tokens(1, seed: 123), Self.tokens(1, seed: 124))
        let reference = cache.copy()
        let (allKeys, allValues) = reference.update(keys: newKey, values: newValue)
        let q = Self.queries(1, seed: 125)
        let expected = MLXFast.scaledDotProductAttention(queries: q, keys: allKeys, values: allValues, scale: 0.125, mask: .none)
        let got = cache.updateAndAttend(queries: q, keys: newKey, values: newValue, scale: 0.125, mask: .none)
        #expect(cache.evictedCount > 0)
        #expect(allKeys.dim(2) == cache.storedCount)
        #expect(Self.maxDifference(got, expected) < 2e-3)
    }

    @Test("After eviction, an array mask spans the stored tokens, not the logical offset, and prefill through it equals the causal reference even when the same update evicts")
    func arrayMaskAfterEvictionSpansStoredTokens() {
        let cache = ZonedKVCache(zones: Self.evicting, precision: .q8)
        Self.fed(cache, 30, seed: 131)
        #expect(cache.evictedCount > 0)
        guard case .array(let mask) = cache.makeMask(n: 5, windowSize: nil, returnArray: true) else {
            Issue.record("returnArray asks for an array mask")
            return
        }
        #expect(mask.shape == [5, cache.storedCount + 5])
        let (keys, values, q) = (Self.tokens(5, seed: 133), Self.tokens(5, seed: 134), Self.queries(5, seed: 135))
        let reference = cache.copy()
        let (allKeys, allValues) = reference.update(keys: keys, values: values)
        let expected = MLXFast.scaledDotProductAttention(queries: q, keys: allKeys, values: allValues, scale: 0.125, mask: .causal)
        let got = cache.updateAndAttend(queries: q, keys: keys, values: values, scale: 0.125, mask: .array(mask))
        #expect(Self.maxDifference(got, expected) == 0)
    }

    @Test("Once tokens are evicted the cache is not trimmable and a trim never reaches past the recent window")
    func evictedCacheTrimsOnlyTheWindow() {
        let cache = ZonedKVCache(zones: Self.evicting, precision: .q8)
        Self.fed(cache, 30, seed: 141)
        let (window, middle, offset) = (cache.windowCount, cache.quantizedCount, cache.offset)
        #expect(!cache.isTrimmable)
        #expect(cache.trim(window + 5) == window)
        #expect(cache.quantizedCount == middle)
        #expect(cache.offset == offset - window)
    }

    @Test("A copy keeps the evicted count, so its next RoPE position is the same")
    func copyKeepsEvictedCount() {
        let cache = ZonedKVCache(zones: Self.evicting, precision: .q8)
        Self.fed(cache, 30, seed: 151)
        let copied = cache.copy()
        #expect(copied.offset == cache.offset)
        #expect((copied as? ZonedKVCache)?.evictedCount == cache.evictedCount)
    }

    @Test("The cache evicts the same tokens whether it is fed pre-RoPE or post-RoPE keys, so the post-RoPE keys it holds are a valid criterion")
    func evictsTheSameTokensBeforeAndAfterRoPE() {
        let scales: [[Float]] = [
            (0..<40).map { Float(1 + ($0 * 7) % 40) / 8 },
            (0..<40).map { Float(40 - ($0 * 3) % 40) / 8 },
        ]
        let keys = Self.scaledTokens(40, seed: 161, scales: scales)
        let rotated = MLXFast.RoPE(keys.asType(.float32), dimensions: Self.dim, traditional: false, base: 10_000, scale: 1, offset: 0)
            .asType(.float16)
        let values = Self.tokens(40, seed: 162)
        let (plain, roped) = (ZonedKVCache(zones: Self.evicting, precision: .q8), ZonedKVCache(zones: Self.evicting, precision: .q8))
        let (_, plainValues) = Self.fed(plain, keys: keys, values: values)
        let (_, ropedValues) = Self.fed(roped, keys: rotated, values: values)
        #expect(plain.evictedCount > 0 && plain.evictedCount == roped.evictedCount)
        #expect(Self.maxDifference(plainValues, ropedValues) == 0)
    }
}

final class SelfAttendingModel: Module, LLMModel {
    var loraLayers: [Module] { [] }

    func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        [KVCacheSimple()]
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let tokens = MLXArray.zeros([1, 2, inputs.dim(1), 64], dtype: .float16)
        let (keys, _) = cache?.first?.update(keys: tokens, values: tokens) ?? (tokens, tokens)
        return MLXArray.zeros([1, inputs.dim(1), keys.dim(2)])
    }
}
