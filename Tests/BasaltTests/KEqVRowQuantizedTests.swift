import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Gemma 4 K=V rows with --kv-bits, through the prompt cache, and as the 512-value unrotated-key form on the gemma4KEqV512 TinyModel (#938, #228)", .serialized)
struct KEqVRowQuantizedTests {
    static let layout = KEqVRowLayout(headDim: 512, partialRotaryFactor: 0.25, kvHeads: 1, globalLayers: 2)!
    static let prompt: [Int32] = [5, 19, 42, 7, 88, 13]
    static let groupScales: [Float] = [1, 2, 0.5, 4, 1, 0.25, 2, 1]

    static var unrotated: KEqVRowLayout {
        var layout = Self.layout
        layout.unrotatedKey = true
        return layout
    }

    static func model(keyNormScale: (Int) -> Float) throws -> any LanguageModel {
        let model = try TinyModel.make(.gemma4KEqV512)
        let scales = MLXArray((0 ..< 512).map(keyNormScale))
        let norms = model.parameters().flattened().filter { $0.0.hasSuffix("self_attn.k_norm.weight") && $0.1.dim(0) == 512 }
        model.update(parameters: ModuleParameters.unflattened(norms.map { ($0.0, scales.asType($0.1.dtype)) }))
        return model
    }

    static func greedy(
        _ model: any LanguageModel, cache: [any KVCache], prompt: [Int32], steps: Int, quantizedStart: Int?
    ) -> (tokens: [Int32], logits: [MLXArray], cache: [any KVCache]) {
        var cache = cache
        func quantize() {
            guard let quantizedStart else { return }
            maybeQuantizeKVCache(cache: &cache, kvBits: 4, kvGroupSize: 64, quantizedKVStart: quantizedStart)
        }
        var out = model(LMInput.Text(tokens: MLXArray(prompt)[.newAxis]), cache: cache, state: nil)
        quantize()
        var tokens: [Int32] = []
        var logits: [MLXArray] = []
        for _ in 0 ..< steps {
            let last = out.logits[0, -1].asType(.float32)
            let next = argMax(last, axis: -1).item(Int32.self)
            tokens.append(next)
            logits.append(last)
            out = model(LMInput.Text(tokens: MLXArray([next])[.newAxis]), cache: cache, state: out.state)
            quantize()
        }
        return (tokens, logits, cache)
    }

    static func gap(_ lhs: [MLXArray], _ rhs: [MLXArray]) -> Float {
        zip(lhs, rhs).map { abs($0 - $1).max().item(Float.self) }.max() ?? 0
    }

    static func stateBytes(_ cache: any KVCache) -> Int {
        cache.state.map(\.nbytes).reduce(0, +)
    }

    @Test("With 4-bit KV from token 0 and from token 8, 24 greedy tokens of the packed 640-value row equal stock QuantizedKVCache, logits within 1e-3",
          arguments: [0, 8])
    func quantizedParity(start: Int) throws {
        let model = try Self.model { Self.groupScales[$0 / 64] }
        let rows = QuantizedKEqVRowKVCache.replacingFullAttention(
            try model.newCache(parameters: nil), model: model, layout: Self.layout, parameters: GenerateParameters(kvBits: 4, quantizedKVStart: start))
        let packed = rows.compactMap { $0 as? QuantizedKEqVRowKVCache }
        #expect(packed.count == 2 && packed.allSatisfy { $0.quantization.groupSize == 64 })
        let stock = Self.greedy(model, cache: try model.newCache(parameters: nil), prompt: Self.prompt, steps: 24, quantizedStart: start)
        let row = Self.greedy(model, cache: rows, prompt: Self.prompt, steps: 24, quantizedStart: start)
        #expect(stock.cache.filter { $0 is QuantizedKVCache }.count == 2)
        #expect(row.tokens == stock.tokens)
        #expect(Self.gap(stock.logits, row.logits) <= 1e-3)
        #expect(packed.allSatisfy { $0.isPacked && !$0.materializedForCaller && $0.offset == Self.prompt.count + 24 })
    }

    @Test("The row takes --kv-group-size when MLX supports it and the row splits into it; 16, 4 and 0 fall back to the layout's 64",
          arguments: [(32, 32), (128, 128), (16, 64), (4, 64), (0, 64)])
    func groupSize(requested: Int, used: Int) throws {
        let model = try Self.model { Self.groupScales[$0 / 64] }
        let rows = QuantizedKEqVRowKVCache.replacingFullAttention(
            try model.newCache(parameters: nil), model: model, layout: Self.layout,
            parameters: GenerateParameters(kvBits: 4, kvGroupSize: requested, quantizedKVStart: 0))
        let packed = rows.compactMap { $0 as? QuantizedKEqVRowKVCache }
        #expect(packed.count == 2 && packed.allSatisfy { $0.quantization.groupSize == used })
    }

    @Test("Packed rows hold 0.625x the bytes of the stock 4-bit keys and values after 300 tokens, and the prompt-cache tree refuses them")
    func quantizedBytes() throws {
        let model = try TinyModel.make(.gemma4KEqV512)
        let prompt = (0 ..< 300).map { Int32(($0 * 37 + 11) % 256) }
        let rows = QuantizedKEqVRowKVCache.replacingFullAttention(
            try model.newCache(parameters: nil), model: model, layout: Self.layout, parameters: GenerateParameters(kvBits: 4))
        let stock = Self.greedy(model, cache: try model.newCache(parameters: nil), prompt: prompt, steps: 1, quantizedStart: 0).cache
        let row = Self.greedy(model, cache: rows, prompt: prompt, steps: 1, quantizedStart: 0).cache
        let stockBytes = stock.filter { $0 is QuantizedKVCache }.map(Self.stateBytes).reduce(0, +)
        let rowBytes = row.filter { $0 is QuantizedKEqVRowKVCache }.map(Self.stateBytes).reduce(0, +)
        #expect(stockBytes > 0)
        #expect(Double(rowBytes) / Double(stockBytes) == 0.625)
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 26), anchorLimit: 4)
        let tokens = prompt.map(Int.init) + [0]
        tree.store("packed", tokens: tokens, cache: PromptCache(row))
        #expect(tree.storedPrefix(of: tokens, in: "packed") == 0)
    }

    @Test("The plan keeps the row for uniform affine KV, drops it for other formats and for the unrotated-key form under --kv-bits")
    func plan() {
        let settings = GenerationPlan.Settings(kEqVRow: Self.layout)
        #expect(GenerationPlan.cache(precision: .q4, settings).kEqVRow == Self.layout)
        #expect(GenerationPlan.cache(precision: .q8, settings).kEqVRow == Self.layout)
        #expect(GenerationPlan.cache(precision: .turbo4, settings).kEqVRow == nil)
        #expect(GenerationPlan.cache(precision: .gaugeRoPE, settings).kEqVRow == nil)
        #expect(GenerationPlan.cache(precision: .q4, GenerationPlan.Settings(kEqVRow: Self.unrotated)).kEqVRow == nil)
        #expect(GenerationPlan.cache(precision: nil, GenerationPlan.Settings(kEqVRow: Self.unrotated)).kEqVRow == Self.unrotated)
        #expect(Self.layout.quantizedGroupSize == 64 && Self.unrotated.quantizedGroupSize == nil)
        #expect(Self.unrotated.globalBytesPerToken() == (4_096, 2_048))
    }

    @Test("A row prefix stored in the prompt-cache tree, leased back and continued decodes the same 16 greedy tokens as a stock run without a cache",
          arguments: [false, true])
    func promptCacheRoundTrip(unrotatedKey: Bool) throws {
        let model = try TinyModel.make(.gemma4KEqV512)
        var layout = Self.layout
        layout.unrotatedKey = unrotatedKey
        let head = Array(Self.prompt.dropLast())
        let rows = KEqVRowKVCache.replacingFullAttention(try model.newCache(parameters: nil), model: model, layout: layout)
        _ = model(LMInput.Text(tokens: MLXArray(head)[.newAxis]), cache: rows, state: nil)
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 26), anchorLimit: 4)
        tree.store("row", tokens: head.map(Int.init), cache: PromptCache(rows))
        guard let lease = tree.lease("row", for: Self.prompt.map(Int.init)) else {
            Issue.record("the tree did not lease the stored row prefix")
            return
        }
        #expect(lease.reusedTokens == head.count)
        #expect(lease.cache.layers.compactMap { $0 as? KEqVRowKVCache }.count == 2)
        let cached = Self.greedy(model, cache: lease.cache.layers, prompt: [Self.prompt[head.count]], steps: 16, quantizedStart: nil)
        let plain = Self.greedy(model, cache: try model.newCache(parameters: nil), prompt: Self.prompt, steps: 16, quantizedStart: nil)
        #expect(cached.tokens == plain.tokens)
    }

    @Test("The 512-value unrotated-key form attends through the cache, decodes 64 greedy tokens equal to the stock cache with logits within 1e-3, and stores 0.5x the bytes",
          arguments: [[Int32(5), 19, 42, 7, 88, 13], [Int32(200), 3, 3, 150, 9], [Int32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]])
    func unrotatedParity(prompt: [Int32]) throws {
        let model = try Self.model { 1 + 0.5 * Float(sin(Double($0))) }
        #expect(try KEqVRowKVCache.modelAttendsThroughCache(model, layout: Self.unrotated))
        let rows = KEqVRowKVCache.replacingFullAttention(try model.newCache(parameters: nil), model: model, layout: Self.unrotated)
        #expect(rows.compactMap { $0 as? KEqVRowKVCache }.count == 2)
        let stock = Self.greedy(model, cache: try model.newCache(parameters: nil), prompt: prompt, steps: 64, quantizedStart: nil)
        let row = Self.greedy(model, cache: rows, prompt: prompt, steps: 64, quantizedStart: nil)
        #expect(row.tokens == stock.tokens)
        #expect(Self.gap(stock.logits, row.logits) <= 1e-3)
        #expect(rows.compactMap { $0 as? KEqVRowKVCache }.allSatisfy { !$0.materializedForCaller })
        let pairs = zip(stock.cache, rows).filter { $0.1 is KEqVRowKVCache }
        let stockBytes = pairs.map { Self.stateBytes($0.0) }.reduce(0, +)
        let rowBytes = pairs.map { Self.stateBytes($0.1) }.reduce(0, +)
        #expect(stockBytes > 0)
        #expect(Double(rowBytes) / Double(stockBytes) == 0.5)
    }
}
