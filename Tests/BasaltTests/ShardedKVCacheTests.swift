import Testing
import MLX
import MLXLMCommon
@testable import BasaltInference

@Suite("Sharded KV cache: a full-attention layer's KV split into contiguous sequence shards attends like the stock cache (#1000, #228)", .serialized)
struct ShardedKVCacheTests {
    static let kvHeads = 2, groups = 2, dim = 16
    static let scale = Float(1) / Float(16).squareRoot()
    static let tolerance: Float = 1e-4
    static let logitTolerance: Float = 1e-3

    static func normal(_ shape: [Int], _ seed: UInt64) -> MLXArray {
        MLXRandom.normal(shape, key: MLXRandom.key(seed))
    }

    static func relativeGap(_ got: MLXArray, _ reference: MLXArray) -> Float {
        abs(got - reference).max().item(Float.self) / max(abs(reference).max().item(Float.self), 1e-12)
    }

    static func context(_ tokens: Int, seed: UInt64) -> (keys: MLXArray, values: MLXArray) {
        (normal([1, kvHeads, tokens, dim], seed), normal([1, kvHeads, tokens, dim], seed + 1))
    }

    static func step(
        _ cache: ShardedKVCache, _ context: (keys: MLXArray, values: MLXArray), _ range: Range<Int>, seed: UInt64
    ) -> Float {
        let queries = normal([1, kvHeads * groups, range.count, dim], seed)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = range.count == 1 ? .none : .causal
        let output = cache.updateAndAttend(
            queries: queries, keys: context.keys[.ellipsis, range, 0...], values: context.values[.ellipsis, range, 0...],
            scale: scale, mask: mask)
        let expected = MLXFast.scaledDotProductAttention(
            queries: queries, keys: context.keys[.ellipsis, ..<range.upperBound, 0...],
            values: context.values[.ellipsis, ..<range.upperBound, 0...], scale: scale, mask: mask)
        return relativeGap(output, expected)
    }

    static func prompt(_ count: Int, salt: Int = 7) -> MLXArray {
        MLXArray((0 ..< count).map { Int32(1 + ($0 * 31 + salt) % 200) })
    }

    @Test("With 1 to 4 shards, a prompt prefilled in chunks under the causal mask and then decoded token by token attends within a relative 1e-4 of stock attention; the prefill leaves even shards and decode grows the last one",
          arguments: 1 ... 4)
    func chunkedPrefillThenDecodeMatchesStock(shards: Int) {
        let context = Self.context(80, seed: 10)
        let cache = ShardedKVCache(shards: shards)
        var start = 0
        while start < 75 {
            let end = min(75, start + 32)
            let gap = Self.step(cache, context, start ..< end, seed: UInt64(20 + start))
            #expect(gap < Self.tolerance, "\(shards) shards, prefill \(start)..<\(end): relative gap \(gap)")
            start = end
        }
        let even = RingAttentionCore.split(75, into: shards).map(\.count)
        #expect(cache.shardSizes == even)
        for position in 75 ..< 80 {
            let gap = Self.step(cache, context, position ..< (position + 1), seed: UInt64(60 + position))
            #expect(gap < Self.tolerance, "\(shards) shards, decode at \(position): relative gap \(gap)")
        }
        #expect(cache.shardSizes == Array(even.dropLast()) + [even[shards - 1] + 5])
        #expect(cache.offset == 80 && cache.mergedSteps == 8 && cache.denseSteps == 0 && !cache.materializedForCaller)
    }

    @Test("Shards that are empty when decode starts carry no mass: a first single token, a two-token step and further tokens over 4 shards attend within a relative 1e-4 of stock attention")
    func emptyShardsAtDecodeStart() {
        let context = Self.context(6, seed: 30)
        let cache = ShardedKVCache(shards: 4)
        #expect(Self.step(cache, context, 0 ..< 1, seed: 31) < Self.tolerance)
        #expect(cache.shardSizes == [0, 0, 0, 1])
        #expect(Self.step(cache, context, 1 ..< 3, seed: 32) < Self.tolerance)
        #expect(cache.shardSizes == [1, 1, 1, 0])
        #expect(Self.step(cache, context, 3 ..< 4, seed: 33) < Self.tolerance)
        #expect(Self.step(cache, context, 4 ..< 5, seed: 34) < Self.tolerance)
        #expect(cache.shardSizes == [1, 1, 1, 2])
        #expect(cache.innerState().allSatisfy { $0.dim(0) == 1 })
    }

    @Test("Trimming removes tokens from the end across shards, and the next token attends over what is left within a relative 1e-4 of stock attention")
    func trimCrossesShards() {
        let context = Self.context(41, seed: 40)
        let cache = ShardedKVCache(shards: 3)
        _ = Self.step(cache, context, 0 ..< 40, seed: 41)
        #expect(cache.shardSizes == [14, 13, 13])
        #expect(cache.trim(15) == 15)
        #expect(cache.shardSizes == [14, 11, 0] && cache.offset == 25)
        let rewound = (keys: concatenated([context.keys[.ellipsis, ..<25, 0...], context.keys[.ellipsis, 40..., 0...]], axis: 2),
                       values: concatenated([context.values[.ellipsis, ..<25, 0...], context.values[.ellipsis, 40..., 0...]], axis: 2))
        #expect(Self.step(cache, rewound, 25 ..< 26, seed: 42) < Self.tolerance)
        #expect(cache.shardSizes == [14, 11, 1])
        #expect(cache.trim(1000) == 26)
        #expect(cache.offset == 0 && cache.state.isEmpty)
    }

    @Test("A copy decodes the next token like the cache it was copied from and keeps its tokens when the original is trimmed")
    func copyIsIndependent() throws {
        let context = Self.context(31, seed: 50)
        let cache = ShardedKVCache(shards: 3)
        _ = Self.step(cache, context, 0 ..< 30, seed: 51)
        let copied = try #require(cache.copy() as? ShardedKVCache)
        #expect(copied.shardSizes == cache.shardSizes && copied.shardCount == 3)
        #expect(Self.step(cache, context, 30 ..< 31, seed: 52) < Self.tolerance)
        #expect(Self.step(copied, context, 30 ..< 31, seed: 52) < Self.tolerance)
        #expect(cache.trim(20) == 20)
        #expect(copied.offset == 31 && cache.offset == 11)
    }

    @Test("The state is the stock cache's plain keys and values, so a stock cache's state re-shards on adoption and a model's sliding-window layers are left alone")
    func stateIsPlainKeysAndValues() throws {
        let context = Self.context(23, seed: 60)
        let stock = KVCacheSimple()
        _ = stock.update(keys: context.keys, values: context.values)
        let adopted = try #require(ShardedKVCache.replacingFullAttention([stock], shards: 4).first as? ShardedKVCache)
        #expect(adopted.shardSizes == [6, 6, 6, 5] && adopted.offset == 23 && adopted.metaState == [""])
        #expect(adopted.state.count == 2)
        #expect(Self.relativeGap(adopted.state[0], context.keys) == 0)
        #expect(Self.relativeGap(adopted.state[1], context.values) == 0)
        let read = adopted.update(keys: context.keys[.ellipsis, ..<1, 0...], values: context.values[.ellipsis, ..<1, 0...])
        #expect(read.0.dim(2) == 24 && adopted.materializedForCaller)
        let gemma = try TinyModel.make(.gemma4).newCache(parameters: nil)
        let replaced = ShardedKVCache.replacingFullAttention(gemma, shards: 2)
        #expect(replaced.filter { $0 is ShardedKVCache }.count == gemma.filter { type(of: $0) == KVCacheSimple.self }.count)
        #expect(replaced.contains { !($0 is ShardedKVCache) })
    }

    @Test("A mask narrower than the keys cannot be cut per shard, so that step runs stock attention over the concatenated shards; the cache's own masks are none for one token, causal for more and an array on request")
    func masksOutsideTheMergeFallBackToStock() {
        let context = Self.context(12, seed: 70)
        let cache = ShardedKVCache(shards: 3)
        let queries = Self.normal([1, Self.kvHeads * Self.groups, 12, Self.dim], 71)
        let open = MLXArray.zeros([12, 1], dtype: .float32)
        let output = cache.updateAndAttend(queries: queries, keys: context.keys, values: context.values, scale: Self.scale, mask: .array(open))
        let expected = MLXFast.scaledDotProductAttention(
            queries: queries, keys: context.keys, values: context.values, scale: Self.scale, mask: .array(open))
        #expect(Self.relativeGap(output, expected) < Self.tolerance)
        #expect(cache.denseSteps == 1 && cache.mergedSteps == 0)
        if case .none = cache.makeMask(n: 1, windowSize: nil, returnArray: false) {} else { Issue.record("one token needs no mask") }
        if case .causal = cache.makeMask(n: 5, windowSize: nil, returnArray: false) {} else { Issue.record("several tokens take the causal mask") }
        guard case .array(let mask) = cache.makeMask(n: 5, windowSize: nil, returnArray: true) else {
            Issue.record("an array mask was requested")
            return
        }
        #expect(mask.shape == [5, 17])
    }

    @Test("The probe accepts dense, hybrid and non-KV-shared Gemma 4 stacks that attend through the cache and refuses KV-shared Gemma 4",
          arguments: [(TinyModel.Family.qwen3, true), (.qwen3HeadDim32, true), (.qwen35, true), (.gemma4KEqV, true), (.gemma4, false)])
    func modelSupport(family: TinyModel.Family, applies: Bool) throws {
        #expect(try ShardedKVCache.modelAttendsThroughShards(try TinyModel.make(family)) == applies)
    }

    @Test("On tiny models with 2, 3 and 4 shards, the prefill's last logits and the next token's logits stay within a relative 1e-3 of the stock cache with the same argmax; hybrid and Gemma 4 K=V models shard only their full-attention layers",
          arguments: [TinyModel.Family.qwen3, .qwen3HeadDim32, .qwen35, .gemma4KEqV], [2, 3, 4])
    func tinyModelLogitsMatchStock(family: TinyModel.Family, shards: Int) throws {
        let model = try TinyModel.make(family)
        let prompt = Self.prompt(40).reshaped(1, -1)
        let stock = try model.newCache(parameters: nil)
        let ring = ShardedKVCache.replacingFullAttention(try model.newCache(parameters: nil), shards: shards)
        #expect(ring.contains { $0 is ShardedKVCache })
        for tokens in [prompt, MLXArray([Int32(5)]).reshaped(1, 1), MLXArray([Int32(9)]).reshaped(1, 1)] {
            let expected = model(tokens, cache: stock)[0, -1].asType(.float32)
            let got = model(tokens, cache: ring)[0, -1].asType(.float32)
            let gap = Self.relativeGap(got, expected)
            #expect(gap < Self.logitTolerance, "\(family), \(shards) shards, \(tokens.dim(1)) tokens: relative gap \(gap)")
            #expect(argMax(got, axis: -1).asArray(Int32.self) == argMax(expected, axis: -1).asArray(Int32.self))
        }
        #expect(ring.compactMap { $0 as? ShardedKVCache }.allSatisfy { $0.mergedSteps == 3 && $0.denseSteps == 0 && !$0.materializedForCaller })
    }

    @Test("Greedy token ids with 2, 3 and 4 shards equal the stock cache's, for a prompt in one forward and one prefilled in chunks of 16 across dense, hybrid and non-KV-shared Gemma 4",
          arguments: [(TinyModel.Family.qwen3, 2, 512), (.qwen3, 3, 16), (.qwen3, 4, 16), (.qwen3HeadDim32, 2, 16), (.qwen35, 2, 16), (.qwen35, 3, 512), (.gemma4KEqV, 2, 16), (.gemma4KEqV, 3, 512)])
    func greedyTokensMatchStock(family: TinyModel.Family, shards: Int, stepSize: Int) throws {
        let model = try TinyModel.make(family)
        var parameters = GenerateParameters(maxTokens: 12, temperature: 0)
        parameters.prefill = PrefillParameters(stepSize: stepSize, chunking: .remainder)
        let stock = Array(try TokenIterator(
            input: LMInput(tokens: Self.prompt(40)), model: model, cache: try model.newCache(parameters: nil), parameters: parameters))
        let ring = ShardedKVCache.replacingFullAttention(try model.newCache(parameters: nil), shards: shards)
        let sharded = Array(try TokenIterator(input: LMInput(tokens: Self.prompt(40)), model: model, cache: ring, parameters: parameters))
        #expect(stock.count == 12)
        #expect(sharded == stock)
        #expect(ring.compactMap { $0 as? ShardedKVCache }.allSatisfy { $0.mergedSteps > 0 && !$0.materializedForCaller })
    }

    @Test("A second turn that reuses a stored prefix re-shards the stock K/V it is handed and decodes the same greedy token ids as a stock cache prefilled from scratch",
          arguments: [2, 3, 4])
    func prefixReuseSecondTurn(shards: Int) throws {
        let model = try TinyModel.make(.qwen3)
        let parameters = GenerateParameters(maxTokens: 10, temperature: 0)
        let first = Self.prompt(30)
        let second = concatenated([first, Self.prompt(14, salt: 91)])
        let ring = ShardedKVCache.replacingFullAttention(try model.newCache(parameters: nil), shards: shards)
        _ = Array(try TokenIterator(input: LMInput(tokens: first), model: model, cache: ring, parameters: parameters))
        let stored = ring.map { layer -> any KVCache in
            let prefix = KVCacheSimple()
            prefix.state = layer.state.map { contiguous($0[.ellipsis, ..<30, 0...]) }
            return prefix
        }
        eval(stored.flatMap { $0.innerState() })
        let reused = ShardedKVCache.replacingFullAttention(stored, shards: shards)
        #expect(reused.allSatisfy { ($0 as? ShardedKVCache)?.offset == 30 })
        let continued = Array(try TokenIterator(
            input: LMInput(tokens: second[30...]), model: model, cache: reused, parameters: parameters))
        let scratch = Array(try TokenIterator(
            input: LMInput(tokens: second), model: model, cache: try model.newCache(parameters: nil), parameters: parameters))
        #expect(scratch.count == 10)
        #expect(continued == scratch)
    }
}

extension ShardedKVCacheTests {
    @Test("Hybrid and non-KV-shared Gemma 4 stacks preserve exact greedy parity through HybridPrefixSnapshot prefillHead and second-turn prefix reuse",
          arguments: [TinyModel.Family.qwen35, .gemma4KEqV])
    func hybridPrefixReuseAndSnapshotReplay(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let parameters = GenerateParameters(maxTokens: 10, temperature: 0)
        let first = Self.prompt(28)
        let second = concatenated([first, Self.prompt(12, salt: 73)])
        let ring = PromptCache(ShardedKVCache.replacingFullAttention(try model.newCache(parameters: nil), shards: 3))
        #expect(ring.isHybrid)
        let head = try HybridPrefixSnapshot.prefillHead(
            first, into: ring, plan: CachedPrompt(cuts: [14], boundary: 27), model: model, prefill: parameters.prefill)
        let kept = try #require(head.kept)
        #expect(kept.isSnapshot(of: 27) && head.anchors.count == 1)
        let reused = PromptCache(ShardedKVCache.replacingFullAttention(kept.layers.map { $0.copy() }, shards: 3))
        let continued = Array(try TokenIterator(
            input: LMInput(tokens: second[27...]), model: model, cache: reused.layers, state: head.state, parameters: parameters))
        let scratch = Array(try TokenIterator(
            input: LMInput(tokens: second), model: model, cache: try model.newCache(parameters: nil), parameters: parameters))
        #expect(scratch.count == 10 && continued == scratch)
    }

    @Test("Distributed single-rank ShardedKVCache keeps 1/S KV bytes per rank and matches stock attention across chunked prefill, decode and trim",
          arguments: [2, 4])
    func distributedSingleRankShardsMatchStock(shards: Int) {
        let context = Self.context(1024, seed: 88)
        let transports = (0 ..< shards).map { _ in MockRingTransport() }
        let caches = (0 ..< shards).map { ShardedKVCache(shards: shards, localRank: $0, transport: transports[$0]) }
        func runStep(_ range: Range<Int>, seed: UInt64) {
            let queries = Self.normal([1, Self.kvHeads * Self.groups, range.count, Self.dim], seed)
            let mask: MLXFast.ScaledDotProductAttentionMaskMode = range.count == 1 ? .none : .causal
            let expected = MLXFast.scaledDotProductAttention(
                queries: queries, keys: context.keys[.ellipsis, ..<range.upperBound, 0...],
                values: context.values[.ellipsis, ..<range.upperBound, 0...], scale: Self.scale, mask: mask)
            var gathered: [RingAttentionCore.Partial] = []
            for (cache, transport) in zip(caches, transports) {
                transport.replay = nil
                let probe = cache.copy() as! ShardedKVCache
                _ = probe.updateAndAttend(
                    queries: queries, keys: context.keys[.ellipsis, range, 0...], values: context.values[.ellipsis, range, 0...],
                    scale: Self.scale, mask: mask)
                gathered.append(contentsOf: transport.captured)
            }
            for (cache, transport) in zip(caches, transports) {
                transport.replay = gathered
                let output = cache.updateAndAttend(
                    queries: queries, keys: context.keys[.ellipsis, range, 0...], values: context.values[.ellipsis, range, 0...],
                    scale: Self.scale, mask: mask)
                #expect(Self.relativeGap(output, expected) < Self.tolerance)
            }
        }
        for start in stride(from: 0, to: 1016, by: 254) { runStep(start ..< min(1016, start + 254), seed: UInt64(100 + start)) }
        for pos in 1016 ..< 1024 { runStep(pos ..< (pos + 1), seed: UInt64(200 + pos)) }
        let stock = KVCacheSimple()
        _ = stock.update(keys: context.keys, values: context.values)
        let stockBytes = stock.innerState().reduce(0) { $0 + $1.nbytes }
        let stepBytes = 256 * Self.kvHeads * Self.dim * 2 * MemoryLayout<Float>.size
        for (rank, cache) in caches.enumerated() {
            let activeBytes = cache.state.reduce(0) { $0 + $1.nbytes }
            #expect(cache.offset == 1024 && cache.shardSizes[rank] == 1024 / shards)
            #expect(activeBytes == stockBytes / shards)
            #expect(cache.localShardBytes <= stockBytes / shards + stepBytes)
        }
        for cache in caches { #expect(cache.trim(19) == 19 && cache.offset == 1005) }
    }
}

private final class MockRingTransport: RingPartialTransport {
    var captured: [RingAttentionCore.Partial] = []
    var replay: [RingAttentionCore.Partial]?
    func gathered(_ local: [RingAttentionCore.Partial]) -> [RingAttentionCore.Partial] {
        if let replay { return replay }
        captured = local
        return local
    }
}
