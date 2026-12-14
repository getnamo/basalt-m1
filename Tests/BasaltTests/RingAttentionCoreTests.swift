import Foundation
import Testing
import MLX
import MLXLMCommon
@testable import BasaltInference

@Suite("Ring Attention merge: per-shard partial attention combined with an online softmax equals one attention pass over the concatenated keys (#1000, #228)")
struct RingAttentionCoreTests {
    static let kvHeads = 2, groups = 2, dim = 16, tokens = 31
    static let scale = Float(1) / Float(16).squareRoot()
    static let tolerance: Float = 1e-4

    static let cutSets: [[Int]] = [[], [7], [3, 20], [5, 5, 26], [0, 0, 30], [1, 2, 3], [31]]

    static func normal(_ shape: [Int], _ seed: UInt64) -> MLXArray {
        MLXRandom.normal(shape, key: MLXRandom.key(seed))
    }

    static func relativeGap(_ got: MLXArray, _ reference: MLXArray) -> Float {
        abs(got - reference).max().item(Float.self) / max(abs(reference).max().item(Float.self), 1e-12)
    }

    static func ranges(_ cuts: [Int], total: Int) -> [Range<Int>] {
        let bounds = [0] + cuts + [total]
        return zip(bounds, bounds.dropFirst()).map { $0 ..< $1 }
    }

    static func partials(
        _ queries: MLXArray, _ keys: MLXArray, _ values: MLXArray, cuts: [Int], mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> [RingAttentionCore.Partial] {
        let total = keys.dim(2)
        return ranges(cuts, total: total).map { range in
            RingAttentionCore.partial(
                queries: queries, keys: keys[.ellipsis, range, 0...], values: values[.ellipsis, range, 0...], scale: scale,
                mask: range.isEmpty ? nil : RingAttentionCore.shardMask(mask, queries: queries.dim(2), shard: range, total: total))
        }
    }

    static func stock(
        _ queries: MLXArray, _ keys: MLXArray, _ values: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
    }

    static func fixture(queries count: Int, seed: UInt64) -> (queries: MLXArray, keys: MLXArray, values: MLXArray) {
        (normal([1, kvHeads * groups, count, dim], seed), normal([1, kvHeads, tokens, dim], seed + 1), normal([1, kvHeads, tokens, dim], seed + 2))
    }

    @Test("On a 2-query, 5-key, 3-wide tensor, three shards with an empty one in the middle merge to a scalar softmax(QKᵀ·scale)·V computed with plain loops, relative gap below 1e-5")
    func scalarReference() {
        let q: [[Float]] = [[0.5, -1, 2], [1.5, 0.25, -0.75]]
        let k: [[Float]] = [[1, 0, -1], [0.5, 2, 0.25], [-1.5, 0.75, 1], [2, -0.5, 0.5], [0, 1, 1]]
        let v: [[Float]] = [[1, 2, 3], [-1, 0.5, 4], [0, -2, 1], [3, 1, -1], [2, 2, 2]]
        let scale: Float = 0.5
        let expected: [Float] = q.flatMap { row -> [Float] in
            let scores = k.map { key in Double(zip(row, key).map(*).reduce(0, +) * scale) }
            let peak = scores.max() ?? 0
            let weights = scores.map { Foundation.exp($0 - peak) }
            let mass = weights.reduce(0, +)
            return (0 ..< 3).map { column in Float(zip(weights, v).map { $0 * Double($1[column]) }.reduce(0, +) / mass) }
        }
        let queries = MLXArray(q.flatMap { $0 }, [1, 1, 2, 3])
        let keys = MLXArray(k.flatMap { $0 }, [1, 1, 5, 3])
        let values = MLXArray(v.flatMap { $0 }, [1, 1, 5, 3])
        let partials = [0 ..< 2, 2 ..< 2, 2 ..< 5].map { range in
            RingAttentionCore.partial(
                queries: queries, keys: keys[.ellipsis, range, 0...], values: values[.ellipsis, range, 0...], scale: scale, mask: nil)
        }
        let merged = RingAttentionCore.merge(partials).output.asArray(Float.self)
        let largest = expected.map { Swift.abs($0) }.max() ?? 1
        #expect(merged.count == expected.count)
        for (got, want) in zip(merged, expected) {
            #expect(Swift.abs(got - want) / largest < 1e-5, "merged \(got), scalar reference \(want)")
        }
    }

    @Test("In float32 with grouped query heads, 1 to 4 shards of uneven sizes, empty shards included, merge to stock attention within a relative 1e-4: one decode row without a mask, a cached multi-token step and a full prefill under the causal mask",
          arguments: cutSets, [1, 12, 31])
    func mergedShardsMatchStock(cuts: [Int], queryRows: Int) {
        let (queries, keys, values) = Self.fixture(queries: queryRows, seed: UInt64(100 + queryRows))
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = queryRows == 1 ? .none : .causal
        let merged = RingAttentionCore.merge(Self.partials(queries, keys, values, cuts: cuts, mask: mask)).output
        let gap = Self.relativeGap(merged, Self.stock(queries, keys, values, mask: mask))
        #expect(merged.shape == [1, Self.kvHeads * Self.groups, queryRows, Self.dim])
        #expect(gap < Self.tolerance, "cuts \(cuts), \(queryRows) query rows: relative gap \(gap)")
    }

    @Test("A boolean mask, its additive form and a batch-shaped boolean mask are sliced per shard and merge to stock attention under the whole mask within a relative 1e-4",
          arguments: cutSets)
    func arrayMasksMatchStock(cuts: [Int]) {
        let rows = 12
        let (queries, keys, values) = Self.fixture(queries: rows, seed: 200)
        let allowed = createCausalMask(n: rows, offset: Self.tokens - rows)
        let additive = MLX.where(allowed, MLXArray(Float(0)), MLXArray(-Float.infinity))
        let batched = allowed.reshaped(1, 1, rows, Self.tokens)
        for mask in [allowed, additive, batched] {
            let merged = RingAttentionCore.merge(Self.partials(queries, keys, values, cuts: cuts, mask: .array(mask))).output
            let gap = Self.relativeGap(merged, Self.stock(queries, keys, values, mask: .array(allowed)))
            #expect(gap < Self.tolerance, "cuts \(cuts), mask \(mask.shape) \(mask.dtype): relative gap \(gap)")
        }
    }

    @Test("A shard whose keys are all masked reports a log mass of minus infinity and a zero output, and drops out of the merge")
    func fullyMaskedShardDropsOut() {
        let (queries, keys, values) = Self.fixture(queries: 1, seed: 300)
        let hidden = 10 ..< 20
        let index = MLXArray(Int32(0) ..< Int32(Self.tokens))
        let visible = ((index .< Int32(hidden.lowerBound)) .|| (index .>= Int32(hidden.upperBound))).reshaped(1, Self.tokens)
        let partials = Self.partials(queries, keys, values, cuts: [hidden.lowerBound, hidden.upperBound], mask: .array(visible))
        #expect(partials[1].logMass.max().item(Float.self) == -Float.infinity)
        #expect(abs(partials[1].output).max().item(Float.self) == 0)
        let merged = RingAttentionCore.merge(partials)
        let kept = RingAttentionCore.merge([partials[0], partials[2]])
        #expect(Self.relativeGap(merged.output, Self.stock(queries, keys, values, mask: .array(visible))) < Self.tolerance)
        #expect(Self.relativeGap(merged.output, kept.output) < Self.tolerance)
        #expect(isFinite(merged.logMass).all().item(Bool.self))
    }

    @Test("Merging is associative within a relative 1e-4, so a ring member may send one pre-merged partial for all its shards")
    func mergeIsAssociative() {
        let (queries, keys, values) = Self.fixture(queries: 12, seed: 400)
        let partials = Self.partials(queries, keys, values, cuts: [4, 9, 22], mask: .causal)
        let flat = RingAttentionCore.merge(partials)
        let nested = RingAttentionCore.merge([RingAttentionCore.merge(Array(partials[..<2])), RingAttentionCore.merge(Array(partials[2...]))])
        #expect(Self.relativeGap(nested.output, flat.output) < Self.tolerance)
        #expect(Self.relativeGap(nested.logMass, flat.logMass) < Self.tolerance)
        #expect(InProcessRingTransport().gathered(partials).count == partials.count)
    }

    @Test("An empty shard yields a partial of the query's shape that carries no mass")
    func emptyShardPartial() {
        let queries = Self.normal([1, Self.kvHeads * Self.groups, 3, Self.dim], 500)
        let empty = MLXArray.zeros([1, Self.kvHeads, 0, Self.dim], dtype: .float32)
        let partial = RingAttentionCore.partial(queries: queries, keys: empty, values: empty, scale: Self.scale, mask: nil)
        #expect(partial.logMass.shape == [1, Self.kvHeads * Self.groups, 3, 1])
        #expect(partial.output.shape == [1, Self.kvHeads * Self.groups, 3, Self.dim])
        #expect(partial.logMass.max().item(Float.self) == -Float.infinity)
    }

    @Test("A sequence splits into contiguous shards whose sizes differ by at most one, the earlier shards taking the remainder",
          arguments: [(10, 4, [3, 3, 2, 2]), (2, 4, [1, 1, 0, 0]), (0, 3, [0, 0, 0]), (7, 1, [7]), (9, 3, [3, 3, 3])])
    func splitIsContiguousAndEven(tokens: Int, shards: Int, sizes: [Int]) {
        let ranges = RingAttentionCore.split(tokens, into: shards)
        #expect(ranges.map(\.count) == sizes)
        #expect(ranges.first?.lowerBound == 0 && ranges.last?.upperBound == tokens)
        #expect(zip(ranges, ranges.dropFirst()).allSatisfy { $0.upperBound == $1.lowerBound })
    }

    @Test("A mask whose last axis is not the key count is reported as not covering the keys; no mask, the causal mask and a full-width mask cover them")
    func maskCoverage() {
        #expect(RingAttentionCore.covers(.none, keys: 9))
        #expect(RingAttentionCore.covers(.causal, keys: 9))
        #expect(RingAttentionCore.covers(.array(MLXArray.zeros([4, 9], dtype: .float32)), keys: 9))
        #expect(!RingAttentionCore.covers(.array(MLXArray.zeros([4, 1], dtype: .float32)), keys: 9))
        #expect(RingAttentionCore.shardMask(.causal, queries: 4, shard: 0 ..< 6, total: 9) == nil)
        #expect(RingAttentionCore.shardMask(.causal, queries: 4, shard: 6 ..< 9, total: 9)?.shape == [4, 3])
    }
}
