import MLX

enum RingAttentionCore {
    struct Partial {
        var logMass: MLXArray
        var output: MLXArray
    }

    static func split(_ tokens: Int, into shards: Int) -> [Range<Int>] {
        precondition(shards >= 1 && tokens >= 0, "a ring has at least one shard and no negative length")
        let (base, extra) = (tokens / shards, tokens % shards)
        var start = 0
        return (0 ..< shards).map { shard in
            let range = start ..< (start + base + (shard < extra ? 1 : 0))
            start = range.upperBound
            return range
        }
    }

    static func covers(_ mask: MLXFast.ScaledDotProductAttentionMaskMode, keys total: Int) -> Bool {
        mask.mask.map { $0.dim(-1) == total } ?? true
    }

    static func shardMask(
        _ mask: MLXFast.ScaledDotProductAttentionMaskMode, queries: Int, shard: Range<Int>, total: Int
    ) -> MLXArray? {
        guard case .causal = mask else { return mask.mask.map { $0[.ellipsis, shard] } }
        let firstRow = total - queries
        guard shard.upperBound - 1 > firstRow else { return nil }
        let rows = MLXArray(Int32(firstRow) ..< Int32(total))[0..., .newAxis]
        let columns = MLXArray(Int32(shard.lowerBound) ..< Int32(shard.upperBound))[.newAxis]
        return rows .>= columns
    }

    static func shardMask(
        _ mask: MLXFast.ScaledDotProductAttentionMaskMode, queries: Int, ranges: [Range<Int>], total: Int
    ) -> MLXArray? {
        guard ranges.count != 1 else { return shardMask(mask, queries: queries, shard: ranges[0], total: total) }
        guard !ranges.isEmpty else { return nil }
        if case .causal = mask {
            let firstRow = total - queries
            guard let upper = ranges.last?.upperBound, upper - 1 > firstRow else { return nil }
            let rows = MLXArray(Int32(firstRow) ..< Int32(total))[0..., .newAxis]
            let columns = MLXArray(ranges.flatMap { Int32($0.lowerBound) ..< Int32($0.upperBound) })[.newAxis]
            return rows .>= columns
        }
        return mask.mask.map { array in
            array.take(MLXArray(ranges.flatMap { Int32($0.lowerBound) ..< Int32($0.upperBound) }), axis: -1)
        }
    }

    static func emptyPartial(batch: Int, heads: Int, rows: Int, valueDim: Int, dtype: DType) -> Partial {
        Partial(
            logMass: broadcast(MLXArray(-Float.infinity), to: [batch, heads, rows, 1]),
            output: MLXArray.zeros([batch, heads, rows, valueDim], dtype: dtype))
    }

    static func partial(queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float, mask: MLXArray?) -> Partial {
        let (batch, heads, rows) = (queries.dim(0), queries.dim(1), queries.dim(2))
        guard keys.dim(2) > 0 else {
            return emptyPartial(batch: batch, heads: heads, rows: rows, valueDim: values.dim(3), dtype: values.dtype)
        }
        let (kvHeads, groups) = (keys.dim(1), heads / keys.dim(1))
        let grouped = groups > 1
        let q = grouped ? queries.reshaped(batch, kvHeads, groups, rows, queries.dim(3)) : queries
        let k = grouped ? keys.expandedDimensions(axis: 2) : keys
        let v = grouped ? values.expandedDimensions(axis: 2) : values
        var scores = matmul(q * scale, k.swappedAxes(-1, -2)).asType(.float32)
        if let mask { scores = masked(scores, by: grouped ? lifted(mask, kvHeads: kvHeads, groups: groups) : mask) }
        let peak = scores.max(axis: -1, keepDims: true)
        let anchor = MLX.where(isFinite(peak), peak, Float(0))
        let weights = (scores - anchor).exp()
        let mass = weights.sum(axis: -1, keepDims: true)
        let local = (weights / maximum(mass, Float.leastNormalMagnitude)).asType(v.dtype)
        return Partial(
            logMass: (anchor + mass.log()).reshaped(batch, heads, rows, 1),
            output: matmul(local, v).reshaped(batch, heads, rows, values.dim(3)))
    }

    static func merge(_ partials: [Partial]) -> Partial {
        precondition(!partials.isEmpty, "a merge needs at least one shard's partial")
        let masses = stacked(partials.map(\.logMass))
        let peak = masses.max(axis: 0)
        let anchor = MLX.where(isFinite(peak), peak, Float(0))
        let weights = (masses - anchor).exp()
        let mass = weights.sum(axis: 0)
        let outputs = stacked(partials.map(\.output))
        let shares = (weights / maximum(mass, Float.leastNormalMagnitude)).asType(outputs.dtype)
        return Partial(logMass: anchor + mass.log(), output: (shares * outputs).sum(axis: 0))
    }

    static func masked(_ scores: MLXArray, by mask: MLXArray) -> MLXArray {
        mask.dtype == .bool ? MLX.where(mask, scores, -Float.infinity) : scores + mask.asType(.float32)
    }

    static func lifted(_ mask: MLXArray, kvHeads: Int, groups: Int) -> MLXArray {
        guard mask.ndim >= 3 else { return mask }
        if mask.dim(-3) == 1 { return mask.expandedDimensions(axis: -3) }
        var shape = mask.shape
        shape.replaceSubrange((mask.ndim - 3) ..< (mask.ndim - 2), with: [kvHeads, groups])
        return mask.reshaped(shape)
    }
}
