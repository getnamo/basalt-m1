import BasaltCore
import MLX
import MLXLMCommon
import MLXNN

enum ClusteredHeadReduction: String, Sendable, CaseIterable {
    case rawRows
    case normalizedRows
    case innerProductAugmented
}

struct ClusteredHeadConfig: Sendable, Equatable {
    var clusters = 2048
    var probes = 32
    var reduction = ClusteredHeadReduction.rawRows
    var sampleRows = 32_768
    var chunkRows = 8192
    var seed: UInt64 = 0
}

struct ClusteredVocabularyLayout: Sendable, Equatable {
    let order: [Int32]
    let offsets: [Int]

    init(assignments: [Int32], clusters: Int) {
        var counts = [Int](repeating: 0, count: clusters)
        for cluster in assignments { counts[Int(cluster)] += 1 }
        var offsets = [0]
        offsets.reserveCapacity(clusters + 1)
        for count in counts { offsets.append(offsets[offsets.count - 1] + count) }
        var next = Array(offsets.dropLast())
        var order = [Int32](repeating: 0, count: assignments.count)
        for (token, cluster) in assignments.enumerated() {
            order[next[Int(cluster)]] = Int32(token)
            next[Int(cluster)] += 1
        }
        self.order = order
        self.offsets = offsets
    }

    var clusters: Int { offsets.count - 1 }

    var slotWidth: Int { max(1, (order.count + clusters - 1) / max(1, clusters)) }

    func slots() -> (cluster: [Int32], within: [Int32], perCluster: [Int32], tokens: [Int32]) {
        let width = slotWidth
        var cluster: [Int32] = []
        var within: [Int32] = []
        var perCluster: [Int32] = []
        var tokens: [Int32] = []
        for index in 0 ..< clusters {
            let starts = stride(from: offsets[index], to: offsets[index + 1], by: width)
            for (rank, start) in starts.enumerated() {
                let members = order[start ..< min(start + width, offsets[index + 1])]
                cluster.append(Int32(index))
                within.append(Int32(rank))
                tokens.append(contentsOf: members)
                tokens.append(contentsOf: repeatElement(-1, count: width - members.count))
            }
            perCluster.append(Int32((offsets[index + 1] - offsets[index] + width - 1) / width))
        }
        return (cluster, within, perCluster, tokens)
    }
}

struct ClusteredHeadWeight {
    struct Layout: Sendable, Equatable {
        let groupSize: Int
        let bits: Int
        let mode: QuantizationMode

        static let dense = Layout(groupSize: 0, bits: 0, mode: .affine)
    }

    let weight: MLXArray
    let scales: MLXArray?
    let biases: MLXArray?
    let globalScale: MLXArray?
    let directGlobalScale: Bool
    let layout: Layout

    var groupSize: Int { layout.groupSize }
    var bits: Int { layout.bits }
    var mode: QuantizationMode { layout.mode }

    var rows: Int { weight.dim(0) }

    var dimensions: Int { scales == nil ? weight.dim(1) : weight.dim(1) * 32 / bits }

    func denseRows(_ range: Range<Int>) -> MLXArray {
        guard let scales else { return weight[range] }
        let quantization = BaseConfiguration.Quantization(groupSize: groupSize, bits: bits, mode: mode)
        let slicedScale = slicedGlobalScale(range)
        if directGlobalScale {
            return UniversalSourceReader.dequantizeDirectGlobalScale(
                weight[range], scales: scales[range], biases: biases?[range],
                globalScale: slicedScale, quantization: quantization, dtype: .float32)
        }
        return UniversalSourceReader.dequantizeWithGlobalScale(
            weight[range], scales: scales[range], biases: biases?[range],
            globalScale: slicedScale, quantization: quantization, dtype: nil)
    }

    func gathered(_ ids: MLXArray) -> ClusteredHeadWeight {
        let gatheredScale: MLXArray?
        if let globalScale, UniversalSourceReader.isPerLeadingSliceGlobalScale(globalScale, count: rows) {
            gatheredScale = globalScale.take(ids, axis: 0)
        } else {
            gatheredScale = globalScale
        }
        return ClusteredHeadWeight(
            weight: weight.take(ids, axis: 0), scales: scales?.take(ids, axis: 0), biases: biases?.take(ids, axis: 0),
            globalScale: gatheredScale, directGlobalScale: directGlobalScale, layout: layout)
    }

    func logits(_ x: MLXArray) -> MLXArray {
        guard let scales else { return matmul(x, weight.T) }
        let alignedX = (scales.dtype.isFloatingPoint && x.dtype != scales.dtype) ? x.asType(scales.dtype) : x
        let out = quantizedMM(
            alignedX, weight, scales: scales, biases: biases, transpose: true, groupSize: groupSize, bits: bits, mode: mode)
        guard let globalScale else { return out }
        let scaleF32 = globalScale.size == 1 ? globalScale.asType(.float32).reshaped([]) : globalScale.asType(.float32).reshaped(1, -1)
        let factor = directGlobalScale ? scaleF32 : (scaleF32 / Float(448 * 6))
        return (out.asType(.float32) * factor).asType(out.dtype)
    }

    private func slicedGlobalScale(_ range: Range<Int>) -> MLXArray? {
        guard let globalScale else { return nil }
        return UniversalSourceReader.isPerLeadingSliceGlobalScale(globalScale, count: rows) ? globalScale[range] : globalScale
    }
}

extension ClusteredHeadWeight {
    init(dense: MLXArray) {
        self.init(weight: dense, scales: nil, biases: nil, globalScale: nil, directGlobalScale: false, layout: .dense)
    }

    init?(head: Linear?, embedding: Embedding? = nil) {
        if let head {
            guard head.bias == nil else { return nil }
            if type(of: head) == Linear.self {
                self.init(dense: head.weight)
            } else if let direct = head as? Raon1GlobalScaledLinear, type(of: direct) == Raon1GlobalScaledLinear.self {
                let layout = Layout(groupSize: direct.groupSize, bits: direct.bits, mode: direct.mode)
                self.init(
                    weight: direct.weight, scales: direct.scales, biases: nil,
                    globalScale: direct.globalScale, directGlobalScale: true, layout: layout)
            } else if let quantized = head as? QuantizedLinear,
                      type(of: quantized) == QuantizedLinear.self || type(of: quantized) == SmallMQuantizedLinear.self {
                let layout = Layout(groupSize: quantized.groupSize, bits: quantized.bits, mode: quantized.mode)
                self.init(
                    weight: quantized.weight, scales: quantized.scales, biases: quantized.biases,
                    globalScale: quantized.globalScale, directGlobalScale: false, layout: layout)
            } else {
                return nil
            }
        } else if let embedding, type(of: embedding) == Embedding.self {
            self.init(dense: embedding.weight)
        } else if let quantized = embedding as? QuantizedEmbedding, type(of: quantized) == QuantizedEmbedding.self {
            let layout = Layout(groupSize: quantized.groupSize, bits: quantized.bits, mode: quantized.mode)
            self.init(
                weight: quantized.weight, scales: quantized.scales, biases: quantized.biases,
                globalScale: quantized.globalScale, directGlobalScale: false, layout: layout)
        } else {
            return nil
        }
    }
}

struct ClusteredOutputHead {
    let weight: ClusteredHeadWeight
    let centroids: MLXArray
    let layout: ClusteredVocabularyLayout
    var probes: Int
    let slotCluster: MLXArray
    let slotWithin: MLXArray
    let clusterSlots: MLXArray
    let slotTokens: MLXArray

    init(weight: ClusteredHeadWeight, centroids: MLXArray, layout: ClusteredVocabularyLayout, probes: Int) {
        let slots = layout.slots()
        self.weight = weight
        self.centroids = centroids
        self.layout = layout
        self.probes = probes
        slotCluster = MLXArray(slots.cluster)
        slotWithin = MLXArray(slots.within)
        clusterSlots = MLXArray(slots.perCluster)
        slotTokens = MLXArray(slots.tokens, [slots.cluster.count, layout.slotWidth])
    }

    var slotCount: Int { slotCluster.dim(0) }

    func probedSlots(_ hidden: MLXArray) -> (slots: MLXArray, wholeClusters: MLXArray) {
        let query = hidden.reshaped(1, -1)
        let aligned = query.dtype == centroids.dtype ? query : query.asType(centroids.dtype)
        let scores = matmul(aligned, centroids.T).reshaped(-1).asType(.float32)
        let order = argSort(-scores, axis: -1)
        let sizes = clusterSlots.take(order, axis: 0)
        let before = cumsum(sizes, axis: 0, inclusive: false)
        let key = before.take(argSort(order, axis: -1).take(slotCluster, axis: 0), axis: 0) + slotWithin
        let count = max(1, min(probes, slotCount))
        let whole = ((before + sizes) .<= MLXArray(Int32(count))) .&& (sizes .> MLXArray(Int32(0)))
        return (argPartition(key, kth: count - 1, axis: -1)[..<count], whole.sum())
    }

    func candidates(_ hidden: MLXArray) -> (tokens: MLXArray, logits: MLXArray) {
        let x = hidden.reshaped(1, -1)
        let tokens = slotTokens.take(probedSlots(x).slots, axis: 0).reshaped(-1)
        let valid = tokens .>= MLXArray(Int32(0))
        let logits = weight.gathered(maximum(tokens, MLXArray(Int32(0)))).logits(x).reshaped(-1).asType(.float32)
        return (tokens, which(valid, logits, -Float.infinity))
    }

    func argMax(_ hidden: MLXArray) -> MLXArray {
        let (tokens, logits) = candidates(hidden)
        return tokens.take(logits.argMax(), axis: 0).reshaped(1)
    }

    func sparseLogits(_ hidden: MLXArray) -> MLXArray {
        let dim = weight.dimensions
        let vocab = weight.rows
        let outShape = (hidden.ndim > 0 ? Array(hidden.shape.dropLast()) : []) + [vocab]
        guard hidden.size > 0, dim > 0 else {
            return MLXArray.zeros(outShape, dtype: .float32)
        }
        let rowCount = hidden.size / dim
        if rowCount == 1 {
            return singleRowSparseLogits(hidden.reshaped(1, dim)).reshaped(outShape)
        }
        let flat = hidden.reshaped(rowCount, dim)
        let rows = (0 ..< rowCount).map { singleRowSparseLogits(flat[$0 ..< ($0 + 1)]) }
        return stacked(rows, axis: 0).reshaped(outShape)
    }

    private func singleRowSparseLogits(_ row: MLXArray) -> MLXArray {
        let (tokens, scores) = candidates(row)
        let vocab = weight.rows
        let safeIndex = which(tokens .>= MLXArray(Int32(0)), tokens, MLXArray(Int32(vocab)))
        let base = MLXArray.full([vocab + 1], values: MLXArray(-Float.infinity))
        return putAlong(base, safeIndex, values: scores, axis: 0)[..<vocab]
    }
}

extension ClusteredOutputHead {
    static func build(_ weight: ClusteredHeadWeight, config: ClusteredHeadConfig = .init()) throws(EMeansError) -> ClusteredOutputHead {
        try validateBuild(weight: weight, config: config)
        let chunkRows = config.chunkRows
        let maxNorm = config.reduction == .innerProductAugmented ? maximumRowNorm(weight, chunkRows: chunkRows) : 0
        let reduce = { (rows: MLXArray) -> MLXArray in Self.reduced(rows, reduction: config.reduction, maxNorm: maxNorm) }
        let fitted = try fitCentroids(weight, config: config, chunkRows: chunkRows, reduce: reduce)
        let assigned = assign(weight, centroids: fitted, chunkRows: chunkRows, reduce: reduce)
        let means = assigned.means.asType(weight.denseRows(0 ..< 1).dtype)
        eval(means)
        return ClusteredOutputHead(
            weight: weight, centroids: means,
            layout: ClusteredVocabularyLayout(assignments: assigned.assignments, clusters: config.clusters),
            probes: config.probes)
    }

    private static func validateBuild(weight: ClusteredHeadWeight, config: ClusteredHeadConfig) throws(EMeansError) {
        guard weight.rows >= 1, config.clusters >= 1, config.clusters <= weight.rows else {
            throw .invalidClusterCount(clusters: config.clusters, points: weight.rows)
        }
        guard weight.dimensions >= 1 else {
            throw .invalidDimension(weight.dimensions)
        }
        guard config.probes >= 1 else {
            throw .invalidParameter("probes must be >= 1")
        }
        guard config.chunkRows >= 1 else {
            throw .invalidParameter("chunkRows must be >= 1")
        }
        guard config.sampleRows >= 1 else {
            throw .invalidParameter("sampleRows must be >= 1")
        }
    }

    private static func fitCentroids(
        _ weight: ClusteredHeadWeight,
        config: ClusteredHeadConfig,
        chunkRows: Int,
        reduce: (MLXArray) -> MLXArray
    ) throws(EMeansError) -> MLXArray {
        var rng = SplitMix64(seed: config.seed)
        let picks = EMeansCore.sampleUniqueIndices(
            count: weight.rows, k: min(weight.rows, max(config.clusters, config.sampleRows)), rng: &rng)
        var chunks: [MLXArray] = []
        for start in stride(from: 0, to: picks.count, by: chunkRows) {
            let slice = Array(picks[start ..< min(picks.count, start + chunkRows)])
            let reducedChunk = reduce(weight.gathered(MLXArray(slice)).denseRows(0 ..< slice.count).asType(.float32))
            eval(reducedChunk)
            chunks.append(reducedChunk)
        }
        let sample = chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: 0)
        eval(sample)
        let fit = try EMeans.fit(sample, config: EMeansConfig(clusters: config.clusters, seed: config.seed))
        eval(fit.centroids)
        return fit.centroids
    }

    static func reduced(_ rows: MLXArray, reduction: ClusteredHeadReduction, maxNorm: Float) -> MLXArray {
        let squaredNorms = rows.square().sum(axis: -1, keepDims: true)
        switch reduction {
        case .rawRows:
            return rows
        case .normalizedRows:
            return rows / maximum(sqrt(squaredNorms), MLXArray(Float(1e-12)))
        case .innerProductAugmented:
            let extra = sqrt(maximum(MLXArray(maxNorm * maxNorm) - squaredNorms, MLXArray(Float(0))))
            return concatenated([rows, extra], axis: -1)
        }
    }

    static func maximumRowNorm(_ weight: ClusteredHeadWeight, chunkRows: Int) -> Float {
        var peak: Float = 0
        for start in stride(from: 0, to: weight.rows, by: chunkRows) {
            let rows = weight.denseRows(start ..< min(weight.rows, start + chunkRows)).asType(.float32)
            peak = max(peak, rows.square().sum(axis: -1).max().item(Float.self))
        }
        return peak.squareRoot()
    }

    static func assign(
        _ weight: ClusteredHeadWeight,
        centroids: MLXArray,
        chunkRows: Int,
        reduce: (MLXArray) -> MLXArray
    ) -> (assignments: [Int32], means: MLXArray) {
        let clusters = centroids.dim(0)
        let effectiveChunk = min(chunkRows, max(1, 4_194_304 / max(1, clusters)))
        var sums = MLXArray.zeros([clusters, weight.dimensions], dtype: .float32)
        var counts = MLXArray.zeros([clusters], dtype: .float32)
        var assignments: [Int32] = []
        assignments.reserveCapacity(weight.rows)
        for start in stride(from: 0, to: weight.rows, by: effectiveChunk) {
            let rows = weight.denseRows(start ..< min(weight.rows, start + effectiveChunk)).asType(.float32)
            let nearest = EMeans.nearestIndices(points: reduce(rows), centroids: centroids)
            sums = sums.at[nearest].add(rows)
            counts = counts.at[nearest].add(MLXArray(Float(1)))
            eval(nearest, sums, counts)
            assignments.append(contentsOf: nearest.asArray(Int32.self))
        }
        return (assignments, sums / maximum(expandedDimensions(counts, axis: -1), MLXArray(Float(1))))
    }
}
