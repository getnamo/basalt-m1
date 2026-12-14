import Foundation
import MLX

extension GroupLatentFactorizer {
    package static func contiguousGroups(count: Int, groups: Int) -> [Int] {
        guard count > 0 else { return [] }
        let gCount = min(max(1, groups), count)
        var labels = [Int](repeating: 0, count: count)
        let (base, remainder) = (count / gCount, count % gCount)
        var cursor = 0
        for g in 0 ..< gCount {
            for _ in 0 ..< (base + (g < remainder ? 1 : 0)) {
                labels[cursor] = g
                cursor += 1
            }
        }
        return labels
    }

    package static func balancedKernelKMeans(
        similarity: MLXArray, groups: Int, iterations: Int = 16, seed: UInt64 = 0, restarts: Int = 1
    ) -> [Int] {
        let count = similarity.dim(0)
        guard groups > 1, count > groups else {
            return groups <= 1 ? [Int](repeating: 0, count: count) : Array(0 ..< count)
        }
        let cleanSim = MLX.where(isFinite(similarity), similarity.asType(.float32), MLXArray(Float(0)))
        eval(cleanSim)
        let simHost = cleanSim.asArray(Float.self)
        let trials = max(1, min(restarts, count))
        var bestLabels: [Int] = []
        var bestScore = -Double.infinity
        for trial in 0 ..< trials {
            let trialSeed = seed &+ UInt64(trial) &* 2654435761
            let centers = farthestCenters(similarity: cleanSim, count: count, groups: groups, seed: trialSeed)
            let toCenters = (-cleanSim.take(MLXArray(centers.map(Int32.init)), axis: 1)).asArray(Float.self)
            var labels = balancedAssign(cost: toCenters, groups: groups)
            for _ in 0 ..< max(1, iterations) {
                let next = balancedAssign(cost: kernelCost(cleanSim, labels: labels, groups: groups), groups: groups)
                if next == labels { break }
                labels = next
            }
            let score = withinClusterSimilarity(simHost: simHost, count: count, labels: labels, groups: groups)
            if score > bestScore {
                bestScore = score
                bestLabels = labels
            }
        }
        return bestLabels
    }

    private static func withinClusterSimilarity(simHost: [Float], count: Int, labels: [Int], groups: Int) -> Double {
        var buckets = [[Int]](repeating: [], count: groups)
        for i in 0 ..< count { buckets[labels[i]].append(i) }
        var total = 0.0
        for members in buckets where !members.isEmpty {
            var sum = 0.0
            for a in members {
                let row = a * count
                for b in members { sum += Double(simHost[row + b]) }
            }
            total += sum / Double(members.count)
        }
        return total
    }

    private static func farthestCenters(similarity: MLXArray, count: Int, groups: Int, seed: UInt64) -> [Int] {
        let first = Int(seed % UInt64(count))
        var (centers, chosen) = ([first], Set([first]))
        while centers.count < groups {
            let nearest = similarity.take(MLXArray(centers.map(Int32.init)), axis: 1).max(axis: 1).asArray(Float.self)
            var (bestIndex, bestValue) = (-1, Float.infinity)
            for i in 0 ..< count where !chosen.contains(i) {
                let val = nearest[i].isFinite ? nearest[i] : Float.infinity
                if val < bestValue { (bestIndex, bestValue) = (i, val) }
            }
            if bestIndex < 0 {
                bestIndex = (0 ..< count).first { !chosen.contains($0) } ?? 0
            }
            centers.append(bestIndex)
            chosen.insert(bestIndex)
        }
        return centers
    }

    private static func kernelCost(_ similarity: MLXArray, labels: [Int], groups: Int) -> [Float] {
        let ids = MLXArray(labels.map(Int32.init)).reshaped(-1, 1)
        let members = (ids .== MLXArray((0 ..< groups).map(Int32.init)).reshaped(1, -1)).asType(.float32)
        let sizes = maximum(members.sum(axis: 0), Float(1))
        let toGroup = matmul(similarity, members)
        let within = (members * toGroup).sum(axis: 0) / (sizes * sizes)
        return (within.reshaped(1, -1) - toGroup * Float(2) / sizes.reshaped(1, -1)).asArray(Float.self)
    }

    private static func balancedAssign(cost: [Float], groups: Int) -> [Int] {
        let count = cost.count / groups
        var capacity = (0 ..< groups).map { count / groups + ($0 < count % groups ? 1 : 0) }
        let order = (0 ..< count).map { item -> (item: Int, ranked: [Int], margin: Float) in
            let ranked = (0 ..< groups).sorted { lhs, rhs in
                let (a, b) = (cost[item * groups + lhs], cost[item * groups + rhs])
                return a != b ? a < b : lhs < rhs
            }
            let margin = groups > 1 ? cost[item * groups + ranked[1]] - cost[item * groups + ranked[0]] : 0
            return (item, ranked, margin)
        }.sorted { $0.margin != $1.margin ? $0.margin > $1.margin : $0.item < $1.item }
        var labels = [Int](repeating: 0, count: count)
        for entry in order {
            guard let group = entry.ranked.first(where: { capacity[$0] > 0 }) else { continue }
            labels[entry.item] = group
            capacity[group] -= 1
        }
        return labels
    }
}

extension GroupLatentFactorizer {
    package static func subspaceBasis(rows: MLXArray, rank: Int, probe: MLXArray) -> MLXArray {
        let fRows = rows.asType(.float32)
        let maxAbs = abs(fRows).max().item(Float.self)
        guard maxAbs.isFinite, maxAbs > 1e-12 else {
            return MLXArray.zeros([rank, fRows.dim(1)], dtype: .float32)
        }
        let scaled = fRows / maxAbs
        let y0 = MLXLinalg.qr(matmul(scaled, probe), stream: .cpu).0
        let q0 = MLXLinalg.qr(matmul(scaled.T, y0), stream: .cpu).0
        let y1 = MLXLinalg.qr(matmul(scaled, q0), stream: .cpu).0
        let q = MLXLinalg.qr(matmul(scaled.T, y1), stream: .cpu).0
        let projected = matmul(scaled, q)
        let gram = matmul(projected.T, projected)
        let vectors = MLXLinalg.eigh((gram + gram.T) * Float(0.5), stream: .cpu).1
        let cols = vectors.dim(1)
        let keep = min(rank, cols)
        let basis = matmul(q, vectors[0..., (cols - keep) ..< cols]).T
        if keep == rank { return basis }
        let pad = MLXArray.zeros([rank - keep, fRows.dim(1)], dtype: .float32)
        return concatenated([basis, pad], axis: 0)
    }

    package static func subspaceCosineSimilarity(_ bases: [MLXArray]) -> MLXArray {
        let (count, rank) = (bases.count, bases[0].dim(0))
        let all = concatenated(bases, axis: 0)
        let overlap = matmul(all, all.T)
        return (overlap * overlap).reshaped(count, rank, count, rank).sum(axes: [1, 3]) / Float(max(rank, 1))
    }

    static func partitionExperts(
        geometry: LayerGeometry,
        groups: Int,
        config: GroupLatentConfig,
        inWhitening: MLXArray?,
        outWhiteners: [MLXArray?]?,
        readExpert: (Int) -> ExpertWeights
    ) -> [Int] {
        guard groups > 1, geometry.numExperts > groups else {
            return groups <= 1 ? [Int](repeating: 0, count: geometry.numExperts) : Array(0 ..< geometry.numExperts)
        }
        if config.grouping == .contiguous {
            return contiguousGroups(count: geometry.numExperts, groups: groups)
        }
        let inRank = min(max(1, config.subspaceRank), min(geometry.hiddenSize, 2 * geometry.intermediateSize))
        let outRank = min(max(1, config.subspaceRank), min(geometry.hiddenSize, geometry.intermediateSize))
        let probeIn = MLXRandom.normal([geometry.hiddenSize, min(inRank + 8, geometry.hiddenSize)], key: MLXRandom.key(config.seed))
        let probeOut = MLXRandom.normal([geometry.hiddenSize, min(outRank + 8, geometry.hiddenSize)], key: MLXRandom.key(config.seed &+ 1))
        var (inBases, outBases) = ([MLXArray](), [MLXArray]())
        inBases.reserveCapacity(geometry.numExperts)
        if config.compressOutput { outBases.reserveCapacity(geometry.numExperts) }
        for expert in 0 ..< geometry.numExperts {
            let w = readExpert(expert)
            let rawIn = concatenated([w.gate, w.up], axis: 0)
            let inRows = inWhitening.map { matmul(rawIn, $0) } ?? rawIn
            let bIn = subspaceBasis(rows: inRows, rank: inRank, probe: probeIn)
            if config.compressOutput {
                let outRows = outWhiteners?[expert].map { matmul($0.T, w.down.T) } ?? w.down.T
                let bOut = subspaceBasis(rows: outRows, rank: outRank, probe: probeOut)
                eval(bIn, bOut)
                outBases.append(bOut)
            } else {
                eval(bIn)
            }
            inBases.append(bIn)
        }
        let sim = config.compressOutput
            ? subspaceCosineSimilarity(inBases) * Float(2.0 / 3.0) + subspaceCosineSimilarity(outBases) * Float(1.0 / 3.0)
            : subspaceCosineSimilarity(inBases)
        eval(sim)
        return balancedKernelKMeans(
            similarity: sim, groups: groups, iterations: config.kMeansIterations,
            seed: config.seed, restarts: config.kMeansRestarts)
    }
}
