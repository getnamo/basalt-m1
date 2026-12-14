import Foundation

struct CARTFitOptions: Sendable {
    var treeCount: Int = 24
    var maxDepth: Int = 3
    var learningRate: Double = 0.15
    var minSamplesLeaf: Int = 2
    var mtry: Int? = nil
    var featureWeights: [Double]? = nil
    var forbiddenPair: (Int, Int)? = nil
    var useBoosting: Bool = true
    var seed: UInt64 = 42
}

struct CARTPathRecord: Sendable {
    var features: [Int]
    var thresholds: [Double]
    var goLeft: [Bool]
    var leafCount: Int
    var gainSum: Double
}

enum CARTRegressionBuilder: Sendable {
    struct FitResult: Sendable {
        var ensemble: ContinuousTreeEnsemble
        var featureImportances: [Double]
        var paths: [CARTPathRecord]
    }

    private struct Context {
        let samples: [[Double]]
        let d: Int
        let options: CARTFitOptions
    }

    private struct BuilderState {
        var blocked: [Bool]
        var nodes: [ContinuousTreeNode]
        var importances: [Double]
        var path: CARTPathRecord
        var paths: [CARTPathRecord]
        var rng: SplitMix64
    }

    static func fit(dataset: TabularDataset, options: CARTFitOptions) -> FitResult {
        let n = dataset.samples.count
        let d = dataset.featureCount
        let meanY = dataset.targets.reduce(0.0, +) / Double(n)
        var residuals = options.useBoosting ? dataset.targets.map { $0 - meanY } : dataset.targets
        let base = options.useBoosting ? meanY : 0.0
        let lr = options.useBoosting ? options.learningRate : (1.0 / Double(max(1, options.treeCount)))
        var preds = Array(repeating: base, count: n)
        var trees: [ContinuousTree] = []
        var importances = Array(repeating: 0.0, count: d)
        var allPaths: [CARTPathRecord] = []
        var rng = SplitMix64(seed: options.seed)
        let ctx = Context(samples: dataset.samples, d: d, options: options)
        let allIndices = Array(0 ..< n)
        for _ in 0 ..< options.treeCount {
            let rowIndices = options.useBoosting ? allIndices : (0 ..< n).map { _ in Int(rng.next() % UInt64(n)) }
            var state = BuilderState(
                blocked: Array(repeating: false, count: d),
                nodes: [],
                importances: importances,
                path: CARTPathRecord(features: [], thresholds: [], goLeft: [], leafCount: 0, gainSum: 0.0),
                paths: allPaths,
                rng: rng
            )
            _ = buildNode(ctx: ctx, indices: rowIndices, targets: residuals, depth: 0, state: &state)
            importances = state.importances
            allPaths = state.paths
            rng = state.rng
            let tree = ContinuousTree(nodes: state.nodes, weight: lr)
            trees.append(tree)
            if options.useBoosting {
                for r in 0 ..< n {
                    preds[r] += lr * tree.predict(dataset.samples[r])
                    residuals[r] = dataset.targets[r] - preds[r]
                }
            }
        }
        return FitResult(
            ensemble: ContinuousTreeEnsemble(featureCount: d, baseValue: base, trees: trees),
            featureImportances: importances,
            paths: allPaths
        )
    }

    private static func buildNode(
        ctx: Context,
        indices: [Int],
        targets: [Double],
        depth: Int,
        state: inout BuilderState
    ) -> Int {
        let count = Double(indices.count)
        let mean = indices.reduce(0.0) { $0 + targets[$1] } / max(1.0, count)
        let canSplit = depth < ctx.options.maxDepth && indices.count >= 2 * ctx.options.minSamplesLeaf
        guard canSplit else {
            return appendLeaf(mean: mean, count: count, leafSamples: indices.count, state: &state)
        }
        let candidates = sampleFeatures(d: ctx.d, blocked: state.blocked, options: ctx.options, rng: &state.rng)
        guard let split = bestSplit(ctx: ctx, indices: indices, targets: targets, candidates: candidates) else {
            return appendLeaf(mean: mean, count: count, leafSamples: indices.count, state: &state)
        }
        state.importances[split.feature] += split.gain
        let nodeIndex = state.nodes.count
        state.nodes.append(.leaf(value: mean, cover: count))
        let newlyBlocked = applyPairBlock(feature: split.feature, pair: ctx.options.forbiddenPair, blocked: &state.blocked)
        let leftIdx = indices.filter { ctx.samples[$0][split.feature] <= split.threshold }
        let rightIdx = indices.filter { ctx.samples[$0][split.feature] > split.threshold }
        let leftChild = recurseChild(
            ctx: ctx,
            branch: ChildBranchSpec(indices: leftIdx, targets: targets, depth: depth + 1, split: (split.feature, split.threshold, split.gain, true)),
            state: &state
        )
        let rightChild = recurseChild(
            ctx: ctx,
            branch: ChildBranchSpec(indices: rightIdx, targets: targets, depth: depth + 1, split: (split.feature, split.threshold, split.gain, false)),
            state: &state
        )
        if let newlyBlocked { state.blocked[newlyBlocked] = false }
        state.nodes[nodeIndex] = .split(feature: split.feature, threshold: split.threshold, left: leftChild, right: rightChild, cover: count)
        return nodeIndex
    }

    private static func appendLeaf(mean: Double, count: Double, leafSamples: Int, state: inout BuilderState) -> Int {
        let idx = state.nodes.count
        state.nodes.append(.leaf(value: mean, cover: count))
        var leafPath = state.path
        leafPath.leafCount = leafSamples
        state.paths.append(leafPath)
        return idx
    }

    private struct ChildBranchSpec {
        let indices: [Int]
        let targets: [Double]
        let depth: Int
        let split: (feature: Int, threshold: Double, gain: Double, goLeft: Bool)
    }

    private static func recurseChild(
        ctx: Context,
        branch: ChildBranchSpec,
        state: inout BuilderState
    ) -> Int {
        state.path.features.append(branch.split.feature)
        state.path.thresholds.append(branch.split.threshold)
        state.path.goLeft.append(branch.split.goLeft)
        state.path.gainSum += branch.split.gain
        let child = buildNode(ctx: ctx, indices: branch.indices, targets: branch.targets, depth: branch.depth, state: &state)
        state.path.features.removeLast()
        state.path.thresholds.removeLast()
        state.path.goLeft.removeLast()
        state.path.gainSum -= branch.split.gain
        return child
    }

    private static func applyPairBlock(feature: Int, pair: (Int, Int)?, blocked: inout [Bool]) -> Int? {
        guard let pair else { return nil }
        if feature == pair.0, !blocked[pair.1] { blocked[pair.1] = true; return pair.1 }
        if feature == pair.1, !blocked[pair.0] { blocked[pair.0] = true; return pair.0 }
        return nil
    }

    private static func sampleFeatures(d: Int, blocked: [Bool], options: CARTFitOptions, rng: inout SplitMix64) -> [Int] {
        let avail = (0 ..< d).filter { !blocked[$0] }
        guard let mtry = options.mtry, mtry < avail.count else { return avail }
        var pool = avail
        var chosen: [Int] = []
        chosen.reserveCapacity(mtry)
        let weights = options.featureWeights
        for _ in 0 ..< mtry where !pool.isEmpty {
            let totalW = pool.reduce(0.0) { $0 + max(1e-6, weights?[$1] ?? 1.0) }
            let target = Double(rng.next() >> 11) * (1.0 / Double(UInt64(1) << 53)) * totalW
            var acc = 0.0
            var picked = 0
            for (idx, f) in pool.enumerated() {
                acc += max(1e-6, weights?[f] ?? 1.0)
                if acc >= target { picked = idx; break }
            }
            chosen.append(pool.remove(at: picked))
        }
        return chosen
    }

    private static func bestSplit(
        ctx: Context,
        indices: [Int],
        targets: [Double],
        candidates: [Int]
    ) -> (feature: Int, threshold: Double, gain: Double)? {
        let n = indices.count
        let sumTotal = indices.reduce(0.0) { $0 + targets[$1] }
        let parentScore = (sumTotal * sumTotal) / Double(n)
        var best: (feature: Int, threshold: Double, gain: Double)?
        for f in candidates {
            let sorted = indices.sorted { ctx.samples[$0][f] < ctx.samples[$1][f] }
            var leftSum = 0.0
            for pos in 0 ..< (n - 1) {
                leftSum += targets[sorted[pos]]
                let leftCount = pos + 1
                let rightCount = n - leftCount
                guard leftCount >= ctx.options.minSamplesLeaf, rightCount >= ctx.options.minSamplesLeaf else { continue }
                let v0 = ctx.samples[sorted[pos]][f]
                let v1 = ctx.samples[sorted[pos + 1]][f]
                guard v1 > v0 + 1e-12 else { continue }
                let rightSum = sumTotal - leftSum
                let gain = (leftSum * leftSum) / Double(leftCount) + (rightSum * rightSum) / Double(rightCount) - parentScore
                if gain > (best?.gain ?? 1e-12) { best = (f, 0.5 * (v0 + v1), gain) }
            }
        }
        return best
    }
}
