import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

public enum SearchMode: String, Sendable, Codable, Equatable {
    case weightedAStar = "weighted_astar"
    case puct = "puct"

    public static func resolved(forTwoPlayer isTwoPlayer: Bool, override: SearchMode? = nil) -> SearchMode {
        override ?? (isTwoPlayer ? .puct : .weightedAStar)
    }
}

public struct TranspositionSearchConfig: Sendable, Equatable {
    public static let canonicalSimsRange = 32 ... 64
    public static let defaultTopActs = 24

    public var mode: SearchMode?
    public var maxSimsCap, topActs, waveSize: Int
    public var maxEvalNodes: Int?
    public var maxDepthSteps = 64
    public var wHeuristic, vPrune: Float
    public var focus: Float = 0.75, curiosity: Float = 0.20, cPuctBase: Float = 1.25
    public var cFpu: Float = 0.25, betaCur: Float = 0.10
    public var tacticalPriorBoost: Float = 0.35, tacticalRootBonus: Float = 0.15
    public var useGumbelRootScoring = false, enableOnePlyTerminalCheck = true

    public init(
        mode: SearchMode? = nil, maxSimsCap: Int = 48, topActs: Int = 24,
        waveSize: Int = 8, wHeuristic: Float = 1.35, vPrune: Float = -0.9
    ) {
        self.mode = mode; self.maxSimsCap = max(1, maxSimsCap); self.topActs = max(1, topActs)
        self.waveSize = max(1, waveSize); self.wHeuristic = wHeuristic; self.vPrune = vPrune
    }

    public func cPuct() -> Float { cPuctBase * (1.5 - max(0, min(1, focus))) }
}

public struct TranspositionSearchContext {
    public let model: SolverSystemTwoModel
    public let bankS, bankO: OnlineSphericalEMeansBank
    public let zSub, z0Goal: MLXArray

    public init(model: SolverSystemTwoModel, bankS: OnlineSphericalEMeansBank, bankO: OnlineSphericalEMeansBank, zSub: MLXArray, z0Goal: MLXArray) {
        self.model = model; self.bankS = bankS; self.bankO = bankO; self.zSub = zSub; self.z0Goal = z0Goal
    }

    public init(model: SolverSystemTwoModel, bankS: OnlineSphericalEMeansBank, bankO: OnlineSphericalEMeansBank, goalTokens: [UInt8]) {
        let z0 = goalTokens.isEmpty
            ? SolverMath.rmsNorm0(MLXArray.ones([1, model.phase1.config.latentDimensions], dtype: .float32))
            : SolverMath.rmsNorm0(MLX.mean(stopGradient(model.phase1.goalEncoder.encodeGoalTokens(MLXArray(goalTokens.map(Int32.init)).reshaped(1, goalTokens.count))), axis: 1))
        let zs = stopGradient(model.projectGoalToConditionSpace(z0))
        eval(z0, zs)
        self.model = model; self.bankS = bankS; self.bankO = bankO; self.zSub = zs; self.z0Goal = z0
    }
}

public struct TranspositionSearchResult: Sendable, Equatable {
    public let mode: SearchMode
    public let chosenAction: Int
    public let solutionPath: [Int]
    public let solvedInSearch, foundOnePlyTerminalWin: Bool
    public let rootValue, rootDWin, rootDLoss, klGain, tacticalExpertShare: Float
    public let prunedLeaves, expansions, transpositionHits, cyclePrunedCount, visitedStateCount, tacticalCandidateCount: Int
    public let visitedHashes: Set<UInt64>
    public let rootVisits: [Int: Int]
    public let rootPriors: [Int: Float]
}

public struct RubikSizeEvalEpisode: Sendable {
    public let environment: UnifiedRubikEnv
    public let oracleDistance, maxSteps: Int
    public init(environment: UnifiedRubikEnv, oracleDistance: Int, maxSteps: Int = 40) {
        self.environment = environment; self.oracleDistance = oracleDistance; self.maxSteps = max(1, maxSteps)
    }
}

struct BatchedEvalOutput {
    let values, dWin, dLoss, novelties, logits, probs: [Float]
    let tacticalShare: Float
    let actionCount: Int
    func mapValues(row: Int, legal: [Int]) -> (priors: [Int: Float], logits: [Int: Float]) {
        var pMap: [Int: Float] = [:], lMap: [Int: Float] = [:]
        let base = row * actionCount
        for act in legal where act >= 0 && act < actionCount { pMap[act] = probs[base + act]; lMap[act] = logits[base + act] }
        return (pMap, lMap)
    }
}

struct RootEvalSummary {
    let value, dWin, dLoss, tacticalExpertShare: Float
    let priors, logits: [Int: Float]
    let tacticalCount: Int
    let legalActions: [Int]
}

struct SearchRunCounters {
    var prunedLeaves = 0, expansions = 0, transpositionHits = 0, cyclePruned = 0
    var solvedInSearch = false, foundOnePlyTerminalWin = false
    var visitedHashes: Set<UInt64>
}

public enum SolverTranspositionSearch {
    public static func search<Environment: TaskEnvironment>(
        state: Environment, context: TranspositionSearchContext,
        config: TranspositionSearchConfig = TranspositionSearchConfig(),
        visitedRootHashes: Set<UInt64> = [], lastRootAction: Int? = nil
    ) throws -> TranspositionSearchResult {
        let mode = SearchMode.resolved(forTwoPlayer: Environment.spec.isTwoPlayer, override: config.mode)
        let rootEval = try evaluateRoot(state: state, context: context, config: config, lastRootAction: lastRootAction)
        if let shortcut = tryShortcutResult(state: state, mode: mode, rootEval: rootEval, config: config) { return shortcut }
        switch mode {
        case .weightedAStar:
            var runner = WeightedAStarRunner(state: state, rootEval: rootEval, config: config, visitedRootHashes: visitedRootHashes)
            return try runner.run(context: context)
        case .puct:
            var runner = PUCTSearchRunner(state: state, rootEval: rootEval, config: config, visitedRootHashes: visitedRootHashes)
            return try runner.run(context: context)
        }
    }

    public static func evaluateRubikBySize(
        context: TranspositionSearchContext, episodesBySize: [Int: [RubikSizeEvalEpisode]],
        config: TranspositionSearchConfig = TranspositionSearchConfig(),
        completeVerifier: (@Sendable (UnifiedRubikEnv) -> Bool)? = nil
    ) throws -> [TSV3DomainBucket: TSV3BucketMetrics] {
        var aStarConfig = config; aStarConfig.mode = .weightedAStar
        var buckets: [TSV3DomainBucket: TSV3BucketMetrics] = [:]
        for size in [2, 3, 4, 5] {
            guard let bucket = TSV3DomainBucket.rubikBucket(for: size) else { continue }
            buckets[bucket] = try runRubikBucket(episodes: episodesBySize[size] ?? [], context: context, config: aStarConfig, completeVerifier: completeVerifier)
        }
        return buckets
    }

    public static func computeLatentTreeDriftRatio(model: SolverDualLatentModel, batch: PhaseOneBatch, maxHorizon: Int = 6) -> Double {
        guard batch.batchSize > 0, batch.horizon > 0, maxHorizon > 0 else { return 0.0 }
        let t = DualLatentBatchTensors(batch), b = t.tokens.dim(0), tLen = t.tokens.dim(1), kLim = min(maxHorizon, tLen - 1)
        guard kLim > 0 else { return 0.0 }
        let zBars = stopGradient(model.emaCondEncoder(t.tokens.reshaped(b * tLen, t.tokens.dim(2)))).reshaped(b, tLen, model.config.latentDimensions)
        var zRoll = zBars[0..., 0, 0...], ratios: [MLXArray] = [], masks: [MLXArray] = []
        for k in 0 ..< kLim {
            let step = openLoopStepRatio(model: model, zRoll: zRoll, actions: t.actions[0..., k], target: zBars[0..., k + 1, 0...])
            zRoll = step.nextZ; ratios.append(step.ratio); masks.append(t.validTransition[0..., k])
        }
        eval(ratios + masks)
        let means = (0 ..< kLim).compactMap { k -> Double? in
            let mSum = Double(masks[k].sum().item(Float.self))
            return mSum > 0.5 ? Double((ratios[k] * masks[k]).sum().item(Float.self)) / mSum : nil
        }
        return means.isEmpty ? 0.0 : max(0.0, means.reduce(0.0, +) / Double(means.count))
    }

    public static func computeLatentTreeDriftRatio(model: SolverDualLatentModel, trajectories: [Trajectory], maxHorizon: Int = 6) -> Double {
        var allDrifts: [Double] = []
        for traj in trajectories where traj.stepCount > 0 {
            let kLim = min(maxHorizon, traj.stepCount)
            let tokSlice = Array(traj.tokens.prefix((kLim + 1) * traj.observationLength)).map(Int32.init)
            let zBars = stopGradient(model.emaCondEncoder(MLXArray(tokSlice).reshaped(kLim + 1, traj.observationLength)))
            var zRoll = zBars[0 ..< 1, 0...], ratios: [MLXArray] = []
            for k in 0 ..< kLim {
                let step = openLoopStepRatio(model: model, zRoll: zRoll, actions: MLXArray([traj.actions[k]]), target: zBars[(k + 1) ..< (k + 2), 0...])
                zRoll = step.nextZ; ratios.append(step.ratio)
            }
            eval(ratios)
            allDrifts.append(contentsOf: ratios.map { Double($0[0].item(Float.self)) })
        }
        return allDrifts.isEmpty ? 0.0 : max(0.0, allDrifts.reduce(0.0, +) / Double(allDrifts.count))
    }
}

extension SolverTranspositionSearch {
    private static func openLoopStepRatio(model: SolverDualLatentModel, zRoll: MLXArray, actions: MLXArray, target: MLXArray) -> (nextZ: MLXArray, ratio: MLXArray) {
        let nextZ = stopGradient(model.predictor.step(z: zRoll, operatorVector: stopGradient(model.actionEncoder.encodeSingle(z: zRoll, actions: actions))))
        let diff = nextZ.asType(.float32) - target.asType(.float32)
        let num = MLX.sqrt(MLX.sum(diff * diff, axis: -1))
        let den = MLX.maximum(MLX.sqrt(MLX.sum(target.asType(.float32) * target.asType(.float32), axis: -1)), MLXArray(Float(1e-8)))
        return (nextZ, num / den)
    }

    static func legalActions(of mask: ActionMask) -> [Int] {
        var acts: [Int] = []
        mask.forEach { acts.append($0) }
        return acts
    }

    static func evaluateStates<Environment: TaskEnvironment>(
        states: [Environment], context: TranspositionSearchContext, config: TranspositionSearchConfig
    ) throws -> BatchedEvalOutput {
        let b = states.count, actionCount = context.model.phase1.config.actionCount
        guard b > 0 else { return BatchedEvalOutput(values: [], dWin: [], dLoss: [], novelties: [], logits: [], probs: [], tacticalShare: 0, actionCount: actionCount) }
        var flatObs: [Int32] = [], masks: [ActionMask] = []
        flatObs.reserveCapacity(b * Environment.spec.observationLength); masks.reserveCapacity(b)
        for st in states { flatObs.append(contentsOf: st.observation.map(Int32.init)); masks.append(st.legalMask.isEmpty ? ActionMask(first: 1) : st.legalMask) }
        let zLeaf = stopGradient(context.model.phase1.emaCondEncoder(MLXArray(flatObs).reshaped(b, Environment.spec.observationLength)))
        let d = context.model.phase1.config.latentDimensions
        let zSubB = context.zSub.dim(0) == b ? context.zSub : MLX.broadcast(context.zSub[0 ..< 1, 0...], to: [b, d])
        let zGoalB = context.z0Goal.dim(0) == b ? context.z0Goal : MLX.broadcast(context.z0Goal[0 ..< 1, 0...], to: [b, d])
        let mot = MLX.broadcast(MLXArray([config.focus, config.curiosity, Float(0)]).reshaped(1, 3), to: [b, 3])
        let out = context.model.forwardStep(input: SystemTwoInput(zCond: zLeaf, zSub: zSubB, z0Goal: zGoalB, motivation: mot), bankS: context.bankS, bankO: context.bankO, subgoalActive: false)
        let decoded = try context.model.decodePolicy(operatorVector: out.operatorVector, legalMasks: masks)
        let nov = context.bankS.assign(stopGradient(out.delta)).novelty
        eval(out.value, out.dWin, out.dLoss, decoded.logits, decoded.probs, nov, out.router.cleanScores)
        let tCount = context.model.router.tacticalCount
        let tacShare: Float = tCount > 0 ? MLX.sum(out.router.cleanScores[0, 0 ..< tCount]).item(Float.self) : 0
        return BatchedEvalOutput(
            values: out.value.asArray(Float.self), dWin: out.dWin.asArray(Float.self), dLoss: out.dLoss.asArray(Float.self),
            novelties: nov.asArray(Float.self), logits: decoded.logits.asArray(Float.self), probs: decoded.probs.asArray(Float.self),
            tacticalShare: tacShare, actionCount: actionCount)
    }

    static func evaluateRoot<Environment: TaskEnvironment>(
        state: Environment, context: TranspositionSearchContext, config: TranspositionSearchConfig, lastRootAction: Int?
    ) throws -> RootEvalSummary {
        let out = try evaluateStates(states: [state], context: context, config: config)
        let all = legalActions(of: state.legalMask)
        let filtered = (!Environment.spec.isTwoPlayer && lastRootAction != nil && all.count > 1) ? all.filter { Environment.isCanonicalRootAction($0, after: lastRootAction) } : all
        let legal = filtered.isEmpty ? all : filtered
        let mapped = legal.isEmpty ? (priors: [Int: Float](), logits: [Int: Float]()) : out.mapValues(row: 0, legal: legal)
        return RootEvalSummary(
            value: out.values[0], dWin: out.dWin[0], dLoss: out.dLoss[0], tacticalExpertShare: out.tacticalShare,
            priors: mapped.priors, logits: mapped.logits, tacticalCount: legal.reduce(0) { $0 + (state.isTactical($1) ? 1 : 0) }, legalActions: legal)
    }

    static func tryShortcutResult<Environment: TaskEnvironment>(
        state: Environment, mode: SearchMode, rootEval: RootEvalSummary, config: TranspositionSearchConfig
    ) -> TranspositionSearchResult? {
        let rootHash = state.stateCycleHash
        if state.outcome == .solved || rootEval.legalActions.isEmpty {
            return makeResult(mode: mode, chosen: rootEval.legalActions.first ?? 0, path: [], rootEval: rootEval, counters: SearchRunCounters(solvedInSearch: state.outcome == .solved, visitedHashes: [rootHash]), visits: [:])
        }
        if config.enableOnePlyTerminalCheck {
            for act in rootEval.legalActions.sorted(by: { (rootEval.priors[$0] ?? 0) > (rootEval.priors[$1] ?? 0) }) {
                var child = state
                guard let res = try? child.step(act) else { continue }
                if res.outcome == .solved || (res.outcome == .sideToMoveLost && res.sideToMoveChanged) {
                    return makeResult(mode: mode, chosen: act, path: [act], rootEval: rootEval, counters: SearchRunCounters(expansions: 1, solvedInSearch: true, foundOnePlyTerminalWin: true, visitedHashes: [rootHash, child.stateCycleHash]), visits: [act: 1])
                }
            }
        }
        guard mode == .puct, rootEval.legalActions.count == 1 else { return nil }
        let only = rootEval.legalActions[0]
        return makeResult(mode: mode, chosen: only, path: [only], rootEval: rootEval, counters: SearchRunCounters(visitedHashes: [rootHash]), visits: [only: 1])
    }

    static func makeResult(
        mode: SearchMode, chosen: Int, path: [Int],
        rootEval: RootEvalSummary, counters: SearchRunCounters, visits: [Int: Int]
    ) -> TranspositionSearchResult {
        let total = max(0, visits.values.reduce(0, +))
        let kl = total == 0 ? 0.0 : visits.reduce(0.0) { acc, pair in
            guard pair.value > 0 else { return acc }
            let ps = max(1e-8, Double(pair.value) / Double(total))
            return acc + ps * log(ps / max(1e-8, Double(rootEval.priors[pair.key] ?? 1e-8)))
        }
        return TranspositionSearchResult(
            mode: mode, chosenAction: chosen, solutionPath: path, solvedInSearch: counters.solvedInSearch,
            foundOnePlyTerminalWin: counters.foundOnePlyTerminalWin, rootValue: rootEval.value, rootDWin: rootEval.dWin,
            rootDLoss: rootEval.dLoss, klGain: Float(max(0.0, kl)), tacticalExpertShare: rootEval.tacticalExpertShare,
            prunedLeaves: counters.prunedLeaves, expansions: counters.expansions, transpositionHits: counters.transpositionHits,
            cyclePrunedCount: counters.cyclePruned, visitedStateCount: counters.visitedHashes.count,
            tacticalCandidateCount: rootEval.tacticalCount, visitedHashes: counters.visitedHashes, rootVisits: visits, rootPriors: rootEval.priors)
    }
}

struct WeightedAStarRunner<Environment: TaskEnvironment> {
    struct Entry { let fScore: Float; let g, tie: Int; let state: Environment; let path: [Int]; let priors: [Int: Float]; let ancestors: Set<UInt64> }

    let rootState: Environment
    let rootEval: RootEvalSummary
    let config: TranspositionSearchConfig
    let visitedRootHashes: Set<UInt64>
    var visitedG: [UInt64: Int]
    var counters: SearchRunCounters
    var frontier: [Entry] = []
    var rootVisits: [Int: Int]
    var tieCounter = 0, bestPartialPath: [Int] = [], bestPartialF: Float = .infinity

    init(state: Environment, rootEval: RootEvalSummary, config: TranspositionSearchConfig, visitedRootHashes: Set<UInt64>) {
        let h = state.stateCycleHash
        self.rootState = state; self.rootEval = rootEval; self.config = config; self.visitedRootHashes = visitedRootHashes
        self.visitedG = [h: 0]; self.counters = SearchRunCounters(visitedHashes: [h])
        self.rootVisits = Dictionary(uniqueKeysWithValues: rootEval.legalActions.map { ($0, 0) })
    }

    mutating func run(context: TranspositionSearchContext) throws -> TranspositionSearchResult {
        frontier.append(Entry(fScore: config.wHeuristic * rootEval.dWin, g: 0, tie: 0, state: rootState, path: [], priors: rootEval.priors, ancestors: [rootState.stateCycleHash]))
        let budget = config.maxEvalNodes ?? config.maxSimsCap
        while !frontier.isEmpty, counters.expansions < budget {
            let (solvedPath, pending) = expandPoppedWave(popped: popWave(count: config.waveSize), budget: budget)
            if let solvedPath {
                counters.solvedInSearch = true
                return SolverTranspositionSearch.makeResult(mode: .weightedAStar, chosen: solvedPath[0], path: solvedPath, rootEval: rootEval, counters: counters, visits: rootVisits)
            }
            if !pending.isEmpty { try evaluateWave(pending: pending, context: context) }
        }
        return SolverTranspositionSearch.makeResult(mode: .weightedAStar, chosen: fallbackAction(), path: bestPartialPath, rootEval: rootEval, counters: counters, visits: rootVisits)
    }

    private mutating func popWave(count: Int) -> [Entry] {
        var out: [Entry] = []
        for _ in 0 ..< count where !frontier.isEmpty {
            let bestIdx = frontier.indices.min {
                let lhs = frontier[$0], rhs = frontier[$1]
                return lhs.fScore != rhs.fScore ? lhs.fScore < rhs.fScore : (lhs.g != rhs.g ? lhs.g < rhs.g : lhs.tie < rhs.tie)
            } ?? 0
            out.append(frontier.remove(at: bestIdx))
        }
        return out
    }

    private mutating func expandPoppedWave(popped: [Entry], budget: Int) -> (solved: [Int]?, pending: [Entry]) {
        var pending: [Entry] = []
        for entry in popped {
            if let first = entry.path.first { rootVisits[first, default: 0] += 1 }
            guard entry.g < config.maxDepthSteps else { continue }
            for act in SolverTranspositionSearch.legalActions(of: entry.state.legalMask)
                .sorted(by: { (entry.priors[$0] ?? 0) > (entry.priors[$1] ?? 0) }).prefix(config.topActs) {
                if let solved = stepCandidate(entry: entry, act: act, pending: &pending) { return (solved, []) }
                if counters.expansions + pending.count >= budget { return (nil, pending) }
            }
        }
        return (nil, pending)
    }

    private mutating func stepCandidate(entry: Entry, act: Int, pending: inout [Entry]) -> [Int]? {
        var child = entry.state
        guard let res = try? child.step(act) else { return nil }
        let nextPath = entry.path + [act]
        if res.outcome == .solved || (res.outcome == .sideToMoveLost && res.sideToMoveChanged) {
            rootVisits[nextPath[0], default: 0] += 1; counters.expansions += 1; return nextPath
        }
        let h = child.stateCycleHash
        if entry.ancestors.contains(h) || (entry.g == 0 && visitedRootHashes.contains(h)) { counters.cyclePruned += 1; return nil }
        let ng = entry.g + 1
        if let prev = visitedG[h], prev <= ng { counters.transpositionHits += 1; return nil }
        visitedG[h] = ng; counters.visitedHashes.insert(h)
        pending.append(Entry(fScore: entry.priors[act] ?? 1e-4, g: ng, tie: 0, state: child, path: nextPath, priors: [:], ancestors: entry.ancestors.union([h])))
        return nil
    }

    private mutating func evaluateWave(pending: [Entry], context: TranspositionSearchContext) throws {
        let out = try SolverTranspositionSearch.evaluateStates(states: pending.map(\.state), context: context, config: config)
        counters.expansions += pending.count
        for (idx, item) in pending.enumerated() {
            let lv = out.values[idx]
            if lv < config.vPrune, item.g > 1 { counters.prunedLeaves += 1; continue }
            let fScore = Float(item.g) + config.wHeuristic * out.dWin[idx] - 0.35 * log(max(1e-6, item.fScore)) - 0.15 * lv
            tieCounter += 1
            let priors = out.mapValues(row: idx, legal: SolverTranspositionSearch.legalActions(of: item.state.legalMask)).priors
            frontier.append(Entry(fScore: fScore, g: item.g, tie: tieCounter, state: item.state, path: item.path, priors: priors, ancestors: item.ancestors))
            if fScore < bestPartialF { bestPartialF = fScore; bestPartialPath = item.path }
        }
    }

    private func fallbackAction() -> Int {
        if let first = bestPartialPath.first, rootEval.legalActions.contains(first) { return first }
        return rootEval.legalActions.max {
            (rootVisits[$0] ?? 0) != (rootVisits[$1] ?? 0) ? (rootVisits[$0] ?? 0) < (rootVisits[$1] ?? 0) : (rootEval.priors[$0] ?? 0) < (rootEval.priors[$1] ?? 0)
        } ?? (rootEval.legalActions.first ?? 0)
    }
}

struct PUCTSearchRunner<Environment: TaskEnvironment> {
    struct CachedEval { let value, curiosity: Float; let priors: [Int: Float] }

    let rootEval: RootEvalSummary
    let config: TranspositionSearchConfig
    let visitedRootHashes: Set<UInt64>
    var nodes: [ProtocolNode<Environment>]
    var cache: [UInt64: CachedEval]
    var counters: SearchRunCounters

    init(state: Environment, rootEval: RootEvalSummary, config: TranspositionSearchConfig, visitedRootHashes: Set<UInt64>) {
        let rootHash = state.stateCycleHash
        self.rootEval = rootEval; self.config = config; self.visitedRootHashes = visitedRootHashes
        var rootNode = ProtocolNode(meta: ProtocolNodeMeta(action: -1, parentIndex: -1, prior: 1.0, depth: 0, sideToMoveChanged: true, latentSlot: 0), state: state, status: .expanded, value: rootEval.value)
        rootNode.visits = 1; rootNode.curiosity = config.curiosity
        self.nodes = [rootNode]
        self.cache = [rootHash: CachedEval(value: rootEval.value, curiosity: config.curiosity, priors: rootEval.priors)]
        self.counters = SearchRunCounters(visitedHashes: [rootHash])
    }

    mutating func run(context: TranspositionSearchContext) throws -> TranspositionSearchResult {
        expandNode(parentIndex: 0, priors: rootEval.priors)
        var remaining = config.maxSimsCap
        while remaining > 0, !nodes[0].childIndices.allSatisfy({ nodes[$0].status == .dead }) {
            let batchCount = min(config.waveSize, remaining); remaining -= batchCount
            let pending = collectWavePaths(count: batchCount)
            if !pending.isEmpty { try evaluateWave(paths: pending, context: context) }
        }
        let chosen = selectRootAction()
        let visits = Dictionary(uniqueKeysWithValues: nodes[0].childIndices.map { (nodes[$0].action, nodes[$0].visits) })
        return SolverTranspositionSearch.makeResult(mode: .puct, chosen: chosen, path: [chosen], rootEval: rootEval, counters: counters, visits: visits)
    }

    private mutating func collectWavePaths(count: Int) -> [[Int]] {
        var pending: [[Int]] = [], selected: Set<Int> = []
        for _ in 0 ..< count {
            let (path, hitCycle) = selectPath()
            guard let leafIdx = path.last else { continue }
            if hitCycle { nodes[leafIdx].status = .dead; counters.cyclePruned += 1; continue }
            let leaf = nodes[leafIdx]
            if leaf.status == .terminal { backpropagate(path: path, leafValue: leaf.value) }
            else if leaf.status == .unexpanded, !selected.contains(leafIdx) {
                if let cached = cache[leaf.stateHash] { counters.transpositionHits += 1; applyLeafEval(path: path, evalItem: cached) }
                else { selected.insert(leafIdx); for ni in path { nodes[ni].visits += 1 }; pending.append(path) }
            }
        }
        return pending
    }

    private mutating func evaluateWave(paths: [[Int]], context: TranspositionSearchContext) throws {
        for path in paths { for ni in path { nodes[ni].visits = max(0, nodes[ni].visits - 1) } }
        var seen: Set<UInt64> = []
        let unique = paths.compactMap { p -> Int? in
            let idx = p[p.count - 1], h = nodes[idx].stateHash
            return (cache[h] == nil && seen.insert(h).inserted) ? idx : nil
        }
        if !unique.isEmpty {
            let out = try SolverTranspositionSearch.evaluateStates(states: unique.map { nodes[$0].state }, context: context, config: config)
            counters.expansions += unique.count
            for (row, leafIdx) in unique.enumerated() {
                cache[nodes[leafIdx].stateHash] = CachedEval(value: out.values[row], curiosity: out.novelties[row], priors: out.mapValues(row: row, legal: SolverTranspositionSearch.legalActions(of: nodes[leafIdx].state.legalMask)).priors)
            }
        }
        var consumed: Set<UInt64> = []
        for path in paths {
            let h = nodes[path[path.count - 1]].stateHash
            guard let item = cache[h] else { continue }
            if !consumed.insert(h).inserted { counters.transpositionHits += 1 }
            applyLeafEval(path: path, evalItem: item)
        }
    }
}

extension PUCTSearchRunner {
    private func selectPath() -> (path: [Int], hitCycle: Bool) {
        var path = [0], cur = 0, pathHashes: Set<UInt64> = [nodes[0].stateHash]
        while nodes[cur].status == .expanded {
            let cands = nodes[cur].childIndices.filter { nodes[$0].status != .dead }
            guard let best = bestChild(parent: cur, candidates: cands) else { break }
            path.append(best); cur = best
            if pathHashes.contains(nodes[cur].stateHash), nodes[cur].status != .terminal { return (path, true) }
            pathHashes.insert(nodes[cur].stateHash)
        }
        return (path, false)
    }

    private func bestChild(parent: Int, candidates: [Int]) -> Int? {
        guard !candidates.isEmpty else { return nil }
        let p = nodes[parent], sqrtN = sqrt(Float(max(1, p.visits))), cpuct = config.cPuct()
        return candidates.max { a, b in
            let na = nodes[a], nb = nodes[b]
            let sa = (na.visits == 0 ? p.value - config.cFpu : na.qEdge) + cpuct * na.prior * sqrtN / Float(1 + na.visits) + config.betaCur * (na.visits == 0 ? p.curiosity : na.curiosity)
            let sb = (nb.visits == 0 ? p.value - config.cFpu : nb.qEdge) + cpuct * nb.prior * sqrtN / Float(1 + nb.visits) + config.betaCur * (nb.visits == 0 ? p.curiosity : nb.curiosity)
            return sa < sb
        }
    }

    private mutating func applyLeafEval(path: [Int], evalItem: CachedEval) {
        guard let leafIdx = path.last else { return }
        nodes[leafIdx].value = evalItem.value; nodes[leafIdx].curiosity = evalItem.curiosity
        if leafIdx != 0, !nodes[leafIdx].state.isZugzwangProne, (nodes[leafIdx].sideToMoveChanged ? -evalItem.value : evalItem.value) < config.vPrune {
            nodes[leafIdx].status = .dead; nodes[leafIdx].visits += 1; counters.prunedLeaves += 1
            backpropagate(path: path, leafValue: evalItem.value); return
        }
        expandNode(parentIndex: leafIdx, priors: evalItem.priors); backpropagate(path: path, leafValue: evalItem.value)
    }

    private mutating func expandNode(parentIndex: Int, priors: [Int: Float]) {
        nodes[parentIndex].status = .expanded
        let rawActs = SolverTranspositionSearch.legalActions(of: nodes[parentIndex].state.legalMask)
        guard !rawActs.isEmpty else { nodes[parentIndex].status = .dead; return }
        let ordered = rawActs.sorted {
            let ls = log(max(1e-8, priors[$0] ?? 1e-6)) + (nodes[parentIndex].state.isTactical($0) ? config.tacticalPriorBoost : 0)
            let rs = log(max(1e-8, priors[$1] ?? 1e-6)) + (nodes[parentIndex].state.isTactical($1) ? config.tacticalPriorBoost : 0)
            return ls > rs
        }.prefix(config.topActs)
        var ancestors: Set<UInt64> = [], cur = parentIndex
        while cur >= 0 { ancestors.insert(nodes[cur].stateHash); cur = nodes[cur].parentIndex }
        var nonCycle: [(Int, Environment, StepResult, UInt64)] = [], fallback: [(Int, Environment, StepResult, UInt64)] = []
        for act in ordered {
            var ch = nodes[parentIndex].state
            guard let res = try? ch.step(act) else { continue }
            let h = ch.stateCycleHash
            if ancestors.contains(h) || (parentIndex == 0 && visitedRootHashes.contains(h)) { counters.cyclePruned += 1; fallback.append((act, ch, res, h)) }
            else { nonCycle.append((act, ch, res, h)) }
        }
        let chosen = nonCycle.isEmpty ? fallback : nonCycle
        nodes[parentIndex].childIndices = chosen.map { item in
            let (act, ch, res, h) = item
            let term = ProtocolNode<Environment>.terminalValue(for: res.outcome)
            counters.visitedHashes.insert(h)
            let idx = nodes.count
            nodes.append(ProtocolNode(
                meta: ProtocolNodeMeta(action: act, parentIndex: parentIndex, prior: priors[act] ?? (1.0 / Float(max(1, chosen.count))), depth: nodes[parentIndex].depth + 1, sideToMoveChanged: res.sideToMoveChanged, latentSlot: -1),
                state: ch, status: term != nil ? .terminal : .unexpanded, value: term ?? 0))
            return idx
        }
    }

    private mutating func backpropagate(path: [Int], leafValue: Float) {
        guard !path.isEmpty else { return }
        var running = leafValue
        nodes[path[path.count - 1]].visits += 1
        var idx = path.count - 2
        while idx >= 0 {
            let pIdx = path[idx], cIdx = path[idx + 1]
            nodes[pIdx].visits += 1
            let edgeV = (nodes[cIdx].sideToMoveChanged ? Float(-1.0) : Float(1.0)) * running
            nodes[cIdx].qEdge += (edgeV - nodes[cIdx].qEdge) / Float(max(1, nodes[cIdx].visits))
            running = edgeV; idx -= 1
        }
    }

    private func selectRootAction() -> Int {
        let children = nodes[0].childIndices, alive = children.filter { nodes[$0].status != .dead }, pool = alive.isEmpty ? children : alive
        guard !pool.isEmpty else { return rootEval.legalActions.first ?? 0 }
        if config.useGumbelRootScoring {
            let stats = pool.map { ci in GumbelActionStats(action: nodes[ci].action, logit: rootEval.logits[nodes[ci].action] ?? log(max(1e-7, nodes[ci].prior)), prior: nodes[ci].prior, gumbel: 0, visits: nodes[ci].visits, qValue: nodes[ci].qEdge) }
            let cfg = GumbelMuZeroConfig(maxConsideredActions: pool.count, numSimulations: config.maxSimsCap, cVisit: 50, cScale: 0.1, gumbelScale: 0)
            if let best = GumbelMuZero.bestGumbelScoreAction(rootValue: rootEval.value, candidates: stats, allStats: stats, config: cfg) { return best }
        }
        return pool.max { a, b in
            let na = nodes[a], nb = nodes[b]
            if na.visits != nb.visits { return na.visits < nb.visits }
            let qa = na.qEdge + ((nodes[0].state.isTactical(na.action) && na.qEdge > -0.2) ? config.tacticalRootBonus : 0)
            let qb = nb.qEdge + ((nodes[0].state.isTactical(nb.action) && nb.qEdge > -0.2) ? config.tacticalRootBonus : 0)
            return qa != qb ? qa < qb : na.prior < nb.prior
        }.map { nodes[$0].action } ?? (rootEval.legalActions.first ?? 0)
    }
}

extension SolverTranspositionSearch {
    private static func runRubikBucket(
        episodes: [RubikSizeEvalEpisode], context: TranspositionSearchContext,
        config: TranspositionSearchConfig, completeVerifier: (@Sendable (UnifiedRubikEnv) -> Bool)?
    ) throws -> TSV3BucketMetrics {
        guard !episodes.isEmpty else {
            var empty = TSV3BucketMetrics(); empty.neuralOnlySolveRate = 0
            if completeVerifier != nil { empty.rubikCompleteSolveRate = 0 }
            return empty
        }
        var neuralSolved = 0, completeSolved = 0, prunedSum = 0, expSum = 0, klCount = 0
        var totalMs = 0.0, optSum = 0.0, distErrSum = 0.0, brierSum = 0.0, klSum = 0.0
        var predDists: [Double] = [], oracleDists: [Double] = []
        for ep in episodes {
            let t0 = ContinuousClock.now
            var epCfg = config; epCfg.maxDepthSteps = ep.maxSteps
            let res = try search(state: ep.environment, context: context, config: epCfg)
            let dt = t0.duration(to: .now)
            totalMs += (Double(dt.components.seconds) + Double(dt.components.attoseconds) * 1e-18) * 1000.0
            if res.solvedInSearch {
                neuralSolved += 1; completeSolved += 1
                optSum += min(1.0, Double(ep.oracleDistance) / Double(max(1, res.solutionPath.count)))
            } else if let verifier = completeVerifier, verifier(ep.environment) { completeSolved += 1 }
            let oVal = Double(SolverBellman.rubikTeacherValue(distance: ep.oracleDistance))
            distErrSum += abs(Double(res.rootDWin) - Double(ep.oracleDistance))
            brierSum += pow(((Double(res.rootValue) + 1.0) * 0.5) - ((oVal + 1.0) * 0.5), 2)
            if res.klGain > 0 { klSum += Double(res.klGain); klCount += 1 }
            prunedSum += res.prunedLeaves; expSum += res.expansions
            predDists.append(Double(res.rootDWin)); oracleDists.append(Double(ep.oracleDistance))
        }
        let n = Double(episodes.count)
        var out = TSV3BucketMetrics(solveRate: Double(neuralSolved) / n, avgMsPerEpisode: totalMs / n, episodes: episodes.count, neuralOnlySolveRate: Double(neuralSolved) / n)
        out.solutionsPerSecond = Double(neuralSolved) / max(1e-6, totalMs / 1000.0)
        out.routeOptimalityRatio = neuralSolved > 0 ? optSum / Double(neuralSolved) : 0
        out.verifierDistanceMAE = distErrSum / n; out.verifierValueBrier = brierSum / n
        out.searchPolicyGainKL = klCount > 0 ? klSum / Double(klCount) : 0
        out.depthDifficultyCorrelation = pearsonCorrelation(predDists, oracleDists)
        out.deadBranchPruneYield = Double(prunedSum) / Double(max(1, expSum))
        if completeVerifier != nil { out.rubikCompleteSolveRate = Double(completeSolved) / n }
        return out
    }

    private static func pearsonCorrelation(_ xs: [Double], _ ys: [Double]) -> Double {
        guard xs.count == ys.count, xs.count >= 2 else { return 0 }
        let mx = xs.reduce(0, +) / Double(xs.count), my = ys.reduce(0, +) / Double(ys.count)
        var num = 0.0, sx = 0.0, sy = 0.0
        for (x, y) in zip(xs, ys) { let dx = x - mx, dy = y - my; num += dx * dy; sx += dx * dx; sy += dy * dy }
        let denom = sqrt(sx * sy)
        return denom > 1e-12 ? max(-1.0, min(1.0, num / denom)) : 0
    }
}
