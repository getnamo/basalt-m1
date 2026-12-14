import BasaltEnvs
import Foundation

public struct GumbelLeafQuery<Environment: TaskEnvironment>: Sendable {
    public let leaf: ProtocolNode<Environment>
    public let parent: ProtocolNode<Environment>?
}

extension ProtocolTree {
    public mutating func runGumbelRootSearch(
        config: GumbelMuZeroConfig = GumbelMuZeroConfig(),
        rootLogits: [Int: Float],
        rootEvaluation: LeafEvaluation,
        focus: Float = 0.5,
        using rng: inout some RandomNumberGenerator,
        evaluateLeaf: (ProtocolNode<Environment>) -> LeafEvaluation
    ) -> GumbelSearchResult? {
        runGumbelRootSearchWithParent(
            config: config, rootLogits: rootLogits, rootEvaluation: rootEvaluation,
            focus: focus, using: &rng) { query in evaluateLeaf(query.leaf) }
    }

    public mutating func runGumbelRootSearchWithParent(
        config: GumbelMuZeroConfig = GumbelMuZeroConfig(),
        rootLogits: [Int: Float],
        rootEvaluation: LeafEvaluation,
        focus: Float = 0.5,
        using rng: inout some RandomNumberGenerator,
        evaluateLeaf: (GumbelLeafQuery<Environment>) -> LeafEvaluation
    ) -> GumbelSearchResult? {
        if nodes[0].status == .unexpanded { stepSelectedPath(path: [0], evaluation: rootEvaluation) }
        let alive = nodes[0].childIndices.filter { nodes[$0].status != .dead }
        guard !alive.isEmpty else { return nil }
        var (allStats, nodeByAction) = buildGumbelRootStats(rootLogits: rootLogits, aliveChildren: alive, using: &rng)
        let rootValue = nodes[0].value
        let considered = GumbelMuZero.rankedConsideredActions(
            stats: allStats, considered: min(config.maxConsideredActions, alive.count), gumbelScale: config.gumbelScale)
        var survivorActions = considered.map(\.action)
        var phasesExecuted = 0
        var finalCandidates = considered
        for (survivors, visitsPerAction) in GumbelMuZero.sequentialHalvingPhases(
            considered: survivorActions.count, simulations: config.numSimulations
        ) {
            let activeActions = Array(survivorActions.prefix(survivors))
            let activeNodes = activeActions.compactMap { nodeByAction[$0] }
            guard !activeNodes.isEmpty else { break }
            runGumbelSimulations(
                for: activeNodes, visitsPerAction: visitsPerAction, focus: focus,
                fallbackEvaluation: rootEvaluation, evaluateLeaf: evaluateLeaf)
            refreshGumbelStats(&allStats, nodeByAction: nodeByAction)
            phasesExecuted += 1
            finalCandidates = activeActions.compactMap { action in allStats.first { $0.action == action } }
            survivorActions = halveGumbelSurvivors(
                rootValue: rootValue, activeActions: activeActions, allStats: allStats, config: config)
        }
        return finalizeGumbelResult(
            rootValue: rootValue, phasesExecuted: phasesExecuted, allStats: allStats,
            finalCandidates: finalCandidates, nodeByAction: nodeByAction, config: config)
    }

    private func selectDescendantPath(startingAt childIndex: Int, focus: Float) -> [Int] {
        var path = [0, childIndex]
        var current = childIndex
        while nodes[current].status == .expanded {
            let children = nodes[current].childIndices.filter { nodes[$0].status != .dead }
            guard let chosen = bestPUCTChild(parent: current, candidates: children, focus: focus) else { break }
            path.append(chosen)
            current = chosen
        }
        return path
    }

    private func buildGumbelRootStats(
        rootLogits: [Int: Float], aliveChildren: [Int], using rng: inout some RandomNumberGenerator
    ) -> (stats: [GumbelActionStats], nodeByAction: [Int: Int]) {
        let raw = aliveChildren.map { idx -> (nodeIdx: Int, action: Int, logit: Float) in
            let action = nodes[idx].action
            return (idx, action, rootLogits[action] ?? log(max(1e-7, nodes[idx].prior)))
        }
        let priors = GumbelMuZero.softmax(raw.map { ($0.action, $0.logit) })
        var nodeByAction: [Int: Int] = [:]
        let stats = raw.map { item -> GumbelActionStats in
            nodeByAction[item.action] = item.nodeIdx
            return GumbelActionStats(
                action: item.action, logit: item.logit, prior: priors[item.action] ?? 0,
                gumbel: GumbelMuZero.sampleGumbel(using: &rng),
                visits: nodes[item.nodeIdx].visits, qValue: nodes[item.nodeIdx].qEdge)
        }
        return (stats, nodeByAction)
    }

    private mutating func runGumbelSimulations(
        for childIndices: [Int], visitsPerAction: Int, focus: Float,
        fallbackEvaluation: LeafEvaluation, evaluateLeaf: (GumbelLeafQuery<Environment>) -> LeafEvaluation
    ) {
        for childIndex in childIndices {
            for _ in 0 ..< visitsPerAction {
                guard nodes[childIndex].status != .dead else { break }
                let path = selectDescendantPath(startingAt: childIndex, focus: focus)
                guard let leaf = path.last else { break }
                switch nodes[leaf].status {
                case .dead: break
                case .terminal: stepSelectedPath(path: path, evaluation: fallbackEvaluation)
                case .expanded: backpropagate(path: path, leafValue: nodes[leaf].value)
                case .unexpanded:
                    let parentNode = nodes[leaf].parentIndex >= 0 ? nodes[nodes[leaf].parentIndex] : nil
                    let query = GumbelLeafQuery(leaf: nodes[leaf], parent: parentNode)
                    stepSelectedPath(path: path, evaluation: evaluateLeaf(query))
                }
            }
        }
    }

    private func refreshGumbelStats(_ stats: inout [GumbelActionStats], nodeByAction: [Int: Int]) {
        for i in stats.indices {
            if let idx = nodeByAction[stats[i].action] {
                stats[i].visits = nodes[idx].visits
                stats[i].qValue = nodes[idx].qEdge
            }
        }
    }

    private func halveGumbelSurvivors(
        rootValue: Float, activeActions: [Int], allStats: [GumbelActionStats], config: GumbelMuZeroConfig
    ) -> [Int] {
        let statsByAction = Dictionary(uniqueKeysWithValues: allStats.map { ($0.action, $0) })
        let candidates = activeActions.compactMap { statsByAction[$0] }
        let ranked = GumbelMuZero.rankedGumbelScoreActions(
            rootValue: rootValue, candidates: candidates, allStats: allStats, config: config)
        return ranked.prefix(max(1, activeActions.count / 2)).map(\.action)
    }

    private func finalizeGumbelResult(
        rootValue: Float, phasesExecuted: Int, allStats: [GumbelActionStats],
        finalCandidates: [GumbelActionStats], nodeByAction: [Int: Int], config: GumbelMuZeroConfig
    ) -> GumbelSearchResult {
        let aliveStats = allStats.filter { nodeByAction[$0.action].map { nodes[$0].status != .dead } ?? false }
        let policyStats = aliveStats.isEmpty ? allStats : aliveStats
        let aliveCandidates = finalCandidates.filter { nodeByAction[$0.action].map { nodes[$0].status != .dead } ?? false }
        let selectionPool = aliveCandidates.isEmpty ? policyStats : aliveCandidates
        let completedQ = GumbelMuZero.completedQValues(rootValue: rootValue, stats: policyStats)
        let improvedPolicy = GumbelMuZero.improvedPolicy(rootValue: rootValue, stats: policyStats, config: config)
        let visits = Dictionary(uniqueKeysWithValues: allStats.map { ($0.action, $0.visits) })
        let fallbackAction = improvedPolicy.max { $0.value != $1.value ? $0.value < $1.value : $0.key > $1.key }?.key ?? policyStats[0].action
        let selected = GumbelMuZero.bestGumbelScoreAction(
            rootValue: rootValue, candidates: selectionPool, allStats: policyStats, config: config) ?? fallbackAction
        return GumbelSearchResult(
            selectedAction: selected, improvedPolicy: improvedPolicy, completedQ: completedQ,
            visits: visits, rootValue: rootValue, phasesExecuted: phasesExecuted)
    }
}
