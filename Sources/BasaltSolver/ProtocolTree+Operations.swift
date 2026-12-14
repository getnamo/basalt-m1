import BasaltEnvs
import Foundation

extension ProtocolTree {
    public struct LeafEvaluation: Sendable {
        public let value: Float
        public let dWin: Float
        public let dLoss: Float
        public let curiosity: Float
        public let priors: [Int: Float]

        public init(value: Float, dWin: Float, dLoss: Float, curiosity: Float, priors: [Int: Float]) {
            self.value = value
            self.dWin = dWin
            self.dLoss = dLoss
            self.curiosity = curiosity
            self.priors = priors
        }
    }

    public mutating func selectLeafPath(focus: Float) -> [Int] {
        var path: [Int] = [0]
        var current = 0
        while nodes[current].status == .expanded {
            let children = nodes[current].childIndices.filter { nodes[$0].status != .dead }
            guard let chosen = bestPUCTChild(parent: current, candidates: children, focus: focus) else {
                break
            }
            path.append(chosen)
            current = chosen
        }
        return path
    }

    public mutating func stepSelectedPath(path: [Int], evaluation: LeafEvaluation) {
        guard let leaf = path.last else { return }
        if nodes[leaf].status == .terminal {
            backpropagate(path: path, leafValue: nodes[leaf].value)
            return
        }
        if nodes[leaf].status == .dead { return }

        nodes[leaf].value = evaluation.value
        nodes[leaf].dWin = evaluation.dWin
        nodes[leaf].dLoss = evaluation.dLoss
        nodes[leaf].curiosity = evaluation.curiosity

        let allowPrune = !(config.zugzwangSafePruning && nodes[leaf].state.isZugzwangProne)
        if leaf != 0, allowPrune {
            let sign: Float = nodes[leaf].sideToMoveChanged ? -1.0 : 1.0
            let parentPerspective = sign * evaluation.value
            if parentPerspective < config.vPrune {
                nodes[leaf].status = .dead
                nodes[leaf].visits += 1
                if nodes[leaf].parentIndex == 0 {
                    nodes[leaf].qEdge = parentPerspective
                }
                prunedLeavesCount += 1
                propagateDeadUpward(from: nodes[leaf].parentIndex)
                return
            }
        }

        expandChildren(parent: leaf, priors: evaluation.priors)
        backpropagate(path: path, leafValue: evaluation.value)
    }

    public func bestRootAction(temperature: Float = 0, using rng: inout some RandomNumberGenerator) -> Int? {
        let children = nodes[0].childIndices
        guard !children.isEmpty else { return nil }
        if temperature <= 1e-6, let solved = children.first(where: { nodes[$0].state.outcome == .solved }) {
            return nodes[solved].action
        }
        if allRootChildrenDead {
            return children.max { nodes[$0].qEdge < nodes[$1].qEdge }.map { nodes[$0].action }
        }
        let alive = children.filter { nodes[$0].status != .dead }
        let pool = alive.isEmpty ? children : alive
        if temperature > 1e-6 {
            let weights = pool.map { pow(Double(max(1, nodes[$0].visits)), 1.0 / Double(temperature)) }
            let sum = weights.reduce(0, +)
            var pick = Double.random(in: 0 ..< max(1e-9, sum), using: &rng)
            for (idx, w) in weights.enumerated() {
                pick -= w
                if pick <= 0 { return nodes[pool[idx]].action }
            }
            return pool.last.map { nodes[$0].action }
        }
        let chosen = pool.max { a, b in
            let na = nodes[a], nb = nodes[b]
            if na.visits != nb.visits { return na.visits < nb.visits }
            if na.qEdge != nb.qEdge { return na.qEdge < nb.qEdge }
            return na.prior < nb.prior
        }
        return chosen.map { nodes[$0].action }
    }

    func bestPUCTChild(parent: Int, candidates: [Int], focus: Float) -> Int? {
        guard !candidates.isEmpty else { return nil }
        let pNode = nodes[parent]
        let cpuct = config.cPuct(focus: focus)
        let sqrtN = sqrt(Float(max(1, pNode.visits)))
        return candidates.max { a, b in
            puctScore(childIndex: a, parent: pNode, cpuct: cpuct, sqrtN: sqrtN)
                < puctScore(childIndex: b, parent: pNode, cpuct: cpuct, sqrtN: sqrtN)
        }
    }

    private func puctScore(childIndex: Int, parent: ProtocolNode<Environment>, cpuct: Float, sqrtN: Float) -> Float {
        let c = nodes[childIndex]
        let q = c.visits == 0 ? (parent.value - config.cFPU) : c.qEdge
        let cur = c.visits == 0 ? parent.curiosity : c.curiosity
        return q + cpuct * c.prior * sqrtN / Float(1 + c.visits) + config.betaCur * cur
    }
}
