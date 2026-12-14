import BasaltEnvs
import Foundation

extension ProtocolTree {
    mutating func expandChildren(parent: Int, priors: [Int: Float]) {
        nodes[parent].status = .expanded
        let mask = nodes[parent].state.legalMask
        var rawActions: [Int] = []
        mask.forEach { rawActions.append($0) }
        guard !rawActions.isEmpty else { return }

        let ancestors = ancestorHashes(from: parent)
        var nonCycle: [(action: Int, state: Environment, res: StepResult, hash: UInt64)] = []
        var fallback: [(action: Int, state: Environment, res: StepResult, hash: UInt64)] = []

        for action in rawActions {
            if parent == 0, !Environment.spec.isTwoPlayer, let prev = lastRootAction, !Environment.isCanonicalRootAction(action, after: prev) {
                continue
            }
            var childState = nodes[parent].state
            guard let res = try? childState.step(action) else { continue }
            envStepCount += 1
            let h = childState.stateCycleHash
            let item = (action, childState, res, h)
            let isRepeat = ancestors.contains(h) || (parent == 0 && visitedRootHashes.contains(h))
            if !isRepeat { nonCycle.append(item) } else { fallback.append(item) }
        }
        let chosen = nonCycle.isEmpty ? fallback : nonCycle
        var indices: [Int] = []
        indices.reserveCapacity(chosen.count)
        let defaultP = 1.0 / Float(max(1, chosen.count))
        for item in chosen {
            let term = ProtocolNode<Environment>.terminalValue(for: item.res.outcome)
            let status: ProtocolNodeStatus = term != nil ? .terminal : .unexpanded
            let slot = term != nil ? -1 : allocateLatentSlot()
            let node = ProtocolNode(
                meta: ProtocolNodeMeta(
                    action: item.action, parentIndex: parent, prior: priors[item.action] ?? defaultP,
                    depth: nodes[parent].depth + 1, sideToMoveChanged: item.res.sideToMoveChanged, latentSlot: slot),
                state: item.state, status: status, value: term ?? 0)
            indices.append(appendNode(node))
        }
        nodes[parent].childIndices = indices
        if indices.isEmpty {
            nodes[parent].status = .dead
            propagateDeadUpward(from: nodes[parent].parentIndex)
        }
    }

    mutating func backpropagate(path: [Int], leafValue: Float) {
        guard !path.isEmpty else { return }
        var runningValue = leafValue
        nodes[path[path.count - 1]].visits += 1
        var idx = path.count - 2
        while idx >= 0 {
            let parentIdx = path[idx]
            let childIdx = path[idx + 1]
            nodes[parentIdx].visits += 1
            let sign: Float = nodes[childIdx].sideToMoveChanged ? -1.0 : 1.0
            let edgeValue = sign * runningValue
            let cVisits = Float(max(1, nodes[childIdx].visits))
            nodes[childIdx].qEdge += (edgeValue - nodes[childIdx].qEdge) / cVisits
            runningValue = edgeValue
            idx -= 1
        }
    }

    mutating func propagateDeadUpward(from startIndex: Int) {
        var cur = startIndex
        while cur > 0 {
            let children = nodes[cur].childIndices
            guard !children.isEmpty, children.allSatisfy({ nodes[$0].status == .dead }) else { break }
            nodes[cur].status = .dead
            cur = nodes[cur].parentIndex
        }
    }
}
