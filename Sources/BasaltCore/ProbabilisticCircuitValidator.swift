import Foundation

public enum CircuitValidator {
    public static func validate(_ spec: ProbabilisticCircuitSpec) throws(BasaltError) -> ValidatedProbabilisticCircuit {
        let domains = try validateVariables(spec.variables)
        let (specByID, specOrder, edgeCount) = try indexNodes(spec.nodes)
        guard specByID[spec.root] != nil else {
            throw .invalidRequestStructure(details: "circuit: root node '\(spec.root)' does not exist")
        }
        let topoIDs = try kahnTopologicalSort(specOrder: specOrder, specByID: specByID)
        let (validatedNodes, indexByID, peakDepth) = try buildValidatedNodes(
            topoIDs: topoIDs, specByID: specByID, domains: domains
        )
        guard let rootIndex = indexByID[spec.root] else {
            throw .invalidRequestStructure(details: "circuit: root node '\(spec.root)' missing from topological order")
        }
        guard validatedNodes[rootIndex].scope == Set(domains.keys) else {
            throw .invalidRequestStructure(details: "circuit: root node '\(spec.root)' scope does not cover all declared variables")
        }
        let validatedCausal = try spec.causal.map { overlay throws(BasaltError) in
            try validateCausalOverlay(overlay, domains: domains, nodes: validatedNodes, indexByID: indexByID)
        }
        return ValidatedProbabilisticCircuit(
            variables: spec.variables,
            variableDomains: domains,
            nodes: validatedNodes,
            rootIndex: rootIndex,
            nodeIndexByID: indexByID,
            maxDepth: peakDepth,
            edgeCount: edgeCount,
            causal: validatedCausal
        )
    }

    static func validateNonNegativeWeights(_ weights: [Double], label: String) throws(BasaltError) {
        for (i, w) in weights.enumerated() {
            guard w.isFinite, w >= 0 else {
                throw .invalidRequestStructure(details: "circuit: \(label)[\(i)] must be finite and >= 0")
            }
        }
    }
}

extension CircuitValidator {
    private static func validateVariables(
        _ variables: [CircuitVariableSpec]
    ) throws(BasaltError) -> [CircuitVariableID: CircuitVariableDomain] {
        guard !variables.isEmpty, variables.count <= CircuitValidationLimits.maxVariables else {
            throw .invalidRequestStructure(details: "circuit: variable count must be in 1...\(CircuitValidationLimits.maxVariables)")
        }
        var domains: [CircuitVariableID: CircuitVariableDomain] = [:]
        for spec in variables {
            guard !spec.id.rawValue.isEmpty, domains[spec.id] == nil else {
                throw .invalidRequestStructure(details: "circuit: variable IDs must be non-empty and unique")
            }
            if case .categorical(let card) = spec.domain {
                guard card >= 1, card <= CircuitValidationLimits.maxCategoriesPerLeaf else {
                    throw .invalidRequestStructure(details: "circuit: variable '\(spec.id)' cardinality must be in 1...\(CircuitValidationLimits.maxCategoriesPerLeaf)")
                }
            }
            domains[spec.id] = spec.domain
        }
        return domains
    }

    private static func indexNodes(
        _ nodes: [CircuitNodeSpec]
    ) throws(BasaltError) -> ([CircuitNodeID: CircuitNodeSpec], [CircuitNodeID], Int) {
        guard !nodes.isEmpty, nodes.count <= CircuitValidationLimits.maxNodes else {
            throw .invalidRequestStructure(details: "circuit: node count must be in 1...\(CircuitValidationLimits.maxNodes)")
        }
        var byID: [CircuitNodeID: CircuitNodeSpec] = [:]
        var order: [CircuitNodeID] = []
        var totalEdges = 0
        for node in nodes {
            guard !node.id.rawValue.isEmpty, byID[node.id] == nil else {
                throw .invalidRequestStructure(details: "circuit: duplicate or empty node ID '\(node.id)'")
            }
            let children = node.kind.childIDs
            if !children.isEmpty {
                guard children.count <= CircuitValidationLimits.maxChildrenPerNode else {
                    throw .invalidRequestStructure(details: "circuit: node '\(node.id)' exceeds maxChildrenPerNode (\(CircuitValidationLimits.maxChildrenPerNode))")
                }
                totalEdges += children.count
                guard totalEdges <= CircuitValidationLimits.maxEdges else {
                    throw .invalidRequestStructure(details: "circuit: edge count exceeds maxEdges (\(CircuitValidationLimits.maxEdges))")
                }
            }
            byID[node.id] = node
            order.append(node.id)
        }
        for node in nodes {
            for childID in node.kind.childIDs where byID[childID] == nil {
                throw .invalidRequestStructure(details: "circuit: node '\(node.id)' references unknown child '\(childID)'")
            }
        }
        return (byID, order, totalEdges)
    }

    private static func kahnTopologicalSort(
        specOrder: [CircuitNodeID],
        specByID: [CircuitNodeID: CircuitNodeSpec]
    ) throws(BasaltError) -> [CircuitNodeID] {
        var remaining: [CircuitNodeID: Int] = [:]
        var parentsByChild: [CircuitNodeID: [CircuitNodeID]] = [:]
        for id in specOrder {
            guard let node = specByID[id] else { continue }
            let children = node.kind.childIDs
            remaining[id] = children.count
            for childID in children {
                parentsByChild[childID, default: []].append(id)
            }
        }
        var queue = specOrder.filter { remaining[$0] == 0 }
        var head = 0
        var ordered: [CircuitNodeID] = []
        while head < queue.count {
            let current = queue[head]
            head += 1
            ordered.append(current)
            for parentID in parentsByChild[current] ?? [] {
                let next = (remaining[parentID] ?? 1) - 1
                remaining[parentID] = next
                if next == 0 { queue.append(parentID) }
            }
        }
        guard ordered.count == specOrder.count else {
            throw .invalidRequestStructure(details: "circuit: graph contains a cycle")
        }
        return ordered
    }

    private static func buildValidatedNodes(
        topoIDs: [CircuitNodeID],
        specByID: [CircuitNodeID: CircuitNodeSpec],
        domains: [CircuitVariableID: CircuitVariableDomain]
    ) throws(BasaltError) -> ([ValidatedCircuitNode], [CircuitNodeID: Int], Int) {
        var validated: [ValidatedCircuitNode] = []
        var indexByID: [CircuitNodeID: Int] = [:]
        var peakDepth = 0
        for id in topoIDs {
            guard let spec = specByID[id] else { continue }
            let node = try validateNode(spec, domains: domains, validated: validated, indexByID: indexByID)
            guard node.depth <= CircuitValidationLimits.maxDepth else {
                throw .invalidRequestStructure(details: "circuit: node '\(id)' depth \(node.depth) exceeds maxDepth (\(CircuitValidationLimits.maxDepth))")
            }
            peakDepth = max(peakDepth, node.depth)
            indexByID[id] = validated.count
            validated.append(node)
        }
        return (validated, indexByID, peakDepth)
    }
}

extension CircuitValidator {
    private static func validateNode(
        _ spec: CircuitNodeSpec,
        domains: [CircuitVariableID: CircuitVariableDomain],
        validated: [ValidatedCircuitNode],
        indexByID: [CircuitNodeID: Int]
    ) throws(BasaltError) -> ValidatedCircuitNode {
        switch spec.kind {
        case .categoricalLeaf(let variable, let probs):
            return try validateCategoricalLeaf(id: spec.id, variable: variable, probs: probs, domains: domains)
        case .gaussianLeaf(let variable, let mean, let variance):
            guard case .continuous? = domains[variable], mean.isFinite, variance.isFinite, variance > 0 else {
                throw .invalidRequestStructure(details: "circuit: gaussian leaf '\(spec.id)' requires continuous variable, finite mean, and variance > 0")
            }
            return ValidatedCircuitNode(id: spec.id, kind: .gaussianLeaf(variable: variable, mean: mean, variance: variance), scope: [variable], depth: 0)
        case .geometricLeaf(let variable, let p):
            guard case .geometric? = domains[variable], p.isFinite, p > 0, p <= 1 else {
                throw .invalidRequestStructure(details: "circuit: geometric leaf '\(spec.id)' requires geometric variable and 0 < p <= 1")
            }
            return ValidatedCircuitNode(id: spec.id, kind: .geometricLeaf(variable: variable, successProbability: p), scope: [variable], depth: 0)
        case .product(let children):
            return try validateProductNode(id: spec.id, children: children, validated: validated, indexByID: indexByID)
        case .sum(let children, let weights):
            return try validateSumNode(id: spec.id, children: children, weights: weights, validated: validated, indexByID: indexByID)
        case .monarchSum(let children, let params):
            return try validateMonarchNode(id: spec.id, children: children, params: params, validated: validated, indexByID: indexByID)
        }
    }

    private static func validateCategoricalLeaf(
        id: CircuitNodeID,
        variable: CircuitVariableID,
        probs: [Double],
        domains: [CircuitVariableID: CircuitVariableDomain]
    ) throws(BasaltError) -> ValidatedCircuitNode {
        guard case .categorical(let card)? = domains[variable], probs.count == card else {
            throw .invalidRequestStructure(details: "circuit: categorical leaf '\(id)' domain or cardinality mismatch")
        }
        try validateNonNegativeWeights(probs, label: "leaf '\(id)' probabilities")
        let total = probs.reduce(0.0, +)
        guard total.isFinite, total > 0 else {
            throw .invalidRequestStructure(details: "circuit: categorical leaf '\(id)' probabilities must sum > 0")
        }
        let logTotal = log(total)
        let logProbs = probs.map { $0 > 0 ? (log($0) - logTotal) : -.infinity }
        return ValidatedCircuitNode(id: id, kind: .categoricalLeaf(variable: variable, logProbabilities: logProbs), scope: [variable], depth: 0)
    }

    private static func validateProductNode(
        id: CircuitNodeID,
        children: [CircuitNodeID],
        validated: [ValidatedCircuitNode],
        indexByID: [CircuitNodeID: Int]
    ) throws(BasaltError) -> ValidatedCircuitNode {
        guard !children.isEmpty else {
            throw .invalidRequestStructure(details: "circuit: product node '\(id)' must have at least one child")
        }
        var childIndices: [Int] = []
        var scope: Set<CircuitVariableID> = []
        var maxChildDepth = 0
        for childID in children {
            guard let idx = indexByID[childID] else {
                throw .invalidRequestStructure(details: "circuit: product node '\(id)' missing child '\(childID)'")
            }
            let child = validated[idx]
            guard scope.isDisjoint(with: child.scope) else {
                throw .invalidRequestStructure(details: "circuit: product node '\(id)' violates decomposability (overlapping child scopes)")
            }
            scope.formUnion(child.scope)
            maxChildDepth = max(maxChildDepth, child.depth)
            childIndices.append(idx)
        }
        return ValidatedCircuitNode(id: id, kind: .product(children: childIndices), scope: scope, depth: maxChildDepth + 1)
    }

    private static func validateSumNode(
        id: CircuitNodeID,
        children: [CircuitNodeID],
        weights: [Double],
        validated: [ValidatedCircuitNode],
        indexByID: [CircuitNodeID: Int]
    ) throws(BasaltError) -> ValidatedCircuitNode {
        guard !children.isEmpty, children.count == weights.count else {
            throw .invalidRequestStructure(details: "circuit: sum node '\(id)' requires non-empty children matching weights count")
        }
        try validateNonNegativeWeights(weights, label: "sum '\(id)' weights")
        let total = weights.reduce(0.0, +)
        guard total.isFinite, total > 0 else {
            throw .invalidRequestStructure(details: "circuit: sum node '\(id)' weights must sum to a positive finite value")
        }
        let (childIndices, scope, depth) = try validateSmoothChildren(id: id, children: children, validated: validated, indexByID: indexByID)
        let logTotal = log(total)
        let logWeights = weights.map { $0 > 0 ? (log($0) - logTotal) : -.infinity }
        return ValidatedCircuitNode(id: id, kind: .sum(children: childIndices, logWeights: logWeights), scope: scope, depth: depth)
    }

    private static func validateMonarchNode(
        id: CircuitNodeID,
        children: [CircuitNodeID],
        params: MonarchSumParameters,
        validated: [ValidatedCircuitNode],
        indexByID: [CircuitNodeID: Int]
    ) throws(BasaltError) -> ValidatedCircuitNode {
        let expanded = try params.expandedWeightsAndLogTotal()
        guard children.count == params.blockDim1 * params.blockDim2 else {
            throw .invalidRequestStructure(details: "circuit: monarch sum '\(id)' children count \(children.count) != \(params.blockDim1 * params.blockDim2)")
        }
        let (childIndices, scope, depth) = try validateSmoothChildren(id: id, children: children, validated: validated, indexByID: indexByID)
        let monarch = ValidatedMonarchSum(
            children: childIndices, blockDim1: params.blockDim1, blockDim2: params.blockDim2,
            leftBlocks: params.leftBlocks, rightBlocks: params.rightBlocks,
            outputWeights: expanded.resolvedOutputWeights, logTotalWeight: expanded.logTotalWeight,
            expandedLogWeights: expanded.logWeights
        )
        return ValidatedCircuitNode(id: id, kind: .monarchSum(monarch), scope: scope, depth: depth)
    }

    private static func validateSmoothChildren(
        id: CircuitNodeID,
        children: [CircuitNodeID],
        validated: [ValidatedCircuitNode],
        indexByID: [CircuitNodeID: Int]
    ) throws(BasaltError) -> ([Int], Set<CircuitVariableID>, Int) {
        var childIndices: [Int] = []
        var expectedScope: Set<CircuitVariableID>?
        var maxChildDepth = 0
        for childID in children {
            guard let idx = indexByID[childID] else {
                throw .invalidRequestStructure(details: "circuit: sum node '\(id)' missing child '\(childID)'")
            }
            let child = validated[idx]
            if let expectedScope {
                guard child.scope == expectedScope else {
                    throw .invalidRequestStructure(details: "circuit: sum node '\(id)' violates smoothness (mismatched child scopes)")
                }
            } else {
                expectedScope = child.scope
            }
            maxChildDepth = max(maxChildDepth, child.depth)
            childIndices.append(idx)
        }
        return (childIndices, expectedScope ?? [], maxChildDepth + 1)
    }
}

extension CircuitValidator {
    private static func validateCausalOverlay(
        _ overlay: CausalCircuitOverlay,
        domains: [CircuitVariableID: CircuitVariableDomain],
        nodes: [ValidatedCircuitNode],
        indexByID: [CircuitNodeID: Int]
    ) throws(BasaltError) -> ValidatedCausalOverlay {
        let topoVars = try validateCausalDAG(overlay.parents, domains: domains)
        let mechanisms = try validateCausalMechanisms(
            overlay.mechanismNodes, parents: overlay.parents, domains: domains, nodes: nodes, indexByID: indexByID
        )
        return ValidatedCausalOverlay(parents: overlay.parents, topologicalVariables: topoVars, mechanismNodeIndices: mechanisms)
    }

    private static func validateCausalDAG(
        _ parentsMap: [CircuitVariableID: [CircuitVariableID]],
        domains: [CircuitVariableID: CircuitVariableDomain]
    ) throws(BasaltError) -> [CircuitVariableID] {
        let allVars = domains.keys.sorted()
        var inDegree: [CircuitVariableID: Int] = [:]
        for v in allVars { inDegree[v] = 0 }
        var childrenByParent: [CircuitVariableID: [CircuitVariableID]] = [:]
        for (variable, parents) in parentsMap {
            guard domains[variable] != nil else {
                throw .invalidRequestStructure(details: "circuit: causal parents references unknown variable '\(variable)'")
            }
            var seenParents: Set<CircuitVariableID> = []
            for parent in parents {
                guard domains[parent] != nil, parent != variable, seenParents.insert(parent).inserted else {
                    throw .invalidRequestStructure(details: "circuit: causal overlay invalid or cyclic parent '\(parent)' for '\(variable)'")
                }
                childrenByParent[parent, default: []].append(variable)
                inDegree[variable, default: 0] += 1
            }
        }
        var queue = allVars.filter { inDegree[$0] == 0 }
        var head = 0
        var topoVars: [CircuitVariableID] = []
        while head < queue.count {
            let current = queue[head]
            head += 1
            topoVars.append(current)
            for child in childrenByParent[current] ?? [] {
                let next = (inDegree[child] ?? 1) - 1
                inDegree[child] = next
                if next == 0 { queue.append(child) }
            }
        }
        guard topoVars.count == allVars.count else {
            throw .invalidRequestStructure(details: "circuit: causal overlay DAG contains a cycle")
        }
        return topoVars
    }

    private static func validateCausalMechanisms(
        _ mechanismNodes: [CircuitVariableID: [CircuitNodeID]],
        parents: [CircuitVariableID: [CircuitVariableID]],
        domains: [CircuitVariableID: CircuitVariableDomain],
        nodes: [ValidatedCircuitNode],
        indexByID: [CircuitNodeID: Int]
    ) throws(BasaltError) -> [CircuitVariableID: Set<Int>] {
        var mechanisms: [CircuitVariableID: Set<Int>] = [:]
        for (variable, nodeIDs) in mechanismNodes {
            guard domains[variable] != nil else {
                throw .invalidRequestStructure(details: "circuit: causal mechanismNodes references unknown variable '\(variable)'")
            }
            var indices: Set<Int> = []
            for nodeID in nodeIDs {
                guard let idx = indexByID[nodeID] else {
                    throw .invalidRequestStructure(details: "circuit: causal mechanism node '\(nodeID)' does not exist")
                }
                guard nodes[idx].scope.contains(variable) else {
                    throw .invalidRequestStructure(details: "circuit: causal mechanism node '\(nodeID)' does not contain variable '\(variable)' in its scope")
                }
                indices.insert(idx)
            }
            mechanisms[variable] = indices
        }
        for (variable, parentList) in parents where !parentList.isEmpty {
            guard let indices = mechanisms[variable], !indices.isEmpty else {
                throw .invalidRequestStructure(details: "circuit: causal variable '\(variable)' has parents and requires non-empty mechanismNodes")
            }
        }
        return mechanisms
    }
}
