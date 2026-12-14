import Foundation

public struct CircuitMPEResult: Sendable, Codable, Equatable {
    public var logProbability: Double
    public var unnormalizedLogProbability: Double
    public var assignment: [CircuitVariableID: CircuitValue]

    public init(
        logProbability: Double,
        unnormalizedLogProbability: Double,
        assignment: [CircuitVariableID: CircuitValue]
    ) {
        self.logProbability = logProbability
        self.unnormalizedLogProbability = unnormalizedLogProbability
        self.assignment = assignment
    }
}

public enum CircuitInferOperation: String, Sendable, Codable, Equatable, CaseIterable {
    case eval, marginal, conditional, mpe, intervene
}

public struct CircuitInferRequest: Sendable, Codable, Equatable {
    public var circuit: ProbabilisticCircuitSpec
    public var operation: CircuitInferOperation = .marginal
    public var evidence: [CircuitVariableID: CircuitValue] = [:]
    public var query: [CircuitVariableID: CircuitValue] = [:]
    public var interventions: [CircuitVariableID: CircuitValue] = [:]

    public init(
        circuit: ProbabilisticCircuitSpec,
        operation: CircuitInferOperation = .marginal,
        evidence: [CircuitVariableID: CircuitValue] = [:],
        query: [CircuitVariableID: CircuitValue] = [:],
        interventions: [CircuitVariableID: CircuitValue] = [:]
    ) {
        self.circuit = circuit
        self.operation = operation
        self.evidence = evidence
        self.query = query
        self.interventions = interventions
    }

    private enum CodingKeys: String, CodingKey {
        case circuit, operation, evidence, query, interventions
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.circuit = try c.decode(ProbabilisticCircuitSpec.self, forKey: .circuit)
        self.operation = try c.decodeIfPresent(CircuitInferOperation.self, forKey: .operation) ?? .marginal
        self.evidence = try c.decodeIfPresent([CircuitVariableID: CircuitValue].self, forKey: .evidence) ?? [:]
        self.query = try c.decodeIfPresent([CircuitVariableID: CircuitValue].self, forKey: .query) ?? [:]
        self.interventions = try c.decodeIfPresent([CircuitVariableID: CircuitValue].self, forKey: .interventions) ?? [:]
    }
}

public struct CircuitInferResponse: Sendable, Codable, Equatable {
    public var operation: CircuitInferOperation
    public var logPartitionFunction: Double
    public var logProbability: Double
    public var probability: Double
    public var unnormalizedLogProbability: Double?
    public var mpeAssignment: [CircuitVariableID: CircuitValue]?
    public var nodeCount: Int = 0
    public var edgeCount: Int = 0
    public var maxDepth: Int = 0

    public init(
        operation: CircuitInferOperation,
        logPartitionFunction: Double,
        logProbability: Double,
        unnormalizedLogProbability: Double? = nil,
        mpeAssignment: [CircuitVariableID: CircuitValue]? = nil
    ) {
        self.operation = operation
        self.logPartitionFunction = logPartitionFunction
        self.logProbability = logProbability
        self.probability = logProbability == -.infinity ? 0.0 : exp(logProbability)
        self.unnormalizedLogProbability = unnormalizedLogProbability
        self.mpeAssignment = mpeAssignment
    }
}

public enum ProbabilisticCircuitEvaluator {
    public static func logPartitionFunction(_ circuit: ValidatedProbabilisticCircuit) -> Double {
        evaluatePass(circuit, evidence: [:], interventions: [:], severedNodes: [])[circuit.rootIndex]
    }

    public static func logUnnormalized(
        _ circuit: ValidatedProbabilisticCircuit,
        evidence: [CircuitVariableID: CircuitValue]
    ) throws(BasaltError) -> Double {
        let canonicalEvidence = try validateAssignmentMap(evidence, against: circuit.variableDomains, label: "evidence")
        return evaluatePass(circuit, evidence: canonicalEvidence, interventions: [:], severedNodes: [])[circuit.rootIndex]
    }

    public static func logMarginal(
        _ circuit: ValidatedProbabilisticCircuit,
        evidence: [CircuitVariableID: CircuitValue]
    ) throws(BasaltError) -> Double {
        let logUnnorm = try logUnnormalized(circuit, evidence: evidence)
        if logUnnorm == -.infinity { return -.infinity }
        let logZ = logPartitionFunction(circuit)
        return logUnnorm - logZ
    }

    public static func logConditional(
        _ circuit: ValidatedProbabilisticCircuit,
        query: [CircuitVariableID: CircuitValue],
        evidence: [CircuitVariableID: CircuitValue]
    ) throws(BasaltError) -> Double {
        let canonicalQuery = try validateAssignmentMap(query, against: circuit.variableDomains, label: "query")
        let canonicalEvidence = try validateAssignmentMap(evidence, against: circuit.variableDomains, label: "evidence")
        let logEv = evaluatePass(circuit, evidence: canonicalEvidence, interventions: [:], severedNodes: [])[circuit.rootIndex]
        guard logEv.isFinite else {
            throw .invalidRequestStructure(details: "circuit: conditioning evidence has zero probability")
        }
        guard let joint = mergeConsistent(canonicalEvidence, canonicalQuery) else { return -.infinity }
        let logJoint = evaluatePass(circuit, evidence: joint, interventions: [:], severedNodes: [])[circuit.rootIndex]
        return logJoint == -.infinity ? -.infinity : (logJoint - logEv)
    }

    public static func mpe(
        _ circuit: ValidatedProbabilisticCircuit,
        evidence: [CircuitVariableID: CircuitValue] = [:]
    ) throws(BasaltError) -> CircuitMPEResult {
        let canonicalEvidence = try validateAssignmentMap(evidence, against: circuit.variableDomains, label: "evidence")
        let count = circuit.nodes.count
        var maxVals = [Double](repeating: -.infinity, count: count)
        var bestChild = [Int](repeating: -1, count: count)
        var leafModes: [Int: CircuitValue] = [:]
        for idx in 0..<count {
            let node = circuit.nodes[idx]
            switch node.kind {
            case .categoricalLeaf(let variable, let logProbs):
                let (val, mode) = mpeCategorical(variable: variable, logProbs: logProbs, evidence: canonicalEvidence)
                maxVals[idx] = val
                leafModes[idx] = mode
            case .gaussianLeaf(let variable, let mean, let variance):
                let (val, mode) = mpeGaussian(variable: variable, mean: mean, variance: variance, evidence: canonicalEvidence)
                maxVals[idx] = val
                leafModes[idx] = mode
            case .geometricLeaf(let variable, let p):
                let (val, mode) = mpeGeometric(variable: variable, p: p, evidence: canonicalEvidence)
                maxVals[idx] = val
                leafModes[idx] = mode
            case .product(let children):
                maxVals[idx] = sumChildValues(children, from: maxVals)
            case .sum(let children, let logWeights):
                let (bestVal, chosen) = maxWeightedChild(children: children, logWeights: logWeights, values: maxVals)
                maxVals[idx] = bestVal
                bestChild[idx] = chosen
            case .monarchSum(let monarch):
                let (bestVal, chosen) = maxWeightedChild(children: monarch.children, logWeights: monarch.expandedLogWeights, values: maxVals)
                maxVals[idx] = bestVal
                bestChild[idx] = chosen
            }
        }
        let assignment = backtrackMPE(circuit: circuit, bestChild: bestChild, leafModes: leafModes, evidence: canonicalEvidence)
        let logUnnorm = maxVals[circuit.rootIndex]
        let logZ = logPartitionFunction(circuit)
        let logProb = logUnnorm == -.infinity ? -.infinity : (logUnnorm - logZ)
        return CircuitMPEResult(logProbability: logProb, unnormalizedLogProbability: logUnnorm, assignment: assignment)
    }

    public static func logInterventional(
        _ circuit: ValidatedProbabilisticCircuit,
        query: [CircuitVariableID: CircuitValue],
        evidence: [CircuitVariableID: CircuitValue] = [:],
        interventions: [CircuitVariableID: CircuitValue]
    ) throws(BasaltError) -> Double {
        guard let causal = circuit.causal else {
            throw .invalidRequestStructure(details: "circuit: interventional queries require a causal overlay")
        }
        let canonicalQuery = try validateAssignmentMap(query, against: circuit.variableDomains, label: "query")
        let canonicalEvidence = try validateAssignmentMap(evidence, against: circuit.variableDomains, label: "evidence")
        let canonicalInterventions = try validateAssignmentMap(interventions, against: circuit.variableDomains, label: "interventions")
        var severed: Set<Int> = []
        for variable in canonicalInterventions.keys {
            if let nodes = causal.mechanismNodeIndices[variable] {
                severed.formUnion(nodes)
            }
        }
        guard mergeConsistent(canonicalInterventions, canonicalEvidence) != nil else {
            throw .invalidRequestStructure(details: "circuit: evidence conflicts with do-interventions")
        }
        let severedWeights = severedEdgeLogWeights(circuit, interventions: canonicalInterventions, severedNodes: severed)
        let logEv = evaluatePass(
            circuit, evidence: canonicalEvidence, interventions: canonicalInterventions,
            severedNodes: severed, severedWeights: severedWeights
        )[circuit.rootIndex]
        guard logEv.isFinite else {
            throw .invalidRequestStructure(details: "circuit: interventional conditioning evidence has zero probability")
        }
        guard let jointEvidence = mergeConsistent(canonicalEvidence, canonicalQuery),
              mergeConsistent(canonicalInterventions, jointEvidence) != nil else {
            return -.infinity
        }
        let logJoint = evaluatePass(
            circuit, evidence: jointEvidence, interventions: canonicalInterventions,
            severedNodes: severed, severedWeights: severedWeights
        )[circuit.rootIndex]
        return logJoint == -.infinity ? -.infinity : (logJoint - logEv)
    }

    public static func decodeAndExecute(from data: Data) throws(BasaltError) -> CircuitInferResponse {
        try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "circuit")
        let request: CircuitInferRequest
        do {
            request = try JSONDecoder().decode(CircuitInferRequest.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "circuit: invalid inference request JSON: \(error.localizedDescription)")
        }
        return try execute(request)
    }

    public static func execute(_ request: CircuitInferRequest) throws(BasaltError) -> CircuitInferResponse {
        let circuit = try CircuitValidator.validate(request.circuit)
        let logZ = logPartitionFunction(circuit)
        var response: CircuitInferResponse
        switch request.operation {
        case .eval:
            let logUnnorm = try logUnnormalized(circuit, evidence: request.evidence)
            let logProb = logUnnorm == -.infinity ? -.infinity : (logUnnorm - logZ)
            response = CircuitInferResponse(operation: .eval, logPartitionFunction: logZ, logProbability: logProb, unnormalizedLogProbability: logUnnorm)
        case .marginal:
            let logProb = try logMarginal(circuit, evidence: request.evidence)
            response = CircuitInferResponse(operation: .marginal, logPartitionFunction: logZ, logProbability: logProb)
        case .conditional:
            let logProb = try logConditional(circuit, query: request.query, evidence: request.evidence)
            response = CircuitInferResponse(operation: .conditional, logPartitionFunction: logZ, logProbability: logProb)
        case .mpe:
            let result = try mpe(circuit, evidence: request.evidence)
            response = CircuitInferResponse(
                operation: .mpe, logPartitionFunction: logZ, logProbability: result.logProbability,
                unnormalizedLogProbability: result.unnormalizedLogProbability, mpeAssignment: result.assignment
            )
        case .intervene:
            let logProb = try logInterventional(circuit, query: request.query, evidence: request.evidence, interventions: request.interventions)
            response = CircuitInferResponse(operation: .intervene, logPartitionFunction: logZ, logProbability: logProb)
        }
        response.nodeCount = circuit.nodes.count
        response.edgeCount = circuit.edgeCount
        response.maxDepth = circuit.maxDepth
        return response
    }
}

extension ProbabilisticCircuitEvaluator {
    public static func evaluateMonarchFactored(
        _ monarch: ValidatedMonarchSum,
        childLogValues: [Double]
    ) -> Double {
        let b1 = monarch.blockDim1
        let b2 = monarch.blockDim2
        var maxVal = -Double.infinity
        for i in 0..<(b1 * b2) {
            let v = childLogValues[i]
            if v.isNaN { return .nan }
            if monarch.expandedLogWeights[i] == -.infinity { continue }
            if v > maxVal { maxVal = v }
        }
        if maxVal == -.infinity { return -.infinity }
        if maxVal == .infinity { return .infinity }
        var expVals = [Double](repeating: 0.0, count: b1 * b2)
        for i in 0..<(b1 * b2) where monarch.expandedLogWeights[i] != -.infinity {
            expVals[i] = exp(childLogValues[i] - maxVal)
        }
        let total = monarchContract(monarch, expVals: expVals)
        guard total > 0 else { return -.infinity }
        return maxVal + log(total) - monarch.logTotalWeight
    }

    private static func monarchContract(_ monarch: ValidatedMonarchSum, expVals: [Double]) -> Double {
        let b1 = monarch.blockDim1
        let b2 = monarch.blockDim2
        var stage1 = [Double](repeating: 0.0, count: b2 * b1)
        for k in 0..<b2 {
            for m in 0..<b1 {
                var acc = 0.0
                for j in 0..<b1 {
                    acc += monarch.rightBlocks[(k * b1 + m) * b1 + j] * expVals[k * b1 + j]
                }
                stage1[m * b2 + k] = acc
            }
        }
        var total = 0.0
        for m in 0..<b1 {
            for r in 0..<b2 {
                var y = 0.0
                for k in 0..<b2 {
                    y += monarch.leftBlocks[(m * b2 + r) * b2 + k] * stage1[m * b2 + k]
                }
                total += monarch.outputWeights[m * b2 + r] * y
            }
        }
        return total
    }

    package static func validateAssignmentMap(
        _ map: [CircuitVariableID: CircuitValue],
        against domains: [CircuitVariableID: CircuitVariableDomain],
        label: String
    ) throws(BasaltError) -> [CircuitVariableID: CircuitValue] {
        var canonical: [CircuitVariableID: CircuitValue] = [:]
        canonical.reserveCapacity(map.count)
        for (variable, value) in map {
            guard let domain = domains[variable] else {
                throw .invalidRequestStructure(details: "circuit: \(label) references unknown variable '\(variable)'")
            }
            canonical[variable] = try validateValue(value, for: variable, domain: domain, label: label)
        }
        return canonical
    }

    static func validateValue(
        _ value: CircuitValue,
        for variable: CircuitVariableID,
        domain: CircuitVariableDomain,
        label: String
    ) throws(BasaltError) -> CircuitValue {
        switch (domain, value) {
        case (.categorical(let card), .discrete(let k)):
            guard k >= 0, k < card else {
                throw .invalidRequestStructure(details: "circuit: \(label)['\(variable)'] = \(k) outside 0..<\(card)")
            }
            return .discrete(k)
        case (.geometric, .discrete(let k)):
            guard k >= 0 else {
                throw .invalidRequestStructure(details: "circuit: \(label)['\(variable)'] geometric value must be >= 0")
            }
            return .discrete(k)
        case (.continuous, .continuous(let x)):
            guard x.isFinite else {
                throw .invalidRequestStructure(details: "circuit: \(label)['\(variable)'] continuous value must be finite")
            }
            return .continuous(x)
        case (.continuous, .discrete(let k)):
            return .continuous(Double(k))
        default:
            throw .invalidRequestStructure(details: "circuit: \(label)['\(variable)'] value type mismatch for domain")
        }
    }

    package static func gaussianLogDensity(x: Double, mean: Double, variance: Double) -> Double {
        let diff = x - mean
        return -0.5 * (Foundation.log(2.0 * Double.pi) + Foundation.log(variance) + diff * (diff / variance))
    }

    package static func geometricLogProbability(k: Int, p: Double) -> Double {
        if k == 0 { return log(p) }
        if p >= 1.0 { return -.infinity }
        return log(p) + Double(k) * log(1.0 - p)
    }

    package static func continuousValue(_ value: CircuitValue) -> Double {
        switch value {
        case .continuous(let x): x
        case .discrete(let k): Double(k)
        }
    }
}

extension ProbabilisticCircuitEvaluator {
    package static func severedEdgeLogWeights(
        _ circuit: ValidatedProbabilisticCircuit,
        interventions: [CircuitVariableID: CircuitValue],
        severedNodes: Set<Int>
    ) -> [Int: [Double]] {
        guard !severedNodes.isEmpty else { return [:] }
        var severedWeights: [Int: [Double]] = [:]
        var values = [Double](repeating: -.infinity, count: circuit.nodes.count)
        for idx in 0..<circuit.nodes.count {
            let node = circuit.nodes[idx]
            let isSevered = severedNodes.contains(idx)
            if isSevered {
                switch node.kind {
                case .sum(let children, let logWeights):
                    severedWeights[idx] = uniformSeveredWeights(children: children, origLogWeights: logWeights, values: values)
                case .monarchSum(let monarch):
                    severedWeights[idx] = uniformSeveredWeights(children: monarch.children, origLogWeights: monarch.expandedLogWeights, values: values)
                case .categoricalLeaf, .gaussianLeaf, .geometricLeaf, .product:
                    break
                }
            }
            values[idx] = evaluateNode(node, isSevered: isSevered, severedWeights: severedWeights[idx], values: values, evidence: [:], interventions: interventions)
        }
        return severedWeights
    }

    private static func uniformSeveredWeights(children: [Int], origLogWeights: [Double], values: [Double]) -> [Double] {
        let surviving = children.indices.filter { origLogWeights[$0] != -.infinity && values[children[$0]] != -.infinity }
        let uniform = surviving.isEmpty ? -.infinity : -Foundation.log(Double(surviving.count))
        return children.indices.map { (origLogWeights[$0] != -.infinity && values[children[$0]] != -.infinity) ? uniform : -.infinity }
    }

    private static func evaluatePass(
        _ circuit: ValidatedProbabilisticCircuit,
        evidence: [CircuitVariableID: CircuitValue],
        interventions: [CircuitVariableID: CircuitValue],
        severedNodes: Set<Int>,
        severedWeights: [Int: [Double]] = [:]
    ) -> [Double] {
        var values = [Double](repeating: -.infinity, count: circuit.nodes.count)
        for idx in 0..<circuit.nodes.count {
            values[idx] = evaluateNode(
                circuit.nodes[idx], isSevered: severedNodes.contains(idx), severedWeights: severedWeights[idx],
                values: values, evidence: evidence, interventions: interventions
            )
        }
        return values
    }
}

extension ProbabilisticCircuitEvaluator {
    private static func evaluateNode(
        _ node: ValidatedCircuitNode,
        isSevered: Bool,
        severedWeights: [Double]?,
        values: [Double],
        evidence: [CircuitVariableID: CircuitValue],
        interventions: [CircuitVariableID: CircuitValue]
    ) -> Double {
        switch node.kind {
        case .categoricalLeaf(let variable, let logProbs):
            return evaluateLeaf(variable: variable, isSevered: isSevered, evidence: evidence, interventions: interventions) { val in
                if case .discrete(let k) = val { return logProbs[k] }
                return -.infinity
            }
        case .gaussianLeaf(let variable, let mean, let variance):
            return evaluateLeaf(variable: variable, isSevered: isSevered, evidence: evidence, interventions: interventions) { val in
                gaussianLogDensity(x: continuousValue(val), mean: mean, variance: variance)
            }
        case .geometricLeaf(let variable, let p):
            return evaluateLeaf(variable: variable, isSevered: isSevered, evidence: evidence, interventions: interventions) { val in
                if case .discrete(let k) = val { return geometricLogProbability(k: k, p: p) }
                return -.infinity
            }
        case .product(let children):
            return sumChildValues(children, from: values)
        case .sum(let children, let logWeights):
            return evaluateWeightedSum(children: children, logWeights: severedWeights ?? logWeights, values: values)
        case .monarchSum(let monarch):
            if let severedWeights { return evaluateWeightedSum(children: monarch.children, logWeights: severedWeights, values: values) }
            return evaluateMonarchFactored(monarch, childLogValues: monarch.children.map { values[$0] })
        }
    }

    private static func evaluateWeightedSum(children: [Int], logWeights: [Double], values: [Double]) -> Double {
        let terms = children.indices.map { i -> Double in
            let w = logWeights[i], v = values[children[i]]
            if w.isNaN || v.isNaN { return .nan }
            return (w == -.infinity || v == -.infinity) ? -.infinity : (w + v)
        }
        return AdditiveEnergyKLCore.logSumExp(terms)
    }

    private static func evaluateLeaf(
        variable: CircuitVariableID,
        isSevered: Bool,
        evidence: [CircuitVariableID: CircuitValue],
        interventions: [CircuitVariableID: CircuitValue],
        score: (CircuitValue) -> Double
    ) -> Double {
        if isSevered, let forced = interventions[variable] {
            if let observed = evidence[variable], observed != forced { return -.infinity }
            return 0.0
        }
        if let forced = interventions[variable] {
            if let observed = evidence[variable], observed != forced { return -.infinity }
            return score(forced)
        }
        guard let observed = evidence[variable] else { return 0.0 }
        return score(observed)
    }

    package static func sumChildValues(_ children: [Int], from values: [Double]) -> Double {
        var acc = 0.0, hasNegInf = false
        for child in children {
            let v = values[child]
            if v.isNaN { return .nan }
            if v == -.infinity { hasNegInf = true } else if !hasNegInf { acc += v }
        }
        return hasNegInf ? -.infinity : acc
    }
}

extension ProbabilisticCircuitEvaluator {
    package static func maxWeightedChild(
        children: [Int],
        logWeights: [Double],
        values: [Double]
    ) -> (Double, Int) {
        var best = -Double.infinity
        var bestIdx = children.first ?? -1
        for i in children.indices {
            let w = logWeights[i]
            let v = values[children[i]]
            if w.isNaN || v.isNaN { return (.nan, children[i]) }
            let score = (w == -.infinity || v == -.infinity) ? -.infinity : (w + v)
            if score.isNaN { return (.nan, children[i]) }
            if score > best {
                best = score
                bestIdx = children[i]
            }
        }
        return (best, bestIdx)
    }

    private static func mpeCategorical(
        variable: CircuitVariableID,
        logProbs: [Double],
        evidence: [CircuitVariableID: CircuitValue]
    ) -> (Double, CircuitValue) {
        if case .discrete(let k)? = evidence[variable] {
            return (logProbs[k], .discrete(k))
        }
        var bestK = 0
        var bestVal = -Double.infinity
        for (k, lp) in logProbs.enumerated() where lp > bestVal {
            bestVal = lp
            bestK = k
        }
        return (bestVal, .discrete(bestK))
    }

    private static func mpeGaussian(
        variable: CircuitVariableID,
        mean: Double,
        variance: Double,
        evidence: [CircuitVariableID: CircuitValue]
    ) -> (Double, CircuitValue) {
        if let val = evidence[variable] {
            let x = continuousValue(val)
            return (gaussianLogDensity(x: x, mean: mean, variance: variance), .continuous(x))
        }
        return (gaussianLogDensity(x: mean, mean: mean, variance: variance), .continuous(mean))
    }

    private static func mpeGeometric(
        variable: CircuitVariableID,
        p: Double,
        evidence: [CircuitVariableID: CircuitValue]
    ) -> (Double, CircuitValue) {
        if case .discrete(let k)? = evidence[variable] {
            return (geometricLogProbability(k: k, p: p), .discrete(k))
        }
        return (geometricLogProbability(k: 0, p: p), .discrete(0))
    }

    private static func backtrackMPE(
        circuit: ValidatedProbabilisticCircuit,
        bestChild: [Int],
        leafModes: [Int: CircuitValue],
        evidence: [CircuitVariableID: CircuitValue]
    ) -> [CircuitVariableID: CircuitValue] {
        var assignment = evidence
        var stack: [Int] = [circuit.rootIndex]
        while let idx = stack.popLast() {
            switch circuit.nodes[idx].kind {
            case .categoricalLeaf(let v, _), .gaussianLeaf(let v, _, _), .geometricLeaf(let v, _):
                if assignment[v] == nil, let mode = leafModes[idx] { assignment[v] = mode }
            case .product(let children):
                for child in children { stack.append(child) }
            case .sum, .monarchSum:
                let chosen = bestChild[idx]
                if chosen >= 0 { stack.append(chosen) }
            }
        }
        return assignment
    }

    private static func mergeConsistent(
        _ lhs: [CircuitVariableID: CircuitValue],
        _ rhs: [CircuitVariableID: CircuitValue]
    ) -> [CircuitVariableID: CircuitValue]? {
        var merged = lhs
        for (k, v) in rhs {
            if let existing = merged[k], existing != v { return nil }
            merged[k] = v
        }
        return merged
    }
}
