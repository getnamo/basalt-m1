import BasaltCore
import Foundation
import MLX

public struct CircuitBatchOutput: Sendable, Codable, Equatable {
    public var logPartitionFunction: Float
    public var logUnnormalized: [Float]
    public var logMarginals: [Float]

    public init(logPartitionFunction: Float, logUnnormalized: [Float], logMarginals: [Float]) {
        self.logPartitionFunction = logPartitionFunction
        self.logUnnormalized = logUnnormalized
        self.logMarginals = logMarginals
    }
}

public enum ProbabilisticCircuitEngine {
    public static func evaluateBatch(
        _ circuit: ValidatedProbabilisticCircuit,
        evidenceBatch: [[CircuitVariableID: CircuitValue]],
        interventions: [CircuitVariableID: CircuitValue] = [:]
    ) throws(BasaltError) -> CircuitBatchOutput {
        guard !evidenceBatch.isEmpty else {
            throw .invalidRequestStructure(details: "circuit: evidenceBatch must not be empty")
        }
        var severed: Set<Int> = []
        var canonicalInterventions: [CircuitVariableID: CircuitValue] = [:]
        if !interventions.isEmpty {
            guard let causal = circuit.causal else {
                throw .invalidRequestStructure(details: "circuit: interventions require a causal overlay")
            }
            canonicalInterventions = try ProbabilisticCircuitEvaluator.validateAssignmentMap(
                interventions, against: circuit.variableDomains, label: "interventions"
            )
            for variable in canonicalInterventions.keys {
                if let indices = causal.mechanismNodeIndices[variable] {
                    severed.formUnion(indices)
                }
            }
        }
        let canonicalBatch = try evidenceBatch.map { row throws(BasaltError) -> [CircuitVariableID: CircuitValue] in
            try ProbabilisticCircuitEvaluator.validateAssignmentMap(row, against: circuit.variableDomains, label: "evidence")
        }
        let severedWeights = ProbabilisticCircuitEvaluator.severedEdgeLogWeights(
            circuit, interventions: canonicalInterventions, severedNodes: severed
        )
        let batchRoot = buildBatchGraph(
            circuit, evidenceBatch: canonicalBatch, interventions: canonicalInterventions,
            severed: severed, severedWeights: severedWeights
        )
        let logZRoot = buildBatchGraph(
            circuit, evidenceBatch: [[:]], interventions: canonicalInterventions,
            severed: severed, severedWeights: severedWeights
        )
        eval(batchRoot, logZRoot)
        let logZ = logZRoot.asArray(Float.self)[0]
        let unnorm = batchRoot.asArray(Float.self)
        let marginals = unnorm.map { $0 == -.infinity ? -.infinity : ($0 - logZ) }
        return CircuitBatchOutput(logPartitionFunction: logZ, logUnnormalized: unnorm, logMarginals: marginals)
    }

    private static func buildBatchGraph(
        _ circuit: ValidatedProbabilisticCircuit,
        evidenceBatch: [[CircuitVariableID: CircuitValue]],
        interventions: [CircuitVariableID: CircuitValue],
        severed: Set<Int>,
        severedWeights: [Int: [Double]]
    ) -> MLXArray {
        var nodeArrays: [MLXArray] = []
        nodeArrays.reserveCapacity(circuit.nodes.count)
        for idx in 0..<circuit.nodes.count {
            let node = circuit.nodes[idx]
            let isSevered = severed.contains(idx)
            let arr = evaluateNodeMLX(
                node, isSevered: isSevered, severedWeights: severedWeights[idx],
                nodeArrays: nodeArrays, evidenceBatch: evidenceBatch, interventions: interventions
            )
            nodeArrays.append(arr)
        }
        return nodeArrays[circuit.rootIndex]
    }

    private static func evaluateNodeMLX(
        _ node: ValidatedCircuitNode,
        isSevered: Bool,
        severedWeights: [Double]?,
        nodeArrays: [MLXArray],
        evidenceBatch: [[CircuitVariableID: CircuitValue]],
        interventions: [CircuitVariableID: CircuitValue]
    ) -> MLXArray {
        switch node.kind {
        case .categoricalLeaf(let variable, let logProbs):
            return leafArray(variable: variable, isSevered: isSevered, evidenceBatch: evidenceBatch, interventions: interventions) { val in
                if case .discrete(let k) = val { return Float(logProbs[k]) }
                return -.infinity
            }
        case .gaussianLeaf(let variable, let mean, let variance):
            return leafArray(variable: variable, isSevered: isSevered, evidenceBatch: evidenceBatch, interventions: interventions) { val in
                Float(ProbabilisticCircuitEvaluator.gaussianLogDensity(
                    x: ProbabilisticCircuitEvaluator.continuousValue(val), mean: mean, variance: variance
                ))
            }
        case .geometricLeaf(let variable, let p):
            return leafArray(variable: variable, isSevered: isSevered, evidenceBatch: evidenceBatch, interventions: interventions) { val in
                if case .discrete(let k) = val {
                    return Float(ProbabilisticCircuitEvaluator.geometricLogProbability(k: k, p: p))
                }
                return -.infinity
            }
        case .product(let children):
            var acc = nodeArrays[children[0]]
            for i in 1..<children.count { acc = acc + nodeArrays[children[i]] }
            return acc
        case .sum(let children, let logWeights):
            let stacked = MLX.stacked(children.map { nodeArrays[$0] }, axis: 1)
            return weightedSumMLX(stacked: stacked, logWeights: severedWeights ?? logWeights)
        case .monarchSum(let monarch):
            let stacked = MLX.stacked(monarch.children.map { nodeArrays[$0] }, axis: 1)
            if let severedWeights {
                return weightedSumMLX(stacked: stacked, logWeights: severedWeights)
            }
            return evaluateMonarchMLX(monarch, childMat: stacked, batchSize: evidenceBatch.count)
        }
    }

    private static func weightedSumMLX(stacked: MLXArray, logWeights: [Double]) -> MLXArray {
        let negInf = MLXArray(-Float.infinity)
        let w = MLXArray(logWeights.map(Float.init), [1, logWeights.count])
        let masked = MLX.where((w .== negInf) .&& .!MLX.isNaN(stacked), negInf, stacked + w)
        return safeLogSumExp(masked)
    }

    private static func leafArray(
        variable: CircuitVariableID,
        isSevered: Bool,
        evidenceBatch: [[CircuitVariableID: CircuitValue]],
        interventions: [CircuitVariableID: CircuitValue],
        score: (CircuitValue) -> Float
    ) -> MLXArray {
        var vals: [Float] = []
        vals.reserveCapacity(evidenceBatch.count)
        let forced = interventions[variable]
        for row in evidenceBatch {
            let observed = row[variable]
            if isSevered, let forced {
                vals.append((observed != nil && observed != forced) ? -.infinity : 0.0)
            } else if let forced {
                vals.append((observed != nil && observed != forced) ? -.infinity : score(forced))
            } else if let observed {
                vals.append(score(observed))
            } else {
                vals.append(0.0)
            }
        }
        return MLXArray(vals, [evidenceBatch.count])
    }

    package static func safeLogSumExp(_ matrix: MLXArray) -> MLXArray {
        let negInf = MLXArray(-Float.infinity)
        let zero = MLXArray(Float(0.0))
        let tiny = MLXArray(Float.leastNormalMagnitude)
        let rowMax = MLX.max(matrix, axis: -1, keepDims: true)
        let finiteMax = MLX.where(rowMax .== negInf, zero, rowMax)
        let expSum = MLX.sum(MLX.exp(matrix - finiteMax), axis: -1)
        let computed = finiteMax.squeezed(axis: -1) + MLX.log(MLX.maximum(expSum, tiny))
        let base = MLX.where(expSum .> zero, computed, negInf)
        return MLX.where(MLX.isNaN(expSum), expSum, base)
    }

    package static func evaluateMonarchMLX(
        _ monarch: ValidatedMonarchSum,
        childMat: MLXArray,
        batchSize: Int
    ) -> MLXArray {
        let b1 = monarch.blockDim1
        let b2 = monarch.blockDim2
        let negInf = MLXArray(-Float.infinity)
        let zero = MLXArray(Float(0.0))
        let tiny = MLXArray(Float.leastNormalMagnitude)
        let activeMask = MLXArray(monarch.expandedLogWeights.map { $0 != -.infinity }, [1, b1 * b2])
        let maskedChildMat = MLX.where(activeMask, childMat, negInf)
        let rowMax = MLX.max(maskedChildMat, axis: -1, keepDims: true)
        let finiteMax = MLX.where(rowMax .== negInf, zero, rowMax)
        let expVals = MLX.where(activeMask, MLX.exp(maskedChildMat - finiteMax), zero).reshaped([batchSize, b2, b1, 1])
        let right = MLXArray(monarch.rightBlocks.map(Float.init), [1, b2, b1, b1])
        let stage1 = MLX.matmul(right, expVals).squeezed(axis: -1).transposed(0, 2, 1)
        let left = MLXArray(monarch.leftBlocks.map(Float.init), [1, b1, b2, b2])
        let stage2 = MLX.matmul(left, stage1.reshaped([batchSize, b1, b2, 1])).squeezed(axis: -1)
        let alpha = MLXArray(monarch.outputWeights.map(Float.init), [1, b1, b2])
        let sumVal = MLX.sum(stage2 * alpha, axes: [1, 2])
        let computed = finiteMax.squeezed(axis: -1) + MLX.log(MLX.maximum(sumVal, tiny)) - MLXArray(Float(monarch.logTotalWeight))
        let base = MLX.where(sumVal .> zero, computed, negInf)
        let withSumNaN = MLX.where(MLX.isNaN(sumVal), sumVal, base)
        return MLX.where(MLX.any(MLX.isNaN(childMat), axis: -1), MLXArray(Float.nan), withSumNaN)
    }
}
