import ArgumentParser
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLX
import NIOCore
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Additive EBM KL-divergence mode decomposition and numerical guards (#1181)")
struct AdditiveEnergyKLDecompositionTests {
    @Test("3-variable Ising model: exact telescoping, Pythagorean identities, zero order-3 residual, strongest edge selected")
    func threeVarIsingDecomposition() throws {
        let vars = [
            AdditiveVariableSpec(id: "s0", cardinality: 2),
            AdditiveVariableSpec(id: "s1", cardinality: 2),
            AdditiveVariableSpec(id: "s2", cardinality: 2),
        ]
        let factors: [AdditiveEnergyFactor] = [
            AdditiveEnergyFactor(scope: [0], energies: [-0.3, 0.3]),
            AdditiveEnergyFactor(scope: [1], energies: [0.2, -0.2]),
            AdditiveEnergyFactor(scope: [2], energies: [-0.1, 0.1]),
            AdditiveEnergyFactor(scope: [0, 1], energies: [-0.9, 0.9, 0.9, -0.9]),
            AdditiveEnergyFactor(scope: [1, 2], energies: [-0.4, 0.4, 0.4, -0.4]),
            AdditiveEnergyFactor(scope: [0, 2], energies: [-0.15, 0.15, 0.15, -0.15]),
        ]
        let report = try AdditiveEnergyKLCore.decompose(AdditiveKLDecompositionRequest(variables: vars, factors: factors, maxOrder: 3))
        #expect(report.stateCount == 8)
        #expect(report.levels.count == 4)
        #expect(report.telescopingResidual < 1e-12)
        for level in report.levels {
            #expect(level.pythagoreanResidual < 1e-9)
            #expect(level.converged)
        }
        #expect(report.levels[1].klToTarget > 0.1)
        #expect(report.levels[2].klToTarget < 1e-12)
        #expect(report.levels[3].incrementalGain < 1e-12)
        #expect(report.residualKL < 1e-12)

        let order1Report = try AdditiveEnergyKLCore.decompose(AdditiveKLDecompositionRequest(variables: vars, factors: factors, maxOrder: 1))
        let topPair = try #require(order1Report.nextModeCandidates.first)
        #expect(topPair.scope == [0, 1])
        #expect(topPair.variableIDs == ["s0", "s1"])
        #expect(topPair.klGain > 0.1)
    }

    @Test("3-way XOR distribution concentrates 100% of KL gain in order 3 with zero-probability states")
    func threeWayXORDecomposition() throws {
        let vars = [
            AdditiveVariableSpec(id: "x0", cardinality: 2),
            AdditiveVariableSpec(id: "x1", cardinality: 2),
            AdditiveVariableSpec(id: "x2", cardinality: 2),
        ]
        var probs = [Double](repeating: 0.0, count: 8)
        for x0 in 0..<2 {
            for x1 in 0..<2 {
                let x2 = x0 ^ x1
                probs[x0 * 4 + x1 * 2 + x2] = 0.25
            }
        }
        let report = try AdditiveEnergyKLCore.decompose(
            AdditiveKLDecompositionRequest(variables: vars, targetProbabilities: probs, maxOrder: 3)
        )
        let ln2 = log(2.0)
        #expect(abs(report.entropy - 2.0 * ln2) < 1e-12)
        #expect(abs(report.totalKLFromUniform - ln2) < 1e-12)
        #expect(report.levels[1].incrementalGain < 1e-12)
        #expect(report.levels[2].incrementalGain < 1e-12)
        #expect(abs(report.levels[3].incrementalGain - ln2) < 1e-12)
        #expect(report.residualKL < 1e-12)
        #expect(report.telescopingResidual < 1e-12)
        for level in report.levels {
            #expect(level.pythagoreanResidual < 1e-12)
        }
        let topTriple = try #require(report.nextModeCandidates.first)
        #expect(topTriple.scope == [0, 1, 2])
        #expect(abs(topTriple.klGain - ln2) < 1e-12)
    }

    @Test("Factorized distribution is captured identically at order 1 with zero pairwise or 3-way gain")
    func factorizedDistributionOrderOneExact() throws {
        let vars = [
            AdditiveVariableSpec(id: "a", cardinality: 2),
            AdditiveVariableSpec(id: "b", cardinality: 3),
            AdditiveVariableSpec(id: "c", cardinality: 2),
        ]
        let pa = [0.2, 0.8]
        let pb = [0.1, 0.6, 0.3]
        let pc = [0.75, 0.25]
        var probs: [Double] = []
        for a in pa { for b in pb { for c in pc { probs.append(a * b * c) } } }
        let report = try AdditiveEnergyKLCore.decompose(
            AdditiveKLDecompositionRequest(variables: vars, targetProbabilities: probs, maxOrder: 3)
        )
        #expect(report.stateCount == 12)
        #expect(report.levels[1].klToTarget < 1e-12)
        #expect(report.levels[2].incrementalGain < 1e-12)
        #expect(report.levels[3].incrementalGain < 1e-12)
        #expect(report.telescopingResidual < 1e-12)
        for level in report.levels {
            #expect(level.pythagoreanResidual < 1e-12)
        }
    }

    @Test("DJ-5 guards: 0 * -inf avoidance, support mismatch +inf, explicit NaN propagation in logSumExp and klDivergence")
    func numericalEdgeGuards() {
        #expect(AdditiveEnergyKLCore.logSumExp([Double]()) == -.infinity)
        #expect(AdditiveEnergyKLCore.logSumExp([-.infinity, -.infinity]) == -.infinity)
        #expect(AdditiveEnergyKLCore.logSumExp([0.0, .nan, 1.0]).isNaN)
        #expect(AdditiveEnergyKLCore.logSumExp([.nan, .infinity]).isNaN)
        #expect(AdditiveEnergyKLCore.logSumExp([-.infinity, .nan]).isNaN)

        let zeroTimesNegInf = AdditiveEnergyKLCore.klDivergence(
            logP: [0.0, -.infinity],
            logQ: [0.0, -.infinity]
        )
        #expect(zeroTimesNegInf == 0.0)

        let supportMismatch = AdditiveEnergyKLCore.klDivergence(
            logP: [log(0.5), log(0.5)],
            logQ: [0.0, -.infinity]
        )
        #expect(supportMismatch == .infinity)

        #expect(AdditiveEnergyKLCore.klDivergence(logP: [.nan, -.infinity], logQ: [0.0, -.infinity]).isNaN)
        #expect(AdditiveEnergyKLCore.klDivergence(logP: [-.infinity, 0.0], logQ: [.nan, 0.0]).isNaN)
    }
}

@Suite("Probabilistic Circuits: brute-force enumeration parity, Gaussian/geometric leaves, Monarch sum CPU+MLX parity (#1181)")
struct ProbabilisticCircuitInferenceTests {
    @Test("4-variable and 6-variable discrete PCs match brute-force enumeration for marginals, conditionals, and MPE (< 1e-9)")
    func discreteCircuitBruteForceParity() throws {
        try verifyDiscreteMixtureParity(variableCount: 4)
        try verifyDiscreteMixtureParity(variableCount: 6)
        try verifyDeterministicCircuitMPEParity(variableCount: 4)
        try verifyDeterministicCircuitMPEParity(variableCount: 6)
    }

    @Test("Gaussian and geometric leaves match exact analytical log-density, PMF, marginalization, and MPE")
    func gaussianAndGeometricLeaves() throws {
        let spec = ProbabilisticCircuitSpec(
            variables: [
                CircuitVariableSpec(id: "z", domain: .continuous),
                CircuitVariableSpec(id: "k", domain: .geometric),
            ],
            nodes: [
                CircuitNodeSpec(id: "g0", kind: .gaussianLeaf(variable: "z", mean: -1.0, variance: 0.5)),
                CircuitNodeSpec(id: "g1", kind: .gaussianLeaf(variable: "z", mean: 2.0, variance: 2.0)),
                CircuitNodeSpec(id: "geo0", kind: .geometricLeaf(variable: "k", successProbability: 0.6)),
                CircuitNodeSpec(id: "geo1", kind: .geometricLeaf(variable: "k", successProbability: 0.3)),
                CircuitNodeSpec(id: "p0", kind: .product(children: ["g0", "geo0"])),
                CircuitNodeSpec(id: "p1", kind: .product(children: ["g1", "geo1"])),
                CircuitNodeSpec(id: "root", kind: .sum(children: ["p0", "p1"], weights: [0.7, 0.3])),
            ],
            root: "root"
        )
        let circuit = try CircuitValidator.validate(spec)
        #expect(abs(ProbabilisticCircuitEvaluator.logPartitionFunction(circuit)) < 1e-12)

        let zVal = 0.5
        let kVal = 2
        let logG0 = -0.5 * (log(2.0 * .pi * 0.5) + (zVal + 1.0) * (zVal + 1.0) / 0.5)
        let logG1 = -0.5 * (log(2.0 * .pi * 2.0) + (zVal - 2.0) * (zVal - 2.0) / 2.0)
        let logGeo0 = log(0.6) + 2.0 * log(0.4)
        let logGeo1 = log(0.3) + 2.0 * log(0.7)
        let expectedJoint = AdditiveEnergyKLCore.logSumExp([log(0.7) + logG0 + logGeo0, log(0.3) + logG1 + logGeo1])
        let actualJoint = try ProbabilisticCircuitEvaluator.logMarginal(circuit, evidence: ["z": .continuous(zVal), "k": .discrete(kVal)])
        #expect(abs(actualJoint - expectedJoint) < 1e-12)

        let expectedMargK = AdditiveEnergyKLCore.logSumExp([log(0.7) + logGeo0, log(0.3) + logGeo1])
        let actualMargK = try ProbabilisticCircuitEvaluator.logMarginal(circuit, evidence: ["k": .discrete(kVal)])
        #expect(abs(actualMargK - expectedMargK) < 1e-12)

        let mpe = try ProbabilisticCircuitEvaluator.mpe(circuit)
        #expect(mpe.assignment["z"] == .continuous(-1.0))
        #expect(mpe.assignment["k"] == .discrete(0))
    }

    @Test("Monarch sum exact dense parity: CPU FP64 < 1e-12 and MLX FP32 batches 1, 7, 16 < 1e-6")
    func monarchSumCPUAndMLXBatchParity() throws {
        let b1 = 3
        let b2 = 2
        let leftBlocks: [Double] = [
            0.4, 0.6, 0.2, 0.8,
            0.7, 0.3, 0.5, 0.5,
            0.1, 0.9, 0.3, 0.7,
        ]
        let rightBlocks: [Double] = [
            0.5, 0.2, 0.3, 0.1, 0.6, 0.3, 0.4, 0.4, 0.2,
            0.2, 0.5, 0.3, 0.7, 0.1, 0.2, 0.3, 0.3, 0.4,
        ]
        let outputWeights: [Double] = [0.25, 0.15, 0.20, 0.10, 0.18, 0.12]
        let monarchParams = MonarchSumParameters(
            blockDim1: b1, blockDim2: b2, leftBlocks: leftBlocks,
            rightBlocks: rightBlocks, outputWeights: outputWeights
        )
        let expandedLogs = try monarchParams.expandedLogWeights()
        let denseWeights = expandedLogs.map { exp($0) }
        let (monarchCircuit, denseCircuit) = try buildMonarchAndDensePair(monarchParams: monarchParams, denseWeights: denseWeights)

        let queries: [[CircuitVariableID: CircuitValue]] = [
            [:],
            ["x0": .discrete(0)],
            ["x1": .discrete(1)],
            ["x0": .discrete(0), "x1": .discrete(0)],
            ["x0": .discrete(0), "x1": .discrete(1)],
            ["x0": .discrete(1), "x1": .discrete(0)],
            ["x0": .discrete(1), "x1": .discrete(1)],
        ]
        var cpuMarginals: [Double] = []
        for q in queries {
            let mVal = try ProbabilisticCircuitEvaluator.logMarginal(monarchCircuit, evidence: q)
            let dVal = try ProbabilisticCircuitEvaluator.logMarginal(denseCircuit, evidence: q)
            #expect(abs(mVal - dVal) < 1e-12)
            cpuMarginals.append(mVal)
        }
        let mpeMonarch = try ProbabilisticCircuitEvaluator.mpe(monarchCircuit)
        let mpeDense = try ProbabilisticCircuitEvaluator.mpe(denseCircuit)
        #expect(mpeMonarch.assignment == mpeDense.assignment)
        #expect(abs(mpeMonarch.logProbability - mpeDense.logProbability) < 1e-12)

        for batchSize in [1, 7, 16] {
            let batch = (0..<batchSize).map { queries[$0 % queries.count] }
            let mlxMonarch = try ProbabilisticCircuitEngine.evaluateBatch(monarchCircuit, evidenceBatch: batch)
            let mlxDense = try ProbabilisticCircuitEngine.evaluateBatch(denseCircuit, evidenceBatch: batch)
            #expect(mlxMonarch.logMarginals.count == batchSize)
            for i in 0..<batchSize {
                let expected = cpuMarginals[i % queries.count]
                #expect(abs(Double(mlxMonarch.logMarginals[i]) - expected) < 1e-6)
                #expect(abs(mlxMonarch.logMarginals[i] - mlxDense.logMarginals[i]) < 1e-6)
            }
        }
    }
}

extension ProbabilisticCircuitInferenceTests {
    private func verifyDiscreteMixtureParity(variableCount: Int) throws {
        let circuit = try buildDiscreteMixtureCircuit(variableCount: variableCount)
        let stateCount = 1 << variableCount
        var fullLogProbs = [Double](repeating: -Double.infinity, count: stateCount)
        for state in 0..<stateCount {
            fullLogProbs[state] = try ProbabilisticCircuitEvaluator.logMarginal(circuit, evidence: assignment(for: state, variableCount: variableCount))
        }
        let totalProb = fullLogProbs.map(exp).reduce(0.0, +)
        #expect(abs(totalProb - 1.0) < 1e-12)

        let evPartial: [CircuitVariableID: CircuitValue] = ["v0": .discrete(1), "v2": .discrete(0)]
        let matching = (0..<stateCount).filter { (($0 >> 0) & 1) == 1 && (($0 >> 2) & 1) == 0 }.map { fullLogProbs[$0] }
        let expectedPartial = AdditiveEnergyKLCore.logSumExp(matching)
        let actualPartial = try ProbabilisticCircuitEvaluator.logMarginal(circuit, evidence: evPartial)
        #expect(abs(actualPartial - expectedPartial) < 1e-9)

        let query: [CircuitVariableID: CircuitValue] = ["v1": .discrete(1)]
        let matchingJoint = (0..<stateCount).filter {
            (($0 >> 0) & 1) == 1 && (($0 >> 1) & 1) == 1 && (($0 >> 2) & 1) == 0
        }.map { fullLogProbs[$0] }
        let expectedCond = AdditiveEnergyKLCore.logSumExp(matchingJoint) - expectedPartial
        let actualCond = try ProbabilisticCircuitEvaluator.logConditional(circuit, query: query, evidence: evPartial)
        #expect(abs(actualCond - expectedCond) < 1e-9)

        let mpe = try ProbabilisticCircuitEvaluator.mpe(circuit)
        let marginalAtMPE = try ProbabilisticCircuitEvaluator.logMarginal(circuit, evidence: mpe.assignment)
        #expect(mpe.logProbability <= marginalAtMPE + 1e-12)
        #expect(mpe.assignment.count == variableCount)
    }

    private func verifyDeterministicCircuitMPEParity(variableCount: Int) throws {
        let circuit = try buildDeterministicCircuit(variableCount: variableCount)
        let stateCount = 1 << variableCount
        var fullLogProbs = [Double](repeating: -Double.infinity, count: stateCount)
        for state in 0..<stateCount {
            fullLogProbs[state] = try ProbabilisticCircuitEvaluator.logMarginal(circuit, evidence: assignment(for: state, variableCount: variableCount))
        }
        let totalProb = fullLogProbs.map(exp).reduce(0.0, +)
        #expect(abs(totalProb - 1.0) < 1e-12)

        let bestState = fullLogProbs.indices.max { fullLogProbs[$0] < fullLogProbs[$1] } ?? 0
        let mpe = try ProbabilisticCircuitEvaluator.mpe(circuit)
        #expect(abs(mpe.logProbability - fullLogProbs[bestState]) < 1e-12)
        for v in 0..<variableCount {
            #expect(mpe.assignment[CircuitVariableID("v\(v)")] == .discrete((bestState >> v) & 1))
        }

        let evPartial: [CircuitVariableID: CircuitValue] = ["v0": .discrete(0)]
        let bestConstrained = (0..<stateCount).filter { ($0 & 1) == 0 }.max { fullLogProbs[$0] < fullLogProbs[$1] } ?? 0
        let constrainedMPE = try ProbabilisticCircuitEvaluator.mpe(circuit, evidence: evPartial)
        #expect(abs(constrainedMPE.logProbability - fullLogProbs[bestConstrained]) < 1e-12)
    }

    private func assignment(for state: Int, variableCount: Int) -> [CircuitVariableID: CircuitValue] {
        var ev: [CircuitVariableID: CircuitValue] = [:]
        for v in 0..<variableCount {
            ev[CircuitVariableID("v\(v)")] = .discrete((state >> v) & 1)
        }
        return ev
    }

    private func buildDeterministicCircuit(variableCount: Int) throws -> ValidatedProbabilisticCircuit {
        let vars = (0..<variableCount).map { CircuitVariableSpec(id: CircuitVariableID("v\($0)"), domain: .categorical(cardinality: 2)) }
        var nodes: [CircuitNodeSpec] = [
            CircuitNodeSpec(id: "v0_0", kind: .categoricalLeaf(variable: "v0", probabilities: [1.0, 0.0])),
            CircuitNodeSpec(id: "v0_1", kind: .categoricalLeaf(variable: "v0", probabilities: [0.0, 1.0])),
        ]
        var branchIDs: [CircuitNodeID] = []
        for branch in 0..<2 {
            var children: [CircuitNodeID] = [CircuitNodeID("v0_\(branch)")]
            for v in 1..<variableCount {
                let p0 = branch == 0 ? (0.2 + 0.13 * Double(v)) : (0.85 - 0.11 * Double(v))
                let lid = CircuitNodeID("d_\(branch)_\(v)")
                nodes.append(CircuitNodeSpec(id: lid, kind: .categoricalLeaf(variable: CircuitVariableID("v\(v)"), probabilities: [p0, 1.0 - p0])))
                children.append(lid)
            }
            let pid = CircuitNodeID("det_p_\(branch)")
            nodes.append(CircuitNodeSpec(id: pid, kind: .product(children: children)))
            branchIDs.append(pid)
        }
        nodes.append(CircuitNodeSpec(id: "root", kind: .sum(children: branchIDs, weights: [0.38, 0.62])))
        return try CircuitValidator.validate(ProbabilisticCircuitSpec(variables: vars, nodes: nodes, root: "root"))
    }

    private func buildDiscreteMixtureCircuit(variableCount: Int) throws -> ValidatedProbabilisticCircuit {
        let vars = (0..<variableCount).map { CircuitVariableSpec(id: CircuitVariableID("v\($0)"), domain: .categorical(cardinality: 2)) }
        var nodes: [CircuitNodeSpec] = []
        var componentIDs: [CircuitNodeID] = []
        let weights: [Double] = [0.45, 0.35, 0.20]
        for comp in 0..<weights.count {
            var leafIDs: [CircuitNodeID] = []
            for v in 0..<variableCount {
                let p0 = 0.15 + 0.17 * Double((comp * 3 + v * 2) % 5)
                let lid = CircuitNodeID("l_\(comp)_\(v)")
                nodes.append(CircuitNodeSpec(id: lid, kind: .categoricalLeaf(variable: CircuitVariableID("v\(v)"), probabilities: [p0, 1.0 - p0])))
                leafIDs.append(lid)
            }
            let pid = CircuitNodeID("p_\(comp)")
            nodes.append(CircuitNodeSpec(id: pid, kind: .product(children: leafIDs)))
            componentIDs.append(pid)
        }
        nodes.append(CircuitNodeSpec(id: "root", kind: .sum(children: componentIDs, weights: weights)))
        return try CircuitValidator.validate(ProbabilisticCircuitSpec(variables: vars, nodes: nodes, root: "root"))
    }

    private func buildMonarchAndDensePair(
        monarchParams: MonarchSumParameters,
        denseWeights: [Double]
    ) throws -> (ValidatedProbabilisticCircuit, ValidatedProbabilisticCircuit) {
        let vars = [
            CircuitVariableSpec(id: "x0", domain: .categorical(cardinality: 2)),
            CircuitVariableSpec(id: "x1", domain: .categorical(cardinality: 2)),
        ]
        var baseNodes: [CircuitNodeSpec] = []
        var childIDs: [CircuitNodeID] = []
        let probsX0 = [0.1, 0.3, 0.5, 0.7, 0.85, 0.2]
        let probsX1 = [0.8, 0.6, 0.4, 0.25, 0.15, 0.9]
        for i in 0..<6 {
            let l0 = CircuitNodeID("a\(i)")
            let l1 = CircuitNodeID("b\(i)")
            let p = CircuitNodeID("p\(i)")
            baseNodes.append(CircuitNodeSpec(id: l0, kind: .categoricalLeaf(variable: "x0", probabilities: [probsX0[i], 1.0 - probsX0[i]])))
            baseNodes.append(CircuitNodeSpec(id: l1, kind: .categoricalLeaf(variable: "x1", probabilities: [probsX1[i], 1.0 - probsX1[i]])))
            baseNodes.append(CircuitNodeSpec(id: p, kind: .product(children: [l0, l1])))
            childIDs.append(p)
        }
        let mSpec = ProbabilisticCircuitSpec(
            variables: vars,
            nodes: baseNodes + [CircuitNodeSpec(id: "root", kind: .monarchSum(children: childIDs, params: monarchParams))],
            root: "root"
        )
        let dSpec = ProbabilisticCircuitSpec(
            variables: vars,
            nodes: baseNodes + [CircuitNodeSpec(id: "root", kind: .sum(children: childIDs, weights: denseWeights))],
            root: "root"
        )
        return (try CircuitValidator.validate(mSpec), try CircuitValidator.validate(dSpec))
    }
}

@Suite("Causal Probabilistic Circuits (CPC): Pearl do-intervention parity on Confounder, Chain, and Collider (#1181)")
struct CausalProbabilisticCircuitTests {
    @Test("Confounder Z -> X, Z -> Y, X -> Y: do(X=1) matches exact backdoor adjustment and eliminates confounding bias")
    func confounderBackdoorAdjustment() throws {
        let pz = [0.6, 0.4]
        let pxGivenZ = [[0.8, 0.2], [0.1, 0.9]]
        let pyGivenZX = [
            [[0.9, 0.1], [0.6, 0.4]],
            [[0.2, 0.8], [0.05, 0.95]],
        ]
        let circuit = try buildConfounderCPC(pz: pz, pxGivenZ: pxGivenZ, pyGivenZX: pyGivenZX)

        let obsY1GivenX1 = exp(try ProbabilisticCircuitEvaluator.logConditional(
            circuit, query: ["Y": .discrete(1)], evidence: ["X": .discrete(1)]
        ))
        let doY1GivenX1 = exp(try ProbabilisticCircuitEvaluator.logInterventional(
            circuit, query: ["Y": .discrete(1)], interventions: ["X": .discrete(1)]
        ))
        let expectedBackdoor = pz[0] * pyGivenZX[0][1][1] + pz[1] * pyGivenZX[1][1][1]
        #expect(abs(doY1GivenX1 - expectedBackdoor) < 1e-9)
        #expect(abs(obsY1GivenX1 - doY1GivenX1) > 0.15)

        let doZ0 = exp(try ProbabilisticCircuitEvaluator.logInterventional(
            circuit, query: ["Z": .discrete(0)], interventions: ["X": .discrete(1)]
        ))
        #expect(abs(doZ0 - pz[0]) < 1e-9)

        let mlxBatch = try ProbabilisticCircuitEngine.evaluateBatch(
            circuit,
            evidenceBatch: [["Y": .discrete(1)], ["Z": .discrete(0)]],
            interventions: ["X": .discrete(1)]
        )
        #expect(abs(Double(exp(mlxBatch.logMarginals[0])) - expectedBackdoor) < 1e-6)
        #expect(abs(Double(exp(mlxBatch.logMarginals[1])) - pz[0]) < 1e-6)
    }

    @Test("Chain X -> M -> Y and Collider X -> Z <- Y: exact Pearl do-intervention parity (< 1e-9)")
    func chainAndColliderInterventions() throws {
        let chain = try buildChainCPC()
        let pY1DoM1 = exp(try ProbabilisticCircuitEvaluator.logInterventional(
            chain, query: ["Y": .discrete(1)], interventions: ["M": .discrete(1)]
        ))
        let pX1DoM1 = exp(try ProbabilisticCircuitEvaluator.logInterventional(
            chain, query: ["X": .discrete(1)], interventions: ["M": .discrete(1)]
        ))
        let pY1DoX1 = exp(try ProbabilisticCircuitEvaluator.logInterventional(
            chain, query: ["Y": .discrete(1)], interventions: ["X": .discrete(1)]
        ))
        #expect(abs(pY1DoM1 - 0.85) < 1e-9)
        #expect(abs(pX1DoM1 - 0.3) < 1e-9)
        let expectedY1GivenX1 = 0.2 * 0.1 + 0.8 * 0.85
        #expect(abs(pY1DoX1 - expectedY1GivenX1) < 1e-9)

        let collider = try buildColliderCPC()
        let obsX1GivenZ1 = exp(try ProbabilisticCircuitEvaluator.logConditional(
            collider, query: ["X": .discrete(1)], evidence: ["Z": .discrete(1)]
        ))
        let doX1GivenZ1 = exp(try ProbabilisticCircuitEvaluator.logInterventional(
            collider, query: ["X": .discrete(1)], interventions: ["Z": .discrete(1)]
        ))
        let doX1GivenY1DoZ1 = exp(try ProbabilisticCircuitEvaluator.logInterventional(
            collider, query: ["X": .discrete(1)], evidence: ["Y": .discrete(1)], interventions: ["Z": .discrete(1)]
        ))
        #expect(abs(obsX1GivenZ1 - 0.4) > 0.1)
        #expect(abs(doX1GivenZ1 - 0.4) < 1e-9)
        #expect(abs(doX1GivenY1DoZ1 - 0.4) < 1e-9)
    }

    private func buildConfounderCPC(
        pz: [Double],
        pxGivenZ: [[Double]],
        pyGivenZX: [[[Double]]]
    ) throws -> ValidatedProbabilisticCircuit {
        let vars = [
            CircuitVariableSpec(id: "Z", domain: .categorical(cardinality: 2)),
            CircuitVariableSpec(id: "X", domain: .categorical(cardinality: 2)),
            CircuitVariableSpec(id: "Y", domain: .categorical(cardinality: 2)),
        ]
        var nodes: [CircuitNodeSpec] = [
            CircuitNodeSpec(id: "z0", kind: .categoricalLeaf(variable: "Z", probabilities: [1, 0])),
            CircuitNodeSpec(id: "z1", kind: .categoricalLeaf(variable: "Z", probabilities: [0, 1])),
            CircuitNodeSpec(id: "x0", kind: .categoricalLeaf(variable: "X", probabilities: [1, 0])),
            CircuitNodeSpec(id: "x1", kind: .categoricalLeaf(variable: "X", probabilities: [0, 1])),
        ]
        for z in 0..<2 {
            for x in 0..<2 {
                let yLeaf = CircuitNodeID("y_\(z)_\(x)")
                let xyProd = CircuitNodeID("xy_\(z)_\(x)")
                nodes.append(CircuitNodeSpec(id: yLeaf, kind: .categoricalLeaf(variable: "Y", probabilities: pyGivenZX[z][x])))
                nodes.append(CircuitNodeSpec(id: xyProd, kind: .product(children: [CircuitNodeID("x\(x)"), yLeaf])))
            }
            let xMech = CircuitNodeID("mech_x_\(z)")
            let zBranch = CircuitNodeID("branch_z_\(z)")
            nodes.append(CircuitNodeSpec(id: xMech, kind: .sum(children: [CircuitNodeID("xy_\(z)_0"), CircuitNodeID("xy_\(z)_1")], weights: pxGivenZ[z])))
            nodes.append(CircuitNodeSpec(id: zBranch, kind: .product(children: [CircuitNodeID("z\(z)"), xMech])))
        }
        nodes.append(CircuitNodeSpec(id: "root", kind: .sum(children: ["branch_z_0", "branch_z_1"], weights: pz)))
        let causal = CausalCircuitOverlay(
            parents: ["X": ["Z"], "Y": ["Z", "X"]],
            mechanismNodes: ["Z": ["root"], "X": ["mech_x_0", "mech_x_1"], "Y": ["y_0_0", "y_0_1", "y_1_0", "y_1_1"]]
        )
        return try CircuitValidator.validate(ProbabilisticCircuitSpec(variables: vars, nodes: nodes, root: "root", causal: causal))
    }

    private func buildChainCPC() throws -> ValidatedProbabilisticCircuit {
        let vars = [
            CircuitVariableSpec(id: "X", domain: .categorical(cardinality: 2)),
            CircuitVariableSpec(id: "M", domain: .categorical(cardinality: 2)),
            CircuitVariableSpec(id: "Y", domain: .categorical(cardinality: 2)),
        ]
        let nodes: [CircuitNodeSpec] = [
            CircuitNodeSpec(id: "x0", kind: .categoricalLeaf(variable: "X", probabilities: [1, 0])),
            CircuitNodeSpec(id: "x1", kind: .categoricalLeaf(variable: "X", probabilities: [0, 1])),
            CircuitNodeSpec(id: "m0", kind: .categoricalLeaf(variable: "M", probabilities: [1, 0])),
            CircuitNodeSpec(id: "m1", kind: .categoricalLeaf(variable: "M", probabilities: [0, 1])),
            CircuitNodeSpec(id: "y_m0", kind: .categoricalLeaf(variable: "Y", probabilities: [0.9, 0.1])),
            CircuitNodeSpec(id: "y_m1", kind: .categoricalLeaf(variable: "Y", probabilities: [0.15, 0.85])),
            CircuitNodeSpec(id: "my0", kind: .product(children: ["m0", "y_m0"])),
            CircuitNodeSpec(id: "my1", kind: .product(children: ["m1", "y_m1"])),
            CircuitNodeSpec(id: "mech_m_0", kind: .sum(children: ["my0", "my1"], weights: [0.75, 0.25])),
            CircuitNodeSpec(id: "mech_m_1", kind: .sum(children: ["my0", "my1"], weights: [0.20, 0.80])),
            CircuitNodeSpec(id: "bx0", kind: .product(children: ["x0", "mech_m_0"])),
            CircuitNodeSpec(id: "bx1", kind: .product(children: ["x1", "mech_m_1"])),
            CircuitNodeSpec(id: "root", kind: .sum(children: ["bx0", "bx1"], weights: [0.7, 0.3])),
        ]
        let causal = CausalCircuitOverlay(
            parents: ["M": ["X"], "Y": ["M"]],
            mechanismNodes: ["X": ["root"], "M": ["mech_m_0", "mech_m_1"], "Y": ["y_m0", "y_m1"]]
        )
        return try CircuitValidator.validate(ProbabilisticCircuitSpec(variables: vars, nodes: nodes, root: "root", causal: causal))
    }

    private func buildColliderCPC() throws -> ValidatedProbabilisticCircuit {
        let vars = [
            CircuitVariableSpec(id: "X", domain: .categorical(cardinality: 2)),
            CircuitVariableSpec(id: "Y", domain: .categorical(cardinality: 2)),
            CircuitVariableSpec(id: "Z", domain: .categorical(cardinality: 2)),
        ]
        let pzGivenXY = [
            [[0.95, 0.05], [0.2, 0.8]],
            [[0.2, 0.8], [0.05, 0.95]],
        ]
        var nodes: [CircuitNodeSpec] = [
            CircuitNodeSpec(id: "x0", kind: .categoricalLeaf(variable: "X", probabilities: [1, 0])),
            CircuitNodeSpec(id: "x1", kind: .categoricalLeaf(variable: "X", probabilities: [0, 1])),
            CircuitNodeSpec(id: "y0", kind: .categoricalLeaf(variable: "Y", probabilities: [1, 0])),
            CircuitNodeSpec(id: "y1", kind: .categoricalLeaf(variable: "Y", probabilities: [0, 1])),
        ]
        for x in 0..<2 {
            for y in 0..<2 {
                let zLeaf = CircuitNodeID("z_\(x)_\(y)")
                let yzProd = CircuitNodeID("yz_\(x)_\(y)")
                nodes.append(CircuitNodeSpec(id: zLeaf, kind: .categoricalLeaf(variable: "Z", probabilities: pzGivenXY[x][y])))
                nodes.append(CircuitNodeSpec(id: yzProd, kind: .product(children: [CircuitNodeID("y\(y)"), zLeaf])))
            }
            let ySum = CircuitNodeID("ysum_\(x)")
            let xBranch = CircuitNodeID("xb_\(x)")
            nodes.append(CircuitNodeSpec(id: ySum, kind: .sum(children: [CircuitNodeID("yz_\(x)_0"), CircuitNodeID("yz_\(x)_1")], weights: [0.5, 0.5])))
            nodes.append(CircuitNodeSpec(id: xBranch, kind: .product(children: [CircuitNodeID("x\(x)"), ySum])))
        }
        nodes.append(CircuitNodeSpec(id: "root", kind: .sum(children: ["xb_0", "xb_1"], weights: [0.6, 0.4])))
        let causal = CausalCircuitOverlay(
            parents: ["Z": ["X", "Y"]],
            mechanismNodes: ["Z": ["z_0_0", "z_0_1", "z_1_0", "z_1_1"]]
        )
        return try CircuitValidator.validate(ProbabilisticCircuitSpec(variables: vars, nodes: nodes, root: "root", causal: causal))
    }
}
