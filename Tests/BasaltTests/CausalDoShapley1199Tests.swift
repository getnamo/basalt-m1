import ArgumentParser
import Foundation
import Hummingbird
import HummingbirdTesting
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer

@Suite("Formal Computational Explainability (CSR/MSR/MCR/CC) and Exact Causal do-Shapley (#1199)")
struct CausalDoShapley1199Tests {
    @Test("MSR-CXp hitting-set duality and minimum-cardinality optimality hold across linear and GAM models")
    func msrCxpDualityLinearAndGAM() throws {
        let linear = ExplainablePredictor1199.linear(LinearPredictor1199(bias: -1.5, weights: [2.0, 1.0, 1.0, 0.2], threshold: 0.0))
        let binDomains = Array(repeating: FeatureDomain1199.discrete([0.0, 1.0]), count: 4)
        let linReport = try ComputationalExplainability1199.evaluate(
            ExplainVerifyRequest1199(predictor: linear, domains: binDomains, instance: [1.0, 1.0, 1.0, 1.0], query: .enumerateAll)
        )
        #expect(linReport.predictedVerdict)
        #expect(linReport.msr == [0])
        #expect(linReport.mcr == [0, 1])
        #expect(linReport.hittingSetDualityVerified == true)
        #expect(linReport.allAXps == [[0], [1, 2]])
        #expect(linReport.allCXps == [[0, 1], [0, 2]])

        let gam = ExplainablePredictor1199.gam(AdditiveGAMModel1199(
            bias: -0.5,
            shapes: [
                PiecewiseLinearShape1199(knots: [PiecewiseLinearKnot1199(x: 0.0, y: 0.0), PiecewiseLinearKnot1199(x: 0.5, y: 1.4), PiecewiseLinearKnot1199(x: 1.0, y: 0.4)]),
                PiecewiseLinearShape1199(knots: [PiecewiseLinearKnot1199(x: 0.0, y: 0.0), PiecewiseLinearKnot1199(x: 1.0, y: 0.8)]),
                PiecewiseLinearShape1199(knots: [PiecewiseLinearKnot1199(x: 0.0, y: 0.0), PiecewiseLinearKnot1199(x: 1.0, y: 0.8)]),
            ],
            threshold: 0.8
        ))
        let gamReport = try ComputationalExplainability1199.evaluate(
            ExplainVerifyRequest1199(predictor: gam, domains: Array(repeating: .interval(lower: 0.0, upper: 1.0), count: 3), instance: [0.5, 1.0, 1.0], query: .enumerateAll)
        )
        #expect(gamReport.hittingSetDualityVerified == true)
        #expect(gamReport.msr == [0])
    }

    @Test("MSR-CXp hitting-set duality holds for 1st-order NAM, interacting NAM, and decision tree ensembles")
    func msrCxpDualityNAMAndTrees() throws {
        let bin3 = Array(repeating: FeatureDomain1199.discrete([0.0, 1.0]), count: 3)
        let namAdditive = ExplainablePredictor1199.nam(AdditiveNAMModel1199(
            bias: -0.5,
            featureNets: [
                AdditiveNAMFeature1199(units: [ReLUUnit1199(inputWeight: 2.0, bias: -0.5, outputWeight: 1.0)]),
                AdditiveNAMFeature1199(units: [ReLUUnit1199(inputWeight: 1.0, bias: 0.0, outputWeight: 1.0)]),
                AdditiveNAMFeature1199(units: [ReLUUnit1199(inputWeight: 1.0, bias: 0.0, outputWeight: 0.5)]),
            ],
            threshold: 1.0
        ))
        let namAddReport = try ComputationalExplainability1199.evaluate(
            ExplainVerifyRequest1199(predictor: namAdditive, domains: bin3, instance: [1.0, 1.0, 1.0], query: .enumerateAll)
        )
        #expect(namAddReport.solverComplexityClass.contains("1st-order NAM"))
        #expect(namAddReport.hittingSetDualityVerified == true)

        let namInteracting = Self.makeInteractingBilinearNAM()
        let namIntReport = try ComputationalExplainability1199.evaluate(
            ExplainVerifyRequest1199(predictor: namInteracting, domains: bin3, instance: [1.0, 1.0, 1.0], query: .enumerateAll)
        )
        #expect(namIntReport.solverComplexityClass.contains("interacting NAM"))
        #expect(namIntReport.hittingSetDualityVerified == true)
        #expect(namIntReport.msr == [0, 1])

        let ensemble = Self.makeTreeEnsemblePredictor()
        let treeReport = try ComputationalExplainability1199.evaluate(
            ExplainVerifyRequest1199(predictor: ensemble, domains: bin3, instance: [1.0, 1.0, 0.0], query: .enumerateAll)
        )
        #expect(treeReport.hittingSetDualityVerified == true)
        try Self.assertMatchesBruteForceExplainability(predictor: ensemble, domains: bin3, instance: [1.0, 1.0, 0.0], report: treeReport)
    }

    @Test("CSR monotonicity and witness counterexamples hold across all predictor families")
    func csrMonotonicityAndWitnesses() throws {
        let predictors: [(ExplainablePredictor1199, [FeatureDomain1199], [Double])] = [
            (.linear(LinearPredictor1199(bias: -1.0, weights: [0.8, 0.7, 0.4], threshold: 0.0)), Array(repeating: .discrete([0.0, 1.0]), count: 3), [1.0, 1.0, 0.0]),
            (Self.makeTreeEnsemblePredictor(), Array(repeating: .interval(lower: 0.0, upper: 1.0), count: 3), [0.9, 0.9, 0.2]),
            (Self.makeReLUPairNAM(), Array(repeating: .discrete([0.0, 1.0]), count: 3), [1.0, 1.0, 1.0]),
        ]
        for (predictor, domains, instance) in predictors {
            let d = domains.count, baseVerdict = predictor.verdict(instance)
            var results: [Int: CSRResult1199] = [:]
            for bits in 0 ..< (1 << d) {
                let fixed = (0 ..< d).filter { (bits & (1 << $0)) != 0 }
                let csr = try ComputationalExplainability1199.checkSufficientReason(predictor: predictor, domains: domains, instance: instance, fixedFeatures: fixed)
                results[bits] = csr
                if !csr.isSufficient {
                    let witness = try #require(csr.witnessCounterexample)
                    #expect(predictor.verdict(witness) != baseVerdict)
                }
            }
            for s1 in 0 ..< (1 << d) {
                for s2 in 0 ..< (1 << d) where (s1 & s2) == s1 {
                    let r1 = try #require(results[s1]), r2 = try #require(results[s2])
                    if r1.isSufficient { #expect(r2.isSufficient) }
                    #expect(r2.worstCaseSignedMargin >= r1.worstCaseSignedMargin - 1e-12)
                }
            }
        }
    }

    @Test("Exact CC completion counts match exhaustive enumeration and Rubric bridge computes passing MSR")
    func exactCCCountAndRubricBridge() throws {
        let domains: [FeatureDomain1199] = [.discrete([0.0, 1.0]), .discrete([0.0, 1.0, 2.0]), .discrete([0.0, 1.0]), .discrete([0.0, 1.0, 2.0])]
        let linear = ExplainablePredictor1199.linear(LinearPredictor1199(bias: -2.0, weights: [1.5, 1.0, 0.5, 0.7], threshold: 0.0))
        let ensemble = Self.makeFourFeatureEnsemble()
        let instance = [1.0, 2.0, 1.0, 1.0]
        for predictor in [linear, ensemble] {
            for fixed in [[], [0], [1, 2], [0, 1, 2, 3]] {
                let cc = try ComputationalExplainability1199.countCompletions(predictor: predictor, domains: domains, instance: instance, fixedFeatures: fixed)
                let expected = Self.bruteForceCC(predictor: predictor, domains: domains, instance: instance, fixed: Set(fixed))
                #expect(abs(cc.matchingCompletions - expected.matching) < 1e-9)
                #expect(abs(cc.totalCompletions - expected.total) < 1e-9)
            }
        }
        #expect(throws: BasaltError.self) {
            _ = try ComputationalExplainability1199.countCompletions(predictor: linear, domains: [.interval(lower: 0, upper: 1), .discrete([0, 1]), .discrete([0, 1]), .discrete([0, 1])], instance: [1, 1, 1, 1], fixedFeatures: [])
        }
        let rubric = RubricDefinition(name: "code-quality", passThreshold: 0.65, criteria: [
            RubricCriterion(id: "tests", weight: 0.4, spec: .containsAll(terms: ["Test"])),
            RubricCriterion(id: "build", weight: 0.3, spec: .containsAll(terms: ["OK"])),
            RubricCriterion(id: "style", weight: 0.2, spec: .forbids(terms: ["TODO"])),
            RubricCriterion(id: "docs", weight: 0.1, spec: .lengthRange(minChars: 1)),
        ])
        let (rubricPred, rubricDomains) = try ComputationalExplainability1199.fromRubric(rubric)
        let passReport = try ComputationalExplainability1199.evaluate(ExplainVerifyRequest1199(predictor: rubricPred, domains: rubricDomains, instance: [1, 1, 0, 0], query: .msr))
        #expect(passReport.predictedVerdict && passReport.msr == [0, 1])
        let failReport = try ComputationalExplainability1199.evaluate(ExplainVerifyRequest1199(predictor: rubricPred, domains: rubricDomains, instance: [0, 0, 1, 0], query: .mcr))
        #expect(!failReport.predictedVerdict && failReport.mcr == [0, 1])
    }
}

extension CausalDoShapley1199Tests {
    @Test("Exact do-Shapley separates causal effects from confounders and compresses chains and colliders")
    func causalDoShapleyConfounderChainCollider() throws {
        let confounder = DirectedAcyclicSCM(
            nodes: [
                SCMNodeSpec1199(id: "Z", parents: [], equation: .linear(intercept: 0.0, weights: [], noiseScale: 1.0), exogenousNoise: [NoiseState1199(value: 0.0, probability: 0.5), NoiseState1199(value: 1.0, probability: 0.5)]),
                SCMNodeSpec1199(id: "X", parents: [0], equation: .linear(intercept: 0.0, weights: [1.0], noiseScale: 0.0)),
                SCMNodeSpec1199(id: "Y", parents: [0], equation: .linear(intercept: 0.0, weights: [3.0], noiseScale: 0.0)),
            ],
            targetIndex: 2,
            featureIndices: [0, 1]
        )
        let confReport = try CausalDoShapley1199.evaluate(CausalDoShapleyRequest1199(scm: confounder, instance: [1.0, 1.0], includeObservationalComparison: true))
        #expect(abs(confReport.doShapleyValues[0] - 1.5) < 1e-12 && abs(confReport.doShapleyValues[1]) < 1e-12 && confReport.efficiencyError < 1e-12)
        let obsPhi = try #require(confReport.observationalShapleyValues)
        #expect(obsPhi[1] > 0.5 && (confReport.maxObservationalDivergence ?? 0.0) > 0.5)

        let chain5 = Self.makeChainSCM(length: 5), chain5Inst = [1.0, 2.0, 3.0, 4.0, 5.0]
        let chain5Report = try CausalDoShapley1199.evaluate(CausalDoShapleyRequest1199(scm: chain5, instance: chain5Inst))
        #expect(chain5Report.irreducibleSetCount == 6 && chain5Report.efficiencyError < 1e-12)
        try Self.assertDoShapleyMatchesBruteForce(scm: chain5, instance: chain5Inst, report: chain5Report)

        let chain12Report = try CausalDoShapley1199.evaluate(CausalDoShapleyRequest1199(scm: Self.makeChainSCM(length: 12), instance: Array(repeating: 1.0, count: 12)))
        #expect(chain12Report.irreducibleSetCount == 13 && chain12Report.totalCoalitionCount == 4096.0 && chain12Report.efficiencyError < 1e-12)

        let collider = Self.makeColliderSCM()
        let colliderReport = try CausalDoShapley1199.evaluate(CausalDoShapleyRequest1199(scm: collider, instance: [1.0, 1.0, 1.0]))
        #expect(colliderReport.irreducibleSetCount == 5 && colliderReport.efficiencyError < 1e-12)
        try Self.assertDoShapleyMatchesBruteForce(scm: collider, instance: [1.0, 1.0, 1.0], report: colliderReport)

        let cyclic = DirectedAcyclicSCM(nodes: [
            SCMNodeSpec1199(id: "A", parents: [1], equation: .linear(intercept: 0.0, weights: [1.0])),
            SCMNodeSpec1199(id: "B", parents: [0], equation: .linear(intercept: 0.0, weights: [1.0])),
            SCMNodeSpec1199(id: "Y", parents: [1], equation: .linear(intercept: 0.0, weights: [1.0])),
        ], targetIndex: 2)
        #expect(throws: BasaltError.self) { try cyclic.validate() }
    }

    @Test("CLI causal-explain parses files and rejects symlinks")
    func cliParsingAndSecurity() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appending(path: "explain-1199-cli-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let verifyReq = ExplainVerifyRequest1199(
            predictor: .linear(LinearPredictor1199(bias: -1.0, weights: [1.2, 0.6], threshold: 0.0)),
            domains: [.discrete([0.0, 1.0]), .discrete([0.0, 1.0])], instance: [1.0, 1.0], query: .msr
        )
        let verifyFile = tmpDir.appending(path: "verify.json"), linkFile = tmpDir.appending(path: "verify-link.json")
        try JSONEncoder().encode(verifyReq).write(to: verifyFile)
        try FileManager.default.createSymbolicLink(at: linkFile, withDestinationURL: verifyFile)

        let parsedVerify = try #require(try XrayCausalCommand1199.parseAsRoot(["verify", "--spec", verifyFile.path, "--query", "msr", "--json"]) as? XrayCausalCommand1199.Verify)
        let verifyReport = try ComputationalExplainability1199.evaluate(try parsedVerify.buildRequest())
        #expect(verifyReport.msr == [0])
        let symlinkCmd = try #require(try XrayCausalCommand1199.parseAsRoot(["verify", "--spec", linkFile.path]) as? XrayCausalCommand1199.Verify)
        #expect(throws: (any Error).self) { _ = try symlinkCmd.buildRequest() }

        let scmReq = CausalDoShapleyRequest1199(scm: Self.makeChainSCM(length: 3), instance: [1.0, 1.0, 1.0])
        let scmFile = tmpDir.appending(path: "scm.json")
        try JSONEncoder().encode(scmReq).write(to: scmFile)
        let parsedSCM = try #require(try XrayCausalCommand1199.parseAsRoot(["causal-shap", "--scm", scmFile.path, "--json"]) as? XrayCausalCommand1199.CausalSHAP)
        let scmReport = try CausalDoShapley1199.evaluate(try parsedSCM.buildRequest())
        #expect(scmReport.irreducibleSetCount == 4)
    }

    @Test("REST and MCP surfaces for explain_verify and explain_causal_shap enforce gating and execute")
    func restAndMcpSurfaces() async throws {
        let verifyReq = ExplainVerifyRequest1199(
            predictor: .linear(LinearPredictor1199(bias: -1.0, weights: [1.2, 0.6], threshold: 0.0)),
            domains: [.discrete([0.0, 1.0]), .discrete([0.0, 1.0])], instance: [1.0, 1.0], query: .msr
        )
        let scmReq = CausalDoShapleyRequest1199(scm: Self.makeChainSCM(length: 3), instance: [1.0, 1.0, 1.0])
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let gatedRouter = Router(context: BasicRequestContext.self)
        XrayController(orchestrator: orchestrator, researchTools: false).addExplain1199Routes(to: gatedRouter.group("/v1"))
        try await Application(router: gatedRouter).test(.router) { client in
            try await client.execute(uri: "/v1/explain/verify", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: try JSONEncoder().encode(verifyReq))) { #expect($0.status == .forbidden) }
        }

        let openRouter = Router(context: BasicRequestContext.self)
        XrayController(orchestrator: orchestrator, researchTools: true).addExplain1199Routes(to: openRouter.group("/v1"))
        try await Application(router: openRouter).test(.router) { client in
            try await client.execute(uri: "/v1/explain/verify", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: try JSONEncoder().encode(verifyReq))) { res in
                #expect(res.status == .ok)
                let decodedVerify = try JSONDecoder().decode(ExplainVerifyReport1199.self, from: Data(res.body.readableBytesView))
                #expect(decodedVerify.msr == [0])
            }
            try await client.execute(uri: "/v1/explain/causal-shap", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: try JSONEncoder().encode(scmReq))) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(CausalDoShapleyReport1199.self, from: Data(res.body.readableBytesView))
                #expect(decoded.irreducibleSetCount == 4 && decoded.efficiencyError < 1e-12)
            }
            try await client.execute(uri: "/v1/explain/verify", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: "{\"query\":\"msr\",\"query\":\"cc\"}")) { #expect($0.status == .badRequest) }
        }

        let server = MCPServer(orchestrator: orchestrator)
        let mcpVerify = try server.explainVerify1199(["requestJSON": String(decoding: try JSONEncoder().encode(verifyReq), as: UTF8.self)])
        #expect(mcpVerify.isError == nil && (mcpVerify.content.first?["text"]?.contains("\"msr\":[0]") == true))
        let mcpCausal = try server.explainCausalSHAP1199(["requestJSON": String(decoding: try JSONEncoder().encode(scmReq), as: UTF8.self)])
        #expect(mcpCausal.isError == nil && (mcpCausal.content.first?["text"]?.contains("\"irreducibleSetCount\":4") == true))
        #expect(MCPToolCatalog.explainVerifyDescriptor.name == "explain_verify")
        #expect(MCPToolCatalog.explainCausalSHAPDescriptor.name == "explain_causal_shap")
    }
}

extension CausalDoShapley1199Tests {
    private static func makeInteractingBilinearNAM() -> ExplainablePredictor1199 {
        .nam(AdditiveNAMModel1199(
            bias: -0.5,
            featureNets: [
                AdditiveNAMFeature1199(units: [ReLUUnit1199(inputWeight: 1.0, bias: 0.0, outputWeight: 0.3)]),
                AdditiveNAMFeature1199(units: [ReLUUnit1199(inputWeight: 1.0, bias: 0.0, outputWeight: 0.3)]),
                AdditiveNAMFeature1199(units: [ReLUUnit1199(inputWeight: 1.0, bias: 0.0, outputWeight: 0.3)]),
            ],
            interactions: [NAMInteractionTerm1199(kind: .bilinear, features: [0, 1], outputWeight: 1.0)],
            threshold: 0.8
        ))
    }

    private static func makeReLUPairNAM() -> ExplainablePredictor1199 {
        .nam(AdditiveNAMModel1199(
            bias: -0.4,
            featureNets: [
                AdditiveNAMFeature1199(units: [ReLUUnit1199(inputWeight: 1.0, bias: 0.0, outputWeight: 0.2)]),
                AdditiveNAMFeature1199(units: [ReLUUnit1199(inputWeight: 1.0, bias: 0.0, outputWeight: 0.2)]),
                AdditiveNAMFeature1199(units: [ReLUUnit1199(inputWeight: 1.0, bias: 0.0, outputWeight: 0.2)]),
            ],
            interactions: [NAMInteractionTerm1199(kind: .reluPair, features: [0, 1], weights: [1.0, 1.0], bias: -1.0, outputWeight: 1.0)],
            threshold: 0.5
        ))
    }

    private static func makeTreeEnsemblePredictor() -> ExplainablePredictor1199 {
        .treeEnsemble(DecisionTreeEnsemble1199(
            bias: 0.0,
            trees: [
                DecisionTree1199(nodes: [.split(feature: 0, threshold: 0.5, left: 1, right: 2), .leaf(value: 0.0), .split(feature: 1, threshold: 0.5, left: 3, right: 4), .leaf(value: 0.2), .leaf(value: 0.9)]),
                DecisionTree1199(nodes: [.split(feature: 2, threshold: 0.5, left: 1, right: 2), .leaf(value: 0.2), .leaf(value: 0.0)]),
            ],
            threshold: 0.85
        ))
    }

    private static func makeFourFeatureEnsemble() -> ExplainablePredictor1199 {
        .treeEnsemble(DecisionTreeEnsemble1199(
            bias: 0.0,
            trees: [
                DecisionTree1199(nodes: [.split(feature: 0, threshold: 0.5, left: 1, right: 2), .leaf(value: 0.1), .split(feature: 1, threshold: 0.5, left: 3, right: 4), .leaf(value: 0.2), .leaf(value: 0.9)]),
                DecisionTree1199(nodes: [.split(feature: 2, threshold: 0.5, left: 1, right: 2), .leaf(value: 0.0), .leaf(value: 0.4)]),
            ],
            threshold: 0.95
        ))
    }

    private static func makeChainSCM(length: Int) -> DirectedAcyclicSCM {
        var nodes: [SCMNodeSpec1199] = [
            SCMNodeSpec1199(id: "X0", parents: [], equation: .linear(intercept: 0.2, weights: [], noiseScale: 1.0), exogenousNoise: [NoiseState1199(value: 0.0, probability: 0.5), NoiseState1199(value: 1.0, probability: 0.5)]),
        ]
        for i in 1 ..< length {
            nodes.append(SCMNodeSpec1199(id: "X\(i)", parents: [i - 1], equation: .linear(intercept: 0.1, weights: [0.8], noiseScale: 1.0), exogenousNoise: [NoiseState1199(value: -0.5, probability: 0.5), NoiseState1199(value: 0.5, probability: 0.5)]))
        }
        nodes.append(SCMNodeSpec1199(id: "Y", parents: [length - 1], equation: .linear(intercept: 0.0, weights: [2.0])))
        return DirectedAcyclicSCM(nodes: nodes, targetIndex: length, featureIndices: Array(0 ..< length))
    }

    private static func makeColliderSCM() -> DirectedAcyclicSCM {
        DirectedAcyclicSCM(
            nodes: [
                SCMNodeSpec1199(id: "A", parents: [], equation: .linear(intercept: 0.0, weights: [], noiseScale: 1.0), exogenousNoise: [NoiseState1199(value: 0.0, probability: 0.5), NoiseState1199(value: 1.0, probability: 0.5)]),
                SCMNodeSpec1199(id: "B", parents: [], equation: .linear(intercept: 0.0, weights: [], noiseScale: 1.0), exogenousNoise: [NoiseState1199(value: 0.0, probability: 0.5), NoiseState1199(value: 1.0, probability: 0.5)]),
                SCMNodeSpec1199(id: "C", parents: [0, 1], equation: .polynomial(intercept: 0.0, terms: [PolynomialTerm1199(coefficient: 2.0, factors: [0, 1])])),
                SCMNodeSpec1199(id: "Y", parents: [2], equation: .linear(intercept: 0.0, weights: [1.0])),
            ],
            targetIndex: 3,
            featureIndices: [0, 1, 2]
        )
    }

    private static func bruteForceCC(predictor: ExplainablePredictor1199, domains: [FeatureDomain1199], instance: [Double], fixed: Set<Int>) -> (matching: Double, total: Double) {
        let discrete = domains.map { if case .discrete(let v) = $0 { return v }; return [] }
        let baseVerdict = predictor.verdict(instance)
        var point = instance, matching = 0.0, total = 0.0
        func step(_ idx: Int) {
            if idx == domains.count { total += 1.0; if predictor.verdict(point) == baseVerdict { matching += 1.0 }; return }
            if fixed.contains(idx) { point[idx] = instance[idx]; step(idx + 1); return }
            for v in discrete[idx] { point[idx] = v; step(idx + 1) }
        }
        step(0)
        return (matching, total)
    }

    private static func assertMatchesBruteForceExplainability(predictor: ExplainablePredictor1199, domains: [FeatureDomain1199], instance: [Double], report: ExplainVerifyReport1199) throws {
        let d = domains.count
        var minSuf = d + 1
        for bits in 0 ..< (1 << d) {
            let fixed = (0 ..< d).filter { (bits & (1 << $0)) != 0 }
            let csr = try ComputationalExplainability1199.checkSufficientReason(predictor: predictor, domains: domains, instance: instance, fixedFeatures: fixed)
            if csr.isSufficient { minSuf = min(minSuf, fixed.count) }
        }
        #expect(report.msr?.count == minSuf)
    }

    private static func assertDoShapleyMatchesBruteForce(scm: DirectedAcyclicSCM, instance: [Double], report: CausalDoShapleyReport1199) throws {
        let game = try DoInterventionGame1199(scm: scm, instance: instance)
        let d = game.featureCount, total = 1 << d
        var vals = Array(repeating: 0.0, count: total)
        for bits in 0 ..< total { vals[bits] = try game.evaluate(CoalitionMask.fromBitmask(UInt64(bits), featureCount: d)) }
        for i in 0 ..< d {
            let bit = 1 << i
            var phi = 0.0
            for bits in 0 ..< total where (bits & bit) == 0 {
                let s = bits.nonzeroBitCount
                phi += Foundation.exp(LogCombinatorics.logFactorial(s) + LogCombinatorics.logFactorial(d - s - 1) - LogCombinatorics.logFactorial(d)) * (vals[bits | bit] - vals[bits])
            }
            #expect(abs(phi - report.doShapleyValues[i]) < 1e-11)
        }
    }
}
