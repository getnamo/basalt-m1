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

@Suite("Wave 12 self-fix regression tests: non-conforming JSON, Monarch masking, and NaN/overflow (#1213)")
struct Wave12CircuitJSONAndMonarchTests {
    @Test("Non-conforming float (-inf, +inf, nan) JSON encoding succeeds across REST and CLI")
    func nonConformingFloatCLIAndREST() async throws {
        let cliData = try CircuitCLIHelper.encodeJSON(
            CircuitInferResponse(operation: .eval, logPartitionFunction: 0.0, logProbability: -.infinity, unnormalizedLogProbability: .infinity)
        )
        let cliText = String(decoding: cliData, as: UTF8.self)
        #expect(cliText.contains("\"-inf\"") && cliText.contains("\"inf\""))

        let nanData = try CircuitCLIHelper.encodeJSON(["v": Double.nan])
        #expect(String(decoding: nanData, as: UTF8.self).contains("\"nan\""))

        let config = try ServerConfig(modelPath: "org/model", host: "127.0.0.1", apiKey: "secret-w12")
        let orchestrator = ModelOrchestratorActor(engine: ScriptedResearchEngine([]))
        let restApp = Application(router: RESTServer(orchestrator: orchestrator, config: config).withResearchTools(true).makeRouter())
        let headers: HTTPFields = [.authorization: "Bearer secret-w12", .contentType: "application/json"]

        let zeroProbReq = CircuitInferRequest(
            circuit: ProbabilisticCircuitSpec(
                variables: [CircuitVariableSpec(id: "x", domain: .categorical(cardinality: 2))],
                nodes: [CircuitNodeSpec(id: "r", kind: .categoricalLeaf(variable: "x", probabilities: [1.0, 0.0]))],
                root: "r"
            ),
            operation: .marginal,
            evidence: ["x": .discrete(1)]
        )
        let infProbReq = CircuitInferRequest(
            circuit: ProbabilisticCircuitSpec(
                variables: [
                    CircuitVariableSpec(id: "z0", domain: .continuous),
                    CircuitVariableSpec(id: "z1", domain: .continuous),
                    CircuitVariableSpec(id: "z2", domain: .continuous),
                ],
                nodes: [
                    CircuitNodeSpec(id: "g0", kind: .gaussianLeaf(variable: "z0", mean: 0.0, variance: 1e-300)),
                    CircuitNodeSpec(id: "g1", kind: .gaussianLeaf(variable: "z1", mean: 0.0, variance: 1e-300)),
                    CircuitNodeSpec(id: "g2", kind: .gaussianLeaf(variable: "z2", mean: 0.0, variance: 1e-300)),
                    CircuitNodeSpec(id: "r", kind: .product(children: ["g0", "g1", "g2"])),
                ],
                root: "r"
            ),
            operation: .marginal,
            evidence: ["z0": .continuous(0.0), "z1": .continuous(0.0), "z2": .continuous(0.0)]
        )

        try await restApp.test(.router) { client in
            try await client.execute(uri: "/v1/xray/circuit", method: .post, headers: headers, body: ByteBuffer(bytes: try JSONEncoder().encode(zeroProbReq))) { res in
                #expect(res.status == .ok)
                #expect(String(decoding: Data(res.body.readableBytesView), as: UTF8.self).contains("\"logProbability\":\"-inf\""))
            }
            try await client.execute(uri: "/v1/xray/circuit", method: .post, headers: headers, body: ByteBuffer(bytes: try JSONEncoder().encode(infProbReq))) { res in
                #expect(res.status == .ok)
                #expect(String(decoding: Data(res.body.readableBytesView), as: UTF8.self).contains("\"probability\":\"inf\""))
            }
        }
    }

    @Test("Non-conforming float (-inf, +inf) JSON encoding succeeds across MCP circuit_infer")
    func nonConformingFloatMCP() async {
        let orchestrator = ModelOrchestratorActor(engine: ScriptedResearchEngine([]))
        let capturer = OutputCapturer()
        let mcp = MCPServer(orchestrator: orchestrator) { capturer.capture($0) }.withResearchTools(true)
        await mcp.dispatch(#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"circuit_infer","arguments":{"circuit":{"variables":[{"id":"x","domain":{"kind":"categorical","cardinality":2}}],"nodes":[{"id":"r","kind":{"kind":"categorical_leaf","variable":"x","probabilities":[1.0,0.0]}}],"root":"r"},"operation":"marginal","evidence":{"x":1}}}}"#)
        await mcp.dispatch(#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"circuit_infer","arguments":{"circuit":{"variables":[{"id":"z0","domain":{"kind":"continuous"}},{"id":"z1","domain":{"kind":"continuous"}},{"id":"z2","domain":{"kind":"continuous"}}],"nodes":[{"id":"g0","kind":{"kind":"gaussian_leaf","variable":"z0","mean":0,"variance":1e-300}},{"id":"g1","kind":{"kind":"gaussian_leaf","variable":"z1","mean":0,"variance":1e-300}},{"id":"g2","kind":{"kind":"gaussian_leaf","variable":"z2","mean":0,"variance":1e-300}},{"id":"r","kind":{"kind":"product","children":["g0","g1","g2"]}}],"root":"r"},"operation":"marginal","evidence":{"z0":0,"z1":0,"z2":0}}}}"#)
        #expect(capturer.lines[0].contains("\"result\"") && capturer.lines[0].contains("-inf"))
        #expect(capturer.lines[1].contains("\"result\"") && capturer.lines[1].contains("inf"))
    }

    @Test("Zero-weight Monarch children are masked before maxVal/rowMax so deep tail active children do not underflow")
    func monarchZeroWeightChildMasking() throws {
        let params = MonarchSumParameters(
            blockDim1: 2, blockDim2: 2,
            leftBlocks: [1, 0, 0, 1, 1, 0, 0, 1],
            rightBlocks: [0, 1, 0, 1, 1, 1, 1, 1],
            outputWeights: [0.25, 0.25, 0.25, 0.25]
        )
        let expanded = try params.expandedLogWeights()
        #expect(expanded[0] == -.infinity)
        #expect(expanded[1].isFinite && expanded[2].isFinite && expanded[3].isFinite)

        let vars = [CircuitVariableSpec(id: "z", domain: .continuous)]
        let nodes = [
            CircuitNodeSpec(id: "g_zero_weight", kind: .gaussianLeaf(variable: "z", mean: 18.0, variance: 1.0)),
            CircuitNodeSpec(id: "g_active_1", kind: .gaussianLeaf(variable: "z", mean: 0.0, variance: 1.0)),
            CircuitNodeSpec(id: "g_active_2", kind: .gaussianLeaf(variable: "z", mean: 0.0, variance: 1.0)),
            CircuitNodeSpec(id: "g_active_3", kind: .gaussianLeaf(variable: "z", mean: 0.0, variance: 1.0)),
            CircuitNodeSpec(id: "root", kind: .monarchSum(children: ["g_zero_weight", "g_active_1", "g_active_2", "g_active_3"], params: params)),
        ]
        let circuit = try CircuitValidator.validate(ProbabilisticCircuitSpec(variables: vars, nodes: nodes, root: "root"))
        let dense = try CircuitValidator.validate(ProbabilisticCircuitSpec(
            variables: vars,
            nodes: Array(nodes.dropLast()) + [CircuitNodeSpec(id: "root", kind: .sum(children: ["g_zero_weight", "g_active_1", "g_active_2", "g_active_3"], weights: expanded.map { exp($0) }))],
            root: "root"
        ))

        let cpuMonarch = try ProbabilisticCircuitEvaluator.logMarginal(circuit, evidence: ["z": .continuous(18.0)])
        let cpuDense = try ProbabilisticCircuitEvaluator.logMarginal(dense, evidence: ["z": .continuous(18.0)])
        #expect(cpuMonarch.isFinite && cpuMonarch < -150.0 && abs(cpuMonarch - cpuDense) < 1e-12)

        let mlxMonarch = try ProbabilisticCircuitEngine.evaluateBatch(circuit, evidenceBatch: [["z": .continuous(18.0)]])
        #expect(mlxMonarch.logMarginals[0].isFinite && mlxMonarch.logMarginals[0] < -150.0)
        #expect(abs(Double(mlxMonarch.logMarginals[0]) - cpuDense) < 1e-4)

        let validatedMonarch = try #require(circuit.nodes[circuit.rootIndex].kind.monarchPayload)
        #expect(abs(ProbabilisticCircuitEvaluator.evaluateMonarchFactored(validatedMonarch, childLogValues: [0.0, -800.0, -800.0, -800.0]) - (-800.0)) < 1e-12)
        #expect(abs(ProbabilisticCircuitEvaluator.evaluateMonarchFactored(validatedMonarch, childLogValues: [.infinity, -5.0, -5.0, -5.0]) - (-5.0)) < 1e-12)
    }

    @Test("NaN propagation across klDivergence, sumChildValues, maxWeightedChild, safeLogSumExp, evaluateMonarchMLX, and gaussianLogDensity overflow")
    func nanPropagationAndGaussianOverflow() throws {
        #expect(AdditiveEnergyKLCore.klDivergence(logP: [0.0, .nan], logQ: [-.infinity, 0.0]).isNaN)
        #expect(AdditiveEnergyKLCore.klDivergence(logP: [0.0, 0.0], logQ: [-.infinity, .nan]).isNaN)
        #expect(ProbabilisticCircuitEvaluator.sumChildValues([0, 1], from: [-.infinity, .nan]).isNaN)
        #expect(ProbabilisticCircuitEvaluator.maxWeightedChild(children: [0, 1], logWeights: [0.0, 0.0], values: [-.infinity, .nan]).0.isNaN)

        let lseNan = ProbabilisticCircuitEngine.safeLogSumExp(MLXArray([Float(-Float.infinity), Float.nan], [1, 2]))
        let lsePosNan = ProbabilisticCircuitEngine.safeLogSumExp(MLXArray([Float(1.0), Float.nan], [1, 2]))
        eval(lseNan, lsePosNan)
        #expect(lseNan.asArray(Float.self)[0].isNaN && lsePosNan.asArray(Float.self)[0].isNaN)

        let params = MonarchSumParameters(blockDim1: 2, blockDim2: 2, leftBlocks: [1, 0, 0, 1, 1, 0, 0, 1], rightBlocks: [1, 1, 1, 1, 1, 1, 1, 1])
        let mSpec = ProbabilisticCircuitSpec(
            variables: [CircuitVariableSpec(id: "x", domain: .categorical(cardinality: 2))],
            nodes: [
                CircuitNodeSpec(id: "c0", kind: .categoricalLeaf(variable: "x", probabilities: [0.5, 0.5])),
                CircuitNodeSpec(id: "c1", kind: .categoricalLeaf(variable: "x", probabilities: [0.5, 0.5])),
                CircuitNodeSpec(id: "c2", kind: .categoricalLeaf(variable: "x", probabilities: [0.5, 0.5])),
                CircuitNodeSpec(id: "c3", kind: .categoricalLeaf(variable: "x", probabilities: [0.5, 0.5])),
                CircuitNodeSpec(id: "root", kind: .monarchSum(children: ["c0", "c1", "c2", "c3"], params: params)),
            ],
            root: "root"
        )
        let validated = try CircuitValidator.validate(mSpec)
        let monarchPayload = try #require(validated.nodes[validated.rootIndex].kind.monarchPayload)
        let mNan = ProbabilisticCircuitEngine.evaluateMonarchMLX(monarchPayload, childMat: MLXArray([Float(0.0), Float.nan, Float(0.0), Float(0.0)], [1, 4]), batchSize: 1)
        eval(mNan)
        #expect(mNan.asArray(Float.self)[0].isNaN)

        let gLarge = ProbabilisticCircuitEvaluator.gaussianLogDensity(x: 1e160, mean: 0.0, variance: 1e308)
        let expectedLarge = -0.5 * (Foundation.log(2.0 * Double.pi) + Foundation.log(1e308) + 1e160 * (1e160 / 1e308))
        #expect(gLarge.isFinite && abs(gLarge - expectedLarge) < 1e-12)
    }
}

@Suite("Wave 12 self-fix regression tests: CPC severing, continuous equality, routing, and distiller validation (#1213)")
struct Wave12CausalAndDistillerRegressionTests {
    @Test("Pearl do-severing keeps disabled edges excluded, normalizes k>1 surviving branches, and validator requires non-empty mechanismNodes")
    func causalSeveringAndMechanismValidation() throws {
        let vars = [
            CircuitVariableSpec(id: "Z", domain: .categorical(cardinality: 2)),
            CircuitVariableSpec(id: "X", domain: .categorical(cardinality: 2)),
            CircuitVariableSpec(id: "Y", domain: .categorical(cardinality: 2)),
        ]
        let nodes: [CircuitNodeSpec] = [
            CircuitNodeSpec(id: "z0", kind: .categoricalLeaf(variable: "Z", probabilities: [1, 0])),
            CircuitNodeSpec(id: "z1", kind: .categoricalLeaf(variable: "Z", probabilities: [0, 1])),
            CircuitNodeSpec(id: "x0", kind: .categoricalLeaf(variable: "X", probabilities: [1, 0])),
            CircuitNodeSpec(id: "x1", kind: .categoricalLeaf(variable: "X", probabilities: [0, 1])),
            CircuitNodeSpec(id: "y00", kind: .categoricalLeaf(variable: "Y", probabilities: [0.9, 0.1])),
            CircuitNodeSpec(id: "y01a", kind: .categoricalLeaf(variable: "Y", probabilities: [0.8, 0.2])),
            CircuitNodeSpec(id: "y01b", kind: .categoricalLeaf(variable: "Y", probabilities: [0.2, 0.8])),
            CircuitNodeSpec(id: "y01_disabled", kind: .categoricalLeaf(variable: "Y", probabilities: [0.0, 1.0])),
            CircuitNodeSpec(id: "y10", kind: .categoricalLeaf(variable: "Y", probabilities: [0.7, 0.3])),
            CircuitNodeSpec(id: "y11", kind: .categoricalLeaf(variable: "Y", probabilities: [0.1, 0.9])),
            CircuitNodeSpec(id: "xy00", kind: .product(children: ["x0", "y00"])),
            CircuitNodeSpec(id: "xy01a", kind: .product(children: ["x1", "y01a"])),
            CircuitNodeSpec(id: "xy01b", kind: .product(children: ["x1", "y01b"])),
            CircuitNodeSpec(id: "xy01_disabled", kind: .product(children: ["x1", "y01_disabled"])),
            CircuitNodeSpec(id: "xy10", kind: .product(children: ["x0", "y10"])),
            CircuitNodeSpec(id: "xy11", kind: .product(children: ["x1", "y11"])),
            CircuitNodeSpec(id: "mech_x0", kind: .sum(children: ["xy00", "xy01a", "xy01b", "xy01_disabled"], weights: [0.5, 0.25, 0.25, 0.0])),
            CircuitNodeSpec(id: "mech_x1", kind: .sum(children: ["xy10", "xy11"], weights: [0.4, 0.6])),
            CircuitNodeSpec(id: "bz0", kind: .product(children: ["z0", "mech_x0"])),
            CircuitNodeSpec(id: "bz1", kind: .product(children: ["z1", "mech_x1"])),
            CircuitNodeSpec(id: "root", kind: .sum(children: ["bz0", "bz1"], weights: [0.3, 0.7])),
        ]
        let causal = CausalCircuitOverlay(
            parents: ["X": ["Z"], "Y": ["Z", "X"]],
            mechanismNodes: ["Z": ["root"], "X": ["mech_x0", "mech_x1"], "Y": ["y00", "y01a", "y01b", "y01_disabled", "y10", "y11"]]
        )
        let circuit = try CircuitValidator.validate(ProbabilisticCircuitSpec(variables: vars, nodes: nodes, root: "root", causal: causal))
        let pZ0 = exp(try ProbabilisticCircuitEvaluator.logInterventional(circuit, query: ["Z": .discrete(0)], interventions: ["X": .discrete(1)]))
        let pY0 = exp(try ProbabilisticCircuitEvaluator.logInterventional(circuit, query: ["Y": .discrete(0)], interventions: ["X": .discrete(1)]))
        let pY1 = exp(try ProbabilisticCircuitEvaluator.logInterventional(circuit, query: ["Y": .discrete(1)], interventions: ["X": .discrete(1)]))
        #expect(abs(pZ0 - 0.3) < 1e-9 && abs((pY0 + pY1) - 1.0) < 1e-9 && abs(pY1 - (0.3 * 0.5 + 0.7 * 0.9)) < 1e-9)

        let mlx = try ProbabilisticCircuitEngine.evaluateBatch(circuit, evidenceBatch: [["Z": .discrete(0)], ["Y": .discrete(1)]], interventions: ["X": .discrete(1)])
        #expect(abs(Double(exp(mlx.logMarginals[0])) - 0.3) < 1e-6 && abs(Double(exp(mlx.logMarginals[1])) - pY1) < 1e-6)

        let missingMech = ProbabilisticCircuitSpec(
            variables: [CircuitVariableSpec(id: "X", domain: .categorical(cardinality: 2)), CircuitVariableSpec(id: "Y", domain: .categorical(cardinality: 2))],
            nodes: [
                CircuitNodeSpec(id: "lx", kind: .categoricalLeaf(variable: "X", probabilities: [0.5, 0.5])),
                CircuitNodeSpec(id: "ly", kind: .categoricalLeaf(variable: "Y", probabilities: [0.5, 0.5])),
                CircuitNodeSpec(id: "root", kind: .product(children: ["lx", "ly"])),
            ],
            root: "root",
            causal: CausalCircuitOverlay(parents: ["Y": ["X"]], mechanismNodes: [:])
        )
        #expect(throws: BasaltError.self) { _ = try CircuitValidator.validate(missingMech) }
    }

    @Test("Monarch sum severed mechanism excludes zero-weight edge and normalizes surviving branches")
    func monarchSeveredMechanism() throws {
        let params = MonarchSumParameters(
            blockDim1: 2, blockDim2: 2,
            leftBlocks: [1, 0, 0, 1, 1, 0, 0, 1],
            rightBlocks: [0, 1, 0, 1, 1, 1, 1, 1]
        )
        let vars = [
            CircuitVariableSpec(id: "Z", domain: .categorical(cardinality: 2)),
            CircuitVariableSpec(id: "X", domain: .categorical(cardinality: 2)),
        ]
        let nodes: [CircuitNodeSpec] = [
            CircuitNodeSpec(id: "z0", kind: .categoricalLeaf(variable: "Z", probabilities: [1, 0])),
            CircuitNodeSpec(id: "z1", kind: .categoricalLeaf(variable: "Z", probabilities: [0, 1])),
            CircuitNodeSpec(id: "x0", kind: .categoricalLeaf(variable: "X", probabilities: [1, 0])),
            CircuitNodeSpec(id: "x1a", kind: .categoricalLeaf(variable: "X", probabilities: [0, 1])),
            CircuitNodeSpec(id: "x1b", kind: .categoricalLeaf(variable: "X", probabilities: [0, 1])),
            CircuitNodeSpec(id: "x1_disabled", kind: .categoricalLeaf(variable: "X", probabilities: [0, 1])),
            CircuitNodeSpec(id: "mx0", kind: .monarchSum(children: ["x1_disabled", "x0", "x1a", "x1b"], params: params)),
            CircuitNodeSpec(id: "mx1", kind: .sum(children: ["x0", "x1a"], weights: [0.5, 0.5])),
            CircuitNodeSpec(id: "bz0", kind: .product(children: ["z0", "mx0"])),
            CircuitNodeSpec(id: "bz1", kind: .product(children: ["z1", "mx1"])),
            CircuitNodeSpec(id: "root", kind: .sum(children: ["bz0", "bz1"], weights: [0.25, 0.75])),
        ]
        let circuit = try CircuitValidator.validate(ProbabilisticCircuitSpec(
            variables: vars, nodes: nodes, root: "root",
            causal: CausalCircuitOverlay(parents: ["X": ["Z"]], mechanismNodes: ["Z": ["root"], "X": ["mx0", "mx1"]])
        ))
        let pZ0 = exp(try ProbabilisticCircuitEvaluator.logInterventional(circuit, query: ["Z": .discrete(0)], interventions: ["X": .discrete(1)]))
        #expect(abs(pZ0 - 0.25) < 1e-9)
        let mlx = try ProbabilisticCircuitEngine.evaluateBatch(circuit, evidenceBatch: [["Z": .discrete(0)]], interventions: ["X": .discrete(1)])
        #expect(abs(Double(exp(mlx.logMarginals[0])) - 0.25) < 1e-6)
    }

    @Test("P2 fixes: continuous equality canonicalization and prompts: null routing in REST and MCP")
    func p2ContinuousAndNullPromptsRouting() async throws {
        let contSpec = ProbabilisticCircuitSpec(
            variables: [CircuitVariableSpec(id: "z", domain: .continuous)],
            nodes: [CircuitNodeSpec(id: "root", kind: .gaussianLeaf(variable: "z", mean: 1.0, variance: 1.0))],
            root: "root",
            causal: CausalCircuitOverlay(parents: [:], mechanismNodes: ["z": ["root"]])
        )
        let contCircuit = try CircuitValidator.validate(contSpec)
        let cond = try ProbabilisticCircuitEvaluator.logConditional(contCircuit, query: ["z": .continuous(1.0)], evidence: ["z": .discrete(1)])
        let interv = try ProbabilisticCircuitEvaluator.logInterventional(contCircuit, query: ["z": .continuous(1.0)], evidence: ["z": .discrete(1)], interventions: ["z": .discrete(1)])
        #expect(abs(cond) < 1e-12 && abs(interv) < 1e-12)

        let config = try ServerConfig(modelPath: "org/model", host: "127.0.0.1", apiKey: "secret-p2")
        let orchestrator = ModelOrchestratorActor(engine: ScriptedResearchEngine([]))
        let restApp = Application(router: RESTServer(orchestrator: orchestrator, config: config).withResearchTools(true).makeRouter())
        let headers: HTTPFields = [.authorization: "Bearer secret-p2", .contentType: "application/json"]
        let nullPromptsBody = ByteBuffer(string: #"{"prompts":null,"variables":[{"id":"x","cardinality":2}],"targetProbabilities":[0.25,0.75],"maxOrder":1}"#)
        try await restApp.test(.router) { client in
            try await client.execute(uri: "/v1/xray/kl-decompose", method: .post, headers: headers, body: nullPromptsBody) { res in
                #expect(res.status == .ok)
            }
        }
        let capturer = OutputCapturer()
        let mcp = MCPServer(orchestrator: orchestrator) { capturer.capture($0) }.withResearchTools(true)
        await mcp.dispatch(#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"kl_decompose","arguments":{"prompts":null,"variables":[{"id":"x","cardinality":2}],"targetProbabilities":[0.25,0.75],"maxOrder":1}}}"#)
        #expect(capturer.lines[0].contains("\"result\"") && !capturer.lines[0].contains("\"error\""))
    }

    @Test("P2 fixes: distiller negativeTokens/cancellation, IPF maxIterations guard, MCP schema, and root scope check")
    func p2DistillerIPFSchemaAndScopeValidation() async throws {
        let badNegProbe = AdditiveConceptProbe(id: "c0", positiveTokens: ["a"], negativeTokens: [""])
        #expect(throws: BasaltError.self) { _ = try AdditiveEBMDistiller.resolveProbe(badNegProbe, tokenizer: ByteTokenizer()) }

        let cancelledTask = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try AdditiveEBMDistiller.distill(
                model: try TinyModel.make(.qwen3),
                tokenBatches: [[1, 2, 3]],
                concepts: [
                    ResolvedConceptProbe(id: "c0", positiveIDs: [10], negativeIDs: [11]),
                    ResolvedConceptProbe(id: "c1", positiveIDs: [20], negativeIDs: [21]),
                ]
            )
        }
        await #expect(throws: BasaltError.self) { _ = try await cancelledTask.value }

        let ipfZero = AdditiveEnergyKLCore.projectMProjection(
            logP: [log(0.25), log(0.25), log(0.25), log(0.25)], cardinalities: [2, 2], scopes: [[0], [1]], options: AdditiveIPFOptions(maxIterations: 0)
        )
        #expect(ipfZero.iterationsUsed == 0)
        #expect(AdditiveEnergyKLCore.rankInteractionModes(
            logP: [log(0.25), log(0.25), log(0.25), log(0.25)], cardinalities: [2, 2], variableIDs: ["a", "b"],
            baseOrder: 1, candidateOrder: 2, options: AdditiveIPFOptions(maxIterations: 0)
        ).isEmpty)

        if case .object(let schemaMap) = MCPToolCatalog.klDecomposeDescriptor.inputSchema,
           case .object(let props) = schemaMap["properties"] {
            #expect(props["targetLogProbabilities"] != nil && props["topCandidateCount"] != nil)
        } else {
            Issue.record("klDecomposeDescriptor missing properties object")
        }

        let incompleteScope = ProbabilisticCircuitSpec(
            variables: [CircuitVariableSpec(id: "x", domain: .categorical(cardinality: 2)), CircuitVariableSpec(id: "y", domain: .categorical(cardinality: 2))],
            nodes: [CircuitNodeSpec(id: "root", kind: .categoricalLeaf(variable: "x", probabilities: [0.5, 0.5]))],
            root: "root"
        )
        #expect(throws: BasaltError.self) { _ = try CircuitValidator.validate(incompleteScope) }
    }
}

private extension ValidatedCircuitNodeKind {
    var monarchPayload: ValidatedMonarchSum? {
        if case .monarchSum(let payload) = self { return payload }
        return nil
    }
}
