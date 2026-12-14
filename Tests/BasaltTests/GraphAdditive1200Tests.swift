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

private struct BruteForceMPNNWrapper: SyncCoalitionGame {
    let game: DeterministicMPNNGame
    var featureCount: Int { game.nodeCount }

    func evaluate(_ coalition: CoalitionMask) throws(BasaltError) -> Double {
        var total = 0.0
        for u in 0 ..< game.nodeCount {
            total += try game.evaluateNode(u, coalition: coalition)
        }
        return total
    }
}

private struct CustomTwoHopSynergyGame: MessagePassingGraphGame {
    let nodeCount: Int = 5
    private let neighbors: [[Int]] = [
        [0, 1],
        [0, 1, 2],
        [1, 2, 3],
        [2, 3, 4],
        [3, 4],
    ]

    private let termsByNode: [[(indices: [Int], coeff: Double)]] = [
        [([], 0.5), ([0], 1.0), ([0, 1], 2.0)],
        [([0, 1, 2], 3.0), ([2], -0.5)],
        [([1, 3], 1.5), ([2], 0.75)],
        [([2, 3], -1.25), ([4], 0.4)],
        [([3, 4], 2.25)],
    ]

    func receptiveField(for node: Int) -> [Int] { neighbors[node] }

    func evaluateNode(_ node: Int, coalition: CoalitionMask) throws(BasaltError) -> Double {
        guard (0 ..< nodeCount).contains(node) else { return 0.0 }
        return termsByNode[node].reduce(0.0) { acc, term in
            acc + (term.indices.allSatisfy { coalition.contains($0) } ? term.coeff : 0.0)
        }
    }
}

@Suite("Graph Additive Networks (GNAN) & GraphSHAP-IQ Exact Interactions (#1200)")
struct GraphAdditive1200Tests {
    private static func makeSampleTopology(directed: Bool = false) -> GraphTopologyInput {
        let edges = [
            GraphEdge1200(source: 0, target: 1, weight: 1.0),
            GraphEdge1200(source: 1, target: 2, weight: 1.5),
            GraphEdge1200(source: 2, target: 3, weight: 1.0),
            GraphEdge1200(source: 3, target: 4, weight: 2.0),
            GraphEdge1200(source: 4, target: 5, weight: 1.0),
            GraphEdge1200(source: 1, target: 4, weight: 0.75),
        ]
        let features: [[Double]] = [
            [1.0, -0.5, 0.25],
            [0.4, 1.2, -0.8],
            [-1.1, 0.3, 0.9],
            [0.7, -0.2, 1.4],
            [0.2, 0.8, -0.4],
            [-0.6, 1.5, 0.3],
        ]
        return GraphTopologyInput(
            nodeCount: 6,
            nodeLabels: ["intake", "router", "planner", "tool", "critic", "final"],
            edges: edges,
            nodeFeatures: features,
            directed: directed,
            featureLabels: ["latency", "confidence", "cost"]
        )
    }

    @Test("GNAN achieves exact zero-approximation additivity (< 1e-12) across shortest_path, ppr, and diffusion kernels")
    func gnanExactAdditivityAcrossKernels() throws {
        let topo = Self.makeSampleTopology(directed: false)
        let params = GNANParameters.deterministic(featureDim: topo.featureDim, seed: 101)
        let model = GNANModel(parameters: params)
        for kind in GraphDistanceKernelKind.allCases {
            let kernel = try GraphKernelComputer.compute(topology: topo, config: GraphKernelConfig(kind: kind))
            let gnan = try model.explain(topology: topo, kernel: kernel)
            #expect(gnan.additivityError < 1e-12)
            #expect(gnan.nodeAdditivityError < 1e-12)
            let sumNodeFeature = gnan.nodeFeatureAttributions.reduce(0.0) { $0 + $1.reduce(0.0, +) }
            let sumNodes = gnan.nodeAttributions.reduce(0.0, +)
            #expect(abs(gnan.graphPrediction - (gnan.graphBias + sumNodeFeature)) < 1e-12)
            #expect(abs(gnan.graphPrediction - (gnan.graphBias + sumNodes)) < 1e-12)
            for u in 0 ..< topo.nodeCount {
                let rowSum = gnan.pairwiseNodeMatrix[u].reduce(0.0, +)
                #expect(abs(gnan.nodePredictions[u] - (params.bias + rowSum)) < 1e-12)
            }
        }
    }

    @Test("GNAN is strictly permutation-equivariant (< 1e-12) across all kernels and directed/undirected graphs")
    func gnanPermutationEquivariance() throws {
        let perm = [3, 5, 0, 4, 1, 2]
        let params = GNANParameters.deterministic(featureDim: 3, seed: 77)
        let model = GNANModel(parameters: params)
        for directed in [false, true] {
            let topo = Self.makeSampleTopology(directed: directed)
            let permTopo = try topo.permuted(by: perm)
            for kind in GraphDistanceKernelKind.allCases {
                let kA = try GraphKernelComputer.compute(topology: topo, config: GraphKernelConfig(kind: kind))
                let kB = try GraphKernelComputer.compute(topology: permTopo, config: GraphKernelConfig(kind: kind))
                let expA = try model.explain(topology: topo, kernel: kA)
                let expB = try model.explain(topology: permTopo, kernel: kB)
                #expect(abs(expA.graphPrediction - expB.graphPrediction) < 1e-12)
                for u in 0 ..< topo.nodeCount {
                    let pu = perm[u]
                    #expect(abs(expA.nodePredictions[u] - expB.nodePredictions[pu]) < 1e-12)
                    #expect(abs(expA.nodeAttributions[u] - expB.nodeAttributions[pu]) < 1e-12)
                    for f in 0 ..< topo.featureDim {
                        #expect(abs(expA.nodeFeatureAttributions[u][f] - expB.nodeFeatureAttributions[pu][f]) < 1e-12)
                    }
                }
            }
        }
    }

    @Test("GraphSHAP-IQ recovers exact order-k interactions (Shapley, SII, k-SII, Faith-SHAP, Banzhaf) matching brute-force 2^n")
    func graphShapIQExactOrderKRecovery() throws {
        let topo = Self.makeSampleTopology(directed: false)
        let mpnn = try DeterministicMPNNGame(topology: topo, hops: 1, seed: 19)
        let bruteGame = BruteForceMPNNWrapper(game: mpnn)
        let total = 1 << bruteGame.featureCount
        var bruteObs: [CoalitionObservation] = []
        for bits in 0 ..< total {
            let mask = CoalitionMask.fromBitmask(UInt64(bits), featureCount: bruteGame.featureCount)
            let val = try bruteGame.evaluate(mask)
            let w = (bits == 0 || bits == total - 1) ? 0.0 : LogCombinatorics.shapleyKernelWeight(featureCount: bruteGame.featureCount, size: mask.count)
            bruteObs.append(CoalitionObservation(mask: mask, value: val, weight: w))
        }
        let cases: [(InteractionIndexKind, Int, CoalitionKernel)] = [
            (.shapley, 1, .shapley),
            (.sii, 2, .shapley),
            (.kSII, 2, .shapley),
            (.faithSHAP, 2, .shapley),
            (.faithSHAP, 3, .shapley),
            (.banzhaf, 2, .banzhaf(p: 0.35)),
        ]
        for (index, order, kernel) in cases {
            let iq = try GraphSHAPIQ.solve(game: mpnn, index: index, maxOrder: order, banzhafP: 0.35)
            #expect(iq.evaluationsUsed < iq.naiveEvaluations)
            if index == .shapley || index == .kSII || index == .faithSHAP {
                #expect(iq.explanation.efficiencyError < 1e-12)
            }
            let obsForKernel = bruteObs.map { obs in
                let w: Double
                switch kernel {
                case .shapley: w = obs.weight
                case .banzhaf(let p): w = Foundation.pow(p, Double(obs.mask.count)) * Foundation.pow(1.0 - p, Double(bruteGame.featureCount - obs.mask.count))
                }
                return CoalitionObservation(mask: obs.mask, value: obs.value, weight: w)
            }
            let polyCfg = PolySHAPConfig(frontier: .full(order: order), kernel: kernel, index: index, budget: total, paired: false, seed: 1)
            let exactPoly = try PolySHAPCore.solve(featureCount: bruteGame.featureCount, observations: obsForKernel, config: polyCfg, isExact: true)
            for entry in exactPoly.entries {
                let iqVal = iq.explanation.value(for: entry.subset)
                #expect(abs(iqVal - entry.value) < 1e-10, "Mismatch for \(index.rawValue) subset \(entry.subset.indices)")
            }
        }
    }

    @Test("GraphSHAP-IQ recovers exact 3rd-order Mobius synergy on custom message-passing game")
    func graphShapIQCustomThirdOrderSynergy() throws {
        let custom = CustomTwoHopSynergyGame()
        let iqFaith = try GraphSHAPIQ.solve(game: custom, index: .faithSHAP, maxOrder: 3)
        #expect(iqFaith.explanation.efficiencyError < 1e-12)
        #expect(abs(iqFaith.explanation.value(for: InteractionSubset([0, 1, 2])) - 3.0) < 1e-12)
        #expect(abs(iqFaith.explanation.value(for: InteractionSubset([0, 1])) - 2.0) < 1e-12)
        #expect(abs(iqFaith.explanation.value(for: InteractionSubset([1, 3])) - 1.5) < 1e-12)
        #expect(abs(iqFaith.explanation.value(for: InteractionSubset([2, 3])) - (-1.25)) < 1e-12)
        #expect(abs(iqFaith.explanation.value(for: InteractionSubset([3, 4])) - 2.25) < 1e-12)
        #expect(abs(iqFaith.explanation.value(for: InteractionSubset([0, 4]))) < 1e-12)
        #expect(iqFaith.evaluationsUsed == 32)
        #expect(iqFaith.naiveEvaluations == 5 * 32)
    }
}

extension GraphAdditive1200Tests {
    @Test("MLX GraphAdditive1200Engine matches BasaltCore GNAN and GraphSHAP-IQ within 1e-5")
    func mlxEngineParityAndComposeDAG() throws {
        let topo = Self.makeSampleTopology(directed: true)
        var req = GraphExplainRequest(topology: topo, method: .graphShapIQ)
        req.kernel = GraphKernelConfig(kind: .diffusion, time: 0.75)
        req.index = .kSII
        req.order = 2
        req.hops = 2
        let coreReport = try GraphExplain1200Core.explain(req)
        let mlxReport = try GraphAdditive1200Engine.explain(req)
        #expect(mlxReport.gnan.additivityError < 1e-5)
        #expect(abs(mlxReport.gnan.graphPrediction - coreReport.gnan.graphPrediction) < 1e-5)
        for u in 0 ..< topo.nodeCount {
            #expect(abs(mlxReport.gnan.nodeAttributions[u] - coreReport.gnan.nodeAttributions[u]) < 1e-5)
        }
        let coreEntries = try #require(coreReport.interactions?.allInteractions)
        let mlxEntries = try #require(mlxReport.interactions?.allInteractions)
        #expect(coreEntries.count == mlxEntries.count)
        for (c, m) in zip(coreEntries, mlxEntries) {
            #expect(c.subset == m.subset)
            #expect(abs(c.value - m.value) < 1e-5)
        }
        let s0 = GraphStepSpec(id: "fetch", type: .tool)
        var s1 = GraphStepSpec(id: "reason", type: .model)
        s1.needs = ["fetch"]
        var s2 = GraphStepSpec(id: "verify", type: .decide)
        s2.needs = ["reason"]
        let dag = ComposeGraphSpec(steps: [s0, s1, s2], output: "$verify")
        let dagReport = try GraphAdditive1200Engine.explainComposeGraph(dag, method: .graphShapIQ, order: 2, hops: 2)
        #expect(dagReport.nodeCount == 3 && dagReport.nodeLabels == ["fetch", "reason", "verify"])
        #expect(dagReport.gnan.additivityError < 1e-5)
        #expect((dagReport.interactions?.efficiencyError ?? 1.0) < 1e-5)
    }

    @Test("CLI, REST controller, and MCP surfaces validate inputs, enforce research gating, and execute")
    func cliRestAndMCPSurfaces() async throws {
        let topo = Self.makeSampleTopology(directed: false)
        let req = GraphExplainRequest(topology: topo, method: .graphShapIQ)
        let reqData = try JSONEncoder().encode(req)

        let tmpDir = FileManager.default.temporaryDirectory.appending(path: "graph1200-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let jsonFile = tmpDir.appending(path: "graph.json")
        let symlinkFile = tmpDir.appending(path: "graph-link.json")
        try reqData.write(to: jsonFile)
        try FileManager.default.createSymbolicLink(at: symlinkFile, withDestinationURL: jsonFile)

        let cliCmd = try XrayGraphCommand1200.parse([jsonFile.path, "--method", "graph_shap_iq", "--kernel", "ppr", "--index", "faith_shap", "--order", "2", "--hops", "1"])
        let parsedReq = try cliCmd.buildRequest()
        let cliReport = try GraphExplain1200Core.explain(parsedReq)
        #expect(GraphExplain1200Formatter.format(cliReport).contains("Graph Explainability"))

        let badSymlink = try XrayGraphCommand1200.parse([symlinkFile.path])
        #expect(throws: (any Error).self) { _ = try badSymlink.buildRequest() }

        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let disabledCtrl = XrayController(orchestrator: orchestrator, researchTools: false)
        let enabledCtrl = XrayController(orchestrator: orchestrator, researchTools: true)
        let router = Router(context: BasicRequestContext.self)
        router.post("/disabled/explain-graph", use: disabledCtrl.explainGraph1200)
        router.post("/v1/compose/explain-graph", use: enabledCtrl.explainGraph1200)
        let app = Application(router: router)
        try await app.test(.router) { client in
            try await client.execute(uri: "/disabled/explain-graph", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: reqData)) {
                #expect($0.status == .forbidden)
            }
            try await client.execute(uri: "/v1/compose/explain-graph", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: reqData)) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(GraphExplainReport.self, from: Data(res.body.readableBytesView))
                #expect(decoded.gnan.additivityError < 1e-12)
            }
            try await client.execute(uri: "/v1/compose/explain-graph", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: "{bad")) {
                #expect($0.status == .badRequest)
            }
        }

        let mcp = MCPServer(orchestrator: orchestrator).withResearchTools(true)
        let rawArgs = try #require(JSONSerialization.jsonObject(with: reqData) as? [String: Any])
        let mcpResult = try mcp.composeExplainGraph1200(rawArgs)
        let mcpText = try #require(mcpResult.content.first?["text"])
        let mcpReport = try JSONDecoder().decode(GraphExplainReport.self, from: Data(mcpText.utf8))
        #expect(mcpReport.nodeCount == topo.nodeCount && mcpReport.gnan.additivityError < 1e-12)
        #expect(throws: MCPFailure.self) { _ = try mcp.composeExplainGraph1200(["method": "gnan"]) }
        #expect(MCPToolCatalog.graphExplain1200ToolDefinition.name == "compose_explain_graph")
    }
}
