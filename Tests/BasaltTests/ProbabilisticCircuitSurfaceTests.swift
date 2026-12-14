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

@Suite("Adversarial DJ-14/DJ-15 rejection, REST/MCP security surfaces, CLI O_NOFOLLOW, and #228 TinyModel distiller E2E (#1181)")
struct CircuitAdversarialAndSurfaceTests {
    @Test("Validator rejects circuit cycles (including disconnected), causal cycles, non-smooth sums, and non-decomposable products")
    func validatorGraphAndStructureRejections() {
        let vX = CircuitVariableSpec(id: "x", domain: .categorical(cardinality: 2))
        let vY = CircuitVariableSpec(id: "y", domain: .categorical(cardinality: 2))

        let disconnectedCycle = ProbabilisticCircuitSpec(
            variables: [vX],
            nodes: [
                CircuitNodeSpec(id: "root", kind: .categoricalLeaf(variable: "x", probabilities: [0.5, 0.5])),
                CircuitNodeSpec(id: "c1", kind: .sum(children: ["c2"], weights: [1.0])),
                CircuitNodeSpec(id: "c2", kind: .sum(children: ["c1"], weights: [1.0])),
            ],
            root: "root"
        )
        #expect(throws: BasaltError.self) { _ = try CircuitValidator.validate(disconnectedCycle) }

        let causalCycle = ProbabilisticCircuitSpec(
            variables: [vX, vY],
            nodes: [
                CircuitNodeSpec(id: "lx", kind: .categoricalLeaf(variable: "x", probabilities: [0.5, 0.5])),
                CircuitNodeSpec(id: "ly", kind: .categoricalLeaf(variable: "y", probabilities: [0.5, 0.5])),
                CircuitNodeSpec(id: "root", kind: .product(children: ["lx", "ly"])),
            ],
            root: "root",
            causal: CausalCircuitOverlay(parents: ["x": ["y"], "y": ["x"]])
        )
        #expect(throws: BasaltError.self) { _ = try CircuitValidator.validate(causalCycle) }

        let nonSmooth = ProbabilisticCircuitSpec(
            variables: [vX, vY],
            nodes: [
                CircuitNodeSpec(id: "lx", kind: .categoricalLeaf(variable: "x", probabilities: [0.5, 0.5])),
                CircuitNodeSpec(id: "ly", kind: .categoricalLeaf(variable: "y", probabilities: [0.5, 0.5])),
                CircuitNodeSpec(id: "root", kind: .sum(children: ["lx", "ly"], weights: [0.5, 0.5])),
            ],
            root: "root"
        )
        #expect(throws: BasaltError.self) { _ = try CircuitValidator.validate(nonSmooth) }

        let nonDecomposable = ProbabilisticCircuitSpec(
            variables: [vX],
            nodes: [
                CircuitNodeSpec(id: "l1", kind: .categoricalLeaf(variable: "x", probabilities: [0.5, 0.5])),
                CircuitNodeSpec(id: "l2", kind: .categoricalLeaf(variable: "x", probabilities: [0.2, 0.8])),
                CircuitNodeSpec(id: "root", kind: .product(children: ["l1", "l2"])),
            ],
            root: "root"
        )
        #expect(throws: BasaltError.self) { _ = try CircuitValidator.validate(nonDecomposable) }
    }

    @Test("Validator rejects duplicate node IDs, negative/non-finite weights, and variance <= 0")
    func validatorNodeParameterRejections() {
        let vX = CircuitVariableSpec(id: "x", domain: .categorical(cardinality: 2))
        let vZ = CircuitVariableSpec(id: "z", domain: .continuous)

        let dupNodeID = ProbabilisticCircuitSpec(
            variables: [vX],
            nodes: [
                CircuitNodeSpec(id: "root", kind: .categoricalLeaf(variable: "x", probabilities: [0.5, 0.5])),
                CircuitNodeSpec(id: "root", kind: .categoricalLeaf(variable: "x", probabilities: [0.3, 0.7])),
            ],
            root: "root"
        )
        #expect(throws: BasaltError.self) { _ = try CircuitValidator.validate(dupNodeID) }

        let negWeight = ProbabilisticCircuitSpec(
            variables: [vX],
            nodes: [
                CircuitNodeSpec(id: "l1", kind: .categoricalLeaf(variable: "x", probabilities: [0.5, 0.5])),
                CircuitNodeSpec(id: "root", kind: .sum(children: ["l1"], weights: [-0.1])),
            ],
            root: "root"
        )
        #expect(throws: BasaltError.self) { _ = try CircuitValidator.validate(negWeight) }

        let nanWeight = ProbabilisticCircuitSpec(
            variables: [vX],
            nodes: [
                CircuitNodeSpec(id: "l1", kind: .categoricalLeaf(variable: "x", probabilities: [0.5, 0.5])),
                CircuitNodeSpec(id: "root", kind: .sum(children: ["l1"], weights: [.nan])),
            ],
            root: "root"
        )
        #expect(throws: BasaltError.self) { _ = try CircuitValidator.validate(nanWeight) }

        let badVariance = ProbabilisticCircuitSpec(
            variables: [vZ],
            nodes: [CircuitNodeSpec(id: "root", kind: .gaussianLeaf(variable: "z", mean: 0.0, variance: 0.0))],
            root: "root"
        )
        #expect(throws: BasaltError.self) { _ = try CircuitValidator.validate(badVariance) }
    }

    @Test("DJ-15 duplicate JSON keys, integer overflow, state/variable caps, and CLI O_NOFOLLOW symlink refusal")
    func duplicateKeysOverflowCapsAndSymlinkRefusal() throws {
        let dupCircuitJSON = Data(#"{"variables":[{"id":"x","domain":{"kind":"categorical","cardinality":2}}],"nodes":[{"id":"r","kind":{"kind":"categorical_leaf","variable":"x","probabilities":[0.5,0.5]}}],"root":"r","root":"r"}"#.utf8)
        #expect(throws: BasaltError.self) { _ = try ProbabilisticCircuitSpec.decodeAndValidate(from: dupCircuitJSON) }

        let dupKLJSON = Data(#"{"variables":[{"id":"x","cardinality":2}],"maxOrder":1,"maxOrder":2}"#.utf8)
        #expect(throws: BasaltError.self) { _ = try AdditiveEnergyKLCore.decodeAndDecompose(from: dupKLJSON) }

        let overflowReq = AdditiveKLDecompositionRequest(variables: [
            AdditiveVariableSpec(id: "a", cardinality: 1_000_000),
            AdditiveVariableSpec(id: "b", cardinality: 1_000_000),
            AdditiveVariableSpec(id: "c", cardinality: 1_000_000),
        ])
        #expect(throws: BasaltError.self) { _ = try AdditiveEnergyKLCore.decompose(overflowReq) }

        let tooManyVars = (0..<(AdditiveKLLimits.maxExactVariables + 1)).map {
            AdditiveVariableSpec(id: "v\($0)", cardinality: 2)
        }
        #expect(throws: BasaltError.self) {
            _ = try AdditiveEnergyKLCore.decompose(AdditiveKLDecompositionRequest(variables: tooManyVars))
        }

        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-circuit-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let realFile = tmpDir.appendingPathComponent("real.json")
        let linkFile = tmpDir.appendingPathComponent("link.json")
        try Data("{}".utf8).write(to: realFile)
        try FileManager.default.createSymbolicLink(at: linkFile, withDestinationURL: realFile)
        #expect(throws: BasaltError.self) { _ = try CircuitCLIHelper.loadCircuit(from: linkFile.path) }
    }
}

extension CircuitAdversarialAndSurfaceTests {
    @Test("REST /v1/xray/circuit and /v1/xray/kl-decompose enforce admin-only 403, --research-tools 403, 2 MiB 413, duplicate-key 400, and valid 200")
    func restSecurityBodyCapAndHappyPath() async throws {
        typealias Limit = JSONNestingLimitMiddleware<BasicRequestContext>
        #expect(Limit.bodyLimit(for: "/v1/xray/circuit") == 2 * 1024 * 1024)
        #expect(Limit.bodyLimit(for: "/v1/xray/kl-decompose") == 2 * 1024 * 1024)
        #expect(Limit.bodyLimit(for: "/api/v1/xray/circuit/") == 2 * 1024 * 1024)

        let vk = VirtualKey(key: "vk-circuit-test", id: "vk1", maxBudget: 0)
        let config = try ServerConfig(
            modelPath: "org/model", host: "127.0.0.1", apiKey: "master-circuit-secret",
            access: .init(rateLimitPerMinute: 120, rateBurst: 60, virtualKeys: [vk])
        )
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let appDisabled = Application(router: RESTServer(orchestrator: orchestrator, config: config).withResearchTools(false).makeRouter())
        let appEnabled = Application(router: RESTServer(orchestrator: orchestrator, config: config).withResearchTools(true).makeRouter())

        let vkHeaders: HTTPFields = [.authorization: "Bearer vk-circuit-test", .contentType: "application/json"]
        let masterHeaders: HTTPFields = [.authorization: "Bearer master-circuit-secret", .contentType: "application/json"]
        let validKL = ByteBuffer(string: #"{"variables":[{"id":"x","cardinality":2}],"targetProbabilities":[0.25,0.75],"maxOrder":1}"#)

        try await appDisabled.test(.router) { client in
            try await client.execute(uri: "/v1/xray/circuit", method: .post, headers: masterHeaders, body: ByteBuffer(string: "{}")) { res in
                #expect(res.status == .forbidden)
            }
            try await client.execute(uri: "/v1/xray/kl-decompose", method: .post, headers: masterHeaders, body: validKL) { res in
                #expect(res.status == .forbidden)
            }
        }
        try await Self.verifyEnabledCircuitRESTEndpoints(
            app: appEnabled, vkHeaders: vkHeaders, masterHeaders: masterHeaders, validKL: validKL
        )
    }

    private static func verifyEnabledCircuitRESTEndpoints(
        app: Application<RouterResponder<BasicRequestContext>>,
        vkHeaders: HTTPFields,
        masterHeaders: HTTPFields,
        validKL: ByteBuffer
    ) async throws {
        try await app.test(.router) { client in
            for path in ["/v1/xray/circuit", "/v1/xray/kl-decompose", "/api/v1/xray/circuit", "/api/v1/xray/kl-decompose"] {
                try await client.execute(uri: path, method: .post, headers: vkHeaders, body: validKL) { res in
                    #expect(res.status == .forbidden, "\(path) must block virtual key")
                }
            }
            let oversized = ByteBuffer(repeating: UInt8(ascii: " "), count: 2 * 1024 * 1024 + 64)
            try await client.execute(uri: "/v1/xray/circuit", method: .post, headers: masterHeaders, body: oversized) { res in
                #expect(res.status == .contentTooLarge)
            }
            let dupBody = ByteBuffer(string: #"{"variables":[{"id":"x","cardinality":2}],"maxOrder":1,"maxOrder":1}"#)
            try await client.execute(uri: "/v1/xray/kl-decompose", method: .post, headers: masterHeaders, body: dupBody) { res in
                #expect(res.status == .badRequest)
            }
            try await client.execute(uri: "/v1/xray/kl-decompose", method: .post, headers: masterHeaders, body: validKL) { res in
                #expect(res.status == .ok)
                let report = try JSONDecoder().decode(AdditiveKLDecompositionReport.self, from: Data(res.body.readableBytesView))
                #expect(report.stateCount == 2 && report.telescopingResidual < 1e-12)
            }
            let circuitReq = CircuitInferRequest(
                circuit: ProbabilisticCircuitSpec(
                    variables: [CircuitVariableSpec(id: "x", domain: .categorical(cardinality: 2))],
                    nodes: [CircuitNodeSpec(id: "r", kind: .categoricalLeaf(variable: "x", probabilities: [0.2, 0.8]))],
                    root: "r"
                ),
                operation: .marginal,
                evidence: ["x": .discrete(1)]
            )
            try await client.execute(uri: "/v1/xray/circuit", method: .post, headers: masterHeaders, body: ByteBuffer(bytes: try JSONEncoder().encode(circuitReq))) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(CircuitInferResponse.self, from: Data(res.body.readableBytesView))
                #expect(abs(decoded.probability - 0.8) < 1e-12)
            }
        }
    }

    @Test("MCP circuit_infer and kl_decompose gate behind --research-tools and execute exact inference")
    func mcpToolGatingAndExecution() async throws {
        let engine = ScriptedResearchEngine([])
        let capturer = OutputCapturer()
        let disabledServer = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { capturer.capture($0) }
        await disabledServer.dispatch(#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"circuit_infer","arguments":{}}}"#)
        await disabledServer.dispatch(#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"kl_decompose","arguments":{}}}"#)
        #expect(capturer.lines[0].contains("-32601"))
        #expect(capturer.lines[1].contains("-32601"))

        let okCapturer = OutputCapturer()
        let enabledServer = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { okCapturer.capture($0) }
            .withResearchTools(true)
        await enabledServer.dispatch(#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"kl_decompose","arguments":{"variables":[{"id":"a","cardinality":2},{"id":"b","cardinality":2}],"targetProbabilities":[0.4,0.1,0.1,0.4],"maxOrder":2}}}"#)
        await enabledServer.dispatch(#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"circuit_infer","arguments":{"circuit":{"variables":[{"id":"x","domain":{"kind":"categorical","cardinality":2}}],"nodes":[{"id":"r","kind":{"kind":"categorical_leaf","variable":"x","probabilities":[0.3,0.7]}}],"root":"r"},"operation":"mpe"}}}"#)
        #expect(okCapturer.lines[0].contains("\"result\"") && !okCapturer.lines[0].contains("\"error\""))
        #expect(okCapturer.lines[1].contains("\"result\"") && !okCapturer.lines[1].contains("\"error\""))
    }

    @Test("#228 TinyModel.make(.qwen3) real-weight AdditiveEBMDistiller E2E produces finite simplex and exact KL decomposition")
    func tinyModelQwen3DistillerE2E() throws {
        let model = try TinyModel.make(.qwen3)
        let tokenBatches: [[Int]] = [
            [1, 5, 12, 24],
            [2, 9, 17, 31],
            [3, 14, 28, 42],
            [4, 21, 35, 63],
        ]
        let concepts: [ResolvedConceptProbe] = [
            ResolvedConceptProbe(id: "c0", positiveIDs: [10, 11], negativeIDs: [12, 13]),
            ResolvedConceptProbe(id: "c1", positiveIDs: [20, 21], negativeIDs: [22, 23]),
            ResolvedConceptProbe(id: "c2", positiveIDs: [30, 31], negativeIDs: [32, 33]),
        ]
        let report = try AdditiveEBMDistiller.distill(
            model: model,
            tokenBatches: tokenBatches,
            concepts: concepts,
            options: AdditiveEBMDistillOptions(temperature: 1.0, maxOrder: 3, smoothing: 1e-4)
        )
        #expect(report.promptCount == 4)
        #expect(report.conceptProbabilities.count == 4)
        for row in report.conceptProbabilities {
            #expect(row.count == 3)
            for p in row {
                #expect(p.isFinite && p >= 0.0 && p <= 1.0)
            }
        }
        let sumJoint = report.jointProbabilities.reduce(0.0, +)
        #expect(abs(sumJoint - 1.0) < 1e-12)
        #expect(report.decomposition.stateCount == 8)
        #expect(report.decomposition.telescopingResidual < 1e-12)
        for level in report.decomposition.levels {
            #expect(level.pythagoreanResidual < 1e-9)
        }
    }
}
