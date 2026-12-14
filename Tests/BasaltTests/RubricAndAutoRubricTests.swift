import ArgumentParser
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import Synchronization
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private struct StubRubricSandboxDriver: ContainerRuntimeDriving {
    let exitCode: Int32
    let onRun: @Sendable (ContainerLaunchSpec) -> Void

    func probe(requested: ContainerRuntimeKind) async -> [ContainerRuntimeProbeResult] { [] }

    func login(
        registry: String,
        username: String,
        token: String,
        runtime: ContainerRuntimeKind
    ) async throws -> ContainerRuntimeKind { .appleContainer }

    func run(
        spec: ContainerLaunchSpec,
        environment: [String: String],
        runtime: ContainerRuntimeKind
    ) async throws -> ContainerExecutionResult {
        onRun(spec)
        return ContainerExecutionResult(exitCode: exitCode, stdout: "", stderr: "", runtime: .appleContainer)
    }

    func stop(name: String, runtime: ContainerRuntimeKind) async {}
}

@Suite("Rubric schema validation, deterministic evaluators, calibrated judge logits, and GDPO anti-dominance (#1177)")
struct RubricSchemaAndEvaluatorTests {
    @Test("All deterministic rubric criterion types score accurately and compose additively into RLVRScore channels")
    func deterministicCriterionTypesAndAdditiveComposition() async throws {
        let digest = String(repeating: "c", count: 64)
        let image = "python:3.12-slim@sha256:\(digest)"
        let schema = #"{"type":"object","required":["answer","unit"],"properties":{"answer":{"type":"number","minimum":0},"unit":{"type":"string","enum":["kg","g"]}},"additionalProperties":false}"#
        let rubric = RubricDefinition(
            name: "full-deterministic",
            passThreshold: 0.75,
            criteria: [
                RubricCriterion(id: "re_tag", weight: 1.0, spec: .regex(pattern: #"<answer>.*</answer>"#, caseSensitive: true, extractAnswer: false)),
                RubricCriterion(id: "json_ok", weight: 2.0, spec: .jsonSchema(schema: schema, strict: false, extractAnswer: true)),
                RubricCriterion(id: "has_terms", weight: 1.0, spec: .containsAll(terms: ["answer", "kg"], caseSensitive: false)),
                RubricCriterion(id: "no_bad", weight: 1.0, spec: .forbids(terms: ["cannot", "error"], caseSensitive: false)),
                RubricCriterion(id: "len_ok", weight: 0.5, spec: .lengthRange(minChars: 10, maxChars: 200, minWords: 1, maxWords: 30)),
                RubricCriterion(id: "num_tol", weight: 1.5, spec: .numericTolerance(expected: 42.0, tolerance: 0.05, relative: false)),
                RubricCriterion(id: "math_eq", weight: 1.0, spec: .math(expected: "0.5", numericTolerance: 1e-6)),
                RubricCriterion(id: "code_ok", weight: 2.0, spec: .code(image: image, timeoutSeconds: 5, tests: "assert True")),
            ]
        )
        try rubric.validate()

        let captured = Mutex<[ContainerLaunchSpec]>([])
        let driver = StubRubricSandboxDriver(exitCode: 0) { spec in captured.withLock { $0.append(spec) } }
        let evaluator = RubricEvaluator(rubric: rubric, codeDriver: driver, allowCodeSandbox: true)

        let goodJSON = "<answer>{\"answer\": 42.02, \"unit\": \"kg\"}</answer>"
        let jsonTask = RLVRTask(prompt: "Return weight", answer: "42")
        let goodRes = await evaluator.evaluate(task: jsonTask, response: goodJSON)
        #expect(goodRes.criteria.count == 8)
        #expect(goodRes.rlvrScore.channels.map(\.name) == ["re_tag", "json_ok", "has_terms", "no_bad", "len_ok", "num_tol", "math_eq", "code_ok"])
        #expect(goodRes.criteria[0].score == 1.0)
        #expect(goodRes.criteria[1].score == 1.0)
        #expect(goodRes.criteria[2].score == 1.0)
        #expect(goodRes.criteria[3].score == 1.0)
        #expect(goodRes.criteria[4].score == 1.0)
        #expect(goodRes.criteria[5].score == 1.0)
        #expect(goodRes.criteria[6].score == 0.0)
        #expect(goodRes.criteria[7].score == 1.0)
        #expect(abs(goodRes.rlvrScore.scalar - 9.0) < 1e-4)
        #expect(abs(goodRes.normalizedScore - 0.9) < 1e-6)
        #expect(goodRes.rlvrScore.passed)
        #expect(captured.withLock { $0.first?.network == ContainerNetworkPolicy.none })

        let mathRubric = RubricDefinition(criteria: [
            RubricCriterion(id: "math_half", weight: 2.0, spec: .math(expected: nil, numericTolerance: 1e-6)),
            RubricCriterion(id: "rel_tol", weight: 1.0, spec: .numericTolerance(expected: 100.0, tolerance: 0.02, relative: true)),
        ])
        let mathEval = RubricEvaluator(rubric: mathRubric)
        let halfRes = mathEval.evaluateSync(task: RLVRTask(prompt: "half", answer: "0.5"), response: "\\boxed{\\frac{1}{2}}")
        #expect(halfRes.criteria[0].score == 1.0 && halfRes.criteria[1].score == 0.0)
        let relRes = mathEval.evaluateSync(task: RLVRTask(prompt: "rel", answer: "100"), response: "101.5")
        #expect(relRes.criteria[1].score == 1.0)
        let forbiddenRes = mathEval.evaluateSync(task: RLVRTask(prompt: "x", answer: "1"), response: "error")
        #expect(forbiddenRes.rlvrScore.scalar == 0.0 && !forbiddenRes.rlvrScore.passed)
    }

    @Test("Schema validation refuses negative/non-finite weights, invalid regex, bad JSON schemas, duplicate IDs, and unpinned code images")
    func invalidSchemaRefusals() throws {
        let badRubrics: [RubricDefinition] = [
            RubricDefinition(criteria: []),
            RubricDefinition(schemaVersion: 2, criteria: [RubricCriterion(id: "a", weight: 1, spec: .forbids(terms: ["x"]))]),
            RubricDefinition(passThreshold: 1.5, criteria: [RubricCriterion(id: "a", weight: 1, spec: .forbids(terms: ["x"]))]),
            RubricDefinition(criteria: [RubricCriterion(id: "dup", weight: 1, spec: .forbids(terms: ["x"])), RubricCriterion(id: "dup", weight: 1, spec: .forbids(terms: ["y"]))]),
            RubricDefinition(criteria: [RubricCriterion(id: "neg", weight: -0.1, spec: .forbids(terms: ["x"]))]),
            RubricDefinition(criteria: [RubricCriterion(id: "nan_w", weight: .nan, spec: .forbids(terms: ["x"]))]),
            RubricDefinition(criteria: [RubricCriterion(id: "inf_w", weight: .infinity, spec: .forbids(terms: ["x"]))]),
            RubricDefinition(criteria: [RubricCriterion(id: "bad_re", weight: 1, spec: .regex(pattern: "[unclosed"))]),
            RubricDefinition(criteria: [RubricCriterion(id: "bad_json", weight: 1, spec: .jsonSchema(schema: "{not json"))]),
            RubricDefinition(criteria: [RubricCriterion(id: "bad_strict", weight: 1, spec: .jsonSchema(schema: #"{"unknownKeyword":true}"#, strict: true))]),
            RubricDefinition(criteria: [RubricCriterion(id: "bad_terms", weight: 1, spec: .containsAll(terms: []))]),
            RubricDefinition(criteria: [RubricCriterion(id: "bad_len", weight: 1, spec: .lengthRange(minChars: 50, maxChars: 10))]),
            RubricDefinition(criteria: [RubricCriterion(id: "bad_tol", weight: 1, spec: .numericTolerance(expected: 1, tolerance: -1))]),
            RubricDefinition(criteria: [RubricCriterion(id: "bad_img", weight: 1, spec: .code(image: "python:3.12"))]),
            RubricDefinition(criteria: [RubricCriterion(id: "bad_judge", weight: 1, spec: .llmJudge(question: "ok?", yesToken: "yes", noToken: "yes"))]),
        ]
        for candidate in badRubrics {
            #expect(throws: BasaltError.self) { try candidate.validate() }
        }
        #expect(throws: BasaltError.self) {
            _ = try RubricDefinition.decodeAndValidate(from: Data(#"{"criteria":[{"id":"a","weight":1,"kind":"unknown_kind"}]}"#.utf8))
        }
        let inlineSchemaJSON = Data(#"{"name":"inline","criteria":[{"id":"obj","weight":1.0,"kind":"json_schema","schema":{"type":"object","required":["x"]}}]}"#.utf8)
        let decoded = try RubricDefinition.decodeAndValidate(from: inlineSchemaJSON)
        #expect(decoded.criteria.count == 1)
    }

    @Test("Calibrated LLM judge yes/no probability handles NaN, +/-Inf, equal logits, and extreme differences in [0, 1]")
    func calibratedJudgeLogitEdgeCases() {
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: .nan, noLogit: 1.0) == 0.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: 1.0, noLogit: .nan) == 0.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: .nan, noLogit: .nan) == 0.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: -.infinity, noLogit: -.infinity) == 0.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: .infinity, noLogit: .infinity) == 0.5)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: .infinity, noLogit: 2.0) == 1.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: 2.0, noLogit: -.infinity) == 1.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: -.infinity, noLogit: 2.0) == 0.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: 2.0, noLogit: .infinity) == 0.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: 0.0, noLogit: 0.0) == 0.5)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: -7.5, noLogit: -7.5) == 0.5)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: 500.0, noLogit: -500.0) == 1.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: -500.0, noLogit: 500.0) == 0.0)
        let logTwo = RubricEvaluator.calibratedYesProbability(yesLogit: log(3.0), noLogit: 0.0)
        #expect(abs(logTwo - 0.75) < 1e-12)

        let rubric = RubricDefinition(criteria: [
            RubricCriterion(id: "judge", weight: 2.0, spec: .llmJudge(question: "Is it helpful?"))
        ])
        let evaluator = RubricEvaluator(rubric: rubric) { _, response, _ in
            response == "good" ? RubricJudgeLogits(yes: 4.0, no: 0.0) : RubricJudgeLogits(yes: 0.0, no: 4.0)
        }
        let good = evaluator.scoreSync(task: RLVRTask(prompt: "p", answer: "a"), response: "good")
        let bad = evaluator.scoreSync(task: RLVRTask(prompt: "p", answer: "a"), response: "bad")
        #expect(good.passed && !bad.passed && good.scalar > 1.9 && bad.scalar < 0.1)
    }

    @Test("GDPO normalization prevents a large-weight saturated formatting channel from drowning out sparse correctness")
    func gdpoAntiDominanceProperty() {
        let rubric = RubricDefinition(criteria: [
            RubricCriterion(id: "format_len", weight: 100.0, spec: .lengthRange(minChars: 2, maxChars: 100)),
            RubricCriterion(id: "correctness", weight: 1.0, spec: .numericTolerance(expected: 7.0, tolerance: 1e-6)),
        ])
        let evaluator = RubricEvaluator(rubric: rubric)
        let task = RLVRTask(prompt: "3 + 4?", answer: "7")
        let responses = ["7.0", "0.0", "1.0", "2.0"]
        let scores = responses.map { evaluator.scoreSync(task: task, response: $0) }
        #expect(scores.allSatisfy { $0.channels[0].value == 1.0 && $0.channels[0].weight == 100.0 })
        #expect(scores[0].channels[1].value == 1.0 && scores[1].channels[1].value == 0.0)

        let gdpoOut = RLVRAdvantageMath.compute(
            estimator: .gdpo,
            scores: scores,
            lengths: [4, 4, 4, 4],
            overlongMax: 16,
            overlongCache: 0
        )
        #expect(gdpoOut.advantages[0] > 1.7 && gdpoOut.advantages[1] < -0.5)
        #expect(abs(gdpoOut.advantages.reduce(0, +)) < 1e-5)

        let denseVsSparse = RLVRAdvantageMath.gdpo(
            channelMatrix: [
                [100.0, 0.0, 100.0, 0.0],
                [0.0, 1.0, 1.0, 0.0],
            ],
            weights: [1.0, 1.0]
        )
        let scalarDominated = GRPOAdvantage.normalize(rewards: [100.0, 1.0, 101.0, 0.0])
        #expect(scalarDominated[0] > 0.9 && scalarDominated[1] < -0.9)
        #expect(abs(denseVsSparse[0] - denseVsSparse[1]) < 1e-5)
        #expect(denseVsSparse[2] > denseVsSparse[0] && denseVsSparse[0] > denseVsSparse[3])
    }
}

@Suite("Auto-Rubric synthesis, drift recalibration, and CLI/REST/MCP parity (#1177)")
struct AutoRubricAndParityTests {
    @Test("AutoRubricCore synthesizes verifiable criteria and ridge logistic recalibration corrects drifted weights")
    func synthesizeAndRecalibrate() throws {
        let pairs = [
            PreferencePair(
                prompt: "Return JSON answer for 2+2",
                chosen: "<think>2+2=4</think><answer>{\"answer\":4}</answer>",
                rejected: "I cannot answer that as an AI."
            ),
            PreferencePair(
                prompt: "Return JSON answer for 3+5",
                chosen: "<think>3+5=8</think><answer>{\"answer\":8}</answer>",
                rejected: "As an AI, I cannot help with that request."
            ),
            PreferencePair(
                prompt: "Return JSON answer for 5+5",
                chosen: "<think>5+5=10</think><answer>{\"answer\":10}</answer>",
                rejected: "Sorry, I cannot compute this."
            ),
        ]
        let failures = [
            RubricFailureTrace(prompt: "Compute 1/2", response: "0.25", expectedAnswer: "0.5", failureReason: "wrong math"),
        ]
        let synthesized = try AutoRubricCore.synthesize(pairs: pairs, failures: failures, name: "math-json")
        #expect(synthesized.criteria.contains { $0.kind == .regex })
        #expect(synthesized.criteria.contains { $0.kind == .forbids })
        #expect(synthesized.criteria.contains { $0.kind == .math })
        let initialStats = AutoRubricCore.scorePairMargins(rubric: synthesized, pairs: pairs)
        #expect(initialStats.accuracy == 1.0 && initialStats.meanMargin > 0)

        let driftedRubric = RubricDefinition(
            name: "drifted",
            criteria: [
                RubricCriterion(id: "verbose_bias", weight: 10.0, spec: .lengthRange(minChars: 1, maxChars: 12)),
                RubricCriterion(id: "has_tags", weight: 0.05, spec: .regex(pattern: "<answer>")),
                RubricCriterion(id: "no_refusal", weight: 0.05, spec: .forbids(terms: ["cannot", "as an ai"], caseSensitive: false)),
            ]
        )
        let driftPairs = [
            PreferencePair(prompt: "p1", chosen: "<answer>The exact answer is 42.</answer>", rejected: "I cannot."),
            PreferencePair(prompt: "p2", chosen: "<answer>The exact answer is 99.</answer>", rejected: "As an AI."),
        ]
        let report = try AutoRubricCore.recalibrate(
            rubric: driftedRubric,
            pairs: driftPairs,
            options: RubricCalibrationOptions(regularization: 0.02, steps: 300)
        )
        #expect(report.accuracyBefore == 0.0 && report.accuracyAfter == 1.0)
        #expect(report.meanMarginBefore < 0 && report.meanMarginAfter > 0)
        #expect((report.weightsAfter["verbose_bias"] ?? 10) < (report.weightsBefore["verbose_bias"] ?? 10))
        #expect((report.weightsAfter["has_tags"] ?? 0) > (report.weightsBefore["has_tags"] ?? 0))
    }

    @Test("CLI parses --grpo-verifier rubric --grpo-rubric, models rubric generate --recalibrate, and models quality --rubric")
    func cliParsingAndRubricGenerate() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "rubric-cli-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)

        let pairsURL = scratch.appending(component: "pairs.jsonl")
        let rubricURL = scratch.appending(component: "rubric.json")
        let pairsJSONL = """
        {"prompt":"p1","chosen":"<think>ok</think><answer>42</answer>","rejected":"I cannot answer."}
        {"prompt":"p2","chosen":"<think>ok</think><answer>17</answer>","rejected":"As an AI I cannot."}
        """
        try Data(pairsJSONL.utf8).write(to: pairsURL)

        var genCmd = try ModelsRubricCommand.parseAsRoot([
            "generate", "--pairs", pairsURL.path, "--out", rubricURL.path, "--recalibrate", "--name", "cli-rubric",
        ]) as! RubricGenerateSubcommand
        try await genCmd.run()
        let saved = try RubricDefinition.load(from: rubricURL.path)
        #expect(saved.name == "cli-rubric" && !saved.criteria.isEmpty)

        var valCmd = try ModelsRubricCommand.parseAsRoot(["validate", rubricURL.path]) as! RubricValidateSubcommand
        try await valCmd.run()

        let scoreInputURL = scratch.appending(component: "score.jsonl")
        try Data("{\"prompt\":\"p1\",\"response\":\"<think>ok</think><answer>42</answer>\"}\n".utf8).write(to: scoreInputURL)
        var scoreCmd = try ModelsRubricCommand.parseAsRoot([
            "score", "--rubric", rubricURL.path, "--input", scoreInputURL.path, "--json",
        ]) as! RubricScoreSubcommand
        try await scoreCmd.run()

        let trainCmd = try TrainSubcommand.parse([
            "org/model", "--dapo", "--grpo-verifier", "rubric", "--grpo-rubric", rubricURL.path, "--grpo-advantage", "gdpo",
        ])
        let cfg = trainCmd.buildGRPOConfig(method: nil, effectiveLR: 1e-4)
        #expect(cfg.verifier == .rubric && cfg.rubricPath == rubricURL.path && cfg.rubric?.name == "cli-rubric")
        let scorers = try trainCmd.grpoOptions.makeScorers(tasks: [RLVRTask(prompt: "p", answer: "42")])
        #expect(scorers.async == nil)

        let qualityCmd = try QualitySubcommand.parse(["org/model", "--reference", "ref.jsonl", "--rubric", rubricURL.path])
        #expect(qualityCmd.rubric == rubricURL.path)

        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["org/model", "--grpo", "--grpo-verifier", "rubric"])
        }
        #expect(throws: (any Error).self) {
            _ = try QualitySubcommand.parse(["org/model", "--reference", "ref.jsonl", "--rubric", scratch.appending(component: "missing.json").path])
        }
    }

    @Test("REST /v1/models/rubric/{validate,score,generate} and MCP rubric_{validate,score,generate} achieve full parity")
    func restAndMcpRubricParity() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let serverConfig = try ServerConfig(
            modelPath: "tiny-qwen3",
            apiKey: "admin-key",
            access: .init(virtualKeys: [VirtualKey(key: "tenant-key", id: "tenant")])
        )
        let app = Application(router: RESTServer(orchestrator: orchestrator, config: serverConfig).makeRouter())
        let rubricJSON = #"{"name":"rest-rubric","passThreshold":0.5,"criteria":[{"id":"has_ok","weight":1.0,"kind":"contains_all","terms":["ok"]},{"id":"judge","weight":1.0,"kind":"llm_judge","question":"Is it good?"}]}"#

        try await app.test(.router) { client in
            let authHeader: HTTPFields = [.contentType: "application/json", .authorization: "Bearer admin-key"]
            let tenantHeader: HTTPFields = [.contentType: "application/json", .authorization: "Bearer tenant-key"]

            try await client.execute(uri: "/v1/models/rubric/validate", method: .post, headers: tenantHeader, body: ByteBuffer(string: rubricJSON)) {
                #expect($0.status == .forbidden)
            }
            try await client.execute(uri: "/v1/models/rubric/validate", method: .post, headers: authHeader, body: ByteBuffer(string: rubricJSON)) {
                #expect($0.status == .ok)
                let text = String(buffer: $0.body)
                #expect(text.contains("\"valid\":true") && text.contains("rest-rubric"))
            }
            try await client.execute(uri: "/v1/models/rubric/validate", method: .post, headers: authHeader, body: ByteBuffer(string: #"{"criteria":[{"id":"x","weight":-1,"kind":"forbids","terms":["a"]}]}"#)) {
                #expect($0.status == .badRequest)
            }

            let scoreBody = """
            {"rubric":\(rubricJSON),"prompt":"say ok","response":"all ok","judgeLogits":{"judge":{"yes":4.0,"no":0.0}}}
            """
            try await client.execute(uri: "/v1/models/rubric/score", method: .post, headers: authHeader, body: ByteBuffer(string: scoreBody)) {
                #expect($0.status == .ok)
                let decoded = try JSONDecoder().decode(RubricEvaluationResult.self, from: Data(buffer: $0.body))
                #expect(decoded.rlvrScore.passed && decoded.criteria.count == 2 && decoded.criteria[1].score > 0.95)
            }

            let genBody = """
            {"pairs":[{"prompt":"p1","chosen":"<think>a</think><answer>ok</answer>","rejected":"I cannot."}],"recalibrate":true,"name":"rest-gen"}
            """
            try await client.execute(uri: "/v1/models/rubric/generate", method: .post, headers: authHeader, body: ByteBuffer(string: genBody)) {
                #expect($0.status == .ok)
                let decoded = try JSONDecoder().decode(RubricCalibrationReport.self, from: Data(buffer: $0.body))
                #expect(decoded.rubric.name == "rest-gen" && decoded.accuracyAfter == 1.0 && decoded.meanMarginAfter > 0)
            }
        }

        let capturer = RubricMCPCapturer()
        let mcp = MCPServer(orchestrator: orchestrator) { capturer.capture($0) }
        await mcp.dispatch(#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
        await mcp.dispatch(#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"rubric_validate","arguments":{"rubricJSON":\#(String(decoding: try JSONEncoder().encode(rubricJSON), as: UTF8.self))}}}"#)
        await mcp.dispatch(#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"rubric_score","arguments":{"rubric":\#(rubricJSON),"prompt":"p","response":"all ok","judgeLogits":{"judge":{"yes":3.0,"no":0.0}}}}}"#)
        await mcp.dispatch(#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"rubric_generate","arguments":{"pairs":[{"prompt":"p1","chosen":"<think>a</think><answer>ok</answer>","rejected":"I cannot."}],"recalibrate":true,"name":"mcp-gen"}}}"#)

        let lines = capturer.lines
        #expect(lines.count == 4)
        #expect(lines[0].contains("rubric_validate") && lines[0].contains("rubric_score") && lines[0].contains("rubric_generate"))
        #expect(lines[1].contains("rest-rubric") && !lines[1].contains("\"error\""))
        #expect(lines[2].contains("has_ok") && !lines[2].contains("\"error\""))
        #expect(lines[3].contains("mcp-gen") && !lines[3].contains("\"error\""))
    }
}

@Suite("Rubric GRPO+GDPO and OfflineDPO integration on TinyModel Qwen3 (#1177, #228)", .serialized)
struct RubricTinyModelIntegrationTests {
    @Test("GRPOTrainer.trainRLVR with RLVRVerifierKind.rubric and GDPO updates adapter and restores base weights")
    func grpoRubricWithGDPOAndJudge() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "rubric-grpo-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let outDir = scratch.appending(component: "rubric-adapter")

        let container = try TinyModel.container(.qwen3)
        let rubric = RubricDefinition(
            name: "qwen3-grpo-rubric",
            passThreshold: 0.5,
            criteria: [
                RubricCriterion(id: "non_empty", weight: 1.0, spec: .lengthRange(minChars: 1, maxChars: 200)),
                RubricCriterion(id: "judge_pref", weight: 1.0, spec: .llmJudge(question: "Is the continuation coherent?")),
            ]
        )
        var config = GRPOConfig.dapo(groupSize: 4, rounds: 1, maxTokens: 6, learningRate: 1e-3, overlongCacheLength: 2, seed: 1177)
        config.advantageEstimator = .gdpo
        config.verifier = .rubric
        config.rubric = rubric
        config.rank = 4
        config.layers = [2, 3]
        config.gate = GateRequest(heldOut: ["Hello."], maxKL: 50.0, maxPerplexityRise: 50.0)
        try config.validate(prefix: "grpo")
        let tasks = [
            RLVRTask(prompt: "Explain 1+1", answer: "2"),
            RLVRTask(prompt: "Explain 2+2", answer: "4"),
        ]
        let report = try await container.performEvaluating(nonSendable: ()) { [config] context, _ in
            try GRPOTrainer.trainRLVR(tasks: tasks, config: config, directory: outDir, family: nil, context: context)
        }
        let grpoFinite = report.losses.allSatisfy { $0.isFinite }
        #expect(grpoFinite)
        try LoRAContainer.from(directory: outDir).load(into: try TinyModel.make(.qwen3))
    }

    @Test("OfflineDPOTrainer filters inverted preference pairs using rubric and reports rubric margin metrics")
    func offlineDPORubricFiltering() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "rubric-dpo-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let outDir = scratch.appending(component: "dpo-rubric-adapter")

        let rubric = RubricDefinition(
            name: "dpo-filter",
            criteria: [
                RubricCriterion(id: "must_ok", weight: 1.0, spec: .containsAll(terms: ["valid"])),
                RubricCriterion(id: "no_bad", weight: 1.0, spec: .forbids(terms: ["bad"])),
            ]
        )
        let pairs = [
            PreferencePair(prompt: "p1", chosen: "valid good output", rejected: "bad broken output"),
            PreferencePair(prompt: "p2", chosen: "bad inverted output", rejected: "valid clean output"),
        ]
        let summary = AutoRubricSynthesizer.filterAndScorePairsSync(pairs, rubric: rubric, minMargin: 0.1)
        #expect(summary.kept.count == 1 && summary.filteredCount == 1 && summary.kept[0].prompt == "p1")

        let container = try TinyModel.container(.qwen3)
        var config = OfflineDPOConfig(pairsPath: "inline", beta: 0.1, iterations: 2, learningRate: 1e-3, batchSize: 1, maxSeqLen: 32)
        config.rank = 4
        config.layers = [2, 3]
        config.rubric = rubric
        config.minRubricMargin = 0.1
        try config.validate(prefix: "dpo")
        let report = try await container.performEvaluating(nonSendable: ()) { [config] context, _ in
            try OfflineDPOTrainer.train(pairs: pairs, config: config, directory: outDir, family: nil, context: context)
        }
        #expect(report.rubricFilteredPairs == 1)
        #expect((report.rubricMeanMargin ?? -1) == 0.0)
        let dpoFinite = report.losses.allSatisfy { $0.isFinite }
        #expect(dpoFinite)
    }

    @Test("MLXInferenceEngine.evaluateRubric produces QualityRubricReport alongside QualityReport on TinyModel Qwen3")
    func qualityRubricComplianceReporting() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let rubric = RubricDefinition(
            name: "quality-rubric",
            passThreshold: 0.5,
            criteria: [
                RubricCriterion(id: "non_empty", weight: 1.0, spec: .lengthRange(minChars: 1, maxChars: 1000)),
                RubricCriterion(id: "no_forbidden", weight: 1.0, spec: .forbids(terms: ["__never_appears__"])),
            ]
        )
        let row = QualityReferenceRow(
            id: "chat-00",
            model: "tiny/qwen3",
            revision: "main",
            tokenizerSha: "ab",
            category: "chat",
            promptTokens: [1, 2, 3],
            continuationTokens: [4, 5],
            topkIds: [[4, 6], [5, 6]],
            topkLogprobs: [[-0.1, -2.5], [-0.1, -2.5]],
            tokenLogprob: [-0.1, -0.1]
        )
        let compliance = try await engine.evaluateRubric(rubric, rows: [row], maxTokens: 4)
        #expect(compliance.prompts == 1 && compliance.criteria.count == 2)
        #expect(compliance.table.contains("quality-rubric") && compliance.table.contains("non_empty"))
        var qualityReport = QualityReport(
            pack: "tiny-qwen3",
            reference: row,
            meta: nil,
            kvBits: nil,
            tokenizerCheck: "sha256 match",
            scorer: QualityScorer()
        )
        qualityReport.rubricCompliance = compliance
        let encoded = try JSONEncoder().encode(qualityReport)
        let decoded = try JSONDecoder().decode(QualityReport.self, from: encoded)
        #expect(decoded.rubricCompliance == compliance)
    }
}

private final class RubricMCPCapturer: Sendable {
    private let lock = Mutex<[String]>([])

    var lines: [String] { lock.withLock { $0 } }

    func capture(_ line: String) {
        lock.withLock { $0.append(line) }
    }
}

private final class BlockingSandboxDriver: ContainerRuntimeDriving {
    private let stoppedLock = Mutex<[String]>([])
    private let state = Mutex<(cont: CheckedContinuation<Void, Never>?, done: Bool)>((nil, false))

    var stoppedNames: [String] { stoppedLock.withLock { $0 } }

    func probe(requested: ContainerRuntimeKind) async -> [ContainerRuntimeProbeResult] { [] }
    func login(registry: String, username: String, token: String, runtime: ContainerRuntimeKind) async throws -> ContainerRuntimeKind { .docker }

    func run(spec: ContainerLaunchSpec, environment: [String: String], runtime: ContainerRuntimeKind) async throws -> ContainerExecutionResult {
        await withTaskCancellationHandler {
            await withCheckedContinuation { cont in
                let alreadyDone = state.withLock { s -> Bool in
                    if s.done { return true }
                    s.cont = cont
                    return false
                }
                if alreadyDone { cont.resume() }
            }
        } onCancel: {
            self.releaseWaiter()
        }
        return ContainerExecutionResult(exitCode: 137, stdout: "", stderr: "", runtime: .docker)
    }

    func stop(name: String, runtime: ContainerRuntimeKind) async {
        stoppedLock.withLock { $0.append(name) }
        releaseWaiter()
    }

    private func releaseWaiter() {
        state.withLock { s -> CheckedContinuation<Void, Never>? in
            s.done = true
            let pending = s.cont
            s.cont = nil
            return pending
        }?.resume()
    }
}

@Suite("Wave 11 Domain 7 Security P0/P1 Regressions (SFA-W11-7)")
struct RubricSecurityRegressionTests {
    @Test("P0-1: Code sandbox is fail-closed by default across evaluator, REST, MCP, and CLI; empty tests and image overrides fail")
    func codeSandboxFailClosedAndOverrides() async throws {
        let shaA = String(repeating: "a", count: 64)
        let shaB = String(repeating: "b", count: 64)
        let imgA = "python:3.12-slim@sha256:\(shaA)"
        let imgB = "python:3.12-slim@sha256:\(shaB)"
        let invocations = Mutex<Int>(0)
        let driver = StubRubricSandboxDriver(exitCode: 0) { _ in invocations.withLock { $0 += 1 } }
        let rubric = RubricDefinition(criteria: [
            RubricCriterion(id: "c", weight: 1.0, spec: .code(image: imgA, timeoutSeconds: 5, tests: "assert True")),
        ])
        let denied = await RubricEvaluator(rubric: rubric, codeDriver: driver).evaluate(task: RLVRTask(prompt: "p", answer: "assert True"), response: "x = 1")
        #expect(!denied.rlvrScore.passed && denied.criteria[0].score == 0.0 && invocations.withLock { $0 } == 0)

        let emptyRubric = RubricDefinition(criteria: [
            RubricCriterion(id: "c", weight: 1.0, spec: .code(image: imgA, timeoutSeconds: 5, tests: "   ")),
        ])
        let emptyRes = await RubricEvaluator(rubric: emptyRubric, codeDriver: driver, allowCodeSandbox: true)
            .evaluate(task: RLVRTask(prompt: "p", answer: " \n "), response: "x = 1")
        #expect(!emptyRes.rlvrScore.passed && emptyRes.criteria[0].score == 0.0 && invocations.withLock { $0 } == 0)

        let directEmpty = await CodeSandboxRLVRVerifier(driver: driver, defaultImage: imgA).score(task: RLVRTask(prompt: "p", answer: ""), response: "x = 1")
        #expect(!directEmpty.passed && directEmpty.scalar == 0.0 && invocations.withLock { $0 } == 0)

        let overrideTask = RLVRTask(prompt: "p", answer: "assert True", metadata: ["image": imgB])
        let overrideRes = await RubricEvaluator(rubric: rubric, codeDriver: driver, allowCodeSandbox: true).evaluate(task: overrideTask, response: "x = 1")
        #expect(!overrideRes.rlvrScore.passed && overrideRes.criteria[0].score == 0.0 && invocations.withLock { $0 } == 0)
        #expect(throws: BasaltError.self) { try CodeSandboxRLVRVerifier.validateTasks([overrideTask], defaultImage: imgA) }

        let okRes = await RubricEvaluator(rubric: rubric, codeDriver: driver, allowCodeSandbox: true)
            .evaluate(task: RLVRTask(prompt: "p", answer: "assert True"), response: "x = 1")
        #expect(okRes.rlvrScore.passed && invocations.withLock { $0 } == 1)
    }

    @Test("P0-1: REST /v1/models/rubric/score and MCP rubric_score refuse .code criteria; CLI quality & grpo require opt-in")
    func serverAndCLICodeSandboxGating() async throws {
        let sha = String(repeating: "e", count: 64)
        let img = "python:3.12-slim@sha256:\(sha)"
        let codeRubricJSON = #"{"name":"code-r","criteria":[{"id":"c","weight":1.0,"kind":"code","image":"\#(img)","tests":"assert True"}]}"#
        let engine = try await TinyModel.engine(.qwen3)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let cfg = try ServerConfig(modelPath: "tiny-qwen3", apiKey: "admin-key")
        let app = Application(router: RESTServer(orchestrator: orchestrator, config: cfg).makeRouter())
        try await app.test(.router) { client in
            let headers: HTTPFields = [.contentType: "application/json", .authorization: "Bearer admin-key"]
            let body = #"{"rubric":\#(codeRubricJSON),"prompt":"p","response":"x=1"}"#
            try await client.execute(uri: "/v1/models/rubric/score", method: .post, headers: headers, body: ByteBuffer(string: body)) {
                #expect($0.status == .badRequest)
            }
            let badEnv = #"{"rubric":{"criteria":[{"id":"s","weight":1.0,"kind":"json_schema","schema":null}]}}"#
            try await client.execute(uri: "/v1/models/rubric/validate", method: .post, headers: headers, body: ByteBuffer(string: badEnv)) {
                #expect($0.status == .badRequest)
                #expect(!String(buffer: $0.body).contains("keyNotFound"))
            }
        }
        let capturer = RubricMCPCapturer()
        let mcp = MCPServer(orchestrator: orchestrator) { capturer.capture($0) }
        await mcp.dispatch(#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"rubric_score","arguments":{"rubric":\#(codeRubricJSON),"prompt":"p","response":"x=1"}}}"#)
        #expect(capturer.lines.first?.contains("\"error\"") == true)

        let scratch = FileManager.default.temporaryDirectory.appending(path: "rubric-gate-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        let rPath = scratch.appending(component: "code-rubric.json").path
        try Data(codeRubricJSON.utf8).write(to: URL(fileURLWithPath: rPath))
        #expect(throws: (any Error).self) { _ = try QualitySubcommand.parse(["m", "--reference", "r.jsonl", "--rubric", rPath]) }
        let okQuality = try QualitySubcommand.parse(["m", "--reference", "r.jsonl", "--rubric", rPath, "--allow-code-sandbox", "--sandbox-image", img])
        #expect(okQuality.allowCodeSandbox && okQuality.sandboxImage == img)
        #expect(throws: (any Error).self) { _ = try TrainSubcommand.parse(["m", "--grpo", "--grpo-verifier", "rubric", "--grpo-rubric", rPath]) }
        let okTrain = try TrainSubcommand.parse(["m", "--grpo", "--grpo-verifier", "rubric", "--grpo-rubric", rPath, "--allow-code-sandbox"])
        #expect(okTrain.buildGRPOConfig(method: nil, effectiveLR: 1e-4).allowCodeSandbox)
    }

    @Test("P0-2 & P1-5: Hardened container flags, scrubbed env, trusted PATH lookup, bounded pipes, grandchild non-hang, and timeout kill")
    func containerHardeningTimeoutAndPipeSafety() async throws {
        let sha = String(repeating: "f", count: 64)
        let ref = try ContainerImageRef.parse("docker.io/library/python@sha256:\(sha)")
        let spec = ContainerLaunchSpec(name: "sb", image: ref, command: ["python3"])
        let dockerArgs = ContainerRuntimeCommandBuilder.runArguments(runtime: .docker, spec: spec)
        for flag in ["--pull=never", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=64", "--read-only", "--init"] {
            #expect(dockerArgs.contains(flag))
        }
        let scrubbed = ContainerRuntimeCommandBuilder.scrubbedEnvironment(from: [
            "HOME": "/Users/test", "HF_TOKEN": "hf_secret", "BASALT_API_KEY": "sk_secret", "PATH": "/tmp/evil:/usr/bin",
        ])
        #expect(scrubbed["HF_TOKEN"] == nil && scrubbed["BASALT_API_KEY"] == nil && scrubbed["HOME"] == "/Users/test")
        #expect(scrubbed["PATH"] == ContainerRuntimeCommandBuilder.defaultScrubbedPATH)
        let found = ContainerRuntimeCommandBuilder.lookupExecutable("docker", environmentPATH: "/tmp/evil") {
            $0 == "/tmp/evil/docker" || $0 == "/usr/local/bin/docker"
        }
        #expect(found == "/usr/local/bin/docker")

        let envOut = try await ContainerRuntimeDriver.executeProcess(executable: "/usr/bin/env", arguments: [])
        #expect(envOut.code == 0 && !envOut.stdout.contains("HF_TOKEN=") && !envOut.stdout.contains("BASALT_API_KEY="))
        let cappedOut = try await ContainerRuntimeDriver.executeProcess(
            executable: "/bin/sh", arguments: ["-c", "yes | head -c 200000"], maxOutputBytes: 1024
        )
        #expect(cappedOut.stdout.utf8.count <= 1024)
        let grandchildOut = try await ContainerRuntimeDriver.executeProcess(
            executable: "/bin/sh", arguments: ["-c", "(sleep 5 &); echo ok"], maxOutputBytes: 1024
        )
        #expect(grandchildOut.code == 0)

        let readyPath = FileManager.default.temporaryDirectory.appending(path: "basalt-cancel-\(UUID().uuidString).ready").path
        defer { try? FileManager.default.removeItem(atPath: readyPath) }
        let cancelHit = Mutex(false)
        let start = ContinuousClock.now
        let task = Task {
            try await ContainerRuntimeDriver.executeProcess(
                executable: "/bin/sh",
                arguments: ["-c", "trap '' TERM; printf ok > \"$1\"; sleep 30", "_", readyPath],
                maxOutputBytes: 0,
                onCancel: { cancelHit.withLock { $0 = true } }
            )
        }
        while !FileManager.default.fileExists(atPath: readyPath), ContinuousClock.now - start < .seconds(5) {
            await Task.yield()
        }
        task.cancel()
        _ = try? await task.value
        #expect(ContinuousClock.now - start < .seconds(5))
        #expect(cancelHit.withLock { $0 })

        let blockingDriver = BlockingSandboxDriver()
        let verifier = CodeSandboxRLVRVerifier(driver: blockingDriver, defaultImage: "python:3.12@sha256:\(sha)", defaultTimeoutSeconds: 1)
        let timedOut = await verifier.score(task: RLVRTask(prompt: "p", answer: "assert True"), response: "x = 1")
        #expect(!timedOut.passed && !blockingDriver.stoppedNames.isEmpty)
    }

    @Test("P0-3, P0-4, P1-6 & P2-11: Boolean/invalid schema fragments, duplicate JSON keys, $ref budget/cycles, and regex guards")
    func jsonSchemaCrashAndDoSRegressions() throws {
        let boolTrue = try RubricDefinition.decodeAndValidate(
            from: Data(#"{"name":"b","criteria":[{"id":"s","weight":1,"kind":"json_schema","schema":true}]}"#.utf8)
        )
        #expect(RubricEvaluator(rubric: boolTrue).evaluateSync(task: RLVRTask(prompt: "p", answer: ""), response: #"{"x":1}"#).rlvrScore.passed)
        for badSchema in ["false", "null", "123", "[1,2]"] {
            let payload = Data(#"{"name":"b","criteria":[{"id":"s","weight":1,"kind":"json_schema","schema":\#(badSchema)}]}"#.utf8)
            #expect(throws: BasaltError.self) { _ = try RubricDefinition.decodeAndValidate(from: payload) }
        }

        let dupPropsSchema = #"{"type":"object","properties":{"a":{"type":"number"},"a":{"type":"integer"}},"const":{"a":2,"a":2},"minProperties":1,"maxProperties":1}"#
        #expect(RubricJSONSchemaValidator.matches(candidateJSON: #"{"a":1,"a":2}"#, schemaJSON: dupPropsSchema))
        let minTwoSchema = #"{"type":"object","minProperties":2}"#
        #expect(!RubricJSONSchemaValidator.matches(candidateJSON: #"{"a":1,"a":2}"#, schemaJSON: minTwoSchema))

        let cycleSchema = ##"{"$defs":{"a":{"$ref":"#/$defs/a"}},"$ref":"#/$defs/a"}"##
        #expect(!RubricJSONSchemaValidator.matches(candidateJSON: "{}", schemaJSON: cycleSchema))

        var defs: [String] = [#""d0":{"type":"object"}"#]
        for i in 1 ... 16 {
            defs.append(##""d\##(i)":{"allOf":[{"$ref":"#/$defs/d\##(i - 1)"},{"$ref":"#/$defs/d\##(i - 1)"}]}"##)
        }
        let diamondSchema = ##"{"$defs":{\##(defs.joined(separator: ","))},"$ref":"#/$defs/d16"}"##
        #expect(!RubricJSONSchemaValidator.matches(candidateJSON: "{}", schemaJSON: diamondSchema))

        let longPattern = String(repeating: "a", count: 513)
        let badRegexRubric = RubricDefinition(criteria: [RubricCriterion(id: "r", weight: 1, spec: .regex(pattern: longPattern))])
        #expect(throws: BasaltError.self) { try badRegexRubric.validate() }
        #expect(!RubricEvaluator.matchesRegex("a", pattern: longPattern, caseSensitive: true))
        #expect(!RubricEvaluator.matchesRegex(String(repeating: "a", count: 65_000), pattern: "a", caseSensitive: true))
    }
}

@Suite("Wave 11 Domain 7 RLVR, Numerics, KTO & File Safety Regressions (SFA-W11-7)")
struct RubricRLVRAndNumericsRegressionTests {
    @Test("P1-8 & P2-9: Weight overflow, totalWeight > 0, GDPO Double accumulation & __dapo_length collision, recalibrate non-collapse & judge")
    func numericsGDPOCollisionAndRecalibrate() throws {
        let zeroRubric = RubricDefinition(criteria: [RubricCriterion(id: "z", weight: 0.0, spec: .forbids(terms: ["x"]))])
        #expect(throws: BasaltError.self) { try zeroRubric.validate() }
        let hugeWeightRubric = RubricDefinition(criteria: [RubricCriterion(id: "h", weight: 1e40, spec: .forbids(terms: ["x"]))])
        #expect(throws: BasaltError.self) { try hugeWeightRubric.validate() }
        let overflowSumRubric = RubricDefinition(criteria: [
            RubricCriterion(id: "a", weight: 2e38, spec: .forbids(terms: ["x"])),
            RubricCriterion(id: "b", weight: 2e38, spec: .forbids(terms: ["y"])),
        ])
        #expect(throws: BasaltError.self) { try overflowSumRubric.validate() }

        let largeGDPO = RLVRAdvantageMath.gdpo(
            channelMatrix: [[1, 0, 1, 0], [0, 1, 1, 0]],
            weights: [Float(2e38), Float(2e38)]
        )
        #expect(largeGDPO.allSatisfy(\.isFinite) && largeGDPO[2] > largeGDPO[3])

        let scores = [
            RLVRScore(scalar: 1, channels: [RLVRRewardChannel(name: "length", value: 1, weight: 1)]),
            RLVRScore(scalar: 1, channels: [RLVRRewardChannel(name: "length", value: 1, weight: 1)]),
        ]
        let channels = RLVRAdvantageMath.resolveGDPOChannels(scores: scores, penalties: [0, -1], includeLength: true)
        #expect(channels.names == ["length", "__dapo_length"] && channels.matrix.count == 2)

        let judgeRubric = RubricDefinition(criteria: [RubricCriterion(id: "j", weight: 1.0, spec: .llmJudge(question: "good?"))])
        let invertedPairs = [PreferencePair(prompt: "p", chosen: "bad", rejected: "good")]
        let noCollapse = try AutoRubricCore.recalibrate(
            rubric: judgeRubric,
            pairs: invertedPairs,
            options: RubricCalibrationOptions(regularization: 10.0, steps: 50),
            judge: { _, resp, _ in resp == "good" ? RubricJudgeLogits(yes: 5, no: 0) : RubricJudgeLogits(yes: 0, no: 5) }
        )
        #expect(noCollapse.rubric.totalWeight > 0)
        let judgeReport = try AutoRubricCore.generateReport(
            pairs: [PreferencePair(prompt: "p", chosen: "good", rejected: "bad")],
            existingRubric: judgeRubric,
            recalibrate: false,
            judge: { _, resp, _ in resp == "good" ? RubricJudgeLogits(yes: 4, no: 0) : RubricJudgeLogits(yes: 0, no: 4) }
        )
        #expect(judgeReport.accuracyAfter == 1.0 && judgeReport.meanMarginAfter > 0)
    }

    @Test("P1-7, P2-10 & P2-11: Per-task rubric fail-fast, CLI --dpo-rubric/--min-rubric-margin, KTO filtering, and O_NOFOLLOW file safety")
    func perTaskRubricKTOFilterAndFileSafety() throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "rubric-p2-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)

        var badCfg = GRPOConfig()
        badCfg.verifier = .rubric
        let badTasks = [RLVRTask(prompt: "p", answer: "a", metadata: ["rubric": "{invalid json"])]
        #expect(throws: BasaltError.self) { _ = try AutoRubricSynthesizer.resolveGRPORubrics(for: badCfg, tasks: badTasks) }

        let sha = String(repeating: "d", count: 64)
        let codeMeta = #"{"name":"t","criteria":[{"id":"c","weight":1,"kind":"code","image":"python:3.12@sha256:\#(sha)","tests":"assert True"}]}"#
        let codeTasks = [RLVRTask(prompt: "p", answer: "assert True", metadata: ["rubric": codeMeta])]
        #expect(throws: BasaltError.self) { _ = try AutoRubricSynthesizer.resolveGRPORubrics(for: badCfg, tasks: codeTasks) }
        badCfg.allowCodeSandbox = true
        let resolved = try AutoRubricSynthesizer.resolveGRPORubrics(for: badCfg, tasks: codeTasks)
        #expect(resolved.hasCodeCriterion)

        let rubric = RubricDefinition(criteria: [RubricCriterion(id: "ok", weight: 1.0, spec: .containsAll(terms: ["valid"]))])
        let rubricPath = scratch.appending(component: "dpo-rubric.json").path
        try rubric.save(to: rubricPath)
        let dpoCmd = try TrainSubcommand.parse([
            "org/model", "--dpo-pairs", "pairs.jsonl", "--dpo-rubric", rubricPath, "--min-rubric-margin", "0.25",
        ])
        let dpoCfg = dpoCmd.buildDPOConfig(pairsPath: "pairs.jsonl", method: nil, effectiveLR: 1e-4, outputPath: nil, initialAdapterPath: nil)
        #expect(dpoCfg.rubricPath == rubricPath && dpoCfg.minRubricMargin == 0.25 && dpoCfg.rubric != nil)
        #expect(throws: (any Error).self) { _ = try TrainSubcommand.parse(["org/model", "--dpo-pairs", "pairs.jsonl", "--min-rubric-margin", "0.5"]) }

        let ktoExamples = [
            BinaryFeedbackExample(prompt: "p1", completion: "valid answer", desirable: true),
            BinaryFeedbackExample(prompt: "p2", completion: "wrong answer", desirable: true),
            BinaryFeedbackExample(prompt: "p3", completion: "wrong answer", desirable: false),
            BinaryFeedbackExample(prompt: "p4", completion: "valid answer", desirable: false),
        ]
        let ktoSummary = AutoRubricSynthesizer.filterAndScoreKTOExamplesSync(ktoExamples, rubric: rubric, minMargin: 0.0)
        #expect(ktoSummary.kept.count == 2 && ktoSummary.filteredCount == 2)

        let linkPath = scratch.appending(component: "rubric-link.json").path
        try FileManager.default.createSymbolicLink(atPath: linkPath, withDestinationPath: rubricPath)
        #expect(throws: BasaltError.self) { _ = try RubricDefinition.load(from: linkPath) }
        #expect(throws: BasaltError.self) { _ = try RubricDefinition.load(from: scratch.path) }
        let tracePath = scratch.appending(component: "traces.jsonl").path
        try Data(#"{"prompt":"p","response":"r"}"#.utf8).write(to: URL(fileURLWithPath: tracePath))
        let traceLink = scratch.appending(component: "traces-link.jsonl").path
        try FileManager.default.createSymbolicLink(atPath: traceLink, withDestinationPath: tracePath)
        #expect(throws: BasaltError.self) { _ = try AutoRubricCore.loadFailureTraces(from: traceLink) }
        #expect(throws: BasaltError.self) { _ = try AutoRubricCore.loadFailureTraces(from: scratch.path) }
    }
}
