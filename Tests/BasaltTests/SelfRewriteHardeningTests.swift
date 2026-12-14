@testable import BasaltCLI
@testable import BasaltCloud
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing

private actor HardeningScriptedEditor: EditSessionEditor {
    let editorLabel = "hardening-scripted"
    private let turns: [EditEditorTurn]
    private var cursor = 0

    init(_ turns: [EditEditorTurn]) {
        self.turns = turns
    }

    func nextTurn(
        transcript: [EditSessionTranscriptEntry],
        remainingBudget: SelfRewriteBudget
    ) async throws -> EditEditorTurn {
        guard cursor < turns.count else {
            return EditEditorTurn(rationale: "eof", action: .withdraw(rationale: "done"))
        }
        defer { cursor += 1 }
        return turns[cursor]
    }
}

private struct FixedWordGrader: PairedAnswerGrader {
    let answer: String

    func grade(response: String, problem: PairedProblem) -> PairedGradeResult {
        let passed = response == answer
        return PairedGradeResult(passed: passed, score: passed ? 1.0 : 0.0, extractedAnswer: response)
    }
}

@Suite("SelfRewrite Hardening: export, stacked scales, stateful VLMs, shorthands, and CLI/MCP parity (#676, #770)", .serialized)
struct SelfRewriteHardeningTests {
    static let qwenOProj = "model.layers.1.self_attn.o_proj"
    static let gemmaOProj = "model.layers.0.self_attn.o_proj"
    static let qwenDtBias = "model.layers.0.linear_attn.dt_bias"
    static let qwenDownWeight = "model.layers.1.mlp.down_proj.weight"

    static func tempDir(_ prefix: String) -> URL {
        FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
    }

    static func encode(_ text: String) -> [Int] {
        ByteTokenizer().encode(text: text, addSpecialTokens: false) + [ByteTokenizer.endOfUserTurn]
    }

    static func decode(_ ids: [Int]) -> String {
        ByteTokenizer().decode(tokenIds: ids)
    }

    static func forwardLogits(model: any LanguageModel, tokenIds: [Int]) -> [Float] {
        let input = LMInput.Text(tokens: MLXArray(tokenIds).reshaped(1, tokenIds.count))
        let out = model(input, cache: nil, state: nil)
        eval(out.logits)
        return out.logits.asType(.float32).asArray(Float.self)
    }

    static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        guard lhs.count == rhs.count else { return .infinity }
        var best: Float = 0
        for index in lhs.indices {
            best = max(best, abs(lhs[index] - rhs[index]))
        }
        return best
    }

    static func writeModelDirectory(_ model: any LanguageModel, configJSON: String, to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let tensors = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: tensors, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        try Data(configJSON.utf8).write(to: dir.appending(component: "config.json"))
        try Data("{}".utf8).write(to: dir.appending(component: "tokenizer.json"))
    }

    static func loadSafetensors(from dir: URL) throws -> [String: MLXArray] {
        let indexURL = dir.appending(component: "model.safetensors.index.json")
        if FileManager.default.fileExists(atPath: indexURL.path) {
            let index = try JSONSerialization.jsonObject(with: Data(contentsOf: indexURL)) as? [String: Any]
            let shards = Set((index?["weight_map"] as? [String: String] ?? [:]).values)
            return try shards.reduce(into: [:]) { acc, shard in
                acc.merge(try loadArrays(url: dir.appending(component: shard))) { _, newest in newest }
            }
        }
        return try loadArrays(url: dir.appending(component: "model.safetensors"))
    }

    static func decodeToolPayload(fromLine line: String) throws -> [String: Any] {
        let root = try #require(try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
        let result = try #require(root["result"] as? [String: Any])
        let content = try #require(result["content"] as? [[String: Any]])
        let text = try #require(content.first?["text"] as? String)
        return try #require(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
    }

    static func makeTinyQwen35VLM() throws -> MLXVLM.Qwen35 {
        let json = """
        {"model_type": "qwen3_5",
         "text_config": {
           "model_type": "qwen3_5_text", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
           "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
           "linear_num_value_heads": 4, "linear_num_key_heads": 2,
           "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
           "full_attention_interval": 2, "rms_norm_eps": 1e-6, "vocab_size": 256,
           "partial_rotary_factor": 0.25, "tie_word_embeddings": true
         },
         "vision_config": {
           "model_type": "qwen3_5", "depth": 1, "hidden_size": 16, "intermediate_size": 32,
           "out_hidden_size": 64, "num_heads": 2, "patch_size": 2, "spatial_merge_size": 2,
           "temporal_patch_size": 2, "num_position_embeddings": 16
         }}
        """
        let cfg = try JSONDecoder.json5().decode(MLXVLM.Qwen35Configuration.self, from: Data(json.utf8))
        let vlm = withRandomState(MLXRandom.RandomState(seed: 676)) { MLXVLM.Qwen35(cfg) }
        eval(vlm)
        return vlm
    }
}

extension SelfRewriteHardeningTests {
    @Test("WeightConverter fuses approved EditAdapter across rank1Damp, dt_bias shift, and clip, rejecting pending adapters")
    func fusedEditAdapterExportMatchesLiveExecution() throws {
        let root = Self.tempDir("hardening-export")
        defer { try? FileManager.default.removeItem(at: root) }
        let sourceDir = root.appending(component: "src")
        let pendingDir = root.appending(component: "pending")
        let approvedDir = root.appending(component: "approved")
        let denseOut = root.appending(component: "dense")
        let q4Out = root.appending(component: "q4")

        let model = try TinyModel.make(.qwen35)
        eval(model)
        let params = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let dtBefore = try #require(params[Self.qwenDtBias]).asType(.float32).asArray(Float.self)
        let oRows = try #require(params[Self.qwenOProj + ".weight"]).dim(0)
        try Self.writeModelDirectory(model, configJSON: TinyModel.Family.qwen35.config, to: sourceDir)

        let uVec = (0 ..< oRows).map { Float($0 % 5) * 0.2 - 0.3 }
        let dtDelta = [Float](repeating: 0.75, count: dtBefore.count)
        let ops: [EditOp] = [
            .rank1Damp(module: Self.qwenOProj, vectorKey: "u", alpha: 0.6),
            .shift(tensor: Self.qwenDtBias, start: 0, count: dtBefore.count, valueKey: "dt"),
            .clip(tensor: Self.qwenDownWeight, factor: 1.1)
        ]
        let tensors: [String: MLXArray] = ["u": MLXArray(uVec), "dt": MLXArray(dtDelta)]
        let pending = try EditAdapter(program: EditProgram(sessionId: "pending", approval: .pending, ops: ops), tensors: tensors)
        try pending.save(to: pendingDir)
        let approved = try EditAdapter(program: EditProgram(sessionId: "approved", approval: .approved, ops: ops), tensors: tensors)
        try approved.save(to: approvedDir)

        #expect(throws: Error.self) {
            _ = try WeightConverter(precision: .dense(.float32), adapter: pendingDir).run(source: sourceDir, output: denseOut)
        }
        _ = try WeightConverter(precision: .dense(.float32), adapter: approvedDir).run(source: sourceDir, output: denseOut)
        let fusedWeights = try Self.loadSafetensors(from: denseOut)
        let exported = try TinyModel.make(.qwen35)
        try exported.update(parameters: ModuleParameters.unflattened(fusedWeights), verify: .all)
        eval(exported)

        let liveModel = try TinyModel.make(.qwen35)
        let baseWeights = try Self.loadSafetensors(from: sourceDir)
        try liveModel.update(parameters: ModuleParameters.unflattened(baseWeights), verify: .all)
        eval(liveModel)
        _ = try approved.load(into: liveModel)

        let prompt = [1, 7, 19, 42]
        let diff = Self.maxAbsDiff(
            Self.forwardLogits(model: liveModel, tokenIds: prompt),
            Self.forwardLogits(model: exported, tokenIds: prompt)
        )
        #expect(diff < 1e-4)

        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32), adapter: approvedDir).run(source: sourceDir, output: q4Out)
        let q4Weights = try Self.loadSafetensors(from: q4Out)
        #expect(q4Weights[Self.qwenOProj + ".scales"] != nil)
        let dtExported = try #require(q4Weights[Self.qwenDtBias]).asType(.float32).asArray(Float.self)
        #expect(Self.maxAbsDiff(dtExported, zip(dtBefore, dtDelta).map(+)) < 1e-5)
    }

    @Test("Stacked EditAdapter.load preserves live EditRankOneLinear scale across qwen35 and gemma4 and restores exact baseline")
    func stackedEditAdaptersPreserveScaleAndUndoCleanly() throws {
        let cases: [(TinyModel.Family, String)] = [(.qwen35, Self.qwenOProj), (.gemma4, Self.gemmaOProj)]
        for (family, modulePath) in cases {
            let model = try TinyModel.make(family)
            let combinedModel = try TinyModel.make(family)
            eval(model, combinedModel)
            let baseParams = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
            try combinedModel.update(parameters: ModuleParameters.unflattened(baseParams), verify: .all)
            eval(combinedModel)

            let rows = try #require(baseParams[modulePath + ".weight"]).dim(0)
            let origFP = ParameterFingerprint.capture(of: model)
            let baseLogits = Self.forwardLogits(model: model, tokenIds: [2, 5, 9])

            let u1 = (0 ..< rows).map { Float(($0 + 1) % 7) * 0.15 - 0.3 }
            let u2 = (0 ..< rows).map { Float(($0 + 3) % 5) * 0.2 - 0.4 }
            let a1 = try EditAdapter(
                program: EditProgram(sessionId: "a1", approval: .approved, ops: [.rank1Damp(module: modulePath, vectorKey: "u1", alpha: 0.5)]),
                tensors: ["u1": MLXArray(u1)]
            )
            let a2 = try EditAdapter(
                program: EditProgram(sessionId: "a2", approval: .approved, ops: [.rank1Damp(module: modulePath, vectorKey: "u2", alpha: 0.25)]),
                tensors: ["u2": MLXArray(u2)]
            )
            let combined = try EditAdapter(
                program: EditProgram(
                    sessionId: "combined",
                    approval: .approved,
                    ops: [
                        .rank1Damp(module: modulePath, vectorKey: "u1", alpha: 0.5),
                        .rank1Damp(module: modulePath, vectorKey: "u2", alpha: 0.25)
                    ]
                ),
                tensors: ["u1": MLXArray(u1), "u2": MLXArray(u2)]
            )

            try a1.load(into: model)
            try a2.load(into: model)
            try combined.load(into: combinedModel)

            let stackedLogits = Self.forwardLogits(model: model, tokenIds: [2, 5, 9])
            let combinedLogits = Self.forwardLogits(model: combinedModel, tokenIds: [2, 5, 9])
            #expect(Self.maxAbsDiff(stackedLogits, combinedLogits) < 1e-4)

            a2.unload(from: model)
            a1.unload(from: model)
            try origFP.requireUnchanged(against: model)
            #expect(Self.maxAbsDiff(baseLogits, Self.forwardLogits(model: model, tokenIds: [2, 5, 9])) == 0)
        }
    }
}

extension SelfRewriteHardeningTests {
    @Test("MLXVLM.Qwen35 threads LMOutput.state in greedy, gateCompare, and multi-prompt PairedTestRunner without trapping")
    func statefulQwen35VLMGreedyGateAndBatchCompletion() throws {
        let model = try Self.makeTinyQwen35VLM()
        let edited = try Self.makeTinyQwen35VLM()
        eval(edited)
        let baseParams = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try edited.update(parameters: ModuleParameters.unflattened(baseParams), verify: .all)
        eval(edited)

        let tokens = try MLXInferenceEngine.greedy(
            [1, 2, 3, 4],
            model: model,
            probe: nil,
            maxTokens: 4,
            stops: []
        )
        #expect(tokens.count == 4)

        let gateReport = try MLXInferenceEngine.gateCompare(
            GateRequest(heldOut: ["hello world"], maxKL: 0.05, maxPerplexityRise: 0.05),
            baseline: model,
            edited: edited,
            tokenizer: ByteTokenizer(),
            stopTokenIds: []
        )
        #expect(gateReport.passed && !gateReport.checks.isEmpty && gateReport.compare != nil)

        let spec = PairedEvaluationSpec(
            encode: Self.encode,
            decode: Self.decode,
            grader: FixedWordGrader(answer: "never"),
            config: PairedTestRunConfig(seeds: [1, 2], maxTokens: 3, temperature: 0.0, stopTokenIds: [], budgetCost: 1)
        )
        let problems = [
            PairedProblem(id: "p1", prompt: "alpha", expectedAnswer: "a"),
            PairedProblem(id: "p2", prompt: "beta gamma", expectedAnswer: "b")
        ]
        let completions = try PairedTestRunner.generateCompletions(problems: problems, model: model, spec: spec)
        #expect(completions.count == 4 && completions.allSatisfy { $0.tokenCount == 3 })
    }

    @Test("EditProgram defaults, EditEditorTurn shorthands, and partial shiftMatched on per_expert_scale normalize cleanly")
    func protocolDefaultsShorthandsAndExpertScaleShiftMatched() throws {
        let minimalJSON = """
        {"ops":[{"op":"clip","tensor":"model.layers.0.self_attn.o_proj.weight","factor":2.0}]}
        """
        let decoded = try JSONDecoder().decode(EditProgram.self, from: Data(minimalJSON.utf8))
        #expect(decoded.formatVersion == 1 && decoded.sessionId.isEmpty && decoded.approval == .pending && decoded.ops.count == 1)

        let bareApply = #"{"rationale":"edit","action":{"applyEdit":{"ops":[{"op":"clip","tensor":"model.layers.0.self_attn.o_proj.weight","factor":2.0}]}}}"#
        let parsedApply = try EditEditorTurn.parseLocalEditorTurn(from: bareApply)
        if case .applyEdit(let program) = parsedApply.action {
            #expect(program.ops.count == 1)
        } else {
            Issue.record("expected applyEdit action after shorthand normalization")
        }

        let bareWithdraw = #"{"rationale":"stop","action":"withdraw"}"#
        let parsedWithdraw = try EditEditorTurn.parseLocalEditorTurn(from: bareWithdraw)
        if case .withdraw = parsedWithdraw.action {
        } else {
            Issue.record("expected withdraw action after string shorthand normalization")
        }

        let shapes = ["model.layers.0.router.per_expert_scale": [8], "model.layers.1.router.per_expert_scale": [8]]
        let partialProgram = EditProgram(ops: [
            .shiftMatched(pattern: "model.layers.*.router.per_expert_scale", start: 0, count: 4, valueKey: "s")
        ])
        try EditProgramValidator.validate(partialProgram, tensorShapes: shapes, tensorValues: ["s": [0.1, 0.2, 0.3, 0.4]])

        let fullProgram = EditProgram(ops: [
            .shiftMatched(pattern: "model.layers.*.router.per_expert_scale", start: 0, count: 8, valueKey: "s")
        ])
        #expect(throws: EditValidationError.self) {
            try EditProgramValidator.validate(fullProgram, tensorShapes: shapes, tensorValues: ["s": [Float](repeating: 0.1, count: 8)])
        }
    }
}

extension SelfRewriteHardeningTests {
    @Test("SelfEditCommand parses starting-diagnosis and chain-sessions flags and runs runSelfRewriteChain on tiny Gemma4")
    func cliFlagsAndLiveChainRunner() async throws {
        let root = Self.tempDir("hardening-cli-chain")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let practiceURL = root.appending(component: "practice.jsonl")
        let row = #"{"id":"p1","prompt":"Compute 2+2.","expectedAnswer":"4"}"# + "\n"
        try Data(row.utf8).write(to: practiceURL)

        let bad = try SelfEditCommand.parse([
            "--experimental-self-rewrite", "--model", "tiny", "--practice", practiceURL.path, "--starting-diagnosis=-1"
        ])
        #expect(throws: Error.self) { _ = try bad.prepareHarness(sessionId: "bad-diag") }

        let cli = try SelfEditCommand.parse([
            "--experimental-self-rewrite",
            "--model", "tiny",
            "--practice", practiceURL.path,
            "--starting-diagnosis", "3",
            "--chain-sessions", "2",
            "--max-consecutive-withdrawals", "1",
            "--editor-thinking",
            "--max-editor-tokens", "768"
        ])
        let prepared = try cli.prepareHarness(sessionId: "diag-ok")
        let liveReq = try cli.buildLiveRequest(sessionId: "diag-ok", prepared: prepared, modelPath: root.path)
        #expect(liveReq.config.session.startingDiagnosisCount == 3 && liveReq.config.session.maxEditorTokens == 768)
        #expect(liveReq.config.session.editorSampling.enableThinking)

        let model = try TinyModel.make(.gemma4)
        let engine = MLXInferenceEngine(EngineConfiguration.standard)
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-gemma4"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer()
        )))
        let chainCfg = SelfRewriteChainConfig(
            campaignId: "hardening-chain",
            maxSessions: 2,
            maxConsecutiveWithdrawals: 1,
            reportDirectory: root.appending(component: "reports")
        )
        let sessionCfg = SelfRewriteSessionConfig(sessionId: "base", budget: try SelfRewriteBudget(maxForwardPasses: 4, maxToolCalls: 8))
            .withTranscriptURL(root.appending(component: "transcript.jsonl"))
        let chainRequest = SelfRewriteLiveChainRequest(
            chainConfig: chainCfg,
            sessionConfig: sessionCfg,
            evalConfig: PairedTestRunConfig(seeds: [1], maxTokens: 2, temperature: 0, stopTokenIds: [], budgetCost: 1),
            split: prepared.split,
            grader: MathAnswerGrader(),
            adaptersDirectory: root.appending(component: "adapters")
        )
        let report = try await engine.runSelfRewriteChain(
            request: chainRequest,
            editorFactory: { _, _ in HardeningScriptedEditor([EditEditorTurn(rationale: "skip", action: .withdraw(rationale: "early"))]) }
        )
        #expect(report.stopReason == .maxConsecutiveWithdrawalsReached && report.ledger.sessions.count == 1)
    }

    @Test("MCP selfedit_start propagates tuning fields, fails closed on cloud without factory, and accepts injected factory")
    func mcpSelfEditParityAndCloudFailClosed() async throws {
        let model = try TinyModel.make(.qwen35)
        let engine = MLXInferenceEngine(EngineConfiguration.standard)
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen35"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer()
        )))
        let dir = Self.tempDir("hardening-mcp")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let practiceURL = dir.appending(component: "practice.jsonl")
        try Data((#"{"id":"m1","prompt":"Translate hi","expectedAnswer":"hola"}"# + "\n").utf8).write(to: practiceURL)

        let capturer1 = OutputCapturer()
        let noFactoryServer = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { capturer1.capture($0) }
            .withResearchTools(true)
            .withSelfEditDirectory(dir)
        await noFactoryServer.dispatch(
            #"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"selfedit_start","arguments":{"experimentalSelfRewrite":true,"practicePath":"\#(practiceURL.path)","editor":"cloud:gemini/gemini-2.5-pro","allowCloudEditor":true}}}"#
        )
        let badObj = try Self.decodeToolPayload(fromLine: try #require(capturer1.lines.first))
        let badMeta = try #require(badObj["metadata"] as? [String: Any])
        let badSid = try #require(badMeta["sessionId"] as? String)
        await noFactoryServer.selfEditSessions.waitForCompletion(sessionId: badSid)
        await noFactoryServer.dispatch(#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"selfedit_status","arguments":{"sessionId":"\#(badSid)"}}}"#)
        let badStatus = try #require(capturer1.lines.last)
        #expect(badStatus.contains("exhausted") && badStatus.contains("not configured"))

        let capturer2 = OutputCapturer()
        let server = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { capturer2.capture($0) }
            .withResearchTools(true)
            .withSelfEditDirectory(dir)
            .withSelfEditEditorFactory { req, _ in
                #expect(req.grader == .translation && req.maxAlpha == 0.4 && req.maxEditorTokens == 768)
                #expect(req.editorThinking && req.startingDiagnosisCount == 2 && req.seeds == [5, 9])
                return HardeningScriptedEditor([EditEditorTurn(rationale: "done", action: .withdraw(rationale: "ok"))])
            }
        await server.dispatch(
            #"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"selfedit_start","arguments":{"experimentalSelfRewrite":true,"practicePath":"\#(practiceURL.path)","editor":"cloud:gemini/gemini-2.5-pro","allowCloudEditor":true,"grader":"translation","maxAlpha":0.4,"maxEditorTokens":768,"editorThinking":true,"startingDiagnosisCount":2,"seeds":[5,9]}}}"#
        )
        let startObj = try Self.decodeToolPayload(fromLine: try #require(capturer2.lines.first))
        let meta = try #require(startObj["metadata"] as? [String: Any])
        let sid = try #require(meta["sessionId"] as? String)
        await server.selfEditSessions.waitForCompletion(sessionId: sid)
        await server.dispatch(#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"selfedit_status","arguments":{"sessionId":"\#(sid)"}}}"#)
        let statusObj = try Self.decodeToolPayload(fromLine: try #require(capturer2.lines.last))
        let sessions = try #require(statusObj["sessions"] as? [[String: Any]])
        #expect((sessions.first?["turnCount"] as? Int) == 1)
    }
}

extension SelfRewriteHardeningTests {
    private static func makeMACaQLevelsLinear(outputs: Int, inputs: Int, bias: MLXArray?) -> MACaQQuantizedLinear {
        let dense = (MLXRandom.normal([outputs, inputs], key: MLXRandom.key(901)).asType(.float32) * 0.2).asType(.bfloat16)
        let rotated = MACaQMath.rotateBlocks(dense, blockSize: 32)
        let levels = LearnedLevelsMetal.fitLevels(rotated, groupSize: 32)
        let lv = LearnedLevelsMetal.quantized(rotated, levels: levels, groupSize: 32)
        let packed = MACaQPackedWeights(weight: lv.codes, scales: lv.scales, biases: lv.biases, levels: lv.levels)
        var spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
        spec.scaleDType = "\(lv.scales.dtype)"
        spec.hasBias = bias != nil
        spec.levels = true
        let layer = MACaQQuantizedLinear(
            packed: packed, bias: bias,
            preScale: MLXArray.ones([inputs], dtype: .bfloat16), spec: spec
        )
        eval(layer)
        return layer
    }

    private static func makeMACaQVQLinear(outputs: Int, inputs: Int, bias: MLXArray?) -> MACaQQuantizedLinear {
        let dense = (MLXRandom.normal([outputs, inputs], key: MLXRandom.key(902)).asType(.float32) * 0.2).asType(.bfloat16)
        let rotated = MACaQMath.rotateBlocks(dense, blockSize: 32)
        let cb = VectorCodebookMetal.fitCodebook(rotated, groupSize: 32, codebookSize: 16)
        let vq = VectorCodebookMetal.quantized(rotated, codebook: cb, groupSize: 32)
        let packed = MACaQPackedWeights(weight: vq.codes, scales: vq.scales, codebook: vq.codebook)
        var spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
        spec.scaleDType = "\(vq.scales.dtype)"
        spec.hasBias = bias != nil
        spec.codebookSize = cb.dim(0)
        let layer = MACaQQuantizedLinear(
            packed: packed, bias: bias,
            preScale: MLXArray.ones([inputs], dtype: .bfloat16), spec: spec
        )
        eval(layer)
        return layer
    }

    private static func makeMACaQLevelsSwitch(experts: Int, outputs: Int, inputs: Int) -> MACaQSwitchLinear {
        let w = (MLXRandom.normal([experts, outputs, inputs], key: MLXRandom.key(903)).asType(.float32) * 0.2).asType(.bfloat16)
        let lv0 = LearnedLevelsMetal.fitLevels(w[0], groupSize: 32)
        let perExpertLv = stacked((0 ..< experts).map { e in lv0 * Float(1.0 + 0.05 * Float(e)) }, axis: 0).asType(.bfloat16)
        var codes: [MLXArray] = []
        var scales: [MLXArray] = []
        var biases: [MLXArray] = []
        for e in 0 ..< experts {
            let rot = MACaQMath.rotateBlocks(w[e].asType(.float32), blockSize: 32)
            let q = LearnedLevelsMetal.quantized(rot, levels: perExpertLv[e], groupSize: 32)
            codes.append(q.codes)
            scales.append(q.scales)
            biases.append(q.biases!)
        }
        var spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
        spec.scaleDType = "\(scales[0].dtype)"
        spec.perExpertLevels = true
        let packed = MACaQPackedWeights(
            weight: stacked(codes, axis: 0), scales: stacked(scales, axis: 0),
            biases: stacked(biases, axis: 0), levels: perExpertLv
        )
        let sw = MACaQSwitchLinear(
            geometry: MACaQSwitchGeometry(experts: experts, outputs: outputs, inputs: inputs),
            packed: packed, bias: nil, preScale: MLXArray.ones([inputs], dtype: .bfloat16), spec: spec
        )
        sw.useLearnedLevelsKernel = false
        eval(sw)
        return sw
    }

    private static func makeMACaQVQSwitch(experts: Int, outputs: Int, inputs: Int) -> MACaQSwitchLinear {
        let w = (MLXRandom.normal([experts, outputs, inputs], key: MLXRandom.key(904)).asType(.float32) * 0.2).asType(.bfloat16)
        let cb0 = VectorCodebookMetal.fitCodebook(w[0], groupSize: 32, codebookSize: 16)
        let perExpertCB = stacked((0 ..< experts).map { e in cb0 * Float(1.0 + 0.05 * Float(e)) }, axis: 0).asType(.bfloat16)
        var codes: [MLXArray] = []
        var scales: [MLXArray] = []
        for e in 0 ..< experts {
            let rot = MACaQMath.rotateBlocks(w[e].asType(.float32), blockSize: 32)
            let q = VectorCodebookMetal.quantized(rot, codebook: perExpertCB[e], groupSize: 32)
            codes.append(q.codes)
            scales.append(q.scales)
        }
        var spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
        spec.scaleDType = "\(scales[0].dtype)"
        spec.codebookSize = 16
        spec.perExpertCodebook = true
        let packed = MACaQPackedWeights(
            weight: stacked(codes, axis: 0), scales: stacked(scales, axis: 0), codebook: perExpertCB
        )
        let sw = MACaQSwitchLinear(
            geometry: MACaQSwitchGeometry(experts: experts, outputs: outputs, inputs: inputs),
            packed: packed, bias: nil, preScale: MLXArray.ones([inputs], dtype: .bfloat16), spec: spec
        )
        sw.useVectorCodebookKernel = false
        eval(sw)
        return sw
    }
}

extension SelfRewriteHardeningTests {
    @Test("EditProgramValidator guards extended multimodal segments, norm clip/rows, and unioned shift coverage")
    func validatorExtendedMultimodalNormAndUnionedShift() throws {
        for seg in ["visual", "vision_model", "vision_adapter", "vision_projection"] {
            let target = "model.\(seg).blocks.0.attn.qkv"
            let err = #expect(throws: EditValidationError.self) {
                try EditProgramValidator.validate(EditProgram(ops: [.rank1Damp(module: target, vectorKey: "u", alpha: 0.2)]))
            }
            #expect(err == .forbiddenTarget(target: target, kind: .multimodalTower))
            try EditProgramValidator.validate(
                EditProgram(ops: [.rank1Damp(module: target, vectorKey: "u", alpha: 0.2)]).withPolicy(targetScope: .includeMultimodal)
            )
        }

        let normWeight = "model.layers.0.input_layernorm.weight"
        let clipNormErr = #expect(throws: EditValidationError.self) {
            try EditProgramValidator.validate(EditProgram(ops: [.clip(tensor: normWeight, factor: 1.5)]))
        }
        if case .wholeTensorRescale(let target, _)? = clipNormErr {
            #expect(target == normWeight)
        } else {
            Issue.record("expected wholeTensorRescale on clip norm, got \(String(describing: clipNormErr))")
        }

        let rowsNormErr = #expect(throws: EditValidationError.self) {
            try EditProgramValidator.validate(EditProgram(ops: [.rows(tensor: normWeight, rowIndices: [0], valuesKey: "r")]))
        }
        if case .wholeTensorRescale(let target, _)? = rowsNormErr {
            #expect(target == normWeight)
        } else {
            Issue.record("expected wholeTensorRescale on rows norm, got \(String(describing: rowsNormErr))")
        }

        let shapes: [String: [Int]] = [
            "model.layers.0.router.per_expert_scale": [8],
            normWeight: [8],
            Self.qwenDownWeight: [4, 4],
        ]
        let splitExpertProg = EditProgram(ops: [
            .shift(tensor: "model.layers.0.router.per_expert_scale", start: 0, count: 4, valueKey: "a"),
            .shift(tensor: "model.layers.0.router.per_expert_scale", start: 4, count: 4, valueKey: "b"),
        ])
        let splitExpertErr = #expect(throws: EditValidationError.self) {
            try EditProgramValidator.validate(splitExpertProg, tensorShapes: shapes)
        }
        if case .wholeTensorRescale? = splitExpertErr {} else {
            Issue.record("expected wholeTensorRescale for unioned per_expert_scale shifts")
        }

        let splitMatchedProg = EditProgram(ops: [
            .shift(tensor: "model.layers.0.router.per_expert_scale", start: 0, count: 5, valueKey: "a"),
            .shiftMatched(pattern: "layers.*.router.per_expert_scale", start: 3, count: 5, valueKey: "b"),
        ])
        let splitMatchedErr = #expect(throws: EditValidationError.self) {
            try EditProgramValidator.validate(splitMatchedProg, tensorShapes: shapes)
        }
        if case .wholeTensorRescale? = splitMatchedErr {} else {
            Issue.record("expected wholeTensorRescale for overlapping shift + shiftMatched")
        }

        let splitNormProg = EditProgram(ops: [
            .shift(tensor: normWeight, start: 0, count: 4, valueKey: "a"),
            .shift(tensor: normWeight, start: 4, count: 4, valueKey: "b"),
        ])
        #expect(throws: EditValidationError.self) {
            try EditProgramValidator.validate(splitNormProg, tensorShapes: shapes)
        }

        let splitWeightProg = EditProgram(ops: [
            .shift(tensor: Self.qwenDownWeight, start: 0, count: 8, valueKey: "a"),
            .shift(tensor: Self.qwenDownWeight, start: 8, count: 8, valueKey: "b"),
        ])
        #expect(throws: EditValidationError.self) {
            try EditProgramValidator.validate(splitWeightProg, tensorShapes: shapes)
        }

        let repeatedPartialProg = EditProgram(ops: [
            .shift(tensor: "model.layers.0.router.per_expert_scale", start: 0, count: 4, valueKey: "a"),
            .shift(tensor: "model.layers.0.router.per_expert_scale", start: 0, count: 4, valueKey: "b"),
        ])
        try EditProgramValidator.validate(repeatedPartialProg, tensorShapes: shapes)
    }
}

extension SelfRewriteHardeningTests {
    @Test("EditAdapterMergePayload enforces source safetensors shapes, forbidden/scale/norm guards, and unioned shifts")
    func editAdapterMergePayloadEnforcesFullValidation() throws {
        let root = Self.tempDir("hardening-merge-val")
        defer { try? FileManager.default.removeItem(at: root) }
        let srcDir = root.appending(component: "src")
        try FileManager.default.createDirectory(at: srcDir, withIntermediateDirectories: true)

        let shardURL = srcDir.appending(component: "model.safetensors")
        let sourceArrays: [String: MLXArray] = [
            "model.layers.0.self_attn.o_proj.weight": MLXArray.zeros([8, 8], dtype: .float32),
            "model.layers.0.input_layernorm.weight": MLXArray.ones([8], dtype: .float32),
            "model.layers.0.router.per_expert_scale": MLXArray.ones([8], dtype: .float32),
            "model.layers.0.experts.switch_glu.gate_proj.weight": MLXArray.zeros([2, 8, 8], dtype: .float32),
            "model.embed_tokens.weight": MLXArray.zeros([16, 8], dtype: .float32),
            "visual.blocks.0.attn.qkv.weight": MLXArray.zeros([8, 8], dtype: .float32),
        ]
        try save(arrays: sourceArrays, url: shardURL)
        let keys = Dictionary(uniqueKeysWithValues: sourceArrays.keys.map { ($0, shardURL) })

        let invalidPrograms: [(String, EditProgram, [String: MLXArray])] = [
            ("visual-clip", EditProgram(approval: .approved, ops: [.clip(tensor: "visual.blocks.0.attn.qkv.weight", factor: 1.5)]), [:]),
            ("embed-rank1", EditProgram(approval: .approved, ops: [.rank1Damp(module: "model.embed_tokens", vectorKey: "u", alpha: 0.2)]), ["u": MLXArray.ones([16])]),
            ("norm-clip", EditProgram(approval: .approved, ops: [.clip(tensor: "model.layers.0.input_layernorm.weight", factor: 1.5)]), [:]),
            ("norm-rows", EditProgram(approval: .approved, ops: [.rows(tensor: "model.layers.0.input_layernorm.weight", rowIndices: [0], valuesKey: "r")]), ["r": MLXArray.ones([1])]),
            ("3d-clip", EditProgram(approval: .approved, ops: [.clip(tensor: "model.layers.0.experts.switch_glu.gate_proj.weight", factor: 1.5)]), [:]),
            ("full-norm-shift", EditProgram(approval: .approved, ops: [
                .shift(tensor: "layers.0.input_layernorm.weight", start: 0, count: 4, valueKey: "a"),
                .shift(tensor: "model.layers.0.input_layernorm.weight", start: 4, count: 4, valueKey: "b"),
            ]), ["a": MLXArray.ones([4]), "b": MLXArray.ones([4])]),
            ("full-expert-scale", EditProgram(approval: .approved, ops: [
                .shift(tensor: "model.layers.0.router.per_expert_scale", start: 0, count: 8, valueKey: "v"),
            ]), ["v": MLXArray.ones([8])]),
            ("full-weight-shift", EditProgram(approval: .approved, ops: [
                .shift(tensor: "model.layers.0.self_attn.o_proj.weight", start: 0, count: 64, valueKey: "w"),
            ]), ["w": MLXArray.ones([64])]),
        ]

        for (label, prog, tensors) in invalidPrograms {
            let dir = root.appending(component: "bad-\(label)")
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try JSONEncoder().encode(prog).write(to: dir.appending(component: EditAdapter.programFile))
            let saveArrays = tensors.isEmpty ? [EditAdapter.emptySentinelKey: MLXArray.zeros([1], dtype: .float32)] : tensors
            try save(arrays: saveArrays, url: dir.appending(component: EditAdapter.weightsFile))
            #expect(throws: WeightConverter.Failure.self, "\(label)") {
                _ = try EditAdapterMergePayload.load(directory: dir, keys: keys)
            }
        }

        let validDir = root.appending(component: "ok-partial")
        try EditAdapter(
            program: EditProgram(approval: .approved, ops: [.shift(tensor: "model.layers.0.router.per_expert_scale", start: 1, count: 2, valueKey: "v")]),
            tensors: ["v": MLXArray([Float(0.25), Float(-0.25)])]
        ).save(to: validDir)
        let okPayload = try EditAdapterMergePayload.load(directory: validDir, keys: keys)
        #expect(okPayload.tensorOps["model.layers.0.router.per_expert_scale"]?.count == 1)
    }

    @Test("ModelSkeletonBuilder & EditOpExecutor preserve MACaQ levels, codebook, switch specs, and kernel flags")
    func macaqLevelsAndVQPreservedInSkeletonAndBiasShift() throws {
        let bias = MLXArray.zeros([64], dtype: .bfloat16)
        let lvLinear = Self.makeMACaQLevelsLinear(outputs: 64, inputs: 64, bias: bias)
        let vqLinear = Self.makeMACaQVQLinear(outputs: 64, inputs: 64, bias: bias)
        let x2d = MLXRandom.normal([2, 64], dtype: .bfloat16, key: MLXRandom.key(910))

        let lvClone = try #require(ModelSkeletonBuilder.cloneLeafSharingArrays(lvLinear) as? MACaQQuantizedLinear)
        #expect(lvClone.levels != nil)
        #expect(Self.maxAbsDiff(lvClone(x2d).asType(.float32).asArray(Float.self), lvLinear(x2d).asType(.float32).asArray(Float.self)) == 0)

        let vqClone = try #require(ModelSkeletonBuilder.cloneLeafSharingArrays(vqLinear) as? MACaQQuantizedLinear)
        #expect(vqClone.codebook != nil)
        #expect(Self.maxAbsDiff(vqClone(x2d).asType(.float32).asArray(Float.self), vqLinear(x2d).asType(.float32).asArray(Float.self)) == 0)

        let lvModel = try TinyModel.make(.gemma4)
        try MLXInferenceEngine.replace(Self.gemmaOProj, with: lvLinear, in: lvModel)
        var ctx = EditOpExecutor.ExecutionContext()
        let biasDelta = MLXArray([Float](repeating: 0.5, count: 64))
        _ = try EditOpExecutor.execute(
            program: EditProgram(ops: [.shift(tensor: Self.gemmaOProj + ".bias", start: 0, count: 64, valueKey: "bd")]),
            tensors: ["bd": biasDelta],
            on: lvModel,
            context: &ctx
        )
        let shiftedLV = try #require(lvModel.namedModules().first(where: { $0.0 == Self.gemmaOProj })?.1 as? MACaQQuantizedLinear)
        #expect(shiftedLV.levels != nil)

        let lvSwitch = Self.makeMACaQLevelsSwitch(experts: 2, outputs: 32, inputs: 64)
        let vqSwitch = Self.makeMACaQVQSwitch(experts: 2, outputs: 32, inputs: 64)
        let sx = MLXRandom.normal([1, 2, 1, 64], dtype: .bfloat16, key: MLXRandom.key(911))
        let sIdx = MLXArray([Int32(0), 1], [1, 2])

        let lvSwClone = try #require(ModelSkeletonBuilder.cloneSwitchSharingArrays(lvSwitch) as? MACaQSwitchLinear)
        #expect(lvSwClone.levels?.shape == lvSwitch.levels?.shape)
        #expect(!lvSwClone.useLearnedLevelsKernel)
        #expect(Self.maxAbsDiff(lvSwClone(sx, sIdx).asType(.float32).asArray(Float.self), lvSwitch(sx, sIdx).asType(.float32).asArray(Float.self)) == 0)

        let vqSwClone = try #require(ModelSkeletonBuilder.cloneSwitchSharingArrays(vqSwitch) as? MACaQSwitchLinear)
        #expect(vqSwClone.codebook?.shape == vqSwitch.codebook?.shape)
        #expect(!vqSwClone.useVectorCodebookKernel)
        #expect(Self.maxAbsDiff(vqSwClone(sx, sIdx).asType(.float32).asArray(Float.self), vqSwitch(sx, sIdx).asType(.float32).asArray(Float.self)) == 0)
    }
}

extension SelfRewriteHardeningTests {
    @Test("PVTuner.requantizeModel excludes NVFP4 globalScale under affine and computes per-expert globalScale under nvfp4")
    func pvTunerSwitchNVFP4GlobalScalePreservation() throws {
        let moeAffine = try TinyModel.make(.gemma4Moe) as Module
        quantize(model: moeAffine, groupSize: 32, bits: 4, mode: .affine) { path, mod in
            PVTuner.textBlockIndex(path) != nil && (mod is SwitchLinear || (mod as? Linear)?.shape.1.isMultiple(of: 32) == true)
        }
        try PVTuner.requantizeModel(moeAffine, bits: 4, groupSize: 16, mode: .nvfp4)
        let nvSwitch = try #require(moeAffine.namedModules().first { $0.1 is QuantizedSwitchLinear }?.1 as? QuantizedSwitchLinear)
        #expect(nvSwitch.mode == .nvfp4 && nvSwitch.globalScale != nil)
        #expect(nvSwitch.globalScale?.ndim == 1)

        let beforeGS = try #require(nvSwitch.globalScale?.asType(.float32).asArray(Float.self))
        try PVTuner.requantizeModel(moeAffine, bits: 3, groupSize: 32, mode: .affine)
        let preservedSwitch = try #require(moeAffine.namedModules().first { $0.1 is QuantizedSwitchLinear }?.1 as? QuantizedSwitchLinear)
        #expect(preservedSwitch.mode == .nvfp4)
        #expect(preservedSwitch.globalScale?.asType(.float32).asArray(Float.self) == beforeGS)
    }

    @Test("QAT STE wrappers and QATDirectoryRefiner reject macaq-vq codebook layers")
    func qatRejectsMacaqVectorCodebook() async throws {
        let vqLinear = Self.makeMACaQVQLinear(outputs: 32, inputs: 64, bias: nil)
        #expect(QATLayerCodec.inferGrid(from: vqLinear) == nil)
        #expect(QATSteLinear(wrapping: vqLinear) == nil)

        let vqSwitch = Self.makeMACaQVQSwitch(experts: 2, outputs: 32, inputs: 64)
        #expect(QATSteSwitchLinear(wrapping: vqSwitch, maxExperts: 4) == nil)

        let dir = Self.tempDir("hardening-qat-vq")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var spec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
        spec.codebookSize = 16
        let manifest = MACaQNativeLoader.Manifest(alpha: 1.0, modules: ["model.layers.0.mlp.down_proj": spec])
        let cfg: [String: Any] = [
            "model_type": "qwen3",
            MACaQNativeLoader.configKey: try JSONSerialization.jsonObject(with: JSONEncoder().encode(manifest)),
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appending(component: "config.json"))
        await #expect(throws: BasaltError.self) {
            try await QATDirectoryRefiner.validateDirectory(dir)
        }
    }

    @Test("ServeCommand MCP cloud editor honors request.maxEditorTokens >= 128 and SelfEditCommand defaults match 1024/4096")
    func editorMaxTokensAlignmentBetweenCLIAndServeMCP() async throws {
        let dir = Self.tempDir("hardening-tok-align")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let practiceURL = dir.appending(component: "practice.jsonl")
        try Data((#"{"id":"p1","prompt":"2+2","answer":"4"}"# + "\n").utf8).write(to: practiceURL)

        let localCmd = try SelfEditCommand.parse([
            "--experimental-self-rewrite", "--model", dir.path, "--practice", practiceURL.path,
        ])
        let localPrepared = try localCmd.prepareHarness(sessionId: "loc")
        let localBuilt = try localCmd.buildLiveRequest(sessionId: "loc", prepared: localPrepared, modelPath: dir.path)
        #expect(localBuilt.config.session.maxEditorTokens == 1024)

        let cloudCmd = try SelfEditCommand.parse([
            "--experimental-self-rewrite", "--model", dir.path, "--practice", practiceURL.path,
            "--editor", "cloud:gemini/gemini-2.5-pro", "--allow-cloud-editor",
        ])
        let cloudPrepared = try cloudCmd.prepareHarness(sessionId: "cld")
        let cloudBuilt = try cloudCmd.buildLiveRequest(
            sessionId: "cld", prepared: cloudPrepared, modelPath: dir.path,
            environment: ["GEMINI_API_KEY": "test-key"]
        )
        #expect(cloudBuilt.config.session.maxEditorTokens == 4096)

        var req512 = SelfEditRunRequest(
            sessionId: "mcp-512",
            split: localPrepared.split,
            taskMode: .improve,
            scope: .textBackboneOnly,
            budget: try SelfRewriteBudget(maxForwardPasses: 4, maxToolCalls: 4),
            transcriptURL: dir.appending(component: "t.jsonl")
        )
        req512.allowCloudEditor = true
        req512.maxEditorTokens = 512
        let mcp512 = try #require(
            ServeCommand.makeMCPCloudEditor(
                request: req512, editorSpec: "cloud:gemini/gemini-2.5-pro",
                environment: ["GEMINI_API_KEY": "test-key"]
            ) as? GeminiCloudEditor
        )
        #expect(await mcp512.maxTokensPerTurn == 512)

        var reqSmall = req512
        reqSmall.maxEditorTokens = 32
        let mcpSmall = try #require(
            ServeCommand.makeMCPCloudEditor(
                request: reqSmall, editorSpec: "cloud:gemini/gemini-2.5-pro",
                environment: ["GEMINI_API_KEY": "test-key"]
            ) as? GeminiCloudEditor
        )
        #expect(await mcpSmall.maxTokensPerTurn == 128)
    }
}
