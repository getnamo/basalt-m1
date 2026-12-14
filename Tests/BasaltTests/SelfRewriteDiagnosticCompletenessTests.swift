import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Self-rewrite diagnostic and operand completeness (#1071)", .serialized)
struct SelfRewriteDiagnosticCompletenessTests {
    private static let downWeight = "model.layers.1.mlp.down_proj.weight"
    private static let downModule = "model.layers.1.mlp.down_proj"
    private static let oWeight = "model.layers.1.self_attn.o_proj.weight"
    private static let oModule = "model.layers.1.self_attn.o_proj"

    private static func tempDir(_ prefix: String) -> URL {
        FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
    }

    private static func denseMatrix(_ name: String, in model: Module) throws -> MLXArray {
        let dense = try SelfRewriteSessionDriver.resolveMatrix(name, in: model)
        eval(dense)
        return dense
    }

    private static func effectiveMatrix(_ weightName: String, in model: Module) throws -> MLXArray {
        let path = String(weightName.dropLast(".weight".count))
        let module = try #require(model.namedModules().first(where: { $0.0 == path })?.1)
        if let lora = module as? LoRALayer, let fused = lora.fused() as? Linear {
            let dense = TensorPacker.dense(fused).asType(.float32)
            eval(dense)
            return dense
        }
        return try denseMatrix(weightName, in: model)
    }

    private static func makeProblems() -> PairedDatasetSplit {
        let p1 = PairedProblem(id: "p1", prompt: "alpha one", expectedAnswer: "1")
        let p2 = PairedProblem(id: "p2", prompt: "beta two", expectedAnswer: "2")
        let r1 = PairedProblem(id: "r1", prompt: "gamma three", expectedAnswer: "3")
        return PairedDatasetSplit(practice: [p1, p2], reserved: [r1])
    }

    private static func makeEvalSpec(
        maxTokens: Int = 6,
        artifactDirectory: URL? = nil
    ) -> PairedEvaluationSpec {
        let cfg = PairedTestRunConfig(seeds: [42], maxTokens: maxTokens, temperature: 0.0, budgetCost: 1)
            .withArtifactDirectory(artifactDirectory)
        return PairedEvaluationSpec(
            encode: { text in
                let bytes = Array(text.utf8.prefix(16)).map { max(1, Int($0) % 64) }
                return bytes.isEmpty ? [1, 2, 3] : bytes
            },
            decode: { ids in ids.map(String.init).joined(separator: " ") },
            grader: AlwaysPassGrader(),
            config: cfg
        )
    }

    private struct AlwaysPassGrader: PairedAnswerGrader {
        func grade(response: String, problem: PairedProblem) -> PairedGradeResult {
            PairedGradeResult(passed: !response.isEmpty, score: response.isEmpty ? 0 : 1, extractedAnswer: "ok")
        }
    }

    private actor ScriptedEditor: EditSessionEditor {
        let editorLabel = "scripted"
        private var turns: [EditEditorTurn]
        private var cursor = 0
        var seenTranscripts: [[EditSessionTranscriptEntry]] = []

        init(turns: [EditEditorTurn]) {
            self.turns = turns
        }

        func nextTurn(
            transcript: [EditSessionTranscriptEntry],
            remainingBudget: SelfRewriteBudget
        ) async throws -> EditEditorTurn {
            seenTranscripts.append(transcript)
            guard cursor < turns.count else {
                return EditEditorTurn(rationale: "fallback withdraw", action: .withdraw(rationale: "done"))
            }
            defer { cursor += 1 }
            return turns[cursor]
        }
    }

    private struct MockChatTokenizer: MLXLMCommon.Tokenizer {
        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            text.utf8.map { max(1, Int($0) % 32) }
        }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            tokenIds.map(String.init).joined(separator: " ")
        }
        func convertTokenToId(_ token: String) -> Int? { 1 }
        func convertIdToToken(_ id: Int) -> String? { "t\(id)" }
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            if let flag = additionalContext?["enable_thinking"] as? Bool {
                return flag ? [99, 100] : [10, 11]
            }
            return [10, 11]
        }
    }
}

extension SelfRewriteDiagnosticCompletenessTests {
    @Test("shiftMatched shifts every matched GDN dt_bias across Qwen3.5 layers, preserves original, and undoes bit-for-bit")
    func shiftMatchedBulkAndUndo() throws {
        let original = try TinyModel.make(.qwen35)
        let baselineFP = ParameterFingerprint.capture(of: original)
        let dtBiasKeys = original.parameters().flattened().map(\.0).filter {
            EditProgramValidator.matchesPattern($0, pattern: "layers.*.linear_attn.dt_bias")
        }.sorted()
        #expect(!dtBiasKeys.isEmpty)
        let beforeMap: [String: [Float]] = Dictionary(uniqueKeysWithValues: dtBiasKeys.compactMap { key in
            guard let arr = original.parameters().flattened().first(where: { $0.0 == key })?.1 else { return nil }
            eval(arr)
            return (key, arr.asType(.float32).flattened().asArray(Float.self))
        })

        var copy = try WeightCopy.makeSync(from: original)
        let program = EditProgram(ops: [
            .shiftMatched(pattern: "layers.*.linear_attn.dt_bias", start: 0, count: 1, valueKey: "delta")
        ])
        let delta = MLXArray([Float(0.5)])
        let metrics = try copy.apply(program, tensors: ["delta": delta], verifying: original)
        #expect(metrics.count == 1)
        #expect(ParameterFingerprint.capture(of: original).aggregateHash == baselineFP.aggregateHash)

        let copyModel = try copy.model
        for key in dtBiasKeys {
            let afterArr = try #require(copyModel.parameters().flattened().first(where: { $0.0 == key })?.1)
            eval(afterArr)
            let after = afterArr.asType(.float32).flattened().asArray(Float.self)
            let before = try #require(beforeMap[key])
            #expect(abs(after[0] - (before[0] + 0.5)) < 1e-4)
            if before.count > 1 {
                #expect(after[1] == before[1])
            }
        }

        try copy.undoLast(verifying: original)
        for key in dtBiasKeys {
            let revertedArr = try #require(copyModel.parameters().flattened().first(where: { $0.0 == key })?.1)
            eval(revertedArr)
            let reverted = revertedArr.asType(.float32).flattened().asArray(Float.self)
            let before = try #require(beforeMap[key])
            #expect(reverted.map(\.bitPattern) == before.map(\.bitPattern))
        }
        try copy.release(verifying: original)
    }

    @Test("EditProgramValidator enforces wildcard safety on shift_matched against forbidden targets and missing matches")
    func shiftMatchedValidationGuards() throws {
        let shapes: [String: [Int]] = [
            "model.embed_tokens.weight": [32, 16],
            "model.layers.0.input_layernorm.weight": [16],
            "model.layers.0.linear_attn.dt_bias": [4],
        ]
        let forbiddenProg = EditProgram(ops: [.shiftMatched(pattern: "model.*.weight", start: 0, count: 1, valueKey: "d")])
        #expect(throws: EditValidationError.self) {
            try EditProgramValidator.validate(forbiddenProg, tensorShapes: shapes, tensorValues: ["d": [0.1]])
        }
        let noMatchProg = EditProgram(ops: [.shiftMatched(pattern: "layers.*.missing_bias", start: 0, count: 1, valueKey: "d")])
        #expect(throws: EditValidationError.missingTensor(key: "layers.*.missing_bias")) {
            try EditProgramValidator.validate(noMatchProg, tensorShapes: shapes, tensorValues: ["d": [0.1]])
        }
        let validProg = EditProgram(ops: [.shiftMatched(pattern: "layers.*.linear_attn.dt_bias", start: 0, count: 2, valueKey: "d")])
        try EditProgramValidator.validate(validProg, tensorShapes: shapes, tensorValues: ["d": [0.1, 0.2]])
    }
}

extension SelfRewriteDiagnosticCompletenessTests {
    @Test("registerConstant, registerSlice, and registerContrast drive rank1Damp on float weights within 1e-5")
    func registryOperandsAndContrastRank1Damp() async throws {
        let original = try TinyModel.make(.qwen35)
        let baseMatrix = try Self.denseMatrix(Self.downWeight, in: original)
        let beforeW = baseMatrix.asArray(Float.self)
        let (rows, cols) = (baseMatrix.dim(0), baseMatrix.dim(1))
        var uHost = [Float](repeating: 0, count: rows)
        uHost[0] = 0.6
        if rows > 1 { uHost[1] = 0.8 }
        let unitArray = MLXArray(uHost)
        let expected = baseMatrix - Float(0.25) * matmul(
            unitArray.reshaped(rows, 1),
            matmul(unitArray.reshaped(1, rows), baseMatrix)
        )
        eval(expected)

        let editor = ScriptedEditor(turns: Self.operandProgramTurns(rows: rows, uHost: uHost))
        let dir = Self.tempDir("diag-ops")
        defer { try? FileManager.default.removeItem(at: dir) }
        let cfg = SelfRewriteSessionConfig(
            sessionId: "diag-ops",
            budget: try SelfRewriteBudget(maxForwardPasses: 6, maxToolCalls: 10),
            outputDirectory: dir
        )
        let result = try await SelfRewriteSessionDriver.run(
            config: cfg, split: Self.makeProblems(), evalSpec: Self.makeEvalSpec(), editor: editor, original: original
        )
        #expect(result.budget.forwardPassesUsed == 2)
        if case .submitted(let why, _) = result.phase {
            #expect(why == "verified")
        } else {
            Issue.record("expected submitted phase, got \(result.phase)")
        }
        let afterW = try Self.denseMatrix(Self.downWeight, in: original).asArray(Float.self)
        #expect(afterW.map(\.bitPattern) == beforeW.map(\.bitPattern))

        let saved = try EditAdapter.from(directory: dir)
        try saved.load(into: original)
        let editedW = try Self.effectiveMatrix(Self.downWeight, in: original).asArray(Float.self)
        saved.unload(from: original)
        #expect(editedW.count == rows * cols)
        let maxDiff = zip(editedW, expected.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1
        #expect(maxDiff < 1e-5)
    }

    private static func operandProgramTurns(rows: Int, uHost: [Float]) -> [EditEditorTurn] {
        [
            EditEditorTurn(rationale: "const", action: .registerConstant(key: "u_const", values: uHost, shape: [rows])),
            EditEditorTurn(rationale: "contrast", action: .registerContrast(
                key: "u_contrast",
                positiveTexts: ["high entropy math", "long derivation"],
                negativeTexts: ["short reply", "direct integer"],
                layer: 0,
                aggregation: .meanTokens
            )),
            EditEditorTurn(rationale: "slice", action: .registerSlice(
                key: "bias_slice",
                tensor: "model.layers.0.linear_attn.dt_bias",
                slice: EditTensorSlice(start: 0, count: 2)
            )),
            EditEditorTurn(rationale: "damp", action: .applyEdit(EditProgram(ops: [
                .rank1Damp(module: Self.downModule, vectorKey: "u_const", alpha: 0.25)
            ]))),
            EditEditorTurn(rationale: "practice", action: .pairedPractice(problemIds: ["p1"], seeds: [42])),
            EditEditorTurn(rationale: "submit", action: .submit(rationale: "verified")),
        ]
    }

    @Test("scanOutliers detects 200x row damage at rank 1 and inspectTensor populates absMedian")
    func scanOutliersAndAbsMedian() async throws {
        let model = try TinyModel.make(.qwen35)
        let preInspect = try Gemma4SessionInspector.inspectTensor(Self.oWeight, in: model)
        #expect(preInspect.stats.absMedian != nil)

        let damage = try SelfRewriteRepairSpec(tensor: Self.oWeight, rows: [0], scale: 200.0)
        let adapter = try SelfRewriteSessionDriver.applyRepairDamage(damage, to: model)
        defer { adapter.unload(from: model) }

        let ranked = Gemma4SessionInspector.scanOutliers(in: model, filter: nil, topK: 5)
        #expect(!ranked.isEmpty)
        #expect(ranked[0].name == Self.oWeight)
        #expect(ranked[0].outlierRatio > 10.0)

        let filtered = Gemma4SessionInspector.scanOutliers(in: model, filter: "dt_bias", topK: 4)
        #expect(filtered.allSatisfy { $0.name.contains("dt_bias") })

        let editor = ScriptedEditor(turns: [
            EditEditorTurn(rationale: "scan", action: .scanOutliers(filter: nil, topK: 3)),
            EditEditorTurn(rationale: "stop", action: .withdraw(rationale: "inspected")),
        ])
        let res = try await SelfRewriteSessionDriver.run(
            config: SelfRewriteSessionConfig(sessionId: "scan", budget: try SelfRewriteBudget(maxToolCalls: 4)),
            split: Self.makeProblems(),
            evalSpec: Self.makeEvalSpec(),
            editor: editor,
            original: model
        )
        #expect(res.phase == .withdrawn(rationale: "inspected"))
        let transcripts = await editor.seenTranscripts
        let obs = try #require(transcripts.last?.last?.content)
        #expect(obs.contains(Self.oWeight))
    }
}

extension SelfRewriteDiagnosticCompletenessTests {
    @Test("RepetitionCompression, HiddenStatePeriodicity, and readHidden detect periodic trajectories on Qwen3.5 and Gemma4 MoE")
    func compressionAndPeriodicityDiagnostics() throws {
        let repeated = String(repeating: "Therefore the final step repeats indefinitely. ", count: 80)
        let ratio = RepetitionCompression.compressionRatio(repeated)
        #expect(ratio < 0.15)
        #expect(RepetitionCompression.isLooping(repeated))
        #expect(!RepetitionCompression.isLooping("short"))

        let basis: [[Float]] = [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]
        let seq = (0 ..< 16).map { basis[$0 % 4] }
        let profile = HiddenStatePeriodicity.lagProfile(vectors: seq, maxLag: 6)
        #expect(profile.bestLag == 4)
        #expect(profile.peakCosine > 0.99)

        let qwen = try TinyModel.make(.qwen35)
        let qwenReports = Gemma4SessionInspector.readHidden(
            model: qwen,
            tokensPerText: [[1, 2, 3, 4, 5, 6, 7, 8]],
            layers: [0],
            mode: .periodicityLag(lastK: 6, maxLag: 3)
        )
        #expect(qwenReports.count == 1)
        #expect(qwenReports[0].positionCount == 6)
        #expect(qwenReports[0].periodicity?.bestLag != nil)

        let gemma = try TinyModel.make(.gemma4Moe)
        let meanReports = Gemma4SessionInspector.readHidden(
            model: gemma,
            tokensPerText: [[1, 2, 3, 4]],
            layers: [0],
            mode: .meanAnswer
        )
        #expect(meanReports.count == 1 && meanReports[0].meanVectorNorm != nil)
        let strideReports = Gemma4SessionInspector.readHidden(
            model: gemma,
            tokensPerText: [[1, 2, 3, 4, 5]],
            layers: [0],
            mode: .strideK(2)
        )
        #expect(strideReports[0].positionCount == 3)
    }

    @Test("Starting diagnosis writes 0600 census.jsonl, reports cut/loop metrics, and populates Turn 0 observation")
    func startingDiagnosisCensusAndArtifactPermissions() async throws {
        let dir = Self.tempDir("census")
        defer { try? FileManager.default.removeItem(at: dir) }
        let model = try TinyModel.make(.qwen35)
        let editor = ScriptedEditor(turns: [
            EditEditorTurn(rationale: "quit", action: .withdraw(rationale: "observed census"))
        ])
        let cfg = SelfRewriteSessionConfig(
            sessionId: "census-test",
            budget: try SelfRewriteBudget(maxForwardPasses: 4, maxToolCalls: 4),
            outputDirectory: dir
        ).withStartingDiagnosisCount(2).withArtifactDirectory(dir)
        let result = try await SelfRewriteSessionDriver.run(
            config: cfg,
            split: Self.makeProblems(),
            evalSpec: Self.makeEvalSpec(maxTokens: 3, artifactDirectory: dir),
            editor: editor,
            original: model
        )
        #expect(result.phase == .withdrawn(rationale: "observed census"))
        let transcripts = await editor.seenTranscripts
        let firstObs = try #require(transcripts.first?.first?.content)
        #expect(firstObs.contains("cut_rate") && firstObs.contains("finished_accuracy") && firstObs.contains("census.jsonl"))

        let censusURL = dir.appending(component: "census.jsonl")
        let data = try Data(contentsOf: censusURL)
        let lines = String(decoding: data, as: UTF8.self).split(separator: "\n")
        #expect(lines.count == 2)
        let attrs = try FileManager.default.attributesOfItem(atPath: censusURL.path)
        let perms = (attrs[.posixPermissions] as? NSNumber)?.intValue
        #expect(perms == 0o600)
    }
}

extension SelfRewriteDiagnosticCompletenessTests {
    @Test("parseJSON strips through final closing thinking tag when opener is omitted and honors enableThinking chat template")
    func thinkGuardAndChatTemplateThinking() throws {
        let preOpened = """
            reasoning with {"fake": true} inside thought block
            </think>
            {"rationale":"clean","action":{"scanOutliers":{"filter":"norm","topK":5}},"costUSD":0}
            """
        let parsed = try EditEditorTurn.parseJSON(from: preOpened)
        #expect(parsed.action == .scanOutliers(filter: "norm", topK: 5))

        let multipleClosers = """
            first {"a":1} </thought> second {"b":2} </think> {"rationale":"final","action":{"readHidden":{"texts":["hi"],"layers":[0],"mode":{"lastK":{"_0":4}}}},"costUSD":0}
            """
        let parsed2 = try EditEditorTurn.parseJSON(from: multipleClosers)
        #expect(parsed2.action == .readHidden(texts: ["hi"], layers: [0], mode: .lastK(4)))

        let tokenizer = MockChatTokenizer()
        let off = MLXInferenceEngine.encodeChatPrompt("hi", tokenizer: tokenizer, enableThinking: false)
        let on = MLXInferenceEngine.encodeChatPrompt("hi", tokenizer: tokenizer, enableThinking: true)
        #expect(off == [10, 11] && on == [99, 100])
    }

    @Test("Quantized contrast+rank1Damp adjoint, operand error guards, and PairedTestStatistics cut/loop aggregation work end to end")
    func quantizedContrastErrorGuardsAndSummaryStats() async throws {
        let model = try TinyModel.make(.qwen35)
        model.update(parameters: model.parameters().mapValues { $0.asType(.float16) })
        quantize(model: model, groupSize: 32, bits: 4)
        try model.prepare()
        eval(model)

        let editor = ScriptedEditor(turns: [
            EditEditorTurn(rationale: "bad const nan", action: .registerConstant(key: "bad_nan", values: [.nan], shape: nil)),
            EditEditorTurn(rationale: "bad const shape", action: .registerConstant(key: "bad_shape", values: [1, 2], shape: [3])),
            EditEditorTurn(rationale: "reset streak", action: .describeModel),
            EditEditorTurn(rationale: "bad slice", action: .registerSlice(key: "bad_s", tensor: "model.layers.0.linear_attn.dt_bias", slice: EditTensorSlice(start: 9999, count: 2))),
            EditEditorTurn(rationale: "contrast", action: .registerContrast(
                key: "q_dir",
                positiveTexts: ["alpha"],
                negativeTexts: ["beta"],
                layer: 0,
                aggregation: .lastToken
            )),
            EditEditorTurn(rationale: "apply on quantized", action: .applyEdit(EditProgram(ops: [
                .rank1Damp(module: Self.downModule, vectorKey: "q_dir", alpha: 0.15)
            ]))),
            EditEditorTurn(rationale: "practice", action: .pairedPractice(problemIds: ["p1"], seeds: [42])),
            EditEditorTurn(rationale: "submit", action: .submit(rationale: "quantized ok")),
        ])
        let res = try await SelfRewriteSessionDriver.run(
            config: SelfRewriteSessionConfig(sessionId: "q-ops", budget: try SelfRewriteBudget(maxForwardPasses: 4, maxToolCalls: 10)),
            split: Self.makeProblems(),
            evalSpec: Self.makeEvalSpec(),
            editor: editor,
            original: model
        )
        if case .submitted(let why, _) = res.phase {
            #expect(why == "quantized ok")
        } else {
            Issue.record("expected submitted phase, got \(res.phase)")
        }

        let samples = [
            PairedSamplePair(
                problemId: "a", seed: 1,
                baseGrade: PairedGradeResult(passed: false),
                editedGrade: PairedGradeResult(passed: true),
                metrics: PairedSampleMetrics(baseTokens: 100, editedTokens: 40, baseWasCut: true, editedWasCut: false, baseIsLooping: true, editedIsLooping: false)
            ),
            PairedSamplePair(
                problemId: "b", seed: 1,
                baseGrade: PairedGradeResult(passed: true),
                editedGrade: PairedGradeResult(passed: true),
                metrics: PairedSampleMetrics(baseTokens: 50, editedTokens: 50, baseWasCut: false, editedWasCut: false, baseIsLooping: false, editedIsLooping: false)
            ),
        ]
        let summary = PairedTestStatistics.summarize(samples)
        #expect(summary.baseCutRate == 0.5 && summary.editedCutRate == 0.0)
        #expect(summary.baseLoopRate == 0.5 && summary.editedLoopRate == 0.0)
        #expect(summary.meanBaseTokens == 75.0 && summary.meanEditedTokens == 45.0)
        #expect((summary.cutStandardError ?? 0) > 0)
    }
}
