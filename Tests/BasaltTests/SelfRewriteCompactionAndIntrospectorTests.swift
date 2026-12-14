import Foundation
import Testing
@testable import BasaltCloud
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private actor SnapshotRecordingEditor: EditSessionEditor {
    let editorLabel = "snapshot-recorder"
    private var turns: [EditEditorTurn]
    private var index = 0
    private(set) var snapshots: [SelfRewriteContextSnapshot] = []

    init(_ turns: [EditEditorTurn]) {
        self.turns = turns
    }

    func nextTurn(
        transcript: [EditSessionTranscriptEntry],
        remainingBudget: SelfRewriteBudget
    ) async throws -> EditEditorTurn {
        try await nextTurn(snapshot: SelfRewriteContextSnapshot(budget: remainingBudget, entries: transcript))
    }

    func nextTurn(snapshot: SelfRewriteContextSnapshot) async throws -> EditEditorTurn {
        snapshots.append(snapshot)
        guard index < turns.count else {
            return EditEditorTurn(rationale: "done", action: .withdraw(rationale: "eof"))
        }
        defer { index += 1 }
        return turns[index]
    }
}

@Suite("Self-rewrite compaction, failure diagnosis hints, and Introspector context resets (#1073)")
struct SelfRewriteCompactionAndIntrospectorTests {
    static let textOProj = "model.layers.0.self_attn.o_proj"

    static func encode(_ text: String) -> [Int] {
        ByteTokenizer().encode(text: text, addSpecialTokens: false) + [ByteTokenizer.endOfUserTurn]
    }

    static func decode(_ tokens: [Int]) -> String {
        ByteTokenizer().decode(tokenIds: tokens)
    }

    static func makeSplit() -> PairedDatasetSplit {
        PairedDatasetSplit(
            practice: [PairedProblem(id: "pr-1", prompt: "2+2", expectedAnswer: "4")],
            reserved: [PairedProblem(id: "res-1", prompt: "RESERVED PRIVATE PROMPT 887766554433", expectedAnswer: "9")]
        )
    }

    static func makeSpec() -> PairedEvaluationSpec {
        PairedEvaluationSpec(
            encode: encode,
            decode: decode,
            grader: MathAnswerGrader(),
            config: PairedTestRunConfig(seeds: [5], maxTokens: 3, temperature: 0.0, stopTokenIds: [ByteTokenizer.endOfUserTurn], budgetCost: 1)
        )
    }
}

extension SelfRewriteCompactionAndIntrospectorTests {
    @Test("SelfRewritePromptFormatter resets oversized history while preserving task, notes, fingerprint, edits, pass log, and last observation")
    func compactionPreservesStateAndInjectsBudget() throws {
        var budget = try SelfRewriteBudget(maxForwardPasses: 10, maxToolCalls: 20, maxReservedTests: 1, maxEditApplies: 4)
        try budget.consumeForwardPasses(4)
        var core = SelfRewriteSessionCore(sessionId: "s-compact", baseModelFingerprint: "fp-gemma4-99", budget: budget)

        let e1 = try core.beginAction(EditEditorTurn(rationale: "write notes", action: .updateNotes(notes: "L18 dt_bias shifts loop rate down")))
        let notesAccepted = core.updateNotes("L18 dt_bias shifts loop rate down", expectedEpoch: e1)
        let staleNotesRejected = !core.updateNotes("stale note", expectedEpoch: e1 - 1)
        #expect(notesAccepted && staleNotesRejected)

        let e2 = try core.beginAction(EditEditorTurn(rationale: "clip candidate", action: .applyEdit(EditProgram(ops: [.clip(tensor: "\(Self.textOProj).weight", factor: 2.0)]))))
        let bigObservation = String(repeating: "observation-payload-", count: 120)
        core.appendObservation(bigObservation)
        _ = try core.completeEdit(program: EditProgram(ops: [.clip(tensor: "\(Self.textOProj).weight", factor: 2.0)]), expectedEpoch: e2)
        var pass = PassSummaryEntry(turnIndex: 2, kind: "practice", deltaAccuracy: 0.25, standardError: 0.08, note: "4 practice")
        pass.wrongToRight = 2
        pass.rightToWrong = 0
        _ = core.recordPassSummary(pass, expectedEpoch: e2)
        let lastObsText = #"{"tensor":"model.layers.0.self_attn.o_proj.weight","delta":0.25}"#
        core.appendObservation(lastObsText)

        #expect(core.transcript[0].actionSummary == "updateNotes(33 chars)")
        let legacyData = Data(#"{"turnIndex":0,"role":"tool","content":"ok"}"#.utf8)
        let decodedLegacy = try JSONDecoder().decode(EditSessionTranscriptEntry.self, from: legacyData)
        #expect(decodedLegacy.actionSummary == nil && decodedLegacy.content == "ok")

        var snapshot = SelfRewriteContextSnapshot(from: core, practiceIds: ["pr-1"], elapsedSeconds: 12.4, timeUp: false)
        snapshot.taskDescription = "Reduce non-looping cut rate on Qwen35"
        let compacted = SelfRewritePromptFormatter.compactContextIfNeeded(snapshot: snapshot, maxContextTokens: 320)

        #expect(compacted.wasCompacted)
        #expect(!compacted.isFinalTurn)
        #expect(compacted.systemPrompt.contains("forward passes used 4 of 10"))
        #expect(compacted.systemPrompt.contains("turn \(core.transcript.count)"))
        #expect(compacted.systemPrompt.contains("time used 12s"))

        let resetContent = compacted.entries.first?.content ?? ""
        #expect(resetContent.contains("Reduce non-looping cut rate on Qwen35"))
        #expect(resetContent.contains("fp-gemma4-99"))
        #expect(resetContent.contains("L18 dt_bias shifts loop rate down"))
        #expect(resetContent.contains("clip(model.layers.0.self_attn.o_proj.weight, 2.0)"))
        #expect(resetContent.contains("practice"))
        #expect(compacted.entries.last?.content.contains("delta") == true)

        var exhaustedSnapshot = snapshot
        exhaustedSnapshot.timeUp = true
        let finalPrompt = SelfRewritePromptFormatter.formatCompactedPrompt(snapshot: exhaustedSnapshot, maxContextTokens: 320)
        #expect(finalPrompt.context.isFinalTurn)
        #expect(finalPrompt.prompt.contains("time is up: reply now"))
    }

    @Test("CloudPrivacyFence rejects private strings, paths, and raw numeric arrays across compacted working notes and summaries")
    func privacyFenceValidatesCompactedCloudPayloads() async throws {
        var budget = try SelfRewriteBudget(maxForwardPasses: 6, maxToolCalls: 12)
        try budget.consumeForwardPasses(1)
        var snapshot = SelfRewriteContextSnapshot(baseModelFingerprint: "fp-safe", budget: budget, entries: [
            EditSessionTranscriptEntry(turnIndex: 0, role: "tool", actionSummary: "describeModel", content: "{\"token\":\"sk-or-v1-1234567890abcdef1234567890abcdef\"}"),
        ])
        snapshot.workingNotes = "Inspect /Users/alice/secret.safetensors next"
        let compactedPath = SelfRewritePromptFormatter.compactContextIfNeeded(snapshot: snapshot, maxContextTokens: 300)
        #expect(throws: SelfRewriteSessionError.self) {
            _ = try CloudPrivacyFence.sanitizeCompactedContext(compactedPath)
        }

        snapshot.workingNotes = "Saw RESERVED PRIVATE PROMPT 887766554433 in split"
        let compactedSecret = SelfRewritePromptFormatter.compactContextIfNeeded(snapshot: snapshot, maxContextTokens: 300)
        #expect(throws: SelfRewriteSessionError.self) {
            _ = try CloudPrivacyFence.sanitizeCompactedContext(compactedSecret, privateStrings: ["RESERVED PRIVATE PROMPT 887766554433"])
        }

        let bigArray = "[" + (0 ..< 70).map { String($0) }.joined(separator: ",") + "]"
        snapshot.workingNotes = "weights=\(bigArray)"
        let compactedArray = SelfRewritePromptFormatter.compactContextIfNeeded(snapshot: snapshot, maxContextTokens: 800)
        #expect(throws: SelfRewriteSessionError.self) {
            _ = try CloudPrivacyFence.sanitizeSnapshot(snapshot)
        }
        #expect(throws: SelfRewriteSessionError.self) {
            _ = try CloudPrivacyFence.sanitizeCompactedContext(compactedArray)
        }

        snapshot.workingNotes = "Layer 0 o_proj outlier damped safely"
        let cleanCompacted = SelfRewritePromptFormatter.compactContextIfNeeded(snapshot: snapshot, maxContextTokens: 300)
        let sanitized = try CloudPrivacyFence.sanitizeCompactedContext(cleanCompacted, privateStrings: ["RESERVED PRIVATE PROMPT 887766554433"])
        #expect(!sanitized.entries.map(\.content).joined().contains("1234567890abcdef"))

        let replyJSON = #"{"rationale":"continue","action":{"updateNotes":{"notes":"kept note"}}}"#
        let chatData = try JSONSerialization.data(withJSONObject: [
            "id": "c-1",
            "model": "gemini-2.5-pro",
            "choices": [["message": ["role": "assistant", "content": replyJSON], "finish_reason": "stop"]],
            "usage": ["prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65, "cost": 0.02],
        ])
        let host = StubURLProtocol.host { _, _ in (200, ["Content-Type": "application/json"], chatData) }
        let editor = try GeminiCloudEditor(
            config: GeminiCloudEditorConfig(
                model: "gemini-2.5-pro",
                apiKey: "k",
                baseURL: try #require(URL(string: "https://\(host)/v1beta/openai")),
                allowCloudEditor: true
            ).withMaxContextTokens(280),
            privateStrings: ["RESERVED PRIVATE PROMPT 887766554433"],
            configuration: StubURLProtocol.configuration
        )
        let turn = try await editor.nextTurn(snapshot: snapshot)
        #expect(turn.action == .updateNotes(notes: "kept note"))
    }
}

extension SelfRewriteCompactionAndIntrospectorTests {
    @Test("SelfRewriteSessionDriver persists updateNotes and passLog across practice, edit, undo, and withdraw turns")
    func driverHandlesUpdateNotesAndPassLog() async throws {
        let model = try TinyModel.make(.gemma4Moe)
        let editor = SnapshotRecordingEditor([
            EditEditorTurn(rationale: "note", action: .updateNotes(notes: "try pr-1 first")),
            EditEditorTurn(rationale: "clip", action: .applyEdit(EditProgram(ops: [.clip(tensor: "\(Self.textOProj).weight", factor: 1.5)]))),
            EditEditorTurn(rationale: "undo", action: .undoLastEdit),
            EditEditorTurn(rationale: "practice", action: .pairedPractice(problemIds: ["pr-1"], seeds: [5])),
            EditEditorTurn(rationale: "done", action: .withdraw(rationale: "baseline sufficient")),
        ])
        let result = try await SelfRewriteSessionDriver.run(
            config: SelfRewriteSessionConfig(
                sessionId: "sess-notes",
                budget: try SelfRewriteBudget(maxForwardPasses: 6, maxToolCalls: 12)
            ).withMaxContextTokens(16_384),
            split: Self.makeSplit(),
            evalSpec: Self.makeSpec(),
            editor: editor,
            original: model
        )
        #expect(result.phase == .withdrawn(rationale: "baseline sufficient"))
        let recorded = await editor.snapshots
        #expect(recorded.count == 5)
        #expect(recorded[1].workingNotes == "try pr-1 first")
        #expect(recorded[4].passLog.map(\.kind) == ["edit", "undo", "practice"])

        let localEditor = LocalSelfRewriteEditor(maxContextTokens: 1_024) { _ in
            #"{"rationale":"keep note","action":{"updateNotes":{"notes":"local check"}}}"#
        }
        let localTurn = try await localEditor.nextTurn(snapshot: recorded[1])
        #expect(localTurn.action == .updateNotes(notes: "local check"))
    }

    @Test("FailureDiagnosisSummary maps census rates, MoE/linear anatomy, Gemma 4 blast radius outliers, and periodicity")
    func failureDiagnosisMappings() throws {
        var moeLayers = [LayerAnatomy(index: 0, kind: "sliding_attention", cache: "ring")]
        var moeLayer = LayerAnatomy(index: 1, kind: "full_attention", cache: "kv")
        moeLayer.experts = 8
        moeLayers.append(moeLayer)
        let moeAnatomy = ModelAnatomy(modelType: "gemma4", architecture: "gemma4", layers: moeLayers, parameterCount: 1000, bytes: ByteCount(4000))
        let configObj = try #require(JSONSerialization.jsonObject(with: Data(TinyModel.Family.gemma4Moe.config.utf8)) as? [String: Any])
        let gemmaTopology = Gemma4EditTopology(config: configObj)

        let summary = FailureDiagnosisSummary.diagnose(
            census: CensusFailureSignals(loopingCutRate: 0.12, nonLoopCutRate: 0.25, wrongFinishedRate: 0.30),
            anatomy: moeAnatomy,
            gemma4Topology: gemmaTopology,
            outliers: [
                OutlierPeakSummary(from: LayerOutlierMetrics(layerIndex: 0, excessKurtosis: 22.0, crestFactor: 14.0, maxAbsActivation: 80.0, rmsActivation: 4.0), tensorName: "model.layers.0.self_attn.k_proj.weight", maxAbsOverP50Ratio: 20.0),
            ],
            periodicityPeaks: [CosinePeriodicityPeak(layerIndex: 1, lag: 4, cosineSimilarity: 0.92)]
        )
        #expect(summary.hints.contains { $0.recommendedOp == "clip" && $0.targetPath == "model.layers.0.self_attn.k_proj.weight" && $0.blastRadiusWarning != nil })
        #expect(summary.hints.contains { $0.recommendedOp == "registerSVD+rank1Damp" && $0.layerIndex == 1 })
        #expect(summary.hints.contains { $0.recommendedOp == "per_expert_scale/contrast" })
        #expect(summary.hints.contains { $0.recommendedOp == "registerSVD+rank1" })

        var ssmLayers = [LayerAnatomy(index: 3, kind: "linear_attention", cache: "ssm")]
        ssmLayers[0].experts = nil
        let ssmAnatomy = ModelAnatomy(modelType: "qwen3_next", architecture: "qwen3_next", layers: ssmLayers, parameterCount: 500, bytes: ByteCount(2000))
        let ssmSummary = FailureDiagnosisSummary.diagnose(
            census: CensusFailureSignals(loopingCutRate: 0.05, nonLoopCutRate: 0.30, wrongFinishedRate: 0.10),
            anatomy: ssmAnatomy
        )
        #expect(ssmSummary.hints.first?.recommendedOp == "dt_bias/contrast" && ssmSummary.hints.first?.targetPath == "model.layers.3.linear_attn.dt_bias")
    }

    @Test("Introspector compacts JSON tool results cleanly and preserves Notes plus Belnap SIXTEEN_3 hypotheses across context resets")
    func introspectorCompactionPreservesBelnapHypotheses() async throws {
        let jsonReport = #"{"final":[{"id":1,"token":"Paris"}],"layers":[{"index":0},{"index":1},{"index":2},{"index":3},{"index":4}],"position":5,"tokens":["t0","t1","t2","t3","t4","t5","t6","t7","t8","t9","t10","t11"]}"#
        let compactedJSON = Introspector.compactToolResult(jsonReport, to: 130)
        #expect(compactedJSON.hasSuffix("characters]"))
        #expect(compactedJSON.contains(#""tokens""#) && compactedJSON.contains(#""final""#))

        let pad = String(repeating: "evidence-detail-", count: 40)
        let stepEngine = ScriptedResearchEngine([
            .call("trace_run", #"{"prompt": "p1", "topK": 2}"#),
            .call("model_tensors", #"{"filter": "layers.2", "padding": "\#(pad)"}"#),
            .answer("Hypothesis: layer 2 heads attend to BOS\nTest: trace_run and model_tensors\nOutcome: confirmed on trace_run, refuted by tensor check\nNotes: actually L3 norm dominates\nAnswer: layer 3"),
        ])
        var request = IntrospectRequest(goal: "Locate BOS sink and verify tensor norms \(pad)", maxSteps: 4)
        request.maxContextTokens = 260
        let introspector = Introspector(orchestrator: ModelOrchestratorActor(engine: stepEngine), interventions: false, journal: nil)
        let report = try await introspector.introspect(request)

        #expect(report.stop == .answered && report.answer?.contains("layer 3") == true)
        #expect(report.compactionCount >= 1)
        #expect(report.workingNotes.contains("L3 norm dominates"))
        #expect(report.hypotheses.count == 1)
        #expect(report.hypotheses[0].evidenceState == .both)

        var priorRun = IntrospectReport(goal: request.goal)
        priorRun.hypotheses = [Hypothesis(statement: "layer 2 heads attend to BOS", outcome: "confirmed")]
        var secondRun = IntrospectReport(goal: request.goal)
        secondRun.hypotheses = [Hypothesis(statement: "layer 2 heads attend to BOS", outcome: "refuted")]
        let mergedHypotheses = IntrospectReport.reduceHypotheses([priorRun, secondRun])
        #expect(mergedHypotheses.count == 1 && mergedHypotheses[0].evidenceState == .both)

        var mcpExpected = IntrospectRequest(goal: "g", maxSteps: 5, allowInterventions: false)
        mcpExpected.maxContextTokens = 1024
        #expect(try IntrospectRequest(mcp: ["goal": "g", "maxSteps": 5, "maxContextTokens": 1024]) == mcpExpected)
    }
}
