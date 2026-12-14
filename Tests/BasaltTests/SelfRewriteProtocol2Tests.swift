import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

private actor P2ScriptedEditor: EditSessionEditor {
    let editorLabel = "p2-scripted"
    private var turns: [EditEditorTurn]
    private var cursor = 0
    var transcripts: [[EditSessionTranscriptEntry]] = []

    init(_ turns: [EditEditorTurn]) {
        self.turns = turns
    }

    func nextTurn(
        transcript: [EditSessionTranscriptEntry],
        remainingBudget: SelfRewriteBudget
    ) async throws -> EditEditorTurn {
        transcripts.append(transcript)
        guard cursor < turns.count else {
            return EditEditorTurn(rationale: "eof", action: .withdraw(rationale: "done"))
        }
        defer { cursor += 1 }
        return turns[cursor]
    }
}

private actor PausingEditor: EditSessionEditor {
    let editorLabel = "p2-pausing"
    private var step = 0
    private let onPaused: @Sendable () -> Void
    private var gateContinuation: CheckedContinuation<Void, Error>?

    init(onPaused: @escaping @Sendable () -> Void) {
        self.onPaused = onPaused
    }

    func nextTurn(
        transcript: [EditSessionTranscriptEntry],
        remainingBudget: SelfRewriteBudget
    ) async throws -> EditEditorTurn {
        defer { step += 1 }
        if step == 0 {
            return EditEditorTurn(rationale: "inspect", action: .describeModel)
        }
        onPaused()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
                if Task.isCancelled {
                    cont.resume(throwing: CancellationError())
                } else {
                    self.gateContinuation = cont
                }
            }
        } onCancel: {
            Task { await self.cancelGate() }
        }
        return EditEditorTurn(rationale: "withdraw", action: .withdraw(rationale: "resumed"))
    }

    private func cancelGate() {
        gateContinuation?.resume(throwing: CancellationError())
        gateContinuation = nil
    }
}

private struct ExactMatchGrader: PairedAnswerGrader {
    let expectedResponse: String

    func grade(response: String, problem: PairedProblem) -> PairedGradeResult {
        let passed = response == expectedResponse
        return PairedGradeResult(passed: passed, score: passed ? 1.0 : 0.0, extractedAnswer: response)
    }
}

@Suite("SelfRewrite Protocol 2: 4-candidate compare, sub-edit ablation, compounding lineage, gate_check, and live MCP runner (#1072)", .serialized)
struct SelfRewriteProtocol2Tests {
    private static let qwenOWeight = "model.layers.1.self_attn.o_proj.weight"
    private static let qwenDownModule = "model.layers.1.mlp.down_proj"
    private static let gemmaOWeight = "model.layers.0.self_attn.o_proj.weight"

    private static func tempDir(_ prefix: String) -> URL {
        FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
    }

    private static func encode(_ text: String) -> [Int] {
        ByteTokenizer().encode(text: text, addSpecialTokens: false) + [ByteTokenizer.endOfUserTurn]
    }

    private static func decode(_ ids: [Int]) -> String {
        ByteTokenizer().decode(tokenIds: ids)
    }

    private static func makeSplit() -> PairedDatasetSplit {
        PairedDatasetSplit(
            practice: [
                PairedProblem(id: "p1", prompt: "Compute 2 + 2.", expectedAnswer: "4"),
                PairedProblem(id: "p2", prompt: "Compute 3 + 5.", expectedAnswer: "8"),
                PairedProblem(id: "p3", prompt: "Compute 4 + 7.", expectedAnswer: "11"),
            ],
            reserved: [
                PairedProblem(id: "r1", prompt: "RESERVED 999111222333", expectedAnswer: "10"),
            ]
        )
    }

    private static func makeSpec(maxTokens: Int = 4) -> PairedEvaluationSpec {
        PairedEvaluationSpec(
            encode: encode,
            decode: decode,
            grader: ExactMatchGrader(expectedResponse: "never"),
            config: PairedTestRunConfig(
                seeds: [42],
                maxTokens: maxTokens,
                temperature: 0.0,
                stopTokenIds: [ByteTokenizer.endOfUserTurn],
                budgetCost: 1
            )
        ).withTokenizer(ByteTokenizer())
    }

    private static func writeSampleDataset(to dir: URL) throws -> URL {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let url = dir.appending(path: "practice.jsonl")
        let lines = [
            #"{"id":"p1","prompt":"Compute 2 + 2.","expected_answer":"4"}"#,
            #"{"id":"p2","prompt":"Compute 3 + 5.","expected_answer":"8"}"#,
            #"{"id":"p3","prompt":"Compute 4 + 7.","expected_answer":"11"}"#,
        ]
        try Data((lines.joined(separator: "\n") + "\n").utf8).write(to: url)
        return url
    }
}

extension SelfRewriteProtocol2Tests {
    @Test("compareCandidates evaluates 4 candidates in 1 pass budget, matches solo batched parity, and preserves original on Qwen3.5 and Gemma4 MoE", arguments: [TinyModel.Family.qwen35, .gemma4Moe])
    func compareCandidatesFourInOnePassBudget(family: TinyModel.Family) async throws {
        let model = try TinyModel.make(family)
        let origFP = ParameterFingerprint.capture(of: model)
        let split = Self.makeSplit()
        let spec = Self.makeSpec()

        let solo = try split.practice.map { problem in
            try PairedTestRunner.generateWithMetrics(
                promptIds: spec.encode(problem.prompt),
                model: model,
                seed: 42,
                spec: spec
            ).text
        }
        let batched = try PairedTestRunner.generateCompletions(problems: split.practice, model: model, spec: spec).map(\.text)
        #expect(batched == solo)

        let weightName = family == .qwen35 ? Self.qwenOWeight : Self.gemmaOWeight
        let candidates = [
            NamedEditProgram(name: "c1", program: EditProgram(ops: [.clip(tensor: weightName, factor: 100.0)])),
            NamedEditProgram(name: "c2", program: EditProgram(ops: [.clip(tensor: weightName, factor: 1.0)])),
            NamedEditProgram(name: "c3", program: EditProgram(ops: [.clip(tensor: weightName, factor: 0.25)])),
            NamedEditProgram(name: "c4", program: EditProgram(ops: [.shift(tensor: weightName, start: 0, count: 4, valueKey: "s")])),
        ]
        let editor = P2ScriptedEditor([
            EditEditorTurn(rationale: "const", action: .registerConstant(key: "s", values: [2.0, -2.0, 2.0, -2.0], shape: [4])),
            EditEditorTurn(rationale: "too many", action: .compareCandidates(
                candidates: candidates + [NamedEditProgram(name: "c5", program: EditProgram(ops: [.clip(tensor: weightName, factor: 2.0)]))],
                problemIds: ["p1", "p2", "p3"],
                seeds: [42]
            )),
            EditEditorTurn(rationale: "compare 4", action: .compareCandidates(candidates: candidates, problemIds: ["p1", "p2", "p3"], seeds: [42])),
            EditEditorTurn(rationale: "withdraw", action: .withdraw(rationale: "compared")),
        ])

        let result = try await SelfRewriteSessionDriver.run(
            config: SelfRewriteSessionConfig(
                sessionId: "cmp-\(family.rawValue)",
                budget: try SelfRewriteBudget(maxForwardPasses: 2, maxToolCalls: 10)
            ),
            split: split,
            evalSpec: spec,
            editor: editor,
            original: model
        )
        #expect(result.phase == .withdrawn(rationale: "compared"))
        #expect(result.budget.forwardPassesUsed == 1)
        #expect(ParameterFingerprint.capture(of: model).aggregateHash == origFP.aggregateHash)

        let transcripts = await editor.transcripts
        let compareObs = try #require(transcripts.last?.last?.content)
        let decoded = try JSONDecoder().decode(CandidateComparisonResult.self, from: Data(compareObs.utf8))
        #expect(decoded.candidates.count == 4)
        #expect(decoded.bestCandidate == decoded.candidates.first?.name)
        #expect(decoded.candidates.allSatisfy { $0.summary.problemCount == 3 && $0.summary.standardError.isFinite })
    }

    private func measurePerturbedResponse(model: any LanguageModel, op: EditOp, key: String, value: [Float]) throws -> String {
        var probeCopy = try WeightCopy.makeSync(from: model)
        _ = try probeCopy.apply(EditProgram(ops: [op]), tensors: [key: MLXArray(value)], verifying: model)
        let targetSpec = Self.makeSpec()
        let text = try PairedTestRunner.generateWithMetrics(
            promptIds: targetSpec.encode("Compute 2 + 2."),
            model: try probeCopy.model,
            seed: 42,
            spec: targetSpec
        ).text
        try probeCopy.release(verifying: model)
        return text
    }

    @Test("ablateCandidate separates causal op from neutral op in both leaveOneOut and isolateOp modes on Qwen3.5 and Gemma4 MoE", arguments: [TinyModel.Family.qwen35, .gemma4Moe])
    func ablateCandidateSeparatesCausalOp(family: TinyModel.Family) async throws {
        let model = try TinyModel.make(family)
        let origFP = ParameterFingerprint.capture(of: model)
        let weightName = family == .qwen35 ? Self.qwenOWeight : Self.gemmaOWeight
        let split = PairedDatasetSplit(
            practice: [PairedProblem(id: "p1", prompt: "Compute 2 + 2.", expectedAnswer: "4")],
            reserved: [PairedProblem(id: "r1", prompt: "Compute 3 + 3.", expectedAnswer: "6")]
        )
        let bigValues = [Float](repeating: 8.0, count: 8)
        let causalOp = EditOp.shift(tensor: weightName, start: 0, count: 8, valueKey: "big")
        let causalText = try measurePerturbedResponse(model: model, op: causalOp, key: "big", value: bigValues)
        let combined = EditProgram(ops: [.clip(tensor: weightName, factor: 10_000.0), causalOp])
        let evalSpec = PairedEvaluationSpec(
            encode: Self.encode,
            decode: Self.decode,
            grader: ExactMatchGrader(expectedResponse: causalText),
            config: PairedTestRunConfig(seeds: [42], maxTokens: 4, temperature: 0.0, stopTokenIds: [ByteTokenizer.endOfUserTurn])
        ).withTokenizer(ByteTokenizer())
        let editor = P2ScriptedEditor([
            EditEditorTurn(rationale: "big", action: .registerConstant(key: "big", values: bigValues, shape: [8])),
            EditEditorTurn(rationale: "loo", action: .ablateCandidate(program: combined, mode: .leaveOneOut, problemIds: ["p1"], seeds: [42])),
            EditEditorTurn(rationale: "iso", action: .ablateCandidate(program: combined, mode: .isolateOp, problemIds: ["p1"], seeds: [42])),
            EditEditorTurn(rationale: "done", action: .withdraw(rationale: "ablated")),
        ])
        let result = try await SelfRewriteSessionDriver.run(
            config: SelfRewriteSessionConfig(sessionId: "ablate-\(family.rawValue)", budget: try SelfRewriteBudget(maxForwardPasses: 4, maxToolCalls: 10)),
            split: split,
            evalSpec: evalSpec,
            editor: editor,
            original: model
        )
        #expect(result.budget.forwardPassesUsed == 2)
        #expect(ParameterFingerprint.capture(of: model).aggregateHash == origFP.aggregateHash)
        let obs = try #require(await editor.transcripts.last).filter { $0.role == "tool" }.map(\.content)
        let loo = try JSONDecoder().decode(AblationResult.self, from: Data(obs[1].utf8))
        let iso = try JSONDecoder().decode(AblationResult.self, from: Data(obs[2].utf8))
        #expect(loo.mode == .leaveOneOut && loo.entries.count == 2 && loo.entries[0].opIndex == 1 && loo.entries[0].summary.delta > loo.entries[1].summary.delta)
        #expect(iso.mode == .isolateOp && iso.entries.count == 2 && iso.entries[0].opIndex == 1 && iso.entries[0].summary.delta > iso.entries[1].summary.delta)
    }
}

extension SelfRewriteProtocol2Tests {
    @Test("Compounding --base-adapter chains two approved adapters, rejects pending/withdrawn adapters, and appends 0600 lineage.jsonl")
    func baseAdapterChainingRejectionAndLineage() async throws {
        let model = try TinyModel.make(.qwen35)
        let origFP = ParameterFingerprint.capture(of: model)
        let root = Self.tempDir("p2-lineage")
        defer { try? FileManager.default.removeItem(at: root) }

        let dir1 = root.appending(path: "a1")
        let dir2 = root.appending(path: "a2")
        let dirPending = root.appending(path: "pending")
        let dirWithdrawn = root.appending(path: "withdrawn")
        let dirOut = root.appending(path: "a3")
        let lineageURL = root.appending(path: "lineage.jsonl")
        let practiceURL = try Self.writeSampleDataset(to: root)

        try EditAdapter(
            program: EditProgram(sessionId: "s1", approval: .pending, ops: [.shift(tensor: Self.qwenOWeight, start: 0, count: 2, valueKey: "v1")]),
            tensors: ["v1": MLXArray([Float(0.25), Float(-0.25)])]
        ).save(to: dir1)
        try EditAdapter(
            program: EditProgram(sessionId: "s2", approval: .pending, ops: [.shift(tensor: Self.qwenOWeight, start: 2, count: 2, valueKey: "v2")]),
            tensors: ["v2": MLXArray([Float(0.5), Float(-0.5)])]
        ).save(to: dir2)
        try EditAdapter(
            program: EditProgram(sessionId: "sp", approval: .pending, ops: [.clip(tensor: Self.qwenOWeight, factor: 2.0)])
        ).save(to: dirPending)
        try EditAdapter(
            program: EditProgram(sessionId: "sw", approval: .withdrawn, ops: [.clip(tensor: Self.qwenOWeight, factor: 2.0)])
        ).save(to: dirWithdrawn)

        var approve1 = try SelfEditCommand.parse(["--accept-edit", dir1.path, "--lineage", lineageURL.path])
        try await approve1.run()
        var approve2 = try SelfEditCommand.parse(["--accept-edit", dir2.path, "--lineage", lineageURL.path])
        try await approve2.run()

        let badCLI = try SelfEditCommand.parse([
            "--experimental-self-rewrite", "--model", "tiny", "--practice", practiceURL.path, "--base-adapter", dirPending.path,
        ])
        #expect(throws: SelfRewriteSessionError.unapprovedBaseAdapter(path: dirPending.path, status: .pending)) {
            _ = try badCLI.prepareHarness(sessionId: "bad-cli")
        }

        await #expect(throws: SelfRewriteSessionError.unapprovedBaseAdapter(path: dirWithdrawn.path, status: .withdrawn)) {
            _ = try await SelfRewriteSessionDriver.run(
                config: SelfRewriteSessionConfig(sessionId: "bad-drv", budget: try SelfRewriteBudget())
                    .withBaseAdapterURLs([dirWithdrawn]),
                split: Self.makeSplit(),
                evalSpec: Self.makeSpec(),
                editor: P2ScriptedEditor([]),
                original: model
            )
        }

        let validCLI = try SelfEditCommand.parse([
            "--experimental-self-rewrite", "--model", "tiny", "--practice", practiceURL.path,
            "--base-adapter", dir1.path, "--base-adapter", dir2.path, "--gate-check", "--lineage", lineageURL.path,
        ])
        let prepared = try validCLI.prepareHarness(sessionId: "cli-ok")
        #expect(prepared.baseAdapterURLs.map(\.path) == [dir1.path, dir2.path] && prepared.gateRequest != nil && prepared.lineageURL.path == lineageURL.path)

        let editor = P2ScriptedEditor([
            EditEditorTurn(rationale: "c", action: .registerConstant(key: "v3", values: [0.1, 0.2], shape: [2])),
            EditEditorTurn(rationale: "edit", action: .applyEdit(EditProgram(ops: [.shift(tensor: Self.qwenOWeight, start: 4, count: 2, valueKey: "v3")]))),
            EditEditorTurn(rationale: "practice", action: .pairedPractice(problemIds: ["p1"], seeds: [42])),
            EditEditorTurn(rationale: "submit", action: .submit(rationale: "chained")),
        ])
        let res = try await SelfRewriteSessionDriver.run(
            config: SelfRewriteSessionConfig(
                sessionId: "s3",
                budget: try SelfRewriteBudget(maxForwardPasses: 6, maxToolCalls: 10),
                outputDirectory: dirOut
            ).withBaseAdapterURLs([dir1, dir2]).withLineageURL(lineageURL),
            split: Self.makeSplit(),
            evalSpec: Self.makeSpec(),
            editor: editor,
            original: model
        )
        if case .submitted(let why, _) = res.phase {
            #expect(why == "chained")
        } else {
            Issue.record("expected submitted phase, got \(res.phase)")
        }
        #expect(ParameterFingerprint.capture(of: model).aggregateHash == origFP.aggregateHash)

        let entries = try SelfRewriteLineageLedger.load(at: lineageURL)
        #expect(entries.count == 3)
        #expect(entries[0].phase == "approved" && entries[1].phase == "approved")
        #expect(entries[2].sessionId == "s3" && entries[2].baseAdapterPaths == [dir1.path, dir2.path] && entries[2].adapterPath == dirOut.path)
        let attrs = try FileManager.default.attributesOfItem(atPath: lineageURL.path)
        let perms = (attrs[.posixPermissions] as? NSNumber)?.intValue
        #expect(perms == 0o600)
    }

    @Test("gate_check fence flags catastrophic edits during pairedReserved and blocks submit while allowing benign edits")
    func gateCheckBlocksCatastrophicSubmit() async throws {
        let model = try TinyModel.make(.qwen35)
        let origFP = ParameterFingerprint.capture(of: model)
        let outDir = Self.tempDir("p2-gate")
        defer { try? FileManager.default.removeItem(at: outDir) }

        let gate = GateRequest(heldOut: ["2 + 2 ="], maxKL: 0.05, maxPerplexityRise: 0.05)
        let catastrophicEditor = P2ScriptedEditor([
            EditEditorTurn(rationale: "const", action: .registerConstant(key: "huge", values: [Float](repeating: 500.0, count: 16), shape: [16])),
            EditEditorTurn(rationale: "break", action: .applyEdit(EditProgram(ops: [.shift(tensor: Self.qwenOWeight, start: 0, count: 16, valueKey: "huge")]))),
            EditEditorTurn(rationale: "reserved", action: .pairedReserved(seeds: [42])),
            EditEditorTurn(rationale: "submit", action: .submit(rationale: "should block")),
            EditEditorTurn(rationale: "withdraw", action: .withdraw(rationale: "blocked by gate")),
        ])
        let blocked = try await SelfRewriteSessionDriver.run(
            config: SelfRewriteSessionConfig(
                sessionId: "gate-block",
                budget: try SelfRewriteBudget(maxForwardPasses: 6, maxToolCalls: 12),
                outputDirectory: outDir
            ).withGateRequest(gate),
            split: Self.makeSplit(),
            evalSpec: Self.makeSpec(),
            editor: catastrophicEditor,
            original: model
        )
        #expect(blocked.phase == .withdrawn(rationale: "blocked by gate"))
        #expect(!FileManager.default.fileExists(atPath: outDir.path))
        #expect(blocked.gatePassed == false)
        let obs = try #require(await catastrophicEditor.transcripts.last).filter { $0.role == "tool" }.map(\.content)
        #expect(obs.contains { $0.contains("\"gatePassed\":false") })
        #expect(obs.contains { $0.contains("gate_check blocked submit") })
        #expect(ParameterFingerprint.capture(of: model).aggregateHash == origFP.aggregateHash)
    }
}

extension SelfRewriteProtocol2Tests {
    @Test("MCPServer selfedit_start runs live engine.runSelfRewrite, updates SelfEditSessionStore, and reports status on completion")
    func mcpLiveSelfEditCompletionAndStatus() async throws {
        let model = try TinyModel.make(.qwen35)
        let origFP = ParameterFingerprint.capture(of: model)
        let engine = MLXInferenceEngine(EngineConfiguration.standard)
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen35"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer()
        )))
        let sessionDir = Self.tempDir("p2-mcp-live")
        defer { try? FileManager.default.removeItem(at: sessionDir) }
        let practiceURL = try Self.writeSampleDataset(to: sessionDir)

        let editor = P2ScriptedEditor([
            EditEditorTurn(rationale: "describe", action: .describeModel),
            EditEditorTurn(rationale: "clip", action: .applyEdit(EditProgram(ops: [.clip(tensor: Self.qwenOWeight, factor: 10.0)]))),
            EditEditorTurn(rationale: "submit", action: .submit(rationale: "mcp live ok")),
        ])
        let capturer = OutputCapturer()
        let server = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { capturer.capture($0) }
            .withResearchTools(true)
            .withSelfEditDirectory(sessionDir)
            .withSelfEditEditor(editor)

        await server.dispatch(#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"selfedit_start","arguments":{"experimentalSelfRewrite":true,"practicePath":"\#(practiceURL.path)","practiceCount":2,"maxForwardPasses":6,"maxToolCalls":12}}}"#)
        let startLines = capturer.lines
        #expect(startLines.count == 1)
        let startObj = try decodeToolPayload(fromLine: startLines[0])
        let metadata = try #require(startObj["metadata"] as? [String: Any])
        let sessionId = try #require(metadata["sessionId"] as? String)

        await server.selfEditSessions.waitForCompletion(sessionId: sessionId)
        await server.dispatch(#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"selfedit_status","arguments":{"sessionId":"\#(sessionId)"}}}"#)
        let statusLines = capturer.lines
        #expect(statusLines.count == 2)
        let statusObj = try decodeToolPayload(fromLine: statusLines[1])
        let sessions = try #require(statusObj["sessions"] as? [[String: Any]])
        #expect(sessions.count == 1)
        let session = sessions[0]
        #expect((session["turnCount"] as? Int) == 3)
        let budget = try #require(session["budget"] as? [String: Any])
        #expect((budget["toolCallsUsed"] as? Int) == 3)
        let savedPath = try #require(session["savedAdapterPath"] as? String)
        #expect(EditAdapter.isEditAdapterDirectory(URL(fileURLWithPath: savedPath)))
        let phase = try #require(session["phase"] as? [String: Any])
        #expect(phase["submitted"] != nil)
        #expect(ParameterFingerprint.capture(of: model).aggregateHash == origFP.aggregateHash)
    }

    @Test("MCPServer selfedit_start handles mid-flight cancellation cleanly under strict concurrency with bit-identical original")
    func mcpLiveSelfEditCancellation() async throws {
        let model = try TinyModel.make(.qwen35)
        let origFP = ParameterFingerprint.capture(of: model)
        let engine = MLXInferenceEngine(EngineConfiguration.standard)
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen35"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer()
        )))
        let sessionDir = Self.tempDir("p2-mcp-cancel")
        defer { try? FileManager.default.removeItem(at: sessionDir) }
        let practiceURL = try Self.writeSampleDataset(to: sessionDir)

        let pausedStream = AsyncStream.makeStream(of: Void.self)
        let editor = PausingEditor { pausedStream.continuation.yield() }
        let capturer = OutputCapturer()
        let server = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { capturer.capture($0) }
            .withResearchTools(true)
            .withSelfEditDirectory(sessionDir)
            .withSelfEditEditor(editor)

        await server.dispatch(#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"selfedit_start","arguments":{"experimentalSelfRewrite":true,"practicePath":"\#(practiceURL.path)","practiceCount":2}}}"#)
        let startObj = try decodeToolPayload(fromLine: capturer.lines[0])
        let sessionId = try #require((startObj["metadata"] as? [String: Any])?["sessionId"] as? String)

        var pausedIter = pausedStream.stream.makeAsyncIterator()
        await pausedIter.next()

        await server.dispatch(#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"selfedit_status","arguments":{"sessionId":"\#(sessionId)"}}}"#)
        let midObj = try decodeToolPayload(fromLine: capturer.lines[1])
        let midSession = try #require((midObj["sessions"] as? [[String: Any]])?.first)
        #expect((midSession["turnCount"] as? Int) == 1)

        await server.dispatch(#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"selfedit_status","arguments":{"sessionId":"\#(sessionId)","cancel":true}}}"#)
        let cancelledObj = try decodeToolPayload(fromLine: capturer.lines[2])
        let cancelledSession = try #require((cancelledObj["sessions"] as? [[String: Any]])?.first)
        let phase = try #require(cancelledSession["phase"] as? [String: Any])
        #expect(phase["exhausted"] != nil)
        #expect(cancelledSession["savedAdapterPath"] == nil)
        #expect(ParameterFingerprint.capture(of: model).aggregateHash == origFP.aggregateHash)
    }
}

extension SelfRewriteProtocol2Tests {
    @Test("SelfEditSessionStore enforces epoch fencing and cancellation handle without races")
    func selfEditSessionStoreEpochAndCancellation() async throws {
        let store = SelfEditSessionStore()
        let meta = SelfEditSessionMetadata(
            sessionId: "s-epoch",
            modelPath: "tiny",
            editor: "local",
            taskMode: .improve,
            transcriptPath: "/tmp/t.jsonl",
            startedAtISO8601: "2026-12-05T00:00:00Z"
        )
        let record1 = SelfEditSessionRecord(
            metadata: meta, phase: .running, practiceCount: 2, reservedCount: 1, removedDuplicates: 0, turnCount: 0
        )
        let epoch1 = await store.register(record1)
        let budget = try SelfRewriteBudget(maxForwardPasses: 10, maxToolCalls: 20, maxReservedTests: 1, maxEditApplies: 4)
        await store.updateProgress(sessionId: "s-epoch", epoch: epoch1, update: SelfEditProgressUpdate(
            turnCount: 2, budget: budget, phase: .running, savedAdapterPath: nil
        ))
        let mid = try #require(await store.record(for: "s-epoch"))
        #expect(mid.turnCount == 2)

        let epoch2 = await store.register(record1)
        #expect(epoch2 > epoch1)
        await store.updateProgress(sessionId: "s-epoch", epoch: epoch1, update: SelfEditProgressUpdate(
            turnCount: 99,
            budget: budget,
            phase: .submitted(rationale: "stale", pairedTest: nil),
            savedAdapterPath: "/tmp/stale"
        ))
        let afterStale = try #require(await store.record(for: "s-epoch"))
        #expect(afterStale.turnCount == 0)

        let started = AsyncStream.makeStream(of: Void.self)
        let task = Task {
            started.continuation.yield()
            while !Task.isCancelled {
                await Task.yield()
            }
        }
        await store.attachTask(task, sessionId: "s-epoch", epoch: epoch2)
        var iter = started.stream.makeAsyncIterator()
        await iter.next()
        await store.cancelAndWait(sessionId: "s-epoch")
        let cancelled = try #require(await store.record(for: "s-epoch"))
        #expect(cancelled.phase == .exhausted(reason: "cancelled"))
        await store.finish(
            sessionId: "s-epoch",
            epoch: epoch1,
            outcome: SelfEditRunOutcome(
                sessionId: "s-epoch",
                phase: .submitted(rationale: "late", pairedTest: nil),
                turnCount: 5,
                budget: budget,
                originalFingerprintVerified: true
            )
        )
        let finalRec = try #require(await store.record(for: "s-epoch"))
        #expect(finalRec.phase == .exhausted(reason: "cancelled"))
    }

    @Test("PairedTestRunner temperature>0 fallback matches solo generation per problem and seed")
    func pairedEvaluationTemperatureFallbackParity() throws {
        let model = try TinyModel.make(.qwen35)
        let origFP = ParameterFingerprint.capture(of: model)
        let problems = [
            PairedProblem(id: "t1", prompt: "alpha beta", expectedAnswer: "alpha"),
            PairedProblem(id: "t2", prompt: "gamma delta", expectedAnswer: "gamma")
        ]
        let cfg = PairedTestRunConfig(seeds: [17, 42], maxTokens: 6, temperature: 0.5, stopTokenIds: [], budgetCost: 1)
        let spec = PairedEvaluationSpec(
            encode: Self.encode,
            decode: Self.decode,
            grader: ExactMatchGrader(expectedResponse: "never"),
            config: cfg
        )
        let completions = try PairedTestRunner.generateCompletions(problems: problems, model: model, spec: spec)
        #expect(completions.count == problems.count * cfg.seeds.count)
        var idx = 0
        for p in problems {
            for seed in cfg.seeds {
                let solo = try PairedTestRunner.generateWithMetrics(
                    promptIds: spec.encode(p.prompt),
                    model: model,
                    seed: seed,
                    spec: spec
                )
                #expect(completions[idx].text == solo.text)
                #expect(completions[idx].tokenCount == solo.tokenCount)
                #expect(completions[idx].wasCut == solo.wasCut)
                idx += 1
            }
        }
        try origFP.requireUnchanged(against: model)
    }

    private func decodeToolPayload(fromLine line: String) throws -> [String: Any] {
        let root = try #require(try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
        let result = try #require(root["result"] as? [String: Any])
        let content = try #require(result["content"] as? [[String: Any]])
        let text = try #require(content.first?["text"] as? String)
        return try #require(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
    }
}
