import Foundation
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

private actor RecordedChainInputs {
    private var entries: [(sessionIndex: Int, activeState: SelfRewriteChainActiveState)] = []

    func record(sessionIndex: Int, activeState: SelfRewriteChainActiveState) {
        entries.append((sessionIndex, activeState))
    }

    func snapshot() -> [(sessionIndex: Int, activeState: SelfRewriteChainActiveState)] {
        entries
    }
}

private actor ChainScriptedEditor: EditSessionEditor {
    let editorLabel = "chain-scripted"
    private let turns: [EditEditorTurn]
    private var index = 0

    init(_ turns: [EditEditorTurn]) {
        self.turns = turns
    }

    func nextTurn(
        transcript: [EditSessionTranscriptEntry],
        remainingBudget: SelfRewriteBudget
    ) async throws -> EditEditorTurn {
        guard index < turns.count else {
            return EditEditorTurn(rationale: "done", action: .withdraw(rationale: "eof"))
        }
        defer { index += 1 }
        return turns[index]
    }
}

@Suite("Self-rewriting P4: paired delta statistics, exact McNemar p-value, cluster-SE gate, and monotonic multi-session chain (#676)")
struct SelfRewriteChainTests {
    static func makeSamples(
        improved: Int,
        regressed: Int,
        bothPass: Int,
        bothFail: Int,
        seedsPerItem: Int = 1
    ) -> [PairedScoreSample] {
        var out: [PairedScoreSample] = []
        var itemCounter = 0
        func appendGroup(count: Int, base: Bool, edited: Bool) {
            for _ in 0 ..< count {
                let itemId = "item-\(itemCounter)"
                itemCounter += 1
                for seedIdx in 0 ..< seedsPerItem {
                    out.append(PairedScoreSample(
                        itemId: itemId,
                        seed: UInt64(seedIdx + 1),
                        basePassed: base,
                        editedPassed: edited
                    ))
                }
            }
        }
        appendGroup(count: improved, base: false, edited: true)
        appendGroup(count: regressed, base: true, edited: false)
        appendGroup(count: bothPass, base: true, edited: true)
        appendGroup(count: bothFail, base: false, edited: false)
        return out
    }

    static func clipOp(layer: Int, factor: Float) -> EditOp {
        .clip(tensor: "model.layers.\(layer).self_attn.o_proj.weight", factor: factor)
    }

    static func eightSessionScript() -> [Int: SelfRewriteChainSessionOutput] {
        let goA = PairedDeltaSummary.summarize(makeSamples(improved: 20, regressed: 4, bothPass: 96, bothFail: 80))
        let goB = PairedDeltaSummary.summarize(makeSamples(improved: 18, regressed: 3, bothPass: 105, bothFail: 74))
        let goC = PairedDeltaSummary.summarize(makeSamples(improved: 22, regressed: 5, bothPass: 112, bothFail: 61))
        let weak = PairedDeltaSummary.summarize(makeSamples(improved: 10, regressed: 9, bothPass: 100, bothFail: 81))
        return [
            1: SelfRewriteChainSessionOutput(outcome: .withdrawn(rationale: "flat practice")),
            2: SelfRewriteChainSessionOutput(
                outcome: .submitted(rationale: "gain 1"),
                submittedProgram: EditProgram(sessionId: "s2", ops: [clipOp(layer: 0, factor: 1.5)]),
                savedAdapterPath: "/adapters/s2",
                pairedSummary: goA
            ),
            3: SelfRewriteChainSessionOutput(
                outcome: .submitted(rationale: "noisy submit"),
                submittedProgram: EditProgram(sessionId: "s3", ops: [clipOp(layer: 1, factor: 0.9)]),
                savedAdapterPath: "/adapters/s3",
                pairedSummary: weak
            ),
            4: SelfRewriteChainSessionOutput(outcome: .withdrawn(rationale: "regressed"), pairedSummary: weak),
            5: SelfRewriteChainSessionOutput(
                outcome: .submitted(rationale: "gain 2"),
                submittedProgram: EditProgram(sessionId: "s5", ops: [clipOp(layer: 2, factor: 1.4)]),
                savedAdapterPath: "/adapters/s5",
                pairedSummary: goB
            ),
            6: SelfRewriteChainSessionOutput(outcome: .withdrawn(rationale: "no signal")),
            7: SelfRewriteChainSessionOutput(outcome: .exhausted(reason: "forward pass budget")),
            8: SelfRewriteChainSessionOutput(
                outcome: .submitted(rationale: "gain 3"),
                submittedProgram: EditProgram(sessionId: "s8", ops: [clipOp(layer: 3, factor: 1.3), clipOp(layer: 4, factor: 1.2)]),
                savedAdapterPath: "/adapters/s8",
                pairedSummary: goC
            ),
        ]
    }
}

extension SelfRewriteChainTests {
    @Test("PairedDeltaSummary matches hand-calculated deltaHat, standardError, rates, and bridges PairedSamplePair and PairedTestSummary")
    func pairedDeltaSummaryExactMathAndBridges() throws {
        let empty = PairedDeltaSummary(samples: [])
        #expect(empty.totalPairs == 0 && empty.uniqueItems == 0 && empty.deltaHat == 0.0)
        #expect(empty.standardError == 0.0 && empty.mcNemarPValue == 1.0)

        let single = PairedDeltaSummary(samples: [
            PairedScoreSample(itemId: "p0", seed: 1, basePassed: false, editedPassed: true),
        ])
        #expect(single.totalPairs == 1 && single.deltaHat == 1.0 && single.standardError == 0.0 && single.mcNemarPValue == 1.0)

        let samples = Self.makeSamples(improved: 8, regressed: 2, bothPass: 5, bothFail: 5)
        let summary = PairedDeltaSummary.summarize(samples)
        #expect(summary.totalPairs == 20 && summary.uniqueItems == 20)
        #expect(summary.improvedPairs == 8 && summary.regressedPairs == 2 && summary.discordantPairs == 10)
        #expect(abs(summary.baseRate - 0.35) < 1e-12 && abs(summary.editedRate - 0.65) < 1e-12)
        #expect(abs(summary.deltaHat - 0.30) < 1e-12)
        let expectedSE = Foundation.sqrt(8.20 / 380.0)
        #expect(abs(summary.unclusteredStandardError - expectedSE) < 1e-12)
        #expect(abs(summary.clusteredStandardError - expectedSE) < 1e-12)
        #expect(abs(summary.standardError - expectedSE) < 1e-12)
        #expect(abs(summary.mcNemarPValue - 0.109375) < 1e-12)

        let pairs = samples.map {
            PairedSamplePair(
                problemId: $0.itemId,
                seed: $0.seed,
                baseGrade: PairedGradeResult(passed: $0.basePassed),
                editedGrade: PairedGradeResult(passed: $0.editedPassed)
            )
        }
        #expect(PairedDeltaSummary.summarize(pairs) == summary)

        let bridged = PairedDeltaSummary(from: PairedTestSummary(
            problemCount: 200, baseAccuracy: 0.50, editedAccuracy: 0.575,
            standardError: 0.025, wrongToRight: 20, rightToWrong: 5
        ))
        #expect(bridged.totalPairs == 200 && abs(bridged.deltaHat - 0.075) < 1e-12)
        #expect(abs(bridged.mcNemarPValue - 0.004077315330505341) < 1e-12)

        let decoded = try JSONDecoder().decode(PairedDeltaSummary.self, from: try JSONEncoder().encode(summary))
        #expect(decoded == summary)
    }

    @Test("Cluster-by-item standard error prevents multi-seed correlation from inflating significance and handles unbalanced clusters")
    func multiSeedClusteredVsUnclusteredSE() {
        let singleSeed = PairedDeltaSummary.summarize(
            Self.makeSamples(improved: 8, regressed: 2, bothPass: 5, bothFail: 5, seedsPerItem: 1)
        )
        let fourSeedCorrelated = PairedDeltaSummary.summarize(
            Self.makeSamples(improved: 8, regressed: 2, bothPass: 5, bothFail: 5, seedsPerItem: 4)
        )
        #expect(fourSeedCorrelated.totalPairs == 80 && fourSeedCorrelated.uniqueItems == 20)
        #expect(abs(fourSeedCorrelated.deltaHat - singleSeed.deltaHat) < 1e-12)
        #expect(abs(fourSeedCorrelated.clusteredStandardError - singleSeed.standardError) < 1e-12)
        #expect(abs(fourSeedCorrelated.unclusteredStandardError - Foundation.sqrt(32.80 / 6320.0)) < 1e-12)
        #expect(fourSeedCorrelated.clusteredStandardError > 2.0 * fourSeedCorrelated.unclusteredStandardError)
        #expect(abs(fourSeedCorrelated.standardError - fourSeedCorrelated.clusteredStandardError) < 1e-12)

        let inflationTrap = PairedDeltaSummary.summarize(
            Self.makeSamples(improved: 6, regressed: 2, bothPass: 0, bothFail: 12, seedsPerItem: 4)
        )
        #expect(inflationTrap.deltaHat - 1.96 * inflationTrap.unclusteredStandardError > 0.0)
        #expect(inflationTrap.lowerBound95 < 0.0)
        let policy = SelfRewriteGatePolicy(minDelta: 0.0, maxPValue: 0.05, minPairs: 50, requirePositiveLowerBound: true)
        if case .noGo(let reasons) = policy.evaluate(inflationTrap) {
            #expect(reasons.contains { $0.contains("95% CI lower bound") })
        } else {
            Issue.record("expected .noGo when clustered 95% CI crosses zero")
        }

        let unbalanced = PairedDeltaSummary.summarize([
            PairedScoreSample(itemId: "A", seed: 1, basePassed: false, editedPassed: true),
            PairedScoreSample(itemId: "A", seed: 2, basePassed: false, editedPassed: true),
            PairedScoreSample(itemId: "A", seed: 3, basePassed: false, editedPassed: false),
            PairedScoreSample(itemId: "B", seed: 1, basePassed: true, editedPassed: false),
        ])
        #expect(abs(unbalanced.deltaHat - 0.25) < 1e-12 && abs(unbalanced.clusteredStandardError - 0.625) < 1e-12)
        #expect(abs(unbalanced.standardError - 0.625) < 1e-12)

        let singleItemMultiSeed = PairedDeltaSummary.summarize([
            PairedScoreSample(itemId: "only", seed: 1, basePassed: false, editedPassed: true),
            PairedScoreSample(itemId: "only", seed: 2, basePassed: false, editedPassed: false),
        ])
        #expect(singleItemMultiSeed.uniqueItems == 1 && singleItemMultiSeed.standardError > 0.0)
        #expect(abs(singleItemMultiSeed.standardError - singleItemMultiSeed.unclusteredStandardError) < 1e-12)
    }

    @Test("Exact two-sided McNemar p-value matches closed-form binomial values and never overflows for large discordant counts")
    func exactMcNemarPValueClosedFormAndLargeCounts() {
        #expect(abs(PairedDeltaSummary.exactMcNemarPValue(improved: 10, regressed: 0) - 0.001953125) < 1e-15)
        #expect(abs(PairedDeltaSummary.exactMcNemarPValue(improved: 0, regressed: 10) - 0.001953125) < 1e-15)
        #expect(PairedDeltaSummary.exactMcNemarPValue(improved: 5, regressed: 5) == 1.0)
        #expect(PairedDeltaSummary.exactMcNemarPValue(improved: 5, regressed: 4) == 1.0)
        #expect(PairedDeltaSummary.exactMcNemarPValue(improved: 0, regressed: 0) == 1.0)
        #expect(PairedDeltaSummary.exactMcNemarPValue(improved: -1, regressed: 5) == 1.0)
        #expect(abs(PairedDeltaSummary.exactMcNemarPValue(improved: 20, regressed: 5) - 0.004077315330505341) < 1e-12)

        let large = PairedDeltaSummary.exactMcNemarPValue(improved: 120, regressed: 30)
        #expect(large.isFinite && large > 0.0 && abs(large - 5.973732026445792e-14) < 1e-24)

        let veryLarge = PairedDeltaSummary.exactMcNemarPValue(improved: 1000, regressed: 500)
        #expect(veryLarge.isFinite && veryLarge > 0.0 && veryLarge < 1e-35)

        let extreme = PairedDeltaSummary.exactMcNemarPValue(improved: 5000, regressed: 0)
        #expect(extreme.isFinite && extreme >= 0.0 && extreme < 1e-300)
    }
}

extension SelfRewriteChainTests {
    @Test("SelfRewriteGatePolicy enforces minPairs, positive deltaHat, maxPValue, 95% CI lower bound, and finiteness")
    func gatePolicyVerdicts() {
        let policy = SelfRewriteGatePolicy(minDelta: 0.02, maxPValue: 0.05, minPairs: 200, requirePositiveLowerBound: true)

        let tooSmall = PairedDeltaSummary(
            totalPairs: 50, baseRate: 0.50, editedRate: 0.80, standardError: 0.05, improvedPairs: 15, regressedPairs: 0
        )
        #expect(policy.evaluate(tooSmall) == .insufficientSamples && !policy.evaluate(tooSmall).isGo)

        let strongGo = PairedDeltaSummary.summarize(Self.makeSamples(improved: 20, regressed: 5, bothPass: 95, bothFail: 80))
        #expect(policy.evaluate(strongGo) == .go && policy.evaluate(strongGo).isGo)

        let negativeDelta = PairedDeltaSummary.summarize(Self.makeSamples(improved: 5, regressed: 20, bothPass: 80, bothFail: 95))
        if case .noGo(let reasons) = policy.evaluate(negativeDelta) {
            #expect(reasons.count >= 2)
        } else {
            Issue.record("expected .noGo for negative delta")
        }

        let highPValue = PairedDeltaSummary.summarize(Self.makeSamples(improved: 12, regressed: 6, bothPass: 90, bothFail: 92))
        if case .noGo(let reasons) = policy.evaluate(highPValue) {
            #expect(reasons.contains { $0.contains("McNemar p=") })
        } else {
            Issue.record("expected .noGo for high McNemar p-value")
        }

        let wideCI = PairedDeltaSummary(
            totalPairs: 200, baseRate: 0.50, editedRate: 0.55, standardError: 0.04, improvedPairs: 20, regressedPairs: 2
        )
        if case .noGo(let reasons) = policy.evaluate(wideCI) {
            #expect(reasons.count == 1 && reasons[0].contains("95% CI lower bound"))
        } else {
            Issue.record("expected .noGo when 95% CI crosses zero")
        }
        let relaxedCI = SelfRewriteGatePolicy(minDelta: 0.02, maxPValue: 0.05, minPairs: 200, requirePositiveLowerBound: false)
        #expect(relaxedCI.evaluate(wideCI) == .go)

        let nonFinite = PairedDeltaSummary(
            totalPairs: 200, baseRate: 0.50, editedRate: .nan, standardError: 0.01, improvedPairs: 20, regressedPairs: 0
        )
        if case .noGo(let reasons) = policy.evaluate(nonFinite) {
            #expect(reasons.contains { $0.contains("non-finite") })
        } else {
            Issue.record("expected .noGo for NaN summary")
        }
    }

    @Test("SelfRewriteChainLedger enforces monotonic admission, converts EditSessionPhase, and formats Markdown campaign table")
    func chainLedgerMonotonicityAndMarkdown() {
        #expect(SelfRewriteSessionOutcome(phase: .submitted(rationale: "ok", pairedTest: nil)) == .submitted(rationale: "ok"))
        #expect(SelfRewriteSessionOutcome(phase: .withdrawn(rationale: "flat")) == .withdrawn(rationale: "flat"))
        #expect(SelfRewriteSessionOutcome(phase: .exhausted(reason: "budget")) == .exhausted(reason: "budget"))
        if case .exhausted = SelfRewriteSessionOutcome(phase: .running) {
        } else {
            Issue.record("expected .running to normalize to .exhausted")
        }

        let policy = SelfRewriteGatePolicy(minDelta: 0.01, maxPValue: 0.05, minPairs: 200, requirePositiveLowerBound: true)
        let goSummary = PairedDeltaSummary.summarize(Self.makeSamples(improved: 120, regressed: 30, bothPass: 100, bothFail: 150))
        let weakSummary = PairedDeltaSummary.summarize(Self.makeSamples(improved: 10, regressed: 9, bothPass: 90, bothFail: 91))

        var ledger = SelfRewriteChainLedger()
        let r1 = ledger.record(sessionIndex: 1, outcome: .withdrawn(rationale: "no gain"), pairedSummary: nil, gatePolicy: policy, opCount: 0)
        #expect(!r1)
        #expect(ledger.activeAdapterVersion == 0 && ledger.consecutiveWithdrawals == 1)
        let r2 = ledger.record(sessionIndex: 2, outcome: .submitted(rationale: "strong"), pairedSummary: goSummary, gatePolicy: policy, opCount: 2)
        #expect(r2)
        #expect(ledger.activeAdapterVersion == 1 && ledger.consecutiveWithdrawals == 0)
        let r3 = ledger.record(sessionIndex: 3, outcome: .submitted(rationale: "weak"), pairedSummary: weakSummary, gatePolicy: policy, opCount: 1)
        #expect(!r3)
        let r4 = ledger.record(sessionIndex: 4, outcome: .submitted(rationale: "missing eval"), pairedSummary: nil, gatePolicy: policy, opCount: 1)
        #expect(!r4)
        #expect(ledger.activeAdapterVersion == 1 && ledger.acceptedSessionIndices == [2])
        #expect(ledger.withdrawnSessionIndices == [1] && ledger.rejectedSessionIndices == [3, 4])
        #expect(abs(ledger.cumulativeDelta - goSummary.deltaHat) < 1e-12)

        let md = ledger.markdownSummary()
        #expect(md.contains("| Session | Outcome | Pairs (b/c) |"))
        #expect(md.contains("| 1 | withdrawn | — | — | — | — | — | — | 0 | v0 |"))
        #expect(md.contains("| 2 | submitted | 400 (120/30) |") && md.contains("| GO | 2 | v1 |"))
        #expect(md.contains("| 3 | submitted |") && md.contains("| NO-GO | 1 | v1 |"))
        #expect(md.contains("| 4 | submitted |") && md.contains("| INSUFFICIENT | 1 | v1 |"))
        #expect(md.contains("Campaign Summary: 1/4 accepted, 1 withdrawn"))
    }
}

extension SelfRewriteChainTests {
    @Test("SelfRewriteChainRunner executes 8-session arXiv 2611.21885 campaign carrying forward only accepted ops and persisting reports")
    func eightSessionMonotonicCampaignAndPersistence() async throws {
        let tempDir = FileManager.default.temporaryDirectory.appending(path: "selfedit-chain-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let policy = SelfRewriteGatePolicy(minDelta: 0.02, maxPValue: 0.05, minPairs: 200, requirePositiveLowerBound: true)
        let config = SelfRewriteChainConfig(
            campaignId: "../qwen3.8/27b-chain",
            maxSessions: 8,
            gatePolicy: policy,
            reportDirectory: tempDir
        )
        let script = Self.eightSessionScript()
        let recorder = RecordedChainInputs()
        let runner = SelfRewriteChainRunner(config: config) { sessionIndex, activeState in
            await recorder.record(sessionIndex: sessionIndex, activeState: activeState)
            return script[sessionIndex] ?? SelfRewriteChainSessionOutput(outcome: .withdrawn(rationale: "missing"))
        }

        let report = try await runner.run()
        #expect(report.stopReason == .completedMaxSessions && report.ledger.sessions.count == 8)
        #expect(report.ledger.acceptedSessionIndices == [2, 5, 8])
        #expect(report.ledger.withdrawnSessionIndices == [1, 4, 6])
        #expect(report.ledger.rejectedSessionIndices == [3])
        #expect(report.ledger.sessions.map(\.adapterVersionAfter) == [0, 1, 1, 1, 2, 2, 2, 3])

        let expectedOps = [Self.clipOp(layer: 0, factor: 1.5), Self.clipOp(layer: 2, factor: 1.4), Self.clipOp(layer: 3, factor: 1.3), Self.clipOp(layer: 4, factor: 1.2)]
        #expect(report.activeState.activeOps == expectedOps)
        #expect(report.activeState.acceptedAdapterPaths == ["/adapters/s2", "/adapters/s5", "/adapters/s8"])

        let observed = await recorder.snapshot()
        #expect(observed[0].activeState.activeOps.isEmpty && observed[1].activeState.activeOps.isEmpty)
        #expect(observed[2].activeState.activeOps == [expectedOps[0]])
        #expect(observed[4].activeState.activeOps == [expectedOps[0]])
        #expect(observed[5].activeState.activeOps == Array(expectedOps.prefix(2)))
        #expect(observed[7].activeState.activeOps == Array(expectedOps.prefix(2)))

        let safePrefix = SelfRewriteChainRunner.sanitizedCampaignFilename(config.campaignId)
        #expect(!safePrefix.contains("/") && !safePrefix.contains(".."))
        let jsonURL = tempDir.appending(component: "\(safePrefix)-report.json")
        let mdURL = tempDir.appending(component: "\(safePrefix)-report.md")
        let decoded = try JSONDecoder().decode(SelfRewriteChainReport.self, from: try Data(contentsOf: jsonURL))
        #expect(decoded == report)
        let mdText = try String(contentsOf: mdURL, encoding: .utf8)
        #expect(mdText.contains("Campaign Summary: 3/8 accepted, 3 withdrawn") && mdText.contains("active adapter v3"))
        let perms = try #require(try FileManager.default.attributesOfItem(atPath: jsonURL.path)[.posixPermissions] as? Int)
        #expect(perms & 0o777 == 0o600)
    }

    @Test("SelfRewriteChainRunner stops early on maxConsecutiveWithdrawals after resetting streak on accepted sessions")
    func earlyStopOnMaxConsecutiveWithdrawals() async throws {
        let policy = SelfRewriteGatePolicy(minDelta: 0.02, maxPValue: 0.05, minPairs: 200, requirePositiveLowerBound: true)
        let goSummary = PairedDeltaSummary.summarize(Self.makeSamples(improved: 20, regressed: 4, bothPass: 96, bothFail: 80))
        let op1 = Self.clipOp(layer: 0, factor: 1.5)

        let runner = SelfRewriteChainRunner(
            config: SelfRewriteChainConfig(
                campaignId: "streak-stop",
                maxSessions: 8,
                gatePolicy: policy,
                maxConsecutiveWithdrawals: 2
            )
        ) { idx, _ in
            switch idx {
            case 1:
                return SelfRewriteChainSessionOutput(outcome: .withdrawn(rationale: "w1"))
            case 2:
                return SelfRewriteChainSessionOutput(
                    outcome: .submitted(rationale: "reset streak"),
                    submittedProgram: EditProgram(sessionId: "s2", ops: [op1]),
                    pairedSummary: goSummary
                )
            default:
                return SelfRewriteChainSessionOutput(outcome: .withdrawn(rationale: "w\(idx)"))
            }
        }
        let report = try await runner.run()
        #expect(report.stopReason == .maxConsecutiveWithdrawalsReached)
        #expect(report.ledger.sessions.count == 4 && report.ledger.acceptedSessionIndices == [2])
        #expect(report.ledger.withdrawnSessionIndices == [1, 3, 4] && report.activeState.activeOps == [op1])
    }

    @Test("SelfRewriteChainRunner stops cleanly on CancellationError and bridges SelfRewriteSessionResult outputs")
    func earlyStopOnCancellationAndSessionResultBridge() async throws {
        let policy = SelfRewriteGatePolicy(minDelta: 0.02, maxPValue: 0.05, minPairs: 200, requirePositiveLowerBound: true)
        let goSummary = PairedDeltaSummary.summarize(Self.makeSamples(improved: 20, regressed: 4, bothPass: 96, bothFail: 80))
        let op1 = Self.clipOp(layer: 0, factor: 1.5)

        let cancelDir = FileManager.default.temporaryDirectory.appending(path: "selfedit-cancel-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: cancelDir) }
        let runner = SelfRewriteChainRunner(
            config: SelfRewriteChainConfig(campaignId: "cancel-stop", maxSessions: 6, gatePolicy: policy, reportDirectory: cancelDir)
        ) { idx, _ in
            if idx == 1 {
                return SelfRewriteChainSessionOutput(
                    outcome: .submitted(rationale: "saved before cancel"),
                    submittedProgram: EditProgram(sessionId: "s1", ops: [op1]),
                    pairedSummary: goSummary
                )
            }
            throw CancellationError()
        }
        let report = try await runner.run()
        #expect(report.stopReason == .cancelled && report.ledger.sessions.count == 1 && report.activeState.activeOps == [op1])
        #expect(FileManager.default.fileExists(atPath: cancelDir.appending(component: "cancel-stop-report.json").path))

        let paired = PairedTestSummary(problemCount: 200, baseAccuracy: 0.5, editedAccuracy: 0.6, standardError: 0.02, wrongToRight: 24, rightToWrong: 4)
        let budget = try SelfRewriteBudget()
        let sessionResult = SelfRewriteSessionResult(
            sessionId: "s-bridge",
            phase: .submitted(rationale: "ok", pairedTest: paired),
            savedAdapterURL: cancelDir,
            submittedProgram: EditProgram(sessionId: "s-bridge", pairedTest: paired, ops: [op1]),
            budget: budget,
            turnCount: 3
        )
        let bridged = SelfRewriteChainSessionOutput(sessionResult: sessionResult)
        #expect(bridged.outcome == .submitted(rationale: "ok") && bridged.savedAdapterPath == cancelDir.path)
        #expect(bridged.pairedSummary?.totalPairs == 200 && bridged.pairedSummary?.improvedPairs == 24)
        #expect(SelfRewriteChainRunner.sanitizedCampaignFilename("///") == "campaign")
    }
}

@Suite("Self-rewriting P4 live chain integration on TinyModel.gemma4 (#676)", .serialized)
struct SelfRewriteChainLiveTests {
    static let textOProj = "model.layers.0.self_attn.o_proj"

    static func makeLiveRequest(tempRoot: URL) throws -> SelfRewriteChainLiveRequest {
        let split = PairedDatasetSplit(
            practice: [PairedProblem(id: "pr-1", prompt: "Compute 2 + 2.", expectedAnswer: "4")],
            reserved: [PairedProblem(id: "res-1", prompt: "Compute 3 + 3.", expectedAnswer: "6")]
        )
        let evalSpec = PairedEvaluationSpec(
            encode: { text in ByteTokenizer().encode(text: text, addSpecialTokens: false) + [ByteTokenizer.endOfUserTurn] },
            decode: { ids in ByteTokenizer().decode(tokenIds: ids) },
            grader: MathAnswerGrader(),
            config: PairedTestRunConfig(seeds: [7], maxTokens: 3, temperature: 0.0, stopTokenIds: [ByteTokenizer.endOfUserTurn], budgetCost: 1)
        )
        let baseSession = SelfRewriteSessionConfig(
            sessionId: "base",
            budget: try SelfRewriteBudget(maxForwardPasses: 6, maxToolCalls: 12)
        ).withTranscriptURL(tempRoot.appending(component: "transcript.jsonl"))
        let chainConfig = SelfRewriteChainConfig(
            campaignId: "tiny-chain",
            maxSessions: 2,
            gatePolicy: SelfRewriteGatePolicy(minDelta: 0.01, maxPValue: 0.05, minPairs: 200, requirePositiveLowerBound: true),
            reportDirectory: tempRoot.appending(component: "reports")
        )
        return SelfRewriteChainLiveRequest(
            chainConfig: chainConfig,
            baseSessionConfig: baseSession,
            split: split,
            evalSpec: evalSpec,
            adaptersDirectory: tempRoot.appending(component: "adapters")
        )
    }

    @Test("SelfRewriteChainRunner.runOnModel runs consecutive SelfRewriteSessionDriver sessions, marks gate-rejected adapters rejected, and keeps pristine model fingerprint")
    func runOnModelRejectsUngatedAdapterAndPreservesFingerprint() async throws {
        let model = try TinyModel.make(.gemma4)
        let origFP = ParameterFingerprint.capture(of: model)
        let tempRoot = FileManager.default.temporaryDirectory.appending(path: "selfedit-live-chain-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let request = try Self.makeLiveRequest(tempRoot: tempRoot)
        let report = try await SelfRewriteChainRunner.runOnModel(
            request: request,
            editorFactory: { sessionIndex, _ in
                if sessionIndex == 1 {
                    return ChainScriptedEditor([
                        EditEditorTurn(rationale: "skip", action: .withdraw(rationale: "nothing to edit")),
                    ])
                }
                return ChainScriptedEditor([
                    EditEditorTurn(
                        rationale: "clip",
                        action: .applyEdit(EditProgram(ops: [.clip(tensor: Self.textOProj + ".weight", factor: 1.5)]))
                    ),
                    EditEditorTurn(rationale: "eval", action: .pairedPractice(problemIds: ["pr-1"], seeds: [7])),
                    EditEditorTurn(rationale: "submit", action: .submit(rationale: "candidate")),
                ])
            },
            original: model
        )
        #expect(report.stopReason == .completedMaxSessions && report.ledger.sessions.count == 2)
        #expect(report.ledger.withdrawnSessionIndices == [1] && report.ledger.rejectedSessionIndices == [2])
        #expect(report.ledger.activeAdapterVersion == 0 && report.activeState.activeOps.isEmpty)
        let session2Dir = tempRoot.appending(component: "adapters").appending(component: "session-2")
        #expect(try EditAdapter.from(directory: session2Dir).program.approval == .rejected)
        #expect(ParameterFingerprint.capture(of: model).aggregateHash == origFP.aggregateHash)
    }
}
