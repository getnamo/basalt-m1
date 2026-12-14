import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Evolve campaign-pair extraction and escalation planner (#978)")
struct EvolveEscalationCoreTests {
    static let sampleJournal = """
        {"case_id":"train-02","candidate_id":"cand-a","prompt":"Write a clear greeting.","response":"Hello, welcome to basalt.","score":0.95,"outcome":"ok","split":"train"}
        {"case_id":"train-02","candidate_id":"cand-b","prompt":"Write a clear greeting.","response":"bad noisy output","score":0.20,"outcome":"candidate_failed","split":"train"}
        {"case_id":"train-02","candidate_id":"cand-c","prompt":"Write a clear greeting.","response":"timeout partial","score":0.0,"outcome":"target_failed","split":"train"}
        {"case_id":"train-01","candidate_id":"cand-b","prompt":"Summarize the status.","response":"All checks passed cleanly.","score":0.90,"outcome":"ok","split":"train"}
        {"case_id":"train-01","candidate_id":"cand-a","prompt":"Summarize the status.","response":"zzz broken text","score":0.10,"outcome":"ok","split":"train"}
        {"case_id":"train-03","candidate_id":"cand-d","prompt":"Summarize the status.","response":"All checks passed cleanly.","score":0.85,"outcome":"ok","split":"train"}
        {"case_id":"train-03","candidate_id":"cand-e","prompt":"Summarize the status.","response":"zzz broken text","score":0.15,"outcome":"ok","split":"train"}
        """

    @Test("Extracts deterministic contrastive pairs, skips target_failed, deduplicates, and exports 0o600 JSONL")
    func extractAndExportPairs() throws {
        let turns = try EvolveCampaignPairExtractor.parseJournal(jsonl: Self.sampleJournal)
        let policy = EvolvePairExtractionPolicy(
            minScoreGap: 0.25,
            minPairs: 2,
            maxPairsPerCase: 1,
            forbiddenCaseIDs: ["holdout-01", "anchor-01"],
            allowedCaseIDs: ["train-01", "train-02", "train-03"]
        )
        let summary = try EvolveCampaignPairExtractor.extract(turns: turns, policy: policy)
        #expect(summary.skippedTargetFailed == 1)
        #expect(summary.skippedDuplicate == 1)
        #expect(summary.pairs.count == 2)
        #expect(summary.pairs.map(\.caseID) == ["train-01", "train-02"])
        #expect(summary.pairs[0].chosen == "All checks passed cleanly.")
        #expect(summary.pairs[0].rejected == "zzz broken text")
        #expect(summary.pairs[1].chosen == "Hello, welcome to basalt.")
        #expect(summary.pairs[1].rejected == "bad noisy output")

        let reversedSummary = try EvolveCampaignPairExtractor.extract(turns: Array(turns.reversed()), policy: policy)
        #expect(reversedSummary.pairs == summary.pairs)

        let dir = FileManager.default.temporaryDirectory.appending(path: "evolve-pairs-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let outURL = dir.appending(component: "pairs.jsonl")
        let digest = try EvolveCampaignPairExtractor.writePairsJSONL(summary.pairs, to: outURL)
        #expect(digest.count == 64)

        let attrs = try FileManager.default.attributesOfItem(atPath: outURL.path)
        let perms = try #require(attrs[.posixPermissions] as? NSNumber)
        #expect(perms.intValue & 0o777 == 0o600)

        let loaded = try PreferencePairsLoader.load(from: outURL.path)
        #expect(loaded == summary.pairs.map(\.preferencePair))
    }

    @Test("Refuses holdout, anchor, out-of-split cases, and malformed journal lines")
    func isolationAndMalformedRefusals() throws {
        var holdoutTurn = EvolveCampaignTurn(
            caseID: "holdout-01", candidateID: "c1", prompt: "p", response: "r", score: 1.0, outcome: .ok
        )
        holdoutTurn.split = "holdout"
        #expect(throws: BasaltError.self) {
            _ = try EvolveCampaignPairExtractor.extract(turns: [holdoutTurn])
        }

        var anchorTurn = EvolveCampaignTurn(
            caseID: "anchor-01", candidateID: "c1", prompt: "p", response: "r", score: 1.0, outcome: .ok
        )
        anchorTurn.split = "anchor"
        #expect(throws: BasaltError.self) {
            _ = try EvolveCampaignPairExtractor.extract(turns: [anchorTurn])
        }

        let forbiddenTurn = EvolveCampaignTurn(
            caseID: "secret-holdout-9", candidateID: "c1", prompt: "p", response: "r", score: 1.0, outcome: .ok
        )
        #expect(throws: BasaltError.self) {
            _ = try EvolveCampaignPairExtractor.extract(
                turns: [forbiddenTurn],
                policy: EvolvePairExtractionPolicy(forbiddenCaseIDs: ["secret-holdout-9"])
            )
        }
        let paddedForbidden = EvolveCampaignTurn(
            caseID: " secret-holdout-9 ", candidateID: "c1", prompt: "p", response: "r", score: 1.0, outcome: .ok
        )
        #expect(throws: BasaltError.self) {
            _ = try EvolveCampaignPairExtractor.extract(
                turns: [paddedForbidden],
                policy: EvolvePairExtractionPolicy(forbiddenCaseIDs: ["secret-holdout-9"])
            )
        }
        let blankCase = EvolveCampaignTurn(
            caseID: "   ", candidateID: "c1", prompt: "p", response: "r", score: 1.0, outcome: .ok
        )
        #expect(throws: BasaltError.self) {
            _ = try EvolveCampaignPairExtractor.extract(turns: [blankCase])
        }
        #expect(throws: BasaltError.self) {
            _ = try EvolveCampaignPairExtractor.extract(
                turns: [forbiddenTurn],
                policy: EvolvePairExtractionPolicy(allowedCaseIDs: ["train-01"])
            )
        }

        let malformedLines = [
            "",
            "{not json",
            #"{"candidate_id":"c1","prompt":"p","response":"r","score":1.0,"outcome":"ok"}"#,
            #"{"case_id":"t1","candidate_id":"c1","prompt":"p","response":"r","score":true,"outcome":"ok"}"#,
            #"{"case_id":"t1","candidate_id":"c1","prompt":"p","response":"r","score":1.0,"outcome":"bogus"}"#,
        ]
        for bad in malformedLines {
            #expect(throws: BasaltError.self) {
                _ = try EvolveCampaignPairExtractor.parseJournal(jsonl: bad)
            }
        }
    }

    @Test("Plateau trigger, scale selection, DPO planner, and 0o600 provenance round-trip")
    func plannerAndTriggerLogic() throws {
        let trigger = EvolveEscalationTrigger(minDeltaQ: 0.02, plateauAttempts: 3)
        #expect(try trigger.isPlateaued(scoreHistory: [0.50, 0.55, 0.56, 0.565]) == false)
        #expect(try trigger.isPlateaued(scoreHistory: [0.50, 0.55, 0.56, 0.565, 0.569]) == true)
        #expect(try trigger.isPlateaued(scoreHistory: [0.50, 0.55, 0.56, 0.565, 0.60]) == false)
        #expect(throws: BasaltError.self) {
            _ = try trigger.isPlateaued(scoreHistory: [0.5, .nan])
        }

        let report = ContrastReport(
            layers: [DirectionLayer(index: 0, norm: 1.0, separation: 2.0)],
            bestLayer: 0,
            direction: [1.0, 0.0],
            heads: [],
            trials: [
                SteerTrial(scale: 1.0, klDivergence: 0.10, projectionShift: 0.4, antiSteeringRate: 0.05),
                SteerTrial(scale: 2.0, klDivergence: 0.20, projectionShift: 0.9, antiSteeringRate: 0.10),
                SteerTrial(scale: 4.0, klDivergence: 0.80, projectionShift: 2.0, antiSteeringRate: 0.05),
                SteerTrial(scale: 3.0, klDivergence: 0.15, projectionShift: 1.2, antiSteeringRate: 0.50),
            ]
        )
        #expect(EvolveEscalationPlanner.selectBestScale(from: report, maxKL: 0.25, maxAntiSteeringRate: 0.25) == 2.0)
        #expect(EvolveEscalationPlanner.selectBestScale(from: report, maxKL: 0.05, maxAntiSteeringRate: 0.25) == nil)

        var l3 = EvolveL3PlanConfig(heldOutPrompts: ["The quick brown fox"], beta: 0.2, iterations: 4, learningRate: 1e-3, rank: 4, seed: 7)
        l3.layers = [2, 3]
        let dpo = try EvolveEscalationPlanner.offlineDPOConfig(pairsPath: "/tmp/pairs.jsonl", outputDirectory: "/tmp/out", config: l3)
        #expect(dpo.seed == 7 && dpo.rank == 4 && dpo.layers == [2, 3] && dpo.gate?.heldOut == ["The quick brown fox"])

        let dir = FileManager.default.temporaryDirectory.appending(path: "evolve-prov-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let provURL = dir.appending(component: "provenance.json")
        var prov = EvolveEscalationProvenance(
            level: .l3DPOAdapter,
            pairCount: 4,
            pairsDigestSHA256: String(repeating: "a", count: 64),
            sourceCaseIDs: ["train-01", "train-02"],
            artifactPath: "/tmp/out",
            gatePassed: true
        )
        prov.modelFingerprint = String(repeating: "b", count: 64)
        try prov.writeOwnerOnly(to: provURL)
        let perms = try #require(FileManager.default.attributesOfItem(atPath: provURL.path)[.posixPermissions] as? NSNumber)
        #expect(perms.intValue & 0o777 == 0o600)
        #expect(try EvolveEscalationProvenance.load(from: provURL) == prov)
    }
}

@Suite("Evolve L2 steering and L3 DPO escalation end-to-end on TinyModel Qwen3 (#978)", .serialized, .timeLimit(.minutes(2)))
struct EvolveEscalationEngineTests {
    static let heldOut = ["The quick brown fox", "2 + 2 ="]

    static func samplePairs() throws -> [EvolveExtractedPair] {
        let journal = """
            {"case_id":"train-01","candidate_id":"c1","prompt":"Pick pattern A.","response":"aaaa aaaa aaaa","score":0.95,"outcome":"ok","split":"train"}
            {"case_id":"train-01","candidate_id":"c2","prompt":"Pick pattern A.","response":"zzzz zzzz zzzz","score":0.10,"outcome":"ok","split":"train"}
            {"case_id":"train-01","candidate_id":"c3","prompt":"Pick pattern A.","response":"failed timeout","score":0.0,"outcome":"target_failed","split":"train"}
            {"case_id":"train-02","candidate_id":"c1","prompt":"Repeat token A.","response":"a aaa aa aaaa","score":0.92,"outcome":"ok","split":"train"}
            {"case_id":"train-02","candidate_id":"c2","prompt":"Repeat token A.","response":"z zzz zz zzzz","score":0.12,"outcome":"candidate_failed","split":"train"}
            {"case_id":"train-03","candidate_id":"c1","prompt":"Emit warm text.","response":"aaaaaaaaaa a","score":0.88,"outcome":"ok","split":"train"}
            {"case_id":"train-03","candidate_id":"c2","prompt":"Emit warm text.","response":"zzzzzzzzzz z","score":0.08,"outcome":"ok","split":"train"}
            """
        let turns = try EvolveCampaignPairExtractor.parseJournal(jsonl: journal)
        return try EvolveCampaignPairExtractor.extract(
            turns: turns,
            policy: EvolvePairExtractionPolicy(minScoreGap: 0.2, minPairs: 3)
        ).pairs
    }

    @Test("L2 escalation builds steering overlay from campaign pairs, exports 0o600 manifest, replays on fresh engine, and rolls back cleanly on holdout regression")
    func l2SteeringEscalationAndRollback() async throws {
        let pairs = try Self.samplePairs()
        let scratch = FileManager.default.temporaryDirectory.appending(path: "evolve-l2-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }

        let engine1 = try await OverlayPortabilityEngineTests.engine(.qwen3)
        let container1 = try #require(await engine1.container)
        let pristineLogits = try await WeightDeltaTests.logits(container1)

        var looseConfig = EvolveL2PlanConfig(
            heldOutPrompts: Self.heldOut,
            scales: [1.0, 2.0, 4.0],
            maxKL: 100,
            maxPerplexityRise: 100,
            maxAntiSteeringRate: 1.0
        )
        looseConfig.topHeads = 0
        let exportURL = scratch.appending(component: "overlays/steering.overlay.json")
        let result = try await engine1.escalateL2Steering(pairs: pairs, config: looseConfig, exportPath: exportURL)
        let overlay = try #require(result.overlay)
        let manifest = try #require(result.manifest)
        #expect(result.provenance.gatePassed == true)
        #expect(result.provenance.rollbackPerformed == false)
        #expect(result.provenance.modelFingerprint == manifest.fingerprint)
        #expect(manifest.kind == .steeringCommit)
        #expect(try await WeightDeltaTests.logits(container1) != pristineLogits)

        let perms = try #require(FileManager.default.attributesOfItem(atPath: exportURL.path)[.posixPermissions] as? NSNumber)
        #expect(perms.intValue & 0o777 == 0o600)
        let expectedTokens = try await OverlayPortabilityEngineTests.greedyTokens(in: container1, prompts: Self.heldOut)

        let engine2 = try await OverlayPortabilityEngineTests.engine(.qwen3)
        let container2 = try #require(await engine2.container)
        let loadedManifest = try OverlayManifest.load(fromFile: exportURL.path)
        let imported = try await engine2.importOverlay(loadedManifest, gate: nil)
        #expect(imported.overlay != nil && imported.report?.passed == true)
        #expect(try await OverlayPortabilityEngineTests.greedyTokens(in: container2, prompts: Self.heldOut) == expectedTokens)

        try await engine1.undo(overlay.id)
        #expect(try await WeightDeltaTests.logits(container1) == pristineLogits)

        let rejectedURL = scratch.appending(component: "overlays/rejected.overlay.json")
        let regressed = try await engine1.escalateL2Steering(
            pairs: pairs,
            config: looseConfig,
            exportPath: rejectedURL,
            holdoutVerifier: { false }
        )
        #expect(regressed.overlay == nil)
        #expect(regressed.manifest == nil)
        #expect(regressed.provenance.gatePassed == false)
        #expect(regressed.provenance.rollbackPerformed == true)
        #expect(await engine1.overlays().isEmpty)
        #expect(!FileManager.default.fileExists(atPath: rejectedURL.path))
        #expect(try await WeightDeltaTests.logits(container1) == pristineLogits)
    }

    @Test("L2 escalation rolls back live steering overlay under cancellation shield when task is cancelled during verification")
    func l2SteeringRollbackOnCancellation() async throws {
        let pairs = try Self.samplePairs()
        let scratch = FileManager.default.temporaryDirectory.appending(path: "evolve-l2-cancel-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }

        let engine = try await OverlayPortabilityEngineTests.engine(.qwen3)
        let container = try #require(await engine.container)
        let pristineLogits = try await WeightDeltaTests.logits(container)
        var config = EvolveL2PlanConfig(
            heldOutPrompts: Self.heldOut,
            scales: [1.0, 2.0, 4.0],
            maxKL: 100,
            maxPerplexityRise: 100,
            maxAntiSteeringRate: 1.0
        )
        config.topHeads = 0
        let cancelledURL = scratch.appending(component: "overlays/cancelled.overlay.json")
        let cancelledTask = Task {
            try await engine.escalateL2Steering(
                pairs: pairs,
                config: config,
                exportPath: cancelledURL,
                holdoutVerifier: {
                    withUnsafeCurrentTask { $0?.cancel() }
                    return true
                }
            )
        }
        await #expect(throws: BasaltError.self) {
            _ = try await cancelledTask.value
        }
        #expect(await engine.overlays().isEmpty)
        #expect(!FileManager.default.fileExists(atPath: cancelledURL.path))
        #expect(try await WeightDeltaTests.logits(container) == pristineLogits)
    }

    @Test("L3 escalation writes 0o600 pairs.jsonl, trains DPO adapter with provenance, and cleans up rejected adapter on gate failure")
    func l3DPOEscalationAndGateRollback() async throws {
        let pairs = try Self.samplePairs()
        let scratch = FileManager.default.temporaryDirectory.appending(path: "evolve-l3-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let pristineLogits = try await WeightDeltaTests.logits(container)

        var passConfig = EvolveL3PlanConfig(
            heldOutPrompts: Self.heldOut,
            beta: 0.2,
            iterations: 3,
            learningRate: 1e-3,
            rank: 4,
            seed: 42
        )
        passConfig.layers = [2, 3]
        passConfig.maxSeqLen = 128
        passConfig.maxKL = 100
        passConfig.maxPerplexityRise = 100

        let passDir = scratch.appending(component: "pass")
        let passed = try await engine.escalateL3DPO(pairs: pairs, config: passConfig, workspaceDirectory: passDir)
        #expect(passed.report.losses.count == 3 && passed.report.losses.allSatisfy(\.isFinite))
        #expect(passed.provenance.gatePassed == true)
        #expect(passed.provenance.rollbackPerformed == false)
        #expect(passed.provenance.sourceCaseIDs == ["train-01", "train-02", "train-03"])
        #expect(OverlayManifest.isValidFingerprint(passed.provenance.modelFingerprint ?? ""))
        #expect(FileManager.default.fileExists(atPath: passDir.appending(component: "adapter/adapters.safetensors").path))
        let pairsPerms = try #require(FileManager.default.attributesOfItem(atPath: passed.pairsPath)[.posixPermissions] as? NSNumber)
        #expect(pairsPerms.intValue & 0o777 == 0o600)
        let savedProv = try EvolveEscalationProvenance.load(from: passDir.appending(component: "provenance.json"))
        #expect(savedProv == passed.provenance)
        #expect(try await WeightDeltaTests.logits(container) == pristineLogits)

        var strictConfig = passConfig
        strictConfig.learningRate = 2e-2
        strictConfig.maxKL = 0
        strictConfig.maxPerplexityRise = 0
        let failDir = scratch.appending(component: "fail")
        let failed = try await engine.escalateL3DPO(pairs: pairs, config: strictConfig, workspaceDirectory: failDir)
        #expect(failed.provenance.gatePassed == false)
        #expect(failed.provenance.rollbackPerformed == true)
        #expect(!FileManager.default.fileExists(atPath: failDir.appending(component: "adapter").path))
        #expect(try await WeightDeltaTests.logits(container) == pristineLogits)
    }
}
