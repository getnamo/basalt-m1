import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("CellGemma E4B vocab integrity, cell-sentence validation, and embedding-aware MACaQ+PV-Tuning (#1189)", .serialized)
struct CellGemmaE4BTests {
    @Test("CellGemmaProfile metadata, Codable round-trip, and cell-sentence prompt validation")
    func profileMetadataAndCellSentenceValidation() throws {
        let profile = CellGemmaProfile()
        #expect(profile.name == "cellgemma")
        #expect(CellGemmaProfile.modelId == "google/cellgemma-e4b")
        #expect(CellGemmaProfile.supports(modelType: "gemma4"))
        #expect(CellGemmaProfile.supports(modelType: "gemma4_text"))
        #expect(!CellGemmaProfile.supports(modelType: "qwen3"))
        #expect(CellGemmaProfile.matches(modelIdOrPath: "google/cellgemma-e4b"))
        #expect(CellGemmaProfile.recommendedTargetSpec == "macaq:affine:4:64")
        #expect(profile.thinkingMarkers.open.isEmpty && profile.thinkingMarkers.close.isEmpty)
        #expect(profile.templateContext(for: .disabled)["enable_thinking"] as? Bool == false)

        let decoded = try JSONDecoder().decode(CellGemmaProfile.self, from: try JSONEncoder().encode(profile))
        #expect(decoded == profile)

        let validPrompt = "Cell sentence: MALAT1 GAPDH ACTB TP53 BRCA1 CD8A HLA-DRA MT-CO1"
        let validReport = try profile.requireValidCellSentence(validPrompt)
        #expect(validReport.valid)
        #expect(validReport.extractedGenes == ["MALAT1", "GAPDH", "ACTB", "TP53", "BRCA1", "CD8A", "HLA-DRA", "MT-CO1"])
        #expect(validReport.uniqueGeneCount == 8)

        let known = Set(CellGemmaProfile.canonicalGeneSymbols)
        let scoped = try profile.requireValidCellSentence("TP53 BRCA1 GAPDH CD8A", knownGenes: known)
        #expect(scoped.uniqueGeneCount == 4)

        #expect(throws: BasaltError.self) { _ = try profile.requireValidCellSentence("") }
        #expect(throws: BasaltError.self) { _ = try profile.requireValidCellSentence("hello world this is prose") }
        #expect(throws: BasaltError.self) { _ = try profile.requireValidCellSentence("TP53 TP53 BRCA1", knownGenes: known) }
        #expect(throws: BasaltError.self) { _ = try profile.requireValidCellSentence("TP53 UNKNOWN_GENE BRCA1", knownGenes: known) }
    }

    @Test("Extended gene-symbol tokenizer.json and added_tokens.json parse atomically with zero subword splits across 20k+ vocab")
    func extendedGeneVocabZeroSplitAnd20KScale() async throws {
        let dir20k = try CellGemmaTestFixture.writeTokenizerDirectory(
            atomicGenes: CellGemmaProfile.canonicalGeneSymbols, extraSyntheticGenes: 20_050, includeAddedTokensFile: true
        )
        defer { try? FileManager.default.removeItem(at: dir20k) }

        let profile = CellGemmaProfile()
        let staticAudit = try profile.auditVocabulary(at: dir20k)
        #expect(staticAudit.passed)
        #expect(staticAudit.detectedGeneTokenCount >= 20_000)
        #expect(staticAudit.verifiedSymbols == CellGemmaProfile.canonicalGeneSymbols)
        #expect(staticAudit.findings.isEmpty)
        try staticAudit.assertZeroSplit()

        let dirLive = try CellGemmaTestFixture.writeTokenizerDirectory(
            atomicGenes: CellGemmaProfile.canonicalGeneSymbols, extraSyntheticGenes: 0, includeAddedTokensFile: true
        )
        defer { try? FileManager.default.removeItem(at: dirLive) }

        let liveOpts = GeneVocabularyAuditOptions(minimumGeneTokenCount: CellGemmaProfile.canonicalGeneSymbols.count)
        let liveAudit = try await CellGemmaQuantizationGuard.auditTokenizer(at: dirLive, profile: profile, options: liveOpts)
        #expect(liveAudit.passed && liveAudit.findings.isEmpty)
        for gene in ["TP53", "BRCA1", "GAPDH", "CD8A", "HLA-DRA", "MT-CO1"] {
            #expect(liveAudit.geneTokenIds[gene] != nil)
        }
    }

    @Test("Fail-closed rejection on split gene tokens, conflicting added_tokens.json IDs, and undersized gene vocabs")
    func failClosedOnSplitAndMisconfiguredGeneTokens() async throws {
        let missingTP53 = CellGemmaProfile.canonicalGeneSymbols.filter { $0 != "TP53" }
        let splitDir = try CellGemmaTestFixture.writeTokenizerDirectory(
            atomicGenes: missingTP53, extraSyntheticGenes: 0, includeAddedTokensFile: false
        )
        defer { try? FileManager.default.removeItem(at: splitDir) }

        let profile = CellGemmaProfile()
        let permissiveOpts = GeneVocabularyAuditOptions(
            minimumGeneTokenCount: missingTP53.count, checkCellSentenceRoundTrip: true, failClosed: false
        )
        let splitAudit = try await CellGemmaQuantizationGuard.auditTokenizer(at: splitDir, profile: profile, options: permissiveOpts)
        #expect(!splitAudit.passed)
        let tp53Finding = try #require(splitAudit.findings.first { $0.symbol == "TP53" })
        #expect(tp53Finding.reason == .subwordSplit && tp53Finding.encodedIds.count > 1)
        #expect(throws: BasaltError.self) { try splitAudit.assertZeroSplit() }
        await #expect(throws: BasaltError.self) {
            _ = try await CellGemmaQuantizationGuard.auditTokenizer(
                at: splitDir, profile: profile,
                options: GeneVocabularyAuditOptions(minimumGeneTokenCount: missingTP53.count, failClosed: true)
            )
        }

        let conflictDir = try CellGemmaTestFixture.writeTokenizerDirectory(
            atomicGenes: CellGemmaProfile.canonicalGeneSymbols, extraSyntheticGenes: 0,
            includeAddedTokensFile: true, corruptAddedTokensOverride: ["BRCA1": 999_999]
        )
        defer { try? FileManager.default.removeItem(at: conflictDir) }
        #expect(throws: BasaltError.self) {
            _ = try profile.auditVocabulary(
                at: conflictDir,
                options: GeneVocabularyAuditOptions(minimumGeneTokenCount: CellGemmaProfile.canonicalGeneSymbols.count, failClosed: true)
            )
        }

        let undersizedDir = try CellGemmaTestFixture.writeTokenizerDirectory(
            atomicGenes: CellGemmaProfile.canonicalGeneSymbols, extraSyntheticGenes: 0, includeAddedTokensFile: true
        )
        defer { try? FileManager.default.removeItem(at: undersizedDir) }
        #expect(throws: BasaltError.self) {
            _ = try profile.auditVocabulary(at: undersizedDir, options: GeneVocabularyAuditOptions())
        }
    }

    @Test("Embedding/head protection pins 8-bit embed_tokens and lm_head within 3.5-4.5 GB macaq:affine:4:64 budget and boosts gene sensitivities")
    func protectedAllocationAndRowSensitivities() throws {
        let policy = CellGemmaQuantizationPolicy.defaultPolicy
        try policy.validate()
        #expect(try policy.macaqTargetMode() == .affine(bits: 4, groupSize: 64))

        let candidates: [CellGemmaLayerCandidate] = [
            CellGemmaLayerCandidate(path: "model.embed_tokens", elements: 282_000 * 2560, sensitivityScore: 0.2),
            CellGemmaLayerCandidate(path: "lm_head", elements: 282_000 * 2560, sensitivityScore: 0.2),
            CellGemmaLayerCandidate(path: "model.embed_tokens_per_layer", elements: 282_000 * 256, sensitivityScore: 0.1),
            CellGemmaLayerCandidate(path: "model.layers.0.mlp.gate_proj", elements: 512 * 1024 * 640, sensitivityScore: 9.5),
            CellGemmaLayerCandidate(path: "model.layers.1.self_attn.o_proj", elements: 512 * 1024 * 640, sensitivityScore: 8.5),
            CellGemmaLayerCandidate(path: "model.layers.2.mlp.down_proj", elements: 3_100_000_000, sensitivityScore: 7.5),
        ]
        let plan = try CellGemmaQuantizationGuard.planAllocation(candidates: candidates, fixedBytes: 50_000_000, policy: policy)
        #expect(plan.bitWidthByLayer["model.embed_tokens"] == 8)
        #expect(plan.bitWidthByLayer["lm_head"] == 8)
        #expect(plan.bitWidthByLayer["model.embed_tokens_per_layer"] == 8)
        #expect(plan.bitWidthByLayer["model.layers.0.mlp.gate_proj"] == 8)
        #expect(plan.bitWidthByLayer["model.layers.1.self_attn.o_proj"] == 4)
        #expect(plan.bitWidthByLayer["model.layers.2.mlp.down_proj"] == 4)
        #expect(plan.withinTargetRange)
        #expect(plan.totalEstimatedBytes >= policy.minTargetBytes && plan.totalEstimatedBytes <= policy.maxTargetBytes)
        #expect(plan.pvTunablePaths.contains("model.layers.0.mlp.gate_proj") && !plan.pvTunablePaths.contains("model.embed_tokens"))
        #expect(plan.pvFrozenPaths.contains("model.embed_tokens") && plan.pvFrozenPaths.contains("lm_head"))

        let mixed = CellGemmaQuantizationGuard.mixedBits(from: plan, policy: policy)
        #expect(mixed.low == 4 && mixed.high == 8 && mixed.groupSize == 64)
        #expect(mixed.highLayers.contains("model.embed_tokens") && mixed.highLayers.contains("lm_head"))

        var tightPolicy = policy
        tightPolicy.targetBudgetBytes = 3_600_000_000
        let impossible = [CellGemmaLayerCandidate(path: "model.embed_tokens", elements: 4_000_000_000, sensitivityScore: 1.0)]
        #expect(throws: BasaltError.self) { _ = try CellGemmaQuantizationGuard.planAllocation(candidates: impossible, policy: tightPolicy) }

        let weights = MLXArray.ones([8, 64], dtype: .float32)
        let sens = CellGemmaQuantizationGuard.computeRowSensitivities(weight: weights, geneTokenIDs: [5, 6], policy: policy)
        #expect(sens.count == 8 && sens[5] > sens[0] * 3.5 && sens[6] > sens[1] * 3.5)
    }
}

extension CellGemmaE4BTests {
    @Test("Tiny Gemma4 MACaQ 4-bit + PV-Tuning keeps 8-bit embed_tokens/lm_head, lowers KL, and preserves gene rank ordering")
    func tinyGemma4ProtectedMACaQPVTuneAndRankPreservation() throws {
        let teacher = try TinyModel.make(.gemma4, adding: "\"tie_word_embeddings\": false, ")
        let student = try TinyModel.make(.gemma4, adding: "\"tie_word_embeddings\": false, ")
        let studentModule = student as Module
        let teacherParams = Dictionary(uniqueKeysWithValues: (teacher as Module).parameters().flattened())
        studentModule.update(parameters: ModuleParameters.unflattened(Array(teacherParams)))
        try student.prepare()
        eval(teacher as Module, studentModule)

        let geneIDs = Array(200 ..< 224)
        let policy = CellGemmaQuantizationPolicy.defaultPolicy
        let protection = try CellGemmaQuantizationGuard.protectEmbeddingsAndHead(
            in: studentModule, geneTokenIDs: Set(geneIDs), policy: policy
        )
        #expect(protection.protectedEmbeddingPaths.contains("model.embed_tokens"))
        #expect(protection.protectedHeadPaths.contains("lm_head"))
        #expect(protection.minGeneRowCosine >= 0.999)

        let calBatches = CellGemmaTestFixture.makeCalibrationSequences()
        let trainBatches = calBatches.map { CellGemmaTestFixture.teacherBatch(from: teacher, tokens: $0) }
        let valBatches = [CellGemmaTestFixture.teacherBatch(from: teacher, tokens: CellGemmaTestFixture.makeValidationSequence())]

        var macCfg = policy.macaqConfig(hadamardBlock: 64)
        macCfg.maxFlipIterations = 4
        let (macSummary, _) = try MACaQRefiner.quantizeModel(
            student, targetMode: try policy.macaqTargetMode(), calibrationTokenBatches: calBatches, config: macCfg
        )
        #expect(macSummary.refinedLayers > 0)

        var pvCfg = policy.pvTuneConfig(preset: .fast)
        pvCfg.globalContinuousSteps = 6
        pvCfg.continuousStepsPerGroup = 3
        pvCfg.batchesPerDiscreteStep = 4
        pvCfg.continuousLR = 1e-3
        pvCfg.discreteFractions = [0.02, 0.005, 0.001, 0.0002]
        pvCfg.groupSizeBlocks = 2

        let pvSummary = try PVTuner.tune(student, train: trainBatches, val: valBatches, config: pvCfg)
        #expect(pvSummary.trainKLAfter <= pvSummary.trainKLBefore + 1e-5)
        #expect(pvSummary.valKLAfter <= pvSummary.valKLBefore + 1e-5)
        try CellGemmaQuantizationGuard.verifyProtectedModules(in: studentModule, policy: policy)

        var tinyEvalPolicy = policy
        tinyEvalPolicy.maxAllowedGeneKL = 0.25
        tinyEvalPolicy.minTopKGeneRankOverlap = 0.60
        tinyEvalPolicy.minSpearmanRankCorrelation = 0.75
        let rankReport = try CellGemmaQuantizationGuard.verifyGeneRankPreservation(
            reference: teacher, quantized: student,
            tokenBatches: Array(calBatches.prefix(2)), geneTokenIDs: geneIDs, topK: 8, policy: tinyEvalPolicy
        )
        #expect(rankReport.passed && rankReport.minGeneEmbeddingCosine >= 0.999)
        #expect(rankReport.evaluatedGeneTokenCount == geneIDs.count)
        try rankReport.assertPreserved()
    }

    @Test("Quantization guard fails closed when protected embed_tokens or lm_head is downgraded to 4-bit")
    func failClosedOnFourBitEmbeddingDowngrade() throws {
        let unsafeModel = try TinyModel.make(.gemma4)
        let unsafeModule = unsafeModel as Module
        let origEmb = try #require(unsafeModule.namedModules().first { $0.0 == "model.embed_tokens" }?.1 as? Embedding)
        let q4Emb = QuantizedEmbedding(weight: origEmb.weight, groupSize: 64, bits: 4, mode: .affine)
        try FlintModel.applyLeafModuleUpdatesChecked([("model.embed_tokens", q4Emb)], in: unsafeModule)
        #expect(throws: BasaltError.self) {
            try CellGemmaQuantizationGuard.verifyProtectedModules(in: unsafeModule, policy: .defaultPolicy)
        }
    }
}

private enum CellGemmaTestFixture {
    static func makeCalibrationSequences() -> [[Int32]] {
        var batches: [[Int32]] = []
        for b in 0 ..< 4 {
            var row: [Int32] = []
            for step in 0 ..< 20 {
                row.append(Int32(200 + ((b * 7 + step * 5) % 24)))
            }
            batches.append(row)
        }
        return batches
    }

    static func makeValidationSequence() -> [Int32] {
        var seq: [Int32] = []
        for step in 0 ..< 20 {
            seq.append(Int32(200 + ((step * 11 + 3) % 24)))
        }
        return seq
    }

    static func teacherBatch(from teacher: any LanguageModel, tokens: [Int32], topK: Int = 16) -> PVTeacherBatch {
        let logits = teacher(LMInput.Text(tokens: MLXArray(tokens)[.newAxis]), cache: nil, state: nil).logits[0].asType(.float32)
        let logp = logits - logSumExp(logits, axis: -1, keepDims: true)
        let ids = argPartition(-logp, kth: topK - 1, axis: -1)[0..., 0 ..< topK]
        let vals = takeAlong(logp, ids, axis: -1)
        eval(ids, vals)
        return PVTeacherBatch(
            tokens: tokens, topIDs: ids.asArray(Int32.self), topLogprobs: vals.asArray(Float.self),
            seqLen: tokens.count, topK: topK
        )
    }

    static func writeTokenizerDirectory(
        atomicGenes: [String],
        extraSyntheticGenes: Int,
        includeAddedTokensFile: Bool,
        corruptAddedTokensOverride: [String: Int] = [:]
    ) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("cellgemma-tok-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let built = buildVocabMaps(
            atomicGenes: atomicGenes, extraSyntheticGenes: extraSyntheticGenes,
            corruptAddedTokensOverride: corruptAddedTokensOverride
        )
        let tokenizerJSON: [String: Any] = [
            "version": "1.0", "added_tokens": built.added, "normalizer": NSNull(),
            "pre_tokenizer": ["type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true],
            "post_processor": NSNull(),
            "decoder": ["type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always"],
            "model": [
                "type": "BPE", "dropout": NSNull(), "unk_token": "<unk>",
                "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false,
                "vocab": built.vocab, "merges": ["T P", "5 3", "\u{2581} TP", "B R", "C A", "G A", "P D"],
            ],
        ]
        let tokConfig: [String: Any] = [
            "tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>", "eos_token": "</s>", "pad_token": "<pad>",
        ]
        let modelConfig: [String: Any] = [
            "model_type": "gemma4", "text_config": ["model_type": "gemma4_text", "vocab_size": built.nextId],
        ]
        try writeJSON(tokenizerJSON, to: dir.appendingPathComponent("tokenizer.json"))
        try writeJSON(tokConfig, to: dir.appendingPathComponent("tokenizer_config.json"))
        try writeJSON(modelConfig, to: dir.appendingPathComponent("config.json"))
        if includeAddedTokensFile { try writeJSON(built.addedFileMap, to: dir.appendingPathComponent("added_tokens.json")) }
        return dir
    }

    private static func buildVocabMaps(
        atomicGenes: [String], extraSyntheticGenes: Int, corruptAddedTokensOverride: [String: Int]
    ) -> (vocab: [String: Int], added: [[String: Any]], addedFileMap: [String: Int], nextId: Int) {
        var vocab: [String: Int] = [
            "<pad>": 0, "</s>": 1, "<unk>": 2, "\u{2581}": 3, "T": 4, "P": 5, "TP": 6, "5": 7, "3": 8, "53": 9,
            "B": 10, "R": 11, "C": 12, "A": 13, "1": 14, "G": 15, "D": 16, "H": 17, "8": 18, "\u{2581}TP": 19,
        ]
        var added: [[String: Any]] = [
            ["id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true],
            ["id": 1, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true],
            ["id": 2, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true],
        ]
        var addedFileMap: [String: Int] = [:]
        var nextId = 100
        for gene in atomicGenes {
            added.append(["id": nextId, "content": gene, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false])
            addedFileMap[gene] = nextId
            vocab[gene] = nextId
            nextId += 1
        }
        for idx in 0 ..< extraSyntheticGenes {
            let sym = "GENE\(idx)"
            added.append(["id": nextId, "content": sym, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false])
            addedFileMap[sym] = nextId
            nextId += 1
        }
        for (k, v) in corruptAddedTokensOverride { addedFileMap[k] = v }
        return (vocab, added, addedFileMap, nextId)
    }

    private static func writeJSON(_ obj: [String: Any], to url: URL) throws {
        let data = try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
        try data.write(to: url)
    }
}
