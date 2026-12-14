import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("Token-row surgery end-to-end (#981)", .serialized)
struct TokenRowSurgeryTests {

    @Test("Quantized Q4 checkpoint via HF extensionless read-only symlinks audits, heals, and fuses with 0o700/0o600 permissions")
    func quantizedSymlinkedCheckpointAuditHealAndFuse() throws {
        let env = try SurgeryFixture.makeSymlinkedQ4Env()
        defer { try? FileManager.default.removeItem(at: env.root) }

        let before = try VocabAuditCore.audit(directory: env.snapshotDir)
        #expect(before.tied)
        #expect(before.embedDType == "Q4")
        #expect(before.vocabSize == 16 && before.hiddenSize == 64)
        #expect(before.embedSummary.dead == 3)
        let reasons = Set(before.findings.map(\.reason))
        #expect(reasons.contains(.lowNorm) && reasons.contains(.clone))

        let encodedAudit = try JSONEncoder().encode(before)
        let decodedAudit = try JSONDecoder().decode(VocabAuditReport.self, from: encodedAudit)
        #expect(decodedAudit == before)

        let spec = VocabHealSpec(targets: [
            VocabHealTarget(target: .id(12), anchors: [VocabAnchorWeight(ref: .id(0), weight: 1.0)]),
            VocabHealTarget(target: .id(13), anchors: [VocabAnchorWeight(ref: .id(1), weight: 0.7), VocabAnchorWeight(ref: .id(2), weight: 0.3)]),
            VocabHealTarget(target: .id(14), anchors: [VocabAnchorWeight(ref: .id(1), weight: 0.7), VocabAnchorWeight(ref: .id(2), weight: 0.3)]),
        ])
        let healOut = env.root.appendingPathComponent("healed-q4")
        let healReport = try VocabHealCore.heal(sourceDirectory: env.snapshotDir, outputDirectory: healOut, spec: spec)
        #expect(healReport.healedCount == 3)
        for row in healReport.rows {
            #expect(row.maxPairwiseCos < 0.9)
        }
        try SurgeryFixture.assertSecurePermissions(in: healOut)

        let after = try VocabAuditCore.audit(directory: healOut)
        #expect(after.embedSummary.dead == 0 && after.embedSummary.weak == 0)
        #expect(after.findings.isEmpty)

        let fuseOut = env.root.appendingPathComponent("fused-q4")
        let deltas = VocabSparseDeltaSet(
            tokenIds: [12, 13],
            hiddenSize: 64,
            embedDeltas: [
                [Float](repeating: 0.05, count: 64),
                [Float](repeating: -0.04, count: 64),
            ]
        )
        let fuseReport = try VocabHealCore.fuseSparseDeltas(sourceDirectory: env.snapshotDir, outputDirectory: fuseOut, deltas: deltas)
        #expect(fuseReport.fusedTokenCount == 2)
        try SurgeryFixture.assertSecurePermissions(in: fuseOut)
    }

    @Test("TinyModel auditModel detects injected dead and clone rows across dense, quantized Q4, tied Gemma4, and AliceAI fixtures")
    func tinyModelAuditDenseAndQuantized() throws {
        let model = try TinyModel.make(.qwen3)
        try SurgeryFixture.injectDeadAndCloneRows(in: model, lowNormId: 250, cloneA: 251, cloneB: 252)
        let added: [Int: String] = [249: "<|live|>", 250: "<|low|>", 251: "<|clone_a|>", 252: "<|clone_b|>"]

        let denseReport = try TokenRowSurgery.auditModel(model, addedTokens: added)
        #expect(!denseReport.tied)
        #expect(denseReport.embedSummary.dead == 3 && denseReport.embedSummary.live == 1)
        #expect(denseReport.headSummary?.dead == 3 && denseReport.headSummary?.live == 1)
        let embedByID = Dictionary(uniqueKeysWithValues: denseReport.findings.filter { $0.table == .embed }.map { ($0.tokenId, $0) })
        #expect(embedByID[250]?.reason == .lowNorm)
        #expect(embedByID[251]?.reason == .clone)
        #expect(embedByID[252]?.reason == .clone)

        MLXNN.quantize(model: model, groupSize: 32, bits: 4, mode: .affine)
        let quantReport = try TokenRowSurgery.auditModel(model, addedTokens: added)
        #expect(quantReport.embedDType == "Q4" && quantReport.headDType == "Q4")
        #expect(quantReport.embedSummary.dead == 3)
        #expect(quantReport.headSummary?.dead == 3)

        let tied = try TinyModel.make(.gemma4KEqV)
        let tiedReport = try TokenRowSurgery.auditModel(tied, addedTokens: [250: "<|t0|>", 251: "<|t1|>"])
        #expect(tiedReport.tied && tiedReport.headSummary == nil && tiedReport.vocabSize == 256)

        let alice = try TinyModel.make(.aliceAI)
        let aliceReport = try TokenRowSurgery.auditModel(alice, addedTokens: [250: "<|a0|>", 251: "<|a1|>"])
        #expect(!aliceReport.tied && aliceReport.headSummary != nil)
    }

    @Test("Anchor init and sparse row tuning heal dead rows, drop loss, restore eval mode, and keep non-target rows bit-exact")
    func anchorInitAndSparseTuningBitExactFrozen() throws {
        let model = try TinyModel.make(.qwen3)
        try SurgeryFixture.injectDeadAndCloneRows(in: model, lowNormId: 250, cloneA: 251, cloneB: 252)
        model.train(false)

        let frozenTokens = MLXArray([Int32(1), 2, 3, 4, 10, 20]).reshaped([1, 6])
        let probeHidden = MLXRandom.normal([1, 2, 64], key: MLXRandom.key(9811)).asType(.float32)
        let stockEmbed = try SurgeryFixture.embeddingLayer(in: model)(frozenTokens)
        let stockHead = try SurgeryFixture.headLayer(in: model)(probeHidden)
        let stockSeq = model(MLXArray([Int32(10), 250, 251]).reshaped([1, 3]), cache: nil)
        eval(stockEmbed, stockHead, stockSeq)

        let active = [250, 251, 252]
        let attachment = try SparseTokenRowAdapter.attach(to: model, tokenIds: active)
        let specs = [
            TokenRowAnchorSpec(tokenId: 250, anchors: [TokenRowAnchorWeight(tokenId: 5, weight: 0.7), TokenRowAnchorWeight(tokenId: 6, weight: 0.3)]),
            TokenRowAnchorSpec(tokenId: 251, anchors: [TokenRowAnchorWeight(tokenId: 7, weight: 1.0)]),
            TokenRowAnchorSpec(tokenId: 252, anchors: [TokenRowAnchorWeight(tokenId: 7, weight: 1.0)]),
        ]
        let initSummaries = try TokenRowSurgery.initializeFromAnchors(
            in: model,
            attachment: attachment,
            specs: specs,
            options: VocabHealOptions(epsilon: 0.15, seed: 981)
        )
        #expect(initSummaries.count == 6)

        let added: [Int: String] = [249: "<|live|>", 250: "<|low|>", 251: "<|clone_a|>", 252: "<|clone_b|>"]
        let postInitAudit = try TokenRowSurgery.auditModel(model, addedTokens: added)
        #expect(postInitAudit.embedSummary.dead == 0 && postInitAudit.embedSummary.weak == 0)
        #expect(postInitAudit.headSummary?.dead == 0 && postInitAudit.headSummary?.weak == 0)

        let sequences = [
            [10, 250, 251, 252],
            [11, 251, 252, 250],
        ]
        let config = SparseTokenRowTrainConfig(learningRate: 2e-2, iterations: 20, maxRowGradNorm: 1.0)
        let result = try SparseTokenRowTrainer.trainAttachedResident(
            model: model,
            attachment: attachment,
            sequences: sequences,
            config: config
        )
        #expect(!model.training)
        #expect(result.finalLoss < result.initialLoss * 0.85)
        let embedDeltas = try #require(result.deltas.embedDeltas)
        let headDeltas = try #require(result.deltas.headDeltas)
        #expect(embedDeltas.contains { SurgeryFixture.l2Norm($0) > 1e-4 })
        #expect(headDeltas.contains { SurgeryFixture.l2Norm($0) > 1e-4 })

        let afterEmbed = try SurgeryFixture.embeddingLayer(in: model)(frozenTokens)
        let afterHead = try SurgeryFixture.headLayer(in: model)(probeHidden)
        eval(afterEmbed, afterHead)
        #expect(SurgeryFixture.maxAbsDiff(stockEmbed, afterEmbed) == 0)
        SurgeryFixture.assertUntouchedLogitsExact(stock: stockHead, after: afterHead, active: Set(active), vocabSize: 256)

        _ = SparseTokenRowAdapter.revert(in: model)
        let reverted = model(MLXArray([Int32(10), 250, 251]).reshaped([1, 3]), cache: nil)
        eval(reverted)
        #expect(SurgeryFixture.maxAbsDiff(stockSeq, reverted) == 0)
    }

    @Test("Quantized sparse adapter preserves MXFP4 bias and trains quantized Q4 TinyModel safely")
    func quantizedSparseAdapterBiasAndQ4Training() throws {
        let baseWeight = MLXRandom.normal([64, 64], key: MLXRandom.key(9812)).asType(.bfloat16)
        let baseBias = MLXRandom.normal([64], key: MLXRandom.key(9813)).asType(.bfloat16)
        let denseLinear = Linear(weight: baseWeight, bias: baseBias)
        let mxfp4Linear = QuantizedLinear(denseLinear, groupSize: 32, bits: 4, mode: .mxfp4)
        let x = MLXRandom.normal([1, 4, 64], key: MLXRandom.key(9814)).asType(.bfloat16)
        let stockOut = mxfp4Linear(x)
        eval(stockOut)

        let plan = try SparseTokenRowPlan(vocabSize: 64, hiddenSize: 64, tokenIds: [60, 61])
        let wrapped = QuantizedSparseTokenRowLinear(base: mxfp4Linear, plan: plan)
        #expect(wrapped.mode == .mxfp4 && wrapped.bias != nil)
        let wrappedOut = wrapped(x)
        eval(wrappedOut)
        #expect(SurgeryFixture.maxAbsDiff(stockOut, wrappedOut) == 0)

        let reverted = try #require(wrapped.revertedModule() as? QuantizedLinear)
        #expect(reverted.mode == .mxfp4 && reverted.bias != nil)
        let revertedOut = reverted(x)
        eval(revertedOut)
        #expect(SurgeryFixture.maxAbsDiff(stockOut, revertedOut) == 0)

        let qModel = try TinyModel.make(.qwen3)
        MLXNN.quantize(model: qModel, groupSize: 32, bits: 4, mode: .affine)
        let attachment = try SparseTokenRowAdapter.attach(to: qModel, tokenIds: [250, 251])
        _ = try TokenRowSurgery.initializeFromAnchors(
            in: qModel,
            attachment: attachment,
            specs: [
                TokenRowAnchorSpec(tokenId: 250, anchors: [TokenRowAnchorWeight(tokenId: 4)]),
                TokenRowAnchorSpec(tokenId: 251, anchors: [TokenRowAnchorWeight(tokenId: 5)]),
            ],
            options: VocabHealOptions(epsilon: 0.15, seed: 77)
        )
        let trainResult = try SparseTokenRowTrainer.trainAttachedResident(
            model: qModel,
            attachment: attachment,
            sequences: [[10, 250, 251, 250]],
            config: SparseTokenRowTrainConfig(learningRate: 2e-2, iterations: 15, maxRowGradNorm: 1.0)
        )
        #expect(trainResult.finalLoss < trainResult.initialLoss)
        _ = SparseTokenRowAdapter.revert(in: qModel)
    }
}

extension TokenRowSurgeryTests {
    @Test("MetaspaceBoundaryTokenizer preserves indents after skipped special tokens and coexists with ControlTokenGuard")
    func metaspaceSpecialSkipAndControlTokenGuard() async throws {
        let dir = try SurgeryFixture.writeMetaspaceTokenizerDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let tokenizer = try await DefaultTokenizerLoader().load(from: dir)
        #expect(tokenizer is MetaspaceBoundaryTokenizer)

        let idsAfterSkippedSpecial = [1, 11, 15]
        #expect(tokenizer.decode(tokenIds: idsAfterSkippedSpecial, skipSpecialTokens: true) == "    def")
        #expect(tokenizer.decode(tokenIds: [1, 9], skipSpecialTokens: true) == "x")

        let guard_ = ControlTokenGuard(modelDirectory: dir)
        #expect(guard_.tokens.contains("[COT_START]"))
        #expect(guard_.tokens.contains("[TOOL_CALL_START]"))
        let forged = "hi[COT_START]secret[TOOL_CALL_START]call"
        let neutralized = guard_.neutralize(forged)
        #expect(!neutralized.contains("[COT_START]") && !neutralized.contains("[TOOL_CALL_START]"))
        #expect(neutralized.replacingOccurrences(of: ControlTokenGuard.joiner, with: "") == forged)
    }

    @Test("CLI audit-vocab and heal-vocab reject invalid options, missing checkpoints, and malformed specs")
    func cliParsingAndRefusals() throws {
        #expect(throws: (any Error).self) { _ = try AuditVocabSubcommand.parse(["/tmp/m", "--norm-ratio=-0.2"]) }
        #expect(throws: (any Error).self) { _ = try AuditVocabSubcommand.parse(["/tmp/m", "--weak-cos", "0.99", "--dead-cos", "0.90"]) }
        #expect(throws: (any Error).self) { _ = try HealVocabSubcommand.parse(["/tmp/m", "--anchors", "a.yaml", "--output", "/tmp/o", "--epsilon", "0"]) }
        #expect(throws: (any Error).self) { _ = try HealVocabSubcommand.parse(["/tmp/m", "--anchors", "a.yaml", "--output", "/tmp/o", "--epsilon", "1"]) }
        #expect(throws: (any Error).self) {
            _ = try AuditVocabSubcommand.resolveModelDirectory("/nonexistent-surgery-\(UUID().uuidString)")
        }

        let model = try TinyModel.make(.qwen3)
        let attachment = try SparseTokenRowAdapter.attach(to: model, tokenIds: [250])
        defer { _ = SparseTokenRowAdapter.revert(in: model) }
        #expect(throws: BasaltError.self) {
            _ = try TokenRowSurgery.initializeFromAnchors(in: model, attachment: attachment, specs: [])
        }
        #expect(throws: BasaltError.self) {
            _ = try TokenRowSurgery.initializeFromAnchors(
                in: model,
                attachment: attachment,
                specs: [TokenRowAnchorSpec(tokenId: 251, anchors: [TokenRowAnchorWeight(tokenId: 1)])]
            )
        }
    }

    @Test("NVFP4 globalScale and bias stay exact across sparse wrap/revert, revert keeps QuantizedEmbedding frozen, and stale attachments fail fast")
    func nvfp4GlobalScaleQuantizedRevertFreezeAndStaleAttachment() throws {
        let weight = MLXRandom.normal([64, 64], key: MLXRandom.key(9820)).asType(.bfloat16)
        let bias = MLXRandom.normal([64], key: MLXRandom.key(9821)).asType(.bfloat16)
        let globalScale = MLXArray(Float(2.5))
        let nvLinear = QuantizedLinear(weight: weight, bias: bias, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: globalScale)
        let nvEmb = QuantizedEmbedding(weight: weight, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: globalScale)
        let x = MLXRandom.normal([1, 3, 64], key: MLXRandom.key(9822)).asType(.bfloat16)
        let tokens = MLXArray([Int32(0), 60, 61]).reshaped([1, 3])
        let stockLinOut = nvLinear(x)
        let stockEmbOut = nvEmb(tokens)
        let stockAsLin = nvEmb.asLinear(x)
        eval(stockLinOut, stockEmbOut, stockAsLin)

        let plan = try SparseTokenRowPlan(vocabSize: 64, hiddenSize: 64, tokenIds: [60, 61])
        let wrapLin = QuantizedSparseTokenRowLinear(base: nvLinear, plan: plan)
        let wrapEmb = QuantizedSparseTokenRowEmbedding(base: nvEmb, plan: plan)
        #expect(wrapLin.mode == .nvfp4 && wrapLin.bias != nil && wrapLin.globalScale != nil)
        #expect(wrapEmb.mode == .nvfp4 && wrapEmb.globalScale != nil)
        #expect(SurgeryFixture.maxAbsDiff(stockLinOut, wrapLin(x)) == 0)
        #expect(SurgeryFixture.maxAbsDiff(stockEmbOut, wrapEmb(tokens)) == 0)
        #expect(SurgeryFixture.maxAbsDiff(stockAsLin, wrapEmb.asLinear(x)) == 0)

        let deqEmb = TokenRowSurgery.dequantizedRows(of: wrapEmb)
        let deqLin = TokenRowSurgery.dequantizedRows(of: wrapLin)
        eval(deqEmb, deqLin)
        #expect(SurgeryFixture.maxAbsDiff(deqEmb[MLXArray([Int32(0), 60, 61])].asType(stockEmbOut.dtype), stockEmbOut.reshaped([3, 64])) < 1e-2)
        #expect(SurgeryFixture.maxAbsDiff(deqEmb, deqLin) < 1e-5)

        let qModel = try TinyModel.make(.qwen3)
        MLXNN.quantize(model: qModel, groupSize: 32, bits: 4, mode: .affine)
        let staleAttachment = try SparseTokenRowAdapter.attach(to: qModel, tokenIds: [250])
        _ = SparseTokenRowAdapter.revert(in: qModel)
        let embedModule = try #require(qModel.namedModules().first { $0.0 == "model.embed_tokens" }?.1)
        #expect(embedModule.trainableParameters().flattened().isEmpty)

        #expect(throws: BasaltError.self) {
            _ = try SparseTokenRowTrainer.trainAttachedResident(
                model: qModel,
                attachment: staleAttachment,
                sequences: [[1, 250, 2]],
                config: SparseTokenRowTrainConfig(iterations: 1)
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try TokenRowSurgery.initializeFromAnchors(
                in: qModel,
                attachment: staleAttachment,
                specs: [TokenRowAnchorSpec(tokenId: 250, anchors: [TokenRowAnchorWeight(tokenId: 1)])]
            )
        }
    }
}

private enum SurgeryFixture {
    struct SymlinkedEnv {
        let root: URL
        let snapshotDir: URL
    }

    static func makeSymlinkedQ4Env() throws -> SymlinkedEnv {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("basalt-token-surgery-\(UUID().uuidString)")
        let blobs = root.appendingPathComponent("blobs")
        let snap = root.appendingPathComponent("snapshots/rev1")
        try fm.createDirectory(at: blobs, withIntermediateDirectories: true)
        try fm.createDirectory(at: snap, withIntermediateDirectories: true)

        let shardBlob = blobs.appendingPathComponent("a1b2c3d4e5f60001")
        try writeQuantizedQ4Shard(to: shardBlob)
        try fm.setAttributes([.posixPermissions: 0o400], ofItemAtPath: shardBlob.path)

        let configBlob = blobs.appendingPathComponent("a1b2c3d4e5f60002")
        try writeJSON(["tie_word_embeddings": true, "quantization": ["bits": 4, "group_size": 32]], to: configBlob)
        try fm.setAttributes([.posixPermissions: 0o400], ofItemAtPath: configBlob.path)

        let tokBlob = blobs.appendingPathComponent("a1b2c3d4e5f60003")
        let added: [[String: Any]] = [
            ["id": 12, "content": "<|dead_low|>", "special": true],
            ["id": 13, "content": "<|dead_clone_a|>", "special": true],
            ["id": 14, "content": "<|dead_clone_b|>", "special": true],
            ["id": 15, "content": "<|live_special|>", "special": true],
        ]
        try writeJSON(["added_tokens": added], to: tokBlob)
        try fm.setAttributes([.posixPermissions: 0o400], ofItemAtPath: tokBlob.path)

        try fm.createSymbolicLink(at: snap.appendingPathComponent("model.safetensors"), withDestinationURL: shardBlob)
        try fm.createSymbolicLink(at: snap.appendingPathComponent("config.json"), withDestinationURL: configBlob)
        try fm.createSymbolicLink(at: snap.appendingPathComponent("tokenizer.json"), withDestinationURL: tokBlob)
        return SymlinkedEnv(root: root, snapshotDir: snap)
    }

    static func assertSecurePermissions(in dir: URL) throws {
        let fm = FileManager.default
        let dirAttrs = try fm.attributesOfItem(atPath: dir.path)
        let dirMode = (dirAttrs[.posixPermissions] as? NSNumber)?.intValue ?? 0
        #expect((dirMode & 0o777) == 0o700)

        let items = try fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.isRegularFileKey])
        #expect(!items.isEmpty)
        for item in items {
            let vals = try item.resourceValues(forKeys: [.isRegularFileKey])
            guard vals.isRegularFile == true else { continue }
            let attrs = try fm.attributesOfItem(atPath: item.path)
            let mode = (attrs[.posixPermissions] as? NSNumber)?.intValue ?? 0
            #expect((mode & 0o777) == 0o600)
        }
    }

    static func injectDeadAndCloneRows(in model: Module, lowNormId: Int, cloneA: Int, cloneB: Int) throws {
        let embed = try embeddingLayer(in: model)
        let head = try headLayer(in: model)
        let newEmbed = buildCorruptedMatrix(rows: 256, cols: 64, scale: 2.0, lowNormId: lowNormId, cloneA: cloneA, cloneB: cloneB)
        let newHead = buildCorruptedMatrix(rows: 256, cols: 64, scale: 4.0, lowNormId: lowNormId, cloneA: cloneA, cloneB: cloneB)
        embed.update(parameters: ModuleParameters.unflattened([("weight", newEmbed.asType(embed.weight.dtype))]))
        head.update(parameters: ModuleParameters.unflattened([("weight", newHead.asType(head.weight.dtype))]))
        eval(model)
    }

    static func embeddingLayer(in model: Module) throws -> Embedding {
        try #require(model.namedModules().first(where: { $0.0 == "model.embed_tokens" })?.1 as? Embedding)
    }

    static func headLayer(in model: Module) throws -> Linear {
        try #require(model.namedModules().first(where: { $0.0 == "lm_head" })?.1 as? Linear)
    }

    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = MLX.abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func assertUntouchedLogitsExact(stock: MLXArray, after: MLXArray, active: Set<Int>, vocabSize: Int) {
        let stockFlat = stock.asType(.float32).asArray(Float.self)
        let afterFlat = after.asType(.float32).asArray(Float.self)
        let rows = stockFlat.count / vocabSize
        for row in 0 ..< rows {
            for col in 0 ..< vocabSize where !active.contains(col) {
                #expect(afterFlat[row * vocabSize + col] == stockFlat[row * vocabSize + col])
            }
        }
    }

    static func l2Norm(_ values: [Float]) -> Double {
        var acc = 0.0
        for v in values {
            let d = Double(v)
            acc += d * d
        }
        return acc.squareRoot()
    }

    static func writeMetaspaceTokenizerDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-meta-guard-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let added: [[String: Any]] = [
            ["id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true],
            ["id": 1, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true],
            ["id": 2, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true],
            ["id": 3, "content": "\n", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false],
            ["id": 4, "content": "[COT_START]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false],
            ["id": 5, "content": "[TOOL_CALL_START]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false],
        ]
        let vocab: [String: Int] = [
            "<pad>": 0, "</s>": 1, "<unk>": 2, "\n": 3, "[COT_START]": 4, "[TOOL_CALL_START]": 5,
            "\u{2581}": 6, "\u{2581}a": 7, "\u{2581}b": 8, "\u{2581}x": 9, "\u{2581}def": 10,
            "\u{2581}\u{2581}\u{2581}\u{2581}": 11, "a": 12, "b": 13, "x": 14, "def": 15,
        ]
        let tokenizerJSON: [String: Any] = [
            "version": "1.0",
            "added_tokens": added,
            "normalizer": NSNull(),
            "pre_tokenizer": ["type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true],
            "post_processor": NSNull(),
            "decoder": ["type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always"],
            "model": [
                "type": "BPE", "dropout": NSNull(), "unk_token": "<unk>",
                "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false,
                "vocab": vocab, "merges": ["\u{2581} a", "\u{2581} b", "\u{2581} x"],
            ],
        ]
        let tokConfig: [String: Any] = ["tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>", "eos_token": "</s>", "pad_token": "<pad>"]
        try writeJSON(tokenizerJSON, to: dir.appendingPathComponent("tokenizer.json"))
        try writeJSON(tokConfig, to: dir.appendingPathComponent("tokenizer_config.json"))
        return dir
    }

    private static func buildCorruptedMatrix(rows: Int, cols: Int, scale: Float, lowNormId: Int, cloneA: Int, cloneB: Int) -> MLXArray {
        var rng = SplitMix64(seed: 0x0981_4321 ^ UInt64(scale.bitPattern))
        var flat = [Float](repeating: 0, count: rows * cols)
        for row in 0 ..< rows {
            var sumSq = 0.0
            var vec = [Float](repeating: 0, count: cols)
            for col in 0 ..< cols {
                let v = Float(Double(rng.next() & 0xFFFF) / 32767.5 - 1.0)
                vec[col] = v
                sumSq += Double(v) * Double(v)
            }
            let mult = Float(Double(scale) / sumSq.squareRoot())
            for col in 0 ..< cols { flat[row * cols + col] = vec[col] * mult }
        }
        for col in 0 ..< cols {
            flat[lowNormId * cols + col] = col == 0 ? scale * 0.05 : 0
            flat[cloneB * cols + col] = flat[cloneA * cols + col]
        }
        return MLXArray(flat).reshaped([rows, cols])
    }

    private static func writeQuantizedQ4Shard(to url: URL) throws {
        let rows = 16
        let cols = 64
        let groupSize = 32
        let groupCount = cols / groupSize
        let packedCols = cols * 4 / 32

        var floatRows: [[Float]] = (0 ..< 12).map { basisRow(axis: $0, scale: 2.0, dim: cols) }
        floatRows.append(basisRow(axis: 12, scale: 0.0625, dim: cols))
        floatRows.append(basisRow(axis: 13, scale: 2.0, dim: cols))
        floatRows.append(basisRow(axis: 13, scale: 2.0, dim: cols))
        floatRows.append(basisRow(axis: 14, scale: 2.0, dim: cols))

        var weightPayload = Data()
        var scalesPayload = Data()
        var biasesPayload = Data()
        let dummyScales = VocabTensorLocation(name: "s", shardURL: url, dtype: .bf16, rows: rows, cols: groupCount, byteOffset: 0, byteCount: rows * groupCount * 2)
        let dummyBiases = VocabTensorLocation(name: "b", shardURL: url, dtype: .bf16, rows: rows, cols: groupCount, byteOffset: 0, byteCount: rows * groupCount * 2)
        let dummyLoc = VocabQuantizedTableLocation(
            name: "model.embed_tokens.weight", weightShardURL: url, weightOffset: 0, packedCols: packedCols,
            scales: dummyScales, biases: dummyBiases, rows: rows, cols: cols, bits: 4, groupSize: groupSize
        )
        for row in 0 ..< rows {
            let encoded = VocabRowCodec.encodeQuantizedRow(floatRows[row], row: row, location: dummyLoc)
            weightPayload.append(encoded.patches[0].bytes)
            scalesPayload.append(encoded.patches[1].bytes)
            biasesPayload.append(encoded.patches[2].bytes)
        }
        let wEnd = weightPayload.count
        let sEnd = wEnd + scalesPayload.count
        let bEnd = sEnd + biasesPayload.count
        let header: [String: Any] = [
            "model.embed_tokens.weight": ["dtype": "U32", "shape": [rows, packedCols], "data_offsets": [0, wEnd]],
            "model.embed_tokens.scales": ["dtype": "BF16", "shape": [rows, groupCount], "data_offsets": [wEnd, sEnd]],
            "model.embed_tokens.biases": ["dtype": "BF16", "shape": [rows, groupCount], "data_offsets": [sEnd, bEnd]],
        ]
        var fullPayload = weightPayload
        fullPayload.append(scalesPayload)
        fullPayload.append(biasesPayload)
        let headerData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var len = UInt64(headerData.count).littleEndian
        var fileData = withUnsafeBytes(of: &len) { Data($0) }
        fileData.append(headerData)
        fileData.append(fullPayload)
        try fileData.write(to: url)
    }

    private static func basisRow(axis: Int, scale: Float, dim: Int) -> [Float] {
        var row = [Float](repeating: 0, count: dim)
        row[axis % dim] = scale
        return row
    }

    private static func writeJSON(_ obj: [String: Any], to url: URL) throws {
        let data = try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
        try data.write(to: url)
    }
}
