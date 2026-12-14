import ArgumentParser
import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Vocabulary healing")
struct VocabHealTests {

    @Test("Healing untied BF16 checkpoint restores live IQR norms, separates shared-anchor clones below 0.9 cos, passes re-audit, preserves untouched bytes, and renames slots")
    func healUntiedBF16WithSharedAnchorAndRename() throws {
        let srcDir = try VocabHealFixture.makeUntiedBF16Dir()
        let outDir = try VocabHealFixture.makeTempDir()
        defer {
            try? FileManager.default.removeItem(at: srcDir)
            try? FileManager.default.removeItem(at: outDir)
        }

        let beforeAudit = try VocabAuditCore.audit(directory: srcDir)
        #expect(beforeAudit.embedSummary.dead == 3)
        #expect(beforeAudit.headSummary?.dead == 3)

        let yaml = """
        anchors:
          "<|dead_clone_a|>": ["end"]
          "<|dead_clone_b|>": ["end"]
          "[SPEC_TOKEN_0]":
            - token: "<eos>"
              weight: 0.7
            - token: "reply"
              weight: 0.3
        rename:
          "[SPEC_TOKEN_0]": "<my_domain_tok>"
        """
        let spec = try VocabHealYAMLParser.parse(yaml: yaml)
        let report = try VocabHealCore.heal(sourceDirectory: srcDir, outputDirectory: outDir, spec: spec)

        #expect(!report.tied && report.healedCount == 3 && report.renamedCount == 1)
        #expect(abs(report.embedNormMean - 2.0) < 0.05)
        let headMean = try #require(report.headNormMean)
        #expect(abs(headMean - 4.0) < 0.1)

        let embedRows = report.rows.filter { $0.table == .embed }
        let headRows = report.rows.filter { $0.table == .head }
        #expect(embedRows.count == 3 && headRows.count == 3)
        for row in embedRows {
            #expect(row.normAfter >= 1.85 && row.normAfter <= 2.15)
            #expect(row.maxPairwiseCos < 0.9)
        }
        for row in headRows {
            #expect(row.normAfter >= 3.70 && row.normAfter <= 4.30)
            #expect(row.maxPairwiseCos < 0.9)
        }

        let afterAudit = try VocabAuditCore.audit(directory: outDir)
        #expect(afterAudit.embedSummary.dead == 0 && afterAudit.embedSummary.weak == 0)
        #expect(afterAudit.headSummary?.dead == 0 && afterAudit.headSummary?.weak == 0)
        #expect(afterAudit.findings.isEmpty)

        try VocabHealChecks.verifyUntouchedBytesAndHeadIndependence(srcDir: srcDir, outDir: outDir)
        try VocabHealChecks.verifyRenamedTokenizer(srcDir: srcDir, outDir: outDir)
    }

    @Test("Healing quantized Q4 affine embedding rows requantizes touched rows accurately while leaving untouched rows byte-identical")
    func healQuantizedQ4AffineRows() throws {
        let srcDir = try VocabHealFixture.makeQuantizedQ4Dir()
        let outDir = try VocabHealFixture.makeTempDir()
        defer {
            try? FileManager.default.removeItem(at: srcDir)
            try? FileManager.default.removeItem(at: outDir)
        }

        let spec = VocabHealSpec(targets: [
            VocabHealTarget(target: .id(12), anchors: [VocabAnchorWeight(ref: .id(0), weight: 1.0)]),
            VocabHealTarget(target: .id(13), anchors: [VocabAnchorWeight(ref: .id(0), weight: 1.0)]),
            VocabHealTarget(target: .id(14), anchors: [VocabAnchorWeight(ref: .id(1), weight: 0.6), VocabAnchorWeight(ref: .id(2), weight: 0.4)]),
        ])
        let report = try VocabHealCore.heal(sourceDirectory: srcDir, outputDirectory: outDir, spec: spec)
        #expect(report.tied && report.healedCount == 3 && report.rows.count == 3)
        for row in report.rows {
            #expect(abs(row.normAfter - report.embedNormMean) / report.embedNormMean < 0.1)
            #expect(row.maxPairwiseCos < 0.9)
        }

        var cache: [URL: Data] = [:]
        let outLoc = try VocabHealSafetensorsIO.locate(in: outDir).embed
        let anchor0 = try VocabHealSafetensorsIO.decodeRow(location: outLoc, row: 0, shardCache: &cache)
        let healed12 = try VocabHealSafetensorsIO.decodeRow(location: outLoc, row: 12, shardCache: &cache)
        let healed13 = try VocabHealSafetensorsIO.decodeRow(location: outLoc, row: 13, shardCache: &cache)
        let cos12Anchor = VocabHealChecks.cosine(healed12, anchor0)
        let cos12vs13 = VocabHealChecks.cosine(healed12, healed13)
        #expect(cos12Anchor > 0.85)
        #expect(cos12vs13 < 0.9)

        var srcCache: [URL: Data] = [:]
        let srcLoc = try VocabHealSafetensorsIO.locate(in: srcDir).embed
        for unchanged in 0 ..< 12 {
            let before = try VocabHealSafetensorsIO.decodeRow(location: srcLoc, row: unchanged, shardCache: &srcCache)
            let after = try VocabHealSafetensorsIO.decodeRow(location: outLoc, row: unchanged, shardCache: &cache)
            #expect(before == after)
        }
    }

    @Test("Healing rejects same source/output directory, invalid epsilon, empty specs, and unknown tokens")
    func healValidationErrors() throws {
        let srcDir = try VocabHealFixture.makeUntiedBF16Dir()
        let outDir = try VocabHealFixture.makeTempDir()
        defer {
            try? FileManager.default.removeItem(at: srcDir)
            try? FileManager.default.removeItem(at: outDir)
        }
        let validSpec = VocabHealSpec(targets: [VocabHealTarget(target: .id(14), anchors: [VocabAnchorWeight(ref: .id(0))])])
        #expect(throws: BasaltError.self) {
            _ = try VocabHealCore.heal(sourceDirectory: srcDir, outputDirectory: srcDir, spec: validSpec)
        }
        let linkParent = try VocabHealFixture.makeTempDir()
        let symlinkedSource = linkParent.appendingPathComponent("src-link")
        try FileManager.default.createSymbolicLink(at: symlinkedSource, withDestinationURL: srcDir)
        let nestedOutput = srcDir.appendingPathComponent("nested-out")
        let nonEmptyOut = try VocabHealFixture.makeTempDir()
        try Data("keep".utf8).write(to: nonEmptyOut.appendingPathComponent("existing.txt"))
        defer {
            try? FileManager.default.removeItem(at: linkParent)
            try? FileManager.default.removeItem(at: nonEmptyOut)
        }
        for badOut in [symlinkedSource, nestedOutput, nonEmptyOut] {
            #expect(throws: BasaltError.self) {
                _ = try VocabHealCore.heal(sourceDirectory: srcDir, outputDirectory: badOut, spec: validSpec)
            }
        }
        #expect(throws: BasaltError.self) {
            _ = try VocabHealCore.heal(sourceDirectory: srcDir, outputDirectory: outDir, spec: validSpec, options: VocabHealOptions(epsilon: 0))
        }
        #expect(throws: BasaltError.self) {
            _ = try VocabHealCore.heal(sourceDirectory: srcDir, outputDirectory: outDir, spec: validSpec, options: VocabHealOptions(epsilon: 1.0))
        }
        #expect(throws: BasaltError.self) {
            _ = try VocabHealCore.heal(sourceDirectory: srcDir, outputDirectory: outDir, spec: VocabHealSpec())
        }
        let badToken = VocabHealSpec(targets: [VocabHealTarget(target: .token("does_not_exist"), anchors: [VocabAnchorWeight(ref: .id(0))])])
        #expect(throws: BasaltError.self) {
            _ = try VocabHealCore.heal(sourceDirectory: srcDir, outputDirectory: outDir, spec: badToken)
        }
    }

    @Test("VLM language_model prefix resolves per-layer group_size before global fallback and duplicate old placeholder renames succeed safely")
    func vlmBidirectionalGroupSizeAndDuplicateOldRenames() throws {
        let srcDir = try VocabHealFixture.makeVLMPrefixedQ4Dir()
        let outDir = try VocabHealFixture.makeTempDir()
        defer {
            try? FileManager.default.removeItem(at: srcDir)
            try? FileManager.default.removeItem(at: outDir)
        }

        let audit = try VocabAuditCore.audit(directory: srcDir)
        #expect(audit.vocabSize == 16 && audit.hiddenSize == 64 && audit.embedDType == "Q4")

        let spec = VocabHealSpec(
            targets: [VocabHealTarget(target: .id(12), anchors: [VocabAnchorWeight(ref: .id(0))])],
            renames: [
                VocabRenameEntry(from: .id(14), to: "<slot_alpha>"),
                VocabRenameEntry(from: .id(15), to: "<slot_beta>"),
            ]
        )
        let report = try VocabHealCore.heal(sourceDirectory: srcDir, outputDirectory: outDir, spec: spec)
        #expect(report.healedCount == 1 && report.renamedCount == 2)

        let outTok = try #require(try VocabAuditMetadata.readOptionalJSON(outDir.appendingPathComponent("tokenizer.json")))
        let outAdded = try #require(outTok["added_tokens"] as? [[String: Any]])
        let content14 = outAdded.first { VocabAuditMetadata.strictInt($0["id"]) == 14 }?["content"] as? String
        let content15 = outAdded.first { VocabAuditMetadata.strictInt($0["id"]) == 15 }?["content"] as? String
        #expect(content14 == "<slot_alpha>" && content15 == "<slot_beta>")
    }
}

@Suite("Vocabulary healing CLI and YAML")
struct VocabHealCLITests {

    @Test("YAML parser handles weighted anchors, uniform shorthand lists, integer IDs, renames, and rejects malformed specs")
    func yamlParserFormatsAndErrors() throws {
        let yaml = """
        anchors:
          "[REPLY_END]":
            - token: "</s>"
              weight: 0.75
            - id: 42
              weight: 0.25
          151650: ["</s>", "end"]
        rename:
          "[SPEC_TOKEN_0]": "<my_domain_tok>"
          151651: "<slot_one>"
        """
        let spec = try VocabHealYAMLParser.parse(yaml: yaml)
        #expect(spec.targets.count == 2 && spec.renames.count == 2)
        let byTarget = Dictionary(uniqueKeysWithValues: spec.targets.map { ($0.target, $0.anchors) })
        #expect(byTarget[.token("[REPLY_END]")] == [
            VocabAnchorWeight(ref: .token("</s>"), weight: 0.75),
            VocabAnchorWeight(ref: .id(42), weight: 0.25),
        ])
        #expect(byTarget[.id(151650)] == [
            VocabAnchorWeight(ref: .token("</s>"), weight: 1.0),
            VocabAnchorWeight(ref: .token("end"), weight: 1.0),
        ])

        for bad in [
            "unknown_key: 1",
            "anchors: { a: [] }",
            "anchors: { a: [{ token: b, weight: -1 }] }",
            "anchors: { a: [{ weight: 1.0 }] }",
            "rename: { a: '' }",
        ] {
            #expect(throws: BasaltError.self) { _ = try VocabHealYAMLParser.parse(yaml: bad) }
        }
    }

    @Test("CLI heal-vocab subcommand is registered, parses flags, validates epsilon, and formats reports")
    func cliParsingAndFormatting() throws {
        #expect(ModelsCommand.configuration.subcommands.contains { $0 == HealVocabSubcommand.self })
        let defaults = try HealVocabSubcommand.parse(["/tmp/m", "--anchors", "a.yaml", "--output", "/tmp/out"])
        #expect(defaults.model == "/tmp/m" && defaults.anchors == "a.yaml" && defaults.output == "/tmp/out")
        #expect(defaults.epsilon == 0.15 && defaults.seed == 42 && !defaults.json)

        let custom = try HealVocabSubcommand.parse([
            "mlx-community/demo", "--anchors", "a.yaml", "--output", "/tmp/out",
            "--epsilon", "0.2", "--seed", "7", "--json",
        ])
        #expect(custom.epsilon == 0.2 && custom.seed == 7 && custom.json)

        #expect(throws: (any Error).self) { _ = try HealVocabSubcommand.parse(["/tmp/m", "--anchors", "a.yaml", "--output", "/tmp/out", "--epsilon", "0"]) }
        #expect(throws: (any Error).self) { _ = try HealVocabSubcommand.parse(["/tmp/m", "--anchors", "a.yaml", "--output", "/tmp/out", "--epsilon", "1"]) }

        let report = VocabHealReport(
            sourceDir: "/tmp/src", outputDir: "/tmp/out", tied: false, healedCount: 1, renamedCount: 1,
            epsilon: 0.15, embedNormMean: 2.0, headNormMean: 4.0,
            rows: [VocabHealedRow(
                table: .embed, tokenId: 16, token: "<my_domain_tok>", renamedFrom: "[SPEC_TOKEN_0]",
                anchorTokenIds: [0], normBefore: 0.125, normAfter: 2.0, maxPairwiseCos: 0.42, effectiveEpsilon: 0.15
            )]
        )
        let text = HealVocabSubcommand.formatReport(report)
        #expect(text.contains("Vocabulary Heal") && text.contains("[SPEC_TOKEN_0] -> <my_domain_tok>"))
        let encoded = try JSONEncoder().encode(report)
        let decoded = try JSONDecoder().decode(VocabHealReport.self, from: encoded)
        #expect(decoded == report)
    }
}

private enum VocabHealFixture {
    static func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-vocab-heal-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func basisRow(axis: Int, scale: Float, dim: Int) -> [Float] {
        var row = [Float](repeating: 0, count: dim)
        row[axis % dim] = scale
        return row
    }

    static func makeUntiedBF16Dir() throws -> URL {
        let dir = try makeTempDir()
        let dim = 16
        let scalesE: [Float] = [1.75, 1.875, 2.125, 2.25]
        let scalesU: [Float] = [3.5, 3.75, 4.25, 4.5]

        var embedRows: [[Float]] = (0 ..< 12).map { basisRow(axis: $0, scale: scalesE[$0 % 4], dim: dim) }
        embedRows.append(basisRow(axis: 12, scale: 2.0, dim: dim))
        embedRows.append(basisRow(axis: 13, scale: 2.0, dim: dim))
        embedRows.append(basisRow(axis: 14, scale: 2.0, dim: dim))
        embedRows.append(basisRow(axis: 14, scale: 2.0, dim: dim))
        embedRows.append(basisRow(axis: 15, scale: 0.125, dim: dim))
        embedRows.append(basisRow(axis: 5, scale: 2.0, dim: dim))
        embedRows.append(basisRow(axis: 6, scale: 2.0, dim: dim))
        embedRows.append([Float](repeating: 0, count: dim))
        embedRows.append([Float](repeating: 0, count: dim))

        var headRows: [[Float]] = (0 ..< 12).map { basisRow(axis: ($0 + 7) % dim, scale: scalesU[$0 % 4], dim: dim) }
        headRows.append(basisRow(axis: 12, scale: 4.0, dim: dim))
        headRows.append(basisRow(axis: 13, scale: 4.0, dim: dim))
        headRows.append(basisRow(axis: 14, scale: 4.0, dim: dim))
        headRows.append(basisRow(axis: 14, scale: 4.0, dim: dim))
        headRows.append(basisRow(axis: 15, scale: 0.25, dim: dim))
        headRows.append(basisRow(axis: 3, scale: 4.0, dim: dim))
        headRows.append(basisRow(axis: 4, scale: 4.0, dim: dim))
        headRows.append([Float](repeating: 0, count: dim))
        headRows.append([Float](repeating: 0, count: dim))

        let normRow: [[Float]] = [[Float](repeating: 1.0, count: dim)]
        try writeShard(
            dir.appendingPathComponent("model-00001-of-00003.safetensors"),
            tensors: [("model.embed_tokens.weight", "BF16", embedRows), ("model.norm.weight", "F32", normRow)]
        )
        try writeShard(
            dir.appendingPathComponent("model-00002-of-00003.safetensors"),
            tensors: [("lm_head.weight", "BF16", headRows)]
        )
        try writeShard(
            dir.appendingPathComponent("model-00003-of-00003.safetensors"),
            tensors: [("model.layers.0.input_layernorm.weight", "F32", normRow)]
        )
        try writeJSON(
            [
                "weight_map": [
                    "model.embed_tokens.weight": "model-00001-of-00003.safetensors",
                    "model.norm.weight": "model-00001-of-00003.safetensors",
                    "lm_head.weight": "model-00002-of-00003.safetensors",
                    "model.layers.0.input_layernorm.weight": "model-00003-of-00003.safetensors",
                ]
            ],
            to: dir.appendingPathComponent("model.safetensors.index.json")
        )
        try writeJSON(["tie_word_embeddings": false, "bos_token_id": 17, "eos_token_id": 18, "unk_token_id": 19, "pad_token_id": 20], to: dir.appendingPathComponent("config.json"))
        try writeUntiedTokenizerFiles(in: dir)
        return dir
    }

    private static func writeUntiedTokenizerFiles(in dir: URL) throws {
        var vocab: [String: Int] = ["end": 0, "reply": 1]
        for id in 2 ..< 12 { vocab["word_\(id)"] = id }
        let added: [[String: Any]] = [
            ["id": 12, "content": "<|live_a|>", "special": true],
            ["id": 13, "content": "<|live_b|>", "special": true],
            ["id": 14, "content": "<|dead_clone_a|>", "special": true],
            ["id": 15, "content": "<|dead_clone_b|>", "special": true],
            ["id": 16, "content": "[SPEC_TOKEN_0]", "special": true],
            ["id": 17, "content": "<bos>", "special": true],
            ["id": 18, "content": "<eos>", "special": true],
            ["id": 19, "content": "<unk>", "special": true],
            ["id": 20, "content": "<pad>", "special": true],
        ]
        try writeJSON(["added_tokens": added, "model": ["vocab": vocab]], to: dir.appendingPathComponent("tokenizer.json"))
        try writeJSON(
            [
                "added_tokens_decoder": ["16": ["content": "[SPEC_TOKEN_0]", "special": true]],
                "additional_special_tokens": ["[SPEC_TOKEN_0]", "<|live_a|>"],
            ],
            to: dir.appendingPathComponent("tokenizer_config.json")
        )
    }

    static func makeQuantizedQ4Dir() throws -> URL {
        let dir = try makeTempDir()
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
        let dummyURL = dir.appendingPathComponent("model.safetensors")
        let dummyScales = VocabTensorLocation(name: "s", shardURL: dummyURL, dtype: .bf16, rows: rows, cols: groupCount, byteOffset: 0, byteCount: rows * groupCount * 2)
        let dummyBiases = VocabTensorLocation(name: "b", shardURL: dummyURL, dtype: .bf16, rows: rows, cols: groupCount, byteOffset: 0, byteCount: rows * groupCount * 2)
        let dummyLoc = VocabQuantizedTableLocation(
            name: "model.embed_tokens.weight", weightShardURL: dummyURL, weightOffset: 0, packedCols: packedCols,
            scales: dummyScales, biases: dummyBiases, rows: rows, cols: cols, bits: 4, groupSize: groupSize
        )
        for r in 0 ..< rows {
            let encoded = VocabRowCodec.encodeQuantizedRow(floatRows[r], row: r, location: dummyLoc)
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
        try writeRawSafetensors(dummyURL, header: header, payload: fullPayload)
        try writeJSON(["quantization": ["bits": 4, "group_size": groupSize]], to: dir.appendingPathComponent("config.json"))
        return dir
    }

    static func makeVLMPrefixedQ4Dir() throws -> URL {
        let dir = try makeQuantizedQ4Dir()
        let srcURL = dir.appendingPathComponent("model.safetensors")
        let raw = try Data(contentsOf: srcURL)
        let headerLen = Int(UInt64(littleEndian: raw.prefix(8).withUnsafeBytes { $0.load(as: UInt64.self) }))
        let oldHeader = try #require(try JSONSerialization.jsonObject(with: raw[8 ..< (8 + headerLen)]) as? [String: Any])
        var newHeader: [String: Any] = [:]
        for (k, v) in oldHeader {
            newHeader["language_model." + k] = v
        }
        try writeRawSafetensors(srcURL, header: newHeader, payload: Data(raw[(8 + headerLen)...]))
        try writeJSON([
            "quantization": ["bits": 4, "group_size": 64],
            "text_config": ["quantization": ["model.embed_tokens": ["bits": 4, "group_size": 32]]],
        ], to: dir.appendingPathComponent("config.json"))
        try writeJSON([
            "added_tokens": [
                ["id": 12, "content": "<|dead|>", "special": true],
                ["id": 14, "content": "<unused>", "special": true],
                ["id": 15, "content": "<unused>", "special": true],
            ],
        ], to: dir.appendingPathComponent("tokenizer.json"))
        try writeJSON([
            "added_tokens_decoder": [
                "14": ["content": "<unused>", "special": true],
                "15": ["content": "<unused>", "special": true],
            ],
            "additional_special_tokens": ["<unused>"],
        ], to: dir.appendingPathComponent("tokenizer_config.json"))
        return dir
    }

    private static func writeJSON(_ object: [String: Any], to url: URL) throws {
        let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        try data.write(to: url)
    }

    private static func writeShard(_ url: URL, tensors: [(name: String, dtype: String, rows: [[Float]])]) throws {
        var header: [String: Any] = [:]
        var payload = Data()
        for tensor in tensors {
            let begin = payload.count
            let dtype = VocabWeightDType(rawValue: tensor.dtype) ?? .f32
            for row in tensor.rows {
                payload.append(VocabRowCodec.encodeDenseRow(row, dtype: dtype))
            }
            header[tensor.name] = [
                "dtype": tensor.dtype,
                "shape": [tensor.rows.count, tensor.rows.first?.count ?? 0],
                "data_offsets": [begin, payload.count],
            ]
        }
        try writeRawSafetensors(url, header: header, payload: payload)
    }

    private static func writeRawSafetensors(_ url: URL, header: [String: Any], payload: Data) throws {
        let headerData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var len = UInt64(headerData.count).littleEndian
        var fileData = withUnsafeBytes(of: &len) { Data($0) }
        fileData.append(headerData)
        fileData.append(payload)
        try fileData.write(to: url)
    }
}

private enum VocabHealChecks {
    static func verifyUntouchedBytesAndHeadIndependence(srcDir: URL, outDir: URL) throws {
        let src3 = try Data(contentsOf: srcDir.appendingPathComponent("model-00003-of-00003.safetensors"))
        let out3 = try Data(contentsOf: outDir.appendingPathComponent("model-00003-of-00003.safetensors"))
        #expect(src3 == out3)

        let src1 = try Data(contentsOf: srcDir.appendingPathComponent("model-00001-of-00003.safetensors"))
        let out1 = try Data(contentsOf: outDir.appendingPathComponent("model-00001-of-00003.safetensors"))
        #expect(src1.count == out1.count)
        let normLoc = try VocabSafetensorsLocator.parseTensorLocation(
            name: "model.norm.weight", in: srcDir.appendingPathComponent("model-00001-of-00003.safetensors")
        )
        #expect(src1[normLoc.byteOffset ..< normLoc.byteOffset + normLoc.byteCount] == out1[normLoc.byteOffset ..< normLoc.byteOffset + normLoc.byteCount])

        let embedLoc = try VocabSafetensorsLocator.parseTensorLocation(
            name: "model.embed_tokens.weight", in: srcDir.appendingPathComponent("model-00001-of-00003.safetensors")
        )
        for row in Array(0 ..< 14) + Array(17 ..< 21) {
            let start = embedLoc.byteOffset + row * embedLoc.rowStride
            #expect(src1[start ..< start + embedLoc.rowStride] == out1[start ..< start + embedLoc.rowStride])
        }

        var cache: [URL: Data] = [:]
        let outLocated = try VocabHealSafetensorsIO.locate(in: outDir)
        let outHead = try #require(outLocated.head)
        let headAnchor0 = try VocabHealSafetensorsIO.decodeRow(location: outHead, row: 0, shardCache: &cache)
        let headHealed14 = try VocabHealSafetensorsIO.decodeRow(location: outHead, row: 14, shardCache: &cache)
        let embedAnchor0 = try VocabHealSafetensorsIO.decodeRow(location: outLocated.embed, row: 0, shardCache: &cache)
        #expect(cosine(headHealed14, headAnchor0) > 0.90)
        #expect(abs(cosine(headHealed14, embedAnchor0)) < 0.5)
    }

    static func verifyRenamedTokenizer(srcDir: URL, outDir: URL) throws {
        let srcTok = try #require(try VocabAuditMetadata.readOptionalJSON(srcDir.appendingPathComponent("tokenizer.json")))
        let outTok = try #require(try VocabAuditMetadata.readOptionalJSON(outDir.appendingPathComponent("tokenizer.json")))
        let srcVocab = try #require((srcTok["model"] as? [String: Any])?["vocab"] as? [String: Any])
        let outVocab = try #require((outTok["model"] as? [String: Any])?["vocab"] as? [String: Any])
        #expect(srcVocab.count == outVocab.count)
        let outAdded = try #require(outTok["added_tokens"] as? [[String: Any]])
        let slot16 = try #require(outAdded.first { VocabAuditMetadata.strictInt($0["id"]) == 16 })
        #expect(slot16["content"] as? String == "<my_domain_tok>")

        let outCfg = try #require(try VocabAuditMetadata.readOptionalJSON(outDir.appendingPathComponent("tokenizer_config.json")))
        let decoder = try #require(outCfg["added_tokens_decoder"] as? [String: Any])
        #expect((decoder["16"] as? [String: Any])?["content"] as? String == "<my_domain_tok>")
        let additional = try #require(outCfg["additional_special_tokens"] as? [String])
        #expect(additional.contains("<my_domain_tok>") && !additional.contains("[SPEC_TOKEN_0]"))
    }

    static func cosine(_ a: [Float], _ b: [Float]) -> Double {
        var dot = 0.0
        var na = 0.0
        var nb = 0.0
        for idx in 0 ..< a.count {
            let da = Double(a[idx])
            let db = Double(b[idx])
            dot += da * db
            na += da * da
            nb += db * db
        }
        guard na > 0 && nb > 0 else { return 0 }
        return dot / (na.squareRoot() * nb.squareRoot())
    }
}
