import ArgumentParser
import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Vocabulary audit")
struct VocabAuditTests {

    @Test("Untied BF16 and F32 multi-shard checkpoint separates embed and head findings and excludes BOS, EOS, UNK, and PAD")
    func untiedMultiShardEmbedAndHeadSeparation() throws {
        let dir = try VocabFixtureBuilder.makeUntiedMultiShardDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let report = try VocabAuditCore.audit(directory: dir)
        #expect(!report.tied && report.vocabSize == 24 && report.hiddenSize == 16)
        #expect(report.embedDType == "BF16" && report.headDType == "F32")
        #expect(abs(report.textNormMean - 2.0) < 1e-3)

        #expect(report.embedSummary.tensorName == "model.embed_tokens.weight")
        #expect(report.embedSummary.scanned == 8 && report.embedSummary.excluded == 4)
        #expect(report.embedSummary.live == 3 && report.embedSummary.weak == 2 && report.embedSummary.dead == 3)

        let head = try #require(report.headSummary)
        #expect(head.tensorName == "lm_head.weight" && abs(head.textNormMean - 4.0) < 1e-3)
        #expect(head.scanned == 8 && head.excluded == 4)
        #expect(head.live == 5 && head.weak == 0 && head.dead == 3)

        let embedFindings = report.findings.filter { $0.table == .embed }
        let headFindings = report.findings.filter { $0.table == .head }
        #expect(embedFindings.map(\.tokenId) == [14, 15, 16, 17, 18])
        #expect(embedFindings.filter { $0.status == .dead }.map(\.reason) == [.lowNorm, .clone, .clone])
        #expect(embedFindings.filter { $0.status == .weak }.map(\.tokenId) == [17, 18])
        #expect(headFindings.map(\.tokenId) == [12, 17, 18])
        #expect(headFindings.map(\.reason) == [.lowNorm, .clone, .clone])

        let excluded = Set([20, 21, 22, 23])
        #expect(report.findings.allSatisfy { !excluded.contains($0.tokenId) })

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let encoded = try encoder.encode(report)
        let decoded = try JSONDecoder().decode(VocabAuditReport.self, from: encoded)
        #expect(decoded == report)
        let object = try #require(try JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        for key in ["modelDir", "vocabSize", "hiddenSize", "tied", "embedDType", "headDType", "textNormMean", "embedSummary", "headSummary", "findings"] {
            #expect(object[key] != nil)
        }
    }

    @Test("Tied checkpoints report tied true when head is absent or tie_word_embeddings is true, and untied supports shared and out_proj keys")
    func tiedAndAlternateKeyNames() throws {
        let dirAbsent = try VocabFixtureBuilder.makeTempDir()
        defer { try? FileManager.default.removeItem(at: dirAbsent) }
        try VocabFixtureBuilder.writeShard(
            dirAbsent.appendingPathComponent("model.safetensors"),
            tensors: [("tok_embeddings.weight", "F16", VocabFixtureBuilder.smallF16Rows())]
        )
        try VocabFixtureBuilder.writeJSON([:], to: dirAbsent.appendingPathComponent("config.json"))
        try VocabFixtureBuilder.writeJSON(
            [
                "added_tokens_decoder": [
                    "6": ["content": "<|dead|>", "special": true],
                    "7": ["content": "<|live|>", "special": true],
                ]
            ],
            to: dirAbsent.appendingPathComponent("tokenizer_config.json")
        )
        let tiedReport = try VocabAuditCore.audit(directory: dirAbsent)
        #expect(tiedReport.tied)
        #expect(tiedReport.embedDType == "F16")
        #expect(tiedReport.headDType == nil)
        #expect(tiedReport.headSummary == nil)
        #expect(tiedReport.embedSummary.tensorName == "tok_embeddings.weight")
        #expect(tiedReport.embedSummary.dead == 1)
        #expect(tiedReport.embedSummary.live == 1)

        let dirConfigTied = try VocabFixtureBuilder.makeTempDir()
        defer { try? FileManager.default.removeItem(at: dirConfigTied) }
        let rows = VocabFixtureBuilder.smallF16Rows()
        try VocabFixtureBuilder.writeShard(
            dirConfigTied.appendingPathComponent("model.safetensors"),
            tensors: [
                ("shared.weight", "F32", rows),
                ("lm_head.out_proj.weight", "F32", rows),
            ]
        )
        try VocabFixtureBuilder.writeJSON(["tie_word_embeddings": true], to: dirConfigTied.appendingPathComponent("config.json"))
        let configTiedReport = try VocabAuditCore.audit(directory: dirConfigTied, options: VocabAuditOptions(scanAll: true))
        #expect(configTiedReport.tied)
        #expect(configTiedReport.headSummary == nil)
        #expect(configTiedReport.headDType == nil)

        try VocabFixtureBuilder.writeJSON(["tie_word_embeddings": false], to: dirConfigTied.appendingPathComponent("config.json"))
        let untiedAltReport = try VocabAuditCore.audit(directory: dirConfigTied, options: VocabAuditOptions(scanAll: true))
        #expect(!untiedAltReport.tied)
        #expect(untiedAltReport.embedSummary.tensorName == "shared.weight")
        #expect(untiedAltReport.headSummary?.tensorName == "lm_head.out_proj.weight")
    }

    @Test("Full vocabulary scan finds base-vocab anomalies, resolves token names, and scales through the LSH matcher above 512 rows")
    func fullVocabScanAndLSHPath() throws {
        let dirSmall = try VocabFixtureBuilder.makeTempDir()
        defer { try? FileManager.default.removeItem(at: dirSmall) }
        var baseRows = (0 ..< 8).map { VocabFixtureBuilder.basisRow(axis: $0, scale: 2.0, dim: 8) }
        baseRows[6] = VocabFixtureBuilder.basisRow(axis: 6, scale: 0.125, dim: 8)
        baseRows[7] = baseRows[5]
        try VocabFixtureBuilder.writeShard(
            dirSmall.appendingPathComponent("model.safetensors"),
            tensors: [("model.embed_tokens.weight", "F32", baseRows)]
        )
        try VocabFixtureBuilder.writeJSON(
            [
                "added_tokens": [],
                "model": ["vocab": ["t0": 0, "t1": 1, "t2": 2, "t3": 3, "t4": 4, "t5": 5, "dead_base": 6, "clone_base": 7]],
            ],
            to: dirSmall.appendingPathComponent("tokenizer.json")
        )
        let defaultReport = try VocabAuditCore.audit(directory: dirSmall)
        #expect(defaultReport.embedSummary.scanned == 0)
        #expect(defaultReport.findings.isEmpty)

        let allReport = try VocabAuditCore.audit(directory: dirSmall, options: VocabAuditOptions(scanAll: true))
        #expect(allReport.embedSummary.scanned == 8)
        #expect(allReport.embedSummary.dead == 3)
        let byID = Dictionary(uniqueKeysWithValues: allReport.findings.map { ($0.tokenId, $0) })
        #expect(byID[6]?.token == "dead_base")
        #expect(byID[6]?.reason == .lowNorm)
        #expect(byID[7]?.token == "clone_base")
        #expect(byID[7]?.reason == .clone)

        let dirLarge = try VocabFixtureBuilder.makeTempDir()
        defer { try? FileManager.default.removeItem(at: dirLarge) }
        let largeRows = VocabFixtureBuilder.largeLSHRows()
        try VocabFixtureBuilder.writeShard(
            dirLarge.appendingPathComponent("model.safetensors"),
            tensors: [("model.embed_tokens.weight", "F32", largeRows)]
        )
        let lshReport = try VocabAuditCore.audit(directory: dirLarge, options: VocabAuditOptions(scanAll: true))
        #expect(lshReport.vocabSize == 560)
        let lshByID = Dictionary(uniqueKeysWithValues: lshReport.findings.map { ($0.tokenId, $0) })
        #expect(lshByID[553]?.status == .dead && lshByID[553]?.reason == .lowNorm)
        for id in [554, 555, 556, 557] {
            #expect(lshByID[id]?.status == .dead && lshByID[id]?.reason == .clone)
        }
        #expect(lshByID[558]?.status == .weak && lshByID[559]?.status == .weak)
        #expect(lshReport.embedSummary.dead == 5)
        #expect(lshReport.embedSummary.weak == 2)
    }

    @Test("Unsupported dtypes, missing directories, non-finite weights, and invalid thresholds are handled cleanly")
    func errorHandlingAndNonFiniteRows() throws {
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent("nonexistent-\(UUID().uuidString)")
        #expect(throws: BasaltError.self) { _ = try VocabAuditCore.audit(directory: missing) }
        #expect(throws: BasaltError.self) { _ = try VocabAuditOptions(normRatio: -0.1).validate() }
        #expect(throws: BasaltError.self) { _ = try VocabAuditOptions(deadCos: 0.9, weakCos: 0.95).validate() }

        let dirQuant = try VocabFixtureBuilder.makeTempDir()
        defer { try? FileManager.default.removeItem(at: dirQuant) }
        try VocabFixtureBuilder.writeRawTensorShard(
            dirQuant.appendingPathComponent("model.safetensors"),
            name: "model.embed_tokens.weight",
            dtype: "U32",
            shape: [4, 4],
            payload: Data(repeating: 0, count: 64)
        )
        #expect(throws: BasaltError.self) { _ = try VocabAuditCore.audit(directory: dirQuant) }

        let dirNaN = try VocabFixtureBuilder.makeTempDir()
        defer { try? FileManager.default.removeItem(at: dirNaN) }
        var nanRows = (0 ..< 6).map { VocabFixtureBuilder.basisRow(axis: $0, scale: 2.0, dim: 8) }
        nanRows[5][0] = .nan
        try VocabFixtureBuilder.writeShard(
            dirNaN.appendingPathComponent("model.safetensors"),
            tensors: [("model.embed_tokens.weight", "F32", nanRows)]
        )
        let nanReport = try VocabAuditCore.audit(directory: dirNaN, options: VocabAuditOptions(scanAll: true))
        let finding = try #require(nanReport.findings.first { $0.tokenId == 5 })
        #expect(finding.status == .dead)
        #expect(finding.reason == .nonFinite)
        _ = try JSONEncoder().encode(nanReport)
    }
}

@Suite("Vocabulary audit CLI")
struct VocabAuditCLITests {

    @Test("CLI audit-vocab subcommand parses options, validates thresholds, resolves directories, and formats terminal output")
    func cliParsingResolutionAndFormatting() throws {
        #expect(ModelsCommand.configuration.subcommands.contains { $0 == AuditVocabSubcommand.self })
        let defaults = try AuditVocabSubcommand.parse(["/tmp/demo-model"])
        #expect(defaults.model == "/tmp/demo-model")
        #expect(!defaults.json)
        #expect(!defaults.all)
        #expect(defaults.normRatio == 0.15)
        #expect(defaults.deadCos == 0.995)
        #expect(defaults.weakCos == 0.95)

        let custom = try AuditVocabSubcommand.parse([
            "mlx-community/demo",
            "--json",
            "--all",
            "--norm-ratio", "0.2",
            "--dead-cos", "0.99",
            "--weak-cos", "0.9",
        ])
        #expect(custom.model == "mlx-community/demo")
        #expect(custom.json)
        #expect(custom.all)
        #expect(custom.normRatio == 0.2)
        #expect(custom.deadCos == 0.99)
        #expect(custom.weakCos == 0.9)

        #expect(throws: (any Error).self) { _ = try AuditVocabSubcommand.parse(["/tmp/m", "--norm-ratio=-0.5"]) }
        #expect(throws: (any Error).self) { _ = try AuditVocabSubcommand.parse(["/tmp/m", "--dead-cos", "1.5"]) }
        #expect(throws: (any Error).self) { _ = try AuditVocabSubcommand.parse(["/tmp/m", "--weak-cos", "0.99", "--dead-cos", "0.95"]) }

        let root = try VocabFixtureBuilder.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let localDir = root.appendingPathComponent("local-model")
        try FileManager.default.createDirectory(at: localDir, withIntermediateDirectories: true)
        #expect(try AuditVocabSubcommand.resolveModelDirectory(localDir.path, root: root).standardizedFileURL == localDir.standardizedFileURL)

        let snap = root.appendingPathComponent("models--org--demo/snapshots/rev1")
        let refs = root.appendingPathComponent("models--org--demo/refs")
        try FileManager.default.createDirectory(at: snap, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: refs, withIntermediateDirectories: true)
        try Data("rev1\n".utf8).write(to: refs.appendingPathComponent("main"))
        try Data("{}".utf8).write(to: snap.appendingPathComponent("config.json"))
        #expect(try AuditVocabSubcommand.resolveModelDirectory("org/demo", root: root).standardizedFileURL == snap.standardizedFileURL)

        #expect(throws: (any Error).self) { _ = try AuditVocabSubcommand.resolveModelDirectory("/nonexistent-\(UUID().uuidString)", root: root) }

        try VocabFixtureBuilder.writeShard(
            localDir.appendingPathComponent("model.safetensors"),
            tensors: [("model.embed_tokens.weight", "F16", VocabFixtureBuilder.smallF16Rows())]
        )
        let report = try VocabAuditCore.audit(directory: localDir, options: VocabAuditOptions(scanAll: true))
        let formatted = AuditVocabSubcommand.formatReport(report, scanAll: true)
        #expect(formatted.contains("Vocabulary Audit"))
        #expect(formatted.contains("embed"))
        #expect(formatted.contains("dead"))
    }
}

private enum VocabFixtureBuilder {
    static func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-vocab-audit-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func makeUntiedMultiShardDir() throws -> URL {
        let dir = try makeTempDir()
        try writeShard(
            dir.appendingPathComponent("model-00001-of-00002.safetensors"),
            tensors: [("model.embed_tokens.weight", "BF16", untiedEmbedRows())]
        )
        try writeShard(
            dir.appendingPathComponent("model-00002-of-00002.safetensors"),
            tensors: [("lm_head.weight", "F32", untiedHeadRows())]
        )
        try writeJSON(
            [
                "weight_map": [
                    "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                    "lm_head.weight": "model-00002-of-00002.safetensors",
                ]
            ],
            to: dir.appendingPathComponent("model.safetensors.index.json")
        )
        try writeJSON(["tie_word_embeddings": false, "bos_token_id": 20, "eos_token_id": [21]], to: dir.appendingPathComponent("config.json"))
        try writeJSON(["unk_token": "<unk>", "pad_token": ["content": "<pad>", "special": true]], to: dir.appendingPathComponent("tokenizer_config.json"))
        try writeUntiedTokenizer(to: dir.appendingPathComponent("tokenizer.json"))
        return dir
    }

    static func basisRow(axis: Int, scale: Float, dim: Int) -> [Float] {
        var row = [Float](repeating: 0, count: dim)
        row[axis % dim] = scale
        return row
    }

    static func untiedEmbedRows() -> [[Float]] {
        var rows = (0 ..< 12).map { basisRow(axis: $0, scale: 2.0, dim: 16) }
        rows.append(basisRow(axis: 12, scale: 2.0, dim: 16))
        rows.append(basisRow(axis: 13, scale: 2.0, dim: 16))
        rows.append(basisRow(axis: 14, scale: 0.125, dim: 16))
        rows.append(basisRow(axis: 0, scale: 2.0, dim: 16))
        rows.append(basisRow(axis: 0, scale: 2.0, dim: 16))
        rows.append(basisRow(axis: 1, scale: 2.0, dim: 16))
        var weak = basisRow(axis: 1, scale: 2.0, dim: 16)
        weak[2] = 0.5
        rows.append(weak)
        rows.append(basisRow(axis: 15, scale: 2.0, dim: 16))
        for _ in 0 ..< 4 { rows.append([Float](repeating: 0, count: 16)) }
        return rows
    }

    static func untiedHeadRows() -> [[Float]] {
        var rows = (0 ..< 12).map { basisRow(axis: $0, scale: 4.0, dim: 16) }
        rows.append(basisRow(axis: 12, scale: 0.25, dim: 16))
        rows.append(basisRow(axis: 13, scale: 4.0, dim: 16))
        rows.append(basisRow(axis: 14, scale: 4.0, dim: 16))
        rows.append(basisRow(axis: 3, scale: 4.0, dim: 16))
        rows.append(basisRow(axis: 4, scale: 4.0, dim: 16))
        rows.append(basisRow(axis: 5, scale: 4.0, dim: 16))
        rows.append(basisRow(axis: 5, scale: 4.0, dim: 16))
        rows.append(basisRow(axis: 15, scale: 4.0, dim: 16))
        for _ in 0 ..< 4 { rows.append([Float](repeating: 0, count: 16)) }
        return rows
    }

    static func smallF16Rows() -> [[Float]] {
        var rows = (0 ..< 6).map { basisRow(axis: $0, scale: 2.0, dim: 8) }
        rows.append(basisRow(axis: 6, scale: 0.125, dim: 8))
        rows.append(basisRow(axis: 7, scale: 2.0, dim: 8))
        return rows
    }

    static func largeLSHRows() -> [[Float]] {
        var rng = SplitMix64(seed: 0x0981_BEEF)
        let dim = 32
        var rows: [[Float]] = []
        rows.reserveCapacity(560)
        for _ in 0 ..< 553 {
            var vec = [Float](repeating: 0, count: dim)
            var sumSq = 0.0
            for j in 0 ..< dim {
                let v = Float(Double(rng.next() & 0xFFFF) / 32767.5 - 1.0)
                vec[j] = v
                sumSq += Double(v) * Double(v)
            }
            let scale = Float(2.0 / sumSq.squareRoot())
            for j in 0 ..< dim { vec[j] *= scale }
            rows.append(vec)
        }
        rows.append(basisRow(axis: 0, scale: 0.125, dim: dim))
        for _ in 0 ..< 4 { rows.append(basisRow(axis: 1, scale: 2.0, dim: dim)) }
        rows.append(basisRow(axis: 2, scale: 2.0, dim: dim))
        var weak = basisRow(axis: 2, scale: 2.0, dim: dim)
        weak[3] = 0.5
        rows.append(weak)
        return rows
    }

    static func writeUntiedTokenizer(to url: URL) throws {
        let added: [[String: Any]] = [
            ["id": 12, "content": "<|tool_call|>", "special": true],
            ["id": 13, "content": "<|tool_end|>", "special": true],
            ["id": 14, "content": "<|dead_small|>", "special": true],
            ["id": 15, "content": "<|clone_a|>", "special": true],
            ["id": 16, "content": "<|clone_b|>", "special": true],
            ["id": 17, "content": "<|weak_a|>", "special": true],
            ["id": 18, "content": "<|weak_b|>", "special": true],
            ["id": 19, "content": "<|live_extra|>", "special": false],
            ["id": 20, "content": "<bos>", "special": true],
            ["id": 21, "content": "<eos>", "special": true],
            ["id": 22, "content": "<unk>", "special": true],
            ["id": 23, "content": "<pad>", "special": true],
        ]
        try writeJSON(["added_tokens": added], to: url)
    }

    static func writeJSON(_ object: [String: Any], to url: URL) throws {
        let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        try data.write(to: url)
    }

    static func writeShard(_ url: URL, tensors: [(name: String, dtype: String, rows: [[Float]])]) throws {
        var header: [String: Any] = [:]
        var payload = Data()
        for tensor in tensors {
            let begin = payload.count
            let bytes = encodeRows(tensor.rows, dtype: tensor.dtype)
            payload.append(bytes)
            header[tensor.name] = [
                "dtype": tensor.dtype,
                "shape": [tensor.rows.count, tensor.rows.first?.count ?? 0],
                "data_offsets": [begin, payload.count],
            ]
        }
        try writeSafetensorsFile(url, headerObject: header, payload: payload)
    }

    static func writeRawTensorShard(_ url: URL, name: String, dtype: String, shape: [Int], payload: Data) throws {
        let header: [String: Any] = [
            name: [
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [0, payload.count],
            ]
        ]
        try writeSafetensorsFile(url, headerObject: header, payload: payload)
    }

    private static func writeSafetensorsFile(_ url: URL, headerObject: [String: Any], payload: Data) throws {
        let headerData = try JSONSerialization.data(withJSONObject: headerObject, options: [.sortedKeys])
        var len = UInt64(headerData.count).littleEndian
        var fileData = withUnsafeBytes(of: &len) { Data($0) }
        fileData.append(headerData)
        fileData.append(payload)
        try fileData.write(to: url)
    }

    private static func encodeRows(_ rows: [[Float]], dtype: String) -> Data {
        var data = Data()
        for row in rows {
            for value in row {
                switch dtype {
                case "F32":
                    var bits = value.bitPattern.littleEndian
                    withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
                case "F16":
                    var bits = Float16(value).bitPattern.littleEndian
                    withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
                default:
                    var bits = UInt16(truncatingIfNeeded: value.bitPattern >> 16).littleEndian
                    withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
                }
            }
        }
        return data
    }
}
