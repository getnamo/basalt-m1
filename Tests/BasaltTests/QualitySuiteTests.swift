import Foundation
import Testing
import MLX
import MLXLMCommon
import MLXNN
@testable import BasaltCore
@testable import BasaltInference

@Suite("The quality suite scores a candidate against reference top-k log-probs by KL on the top-k support plus one tail bucket, top-1 agreement and PPL ratio (#958)")
struct QualitySuiteMetricsTests {
    static let half = Float(log(0.5)), threeTenths = Float(log(0.3)), fourTenths = Float(log(0.4)), sixTenths = Float(log(0.6))

    static func row(_ id: String, category: String? = nil) -> QualityReferenceRow {
        QualityReferenceRow(
            id: id, model: "org/model", revision: "abc", tokenizerSha: "feed", category: category, promptTokens: [1, 2],
            continuationTokens: [5, 6], topkIds: [[5, 7], [6, 8]], topkLogprobs: [[half, threeTenths], [half, threeTenths]],
            tokenLogprob: [-1, -2])
    }

    @Test("Identical distributions give exactly zero divergence, the tail bucket included")
    func identicalIsZero() {
        #expect(QualityMetrics.klDivergence(reference: [Self.half, Self.threeTenths], candidate: [Self.half, Self.threeTenths]) == 0)
    }

    @Test("Moving top-k mass with an equal tail gives the hand-computed 0.5 ln(5/4) + 0.3 ln(3/4)")
    func knownPerturbation() {
        let divergence = QualityMetrics.klDivergence(reference: [Self.half, Self.threeTenths], candidate: [Self.fourTenths, Self.fourTenths])
        #expect(abs(divergence - (0.5 * log(0.5 / 0.4) + 0.3 * log(0.3 / 0.4))) < 1e-6)
    }

    @Test("The reference mass outside its top-k is one bucket compared with the candidate's mass outside the same ids")
    func tailBucket() {
        let divergence = QualityMetrics.klDivergence(reference: [Self.half, Self.threeTenths], candidate: [Self.sixTenths, Self.threeTenths])
        #expect(abs(divergence - (0.5 * log(0.5 / 0.6) + 0.2 * log(0.2 / 0.1))) < 1e-6)
    }

    @Test("p99 is the nearest-rank percentile", arguments: [([], 0), ([3], 3), ((1 ... 100).map(Double.init), 99)] as [([Double], Double)])
    func percentile(values: [Double], expected: Double) {
        #expect(QualityMetrics.percentile(values, 0.99) == expected)
    }

    @Test("A candidate that reproduces the reference scores KL 0, top-1 100% and PPL ratio 1")
    func identicalRow() throws {
        let row = Self.row("chat-00")
        var scorer = QualityScorer()
        try scorer.add(row, zip(row.topkLogprobs, row.topkIds).enumerated().map {
            QualityPosition(candidateOnSupport: $1.0, candidateArgmax: $1.1[0], candidateTokenLogprob: row.tokenLogprob[$0])
        })
        let summary = scorer.summary
        #expect(summary.meanKL == 0 && summary.p99KL == 0 && summary.top1Agreement == 1 && summary.pplRatio == 1)
        #expect(abs(summary.referencePPL - exp(1.5)) < 1e-9 && summary.positions == 2 && summary.prompts == 1)
    }

    @Test("A perturbed candidate scores the known KL, half top-1 agreement and PPL ratio e^0.5, split per category")
    func perturbedRows() throws {
        var scorer = QualityScorer()
        for row in [Self.row("code-01"), Self.row("x", category: "chat")] {
            try scorer.add(row, [
                QualityPosition(candidateOnSupport: [Self.fourTenths, Self.fourTenths], candidateArgmax: 7, candidateTokenLogprob: -1.5),
                QualityPosition(candidateOnSupport: [Self.fourTenths, Self.fourTenths], candidateArgmax: 6, candidateTokenLogprob: -2.5),
            ])
        }
        let expected = 0.5 * log(0.5 / 0.4) + 0.3 * log(0.3 / 0.4)
        let summary = scorer.summary
        #expect(abs(summary.meanKL - expected) < 1e-6 && abs(summary.p99KL - expected) < 1e-6)
        #expect(summary.top1Agreement == 0.5 && abs(summary.pplRatio - exp(0.5)) < 1e-9 && summary.prompts == 2)
        #expect(abs(summary.candidatePPL / summary.referencePPL - summary.pplRatio) < 1e-9)
        #expect(scorer.categorySummaries.map(\.name) == ["chat", "code"])
        #expect(scorer.categorySummaries.map(\.positions) == [2, 2])
    }

    @Test("Top-1 agreement compares with the reference id of highest log-prob, not the first listed")
    func unsortedTopK() throws {
        var row = Self.row("chat-00")
        row.topkIds = [[7, 5], [8, 6]]
        row.topkLogprobs = [[Self.threeTenths, Self.half], [Self.threeTenths, Self.half]]
        var scorer = QualityScorer()
        try scorer.add(row, row.topkLogprobs.map { QualityPosition(candidateOnSupport: $0, candidateArgmax: 5, candidateTokenLogprob: -1) })
        #expect(scorer.summary.top1Agreement == 0.5)
    }

    @Test("A candidate that scored a different number of positions is refused")
    func positionCountMismatch() {
        var scorer = QualityScorer()
        #expect(throws: BasaltError.self) { try scorer.add(Self.row("chat-00"), []) }
    }

    @Test("The report table has a header, an all row and one row per category")
    func table() throws {
        var scorer = QualityScorer()
        let row = Self.row("chat-00")
        try scorer.add(row, row.topkLogprobs.map { QualityPosition(candidateOnSupport: $0, candidateArgmax: 5, candidateTokenLogprob: -1) })
        let report = QualityReport(pack: "p", reference: row, meta: nil, kvBits: nil, tokenizerCheck: "sha256 match", scorer: scorer)
        let lines = report.table.split(separator: "\n")
        #expect(lines.count == 3 && lines[0].hasPrefix("category") && lines[1].hasPrefix("all") && lines[2].hasPrefix("chat"))
        #expect(lines[1].contains("50.00%"))
    }
}

@Suite("The quality reference reader takes the Colab capture's JSONL, plain or gzip, and checks it against its metadata (#958)")
struct QualityReferenceReaderTests {
    static let line = #"{"id": "code-03", "model": "org/m", "revision": "r1", "tokenizer_sha": "ab", "prompt_tokens": [1, 2, 3], "continuation_tokens": [4, 5], "topk_ids": [[4, 9], [5, 9]], "topk_logprobs": [[-0.1, -2.5], [-0.2, -2.0]], "token_logprob": [-0.1, -0.2]}"#

    static func directory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appending(path: "basalt-quality-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    @Test("A line in the capture script's format decodes, and its category falls back to the id prefix")
    func decodesCaptureFormat() throws {
        let url = try Self.directory().appending(path: "reference-org--m.jsonl")
        try Data((Self.line + "\n\n" + Self.line + "\n").utf8).write(to: url)
        let rows = try QualityReference.rows(at: url)
        #expect(rows.count == 2 && rows[0].group == "code" && rows[0].topkIds == [[4, 9], [5, 9]] && rows[0].maxTokenID == 9)
        #expect(try QualityReference.rows(at: url, limit: 1).count == 1)
    }

    @Test("A gzip file written by the gzip tool, with its stored file name, reads the same as the plain file")
    func readsGzip() throws {
        let url = try Self.directory().appending(path: "reference-org--m.jsonl")
        try Data((Self.line + "\n").utf8).write(to: url)
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/gzip")
        process.arguments = ["-k", "-f", url.path]
        try process.run()
        process.waitUntilExit()
        try #require(process.terminationStatus == 0)
        let zipped = url.deletingLastPathComponent().appending(path: "reference-org--m.jsonl.gz")
        #expect(try QualityReference.rows(at: zipped) == QualityReference.rows(at: url))
    }

    @Test("Metadata beside the reference is read, and a reference whose sha256 differs from it is refused")
    func metadata() throws {
        let url = try Self.directory().appending(path: "reference-org--m.jsonl.gz")
        try Data((Self.line + "\n").utf8).write(to: url)
        let metaURL = QualityReference.metaURL(for: url)
        #expect(metaURL.lastPathComponent == "reference-org--m.meta.json")
        let sha = try #require(QualityReference.sha256(of: url))
        try Data(#"{"model": "org/m", "k": 2, "prompt_set_sha256": "ps", "reference_sha256": "\#(sha)"}"#.utf8).write(to: metaURL)
        #expect(try QualityReference.meta(beside: url)?.promptSetSha256 == "ps")
        try Data(#"{"reference_sha256": "00"}"#.utf8).write(to: metaURL)
        #expect(throws: BasaltError.self) { try QualityReference.meta(beside: url) }
    }

    @Test("A row whose top-k rows, continuation or log-probs are malformed is refused", arguments: [
        (#""topk_ids": [[4, 9], [5, 9]]"#, #""topk_ids": [[4, 9]]"#),
        (#""continuation_tokens": [4, 5]"#, #""continuation_tokens": []"#),
        (#""token_logprob": [-0.1, -0.2]"#, #""token_logprob": [0.5, -0.2]"#),
    ])
    func refusesMalformedRow(original: String, replacement: String) throws {
        let url = try Self.directory().appending(path: "broken.jsonl")
        try Data(Self.line.replacingOccurrences(of: original, with: replacement).utf8).write(to: url)
        #expect(throws: BasaltError.self) { try QualityReference.rows(at: url) }
    }
}

@Suite("Scoring a TinyModel against a reference built from its own logits gives KL 0, top-1 100% and PPL ratio 1; a perturbed copy diverges (#958)", .serialized)
struct QualitySuiteEngineTests {
    static func logProbabilities(_ model: any LanguageModel, _ tokens: [Int]) throws -> [[Float]] {
        let input = LMInput.Text(tokens: MLXArray(tokens.map(Int32.init))[.newAxis])
        let logits = model(input, cache: try model.newCache(parameters: nil), state: nil).logits[0].asType(.float32)
        let logp = logits - logSumExp(logits, axis: -1, keepDims: true)
        let vocab = logp.dim(-1)
        let flat = logp.asArray(Float.self)
        return (0 ..< tokens.count).map { Array(flat[($0 * vocab) ..< (($0 + 1) * vocab)]) }
    }

    static func reference(length: Int = 12, k: Int = 8) throws -> QualityReferenceRow {
        let model = try TinyModel.make()
        let prompt = TinyModel.tokens("The quality suite scores this prompt")
        var continuation: [Int] = []
        for _ in 0 ..< length {
            let last = try logProbabilities(model, prompt + continuation).last ?? []
            continuation.append(last.indices.max { last[$0] < last[$1] } ?? 0)
        }
        let rows = try logProbabilities(model, prompt + continuation)[(prompt.count - 1) ..< (prompt.count + length - 1)]
        let top = rows.map { row in Array(row.indices.sorted { row[$0] > row[$1] }.prefix(k)) }
        return QualityReferenceRow(
            id: "tiny-00", model: "tiny-qwen3Small", revision: "seeded", tokenizerSha: "byte", category: nil,
            promptTokens: prompt, continuationTokens: continuation, topkIds: top,
            topkLogprobs: zip(rows, top).map { row, ids in ids.map { row[$0] } },
            tokenLogprob: zip(rows, continuation).map { $0[$1] })
    }

    static func written(_ row: QualityReferenceRow) throws -> [QualityReferenceRow] {
        let url = FileManager.default.temporaryDirectory.appending(path: "basalt-quality-\(UUID().uuidString).jsonl")
        try JSONEncoder().encode(row).write(to: url)
        return try QualityReference.rows(at: url)
    }

    static func score(_ engine: MLXInferenceEngine, _ rows: [QualityReferenceRow]) async throws -> QualitySummary {
        var scorer = QualityScorer()
        for row in rows { try scorer.add(row, try await engine.qualityPositions(row)) }
        return scorer.summary
    }

    @Test("The same model through the engine's chunked teacher-forced path matches its own reference")
    func sameModel() async throws {
        let rows = try Self.written(try Self.reference())
        let summary = try await Self.score(try await TinyModel.engine(), rows)
        #expect(summary.meanKL < 1e-4 && summary.p99KL < 1e-3)
        #expect(summary.top1Agreement == 1)
        #expect(abs(summary.pplRatio - 1) < 1e-3)
        #expect(summary.positions == 12 && summary.prompts == 1)
    }

    @Test("Three-token chunks give the same positions as one chunk")
    func chunkParity() async throws {
        let row = try Self.reference()
        let container = try TinyModel.container()
        let (whole, chunked) = try await container.performEvaluating(nonSendable: ()) { context, _ in
            (try MLXInferenceEngine.qualityPositions(row, context: context, parameters: GenerateParameters()),
             try MLXInferenceEngine.qualityPositions(row, context: context, parameters: GenerateParameters(), chunk: 3))
        }
        #expect(whole.map(\.candidateArgmax) == chunked.map(\.candidateArgmax))
        let drift = zip(whole, chunked).map { pair in
            zip(pair.0.candidateOnSupport + [pair.0.candidateTokenLogprob], pair.1.candidateOnSupport + [pair.1.candidateTokenLogprob])
                .map { abs($0 - $1) }.max() ?? 0
        }.max() ?? 0
        #expect(drift < 1e-4)
    }

    @Test("An 8-bit KV cache quantized from the first three-token chunk scores every position and stays close to the reference")
    func quantizedKV() async throws {
        let row = try Self.reference()
        var parameters = GenerateParameters(kvBits: 8)
        parameters.quantizedKVStart = 0
        let kv = parameters
        let positions = try await TinyModel.container().performEvaluating(nonSendable: ()) { context, _ in
            try MLXInferenceEngine.qualityPositions(row, context: context, parameters: kv, chunk: 3)
        }
        var scorer = QualityScorer()
        try scorer.add(row, positions)
        #expect(scorer.summary.positions == 12)
        #expect(scorer.summary.meanKL < 0.05)
    }

    @Test("A copy with noisy weights scores KL above 0 and PPL ratio above 1")
    func perturbedModel() async throws {
        let rows = try Self.written(try Self.reference())
        let model = try TinyModel.make()
        withRandomState(MLXRandom.RandomState(seed: 958)) {
            let noisy: [(String, MLXArray)] = model.trainableParameters().flattened().map { key, array in
                (key, array * (1 + MLXRandom.normal(array.shape, dtype: array.dtype) * 0.5))
            }
            model.update(parameters: .unflattened(noisy))
            eval(model.trainableParameters().flattened().map(\.1))
        }
        let engine = MLXInferenceEngine(EngineConfiguration())
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-perturbed"), model: model, processor: ByteInputProcessor(), tokenizer: ByteTokenizer())))
        let summary = try await Self.score(engine, rows)
        #expect(summary.meanKL > 0)
        #expect(summary.pplRatio > 1)
    }

    @Test("A reference whose token ids exceed the model's vocabulary is refused before scoring")
    func vocabularyMismatch() async throws {
        var row = try Self.reference(length: 2)
        row.topkIds[0][0] = 4096
        let engine = try await TinyModel.engine()
        await #expect(throws: BasaltError.self) { try await engine.qualityPositions(row) }
    }

    @Test("Reference prompt tokens round-trip through the pack's tokenizer")
    func roundTrip() async throws {
        let engine = try await TinyModel.engine()
        #expect(try await engine.tokenizerRoundTrips([TinyModel.tokens("round trip")]))
    }
}
