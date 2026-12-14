import Foundation
import Testing
import MLX
@testable import BasaltCore
@testable import BasaltInference

@Suite("Base against LeJEPA-tuned embeddings of one corpus on a real encoder: isotropy, e-means list balance, inverted-file recall@10 and, with qrels, nDCG@10 and recall@100 (#930)", .serialized)
struct LeJEPAEMeansRealModelTests {
    struct Setup: Sendable {
        let model: String
        let adapter: String
        let corpus: String
        var queries: String?
        var qrels: String?
    }

    struct Passage {
        var id: String?
        var text: String
    }

    struct IndexRow: Codable {
        var variant: String
        var statistics: InvertedFileStatistics
        var buildSeconds: Double
    }

    struct RecallRow: Codable {
        var variant: String
        var lists: Int
        var nprobe: Int
        var recallAt10: Double
        var millisecondsPerQuery: Double
    }

    struct Outcome {
        var isotropy: EmbeddingIsotropy
        var statistics: [InvertedFileStatistics] = []
        var fullProbeRecalls: [Double] = []
    }

    static let env = ProcessInfo.processInfo.environment
    static let queryCount = 200
    static let characterLimit = 400
    static let embedBatch = 128
    static let probes = [1, 4, 16]

    static var setup: Setup? {
        guard env["BASALT_E2E"] == "1", let model = env["BASALT_E2E_JEPA_MODEL_PATH"],
              let adapter = env["BASALT_E2E_JEPA_ADAPTER_PATH"], let corpus = env["BASALT_E2E_JEPA_CORPUS_PATH"] else { return nil }
        return Setup(
            model: expanded(model), adapter: expanded(adapter), corpus: expanded(corpus),
            queries: env["BASALT_E2E_JEPA_QUERIES_PATH"].map(expanded), qrels: env["BASALT_E2E_JEPA_QRELS_PATH"].map(expanded))
    }

    static var listCounts: [Int] {
        (env["BASALT_E2E_JEPA_LISTS"] ?? "64,256").split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
    }

    static var textLimit: Int { env["BASALT_E2E_JEPA_TEXTS"].flatMap { Int($0) } ?? 20_000 }

    static func expanded(_ path: String) -> String {
        (path as NSString).expandingTildeInPath
    }

    static func json(_ value: some Encodable) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return String(decoding: try encoder.encode(value), as: UTF8.self)
    }

    static func passages(_ path: String) throws -> [Passage] {
        let decoder = JSONDecoder()
        let passages = try String(contentsOf: URL(fileURLWithPath: path), encoding: .utf8)
            .split(whereSeparator: \.isNewline)
            .compactMap { try? decoder.decode(BEIRData.Record.self, from: Data($0.utf8)) }
            .map { Passage(id: $0.id ?? $0.underscoredId, text: String($0.text.trimmingCharacters(in: .whitespacesAndNewlines).prefix(characterLimit))) }
            .filter { !$0.text.isEmpty }
        return Array(passages.prefix(textLimit))
    }

    static func embed(_ texts: [String], model: String, adapter: String?) async throws -> [[Float]] {
        let service = try await EmbeddingService(
            embeddingModel: (id: model, directory: URL(fileURLWithPath: model)), rerankModel: nil,
            embeddingAdapter: adapter.map { URL(fileURLWithPath: $0) })
        var vectors: [[Float]] = []
        for start in stride(from: 0, to: texts.count, by: embedBatch) {
            let batch = texts[start ..< min(texts.count, start + embedBatch)].map(EmbeddingInput.text)
            vectors += try await service.embed(batch, dimensions: nil, yieldingTo: nil).vectors
        }
        return vectors
    }

    static func split(_ vectors: [[Float]]) -> (indexed: [Float], queries: [Float]) {
        let step = max(2, vectors.count / queryCount)
        var indexed: [Float] = []
        var queries: [Float] = []
        for (row, vector) in vectors.enumerated() {
            if row.isMultiple(of: step), queries.count < queryCount * vector.count {
                queries += vector
            } else {
                indexed += vector
            }
        }
        return (indexed, queries)
    }

    static func meanCosine(_ a: [[Float]], _ b: [[Float]]) -> Double {
        let dots = zip(a, b).map { pair in zip(pair.0, pair.1).reduce(0.0) { $0 + Double($1.0 * $1.1) } }
        return dots.reduce(0, +) / Double(max(dots.count, 1))
    }

    static func measure(_ variant: String, vectors: [[Float]], log: ModelRunLog) throws -> Outcome {
        let dimensions = vectors[0].count
        let (indexed, queries) = split(vectors)
        let points = MLXArray(indexed, [indexed.count / dimensions, dimensions])
        var outcome = try Outcome(isotropy: EmbeddingIsotropy.measure(points))
        try log.record("isotropy", "\(variant) " + json(outcome.isotropy))
        var truth: [[Int]] = []
        for lists in listCounts {
            let start = ContinuousClock.now
            let index = try EMeans.invertedFile(points, config: EMeansConfig(clusters: lists))
            let row = IndexRow(variant: variant, statistics: index.statistics, buildSeconds: (ContinuousClock.now - start).inSeconds)
            try log.record("index", json(row))
            outcome.statistics.append(row.statistics)
            if truth.isEmpty { truth = index.exactNeighbors(queries: queries, k: 10) }
            for nprobe in Set(probes + [lists]).sorted() where nprobe <= lists {
                let began = ContinuousClock.now
                let recall = index.recall(queries: queries, truth: truth, nprobe: nprobe)
                let milliseconds = (ContinuousClock.now - began).inSeconds * 1000 / Double(max(truth.count, 1))
                try log.record("recall", json(RecallRow(
                    variant: variant, lists: lists, nprobe: nprobe, recallAt10: recall, millisecondsPerQuery: milliseconds)))
                if nprobe == lists { outcome.fullProbeRecalls.append(recall) }
            }
        }
        return outcome
    }

    static func embedded(_ variant: String, texts: [String], setup: Setup, log: ModelRunLog) async throws -> [[Float]] {
        let start = ContinuousClock.now
        let vectors = try await log.step("embed \(variant)") {
            try await embed(texts, model: setup.model, adapter: variant == "base" ? nil : setup.adapter)
        }
        let seconds = (ContinuousClock.now - start).inSeconds
        log.record("embedded", String(
            format: "%@ %d texts × %d dimensions in %.1f s with the load (%.1f texts/s)",
            variant, vectors.count, vectors.first?.count ?? 0, seconds, Double(vectors.count) / seconds))
        return vectors
    }

    @Test("Base and tuned embeddings differ, both give finite isotropy and index statistics and recall 1 when every list is probed; the rows are logged for a reader to compare",
          .enabled(if: setup != nil, "set BASALT_E2E=1, BASALT_E2E_JEPA_MODEL_PATH, BASALT_E2E_JEPA_ADAPTER_PATH and BASALT_E2E_JEPA_CORPUS_PATH"))
    func baseAgainstTuned() async throws {
        let setup = try #require(Self.setup)
        let log = try await ModelRunLog("lejepa-emeans", modelPath: setup.model)
        defer { log.releaseGPU() }
        let passages = try Self.passages(setup.corpus)
        let texts = passages.map(\.text)
        let retrieval = try Self.retrievalQueries(setup)
        let ids = passages.compactMap(\.id)
        try #require(retrieval.ids.isEmpty || ids.count == passages.count, "retrieval needs an id on every corpus line")
        let largest = try #require(Self.listCounts.max(), "BASALT_E2E_JEPA_LISTS has no list count")
        try #require(texts.count >= 2 * largest + Self.queryCount, "\(texts.count) texts cannot fill \(largest) lists and \(Self.queryCount) queries")
        log.record("corpus", "\(texts.count) texts from \(setup.corpus), first \(Self.characterLimit) characters each, lists \(Self.listCounts), adapter \(setup.adapter)")
        log.record("queries", "\(retrieval.ids.count) judged queries from \(setup.queries ?? "-") against \(setup.qrels ?? "-"), prompt \(String(reflecting: Self.queryPrompt(model: setup.model)))")
        var base: [[Float]] = []
        for variant in ["base", "jepa"] {
            let embedded = try await Self.embedded(variant, texts: texts + retrieval.texts, setup: setup, log: log)
            try #require(embedded.count == texts.count + retrieval.texts.count)
            let vectors = Array(embedded.prefix(texts.count))
            if !retrieval.ids.isEmpty {
                let row = try Self.retrieval(variant, corpus: vectors, ids: ids, queries: Array(embedded.dropFirst(texts.count)), retrieval: retrieval, log: log)
                #expect(row.ndcgAt10.isFinite && row.recallAt100.isFinite && row.queries == retrieval.ids.count, "\(row)")
            }
            if variant == "base" {
                base = vectors
            } else {
                let cosine = Self.meanCosine(base, vectors)
                log.record("drift", String(format: "mean cosine between base and tuned vectors of one text %.4f", cosine))
                #expect(vectors != base, "the adapter changed no embedding")
            }
            let outcome = try Self.measure(variant, vectors: vectors, log: log)
            #expect(outcome.isotropy.effectiveRank.isFinite && outcome.isotropy.eppsPulley.isFinite, "\(variant) \(outcome.isotropy)")
            #expect(outcome.statistics.allSatisfy { $0.quantizationError.isFinite && $0.listGini.isFinite && $0.maxToMeanListSize.isFinite },
                    "\(variant) \(outcome.statistics)")
            #expect(outcome.fullProbeRecalls.count == Self.listCounts.count && outcome.fullProbeRecalls.allSatisfy { $0 == 1 },
                    "\(variant) \(outcome.fullProbeRecalls)")
        }
    }
}

extension LeJEPAEMeansRealModelTests {
    struct Retrieval {
        var ids: [String] = []
        var texts: [String] = []
        var qrels: [String: [String: Int]] = [:]
    }

    struct RetrievalRow: Codable {
        var variant: String
        var queries: Int
        var ndcgAt10: Double
        var recallAt100: Double
    }

    static func retrievalQueries(_ setup: Setup) throws -> Retrieval {
        guard let queriesPath = setup.queries, let qrelsPath = setup.qrels else { return Retrieval() }
        let qrels = BEIRData.qrels(tsv: try String(contentsOf: URL(fileURLWithPath: qrelsPath), encoding: .utf8))
        let texts = BEIRData.texts(jsonl: try String(contentsOf: URL(fileURLWithPath: queriesPath), encoding: .utf8))
        let ids = qrels.keys.filter { texts[$0] != nil }.sorted()
        let prompt = queryPrompt(model: setup.model)
        return Retrieval(ids: ids, texts: ids.map { prompt + texts[$0, default: ""] }, qrels: qrels)
    }

    static func queryPrompt(model: String) -> String {
        let url = URL(fileURLWithPath: model).appending(component: "config_sentence_transformers.json")
        guard let data = try? Data(contentsOf: url), let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let prompts = object["prompts"] as? [String: Any] else { return "" }
        return prompts["query"] as? String ?? ""
    }

    static func matrix(_ rows: [[Float]]) -> MLXArray {
        MLXArray(rows.flatMap { $0 }, [rows.count, rows[0].count])
    }

    static func ranked(corpus: [[Float]], queries: [[Float]], k: Int) -> [[Int]] {
        let order = MLX.argSort(-MLX.matmul(matrix(queries), matrix(corpus).transposed()), axis: -1)[0..., ..<min(k, corpus.count)]
        let (flat, width) = (order.asArray(Int32.self), order.dim(1))
        return (0 ..< queries.count).map { row in flat[row * width ..< (row + 1) * width].map(Int.init) }
    }

    static func retrieval(
        _ variant: String, corpus: [[Float]], ids: [String], queries: [[Float]], retrieval: Retrieval, log: ModelRunLog
    ) throws -> RetrievalRow {
        let rankings = ranked(corpus: corpus, queries: queries, k: 100)
        let judged = zip(retrieval.ids, rankings).map { query, ranking in
            (relevance: retrieval.qrels[query, default: [:]], ranked: ranking.map { ids[$0] })
        }
        let count = Double(max(judged.count, 1))
        let row = RetrievalRow(
            variant: variant, queries: judged.count,
            ndcgAt10: judged.map { RetrievalMetrics.ndcg(ranked: $0.ranked, relevance: $0.relevance, k: 10) }.reduce(0, +) / count,
            recallAt100: judged.map { RetrievalMetrics.recall(ranked: $0.ranked, relevance: $0.relevance, k: 100) }.reduce(0, +) / count)
        log.record("ndcg@10", String(format: "%@ %.4f over %d queries, exact cosine", variant, row.ndcgAt10, row.queries))
        log.record("recall@100", String(format: "%@ %.4f over %d queries, exact cosine", variant, row.recallAt100, row.queries))
        try queryRecall(variant, corpus: corpus, queries: queries, truth: rankings.map { Array($0.prefix(10)) }, log: log)
        return row
    }

    static func queryRecall(_ variant: String, corpus: [[Float]], queries: [[Float]], truth: [[Int]], log: ModelRunLog) throws {
        let flat = queries.flatMap { $0 }
        for lists in listCounts {
            let index = try EMeans.invertedFile(matrix(corpus), config: EMeansConfig(clusters: lists))
            for nprobe in probes where nprobe <= lists {
                let began = ContinuousClock.now
                let recall = index.recall(queries: flat, truth: truth, nprobe: nprobe)
                let milliseconds = (ContinuousClock.now - began).inSeconds * 1000 / Double(max(truth.count, 1))
                try log.record("query-recall", json(RecallRow(
                    variant: variant, lists: lists, nprobe: nprobe, recallAt10: recall, millisecondsPerQuery: milliseconds)))
            }
        }
    }
}
