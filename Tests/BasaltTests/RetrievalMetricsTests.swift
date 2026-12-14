import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Retrieval quality against BEIR qrels and in-domain JEPA views built from them (#930)")
struct RetrievalMetricsTests {
    static let relevance = ["d2": 1, "d4": 2, "d9": 1]
    static let ranked = ["d1", "d2", "d3", "d4"]

    @Test("nDCG@k uses linear gain over log2(rank + 1) against the ideal ordering of the judged documents, as pytrec_eval does")
    func ndcg() {
        let ideal = 2 + 1 / log2(3.0) + 1 / log2(4.0)
        #expect(abs(RetrievalMetrics.ndcg(ranked: Self.ranked, relevance: Self.relevance, k: 3) - (1 / log2(3.0)) / ideal) < 1e-12)
        #expect(abs(RetrievalMetrics.ndcg(ranked: Self.ranked, relevance: Self.relevance, k: 4) - (1 / log2(3.0) + 2 / log2(5.0)) / ideal) < 1e-12)
        #expect(abs(RetrievalMetrics.ndcg(ranked: Self.ranked, relevance: Self.relevance, k: 4) - 0.476_63) < 1e-4)
        #expect(RetrievalMetrics.ndcg(ranked: ["d4", "d2", "d9", "d1"], relevance: Self.relevance, k: 10) == 1)
        #expect(RetrievalMetrics.ndcg(ranked: Self.ranked, relevance: ["d1": 0], k: 10) == 0)
    }

    @Test("recall@k is the share of documents with a positive judgement found in the first k")
    func recall() {
        #expect(abs(RetrievalMetrics.recall(ranked: Self.ranked, relevance: Self.relevance, k: 2) - 1.0 / 3) < 1e-12)
        #expect(abs(RetrievalMetrics.recall(ranked: Self.ranked, relevance: Self.relevance, k: 100) - 2.0 / 3) < 1e-12)
        #expect(RetrievalMetrics.recall(ranked: Self.ranked, relevance: [:], k: 10) == 0)
    }

    @Test("A BEIR qrels file, corpus and queries become one two-view scene per positive pair that the JEPA dataset loader accepts")
    func viewsFromQrels() throws {
        let qrels = BEIRData.qrels(tsv: "query-id\tcorpus-id\tscore\n1\t31715818\t1\n1\t42\t0\n3\t14717500\t1\n7\tmissing\t1\n")
        #expect(qrels == ["1": ["31715818": 1, "42": 0], "3": ["14717500": 1], "7": ["missing": 1]])
        let corpus = BEIRData.texts(jsonl: """
            {"_id": "31715818", "title": "Title A", "text": "passage a"}
            {"id": "42", "text": "passage zero"}
            {"id": "14717500", "text": " passage b "}
            not json
            """)
        #expect(corpus == ["31715818": "Title A. passage a", "42": "passage zero", "14717500": "passage b"])
        let queries = BEIRData.texts(jsonl: #"{"id": "1", "text": "claim one"}"# + "\n" + #"{"id": "3", "text": "claim three"}"#)
        let pairs = BEIRData.viewPairs(queries: queries, corpus: corpus, qrels: qrels)
        #expect(pairs == [["claim one", "Title A. passage a"], ["claim three", "passage b"]])
        let dataset = try GoodViewDataset.parse(jsonl: try BEIRData.jsonLines(pairs))
        #expect(dataset.scenes.map(\.views) == pairs)
    }
}
