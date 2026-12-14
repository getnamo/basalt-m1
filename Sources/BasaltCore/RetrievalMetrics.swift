import Foundation

public enum RetrievalMetrics {
    public static func ndcg(ranked: [String], relevance: [String: Int], k: Int) -> Double {
        let ideal = discounted(relevance.values.filter { $0 > 0 }.sorted(by: >).prefix(k).map(Double.init))
        guard ideal > 0 else { return 0 }
        return discounted(ranked.prefix(k).map { Double(max(relevance[$0] ?? 0, 0)) }) / ideal
    }

    public static func recall(ranked: [String], relevance: [String: Int], k: Int) -> Double {
        let relevant = Set(relevance.filter { $0.value > 0 }.keys)
        guard !relevant.isEmpty else { return 0 }
        return Double(relevant.intersection(ranked.prefix(k)).count) / Double(relevant.count)
    }

    static func discounted(_ gains: [Double]) -> Double {
        gains.enumerated().reduce(0) { $0 + $1.element / log2(Double($1.offset + 2)) }
    }
}

public enum BEIRData {
    public static func qrels(tsv: String) -> [String: [String: Int]] {
        var qrels: [String: [String: Int]] = [:]
        for line in tsv.split(whereSeparator: \.isNewline) {
            let fields = line.split(separator: "\t").map { $0.trimmingCharacters(in: .whitespaces) }
            guard fields.count == 3, let score = Int(fields[2]) else { continue }
            qrels[fields[0], default: [:]][fields[1]] = score
        }
        return qrels
    }

    public static func texts(jsonl: String) -> [String: String] {
        let decoder = JSONDecoder()
        var texts: [String: String] = [:]
        for line in jsonl.split(whereSeparator: \.isNewline) {
            guard let record = try? decoder.decode(Record.self, from: Data(line.utf8)), let id = record.id ?? record.underscoredId else { continue }
            texts[id] = [record.title ?? "", record.text].map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }.joined(separator: ". ")
        }
        return texts
    }

    public static func viewPairs(queries: [String: String], corpus: [String: String], qrels: [String: [String: Int]]) -> [[String]] {
        qrels.keys.sorted().flatMap { queryId in
            qrels[queryId, default: [:]].filter { $0.value > 0 }.keys.sorted().compactMap { documentId -> [String]? in
                guard let query = queries[queryId], let passage = corpus[documentId], !query.isEmpty, !passage.isEmpty else { return nil }
                return [query, passage]
            }
        }
    }

    public static func jsonLines(_ rows: [[String]]) throws -> String {
        let encoder = JSONEncoder()
        return try rows.map { String(decoding: try encoder.encode($0), as: UTF8.self) }.joined(separator: "\n") + "\n"
    }

    struct Record: Decodable {
        let id: String?
        let underscoredId: String?
        let title: String?
        let text: String

        enum CodingKeys: String, CodingKey {
            case id, title, text
            case underscoredId = "_id"
        }
    }
}
