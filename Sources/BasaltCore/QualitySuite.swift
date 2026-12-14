import CryptoKit
import Foundation

public struct QualityReferenceRow: Codable, Sendable, Equatable {
    public var id: String
    public var model: String
    public var revision: String
    public var tokenizerSha: String
    public var category: String?
    public var promptTokens: [Int]
    public var continuationTokens: [Int]
    public var topkIds: [[Int]]
    public var topkLogprobs: [[Float]]
    public var tokenLogprob: [Float]

    enum CodingKeys: String, CodingKey {
        case id, model, revision, category
        case tokenizerSha = "tokenizer_sha"
        case promptTokens = "prompt_tokens"
        case continuationTokens = "continuation_tokens"
        case topkIds = "topk_ids"
        case topkLogprobs = "topk_logprobs"
        case tokenLogprob = "token_logprob"
    }

    public var group: String {
        let parts = id.split(separator: "-")
        return category ?? (parts.count > 1 ? parts.dropLast().joined(separator: "-") : id)
    }

    public var maxTokenID: Int {
        max(promptTokens.max() ?? 0, continuationTokens.max() ?? 0, topkIds.compactMap { $0.max() }.max() ?? 0)
    }

    func validate() throws(BasaltError) {
        let count = continuationTokens.count
        guard !promptTokens.isEmpty, count > 0, topkIds.count == count, topkLogprobs.count == count, tokenLogprob.count == count else {
            throw .invalidRequestStructure(details: "quality reference \(id): needs prompt tokens and one top-k row and token log-prob per continuation token")
        }
        let k = topkIds[0].count
        guard k > 0, zip(topkIds, topkLogprobs).allSatisfy({ $0.count == k && $1.count == k }) else {
            throw .invalidRequestStructure(details: "quality reference \(id): every position needs the same number of top-k ids and log-probs")
        }
        let ids = promptTokens + continuationTokens + topkIds.joined()
        guard ids.allSatisfy({ $0 >= 0 }), (topkLogprobs.joined() + tokenLogprob).allSatisfy({ $0.isFinite && $0 <= 1e-4 }) else {
            throw .invalidRequestStructure(details: "quality reference \(id): token ids must be non-negative and log-probs finite and at most 0")
        }
    }
}

public struct QualityReferenceMeta: Codable, Sendable, Equatable {
    public var model: String?
    public var revision: String?
    public var k: Int?
    public var promptSetSha256: String?
    public var referenceSha256: String?

    enum CodingKeys: String, CodingKey {
        case model, revision, k
        case promptSetSha256 = "prompt_set_sha256"
        case referenceSha256 = "reference_sha256"
    }
}

public enum QualityReference {
    public static func rows(at url: URL, limit: Int? = nil) throws(BasaltError) -> [QualityReferenceRow] {
        let text = try contents(of: url)
        let decoder = JSONDecoder()
        var rows: [QualityReferenceRow] = []
        for (index, line) in text.split(separator: UInt8(ascii: "\n")).enumerated() {
            if let limit, rows.count >= limit { break }
            guard line.contains(where: { ![0x20, 0x09, 0x0d].contains($0) }) else { continue }
            let row: QualityReferenceRow
            do {
                row = try decoder.decode(QualityReferenceRow.self, from: Data(line))
            } catch {
                throw .invalidRequestStructure(details: "quality reference \(url.lastPathComponent), line \(index + 1): \(error.localizedDescription)")
            }
            try row.validate()
            rows.append(row)
        }
        guard let first = rows.first else { throw .invalidRequestStructure(details: "quality reference \(url.path) has no rows") }
        guard rows.allSatisfy({ $0.model == first.model && $0.tokenizerSha == first.tokenizerSha }) else {
            throw .invalidRequestStructure(details: "quality reference \(url.lastPathComponent) mixes models or tokenizers")
        }
        return rows
    }

    public static func meta(beside url: URL) throws(BasaltError) -> QualityReferenceMeta? {
        guard let data = try? Data(contentsOf: metaURL(for: url)) else { return nil }
        let meta: QualityReferenceMeta
        do {
            meta = try JSONDecoder().decode(QualityReferenceMeta.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "quality reference metadata \(metaURL(for: url).lastPathComponent): \(error.localizedDescription)")
        }
        if let expected = meta.referenceSha256, let actual = sha256(of: url), expected != actual {
            throw .invalidRequestStructure(details: "quality reference \(url.lastPathComponent) has sha256 \(actual), its metadata says \(expected)")
        }
        return meta
    }

    public static func metaURL(for url: URL) -> URL {
        let name = url.lastPathComponent
        let stem = [".jsonl.gz", ".jsonl"].first(where: { name.hasSuffix($0) }).map { String(name.dropLast($0.count)) } ?? url.deletingPathExtension().lastPathComponent
        return url.deletingLastPathComponent().appending(path: stem + ".meta.json")
    }

    public static func tokenizerSha(modelDirectory: URL) -> String? {
        ["tokenizer.json", "tokenizer.model", "tokenizer_config.json"].lazy
            .compactMap { sha256(of: modelDirectory.appending(path: $0)) }.first
    }

    public static func sha256(of url: URL) -> String? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    static func contents(of url: URL) throws(BasaltError) -> Data {
        let raw: Data
        do {
            raw = try Data(contentsOf: url)
        } catch {
            throw .invalidRequestStructure(details: "quality reference \(url.path): \(error.localizedDescription)")
        }
        guard raw.starts(with: [0x1f, 0x8b]) else { return raw }
        return try gunzip(raw, name: url.lastPathComponent)
    }

    static func gunzip(_ data: Data, name: String) throws(BasaltError) -> Data {
        let bytes = [UInt8](data)
        let invalid = BasaltError.invalidRequestStructure(details: "quality reference \(name) is not a readable gzip file")
        guard bytes.count >= 18, bytes[2] == 8 else { throw invalid }
        let flags = bytes[3]
        var offset = 10
        if flags & 0x04 != 0 { offset += 2 + (Int(bytes[offset]) | Int(bytes[offset + 1]) << 8) }
        for bit in [UInt8(0x08), 0x10] where flags & bit != 0 {
            guard offset < bytes.count, let end = bytes[offset...].firstIndex(of: 0) else { throw invalid }
            offset = end + 1
        }
        if flags & 0x02 != 0 { offset += 2 }
        guard offset + 8 <= bytes.count else { throw invalid }
        let size = bytes[(bytes.count - 4)...].reversed().reduce(UInt32(0)) { $0 << 8 | UInt32($1) }
        let inflated: Data
        do {
            inflated = try (Data(bytes[offset ..< (bytes.count - 8)]) as NSData).decompressed(using: .zlib) as Data
        } catch {
            throw invalid
        }
        guard UInt32(truncatingIfNeeded: inflated.count) == size else { throw invalid }
        return inflated
    }
}
