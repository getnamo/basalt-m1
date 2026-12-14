import Foundation

public struct VocabAuditOptions: Sendable, Equatable, Codable {
    public static let defaultNormRatio = 0.15
    public static let defaultDeadCos = 0.995
    public static let defaultWeakCos = 0.95

    public let scanAll: Bool
    public let normRatio: Double
    public let deadCos: Double
    public let weakCos: Double

    public init(
        scanAll: Bool = false,
        normRatio: Double = defaultNormRatio,
        deadCos: Double = defaultDeadCos,
        weakCos: Double = defaultWeakCos
    ) {
        self.scanAll = scanAll
        self.normRatio = normRatio
        self.deadCos = deadCos
        self.weakCos = weakCos
    }

    public func validate() throws(BasaltError) {
        guard normRatio.isFinite, normRatio >= 0 else {
            throw .invalidRequestStructure(details: "norm-ratio must be a non-negative finite number")
        }
        guard deadCos.isFinite, (0.0 ... 1.0).contains(deadCos) else {
            throw .invalidRequestStructure(details: "dead-cos must be in 0...1")
        }
        guard weakCos.isFinite, (0.0 ... 1.0).contains(weakCos) else {
            throw .invalidRequestStructure(details: "weak-cos must be in 0...1")
        }
        guard weakCos <= deadCos else {
            throw .invalidRequestStructure(details: "weak-cos (\(weakCos)) must not exceed dead-cos (\(deadCos))")
        }
    }
}

public enum VocabRowStatus: String, Codable, Sendable, Equatable {
    case live
    case weak
    case dead
}

public enum VocabAuditTable: String, Codable, Sendable, Equatable {
    case embed
    case head
}

public enum VocabFindingReason: String, Codable, Sendable, Equatable {
    case lowNorm = "low_norm"
    case clone = "clone"
    case weakSimilarity = "weak_similarity"
    case nonFinite = "non_finite"
}

public struct VocabTableSummary: Codable, Sendable, Equatable {
    public let tensorName: String
    public let dtype: String
    public let textNormMean: Double
    public let textNormMedian: Double
    public let scanned: Int
    public let excluded: Int
    public let live: Int
    public let weak: Int
    public let dead: Int
}

public struct VocabRowFinding: Codable, Sendable, Equatable {
    public let table: VocabAuditTable
    public let tokenId: Int
    public let token: String?
    public let status: VocabRowStatus
    public let reason: VocabFindingReason
    public let norm: Double
    public let normRatio: Double
    public let maxCos: Double
    public let nearestTokenId: Int?
}

public struct VocabAuditReport: Codable, Sendable, Equatable {
    public let modelDir: String
    public let vocabSize: Int
    public let hiddenSize: Int
    public let tied: Bool
    public let embedDType: String
    public let headDType: String?
    public let textNormMean: Double
    public let embedSummary: VocabTableSummary
    public let headSummary: VocabTableSummary?
    public let findings: [VocabRowFinding]
}

public enum VocabAuditCore {
    public static func audit(
        directory: URL,
        options: VocabAuditOptions = VocabAuditOptions()
    ) throws(BasaltError) -> VocabAuditReport {
        try options.validate()
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: directory.path, isDirectory: &isDir), isDir.boolValue else {
            throw .modelNotFound(identifier: directory.path)
        }
        let metadata = try VocabAuditMetadata.load(in: directory)
        let located = try VocabHealSafetensorsIO.locate(in: directory)
        let tied = metadata.tieWordEmbeddings || located.head == nil

        var shardCache: [URL: Data] = [:]
        let embedReader = try VocabHealSafetensorsIO.rowReader(location: located.embed, shardCache: &shardCache)
        let embedInput = VocabTableAuditInput(
            table: .embed,
            tensorName: located.embed.name,
            dtype: located.embed.dtypeLabel,
            rows: located.embed.rows,
            cols: located.embed.cols,
            metadata: metadata,
            options: options,
            directory: directory
        )
        let embedResult = auditTable(embedInput, reader: embedReader)
        let headResult = try auditHeadIfUntied(
            head: tied ? nil : located.head,
            metadata: metadata,
            options: options,
            directory: directory,
            shardCache: &shardCache
        )

        return VocabAuditReport(
            modelDir: directory.path,
            vocabSize: located.embed.rows,
            hiddenSize: located.embed.cols,
            tied: tied,
            embedDType: located.embed.dtypeLabel,
            headDType: headResult?.summary.dtype,
            textNormMean: embedResult.summary.textNormMean,
            embedSummary: embedResult.summary,
            headSummary: headResult?.summary,
            findings: embedResult.findings + (headResult?.findings ?? [])
        )
    }

    private static func auditHeadIfUntied(
        head: VocabHealTableLocation?,
        metadata: VocabAuditMetadata,
        options: VocabAuditOptions,
        directory: URL,
        shardCache: inout [URL: Data]
    ) throws(BasaltError) -> (summary: VocabTableSummary, findings: [VocabRowFinding])? {
        guard let head else { return nil }
        let reader = try VocabHealSafetensorsIO.rowReader(location: head, shardCache: &shardCache)
        let input = VocabTableAuditInput(
            table: .head,
            tensorName: head.name,
            dtype: head.dtypeLabel,
            rows: head.rows,
            cols: head.cols,
            metadata: metadata,
            options: options,
            directory: directory
        )
        return auditTable(input, reader: reader)
    }

    static func mapShard(_ url: URL) throws(BasaltError) -> Data {
        let resolved = url.resolvingSymlinksInPath()
        do {
            return try Data(contentsOf: resolved, options: .mappedIfSafe)
        } catch {
            throw .weightsCorrupted(path: resolved.path, reason: "cannot map safetensors shard: \(error.localizedDescription)")
        }
    }

    static func auditTable(
        _ input: VocabTableAuditInput,
        reader: VocabRowReader
    ) -> (summary: VocabTableSummary, findings: [VocabRowFinding]) {
        let vocab = input.rows
        let excluded = Set(input.metadata.excludedIDs.filter { $0 >= 0 && $0 < vocab })
        let added = Set(input.metadata.addedTokens.keys.filter { $0 >= 0 && $0 < vocab })
        let scan = reader.scanAllNorms()
        let baseline = baselineNorms(norms: scan.norms, finite: scan.finite, excluded: excluded, added: added)
        let meanNorm = baseline.isEmpty ? 0.0 : baseline.reduce(0.0, +) / Double(baseline.count)
        let medianNorm = VocabRowMath.median(baseline)

        let candidates: [Int] = input.options.scanAll
            ? (0 ..< vocab).filter { !excluded.contains($0) }
            : added.subtracting(excluded).sorted()
        let threshold = input.options.normRatio * meanNorm
        let pool = candidates.filter { scan.finite[$0] && scan.norms[$0] > 0 && scan.norms[$0] >= threshold }
        let matchContext = VocabMatchContext(
            pool: pool,
            norms: scan.norms,
            cols: input.cols,
            deadCos: input.options.deadCos
        )
        let cosine = VocabCosineMatcher.compute(reader: reader, context: matchContext)
        let stats = VocabOutcomeStats(excludedCount: excluded.count, meanNorm: meanNorm, medianNorm: medianNorm)
        return VocabOutcomeBuilder.build(input: input, candidates: candidates, norms: scan, stats: stats, cosine: cosine)
    }

    static func baselineNorms(
        norms: [Double],
        finite: [Bool],
        excluded: Set<Int>,
        added: Set<Int>
    ) -> [Double] {
        var primary: [Double] = []
        var secondary: [Double] = []
        var fallback: [Double] = []
        for id in 0 ..< norms.count where finite[id] {
            let value = norms[id]
            fallback.append(value)
            if !excluded.contains(id) {
                secondary.append(value)
                if !added.contains(id) { primary.append(value) }
            }
        }
        if !primary.isEmpty { return primary }
        if !secondary.isEmpty { return secondary }
        return fallback
    }
}

struct VocabTableAuditInput: Sendable {
    let table: VocabAuditTable
    let tensorName: String
    let dtype: String
    let rows: Int
    let cols: Int
    let metadata: VocabAuditMetadata
    let options: VocabAuditOptions
    let directory: URL?
}

struct VocabOutcomeStats: Sendable {
    let excludedCount: Int
    let meanNorm: Double
    let medianNorm: Double
}

private enum VocabOutcomeBuilder {
    static func build(
        input: VocabTableAuditInput,
        candidates: [Int],
        norms: VocabNormScan,
        stats: VocabOutcomeStats,
        cosine: VocabCosineResult
    ) -> (summary: VocabTableSummary, findings: [VocabRowFinding]) {
        var cosByID: [Int: (cos: Double, nearest: Int?)] = [:]
        cosByID.reserveCapacity(cosine.pool.count)
        for index in 0 ..< cosine.pool.count {
            cosByID[cosine.pool[index]] = (cosine.maxCos[index], cosine.nearestID[index])
        }

        let threshold = input.options.normRatio * stats.meanNorm
        var counts = (live: 0, weak: 0, dead: 0)
        var rawFindings: [VocabRowFinding] = []
        var missingNames: Set<Int> = []

        for id in candidates {
            let norm = norms.norms[id]
            let sim = cosByID[id] ?? (0.0, nil)
            let verdict = classify(finite: norms.finite[id], norm: norm, threshold: threshold, maxCos: sim.cos, options: input.options)
            switch verdict.status {
            case .live: counts.live += 1
            case .weak: counts.weak += 1
            case .dead: counts.dead += 1
            }
            guard let reason = verdict.reason else { continue }
            let token = input.metadata.addedTokens[id]
            if token == nil { missingNames.insert(id) }
            let ratio = stats.meanNorm > 0 ? norm / stats.meanNorm : 0.0
            rawFindings.append(VocabRowFinding(
                table: input.table, tokenId: id, token: token, status: verdict.status,
                reason: reason, norm: norm, normRatio: ratio, maxCos: sim.cos, nearestTokenId: sim.nearest
            ))
        }

        let findings = finalizeFindings(rawFindings, missingNames: missingNames, directory: input.directory)
        let summary = VocabTableSummary(
            tensorName: input.tensorName, dtype: input.dtype,
            textNormMean: stats.meanNorm, textNormMedian: stats.medianNorm,
            scanned: candidates.count, excluded: stats.excludedCount,
            live: counts.live, weak: counts.weak, dead: counts.dead
        )
        return (summary, findings)
    }

    private static func finalizeFindings(
        _ rawFindings: [VocabRowFinding],
        missingNames: Set<Int>,
        directory: URL?
    ) -> [VocabRowFinding] {
        let resolved: [Int: String]
        if let directory, !missingNames.isEmpty {
            resolved = VocabAuditMetadata.resolveBaseTokenNames(for: missingNames, in: directory)
        } else {
            resolved = [:]
        }
        return rawFindings.map { finding in
            guard finding.token == nil, let name = resolved[finding.tokenId] else { return finding }
            return VocabRowFinding(
                table: finding.table, tokenId: finding.tokenId, token: name, status: finding.status,
                reason: finding.reason, norm: finding.norm, normRatio: finding.normRatio,
                maxCos: finding.maxCos, nearestTokenId: finding.nearestTokenId
            )
        }.sorted { lhs, rhs in
            lhs.status != rhs.status ? lhs.status == .dead : lhs.tokenId < rhs.tokenId
        }
    }

    private static func classify(
        finite: Bool,
        norm: Double,
        threshold: Double,
        maxCos: Double,
        options: VocabAuditOptions
    ) -> (status: VocabRowStatus, reason: VocabFindingReason?) {
        if !finite { return (.dead, .nonFinite) }
        if norm <= 0 || norm < threshold { return (.dead, .lowNorm) }
        if maxCos > options.deadCos { return (.dead, .clone) }
        if maxCos > options.weakCos { return (.weak, .weakSimilarity) }
        return (.live, nil)
    }
}

struct VocabAuditMetadata: Sendable {
    let tieWordEmbeddings: Bool
    let excludedIDs: Set<Int>
    let addedTokens: [Int: String]

    private static let excludedIDKeys = ["bos_token_id", "eos_token_id", "unk_token_id", "pad_token_id"]
    private static let excludedNameKeys = ["bos_token", "eos_token", "unk_token", "pad_token"]

    static func load(in directory: URL) throws(BasaltError) -> VocabAuditMetadata {
        let config = try readOptionalJSON(directory.appendingPathComponent("config.json"))
        let textConfig = config?["text_config"] as? [String: Any]
        let tieWordEmbeddings = (textConfig?["tie_word_embeddings"] as? Bool)
            ?? (config?["tie_word_embeddings"] as? Bool)
            ?? false

        var excludedIDs: Set<Int> = []
        collectTokenIDs(from: config, into: &excludedIDs)
        collectTokenIDs(from: textConfig, into: &excludedIDs)

        let tokConfig = try readOptionalJSON(directory.appendingPathComponent("tokenizer_config.json"))
        collectTokenIDs(from: tokConfig, into: &excludedIDs)
        let decoderTokens = parseAddedTokensDecoder(tokConfig)
        let specialNames = collectSpecialTokenNames(from: tokConfig)

        let tokenizer = try readOptionalJSON(directory.appendingPathComponent("tokenizer.json"))
        var addedTokens = parseAddedTokens(tokenizer)
        if addedTokens.isEmpty && !decoderTokens.isEmpty { addedTokens = decoderTokens }

        resolveSpecialNames(specialNames, addedTokens: addedTokens, decoderTokens: decoderTokens, tokenizer: tokenizer, into: &excludedIDs)
        return VocabAuditMetadata(tieWordEmbeddings: tieWordEmbeddings, excludedIDs: excludedIDs, addedTokens: addedTokens)
    }

    static func resolveBaseTokenNames(for ids: Set<Int>, in directory: URL) -> [Int: String] {
        guard !ids.isEmpty,
              let data = try? Data(contentsOf: directory.appendingPathComponent("tokenizer.json")),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let model = json["model"] as? [String: Any] else {
            return [:]
        }
        var found: [Int: String] = [:]
        if let vocab = model["vocab"] as? [String: Any] {
            for (token, rawID) in vocab {
                guard let id = strictInt(rawID), ids.contains(id) else { continue }
                found[id] = token
            }
        } else if let vocabList = model["vocab"] as? [[Any]] {
            for id in ids where id >= 0 && id < vocabList.count {
                if let token = vocabList[id].first as? String { found[id] = token }
            }
        }
        return found
    }

    static func readOptionalJSON(_ url: URL) throws(BasaltError) -> [String: Any]? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw .modelConfigurationInvalid(path: url.path, reason: "cannot read \(url.lastPathComponent)")
        }
        guard let json = (try? JSONSerialization.jsonObject(with: data, options: .json5Allowed)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: url.path, reason: "\(url.lastPathComponent) is not valid JSON")
        }
        return json
    }

    static func strictInt(_ value: Any?) -> Int? {
        guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
        let id = number.intValue
        return number.doubleValue == Double(id) ? id : nil
    }

    private static func collectTokenIDs(from dict: [String: Any]?, into target: inout Set<Int>) {
        guard let dict else { return }
        for key in excludedIDKeys {
            guard let raw = dict[key] else { continue }
            if let id = strictInt(raw) {
                target.insert(id)
            } else if let array = raw as? [Any] {
                for element in array {
                    if let id = strictInt(element) { target.insert(id) }
                }
            }
        }
    }

    private static func collectSpecialTokenNames(from dict: [String: Any]?) -> Set<String> {
        guard let dict else { return [] }
        var names: Set<String> = []
        for key in excludedNameKeys { extractTokenStrings(dict[key], into: &names) }
        return names
    }

    private static func extractTokenStrings(_ raw: Any?, into target: inout Set<String>) {
        if let string = raw as? String, !string.isEmpty {
            target.insert(string)
        } else if let obj = raw as? [String: Any], let content = obj["content"] as? String, !content.isEmpty {
            target.insert(content)
        } else if let array = raw as? [Any] {
            for element in array { extractTokenStrings(element, into: &target) }
        }
    }

    private static func parseAddedTokens(_ tokenizer: [String: Any]?) -> [Int: String] {
        guard let entries = tokenizer?["added_tokens"] as? [[String: Any]] else { return [:] }
        var result: [Int: String] = [:]
        for entry in entries {
            guard let id = strictInt(entry["id"]) else { continue }
            result[id] = (entry["content"] as? String) ?? ""
        }
        return result
    }

    private static func parseAddedTokensDecoder(_ tokConfig: [String: Any]?) -> [Int: String] {
        guard let decoder = tokConfig?["added_tokens_decoder"] as? [String: Any] else { return [:] }
        var result: [Int: String] = [:]
        for (rawID, rawValue) in decoder {
            guard let id = Int(rawID) else { continue }
            result[id] = (rawValue as? [String: Any])?["content"] as? String ?? ""
        }
        return result
    }

    private static func resolveSpecialNames(
        _ names: Set<String>,
        addedTokens: [Int: String],
        decoderTokens: [Int: String],
        tokenizer: [String: Any]?,
        into target: inout Set<Int>
    ) {
        guard !names.isEmpty else { return }
        for (id, token) in addedTokens where names.contains(token) { target.insert(id) }
        for (id, token) in decoderTokens where names.contains(token) { target.insert(id) }
        guard let model = tokenizer?["model"] as? [String: Any] else { return }
        if let vocab = model["vocab"] as? [String: Any] {
            for name in names {
                if let id = strictInt(vocab[name]) { target.insert(id) }
            }
        } else if let vocabList = model["vocab"] as? [[Any]] {
            for (index, item) in vocabList.enumerated() {
                if let token = item.first as? String, names.contains(token) { target.insert(index) }
            }
        }
    }
}
