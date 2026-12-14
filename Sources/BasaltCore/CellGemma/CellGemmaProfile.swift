import Foundation

public enum GeneTokenSplitReason: String, Sendable, Codable, Equatable {
    case missingAtomicEntry = "missing_atomic_entry"
    case subwordSplit = "subword_split"
    case roundTripMismatch = "round_trip_mismatch"
    case idMismatch = "id_mismatch"
    case duplicateTokenId = "duplicate_token_id"
    case conflictingSources = "conflicting_sources"
    case insufficientGeneVocab = "insufficient_gene_vocab"
}

public struct GeneVocabEntry: Sendable, Codable, Equatable {
    public let id: Int
    public let content: String
    public let normalizedSymbol: String
    public let isSpecial: Bool
    public let fromAddedTokensJSON: Bool
    public let fromTokenizerJSON: Bool
}

public struct GeneTokenSplitFinding: Sendable, Codable, Equatable {
    public let symbol: String
    public let expectedId: Int?
    public let encodedIds: [Int]
    public let decodedText: String?
    public let reason: GeneTokenSplitReason
    public let detail: String
}

public struct GeneVocabularyAuditOptions: Sendable, Codable, Equatable {
    public var minimumGeneTokenCount: Int
    public var checkCellSentenceRoundTrip: Bool
    public var failClosed: Bool

    public init(
        minimumGeneTokenCount: Int = CellGemmaProfile.defaultMinimumGeneTokenCount,
        checkCellSentenceRoundTrip: Bool = true,
        failClosed: Bool = true
    ) {
        self.minimumGeneTokenCount = minimumGeneTokenCount
        self.checkCellSentenceRoundTrip = checkCellSentenceRoundTrip
        self.failClosed = failClosed
    }
}

public struct GeneVocabularySourceData: Sendable {
    public let tokenizerJSON: Data?
    public let addedTokensJSON: Data?
    public let tokenizerConfigJSON: Data?
    public let modelType: String?

    public init(
        tokenizerJSON: Data?,
        addedTokensJSON: Data?,
        tokenizerConfigJSON: Data? = nil,
        modelType: String? = "gemma4"
    ) {
        self.tokenizerJSON = tokenizerJSON
        self.addedTokensJSON = addedTokensJSON
        self.tokenizerConfigJSON = tokenizerConfigJSON
        self.modelType = modelType
    }
}

public struct GeneTokenizerRoundTrip: Sendable {
    public let encode: @Sendable (String) -> [Int]
    public let decode: @Sendable ([Int]) -> String

    public init(encode: @escaping @Sendable (String) -> [Int], decode: @escaping @Sendable ([Int]) -> String) {
        self.encode = encode
        self.decode = decode
    }
}

public struct GeneVocabularyAudit: Sendable, Codable, Equatable {
    public let modelId: String
    public let modelType: String?
    public let totalAddedTokenCount: Int
    public let detectedGeneTokenCount: Int
    public let minimumRequiredGeneCount: Int
    public let verifiedSymbols: [String]
    public let geneTokenIds: [String: Int]
    public let findings: [GeneTokenSplitFinding]

    public var passed: Bool {
        findings.isEmpty && detectedGeneTokenCount >= minimumRequiredGeneCount
    }

    public func assertZeroSplit() throws(BasaltError) {
        if let first = findings.first {
            throw .modelConfigurationInvalid(
                path: modelId,
                reason: "gene vocabulary integrity check failed (\(findings.count) finding(s)): \(first.reason.rawValue) on '\(first.symbol)' — \(first.detail)"
            )
        }
        guard detectedGeneTokenCount >= minimumRequiredGeneCount else {
            throw .modelConfigurationInvalid(
                path: modelId,
                reason: "gene vocabulary count \(detectedGeneTokenCount) is below required minimum \(minimumRequiredGeneCount)"
            )
        }
    }
}

public struct CellSentencePromptValidation: Sendable, Codable, Equatable {
    public let valid: Bool
    public let extractedGenes: [String]
    public let uniqueGeneCount: Int
    public let unknownGenes: [String]
    public let duplicateGenes: [String]
    public let issues: [String]
}

public struct CellGemmaProfile: ModelProfile, Sendable, Codable, Equatable {
    public static let modelId = "google/cellgemma-e4b"
    public static let supportedModelTypes: Set<String> = ["gemma4", "gemma4_text", "cellgemma", "cellgemma_e4b"]
    public static let defaultMinimumGeneTokenCount = 20_000
    public static let defaultContextWindow = 131_072
    public static let recommendedTargetSpec = "macaq:affine:4:64"
    public static let recommendedFootprintMinGB = 3.5
    public static let recommendedFootprintMaxGB = 4.5
    public static let canonicalGeneSymbols: [String] = [
        "TP53", "BRCA1", "GAPDH", "CD8A", "ACTB", "B2M", "MALAT1", "HLA-DRA",
        "MT-CO1", "PTPRC", "MS4A1", "CD3E", "FOXP3", "EGFR", "KRAS", "ERBB2",
    ]
    public static let recommendedSampling = SamplingDefaults(
        temperature: 0.2, topP: 0.95, topK: 40, repetitionPenalty: 1.0
    )

    public let name: String
    public let modelId: String
    public let minimumGeneTokenCount: Int
    public let minGenesPerSentence: Int
    public let maxGenesPerSentence: Int
    public let defaultMaxTokens: Int

    public init(
        name: String = "cellgemma",
        modelId: String = CellGemmaProfile.modelId,
        minimumGeneTokenCount: Int = CellGemmaProfile.defaultMinimumGeneTokenCount,
        minGenesPerSentence: Int = 1,
        maxGenesPerSentence: Int = 4096,
        defaultMaxTokens: Int = 4096
    ) {
        self.name = name
        self.modelId = modelId
        self.minimumGeneTokenCount = minimumGeneTokenCount
        self.minGenesPerSentence = minGenesPerSentence
        self.maxGenesPerSentence = maxGenesPerSentence
        self.defaultMaxTokens = defaultMaxTokens
    }

    public func templateContext(for reasoning: ReasoningPolicy) -> [String: any Sendable] {
        GemmaProfile().templateContext(for: reasoning)
    }

    public var thinkingMarkers: ThinkingMarkers { .none }
    public var defaultMinP: Float? { nil }

    public static func supports(modelType: String?) -> Bool {
        guard let raw = modelType?.lowercased(), !raw.isEmpty else { return false }
        return supportedModelTypes.contains(raw)
    }

    public static func matches(modelIdOrPath: String) -> Bool {
        modelIdOrPath.lowercased().contains("cellgemma")
    }
}

extension CellGemmaProfile {
    private static let allowedGeneScalars = CharacterSet(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.")
    private static let uppercaseScalars = CharacterSet(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    private static let lowercaseScalars = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyz")

    public static func normalizeGeneToken(_ token: String) -> String {
        var trimmed = token.trimmingCharacters(in: .whitespacesAndNewlines)
        while trimmed.hasPrefix("\u{2581}") { trimmed.removeFirst() }
        return trimmed
    }

    public static func looksLikeGeneSymbol(_ raw: String) -> Bool {
        let token = normalizeGeneToken(raw)
        guard (2 ... 24).contains(token.count), !token.hasPrefix("<"), !token.hasPrefix("[") else { return false }
        guard let first = token.unicodeScalars.first, uppercaseScalars.contains(first) else { return false }
        guard token.unicodeScalars.allSatisfy(allowedGeneScalars.contains) else { return false }
        let hasLower = token.unicodeScalars.contains(where: lowercaseScalars.contains)
        return !hasLower || token.contains("orf") || token.contains("as")
    }

    public static func extractGeneSymbols(from prompt: String, knownGenes: Set<String>? = nil) -> [String] {
        rawPayloadTokens(from: prompt).filter { knownGenes?.contains($0) ?? looksLikeGeneSymbol($0) }
    }

    public func validateCellSentence(
        _ prompt: String,
        knownGenes: Set<String>? = nil,
        allowDuplicates: Bool = false
    ) -> CellSentencePromptValidation {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return CellSentencePromptValidation(
                valid: false, extractedGenes: [], uniqueGeneCount: 0,
                unknownGenes: [], duplicateGenes: [], issues: ["cell-sentence prompt is empty"]
            )
        }
        var (extracted, unknown, duplicates) = ([String](), [String](), [String]())
        var seen: Set<String> = []
        for token in Self.rawPayloadTokens(from: trimmed) {
            if knownGenes?.contains(token) ?? Self.looksLikeGeneSymbol(token) {
                extracted.append(token)
                if !seen.insert(token).inserted { duplicates.append(token) }
            } else {
                unknown.append(token)
            }
        }
        let issues = buildCellSentenceIssues(
            extractedCount: extracted.count, unknown: unknown,
            duplicates: duplicates, allowDuplicates: allowDuplicates
        )
        return CellSentencePromptValidation(
            valid: issues.isEmpty, extractedGenes: extracted, uniqueGeneCount: seen.count,
            unknownGenes: unknown, duplicateGenes: duplicates, issues: issues
        )
    }

    public func requireValidCellSentence(
        _ prompt: String,
        knownGenes: Set<String>? = nil,
        allowDuplicates: Bool = false
    ) throws(BasaltError) -> CellSentencePromptValidation {
        let report = validateCellSentence(prompt, knownGenes: knownGenes, allowDuplicates: allowDuplicates)
        guard report.valid else {
            throw .invalidRequestStructure(details: "cell-sentence prompt invalid: \(report.issues.joined(separator: "; "))")
        }
        return report
    }

    private func buildCellSentenceIssues(
        extractedCount: Int, unknown: [String], duplicates: [String], allowDuplicates: Bool
    ) -> [String] {
        var issues: [String] = []
        if extractedCount < minGenesPerSentence {
            issues.append("expected at least \(minGenesPerSentence) gene symbol(s), found \(extractedCount)")
        }
        if extractedCount > maxGenesPerSentence {
            issues.append("gene count \(extractedCount) exceeds max \(maxGenesPerSentence)")
        }
        if !unknown.isEmpty {
            issues.append("unrecognized or split gene token(s): \(unknown.prefix(5).joined(separator: ", "))")
        }
        if !allowDuplicates && !duplicates.isEmpty {
            issues.append("duplicate gene symbol(s) in ranked cell sentence: \(duplicates.prefix(5).joined(separator: ", "))")
        }
        return issues
    }

    private static func rawPayloadTokens(from text: String) -> [String] {
        let payload = stripPromptHeader(text)
        let separators = CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: ",;|"))
        return payload.components(separatedBy: separators).compactMap { raw in
            let cleaned = raw.trimmingCharacters(in: CharacterSet(charactersIn: ".:"))
            return cleaned.isEmpty ? nil : cleaned
        }
    }

    private static func stripPromptHeader(_ prompt: String) -> String {
        guard let colon = prompt.firstIndex(of: ":") else { return prompt }
        let prefix = prompt[..<colon].trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let headers = ["cell sentence", "cell_sentence", "genes", "ranked genes", "cell"]
        return headers.contains(prefix) ? String(prompt[prompt.index(after: colon)...]) : prompt
    }
}

extension CellGemmaProfile {
    public func auditVocabulary(
        at directory: URL,
        probeGenes: [String] = CellGemmaProfile.canonicalGeneSymbols,
        options: GeneVocabularyAuditOptions = GeneVocabularyAuditOptions(),
        roundTrip: GeneTokenizerRoundTrip? = nil
    ) throws(BasaltError) -> GeneVocabularyAudit {
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: directory.path, isDirectory: &isDir), isDir.boolValue else {
            throw .modelNotFound(identifier: directory.path)
        }
        let configURL = directory.appendingPathComponent("config.json")
        let configJSON = try readOptionalJSONDict(configURL)
        let modelType = (configJSON?["model_type"] as? String)
            ?? ((configJSON?["text_config"] as? [String: Any])?["model_type"] as? String)
        if let modelType, !Self.supports(modelType: modelType) {
            throw .modelConfigurationInvalid(
                path: configURL.path,
                reason: "unsupported model_type '\(modelType)' for CellGemma (expected gemma4 or gemma4_text)"
            )
        }
        let source = GeneVocabularySourceData(
            tokenizerJSON: try readOptionalData(directory.appendingPathComponent("tokenizer.json")),
            addedTokensJSON: try readOptionalData(directory.appendingPathComponent("added_tokens.json")),
            tokenizerConfigJSON: try readOptionalData(directory.appendingPathComponent("tokenizer_config.json")),
            modelType: modelType
        )
        return try auditVocabulary(source: source, probeGenes: probeGenes, options: options, roundTrip: roundTrip)
    }

    public func auditVocabulary(
        source: GeneVocabularySourceData,
        probeGenes: [String] = CellGemmaProfile.canonicalGeneSymbols,
        options: GeneVocabularyAuditOptions = GeneVocabularyAuditOptions(),
        roundTrip: GeneTokenizerRoundTrip? = nil
    ) throws(BasaltError) -> GeneVocabularyAudit {
        let parsed = try GeneVocabularyParser.parse(source: source)
        let effectiveRoundTrip = roundTrip ?? GeneVocabularyParser.makeDeterministicRoundTrip(from: parsed)
        var findings = parsed.conflictFindings
        var geneTokenIds: [String: Int] = [:]
        for entry in parsed.entries where !entry.isSpecial && Self.looksLikeGeneSymbol(entry.normalizedSymbol) {
            geneTokenIds[entry.normalizedSymbol] = entry.id
        }
        let probeResult = probeGeneSymbols(
            probeGenes, parsed: parsed, roundTrip: effectiveRoundTrip,
            checkSentence: options.checkCellSentenceRoundTrip
        )
        findings.append(contentsOf: probeResult.findings)
        let detectedCount = geneTokenIds.count
        if detectedCount < options.minimumGeneTokenCount {
            findings.append(GeneTokenSplitFinding(
                symbol: "*", expectedId: nil, encodedIds: [], decodedText: nil,
                reason: .insufficientGeneVocab,
                detail: "detected \(detectedCount) atomic gene tokens, below minimum \(options.minimumGeneTokenCount)"
            ))
        }
        let audit = GeneVocabularyAudit(
            modelId: modelId, modelType: source.modelType,
            totalAddedTokenCount: parsed.entries.count,
            detectedGeneTokenCount: detectedCount,
            minimumRequiredGeneCount: options.minimumGeneTokenCount,
            verifiedSymbols: probeResult.verified, geneTokenIds: geneTokenIds, findings: findings
        )
        if options.failClosed { try audit.assertZeroSplit() }
        return audit
    }
}

extension CellGemmaProfile {
    private func probeGeneSymbols(
        _ probeGenes: [String], parsed: GeneVocabularyParser.ParsedVocab,
        roundTrip: GeneTokenizerRoundTrip, checkSentence: Bool
    ) -> (verified: [String], findings: [GeneTokenSplitFinding]) {
        var (verified, findings) = ([String](), [GeneTokenSplitFinding]())
        for symbol in probeGenes {
            if let finding = verifySingleGeneSymbol(symbol, parsed: parsed, roundTrip: roundTrip) {
                findings.append(finding)
            } else {
                verified.append(symbol)
            }
        }
        if checkSentence, probeGenes.count >= 2,
           let sentenceFinding = verifyCellSentenceRoundTrip(probeGenes, parsed: parsed, roundTrip: roundTrip) {
            findings.append(sentenceFinding)
        }
        return (verified, findings)
    }

    private func verifySingleGeneSymbol(
        _ symbol: String, parsed: GeneVocabularyParser.ParsedVocab, roundTrip: GeneTokenizerRoundTrip
    ) -> GeneTokenSplitFinding? {
        let expectedId = parsed.atomicIdsBySymbol[symbol]
        let ids = roundTrip.encode(symbol)
        let decoded = ids.isEmpty ? nil : roundTrip.decode(ids)
        guard let expectedId else {
            let reason: GeneTokenSplitReason = ids.count > 1 ? .subwordSplit : .missingAtomicEntry
            return GeneTokenSplitFinding(
                symbol: symbol, expectedId: nil, encodedIds: ids, decodedText: decoded,
                reason: reason, detail: "gene symbol '\(symbol)' lacks an atomic vocab entry (encoded into \(ids.count) token(s))"
            )
        }
        if ids.count != 1 {
            return GeneTokenSplitFinding(
                symbol: symbol, expectedId: expectedId, encodedIds: ids, decodedText: decoded,
                reason: .subwordSplit, detail: "gene symbol '\(symbol)' split into \(ids.count) subword tokens \(ids)"
            )
        }
        if ids[0] != expectedId {
            return GeneTokenSplitFinding(
                symbol: symbol, expectedId: expectedId, encodedIds: ids, decodedText: decoded,
                reason: .idMismatch, detail: "expected atomic token id \(expectedId) for '\(symbol)', got \(ids[0])"
            )
        }
        let cleaned = decoded.map(Self.normalizeGeneToken) ?? ""
        if cleaned != symbol {
            return GeneTokenSplitFinding(
                symbol: symbol, expectedId: expectedId, encodedIds: ids, decodedText: decoded,
                reason: .roundTripMismatch, detail: "round-trip decode for '\(symbol)' produced '\(cleaned)'"
            )
        }
        return nil
    }

    private func verifyCellSentenceRoundTrip(
        _ probeGenes: [String], parsed: GeneVocabularyParser.ParsedVocab, roundTrip: GeneTokenizerRoundTrip
    ) -> GeneTokenSplitFinding? {
        let sentence = probeGenes.joined(separator: " ")
        let ids = roundTrip.encode(sentence)
        let decoded = roundTrip.decode(ids)
        let idSet = Set(ids)
        for gene in probeGenes {
            guard let expectedId = parsed.atomicIdsBySymbol[gene], !idSet.contains(expectedId) else { continue }
            return GeneTokenSplitFinding(
                symbol: gene, expectedId: expectedId, encodedIds: ids, decodedText: decoded,
                reason: .subwordSplit, detail: "cell-sentence round-trip split '\(gene)' (missing atomic id \(expectedId))"
            )
        }
        return nil
    }

    private func readOptionalData(_ url: URL) throws(BasaltError) -> Data? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        do { return try Data(contentsOf: url) }
        catch { throw .modelConfigurationInvalid(path: url.path, reason: "cannot read \(url.lastPathComponent): \(error.localizedDescription)") }
    }

    private func readOptionalJSONDict(_ url: URL) throws(BasaltError) -> [String: Any]? {
        guard let data = try readOptionalData(url) else { return nil }
        guard let json = (try? JSONSerialization.jsonObject(with: data, options: .json5Allowed)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: url.path, reason: "\(url.lastPathComponent) is not valid JSON")
        }
        return json
    }
}

private enum GeneVocabularyParser {
    struct ParsedVocab {
        let entries: [GeneVocabEntry]
        let atomicIdsBySymbol: [String: Int]
        let baseVocabByToken: [String: Int]
        let idToToken: [Int: String]
        let conflictFindings: [GeneTokenSplitFinding]
    }

    typealias RawEntry = (id: Int, special: Bool, fromFile: Bool, fromTok: Bool)

    static func parse(source: GeneVocabularySourceData) throws(BasaltError) -> ParsedVocab {
        let tokObj = try parseJSONObject(source.tokenizerJSON, label: "tokenizer.json")
        let tokAdded = parseAddedArray(tokObj?["added_tokens"])
        let baseVocab = parseBaseVocab(tokObj?["model"])
        let addedFromFile = try parseAddedTokensFile(source.addedTokensJSON)
        let tokCfgObj = try parseJSONObject(source.tokenizerConfigJSON, label: "tokenizer_config.json")
        let cfgDecoder = parseAddedDecoder(tokCfgObj?["added_tokens_decoder"])

        var combined: [String: RawEntry] = [:]
        var conflicts: [GeneTokenSplitFinding] = []
        for item in tokAdded { combined[item.content] = (item.id, item.special, false, true) }
        mergeAddedTokensFile(addedFromFile, into: &combined, conflicts: &conflicts)
        for item in cfgDecoder where combined[item.content] == nil {
            combined[item.content] = (item.id, item.special, false, false)
        }
        let built = buildEntriesAndMaps(combined: combined, baseVocab: baseVocab)
        conflicts.append(contentsOf: built.duplicateFindings)
        return ParsedVocab(
            entries: built.entries, atomicIdsBySymbol: built.atomicIds,
            baseVocabByToken: baseVocab, idToToken: built.idToToken, conflictFindings: conflicts
        )
    }

    private static func mergeAddedTokensFile(
        _ addedFromFile: [String: Int], into combined: inout [String: RawEntry], conflicts: inout [GeneTokenSplitFinding]
    ) {
        for (content, id) in addedFromFile {
            if let existing = combined[content], existing.id != id {
                conflicts.append(GeneTokenSplitFinding(
                    symbol: CellGemmaProfile.normalizeGeneToken(content),
                    expectedId: existing.id, encodedIds: [id], decodedText: content, reason: .conflictingSources,
                    detail: "added_tokens.json maps '\(content)' to \(id) while tokenizer.json maps it to \(existing.id)"
                ))
            } else {
                let prev = combined[content]
                combined[content] = (id, prev?.special ?? false, true, prev?.fromTok ?? false)
            }
        }
    }

    static func makeDeterministicRoundTrip(from parsed: ParsedVocab) -> GeneTokenizerRoundTrip {
        var allTokens = parsed.baseVocabByToken
        for entry in parsed.entries { allTokens[entry.content] = entry.id }
        let maxLen = allTokens.keys.map(\.count).max() ?? 1
        let idToToken = parsed.idToToken
        let tokenMap = allTokens
        return GeneTokenizerRoundTrip(
            encode: { greedyEncode($0, tokenMap: tokenMap, maxTokenLen: maxLen) },
            decode: { $0.compactMap { idToToken[$0] }.joined() }
        )
    }

    private static func greedyEncode(_ text: String, tokenMap: [String: Int], maxTokenLen: Int) -> [Int] {
        var (ids, idx) = ([Int](), text.startIndex)
        while idx < text.endIndex {
            if text[idx].isWhitespace {
                if let sp = tokenMap[" "] ?? tokenMap["\u{2581}"] { ids.append(sp) }
                idx = text.index(after: idx)
                continue
            }
            let remaining = text.distance(from: idx, to: text.endIndex)
            var len = min(maxTokenLen, remaining)
            var matched: (id: Int, end: String.Index)?
            while len >= 1 {
                let end = text.index(idx, offsetBy: len)
                if let id = tokenMap[String(text[idx ..< end])] { matched = (id, end); break }
                len -= 1
            }
            if let hit = matched { ids.append(hit.id); idx = hit.end }
            else { idx = text.index(after: idx) }
        }
        return ids
    }

    private static func buildEntriesAndMaps(
        combined: [String: RawEntry], baseVocab: [String: Int]
    ) -> (entries: [GeneVocabEntry], atomicIds: [String: Int], idToToken: [Int: String], duplicateFindings: [GeneTokenSplitFinding]) {
        var (entries, atomicIds, idToToken, duplicates) = ([GeneVocabEntry](), [String: Int](), [Int: String](), [GeneTokenSplitFinding]())
        for (tok, id) in baseVocab {
            idToToken[id] = tok
            let norm = CellGemmaProfile.normalizeGeneToken(tok)
            if CellGemmaProfile.looksLikeGeneSymbol(norm) { atomicIds[norm] = id }
        }
        for (content, info) in combined.sorted(by: { $0.value.id < $1.value.id }) {
            let norm = CellGemmaProfile.normalizeGeneToken(content)
            if let existingTok = idToToken[info.id], existingTok != content {
                duplicates.append(GeneTokenSplitFinding(
                    symbol: norm, expectedId: info.id, encodedIds: [info.id], decodedText: existingTok,
                    reason: .duplicateTokenId, detail: "token id \(info.id) shared by '\(existingTok)' and '\(content)'"
                ))
            }
            idToToken[info.id] = content
            if !info.special { atomicIds[norm] = info.id }
            entries.append(GeneVocabEntry(
                id: info.id, content: content, normalizedSymbol: norm,
                isSpecial: info.special, fromAddedTokensJSON: info.fromFile, fromTokenizerJSON: info.fromTok
            ))
        }
        return (entries, atomicIds, idToToken, duplicates)
    }

    private static func parseJSONObject(_ data: Data?, label: String) throws(BasaltError) -> [String: Any]? {
        guard let data else { return nil }
        guard let obj = (try? JSONSerialization.jsonObject(with: data, options: .json5Allowed)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: label, reason: "\(label) is not valid JSON")
        }
        return obj
    }

    private static func parseAddedArray(_ raw: Any?) -> [(id: Int, content: String, special: Bool)] {
        (raw as? [[String: Any]] ?? []).compactMap { item in
            guard let id = strictInt(item["id"]), let content = item["content"] as? String else { return nil }
            return (id, content, (item["special"] as? Bool) ?? false)
        }
    }

    private static func parseAddedTokensFile(_ data: Data?) throws(BasaltError) -> [String: Int] {
        guard let data else { return [:] }
        guard let raw = try? JSONSerialization.jsonObject(with: data, options: .json5Allowed) else {
            throw .modelConfigurationInvalid(path: "added_tokens.json", reason: "added_tokens.json is not valid JSON")
        }
        if let dict = raw as? [String: Any] {
            return dict.reduce(into: [:]) { acc, pair in if let id = strictInt(pair.value) { acc[pair.key] = id } }
        }
        return parseAddedArray(raw).reduce(into: [:]) { acc, item in acc[item.content] = item.id }
    }

    private static func parseAddedDecoder(_ raw: Any?) -> [(id: Int, content: String, special: Bool)] {
        (raw as? [String: Any] ?? [:]).compactMap { key, val in
            guard let id = Int(key), let obj = val as? [String: Any], let content = obj["content"] as? String else { return nil }
            return (id, content, (obj["special"] as? Bool) ?? false)
        }
    }

    private static func parseBaseVocab(_ rawModel: Any?) -> [String: Int] {
        guard let model = rawModel as? [String: Any] else { return [:] }
        if let dict = model["vocab"] as? [String: Any] {
            return dict.reduce(into: [:]) { acc, pair in if let id = strictInt(pair.value) { acc[pair.key] = id } }
        }
        if let list = model["vocab"] as? [[Any]] {
            return list.enumerated().reduce(into: [:]) { acc, pair in
                if let token = pair.element.first as? String { acc[token] = pair.offset }
            }
        }
        return [:]
    }

    private static func strictInt(_ value: Any?) -> Int? {
        guard let num = value as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() else { return nil }
        let i = num.intValue
        return num.doubleValue == Double(i) ? i : nil
    }
}
