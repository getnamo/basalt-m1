import Foundation

public enum DecontaminationError: Error, Sendable, Equatable, LocalizedError {
    case invalidConfig(String)
    case nonFiniteScore(String)
    case embeddingDimensionMismatch(expected: Int, actual: Int)
    case contaminationGateExceeded(contaminationPct: Double, maxPct: Double, contaminatedCount: Int, totalCandidates: Int)

    public var errorDescription: String? {
        switch self {
        case .invalidConfig(let reason): "Invalid decontamination configuration: \(reason)"
        case .nonFiniteScore(let context): "Non-finite decontamination score in \(context)"
        case .embeddingDimensionMismatch(let expected, let actual): "Embedding dimension mismatch: expected \(expected), got \(actual)"
        case .contaminationGateExceeded(let pct, let maxPct, let contaminated, let total):
            "Contamination gate failed: \(contaminated)/\(total) (\(pct)%) exceeds limit \(maxPct)%"
        }
    }
}

public struct DecontaminationConfig: Sendable, Codable, Equatable {
    public var minNgramSize: Int = 8
    public var targetNgramBytes: Int = 50
    public var minLetters: Int = 10
    public var templateExclusionThreshold: Int = 3
    public var minHashPermutations: Int = 128
    public var lshBands: Int = 16
    public var minHashShingleSize: Int = 5
    public var minHashSimilarityThreshold: Double = 0.8
    public var embeddingSimilarityThreshold: Double = 0.9
    public var maxContaminationPct: Double = 0.0

    public init(
        maxContaminationPct: Double = 0.0,
        minLetters: Int = 10,
        minHashSimilarityThreshold: Double = 0.8,
        embeddingSimilarityThreshold: Double = 0.9
    ) {
        self.maxContaminationPct = maxContaminationPct
        self.minLetters = minLetters
        self.minHashSimilarityThreshold = minHashSimilarityThreshold
        self.embeddingSimilarityThreshold = embeddingSimilarityThreshold
    }

    public func validate() throws(DecontaminationError) {
        guard minNgramSize >= 1, targetNgramBytes >= 1, minLetters >= 1 else {
            throw .invalidConfig("minNgramSize, targetNgramBytes, and minLetters must be >= 1")
        }
        guard templateExclusionThreshold >= 2 else {
            throw .invalidConfig("templateExclusionThreshold must be >= 2")
        }
        guard minHashPermutations >= 1, lshBands >= 1, minHashPermutations % lshBands == 0, minHashShingleSize >= 1 else {
            throw .invalidConfig("minHashPermutations must be divisible by lshBands and shingleSize >= 1")
        }
        guard minHashSimilarityThreshold.isFinite, minHashSimilarityThreshold > 0, minHashSimilarityThreshold <= 1,
              embeddingSimilarityThreshold.isFinite, embeddingSimilarityThreshold > 0, embeddingSimilarityThreshold <= 1 else {
            throw .invalidConfig("similarity thresholds must be finite in (0, 1]")
        }
        guard maxContaminationPct.isFinite, maxContaminationPct >= 0, maxContaminationPct <= 100 else {
            throw .invalidConfig("maxContaminationPct must be finite in [0, 100]")
        }
    }
}

public struct DecontaminationDocument: Sendable, Codable, Equatable {
    public let id: String
    public let text: String
    public init(id: String, text: String) { (self.id, self.text) = (id, text) }
}

public enum ContaminationMatchKind: String, Sendable, Codable, Equatable {
    case exactNgram = "exact_ngram"
    case minHashLSH = "minhash_lsh"
    case embeddingCosine = "embedding_cosine"
}

public struct ContaminationFinding: Sendable, Codable, Equatable {
    public let candidateIndex: Int
    public let candidateId: String
    public let benchmarkIndex: Int
    public let benchmarkId: String
    public let kind: ContaminationMatchKind
    public let score: Double
    public var ngramLength: Int?

    public init(
        candidateIndex: Int,
        candidateId: String,
        benchmarkIndex: Int,
        benchmarkId: String,
        kind: ContaminationMatchKind,
        score: Double
    ) {
        (self.candidateIndex, self.candidateId, self.benchmarkIndex, self.benchmarkId) = (candidateIndex, candidateId, benchmarkIndex, benchmarkId)
        (self.kind, self.score) = (kind, score)
    }
}

public struct DecontaminationReport: Sendable, Codable, Equatable {
    public let totalCandidates: Int
    public let totalBenchmarks: Int
    public let eligibleBenchmarks: Int
    public let excludedTemplateNgrams: Int
    public let contaminatedCandidateCount: Int
    public let contaminationPct: Double
    public let maxContaminationPct: Double
    public let passed: Bool
    public let findings: [ContaminationFinding]
    public let contaminatedCandidateIndices: [Int]
    public let cleanCandidateIndices: [Int]

    enum CodingKeys: String, CodingKey {
        case totalCandidates = "total_candidates", totalBenchmarks = "total_benchmarks", eligibleBenchmarks = "eligible_benchmarks"
        case excludedTemplateNgrams = "excluded_template_ngrams", contaminatedCandidateCount = "contaminated_candidate_count"
        case contaminationPct = "contamination_pct", maxContaminationPct = "max_contamination_pct", passed, findings
        case contaminatedCandidateIndices = "contaminated_candidate_indices", cleanCandidateIndices = "clean_candidate_indices"
    }
}

public struct DecontaminationIndex: Sendable, Equatable {
    public let config: DecontaminationConfig
    public let benchmarkIds: [String]
    public let eligibleBenchmarkCount: Int
    public let excludedTemplateNgramCount: Int
    let ngramBuckets: [Int: [UInt64: [Int]]]
    let minHashSignatures: [[UInt64]]
    let lshBuckets: [[UInt64: [Int]]]
    let benchmarkEmbeddings: [[Float]]?
}

public enum DecontaminationCore {
    public static func splitMix64(_ value: UInt64) -> UInt64 {
        var z = value &+ 0x9E37_79B9_7F4A_7C15
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    public static func adaptiveNgramSize(tokenCount: Int, byteCount: Int, minNgramSize: Int = 8, targetBytes: Int = 50) -> Int {
        guard tokenCount > 0, byteCount > 0 else { return max(1, minNgramSize) }
        return max(minNgramSize, Int(((Double(targetBytes) * Double(tokenCount)) / Double(byteCount)).rounded()))
    }

    public static func tokenize(_ text: String) -> (tokenHashes: [UInt64], letterCount: Int, byteCount: Int) {
        var tokenHashes: [UInt64] = []
        var letterCount = 0
        var current = ""
        for scalar in text.unicodeScalars {
            let isLetter = scalar.properties.isAlphabetic
            let isDigit = scalar.properties.numericType != nil
            if isLetter { letterCount += 1 }
            if isLetter || isDigit {
                current.append(contentsOf: String(scalar).lowercased())
            } else if !current.isEmpty {
                tokenHashes.append(hashToken(current))
                current.removeAll(keepingCapacity: true)
            }
        }
        if !current.isEmpty { tokenHashes.append(hashToken(current)) }
        return (tokenHashes, letterCount, text.utf8.count)
    }

    public static func hashToken(_ token: String) -> UInt64 {
        var h: UInt64 = 0xCBF2_9CE4_8422_2325
        for byte in token.utf8 {
            h ^= UInt64(byte)
            h &*= 0x0000_0100_0000_01B3
        }
        return splitMix64(h)
    }

    public static func hashNgram(_ hashes: ArraySlice<UInt64>) -> UInt64 {
        var acc = UInt64(hashes.count) &* 0x9E37_79B9_7F4A_7C15
        for tokenHash in hashes { acc = splitMix64(acc ^ tokenHash) }
        return acc
    }

    public static func minHashSignature(tokenHashes: [UInt64], shingleSize: Int, permutations: Int) -> [UInt64] {
        guard tokenHashes.count >= shingleSize, shingleSize >= 1, permutations >= 1 else { return [] }
        var shingles = Set<UInt64>()
        shingles.reserveCapacity(tokenHashes.count - shingleSize + 1)
        for i in 0 ... (tokenHashes.count - shingleSize) {
            shingles.insert(hashNgram(tokenHashes[i ..< (i + shingleSize)]))
        }
        return (0 ..< permutations).map { perm in
            let seed = splitMix64(UInt64(perm) &+ 0xD1B5_4A32_D192_ED03)
            return shingles.reduce(UInt64.max) { min($0, splitMix64($1 ^ seed)) }
        }
    }

    public static func bandHashes(signature: [UInt64], bands: Int) -> [UInt64] {
        guard !signature.isEmpty, bands > 0, signature.count % bands == 0 else { return [] }
        let rows = signature.count / bands
        return (0 ..< bands).map { band in
            let start = band * rows
            var acc = UInt64(band) &* 0x9E37_79B9_7F4A_7C15
            for r in start ..< (start + rows) { acc = splitMix64(acc ^ signature[r]) }
            return acc
        }
    }
}

public extension DecontaminationCore {
    static func buildIndex(
        benchmarks: [DecontaminationDocument],
        embeddings: [[Float]]? = nil,
        config: DecontaminationConfig = .init()
    ) throws(DecontaminationError) -> DecontaminationIndex {
        try config.validate()
        if let embeddings { try validateEmbeddings(embeddings, expectedCount: benchmarks.count, label: "benchmark") }
        var state = IndexBuildState(
            rawBuckets: [:],
            signatures: [[UInt64]](repeating: [], count: benchmarks.count),
            lshBuckets: [[UInt64: [Int]]](repeating: [:], count: config.lshBands)
        )
        var eligibleCount = 0
        for (idx, doc) in benchmarks.enumerated() {
            let tok = tokenize(doc.text)
            guard tok.letterCount >= config.minLetters else { continue }
            eligibleCount += 1
            let n = adaptiveNgramSize(tokenCount: tok.tokenHashes.count, byteCount: tok.byteCount, minNgramSize: config.minNgramSize, targetBytes: config.targetNgramBytes)
            indexBenchmarkItem(idx: idx, tokenHashes: tok.tokenHashes, ngramSize: n, config: config, state: &state)
        }
        let (filteredBuckets, excludedCount) = filterTemplateNgrams(rawBuckets: state.rawBuckets, threshold: config.templateExclusionThreshold)
        return DecontaminationIndex(
            config: config, benchmarkIds: benchmarks.map(\.id), eligibleBenchmarkCount: eligibleCount,
            excludedTemplateNgramCount: excludedCount, ngramBuckets: filteredBuckets,
            minHashSignatures: state.signatures, lshBuckets: state.lshBuckets, benchmarkEmbeddings: embeddings
        )
    }

    static func evaluate(
        candidates: [DecontaminationDocument],
        index: DecontaminationIndex,
        candidateEmbeddings: [[Float]]? = nil
    ) throws(DecontaminationError) -> DecontaminationReport {
        try index.config.validate()
        if let candidateEmbeddings { try validateEmbeddings(candidateEmbeddings, expectedCount: candidates.count, label: "candidate") }
        let sortedLengths = index.ngramBuckets.keys.sorted()
        var findings: [ContaminationFinding] = []
        for (cIdx, candidate) in candidates.enumerated() {
            let tok = tokenize(candidate.text)
            if tok.letterCount >= index.config.minLetters {
                findings.append(contentsOf: findNgramHits(candidateIndex: cIdx, candidateId: candidate.id, tokenHashes: tok.tokenHashes, sortedLengths: sortedLengths, index: index))
                findings.append(contentsOf: findMinHashHits(candidateIndex: cIdx, candidateId: candidate.id, tokenHashes: tok.tokenHashes, index: index))
            }
            if let candVecs = candidateEmbeddings, let benchVecs = index.benchmarkEmbeddings {
                findings.append(contentsOf: try findEmbeddingHits(candidateIndex: cIdx, candidateId: candidate.id, candidateVector: candVecs[cIdx], benchmarkVectors: benchVecs, index: index))
            }
        }
        return finalizeReport(candidates: candidates, index: index, findings: &findings)
    }

    static func enforceGate(
        candidates: [DecontaminationDocument],
        index: DecontaminationIndex,
        candidateEmbeddings: [[Float]]? = nil
    ) throws(DecontaminationError) -> DecontaminationReport {
        let report = try evaluate(candidates: candidates, index: index, candidateEmbeddings: candidateEmbeddings)
        guard report.passed else {
            throw .contaminationGateExceeded(
                contaminationPct: report.contaminationPct, maxPct: report.maxContaminationPct,
                contaminatedCount: report.contaminatedCandidateCount, totalCandidates: report.totalCandidates
            )
        }
        return report
    }

    static func evaluateWithEngine(
        candidates: [DecontaminationDocument],
        benchmarks: [DecontaminationDocument],
        engine: (any EmbeddingEngine)?,
        config: DecontaminationConfig = .init()
    ) async throws(BasaltError) -> DecontaminationReport {
        do throws(DecontaminationError) { try config.validate() } catch { throw .invalidRequestStructure(details: error.localizedDescription) }
        let benchVecs: [[Float]]? = if let engine, !candidates.isEmpty, !benchmarks.isEmpty { try await embedDocuments(benchmarks, engine: engine) } else { nil }
        let candVecs: [[Float]]? = if let engine, !candidates.isEmpty, !benchmarks.isEmpty { try await embedDocuments(candidates, engine: engine) } else { nil }
        do throws(DecontaminationError) {
            let index = try buildIndex(benchmarks: benchmarks, embeddings: benchVecs, config: config)
            return try evaluate(candidates: candidates, index: index, candidateEmbeddings: candVecs)
        } catch {
            throw .invalidRequestStructure(details: error.localizedDescription)
        }
    }
}

private extension DecontaminationCore {
    struct IndexBuildState {
        var rawBuckets: [Int: [UInt64: [Int]]]
        var signatures: [[UInt64]]
        var lshBuckets: [[UInt64: [Int]]]
    }

    static func indexBenchmarkItem(
        idx: Int,
        tokenHashes: [UInt64],
        ngramSize: Int,
        config: DecontaminationConfig,
        state: inout IndexBuildState
    ) {
        if tokenHashes.count >= ngramSize {
            var seenInItem = Set<UInt64>()
            for i in 0 ... (tokenHashes.count - ngramSize) {
                seenInItem.insert(hashNgram(tokenHashes[i ..< (i + ngramSize)]))
            }
            for h in seenInItem { state.rawBuckets[ngramSize, default: [:]][h, default: []].append(idx) }
        }
        let sig = minHashSignature(tokenHashes: tokenHashes, shingleSize: config.minHashShingleSize, permutations: config.minHashPermutations)
        state.signatures[idx] = sig
        for (bIdx, bHash) in bandHashes(signature: sig, bands: config.lshBands).enumerated() {
            state.lshBuckets[bIdx][bHash, default: []].append(idx)
        }
    }

    static func finalizeReport(
        candidates: [DecontaminationDocument],
        index: DecontaminationIndex,
        findings: inout [ContaminationFinding]
    ) -> DecontaminationReport {
        sortFindingsStrict(&findings)
        let contaminatedSet = Set(findings.map(\.candidateIndex))
        let contaminatedIndices = contaminatedSet.sorted()
        let cleanIndices = candidates.indices.filter { !contaminatedSet.contains($0) }
        let pct = candidates.isEmpty ? 0.0 : (Double(contaminatedIndices.count) / Double(candidates.count)) * 100.0
        let passed = !candidates.isEmpty && pct.isFinite && pct <= index.config.maxContaminationPct
        return DecontaminationReport(
            totalCandidates: candidates.count, totalBenchmarks: index.benchmarkIds.count,
            eligibleBenchmarks: index.eligibleBenchmarkCount, excludedTemplateNgrams: index.excludedTemplateNgramCount,
            contaminatedCandidateCount: contaminatedIndices.count, contaminationPct: pct,
            maxContaminationPct: index.config.maxContaminationPct, passed: passed, findings: findings,
            contaminatedCandidateIndices: contaminatedIndices, cleanCandidateIndices: cleanIndices
        )
    }

    static func embedDocuments(_ docs: [DecontaminationDocument], engine: any EmbeddingEngine) async throws(BasaltError) -> [[Float]] {
        let chunkSize = max(1, EmbeddingLimits.maxInputs)
        var vectors: [[Float]] = []
        vectors.reserveCapacity(docs.count)
        var offset = 0
        while offset < docs.count {
            let end = min(docs.count, offset + chunkSize)
            let batch = docs[offset ..< end].map { EmbeddingInput.text($0.text) }
            let embedded = try await engine.embed(batch, dimensions: nil, yieldingTo: nil)
            guard embedded.vectors.count == batch.count else {
                throw .inferenceError("embedding engine returned \(embedded.vectors.count) vectors for \(batch.count) inputs")
            }
            vectors.append(contentsOf: embedded.vectors)
            offset = end
        }
        return vectors
    }

    static func filterTemplateNgrams(rawBuckets: [Int: [UInt64: [Int]]], threshold: Int) -> (buckets: [Int: [UInt64: [Int]]], excludedCount: Int) {
        var filtered: [Int: [UInt64: [Int]]] = [:]
        var excluded = 0
        for (n, table) in rawBuckets {
            var kept: [UInt64: [Int]] = [:]
            for (hash, indices) in table {
                if indices.count >= threshold { excluded += 1 } else { kept[hash] = indices }
            }
            if !kept.isEmpty { filtered[n] = kept }
        }
        return (filtered, excluded)
    }

    static func validateEmbeddings(_ vectors: [[Float]], expectedCount: Int, label: String) throws(DecontaminationError) {
        guard vectors.count == expectedCount else { throw .invalidConfig("\(label) embedding count \(vectors.count) != document count \(expectedCount)") }
        for vec in vectors {
            guard !vec.isEmpty else { throw .invalidConfig("\(label) embedding vector cannot be empty") }
            guard vec.allSatisfy(\.isFinite) else { throw .nonFiniteScore("\(label) embedding vector") }
        }
    }
}

private extension DecontaminationCore {
    static func findNgramHits(candidateIndex: Int, candidateId: String, tokenHashes: [UInt64], sortedLengths: [Int], index: DecontaminationIndex) -> [ContaminationFinding] {
        var matchedBenchmarks = [Int: Int]()
        for n in sortedLengths where tokenHashes.count >= n {
            guard let table = index.ngramBuckets[n] else { continue }
            for i in 0 ... (tokenHashes.count - n) {
                if let benchIndices = table[hashNgram(tokenHashes[i ..< (i + n)])] {
                    for bIdx in benchIndices where matchedBenchmarks[bIdx] == nil { matchedBenchmarks[bIdx] = n }
                }
            }
        }
        return matchedBenchmarks.keys.sorted().map { bIdx in
            var finding = ContaminationFinding(
                candidateIndex: candidateIndex, candidateId: candidateId,
                benchmarkIndex: bIdx, benchmarkId: index.benchmarkIds[bIdx],
                kind: .exactNgram, score: 1.0
            )
            finding.ngramLength = matchedBenchmarks[bIdx]
            return finding
        }
    }

    static func findMinHashHits(candidateIndex: Int, candidateId: String, tokenHashes: [UInt64], index: DecontaminationIndex) -> [ContaminationFinding] {
        let sig = minHashSignature(tokenHashes: tokenHashes, shingleSize: index.config.minHashShingleSize, permutations: index.config.minHashPermutations)
        guard !sig.isEmpty else { return [] }
        let bHashes = bandHashes(signature: sig, bands: index.config.lshBands)
        var candidateBenchmarks = Set<Int>()
        for (bIdx, bHash) in bHashes.enumerated() {
            if let hits = index.lshBuckets[bIdx][bHash] { candidateBenchmarks.formUnion(hits) }
        }
        var out: [ContaminationFinding] = []
        for bIdx in candidateBenchmarks.sorted() {
            let benchSig = index.minHashSignatures[bIdx]
            guard benchSig.count == sig.count else { continue }
            var equalCount = 0
            for k in sig.indices where sig[k] == benchSig[k] { equalCount += 1 }
            let jaccard = Double(equalCount) / Double(sig.count)
            if jaccard.isFinite, jaccard >= index.config.minHashSimilarityThreshold {
                out.append(ContaminationFinding(
                    candidateIndex: candidateIndex, candidateId: candidateId,
                    benchmarkIndex: bIdx, benchmarkId: index.benchmarkIds[bIdx],
                    kind: .minHashLSH, score: jaccard
                ))
            }
        }
        return out
    }

    static func findEmbeddingHits(
        candidateIndex: Int,
        candidateId: String,
        candidateVector: [Float],
        benchmarkVectors: [[Float]],
        index: DecontaminationIndex
    ) throws(DecontaminationError) -> [ContaminationFinding] {
        var out: [ContaminationFinding] = []
        for (bIdx, benchVector) in benchmarkVectors.enumerated() {
            guard candidateVector.count == benchVector.count else {
                throw .embeddingDimensionMismatch(expected: benchVector.count, actual: candidateVector.count)
            }
            let cos = Double(EmbeddingMath.cosineSimilarity(candidateVector, benchVector))
            guard cos.isFinite else { throw .nonFiniteScore("cosineSimilarity(\(candidateId), \(index.benchmarkIds[bIdx]))") }
            if cos >= index.config.embeddingSimilarityThreshold {
                out.append(ContaminationFinding(
                    candidateIndex: candidateIndex, candidateId: candidateId,
                    benchmarkIndex: bIdx, benchmarkId: index.benchmarkIds[bIdx],
                    kind: .embeddingCosine, score: cos
                ))
            }
        }
        return out
    }

    static func sortFindingsStrict(_ findings: inout [ContaminationFinding]) {
        findings.sort { lhs, rhs in
            if lhs.score != rhs.score { return lhs.score > rhs.score }
            if lhs.candidateIndex != rhs.candidateIndex { return lhs.candidateIndex < rhs.candidateIndex }
            if lhs.benchmarkIndex != rhs.benchmarkIndex { return lhs.benchmarkIndex < rhs.benchmarkIndex }
            return lhs.kind.rawValue < rhs.kind.rawValue
        }
    }
}
