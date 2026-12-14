import Foundation

public enum VocabTokenRef: Sendable, Equatable, Hashable, Codable {
    case id(Int)
    case token(String)

    public var label: String {
        switch self {
        case .id(let value): "#\(value)"
        case .token(let name): name
        }
    }
}

public struct VocabAnchorWeight: Sendable, Equatable, Codable {
    public let ref: VocabTokenRef
    public let weight: Double

    public init(ref: VocabTokenRef, weight: Double = 1.0) {
        self.ref = ref
        self.weight = weight
    }
}

public struct VocabHealTarget: Sendable, Equatable, Codable {
    public let target: VocabTokenRef
    public let anchors: [VocabAnchorWeight]

    public init(target: VocabTokenRef, anchors: [VocabAnchorWeight]) {
        self.target = target
        self.anchors = anchors
    }
}

public struct VocabRenameEntry: Sendable, Equatable, Codable {
    public let from: VocabTokenRef
    public let to: String

    public init(from: VocabTokenRef, to: String) {
        self.from = from
        self.to = to
    }
}

public struct VocabHealSpec: Sendable, Equatable, Codable {
    public let targets: [VocabHealTarget]
    public let renames: [VocabRenameEntry]

    public init(targets: [VocabHealTarget] = [], renames: [VocabRenameEntry] = []) {
        self.targets = targets
        self.renames = renames
    }
}

public struct VocabHealOptions: Sendable, Equatable, Codable {
    public static let defaultEpsilon = 0.15
    public static let defaultSeed: UInt64 = 42
    public static let defaultMaxPairwiseCos = 0.85

    public let epsilon: Double
    public let seed: UInt64

    public init(epsilon: Double = defaultEpsilon, seed: UInt64 = defaultSeed) {
        self.epsilon = epsilon
        self.seed = seed
    }

    public func validate() throws(BasaltError) {
        guard epsilon.isFinite, epsilon > 0, epsilon < 1 else {
            throw .invalidRequestStructure(details: "epsilon must be a finite number strictly inside (0, 1)")
        }
    }
}

public struct VocabHealedRow: Codable, Sendable, Equatable {
    public let table: VocabAuditTable
    public let tokenId: Int
    public let token: String?
    public let renamedFrom: String?
    public let anchorTokenIds: [Int]
    public let normBefore: Double
    public let normAfter: Double
    public let maxPairwiseCos: Double
    public let effectiveEpsilon: Double
}

public struct VocabHealReport: Codable, Sendable, Equatable {
    public let sourceDir: String
    public let outputDir: String
    public let tied: Bool
    public let healedCount: Int
    public let renamedCount: Int
    public let epsilon: Double
    public let embedNormMean: Double
    public let headNormMean: Double?
    public let rows: [VocabHealedRow]
}

public enum VocabHealCore {
    public static func heal(
        sourceDirectory: URL,
        outputDirectory: URL,
        spec: VocabHealSpec,
        options: VocabHealOptions = VocabHealOptions()
    ) throws(BasaltError) -> VocabHealReport {
        try options.validate()
        try validateDirectories(source: sourceDirectory, output: outputDirectory)
        guard !spec.targets.isEmpty || !spec.renames.isEmpty else {
            throw .invalidRequestStructure(details: "heal spec must define at least one anchor target or rename entry")
        }

        let metadata = try VocabAuditMetadata.load(in: sourceDirectory)
        let located = try VocabHealSafetensorsIO.locate(in: sourceDirectory)
        let tied = metadata.tieWordEmbeddings || located.head == nil
        let vocabSize = located.embed.rows
        let resolved = try VocabTokenResolver.resolve(spec: spec, in: sourceDirectory, vocabSize: vocabSize)

        var shardCache: [URL: Data] = [:]
        var patches: [VocabShardPatch] = []
        let embedOutcome = try healTable(
            table: .embed, location: located.embed, metadata: metadata,
            targets: resolved.targets, options: options, shardCache: &shardCache
        )
        patches += embedOutcome.patches
        var rows = embedOutcome.rows
        var headNormMean: Double?

        if !tied, let headLocation = located.head {
            let headOutcome = try healTable(
                table: .head, location: headLocation, metadata: metadata,
                targets: resolved.targets, options: options, shardCache: &shardCache
            )
            patches += headOutcome.patches
            rows += headOutcome.rows
            headNormMean = headOutcome.normMean
        }

        try VocabHealSafetensorsIO.writeOutputPack(
            source: sourceDirectory, output: outputDirectory,
            patches: patches, renames: resolved.renames
        )

        return VocabHealReport(
            sourceDir: sourceDirectory.path,
            outputDir: outputDirectory.path,
            tied: tied,
            healedCount: resolved.targets.count,
            renamedCount: resolved.renames.count,
            epsilon: options.epsilon,
            embedNormMean: embedOutcome.normMean,
            headNormMean: headNormMean,
            rows: rows
        )
    }

    private static func validateDirectories(source: URL, output: URL) throws(BasaltError) {
        try VocabPackWriter.validateDirectories(source: source, output: output)
    }

    private static func healTable(
        table: VocabAuditTable,
        location: VocabHealTableLocation,
        metadata: VocabAuditMetadata,
        targets: [VocabResolvedTarget],
        options: VocabHealOptions,
        shardCache: inout [URL: Data]
    ) throws(BasaltError) -> (normMean: Double, rows: [VocabHealedRow], patches: [VocabShardPatch]) {
        let scan = try VocabHealSafetensorsIO.scanNorms(location: location, shardCache: &shardCache)
        let excluded = Set(metadata.excludedIDs.filter { $0 >= 0 && $0 < location.rows })
        let added = Set(metadata.addedTokens.keys.filter { $0 >= 0 && $0 < location.rows })
        let baseline = VocabAuditCore.baselineNorms(norms: scan.norms, finite: scan.finite, excluded: excluded, added: added)
        let mu = baseline.isEmpty ? 0.0 : baseline.reduce(0.0, +) / Double(baseline.count)
        guard mu > 0, mu.isFinite else {
            throw .modelConfigurationInvalid(path: location.name, reason: "live text row norm mean is zero or non-finite")
        }

        var anchorRows: [Int: [Float]] = [:]
        for target in targets {
            guard target.tokenId < location.rows else {
                throw .invalidRequestStructure(details: "target token id \(target.tokenId) out of bounds for '\(location.name)' (\(location.rows) rows)")
            }
            for anchor in target.anchors where anchorRows[anchor.id] == nil {
                guard anchor.id < location.rows else {
                    throw .invalidRequestStructure(details: "anchor token id \(anchor.id) out of bounds for '\(location.name)'")
                }
                anchorRows[anchor.id] = try VocabHealSafetensorsIO.decodeRow(location: location, row: anchor.id, shardCache: &shardCache)
            }
        }

        let salt: UInt64 = table == .embed ? 0 : 0x5EED_4EAD_0000_0981
        let computed = try VocabHealMath.computeHealedRows(
            targets: targets, mu: mu, cols: location.cols,
            anchorRows: anchorRows, options: options, salt: salt
        )
        return encodeAndSummarize(
            table: table, location: location, targets: targets,
            computed: computed, normsBefore: scan.norms, normMean: mu
        )
    }

    private static func encodeAndSummarize(
        table: VocabAuditTable,
        location: VocabHealTableLocation,
        targets: [VocabResolvedTarget],
        computed: [VocabComputedRow],
        normsBefore: [Double],
        normMean: Double
    ) -> (normMean: Double, rows: [VocabHealedRow], patches: [VocabShardPatch]) {
        var patches: [VocabShardPatch] = []
        var decodedRows: [[Float]] = []
        decodedRows.reserveCapacity(targets.count)
        for index in 0 ..< targets.count {
            let encoded = VocabHealSafetensorsIO.encodeRowPatches(
                location: location, row: targets[index].tokenId, values: computed[index].values
            )
            patches += encoded.patches
            decodedRows.append(encoded.decodedBack)
        }
        let maxPairwise = VocabHealMath.pairwiseMaxCos(decodedRows)
        var summaries: [VocabHealedRow] = []
        summaries.reserveCapacity(targets.count)
        for index in 0 ..< targets.count {
            let target = targets[index]
            let afterNorm = VocabHealMath.l2Norm(decodedRows[index])
            summaries.append(VocabHealedRow(
                table: table,
                tokenId: target.tokenId,
                token: target.token,
                renamedFrom: target.renamedFrom,
                anchorTokenIds: target.anchors.map(\.id),
                normBefore: normsBefore[target.tokenId],
                normAfter: afterNorm,
                maxPairwiseCos: maxPairwise[index],
                effectiveEpsilon: computed[index].effectiveEpsilon
            ))
        }
        return (normMean, summaries, patches)
    }
}

struct VocabResolvedRename: Sendable {
    let tokenId: Int
    let oldName: String?
    let newName: String
}

struct VocabResolvedTarget: Sendable {
    let tokenId: Int
    let token: String?
    let renamedFrom: String?
    let anchors: [(id: Int, weight: Double)]
}

struct VocabComputedRow: Sendable {
    let values: [Float]
    let effectiveEpsilon: Double
}

private enum VocabHealMath {
    static func computeHealedRows(
        targets: [VocabResolvedTarget],
        mu: Double,
        cols: Int,
        anchorRows: [Int: [Float]],
        options: VocabHealOptions,
        salt: UInt64
    ) throws(BasaltError) -> [VocabComputedRow] {
        var healedUnits: [[Double]] = []
        var healedBasis: [[Double]] = []
        var results: [VocabComputedRow] = []
        results.reserveCapacity(targets.count)

        for (index, target) in targets.enumerated() {
            let eHat = try anchorCentroidUnit(target: target, cols: cols, anchorRows: anchorRows)
            let seed = options.seed ^ salt ^ (UInt64(target.tokenId) &* 0x9E37_79B9_7F4A_7C15) ^ UInt64(index &+ 1)
            let q = orthogonalPerturbation(cols: cols, eHat: eHat, basis: healedBasis, seed: seed)
            let eps = effectiveEpsilon(base: options.epsilon, eHat: eHat, healedUnits: healedUnits)
            let alpha = (1.0 - eps * eps).squareRoot()

            var unit = [Double](repeating: 0, count: cols)
            var floats = [Float](repeating: 0, count: cols)
            for j in 0 ..< cols {
                let u = alpha * eHat[j] + eps * q[j]
                unit[j] = u
                floats[j] = Float(mu * u)
            }
            healedUnits.append(unit)
            appendToBasis(unit, basis: &healedBasis)
            results.append(VocabComputedRow(values: floats, effectiveEpsilon: eps))
        }
        return results
    }

    private static func anchorCentroidUnit(
        target: VocabResolvedTarget,
        cols: Int,
        anchorRows: [Int: [Float]]
    ) throws(BasaltError) -> [Double] {
        var sum = [Double](repeating: 0, count: cols)
        for anchor in target.anchors {
            guard let row = anchorRows[anchor.id] else { continue }
            for j in 0 ..< cols { sum[j] += anchor.weight * Double(row[j]) }
        }
        let norm = l2NormDouble(sum)
        guard norm > 0, norm.isFinite else {
            throw .modelConfigurationInvalid(
                path: target.token ?? "#\(target.tokenId)",
                reason: "anchor centroid for token \(target.token ?? "#\(target.tokenId)") has zero or non-finite norm"
            )
        }
        let inv = 1.0 / norm
        for j in 0 ..< cols { sum[j] *= inv }
        return sum
    }

    private static func orthogonalPerturbation(
        cols: Int,
        eHat: [Double],
        basis: [[Double]],
        seed: UInt64
    ) -> [Double] {
        var rng = SplitMix64(seed: seed)
        for attempt in 0 ..< 4 {
            var v = sampleDirection(cols: cols, rng: &rng)
            let activeBasis = attempt < 2 ? basis : []
            for _ in 0 ..< 2 {
                subtractProjection(&v, onto: eHat)
                for b in activeBasis { subtractProjection(&v, onto: b) }
            }
            let norm = l2NormDouble(v)
            if norm > 1e-6 {
                let inv = 1.0 / norm
                for j in 0 ..< cols { v[j] *= inv }
                return v
            }
        }
        return fallbackUnit(cols: cols, eHat: eHat)
    }

    private static func sampleDirection(cols: Int, rng: inout SplitMix64) -> [Double] {
        var v = [Double](repeating: 0, count: cols)
        for j in 0 ..< cols {
            v[j] = Double(rng.next() & 0xFFFF) / 32767.5 - 1.0
        }
        return v
    }

    private static func fallbackUnit(cols: Int, eHat: [Double]) -> [Double] {
        var bestAxis = 0
        var minAbs = Double.greatestFiniteMagnitude
        for j in 0 ..< cols where abs(eHat[j]) < minAbs {
            minAbs = abs(eHat[j])
            bestAxis = j
        }
        var v = [Double](repeating: 0, count: cols)
        v[bestAxis] = 1.0
        subtractProjection(&v, onto: eHat)
        let norm = l2NormDouble(v)
        if norm > 0 {
            let inv = 1.0 / norm
            for j in 0 ..< cols { v[j] *= inv }
        }
        return v
    }

    private static func effectiveEpsilon(base: Double, eHat: [Double], healedUnits: [[Double]]) -> Double {
        var maxCos = 0.0
        for unit in healedUnits {
            let c = dotDouble(eHat, unit)
            if c > maxCos { maxCos = c }
        }
        let cap = VocabHealOptions.defaultMaxPairwiseCos
        guard maxCos > 0, (1.0 - base * base).squareRoot() * maxCos > cap else { return base }
        let ratio = min(1.0, max(0.0, cap / maxCos))
        let needed = (1.0 - ratio * ratio).squareRoot()
        return max(base, min(0.99, needed))
    }

    private static func appendToBasis(_ vector: [Double], basis: inout [[Double]]) {
        var v = vector
        for _ in 0 ..< 2 {
            for b in basis { subtractProjection(&v, onto: b) }
        }
        let norm = l2NormDouble(v)
        guard norm > 1e-9 else { return }
        let inv = 1.0 / norm
        for j in 0 ..< v.count { v[j] *= inv }
        basis.append(v)
    }

    private static func subtractProjection(_ v: inout [Double], onto unit: [Double]) {
        let proj = dotDouble(v, unit)
        for j in 0 ..< v.count { v[j] -= proj * unit[j] }
    }

    static func dotDouble(_ a: [Double], _ b: [Double]) -> Double {
        var acc = 0.0
        for j in 0 ..< a.count { acc += a[j] * b[j] }
        return acc
    }

    static func l2NormDouble(_ v: [Double]) -> Double {
        var acc = 0.0
        for x in v { acc += x * x }
        return acc.squareRoot()
    }

    static func l2Norm(_ v: [Float]) -> Double {
        var acc = 0.0
        for x in v {
            let d = Double(x)
            acc += d * d
        }
        return acc.squareRoot()
    }

    static func pairwiseMaxCos(_ rows: [[Float]]) -> [Double] {
        var maxCos = [Double](repeating: 0, count: rows.count)
        guard rows.count > 1 else { return maxCos }
        let norms = rows.map(l2Norm)
        for i in 0 ..< rows.count where norms[i] > 0 {
            for j in (i + 1) ..< rows.count where norms[j] > 0 {
                var acc = 0.0
                for k in 0 ..< rows[i].count { acc += Double(rows[i][k]) * Double(rows[j][k]) }
                let cos = min(1.0, max(-1.0, acc / (norms[i] * norms[j])))
                if cos > maxCos[i] { maxCos[i] = cos }
                if cos > maxCos[j] { maxCos[j] = cos }
            }
        }
        return maxCos
    }
}

private enum VocabTokenResolver {
    static func resolve(
        spec: VocabHealSpec,
        in directory: URL,
        vocabSize: Int
    ) throws(BasaltError) -> (targets: [VocabResolvedTarget], renames: [VocabResolvedRename]) {
        let lookup = try buildLookup(in: directory)
        let renames = try resolveRenames(spec.renames, lookup: lookup, vocabSize: vocabSize)
        var renameByID: [Int: VocabResolvedRename] = [:]
        var renamedNameToID: [String: Int] = [:]
        for entry in renames {
            renameByID[entry.tokenId] = entry
            renamedNameToID[entry.newName] = entry.tokenId
        }

        var seenTargets: Set<Int> = []
        var resolvedTargets: [VocabResolvedTarget] = []
        for entry in spec.targets {
            let tokenId = try resolveRef(entry.target, lookup: lookup, extraNames: renamedNameToID, vocabSize: vocabSize)
            guard seenTargets.insert(tokenId).inserted else {
                throw .invalidRequestStructure(details: "duplicate heal target for token id \(tokenId)")
            }
            guard !entry.anchors.isEmpty else {
                throw .invalidRequestStructure(details: "heal target '\(entry.target.label)' has no anchors")
            }
            var anchors: [(id: Int, weight: Double)] = []
            for anchor in entry.anchors {
                guard anchor.weight.isFinite, anchor.weight > 0 else {
                    throw .invalidRequestStructure(details: "anchor weight for '\(entry.target.label)' must be positive and finite")
                }
                let anchorId = try resolveRef(anchor.ref, lookup: lookup, extraNames: [:], vocabSize: vocabSize)
                anchors.append((anchorId, anchor.weight))
            }
            let rename = renameByID[tokenId]
            let tokenName = rename?.newName ?? lookup.idToToken[tokenId]
            resolvedTargets.append(VocabResolvedTarget(
                tokenId: tokenId, token: tokenName, renamedFrom: rename?.oldName, anchors: anchors
            ))
        }
        resolvedTargets.sort { $0.tokenId < $1.tokenId }
        return (resolvedTargets, renames)
    }

    private struct TokenLookup {
        var tokenToID: [String: Int] = [:]
        var idToToken: [Int: String] = [:]
    }

    private static func buildLookup(in directory: URL) throws(BasaltError) -> TokenLookup {
        var lookup = TokenLookup()
        if let tokConfig = try VocabAuditMetadata.readOptionalJSON(directory.appendingPathComponent("tokenizer_config.json")),
           let decoder = tokConfig["added_tokens_decoder"] as? [String: Any] {
            for (rawID, rawVal) in decoder {
                guard let id = Int(rawID), let content = (rawVal as? [String: Any])?["content"] as? String else { continue }
                lookup.idToToken[id] = content
                lookup.tokenToID[content] = id
            }
        }
        if let tokenizer = try VocabAuditMetadata.readOptionalJSON(directory.appendingPathComponent("tokenizer.json")) {
            loadTokenizerVocab(tokenizer, into: &lookup)
        }
        return lookup
    }

    private static func loadTokenizerVocab(_ tokenizer: [String: Any], into lookup: inout TokenLookup) {
        if let model = tokenizer["model"] as? [String: Any] {
            if let vocab = model["vocab"] as? [String: Any] {
                for (token, rawID) in vocab {
                    guard let id = VocabAuditMetadata.strictInt(rawID) else { continue }
                    lookup.tokenToID[token] = id
                    if lookup.idToToken[id] == nil { lookup.idToToken[id] = token }
                }
            } else if let vocabList = model["vocab"] as? [[Any]] {
                for (id, item) in vocabList.enumerated() {
                    guard let token = item.first as? String else { continue }
                    lookup.tokenToID[token] = id
                    if lookup.idToToken[id] == nil { lookup.idToToken[id] = token }
                }
            }
        }
        if let added = tokenizer["added_tokens"] as? [[String: Any]] {
            for entry in added {
                guard let id = VocabAuditMetadata.strictInt(entry["id"]),
                      let content = entry["content"] as? String else { continue }
                lookup.idToToken[id] = content
                lookup.tokenToID[content] = id
            }
        }
    }

    private static func resolveRenames(
        _ entries: [VocabRenameEntry],
        lookup: TokenLookup,
        vocabSize: Int
    ) throws(BasaltError) -> [VocabResolvedRename] {
        var seenIDs: Set<Int> = []
        var seenNames: Set<String> = []
        var result: [VocabResolvedRename] = []
        for entry in entries {
            guard !entry.to.isEmpty else {
                throw .invalidRequestStructure(details: "rename target for '\(entry.from.label)' cannot be empty")
            }
            let id = try resolveRef(entry.from, lookup: lookup, extraNames: [:], vocabSize: vocabSize)
            guard seenIDs.insert(id).inserted else {
                throw .invalidRequestStructure(details: "duplicate rename for token id \(id)")
            }
            guard seenNames.insert(entry.to).inserted else {
                throw .invalidRequestStructure(details: "duplicate rename destination '\(entry.to)'")
            }
            if let existing = lookup.tokenToID[entry.to], existing != id {
                throw .invalidRequestStructure(details: "rename destination '\(entry.to)' already exists at token id \(existing)")
            }
            result.append(VocabResolvedRename(tokenId: id, oldName: lookup.idToToken[id], newName: entry.to))
        }
        return result.sorted { $0.tokenId < $1.tokenId }
    }

    private static func resolveRef(
        _ ref: VocabTokenRef,
        lookup: TokenLookup,
        extraNames: [String: Int],
        vocabSize: Int
    ) throws(BasaltError) -> Int {
        let id: Int
        switch ref {
        case .id(let value):
            id = value
        case .token(let name):
            if let found = lookup.tokenToID[name] ?? extraNames[name] {
                id = found
            } else {
                throw .invalidRequestStructure(details: "unknown token '\(name)' in tokenizer vocabulary")
            }
        }
        guard id >= 0, id < vocabSize else {
            throw .invalidRequestStructure(details: "token id \(id) out of bounds 0..<\(vocabSize)")
        }
        return id
    }
}
