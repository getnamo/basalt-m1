import Foundation

public struct VocabSparseDeltaSet: Sendable, Equatable, Codable {
    public let tokenIds: [Int]
    public let hiddenSize: Int
    public let embedDeltas: [[Float]]?
    public let headDeltas: [[Float]]?

    public init(
        tokenIds: [Int],
        hiddenSize: Int,
        embedDeltas: [[Float]]? = nil,
        headDeltas: [[Float]]? = nil
    ) {
        self.tokenIds = tokenIds
        self.hiddenSize = hiddenSize
        self.embedDeltas = embedDeltas
        self.headDeltas = headDeltas
    }

    public func validate(vocabSize: Int? = nil) throws(BasaltError) {
        guard !tokenIds.isEmpty else {
            throw .invalidRequestStructure(details: "sparse delta set must include at least one token id")
        }
        guard hiddenSize > 0 else {
            throw .invalidRequestStructure(details: "sparse delta hiddenSize must be positive")
        }
        guard embedDeltas != nil || headDeltas != nil else {
            throw .invalidRequestStructure(details: "sparse delta set must provide embedDeltas, headDeltas, or both")
        }
        var seen: Set<Int> = []
        seen.reserveCapacity(tokenIds.count)
        for id in tokenIds {
            guard id >= 0 else {
                throw .invalidRequestStructure(details: "sparse delta token id \(id) must be non-negative")
            }
            if let vocabSize, id >= vocabSize {
                throw .invalidRequestStructure(details: "sparse delta token id \(id) out of bounds 0..<\(vocabSize)")
            }
            guard seen.insert(id).inserted else {
                throw .invalidRequestStructure(details: "duplicate token id \(id) in sparse delta set")
            }
        }
        if let embedDeltas {
            try validateMatrix(embedDeltas, label: "embedDeltas")
        }
        if let headDeltas {
            try validateMatrix(headDeltas, label: "headDeltas")
        }
    }

    private func validateMatrix(_ matrix: [[Float]], label: String) throws(BasaltError) {
        guard matrix.count == tokenIds.count else {
            throw .invalidRequestStructure(details: "\(label) row count \(matrix.count) does not match tokenIds count \(tokenIds.count)")
        }
        for (index, row) in matrix.enumerated() {
            guard row.count == hiddenSize else {
                throw .invalidRequestStructure(details: "\(label)[\(index)] length \(row.count) does not match hiddenSize \(hiddenSize)")
            }
            guard row.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "\(label)[\(index)] contains non-finite values")
            }
        }
    }
}

public struct VocabSparseFuseRow: Codable, Sendable, Equatable {
    public let table: VocabAuditTable
    public let tokenId: Int
    public let normBefore: Double
    public let normAfter: Double
    public let deltaNorm: Double
}

public struct VocabSparseFuseReport: Codable, Sendable, Equatable {
    public let sourceDir: String
    public let outputDir: String
    public let tied: Bool
    public let fusedTokenCount: Int
    public let rows: [VocabSparseFuseRow]
}

extension VocabHealCore {
    public static func fuseSparseDeltas(
        sourceDirectory: URL,
        outputDirectory: URL,
        deltas: VocabSparseDeltaSet
    ) throws(BasaltError) -> VocabSparseFuseReport {
        try validateFuseDirectories(source: sourceDirectory, output: outputDirectory)
        let metadata = try VocabAuditMetadata.load(in: sourceDirectory)
        let located = try VocabHealSafetensorsIO.locate(in: sourceDirectory)
        let tied = metadata.tieWordEmbeddings || located.head == nil
        try deltas.validate(vocabSize: located.embed.rows)
        guard deltas.hiddenSize == located.embed.cols else {
            throw .invalidRequestStructure(
                details: "sparse delta hiddenSize \(deltas.hiddenSize) does not match checkpoint hidden size \(located.embed.cols)"
            )
        }

        var shardCache: [URL: Data] = [:]
        let outcome = try collectFusePatches(
            tied: tied, embed: located.embed, head: located.head,
            deltas: deltas, shardCache: &shardCache
        )
        try VocabHealSafetensorsIO.writeOutputPack(
            source: sourceDirectory, output: outputDirectory, patches: outcome.patches, renames: []
        )
        return VocabSparseFuseReport(
            sourceDir: sourceDirectory.path,
            outputDir: outputDirectory.path,
            tied: tied,
            fusedTokenCount: deltas.tokenIds.count,
            rows: outcome.rows
        )
    }

    private static func collectFusePatches(
        tied: Bool,
        embed: VocabHealTableLocation,
        head: VocabHealTableLocation?,
        deltas: VocabSparseDeltaSet,
        shardCache: inout [URL: Data]
    ) throws(BasaltError) -> (rows: [VocabSparseFuseRow], patches: [VocabShardPatch]) {
        if tied {
            if deltas.embedDeltas != nil && deltas.headDeltas != nil {
                throw .invalidRequestStructure(
                    details: "checkpoint has tied embeddings; supply either embedDeltas or headDeltas, not both"
                )
            }
            guard let tiedDeltas = deltas.embedDeltas ?? deltas.headDeltas else { return ([], []) }
            return try fuseTable(
                table: .embed, location: embed, tokenIds: deltas.tokenIds,
                deltas: tiedDeltas, shardCache: &shardCache
            )
        }
        var patches: [VocabShardPatch] = []
        var rows: [VocabSparseFuseRow] = []
        if let embedDeltas = deltas.embedDeltas {
            let out = try fuseTable(
                table: .embed, location: embed, tokenIds: deltas.tokenIds,
                deltas: embedDeltas, shardCache: &shardCache
            )
            patches += out.patches
            rows += out.rows
        }
        if let headDeltas = deltas.headDeltas, let head {
            guard head.cols == deltas.hiddenSize else {
                throw .invalidRequestStructure(
                    details: "head hidden size \(head.cols) does not match sparse delta hiddenSize \(deltas.hiddenSize)"
                )
            }
            for id in deltas.tokenIds where id >= head.rows {
                throw .invalidRequestStructure(details: "token id \(id) out of bounds for '\(head.name)' (\(head.rows) rows)")
            }
            let out = try fuseTable(
                table: .head, location: head, tokenIds: deltas.tokenIds,
                deltas: headDeltas, shardCache: &shardCache
            )
            patches += out.patches
            rows += out.rows
        }
        return (rows, patches)
    }

    private static func validateFuseDirectories(source: URL, output: URL) throws(BasaltError) {
        try VocabPackWriter.validateDirectories(source: source, output: output)
    }

    private static func fuseTable(
        table: VocabAuditTable,
        location: VocabHealTableLocation,
        tokenIds: [Int],
        deltas: [[Float]],
        shardCache: inout [URL: Data]
    ) throws(BasaltError) -> (rows: [VocabSparseFuseRow], patches: [VocabShardPatch]) {
        var patches: [VocabShardPatch] = []
        var rows: [VocabSparseFuseRow] = []
        rows.reserveCapacity(tokenIds.count)
        for index in 0 ..< tokenIds.count {
            let tokenId = tokenIds[index]
            let delta = deltas[index]
            let base = try VocabHealSafetensorsIO.decodeRow(location: location, row: tokenId, shardCache: &shardCache)
            var updated = [Float](repeating: 0, count: base.count)
            for col in 0 ..< base.count {
                let sum = base[col] + delta[col]
                guard sum.isFinite else {
                    throw .invalidRequestStructure(details: "fused value for token \(tokenId) in '\(location.name)' is non-finite")
                }
                updated[col] = sum
            }
            let encoded = VocabHealSafetensorsIO.encodeRowPatches(location: location, row: tokenId, values: updated)
            patches += encoded.patches
            rows.append(VocabSparseFuseRow(
                table: table,
                tokenId: tokenId,
                normBefore: sparseL2Norm(base),
                normAfter: sparseL2Norm(encoded.decodedBack),
                deltaNorm: sparseL2Norm(delta)
            ))
        }
        return (rows, patches)
    }

    private static func sparseL2Norm(_ values: [Float]) -> Double {
        var acc = 0.0
        for value in values {
            let d = Double(value)
            acc += d * d
        }
        return acc.squareRoot()
    }
}
