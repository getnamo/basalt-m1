import CryptoKit
import Foundation

struct QuantQualityBinaryCursor {
    let data: Data
    let label: String
    var offset = 0

    var remaining: Int { data.count - offset }

    mutating func checkedAdvance(_ count: Int) throws(BasaltError) -> Range<Data.Index> {
        guard count >= 0 else {
            throw .invalidRequestStructure(details: "\(label): negative length \(count)")
        }
        let (endOffset, overflowOffset) = offset.addingReportingOverflow(count)
        guard !overflowOffset, endOffset <= data.count else {
            throw .invalidRequestStructure(details: "\(label): truncated payload at offset \(offset)")
        }
        let (sliceStart, overflowStart) = data.startIndex.addingReportingOverflow(offset)
        let (sliceEnd, overflowEnd) = data.startIndex.addingReportingOverflow(endOffset)
        guard !overflowStart, !overflowEnd, sliceEnd <= data.endIndex else {
            throw .invalidRequestStructure(details: "\(label): slice bounds overflow")
        }
        offset = endOffset
        return sliceStart ..< sliceEnd
    }

    mutating func readBytes(_ count: Int) throws(BasaltError) -> Data {
        data[try checkedAdvance(count)]
    }

    mutating func readInteger<T: FixedWidthInteger & BitwiseCopyable>(_: T.Type) throws(BasaltError) -> T {
        let size = MemoryLayout<T>.size
        let current = offset
        _ = try checkedAdvance(size)
        let raw = data.bytes
        guard current >= 0, current <= raw.byteCount - size else {
            throw .invalidRequestStructure(details: "\(label): truncated integer at offset \(current)")
        }
        return T(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: current, as: T.self))
    }

    mutating func readCount(max maxAllowed: Int) throws(BasaltError) -> Int {
        let raw = try readInteger(UInt32.self)
        guard raw <= UInt32(maxAllowed) else {
            throw .invalidRequestStructure(details: "\(label): count \(raw) exceeds limit \(maxAllowed)")
        }
        return Int(raw)
    }

    mutating func readString(maxBytes: Int) throws(BasaltError) -> String {
        let bytes = try readBytes(try readCount(max: maxBytes))
        guard let text = String(bytes: bytes, encoding: .utf8) else {
            throw .invalidRequestStructure(details: "\(label): invalid UTF-8 string")
        }
        return text
    }

    func ensureRemainingBytes(count: Int, elementBytes: Int) throws(BasaltError) {
        let (needed, overflow) = count.multipliedReportingOverflow(by: elementBytes)
        guard !overflow, needed <= remaining else {
            throw .invalidRequestStructure(details: "\(label): truncated payload at offset \(offset)")
        }
    }

    mutating func readInt32Array(count: Int) throws(BasaltError) -> [Int32] {
        try ensureRemainingBytes(count: count, elementBytes: MemoryLayout<Int32>.size)
        var result: [Int32] = []
        result.reserveCapacity(count)
        for _ in 0 ..< count { result.append(try readInteger(Int32.self)) }
        return result
    }

    mutating func readFloatArray(count: Int) throws(BasaltError) -> [Float] {
        try ensureRemainingBytes(count: count, elementBytes: MemoryLayout<UInt32>.size)
        var result: [Float] = []
        result.reserveCapacity(count)
        for _ in 0 ..< count { result.append(Float(bitPattern: try readInteger(UInt32.self))) }
        return result
    }
}

public enum QuantQualityReferenceCodec {
    public static let binaryMagic: [UInt8] = [0x42, 0x51, 0x52, 0x46]
    static let maxHeaderBytes = 1024 * 1024
    static let maxSamples = 100_000
    static let maxStringBytes = 4096
    static let maxSequenceTokens = 131_072
    static let maxMatrixCells = 67_108_864
    static let digestBytes = 32

    public static func encodeBinary(_ artifact: QuantQualityReferenceArtifact) throws(BasaltError) -> Data {
        try artifact.validate()
        let headerData: Data
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            headerData = try encoder.encode(artifact.header)
        } catch {
            throw .inferenceError("failed encoding quality reference header: \(error.localizedDescription)")
        }
        guard headerData.count <= maxHeaderBytes else {
            throw .invalidRequestStructure(details: "quality reference header exceeds \(maxHeaderBytes) bytes")
        }
        var out = Data(binaryMagic)
        appendLE(artifact.header.formatVersion, to: &out)
        appendLE(UInt16(0), to: &out)
        appendLE(UInt32(headerData.count), to: &out)
        out.append(headerData)
        appendLE(UInt32(artifact.samples.count), to: &out)
        for sample in artifact.samples {
            appendSample(sample, topK: artifact.header.topK, to: &out)
        }
        out.append(contentsOf: SHA256.hash(data: out))
        return out
    }

    public static func decodeBinary(_ data: Data, label: String = "quality reference") throws(BasaltError) -> QuantQualityReferenceArtifact {
        let payloadSlice = try verifiedBinaryPayload(data, label: label)
        var cursor = QuantQualityBinaryCursor(data: payloadSlice, label: label)
        let header = try readHeader(from: &cursor)
        let sampleCount = try cursor.readCount(max: maxSamples)
        try cursor.ensureRemainingBytes(count: sampleCount, elementBytes: 20)
        var samples: [QuantQualityReferenceSample] = []
        samples.reserveCapacity(sampleCount)
        for _ in 0 ..< sampleCount {
            samples.append(try readSample(from: &cursor, expectedTopK: header.topK))
        }
        guard cursor.remaining == 0 else {
            throw .invalidRequestStructure(details: "\(label): unexpected \(cursor.remaining) trailing bytes")
        }
        let artifact = QuantQualityReferenceArtifact(header: header, samples: samples)
        try artifact.validate()
        return artifact
    }

    public static func decode(_ data: Data, logicalExtension: String, label: String) throws(BasaltError) -> QuantQualityReferenceArtifact {
        if startsWithBinaryMagic(data) {
            return try decodeBinary(data, label: label)
        }
        if logicalExtension == "bqrf" {
            throw .invalidRequestStructure(details: "\(label): expected BQRF binary header")
        }
        let decoded: QuantQualityReferenceArtifact
        do {
            decoded = try JSONDecoder().decode(QuantQualityReferenceArtifact.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "\(label): \(error.localizedDescription)")
        }
        try decoded.validate()
        return decoded
    }

    public static func save(_ artifact: QuantQualityReferenceArtifact, to url: URL, format: QuantQualityReferenceFormat? = nil) throws(BasaltError) {
        try artifact.validate()
        let logicalExt = url.pathExtension.lowercased()
        let resolvedFormat = format ?? (logicalExt == "json" ? .json : .binary)
        let payload: Data
        switch resolvedFormat {
        case .binary:
            payload = try encodeBinary(artifact)
        case .json:
            do {
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                payload = try encoder.encode(artifact)
            } catch {
                throw .inferenceError("failed encoding quality reference JSON: \(error.localizedDescription)")
            }
        }
        try QuantQualityReferenceIO.writeOwnerOnly(payload, to: url)
    }

    public static func load(from url: URL) throws(BasaltError) -> QuantQualityReferenceArtifact {
        let logicalExt = url.pathExtension.lowercased()
        let name = url.lastPathComponent
        if logicalExt == "jsonl" || name.lowercased().hasSuffix(".jsonl.gz") {
            return try loadLegacyJSONL(from: url)
        }
        let data = try QuantQualityReferenceIO.readRegularFile(at: url, label: "quality reference")
        return try decode(data, logicalExtension: logicalExt, label: name)
    }
}

extension QuantQualityReferenceCodec {
    private static func verifiedBinaryPayload(_ data: Data, label: String) throws(BasaltError) -> Data {
        guard data.count >= 4 + 2 + 2 + 4 + digestBytes else {
            throw .invalidRequestStructure(details: "\(label): binary header is truncated")
        }
        let payloadLength = data.count - digestBytes
        let (payloadEnd, endOverflow) = data.startIndex.addingReportingOverflow(payloadLength)
        guard !endOverflow, payloadEnd <= data.endIndex else {
            throw .invalidRequestStructure(details: "\(label): slice bounds overflow")
        }
        let payloadSlice = data[data.startIndex ..< payloadEnd]
        let storedDigest = data[payloadEnd ..< data.endIndex]
        guard storedDigest.elementsEqual(Data(SHA256.hash(data: payloadSlice))) else {
            throw .invalidRequestStructure(details: "\(label): SHA-256 checksum mismatch")
        }
        return payloadSlice
    }

    private static func readHeader(from cursor: inout QuantQualityBinaryCursor) throws(BasaltError) -> QuantQualityReferenceHeader {
        let magic = try cursor.readBytes(4)
        guard magic.elementsEqual(binaryMagic) else {
            throw .invalidRequestStructure(details: "\(cursor.label): invalid binary magic header")
        }
        let version = try cursor.readInteger(UInt16.self)
        guard version == QuantQualityReferenceHeader.currentFormatVersion else {
            throw .invalidRequestStructure(details: "\(cursor.label): unsupported binary version \(version)")
        }
        let flags = try cursor.readInteger(UInt16.self)
        guard flags == 0 else {
            throw .invalidRequestStructure(details: "\(cursor.label): unsupported reserved flags \(flags)")
        }
        let headerBytes = try cursor.readBytes(try cursor.readCount(max: maxHeaderBytes))
        let header: QuantQualityReferenceHeader
        do {
            header = try JSONDecoder().decode(QuantQualityReferenceHeader.self, from: headerBytes)
        } catch {
            throw .invalidRequestStructure(details: "\(cursor.label): malformed header JSON: \(error.localizedDescription)")
        }
        try header.validate()
        return header
    }

    private static func loadLegacyJSONL(from url: URL) throws(BasaltError) -> QuantQualityReferenceArtifact {
        let rows = try QualityReference.rows(at: url)
        let meta = try QualityReference.meta(beside: url)
        let first = rows[0]
        var header = QuantQualityReferenceHeader(
            modelID: first.model,
            revision: first.revision,
            tokenizerSHA256: first.tokenizerSha,
            promptSetSHA256: meta?.promptSetSha256 ?? "legacy-jsonl",
            topK: first.topkIds[0].count,
            bosPrepended: false
        )
        header.createdAtISO8601 = "legacy"
        var samples: [QuantQualityReferenceSample] = []
        samples.reserveCapacity(rows.count)
        for row in rows {
            let promptIDs = try checkedInt32Tokens(row.promptTokens, label: row.id)
            let contIDs = try checkedInt32Tokens(row.continuationTokens, label: row.id)
            var topKIDs: [[Int32]] = []
            topKIDs.reserveCapacity(row.topkIds.count)
            for topRow in row.topkIds {
                topKIDs.append(try checkedInt32Tokens(topRow, label: row.id))
            }
            samples.append(QuantQualityReferenceSample(
                id: row.id,
                category: row.group,
                promptTokens: promptIDs,
                continuationTokens: contIDs,
                distribution: QuantQualityDistribution(
                    topKTokenIDs: topKIDs,
                    topKLogProbs: row.topkLogprobs,
                    targetLogProbs: row.tokenLogprob
                )
            ))
        }
        let artifact = QuantQualityReferenceArtifact(header: header, samples: samples)
        try artifact.validate()
        return artifact
    }

    private static func startsWithBinaryMagic(_ data: Data) -> Bool {
        let raw = data.bytes
        guard raw.byteCount >= binaryMagic.count else { return false }
        for idx in 0 ..< binaryMagic.count where raw.unsafeLoadUnaligned(fromByteOffset: idx, as: UInt8.self) != binaryMagic[idx] {
            return false
        }
        return true
    }

    private static func appendLE<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
        var little = value.littleEndian
        withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
    }

    private static func appendString(_ text: String, to data: inout Data) {
        let bytes = Array(text.utf8)
        appendLE(UInt32(bytes.count), to: &data)
        data.append(contentsOf: bytes)
    }

    private static func appendSample(_ sample: QuantQualityReferenceSample, topK: Int, to data: inout Data) {
        appendString(sample.id, to: &data)
        appendString(sample.category, to: &data)
        appendLE(UInt32(sample.promptTokens.count), to: &data)
        for token in sample.promptTokens { appendLE(token, to: &data) }
        appendLE(UInt32(sample.continuationTokens.count), to: &data)
        for token in sample.continuationTokens { appendLE(token, to: &data) }
        appendLE(UInt32(topK), to: &data)
        for row in sample.topKTokenIDs { for token in row { appendLE(token, to: &data) } }
        for row in sample.topKLogProbs { for lp in row { appendLE(lp.bitPattern, to: &data) } }
        for targetLP in sample.targetLogProbs { appendLE(targetLP.bitPattern, to: &data) }
    }

    private static func readSample(from cursor: inout QuantQualityBinaryCursor, expectedTopK: Int) throws(BasaltError) -> QuantQualityReferenceSample {
        let id = try cursor.readString(maxBytes: maxStringBytes)
        let category = try cursor.readString(maxBytes: maxStringBytes)
        let promptTokens = try cursor.readInt32Array(count: try cursor.readCount(max: maxSequenceTokens))
        let continuationCount = try cursor.readCount(max: maxSequenceTokens)
        let continuationTokens = try cursor.readInt32Array(count: continuationCount)
        let sampleTopK = try cursor.readCount(max: 1024)
        guard sampleTopK == expectedTopK else {
            throw .invalidRequestStructure(details: "\(cursor.label): sample '\(id)' topK \(sampleTopK) != header \(expectedTopK)")
        }
        let (cellCount, mulOverflow) = continuationCount.multipliedReportingOverflow(by: sampleTopK)
        guard !mulOverflow, cellCount <= maxMatrixCells else {
            throw .invalidRequestStructure(details: "\(cursor.label): sample '\(id)' matrix size overflow")
        }
        let flatIDs = try cursor.readInt32Array(count: cellCount)
        let flatLogProbs = try cursor.readFloatArray(count: cellCount)
        let targetLogProbs = try cursor.readFloatArray(count: continuationCount)
        let topKTokenIDs = (0 ..< continuationCount).map { Array(flatIDs[($0 * sampleTopK) ..< (($0 + 1) * sampleTopK)]) }
        let topKLogProbs = (0 ..< continuationCount).map { Array(flatLogProbs[($0 * sampleTopK) ..< (($0 + 1) * sampleTopK)]) }
        return QuantQualityReferenceSample(
            id: id,
            category: category,
            promptTokens: promptTokens,
            continuationTokens: continuationTokens,
            distribution: QuantQualityDistribution(
                topKTokenIDs: topKTokenIDs,
                topKLogProbs: topKLogProbs,
                targetLogProbs: targetLogProbs
            )
        )
    }
}

extension QuantQualityReferenceCodec {
    private static func checkedInt32Tokens(_ tokens: [Int], label: String) throws(BasaltError) -> [Int32] {
        var out: [Int32] = []
        out.reserveCapacity(tokens.count)
        for token in tokens {
            guard let id = Int32(exactly: token), id >= 0 else {
                throw .invalidRequestStructure(details: "quality reference '\(label)': token id \(token) out of Int32 range")
            }
            out.append(id)
        }
        return out
    }
}
