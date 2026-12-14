import BasaltCore
import CryptoKit
import Foundation

public enum DKECalibError: LocalizedError, Equatable, Sendable {
    case truncatedFile(expected: Int, actual: Int)
    case badMagic
    case unsupportedVersion(UInt32)
    case invalidDimensions(layer: Int, hiddenDim: Int, projectedDim: Int, negCount: Int)
    case misalignedOffset(section: String, offset: Int)
    case invalidBounds(section: String)
    case headerCRCMismatch(expected: UInt32, actual: UInt32)
    case payloadCRCMismatch(expected: UInt32, actual: UInt32)
    case payloadSHA256Mismatch
    case invalidMetadata(String)
    case integerOverflow

    public var errorDescription: String? {
        switch self {
        case .truncatedFile(let expected, let actual):
            "DKE calibration file is truncated: expected at least \(expected) bytes, got \(actual)."
        case .badMagic:
            "Invalid .dke-calib magic header (expected DKEC\\0\\0\\0\\1)."
        case .unsupportedVersion(let version):
            "Unsupported .dke-calib format version \(version)."
        case .invalidDimensions(let layer, let d, let dp, let n):
            "Invalid .dke-calib dimensions (layer=\(layer), d=\(d), d_p=\(dp), N_store=\(n))."
        case .misalignedOffset(let section, let offset):
            "Section '\(section)' offset \(offset) is not aligned to \(DKECalibFormat.pageAlignment) bytes."
        case .invalidBounds(let section):
            "Section '\(section)' has invalid byte range or overlapping bounds."
        case .headerCRCMismatch(let expected, let actual):
            String(format: ".dke-calib header CRC32C mismatch (expected 0x%08X, got 0x%08X).", expected, actual)
        case .payloadCRCMismatch(let expected, let actual):
            String(format: ".dke-calib payload CRC32C mismatch (expected 0x%08X, got 0x%08X).", expected, actual)
        case .payloadSHA256Mismatch:
            ".dke-calib payload SHA-256 verification failed."
        case .invalidMetadata(let detail):
            ".dke-calib metadata is invalid: \(detail)"
        case .integerOverflow:
            ".dke-calib size calculation overflowed."
        }
    }
}

public struct DKECalibMetadata: Codable, Equatable, Sendable {
    public let modelFP: String
    public let tokSHA256: String
    public let quantProfile: String

    public init(modelFP: String, tokSHA256: String, quantProfile: String) {
        self.modelFP = modelFP
        self.tokSHA256 = tokSHA256
        self.quantProfile = quantProfile
    }
}

public struct DKECalibShape: Equatable, Sendable {
    public let layer: Int
    public let hiddenDim: Int
    public let projectedDim: Int
    public let negCount: Int

    public init(layer: Int, hiddenDim: Int, projectedDim: Int, negCount: Int) {
        self.layer = layer
        self.hiddenDim = hiddenDim
        self.projectedDim = projectedDim
        self.negCount = negCount
    }
}

public struct DKECalibHeader: Equatable, Sendable {
    public let version: UInt32
    public let shape: DKECalibShape
    public let muRange: Range<Int>
    public let wRange: Range<Int>
    public let bNegRange: Range<Int>
    public let metaRange: Range<Int>
    public let payloadCRC32C: UInt32
    public let headerCRC32C: UInt32
    public let payloadSHA256: Data
    public let metadata: DKECalibMetadata

    public var layer: Int { shape.layer }
    public var hiddenDim: Int { shape.hiddenDim }
    public var projectedDim: Int { shape.projectedDim }
    public var negCount: Int { shape.negCount }
    public var muOffset: Int { muRange.lowerBound }
    public var muByteCount: Int { muRange.count }
    public var wOffset: Int { wRange.lowerBound }
    public var wByteCount: Int { wRange.count }
    public var bNegOffset: Int { bNegRange.lowerBound }
    public var bNegByteCount: Int { bNegRange.count }
}

public struct DKECalibArtifact: Equatable, Sendable {
    public let metadata: DKECalibMetadata
    public let shape: DKECalibShape
    public let mu: [Float]
    public let wWhit: [Float]
    public let bNegBits: [UInt16]

    public var layer: Int { shape.layer }
    public var hiddenDim: Int { shape.hiddenDim }
    public var projectedDim: Int { shape.projectedDim }
    public var negCount: Int { shape.negCount }

    public init(
        metadata: DKECalibMetadata,
        shape: DKECalibShape,
        mu: [Float],
        wWhit: [Float],
        bNegBits: [UInt16]
    ) throws(DKECalibError) {
        guard shape.layer >= 0, shape.hiddenDim > 0, shape.projectedDim > 0,
              shape.projectedDim <= shape.hiddenDim, shape.negCount >= 0 else {
            throw .invalidDimensions(
                layer: shape.layer,
                hiddenDim: shape.hiddenDim,
                projectedDim: shape.projectedDim,
                negCount: shape.negCount)
        }
        guard mu.count == shape.hiddenDim else { throw .invalidBounds(section: "mu") }
        let (wExpected, wOverflow) = shape.projectedDim.multipliedReportingOverflow(by: shape.hiddenDim)
        guard !wOverflow else { throw .integerOverflow }
        guard wWhit.count == wExpected else { throw .invalidBounds(section: "wWhit") }
        let (bExpected, bOverflow) = shape.negCount.multipliedReportingOverflow(by: shape.projectedDim)
        guard !bOverflow else { throw .integerOverflow }
        guard bNegBits.count == bExpected else { throw .invalidBounds(section: "bNeg") }
        self.metadata = metadata
        self.shape = shape
        self.mu = mu
        self.wWhit = wWhit
        self.bNegBits = bNegBits
    }
}

public enum DKECalibFormat {
    public static let magicBytes: [UInt8] = [0x44, 0x4B, 0x45, 0x43, 0x00, 0x00, 0x00, 0x01]
    public static let currentVersion: UInt32 = 1
    public static let pageAlignment = 16_384
    public static let fixedHeaderBytes = 160
    static let payloadCRCFieldOffset = 96
    static let headerCRCFieldOffset = 100
    static let sha256FieldOffset = 104

    public static func encode(_ artifact: DKECalibArtifact) throws(DKECalibError) -> Data {
        let metaData = try encodeMetadata(artifact.metadata)
        let muBytes = try DKECalibCodec.checkedProduct(artifact.hiddenDim, 4)
        let wBytes = try DKECalibCodec.checkedProduct(try DKECalibCodec.checkedProduct(artifact.projectedDim, artifact.hiddenDim), 4)
        let bBytes = try DKECalibCodec.checkedProduct(try DKECalibCodec.checkedProduct(artifact.negCount, artifact.projectedDim), 2)

        let muOffset = pageAlignment
        let wOffset = try DKECalibCodec.alignUp(try DKECalibCodec.checkedAdd(muOffset, muBytes))
        let bNegOffset = try DKECalibCodec.alignUp(try DKECalibCodec.checkedAdd(wOffset, wBytes))
        let totalBytes = try DKECalibCodec.alignUp(try DKECalibCodec.checkedAdd(bNegOffset, bBytes))

        var output = Data(count: totalBytes)
        DKECalibIntegrity.writeArray(artifact.mu, into: &output, at: muOffset)
        DKECalibIntegrity.writeArray(artifact.wWhit, into: &output, at: wOffset)
        DKECalibIntegrity.writeArray(artifact.bNegBits, into: &output, at: bNegOffset)

        let payloadSlice = output[pageAlignment ..< totalBytes]
        let payloadCRC = DKECalibIntegrity.crc32c(payloadSlice.bytes)
        let payloadSHA = Data(SHA256.hash(data: payloadSlice))
        let ranges = SectionRanges(
            mu: muOffset ..< (muOffset + muBytes),
            w: wOffset ..< (wOffset + wBytes),
            bNeg: bNegOffset ..< (bNegOffset + bBytes),
            meta: fixedHeaderBytes ..< (fixedHeaderBytes + metaData.count))
        DKECalibCodec.writeHeader(
            shape: artifact.shape,
            ranges: ranges,
            payloadCRC: payloadCRC,
            payloadSHA: payloadSHA,
            into: &output)
        output.replaceSubrange(ranges.meta, with: metaData)
        DKECalibCodec.writeLE(DKECalibCodec.headerChecksum(of: output), into: &output, at: headerCRCFieldOffset)
        return output
    }

    public static func write(_ artifact: DKECalibArtifact, to url: URL) throws {
        let data = try encode(artifact)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
    }

    public static func read(from url: URL) throws -> DKECalibArtifact {
        let mapped = try Data(contentsOf: url, options: .mappedIfSafe)
        return try decode(from: mapped)
    }

    public static func readHeader(from url: URL) throws -> DKECalibHeader {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        guard let fileSize = Int(exactly: try handle.seekToEnd()) else {
            throw DKECalibError.integerOverflow
        }
        try handle.seek(toOffset: 0)
        guard fileSize >= pageAlignment, let pageZero = try handle.read(upToCount: pageAlignment) else {
            throw DKECalibError.truncatedFile(expected: pageAlignment, actual: fileSize)
        }
        return try DKECalibCodec.decodeHeader(from: pageZero, totalBytes: fileSize)
    }

    public static func decode(from data: Data) throws(DKECalibError) -> DKECalibArtifact {
        let header = try DKECalibCodec.decodeHeader(from: data, totalBytes: data.count)
        let payloadSlice = DKECalibIntegrity.slice(data, pageAlignment ..< data.count)
        let actualCRC = DKECalibIntegrity.crc32c(payloadSlice.bytes)
        guard actualCRC == header.payloadCRC32C else {
            throw .payloadCRCMismatch(expected: header.payloadCRC32C, actual: actualCRC)
        }
        guard Data(SHA256.hash(data: payloadSlice)) == header.payloadSHA256 else {
            throw .payloadSHA256Mismatch
        }
        let raw = data.bytes
        let mu = DKECalibIntegrity.readArray(raw.extracting(header.muRange), count: header.hiddenDim, as: Float.self)
        let wWhit = DKECalibIntegrity.readArray(raw.extracting(header.wRange), count: header.projectedDim * header.hiddenDim, as: Float.self)
        let bNegBits = DKECalibIntegrity.readArray(raw.extracting(header.bNegRange), count: header.negCount * header.projectedDim, as: UInt16.self)
        return try DKECalibArtifact(metadata: header.metadata, shape: header.shape, mu: mu, wWhit: wWhit, bNegBits: bNegBits)
    }

    private static func encodeMetadata(_ metadata: DKECalibMetadata) throws(DKECalibError) -> Data {
        let metaData: Data
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            metaData = try encoder.encode(metadata)
        } catch {
            throw .invalidMetadata(error.localizedDescription)
        }
        guard fixedHeaderBytes + metaData.count <= pageAlignment else {
            throw .invalidMetadata("metadata exceeds \(pageAlignment - fixedHeaderBytes) bytes")
        }
        return metaData
    }
}

private struct SectionRanges {
    let mu: Range<Int>
    let w: Range<Int>
    let bNeg: Range<Int>
    let meta: Range<Int>
}

private enum DKECalibCodec {
    static func decodeHeader(from data: Data, totalBytes: Int) throws(DKECalibError) -> DKECalibHeader {
        guard data.count >= DKECalibFormat.pageAlignment, totalBytes >= DKECalibFormat.pageAlignment else {
            throw .truncatedFile(expected: DKECalibFormat.pageAlignment, actual: min(data.count, totalBytes))
        }
        let raw = data.bytes
        for index in 0 ..< DKECalibFormat.magicBytes.count {
            guard raw[index] == DKECalibFormat.magicBytes[index] else { throw .badMagic }
        }
        let version = DKECalibIntegrity.loadLE(raw, at: 8) as UInt32
        guard version == DKECalibFormat.currentVersion else { throw .unsupportedVersion(version) }
        let expectedCRC = DKECalibIntegrity.loadLE(raw, at: DKECalibFormat.headerCRCFieldOffset) as UInt32
        let actualCRC = headerChecksum(of: data)
        guard actualCRC == expectedCRC else {
            throw .headerCRCMismatch(expected: expectedCRC, actual: actualCRC)
        }
        let shape = try decodeShape(raw)
        let ranges = try decodeRanges(raw)
        try validateLayout(totalBytes: totalBytes, shape: shape, ranges: ranges)
        let payloadCRC = DKECalibIntegrity.loadLE(raw, at: DKECalibFormat.payloadCRCFieldOffset) as UInt32
        let payloadSHA = Data(DKECalibIntegrity.slice(data, DKECalibFormat.sha256FieldOffset ..< DKECalibFormat.sha256FieldOffset + 32))
        let metadata: DKECalibMetadata
        do {
            metadata = try JSONDecoder().decode(DKECalibMetadata.self, from: DKECalibIntegrity.slice(data, ranges.meta))
        } catch {
            throw .invalidMetadata(error.localizedDescription)
        }
        return DKECalibHeader(
            version: version, shape: shape, muRange: ranges.mu, wRange: ranges.w, bNegRange: ranges.bNeg,
            metaRange: ranges.meta, payloadCRC32C: payloadCRC, headerCRC32C: expectedCRC,
            payloadSHA256: payloadSHA, metadata: metadata)
    }

    static func writeHeader(
        shape: DKECalibShape,
        ranges: SectionRanges,
        payloadCRC: UInt32,
        payloadSHA: Data,
        into data: inout Data
    ) {
        data.replaceSubrange(0 ..< DKECalibFormat.magicBytes.count, with: DKECalibFormat.magicBytes)
        writeLE(DKECalibFormat.currentVersion, into: &data, at: 8)
        writeLE(Int32(shape.layer), into: &data, at: 12)
        writeLE(Int32(shape.hiddenDim), into: &data, at: 16)
        writeLE(Int32(shape.projectedDim), into: &data, at: 20)
        writeLE(Int32(shape.negCount), into: &data, at: 24)
        writeLE(UInt32(0), into: &data, at: 28)
        writeRange(ranges.mu, into: &data, offsetField: 32)
        writeRange(ranges.w, into: &data, offsetField: 48)
        writeRange(ranges.bNeg, into: &data, offsetField: 64)
        writeRange(ranges.meta, into: &data, offsetField: 80)
        writeLE(payloadCRC, into: &data, at: DKECalibFormat.payloadCRCFieldOffset)
        data.replaceSubrange(DKECalibFormat.sha256FieldOffset ..< DKECalibFormat.sha256FieldOffset + 32, with: payloadSHA)
    }

    static func headerChecksum(of data: Data) -> UInt32 {
        let raw = data.bytes
        let part1 = DKECalibIntegrity.crc32c(raw.extracting(0 ..< DKECalibFormat.headerCRCFieldOffset))
        return DKECalibIntegrity.crc32c(raw.extracting(DKECalibFormat.sha256FieldOffset ..< DKECalibFormat.pageAlignment), seed: part1)
    }

    static func alignUp(_ value: Int) throws(DKECalibError) -> Int {
        let rem = value % DKECalibFormat.pageAlignment
        guard rem != 0 else { return value }
        return try checkedAdd(value, DKECalibFormat.pageAlignment - rem)
    }

    static func checkedAdd(_ a: Int, _ b: Int) throws(DKECalibError) -> Int {
        let (sum, ov) = a.addingReportingOverflow(b)
        guard !ov else { throw .integerOverflow }
        return sum
    }

    static func checkedProduct(_ a: Int, _ b: Int) throws(DKECalibError) -> Int {
        let (prod, ov) = a.multipliedReportingOverflow(by: b)
        guard !ov else { throw .integerOverflow }
        return prod
    }

    static func writeLE<T: FixedWidthInteger>(_ value: T, into data: inout Data, at offset: Int) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { bytes in
            data.replaceSubrange(offset ..< offset + bytes.count, with: bytes)
        }
    }

    private static func writeRange(_ range: Range<Int>, into data: inout Data, offsetField: Int) {
        writeLE(UInt64(range.lowerBound), into: &data, at: offsetField)
        writeLE(UInt64(range.count), into: &data, at: offsetField + 8)
    }

    private static func decodeShape(_ raw: RawSpan) throws(DKECalibError) -> DKECalibShape {
        let layer = Int(DKECalibIntegrity.loadLE(raw, at: 12) as Int32)
        let d = Int(DKECalibIntegrity.loadLE(raw, at: 16) as Int32)
        let dp = Int(DKECalibIntegrity.loadLE(raw, at: 20) as Int32)
        let n = Int(DKECalibIntegrity.loadLE(raw, at: 24) as Int32)
        guard layer >= 0, d > 0, dp > 0, dp <= d, n >= 0 else {
            throw .invalidDimensions(layer: layer, hiddenDim: d, projectedDim: dp, negCount: n)
        }
        return DKECalibShape(layer: layer, hiddenDim: d, projectedDim: dp, negCount: n)
    }

    private static func decodeRanges(_ raw: RawSpan) throws(DKECalibError) -> SectionRanges {
        SectionRanges(
            mu: try readRange(raw, offsetField: 32, section: "mu"),
            w: try readRange(raw, offsetField: 48, section: "wWhit"),
            bNeg: try readRange(raw, offsetField: 64, section: "bNeg"),
            meta: try readRange(raw, offsetField: 80, section: "metadata"))
    }

    private static func readRange(_ raw: RawSpan, offsetField: Int, section: String) throws(DKECalibError) -> Range<Int> {
        let start = try checkedInt(DKECalibIntegrity.loadLE(raw, at: offsetField) as UInt64)
        let count = try checkedInt(DKECalibIntegrity.loadLE(raw, at: offsetField + 8) as UInt64)
        let (end, ov) = start.addingReportingOverflow(count)
        guard !ov, start >= 0, end >= start else { throw .invalidBounds(section: section) }
        return start ..< end
    }

    private static func validateLayout(totalBytes: Int, shape: DKECalibShape, ranges: SectionRanges) throws(DKECalibError) {
        let page = DKECalibFormat.pageAlignment
        guard ranges.meta.lowerBound == DKECalibFormat.fixedHeaderBytes, !ranges.meta.isEmpty, ranges.meta.upperBound <= page else {
            throw .invalidBounds(section: "metadata")
        }
        guard ranges.mu.lowerBound >= page, ranges.mu.lowerBound.isMultiple(of: page) else {
            throw .misalignedOffset(section: "mu", offset: ranges.mu.lowerBound)
        }
        guard ranges.w.lowerBound >= page, ranges.w.lowerBound.isMultiple(of: page) else {
            throw .misalignedOffset(section: "wWhit", offset: ranges.w.lowerBound)
        }
        guard ranges.bNeg.lowerBound >= page, ranges.bNeg.lowerBound.isMultiple(of: page) else {
            throw .misalignedOffset(section: "bNeg", offset: ranges.bNeg.lowerBound)
        }
        guard totalBytes.isMultiple(of: page) else {
            throw .misalignedOffset(section: "fileEnd", offset: totalBytes)
        }
        let expectedMu = try checkedProduct(shape.hiddenDim, 4)
        let expectedW = try checkedProduct(try checkedProduct(shape.projectedDim, shape.hiddenDim), 4)
        let expectedB = try checkedProduct(try checkedProduct(shape.negCount, shape.projectedDim), 2)
        guard ranges.mu.count == expectedMu, ranges.mu.upperBound <= ranges.w.lowerBound else { throw .invalidBounds(section: "mu") }
        guard ranges.w.count == expectedW, ranges.w.upperBound <= ranges.bNeg.lowerBound else { throw .invalidBounds(section: "wWhit") }
        guard ranges.bNeg.count == expectedB, ranges.bNeg.upperBound <= totalBytes else { throw .invalidBounds(section: "bNeg") }
    }

    private static func checkedInt(_ value: UInt64) throws(DKECalibError) -> Int {
        guard let converted = Int(exactly: value) else { throw .integerOverflow }
        return converted
    }
}

public enum DKECalibIntegrity {
    private static let crc32cTable: [UInt32] = (0 ..< 256).map { idx in
        var crc = UInt32(idx)
        for _ in 0 ..< 8 {
            crc = (crc & 1) != 0 ? ((crc >> 1) ^ 0x82F6_3B78) : (crc >> 1)
        }
        return crc
    }

    public static func crc32c(_ raw: RawSpan, seed: UInt32 = 0) -> UInt32 {
        var crc = ~seed
        let count = raw.byteCount
        for index in 0 ..< count {
            crc = crc32cTable[Int((crc ^ UInt32(raw[index])) & 0xFF)] ^ (crc >> 8)
        }
        return ~crc
    }

    static func slice(_ data: Data, _ range: Range<Int>) -> Data {
        data[(data.startIndex + range.lowerBound) ..< (data.startIndex + range.upperBound)]
    }

    static func loadLE<T: FixedWidthInteger & BitwiseCopyable>(_ raw: RawSpan, at offset: Int) -> T {
        T(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: offset, as: T.self))
    }

    static func readArray<T: BitwiseCopyable>(_ raw: RawSpan, count: Int, as _: T.Type) -> [T] {
        guard count > 0 else { return [] }
        return [T](unsafeUninitializedCapacity: count) { buffer, initializedCount in
            raw.withUnsafeBytes { bytes in
                if let src = bytes.baseAddress, let dst = buffer.baseAddress {
                    UnsafeMutableRawPointer(dst).copyMemory(from: src, byteCount: count * MemoryLayout<T>.stride)
                }
            }
            initializedCount = count
        }
    }

    static func writeArray<T: BitwiseCopyable>(_ values: [T], into data: inout Data, at offset: Int) {
        guard !values.isEmpty else { return }
        data.withUnsafeMutableBytes { dstBytes in
            values.withUnsafeBytes { srcBytes in
                guard let dst = dstBytes.baseAddress?.advanced(by: offset),
                      let src = srcBytes.baseAddress else { return }
                dst.copyMemory(from: src, byteCount: srcBytes.count)
            }
        }
    }
}
