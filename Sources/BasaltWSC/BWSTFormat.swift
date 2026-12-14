import Foundation

public enum BWSTError: Error, LocalizedError, Sendable, Equatable {
    case truncatedHeader(expected: Int, actual: Int)
    case badMagic
    case unsupportedVersion(UInt32)
    case misalignedSection(name: String, offset: UInt64, alignment: UInt64)
    case sectionOutOfBounds(name: String, offset: UInt64, byteCount: UInt64, totalBytes: UInt64)
    case integerOverflow
    case corruptChecksum(section: String)
    case tokenizerMismatch(expectedHex: String, actualHex: String)
    case invalidConfiguration(String)
    case tokenOutOfRange(UInt32)
    case duplicateHashKey
    case ioFailure(String)

    public var errorDescription: String? {
        switch self {
        case .truncatedHeader(let expected, let actual):
            "BWST header truncated: expected \(expected) bytes, got \(actual)."
        case .badMagic:
            "Invalid BWST magic header."
        case .unsupportedVersion(let version):
            "Unsupported BWST version \(version)."
        case .misalignedSection(let name, let offset, let alignment):
            "BWST section '\(name)' offset \(offset) is not aligned to \(alignment) bytes."
        case .sectionOutOfBounds(let name, let offset, let count, let total):
            "BWST section '\(name)' (\(offset) + \(count)) exceeds file size \(total)."
        case .integerOverflow:
            "BWST offset or count arithmetic overflowed."
        case .corruptChecksum(let section):
            "BWST checksum verification failed for '\(section)'."
        case .tokenizerMismatch(let expected, let actual):
            "BWST tokenizer SHA-256 mismatch: expected \(expected), got \(actual)."
        case .invalidConfiguration(let message):
            "Invalid BWST configuration: \(message)"
        case .tokenOutOfRange(let tokenID):
            "Token ID \(tokenID) exceeds 24-bit uint24 range."
        case .duplicateHashKey:
            "Duplicate hash key passed to SwiftMPHF."
        case .ioFailure(let message):
            "BWST I/O failure: \(message)"
        }
    }
}

public enum BWSTFormat {
    public static let magic: [UInt8] = [0x42, 0x57, 0x53, 0x54, 0x00, 0x00, 0x00, 0x01]
    public static let currentVersion: UInt32 = 1
    public static let pageAlignment: Int = 16_384
    public static let headerFixedBytes: Int = 164
    public static let headerPageBytes: Int = 16_384
    public static let recordHeaderBytes: Int = 12
    public static let maxContinuations: Int = 32
    public static let maxVocabTokenID: UInt32 = 0x00FF_FFFF
    public static let minQuantizedLogProb: Float = -15.9375
    public static let quantizationStep: Float = 0.0625
    public static let variableLengthFlag: UInt32 = 1 << 0
    public static let validTopKValues: Set<Int> = [8, 16, 32]

    public static func alignUp(_ value: Int, to alignment: Int = pageAlignment) -> Int {
        guard alignment > 0 else { return value }
        let remainder = value % alignment
        return remainder == 0 ? value : value + (alignment - remainder)
    }

    public static func alignUp(_ value: UInt64, to alignment: UInt64 = UInt64(pageAlignment)) throws(BWSTError) -> UInt64 {
        guard alignment > 0 else { return value }
        let remainder = value % alignment
        if remainder == 0 { return value }
        let (aligned, overflow) = value.addingReportingOverflow(alignment - remainder)
        guard !overflow else { throw .integerOverflow }
        return aligned
    }

    public static func hexString(_ digestBytes: [UInt8]) -> String {
        digestBytes.map { byte in
            let s = String(byte, radix: 16, uppercase: false)
            return s.count == 1 ? "0" + s : s
        }.joined()
    }
}

public struct PackedContinuation: Sendable, Equatable, Hashable {
    public let rawValue: UInt32

    public init(rawValue: UInt32) {
        self.rawValue = rawValue
    }

    public init(tokenID: UInt32, logProb: Float) throws(BWSTError) {
        guard tokenID <= BWSTFormat.maxVocabTokenID else { throw .tokenOutOfRange(tokenID) }
        let quantized = Self.quantizeLogProb(logProb)
        self.rawValue = tokenID | (UInt32(quantized) << 24)
    }

    public init(tokenID: UInt32, quantizedLogProb: UInt8) throws(BWSTError) {
        guard tokenID <= BWSTFormat.maxVocabTokenID else { throw .tokenOutOfRange(tokenID) }
        self.rawValue = tokenID | (UInt32(quantizedLogProb) << 24)
    }

    public var tokenID: UInt32 { rawValue & 0x00FF_FFFF }

    public var quantizedLogProb: UInt8 { UInt8(truncatingIfNeeded: rawValue >> 24) }

    public var logProb: Float {
        Float(Int(quantizedLogProb) - 255) * BWSTFormat.quantizationStep
    }

    public static func quantizeLogProb(_ logProb: Float) -> UInt8 {
        guard logProb.isFinite else { return 0 }
        if logProb >= 0.0 { return 255 }
        if logProb <= BWSTFormat.minQuantizedLogProb { return 0 }
        let step = (logProb / BWSTFormat.quantizationStep) + 255.0
        let rounded = Int(step.rounded(.toNearestOrEven))
        return UInt8(clamping: rounded)
    }
}

public struct BWSTRecordHeader: Sendable, Equatable {
    public let fp32: UInt32
    public let contextCount: UInt32
    public let topKMass: Float16
    public let count: UInt8
    public let flags: UInt8

    public init(fp32: UInt32, contextCount: UInt32, topKMass: Float16, count: UInt8, flags: UInt8 = 0) {
        self.fp32 = fp32
        self.contextCount = contextCount
        self.topKMass = topKMass
        self.count = count
        self.flags = flags
    }

    public func appendEncoded(to buffer: inout [UInt8]) {
        BWSTByteCodec.appendLE(fp32, to: &buffer)
        BWSTByteCodec.appendLE(contextCount, to: &buffer)
        BWSTByteCodec.appendLE(topKMass.bitPattern, to: &buffer)
        buffer.append(count)
        buffer.append(flags)
    }

    public static func decode(from raw: RawSpan, at offset: Int) throws(BWSTError) -> BWSTRecordHeader {
        guard offset >= 0, offset + BWSTFormat.recordHeaderBytes <= raw.byteCount else {
            throw .sectionOutOfBounds(name: "recordHeader", offset: UInt64(max(0, offset)), byteCount: UInt64(BWSTFormat.recordHeaderBytes), totalBytes: UInt64(raw.byteCount))
        }
        let fp32: UInt32 = BWSTByteCodec.loadLE(raw, at: offset)
        let contextCount: UInt32 = BWSTByteCodec.loadLE(raw, at: offset + 4)
        let massBits: UInt16 = BWSTByteCodec.loadLE(raw, at: offset + 8)
        let count: UInt8 = raw.unsafeLoadUnaligned(fromByteOffset: offset + 10, as: UInt8.self)
        let flags: UInt8 = raw.unsafeLoadUnaligned(fromByteOffset: offset + 11, as: UInt8.self)
        return BWSTRecordHeader(
            fp32: fp32,
            contextCount: contextCount,
            topKMass: Float16(bitPattern: massBits),
            count: count,
            flags: flags
        )
    }
}

public struct WSCContextEntry: Sendable, Equatable {
    public let header: BWSTRecordHeader
    public let entries: InlineArray<32, PackedContinuation>

    public init(header: BWSTRecordHeader, entries: InlineArray<32, PackedContinuation>) {
        self.header = header
        self.entries = entries
    }

    public static func == (lhs: WSCContextEntry, rhs: WSCContextEntry) -> Bool {
        guard lhs.header == rhs.header else { return false }
        let activeCount = min(Int(lhs.header.count), BWSTFormat.maxContinuations)
        for index in 0 ..< activeCount {
            if lhs.entries[index] != rhs.entries[index] { return false }
        }
        return true
    }
}

public struct BWSTCorpusSpec: Sendable, Equatable {
    public let tokenizerSHA256: [UInt8]
    public let minOrder: UInt8
    public let maxOrder: UInt8
    public let topK: UInt8
    public let minCount: UInt32
    public let vocabSize: UInt32

    public init(
        tokenizerSHA256: [UInt8],
        minOrder: UInt8,
        maxOrder: UInt8,
        topK: UInt8,
        minCount: UInt32,
        vocabSize: UInt32
    ) {
        self.tokenizerSHA256 = tokenizerSHA256
        self.minOrder = minOrder
        self.maxOrder = maxOrder
        self.topK = topK
        self.minCount = minCount
        self.vocabSize = vocabSize
    }
}

public struct BWSTSectionSpec: Sendable, Equatable {
    public struct MPHF: Sendable, Equatable {
        public let contextCount: UInt64
        public let seed: UInt64
        public let offset: UInt64
        public let byteCount: UInt64

        public init(contextCount: UInt64, seed: UInt64, offset: UInt64, byteCount: UInt64) {
            self.contextCount = contextCount
            self.seed = seed
            self.offset = offset
            self.byteCount = byteCount
        }
    }

    public struct Records: Sendable, Equatable {
        public let offset: UInt64
        public let byteCount: UInt64
        public let totalFileSize: UInt64

        public init(offset: UInt64, byteCount: UInt64, totalFileSize: UInt64) {
            self.offset = offset
            self.byteCount = byteCount
            self.totalFileSize = totalFileSize
        }
    }

    public let mphf: MPHF
    public let records: Records

    public var contextCount: UInt64 { mphf.contextCount }
    public var mphfSeed: UInt64 { mphf.seed }
    public var mphfOffset: UInt64 { mphf.offset }
    public var mphfByteCount: UInt64 { mphf.byteCount }
    public var recordsOffset: UInt64 { records.offset }
    public var recordsByteCount: UInt64 { records.byteCount }
    public var totalFileSize: UInt64 { records.totalFileSize }

    public init(mphf: MPHF, records: Records) {
        self.mphf = mphf
        self.records = records
    }
}

public struct BWSTIntegritySpec: Sendable, Equatable {
    public let mphfCRC32C: UInt32
    public let recordsCRC32C: UInt32
    public let payloadSHA256: [UInt8]
    public let headerCRC32C: UInt32

    public init(
        mphfCRC32C: UInt32,
        recordsCRC32C: UInt32,
        payloadSHA256: [UInt8],
        headerCRC32C: UInt32 = 0
    ) {
        self.mphfCRC32C = mphfCRC32C
        self.recordsCRC32C = recordsCRC32C
        self.payloadSHA256 = payloadSHA256
        self.headerCRC32C = headerCRC32C
    }
}

public struct BWSTHeader: Sendable, Equatable {
    public let version: UInt32
    public let flags: UInt32
    public let corpus: BWSTCorpusSpec
    public let sections: BWSTSectionSpec
    public let integrity: BWSTIntegritySpec

    public init(
        version: UInt32 = BWSTFormat.currentVersion,
        flags: UInt32 = BWSTFormat.variableLengthFlag,
        corpus: BWSTCorpusSpec,
        sections: BWSTSectionSpec,
        integrity: BWSTIntegritySpec
    ) {
        self.version = version
        self.flags = flags
        self.corpus = corpus
        self.sections = sections
        self.integrity = integrity
    }

    public var tokenizerSHA256: [UInt8] { corpus.tokenizerSHA256 }
    public var minOrder: UInt8 { corpus.minOrder }
    public var maxOrder: UInt8 { corpus.maxOrder }
    public var topK: UInt8 { corpus.topK }
    public var minCount: UInt32 { corpus.minCount }
    public var vocabSize: UInt32 { corpus.vocabSize }
    public var contextCount: UInt64 { sections.contextCount }
    public var mphfSeed: UInt64 { sections.mphfSeed }
    public var mphfOffset: UInt64 { sections.mphfOffset }
    public var mphfByteCount: UInt64 { sections.mphfByteCount }
    public var recordsOffset: UInt64 { sections.recordsOffset }
    public var recordsByteCount: UInt64 { sections.recordsByteCount }
    public var totalFileSize: UInt64 { sections.totalFileSize }
    public var mphfCRC32C: UInt32 { integrity.mphfCRC32C }
    public var recordsCRC32C: UInt32 { integrity.recordsCRC32C }
    public var payloadSHA256: [UInt8] { integrity.payloadSHA256 }
    public var headerCRC32C: UInt32 { integrity.headerCRC32C }
    public var isVariableLength: Bool { (flags & BWSTFormat.variableLengthFlag) != 0 }

    public func encodeHeaderPage() throws(BWSTError) -> [UInt8] {
        guard tokenizerSHA256.count == 32 else {
            throw .invalidConfiguration("tokenizerSHA256 must be 32 bytes")
        }
        guard payloadSHA256.count == 32 else {
            throw .invalidConfiguration("payloadSHA256 must be 32 bytes")
        }
        var page: [UInt8] = []
        page.reserveCapacity(BWSTFormat.headerPageBytes)
        page.append(contentsOf: BWSTFormat.magic)
        BWSTByteCodec.appendLE(version, to: &page)
        BWSTByteCodec.appendLE(flags, to: &page)
        page.append(contentsOf: tokenizerSHA256)
        page.append(minOrder)
        page.append(maxOrder)
        page.append(topK)
        page.append(0)
        BWSTByteCodec.appendLE(minCount, to: &page)
        BWSTByteCodec.appendLE(vocabSize, to: &page)
        BWSTByteCodec.appendLE(UInt32(0), to: &page)
        BWSTByteCodec.appendLE(contextCount, to: &page)
        BWSTByteCodec.appendLE(mphfSeed, to: &page)
        BWSTByteCodec.appendLE(mphfOffset, to: &page)
        BWSTByteCodec.appendLE(mphfByteCount, to: &page)
        BWSTByteCodec.appendLE(recordsOffset, to: &page)
        BWSTByteCodec.appendLE(recordsByteCount, to: &page)
        BWSTByteCodec.appendLE(totalFileSize, to: &page)
        BWSTByteCodec.appendLE(mphfCRC32C, to: &page)
        BWSTByteCodec.appendLE(recordsCRC32C, to: &page)
        page.append(contentsOf: payloadSHA256)
        let prefixCRC = BWSTChecksum.crc32c(RawSpan(elements: page.span))
        BWSTByteCodec.appendLE(prefixCRC, to: &page)
        if page.count < BWSTFormat.headerPageBytes {
            page.append(contentsOf: repeatElement(UInt8(0), count: BWSTFormat.headerPageBytes - page.count))
        }
        return page
    }
}

extension BWSTHeader {
    public static func decode(from raw: RawSpan) throws(BWSTError) -> BWSTHeader {
        guard raw.byteCount >= BWSTFormat.headerPageBytes else {
            throw .truncatedHeader(expected: BWSTFormat.headerPageBytes, actual: raw.byteCount)
        }
        for i in 0 ..< BWSTFormat.magic.count {
            let b = raw.unsafeLoadUnaligned(fromByteOffset: i, as: UInt8.self)
            guard b == BWSTFormat.magic[i] else { throw .badMagic }
        }
        let version: UInt32 = BWSTByteCodec.loadLE(raw, at: 8)
        guard version == BWSTFormat.currentVersion else { throw .unsupportedVersion(version) }
        let storedCRC: UInt32 = BWSTByteCodec.loadLE(raw, at: 160)
        let computedCRC = BWSTChecksum.crc32c(raw.extracting(0 ..< 160))
        guard storedCRC == computedCRC else { throw .corruptChecksum(section: "header") }
        let header = extractFields(from: raw, version: version, headerCRC32C: storedCRC)
        try header.validateLayout()
        return header
    }

    private static func extractFields(from raw: RawSpan, version: UInt32, headerCRC32C: UInt32) -> BWSTHeader {
        let corpus = BWSTCorpusSpec(
            tokenizerSHA256: BWSTByteCodec.copyBytes(raw, from: 16, count: 32),
            minOrder: raw.unsafeLoadUnaligned(fromByteOffset: 48, as: UInt8.self),
            maxOrder: raw.unsafeLoadUnaligned(fromByteOffset: 49, as: UInt8.self),
            topK: raw.unsafeLoadUnaligned(fromByteOffset: 50, as: UInt8.self),
            minCount: BWSTByteCodec.loadLE(raw, at: 52),
            vocabSize: BWSTByteCodec.loadLE(raw, at: 56)
        )
        let sections = BWSTSectionSpec(
            mphf: BWSTSectionSpec.MPHF(
                contextCount: BWSTByteCodec.loadLE(raw, at: 64),
                seed: BWSTByteCodec.loadLE(raw, at: 72),
                offset: BWSTByteCodec.loadLE(raw, at: 80),
                byteCount: BWSTByteCodec.loadLE(raw, at: 88)
            ),
            records: BWSTSectionSpec.Records(
                offset: BWSTByteCodec.loadLE(raw, at: 96),
                byteCount: BWSTByteCodec.loadLE(raw, at: 104),
                totalFileSize: BWSTByteCodec.loadLE(raw, at: 112)
            )
        )
        let integrity = BWSTIntegritySpec(
            mphfCRC32C: BWSTByteCodec.loadLE(raw, at: 120),
            recordsCRC32C: BWSTByteCodec.loadLE(raw, at: 124),
            payloadSHA256: BWSTByteCodec.copyBytes(raw, from: 128, count: 32),
            headerCRC32C: headerCRC32C
        )
        return BWSTHeader(
            version: version,
            flags: BWSTByteCodec.loadLE(raw, at: 12),
            corpus: corpus,
            sections: sections,
            integrity: integrity
        )
    }

    public func validateLayout() throws(BWSTError) {
        let align = UInt64(BWSTFormat.pageAlignment)
        guard mphfOffset % align == 0 else {
            throw .misalignedSection(name: "mphf", offset: mphfOffset, alignment: align)
        }
        guard recordsOffset % align == 0 else {
            throw .misalignedSection(name: "records", offset: recordsOffset, alignment: align)
        }
        guard totalFileSize % align == 0, totalFileSize >= UInt64(BWSTFormat.headerPageBytes) else {
            throw .misalignedSection(name: "file", offset: totalFileSize, alignment: align)
        }
        let mphfEnd = try checkedEnd(name: "mphf", offset: mphfOffset, count: mphfByteCount)
        let recordsEnd = try checkedEnd(name: "records", offset: recordsOffset, count: recordsByteCount)
        guard mphfOffset >= UInt64(BWSTFormat.headerPageBytes) else {
            throw .sectionOutOfBounds(name: "mphf", offset: mphfOffset, byteCount: mphfByteCount, totalBytes: totalFileSize)
        }
        guard recordsOffset >= mphfEnd else {
            throw .sectionOutOfBounds(name: "records", offset: recordsOffset, byteCount: recordsByteCount, totalBytes: totalFileSize)
        }
        guard recordsEnd <= totalFileSize else {
            throw .sectionOutOfBounds(name: "records", offset: recordsOffset, byteCount: recordsByteCount, totalBytes: totalFileSize)
        }
    }

    private func checkedEnd(name: String, offset: UInt64, count: UInt64) throws(BWSTError) -> UInt64 {
        let (end, overflow) = offset.addingReportingOverflow(count)
        guard !overflow else { throw .integerOverflow }
        guard end <= totalFileSize else {
            throw .sectionOutOfBounds(name: name, offset: offset, byteCount: count, totalBytes: totalFileSize)
        }
        return end
    }
}

public enum BWSTByteCodec {
    public static func loadLE<T: FixedWidthInteger & BitwiseCopyable>(_ raw: RawSpan, at offset: Int) -> T {
        T(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: offset, as: T.self))
    }

    public static func appendLE<T: FixedWidthInteger>(_ value: T, to buffer: inout [UInt8]) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { buffer.append(contentsOf: $0) }
    }

    public static func writeLE<T: FixedWidthInteger>(_ value: T, into buffer: inout [UInt8], at offset: Int) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { raw in
            for i in 0 ..< MemoryLayout<T>.size {
                buffer[offset + i] = raw[i]
            }
        }
    }

    public static func copyBytes(_ raw: RawSpan, from offset: Int, count: Int) -> [UInt8] {
        var out: [UInt8] = []
        out.reserveCapacity(count)
        for i in 0 ..< count {
            out.append(raw.unsafeLoadUnaligned(fromByteOffset: offset + i, as: UInt8.self))
        }
        return out
    }
}
