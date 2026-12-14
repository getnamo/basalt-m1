import CryptoKit
import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

public struct CompiledContextRecord: Sendable, Equatable {
    public let keyHash: UInt64
    public let header: BWSTRecordHeader
    public let entries: InlineArray<32, PackedContinuation>

    public var fp32: UInt32 { header.fp32 }
    public var contextCount: UInt32 { header.contextCount }
    public var topKMass: Float16 { header.topKMass }
    public var count: UInt8 { header.count }
    public var flags: UInt8 { header.flags }

    public init(keyHash: UInt64, header: BWSTRecordHeader, entries: InlineArray<32, PackedContinuation>) {
        self.keyHash = keyHash
        self.header = header
        self.entries = entries
    }

    public static func == (lhs: CompiledContextRecord, rhs: CompiledContextRecord) -> Bool {
        guard lhs.keyHash == rhs.keyHash, lhs.header == rhs.header else { return false }
        let n = min(Int(lhs.count), BWSTFormat.maxContinuations)
        for i in 0 ..< n {
            if lhs.entries[i] != rhs.entries[i] { return false }
        }
        return true
    }

    public func appendPayload(to buffer: inout [UInt8], fixedTopK: Int?) {
        header.appendEncoded(to: &buffer)
        let active = min(Int(count), BWSTFormat.maxContinuations)
        for i in 0 ..< active {
            BWSTByteCodec.appendLE(entries[i].rawValue, to: &buffer)
        }
        if let fixedTopK, fixedTopK > active {
            for _ in active ..< fixedTopK {
                BWSTByteCodec.appendLE(UInt32(0), to: &buffer)
            }
        }
    }

    public func writeBinary(to writer: inout BinaryFileWriter) throws(BWSTError) {
        try writer.appendLE(keyHash)
        try writer.appendLE(fp32)
        try writer.appendLE(contextCount)
        try writer.appendLE(topKMass.bitPattern)
        try writer.appendByte(count)
        try writer.appendByte(flags)
        let active = min(Int(count), BWSTFormat.maxContinuations)
        for i in 0 ..< active {
            try writer.appendLE(entries[i].rawValue)
        }
    }

    public static func readBinary(
        from reader: inout BinaryFileReader,
        scratch: inout [UInt8]
    ) throws(BWSTError) -> CompiledContextRecord? {
        guard try reader.readExact(into: &scratch, count: 20) else { return nil }
        let (keyHash, header) = try decodePrefix(scratch)
        let active = min(Int(header.count), BWSTFormat.maxContinuations)
        var entries = InlineArray<32, PackedContinuation>(repeating: PackedContinuation(rawValue: 0))
        if active > 0 {
            guard try reader.readExact(into: &scratch, count: active * 4) else {
                throw .ioFailure("unexpected EOF inside compiled context continuation list")
            }
            decodeEntries(scratch, count: active, into: &entries)
        }
        let clampedHeader = BWSTRecordHeader(
            fp32: header.fp32, contextCount: header.contextCount,
            topKMass: header.topKMass, count: UInt8(active), flags: header.flags
        )
        return CompiledContextRecord(keyHash: keyHash, header: clampedHeader, entries: entries)
    }

    private static func decodePrefix(_ bytes: borrowing [UInt8]) throws(BWSTError) -> (UInt64, BWSTRecordHeader) {
        let span = RawSpan(elements: bytes.span)
        let keyHash: UInt64 = BWSTByteCodec.loadLE(span, at: 0)
        let header = try BWSTRecordHeader.decode(from: span, at: 8)
        return (keyHash, header)
    }

    private static func decodeEntries(
        _ bytes: borrowing [UInt8],
        count: Int,
        into entries: inout InlineArray<32, PackedContinuation>
    ) {
        let entrySpan = RawSpan(elements: bytes.span)
        for i in 0 ..< count {
            entries[i] = PackedContinuation(rawValue: BWSTByteCodec.loadLE(entrySpan, at: i * 4))
        }
    }
}

public struct SlottedContextRecord: Sendable {
    public let slot: UInt64
    public let record: CompiledContextRecord

    public init(slot: UInt64, record: CompiledContextRecord) {
        self.slot = slot
        self.record = record
    }
}

public struct SlottedRecordCodec: ExternalRunCodec {
    public init() {}
    public var approxElementMemoryBytes: Int { 160 }

    public func isSortedBefore(_ lhs: SlottedContextRecord, _ rhs: SlottedContextRecord) -> Bool {
        lhs.slot < rhs.slot
    }

    public func write(_ item: SlottedContextRecord, to writer: inout BinaryFileWriter) throws(BWSTError) {
        try writer.appendLE(item.slot)
        try item.record.writeBinary(to: &writer)
    }

    public func read(from reader: inout BinaryFileReader, scratch: inout [UInt8]) throws(BWSTError) -> SlottedContextRecord? {
        guard try reader.readExact(into: &scratch, count: 8) else { return nil }
        let slot: UInt64 = BWSTByteCodec.loadLE(RawSpan(elements: scratch.span), at: 0)
        guard let record = try CompiledContextRecord.readBinary(from: &reader, scratch: &scratch) else {
            throw .ioFailure("unexpected EOF after slot in slotted record stream")
        }
        return SlottedContextRecord(slot: slot, record: record)
    }
}

public struct BWSTWriteMetadata: Sendable, Equatable {
    public let corpus: BWSTCorpusSpec
    public let variableLengthPayload: Bool

    public init(corpus: BWSTCorpusSpec, variableLengthPayload: Bool) {
        self.corpus = corpus
        self.variableLengthPayload = variableLengthPayload
    }
}

public struct BWSTWriteResult: Sendable, Equatable {
    public let header: BWSTHeader
    public let mphfByteCount: Int

    public init(header: BWSTHeader, mphfByteCount: Int) {
        self.header = header
        self.mphfByteCount = mphfByteCount
    }
}

public enum BWSTWriter {
    public static func write(
        to outputURL: URL,
        metadata: BWSTWriteMetadata,
        mphf: SwiftMPHF,
        slottedMerger: inout ExternalKWayMerger<SlottedRecordCodec>
    ) throws(BWSTError) -> BWSTWriteResult {
        let parentDir = outputURL.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: parentDir, withIntermediateDirectories: true)
        } catch {
            throw .ioFailure("cannot create parent directory \(parentDir.path): \(error.localizedDescription)")
        }
        let tempURL = parentDir.appending(path: ".\(outputURL.lastPathComponent).tmp.\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempURL) }
        var writer = try BinaryFileWriter(creating: tempURL.path)
        let layout = try writeSections(
            writer: &writer,
            metadata: metadata,
            mphf: mphf,
            slottedMerger: &slottedMerger
        )
        try writer.flush()
        let checksums = try computeChecksums(path: tempURL.path, layout: layout)
        let header = BWSTHeader(
            flags: metadata.variableLengthPayload ? BWSTFormat.variableLengthFlag : 0,
            corpus: metadata.corpus,
            sections: BWSTSectionSpec(
                mphf: BWSTSectionSpec.MPHF(
                    contextCount: mphf.count,
                    seed: mphf.seed,
                    offset: layout.mphfOffset,
                    byteCount: layout.mphfByteCount
                ),
                records: BWSTSectionSpec.Records(
                    offset: layout.recordsOffset,
                    byteCount: layout.recordsByteCount,
                    totalFileSize: layout.totalFileSize
                )
            ),
            integrity: BWSTIntegritySpec(
                mphfCRC32C: checksums.mphfCRC,
                recordsCRC32C: checksums.recordsCRC,
                payloadSHA256: checksums.payloadSHA256
            )
        )
        let headerPage = try header.encodeHeaderPage()
        try writer.pwriteAll(headerPage, atOffset: 0)
        try writer.syncAndClose(fullFsync: true)
        let decodedHeader = try BWSTHeader.decode(from: RawSpan(elements: headerPage.span))
        if rename(tempURL.path, outputURL.path) != 0 {
            throw .ioFailure("atomic rename failed for \(outputURL.path): errno \(errno)")
        }
        return BWSTWriteResult(header: decodedHeader, mphfByteCount: Int(layout.mphfByteCount))
    }

    public struct SectionLayout: Sendable {
        public let mphfOffset: UInt64
        public let mphfByteCount: UInt64
        public let recordsOffset: UInt64
        public let recordsByteCount: UInt64
        public let totalFileSize: UInt64
    }
}

extension BWSTWriter {
    private static func writeSections(
        writer: inout BinaryFileWriter,
        metadata: BWSTWriteMetadata,
        mphf: SwiftMPHF,
        slottedMerger: inout ExternalKWayMerger<SlottedRecordCodec>
    ) throws(BWSTError) -> SectionLayout {
        try writer.appendZeros(count: BWSTFormat.headerPageBytes)
        let mphfOffset = writer.currentOffset
        let mphfBytes = mphf.encode()
        try writer.appendBytes(mphfBytes)
        let mphfEnd = try BWSTFormat.alignUp(writer.currentOffset)
        try writer.appendZeros(count: Int(mphfEnd - writer.currentOffset))
        let recordsOffset = writer.currentOffset
        let recordsByteCount: UInt64
        if metadata.variableLengthPayload {
            recordsByteCount = try writeVariableLengthRecords(
                writer: &writer,
                recordsOffset: recordsOffset,
                contextCount: Int(mphf.count),
                slottedMerger: &slottedMerger
            )
        } else {
            recordsByteCount = try writeFixedLengthRecords(
                writer: &writer,
                fixedTopK: Int(metadata.corpus.topK),
                slottedMerger: &slottedMerger
            )
        }
        let totalFileSize = try BWSTFormat.alignUp(writer.currentOffset)
        try writer.appendZeros(count: Int(totalFileSize - writer.currentOffset))
        return SectionLayout(
            mphfOffset: mphfOffset,
            mphfByteCount: UInt64(mphfBytes.count),
            recordsOffset: recordsOffset,
            recordsByteCount: recordsByteCount,
            totalFileSize: totalFileSize
        )
    }

    private static func writeVariableLengthRecords(
        writer: inout BinaryFileWriter,
        recordsOffset: UInt64,
        contextCount: Int,
        slottedMerger: inout ExternalKWayMerger<SlottedRecordCodec>
    ) throws(BWSTError) -> UInt64 {
        let blockCount = (contextCount + 63) / 64
        let indexRawBytes = blockCount * 8 + contextCount * 2
        let indexAlignedBytes = BWSTFormat.alignUp(indexRawBytes, to: 16)
        try writer.appendZeros(count: indexAlignedBytes)
        var blockBases = [UInt64](repeating: 0, count: blockCount)
        var withinWords = [UInt16](repeating: 0, count: contextCount)
        var relativeCursor = UInt64(indexAlignedBytes)
        var scratch: [UInt8] = []
        scratch.reserveCapacity(160)
        var expectedSlot = 0
        while let slotted = try slottedMerger.next() {
            guard slotted.slot == UInt64(expectedSlot), expectedSlot < contextCount else {
                throw .invalidConfiguration("slot sequence mismatch during BWST write")
            }
            if (expectedSlot & 63) == 0 {
                blockBases[expectedSlot >> 6] = relativeCursor
            }
            let deltaBytes = relativeCursor - blockBases[expectedSlot >> 6]
            withinWords[expectedSlot] = UInt16(deltaBytes >> 2)
            scratch.removeAll(keepingCapacity: true)
            slotted.record.appendPayload(to: &scratch, fixedTopK: nil)
            try writer.appendBytes(scratch)
            relativeCursor &+= UInt64(scratch.count)
            expectedSlot += 1
        }
        guard expectedSlot == contextCount else {
            throw .invalidConfiguration("expected \(contextCount) records, wrote \(expectedSlot)")
        }
        var indexBuffer: [UInt8] = []
        indexBuffer.reserveCapacity(indexAlignedBytes)
        for base in blockBases { BWSTByteCodec.appendLE(base, to: &indexBuffer) }
        for word in withinWords { BWSTByteCodec.appendLE(word, to: &indexBuffer) }
        if indexBuffer.count < indexAlignedBytes {
            indexBuffer.append(contentsOf: repeatElement(UInt8(0), count: indexAlignedBytes - indexBuffer.count))
        }
        try writer.pwriteAll(indexBuffer, atOffset: Int64(recordsOffset))
        return relativeCursor
    }

    private static func writeFixedLengthRecords(
        writer: inout BinaryFileWriter,
        fixedTopK: Int,
        slottedMerger: inout ExternalKWayMerger<SlottedRecordCodec>
    ) throws(BWSTError) -> UInt64 {
        let start = writer.currentOffset
        var scratch: [UInt8] = []
        scratch.reserveCapacity(BWSTFormat.recordHeaderBytes + fixedTopK * 4)
        while let slotted = try slottedMerger.next() {
            scratch.removeAll(keepingCapacity: true)
            slotted.record.appendPayload(to: &scratch, fixedTopK: fixedTopK)
            try writer.appendBytes(scratch)
        }
        return writer.currentOffset - start
    }
}

extension BWSTWriter {
    public static func computeChecksums(
        path: String,
        mphfOffset: UInt64,
        mphfByteCount: UInt64,
        recordsOffset: UInt64,
        recordsByteCount: UInt64,
        totalFileSize: UInt64
    ) throws(BWSTError) -> (mphfCRC: UInt32, recordsCRC: UInt32, payloadSHA256: [UInt8]) {
        var reader = try BinaryFileReader(opening: path)
        try reader.seek(toOffset: Int64(BWSTFormat.headerPageBytes))
        var sha = SHA256()
        var mphfState: UInt32 = 0xFFFF_FFFF
        var recordsState: UInt32 = 0xFFFF_FFFF
        var cursor = UInt64(BWSTFormat.headerPageBytes)
        let mphfEnd = mphfOffset + mphfByteCount
        let recordsEnd = recordsOffset + recordsByteCount
        var chunkBuffer: [UInt8] = []
        while cursor < totalFileSize {
            let chunk = Int(min(UInt64(65_536), totalFileSize - cursor))
            let readBytes = try reader.readAvailable(into: &chunkBuffer, upTo: chunk)
            if readBytes == 0 { break }
            let span = RawSpan(elements: chunkBuffer.span).extracting(0 ..< readBytes)
            chunkBuffer.withUnsafeBytes { ptr in
                sha.update(bufferPointer: UnsafeRawBufferPointer(start: ptr.baseAddress, count: readBytes))
            }
            let start = cursor
            let end = cursor + UInt64(readBytes)
            if start < mphfEnd, end > mphfOffset {
                let lo = Int(max(start, mphfOffset) - start)
                let hi = Int(min(end, mphfEnd) - start)
                mphfState = BWSTChecksum.update(span.extracting(lo ..< hi), state: mphfState)
            }
            if start < recordsEnd, end > recordsOffset {
                let lo = Int(max(start, recordsOffset) - start)
                let hi = Int(min(end, recordsEnd) - start)
                recordsState = BWSTChecksum.update(span.extracting(lo ..< hi), state: recordsState)
            }
            cursor &+= UInt64(readBytes)
        }
        reader.close()
        guard cursor == totalFileSize else {
            throw .ioFailure("unexpected EOF computing BWST checksums")
        }
        return (
            BWSTChecksum.finalize(mphfState),
            BWSTChecksum.finalize(recordsState),
            Array(sha.finalize())
        )
    }

    private static func computeChecksums(
        path: String,
        layout: SectionLayout
    ) throws(BWSTError) -> (mphfCRC: UInt32, recordsCRC: UInt32, payloadSHA256: [UInt8]) {
        try computeChecksums(
            path: path,
            mphfOffset: layout.mphfOffset,
            mphfByteCount: layout.mphfByteCount,
            recordsOffset: layout.recordsOffset,
            recordsByteCount: layout.recordsByteCount,
            totalFileSize: layout.totalFileSize
        )
    }
}

public enum BWSTVerifier {
    public static func verify(url: URL, expectedTokenizerSHA256: [UInt8]? = nil) throws(BWSTError) -> (header: BWSTHeader, mphf: SwiftMPHF) {
        let resolvedURL = url.resolvingSymlinksInPath()
        var reader = try BinaryFileReader(opening: resolvedURL.path)
        var headerBytes: [UInt8] = []
        guard try reader.readExact(into: &headerBytes, count: BWSTFormat.headerPageBytes) else {
            throw .truncatedHeader(expected: BWSTFormat.headerPageBytes, actual: 0)
        }
        let header = try BWSTHeader.decode(from: RawSpan(elements: headerBytes.span))
        if let expected = expectedTokenizerSHA256, header.tokenizerSHA256 != expected {
            throw .tokenizerMismatch(
                expectedHex: BWSTFormat.hexString(expected),
                actualHex: BWSTFormat.hexString(header.tokenizerSHA256)
            )
        }
        let attrs = try? FileManager.default.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)
        let actualSize = (attrs?[.size] as? NSNumber)?.uint64Value ?? 0
        guard actualSize == header.totalFileSize else {
            throw .sectionOutOfBounds(name: "file", offset: 0, byteCount: header.totalFileSize, totalBytes: actualSize)
        }
        var mphfBuf: [UInt8] = []
        let mphfCount = Int(header.mphfByteCount)
        try reader.preadExact(into: &mphfBuf, count: mphfCount, atOffset: Int64(header.mphfOffset))
        let mphf = try SwiftMPHF.decode(from: RawSpan(elements: mphfBuf.span.extracting(0 ..< mphfCount)))
        reader.close()
        let checksums = try BWSTWriter.computeChecksums(
            path: resolvedURL.path,
            mphfOffset: header.mphfOffset,
            mphfByteCount: header.mphfByteCount,
            recordsOffset: header.recordsOffset,
            recordsByteCount: header.recordsByteCount,
            totalFileSize: header.totalFileSize
        )
        guard checksums.mphfCRC == header.mphfCRC32C else { throw .corruptChecksum(section: "mphf") }
        guard checksums.recordsCRC == header.recordsCRC32C else { throw .corruptChecksum(section: "records") }
        guard checksums.payloadSHA256 == header.payloadSHA256 else { throw .corruptChecksum(section: "payloadSHA256") }
        return (header, mphf)
    }

    public static func lookup(
        context: [UInt32],
        in url: URL,
        header: BWSTHeader,
        mphf: SwiftMPHF
    ) throws(BWSTError) -> WSCContextEntry? {
        guard !context.isEmpty, header.contextCount > 0 else { return nil }
        let keyHash = BWSTHash.contextKey(context)
        let expectedFP = BWSTHash.fingerprint32(context)
        guard let slot = mphf.index(for: keyHash) else { return nil }
        var reader = try BinaryFileReader(opening: url.path)
        let recordOffset = try resolveRecordOffset(
            slot: slot,
            header: header,
            reader: &reader
        )
        var recHeaderBuf: [UInt8] = []
        try reader.preadExact(into: &recHeaderBuf, count: BWSTFormat.recordHeaderBytes, atOffset: recordOffset)
        let recHeader = try BWSTRecordHeader.decode(from: RawSpan(elements: recHeaderBuf.span), at: 0)
        guard recHeader.fp32 == expectedFP else {
            reader.close()
            return nil
        }
        let activeCount = min(Int(recHeader.count), BWSTFormat.maxContinuations)
        var entries = InlineArray<32, PackedContinuation>(repeating: PackedContinuation(rawValue: 0))
        if activeCount > 0 {
            var payloadBuf: [UInt8] = []
            try reader.preadExact(into: &payloadBuf, count: activeCount * 4, atOffset: recordOffset + Int64(BWSTFormat.recordHeaderBytes))
            let span = RawSpan(elements: payloadBuf.span)
            for i in 0 ..< activeCount {
                entries[i] = PackedContinuation(rawValue: BWSTByteCodec.loadLE(span, at: i * 4))
            }
        }
        reader.close()
        return WSCContextEntry(header: recHeader, entries: entries)
    }

    private static func resolveRecordOffset(
        slot: Int,
        header: BWSTHeader,
        reader: inout BinaryFileReader
    ) throws(BWSTError) -> Int64 {
        if !header.isVariableLength {
            let stride = BWSTFormat.recordHeaderBytes + Int(header.topK) * 4
            return Int64(header.recordsOffset) + Int64(slot * stride)
        }
        let blockCount = (Int(header.contextCount) + 63) / 64
        var baseBuf: [UInt8] = []
        let baseOffset = Int64(header.recordsOffset) + Int64((slot >> 6) * 8)
        try reader.preadExact(into: &baseBuf, count: 8, atOffset: baseOffset)
        let blockBase: UInt64 = BWSTByteCodec.loadLE(RawSpan(elements: baseBuf.span), at: 0)
        var withinBuf: [UInt8] = []
        let withinOffset = Int64(header.recordsOffset) + Int64(blockCount * 8 + slot * 2)
        try reader.preadExact(into: &withinBuf, count: 2, atOffset: withinOffset)
        let wordOffset: UInt16 = BWSTByteCodec.loadLE(RawSpan(elements: withinBuf.span), at: 0)
        return Int64(header.recordsOffset + blockBase + UInt64(wordOffset) * 4)
    }
}
