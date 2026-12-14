import CryptoKit
import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

public enum BWSTValidationMode: Sendable, Equatable {
    case full
    case headerAndIndex
}

struct WSCFileDescriptor: ~Copyable {
    private var rawDescriptor: Int32

    init(opening url: URL, noCache: Bool) throws(BWSTError) {
        let resolved = url.resolvingSymlinksInPath().path
        let opened = open(resolved, O_RDONLY)
        guard opened >= 0 else {
            throw .ioFailure("open failed for \(url.lastPathComponent): errno \(errno)")
        }
        if noCache {
            #if canImport(Darwin)
            _ = fcntl(opened, F_NOCACHE, 1)
            #endif
        }
        rawDescriptor = opened
    }

    var descriptor: Int32 { rawDescriptor }

    borrowing func regularFileSize() throws(BWSTError) -> UInt64 {
        var st = stat()
        guard rawDescriptor >= 0, fstat(rawDescriptor, &st) == 0 else {
            throw .ioFailure("fstat failed: errno \(errno)")
        }
        guard (st.st_mode & S_IFMT) == S_IFREG, st.st_size >= 0 else {
            throw .ioFailure("archive path is not a regular file")
        }
        return UInt64(st.st_size)
    }

    borrowing func enableNoCache() {
        #if canImport(Darwin)
        if rawDescriptor >= 0 {
            _ = fcntl(rawDescriptor, F_NOCACHE, 1)
        }
        #endif
    }

    static func preadUpTo(
        descriptor: Int32,
        into buffer: UnsafeMutableRawBufferPointer,
        atOffset offset: Int64
    ) throws(BWSTError) -> Int {
        guard descriptor >= 0 else {
            throw .ioFailure("file descriptor is closed")
        }
        guard let base = buffer.baseAddress, buffer.count > 0 else {
            return 0
        }
        var done = 0
        while done < buffer.count {
            let n = pread(descriptor, base.advanced(by: done), buffer.count - done, off_t(offset) + off_t(done))
            if n < 0 {
                if errno == EINTR { continue }
                throw .ioFailure("pread failed at \(offset): errno \(errno)")
            }
            if n == 0 {
                return done
            }
            done += n
        }
        return done
    }

    static func preadExact(
        descriptor: Int32,
        into buffer: UnsafeMutableRawBufferPointer,
        atOffset offset: Int64
    ) throws(BWSTError) {
        let count = try preadUpTo(descriptor: descriptor, into: buffer, atOffset: offset)
        guard count == buffer.count else {
            throw .ioFailure("unexpected EOF in pread at \(offset)")
        }
    }

    consuming func close() {
        let fd = rawDescriptor
        rawDescriptor = -1
        if fd >= 0 {
            _ = Self.closeRaw(fd)
        }
    }

    private static func closeRaw(_ descriptor: Int32) -> Int32 {
        #if canImport(Darwin)
        Darwin.close(descriptor)
        #elseif canImport(Glibc)
        Glibc.close(descriptor)
        #endif
    }

    deinit {
        if rawDescriptor >= 0 {
            _ = Self.closeRaw(rawDescriptor)
        }
    }
}

struct BWSTMappedRegion: ~Copyable {
    private var baseAddress: UnsafeRawPointer?
    private(set) var byteCount: Int

    init(descriptor: Int32, byteCount: Int) throws(BWSTError) {
        guard byteCount >= BWSTFormat.headerPageBytes else {
            throw .truncatedHeader(expected: BWSTFormat.headerPageBytes, actual: byteCount)
        }
        let mapped = mmap(nil, byteCount, PROT_READ, MAP_SHARED, descriptor, 0)
        guard mapped != MAP_FAILED, let mapped else {
            throw .ioFailure("mmap failed: errno \(errno)")
        }
        baseAddress = UnsafeRawPointer(mapped)
        self.byteCount = byteCount
    }

    borrowing func withRawSpan<R, E: Error>(_ body: (RawSpan) throws(E) -> R) throws(E) -> R {
        guard let baseAddress, byteCount > 0 else {
            return try body(RawSpan())
        }
        let span = RawSpan(_unsafeStart: baseAddress, byteCount: byteCount)
        return try body(span)
    }

    borrowing func adviseDontNeed(offset: Int, count: Int) {
        guard let baseAddress, offset >= 0, count > 0, offset + count <= byteCount else {
            return
        }
        let mutable = UnsafeMutableRawPointer(mutating: baseAddress.advanced(by: offset))
        #if canImport(Darwin)
        _ = madvise(mutable, count, MADV_DONTNEED)
        #elseif canImport(Glibc)
        _ = madvise(mutable, count, Int32(MADV_DONTNEED))
        #endif
    }

    enum LookupOutcome: Sendable {
        case found(WSCContextEntry)
        case missing
    }

    borrowing func lookupContext(
        _ contextTokens: [UInt32],
        header: BWSTHeader,
        mphf: SwiftMPHF
    ) throws(BWSTError) -> LookupOutcome {
        guard let resolved = BWSTRecordDecoder.slotForContext(contextTokens, header: header, mphf: mphf) else {
            return .missing
        }
        let entry = try withRawSpan { raw throws(BWSTError) -> WSCContextEntry? in
            try BWSTRecordDecoder.decodeFromMappedSpan(raw, slot: resolved.slot, expectedFP: resolved.fp32, header: header)
        }
        if let entry {
            return .found(entry)
        }
        return .missing
    }

    consuming func close() {
        if let baseAddress {
            _ = munmap(UnsafeMutableRawPointer(mutating: baseAddress), byteCount)
            self.baseAddress = nil
            byteCount = 0
        }
    }

    deinit {
        if let baseAddress {
            _ = munmap(UnsafeMutableRawPointer(mutating: baseAddress), byteCount)
        }
    }
}

enum BWSTRecordDecoder {
    static let maxRecordBytes = BWSTFormat.recordHeaderBytes + BWSTFormat.maxContinuations * 4

    static func variableIndexBytes(contextCount: UInt64) throws(BWSTError) -> UInt64 {
        guard contextCount > 0 else { return 0 }
        let blockCount = (contextCount - 1) / 64 + 1
        let (blockBytes, ov1) = blockCount.multipliedReportingOverflow(by: 8)
        let (slotBytes, ov2) = contextCount.multipliedReportingOverflow(by: 2)
        let (rawBytes, ov3) = blockBytes.addingReportingOverflow(slotBytes)
        guard !ov1, !ov2, !ov3 else { throw .integerOverflow }
        return try BWSTFormat.alignUp(rawBytes, to: 16)
    }

    static func validateHeaderMetadata(_ header: BWSTHeader, fileSize: UInt64) throws(BWSTError) {
        guard fileSize == header.totalFileSize else {
            throw .sectionOutOfBounds(name: "file", offset: 0, byteCount: header.totalFileSize, totalBytes: fileSize)
        }
        guard header.minOrder >= 1, header.maxOrder >= header.minOrder, header.maxOrder <= 8 else {
            throw .invalidConfiguration("invalid n-gram order range \(header.minOrder)...\(header.maxOrder)")
        }
        guard header.topK >= 1, Int(header.topK) <= BWSTFormat.maxContinuations else {
            throw .invalidConfiguration("invalid topK \(header.topK)")
        }
        guard Int(exactly: header.totalFileSize) != nil,
              Int(exactly: header.mphfOffset) != nil,
              Int(exactly: header.mphfByteCount) != nil,
              Int(exactly: header.recordsOffset) != nil,
              Int(exactly: header.recordsByteCount) != nil,
              header.contextCount <= UInt64(Int.max)
        else { throw .integerOverflow }
        try validateRecordsBounds(header)
    }

    private static func validateRecordsBounds(_ header: BWSTHeader) throws(BWSTError) {
        if header.isVariableLength {
            let indexBytes = try variableIndexBytes(contextCount: header.contextCount)
            guard header.recordsByteCount >= indexBytes else {
                throw .sectionOutOfBounds(name: "recordsIndex", offset: header.recordsOffset, byteCount: indexBytes, totalBytes: header.recordsByteCount)
            }
            return
        }
        let stride = UInt64(BWSTFormat.recordHeaderBytes + Int(header.topK) * 4)
        let (expected, overflow) = header.contextCount.multipliedReportingOverflow(by: stride)
        guard !overflow else { throw .integerOverflow }
        guard header.recordsByteCount >= expected else {
            throw .sectionOutOfBounds(name: "records", offset: header.recordsOffset, byteCount: expected, totalBytes: header.recordsByteCount)
        }
    }

    static func slotForContext(
        _ contextTokens: [UInt32],
        header: BWSTHeader,
        mphf: SwiftMPHF
    ) -> (slot: Int, fp32: UInt32)? {
        let order = contextTokens.count + 1
        guard !contextTokens.isEmpty,
              header.contextCount > 0,
              order >= Int(header.minOrder),
              order <= Int(header.maxOrder)
        else { return nil }
        let keyHash = BWSTHash.contextKey(contextTokens.span)
        let expectedFP = BWSTHash.fingerprint32(contextTokens.span)
        guard let slot = mphf.index(for: keyHash),
              slot >= 0,
              UInt64(slot) < header.contextCount
        else { return nil }
        return (slot, expectedFP)
    }

    static func decodeFromMappedSpan(
        _ raw: RawSpan,
        slot: Int,
        expectedFP: UInt32,
        header: BWSTHeader
    ) throws(BWSTError) -> WSCContextEntry? {
        let recordsEnd = header.recordsOffset + header.recordsByteCount
        let (recordOffset, minStart) = try resolveMappedOffset(raw, slot: slot, header: header, recordsEnd: recordsEnd)
        let (endHeader, ov) = recordOffset.addingReportingOverflow(UInt64(BWSTFormat.recordHeaderBytes))
        guard !ov, recordOffset >= minStart, endHeader <= recordsEnd else {
            throw .sectionOutOfBounds(name: "recordHeader", offset: recordOffset, byteCount: UInt64(BWSTFormat.recordHeaderBytes), totalBytes: recordsEnd)
        }
        let baseOffset = Int(recordOffset)
        return try decodeRecord(from: raw, at: baseOffset, maxEnd: Int(recordsEnd), expectedFP: expectedFP)
    }

    static func readFromDescriptor(
        _ descriptor: Int32,
        slot: Int,
        expectedFP: UInt32,
        header: BWSTHeader
    ) throws(BWSTError) -> WSCContextEntry? {
        let recordsEnd = header.recordsOffset + header.recordsByteCount
        let (recordOffset, minStart) = try resolveDescriptorOffset(descriptor, slot: slot, header: header, recordsEnd: recordsEnd)
        let (endHeader, ov) = recordOffset.addingReportingOverflow(UInt64(BWSTFormat.recordHeaderBytes))
        guard !ov, recordOffset >= minStart, endHeader <= recordsEnd else {
            throw .sectionOutOfBounds(name: "recordHeader", offset: recordOffset, byteCount: UInt64(BWSTFormat.recordHeaderBytes), totalBytes: recordsEnd)
        }
        let avail = Int(min(UInt64(maxRecordBytes), recordsEnd - recordOffset))
        var stackBuf = InlineArray<140, UInt8>(repeating: 0)
        var mutSpan = stackBuf.mutableSpan
        try mutSpan.withUnsafeMutableBufferPointer { buf throws(BWSTError) in
            let prefix = UnsafeMutableRawBufferPointer(start: buf.baseAddress, count: avail)
            try WSCFileDescriptor.preadExact(descriptor: descriptor, into: prefix, atOffset: Int64(recordOffset))
        }
        let readSpan = RawSpan(elements: stackBuf.span).extracting(0 ..< avail)
        return try decodeRecord(from: readSpan, at: 0, maxEnd: avail, expectedFP: expectedFP)
    }
}

extension BWSTRecordDecoder {
    private static func resolveMappedOffset(
        _ raw: RawSpan,
        slot: Int,
        header: BWSTHeader,
        recordsEnd: UInt64
    ) throws(BWSTError) -> (offset: UInt64, minStart: UInt64) {
        if !header.isVariableLength {
            return try fixedOffset(slot: slot, header: header)
        }
        let indexBytes = try variableIndexBytes(contextCount: header.contextCount)
        let blockCount = (Int(header.contextCount) + 63) / 64
        let baseField = Int(header.recordsOffset) + (slot >> 6) * 8
        let withinField = Int(header.recordsOffset) + blockCount * 8 + slot * 2
        guard baseField + 8 <= Int(recordsEnd), withinField + 2 <= Int(recordsEnd) else {
            throw .sectionOutOfBounds(name: "recordsIndex", offset: header.recordsOffset, byteCount: indexBytes, totalBytes: recordsEnd)
        }
        let blockBase: UInt64 = BWSTByteCodec.loadLE(raw, at: baseField)
        let wordOffset: UInt16 = BWSTByteCodec.loadLE(raw, at: withinField)
        return try checkedVariableOffset(header: header, indexBytes: indexBytes, blockBase: blockBase, wordOffset: wordOffset)
    }

    private static func resolveDescriptorOffset(
        _ descriptor: Int32,
        slot: Int,
        header: BWSTHeader,
        recordsEnd: UInt64
    ) throws(BWSTError) -> (offset: UInt64, minStart: UInt64) {
        if !header.isVariableLength {
            return try fixedOffset(slot: slot, header: header)
        }
        let indexBytes = try variableIndexBytes(contextCount: header.contextCount)
        let blockCount = (Int(header.contextCount) + 63) / 64
        let baseField = header.recordsOffset + UInt64((slot >> 6) * 8)
        let withinField = header.recordsOffset + UInt64(blockCount * 8 + slot * 2)
        guard baseField + 8 <= recordsEnd, withinField + 2 <= recordsEnd else {
            throw .sectionOutOfBounds(name: "recordsIndex", offset: header.recordsOffset, byteCount: indexBytes, totalBytes: recordsEnd)
        }
        var baseBuf = InlineArray<8, UInt8>(repeating: 0)
        var baseMut = baseBuf.mutableSpan
        try baseMut.withUnsafeMutableBufferPointer { buf throws(BWSTError) in
            try WSCFileDescriptor.preadExact(descriptor: descriptor, into: UnsafeMutableRawBufferPointer(buf), atOffset: Int64(baseField))
        }
        var withinBuf = InlineArray<2, UInt8>(repeating: 0)
        var withinMut = withinBuf.mutableSpan
        try withinMut.withUnsafeMutableBufferPointer { buf throws(BWSTError) in
            try WSCFileDescriptor.preadExact(descriptor: descriptor, into: UnsafeMutableRawBufferPointer(buf), atOffset: Int64(withinField))
        }
        let blockBase: UInt64 = BWSTByteCodec.loadLE(RawSpan(elements: baseBuf.span), at: 0)
        let wordOffset: UInt16 = BWSTByteCodec.loadLE(RawSpan(elements: withinBuf.span), at: 0)
        return try checkedVariableOffset(header: header, indexBytes: indexBytes, blockBase: blockBase, wordOffset: wordOffset)
    }

    private static func fixedOffset(slot: Int, header: BWSTHeader) throws(BWSTError) -> (UInt64, UInt64) {
        let stride = UInt64(BWSTFormat.recordHeaderBytes + Int(header.topK) * 4)
        let (delta, ov1) = UInt64(slot).multipliedReportingOverflow(by: stride)
        let (offset, ov2) = header.recordsOffset.addingReportingOverflow(delta)
        guard !ov1, !ov2 else { throw .integerOverflow }
        return (offset, header.recordsOffset)
    }

    private static func checkedVariableOffset(
        header: BWSTHeader,
        indexBytes: UInt64,
        blockBase: UInt64,
        wordOffset: UInt16
    ) throws(BWSTError) -> (UInt64, UInt64) {
        let (rel, ov1) = blockBase.addingReportingOverflow(UInt64(wordOffset) * 4)
        let (offset, ov2) = header.recordsOffset.addingReportingOverflow(rel)
        let (minStart, ov3) = header.recordsOffset.addingReportingOverflow(indexBytes)
        guard !ov1, !ov2, !ov3 else { throw .integerOverflow }
        return (offset, minStart)
    }

    private static func decodeRecord(
        from raw: RawSpan,
        at baseOffset: Int,
        maxEnd: Int,
        expectedFP: UInt32
    ) throws(BWSTError) -> WSCContextEntry? {
        let recHeader = try BWSTRecordHeader.decode(from: raw, at: baseOffset)
        guard recHeader.fp32 == expectedFP else { return nil }
        let activeCount = Int(recHeader.count)
        guard activeCount <= BWSTFormat.maxContinuations else {
            throw .invalidConfiguration("record continuation count \(activeCount) exceeds \(BWSTFormat.maxContinuations)")
        }
        let payloadStart = baseOffset + BWSTFormat.recordHeaderBytes
        let payloadEnd = payloadStart + activeCount * 4
        guard payloadEnd <= maxEnd, payloadEnd <= raw.byteCount else {
            throw .sectionOutOfBounds(name: "recordPayload", offset: UInt64(baseOffset), byteCount: UInt64(BWSTFormat.recordHeaderBytes + activeCount * 4), totalBytes: UInt64(maxEnd))
        }
        var entries = InlineArray<32, PackedContinuation>(repeating: PackedContinuation(rawValue: 0))
        for i in 0 ..< activeCount {
            entries[i] = PackedContinuation(rawValue: BWSTByteCodec.loadLE(raw, at: payloadStart + i * 4))
        }
        return WSCContextEntry(header: recHeader, entries: entries)
    }
}

public actor BWSTArchive {
    public nonisolated let url: URL
    public nonisolated let header: BWSTHeader
    public nonisolated let mphf: SwiftMPHF
    private var mapping: BWSTMappedRegion?
    private var isClosing = false

    public nonisolated var minOrder: Int { Int(header.minOrder) }
    public nonisolated var maxOrder: Int { Int(header.maxOrder) }
    public var isClosed: Bool { mapping == nil || isClosing }

    private init(url: URL, header: BWSTHeader, mphf: SwiftMPHF, mapping: consuming BWSTMappedRegion) {
        self.url = url
        self.header = header
        self.mphf = mphf
        self.mapping = consume mapping
    }

    public static func open(
        url: URL,
        expectedTokenizerSHA256: [UInt8]? = nil,
        validation: BWSTValidationMode = .full
    ) throws(BWSTError) -> BWSTArchive {
        let fd = try WSCFileDescriptor(opening: url, noCache: false)
        let fileSize = try fd.regularFileSize()
        guard fileSize >= UInt64(BWSTFormat.headerPageBytes) else {
            throw .truncatedHeader(expected: BWSTFormat.headerPageBytes, actual: Int(clamping: fileSize))
        }
        guard let mappedBytes = Int(exactly: fileSize) else {
            throw .integerOverflow
        }
        let mapping = try BWSTMappedRegion(descriptor: fd.descriptor, byteCount: mappedBytes)
        let (header, mphf) = try decodeAndValidateHeader(
            mapping: mapping,
            fileSize: fileSize,
            expectedTokenizerSHA256: expectedTokenizerSHA256,
            adviseMPHF: validation == .headerAndIndex
        )
        if validation == .full {
            try verifyPayloadIntegrity(descriptor: fd, header: header)
        }
        fd.close()
        return BWSTArchive(url: url, header: header, mphf: mphf, mapping: consume mapping)
    }

    public func lookup(contextTokens: [UInt32]) throws(BWSTError) -> WSCContextEntry? {
        guard !isClosing,
              let outcome = try mapping?.lookupContext(contextTokens, header: header, mphf: mphf)
        else {
            throw .ioFailure("BWSTArchive is closed")
        }
        switch outcome {
        case .found(let entry):
            return entry
        case .missing:
            return nil
        }
    }

    public func close() async {
        withTaskCancellationShield {
            guard !isClosing else { return }
            isClosing = true
            if let region = mapping.take() {
                region.close()
            }
        }
    }
}

extension BWSTArchive {
    private static func decodeAndValidateHeader(
        mapping: borrowing BWSTMappedRegion,
        fileSize: UInt64,
        expectedTokenizerSHA256: [UInt8]?,
        adviseMPHF: Bool
    ) throws(BWSTError) -> (BWSTHeader, SwiftMPHF) {
        let result = try mapping.withRawSpan { raw throws(BWSTError) -> (BWSTHeader, SwiftMPHF) in
            let header = try BWSTHeader.decode(from: raw.extracting(0 ..< BWSTFormat.headerPageBytes))
            if let expectedTokenizerSHA256, header.tokenizerSHA256 != expectedTokenizerSHA256 {
                throw .tokenizerMismatch(
                    expectedHex: BWSTFormat.hexString(expectedTokenizerSHA256),
                    actualHex: BWSTFormat.hexString(header.tokenizerSHA256)
                )
            }
            try BWSTRecordDecoder.validateHeaderMetadata(header, fileSize: fileSize)
            let mphfStart = Int(header.mphfOffset)
            let mphfEnd = mphfStart + Int(header.mphfByteCount)
            let mphfSpan = raw.extracting(mphfStart ..< mphfEnd)
            guard BWSTChecksum.crc32c(mphfSpan) == header.mphfCRC32C else {
                throw .corruptChecksum(section: "mphf")
            }
            let mphf = try SwiftMPHF.decode(from: mphfSpan)
            guard mphf.count == header.contextCount else {
                throw .corruptChecksum(section: "mphf")
            }
            return (header, mphf)
        }
        if adviseMPHF {
            mapping.adviseDontNeed(offset: Int(result.0.mphfOffset), count: Int(result.0.mphfByteCount))
        }
        return result
    }

    private static func verifyPayloadIntegrity(
        descriptor: borrowing WSCFileDescriptor,
        header: BWSTHeader
    ) throws(BWSTError) {
        descriptor.enableNoCache()
        var sha = SHA256()
        var recordsState: UInt32 = 0xFFFF_FFFF
        var cursor = UInt64(BWSTFormat.headerPageBytes)
        let recordsStart = header.recordsOffset
        let recordsEnd = header.recordsOffset + header.recordsByteCount
        var chunkBuffer = [UInt8](repeating: 0, count: 65_536)
        while cursor < header.totalFileSize {
            let wanted = Int(min(UInt64(chunkBuffer.count), header.totalFileSize - cursor))
            var mutSpan = chunkBuffer.mutableSpan
            let readBytes = try mutSpan.withUnsafeMutableBufferPointer { raw throws(BWSTError) -> Int in
                let slice = UnsafeMutableRawBufferPointer(start: raw.baseAddress, count: wanted)
                return try WSCFileDescriptor.preadUpTo(descriptor: descriptor.descriptor, into: slice, atOffset: Int64(cursor))
            }
            guard readBytes > 0 else {
                throw .ioFailure("unexpected EOF verifying BWST payload at \(cursor)")
            }
            let span = RawSpan(elements: chunkBuffer.span).extracting(0 ..< readBytes)
            chunkBuffer.withUnsafeBytes { raw in
                sha.update(bufferPointer: UnsafeRawBufferPointer(start: raw.baseAddress, count: readBytes))
            }
            let end = cursor + UInt64(readBytes)
            if cursor < recordsEnd, end > recordsStart {
                let lo = Int(max(cursor, recordsStart) - cursor)
                let hi = Int(min(end, recordsEnd) - cursor)
                recordsState = BWSTChecksum.update(span.extracting(lo ..< hi), state: recordsState)
            }
            cursor = end
        }
        guard BWSTChecksum.finalize(recordsState) == header.recordsCRC32C else {
            throw .corruptChecksum(section: "records")
        }
        guard Array(sha.finalize()) == header.payloadSHA256 else {
            throw .corruptChecksum(section: "payloadSHA256")
        }
    }
}
