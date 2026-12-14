import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

public struct FixedNGram: Sendable, Equatable {
    public let count: UInt8
    public var tokens: InlineArray<8, UInt32>

    public init(count: Int, tokens: InlineArray<8, UInt32> = InlineArray(repeating: 0)) {
        self.count = UInt8(count)
        self.tokens = tokens
    }

    public subscript(index: Int) -> UInt32 {
        get { tokens[index] }
        set { tokens[index] = newValue }
    }

    public static func == (lhs: FixedNGram, rhs: FixedNGram) -> Bool {
        guard lhs.count == rhs.count else { return false }
        for i in 0 ..< Int(lhs.count) {
            if lhs.tokens[i] != rhs.tokens[i] { return false }
        }
        return true
    }

    public static func lessForward(_ lhs: FixedNGram, _ rhs: FixedNGram) -> Bool {
        let limit = min(Int(lhs.count), Int(rhs.count))
        for i in 0 ..< limit {
            let a = lhs.tokens[i]
            let b = rhs.tokens[i]
            if a != b { return a < b }
        }
        return lhs.count < rhs.count
    }

    public static func lessLeftContextLast(_ lhs: FixedNGram, _ rhs: FixedNGram) -> Bool {
        let len = Int(lhs.count)
        guard len == Int(rhs.count), len > 1 else {
            return lessForward(lhs, rhs)
        }
        for i in 1 ..< len {
            let a = lhs.tokens[i]
            let b = rhs.tokens[i]
            if a != b { return a < b }
        }
        return lhs.tokens[0] < rhs.tokens[0]
    }

    public static func equalSlice(_ lhs: FixedNGram, lhsRange: Range<Int>, _ rhs: FixedNGram, rhsRange: Range<Int>) -> Bool {
        guard lhsRange.count == rhsRange.count else { return false }
        for offset in 0 ..< lhsRange.count {
            if lhs.tokens[lhsRange.lowerBound + offset] != rhs.tokens[rhsRange.lowerBound + offset] {
                return false
            }
        }
        return true
    }

    public static func lessSlice(_ lhs: FixedNGram, lhsRange: Range<Int>, _ rhs: FixedNGram, rhsRange: Range<Int>) -> Bool {
        let limit = min(lhsRange.count, rhsRange.count)
        for offset in 0 ..< limit {
            let a = lhs.tokens[lhsRange.lowerBound + offset]
            let b = rhs.tokens[rhsRange.lowerBound + offset]
            if a != b { return a < b }
        }
        return lhsRange.count < rhsRange.count
    }

    public func sliceCopy(_ range: Range<Int>) -> [UInt32] {
        var out: [UInt32] = []
        out.reserveCapacity(range.count)
        for i in range { out.append(tokens[i]) }
        return out
    }

    public func writeTokens(count: Int, to writer: inout BinaryFileWriter) throws(BWSTError) {
        for i in 0 ..< count {
            try writer.appendLE(tokens[i])
        }
    }

    public static func readWithPayload(
        order: Int,
        payloadBytes: Int,
        from reader: inout BinaryFileReader,
        scratch: inout [UInt8]
    ) throws(BWSTError) -> FixedNGram? {
        let total = order * 4 + payloadBytes
        guard try reader.readExact(into: &scratch, count: total) else { return nil }
        let span = RawSpan(elements: scratch.span)
        var tokens = InlineArray<8, UInt32>(repeating: 0)
        for i in 0 ..< order {
            tokens[i] = BWSTByteCodec.loadLE(span, at: i * 4)
        }
        return FixedNGram(count: order, tokens: tokens)
    }
}

public struct BinaryFileWriter: ~Copyable {
    private var fd: Int32
    private var buffer: [UInt8]
    private let bufferCapacity: Int
    public private(set) var bytesWritten: UInt64 = 0

    public var currentOffset: UInt64 {
        bytesWritten &+ UInt64(buffer.count)
    }

    public init(creating path: String, bufferCapacity: Int = 65_536) throws(BWSTError) {
        let opened = open(path, O_WRONLY | O_CREAT | O_TRUNC, S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH)
        guard opened >= 0 else {
            throw .ioFailure("open write failed for \(path): errno \(errno)")
        }
        self.fd = opened
        self.bufferCapacity = max(4096, bufferCapacity)
        self.buffer = []
        self.buffer.reserveCapacity(self.bufferCapacity)
    }

    public mutating func appendLE<T: FixedWidthInteger>(_ value: T) throws(BWSTError) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { raw in
            for i in 0 ..< raw.count {
                buffer.append(raw[i])
            }
        }
        if buffer.count >= bufferCapacity {
            try flushBuffer()
        }
    }

    public mutating func appendByte(_ byte: UInt8) throws(BWSTError) {
        buffer.append(byte)
        if buffer.count >= bufferCapacity {
            try flushBuffer()
        }
    }

    public mutating func appendBytes(_ bytes: [UInt8]) throws(BWSTError) {
        guard !bytes.isEmpty else { return }
        if buffer.count + bytes.count <= bufferCapacity {
            buffer.append(contentsOf: bytes)
            return
        }
        try flushBuffer()
        if bytes.count >= bufferCapacity {
            try Self.writeAll(fd: fd, bytes: bytes, count: bytes.count)
            bytesWritten &+= UInt64(bytes.count)
        } else {
            buffer.append(contentsOf: bytes)
        }
    }

    public mutating func appendZeros(count: Int) throws(BWSTError) {
        guard count > 0 else { return }
        try flushBuffer()
        let zeroChunk = [UInt8](repeating: 0, count: min(count, bufferCapacity))
        var remaining = count
        while remaining > 0 {
            let chunk = min(remaining, zeroChunk.count)
            try Self.writeAll(fd: fd, bytes: zeroChunk, count: chunk)
            bytesWritten &+= UInt64(chunk)
            remaining -= chunk
        }
    }

    public mutating func pwriteAll(_ bytes: [UInt8], atOffset offset: Int64) throws(BWSTError) {
        try flushBuffer()
        var written = 0
        let total = bytes.count
        while written < total {
            let rc = bytes.withUnsafeBytes { ptr in
                pwrite(fd, ptr.baseAddress!.advanced(by: written), total - written, offset + Int64(written))
            }
            if rc < 0 {
                if errno == EINTR { continue }
                throw .ioFailure("pwrite failed at \(offset): errno \(errno)")
            }
            written += rc
        }
    }

    public mutating func flush() throws(BWSTError) {
        try flushBuffer()
    }

    public consuming func syncAndClose(fullFsync: Bool = true) throws(BWSTError) {
        try flushBuffer()
        if fullFsync {
            #if canImport(Darwin)
            if fcntl(fd, F_FULLFSYNC) != 0 {
                _ = fsync(fd)
            }
            #else
            _ = fsync(fd)
            #endif
        }
        let rc = close(fd)
        fd = -1
        guard rc == 0 else {
            throw .ioFailure("close failed: errno \(errno)")
        }
    }

    private mutating func flushBuffer() throws(BWSTError) {
        guard !buffer.isEmpty else { return }
        try Self.writeAll(fd: fd, bytes: buffer, count: buffer.count)
        bytesWritten &+= UInt64(buffer.count)
        buffer.removeAll(keepingCapacity: true)
    }

    private static func writeAll(fd: Int32, bytes: [UInt8], count: Int) throws(BWSTError) {
        var written = 0
        while written < count {
            let rc = bytes.withUnsafeBytes { ptr in
                write(fd, ptr.baseAddress!.advanced(by: written), count - written)
            }
            if rc < 0 {
                if errno == EINTR { continue }
                throw .ioFailure("write failed: errno \(errno)")
            }
            written += rc
        }
    }

    deinit {
        if fd >= 0 {
            _ = close(fd)
        }
    }
}

public struct BinaryFileReader: ~Copyable {
    private var fd: Int32
    private var buffer: [UInt8]
    private var validCount: Int = 0
    private var cursor: Int = 0
    private var reachedEOF: Bool = false

    public init(opening path: String, bufferCapacity: Int = 65_536) throws(BWSTError) {
        let opened = open(path, O_RDONLY)
        guard opened >= 0 else {
            throw .ioFailure("open read failed for \(path): errno \(errno)")
        }
        self.fd = opened
        self.buffer = [UInt8](repeating: 0, count: max(4096, bufferCapacity))
    }

    public mutating func seek(toOffset offset: Int64) throws(BWSTError) {
        let res = lseek(fd, offset, SEEK_SET)
        guard res >= 0 else { throw .ioFailure("lseek failed: errno \(errno)") }
        validCount = 0
        cursor = 0
        reachedEOF = false
    }

    public mutating func readExact(into scratch: inout [UInt8], count: Int) throws(BWSTError) -> Bool {
        if scratch.count < count { scratch = [UInt8](repeating: 0, count: count) }
        var filled = 0
        while filled < count {
            if cursor < validCount {
                let avail = validCount - cursor
                let copyCount = min(avail, count - filled)
                for i in 0 ..< copyCount {
                    scratch[filled + i] = buffer[cursor + i]
                }
                cursor += copyCount
                filled += copyCount
                continue
            }
            if reachedEOF {
                if filled == 0 { return false }
                throw .ioFailure("truncated record in binary run stream (expected \(count), got \(filled))")
            }
            try refill()
        }
        return true
    }

    public mutating func readAvailable(into scratch: inout [UInt8], upTo count: Int) throws(BWSTError) -> Int {
        if cursor >= validCount {
            if reachedEOF { return 0 }
            try refill()
            if validCount == 0 { return 0 }
        }
        let avail = min(count, validCount - cursor)
        if scratch.count < avail {
            scratch = [UInt8](repeating: 0, count: avail)
        }
        for i in 0 ..< avail {
            scratch[i] = buffer[cursor + i]
        }
        cursor += avail
        return avail
    }

    public mutating func preadExact(into scratch: inout [UInt8], count: Int, atOffset offset: Int64) throws(BWSTError) {
        if scratch.count < count {
            scratch = [UInt8](repeating: 0, count: count)
        }
        var filled = 0
        while filled < count {
            let n = scratch.withUnsafeMutableBytes { ptr in
                pread(fd, ptr.baseAddress!.advanced(by: filled), count - filled, offset + Int64(filled))
            }
            if n < 0 {
                if errno == EINTR { continue }
                throw .ioFailure("pread failed at \(offset): errno \(errno)")
            }
            if n == 0 {
                throw .ioFailure("unexpected EOF in pread at \(offset)")
            }
            filled += n
        }
    }

    public consuming func close() {
        if fd >= 0 {
            _ = Self.closeDescriptor(fd)
            fd = -1
        }
    }

    private static func closeDescriptor(_ descriptor: Int32) -> Int32 {
        #if canImport(Darwin)
        Darwin.close(descriptor)
        #elseif canImport(Glibc)
        Glibc.close(descriptor)
        #endif
    }

    private mutating func refill() throws(BWSTError) {
        cursor = 0
        validCount = 0
        while true {
            let n = buffer.withUnsafeMutableBytes { ptr in
                read(fd, ptr.baseAddress, ptr.count)
            }
            if n < 0 {
                if errno == EINTR { continue }
                throw .ioFailure("read failed: errno \(errno)")
            }
            if n == 0 {
                reachedEOF = true
                return
            }
            validCount = n
            return
        }
    }

    deinit {
        if fd >= 0 {
            _ = Self.closeDescriptor(fd)
        }
    }
}

public protocol ExternalRunCodec: Sendable {
    associatedtype Item: Sendable
    var approxElementMemoryBytes: Int { get }
    func isSortedBefore(_ lhs: Item, _ rhs: Item) -> Bool
    func write(_ item: Item, to writer: inout BinaryFileWriter) throws(BWSTError)
    func read(from reader: inout BinaryFileReader, scratch: inout [UInt8]) throws(BWSTError) -> Item?
}

public struct ExternalRunSpiller<Codec: ExternalRunCodec>: ~Copyable {
    private let codec: Codec
    private let tempDirectory: URL
    private let prefix: String
    private let flushLimitBytes: Int
    private var staging: [Codec.Item] = []
    private var estimatedBytes: Int = 0
    private var runCounter: Int = 0
    public private(set) var runURLs: [URL] = []

    public init(codec: Codec, tempDirectory: URL, prefix: String, budgetBytes: Int) {
        self.codec = codec
        self.tempDirectory = tempDirectory
        self.prefix = prefix
        self.flushLimitBytes = max(16_384, budgetBytes)
    }

    public mutating func append(_ item: Codec.Item) throws(BWSTError) {
        staging.append(item)
        estimatedBytes &+= codec.approxElementMemoryBytes
        if estimatedBytes >= flushLimitBytes {
            try flushRun()
        }
    }

    public mutating func finish() throws(BWSTError) -> [URL] {
        if !staging.isEmpty {
            try flushRun()
        }
        return runURLs
    }

    private mutating func flushRun() throws(BWSTError) {
        guard !staging.isEmpty else { return }
        staging.sort { codec.isSortedBefore($0, $1) }
        let url = tempDirectory.appending(path: "\(prefix)_\(runCounter).bin")
        runCounter += 1
        var writer = try BinaryFileWriter(creating: url.path)
        for item in staging {
            try codec.write(item, to: &writer)
        }
        try writer.syncAndClose(fullFsync: false)
        runURLs.append(url)
        staging.removeAll(keepingCapacity: true)
        estimatedBytes = 0
    }
}

public struct ExternalKWayMerger<Codec: ExternalRunCodec>: ~Copyable {
    private let codec: Codec
    private var readers: UniqueArray<BinaryFileReader> = UniqueArray()
    private var currents: [Codec.Item?] = []
    private var heap: [Int] = []
    private var scratch: [UInt8] = []
    private var waveURLs: [URL] = []

    public init(
        codec: Codec,
        runURLs: [URL],
        tempDirectory: URL,
        wavePrefix: String,
        mergeBudgetBytes: Int,
        maxOpenRuns: Int = 24
    ) throws(BWSTError) {
        self.codec = codec
        let (reduced, createdWaves) = try Self.reduceWavesIfNeeded(
            codec: codec,
            runURLs: runURLs,
            tempDirectory: tempDirectory,
            wavePrefix: wavePrefix,
            mergeBudgetBytes: mergeBudgetBytes,
            maxOpenRuns: max(2, maxOpenRuns)
        )
        self.waveURLs = createdWaves
        let bufferBytes = max(4096, mergeBudgetBytes / max(1, reduced.count))
        for url in reduced {
            var reader = try BinaryFileReader(opening: url.path, bufferCapacity: bufferBytes)
            let first = try codec.read(from: &reader, scratch: &scratch)
            if first != nil {
                let idx = currents.count
                readers.append(reader)
                currents.append(first)
                heap.append(idx)
            } else {
                reader.close()
            }
        }
        buildHeap()
    }

    public mutating func next() throws(BWSTError) -> Codec.Item? {
        guard !heap.isEmpty else { return nil }
        let topSlot = heap[0]
        let item = currents[topSlot]
        let nextItem = try codec.read(from: &readers[topSlot], scratch: &scratch)
        currents[topSlot] = nextItem
        if nextItem == nil {
            let last = heap.removeLast()
            if !heap.isEmpty {
                heap[0] = last
                siftDown(0)
            }
        } else {
            siftDown(0)
        }
        return item
    }

    public consuming func closeAndCleanupTempWaves() {
        while !readers.isEmpty {
            readers.removeLast().close()
        }
        for url in waveURLs {
            try? FileManager.default.removeItem(at: url)
        }
    }

    private mutating func buildHeap() {
        guard heap.count > 1 else { return }
        for idx in stride(from: (heap.count / 2) - 1, through: 0, by: -1) {
            siftDown(idx)
        }
    }

    private mutating func siftDown(_ root: Int) {
        var parent = root
        let count = heap.count
        while true {
            let left = parent * 2 + 1
            if left >= count { break }
            var best = left
            let right = left + 1
            if right < count,
               let rhsFirst = currents[heap[right]],
               let rhsSecond = currents[heap[best]],
               codec.isSortedBefore(rhsFirst, rhsSecond) {
                best = right
            }
            if let bestItem = currents[heap[best]],
               let parentItem = currents[heap[parent]],
               codec.isSortedBefore(bestItem, parentItem) {
                heap.swapAt(parent, best)
                parent = best
            } else {
                break
            }
        }
    }

    private static func reduceWavesIfNeeded(
        codec: Codec,
        runURLs: [URL],
        tempDirectory: URL,
        wavePrefix: String,
        mergeBudgetBytes: Int,
        maxOpenRuns: Int
    ) throws(BWSTError) -> (reduced: [URL], createdWaves: [URL]) {
        var current = runURLs
        var waveIndex = 0
        var createdWaves: [URL] = []
        while current.count > maxOpenRuns {
            var nextWave: [URL] = []
            var offset = 0
            while offset < current.count {
                let end = min(current.count, offset + maxOpenRuns)
                let slice = Array(current[offset ..< end])
                offset = end
                if slice.count == 1 {
                    nextWave.append(slice[0])
                    continue
                }
                let outURL = tempDirectory.appending(path: "\(wavePrefix)_w\(waveIndex)_\(nextWave.count).bin")
                try mergeBatch(codec: codec, batch: slice, to: outURL, tempDirectory: tempDirectory, mergeBudgetBytes: mergeBudgetBytes)
                for url in slice { try? FileManager.default.removeItem(at: url) }
                nextWave.append(outURL)
                createdWaves.append(outURL)
            }
            current = nextWave
            waveIndex += 1
        }
        return (current, createdWaves)
    }

    private static func mergeBatch(
        codec: Codec,
        batch: [URL],
        to outURL: URL,
        tempDirectory: URL,
        mergeBudgetBytes: Int
    ) throws(BWSTError) {
        var merger = try ExternalKWayMerger(
            codec: codec,
            runURLs: batch,
            tempDirectory: tempDirectory,
            wavePrefix: outURL.lastPathComponent,
            mergeBudgetBytes: mergeBudgetBytes,
            maxOpenRuns: batch.count
        )
        var writer = try BinaryFileWriter(creating: outURL.path)
        while let item = try merger.next() {
            try codec.write(item, to: &writer)
        }
        try writer.syncAndClose(fullFsync: false)
        merger.closeAndCleanupTempWaves()
    }
}
