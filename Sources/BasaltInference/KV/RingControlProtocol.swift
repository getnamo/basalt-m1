import Foundation

enum RingControlOp: Int32, Equatable, Sendable {
    case hello = 1
    case prefill = 2
    case decode = 3
    case reset = 4
    case stop = 5
}

enum RingWorkerStatus: Int32, Equatable, Sendable {
    case ok = 1
}

struct RingModelFingerprint: Equatable, Sendable {
    let lo: Int32
    let hi: Int32

    static let zero = RingModelFingerprint(lo: 0, hi: 0)

    init(lo: Int32, hi: Int32) {
        self.lo = lo
        self.hi = hi
    }

    init(hash: UInt64) {
        self.lo = Int32(bitPattern: UInt32(truncatingIfNeeded: hash))
        self.hi = Int32(bitPattern: UInt32(truncatingIfNeeded: hash >> 32))
    }

    var hexString: String {
        let combined = (UInt64(UInt32(bitPattern: hi)) << 32) | UInt64(UInt32(bitPattern: lo))
        return String(format: "%016llx", combined)
    }

    static func compute(directory: URL) throws -> RingModelFingerprint {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        let configURL = directory.appending(component: "config.json")
        if let configData = try? Data(contentsOf: configURL) {
            mix(configData, into: &hash)
        }
        let entries = try FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: [.fileSizeKey], options: [.skipsHiddenFiles]
        ).filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        var shardCount = UInt64(entries.count).littleEndian
        withUnsafeBytes(of: &shardCount) { mix($0, into: &hash) }
        for shard in entries {
            mix(Data(shard.lastPathComponent.utf8), into: &hash)
            var size = UInt64((try? shard.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0).littleEndian
            withUnsafeBytes(of: &size) { mix($0, into: &hash) }
            try mixSafetensorsHeader(shard, into: &hash)
        }
        return RingModelFingerprint(hash: hash)
    }

    private static func mixSafetensorsHeader(_ url: URL, into hash: inout UInt64) throws {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        guard let prefix = try handle.read(upToCount: 8), prefix.count == 8 else { return }
        mix(prefix, into: &hash)
        let headerBytes = prefix.withUnsafeBytes { raw -> UInt64 in
            var value: UInt64 = 0
            withUnsafeMutableBytes(of: &value) { dst in dst.copyBytes(from: raw.prefix(8)) }
            return UInt64(littleEndian: value)
        }
        let bounded = Int(min(headerBytes, 16 * 1024 * 1024))
        if bounded > 0, let header = try handle.read(upToCount: bounded) {
            mix(header, into: &hash)
        }
        if let sample = try handle.read(upToCount: 4096), !sample.isEmpty {
            mix(sample, into: &hash)
        }
    }

    private static func mix<S: Sequence>(_ bytes: S, into hash: inout UInt64) where S.Element == UInt8 {
        for byte in bytes {
            hash ^= UInt64(byte)
            hash &*= 0x0000_0100_0000_01b3
        }
    }
}

struct RingControlMessage: Equatable, Sendable {
    static let headerWords = 4

    let op: RingControlOp
    let step: Int32
    let count: Int32
    let arg: Int32

    var words: [Int32] { [op.rawValue, step, count, arg] }

    static func decode(_ words: [Int32]) -> RingControlMessage? {
        guard words.count >= headerWords, let op = RingControlOp(rawValue: words[0]), words[1] > 0 else {
            return nil
        }
        if op == .prefill || op == .decode, words[2] < 0 { return nil }
        return RingControlMessage(op: op, step: words[1], count: words[2], arg: words[3])
    }

    static func workerWords(
        status: RingWorkerStatus, lastStep: Int32, fingerprint: RingModelFingerprint = .zero
    ) -> [Int32] {
        [status.rawValue, lastStep, fingerprint.lo, fingerprint.hi]
    }

    static func validateWorkers(
        _ gathered: [Int32],
        worldSize: Int,
        expectedLastStep: Int32,
        expectedFingerprint: RingModelFingerprint = .zero
    ) -> String? {
        guard gathered.count == worldSize * headerWords else {
            return "expected \(worldSize * headerWords) control words, got \(gathered.count)"
        }
        for rank in 1 ..< worldSize {
            let base = rank * headerWords
            let status = RingWorkerStatus(rawValue: gathered[base])
            let workerStep = gathered[base + 1]
            let workerFingerprint = RingModelFingerprint(lo: gathered[base + 2], hi: gathered[base + 3])
            if status != .ok {
                return "rank \(rank) reported error status (\(gathered[base])) at step \(workerStep)"
            }
            if workerStep != expectedLastStep {
                return "rank \(rank) reported lastStep \(workerStep), expected \(expectedLastStep)"
            }
            if workerFingerprint != expectedFingerprint {
                return "rank \(rank) model fingerprint \(workerFingerprint.hexString) does not match rank 0 \(expectedFingerprint.hexString)"
            }
        }
        return nil
    }
}

struct RingShardPlanner: Equatable, Sendable {
    struct Segment: Equatable, Sendable {
        let rank: Int
        var range: Range<Int>
    }

    let shardCount: Int
    let localRank: Int
    private(set) var counts: [Int]
    private(set) var segments: [Segment] = []

    init(shardCount: Int, localRank: Int) {
        precondition(shardCount >= 1 && (0 ..< shardCount).contains(localRank), "invalid ring shard rank \(localRank)/\(shardCount)")
        self.shardCount = shardCount
        self.localRank = localRank
        self.counts = Array(repeating: 0, count: shardCount)
    }

    var total: Int { counts.reduce(0, +) }
    var localCount: Int { counts[localRank] }

    var localRanges: [Range<Int>] {
        segments.compactMap { $0.rank == localRank ? $0.range : nil }
    }

    mutating func append(length: Int) -> Range<Int>? {
        precondition(length >= 0, "cannot append negative length")
        guard length > 0 else { return nil }
        let base = total
        let (quotient, remainder) = (length / shardCount, length % shardCount)
        var take = Array(repeating: quotient, count: shardCount)
        let order = (0 ..< shardCount).sorted { (counts[$0], $0) < (counts[$1], $1) }
        for index in 0 ..< remainder { take[order[index]] += 1 }
        var cursor = 0
        var localSlice: Range<Int>?
        for rank in 0 ..< shardCount where take[rank] > 0 {
            let slice = cursor ..< (cursor + take[rank])
            let global = (base + slice.lowerBound) ..< (base + slice.upperBound)
            if var last = segments.last, last.rank == rank, last.range.upperBound == global.lowerBound {
                last.range = last.range.lowerBound ..< global.upperBound
                segments[segments.count - 1] = last
            } else {
                segments.append(Segment(rank: rank, range: global))
            }
            counts[rank] += take[rank]
            if rank == localRank { localSlice = slice }
            cursor = slice.upperBound
        }
        return localSlice
    }

    @discardableResult
    mutating func trim(_ n: Int) -> (trimmed: Int, localDropped: Int) {
        let trimmed = max(0, min(n, total))
        var remaining = trimmed
        var localDropped = 0
        while remaining > 0, var tail = segments.popLast() {
            let drop = min(remaining, tail.range.count)
            counts[tail.rank] -= drop
            if tail.rank == localRank { localDropped += drop }
            remaining -= drop
            if drop < tail.range.count {
                tail.range = tail.range.lowerBound ..< (tail.range.upperBound - drop)
                segments.append(tail)
            }
        }
        return (trimmed, localDropped)
    }

    mutating func reset() {
        counts = Array(repeating: 0, count: shardCount)
        segments.removeAll(keepingCapacity: true)
    }
}
