import Foundation

public struct SwiftMPHF: Sendable, Equatable {
    public struct Geometry: Sendable, Equatable {
        public let count: UInt64
        public let seed: UInt64
        public let tableSize: UInt64
        public let bucketCount: UInt32

        public init(count: UInt64, seed: UInt64, tableSize: UInt64, bucketCount: UInt32) {
            self.count = count
            self.seed = seed
            self.tableSize = tableSize
            self.bucketCount = bucketCount
        }
    }

    public struct Tables: Sendable, Equatable {
        public let pilotsLow: [UInt8]
        public let overflowRank: [UInt32]
        public let overflowValues: [UInt16]
        public let freeSlots: [UInt32]

        public init(
            pilotsLow: [UInt8],
            overflowRank: [UInt32],
            overflowValues: [UInt16],
            freeSlots: [UInt32]
        ) {
            self.pilotsLow = pilotsLow
            self.overflowRank = overflowRank
            self.overflowValues = overflowValues
            self.freeSlots = freeSlots
        }
    }

    public let geometry: Geometry
    public let tables: Tables

    public var count: UInt64 { geometry.count }
    public var seed: UInt64 { geometry.seed }
    public var tableSize: UInt64 { geometry.tableSize }
    public var bucketCount: UInt32 { geometry.bucketCount }
    public var pilotsLow: [UInt8] { tables.pilotsLow }
    public var overflowRank: [UInt32] { tables.overflowRank }
    public var overflowValues: [UInt16] { tables.overflowValues }
    public var freeSlots: [UInt32] { tables.freeSlots }

    public var serializedByteCount: Int {
        36 + pilotsLow.count + overflowRank.count * 4 + overflowValues.count * 2 + freeSlots.count * 4
    }

    public var bitsPerKey: Double {
        guard count > 0 else { return 0 }
        return Double(serializedByteCount * 8) / Double(count)
    }

    public init(geometry: Geometry, tables: Tables) {
        self.geometry = geometry
        self.tables = tables
    }

    public func index(for key: UInt64) -> Int? {
        guard count > 0, bucketCount > 0, tableSize >= count, pilotsLow.count == Int(bucketCount) else { return nil }
        let bucket = Self.bucketIndex(for: key, bucketCount: Int(bucketCount), seed: seed)
        let pilot = pilotForBucket(bucket)
        let rawSlot = Self.slotIndex(for: key, pilot: pilot, tableSize: Int(tableSize), seed: seed)
        let n = Int(count)
        if rawSlot < n { return rawSlot }
        let slotIdx = rawSlot - n
        guard slotIdx < freeSlots.count else { return nil }
        return Int(freeSlots[slotIdx])
    }

    private func pilotForBucket(_ bucket: Int) -> UInt32 {
        let low = pilotsLow[bucket]
        if low < 255 { return UInt32(low) }
        let block = bucket >> 6
        guard block < overflowRank.count else { return 0 }
        var rank = Int(overflowRank[block])
        let blockStart = bucket & ~63
        for i in blockStart ..< bucket {
            if pilotsLow[i] == 255 { rank &+= 1 }
        }
        guard rank < overflowValues.count else { return 0 }
        return UInt32(overflowValues[rank])
    }

    public func encode() -> [UInt8] {
        var out: [UInt8] = []
        out.reserveCapacity(serializedByteCount)
        out.append(contentsOf: [0x4D, 0x50, 0x48, 0x46])
        BWSTByteCodec.appendLE(count, to: &out)
        BWSTByteCodec.appendLE(seed, to: &out)
        BWSTByteCodec.appendLE(tableSize, to: &out)
        BWSTByteCodec.appendLE(bucketCount, to: &out)
        BWSTByteCodec.appendLE(UInt32(overflowValues.count), to: &out)
        out.append(contentsOf: pilotsLow)
        for rank in overflowRank { BWSTByteCodec.appendLE(rank, to: &out) }
        for val in overflowValues { BWSTByteCodec.appendLE(val, to: &out) }
        for slot in freeSlots { BWSTByteCodec.appendLE(slot, to: &out) }
        return out
    }
}

extension SwiftMPHF {
    public static func build(keys: [UInt64], baseSeed: UInt64 = 0x517C_C1B7_2722_0A95) throws(BWSTError) -> SwiftMPHF {
        if keys.isEmpty {
            return SwiftMPHF(
                geometry: Geometry(count: 0, seed: baseSeed, tableSize: 0, bucketCount: 0),
                tables: Tables(pilotsLow: [], overflowRank: [], overflowValues: [], freeSlots: [])
            )
        }
        var sorted = keys
        sorted.sort()
        for i in 1 ..< sorted.count {
            if sorted[i] == sorted[i - 1] { throw .duplicateHashKey }
        }
        let n = sorted.count
        let buckets = max(1, (n * 2 + 8) / 9)
        let m = n < 256 ? max(n + 8, Int(ceil(Double(n) / 0.92))) : Int(ceil(Double(n) / 0.97))
        for attempt in 0 ..< 64 {
            let candidateSeed = baseSeed &+ UInt64(attempt) &* 0x9E37_79B9_7F4A_7C15
            if let built = tryAttempt(sortedKeys: sorted, bucketCount: buckets, tableSize: m, seed: candidateSeed) {
                return built
            }
        }
        throw .invalidConfiguration("SwiftMPHF could not assign collision-free pilots within seed budget")
    }

    public static func decode(from raw: RawSpan) throws(BWSTError) -> SwiftMPHF {
        guard raw.byteCount >= 36 else {
            throw .truncatedHeader(expected: 36, actual: raw.byteCount)
        }
        let magic: UInt32 = BWSTByteCodec.loadLE(raw, at: 0)
        guard magic == 0x4648_504D else { throw .badMagic }
        let count: UInt64 = BWSTByteCodec.loadLE(raw, at: 4)
        let seed: UInt64 = BWSTByteCodec.loadLE(raw, at: 12)
        let tableSize: UInt64 = BWSTByteCodec.loadLE(raw, at: 20)
        let bucketCount: UInt32 = BWSTByteCodec.loadLE(raw, at: 28)
        let overflowCount: UInt32 = BWSTByteCodec.loadLE(raw, at: 32)
        guard tableSize >= count else { throw .corruptChecksum(section: "mphf") }
        let freeCountU64 = tableSize - count
        guard let bc = Int(exactly: bucketCount),
              let oc = Int(exactly: overflowCount),
              let fc = Int(exactly: freeCountU64)
        else { throw .integerOverflow }
        let rankCount = (bc + 63) / 64
        let expected = try checkedTotalBytes(buckets: bc, ranks: rankCount, overflows: oc, freeCount: fc)
        guard raw.byteCount >= expected else {
            throw .sectionOutOfBounds(name: "mphf", offset: 0, byteCount: UInt64(expected), totalBytes: UInt64(raw.byteCount))
        }
        let geometry = Geometry(count: count, seed: seed, tableSize: tableSize, bucketCount: bucketCount)
        return readArrays(raw: raw, geometry: geometry, overflowCount: oc, freeCount: fc)
    }

    private static func checkedTotalBytes(buckets: Int, ranks: Int, overflows: Int, freeCount: Int) throws(BWSTError) -> Int {
        let (rkBytes, rkOverflow) = ranks.multipliedReportingOverflow(by: 4)
        let (ovBytes, ovOverflow) = overflows.multipliedReportingOverflow(by: 2)
        let (frBytes, frOverflow) = freeCount.multipliedReportingOverflow(by: 4)
        guard !rkOverflow, !ovOverflow, !frOverflow else { throw .integerOverflow }
        let (s1, o1) = 36.addingReportingOverflow(buckets)
        let (s2, o2) = s1.addingReportingOverflow(rkBytes)
        let (s3, o3) = s2.addingReportingOverflow(ovBytes)
        let (s4, o4) = s3.addingReportingOverflow(frBytes)
        guard !o1, !o2, !o3, !o4 else { throw .integerOverflow }
        return s4
    }

    private static func readArrays(
        raw: RawSpan,
        geometry: Geometry,
        overflowCount: Int,
        freeCount: Int
    ) -> SwiftMPHF {
        let bc = Int(geometry.bucketCount)
        let rankCount = (bc + 63) / 64
        let pilotsLow = BWSTByteCodec.copyBytes(raw, from: 36, count: bc)
        var offset = 36 + bc
        var ovRank: [UInt32] = []
        ovRank.reserveCapacity(rankCount)
        for _ in 0 ..< rankCount {
            ovRank.append(BWSTByteCodec.loadLE(raw, at: offset))
            offset += 4
        }
        var ovVals: [UInt16] = []
        ovVals.reserveCapacity(overflowCount)
        for _ in 0 ..< overflowCount {
            ovVals.append(BWSTByteCodec.loadLE(raw, at: offset))
            offset += 2
        }
        var freeSlots: [UInt32] = []
        freeSlots.reserveCapacity(freeCount)
        for _ in 0 ..< freeCount {
            freeSlots.append(BWSTByteCodec.loadLE(raw, at: offset))
            offset += 4
        }
        return SwiftMPHF(
            geometry: geometry,
            tables: Tables(pilotsLow: pilotsLow, overflowRank: ovRank, overflowValues: ovVals, freeSlots: freeSlots)
        )
    }
}

extension SwiftMPHF {
    private static func tryAttempt(
        sortedKeys: [UInt64],
        bucketCount: Int,
        tableSize: Int,
        seed: UInt64
    ) -> SwiftMPHF? {
        let partitioned = partitionBuckets(sortedKeys: sortedKeys, bucketCount: bucketCount, seed: seed)
        var occupied = [UInt64](repeating: 0, count: (tableSize + 63) / 64)
        var pilotsLow = [UInt8](repeating: 0, count: bucketCount)
        var overflowPairs: [(bucket: Int, pilot: UInt16)] = []
        var scratchSlots: [Int] = []
        for bucket in partitioned.order {
            let start = partitioned.offsets[bucket]
            let end = partitioned.offsets[bucket + 1]
            if start == end { continue }
            guard let pilot = findPilot(
                keys: partitioned.keys, range: start ..< end,
                tableSize: tableSize, seed: seed,
                occupied: &occupied, scratch: &scratchSlots
            ) else { return nil }
            if pilot < 255 {
                pilotsLow[bucket] = UInt8(pilot)
            } else if pilot < 65_536 {
                pilotsLow[bucket] = 255
                overflowPairs.append((bucket, UInt16(pilot)))
            } else {
                return nil
            }
        }
        let overflowTable = buildOverflowTable(bucketCount: bucketCount, pairs: overflowPairs, pilotsLow: pilotsLow)
        let freeSlots = buildFreeSlots(occupied: occupied, keyCount: sortedKeys.count, tableSize: tableSize)
        return SwiftMPHF(
            geometry: Geometry(count: UInt64(sortedKeys.count), seed: seed, tableSize: UInt64(tableSize), bucketCount: UInt32(bucketCount)),
            tables: Tables(pilotsLow: pilotsLow, overflowRank: overflowTable.rank, overflowValues: overflowTable.values, freeSlots: freeSlots)
        )
    }

    private static func buildOverflowTable(
        bucketCount: Int,
        pairs: [(bucket: Int, pilot: UInt16)],
        pilotsLow: [UInt8]
    ) -> (rank: [UInt32], values: [UInt16]) {
        var bucketMap = [UInt16](repeating: 0, count: bucketCount)
        for pair in pairs { bucketMap[pair.bucket] = pair.pilot }
        var rank: [UInt32] = []
        rank.reserveCapacity((bucketCount + 63) / 64)
        var values: [UInt16] = []
        values.reserveCapacity(pairs.count)
        var totalOverflows: UInt32 = 0
        for bucket in 0 ..< bucketCount {
            if (bucket & 63) == 0 { rank.append(totalOverflows) }
            if pilotsLow[bucket] == 255 {
                values.append(bucketMap[bucket])
                totalOverflows &+= 1
            }
        }
        return (rank, values)
    }
}

extension SwiftMPHF {
    private static func partitionBuckets(
        sortedKeys: [UInt64],
        bucketCount: Int,
        seed: UInt64
    ) -> (offsets: [Int], keys: [UInt64], order: [Int]) {
        var counts = [Int](repeating: 0, count: bucketCount)
        for key in sortedKeys {
            counts[bucketIndex(for: key, bucketCount: bucketCount, seed: seed)] += 1
        }
        var offsets = [Int](repeating: 0, count: bucketCount + 1)
        for b in 0 ..< bucketCount { offsets[b + 1] = offsets[b] + counts[b] }
        var cursors = offsets
        var bucketKeys = [UInt64](repeating: 0, count: sortedKeys.count)
        for key in sortedKeys {
            let b = bucketIndex(for: key, bucketCount: bucketCount, seed: seed)
            bucketKeys[cursors[b]] = key
            cursors[b] += 1
        }
        var order = Array(0 ..< bucketCount)
        order.sort { a, b in
            let sa = counts[a]
            let sb = counts[b]
            return sa != sb ? sa > sb : a < b
        }
        return (offsets, bucketKeys, order)
    }

    private static func findPilot(
        keys: [UInt64],
        range: Range<Int>,
        tableSize: Int,
        seed: UInt64,
        occupied: inout [UInt64],
        scratch: inout [Int]
    ) -> UInt32? {
        for pilot: UInt32 in 0 ..< 65_536 {
            scratch.removeAll(keepingCapacity: true)
            var conflict = false
            for idx in range {
                let slot = slotIndex(for: keys[idx], pilot: pilot, tableSize: tableSize, seed: seed)
                if ((occupied[slot >> 6] >> (slot & 63)) & 1) != 0 || scratch.contains(slot) {
                    conflict = true
                    break
                }
                scratch.append(slot)
            }
            if !conflict {
                for slot in scratch { occupied[slot >> 6] |= UInt64(1) << (slot & 63) }
                return pilot
            }
        }
        return nil
    }

    private static func buildFreeSlots(occupied: [UInt64], keyCount: Int, tableSize: Int) -> [UInt32] {
        var freeInPrefix: [UInt32] = []
        freeInPrefix.reserveCapacity(max(0, tableSize - keyCount))
        for slot in 0 ..< keyCount {
            if ((occupied[slot >> 6] >> (slot & 63)) & 1) == 0 {
                freeInPrefix.append(UInt32(slot))
            }
        }
        var freeCursor = 0
        var mapping = [UInt32](repeating: 0, count: tableSize - keyCount)
        for slot in keyCount ..< tableSize {
            if ((occupied[slot >> 6] >> (slot & 63)) & 1) != 0 {
                mapping[slot - keyCount] = freeInPrefix[freeCursor]
                freeCursor += 1
            }
        }
        return mapping
    }

    @inline(__always)
    private static func bucketIndex(for key: UInt64, bucketCount: Int, seed: UInt64) -> Int {
        let h = mix64(key ^ seed)
        if bucketCount < 8 {
            return Int(h.multipliedFullWidth(by: UInt64(bucketCount)).high)
        }
        let denseBuckets = max(1, (bucketCount * 2) / 5)
        let selector = h.multipliedFullWidth(by: 100).high
        let sub = mix64(h &+ 0xD6E8_FEB8_6659_FD93)
        if selector < 75 {
            return Int(sub.multipliedFullWidth(by: UInt64(denseBuckets)).high)
        }
        let sparseBuckets = bucketCount - denseBuckets
        return denseBuckets + Int(sub.multipliedFullWidth(by: UInt64(sparseBuckets)).high)
    }

    @inline(__always)
    private static func slotIndex(for key: UInt64, pilot: UInt32, tableSize: Int, seed: UInt64) -> Int {
        let pMix = UInt64(pilot) &* 0x9E37_79B9_7F4A_7C15
        let h = mix64((key ^ seed) &+ pMix)
        return Int(h.multipliedFullWidth(by: UInt64(tableSize)).high)
    }

    @inline(__always)
    private static func mix64(_ value: UInt64) -> UInt64 {
        var x = value
        x ^= x >> 30
        x &*= 0xBF58_476D_1CE4_E5B9
        x ^= x >> 27
        x &*= 0x94D0_49BB_1331_11EB
        x ^= x >> 31
        return x
    }
}
