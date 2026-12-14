import Foundation

public enum BWSTHash {
    public static let contextKeySeed: UInt64 = 0x9E37_79B9_7F4A_7C15
    public static let fingerprintSeed: UInt64 = 0xC2B2_AE3D_27D4_EB4F

    private static let prime1: UInt64 = 0x9E37_79B1_85EB_CA87
    private static let prime2: UInt64 = 0xC2B2_AE3D_27D4_EB4F
    private static let prime3: UInt64 = 0x1656_67B1_9E37_79F9
    private static let prime4: UInt64 = 0x85EB_CA77_C2B2_AE63
    private static let prime5: UInt64 = 0x27D4_EB2F_1656_67C5

    public static func contextKey(_ tokens: Span<UInt32>) -> UInt64 {
        hashTokens(tokens, seed: contextKeySeed)
    }

    public static func fingerprint32(_ tokens: Span<UInt32>) -> UInt32 {
        let h = hashTokens(tokens, seed: fingerprintSeed)
        return UInt32(truncatingIfNeeded: h ^ (h >> 32))
    }

    public static func contextKey(_ tokens: [UInt32]) -> UInt64 {
        hashTokens(tokens.span, seed: contextKeySeed)
    }

    public static func fingerprint32(_ tokens: [UInt32]) -> UInt32 {
        let h = hashTokens(tokens.span, seed: fingerprintSeed)
        return UInt32(truncatingIfNeeded: h ^ (h >> 32))
    }

    public static func hashTokens(_ tokens: Span<UInt32>, seed: UInt64) -> UInt64 {
        let byteLen = UInt64(tokens.count * 4)
        var acc: UInt64
        var idx = 0
        if tokens.count >= 8 {
            var v1 = seed &+ prime1 &+ prime2
            var v2 = seed &+ prime2
            var v3 = seed
            var v4 = seed &- prime1
            while idx + 8 <= tokens.count {
                v1 = round(v1, readUInt64LE(tokens, idx))
                v2 = round(v2, readUInt64LE(tokens, idx + 2))
                v3 = round(v3, readUInt64LE(tokens, idx + 4))
                v4 = round(v4, readUInt64LE(tokens, idx + 6))
                idx += 8
            }
            acc = rotl(v1, 1) &+ rotl(v2, 7) &+ rotl(v3, 12) &+ rotl(v4, 18)
            acc = mergeRound(acc, v1)
            acc = mergeRound(acc, v2)
            acc = mergeRound(acc, v3)
            acc = mergeRound(acc, v4)
        } else {
            acc = seed &+ prime5
        }
        acc &+= byteLen
        while idx + 2 <= tokens.count {
            let k1 = round(0, readUInt64LE(tokens, idx))
            acc ^= k1
            acc = rotl(acc, 27) &* prime1 &+ prime4
            idx += 2
        }
        if idx < tokens.count {
            acc ^= UInt64(tokens[idx]) &* prime1
            acc = rotl(acc, 23) &* prime2 &+ prime3
        }
        return avalanche(acc)
    }

    public static func xxHash64(_ raw: RawSpan, seed: UInt64 = 0) -> UInt64 {
        let len = raw.byteCount
        var acc: UInt64
        var offset = 0
        if len >= 32 {
            var v1 = seed &+ prime1 &+ prime2
            var v2 = seed &+ prime2
            var v3 = seed
            var v4 = seed &- prime1
            while offset + 32 <= len {
                v1 = round(v1, BWSTByteCodec.loadLE(raw, at: offset))
                v2 = round(v2, BWSTByteCodec.loadLE(raw, at: offset + 8))
                v3 = round(v3, BWSTByteCodec.loadLE(raw, at: offset + 16))
                v4 = round(v4, BWSTByteCodec.loadLE(raw, at: offset + 24))
                offset += 32
            }
            acc = rotl(v1, 1) &+ rotl(v2, 7) &+ rotl(v3, 12) &+ rotl(v4, 18)
            acc = mergeRound(acc, v1)
            acc = mergeRound(acc, v2)
            acc = mergeRound(acc, v3)
            acc = mergeRound(acc, v4)
        } else {
            acc = seed &+ prime5
        }
        acc &+= UInt64(len)
        while offset + 8 <= len {
            let lane: UInt64 = BWSTByteCodec.loadLE(raw, at: offset)
            acc ^= round(0, lane)
            acc = rotl(acc, 27) &* prime1 &+ prime4
            offset += 8
        }
        if offset + 4 <= len {
            let lane: UInt32 = BWSTByteCodec.loadLE(raw, at: offset)
            acc ^= UInt64(lane) &* prime1
            acc = rotl(acc, 23) &* prime2 &+ prime3
            offset += 4
        }
        while offset < len {
            let byte = raw.unsafeLoadUnaligned(fromByteOffset: offset, as: UInt8.self)
            acc ^= UInt64(byte) &* prime5
            acc = rotl(acc, 11) &* prime1
            offset += 1
        }
        return avalanche(acc)
    }

    @inline(__always)
    private static func readUInt64LE(_ tokens: Span<UInt32>, _ index: Int) -> UInt64 {
        UInt64(tokens[index]) | (UInt64(tokens[index + 1]) << 32)
    }

    @inline(__always)
    private static func rotl(_ value: UInt64, _ bits: Int) -> UInt64 {
        (value << bits) | (value >> (64 - bits))
    }

    @inline(__always)
    private static func round(_ acc: UInt64, _ input: UInt64) -> UInt64 {
        rotl(acc &+ input &* prime2, 31) &* prime1
    }

    @inline(__always)
    private static func mergeRound(_ acc: UInt64, _ val: UInt64) -> UInt64 {
        (acc ^ round(0, val)) &* prime1 &+ prime4
    }

    @inline(__always)
    private static func avalanche(_ h: UInt64) -> UInt64 {
        var x = h
        x ^= x >> 33
        x &*= prime2
        x ^= x >> 29
        x &*= prime3
        x ^= x >> 32
        return x
    }
}

public enum BWSTChecksum {
    private static let table: InlineArray<256, UInt32> = InlineArray { index in
        var crc = UInt32(index)
        for _ in 0 ..< 8 {
            crc = (crc & 1) != 0 ? ((crc >> 1) ^ 0x82F6_3B78) : (crc >> 1)
        }
        return crc
    }

    public static func crc32c(_ raw: RawSpan) -> UInt32 {
        finalize(update(raw, state: 0xFFFF_FFFF))
    }

    public static func update(_ raw: RawSpan, state: UInt32) -> UInt32 {
        var crc = state
        let count = raw.byteCount
        for i in 0 ..< count {
            let byte = raw.unsafeLoadUnaligned(fromByteOffset: i, as: UInt8.self)
            let idx = Int((crc ^ UInt32(byte)) & 0xFF)
            crc = (crc >> 8) ^ table[idx]
        }
        return crc
    }

    public static func finalize(_ state: UInt32) -> UInt32 {
        state ^ 0xFFFF_FFFF
    }
}
