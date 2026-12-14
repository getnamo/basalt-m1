import BasaltCore
import Foundation

public struct VocabRawBytesTable: Sendable, Equatable {
    public struct Slice: Sendable, Equatable {
        public let offset: UInt32
        public let length: UInt16

        public init(offset: UInt32, length: UInt16) {
            self.offset = offset
            self.length = length
        }
    }

    public let arena: [UInt8]
    public let slices: [Slice]

    public var count: Int { slices.count }

    public init(tokenBytes: [[UInt8]]) {
        var flat: [UInt8] = []
        var entries: [Slice] = []
        entries.reserveCapacity(tokenBytes.count)
        for bytes in tokenBytes {
            let offset = UInt32(flat.count)
            let clampedLength = min(bytes.count, Int(UInt16.max))
            flat.append(contentsOf: bytes.prefix(clampedLength))
            entries.append(Slice(offset: offset, length: UInt16(clampedLength)))
        }
        self.arena = flat
        self.slices = entries
    }

    public init(tokenStrings: [String]) {
        self.init(tokenBytes: tokenStrings.map { Array($0.utf8) })
    }

    public func withBytes(for tokenID: UInt32, _ body: (Span<UInt8>) -> Void) {
        let index = Int(tokenID)
        guard index >= 0, index < slices.count else {
            body(arena.span.extracting(0 ..< 0))
            return
        }
        let slice = slices[index]
        let start = Int(slice.offset)
        let end = start + Int(slice.length)
        body(arena.span.extracting(start ..< end))
    }
}

public struct UTF8AssemblyBuffer: Sendable {
    private var bytes = InlineArray<4, UInt8>(repeating: 0)
    private var count: UInt8 = 0
    private var expected: UInt8 = 0

    public init() {}

    public mutating func reset() {
        count = 0
        expected = 0
    }

    @inline(__always)
    public func isIdleASCII(_ byte: UInt8) -> Bool {
        count == 0 && byte < 0x80
    }

    public mutating func push(byte: UInt8) -> UInt32? {
        if count == 0 {
            if byte < 0x80 { return UInt32(byte) }
            return beginSequence(byte)
        }
        guard (byte & 0xC0) == 0x80 else {
            count = 0
            expected = 0
            if byte < 0x80 { return UInt32(byte) }
            _ = beginSequence(byte)
            return 0xFFFD
        }
        bytes[Int(count)] = byte
        count &+= 1
        guard count == expected else { return nil }
        return finishSequence()
    }

    private mutating func beginSequence(_ lead: UInt8) -> UInt32? {
        if lead >= 0xC2, lead <= 0xDF {
            expected = 2
        } else if lead >= 0xE0, lead <= 0xEF {
            expected = 3
        } else if lead >= 0xF0, lead <= 0xF4 {
            expected = 4
        } else {
            return 0xFFFD
        }
        bytes[0] = lead
        count = 1
        return nil
    }

    private mutating func finishSequence() -> UInt32 {
        let len = expected
        count = 0
        expected = 0
        let b0 = UInt32(bytes[0])
        let b1 = UInt32(bytes[1] & 0x3F)
        if len == 2 {
            return ((b0 & 0x1F) << 6) | b1
        }
        let b2 = UInt32(bytes[2] & 0x3F)
        if len == 3 {
            let value = ((b0 & 0x0F) << 12) | (b1 << 6) | b2
            let valid = value >= 0x800 && !(value >= 0xD800 && value <= 0xDFFF)
            return valid ? value : 0xFFFD
        }
        let b3 = UInt32(bytes[3] & 0x3F)
        let value = ((b0 & 0x07) << 18) | (b1 << 12) | (b2 << 6) | b3
        return (value >= 0x1_0000 && value <= 0x10_FFFF) ? value : 0xFFFD
    }
}

public enum TextNormalization {
    public static func normalizeToUTF8(_ text: String) -> [UInt8] {
        var decoder = UTF8AssemblyBuffer()
        var result: [UInt8] = []
        let decomposed = text.decomposedStringWithCanonicalMapping
        result.reserveCapacity(decomposed.utf8.count)
        for byte in decomposed.utf8 {
            if let scalar = decoder.push(byte: byte) {
                forEachNormalizedByte(ofScalar: scalar) { normalizedByte in
                    result.append(normalizedByte)
                }
            }
        }
        return result
    }

    public static func isCombiningMarkScalar(_ scalar: UInt32) -> Bool {
        guard scalar >= 0x0300, let unicode = Unicode.Scalar(scalar) else { return false }
        switch unicode.properties.generalCategory {
        case .nonspacingMark, .spacingMark, .enclosingMark:
            return true
        default:
            return false
        }
    }

    public static func isWordScalar(_ scalar: UInt32) -> Bool {
        if scalar < 0x80 {
            return (scalar >= 0x30 && scalar <= 0x39)
                || (scalar >= 0x41 && scalar <= 0x5A)
                || scalar == 0x5F
                || (scalar >= 0x61 && scalar <= 0x7A)
        }
        if scalar >= 0x0400, scalar <= 0x052F { return true }
        if scalar >= 0x00C0, scalar <= 0x02AF {
            return scalar != 0x00D7 && scalar != 0x00F7
        }
        guard let unicode = Unicode.Scalar(scalar) else { return false }
        return unicode.properties.isAlphabetic || CharacterSet.decimalDigits.contains(unicode)
    }

    public static func forEachNormalizedByte(ofScalar raw: UInt32, _ body: (UInt8) -> Void) {
        if raw < 0x80 {
            let ascii = (raw >= 0x41 && raw <= 0x5A) ? UInt8(raw &+ 32) : UInt8(raw)
            body(ascii)
            return
        }
        if let mapped = fastFoldNonASCII(raw) {
            emitUTF8(mapped, body)
            return
        }
        if let multi = compatibilityASCII(raw) {
            multi.withUTF8Buffer { bytes in
                for b in bytes { body(b) }
            }
            return
        }
        guard let unicode = Unicode.Scalar(raw) else { return }
        let normalized = String(unicode).decomposedStringWithCompatibilityMapping.lowercased()
        for b in normalized.utf8 { body(b) }
    }

    private static func fastFoldNonASCII(_ raw: UInt32) -> UInt32? {
        if raw >= 0x0400, raw <= 0x04FF {
            return fastFoldCyrillic(raw)
        }
        return fastFoldLatinAndWidth(raw)
    }

    private static func fastFoldCyrillic(_ raw: UInt32) -> UInt32? {
        if raw == 0x0401 || raw == 0x0451 { return 0x0435 }
        if raw >= 0x0410, raw <= 0x042F, raw != 0x0419 { return raw &+ 0x20 }
        if raw >= 0x0430, raw <= 0x044F, raw != 0x0439 { return raw }
        if raw == 0x0490 || raw == 0x0491 { return 0x0491 }
        switch raw {
        case 0x0402, 0x0404, 0x0405, 0x0406, 0x0408 ... 0x040B, 0x040F:
            return raw &+ 0x50
        case 0x0452, 0x0454, 0x0455, 0x0456, 0x0458 ... 0x045B, 0x045F:
            return raw
        default:
            return nil
        }
    }

    private static func fastFoldLatinAndWidth(_ raw: UInt32) -> UInt32? {
        switch raw {
        case 0x00C6, 0x00D0, 0x00D8, 0x00DE:
            return raw &+ 0x20
        case 0x00E6, 0x00F0, 0x00F8, 0x00FE, 0x00D7, 0x00F7:
            return raw
        case 0xFF01 ... 0xFF5E:
            let ascii = raw &- 0xFEE0
            return (ascii >= 0x41 && ascii <= 0x5A) ? (ascii &+ 32) : ascii
        case 0x3000, 0x00A0:
            return 0x20
        default:
            return nil
        }
    }

    private static func compatibilityASCII(_ raw: UInt32) -> StaticString? {
        switch raw {
        case 0x00DF: "ss"
        case 0xFB00: "ff"
        case 0xFB01: "fi"
        case 0xFB02: "fl"
        case 0xFB03: "ffi"
        case 0xFB04: "ffl"
        case 0x00B2: "2"
        case 0x00B3: "3"
        case 0x00B9: "1"
        case 0x2018, 0x2019: "'"
        case 0x201C, 0x201D: "\""
        case 0x2010, 0x2011, 0x2012, 0x2013, 0x2014: "-"
        default: nil
        }
    }

    private static func emitUTF8(_ value: UInt32, _ body: (UInt8) -> Void) {
        if value < 0x80 {
            body(UInt8(value))
        } else if value < 0x800 {
            body(0xC0 | UInt8(value >> 6))
            body(0x80 | UInt8(value & 0x3F))
        } else if value < 0x1_0000 {
            body(0xE0 | UInt8(value >> 12))
            body(0x80 | UInt8((value >> 6) & 0x3F))
            body(0x80 | UInt8(value & 0x3F))
        } else {
            body(0xF0 | UInt8(value >> 18))
            body(0x80 | UInt8((value >> 12) & 0x3F))
            body(0x80 | UInt8((value >> 6) & 0x3F))
            body(0x80 | UInt8(value & 0x3F))
        }
    }
}
