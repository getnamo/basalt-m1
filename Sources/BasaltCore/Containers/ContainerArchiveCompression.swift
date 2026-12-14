import CryptoKit
import Foundation

public enum ContainerArchiveCompression {
    private static let crcTable: [UInt32] = (0..<256).map { index in
        var value = UInt32(index)
        for _ in 0..<8 {
            value = (value & 1) != 0 ? (0xedb88320 ^ (value >> 1)) : (value >> 1)
        }
        return value
    }

    public static func crc32(_ data: Data) -> UInt32 {
        var crc: UInt32 = 0xffff_ffff
        for byte in data {
            let lookup = Int((crc ^ UInt32(byte)) & 0xff)
            crc = crcTable[lookup] ^ (crc >> 8)
        }
        return crc ^ 0xffff_ffff
    }

    public static func sha256Digest(of data: Data) -> String {
        let digest = SHA256.hash(data: data)
        return "sha256:\(HubDigest.hexString(digest))"
    }

    public static func sha256Digest(ofFileAt url: URL) throws -> (digest: String, size: Int64) {
        var hasher = SHA256()
        let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
        let size = (attrs[.size] as? NSNumber)?.int64Value ?? 0
        try HubDigest.feed(&hasher, fileAt: url)
        return ("sha256:\(HubDigest.hexString(hasher.finalize()))", size)
    }

    public static func isGzip(_ data: Data) -> Bool {
        data.count >= 18 && data.starts(with: [0x1f, 0x8b, 0x08])
    }

    public static func gzip(_ raw: Data) throws(ContainerArchiveError) -> Data {
        let deflated: Data
        do {
            deflated = try (raw as NSData).compressed(using: .zlib) as Data
        } catch {
            throw .compressionFailed(error.localizedDescription)
        }
        var out = Data([0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03])
        out.append(deflated)
        appendLittleEndian(crc32(raw), to: &out)
        appendLittleEndian(UInt32(truncatingIfNeeded: raw.count), to: &out)
        return out
    }

    public static func gunzip(_ compressed: Data) throws(ContainerArchiveError) -> Data {
        let bytes = [UInt8](compressed)
        guard bytes.count >= 18, bytes[0] == 0x1f, bytes[1] == 0x8b, bytes[2] == 0x08 else {
            throw .invalidArchive("Not a valid gzip stream")
        }
        let payloadOffset = try gzipPayloadOffset(bytes)
        guard payloadOffset + 8 <= bytes.count else {
            throw .invalidArchive("Truncated gzip trailer")
        }
        let inflated: Data
        do {
            let slice = Data(bytes[payloadOffset ..< (bytes.count - 8)])
            inflated = try (slice as NSData).decompressed(using: .zlib) as Data
        } catch {
            throw .compressionFailed(error.localizedDescription)
        }
        let expectedCRC = readLittleEndianUInt32(bytes, at: bytes.count - 8)
        let expectedSize = readLittleEndianUInt32(bytes, at: bytes.count - 4)
        guard crc32(inflated) == expectedCRC, UInt32(truncatingIfNeeded: inflated.count) == expectedSize else {
            throw .invalidArchive("Gzip CRC or uncompressed size mismatch")
        }
        return inflated
    }

    private static func gzipPayloadOffset(_ bytes: [UInt8]) throws(ContainerArchiveError) -> Int {
        let flags = bytes[3]
        var offset = 10
        if flags & 0x04 != 0 {
            guard offset + 2 <= bytes.count else { throw .invalidArchive("Truncated gzip extra field") }
            offset += 2 + (Int(bytes[offset]) | (Int(bytes[offset + 1]) << 8))
        }
        for bit in [UInt8(0x08), 0x10] where flags & bit != 0 {
            guard offset < bytes.count, let end = bytes[offset...].firstIndex(of: 0) else {
                throw .invalidArchive("Unterminated gzip header string")
            }
            offset = end + 1
        }
        if flags & 0x02 != 0 { offset += 2 }
        return offset
    }

    private static func appendLittleEndian(_ value: UInt32, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func readLittleEndianUInt32(_ bytes: [UInt8], at offset: Int) -> UInt32 {
        UInt32(bytes[offset])
            | (UInt32(bytes[offset + 1]) << 8)
            | (UInt32(bytes[offset + 2]) << 16)
            | (UInt32(bytes[offset + 3]) << 24)
    }
}
