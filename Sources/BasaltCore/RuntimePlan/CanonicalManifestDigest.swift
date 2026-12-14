import CryptoKit
import Foundation

public enum CanonicalManifestDigest {
    public static func canonicalJSONData<T: Encodable>(_ value: T) throws(BasaltError) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.dateEncodingStrategy = .iso8601
        encoder.nonConformingFloatEncodingStrategy = .throw
        do {
            return try encoder.encode(value)
        } catch {
            throw .invalidRequestStructure(
                details: "canonical manifest JSON encoding failed: \(error.localizedDescription)"
            )
        }
    }

    public static func sha256Hex(of data: Data) -> String {
        let digest = SHA256.hash(data: data)
        var out = String()
        out.reserveCapacity(64)
        for byte in digest {
            if byte < 16 { out.append("0") }
            out.append(String(byte, radix: 16, uppercase: false))
        }
        return out
    }

    public static func sha256Hex<T: Encodable>(of value: T) throws(BasaltError) -> String {
        let data = try canonicalJSONData(value)
        return sha256Hex(of: data)
    }
}
