import Foundation

public struct OverlayManifest: Sendable, Codable, Equatable {
    public enum Kind: String, Sendable, Codable, Equatable, CaseIterable {
        case rankOneAdapter = "rank_one_adapter"
        case steeringCommit = "steering_commit"
    }

    public struct RankOneFactors: Sendable, Equatable {
        public var input: [Float]
        public var output: [Float]
        public var scale: Float

        public init(input: [Float], output: [Float], scale: Float) {
            self.input = input
            self.output = output
            self.scale = scale
        }
    }

    public static let currentVersion = 1
    public static let maxVectorElements = 131_072
    public static let maxFileBytes = 16 * 1024 * 1024

    public var version: Int = OverlayManifest.currentVersion
    public var kind: Kind
    public var layer: Int?
    public var module: String
    public var u: String
    public var v: String
    public var uCount: Int
    public var vCount: Int
    public var scale: Float
    public var gates: GateRequest?
    public var fingerprint: String

    public init(
        kind: Kind,
        layer: Int? = nil,
        module: String,
        factors: RankOneFactors,
        gates: GateRequest? = nil,
        fingerprint: String
    ) throws(BasaltError) {
        self.version = Self.currentVersion
        self.kind = kind
        self.layer = layer
        self.module = module
        self.u = try Self.encodeFloat16(factors.input, label: "u")
        self.v = try Self.encodeFloat16(factors.output, label: "v")
        self.uCount = factors.input.count
        self.vCount = factors.output.count
        self.scale = factors.scale
        self.gates = gates
        self.fingerprint = fingerprint
        try validate()
    }

    public func validate() throws(BasaltError) {
        guard version == Self.currentVersion else {
            throw .invalidRequestStructure(details: "overlay manifest: unsupported version \(version); expected \(Self.currentVersion)")
        }
        guard !module.isEmpty, !module.contains(".."), !module.contains(where: \.isWhitespace) else {
            throw .invalidRequestStructure(details: "overlay manifest: module path must be non-empty without whitespace or '..'")
        }
        if let layer, layer < 0 {
            throw .invalidRequestStructure(details: "overlay manifest: layer must be non-negative, got \(layer)")
        }
        guard scale.isFinite else {
            throw .invalidRequestStructure(details: "overlay manifest: scale must be finite")
        }
        guard Self.isValidFingerprint(fingerprint) else {
            throw .invalidRequestStructure(details: "overlay manifest: fingerprint must be a 64-character hex ParameterFingerprint digest")
        }
        if let gates {
            try Self.validateGate(gates)
        }
        _ = try Self.decodeFloat16(u, expectedCount: uCount, label: "u")
        _ = try Self.decodeFloat16(v, expectedCount: vCount, label: "v")
    }

    public func decodedFactors() throws(BasaltError) -> RankOneFactors {
        try validate()
        let input = try Self.decodeFloat16(u, expectedCount: uCount, label: "u")
        let output = try Self.decodeFloat16(v, expectedCount: vCount, label: "v")
        return RankOneFactors(input: input, output: output, scale: scale)
    }

    public func toAdapterSource() throws(BasaltError) -> AdapterSource {
        let factors = try decodedFactors()
        return .rankOne(module: module, input: factors.input, output: factors.output, scale: factors.scale)
    }

    public func toJSON() throws(BasaltError) -> String {
        try validate()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        do {
            let data = try encoder.encode(self)
            guard let text = String(data: data, encoding: .utf8) else {
                throw BasaltError.inferenceError("overlay manifest: encoded JSON is not UTF-8")
            }
            return text
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("overlay manifest: failed to encode JSON: \(error.localizedDescription)")
        }
    }
}

extension OverlayManifest {
    public static func inferredLayer(from module: String) -> Int? {
        let parts = module.split(separator: ".")
        guard let index = parts.firstIndex(of: "layers"), index + 1 < parts.count else { return nil }
        return Int(parts[index + 1])
    }

    public static func isValidFingerprint(_ value: String) -> Bool {
        value.count == 64 && value.utf8.allSatisfy { byte in
            (48 ... 57).contains(byte) || (97 ... 102).contains(byte) || (65 ... 70).contains(byte)
        }
    }

    public static func encodeFloat16(_ values: [Float], label: String = "factor") throws(BasaltError) -> String {
        guard (1 ... maxVectorElements).contains(values.count) else {
            throw .invalidRequestStructure(details: "overlay manifest: \(label) count must be in 1...\(maxVectorElements)")
        }
        var data = Data()
        data.reserveCapacity(values.count * 2)
        for (index, value) in values.enumerated() {
            guard value.isFinite else {
                throw .invalidRequestStructure(details: "overlay manifest: \(label)[\(index)] is not finite")
            }
            let half = Float16(value)
            guard half.isFinite else {
                throw .invalidRequestStructure(details: "overlay manifest: \(label)[\(index)] overflows float16")
            }
            let bits = half.bitPattern
            data.append(UInt8(bits & 0xFF))
            data.append(UInt8(bits >> 8))
        }
        return data.base64EncodedString()
    }

    public static func decodeFloat16(_ base64: String, expectedCount: Int, label: String = "factor") throws(BasaltError) -> [Float] {
        guard (1 ... maxVectorElements).contains(expectedCount) else {
            throw .invalidRequestStructure(details: "overlay manifest: \(label) count must be in 1...\(maxVectorElements)")
        }
        guard let data = Data(base64Encoded: base64) else {
            throw .invalidRequestStructure(details: "overlay manifest: \(label) is not valid base64")
        }
        guard data.count == expectedCount * 2 else {
            throw .invalidRequestStructure(details: "overlay manifest: \(label) has \(data.count) bytes, expected \(expectedCount * 2)")
        }
        var out: [Float] = []
        out.reserveCapacity(expectedCount)
        let bytes = Array(data)
        for index in 0 ..< expectedCount {
            let offset = index * 2
            let bits = UInt16(bytes[offset]) | (UInt16(bytes[offset + 1]) << 8)
            let half = Float16(bitPattern: bits)
            guard half.isFinite else {
                throw .invalidRequestStructure(details: "overlay manifest: \(label)[\(index)] is not finite")
            }
            out.append(Float(half))
        }
        return out
    }

    public static func fromJSON(_ text: String) throws(BasaltError) -> OverlayManifest {
        try fromJSONData(Data(text.utf8))
    }

    public static func fromJSONData(_ data: Data) throws(BasaltError) -> OverlayManifest {
        guard data.count <= maxFileBytes else {
            throw .invalidRequestStructure(details: "overlay manifest exceeds \(maxFileBytes) bytes")
        }
        let manifest: OverlayManifest
        do {
            manifest = try JSONDecoder().decode(OverlayManifest.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "overlay manifest JSON is invalid: \(error.localizedDescription)")
        }
        try manifest.validate()
        return manifest
    }

    public static func load(fromFile path: String) throws(BasaltError) -> OverlayManifest {
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath).resolvingSymlinksInPath()
        let data: Data
        do {
            let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
            guard (attributes[.type] as? FileAttributeType) == .typeRegular else {
                throw BasaltError.invalidRequestStructure(details: "overlay manifest \(url.path) must be a regular file")
            }
            if let size = attributes[.size] as? NSNumber, size.intValue > maxFileBytes {
                throw BasaltError.invalidRequestStructure(details: "overlay manifest \(url.path) exceeds \(maxFileBytes) bytes")
            }
            data = try Data(contentsOf: url)
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .invalidRequestStructure(details: "overlay manifest cannot be read at \(url.path)")
        }
        return try fromJSONData(data)
    }

    private static func validateGate(_ gates: GateRequest) throws(BasaltError) {
        guard gates.maxKL.isFinite, gates.maxKL >= 0, gates.maxPerplexityRise.isFinite, gates.maxPerplexityRise >= 0 else {
            throw .invalidRequestStructure(details: "overlay manifest: gates maxKL and maxPerplexityRise must be finite and non-negative")
        }
        guard gates.target.allSatisfy({ !$0.expected.isEmpty }) else {
            throw .invalidRequestStructure(details: "overlay manifest: every gate target needs a non-empty expected answer")
        }
    }
}
