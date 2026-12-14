import Foundation

public enum QuantizationSchemeKind: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case none, affine, qweight, mxfp4, nvfp4, fp8, nf4, macaq, flatquant, lirquant, qtip, unknown
}

public struct QuantizationMetadataHint: Sendable, Equatable, Codable, Hashable {
    public struct Flags: Sendable, Equatable, Codable, Hashable {
        public let hasScales: Bool
        public let hasBiases: Bool
        public let hasQWeight: Bool
        public let hasMXFP4Scales: Bool
        public let hasNVFP4Scales: Bool
        public let hasMACaQTensors: Bool
        public let hasFlatQuantTensors: Bool
        public let hasLIRQuantTensors: Bool

        public init(
            hasScales: Bool = false, hasBiases: Bool = false, hasQWeight: Bool = false,
            hasMXFP4Scales: Bool = false, hasNVFP4Scales: Bool = false
        ) {
            (self.hasScales, self.hasBiases, self.hasQWeight) = (hasScales, hasBiases, hasQWeight)
            (self.hasMXFP4Scales, self.hasNVFP4Scales) = (hasMXFP4Scales, hasNVFP4Scales)
            (self.hasMACaQTensors, self.hasFlatQuantTensors, self.hasLIRQuantTensors) = (false, false, false)
        }

        public init(base: Flags, macaq: Bool, flatquant: Bool, lirquant: Bool) {
            self.hasScales = base.hasScales
            self.hasBiases = base.hasBiases
            self.hasQWeight = base.hasQWeight
            self.hasMXFP4Scales = base.hasMXFP4Scales
            self.hasNVFP4Scales = base.hasNVFP4Scales
            self.hasMACaQTensors = macaq
            self.hasFlatQuantTensors = flatquant
            self.hasLIRQuantTensors = lirquant
        }
    }

    public struct Details: Sendable, Equatable, Codable, Hashable {
        public let detectedSuffixes: [String]
        public let scaleDTypes: [String]
        public let configMethod: String?
        public let bits: Int?
        public let groupSize: Int?

        public init(
            detectedSuffixes: [String] = [], scaleDTypes: [String] = [],
            configMethod: String? = nil, bits: Int? = nil, groupSize: Int? = nil
        ) {
            self.detectedSuffixes = detectedSuffixes
            self.scaleDTypes = scaleDTypes
            self.configMethod = configMethod
            self.bits = bits
            self.groupSize = groupSize
        }
    }

    public let primaryScheme: QuantizationSchemeKind
    public let detectedSchemes: [QuantizationSchemeKind]
    public let quantizedBaseCount: Int
    public let flags: Flags
    public let details: Details

    public init(
        primaryScheme: QuantizationSchemeKind = .none,
        detectedSchemes: [QuantizationSchemeKind] = [],
        quantizedBaseCount: Int = 0,
        flags: Flags = Flags(),
        details: Details = Details()
    ) {
        self.primaryScheme = primaryScheme
        self.detectedSchemes = detectedSchemes
        self.quantizedBaseCount = quantizedBaseCount
        self.flags = flags
        self.details = details
    }

    public var isQuantized: Bool { primaryScheme != .none || !detectedSchemes.isEmpty }
    public var hasScales: Bool { flags.hasScales }
    public var hasBiases: Bool { flags.hasBiases }
    public var hasQWeight: Bool { flags.hasQWeight }
    public var hasMXFP4Scales: Bool { flags.hasMXFP4Scales }
    public var hasNVFP4Scales: Bool { flags.hasNVFP4Scales }
    public var hasMACaQTensors: Bool { flags.hasMACaQTensors }
    public var hasFlatQuantTensors: Bool { flags.hasFlatQuantTensors }
    public var hasLIRQuantTensors: Bool { flags.hasLIRQuantTensors }
    public var detectedSuffixes: [String] { details.detectedSuffixes }
    public var scaleDTypes: [String] { details.scaleDTypes }
    public var configMethod: String? { details.configMethod }
    public var bits: Int? { details.bits }
    public var groupSize: Int? { details.groupSize }
}

public struct TensorDescriptor: Sendable, Equatable, Codable, Hashable {
    public let name: String
    public let normalizedPath: String
    public let shape: [Int]
    public let dtype: String
    public let byteOffset: Int64
    public let byteLength: Int64
    public let shardID: String

    public init(
        name: String, shape: [Int], dtype: String,
        byteOffset: Int64, byteLength: Int64, shardID: String
    ) {
        self.name = name
        self.normalizedPath = TensorTopologyScanner.normalizePath(name)
        self.shape = shape
        self.dtype = dtype
        self.byteOffset = byteOffset
        self.byteLength = byteLength
        self.shardID = shardID
    }

    public var elementCount: Int {
        var total = 1
        for dim in shape {
            let (next, overflow) = total.multipliedReportingOverflow(by: max(0, dim))
            if overflow { return 0 }
            total = next
        }
        return total
    }
}

public enum TopologyConfigValue: Sendable, Equatable, Hashable {
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case array([TopologyConfigValue])
    case object([String: TopologyConfigValue])

    public var boolValue: Bool? {
        if case .bool(let value) = self { return value }
        return nil
    }

    public var intValue: Int? {
        switch self {
        case .int(let value): return value
        case .double(let value) where value.isFinite && value.rounded(.towardZero) == value:
            return (value >= Double(Int.min) && value <= Double(Int.max)) ? Int(value) : nil
        default: return nil
        }
    }

    public var doubleValue: Double? {
        switch self {
        case .double(let value): return value
        case .int(let value): return Double(value)
        default: return nil
        }
    }

    public var stringValue: String? {
        if case .string(let value) = self { return value }
        return nil
    }

    public var arrayValue: [TopologyConfigValue]? {
        if case .array(let value) = self { return value }
        return nil
    }

    public var objectValue: [String: TopologyConfigValue]? {
        if case .object(let value) = self { return value }
        return nil
    }
}

extension TopologyConfigValue: Codable {
    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() { self = .null }
        else if let v = try? container.decode(Bool.self) { self = .bool(v) }
        else if let v = try? container.decode(Int.self) { self = .int(v) }
        else if let v = try? container.decode(Double.self) { self = .double(v) }
        else if let v = try? container.decode(String.self) { self = .string(v) }
        else if let v = try? container.decode([TopologyConfigValue].self) { self = .array(v) }
        else if let v = try? container.decode([String: TopologyConfigValue].self) { self = .object(v) }
        else { throw DecodingError.dataCorruptedError(in: container, debugDescription: "Unsupported config value") }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .null: try container.encodeNil()
        case .bool(let v): try container.encode(v)
        case .int(let v): try container.encode(v)
        case .double(let v): try container.encode(v)
        case .string(let v): try container.encode(v)
        case .array(let v): try container.encode(v)
        case .object(let v): try container.encode(v)
        }
    }

    public static func fromJSONObject(_ raw: Any, path: String = "config.json") throws(BasaltError) -> TopologyConfigValue {
        if raw is NSNull { return .null }
        if let text = raw as? String { return .string(text) }
        if let list = raw as? [Any] {
            var out: [TopologyConfigValue] = []
            out.reserveCapacity(list.count)
            for item in list { out.append(try fromJSONObject(item, path: path)) }
            return .array(out)
        }
        if let dict = raw as? [String: Any] {
            var out: [String: TopologyConfigValue] = [:]
            out.reserveCapacity(dict.count)
            for (key, value) in dict { out[key] = try fromJSONObject(value, path: path) }
            return .object(out)
        }
        if let num = raw as? NSNumber {
            if CFGetTypeID(num) == CFBooleanGetTypeID() { return .bool(num.boolValue) }
            if let intVal = raw as? Int { return .int(intVal) }
            let dbl = num.doubleValue
            guard dbl.isFinite else { throw .modelConfigurationInvalid(path: path, reason: "non-finite number in config") }
            return .double(dbl)
        }
        throw .modelConfigurationInvalid(path: path, reason: "unsupported JSON type in config")
    }
}

public struct ConfigSnapshot: Sendable, Equatable, Codable {
    public let modelType: String?
    public let architectures: [String]
    public let hiddenSize: Int?
    public let numHiddenLayers: Int?
    public let numAttentionHeads: Int?
    public let numKeyValueHeads: Int?
    public let intermediateSize: Int?
    public let vocabSize: Int?
    public let maxPositionEmbeddings: Int?
    public let tieWordEmbeddings: Bool?
    public let torchDType: String?
    public let numExperts: Int?
    public let numExpertsPerToken: Int?
    public let rawFields: [String: TopologyConfigValue]
    public let appliedOverrides: [String: TopologyConfigValue]

    public init(rawFields: [String: TopologyConfigValue], appliedOverrides: [String: TopologyConfigValue] = [:]) {
        let tc = rawFields["text_config"]?.objectValue ?? [:]
        let bmc = rawFields["brain_model_config"]?.objectValue ?? [:]
        let bmcEncoder = bmc["encoder"]?.objectValue ?? [:]
        self.rawFields = rawFields
        self.appliedOverrides = appliedOverrides
        let rawModelType = Self.firstString(["model_type"], primary: rawFields, fallback: tc)
        self.modelType = rawModelType ?? (!bmc.isEmpty ? UniversalBrainBaseConfiguration.modelType : nil)
        self.architectures = (rawFields["architectures"]?.arrayValue ?? []).compactMap(\.stringValue)
        self.hiddenSize = Self.firstInt(["hidden_size", "d_model", "encoder_dim"], primary: rawFields, fallback: tc.isEmpty ? bmc : tc)
        self.numHiddenLayers = Self.firstInt(["num_hidden_layers", "depth"], primary: rawFields, fallback: tc.isEmpty ? bmcEncoder : tc)
        self.numAttentionHeads = Self.firstInt(["num_attention_heads", "n_heads", "heads"], primary: rawFields, fallback: tc.isEmpty ? bmcEncoder : tc)
        self.numKeyValueHeads = Self.firstInt(["num_key_value_heads", "n_kv_heads"], primary: rawFields, fallback: tc)
        self.intermediateSize = Self.firstInt(["intermediate_size", "mlp_hidden_size"], primary: rawFields, fallback: tc)
        self.vocabSize = Self.firstInt(["vocab_size"], primary: rawFields, fallback: tc)
        self.maxPositionEmbeddings = Self.firstInt(["max_position_embeddings"], primary: rawFields, fallback: tc)
        self.tieWordEmbeddings = Self.firstValue(["tie_word_embeddings"], primary: rawFields, fallback: tc)?.boolValue
        self.torchDType = Self.firstString(["torch_dtype", "dtype"], primary: rawFields, fallback: tc)
        self.numExperts = Self.firstInt(["num_local_experts", "num_experts"], primary: rawFields, fallback: tc)
        self.numExpertsPerToken = Self.firstInt(["num_experts_per_tok"], primary: rawFields, fallback: tc)
    }

    public func merging(overrides: [String: TopologyConfigValue]) -> ConfigSnapshot {
        guard !overrides.isEmpty else { return self }
        return ConfigSnapshot(
            rawFields: Self.deepMerge(base: rawFields, overlay: overrides),
            appliedOverrides: Self.deepMerge(base: appliedOverrides, overlay: overrides)
        )
    }

    public static func deepMerge(
        base: [String: TopologyConfigValue],
        overlay: [String: TopologyConfigValue]
    ) -> [String: TopologyConfigValue] {
        var result = base
        for (key, value) in overlay {
            if case .object(let childOverlay) = value, case .object(let childBase)? = result[key] {
                result[key] = .object(deepMerge(base: childBase, overlay: childOverlay))
            } else {
                result[key] = value
            }
        }
        return result
    }

    private static func firstValue(
        _ keys: [String], primary: [String: TopologyConfigValue], fallback: [String: TopologyConfigValue]
    ) -> TopologyConfigValue? {
        for key in keys {
            if let v = primary[key] { return v }
            if let v = fallback[key] { return v }
        }
        return nil
    }

    private static func firstString(
        _ keys: [String], primary: [String: TopologyConfigValue], fallback: [String: TopologyConfigValue]
    ) -> String? {
        for key in keys {
            if let v = primary[key]?.stringValue { return v }
            if let v = fallback[key]?.stringValue { return v }
        }
        return nil
    }

    private static func firstInt(
        _ keys: [String], primary: [String: TopologyConfigValue], fallback: [String: TopologyConfigValue]
    ) -> Int? {
        for key in keys {
            if let v = primary[key]?.intValue { return v }
            if let v = fallback[key]?.intValue { return v }
        }
        return nil
    }
}

public struct CheckpointTopology: Sendable, Equatable, Codable {
    public struct SourceSummary: Sendable, Equatable, Codable {
        public let sourcePath: String
        public let shardNames: [String]
        public let totalFileBytes: Int64
        public let tensorCount: Int
        public let metadata: [String: String]

        public init(
            sourcePath: String, shardNames: [String], totalFileBytes: Int64,
            tensorCount: Int, metadata: [String: String]
        ) {
            (self.sourcePath, self.shardNames, self.totalFileBytes) = (sourcePath, shardNames, totalFileBytes)
            (self.tensorCount, self.metadata) = (tensorCount, metadata)
        }
    }

    public struct Partitions: Sendable, Equatable, Codable {
        public let layers: [Int: [TensorDescriptor]]
        public let embeddingsAndHeads: [TensorDescriptor]
        public let multimodalTowers: [TensorDescriptor]
        public let auxiliaryBuffers: [TensorDescriptor]

        public init(
            layers: [Int: [TensorDescriptor]], embeddingsAndHeads: [TensorDescriptor],
            multimodalTowers: [TensorDescriptor], auxiliaryBuffers: [TensorDescriptor]
        ) {
            self.layers = layers
            self.embeddingsAndHeads = embeddingsAndHeads
            self.multimodalTowers = multimodalTowers
            self.auxiliaryBuffers = auxiliaryBuffers
        }
    }

    public let summary: SourceSummary
    public let partitions: Partitions
    public let quantization: QuantizationMetadataHint
    public let config: ConfigSnapshot?

    public init(
        summary: SourceSummary, partitions: Partitions,
        quantization: QuantizationMetadataHint, config: ConfigSnapshot?
    ) {
        self.summary = summary
        self.partitions = partitions
        self.quantization = quantization
        self.config = config
    }

    public var sourcePath: String { summary.sourcePath }
    public var shardNames: [String] { summary.shardNames }
    public var totalFileBytes: Int64 { summary.totalFileBytes }
    public var tensorCount: Int { summary.tensorCount }
    public var metadata: [String: String] { summary.metadata }
    public var layers: [Int: [TensorDescriptor]] { partitions.layers }
    public var embeddingsAndHeads: [TensorDescriptor] { partitions.embeddingsAndHeads }
    public var multimodalTowers: [TensorDescriptor] { partitions.multimodalTowers }
    public var auxiliaryBuffers: [TensorDescriptor] { partitions.auxiliaryBuffers }
    public var layerIndices: [Int] { partitions.layers.keys.sorted() }

    public var allTensors: [TensorDescriptor] {
        var combined: [TensorDescriptor] = []
        combined.reserveCapacity(tensorCount)
        combined.append(contentsOf: embeddingsAndHeads)
        for idx in layerIndices { if let bucket = layers[idx] { combined.append(contentsOf: bucket) } }
        combined.append(contentsOf: multimodalTowers)
        combined.append(contentsOf: auxiliaryBuffers)
        return combined.sorted {
            $0.normalizedPath == $1.normalizedPath ? $0.name < $1.name : $0.normalizedPath < $1.normalizedPath
        }
    }
}

enum TopologyYAMLParser {
    struct Line {
        let indent: Int
        let content: String
    }

    static let maxDepth = 32

    static func parse(_ yaml: String, path: String) throws(BasaltError) -> [String: TopologyConfigValue] {
        let lines = try tokenizeLines(yaml, path: path)
        guard !lines.isEmpty else { return [:] }
        var index = 0
        let root = try parseBlock(lines: lines, index: &index, depth: 0, path: path)
        guard index == lines.count, case .object(let dict) = root else {
            throw .modelConfigurationInvalid(path: path, reason: "YAML overrides root must be a key-value mapping")
        }
        return dict
    }

    private static func tokenizeLines(_ yaml: String, path: String) throws(BasaltError) -> [Line] {
        var out: [Line] = []
        for raw in yaml.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline) {
            let lineStr = String(raw)
            var indent = 0
            for ch in lineStr {
                if ch == " " { indent += 1 }
                else if ch == "\t" {
                    throw .modelConfigurationInvalid(path: path, reason: "YAML tabs are not permitted for indentation")
                } else { break }
            }
            let stripped = stripComment(String(lineStr.dropFirst(indent))).trimmingCharacters(in: .whitespaces)
            if stripped.isEmpty || stripped == "---" || stripped == "..." { continue }
            out.append(Line(indent: indent, content: stripped))
        }
        return out
    }

    private static func stripComment(_ text: String) -> String {
        var quote: Character?
        var escaped = false
        var out = ""
        for ch in text {
            if let q = quote {
                out.append(ch)
                if escaped { escaped = false }
                else if ch == "\\" && q == "\"" { escaped = true }
                else if ch == q { quote = nil }
            } else if ch == "\"" || ch == "'" {
                quote = ch
                out.append(ch)
            } else if ch == "#" { break }
            else { out.append(ch) }
        }
        return out
    }

    private static func parseBlock(
        lines: [Line], index: inout Int, depth: Int, path: String
    ) throws(BasaltError) -> TopologyConfigValue {
        guard depth <= maxDepth else { throw .modelConfigurationInvalid(path: path, reason: "YAML nesting depth exceeds limit") }
        let baseIndent = lines[index].indent
        if lines[index].content == "-" || lines[index].content.hasPrefix("- ") {
            return try parseSequence(lines: lines, index: &index, baseIndent: baseIndent, depth: depth, path: path)
        }
        var dict: [String: TopologyConfigValue] = [:]
        while index < lines.count, lines[index].indent == baseIndent {
            let line = lines[index]
            guard !line.content.hasPrefix("- "), line.content != "-" else { break }
            let pair = try splitKeyValue(line.content, path: path)
            index += 1
            if pair.value.isEmpty {
                let hasChild = index < lines.count && (lines[index].indent > baseIndent ||
                    (lines[index].indent == baseIndent && (lines[index].content.hasPrefix("- ") || lines[index].content == "-")))
                dict[pair.key] = hasChild ? try parseBlock(lines: lines, index: &index, depth: depth + 1, path: path) : .null
            } else {
                dict[pair.key] = try parseInlineValue(pair.value, depth: depth + 1, path: path)
            }
        }
        return .object(dict)
    }

    private static func parseSequence(
        lines: [Line], index: inout Int, baseIndent: Int, depth: Int, path: String
    ) throws(BasaltError) -> TopologyConfigValue {
        var items: [TopologyConfigValue] = []
        while index < lines.count, lines[index].indent == baseIndent,
              lines[index].content == "-" || lines[index].content.hasPrefix("- ") {
            let rest = String(lines[index].content.dropFirst()).trimmingCharacters(in: .whitespaces)
            index += 1
            if rest.isEmpty {
                let hasChild = index < lines.count && lines[index].indent > baseIndent
                items.append(hasChild ? try parseBlock(lines: lines, index: &index, depth: depth + 1, path: path) : .null)
            } else {
                items.append(try parseInlineValue(rest, depth: depth + 1, path: path))
            }
        }
        return .array(items)
    }
}

extension TopologyYAMLParser {
    private static func splitKeyValue(_ content: String, path: String) throws(BasaltError) -> (key: String, value: String) {
        var quote: Character?
        var idx = content.startIndex
        while idx < content.endIndex {
            let ch = content[idx]
            if let q = quote { if ch == q { quote = nil } }
            else if ch == "\"" || ch == "'" { quote = ch }
            else if ch == ":" {
                let next = content.index(after: idx)
                if next == content.endIndex || content[next] == " " {
                    let key = try unquote(String(content[..<idx]).trimmingCharacters(in: .whitespaces), path: path)
                    guard !key.isEmpty else { throw .modelConfigurationInvalid(path: path, reason: "empty YAML key") }
                    return (key, String(content[next...]).trimmingCharacters(in: .whitespaces))
                }
            }
            idx = content.index(after: idx)
        }
        throw .modelConfigurationInvalid(path: path, reason: "expected 'key: value' in YAML line '\(content)'")
    }

    private static func parseInlineValue(_ raw: String, depth: Int, path: String) throws(BasaltError) -> TopologyConfigValue {
        guard depth <= maxDepth else { throw .modelConfigurationInvalid(path: path, reason: "YAML flow nesting depth exceeds limit") }
        if raw.hasPrefix("[") || raw.hasPrefix("{") { return try parseFlowValue(raw, depth: depth, path: path) }
        if raw.hasPrefix("\"") || raw.hasPrefix("'") { return .string(try unquote(raw, path: path)) }
        switch raw.lowercased() {
        case "null", "~": return .null
        case "true": return .bool(true)
        case "false": return .bool(false)
        case ".nan", "nan", ".inf", "+.inf", "-.inf", "inf", "+inf", "-inf":
            throw .modelConfigurationInvalid(path: path, reason: "non-finite YAML number '\(raw)'")
        default: break
        }
        if let intVal = Int(raw) { return .int(intVal) }
        if let dblVal = Double(raw) {
            guard dblVal.isFinite else { throw .modelConfigurationInvalid(path: path, reason: "non-finite YAML number '\(raw)'") }
            return .double(dblVal)
        }
        return .string(raw)
    }

    private static func parseFlowValue(_ raw: String, depth: Int, path: String) throws(BasaltError) -> TopologyConfigValue {
        if raw.hasPrefix("[") && raw.hasSuffix("]") {
            let inner = String(raw.dropFirst().dropLast()).trimmingCharacters(in: .whitespaces)
            if inner.isEmpty { return .array([]) }
            var items: [TopologyConfigValue] = []
            for part in try splitFlow(inner, path: path) { items.append(try parseInlineValue(part, depth: depth + 1, path: path)) }
            return .array(items)
        }
        if raw.hasPrefix("{") && raw.hasSuffix("}") {
            let inner = String(raw.dropFirst().dropLast()).trimmingCharacters(in: .whitespaces)
            if inner.isEmpty { return .object([:]) }
            var dict: [String: TopologyConfigValue] = [:]
            for part in try splitFlow(inner, path: path) {
                let pair = try splitKeyValue(part, path: path)
                dict[pair.key] = try parseInlineValue(pair.value, depth: depth + 1, path: path)
            }
            return .object(dict)
        }
        throw .modelConfigurationInvalid(path: path, reason: "unclosed bracket in YAML flow '\(raw)'")
    }

    private static func splitFlow(_ text: String, path: String) throws(BasaltError) -> [String] {
        var (parts, current, depth) = ([String](), "", 0)
        var quote: Character?
        for ch in text {
            if let q = quote {
                current.append(ch)
                if ch == q { quote = nil }
                continue
            }
            if ch == "\"" || ch == "'" { quote = ch }
            else if ch == "[" || ch == "{" { depth += 1 }
            else if ch == "]" || ch == "}" { depth -= 1 }
            else if ch == "," && depth == 0 {
                let trimmed = current.trimmingCharacters(in: .whitespaces)
                guard !trimmed.isEmpty else { throw .modelConfigurationInvalid(path: path, reason: "empty element in YAML flow") }
                parts.append(trimmed)
                current = ""
                continue
            }
            current.append(ch)
        }
        guard quote == nil, depth == 0 else { throw .modelConfigurationInvalid(path: path, reason: "unclosed delimiter in YAML flow") }
        let last = current.trimmingCharacters(in: .whitespaces)
        if !last.isEmpty { parts.append(last) }
        return parts
    }

    private static func unquote(_ text: String, path: String) throws(BasaltError) -> String {
        if text.hasPrefix("\"") && text.hasSuffix("\"") && text.count >= 2 {
            return String(text.dropFirst().dropLast())
                .replacingOccurrences(of: "\\\"", with: "\"")
                .replacingOccurrences(of: "\\\\", with: "\\")
        }
        if text.hasPrefix("'") && text.hasSuffix("'") && text.count >= 2 {
            return String(text.dropFirst().dropLast()).replacingOccurrences(of: "''", with: "'")
        }
        if text.hasPrefix("\"") || text.hasPrefix("'") {
            throw .modelConfigurationInvalid(path: path, reason: "unclosed quote in YAML token '\(text)'")
        }
        return text
    }
}
