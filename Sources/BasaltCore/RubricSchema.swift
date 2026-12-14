import Darwin
import Foundation

package enum RubricFileReader {
    static let defaultMaxBytes = 16 * 1024 * 1024

    package static func readRegularFile(
        at path: String,
        prefix: String,
        maxBytes: Int = defaultMaxBytes
    ) throws(BasaltError) -> Data {
        let expanded = (path as NSString).expandingTildeInPath
        let fd = Darwin.open(expanded, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        if fd < 0 {
            let code = errno
            let reason = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw .invalidRequestStructure(details: "\(prefix): cannot open file \(expanded): \(reason)")
        }
        var statBuf = stat()
        guard Darwin.fstat(fd, &statBuf) == 0, (statBuf.st_mode & S_IFMT) == S_IFREG else {
            _ = Darwin.close(fd)
            throw .invalidRequestStructure(details: "\(prefix): \(expanded) must be a regular file")
        }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        do {
            let data = try handle.read(upToCount: maxBytes + 1) ?? Data()
            guard data.count <= maxBytes else {
                throw BasaltError.invalidRequestStructure(details: "\(prefix): file \(expanded) exceeds \(maxBytes >> 20) MiB limit")
            }
            return data
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .invalidRequestStructure(details: "\(prefix): cannot read file \(expanded): \(error.localizedDescription)")
        }
    }
}

public struct RubricJudgeLogits: Sendable, Equatable, Codable {
    public var yes: Double
    public var no: Double

    public init(yes: Double, no: Double) {
        self.yes = yes
        self.no = no
    }
}

public enum RubricCriterionKind: String, Sendable, Equatable, Codable, CaseIterable {
    case regex
    case jsonSchema = "json_schema"
    case containsAll = "contains_all"
    case forbids
    case lengthRange = "length_range"
    case numericTolerance = "numeric_tolerance"
    case math
    case code
    case llmJudge = "llm_judge"
}

public enum RubricCriterionSpec: Sendable, Equatable {
    case regex(pattern: String, caseSensitive: Bool = true, extractAnswer: Bool = false)
    case jsonSchema(schema: String, strict: Bool = false, extractAnswer: Bool = false)
    case containsAll(terms: [String], caseSensitive: Bool = false)
    case forbids(terms: [String], caseSensitive: Bool = false)
    case lengthRange(minChars: Int? = nil, maxChars: Int? = nil, minWords: Int? = nil, maxWords: Int? = nil)
    case numericTolerance(expected: Double? = nil, tolerance: Double = 1e-6, relative: Bool = false)
    case math(expected: String? = nil, numericTolerance: Double = 1e-6)
    case code(image: String? = nil, timeoutSeconds: Int = 10, tests: String? = nil)
    case llmJudge(question: String, yesToken: String = "yes", noToken: String = "no")

    public var kind: RubricCriterionKind {
        switch self {
        case .regex: .regex
        case .jsonSchema: .jsonSchema
        case .containsAll: .containsAll
        case .forbids: .forbids
        case .lengthRange: .lengthRange
        case .numericTolerance: .numericTolerance
        case .math: .math
        case .code: .code
        case .llmJudge: .llmJudge
        }
    }
}

public struct RubricCriterion: Sendable, Equatable, Codable {
    public var id: String
    public var weight: Double
    public var description: String?
    public var spec: RubricCriterionSpec

    public var kind: RubricCriterionKind { spec.kind }

    public init(
        id: String,
        weight: Double = 1.0,
        description: String? = nil,
        spec: RubricCriterionSpec
    ) {
        self.id = id
        self.weight = weight
        self.description = description
        self.spec = spec
    }

    public init(from decoder: any Decoder) throws {
        let root = try decoder.container(keyedBy: FlexCodingKey.self)
        self.id = try root.decode(String.self, forKey: FlexCodingKey("id"))
        self.weight = try root.decode(Double.self, forKey: FlexCodingKey("weight"))
        self.description = try root.decodeIfPresent(String.self, forKey: FlexCodingKey("description"))
        let kind = try root.decode(RubricCriterionKind.self, forKey: FlexCodingKey("kind"))
        let params = (try? root.nestedContainer(keyedBy: FlexCodingKey.self, forKey: FlexCodingKey("parameters"))) ?? root
        self.spec = try Self.decodeSpec(kind: kind, params: params, fallback: root)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: FlexCodingKey.self)
        try c.encode(id, forKey: FlexCodingKey("id"))
        try c.encode(weight, forKey: FlexCodingKey("weight"))
        try c.encode(kind, forKey: FlexCodingKey("kind"))
        try c.encodeIfPresent(description, forKey: FlexCodingKey("description"))
        try Self.encodeSpec(spec, into: &c)
    }
}

public struct RubricDefinition: Sendable, Equatable, Codable {
    public static let currentSchemaVersion = 1

    public var schemaVersion: Int
    public var name: String
    public var description: String?
    public var passThreshold: Double
    public var criteria: [RubricCriterion]

    public var totalWeight: Double {
        criteria.reduce(0.0) { $0 + max(0.0, $1.weight) }
    }

    public var containsCodeCriterion: Bool {
        criteria.contains { $0.kind == .code }
    }

    public var containsJudgeCriterion: Bool {
        criteria.contains { $0.kind == .llmJudge }
    }

    public init(
        schemaVersion: Int = RubricDefinition.currentSchemaVersion,
        name: String = "rubric",
        description: String? = nil,
        passThreshold: Double = 0.5,
        criteria: [RubricCriterion]
    ) {
        self.schemaVersion = schemaVersion
        self.name = name
        self.description = description
        self.passThreshold = passThreshold
        self.criteria = criteria
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: FlexCodingKey.self)
        self.schemaVersion = try c.decodeFirstIfPresent(Int.self, "schemaVersion", "schema_version") ?? Self.currentSchemaVersion
        self.name = try c.decodeIfPresent(String.self, forKey: FlexCodingKey("name")) ?? "rubric"
        self.description = try c.decodeIfPresent(String.self, forKey: FlexCodingKey("description"))
        self.passThreshold = try c.decodeFirstIfPresent(Double.self, "passThreshold", "pass_threshold") ?? 0.5
        self.criteria = try c.decode([RubricCriterion].self, forKey: FlexCodingKey("criteria"))
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: FlexCodingKey.self)
        try c.encode(schemaVersion, forKey: FlexCodingKey("schemaVersion"))
        try c.encode(name, forKey: FlexCodingKey("name"))
        try c.encodeIfPresent(description, forKey: FlexCodingKey("description"))
        try c.encode(passThreshold, forKey: FlexCodingKey("passThreshold"))
        try c.encode(criteria, forKey: FlexCodingKey("criteria"))
    }

    public func validate(prefix: String = "rubric") throws(BasaltError) {
        guard schemaVersion == Self.currentSchemaVersion else {
            throw .invalidRequestStructure(details: "\(prefix): unsupported rubric schemaVersion \(schemaVersion)")
        }
        guard !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): rubric name cannot be empty")
        }
        guard passThreshold.isFinite, passThreshold >= 0, passThreshold <= 1 else {
            throw .invalidRequestStructure(details: "\(prefix): passThreshold must be finite and in [0, 1]")
        }
        guard !criteria.isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): rubric must define at least one criterion")
        }
        var seen: Set<String> = []
        for (index, criterion) in criteria.enumerated() {
            try criterion.validate(index: index, seenIDs: &seen, prefix: prefix)
        }
        let sum = totalWeight
        guard sum.isFinite, Float(sum).isFinite, sum > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): rubric totalWeight must be finite, representable as Float, and > 0")
        }
    }

    public static func decodeAndValidate(from data: Data, prefix: String = "rubric") throws(BasaltError) -> RubricDefinition {
        let decoded: RubricDefinition
        do {
            decoded = try JSONDecoder().decode(RubricDefinition.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "\(prefix): invalid rubric JSON: \(error.localizedDescription)")
        }
        try decoded.validate(prefix: prefix)
        return decoded
    }

    public static func load(from path: String, prefix: String = "rubric") throws(BasaltError) -> RubricDefinition {
        let data = try RubricFileReader.readRegularFile(at: path, prefix: prefix)
        return try decodeAndValidate(from: data, prefix: prefix)
    }

    public func save(to path: String) throws(BasaltError) {
        try validate(prefix: "rubric")
        let expanded = (path as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try encoder.encode(self).write(to: url, options: .atomic)
        } catch {
            throw .invalidRequestStructure(details: "rubric: cannot write rubric file \(url.path): \(error.localizedDescription)")
        }
    }
}

extension RubricCriterion {
    public func validate(index: Int, seenIDs: inout Set<String>, prefix: String = "rubric") throws(BasaltError) {
        let trimmedID = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedID.isEmpty, trimmedID == id else {
            throw .invalidRequestStructure(details: "\(prefix): criterion[\(index)] id must be a non-empty trimmed string")
        }
        guard seenIDs.insert(trimmedID).inserted else {
            throw .invalidRequestStructure(details: "\(prefix): duplicate criterion id '\(trimmedID)'")
        }
        guard weight.isFinite, weight >= 0, Float(weight).isFinite else {
            throw .invalidRequestStructure(details: "\(prefix): criterion '\(trimmedID)' weight must be finite, representable as Float, and >= 0")
        }
        try spec.validate(criterionID: trimmedID, prefix: prefix)
    }
}

extension RubricCriterionSpec {
    func validate(criterionID: String, prefix: String) throws(BasaltError) {
        switch self {
        case .regex, .jsonSchema:
            try validatePatternOrSchema(criterionID: criterionID, prefix: prefix)
        case .containsAll, .forbids, .lengthRange:
            try validateTermsOrRange(criterionID: criterionID, prefix: prefix)
        case .numericTolerance, .math, .code, .llmJudge:
            try validateNumericOrJudge(criterionID: criterionID, prefix: prefix)
        }
    }

    private func validatePatternOrSchema(criterionID: String, prefix: String) throws(BasaltError) {
        switch self {
        case .regex(let pattern, _, _):
            guard !pattern.isEmpty else {
                throw .invalidRequestStructure(details: "\(prefix): criterion '\(criterionID)' regex pattern cannot be empty")
            }
            guard pattern.count <= RubricEvaluator.maxRegexPatternLength else {
                throw .invalidRequestStructure(details: "\(prefix): criterion '\(criterionID)' regex pattern exceeds \(RubricEvaluator.maxRegexPatternLength) characters")
            }
            do {
                _ = try NSRegularExpression(pattern: pattern)
            } catch {
                throw .invalidRequestStructure(details: "\(prefix): criterion '\(criterionID)' has invalid regex '\(pattern)': \(error.localizedDescription)")
            }
        case .jsonSchema(let schema, let strict, _):
            guard !schema.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw .invalidRequestStructure(details: "\(prefix): criterion '\(criterionID)' json_schema cannot be empty")
            }
            do {
                _ = try JSONSchemaGate.prepare(schema, strict: strict)
            } catch {
                throw .invalidRequestStructure(details: "\(prefix): criterion '\(criterionID)' invalid json_schema: \(error.message)")
            }
        default:
            break
        }
    }

    private func validateTermsOrRange(criterionID: String, prefix: String) throws(BasaltError) {
        switch self {
        case .containsAll(let terms, _), .forbids(let terms, _):
            guard !terms.isEmpty, terms.allSatisfy({ !$0.isEmpty }) else {
                throw .invalidRequestStructure(details: "\(prefix): criterion '\(criterionID)' requires a non-empty list of non-empty terms")
            }
        case .lengthRange(let minChars, let maxChars, let minWords, let maxWords):
            try Self.validateLengthRange(id: criterionID, prefix: prefix, minChars: minChars, maxChars: maxChars, minWords: minWords, maxWords: maxWords)
        default:
            break
        }
    }

    private func validateNumericOrJudge(criterionID: String, prefix: String) throws(BasaltError) {
        switch self {
        case .numericTolerance(let expected, let tolerance, _):
            guard tolerance.isFinite, tolerance >= 0 else {
                throw .invalidRequestStructure(details: "\(prefix): criterion '\(criterionID)' tolerance must be finite and >= 0")
            }
            if let expected, !expected.isFinite {
                throw .invalidRequestStructure(details: "\(prefix): criterion '\(criterionID)' expected value must be finite")
            }
        case .math(_, let numericTolerance):
            guard numericTolerance.isFinite, numericTolerance >= 0 else {
                throw .invalidRequestStructure(details: "\(prefix): criterion '\(criterionID)' numericTolerance must be finite and >= 0")
            }
        case .code(let image, let timeoutSeconds, _):
            guard (1 ... 120).contains(timeoutSeconds) else {
                throw .invalidRequestStructure(details: "\(prefix): criterion '\(criterionID)' timeoutSeconds must be in 1...120")
            }
            if let image { _ = try CodeSandboxRLVRVerifier.validateImage(image) }
        case .llmJudge(let question, let yesToken, let noToken):
            guard !question.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw .invalidRequestStructure(details: "\(prefix): criterion '\(criterionID)' llm_judge question cannot be empty")
            }
            guard !yesToken.isEmpty, !noToken.isEmpty, yesToken != noToken else {
                throw .invalidRequestStructure(details: "\(prefix): criterion '\(criterionID)' llm_judge requires distinct non-empty yesToken/noToken")
            }
        default:
            break
        }
    }

    private static func validateLengthRange(
        id: String,
        prefix: String,
        minChars: Int?,
        maxChars: Int?,
        minWords: Int?,
        maxWords: Int?
    ) throws(BasaltError) {
        let bounds = [minChars, maxChars, minWords, maxWords].compactMap { $0 }
        guard !bounds.isEmpty, bounds.allSatisfy({ $0 >= 0 }) else {
            throw .invalidRequestStructure(details: "\(prefix): criterion '\(id)' length_range requires at least one non-negative bound")
        }
        if let lo = minChars, let hi = maxChars, lo > hi {
            throw .invalidRequestStructure(details: "\(prefix): criterion '\(id)' minChars (\(lo)) exceeds maxChars (\(hi))")
        }
        if let lo = minWords, let hi = maxWords, lo > hi {
            throw .invalidRequestStructure(details: "\(prefix): criterion '\(id)' minWords (\(lo)) exceeds maxWords (\(hi))")
        }
    }
}

private struct FlexCodingKey: CodingKey {
    var stringValue: String
    var intValue: Int? { nil }

    init(_ string: String) { self.stringValue = string }
    init?(stringValue: String) { self.stringValue = stringValue }
    init?(intValue: Int) { nil }
}

private extension KeyedDecodingContainer where Key == FlexCodingKey {
    func decodeFirst<T: Decodable>(_ type: T.Type, _ keys: String...) throws -> T? {
        for key in keys {
            if let value = try decodeIfPresent(type, forKey: FlexCodingKey(key)) {
                return value
            }
        }
        return nil
    }

    func decodeFirstIfPresent<T: Decodable>(_ type: T.Type, _ keys: String...) throws -> T? {
        try decodeFirst(type, keys: keys)
    }

    func decodeFirst<T: Decodable>(_ type: T.Type, keys: [String]) throws -> T? {
        for key in keys {
            if let value = try decodeIfPresent(type, forKey: FlexCodingKey(key)) {
                return value
            }
        }
        return nil
    }
}

private enum RawJSONFragment: Decodable {
    case string(String)
    case number(Double)
    case bool(Bool)
    case null
    case array([RawJSONFragment])
    case object([String: RawJSONFragment])

    init(from decoder: any Decoder) throws {
        let single = try decoder.singleValueContainer()
        if single.decodeNil() { self = .null; return }
        if let s = try? single.decode(String.self) { self = .string(s); return }
        if let b = try? single.decode(Bool.self) { self = .bool(b); return }
        if let d = try? single.decode(Double.self) { self = .number(d); return }
        if let a = try? single.decode([RawJSONFragment].self) { self = .array(a); return }
        if let o = try? single.decode([String: RawJSONFragment].self) { self = .object(o); return }
        throw DecodingError.dataCorruptedError(in: single, debugDescription: "Unsupported JSON schema fragment")
    }

    var foundationObject: Any {
        switch self {
        case .string(let s): s
        case .number(let d): d
        case .bool(let b): b
        case .null: NSNull()
        case .array(let a): a.map(\.foundationObject)
        case .object(let o): o.mapValues(\.foundationObject)
        }
    }

    func asSchemaString() throws -> String {
        switch self {
        case .string(let s):
            return s
        case .bool(let b):
            return b ? "true" : "false"
        case .null, .number, .array:
            throw DecodingError.dataCorrupted(
                DecodingError.Context(codingPath: [], debugDescription: "JSON schema must be an object, boolean, or JSON string")
            )
        case .object:
            let object = foundationObject
            guard JSONSerialization.isValidJSONObject(object) else {
                throw DecodingError.dataCorrupted(
                    DecodingError.Context(codingPath: [], debugDescription: "Invalid JSON schema object")
                )
            }
            let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
            return String(decoding: data, as: UTF8.self)
        }
    }
}

private extension RubricCriterion {
    static func decodeSpec(
        kind: RubricCriterionKind,
        params: KeyedDecodingContainer<FlexCodingKey>,
        fallback: KeyedDecodingContainer<FlexCodingKey>
    ) throws -> RubricCriterionSpec {
        switch kind {
        case .regex, .jsonSchema, .containsAll, .forbids, .lengthRange:
            return try decodeTextSpec(kind: kind, params: params, fallback: fallback)
        case .numericTolerance, .math, .code, .llmJudge:
            return try decodeEvalSpec(kind: kind, params: params, fallback: fallback)
        }
    }

    static func decodeTextSpec(
        kind: RubricCriterionKind,
        params: KeyedDecodingContainer<FlexCodingKey>,
        fallback: KeyedDecodingContainer<FlexCodingKey>
    ) throws -> RubricCriterionSpec {
        switch kind {
        case .regex:
            let pattern = try params.decodeFirst(String.self, "pattern") ?? fallback.decodeFirst(String.self, "pattern") ?? ""
            let cs = try params.decodeFirst(Bool.self, "caseSensitive", "case_sensitive") ?? fallback.decodeFirst(Bool.self, "caseSensitive", "case_sensitive") ?? true
            let ex = try params.decodeFirst(Bool.self, "extractAnswer", "extract_answer") ?? fallback.decodeFirst(Bool.self, "extractAnswer", "extract_answer") ?? false
            return .regex(pattern: pattern, caseSensitive: cs, extractAnswer: ex)
        case .jsonSchema:
            let raw = try params.decodeFirst(RawJSONFragment.self, "schema") ?? fallback.decodeFirst(RawJSONFragment.self, "schema")
            let schema = try raw?.asSchemaString() ?? ""
            let strict = try params.decodeFirst(Bool.self, "strict") ?? fallback.decodeFirst(Bool.self, "strict") ?? false
            let ex = try params.decodeFirst(Bool.self, "extractAnswer", "extract_answer") ?? fallback.decodeFirst(Bool.self, "extractAnswer", "extract_answer") ?? false
            return .jsonSchema(schema: schema, strict: strict, extractAnswer: ex)
        case .containsAll, .forbids:
            let terms = try params.decodeFirst([String].self, "terms") ?? fallback.decodeFirst([String].self, "terms") ?? []
            let cs = try params.decodeFirst(Bool.self, "caseSensitive", "case_sensitive") ?? fallback.decodeFirst(Bool.self, "caseSensitive", "case_sensitive") ?? false
            return kind == .containsAll ? .containsAll(terms: terms, caseSensitive: cs) : .forbids(terms: terms, caseSensitive: cs)
        case .lengthRange:
            return .lengthRange(
                minChars: try params.decodeFirst(Int.self, "minChars", "min_chars") ?? fallback.decodeFirst(Int.self, "minChars", "min_chars"),
                maxChars: try params.decodeFirst(Int.self, "maxChars", "max_chars") ?? fallback.decodeFirst(Int.self, "maxChars", "max_chars"),
                minWords: try params.decodeFirst(Int.self, "minWords", "min_words") ?? fallback.decodeFirst(Int.self, "minWords", "min_words"),
                maxWords: try params.decodeFirst(Int.self, "maxWords", "max_words") ?? fallback.decodeFirst(Int.self, "maxWords", "max_words")
            )
        default:
            return .forbids(terms: [])
        }
    }

    static func decodeEvalSpec(
        kind: RubricCriterionKind,
        params: KeyedDecodingContainer<FlexCodingKey>,
        fallback: KeyedDecodingContainer<FlexCodingKey>
    ) throws -> RubricCriterionSpec {
        switch kind {
        case .numericTolerance:
            return .numericTolerance(
                expected: try params.decodeFirst(Double.self, "expected") ?? fallback.decodeFirst(Double.self, "expected"),
                tolerance: try params.decodeFirst(Double.self, "tolerance") ?? fallback.decodeFirst(Double.self, "tolerance") ?? 1e-6,
                relative: try params.decodeFirst(Bool.self, "relative") ?? fallback.decodeFirst(Bool.self, "relative") ?? false
            )
        case .math:
            return .math(
                expected: try params.decodeFirst(String.self, "expected") ?? fallback.decodeFirst(String.self, "expected"),
                numericTolerance: try params.decodeFirst(Double.self, "numericTolerance", "numeric_tolerance", "tolerance")
                    ?? fallback.decodeFirst(Double.self, "numericTolerance", "numeric_tolerance", "tolerance") ?? 1e-6
            )
        case .code:
            return .code(
                image: try params.decodeFirst(String.self, "image") ?? fallback.decodeFirst(String.self, "image"),
                timeoutSeconds: try params.decodeFirst(Int.self, "timeoutSeconds", "timeout_seconds")
                    ?? fallback.decodeFirst(Int.self, "timeoutSeconds", "timeout_seconds") ?? 10,
                tests: try params.decodeFirst(String.self, "tests") ?? fallback.decodeFirst(String.self, "tests")
            )
        default:
            let question = try params.decodeFirst(String.self, "question", "promptTemplate", "prompt_template")
                ?? fallback.decodeFirst(String.self, "question", "promptTemplate", "prompt_template")
                ?? fallback.decodeFirst(String.self, "description") ?? ""
            let yesToken = try params.decodeFirst(String.self, "yesToken", "yes_token") ?? fallback.decodeFirst(String.self, "yesToken", "yes_token") ?? "yes"
            let noToken = try params.decodeFirst(String.self, "noToken", "no_token") ?? fallback.decodeFirst(String.self, "noToken", "no_token") ?? "no"
            return .llmJudge(question: question, yesToken: yesToken, noToken: noToken)
        }
    }

    static func encodeSpec(_ spec: RubricCriterionSpec, into c: inout KeyedEncodingContainer<FlexCodingKey>) throws {
        switch spec {
        case .regex(let pattern, let caseSensitive, let extractAnswer):
            try c.encode(pattern, forKey: FlexCodingKey("pattern"))
            try c.encode(caseSensitive, forKey: FlexCodingKey("caseSensitive"))
            try c.encode(extractAnswer, forKey: FlexCodingKey("extractAnswer"))
        case .jsonSchema(let schema, let strict, let extractAnswer):
            try c.encode(schema, forKey: FlexCodingKey("schema"))
            try c.encode(strict, forKey: FlexCodingKey("strict"))
            try c.encode(extractAnswer, forKey: FlexCodingKey("extractAnswer"))
        case .containsAll(let terms, let caseSensitive), .forbids(let terms, let caseSensitive):
            try c.encode(terms, forKey: FlexCodingKey("terms"))
            try c.encode(caseSensitive, forKey: FlexCodingKey("caseSensitive"))
        case .lengthRange(let minChars, let maxChars, let minWords, let maxWords):
            try c.encodeIfPresent(minChars, forKey: FlexCodingKey("minChars"))
            try c.encodeIfPresent(maxChars, forKey: FlexCodingKey("maxChars"))
            try c.encodeIfPresent(minWords, forKey: FlexCodingKey("minWords"))
            try c.encodeIfPresent(maxWords, forKey: FlexCodingKey("maxWords"))
        case .numericTolerance(let expected, let tolerance, let relative):
            try c.encodeIfPresent(expected, forKey: FlexCodingKey("expected"))
            try c.encode(tolerance, forKey: FlexCodingKey("tolerance"))
            try c.encode(relative, forKey: FlexCodingKey("relative"))
        case .math(let expected, let numericTolerance):
            try c.encodeIfPresent(expected, forKey: FlexCodingKey("expected"))
            try c.encode(numericTolerance, forKey: FlexCodingKey("numericTolerance"))
        case .code(let image, let timeoutSeconds, let tests):
            try c.encodeIfPresent(image, forKey: FlexCodingKey("image"))
            try c.encode(timeoutSeconds, forKey: FlexCodingKey("timeoutSeconds"))
            try c.encodeIfPresent(tests, forKey: FlexCodingKey("tests"))
        case .llmJudge(let question, let yesToken, let noToken):
            try c.encode(question, forKey: FlexCodingKey("question"))
            try c.encode(yesToken, forKey: FlexCodingKey("yesToken"))
            try c.encode(noToken, forKey: FlexCodingKey("noToken"))
        }
    }
}
