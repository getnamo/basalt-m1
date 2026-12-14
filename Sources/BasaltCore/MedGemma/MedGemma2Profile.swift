import Foundation

public enum MedGemma2Variant: String, Sendable, Codable, CaseIterable, Equatable {
    case moe26BA4B = "medgemma-2-26B-A4B-it"
    case unifiedE4B = "medgemma-2-E4B-it"

    public var canonicalRepoId: String {
        switch self {
        case .moe26BA4B: "google/medgemma-2-26B-A4B-it"
        case .unifiedE4B: "google/medgemma-2-E4B-it"
        }
    }

    public var displayName: String {
        switch self {
        case .moe26BA4B: "MedGemma 2 26B-A4B IT (MoE)"
        case .unifiedE4B: "MedGemma 2 E4B IT (Vision + Audio)"
        }
    }

    public var primaryModelType: String {
        switch self {
        case .moe26BA4B: "gemma4_moe"
        case .unifiedE4B: "gemma4_unified"
        }
    }

    public var supportedModelTypes: [String] {
        switch self {
        case .moe26BA4B: ["gemma4_moe", "gemma4", "gemma4_text"]
        case .unifiedE4B: ["gemma4_unified", "gemma4_unified_text", "gemma4"]
        }
    }

    public var contextWindow: Int {
        switch self {
        case .moe26BA4B: 262_144
        case .unifiedE4B: 131_072
        }
    }

    public var supportsVision: Bool { true }

    public var supportsAudio: Bool {
        switch self {
        case .moe26BA4B: false
        case .unifiedE4B: true
        }
    }

    public var isMoE: Bool {
        switch self {
        case .moe26BA4B: true
        case .unifiedE4B: false
        }
    }

    public var totalParametersB: Double {
        switch self {
        case .moe26BA4B: 26.0
        case .unifiedE4B: 4.5
        }
    }

    public var activeParametersB: Double {
        switch self {
        case .moe26BA4B: 4.0
        case .unifiedE4B: 4.5
        }
    }

    public var recommendedQuantizationTarget: QuantizationTarget {
        switch self {
        case .moe26BA4B: .macaqMoEBudget(bpw: 3.25)
        case .unifiedE4B: .macaqAffine(bits: 4, groupSize: 64)
        }
    }

    public var estimated4BitRamMB: Int64 {
        switch self {
        case .moe26BA4B: 11_400
        case .unifiedE4B: 3_400
        }
    }

    public var licenseURL: String {
        "https://huggingface.co/\(canonicalRepoId)"
    }
}

public struct MedGemma2Profile: Sendable, Codable, Equatable {
    public let variant: MedGemma2Variant
    public let repoId: String
    public let modelType: String
    public let contextWindow: Int
    public let supportsVision: Bool
    public let supportsAudio: Bool
    public let isMoE: Bool
    public let totalParametersB: Double
    public let activeParametersB: Double
    public let targetScope: EditTargetScope
    public let recommendedTargetSpec: String
    public let pvTuneEnabled: Bool

    public init(
        variant: MedGemma2Variant,
        repoId: String? = nil,
        modelType: String? = nil,
        contextWindow: Int? = nil,
        targetScope: EditTargetScope = .textBackboneOnly,
        recommendedTargetSpec: String? = nil
    ) throws(BasaltError) {
        let resolvedRepo = (repoId?.trimmingCharacters(in: .whitespacesAndNewlines)).flatMap { $0.isEmpty ? nil : $0 }
            ?? variant.canonicalRepoId
        guard !resolvedRepo.contains(".."), !resolvedRepo.contains(where: \.isWhitespace) else {
            throw .invalidRequestStructure(details: "medgemma2: invalid repository identifier '\(resolvedRepo)'")
        }
        let resolvedType = (modelType?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()).flatMap { $0.isEmpty ? nil : $0 }
            ?? variant.primaryModelType
        guard variant.supportedModelTypes.contains(resolvedType) else {
            throw .modelConfigurationInvalid(
                path: resolvedRepo,
                reason: "medgemma2 \(variant.rawValue) requires model_type in \(variant.supportedModelTypes.joined(separator: ", ")), got '\(resolvedType)'")
        }
        let resolvedCtx = contextWindow ?? variant.contextWindow
        guard resolvedCtx > 0, resolvedCtx <= variant.contextWindow else {
            throw .modelConfigurationInvalid(
                path: resolvedRepo,
                reason: "medgemma2 \(variant.rawValue) context_window \(resolvedCtx) must be in 1...\(variant.contextWindow)")
        }
        let resolvedSpec = recommendedTargetSpec ?? variant.recommendedQuantizationTarget.specString
        let parsedTarget = try QuantizationTarget.parse(resolvedSpec)
        self.variant = variant
        self.repoId = resolvedRepo
        self.modelType = resolvedType
        self.contextWindow = resolvedCtx
        self.supportsVision = variant.supportsVision
        self.supportsAudio = variant.supportsAudio
        self.isMoE = variant.isMoE
        self.totalParametersB = variant.totalParametersB
        self.activeParametersB = variant.activeParametersB
        self.targetScope = targetScope
        self.recommendedTargetSpec = parsedTarget.specString
        self.pvTuneEnabled = parsedTarget.supportsPVTune
    }

    public func withPVTune(_ enabled: Bool) throws(BasaltError) -> MedGemma2Profile {
        let parsedTarget = try QuantizationTarget.parse(recommendedTargetSpec)
        if enabled && !parsedTarget.supportsPVTune {
            throw .invalidRequestStructure(details: "medgemma2: target '\(recommendedTargetSpec)' does not support PV-Tuning")
        }
        return MedGemma2Profile(
            validated: self,
            pvTuneEnabled: enabled
        )
    }

    private init(validated base: MedGemma2Profile, pvTuneEnabled: Bool) {
        self.variant = base.variant
        self.repoId = base.repoId
        self.modelType = base.modelType
        self.contextWindow = base.contextWindow
        self.supportsVision = base.supportsVision
        self.supportsAudio = base.supportsAudio
        self.isMoE = base.isMoE
        self.totalParametersB = base.totalParametersB
        self.activeParametersB = base.activeParametersB
        self.targetScope = base.targetScope
        self.recommendedTargetSpec = base.recommendedTargetSpec
        self.pvTuneEnabled = pvTuneEnabled
    }

    public var asModelDefinition: ModelDefinition {
        ModelDefinition(
            id: repoId,
            name: variant.displayName,
            family: .gemma,
            task: supportsVision ? .vision : .chat,
            modality: .multimodal,
            spec: ModelDefinition.Spec(
                ramMB: variant.estimated4BitRamMB,
                contextWindow: contextWindow,
                quantization: recommendedTargetSpec,
                quality: variant == .moe26BA4B ? 0.94 : 0.90,
                totalParameters: totalParametersB,
                activeParameters: activeParametersB
            )
        )
    }

    public static var allCanonicalProfiles: [MedGemma2Profile] {
        MedGemma2Variant.allCases.compactMap { try? MedGemma2Profile(variant: $0) }
    }

    public static var clinicalToolDefinitions: [ToolDefinition] {
        MedGemmaClinicalToolValidator.toolDefinitions
    }

    public static func detect(
        identifier: String,
        modelType: String? = nil,
        config: [String: Any]? = nil
    ) -> MedGemma2Profile? {
        let lowerId = identifier.lowercased()
        let explicitType = (modelType ?? (config?["model_type"] as? String))?.lowercased()
        let textCfg = (config?["text_config"] as? [String: Any]) ?? config
        let hasMoE = (textCfg?["enable_moe_block"] as? Bool == true)
            || ((textCfg?["num_experts"] as? Int ?? 0) > 0)
            || explicitType == "gemma4_moe"
        let hasAudio = config?["audio_config"] != nil
            || explicitType == "gemma4_unified"
            || explicitType == "gemma4_unified_text"

        guard let variant = resolveVariant(lowerId: lowerId, hasMoE: hasMoE, hasAudio: hasAudio) else {
            return nil
        }
        let resolvedType: String
        if let explicitType, variant.supportedModelTypes.contains(explicitType) {
            resolvedType = explicitType
        } else {
            resolvedType = variant.primaryModelType
        }
        let canonical = identifier.trimmingCharacters(in: .whitespacesAndNewlines)
        let repo = canonical.contains("/") ? canonical : variant.canonicalRepoId
        return try? MedGemma2Profile(variant: variant, repoId: repo, modelType: resolvedType)
    }

    private static func resolveVariant(lowerId: String, hasMoE: Bool, hasAudio: Bool) -> MedGemma2Variant? {
        guard lowerId.contains("medgemma") else { return nil }
        if lowerId.contains("26b-a4b") || lowerId.contains("26b_a4b") || lowerId.contains("medgemma-2-26b") {
            return .moe26BA4B
        }
        if lowerId.contains("e4b") || lowerId.contains("medgemma-2-e4b") {
            return .unifiedE4B
        }
        if hasMoE && !hasAudio { return .moe26BA4B }
        if hasAudio { return .unifiedE4B }
        return nil
    }

    public static func gatedAccessDiagnostic(
        repoId: String,
        statusCode: Int,
        hasToken: Bool
    ) -> HAIDEFGatedAccessDiagnostic? {
        HAIDEFGatedAccessDiagnostic.build(repoId: repoId, statusCode: statusCode, hasToken: hasToken)
    }
}

public enum MedGemmaClinicalToolKind: String, Sendable, Codable, CaseIterable, Equatable {
    case fhirPatientLookup = "fhir_patient_lookup"
    case fhirObservationLookup = "fhir_observation_lookup"
    case clinicalSQLQuery = "clinical_sql_query"
}

public enum MedGemmaClinicalToolValidator {
    public static let maxSQLCharacters = 4_096
    public static let maxSQLRows = 500
    public static let maxFHIRLimit = 100

    private static let forbiddenSQLKeywords: Set<String> = [
        "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "REPLACE", "TRUNCATE",
        "MERGE", "UPSERT", "GRANT", "REVOKE", "ATTACH", "DETACH", "PRAGMA", "VACUUM",
        "REINDEX", "CALL", "EXEC", "EXECUTE", "COPY", "INTO", "SET", "BEGIN", "COMMIT",
        "ROLLBACK", "SAVEPOINT", "LOCK", "UNLOCK", "LOAD_EXTENSION", "LOAD_FILE",
        "XP_CMDSHELL", "PG_SLEEP", "WAITFOR", "BENCHMARK", "SLEEP", "UNION",
    ]

    private static let forbiddenCatalogTokens: Set<String> = [
        "SQLITE_MASTER", "SQLITE_SCHEMA", "SQLITE_TEMP_MASTER", "SQLITE_TEMP_SCHEMA",
        "PG_CATALOG", "INFORMATION_SCHEMA", "PG_SHADOW", "PG_ROLES", "MYSQL",
    ]

    private static let allowedObservationCategories: Set<String> = [
        "vital-signs", "laboratory", "imaging", "exam", "procedure",
    ]

    private static let allowedSQLSchemas: Set<String> = [
        "fhir_views", "labs", "vitals", "encounters",
    ]

    public static let toolDefinitions: [ToolDefinition] = [
        ToolDefinition(
            name: MedGemmaClinicalToolKind.fhirPatientLookup.rawValue,
            description: "Look up a de-identified FHIR R4 Patient resource by safe patient_id or MRN.",
            parametersJSON: #"{"type":"object","additionalProperties":false,"required":["patient_id"],"properties":{"patient_id":{"type":"string","minLength":1,"maxLength":64},"include_summary":{"type":"boolean"}}}"#
        ),
        ToolDefinition(
            name: MedGemmaClinicalToolKind.fhirObservationLookup.rawValue,
            description: "Query read-only FHIR R4 Observation entries (labs, vitals, imaging findings) for a patient.",
            parametersJSON: #"{"type":"object","additionalProperties":false,"required":["patient_id"],"properties":{"patient_id":{"type":"string","minLength":1,"maxLength":64},"loinc_code":{"type":"string","maxLength":16},"category":{"type":"string","enum":["vital-signs","laboratory","imaging","exam","procedure"]},"limit":{"type":"integer","minimum":1,"maximum":100}}}"#
        ),
        ToolDefinition(
            name: MedGemmaClinicalToolKind.clinicalSQLQuery.rawValue,
            description: "Execute a single read-only SELECT clinical query against approved EHR analytics views.",
            parametersJSON: #"{"type":"object","additionalProperties":false,"required":["query"],"properties":{"query":{"type":"string","minLength":1,"maxLength":4096},"clinical_schema":{"type":"string","enum":["fhir_views","labs","vitals","encounters"]},"max_rows":{"type":"integer","minimum":1,"maximum":500}}}"#
        ),
    ]

    public static func validateToolCall(_ call: ToolCallOutput) throws(BasaltError) {
        guard let kind = MedGemmaClinicalToolKind(rawValue: call.name) else {
            throw .invalidRequestStructure(details: "clinical tool '\(call.name)' is not in the MedGemma allowlist")
        }
        let arguments = try decodeJSONObject(call.arguments, toolName: call.name)
        switch kind {
        case .fhirPatientLookup:
            try validateFHIRPatientLookup(arguments)
        case .fhirObservationLookup:
            try validateFHIRObservationLookup(arguments)
        case .clinicalSQLQuery:
            try validateClinicalSQLArguments(arguments)
        }
    }

    public static func validateFHIRPatientLookup(_ arguments: [String: Any]) throws(BasaltError) {
        try rejectUnknownKeys(in: arguments, allowed: ["patient_id", "include_summary"], tool: "fhir_patient_lookup")
        guard let patientID = arguments["patient_id"] as? String else {
            throw .invalidRequestStructure(details: "fhir_patient_lookup requires string patient_id")
        }
        try validateSafeIdentifier(patientID, field: "patient_id")
        if let includeSummary = arguments["include_summary"], !(includeSummary is Bool) {
            throw .invalidRequestStructure(details: "fhir_patient_lookup include_summary must be boolean")
        }
    }

    public static func validateFHIRObservationLookup(_ arguments: [String: Any]) throws(BasaltError) {
        try rejectUnknownKeys(
            in: arguments,
            allowed: ["patient_id", "loinc_code", "category", "limit"],
            tool: "fhir_observation_lookup"
        )
        guard let patientID = arguments["patient_id"] as? String else {
            throw .invalidRequestStructure(details: "fhir_observation_lookup requires string patient_id")
        }
        try validateSafeIdentifier(patientID, field: "patient_id")
        if let loinc = arguments["loinc_code"] {
            guard let code = loinc as? String, isValidLOINCCode(code) else {
                throw .invalidRequestStructure(details: "fhir_observation_lookup loinc_code must match digits-digit")
            }
        }
        if let category = arguments["category"] {
            guard let cat = category as? String, allowedObservationCategories.contains(cat) else {
                throw .invalidRequestStructure(details: "fhir_observation_lookup category is not allowed")
            }
        }
        if let limitRaw = arguments["limit"] {
            let limit = try exactInt(limitRaw, field: "limit")
            guard (1 ... maxFHIRLimit).contains(limit) else {
                throw .invalidRequestStructure(details: "fhir_observation_lookup limit \(limit) must be in 1...\(maxFHIRLimit)")
            }
        }
    }

    public static func validateReadOnlySQL(_ query: String, maxRows: Int? = nil) throws(BasaltError) {
        if let maxRows {
            guard (1 ... maxSQLRows).contains(maxRows) else {
                throw .invalidRequestStructure(details: "clinical_sql_query max_rows \(maxRows) must be in 1...\(maxSQLRows)")
            }
        }
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.utf8.count <= maxSQLCharacters else {
            throw .invalidRequestStructure(details: "clinical_sql_query query must be 1...\(maxSQLCharacters) bytes")
        }
        try rejectUnsafeSQLCharacters(trimmed)
        let tokens = try tokenizeUnquotedSQL(trimmed)
        guard let first = tokens.first, first == "SELECT" || first == "WITH" else {
            throw .invalidRequestStructure(details: "clinical_sql_query permits only read-only SELECT or WITH queries")
        }
        guard tokens.contains("SELECT"), tokens.contains("FROM") else {
            throw .invalidRequestStructure(details: "clinical_sql_query requires SELECT ... FROM")
        }
        for token in tokens {
            if forbiddenSQLKeywords.contains(token) {
                throw .invalidRequestStructure(details: "clinical_sql_query rejected forbidden SQL keyword '\(token)'")
            }
            if forbiddenCatalogTokens.contains(token) {
                throw .invalidRequestStructure(details: "clinical_sql_query rejected forbidden system catalog '\(token)'")
            }
        }
        try rejectSQLTautology(in: trimmed)
    }

    private static func validateClinicalSQLArguments(_ arguments: [String: Any]) throws(BasaltError) {
        try rejectUnknownKeys(
            in: arguments,
            allowed: ["query", "clinical_schema", "max_rows"],
            tool: "clinical_sql_query"
        )
        guard let query = arguments["query"] as? String else {
            throw .invalidRequestStructure(details: "clinical_sql_query requires string query")
        }
        if let schemaRaw = arguments["clinical_schema"] {
            guard let schema = schemaRaw as? String, allowedSQLSchemas.contains(schema) else {
                throw .invalidRequestStructure(details: "clinical_sql_query clinical_schema is not in allowlist")
            }
        }
        if let maxRows = arguments["max_rows"] {
            let limit = try exactInt(maxRows, field: "max_rows")
            try validateReadOnlySQL(query, maxRows: limit)
        } else {
            try validateReadOnlySQL(query, maxRows: nil)
        }
    }
}

extension MedGemmaClinicalToolValidator {
    private static func decodeJSONObject(_ raw: String, toolName: String) throws(BasaltError) -> [String: Any] {
        guard let data = raw.data(using: .utf8),
              let parsed = try? JSONSerialization.jsonObject(with: data, options: []),
              let object = parsed as? [String: Any] else {
            throw .invalidRequestStructure(details: "clinical tool '\(toolName)' arguments must be a valid JSON object")
        }
        return object
    }

    private static func rejectUnknownKeys(in object: [String: Any], allowed: Set<String>, tool: String) throws(BasaltError) {
        for key in object.keys where !allowed.contains(key) {
            throw .invalidRequestStructure(details: "\(tool) received unsupported argument '\(key)'")
        }
    }

    private static func validateSafeIdentifier(_ value: String, field: String) throws(BasaltError) {
        guard !value.isEmpty, value.count <= 64, !value.contains("..") else {
            throw .invalidRequestStructure(details: "clinical \(field) must be 1...64 characters without '..'")
        }
        for scalar in value.unicodeScalars {
            let valid = (0x30 ... 0x39).contains(scalar.value)
                || (0x41 ... 0x5A).contains(scalar.value)
                || (0x61 ... 0x7A).contains(scalar.value)
                || scalar.value == 0x2D
                || scalar.value == 0x5F
                || scalar.value == 0x2E
            guard valid else {
                throw .invalidRequestStructure(details: "clinical \(field) contains disallowed character")
            }
        }
    }

    private static func isValidLOINCCode(_ code: String) -> Bool {
        let parts = code.split(separator: "-", omittingEmptySubsequences: false)
        guard parts.count == 2,
              (1 ... 6).contains(parts[0].count),
              parts[1].count == 1,
              parts[0].allSatisfy(\.isASCII) && parts[0].allSatisfy(\.isNumber),
              parts[1].allSatisfy(\.isASCII) && parts[1].allSatisfy(\.isNumber) else {
            return false
        }
        return true
    }

    private static func exactInt(_ value: Any, field: String) throws(BasaltError) -> Int {
        guard let number = value as? NSNumber,
              CFGetTypeID(number) != CFBooleanGetTypeID(),
              floor(number.doubleValue) == number.doubleValue else {
            throw .invalidRequestStructure(details: "clinical argument '\(field)' must be an integer")
        }
        return number.intValue
    }

    private static func rejectUnsafeSQLCharacters(_ sql: String) throws(BasaltError) {
        let blockedSequences = [";", "--", "/*", "*/", "#", "\\", "`", "\0"]
        for seq in blockedSequences where sql.contains(seq) {
            throw .invalidRequestStructure(details: "clinical_sql_query rejected unsafe token '\(seq)'")
        }
        for scalar in sql.unicodeScalars {
            if scalar.value < 0x20 && scalar.value != 0x09 && scalar.value != 0x0A && scalar.value != 0x0D {
                throw .invalidRequestStructure(details: "clinical_sql_query rejected control character")
            }
        }
    }

    private static func tokenizeUnquotedSQL(_ sql: String) throws(BasaltError) -> [String] {
        var tokens: [String] = []
        var current = ""
        var inSingleQuote = false
        var idx = sql.startIndex
        while idx < sql.endIndex {
            let ch = sql[idx]
            if ch == "'" {
                if inSingleQuote {
                    let next = sql.index(after: idx)
                    if next < sql.endIndex && sql[next] == "'" {
                        idx = sql.index(after: next)
                        continue
                    }
                }
                inSingleQuote.toggle()
                flushToken(&current, into: &tokens)
                idx = sql.index(after: idx)
                continue
            }
            if !inSingleQuote {
                if ch.isLetter || ch.isNumber || ch == "_" {
                    current.append(ch.uppercased())
                } else {
                    flushToken(&current, into: &tokens)
                }
            }
            idx = sql.index(after: idx)
        }
        guard !inSingleQuote else {
            throw .invalidRequestStructure(details: "clinical_sql_query has unbalanced string literal")
        }
        flushToken(&current, into: &tokens)
        return tokens
    }

    private static func flushToken(_ current: inout String, into tokens: inout [String]) {
        guard !current.isEmpty else { return }
        tokens.append(current)
        current.removeAll(keepingCapacity: true)
    }

    private static func rejectSQLTautology(in sql: String) throws(BasaltError) {
        let pattern = #"(?i)\bOR\s+(?:TRUE|1\s*=\s*1|'1'\s*=\s*'1'|0\s*=\s*0)\b"#
        if sql.range(of: pattern, options: .regularExpression) != nil {
            throw .invalidRequestStructure(details: "clinical_sql_query rejected tautology predicate")
        }
    }
}

public struct HAIDEFGatedAccessDiagnostic: Sendable, Codable, Equatable {
    public let statusCode: Int
    public let repoId: String
    public let licenseTitle: String
    public let licenseURL: String
    public let tokenConfigured: Bool
    public let summary: String
    public let remediationSteps: [String]
    public let cliHints: [String]

    public var formattedMessage: String {
        let steps = remediationSteps.enumerated().map { "\($0.offset + 1). \($0.element)" }.joined(separator: " ")
        return "\(summary) License: \(licenseURL). \(steps)"
    }

    public static func build(repoId: String, statusCode: Int, hasToken: Bool) -> HAIDEFGatedAccessDiagnostic? {
        guard statusCode == 401 || statusCode == 403 else { return nil }
        let licenseURL = "https://huggingface.co/\(repoId)"
        let title = "Health AI Developer Foundations (HAI-DEF) Terms of Use"
        let summary: String
        var steps: [String]
        if statusCode == 401 || !hasToken {
            summary = "Gated HAI-DEF access failed (HTTP \(statusCode)) for '\(repoId)': authentication token is missing, invalid, or expired."
            steps = [
                "Visit \(licenseURL) while signed in to Hugging Face and accept the \(title).",
                "Authenticate locally with `hf auth login`, set `HF_TOKEN`, or pass `--token <hf_token>`.",
            ]
        } else {
            summary = "Gated HAI-DEF access denied (HTTP 403) for '\(repoId)': your Hugging Face token is configured, but the account has not accepted the HAI-DEF license terms or lacks gated read scope."
            steps = [
                "Open \(licenseURL) with the same Hugging Face account and accept the \(title).",
                "Verify your token includes read access to gated repositories and retry the download.",
            ]
        }
        let cliHints = [
            "export HF_TOKEN=<your_huggingface_token>",
            "basalt models download \(repoId) --token $HF_TOKEN",
        ]
        return HAIDEFGatedAccessDiagnostic(
            statusCode: statusCode,
            repoId: repoId,
            licenseTitle: title,
            licenseURL: licenseURL,
            tokenConfigured: hasToken,
            summary: summary,
            remediationSteps: steps,
            cliHints: cliHints
        )
    }

    public static func authenticationError(repoId: String, statusCode: Int, hasToken: Bool) -> BasaltError? {
        guard let diagnostic = build(repoId: repoId, statusCode: statusCode, hasToken: hasToken) else { return nil }
        return .authenticationFailed(details: diagnostic.formattedMessage)
    }
}
