import Foundation

// MARK: — Request DTOs

/// A function the model may call (an OpenAI `function` tool). The JSON-Schema of its
/// parameters is kept as JSON text so the request stays Codable and Sendable.
public struct ToolDefinition: Codable, Sendable, Equatable {
    public let name: String
    public let description: String?
    public let parametersJSON: String?

    public init(name: String, description: String? = nil, parametersJSON: String? = nil) {
        self.name = name
        self.description = description
        self.parametersJSON = parametersJSON
    }
}

/// A call the model made: a call id, the function name, and its arguments as JSON text.
public struct ToolCallOutput: Codable, Sendable, Equatable {
    public let id: String
    public let name: String
    public let arguments: String

    public init(id: String, name: String, arguments: String) {
        self.id = id
        self.name = name
        self.arguments = arguments
    }
}

public struct ToolChoice: Codable, Sendable, Equatable {
    public let forcedTool: String?
    public let parallel: Bool
    public let callsDisabled: Bool

    public init(forcedTool: String? = nil, parallel: Bool = true, callsDisabled: Bool = false) {
        self.forcedTool = forcedTool
        self.parallel = parallel
        self.callsDisabled = callsDisabled
    }
}

public enum ResponseFormat: Codable, Sendable, Equatable {
    case jsonObject
    case jsonSchema(String, strict: Bool = false)
    case regex(String)
    case grammar(String)
    case structuralTag(String)

    public static let maxGrammarBytes = 65_536

    public func prepared() throws(UnsupportedJSONSchema) -> PreparedJSONSchema {
        switch self {
        case .jsonObject: try JSONSchemaGate.prepare(#"{"type": "object"}"#, strict: true)
        case .jsonSchema(let schema, let strict): try JSONSchemaGate.prepare(schema, strict: strict)
        case .regex, .grammar, .structuralTag: throw UnsupportedJSONSchema(message: "\(kind) is not a JSON schema")
        }
    }

    public var kind: String {
        switch self {
        case .jsonObject: "json_object"
        case .jsonSchema: "json_schema"
        case .regex: "regex"
        case .grammar: "grammar"
        case .structuralTag: "structural_tag"
        }
    }

    public func grammarSource() throws(UnsupportedJSONSchema) -> String {
        switch self {
        case .jsonObject, .jsonSchema: return try prepared().schema
        case .regex(let source), .grammar(let source), .structuralTag(let source):
            guard !source.isEmpty, source.utf8.count <= Self.maxGrammarBytes else {
                throw UnsupportedJSONSchema(message: "the \(kind) must be 1 to \(Self.maxGrammarBytes) bytes")
            }
            return source
        }
    }
}

public struct GenerationRequest: Codable, Sendable {
    public let prompt: String
    public private(set) var maxTokens: Int?
    public let temperature: Double?
    public let topP: Double?
    public var minP: Double?
    public var dynamicTemperature: Bool?
    public var enableThinking: Bool? = true
    public var reasoningEffort: String?
    public var isServiceRequest: Bool? = false
    public let tools: [ToolDefinition]?
    public var toolChoice: ToolChoice?
    public var cacheKey: String?
    public private(set) var messages: [ChatMessageInput]?
    public var assistantPrefix: String? = nil
    public var topK: Int?
    public var seed: UInt64? = nil
    public var presencePenalty: Double?
    public var repetitionPenalty: Double?
    public var thinkingBudget: Int?
    public var reasoningLoopThreshold: Double? = nil
    public var reasoningRepetitionPenalty: Double? = nil
    public private(set) var answerTokenLimit: Int? = nil
    public var responseFormat: ResponseFormat?
    public private(set) var sessionId: String? = nil
    public private(set) var budgetKey: String? = nil
    public private(set) var adapter: String? = nil
    public internal(set) var dkeOverlays: [String]? = nil
    public private(set) var origin: RequestOrigin = .unspecified
    public private(set) var speculativeLookup: Bool? = nil
    public private(set) var grammarJumpForward: Bool? = nil
    public private(set) var kvPrecision: KVPrecision? = nil
    public var dryMultiplier: Double?
    public var dryBase: Double?
    public var dryAllowedLength: Int?
    public var drySequenceBreakers: [String]?
    public var xtcThreshold: Double?
    public var xtcProbability: Double?
    public var logprobs: Bool? = nil
    public var topLogprobs: Int? = nil
    public var logitProbe: LogitProbe? = nil
    public private(set) var recordConfidence = false
    public var ocrMode: OCRMode? = nil
    public var imageTokenBudget: Int? = nil
    public var imageDetailBudget: Int? = nil
    public var templateVerification: Bool? = nil

    public var templateContext: [String: any Sendable] {
        var context = ocrMode?.templateContext ?? [:]
        if let templateVerification { context["verification"] = templateVerification }
        return context
    }

    enum CodingKeys: String, CodingKey {
        case prompt, maxTokens, temperature, topP, minP, dynamicTemperature, enableThinking, reasoningEffort
        case isServiceRequest, tools, toolChoice, cacheKey, messages
        case topK, seed, presencePenalty, repetitionPenalty, thinkingBudget, responseFormat, speculativeLookup
        case grammarJumpForward = "grammar_jump_forward"
        case dryMultiplier, dryBase, dryAllowedLength, drySequenceBreakers, xtcThreshold, xtcProbability
        case logprobs
        case topLogprobs = "top_logprobs"
        case reasoningLoopThreshold, reasoningRepetitionPenalty
    }

    public init(
        prompt: String,
        maxTokens: Int? = nil,
        temperature: Double? = 0.7,
        topP: Double? = 0.9,
        tools: [ToolDefinition]? = nil,
        messages: [ChatMessageInput]? = nil
    ) {
        self.prompt = prompt
        self.maxTokens = maxTokens
        self.temperature = temperature
        self.topP = topP
        self.tools = tools
        self.messages = messages
    }

    public var usesExperimentalSamplers: Bool {
        dryMultiplier != nil || dryBase != nil || dryAllowedLength != nil || drySequenceBreakers != nil
            || xtcThreshold != nil || xtcProbability != nil
    }

    public func withRouting(sessionId: String?, budgetKey: String?) -> GenerationRequest {
        var copy = self
        copy.sessionId = sessionId
        copy.budgetKey = budgetKey
        return copy
    }

    public func withAdapter(_ adapter: String?) -> GenerationRequest {
        var copy = self
        copy.adapter = adapter
        return copy
    }

    public var priority: RequestPriority {
        switch origin.source {
        case "cli": return .interactive
        case "harness": return .toolValidation
        case "benchmark", "canary": return .background
        default: return isServiceRequest == true ? .toolValidation : .standard
        }
    }

    public func withOrigin(_ origin: RequestOrigin) -> GenerationRequest {
        var copy = self
        copy.origin = origin
        return copy
    }

    public func withKVPrecision(_ kvPrecision: KVPrecision?) -> GenerationRequest {
        var copy = self
        copy.kvPrecision = kvPrecision
        return copy
    }

    public func withCacheKey(_ cacheKey: String?) -> GenerationRequest {
        var copy = self
        copy.cacheKey = cacheKey
        return copy
    }

    public func withSpeculativeLookup(_ speculativeLookup: Bool?) -> GenerationRequest {
        var copy = self
        copy.speculativeLookup = speculativeLookup
        return copy
    }

    public func withGrammarJumpForward(_ grammarJumpForward: Bool?) -> GenerationRequest {
        var copy = self
        copy.grammarJumpForward = grammarJumpForward
        return copy
    }

    public func withConfidenceRecording(_ enabled: Bool = true) -> GenerationRequest {
        var copy = self
        copy.recordConfidence = enabled
        return copy
    }

    public static let maximumTokens = 131_072
    public static let thinkingTransitionHeadroom = 64
    public static let maximumSequenceBreakers = 32

    public static func thinkingAnswerReserve(maxTokens: Int) -> Int {
        min(512, maxTokens / 4)
    }

    public func validated(defaultMaxTokens: Int = 4096) throws(BasaltError) -> GenerationRequest {
        guard !prompt.isEmpty || messages?.isEmpty == false else {
            throw .invalidRequestStructure(details: "prompt must not be empty")
        }
        try ImageInput.checkLimits(messages?.flatMap(\.images) ?? [])
        try AudioInput.checkLimits(messages?.flatMap(\.audios) ?? [])

        let maxT = maxTokens ?? defaultMaxTokens
        guard 1...Self.maximumTokens ~= maxT else {
            throw .contextLengthExceeded(maxTokens: Self.maximumTokens, requested: maxT)
        }

        try Self.require(temperature, in: 0.0...2.0, "temperature must be in [0.0, 2.0]")
        try Self.require(topP, in: 0.0...1.0, "top_p must be in [0.0, 1.0]")
        try Self.require(minP, in: 0.0...1.0, "min_p must be in [0.0, 1.0]")
        try Self.require(topK, in: 0...Int.max, "top_k must be >= 0")
        try Self.require(presencePenalty, in: -2.0...2.0, "presence_penalty must be in [-2.0, 2.0]")
        try Self.require(repetitionPenalty, in: Double.leastNonzeroMagnitude...2.0, "repetition_penalty must be in (0.0, 2.0]")
        try Self.require(thinkingBudget, in: 0...Self.maximumTokens, "thinking_budget must be in [0, \(Self.maximumTokens)]")
        try Self.require(reasoningLoopThreshold, in: Double.leastNonzeroMagnitude...1.0, "reasoningLoopThreshold must be in (0.0, 1.0]")
        try Self.require(reasoningRepetitionPenalty, in: (1.0).nextUp...2.0, "reasoningRepetitionPenalty must be in (1.0, 2.0]")
        try Self.require(dryMultiplier, in: 0.0...Double.greatestFiniteMagnitude, "dry_multiplier must be >= 0")
        try Self.require(dryBase, in: 1.0...Double.greatestFiniteMagnitude, "dry_base must be >= 1")
        try Self.require(dryAllowedLength, in: 1...Int.max, "dry_allowed_length must be >= 1")
        if let drySequenceBreakers, drySequenceBreakers.count > Self.maximumSequenceBreakers || drySequenceBreakers.contains(where: \.isEmpty) {
            throw .invalidRequestStructure(details: "dry_sequence_breakers must hold at most \(Self.maximumSequenceBreakers) non-empty strings")
        }
        try Self.require(xtcThreshold, in: 0.0...1.0, "xtc_threshold must be in [0.0, 1.0]")
        try Self.require(xtcProbability, in: 0.0...1.0, "xtc_probability must be in [0.0, 1.0]")
        try Self.require(topLogprobs, in: 0...20, "top_logprobs must be in [0, 20]")
        try ImageTokenBudget.check(imageTokenBudget)
        if thinkingBudget != nil, answerTokenLimit == nil, !requestDisablesThinking, maxT - Self.thinkingAnswerReserve(maxTokens: maxT) < Self.thinkingTransitionHeadroom {
            throw .invalidRequestStructure(details:
                "max_tokens \(maxT) cannot hold the thinking_budget transition (\(Self.thinkingTransitionHeadroom) tokens) and an answer reserve of min(512, max_tokens/4)")
        }

        var validated = self
        validated.maxTokens = maxT
        return validated
    }

    public var requestDisablesThinking: Bool {
        enableThinking == false || ReasoningPolicy(rawValue: reasoningEffort) == .disabled
    }

    private static func require<Value: Comparable>(
        _ value: Value?, in range: ClosedRange<Value>, _ message: String
    ) throws(BasaltError) {
        if let value, !range.contains(value) { throw .invalidRequestStructure(details: message) }
    }
}

extension GenerationRequest {
    public static let defaultThinkingBudget = 8192

    public func withMessages(_ messages: [ChatMessageInput]?) -> GenerationRequest {
        var copy = self
        copy.messages = messages
        return copy
    }

    public func reservingThinking() -> GenerationRequest {
        guard answerTokenLimit == nil, let answer = maxTokens, 1...Self.maximumTokens ~= answer,
              isServiceRequest != true else { return self }
        var copy = self
        let budget = min(Self.maximumTokens, max(0, thinkingBudget ?? Self.defaultThinkingBudget))
        let limit = reservedAnswerLimit(for: answer, within: Self.maximumTokens)
        copy.answerTokenLimit = limit
        copy.maxTokens = min(Self.maximumTokens, limit + budget + Self.thinkingTransitionHeadroom)
        return copy
    }

    public func withMaxTokens(_ maxTokens: Int) -> GenerationRequest {
        var copy = self
        copy.maxTokens = maxTokens
        if let answer = copy.answerTokenLimit, answer >= maxTokens {
            copy.answerTokenLimit = copy.reservedAnswerLimit(for: answer, within: maxTokens)
        }
        return copy
    }

    private func reservedAnswerLimit(for answer: Int, within ceiling: Int) -> Int {
        let bound = max(0, ceiling)
        guard !requestDisablesThinking else { return min(answer, bound) }
        let budget = min(bound, max(0, thinkingBudget ?? Self.defaultThinkingBudget))
        let room = bound - budget - Self.thinkingTransitionHeadroom
        return min(answer, max(room, bound / 2))
    }

    public var clientTokenLimit: Int? { answerTokenLimit ?? maxTokens }

    public var effectiveThinkingBudget: Int? {
        guard let answer = answerTokenLimit, let total = maxTokens else { return thinkingBudget }
        return min(thinkingBudget ?? Int.max, max(0, total - answer - Self.thinkingTransitionHeadroom))
    }
}

public enum ServiceRequestDetector: Sendable {
    public static func isTitleOrServiceRequest(prompt: String, maxTokens: Int? = nil) -> Bool {
        let p = String(prompt.suffix(1500)).lowercased()
        let keywords = [
            "thread title", "conversation title", "generate a title",
            "short title", "title for this", "title of this", "summarize in 3-5 words",
            "title for this session", "suggest a title", "name this conversation",
            "name this chat", "give this conversation a title",
            "word title", "summarize this coding conversation", "summarize this conversation in"
        ]
        for kw in keywords {
            if p.contains(kw) { return true }
        }
        if let max = maxTokens, max <= 64, (p.contains("title") || p.contains("summarize")) {
            return true
        }
        return false
    }

    public static func compactTitlePrompt(_ fullPrompt: String) -> String {
        if fullPrompt.count > 1000 {
            let tail = String(fullPrompt.suffix(800))
            return "Generate a short 3-5 word title for this discussion:\n\(tail)"
        }
        return fullPrompt
    }
}

public enum StreamChunk: Sendable, Codable {
    case text(String)
    case reasoning(String)
    case metadata(GenerationResponse)
    case toolCall(ToolCallOutput)
    
    enum CodingKeys: String, CodingKey {
        case type
        case text
        case reasoning
        case metadata
        case toolCall
    }
    
    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let type = try container.decode(String.self, forKey: .type)
        
        switch type {
        case "text":
            let text = try container.decode(String.self, forKey: .text)
            self = .text(text)
        case "reasoning":
            let text = try container.decode(String.self, forKey: .reasoning)
            self = .reasoning(text)
        case "metadata":
            let metadata = try container.decode(GenerationResponse.self, forKey: .metadata)
            self = .metadata(metadata)
        case "toolCall":
            self = .toolCall(try container.decode(ToolCallOutput.self, forKey: .toolCall))
        default:
            throw DecodingError.dataCorruptedError(
                forKey: .type,
                in: container,
                debugDescription: "Unknown StreamChunk type: \(type)"
            )
        }
    }
    
    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        
        switch self {
        case .text(let text):
            try container.encode("text", forKey: .type)
            try container.encode(text, forKey: .text)
        case .reasoning(let reasoning):
            try container.encode("reasoning", forKey: .type)
            try container.encode(reasoning, forKey: .reasoning)
        case .metadata(let metadata):
            try container.encode("metadata", forKey: .type)
            try container.encode(metadata, forKey: .metadata)
        case .toolCall(let call):
            try container.encode("toolCall", forKey: .type)
            try container.encode(call, forKey: .toolCall)
        }
    }
}

public struct GenerationResponse: Codable, Sendable {
    public let generatedText: String
    public let reasoningText: String?
    public let promptTokens: Int
    public let cachedPromptTokens: Int
    public let completionTokens: Int
    public let tokensPerSecond: Double
    public let generationTime: Double
    public let timeToFirstToken: Double
    public let memory: MemoryUsage
    public let finishReason: FinishReason
    public let toolCalls: [ToolCallOutput]?
    public let reasoningTokens: Int?
    public let draftTokens: Int?
    public let acceptedDraftTokens: Int?
    public let forcedTokens: Int?
    public let modelCalls: Int?
    public let toolCallRepairs: Int
    public let toolCallRejections: Int
    public private(set) var degenerate: DegenerateOutput?
    public private(set) var draftSource: DraftSource?
    public private(set) var modelModified = false
    public private(set) var confidence: ResponseConfidence?
    public private(set) var tokenTelemetry: [OutputTokenTelemetry]?
    public private(set) var reasoningMonitor: ReasoningMonitorVerdict?
    package var cacheTelemetry: CacheTelemetry?
    package var prefillSeconds: Double?
    package var itlSamplesSeconds: [Double]?
    package var reasoningTurn: ReasoningTurnRecord?

    public init(
        generatedText: String,
        reasoningText: String? = nil,
        promptTokens: Int,
        cachedPromptTokens: Int = 0,
        completionTokens: Int,
        tokensPerSecond: Double,
        generationTime: Double,
        timeToFirstToken: Double,
        memory: MemoryUsage,
        finishReason: FinishReason,
        toolCalls: [ToolCallOutput]? = nil,
        reasoningTokens: Int? = nil,
        draftTokens: Int? = nil,
        acceptedDraftTokens: Int? = nil,
        forcedTokens: Int? = nil,
        modelCalls: Int? = nil,
        toolCallRepairs: Int = 0,
        toolCallRejections: Int = 0
    ) {
        self.generatedText = generatedText
        self.reasoningText = reasoningText
        self.promptTokens = promptTokens
        self.cachedPromptTokens = cachedPromptTokens
        self.completionTokens = completionTokens
        self.tokensPerSecond = tokensPerSecond
        self.generationTime = generationTime
        self.timeToFirstToken = timeToFirstToken
        self.memory = memory
        self.finishReason = finishReason
        self.toolCalls = toolCalls
        self.reasoningTokens = reasoningTokens
        self.draftTokens = draftTokens
        self.acceptedDraftTokens = acceptedDraftTokens
        self.forcedTokens = forcedTokens
        self.modelCalls = modelCalls
        self.toolCallRepairs = toolCallRepairs
        self.toolCallRejections = toolCallRejections
    }

    public func reporting(
        degenerate: DegenerateOutput?, draftSource: DraftSource?, modelModified: Bool = false,
        confidence: ResponseConfidence? = nil
    ) -> GenerationResponse {
        var copy = self
        copy.degenerate = degenerate
        copy.draftSource = draftSource
        copy.modelModified = modelModified
        copy.confidence = confidence ?? copy.confidence
        return copy
    }

    public func withConfidence(_ confidence: ResponseConfidence?) -> GenerationResponse {
        var copy = self
        copy.confidence = confidence
        return copy
    }

    public func withTokenTelemetry(_ tokenTelemetry: [OutputTokenTelemetry]?) -> GenerationResponse {
        var copy = self
        copy.tokenTelemetry = tokenTelemetry
        return copy
    }

    public func withReasoningMonitor(_ verdict: ReasoningMonitorVerdict?) -> GenerationResponse {
        var copy = self
        copy.reasoningMonitor = verdict
        return copy
    }

    enum CodingKeys: String, CodingKey {
        case generatedText, reasoningText, promptTokens, cachedPromptTokens, completionTokens
        case tokensPerSecond, generationTime, timeToFirstToken, memory, finishReason, toolCalls, reasoningTokens
        case draftTokens, acceptedDraftTokens, forcedTokens, modelCalls, toolCallRepairs, toolCallRejections
        case degenerate, draftSource, modelModified, confidence, tokenTelemetry, reasoningMonitor
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        generatedText = try c.decode(String.self, forKey: .generatedText)
        reasoningText = try c.decodeIfPresent(String.self, forKey: .reasoningText)
        promptTokens = try c.decode(Int.self, forKey: .promptTokens)
        cachedPromptTokens = try c.decodeIfPresent(Int.self, forKey: .cachedPromptTokens) ?? 0
        completionTokens = try c.decode(Int.self, forKey: .completionTokens)
        tokensPerSecond = try c.decode(Double.self, forKey: .tokensPerSecond)
        generationTime = try c.decode(Double.self, forKey: .generationTime)
        timeToFirstToken = try c.decode(Double.self, forKey: .timeToFirstToken)
        memory = try c.decode(MemoryUsage.self, forKey: .memory)
        finishReason = try c.decode(FinishReason.self, forKey: .finishReason)
        toolCalls = try c.decodeIfPresent([ToolCallOutput].self, forKey: .toolCalls)
        reasoningTokens = try c.decodeIfPresent(Int.self, forKey: .reasoningTokens)
        draftTokens = try c.decodeIfPresent(Int.self, forKey: .draftTokens)
        acceptedDraftTokens = try c.decodeIfPresent(Int.self, forKey: .acceptedDraftTokens)
        forcedTokens = try c.decodeIfPresent(Int.self, forKey: .forcedTokens)
        modelCalls = try c.decodeIfPresent(Int.self, forKey: .modelCalls)
        toolCallRepairs = try c.decodeIfPresent(Int.self, forKey: .toolCallRepairs) ?? 0
        toolCallRejections = try c.decodeIfPresent(Int.self, forKey: .toolCallRejections) ?? 0
        degenerate = try c.decodeIfPresent(DegenerateOutput.self, forKey: .degenerate)
        draftSource = try c.decodeIfPresent(DraftSource.self, forKey: .draftSource)
        modelModified = try c.decodeIfPresent(Bool.self, forKey: .modelModified) ?? false
        confidence = try c.decodeIfPresent(ResponseConfidence.self, forKey: .confidence)
        tokenTelemetry = try c.decodeIfPresent([OutputTokenTelemetry].self, forKey: .tokenTelemetry)
        reasoningMonitor = try c.decodeIfPresent(ReasoningMonitorVerdict.self, forKey: .reasoningMonitor)
    }

    public struct MemoryUsage: Codable, Sendable {
        public let peakBytes: Int
        public let activeBytes: Int
        public let cacheBytes: Int

        package init(peakBytes: Int, activeBytes: Int, cacheBytes: Int) {
            self.peakBytes = peakBytes
            self.activeBytes = activeBytes
            self.cacheBytes = cacheBytes
        }
    }

    public enum FinishReason: String, Codable, Sendable {
        case stop
        case length
        case error
        case repetition

        public var isTruncated: Bool { self != .stop }
    }
}

public struct HealthResponse: Codable, Sendable {
    public let status: String
    public let modelId: String?
    public let isReady: Bool
    public let version: String

    public static let version = "0.17.0"

    package init(status: String, modelId: String?, isReady: Bool, version: String) {
        self.status = status
        self.modelId = modelId
        self.isReady = isReady
        self.version = version
    }
}

public struct ErrorResponse: Codable, Sendable {
    public let error: String
    public let code: Int

    package init(error: String, code: Int) {
        self.error = error
        self.code = code
    }
}
