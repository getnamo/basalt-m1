import Foundation
import Hummingbird
import HTTPTypes
import NIOFoundationEssentialsCompat
import BasaltCore

struct ChatPipeline: Sendable {
    struct Rejection: Error {
        var response: Response
        let message: String
    }

    struct Sampling: Sendable {
        var temperature: Double?
        var topP: Double?
        var minP: Double?
        var dynamicTemperature: Bool?
        var topK: Int?
        var presencePenalty: Double?, repetitionPenalty: Double?
        var speculativeLookup: Bool?
        var grammarJumpForward: Bool?
        var antiRepetition = AntiRepetition()
        var seed: UInt64? = nil
    }

    struct AntiRepetition: Decodable, Sendable {
        var dryMultiplier: Double?
        var dryBase: Double?
        var dryAllowedLength: Int?
        var drySequenceBreakers: [String]?
        var xtcThreshold: Double?
        var xtcProbability: Double?
        var logprobs: Bool?, topLogprobs: Int?, nProbs: Int?, xrayTrace: Bool?

        enum CodingKeys: String, CodingKey {
            case dryMultiplier = "dry_multiplier", dryBase = "dry_base", dryAllowedLength = "dry_allowed_length"
            case drySequenceBreakers = "dry_sequence_breakers", xtcThreshold = "xtc_threshold", xtcProbability = "xtc_probability"
            case logprobs, topLogprobs = "top_logprobs", nProbs = "n_probs", xrayTrace = "xray_trace"
        }
    }

    struct Body<DTO: Decodable>: Decodable {
        let dto: DTO
        let antiRepetition: Result<AntiRepetition, any Error>

        init(from decoder: any Decoder) throws {
            dto = try DTO(from: decoder)
            antiRepetition = Result { try AntiRepetition(from: decoder) }
        }
    }

    struct Input: Sendable {
        let chat: [ChatMessageInput]
        let maxTokens: Int?
        let sampling: Sampling
        let reasoningEffort: String?
        let tools: OpenAIController.RequestedTools
        let thinkingBudget: Int?
        let responseFormat: ResponseFormat?
        let model: String?
        let stream: Bool
        var enableThinking: Bool? = nil
        var reservesThinking = false
        var imageTokenBudget: Int? = nil
        var imageDetailBudget: Int? = nil
        var templateVerification: Bool? = nil
        var assistantPrefix: String? = nil
    }

    struct Prepared: Sendable {
        let request: GenerationRequest
        let requestedModel: String?
    }

    let orchestrator: any ModelOrchestrating
    let label: String
    let source: String
    let endpoint: String
    let zeroCopyBody: Bool
    var harnessRouting: HarnessRoutingTable = .empty
    let reject: @Sendable (HTTPResponse.Status, String) -> Response

    func rejection(_ status: HTTPResponse.Status, _ message: String) -> Rejection {
        Rejection(response: reject(status, message), message: message)
    }

    func handleBuffer(_ request: Request, _ work: (ByteBuffer) async throws -> Response) async throws -> Response {
        let buffer = try await request.body.collect(upTo: Self.bodyLimit)
        do {
            return try await work(buffer)
        } catch let rejection as Rejection {
            await orchestrator.sessionLog?.logRejection(
                origin: RequestOrigin(source: source, endpoint: endpoint, stream: false),
                sessionId: GenerationRequest.sessionId(in: request.headers), code: Int(rejection.response.status.code),
                message: rejection.message, bodyBytes: buffer.readableBytes)
            return rejection.response
        }
    }

    func handle(_ request: Request, _ work: (Data) async throws -> Response) async throws -> Response {
        try await handleBuffer(request) { buffer in
            try await work(Self.data(of: buffer, zeroCopy: zeroCopyBody))
        }
    }

    static let textBodyLimit = 4 * 1024 * 1024
    static let bodyLimit = textBodyLimit + (ImageInput.maxTotalBytes + 2) / 3 * 4

    func body(of request: Request) async throws -> Data {
        Self.data(of: try await request.body.collect(upTo: Self.bodyLimit), zeroCopy: zeroCopyBody)
    }

    static func data(of buffer: ByteBuffer, zeroCopy: Bool) -> Data {
        zeroCopy ? Data(buffer: buffer) : Data(buffer.readableBytesView)
    }

    func fastRead(from buffer: ByteBuffer, failure: String) throws -> ChatRequestFastReader.Parsed {
        do {
            return try ChatRequestFastReader.read(buffer)
        } catch {
            throw decodeFailure(error, failure, bodyBytes: buffer.readableBytes)
        }
    }

    func decode<T: Decodable>(_ type: T.Type, from data: Data, failure: String) throws -> T {
        do {
            return try JSONDecoder().decode(type, from: data)
        } catch {
            throw decodeFailure(error, failure, bodyBytes: data.count)
        }
    }

    func decodeFailure(_ error: any Error, _ failure: String, bodyBytes: Int) -> Rejection {
        fputs("🔴 [\(label)] decode error: \(error) (body: \(bodyBytes) bytes)\n", stderr)
        return rejection(.badRequest, "\(failure): \(error.localizedDescription)")
    }

    static func object(in data: Data) -> [String: Any]? {
        try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    }

    func require(_ condition: Bool, _ message: String) throws {
        guard condition else { throw rejection(.badRequest, message) }
    }

    func parsed<Value>(_ parse: () throws(BasaltError) -> Value) throws -> Value {
        do { return try parse() } catch {
            throw rejection(HTTPResponse.Status(code: error.httpStatus, reasonPhrase: ""), ModelsController.publicMessage(for: error))
        }
    }

    func tools(in body: [String: Any]?) throws -> OpenAIController.RequestedTools {
        do { return try OpenAIController.requestedTools(in: body) } catch {
            throw rejection(.badRequest, error.message)
        }
    }

    func tools(_ decoded: Result<OpenAIController.RequestedTools, OpenAIController.UndeclaredForcedTool>) throws -> OpenAIController.RequestedTools {
        do { return try decoded.get() } catch {
            throw rejection(.badRequest, error.message)
        }
    }

    func antiRepetition<Failure: Error>(_ decoded: Result<AntiRepetition, Failure>, bodyBytes: Int) throws -> AntiRepetition {
        do { return try decoded.get() } catch {
            throw decodeFailure(error, "Invalid DRY or XTC parameter", bodyBytes: bodyBytes)
        }
    }

    func responseFormat(in body: [String: Any]?, data: Data) throws -> ResponseFormat? {
        do { return try OpenAIController.responseFormat(in: body, data: data) } catch {
            throw rejection(.badRequest, error.message)
        }
    }

    func responseFormat(_ decoded: Result<ResponseFormat?, OpenAIController.InvalidResponseFormat>) throws -> ResponseFormat? {
        do { return try decoded.get() } catch {
            throw rejection(.badRequest, error.message)
        }
    }

    func prepare(_ input: Input, headers: HTTPFields) throws -> Prepared {
        let prompt = ChatMessageInput.plainText(input.chat)
        let service = ServiceRequestDetector.prepare(prompt: prompt, maxTokens: input.maxTokens, headers: headers)
        var built = GenerationRequest(
            prompt: service.prompt,
            maxTokens: input.maxTokens,
            temperature: input.sampling.temperature,
            topP: input.sampling.topP,
            tools: input.tools.tools,
            messages: service.prompt == prompt ? input.chat : nil
        )
        built.minP = input.sampling.minP
        built.dynamicTemperature = input.sampling.dynamicTemperature
        built.reasoningEffort = input.reasoningEffort
        built.isServiceRequest = service.isService
        built.toolChoice = input.tools.choice
        let decision = harnessDecision(for: input.chat, headers: headers)
        built.cacheKey = Self.scopedCacheKey(PromptCacheKey.resolve(isService: service.isService, headers: headers), decision: decision)
        (built.topK, built.seed) = (input.sampling.topK, input.sampling.seed)
        built.presencePenalty = input.sampling.presencePenalty
        built.repetitionPenalty = input.sampling.repetitionPenalty
        built.thinkingBudget = input.thinkingBudget
        (built.imageTokenBudget, built.imageDetailBudget) = (input.imageTokenBudget, input.imageDetailBudget)
        built.templateVerification = input.templateVerification
        built.assistantPrefix = input.assistantPrefix
        built.responseFormat = input.responseFormat
        built.dryMultiplier = input.sampling.antiRepetition.dryMultiplier
        built.dryBase = input.sampling.antiRepetition.dryBase
        built.dryAllowedLength = input.sampling.antiRepetition.dryAllowedLength
        built.drySequenceBreakers = input.sampling.antiRepetition.drySequenceBreakers
        built.xtcThreshold = input.sampling.antiRepetition.xtcThreshold
        built.xtcProbability = input.sampling.antiRepetition.xtcProbability
        try applyLogprobs(input.sampling.antiRepetition, to: &built)
        Self.applyThinkingPolicy(input: input, decision: decision, to: &built)
        if (built.maxTokens ?? 0) > GenerationRequest.maximumTokens { built = built.withMaxTokens(GenerationRequest.maximumTokens) }
        if input.reservesThinking { built = built.reservingThinking() }
        let request = built.withSpeculativeLookup(input.sampling.speculativeLookup)
            .withGrammarJumpForward(input.sampling.grammarJumpForward)
            .routed(by: headers, decision: decision).withOrigin(RequestOrigin(source: source, endpoint: endpoint, stream: input.stream))
        do {
            _ = try request.validated()
        } catch {
            throw rejection(HTTPResponse.Status(code: error.httpStatus, reasonPhrase: ""), ModelsController.publicMessage(for: error))
        }
        let restModel = input.model.map(ModelsController.restModel(from:))
        if restModel == .path { throw rejection(.badRequest, ModelsController.pathRejected) }
        return Prepared(request: request, requestedModel: service.isService ? nil : restModel?.repoId)
    }
}

extension ChatPipeline {
    func applyLogprobs(_ anti: AntiRepetition, to built: inout GenerationRequest) throws {
        if let nProbs = anti.nProbs, !(0 ... 20).contains(nProbs) {
            throw rejection(.badRequest, "n_probs must be in [0, 20]")
        }
        if anti.logprobs == true || (anti.nProbs ?? 0) > 0 {
            built.logprobs = true
            built.topLogprobs = anti.topLogprobs ?? anti.nProbs ?? 5
        } else if let topLP = anti.topLogprobs {
            built.topLogprobs = topLP
        }
    }

    func admitStream(_ request: GenerationRequest) async throws {
        guard let refusal = await orchestrator.admissionRefusal(for: request) else { return }
        throw Rejection(response: ProviderErrorResponse.response(for: refusal, path: endpoint), message: ModelsController.publicMessage(for: refusal))
    }

    func harnessDecision(for chat: [ChatMessageInput], headers: HTTPFields) -> HarnessRouteDecision {
        HarnessRoute.resolve(
            HarnessRequestFingerprint(
                userAgent: headers[.userAgent],
                endpointPath: endpoint,
                explicitAdapterHeader: headers[GenerationRequest.adapterHeader],
                systemPromptPrefix: Self.systemPromptPrefix(in: chat),
                anthropicVersionHeader: headers[GenerationRequest.anthropicVersionHeader]
            ),
            table: harnessRouting
        )
    }

    static func systemPromptPrefix(in chat: [ChatMessageInput], limit: Int = 1024) -> String? {
        let joined = chat.prefix { $0.role == .system }.map(\.text).filter { !$0.isEmpty }.joined(separator: "\n")
        let trimmed = joined.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        return String(trimmed.prefix(limit))
    }

    static func scopedCacheKey(_ baseKey: String?, decision: HarnessRouteDecision) -> String? {
        guard let baseKey else { return nil }
        guard decision.adapterName != nil else { return baseKey }
        return "\(baseKey)|\(decision.promptCacheNamespace)"
    }

    static func applyThinkingPolicy(input: Input, decision: HarnessRouteDecision, to request: inout GenerationRequest) {
        if let explicit = input.enableThinking {
            request.enableThinking = explicit
        } else if decision.defaultThinkingOff, input.reasoningEffort == nil, input.thinkingBudget == nil {
            request.enableThinking = false
        }
    }
}
