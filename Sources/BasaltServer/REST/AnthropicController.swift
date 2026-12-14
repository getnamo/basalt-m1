import Foundation
import Hummingbird
import HTTPTypes
import BasaltCore

struct AnthropicController: Sendable {
    let orchestrator: any ModelOrchestrating
    let modelId: String
    var zeroCopyBody = false
    var harnessRouting: HarnessRoutingTable = .empty
}

extension AnthropicController {
    @Sendable
    func messages(request: Request, context: BasicRequestContext) async throws -> Response {
        let pipeline = ChatPipeline(
            orchestrator: orchestrator, label: "Anthropic", source: "anthropic", endpoint: "/v1/messages",
            zeroCopyBody: zeroCopyBody, harnessRouting: harnessRouting
        ) { status, message in
            ProviderErrorResponse.response(status: status, message: message, shape: .anthropic)
        }
        return try await pipeline.handle(request) { data in
            let body = try pipeline.decode(ChatPipeline.Body<MessagesRequest>.self, from: data, failure: "Decode error")
            let dto = body.dto
            try pipeline.require(!dto.messages.isEmpty, "messages must not be empty")
            if let problem = dto.thinkingBudgetProblem { throw pipeline.rejection(.badRequest, problem) }
            let tools = try pipeline.tools(in: ChatPipeline.object(in: data))
            let stream = dto.stream == true
            let prepared = try pipeline.prepare(ChatPipeline.Input(
                chat: try pipeline.parsed { () throws(BasaltError) in try Self.chatMessages(system: dto.system, messages: dto.messages) },
                maxTokens: dto.effectiveMaxTokens, sampling: dto.sampling(try pipeline.antiRepetition(body.antiRepetition, bodyBytes: data.count)),
                reasoningEffort: dto.effectiveReasoningEffort, tools: tools, thinkingBudget: dto.thinkingBudget,
                responseFormat: nil, model: dto.model, stream: stream, reservesThinking: dto.thinkingBudget == nil), headers: request.headers)
            if stream { try await pipeline.admitStream(prepared.request) }
            let model = dto.model ?? modelId
            return await pipeline.respond(to: prepared, stream: stream) { chunks in
                AnthropicMessagesStream(model: model).response(streaming: chunks)
            } completed: { result in
                try JSONEncoder().encode(MessagesResponse(result: result, model: model))
            }
        }
    }
}
