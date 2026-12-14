import Foundation
import Hummingbird
import BasaltCore

struct PipelineController: Sendable {
    static let path = "/v1/pipeline"
    static let bodyLimit = ChatPipeline.bodyLimit + (AudioClip.maxBytes + 2) / 3 * 4

    let resolve: @Sendable (String) async -> PipelineRunner?
    let resolveGraph: @Sendable (String) async -> (chat: any ModelOrchestrating, system: GraphRuntimeSystem)?
    let graphServices: GraphServices

    init(runner: PipelineRunner) {
        resolve = { _ in runner }
        resolveGraph = { _ in nil }
        graphServices = GraphServices()
    }

    init(registry: PipelineRegistry, chat: any ModelOrchestrating, graphServices: GraphServices = GraphServices()) {
        resolve = { name in
            guard let system = await registry.system(name), system.graph == nil else { return nil }
            return PipelineRunner(chat: chat, decisions: system.decisions, stages: system.stages)
        }
        resolveGraph = { name in
            guard let system = await registry.system(name), let graph = system.graph else { return nil }
            return (chat, graph)
        }
        self.graphServices = graphServices
    }

    struct Body: Decodable {
        struct Attachment: Decodable {
            let kind: String
            let data: String?
            let path: String?
            let format: String?
        }

        let attachments: [Attachment]?
        let text: String?
        let questions: [String: SystemOneQuestion]?
        let task: String?
        let pages: String?
        let seed: Int64?
    }

    static func request(from data: Data, imageDirectories: [URL], defaultQuestions: [String: SystemOneQuestion] = [:]) throws(BasaltError) -> PipelineRequest {
        let body = try decodeBody(from: data)
        let attachments = try decodeAttachments(body.attachments ?? [], imageDirectories: imageDirectories)
        let normalizedSeed = body.seed.flatMap { $0 >= 0 ? UInt64($0) : nil }
        return try PipelineRequest(attachments: attachments, text: body.text, questions: body.questions ?? defaultQuestions, task: body.task, pages: body.pages, seed: normalizedSeed)
    }

    static func graphInput(from data: Data, imageDirectories: [URL], defaultQuestions: [String: SystemOneQuestion] = [:]) throws(BasaltError) -> GraphInput {
        let body = try decodeBody(from: data)
        let attachments = try decodeAttachments(body.attachments ?? [], imageDirectories: imageDirectories)
        let normalizedSeed = body.seed.flatMap { $0 >= 0 ? UInt64($0) : nil }
        let input = GraphInput(
            attachments: attachments,
            text: body.text,
            questions: body.questions ?? defaultQuestions,
            task: body.task,
            pages: body.pages,
            seed: normalizedSeed
        )
        return try input.validated()
    }

    private static func decodeBody(from data: Data) throws(BasaltError) -> Body {
        guard let body = try? JSONDecoder().decode(Body.self, from: data) else {
            throw .invalidRequestStructure(
                details: "a pipeline request is JSON with attachments [{kind: pdf|image|audio, data: base64, format?}], text, questions {id: {type, instructions, criteria?}}, task and pages")
        }
        return body
    }

    private static func decodeAttachments(_ rawAttachments: [Body.Attachment], imageDirectories: [URL]) throws(BasaltError) -> [PipelineAttachment] {
        guard rawAttachments.count <= PipelineRequest.maxAttachments else {
            throw .invalidRequestStructure(details: "pipeline: at most \(PipelineRequest.maxAttachments) attachments are allowed")
        }
        var attachments: [PipelineAttachment] = []
        for attachment in rawAttachments {
            switch (attachment.data, attachment.path) {
            case (let encoded?, nil):
                attachments.append(try PipelineAttachment(kind: attachment.kind, encoded: encoded, format: attachment.format))
            case (nil, let path?):
                let limit = attachment.kind == "audio" ? AudioClip.maxBytes : OCRDocument.maxBytes
                let file = try MCPImages.read(path, allowedIn: imageDirectories, maxBytes: limit)
                attachments.append(try PipelineAttachment(kind: attachment.kind, data: file.data, format: attachment.format ?? file.url.pathExtension))
            default:
                throw .invalidRequestStructure(details: "pipeline: each attachment needs exactly one of data (base64) and path (MCP, inside a serve --image-dir directory)")
            }
        }
        return attachments
    }

    @Sendable
    func pipeline(request: Request, context: BasicRequestContext) async throws -> Response {
        let name = context.parameters.get("name") ?? ComposeSpec.defaultPipeline
        if let (chat, graphSystem) = await resolveGraph(name) {
            return await runGraph(request: request, chat: chat, system: graphSystem)
        }
        guard let runner = await resolve(name) else {
            return ProviderErrorResponse.response(status: .notFound, message: "no pipeline named \(name)", shape: .openAI)
        }
        do {
            let data = Data(try await request.body.collect(upTo: Self.bodyLimit).readableBytesView)
            let parsed = try Self.request(from: data, imageDirectories: [], defaultQuestions: runner.stages.questions)
            if let missing = await runner.missingStage(parsed) {
                return ProviderErrorResponse.response(status: .notFound, message: missing, shape: .openAI)
            }
            let response = try await runner.run(
                parsed, graph: name, origin: RequestOrigin(source: "pipeline", endpoint: Self.path, stream: false),
                sessionId: GenerationRequest.sessionId(in: request.headers),
                budgetKey: request.headers[APIKeyAuthenticator<BasicRequestContext>.budgetKeyHeader])
            var buffer = ByteBuffer()
            buffer.writeBytes(try JSONEncoder().encode(response))
            return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: buffer))
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.path)
        }
    }

    private func runGraph(request: Request, chat: any ModelOrchestrating, system: GraphRuntimeSystem) async -> Response {
        do {
            let data = Data(try await request.body.collect(upTo: Self.bodyLimit).readableBytesView)
            let input = try Self.graphInput(from: data, imageDirectories: [], defaultQuestions: system.stages.questions)
            let runner = GraphRunner(chat: chat, system: system, services: graphServices)
            let response = try await runner.run(
                input,
                origin: RequestOrigin(source: "pipeline", endpoint: request.uri.path, stream: false),
                sessionId: GenerationRequest.sessionId(in: request.headers),
                budgetKey: request.headers[APIKeyAuthenticator<BasicRequestContext>.budgetKeyHeader]
            )
            var buffer = ByteBuffer()
            buffer.writeBytes(try JSONEncoder().encode(response))
            return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: buffer))
        } catch {
            return ProviderErrorResponse.response(for: error, path: request.uri.path)
        }
    }
}
