import Foundation
import Hummingbird
import HTTPTypes
import BasaltCore

protocol EventStreamEncoder: Sendable {
    mutating func opening() -> [String]
    mutating func frames(for chunk: StreamChunk) -> [String]
    mutating func closing() -> [String]
}

extension EventStreamEncoder {
    static func json(_ object: [String: Any]) -> String? {
        guard let data = try? JSONSerialization.data(withJSONObject: object) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    func response(streaming chunks: AsyncStream<StreamChunk>) -> Response {
        let body = AsyncStream<ByteBuffer> { continuation in
            let task = Task {
                var encoder = self
                var terminated = false
                func yield(_ frames: [String]) -> Bool {
                    for frame in frames {
                        if case .terminated = continuation.yield(ByteBuffer(string: frame)) {
                            terminated = true
                            return false
                        }
                    }
                    return true
                }
                if yield(encoder.opening()) {
                    for await chunk in chunks {
                        if Task.isCancelled || !yield(encoder.frames(for: chunk)) { break }
                    }
                    if !terminated, !Task.isCancelled { _ = yield(encoder.closing()) }
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
        return Response(
            status: .ok,
            headers: [.contentType: "text/event-stream", .cacheControl: "no-cache", .connection: "keep-alive"],
            body: ResponseBody(asyncSequence: body)
        )
    }
}

extension ChatPipeline {
    static var imageFallbackHeader: HTTPField.Name { HTTPField.Name("x-basalt-image-fallback")! }
    static var receiptHeader: HTTPField.Name { HTTPField.Name("x-basalt-receipt")! }

    struct ReceiptContext: Sendable {
        let prompt: String
        let model: String
        let perceiveStages: [PipelineStageReceipt]
        let started: ContinuousClock.Instant
        let answerStarted: ContinuousClock.Instant

        func build(for result: GenerationResponse) -> PipelineReceipt {
            let now = ContinuousClock.now
            let reply = PipelineCore.System2Reply(
                call: .task(prompt: prompt),
                model: model,
                text: result.generatedText,
                tokens: result.promptTokens + result.completionTokens,
                ms: PipelineCore.milliseconds(now - answerStarted)
            )
            return PipelineCore.receipt(
                perceiveStages,
                replies: [reply],
                answers: [:],
                ms: PipelineCore.milliseconds(now - started)
            )
        }
    }

    struct StreamPayload: Sendable {
        let chunks: AsyncStream<StreamChunk>
        let receipt: ReceiptContext?
    }

    struct CompletedPayload: Sendable {
        let response: GenerationResponse
        let receipt: PipelineReceipt?
    }

    static func wantsReceipt(in headers: HTTPFields) -> Bool {
        headers[receiptHeader]?.trimmingCharacters(in: .whitespaces) == "1"
    }

    func respond(
        to prepared: Prepared, stream: Bool,
        streamed: (AsyncStream<StreamChunk>) -> Response, completed: (GenerationResponse) throws -> Data
    ) async -> Response {
        await respond(to: prepared, stream: stream, includeReceipt: false) { payload in
            streamed(payload.chunks)
        } completed: { payload in
            try completed(payload.response)
        }
    }

    func respond(
        to prepared: Prepared, stream: Bool, includeReceipt: Bool,
        streamed: (StreamPayload) -> Response,
        completed: (CompletedPayload) throws -> Data
    ) async -> Response {
        do {
            let started = ContinuousClock.now
            let (request, transcribed) = try await orchestrator.transcribingImages(in: prepared.request, modelId: prepared.requestedModel)
            let answerStarted = ContinuousClock.now
            var response: Response
            if stream {
                let chunks = try await orchestrator.generateStream(request: request, modelId: prepared.requestedModel)
                let receiptContext = await makeReceiptContext(
                    includeReceipt: includeReceipt, prompt: request.prompt,
                    transcribed: transcribed, started: started, answerStarted: answerStarted)
                response = streamed(StreamPayload(chunks: chunks, receipt: receiptContext))
            } else {
                let result = try await orchestrator.generate(request: request, modelId: prepared.requestedModel)
                let receiptContext = await makeReceiptContext(
                    includeReceipt: includeReceipt, prompt: request.prompt,
                    transcribed: transcribed, started: started, answerStarted: answerStarted)
                let payload = CompletedPayload(response: result, receipt: receiptContext?.build(for: result))
                var buffer = ByteBuffer()
                buffer.writeBytes(Self.marked(try completed(payload), imagesTranscribed: transcribed))
                response = Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: buffer))
            }
            if transcribed > 0 { response.headers[Self.imageFallbackHeader] = "ocr; images=\(transcribed)" }
            return response
        } catch {
            return ProviderErrorResponse.response(for: error, path: endpoint)
        }
    }

    private func makeReceiptContext(
        includeReceipt: Bool, prompt: String, transcribed: Int,
        started: ContinuousClock.Instant, answerStarted: ContinuousClock.Instant
    ) async -> ReceiptContext? {
        guard includeReceipt else { return nil }
        let perceiveStages: [PipelineStageReceipt] = transcribed > 0
            ? [PipelineStageReceipt(stage: .perceive, model: OCRRequest.appleVision, ms: PipelineCore.milliseconds(answerStarted - started), tokens: 0)]
            : []
        return ReceiptContext(
            prompt: prompt, model: await orchestrator.modelInfo,
            perceiveStages: perceiveStages, started: started, answerStarted: answerStarted)
    }

    static func marked(_ body: Data, imagesTranscribed: Int) -> Data {
        guard imagesTranscribed > 0, var object = object(in: body) else { return body }
        object["basalt"] = ["image_fallback": "ocr", "images_transcribed": imagesTranscribed]
        return (try? JSONSerialization.data(withJSONObject: object)) ?? body
    }
}
