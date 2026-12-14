import BasaltCore
import Foundation

public actor RemoteRESTInferenceEngine: InferenceEngine {
    private let endpoint: URL
    private let modelName: String
    private let session: URLSession
    private var loaded = false

    public init(endpoint: URL, modelName: String, sessionConfiguration: URLSessionConfiguration = .ephemeral) {
        self.endpoint = endpoint
        self.modelName = modelName
        self.session = URLSession(configuration: sessionConfiguration)
    }

    deinit {
        session.finishTasksAndInvalidate()
    }

    public var isLoaded: Bool { loaded }

    private var baseEndpoint: URL {
        endpoint.lastPathComponent == "v1" ? endpoint.deletingLastPathComponent() : endpoint
    }

    public func load(modelPath: String) async throws(BasaltError) {
        _ = modelPath
        let primaryStatus = try await probeReadiness(at: baseEndpoint.appending(path: "v1/health/ready"))
        if (200 ..< 400).contains(primaryStatus) {
            loaded = true
            return
        }
        if primaryStatus == 404 {
            let fallbackStatus = try await probeReadiness(at: baseEndpoint.appending(path: "health/ready"))
            if (200 ..< 400).contains(fallbackStatus) {
                loaded = true
                return
            }
        }
        throw BasaltError.inferenceError("remote endpoint \(endpoint.absoluteString) is not ready")
    }

    private func probeReadiness(at url: URL) async throws(BasaltError) -> Int {
        var req = URLRequest(url: url)
        req.httpMethod = "GET"
        req.timeoutInterval = 10
        do {
            let (_, response) = try await session.data(for: req)
            guard let http = response as? HTTPURLResponse else {
                throw BasaltError.inferenceError("remote endpoint \(endpoint.absoluteString) is not ready")
            }
            return http.statusCode
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .inferenceError("failed connecting to remote endpoint \(endpoint.absoluteString): \(error.localizedDescription)")
        }
    }

    public func unload() async {
        loaded = false
    }

    private func buildChatRequestBody(from request: GenerationRequest) throws -> Data {
        let wireMessages: [[String: String]] = if let msgs = request.messages, !msgs.isEmpty {
            msgs.map { ["role": $0.role.rawValue, "content": $0.text] }
        } else {
            [["role": "user", "content": request.prompt]]
        }
        var bodyObj: [String: Any] = [
            "model": modelName,
            "messages": wireMessages,
            "max_tokens": request.maxTokens ?? 512,
            "temperature": request.temperature ?? 0.2,
            "top_p": request.topP ?? 0.9,
            "enable_thinking": request.enableThinking ?? false,
            "stream": false,
        ]
        if let prefix = request.assistantPrefix, !prefix.isEmpty {
            bodyObj["assistant_prefix"] = prefix
        }
        return try JSONSerialization.data(withJSONObject: bodyObj)
    }

    public func generate(request: GenerationRequest) async throws(BasaltError) -> GenerationResponse {
        let started = ContinuousClock.now
        var urlRequest = URLRequest(url: baseEndpoint.appending(path: "v1/chat/completions"))
        urlRequest.httpMethod = "POST"
        urlRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
        urlRequest.timeoutInterval = 120
        do {
            urlRequest.httpBody = try buildChatRequestBody(from: request)
            let (data, response) = try await session.data(for: urlRequest)
            guard let http = response as? HTTPURLResponse, (200 ..< 300).contains(http.statusCode) else {
                let status = (response as? HTTPURLResponse)?.statusCode ?? 0
                let snippet = String(decoding: data.prefix(256), as: UTF8.self)
                throw BasaltError.inferenceError("remote REST generation failed with HTTP \(status): \(snippet)")
            }
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let choices = json["choices"] as? [[String: Any]],
                  let first = choices.first,
                  let message = first["message"] as? [String: Any] else {
                throw BasaltError.inferenceError("remote REST response missing choices/message")
            }
            let text = (message["content"] as? String) ?? ""
            let rawFinish = (first["finish_reason"] as? String) ?? "stop"
            let finishReason: GenerationResponse.FinishReason = rawFinish == "length" ? .length : .stop
            let usage = json["usage"] as? [String: Any]
            let promptTokens = (usage?["prompt_tokens"] as? Int) ?? max(1, request.prompt.count / 4)
            let completionTokens = (usage?["completion_tokens"] as? Int) ?? max(1, text.count / 4)
            let dur = started.duration(to: .now)
            let elapsed = Double(dur.components.seconds) + Double(dur.components.attoseconds) * 1e-18
            let tps = elapsed > 0 ? Double(completionTokens) / elapsed : 0
            return GenerationResponse(
                generatedText: text,
                promptTokens: promptTokens,
                completionTokens: completionTokens,
                tokensPerSecond: tps,
                generationTime: elapsed,
                timeToFirstToken: elapsed,
                memory: GenerationResponse.MemoryUsage(peakBytes: 0, activeBytes: 0, cacheBytes: 0),
                finishReason: finishReason
            )
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .inferenceError("remote REST error: \(error.localizedDescription)")
        }
    }

    public func generateStream(request: GenerationRequest) async throws(BasaltError) -> AsyncStream<StreamChunk> {
        let response = try await generate(request: request)
        let (stream, continuation) = AsyncStream.makeStream(of: StreamChunk.self)
        continuation.yield(.text(response.generatedText))
        continuation.yield(.metadata(response))
        continuation.finish()
        return stream
    }
}
