import CoreImage
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import MLXVLM
import NIOCore
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Image token budget on /v1/chat/completions: image_token_budget, image_url.detail and their 400s (#942)")
struct ImageTokenBudgetRESTTests {
    private func post(_ json: String) async throws -> (status: Int, body: String, sent: GenerationRequest?) {
        let engine = MockInferenceEngine()
        let orch = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        try await orch.loadModel(path: "mock")
        let app = Application(router: RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "mock")).makeRouter())
        let (status, body) = try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/chat/completions", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: json)
            ) { (Int($0.status.code), String(buffer: $0.body)) }
        }
        return (status, body, await engine.lastRequest)
    }

    static func chat(_ details: [String?], budget: String? = nil) -> String {
        let parts = details.map { detail in
            let field = detail.map { #", "detail": "\#($0)""# } ?? ""
            return #"{"type": "image_url", "image_url": {"url": "\#(ImageInputTests.pngURI)"\#(field)}}"#
        }
        let extra = budget.map { #", "image_token_budget": \#($0)"# } ?? ""
        return #"{"messages": [{"role": "user", "content": [{"type": "text", "text": "what is this?"}, \#(parts.joined(separator: ", "))]}]\#(extra)}"#
    }

    @Test("detail low is 70, high is 1120, auto or none is no budget; an image without detail takes the value the others set; image_token_budget reaches the engine as sent and makes detail, even mixed, irrelevant", arguments: [
        (chat(["low"]), Int?.none, Int?.some(70)),
        (chat(["high", "high"]), nil, 1120),
        (chat(["low", nil]), nil, 70),
        (chat([nil, "high"]), nil, 1120),
        (chat(["auto"]), nil, nil),
        (chat([nil]), nil, nil),
        (chat([nil], budget: "560"), 560, nil),
        (chat(["low"], budget: "1120"), 1120, nil),
        (chat(["low", "high"], budget: "280"), 280, nil),
    ])
    func mapping(body: String, explicit: Int?, detail: Int?) async throws {
        let result = try await post(body)
        #expect(result.status == 200, "\(result.body)")
        #expect(result.sent?.imageTokenBudget == explicit)
        #expect(result.sent?.imageDetailBudget == detail)
    }

    @Test("An unsupported budget, a non-integer budget, an unknown detail even beside image_token_budget, and two different explicit details are 400s that reach no engine", arguments: [
        (chat([nil], budget: "300"), "image_token_budget must be one of 70, 140, 280, 560, 1120, got 300"),
        (chat([nil], budget: "0"), "image_token_budget must be one of 70, 140, 280, 560, 1120"),
        (chat([nil], budget: #""big""#), "Cannot decode request"),
        (chat(["medium"]), "image_url.detail must be low, high or auto, got 'medium'"),
        (chat(["medium"], budget: "280"), "image_url.detail must be low, high or auto, got 'medium'"),
        (chat(["low", "high"]), "every image of a request that sets image_url.detail needs the same value"),
        (chat(["low", "auto"]), "every image of a request that sets image_url.detail needs the same value"),
    ])
    func refusals(body: String, problem: String) async throws {
        let result = try await post(body)
        #expect(result.status == 400)
        #expect(result.body.contains(problem), "\(result.body)")
        #expect(result.sent == nil)
    }
}

@Suite("Image token budget in the engine: resolution order, the non-Gemma-4 refusal and the prompt-cache key (#942)")
struct ImageTokenBudgetEngineTests {
    @Test("image_token_budget wins over detail, detail over the serve default; a model without a budget ignores both and refuses an explicit one")
    func resolution() throws {
        let base = GenerationRequest(prompt: "p")
        func resolve(_ request: GenerationRequest, serveDefault: Int? = nil, takesBudget: Bool = true) throws -> Int? {
            try ImageTokenBudget.resolve(request, serveDefault: serveDefault, takesBudget: takesBudget, model: "tiny-paddle")
        }
        #expect(try resolve(base) == nil)
        #expect(try resolve(base, serveDefault: 560) == 560)
        #expect(try resolve(base.with { $0.imageDetailBudget = 70 }, serveDefault: 560) == 70)
        #expect(try resolve(base.with { $0.imageDetailBudget = 70; $0.imageTokenBudget = 1120 }, serveDefault: 560) == 1120)
        #expect(try resolve(base.with { $0.imageDetailBudget = 70 }, serveDefault: 560, takesBudget: false) == nil)
        let error = #expect(throws: BasaltError.self) { try resolve(base.with { $0.imageTokenBudget = 280 }, takesBudget: false) }
        #expect(error?.httpStatus == 400)
        #expect(error?.localizedDescription.contains("image_token_budget applies to Gemma 4 vision models only; tiny-paddle") == true)
    }

    @Test("The budget joins the image namespace: one image at two budgets never shares an entry, no budget keeps today's key, text keys ignore it")
    func cacheKey() {
        let request = GenerationRequest(prompt: "p").with { $0.cacheKey = "chat" }
        let media = PromptMedia.images(digests: ["d"], end: 40)
        func namespace(_ budget: Int?, _ media: PromptMedia) -> String? {
            GenerationPlan.cacheNamespace(
                request.with { $0.imageTokenBudget = budget }, GenerationPlan.Settings(), cacheEnabled: true, media: media, sameEpoch: true)
        }
        #expect(namespace(nil, media) == "chat#images:d")
        #expect(namespace(70, media) == "chat#images:d@70")
        #expect(namespace(70, media) != namespace(1120, media))
        #expect(namespace(280, media) != namespace(nil, media))
        #expect(namespace(70, .text) == "chat")
    }

    @Test("A vision model without a token budget refuses an explicit image_token_budget with a 400 that names it")
    func nonGemmaVisionRefuses() async throws {
        let engine = try await TinyModel.engine(.paddleOCR)
        let image = try ImageInput(data: ImageInputTests.png, mime: "image/png")
        let request = GenerationRequest(
            prompt: "", maxTokens: 4, temperature: 0, messages: [ChatMessageInput(role: .user, text: "what is this?", images: [image])]
        ).with { $0.imageTokenBudget = 280 }
        let error = await #expect(throws: BasaltError.self) { try await engine.generate(request: request) }
        #expect(error?.httpStatus == 400)
        #expect(error?.localizedDescription.contains("image_token_budget applies to Gemma 4 vision models only") == true, "\(String(describing: error))")
    }

    @Test("Gemma 4 vision headroom fit leaves 12B/26B-QAT at 1120, caps 26B-PV-MACaQ from 1120 to 280, and returns 503 below 600 MB (#1014)")
    func wiredHeadroomFitting() throws {
        #expect(try ImageTokenBudget.fit(1120, headroomBytes: 3000 << 20) == 1120)
        #expect(try ImageTokenBudget.fit(nil, headroomBytes: 3000 << 20) == nil)
        #expect(try ImageTokenBudget.fit(1120, headroomBytes: 1439 << 20) == 280)
        #expect(try ImageTokenBudget.fit(560, headroomBytes: 1439 << 20) == 280)
        #expect(try ImageTokenBudget.fit(280, headroomBytes: 1439 << 20) == 280)
        #expect(try ImageTokenBudget.fit(1120, headroomBytes: 800 << 20) == 140)
        #expect(try ImageTokenBudget.fit(nil, headroomBytes: 700 << 20) == 70)
        let error = #expect(throws: BasaltError.self) {
            try ImageTokenBudget.fit(1120, headroomBytes: 400 << 20)
        }
        #expect(error?.httpStatus == 503)
    }
}

@Suite("Gemma 4 processors expand an image to the soft-token count of the budget the engine's UserInput carries (#942)")
struct Gemma4ImageBudgetProcessorTests {
    static let imageToken = 9

    struct PlaceholderTokenizer: MLXLMCommon.Tokenizer {
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.unicodeScalars.map { Int($0.value) % 200 + 20 } }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?, additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            let parts = messages.flatMap { $0["content"] as? [[String: String]] ?? [] }
            return [1] + parts.map { $0["type"] == "image" ? Gemma4ImageBudgetProcessorTests.imageToken : 2 } + [3]
        }
    }

    static let imageProcessor = #"""
        "image_processor": {"do_normalize": false, "do_rescale": true, "do_resize": true, "rescale_factor": 0.00392156862745098,
         "image_mean": [0.0, 0.0, 0.0], "image_std": [1.0, 1.0, 1.0], "image_seq_length": 280, "max_soft_tokens": 280,
         "patch_size": 16, "pooling_kernel_size": 3},
        "image_seq_length": 280, "image_token_id": 9, "boi_token_id": 7, "eoi_token_id": 8
        """#

    static func processors() throws -> [(String, any UserInputProcessor)] {
        let gemma4 = try JSONDecoder().decode(
            Gemma4ProcessorConfiguration.self, from: Data(#"{"processor_class": "Gemma4Processor", \#(imageProcessor)}"#.utf8))
        let unified = try JSONDecoder().decode(
            Gemma4UnifiedProcessorConfiguration.self, from: Data(#"{"processor_class": "Gemma4UnifiedProcessor", \#(imageProcessor)}"#.utf8))
        return [
            ("Gemma4Processor (26B-A4B)", Gemma4Processor(gemma4, tokenizer: PlaceholderTokenizer())),
            ("Gemma4UnifiedProcessor (12B)", Gemma4UnifiedProcessor(unified, tokenizer: PlaceholderTokenizer())),
        ]
    }

    @Test("A 480x480 image takes floor(sqrt(budget))^2 soft tokens: 256 at the checkpoint's 280, 64 at 70, 1089 at 1120",
          arguments: zip([Int?.none, 70, 1120], [256, 64, 1089]))
    func softTokens(budget: Int?, expected: Int) async throws {
        let image = try ImageInput(data: Data("square".utf8), mime: "image/png")
        let decoded = [image.digest: CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 480, height: 480))]
        let turns = [ChatMessageInput(role: .user, text: "what is this?", images: [image])]
        let draft = MLXInferenceEngine.chatInput(
            turns, normalisation: "native", tools: nil, context: nil, images: decoded, imageTokenBudget: budget)
        let input = draft.0(draft.2)
        #expect(input.processing.maxSoftTokens == budget)
        for (name, processor) in try Self.processors() {
            let prepared = try await processor.prepare(input: input)
            let count = prepared.text.tokens.asArray(Int.self).filter { $0 == Self.imageToken }.count
            #expect(count == expected, "\(name)")
        }
    }
}
