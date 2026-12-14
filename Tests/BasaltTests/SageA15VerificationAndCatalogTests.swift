import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import Jinja
import MLX
import MLXLMCommon
import NIOCore
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private struct SageVerificationInputProcessor: UserInputProcessor {
    static let templateSource = """
    {%- set verify_tail = 'Verification protocol: enabled' %}
    {%- set verify_trigger = '\\n\\n' + verify_tail %}
    {%- set verify_on = verification is defined and verification %}
    {%- if verify_on and (messages[0].role != 'system' or not messages[0].content|trim) %}
        {{- raise_exception('verification=true requires a non-empty system message') }}
    {%- endif %}
    {%- for m in messages %}
        {%- set content = m.content %}
        {%- if loop.first and m.role == 'system' and verify_on and not content.endswith(verify_tail) %}
            {%- set content = content + verify_trigger %}
        {%- endif %}
        {{- '<|im_start|>' + m.role + '\\n' + content + '<|im_end|>\\n' }}
    {%- endfor %}
    {{- '<|im_start|>assistant\\n' }}
    """

    func prepare(input: UserInput) throws -> LMInput {
        let messages = DefaultMessageGenerator().generate(from: input).map { message -> Value in
            .object([
                "role": .string(message["role"] as? String ?? ""),
                "content": .string(message["content"] as? String ?? ""),
            ])
        }
        var context: [String: Value] = ["messages": .array(messages)]
        for (key, value) in input.additionalContext ?? [:] {
            if let flag = value as? Bool { context[key] = .boolean(flag) }
        }
        let template = try Template(Self.templateSource, with: .init(lstripBlocks: true, trimBlocks: true))
        let rendered = try template.render(context)
        let tokens = ByteTokenizer().encode(text: rendered, addSpecialTokens: false)
        return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
    }
}

@Suite("Sage-A1.5 chat_template_kwargs.verification and ModelDatabase entries (#980)", .serialized)
struct SageA15VerificationAndCatalogTests {
    private static func encodedDTO(_ dto: OpenAIController.ChatCompletionRequest) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return String(decoding: try encoder.encode(dto), as: UTF8.self)
    }

    private static func sageApp() async throws -> Application<RouterResponder<BasicRequestContext>> {
        let engine = try await TinyModel.engine(.qwen35Moe, processor: SageVerificationInputProcessor())
        let orchestrator = ModelOrchestratorActor(engine: engine, maxTokens: 4096, telemetry: TelemetryTracker())
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "Yanun/Sage-A1.5-oQ4e-mtp"))
        return Application(router: server.makeRouter())
    }

    @Test("chat_template_kwargs.verification decodes in both REST readers and rejects non-booleans")
    func restReadersDecodeAndValidateVerification() throws {
        let validPayloads: [(String, Bool?)] = [
            (#"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"verification":true}}"#, true),
            (#"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"verification":false,"enable_thinking":false}}"#, false),
            (#"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"verification":null}}"#, nil),
            (#"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{}}"#, nil),
        ]
        for (json, expected) in validPayloads {
            let data = Data(json.utf8)
            let fast = try ChatRequestFastReader.read(data).dto
            let ref = try JSONDecoder().decode(ChatPipeline.Body<OpenAIController.ChatCompletionRequest>.self, from: data).dto
            #expect(try Self.encodedDTO(fast) == Self.encodedDTO(ref))
            #expect(fast.chatTemplateKwargs?.verification == expected)
            #expect(ref.chatTemplateKwargs?.verification == expected)
        }
        let invalidPayloads = [
            #"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"verification":"true"}}"#,
            #"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"verification":1}}"#,
            #"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"verification":[]}}"#,
        ]
        for json in invalidPayloads {
            let data = Data(json.utf8)
            #expect(throws: ChatRequestFastReader.DecodeError.self) { _ = try ChatRequestFastReader.read(data) }
            #expect(throws: (any Error).self) {
                _ = try JSONDecoder().decode(ChatPipeline.Body<OpenAIController.ChatCompletionRequest>.self, from: data)
            }
        }
    }

    @Test("MLXInferenceEngine forwards verification to the chat template, leaves omitted unchanged, and turns template exceptions into 400")
    func engineRendersVerificationTriggerAndRefusesMissingSystem() async throws {
        let engine = try await TinyModel.engine(.qwen35Moe, processor: SageVerificationInputProcessor())
        let container = try #require(await engine.container)
        let withSystem = [
            ChatMessageInput(role: .system, text: "Be precise."),
            ChatMessageInput(role: .user, text: "Check 2+2."),
        ]
        var plain = GenerationRequest(prompt: "", maxTokens: 4, temperature: 0, messages: withSystem)
        let plainIds = try await engine.renderedPromptTokenIds(for: plain, container: container)
        let plainText = String(String.UnicodeScalarView(plainIds.compactMap(UnicodeScalar.init)))
        #expect(!plainText.contains("Verification protocol: enabled"))

        plain.templateVerification = false
        let offIds = try await engine.renderedPromptTokenIds(for: plain, container: container)
        #expect(offIds == plainIds)

        var verified = GenerationRequest(prompt: "", maxTokens: 4, temperature: 0, messages: withSystem)
        verified.templateVerification = true
        let verifiedIds = try await engine.renderedPromptTokenIds(for: verified, container: container)
        let verifiedText = String(String.UnicodeScalarView(verifiedIds.compactMap(UnicodeScalar.init)))
        #expect(verifiedText.contains("Be precise.\n\nVerification protocol: enabled<|im_end|>"))

        var missingSystem = GenerationRequest(
            prompt: "", maxTokens: 4, temperature: 0, messages: [ChatMessageInput(role: .user, text: "Check 2+2.")])
        missingSystem.templateVerification = true
        do {
            _ = try await engine.renderedPromptTokenIds(for: missingSystem, container: container)
            Issue.record("expected invalidRequestStructure when verification=true has no system message")
        } catch let error as BasaltError {
            #expect(error.httpStatus == 400)
        }
    }

    @Test("/v1/chat/completions returns 400 on non-boolean verification and on template exception without a system message, and 200 with one")
    func chatCompletionsVerificationStatusCodes() async throws {
        let app = try await Self.sageApp()
        try await app.test(.router) { client in
            let valid = #"{"messages":[{"role":"system","content":"Be precise."},{"role":"user","content":"Hi"}],"max_tokens":2,"temperature":0,"chat_template_kwargs":{"verification":true}}"#
            try await client.execute(
                uri: "/v1/chat/completions", method: .post, headers: [.contentType: "application/json"],
                body: ByteBuffer(string: valid)
            ) { res in
                #expect(res.status == .ok)
            }
            let badBodies = [
                #"{"messages":[{"role":"system","content":"Be precise."},{"role":"user","content":"Hi"}],"max_tokens":2,"chat_template_kwargs":{"verification":"true"}}"#,
                #"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":2,"chat_template_kwargs":{"verification":true}}"#,
            ]
            for body in badBodies {
                try await client.execute(
                    uri: "/v1/chat/completions", method: .post, headers: [.contentType: "application/json"],
                    body: ByteBuffer(string: body)
                ) { res in
                    #expect(res.status == .badRequest)
                }
            }
        }
    }

    @Test("ModelDatabase registers Duckets 4-bit and Yanun oQ4e-mtp Sage-A1.5 packs as 35B-A3B MoE streamed on 24 GB")
    func sageA15ModelDatabaseEntries() async throws {
        let evaluator = MemoryEvaluator()
        let host24GB = SystemProfiler.SystemResources(
            totalRAM: 24 * 1024 * 1024 * 1024,
            availableRAM: 18 * 1024 * 1024 * 1024,
            cpuCores: 14,
            gpuName: "Apple M4 Pro",
            gpuMemory: 19_100 * 1024 * 1024,
            diskSpace: 100 * 1024 * 1024 * 1024,
            osVersion: "macOS 27.0",
            chipModel: "Apple M4 Pro"
        )
        for (repo, minRamMB) in [("Duckets/Sage-A1.5-MLX-4bit", Int64(20_000)), ("Yanun/Sage-A1.5-oQ4e-mtp", Int64(21_000))] {
            let def = try #require(ModelDatabase.find(id: repo))
            #expect(def.isMoE)
            #expect(def.totalParameters == 35.0 && def.activeParameters == 3.0)
            #expect(def.contextWindow == 262_144)
            #expect(def.ramMB >= minRamMB)
            let assessment = await evaluator.evaluate(definition: def, resources: host24GB)
            #expect(assessment.expertStreaming != nil)
        }
    }
}

private extension MLXInferenceEngine {
    func renderedPromptTokenIds(for request: GenerationRequest, container: ModelContainer) async throws -> [Int] {
        try await render(request, tools: nil, images: [:], container: container).input.text.tokens.asArray(Int.self)
    }
}
