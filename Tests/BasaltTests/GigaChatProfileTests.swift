import Foundation
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("GigaChat 3.1 profile and <|function_call|> scanner across streaming and bare JSON fallback (#991)")
struct GigaChatProfileTests {
    @Test("ModelProfileRegistry selects GigaChatProfile for deepseek_v3 templates with <|function_call|>")
    func registrySelectsGigaChatProfile() throws {
        let template = "{%- if true -%}<|function_call|>{%- endif -%}"
        let profile = try #require(
            ModelProfileRegistry.profile(forModelType: "deepseek_v3", chatTemplate: template) as? GigaChatProfile
        )
        #expect(profile.name == "gigachat")
        #expect(profile.textToolCallStyle == .gigaChat)
        #expect(ModelProfileRegistry.profile(forModelType: "deepseek_v3", chatTemplate: "{{ messages }}") is GenericProfile)
    }

    @Test("GigaChatToolCallScanner strips <|function_call|> across chunk splits when parser emits .toolCall")
    func generationRelayStripsMarkerOnParsedToolCall() throws {
        let profile = GigaChatProfile()
        let request = GenerationRequest(prompt: "weather", tools: [ToolDefinition(name: "get_weather")])
        var relay = GenerationRelay(GenerationRelay.Setup(
            request: request,
            textToolCallStyle: profile.textToolCallStyle,
            stopStrings: profile.stopStrings
        ))
        let call = ToolCall(function: .init(name: "get_weather", arguments: ["city": .string("Москва")]))
        let script: [Generation] = [
            .chunk("<|func"),
            .chunk("tion_call|>"),
            .chunk("\n"),
            .toolCall(call),
        ]
        var chunks: [StreamChunk] = []
        for item in script {
            let step = relay.step(item)
            chunks += step.chunks
            if step.stops { break }
        }
        chunks += relay.finish()
        let emittedText = chunks.compactMap { chunk -> String? in
            if case .text(let text) = chunk { return text }
            return nil
        }.joined()
        let emittedCalls = chunks.compactMap { chunk -> ToolCallOutput? in
            if case .toolCall(let emitted) = chunk { return emitted }
            return nil
        }
        #expect(emittedText.isEmpty)
        #expect(emittedCalls.count == 1)
        #expect(emittedCalls[0].name == "get_weather")
        #expect(emittedCalls[0].arguments.contains("Москва"))
    }

    @Test("GigaChatToolCallScanner parses raw <|function_call|>{...} payload when emitted as plain chunks")
    func scannerParsesInlineJSONPayloadAndPreservesSurroundingText() throws {
        var scanner = GigaChatToolCallScanner()
        var chunks: [StreamChunk] = []
        for piece in ["Проверяю ", "<|function", "_call|> ", "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Москва\"}}", " готово"] {
            chunks += scanner.feed(piece)
        }
        chunks += scanner.finish()
        let text = chunks.compactMap { chunk -> String? in
            if case .text(let value) = chunk { return value }
            return nil
        }.joined()
        let calls = chunks.compactMap { chunk -> ToolCallOutput? in
            if case .toolCall(let value) = chunk { return value }
            return nil
        }
        #expect(text == "Проверяю  готово")
        #expect(calls.count == 1)
        #expect(calls[0].name == "get_weather")
        #expect(calls[0].arguments == #"{"city":"Москва"}"#)
    }
}
