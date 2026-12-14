import Foundation
import Jinja
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("DeepSeek-MoE v1 (deepseek, the GigaChat-20B-A3B architecture) on the tiny fixture: grouped-query attention with RoPE, a dense first layer, softmax top-k routing without renormalisation, one shared expert; cached decode, prefix reuse on the engine and streamed experts agree with the full forward (#896)", .serialized)
struct DeepseekV1Tests {
    static let tokens: [Int32] = [5, 19, 42, 7, 88, 13, 64, 21, 9, 31, 200, 3, 3, 150, 77, 12, 44, 101, 6, 250]
    static let tolerance: Float = 1e-3

    static func model() throws -> DeepseekV1Model {
        try #require(try TinyModel.make(.deepseekV1) as? DeepseekV1Model)
    }

    static func shapes(_ model: DeepseekV1Model) -> [String: [Int]] {
        Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
    }

    static func expectFullForward(_ model: DeepseekV1Model, cuts: [Int]) throws {
        let full = model(MLXArray(tokens)[.newAxis], cache: nil).asType(.float32)
        let cache = try model.newCache(parameters: nil)
        let bounds = [0] + cuts + [tokens.count]
        let cached = concatenated(zip(bounds, bounds.dropFirst()).map { start, end in
            model(MLXArray(Array(tokens[start ..< end]))[.newAxis], cache: cache).asType(.float32)
        }, axis: 1)
        let full32 = full.asType(.float32)
        let cached32 = cached.asType(.float32)
        let gap = (abs(cached32 - full32) / maximum(abs(full32), MLXArray(Float(1)))).max().item(Float.self)
        #expect(cached.shape == [1, tokens.count, 256])
        #expect(gap <= tolerance, "max relative logit gap \(gap) with cuts \(cuts)")
        #expect(argMax(cached, axis: -1).asArray(Int32.self) == argMax(full, axis: -1).asArray(Int32.self), "cuts \(cuts)")
    }

    static func engine(promptCacheBytes: Int) async throws -> MLXInferenceEngine {
        let capabilities = try #require(ModelCapabilities.of(modelType: "deepseek"))
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: promptCacheBytes))
        await engine.record(.loadStarted(path: "tiny-deepseekV1"))
        await engine.attach(try TinyModel.container(.deepseekV1), facts: ModelFacts(capabilities: capabilities), epoch: engine.modelEpoch)
        return engine
    }

    @Test("The fixture builds as the fork's DeepseekV1Model under the GigaChat pack's tensor names: 4 query heads over 2 KV heads of 16 dims, one dense layer then two MoE layers with a 4-expert router at mlp.gate, stacked experts at mlp.switch_mlp and one shared expert at mlp.shared_experts, an untied head and a stock KV cache per layer")
    func fixtureLoads() throws {
        let model = try Self.model()
        let shapes = Self.shapes(model)
        let caches = try model.newCache(parameters: nil)
        #expect(caches.count == 3 && caches.allSatisfy { type(of: $0) == KVCacheSimple.self })
        #expect(shapes["model.layers.0.self_attn.q_proj.weight"] == [64, 64])
        #expect(shapes["model.layers.0.self_attn.k_proj.weight"] == [32, 64])
        #expect(shapes["model.layers.0.self_attn.v_proj.weight"] == [32, 64])
        #expect(shapes["model.layers.0.self_attn.o_proj.weight"] == [64, 64])
        #expect(shapes["model.layers.0.mlp.gate_proj.weight"] == [128, 64])
        #expect(shapes["model.layers.0.mlp.switch_mlp.gate_proj.weight"] == nil)
        #expect(shapes["lm_head.weight"] == [256, 64])
        for layer in [1, 2] {
            #expect(shapes["model.layers.\(layer).mlp.gate.weight"] == [4, 64])
            #expect(shapes["model.layers.\(layer).mlp.switch_mlp.gate_proj.weight"] == [4, 32, 64])
            #expect(shapes["model.layers.\(layer).mlp.switch_mlp.down_proj.weight"] == [4, 64, 32])
            #expect(shapes["model.layers.\(layer).mlp.shared_experts.up_proj.weight"] == [32, 64])
            #expect(shapes["model.layers.\(layer).mlp.gate_proj.weight"] == nil)
        }
        let router = model.parameters().flattened().filter { $0.0.hasSuffix(".mlp.gate.weight") }
        #expect(router.count == 2 && router.allSatisfy { abs($0.1).max().item(Float.self) > 0 })
    }

    @Test("The stacked MLX pack layout passes sanitize unchanged, and the Hugging Face layout with one tensor per expert and rotary inv_freq buffers is stacked back to the same switch_mlp tensors")
    func sanitizeAcceptsBothLayouts() throws {
        let model = try Self.model()
        let stacked = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        #expect(Set(model.sanitize(weights: stacked).keys) == Set(stacked.keys))
        var perExpert = stacked
        perExpert["model.layers.0.self_attn.rotary_emb.inv_freq"] = MLXArray.zeros([8])
        for layer in [1, 2] {
            for name in ["gate_proj", "up_proj", "down_proj"] {
                let removed = perExpert.removeValue(forKey: "model.layers.\(layer).mlp.switch_mlp.\(name).weight")
                let tensor = try #require(removed)
                for expert in 0 ..< 4 { perExpert["model.layers.\(layer).mlp.experts.\(expert).\(name).weight"] = tensor[expert] }
            }
        }
        let sanitized = model.sanitize(weights: perExpert)
        #expect(Set(sanitized.keys) == Set(stacked.keys))
        let key = "model.layers.2.mlp.switch_mlp.down_proj.weight"
        let restored = try #require(sanitized[key])
        let original = try #require(stacked[key])
        #expect(MLX.arrayEqual(restored, original).item(Bool.self))
    }

    @Test("A prefill of n − k tokens followed by k single-token steps through the caches gives the logits of one full forward over n tokens within 1e-3 and the same greedy token at every position",
          arguments: [1, 4, 12])
    func cachedDecodeMatchesFullForward(steps: Int) throws {
        let first = Self.tokens.count - steps
        try Self.expectFullForward(try Self.model(), cuts: Array(first ..< Self.tokens.count))
    }

    @Test("A prefill cut into chunks at one, two or four points gives the logits of one pass within 1e-3 and the same greedy tokens",
          arguments: [[10], [3, 11], [1, 7, 8, 19]])
    func chunkedPrefillMatchesOnePass(cuts: [Int]) throws {
        try Self.expectFullForward(try Self.model(), cuts: cuts)
    }

    @Test("On the engine, with the capabilities the table gives model_type deepseek, a second turn that extends the first prefills only the appended tokens and generates what a fresh engine without a cache generates")
    func engineReusesThePrefix() async throws {
        let engine = try await Self.engine(promptCacheBytes: 1 << 30)
        let fresh = try await Self.engine(promptCacheBytes: 0)
        let first = try await engine.generate(request: greedy(Conversation.firstTurn, key: "ns"))
        let second = try await engine.generate(request: greedy(Conversation.afterToolCall, key: "ns"))
        let cold = try await fresh.generate(request: greedy(Conversation.afterToolCall, key: nil))
        #expect(first.cachedPromptTokens == 0)
        #expect(second.cachedPromptTokens == TinyModel.tokens(Conversation.firstTurn).count - 1)
        #expect(second.promptTokens == cold.promptTokens)
        #expect(cold.cachedPromptTokens == 0)
        #expect(!second.generatedText.isEmpty)
        #expect(second.generatedText == cold.generatedText)
        #expect(await engine.checkInvariants(idle: true) == [])
    }

    @Test("With the routed experts of both MoE layers streamed from the fixture's safetensors, logits are bitwise equal to the resident model and 16 greedy tokens identical with a cache that holds every expert, half of them, or none beyond the current call",
          arguments: [false, true])
    func streamedExpertsMatchResident(quantized: Bool) async throws {
        let source = try ExpertStreamingParityTests.source("deepseek")
        let directory = quantized ? try await ExpertStreamingParityTests.quantized(source) : source
        defer { ExpertStreamingParityTests.removeGenerated(source, directory) }
        let resident = try await ExpertStreamingParityTests.outputs(try await loadModelContainer(from: directory, using: ByteTokenizerLoader()))
        let full = try await ExpertStreamingParityTests.streamed(directory, cache: ByteCount(1 << 30))
        let total = try #require(await full.perform { ExpertStreamingLoader.store(in: $0.model)?.expertBytes })
        let quantizedLayouts = await full.perform { ExpertStreamingLoader.store(in: $0.model)?.layouts.map { $0.quantization != nil } }
        #expect(quantizedLayouts == Array(repeating: quantized, count: 6))
        for cache in [ByteCount(1 << 30), total / 2, ByteCount(1)] {
            let container = cache == ByteCount(1 << 30) ? full : try await ExpertStreamingParityTests.streamed(directory, cache: cache)
            let streamed = try await ExpertStreamingParityTests.outputs(container)
            #expect(streamed.tokens == resident.tokens, "quantized \(quantized) cache \(cache)")
            #expect(streamed.logits == resident.logits, "quantized \(quantized) cache \(cache)")
            let stats = try #require(await container.perform { ExpertStreamingLoader.store(in: $0.model)?.stats })
            #expect(stats.misses > 0)
            #expect(cache != ByteCount(1) || stats.hits == 0)
        }
    }

    @Test("The fit analyzer counts the pack's switch_mlp tensors as streamable experts and keeps the router, the shared experts and the dense first layer resident")
    func expertKeysForFit() {
        for name in ["gate_proj", "up_proj", "down_proj"] {
            for suffix in ["weight", "scales", "biases"] {
                #expect(ModelFitAnalyzer.isStackedExpertKey("model.layers.5.mlp.switch_mlp.\(name).\(suffix)"))
                #expect(!ModelFitAnalyzer.isStackedExpertKey("model.layers.5.mlp.shared_experts.\(name).\(suffix)"))
                #expect(!ModelFitAnalyzer.isStackedExpertKey("model.layers.0.mlp.\(name).\(suffix)"))
            }
        }
        #expect(!ModelFitAnalyzer.isStackedExpertKey("model.layers.5.mlp.gate.weight"))
    }

    static let gigaChatTemplate = #"""
        {% if messages[0]['role'] == 'system' -%}
            {%- set loop_messages = messages[1:] -%}
            {%- set system_message = bos_token + messages[0]['content'] + additional_special_tokens[1] -%}
        {%- else -%}
            {%- set loop_messages = messages -%}
            {%- set system_message = bos_token + '' -%}
        {%- endif -%}
        {%- for message in loop_messages %}
            {% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}
                {{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}
            {% endif %}

            {%- if loop.index0 == 0 -%}
                {{ system_message -}}
            {%- endif -%}
            {%- if message['role'] == 'user' -%}
                {{ message['role'] + additional_special_tokens[0] + message['content'] + additional_special_tokens[1] -}}
                {{ 'available functions' + additional_special_tokens[0] + additional_special_tokens[2] + additional_special_tokens[3]  + additional_special_tokens[1] -}}
            {%- endif -%}
            {%- if message['role'] == 'assistant' -%}
                {{ message['role'] + additional_special_tokens[0] + message['content'] + additional_special_tokens[1] -}}
            {%- endif -%}
            {%- if loop.last and add_generation_prompt -%}
                {{ 'assistant' + additional_special_tokens[0] -}}
            {%- endif -%}
        {%- endfor %}
        """#

    @Test("The GigaChat-20B-A3B chat template renders as Python Jinja2 renders it: the system text after <s>, each user turn followed by an empty available-functions block, <|message_sep|> closing every turn; the generic profile applies and the guard neutralises <s> and the role tokens but not the bare [ and ] special tokens")
    func gigaChatTemplate() throws {
        let specials = ["<|role_sep|>", "<|message_sep|>", "[", "]", "<|role_sep|>", "<|message_sep|>", "[", "]"]
        let messages: [[String: String]] = [
            ["role": "system", "content": "Be brief."], ["role": "user", "content": "Hi"],
            ["role": "assistant", "content": "Hello"], ["role": "user", "content": "Bye"],
        ]
        let context: [String: Value] = [
            "messages": try Value(any: messages), "add_generation_prompt": .boolean(true),
            "bos_token": .string("<s>"), "additional_special_tokens": try Value(any: specials),
        ]
        let rendered = try ChatTemplateFidelityTests.rendered(Self.gigaChatTemplate, context)
        #expect(rendered == "<s>Be brief.<|message_sep|>user<|role_sep|>Hi<|message_sep|>available functions<|role_sep|>[]<|message_sep|>"
            + "assistant<|role_sep|>Hello<|message_sep|>user<|role_sep|>Bye<|message_sep|>available functions<|role_sep|>[]<|message_sep|>assistant<|role_sep|>")
        #expect(ModelProfileRegistry.profile(forModelType: "deepseek", chatTemplate: Self.gigaChatTemplate) is GenericProfile)
        #expect(ControlTokenGuard(tokens: ["<s>", "<|role_sep|>", "<|message_sep|>", "[", "]"]).tokens.sorted() == ["<s>", "<|message_sep|>", "<|role_sep|>"])
    }
}
