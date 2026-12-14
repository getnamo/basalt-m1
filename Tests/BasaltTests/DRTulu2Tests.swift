import Foundation
import Hub
import Jinja
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM
import Testing
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltFoundationModels
@testable import BasaltInference

@Suite("DR-Tulu2 Deep Research support: XML tool/answer/output parser, Qwen3.5 config quirks, hybrid prefix cache, 150-step loop, and catalog (#1079)", .serialized)
struct DRTulu2Tests {
    static let drTulu2ChatTemplate = """
    {%- if tools and tools is iterable and tools is not mapping %}
        {{- '<|im_start|>system\n# Tools\n<tools>' }}
        {%- for tool in tools %}
            {{- '\n' + (tool | tojson) }}
        {%- endfor %}
        {{- '\n</tools>\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>' }}
        {%- if messages[0].role == 'system' %}
            {{- '\n\n' + messages[0].content }}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- endif %}
    {%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
    {%- for message in messages[::-1] %}
        {%- set index = (messages|length - 1) - loop.index0 %}
        {%- if ns.multi_step_tool and message.role == "user" %}
            {%- set content = message.content|trim %}
            {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}
                {%- set ns.multi_step_tool = false %}
                {%- set ns.last_query_index = index %}
            {%- endif %}
        {%- endif %}
    {%- endfor %}
    {%- for message in messages %}
        {%- if message.role == "user" %}
            {{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}
        {%- elif message.role == "assistant" %}
            {%- set reasoning_content = '' %}
            {%- set content = message.content %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\n') %}
            {%- endif %}
            {%- if loop.index0 > ns.last_query_index %}
                {{- '<|im_start|>assistant\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
            {%- else %}
                {{- '<|im_start|>assistant\n' + content }}
            {%- endif %}
            {%- if message.tool_calls %}
                {%- for tool_call in message.tool_calls %}
                    {%- if tool_call.function is defined %}{%- set tool_call = tool_call.function %}{%- endif %}
                    {{- '<tool_call>\n<function=' + tool_call.name + '>\n' }}
                    {%- for args_name, args_value in tool_call.arguments|items %}
                        {{- '<parameter=' + args_name + '>\n' }}
                        {{- args_value | string }}
                        {{- '\n</parameter>\n' }}
                    {%- endfor %}
                    {{- '</function>\n</tool_call>' }}
                {%- endfor %}
            {%- endif %}
            {{- '<|im_end|>\n' }}
        {%- elif message.role == "tool" %}
            {%- if loop.previtem and loop.previtem.role != "tool" %}
                {{- '<|im_start|>user' }}
            {%- endif %}
            {{- '\n<tool_response>\n' + message.content + '\n</tool_response>' }}
            {%- if loop.last or loop.nextitem.role != "tool" %}
                {{- '<|im_end|>\n' }}
            {%- endif %}
        {%- endif %}
    {%- endfor %}
    {%- if add_generation_prompt %}
        {{- '<|im_start|>assistant\n' }}
        {%- if enable_thinking is defined and enable_thinking is false %}
            {{- '<think>\n\n</think>\n\n' }}
        {%- else %}
            {{- '<think>\n' }}
        {%- endif %}
    {%- endif %}
    """

    @Test("ModelProfileRegistry resolves DR-Tulu2 model types, template markers, and checkpoint directory names while preserving generic Qwen3.5")
    func profileRegistryDetection() throws {
        for modelType in ["dr_tulu", "dr-tulu", "dr_tulu2", "dr-tulu2"] {
            let profile = ModelProfileRegistry.profile(forModelType: modelType)
            #expect(profile is DRTuluProfile)
            #expect(profile.name == "dr_tulu")
            #expect(profile.textToolCallStyle == .drTulu)
            #expect(profile.stopStrings == ["<tool_output>"])
            #expect(profile.defaultMaxTokens == 32_768)
            #expect(profile.defaultMinP == nil)
            #expect(profile.writesToolCallsAsText)
            #expect(profile.thinkingMarkers.open == ["<think>"])
            #expect(profile.thinkingMarkers.close == ["</think>"])
            #expect(profile.templateContext(for: .disabled)["enable_thinking"] as? Bool == false)
            #expect(profile.templateContext(for: .effort("low"))["reasoning_effort"] as? String == "low")
        }

        let xmlTemplate = "Use <call_tool name=\"google_search\">query</call_tool> and wait for <tool_output>."
        #expect(ModelProfileRegistry.profile(forModelType: "qwen3_5", chatTemplate: xmlTemplate) is DRTuluProfile)
        #expect(ModelProfileRegistry.profile(forModelType: "custom_arch", chatTemplate: xmlTemplate) is DRTuluProfile)
        #expect(ModelProfileRegistry.profile(forModelType: "qwen3_5") is QwenProfile)

        let dir = FileManager.default.temporaryDirectory.appending(component: "models--allenai--DR-Tulu2-4B-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(#"{"model_type": "qwen3_5"}"#.utf8).write(to: dir.appending(component: "config.json"))
        #expect(ModelProfileRegistry.profile(forModelAt: dir.path) is DRTuluProfile)
    }

    @Test("DRTuluToolCallScanner streams 1-char, 3-char, and 7-char chunks into tool calls, unwrapped answers, and suppressed tool outputs")
    func streamingScannerHandlesChunkSplitsAndEdgeCases() throws {
        let payload = """
            Intro <call_tool name="google_search" num_results="10" filter="a&gt;b">quantum &amp; error</call_tool> \
            <call_tool name='ping'/> \
            <call_tool name="json_search">{"query": "basalt", "limit": 5}</call_tool> \
            <call_tool_helper>ignored</call_tool_helper> \
            <tool_output>hallucinated output</tool_output> \
            <answer>Paris is the capital<cite id="1">source</cite>.</answer>
            """
        for chunkSize in [1, 3, 7, payload.count] {
            var scanner = TextToolCallScanner(style: .drTulu)
            var streamed: [StreamChunk] = []
            for piece in Qwen3NextTools.pieces(payload, size: chunkSize) {
                streamed += scanner?.feed(piece) ?? []
            }
            streamed += scanner?.finish() ?? []

            let calls = streamed.compactMap { chunk -> ToolCallOutput? in
                if case .toolCall(let call) = chunk { return call }
                return nil
            }
            let text = streamed.compactMap { chunk -> String? in
                if case .text(let value) = chunk { return value }
                return nil
            }.joined()

            #expect(calls.count == 3, "chunkSize=\(chunkSize)")
            #expect(calls[0].name == "google_search")
            #expect(calls[0].arguments == #"{"filter":"a>b","input":"quantum & error","num_results":"10"}"#)
            #expect(calls[1].name == "ping")
            #expect(calls[1].arguments == "{}")
            #expect(calls[2].name == "json_search")
            #expect(calls[2].arguments == #"{"limit":5,"query":"basalt"}"#)
            #expect(!text.contains("<answer>"))
            #expect(!text.contains("</answer>"))
            #expect(!text.contains("hallucinated output"))
            #expect(text.contains("<call_tool_helper>ignored</call_tool_helper>"))
            #expect(text.contains(#"Paris is the capital<cite id="1">source</cite>."#))
        }
    }

    @Test("DRTuluToolCallScanner preserves malformed or truncated call_tool tags as text and DRTuluXMLParser splits all transcript tags")
    func malformedAndTranscriptParsing() throws {
        var scanner = DRTuluToolCallScanner()
        var chunks = scanner.feed(#"<call_tool>missing name</call_tool> <call_tool name="">empty</call_tool> <call_tool name="partial">cut"#)
        chunks += scanner.finish()
        #expect(Self.toolCalls(in: chunks).isEmpty)
        #expect(Self.joinedText(in: chunks) == #"<call_tool>missing name</call_tool> <call_tool name="">empty</call_tool> <call_tool name="partial">cut"#)

        let transcript = "<think>step 1</think><call_tool name=\"browse\">https://allenai.org</call_tool><tool_output>ok</tool_output><answer>done</answer> tail"
        let segments = DRTuluXMLParser.parseTranscript(transcript)
        #expect(segments.count == 5)
        #expect(segments[0] == .reasoning("step 1"))
        if case .toolCall(let parsedCall) = segments[1] {
            #expect(parsedCall.name == "browse")
            #expect(parsedCall.arguments == #"{"input":"https://allenai.org"}"#)
        } else {
            Issue.record("Expected .toolCall at segment 1")
        }
        #expect(segments[2] == .toolOutput("ok"))
        #expect(segments[3] == .answer("done"))
        #expect(segments[4] == .text(" tail"))
    }

    @Test("GenerationRelay with DRTuluProfile routes thinking, emits call_tool, unwraps answer, and stops on <tool_output>")
    func generationRelayStopsOnToolOutputAndSplitsThinking() throws {
        let profile = DRTuluProfile()
        let request = GenerationRequest(
            prompt: "Research Basalt",
            tools: [ToolDefinition(name: "google_search"), ToolDefinition(name: "browse")]
        )
        var relay = GenerationRelay(GenerationRelay.Setup(
            request: request,
            textToolCallStyle: profile.textToolCallStyle,
            stopStrings: profile.stopStrings
        ))
        let script: [Generation] = [
            .chunk("<think>Consider </answer> inside thought.</think>\n"),
            .chunk("<call_tool name=\"google_search\">basalt"),
            .chunk(" mlx</call_tool>\n<tool_"),
            .chunk("output>should never appear"),
        ]
        var emitted: [StreamChunk] = []
        for item in script {
            let step = relay.step(item)
            emitted += step.chunks
            if step.stops { break }
        }
        emitted += relay.finish()
        let reasoning = Self.joinedReasoning(in: emitted)
        let calls = Self.toolCalls(in: emitted)
        let text = Self.joinedText(in: emitted)
        #expect(reasoning == "Consider </answer> inside thought.")
        #expect(calls.count == 1)
        #expect(calls[0].name == "google_search")
        #expect(calls[0].arguments == #"{"input":"basalt mlx"}"#)
        #expect(!text.contains("should never appear"))
        #expect(!text.contains("<tool_output>"))
        let response = relay.response(
            generationTime: 0.1,
            timeToFirstToken: 0.01,
            memory: GenerationResponse.MemoryUsage(peakBytes: 0, activeBytes: 0, cacheBytes: 0),
            reasoningTokens: nil,
            forcedTokens: nil,
            modelModified: false
        )
        #expect(response.finishReason == .stop)
    }

    static func joinedText(in chunks: [StreamChunk]) -> String {
        chunks.compactMap { chunk in
            guard case .text(let value) = chunk else { return nil }
            return value
        }.joined()
    }

    static func joinedReasoning(in chunks: [StreamChunk]) -> String {
        chunks.compactMap { chunk in
            guard case .reasoning(let value) = chunk else { return nil }
            return value
        }.joined()
    }

    static func toolCalls(in chunks: [StreamChunk]) -> [ToolCallOutput] {
        chunks.compactMap { chunk in
            guard case .toolCall(let value) = chunk else { return nil }
            return value
        }
    }
}

@Suite("DR-Tulu2 runtime integration: Qwen3.5 config quirks, hybrid prefix cache, 150-step loop, and catalog (#1079)", .serialized)
struct DRTulu2RuntimeTests {
    @Test("DR-Tulu2-4B Jinja chat template preserves prior <think> spans across multi-step <tool_response> cycles and supports enable_thinking=false")
    func drTulu2JinjaTemplateRendersThinkingAcrossToolCycles() throws {
        let messages: [Value] = [
            ["role": "system", "content": "You are a deep research agent."],
            ["role": "user", "content": "First question"],
            ["role": "assistant", "content": "<think>\nOld thought\n</think>\n\nOld answer"],
            ["role": "user", "content": "Latest question"],
            [
                "role": "assistant",
                "content": "<think>\nStep 1 reasoning\n</think>\n\n",
                "tool_calls": [[
                    "function": [
                        "name": "search",
                        "arguments": ["query": "DR Tulu 2"],
                    ],
                ]],
            ],
            ["role": "tool", "content": "Paper found"],
        ]
        let renderedThinkingOn = try ChatTemplateFidelityTests.rendered(
            DRTulu2Tests.drTulu2ChatTemplate,
            ["messages": .array(messages), "add_generation_prompt": .boolean(true), "enable_thinking": .boolean(true)]
        )
        #expect(!renderedThinkingOn.contains("Old thought"))
        #expect(renderedThinkingOn.contains("<think>\nStep 1 reasoning\n</think>"))
        #expect(renderedThinkingOn.contains("<tool_call>\n<function=search>\n<parameter=query>\nDR Tulu 2\n</parameter>\n</function>\n</tool_call>"))
        #expect(renderedThinkingOn.contains("<tool_response>\nPaper found\n</tool_response>"))
        #expect(renderedThinkingOn.hasSuffix("<|im_start|>assistant\n<think>\n"))

        let renderedThinkingOff = try ChatTemplateFidelityTests.rendered(
            DRTulu2Tests.drTulu2ChatTemplate,
            ["messages": .array(messages), "add_generation_prompt": .boolean(true), "enable_thinking": .boolean(false)]
        )
        #expect(renderedThinkingOff.hasSuffix("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
    }

    static let drTulu2QuirkConfigJSON = """
        {"model_type": "qwen3_5",
         "use_cache": false,
         "text_config": {
           "model_type": "qwen3_5_text",
           "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
           "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
           "linear_num_value_heads": 4, "linear_num_key_heads": 2,
           "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
           "full_attention_interval": 4, "rms_norm_eps": 1e-6, "vocab_size": 256,
           "partial_rotary_factor": 0.25, "tie_word_embeddings": true,
           "use_cache": false, "mtp_num_hidden_layers": 1
         },
         "vision_config": {
           "model_type": "qwen3_5", "depth": 1, "hidden_size": 16, "intermediate_size": 32,
           "out_hidden_size": 64, "num_heads": 2, "patch_size": 2, "spatial_merge_size": 2,
           "temporal_patch_size": 2, "num_position_embeddings": 16
         }}
        """

    @Test("Qwen3.5 VLM/text config with use_cache=false and mtp_num_hidden_layers=1 without mtp.* weights loads, ignores missing MTP cleanly, and reuses hybrid prefix cache")
    func tinyQwen35WithDRTulu2QuirksLoadsCachesAndReusesPrefix() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "dr-tulu2-quirks-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(Self.drTulu2QuirkConfigJSON.utf8).write(to: dir.appending(component: "config.json"))
        let decodedConfig = try JSONDecoder.json5().decode(MLXVLM.Qwen35Configuration.self, from: Data(Self.drTulu2QuirkConfigJSON.utf8))
        #expect(decodedConfig.textConfiguration.mtpNumHiddenLayers == 1)
        #expect(decodedConfig.textConfiguration.tieWordEmbeddings)
        #expect(ModelCapabilities.of(modelType: "qwen3_5")?.allows(.promptCacheReuse) == true)

        let vlm = withRandomState(MLXRandom.RandomState(seed: 1079)) { MLXVLM.Qwen35(decodedConfig) }
        #expect(vlm.sanitize(weights: ["lm_head.weight": MLXArray.zeros([256, 64])]).isEmpty)
        eval(vlm)
        #expect(try MTPSidecar.loadWithSource(directory: dir, target: vlm) == nil)
        #expect(PromptCache(try TinyModel.make(.qwen35).newCache(parameters: nil)).isHybrid)

        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 24))
        await engine.attach(
            ModelContainer(context: ModelContext(
                configuration: ModelConfiguration(id: DRTuluProfile.modelId),
                model: vlm,
                processor: ByteInputProcessor(),
                tokenizer: ByteTokenizer()
            )),
            profile: DRTuluProfile()
        )
        func greedyRequest(_ prompt: String, messages: [ChatMessageInput]? = nil, cacheKey: String? = nil) -> GenerationRequest {
            var req = GenerationRequest(prompt: prompt, maxTokens: 12, temperature: 0, messages: messages)
            req.seed = 7
            return req.withCacheKey(cacheKey)
        }
        let first = try await engine.generate(request: greedyRequest("Search step", cacheKey: "dr-tulu2-loop"))
        let followUpMessages = [
            ChatMessageInput(role: .user, text: "Search step"),
            ChatMessageInput(role: .assistant, text: first.generatedText),
            ChatMessageInput(role: .user, text: "<tool_response>\nresult\n</tool_response>"),
        ]
        let second = try await engine.generate(
            request: greedyRequest("Tool response step", messages: followUpMessages, cacheKey: "dr-tulu2-loop")
        )
        let uncachedSecond = try await engine.generate(
            request: greedyRequest("Tool response step", messages: followUpMessages)
        )
        #expect(second.cachedPromptTokens > 0)
        #expect(second.generatedText == uncachedSecond.generatedText)
    }

    @Test("MLXInferenceEngine applies thinkingBudget and reasoningLoopGuard for DRTuluProfile")
    func thinkingBudgetAndLoopGuardWorkWithDRTuluProfile() throws {
        let tokenizer = ThinkTokenizer()
        let base = GenerationComponents()
        let guarded = MLXInferenceEngine.applyingReasoningLoopGuard(
            threshold: 0.25,
            to: base,
            reasoning: QwenReasoningProtocol.tagged,
            tokenizer: tokenizer,
            profile: DRTuluProfile()
        )
        #expect(guarded.logitProcessorFactory != nil)
        var budgeted = GenerationRequest(prompt: "Research", maxTokens: 4096)
        budgeted.thinkingBudget = 1024
        let closing = MLXInferenceEngine.budgetClosing(
            budgeted,
            profile: DRTuluProfile(),
            reasoning: QwenReasoningProtocol.tagged
        )
        #expect(closing != nil)
    }

    @Test("ToolLoopBudget.deepResearch executes 150 tool rounds followed by a final no-tools synthesis turn")
    func deepResearch150StepToolLoop() async throws {
        var replies: [[ChatDelta]] = (0 ..< 150).map { step in
            [
                .text(#"<call_tool name="search">query_\#(step)</call_tool>"#),
                .finish("tool_calls"),
            ]
        }
        replies.append([
            .text("<answer>Synthesized 150-step report.</answer>"),
            .finish("stop"),
        ])
        let recorder = MockTransportRecorder(replies: replies)
        let provider = BasaltFoundationModelProvider(
            modelID: DRTuluProfile.modelId,
            transport: BasaltFoundationModelsTests.mockTransport(recorder: recorder)
        )
        let searchTool = ToolDefinition(name: "search", description: "Search corpus")
        actor Counter {
            var count = 0
            func next() -> Int { count += 1; return count }
        }
        let counter = Counter()
        let response = try await provider.executeToolLoop(
            messages: [ChatMessageInput(role: .user, text: "Run deep research")],
            tools: [searchTool],
            budget: .deepResearch
        ) { call in
            let index = await counter.next()
            #expect(call.name == "search")
            return "doc_\(index)"
        }
        #expect(await counter.count == 150)
        #expect(response.text == "<answer>Synthesized 150-step report.</answer>")
        let recorded = await recorder.requests
        #expect(recorded.count == 151)
        #expect(recorded.last?.toolChoice == ToolChoice(callsDisabled: true))
    }

    @Test("ToolLoopBudget enforces maxToolCalls across multi-call turns while keeping every tool_call_id paired")
    func toolLoopBudgetCapsOverflowCalls() async throws {
        let searchTool = ToolDefinition(name: "search", description: "Search corpus")
        let overflowRecorder = MockTransportRecorder(replies: [
            [
                .toolCall(ToolCallOutput(id: "c1", name: "search", arguments: #"{"input":"a"}"#)),
                .toolCall(ToolCallOutput(id: "c2", name: "search", arguments: #"{"input":"b"}"#)),
                .finish("tool_calls"),
            ],
            [
                .text("Capped answer"),
                .finish("stop"),
            ],
        ])
        let overflowProvider = BasaltFoundationModelProvider(
            modelID: DRTuluProfile.modelId,
            transport: BasaltFoundationModelsTests.mockTransport(recorder: overflowRecorder)
        )
        let capped = try await overflowProvider.executeToolLoop(
            messages: [ChatMessageInput(role: .user, text: "Test cap")],
            tools: [searchTool],
            budget: BasaltFoundationModelProvider.ToolLoopBudget(maxRounds: 4, maxToolCalls: 1)
        ) { _ in "ok" }
        #expect(capped.text == "Capped answer")
        let overflowRequests = await overflowRecorder.requests
        #expect(overflowRequests.count == 2)
        let toolMessages = overflowRequests[1].messages.filter { $0.role == .tool }
        #expect(toolMessages.count == 2)
        #expect(toolMessages[0].text == "ok")
        #expect(toolMessages[1].text.contains("budget"))
    }

    @Test("ModelDatabase registers allenai/DR-Tulu2-4B and Compose resolves both Deep Research profiles with MCP enabled")
    func modelDatabaseAndComposeProfiles() throws {
        let model = try #require(ModelDatabase.find(id: DRTuluProfile.modelId))
        #expect(model.family == .qwen)
        #expect(model.task == .chat)
        #expect(model.modality == .text)
        #expect(model.ramMB == 9100)
        #expect(model.contextWindow == 131_072)
        #expect(model.totalParameters == 4.0)
        #expect(model.activeParameters == 4.0)

        for id in ["16gb-deep-research-dr-tulu2", "24gb-deep-research-dr-tulu2"] {
            let profile = try #require(ComposeProfileCatalog.resolve(id: id))
            #expect(profile.primaryModel == DRTuluProfile.modelId)
            #expect(profile.archetype == .ragKnowledge)
            let spec = try ComposeFile.load(id)
            #expect(spec.issues.isEmpty, "Profile \(id) had issues: \(spec.issues)")
            #expect(spec.local("researcher") == DRTuluProfile.modelId)
            #expect(spec.answer == "researcher")
            #expect(spec.mcp.enabled)
            #expect(spec.mcp.rest)
            #expect(spec.experimental.adaptiveThinkingBudget)
        }
    }
}
