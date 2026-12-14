import Foundation
import Jinja
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private struct CompletionInklingTokenizer: MLXLMCommon.Tokenizer, Sendable {
    static let messageModel = 200001
    static let text = 200004
    static let endSampling = 200006
    static let thinking = 200008
    static let endMessage = 200010
    static let toolJSON = 200049

    private let vocab: [Int: String] = [
        200001: "<|message_model|>", 200004: "<|content_text|>", 200006: "<|content_model_end_sampling|>",
        200008: "<|content_thinking|>", 200010: "<|end_message|>", 200049: "<|content_invoke_tool_json|>",
        11: "Step one. ", 12: "ping", 13: #"{"name":"ping","args":{}}"#,
        14: "search", 15: #"{"name":"search","args":{"query":"mlx","filters":{"tags":["a","b"],"limit":2}}}"#,
        16: "Done.",
    ]

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        if let exact = vocab.first(where: { $0.value == text })?.key { return [exact] }
        return text.utf8.map { Int($0 % 200) + 1 }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.compactMap { id in
            if skipSpecialTokens && id >= 200000 { return nil }
            return vocab[id] ?? UnicodeScalar(max(32, min(126, id))).map(String.init) ?? " "
        }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? { vocab.first { $0.value == token && $0.key >= 200000 }?.key }
    func convertIdToToken(_ id: Int) -> String? { vocab[id] }
    var bosToken: String? { nil }
    var eosToken: String? { "<|content_model_end_sampling|>" }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?, additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        [1, 2, 3]
    }
}

private struct CompletionScriptedTokens: TokenIteratorProtocol {
    private var tokens: IndexingIterator<[Int]>
    let maxTokens: Int? = nil
    private(set) var tokenCount = 0
    let promptPrefillTime: TimeInterval = 0.001

    init(_ tokens: [Int]) { self.tokens = tokens.makeIterator() }

    mutating func next() -> Int? {
        guard let token = tokens.next() else { return nil }
        tokenCount += 1
        return token
    }
}

@Suite("Inkling 2 P1-P3 completion: varloop/KV boundaries, decode relative-bias fast path, mixed NVFP4/MXFP8 & frame tools (#650)", .serialized)
struct Inkling2P1P3CompletionTests {
    static let promptTokens: [Int32] = (0 ..< 19).map { Int32(5 + ($0 * 31) % 240) }
    static let decodeTokens: [Int32] = [17, 200, 41, 9, 133, 61]

    static func model(threshold: Float? = nil) throws -> Inkling2Model {
        let model = try #require(try TinyModel.make(.inkling2Loop) as? Inkling2Model)
        model.model.languageModel.loopExitThreshold = threshold
        return model
    }
}

extension Inkling2P1P3CompletionTests {
    @Test("Inkling2Configuration.Loop defaults missing is_varloop to false, decodes true when set, and LoopExit.counter skips non-looped configs")
    func varloopConfigAndCounter() throws {
        let baseData = Data(TinyModel.Family.inkling2Loop.config.utf8)
        let omittedJSON = TinyModel.Family.inkling2Loop.config.replacingOccurrences(of: #", "is_varloop": false"#, with: "")
        let omitted = try JSONDecoder.json5().decode(Inkling2Configuration.self, from: Data(omittedJSON.utf8)).validated()
        #expect(omitted.loop?.isVarloop == false)

        let enabledJSON = TinyModel.Family.inkling2Loop.config.replacingOccurrences(of: #""is_varloop": false"#, with: #""is_varloop": true"#)
        let enabled = try JSONDecoder.json5().decode(Inkling2Configuration.self, from: Data(enabledJSON.utf8)).validated()
        #expect(enabled.loop?.isVarloop == true)

        let looped = try Inkling2Model(configurationData: baseData)
        #expect(LoopExit.counter(of: looped) != nil)

        var nonLoopConfig = enabled
        nonLoopConfig.loop = nil
        let plain = Inkling2Model(nonLoopConfig)
        #expect(LoopExit.counter(of: plain) == nil)
        #expect(try LoopExit.passesPerToken([5, 19], model: plain) == nil)
    }

    @Test("Inkling2WindowKVCache preserves lastKeyStart on copy, guards post-eviction trim, and resets clean on empty state")
    func windowCacheBoundaries() throws {
        let cache = Inkling2WindowKVCache(window: 4)
        for step in 0 ..< 11 {
            let k = MLXArray.ones([1, 2, 1, 4]) * Float(step)
            _ = cache.update(keys: k, values: k)
        }
        #expect(cache.firstPosition > 0 && !cache.isTrimmable && cache.isTrimmable(after: 4))
        let copied = try #require(cache.copy() as? Inkling2WindowKVCache)
        #expect(copied.offset == cache.offset && copied.firstPosition == cache.firstPosition && copied.lastKeyStart == cache.lastKeyStart)

        let beforeTrim = copied.state[0].dim(2)
        let trimmed = copied.trim(beforeTrim)
        #expect(trimmed == beforeTrim - 3 && copied.state[0].dim(2) == 3)

        copied.state = []
        #expect(copied.state.isEmpty && copied.firstPosition == 0 && copied.lastKeyStart == 0)
    }

    @Test("Compiled vs uncompiled loop-exit decode matches across early-exit thresholds and window-boundary prefix anchors",
          arguments: [Float.greatestFiniteMagnitude, 0.05])
    func compiledVsEagerLoopExitAndPrefixBoundaries(threshold: Float) throws {
        func run(eager: Bool) throws -> (logits: MLXArray, passes: Int, steps: Int, offsets: [Int]) {
            let model = try Self.model(threshold: threshold)
            let cache = try model.newCache(parameters: nil)
            (model as Module).train(eager)
            _ = model(MLXArray(Self.promptTokens)[.newAxis], cache: cache)
            let out = concatenated(Self.decodeTokens.map { model(MLXArray([$0])[.newAxis], cache: cache).asType(.float32) }, axis: 1)
            (model as Module).train(false)
            let text = model.model.languageModel
            return (out, text.exitPasses, text.exitSteps, cache.map(\.offset))
        }
        let compiled = try run(eager: false)
        let eager = try run(eager: true)
        #expect(compiled.steps == eager.steps && compiled.passes == eager.passes)
        #expect(compiled.offsets == eager.offsets)
        #expect(compiled.offsets.allSatisfy { $0 == Self.promptTokens.count + Self.decodeTokens.count })
        #expect(abs(compiled.logits - eager.logits).max().item(Float.self) <= 2e-3)
    }

    @Test("Restored prefix anchors at window boundaries (7, 8, 9, 17) match from-scratch prefill and continue cleanly with early-exit",
          arguments: [7, 8, 9, 17])
    func windowBoundaryPrefixAnchors(cut: Int) throws {
        let model = try Self.model()
        let full = Self.promptTokens + Self.decodeTokens
        let tokens = MLXArray(full)
        let prefill = GenerateParameters().prefill
        let end = full.count - 1

        let turn1 = try HybridPrefixSnapshot.prefillHead(
            tokens, into: PromptCache(try model.newCache(parameters: nil)), plan: CachedPrompt(boundary: cut), model: model, prefill: prefill)
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 26))
        tree.store("b", tokens: Array(full.prefix(cut)).map(Int.init), cache: try #require(turn1.kept))
        guard let lease = tree.lease("b", for: full.map(Int.init)) else {
            Issue.record("expected PromptCacheLease for cut=\(cut)")
            return
        }
        #expect(lease.reusedTokens == cut)
        _ = try HybridPrefixSnapshot.prefillHead(
            tokens, into: lease.cache, plan: CachedPrompt(reuse: (lease.cache, cut), boundary: end), model: model, prefill: prefill)

        let scratch = PromptCache(try model.newCache(parameters: nil))
        _ = try HybridPrefixSnapshot.prefillHead(
            tokens, into: scratch, plan: CachedPrompt(boundary: end), model: model, prefill: prefill)

        model.model.languageModel.loopExitThreshold = .greatestFiniteMagnitude
        let resumedLogits = model(MLXArray([full[end]])[.newAxis], cache: lease.cache.layers).asType(.float32)
        let expectedLogits = model(MLXArray([full[end]])[.newAxis], cache: scratch.layers).asType(.float32)
        #expect(abs(resumedLogits - expectedLogits).max().item(Float.self) <= 1e-4)
    }
}

extension Inkling2P1P3CompletionTests {
    @Test("Relative attention + per-token sink fast path matches reference (< 1e-4 fp32, < 1e-2 bf16) across window, past-extent, batched and zero-key cases",
          arguments: [
            (1, 1, 1, 0, false, false),
            (1, 1, 8, 0, false, false),
            (1, 1, 8, 5, false, false),
            (1, 1, 12, 0, true, false),
            (1, 1, 14, 9, true, false),
            (2, 1, 6, 2, false, false),
            (1, 4, 12, 4, true, false),
            (1, 1, 1, 0, false, true),
            (1, 1, 14, 0, true, true),
            (1, 4, 12, 3, false, true),
          ])
    func relativeAttentionParity(batch: Int, length: Int, keys: Int, keyStart: Int, global: Bool, bfloat: Bool) throws {
        let model = try Self.model()
        let attention = model.model.languageModel.layers[global ? 1 : 0].attention
        let dtype: DType = bfloat ? .bfloat16 : .float32
        let (q, k, v, bias, sinks) = withRandomState(MLXRandom.RandomState(seed: 6509)) {
            (
                MLXRandom.normal([batch, 4, length, 16]).asType(dtype),
                MLXRandom.normal([batch, 2, keys, 16]).asType(dtype),
                MLXRandom.normal([batch, 2, keys, 16]).asType(dtype),
                MLXRandom.normal([batch, length, 4, 8]).asType(dtype),
                MLXRandom.normal([batch, length, 4]).asType(dtype)
            )
        }
        let positions = Inkling2Positions(query: keyStart + keys - length, key: keyStart)
        let actual = attention.attend(q, k, v, bias: bias, sinks: sinks, positions: positions).asType(.float32)
        let reference = attention.attendReference(q, k, v, bias: bias, sinks: sinks, positions: positions).asType(.float32)
        eval(actual, reference)
        let limit: Float = bfloat ? 1e-2 : 1e-4
        #expect(actual.shape == reference.shape)
        #expect(abs(actual - reference).max().item(Float.self) < limit)
    }

    @Test("Zero-key edge case in sdpa returns finite zeros matching reference")
    func emptyKeysSinkPath() throws {
        let model = try Self.model()
        let attention = model.model.languageModel.layers[0].attention
        let (q, bias, sinks) = withRandomState(MLXRandom.RandomState(seed: 6510)) {
            (
                MLXRandom.normal([1, 4, 1, 16]),
                MLXRandom.normal([1, 1, 4, 8]),
                MLXRandom.normal([1, 1, 4])
            )
        }
        let k = MLXArray.zeros([1, 2, 0, 16])
        let v = MLXArray.zeros([1, 2, 0, 16])
        let positions = Inkling2Positions(query: 0, key: 0)
        let actual = attention.attend(q, k, v, bias: bias, sinks: sinks, positions: positions)
        let reference = attention.attendReference(q, k, v, bias: bias, sinks: sinks, positions: positions)
        #expect(actual.shape == reference.shape && !isNaN(actual).any().item(Bool.self))
        #expect(abs(actual - reference).max().item(Float.self) <= 1e-4)
    }
}

extension Inkling2P1P3CompletionTests {
    @Test("Mixed NVFP4 + MXFP8 expert packing, scalar in_proj global_scale, and unstacked/HF-MXFP8 sanitization load and run compiled decode")
    func mixedNVFP4AndMXFP8SanitizeAndForward() throws {
        let model = try Self.model()
        let params = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        var oq = Inkling2OQFixture.pack(params, config: model.config)

        let layer0 = "model.layers.0."
        let expertCount = model.config.experts
        let rawW13 = oq.removeValue(forKey: layer0 + "mlp.experts.w13.weight")
        let w13 = try #require(rawW13)
        let gs = MLXArray((0 ..< expertCount).map { 0.8 + 0.1 * Float($0) }, [expertCount])
        var qW13: [MLXArray] = []
        var sW13: [MLXArray] = []
        for idx in 0 ..< expertCount {
            let (qw, qs, _) = MLX.quantized(w13[idx], groupSize: 16, bits: 4, mode: .nvfp4, globalScale: gs[idx])
            qW13.append(qw)
            sW13.append(qs)
        }
        oq[layer0 + "mlp.experts.w13.weight"] = stacked(qW13)
        oq[layer0 + "mlp.experts.w13.scales"] = stacked(sW13)
        oq[layer0 + "mlp.experts.w13.global_scale"] = gs.expandedDimensions(axis: -1)

        let rawW2 = oq.removeValue(forKey: layer0 + "mlp.experts.w2.weight")
        let w2 = try #require(rawW2)
        let (qw2, sw2, _) = MLX.quantized(w2, groupSize: 32, bits: 8, mode: .mxfp8)
        for idx in 0 ..< expertCount {
            oq["\(layer0)mlp.experts.\(idx).w2.weight"] = qw2[idx]
            oq["\(layer0)mlp.experts.\(idx).w2.scales"] = sw2[idx]
        }

        let inProj = try #require(oq[layer0 + "attn.in_proj.weight"])
        let (qIn, sIn, gIn) = MLX.quantized(inProj, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: MLXArray(Float(1.25)))
        oq[layer0 + "attn.in_proj.weight"] = qIn
        oq[layer0 + "attn.in_proj.scales"] = sIn
        oq[layer0 + "attn.in_proj.global_scale"] = gIn ?? MLXArray(Float(1.25))

        let denseW = MLXArray.ones([64, 64], dtype: .uint8)
        let scaleInv = MLXArray(Array(repeating: UInt8(127), count: 64 * 2), [64, 2])
        oq["model.layers.1.attn.o_proj.weight"] = denseW
        oq["model.layers.1.attn.o_proj.weight_scale_inv"] = scaleInv

        let sanitized = model.sanitize(weights: oq)
        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        let gateUp = try #require(model.model.languageModel.layers[0].mlp.experts.gateUp as? QuantizedSwitchLinear)
        let down = try #require(model.model.languageModel.layers[0].mlp.experts.down as? QuantizedSwitchLinear)
        #expect(gateUp.mode == .nvfp4 && gateUp.globalScale?.shape == [expertCount])
        #expect(down.mode == .mxfp8 && down.globalScale == nil)
        #expect((model.model.languageModel.layers[0].attention.sinkProj as? QuantizedLinear)?.mode == .nvfp4)

        let cache = try model.newCache(parameters: nil)
        let prefill = model(MLXArray(Self.promptTokens.prefix(6))[.newAxis], cache: cache)
        let step = model(MLXArray([Int32(17)])[.newAxis], cache: cache)
        eval(prefill, step)
        #expect(!isNaN(step).any().item(Bool.self))
    }

    @Test("Inkling frame parser, repairer and reasoning tap handle empty, nested and headless frame edge cases")
    func frameToolCallParsingAndRepair() throws {
        let tokenizer = CompletionInklingTokenizer()
        let parser = ToolCallFormat.inkling.createParser()
        let emptyParsed = try #require(parser.parse(content: "<|content_invoke_tool_json|>{\"name\":\"ping\",\"args\":{}}<|end_message|>", tools: nil))
        #expect(emptyParsed.function.name == "ping" && emptyParsed.function.arguments.isEmpty)

        let nestedRaw = "<|message_model|>search<|content_invoke_tool_json|>{\"name\":\"search\",\"args\":{\"query\":\"mlx\",\"filters\":{\"tags\":[\"a\",\"b\"],\"limit\":2}}}<|end_message|>"
        let nestedParsed = try #require(parser.parse(content: nestedRaw, tools: nil))
        #expect(nestedParsed.function.name == "search")
        if case .object(let filters)? = nestedParsed.function.arguments["filters"],
           case .array(let tags)? = filters["tags"] {
            #expect(tags == [.string("a"), .string("b")])
        } else {
            Issue.record("expected nested filters object")
        }

        let repaired = try #require(ToolCallRepairer.repairToolCall(
            name: "search", callID: "call_ink_1",
            rawText: "<|content_invoke_tool_json|>{'name':'search','args':{'filters':{'tags':['a']},}}<|end_message|>",
            truncated: false, declaredTools: ["search"]))
        #expect(repaired.name == "search" && repaired.arguments.contains("\"filters\""))

        let emptyNameOnly = try #require(ToolCallRepairer.repairToolCall(
            name: "ping", callID: "call_ink_2",
            rawText: "<|content_invoke_tool_json|>{'name':'ping'}<|end_message|>",
            truncated: false, declaredTools: ["ping"]))
        #expect(emptyNameOnly.name == "ping" && emptyNameOnly.arguments == "{}")

        var reasoningTap = try #require(InklingReasoningStateMachine(tokenizer: tokenizer))
        #expect(reasoningTap.push(CompletionInklingTokenizer.thinking) == .none)
        #expect(reasoningTap.push(11) == .reasoningChunk("Step one. "))
        #expect(reasoningTap.push(CompletionInklingTokenizer.endMessage) == .none)
        #expect(reasoningTap.push(CompletionInklingTokenizer.text) == .enteredNonReasoning)
    }

    @Test("Multi-frame Inkling tool calls stream through relay and empty/nested arguments round-trip through the Jinja template")
    func multiFrameRelayAndTemplateRoundTrip() async throws {
        let tokenizer = CompletionInklingTokenizer()
        let turn = [
            CompletionInklingTokenizer.messageModel, CompletionInklingTokenizer.thinking, 11, CompletionInklingTokenizer.endMessage,
            CompletionInklingTokenizer.messageModel, 12, CompletionInklingTokenizer.toolJSON, 13, CompletionInklingTokenizer.endMessage,
            CompletionInklingTokenizer.messageModel, 14, CompletionInklingTokenizer.toolJSON, 15, CompletionInklingTokenizer.endMessage,
            CompletionInklingTokenizer.messageModel, CompletionInklingTokenizer.text, 16, CompletionInklingTokenizer.endMessage,
            CompletionInklingTokenizer.endSampling,
        ]
        let toolDefs = [
            ToolDefinition(name: "ping", description: "Ping", parametersJSON: #"{"type":"object","properties":{}}"#),
            ToolDefinition(
                name: "search", description: "Search",
                parametersJSON: #"{"type":"object","properties":{"query":{"type":"string"},"filters":{"type":"object"}},"required":["query"]}"#),
        ]
        let toolSpecs: [ToolSpec] = [
            ["type": "function", "function": ["name": "ping", "description": "Ping", "parameters": ["type": "object", "properties": [:] as [String: any Sendable]] as [String: any Sendable]] as [String: any Sendable]],
            ["type": "function", "function": ["name": "search", "description": "Search", "parameters": ["type": "object", "properties": ["query": ["type": "string"] as [String: any Sendable], "filters": ["type": "object"] as [String: any Sendable]] as [String: any Sendable], "required": ["query"]] as [String: any Sendable]] as [String: any Sendable]],
        ]
        let context = ModelContext(
            configuration: ModelConfiguration(id: "tiny-inkling2"), model: try TinyModel.make(.inkling2Loop),
            processor: ByteInputProcessor(), tokenizer: tokenizer)
        let (stream, task, prefill, box) = MLXInferenceEngine.handOffWithOnyx(
            promptTokenCount: 3, context: context, iterator: CompletionScriptedTokens(turn), tools: toolSpecs, toolCallPolicy: .init())
        let container = ModelContainer(context: context)
        let engine = MLXInferenceEngine()
        await engine.attach(container, profile: InklingProfile())
        let relay = GenerationRelay(GenerationRelay.Setup(
            request: GenerationRequest(prompt: "Run tools", maxTokens: 32, tools: toolDefs), promptTokens: 3, onyxReasoning: box))
        let inputs = MLXInferenceEngine.RelayInputs(
            stream: stream, task: task, prefillSeconds: prefill, promptTokens: [1, 2, 3], namespace: nil, leaseID: 0,
            epoch: ModelEpoch(rawValue: 0), constraint: nil, container: container, faults: FaultPlan())
        let chunks = AsyncStream<StreamChunk> { cont in Task { await engine.relay(relay, inputs, into: cont) } }
        var (calls, text, reasoning) = ([ToolCallOutput](), "", "")
        for await chunk in chunks {
            switch chunk {
            case .toolCall(let call): calls.append(call)
            case .text(let s): text += s
            case .reasoning(let s): reasoning += s
            case .metadata: break
            }
        }
        #expect(reasoning == "Step one. " && text == "Done.")
        #expect(calls.map(\.name) == ["ping", "search"])
        #expect(calls.first?.arguments == "{}")

        let tcEmpty = MLXInferenceEngine.toolCall(ToolCallOutput(id: "c1", name: "ping", arguments: "  "))
        let tcNested = MLXInferenceEngine.toolCall(ToolCallOutput(id: "c2", name: "search", arguments: #"{"query":"mlx","filters":{"tags":["a"]}}"#))
        #expect(tcEmpty.function.arguments.isEmpty)
        let messages: [[String: Any]] = [
            ["role": "user", "content": "Run"],
            [
                "role": "assistant",
                "content": "",
                "tool_calls": [tcEmpty, tcNested].map { tc -> [String: Any] in
                    ["type": "function", "function": ["name": tc.function.name, "arguments": tc.function.arguments.mapValues(\.anyValue)]]
                },
            ],
        ]
        let templateSource = try String(contentsOf: Inkling2P0Tests.fixtures.appendingPathComponent("chat_template.jinja"), encoding: .utf8)
        let rendered = try Template(ChatTemplateCompatibility.compatible(templateSource), with: .init(lstripBlocks: true, trimBlocks: true))
            .render(["messages": Value(any: messages), "add_generation_prompt": .boolean(true)])
        #expect(rendered.contains(#"<|message_model|>ping<|content_invoke_tool_json|>{"name":"ping","args":{}}<|end_message|>"#))
        #expect(rendered.contains(#"<|message_model|>search<|content_invoke_tool_json|>{"name":"search","args":{"filters":{"tags":["a"]},"query":"mlx"}}<|end_message|>"#))
    }
}
