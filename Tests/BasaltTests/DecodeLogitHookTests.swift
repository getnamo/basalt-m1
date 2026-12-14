import Foundation
import MLX
import MLXLMCommon
import Synchronization
import Testing
@testable import BasaltCore
@testable import BasaltInference

private struct HookEvent: Sendable, Equatable {
    let layer: Int
    let shape: [Int]
}

private final class HookRecorder {
    var prefetched: [[UInt32]] = []
    var processLogs: [(tag: String, value250: Float, value7: Float, isFinite7: Bool)] = []
    var didSampleTokens: [Int] = []
    var stageOrder: [String] = []
}

private final class TestHiddenObserver: DecodeHiddenObserver {
    let observedLayer: Int
    let injectAtStep: Set<Int>
    let targetToken: Int
    let biasMagnitude: Float
    let onEvent: (@Sendable (HookEvent) -> Void)?
    var residuals: [MLXArray] = []
    var pendingBias: MLXArray?
    private var stepIndex = 0

    init(
        layer: Int,
        injectAtStep: Set<Int> = [],
        targetToken: Int = 0,
        biasMagnitude: Float = 1_000,
        onEvent: (@Sendable (HookEvent) -> Void)? = nil
    ) {
        self.observedLayer = layer
        self.injectAtStep = injectAtStep
        self.targetToken = targetToken
        self.biasMagnitude = biasMagnitude
        self.onEvent = onEvent
    }

    func observeResidual(_ hidden: MLXArray) {
        residuals.append(hidden)
        onEvent?(HookEvent(layer: observedLayer, shape: hidden.shape))
        defer { stepIndex += 1 }
        guard injectAtStep.contains(stepIndex) else {
            pendingBias = nil
            return
        }
        let absSum = MLX.sum(MLX.abs(hidden.asType(.float32)))
        pendingBias = MLX.where(absSum .>= MLXArray(Float(0)), MLXArray(biasMagnitude), MLXArray(Float(0)))
    }

    func consumeBias(vocabSize: Int) -> MLXArray? {
        guard let gate = pendingBias else { return nil }
        pendingBias = nil
        var hot = [Float](repeating: 0, count: vocabSize)
        hot[targetToken] = 1
        return MLXArray(hot).reshaped(1, vocabSize) * gate
    }
}

private struct HookCallbacks: Sendable {
    var onPrefetch: (@Sendable ([UInt32]) -> Void)? = nil
    var onSample: (@Sendable (Int) -> Void)? = nil
}

private struct ScriptedDecodeHook: DecodeLogitHook {
    let tag: String
    let placement: DecodeHookPlacement
    let observer: TestHiddenObserver?
    let recorder: HookRecorder
    var bypassFilters: Bool
    let callbacks: HookCallbacks

    init(
        tag: String = "hook",
        placement: DecodeHookPlacement = .postPenalty,
        observer: TestHiddenObserver? = nil,
        recorder: HookRecorder = HookRecorder(),
        bypassesStochasticFilters: Bool = false,
        callbacks: HookCallbacks = HookCallbacks()
    ) {
        self.tag = tag
        self.placement = placement
        self.observer = observer
        self.recorder = recorder
        self.bypassFilters = bypassesStochasticFilters
        self.callbacks = callbacks
    }

    var hiddenObserver: (any DecodeHiddenObserver)? { observer }
    var bypassesStochasticFilters: Bool { bypassFilters }
    var hookPlacement: DecodeHookPlacement { placement }

    mutating func prompt(_ prompt: MLXArray) {}

    mutating func prefetchTokens(_ tokens: Span<UInt32>) {
        var collected: [UInt32] = []
        collected.reserveCapacity(tokens.count)
        for index in 0 ..< tokens.count { collected.append(tokens[index]) }
        recorder.prefetched.append(collected)
        callbacks.onPrefetch?(collected)
    }

    func process(logits: MLXArray) -> MLXArray {
        recorder.stageOrder.append(tag)
        if logits.dim(-1) > 250 {
            let row = logits.dim(0) > 1 ? logits[0] : logits.reshaped(-1)
            let val250 = row[250].item(Float.self)
            let val7 = row[7].item(Float.self)
            recorder.processLogs.append((tag, val250, val7, val7.isFinite))
        }
        guard let bias = observer?.consumeBias(vocabSize: logits.dim(-1)) else { return logits }
        return logits + bias.asType(logits.dtype)
    }

    mutating func didSample(token: MLXArray) {
        let sampled = token.item(Int.self)
        recorder.didSampleTokens.append(sampled)
        callbacks.onSample?(sampled)
    }
}

private struct StageMarkerProcessor: LogitProcessor {
    let tag: String
    let recorder: HookRecorder

    mutating func prompt(_ prompt: MLXArray) {}

    func process(logits: MLXArray) -> MLXArray {
        recorder.stageOrder.append(tag)
        if logits.dim(-1) > 7 {
            let row = logits.dim(0) > 1 ? logits[0] : logits.reshaped(-1)
            let val7 = row[7].item(Float.self)
            recorder.processLogs.append((tag, 0, val7, val7.isFinite))
        }
        return logits
    }

    mutating func didSample(token: MLXArray) {}
}

private final class FlintProbeCapture: ForwardProbe, Sendable {
    let events = Mutex<[HookEvent]>([])

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        events.withLock { $0.append(HookEvent(layer: layer, shape: hidden.shape)) }
        return hidden
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func expertMask(layer: Int) -> MLXArray? { nil }
    func headOutputs(layer: Int, _ perHead: MLXArray) {}
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {}
}

private struct BatchedRowSpec: Sendable {
    let prompt: [Int]
    let params: GenerateParameters
    let layer: Int
    let steps: Set<Int>
    let target: Int
}

private final class BatchedRowHandle: Sendable {
    let tokens = Mutex<[Int]>([])
    let prefetched = Mutex<[[UInt32]]>([])
    let events = Mutex<[HookEvent]>([])

    func finish(stream: AsyncStream<Generation>, task: Task<Void, Never>) async -> (
        tokens: [Int], prefetched: [[UInt32]], residualShapes: [[Int]]
    ) {
        for await _ in stream {}
        await task.value
        return (
            tokens.withLock { $0 },
            prefetched.withLock { $0 },
            events.withLock { $0.map(\.shape) }
        )
    }
}

@Suite("Core DecodeLogitHook pipeline (#1030)", .serialized)
struct DecodeLogitHookTests {
    private static func makeOrderingChain(
        recorder: HookRecorder,
        rawHook: ScriptedDecodeHook,
        postHook: ScriptedDecodeHook,
        logitProbe: LogitProbe,
        alarm: NonFiniteLogitAlarm
    ) throws -> LogitProcessorChain {
        var chain = LogitProcessorChain(capacity: 9)
        chain.appendStage(.nonFiniteGuard(NonFiniteLogitGuard(alarm: alarm)))
        chain.appendStage(.excludeTopChoices(ExcludeTopChoices(threshold: 0.001, probability: 1.0, seed: 7)))
        chain.appendStage(.dynamicTemperature(EntropyDynamicTemperature(baseTemperature: 2.0, topP: 0.9)))
        chain.appendStage(.other(StageMarkerProcessor(tag: "other", recorder: recorder)))
        chain.appendStage(.logitProbe(LogitProbeRecorder(probe: logitProbe)))
        chain.appendStage(.jsonConstraint(try JSONConstraintProcessorTests.processor(.awaitingAnswer)))
        chain.appendStage(.decodeHook(postHook))
        chain.appendStage(.dry(DRYPenalty(multiplier: 0.25, base: 1.5, allowedLength: 1, breakers: [])))
        chain.appendStage(.decodeHook(rawHook))
        return chain
    }

    private static func stageKinds(_ chain: LogitProcessorChain) -> [String] {
        chain.stages.map { stage in
            switch stage {
            case .decodeHook(let hook): hook.hookPlacement == .rawLogits ? "raw" : "post"
            case .dry: "dry"
            case .jsonConstraint: "json"
            case .logitProbe: "probe"
            case .other: "other"
            case .excludeTopChoices: "xtc"
            case .dynamicTemperature: "dynTemp"
            case .nonFiniteGuard: "nonFinite"
            default: "unexpected"
            }
        }
    }

    private static func runOrderingCase(bypassFilters: Bool) throws -> (
        order: [String],
        logs: [(tag: String, value250: Float, value7: Float, isFinite7: Bool)],
        out123: Float,
        probeTopIds: [Int],
        bypasses: Bool
    ) {
        let recorder = HookRecorder()
        let rawHook = ScriptedDecodeHook(tag: "raw", placement: .rawLogits, recorder: recorder)
        let postHook = ScriptedDecodeHook(
            tag: "post", placement: .postPenalty, recorder: recorder, bypassesStochasticFilters: bypassFilters)
        let logitProbe = LogitProbe(topK: 2)
        let alarm = NonFiniteLogitAlarm()
        var chain = try makeOrderingChain(
            recorder: recorder, rawHook: rawHook, postHook: postHook, logitProbe: logitProbe, alarm: alarm)
        #expect(stageKinds(chain) == ["raw", "dry", "post", "json", "probe", "other", "xtc", "dynTemp", "nonFinite"])

        let promptTokens: [Int32] = [123, 250, 123, 250, 123]
        chain.prompt(MLXArray(promptTokens))
        if let dryIndex = chain.stages.firstIndex(where: { if case .dry = $0 { return true }; return false }),
           case .dry(var dry) = chain.stages[dryIndex] {
            for tok in [10, 20, 250, 30, 10, 20] { dry.didSample(token: MLXArray([Int32(tok)])) }
            chain.stages[dryIndex] = .dry(dry)
        }
        let rawPrefetch = promptTokens.map(UInt32.init)
        chain.prefetchTokens(rawPrefetch.span)
        #expect(recorder.prefetched.count == 2)
        #expect(recorder.prefetched[0] == rawPrefetch)

        var scores = [Float](repeating: -20, count: 256)
        scores[123] = -0.6
        scores[250] = -0.8
        scores[7] = 5.0
        let output = chain.process(logits: MLXArray(scores).reshaped(1, 256))
        let outRow = output.reshaped(-1)
        let topIds = logitProbe.steps.first?.ids ?? []
        return (recorder.stageOrder, recorder.processLogs, outRow[123].item(Float.self), topIds, chain.bypassesStochasticFilters)
    }

    @Test("No-op DecodeLogitHook and ProbedTokenIterator match stock TokenIterator bitwise on TinyModel (.qwen3)")
    func noOpHookParityWithStockIterator() throws {
        let model = try TinyModel.make(.qwen3)
        let prompt = [10, 20, 30, 40, 50]
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
        let params = GenerateParameters(maxTokens: 10, temperature: 0)

        let stock = Array(try TokenIterator(input: input, model: model, parameters: params))
        let unhooked = Array(try ProbedTokenIterator(input: input, model: model, parameters: params))
        #expect(unhooked == stock)

        let recorder = HookRecorder()
        let observer = TestHiddenObserver(layer: 1)
        let hook = ScriptedDecodeHook(observer: observer, recorder: recorder)
        let chain = LogitProcessorChain(single: hook)
        let decoding = DecodingSettings(processor: chain, parameters: params)
        let probed = Array(try ProbedTokenIterator(input: input, model: model, decoding: decoding))

        #expect(probed == stock)
        #expect(observer.residuals.count == stock.count + 1)
        #expect(observer.residuals.allSatisfy { $0.shape == [1, 1, 64] })
        #expect(recorder.prefetched.count == stock.count + 1)
        #expect(recorder.prefetched.first == prompt.map(UInt32.init))
        for step in 1 ... stock.count {
            #expect(recorder.prefetched[step] == [UInt32(stock[step - 1])])
        }
    }

    @Test("Configurable observedLayer reads distinct residuals and lazily injects bias without splitting the MLX graph")
    func configurableLayerAndSingleGraphBias() throws {
        let model = try TinyModel.make(.qwen3)
        let prompt = [11, 22, 33, 44]
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
        let params = GenerateParameters(maxTokens: 6, temperature: 0)

        let obs1 = TestHiddenObserver(layer: 1)
        let baseline = Array(try ProbedTokenIterator(
            input: input, model: model,
            decoding: DecodingSettings(processor: LogitProcessorChain(single: ScriptedDecodeHook(observer: obs1)), parameters: params)))

        let obs2 = TestHiddenObserver(layer: 2)
        let layer2Only = Array(try ProbedTokenIterator(
            input: input, model: model,
            decoding: DecodingSettings(processor: LogitProcessorChain(single: ScriptedDecodeHook(observer: obs2)), parameters: params)))

        #expect(layer2Only == baseline)
        #expect(obs1.residuals.count == 7 && obs2.residuals.count == 7)
        #expect(!allClose(obs1.residuals[0], obs2.residuals[0], atol: 1e-5).item(Bool.self))

        let forcedToken = (baseline[2] + 13) % 240 + 1
        let injectObserver = TestHiddenObserver(layer: 2, injectAtStep: [2], targetToken: forcedToken, biasMagnitude: 5_000)
        let injected = Array(try ProbedTokenIterator(
            input: input, model: model,
            decoding: DecodingSettings(
                processor: LogitProcessorChain(single: ScriptedDecodeHook(observer: injectObserver)),
                parameters: params)))

        #expect(injected.prefix(2) == baseline.prefix(2))
        #expect(injected[2] == forcedToken)
        #expect(injectObserver.residuals.count == 7)

        let componentTokens = Array(try ProbedTokenIterator(
            input: input,
            model: model,
            parameters: params,
            components: GenerationComponents(logitProcessorFactory: {
                LogitProcessorChain(single: ScriptedDecodeHook(observer: TestHiddenObserver(layer: 1)))
            })))
        #expect(componentTokens == baseline)
    }

    @Test("LogitStage preserves exact order and bypasses XTC and dynamic temperature while keeping NonFiniteLogitGuard active")
    func logitStageOrderingAndStochasticBypass() throws {
        let active = try Self.runOrderingCase(bypassFilters: false)
        #expect(!active.bypasses)
        #expect(active.order == ["raw", "post", "other"])
        #expect(active.logs.count == 3)
        #expect(active.logs[0].tag == "raw" && active.logs[0].isFinite7)
        #expect(active.logs[1].tag == "post" && active.logs[1].isFinite7)
        #expect(active.logs[1].value250 < active.logs[0].value250)
        #expect(active.logs[2].tag == "other" && !active.logs[2].isFinite7)
        #expect(active.probeTopIds.contains(123) && !active.probeTopIds.contains(7))
        #expect(active.out123 == -.infinity)

        let bypassed = try Self.runOrderingCase(bypassFilters: true)
        #expect(bypassed.bypasses)
        #expect(abs(bypassed.out123 - (-0.6)) < 1e-5)

        let alarm = NonFiniteLogitAlarm()
        var guardChain = LogitProcessorChain(capacity: 2)
        guardChain.appendStage(.nonFiniteGuard(NonFiniteLogitGuard(alarm: alarm)))
        guardChain.appendStage(.decodeHook(ScriptedDecodeHook(bypassesStochasticFilters: true)))
        _ = guardChain.process(logits: MLXArray([Float(1), .nan, 2]).reshaped(1, 3))
        #expect(alarm.isTripped)

        let anchored = PromptAnchoredProcessor(base: guardChain, prompt: MLXArray([Int32(1), 2]))
        #expect(anchored.bypassesStochasticFilters)
        #expect(anchored.hookPlacement == .postPenalty)
        #expect(anchored.hiddenObserver == nil)
    }
}

@Suite("DecodeLogitHook batched, cache and Flint runtime integration (#1030)", .serialized)
struct DecodeLogitHookRuntimeTests {
    @Test("Batched B=2 per-row fan-out isolates hooks across layers, survives ArgMax isPlainGreedy and handles row retirement")
    func batchedTwoRowPerRowFanOut() async throws {
        let model = try TinyModel.make(.qwen3)
        let prompt0 = [10, 20, 30, 40]
        let prompt1 = [50, 60, 70, 80, 90, 100]
        let params0 = GenerateParameters(maxTokens: 4, temperature: 0)
        let params1 = GenerateParameters(maxTokens: 7, temperature: 0)

        let solo0 = Array(try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(prompt0.map(Int32.init))), model: model,
            decoding: DecodingSettings(
                processor: ScriptedDecodeHook(observer: TestHiddenObserver(layer: 1, injectAtStep: [2], targetToken: 77)),
                parameters: params0)))
        let solo1 = Array(try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(prompt1.map(Int32.init))), model: model,
            decoding: DecodingSettings(
                processor: ScriptedDecodeHook(observer: TestHiddenObserver(layer: 2, injectAtStep: [2, 5], targetToken: 88)),
                parameters: params1)))
        #expect(solo0[2] == 77 && solo1[2] == 88 && solo1[5] == 88)

        let core = BatchCore(model: model, slots: 2)
        let context = ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen3-batched-dke"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer())
        let row0 = try Self.launchBatchedRow(
            core: core, context: context,
            spec: BatchedRowSpec(prompt: prompt0, params: params0, layer: 1, steps: [2], target: 77))
        let row1 = try Self.launchBatchedRow(
            core: core, context: context,
            spec: BatchedRowSpec(prompt: prompt1, params: params1, layer: 2, steps: [2, 5], target: 88))
        let out0 = await row0.handle.finish(stream: row0.stream, task: row0.task)
        let out1 = await row1.handle.finish(stream: row1.stream, task: row1.task)

        #expect(Array(out0.tokens.prefix(solo0.count)) == solo0)
        #expect(Array(out1.tokens.prefix(solo1.count)) == solo1)
        #expect(out0.residualShapes.count == 5 && out1.residualShapes.count == 8)
        #expect(out0.residualShapes.allSatisfy { $0 == [1, 1, 64] })
        #expect(out1.residualShapes.allSatisfy { $0 == [1, 1, 64] })
        #expect(out0.prefetched.first == prompt0.map(UInt32.init))
        #expect(out1.prefetched.first == prompt1.map(UInt32.init))
        #expect(core.decoder.checkInvariants() == [])
    }

    private static func launchBatchedRow(
        core: BatchCore,
        context: ModelContext,
        spec: BatchedRowSpec
    ) throws -> (stream: AsyncStream<Generation>, task: Task<Void, Never>, handle: BatchedRowHandle) {
        let seat = try #require(core.decoder.seat(on: core))
        let layers = try #require(BatchedTokenIterator.batchableLayers(try context.model.newCache(parameters: spec.params)))
        let handle = BatchedRowHandle()
        let observer = TestHiddenObserver(
            layer: spec.layer, injectAtStep: spec.steps, targetToken: spec.target,
            onEvent: { event in handle.events.withLock { $0.append(event) } })
        let hook = ScriptedDecodeHook(
            observer: observer,
            callbacks: HookCallbacks(
                onPrefetch: { ids in handle.prefetched.withLock { $0.append(ids) } },
                onSample: { tok in handle.tokens.withLock { $0.append(tok) } }))
        let iterator = try BatchedTokenIterator(
            input: LMInput(tokens: MLXArray(spec.prompt.map(Int32.init))),
            model: context.model,
            layers: layers,
            decoding: DecodingSettings(processor: hook, parameters: spec.params),
            stopTokens: [],
            seat: seat)
        let (stream, task, _) = MLXInferenceEngine.handOff(
            promptTokenCount: spec.prompt.count, context: context, iterator: iterator, tools: nil, toolCallPolicy: .init())
        return (stream, task, handle)
    }

    @Test("PromptAnchoredProcessor restores full prefix tokens to DecodeLogitHook after PromptCache reuse")
    func promptCacheReuseWithPromptAnchoredProcessor() throws {
        let model = try TinyModel.make(.qwen3)
        let prefix = [12, 24, 36, 48]
        let storedTokens = prefix + [99]
        let fullPrompt = prefix + [60]
        let params = GenerateParameters(maxTokens: 6, temperature: 0)

        let uncachedRecorder = HookRecorder()
        let uncachedObs = TestHiddenObserver(layer: 1, injectAtStep: [1], targetToken: 42)
        let uncachedTokens = Array(try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(fullPrompt.map(Int32.init))), model: model,
            decoding: DecodingSettings(
                processor: LogitProcessorChain(single: ScriptedDecodeHook(observer: uncachedObs, recorder: uncachedRecorder)),
                parameters: params)))

        let prefillCache = PromptCache(try model.newCache(parameters: nil))
        let warmup = model(MLXArray(storedTokens.map(Int32.init)).reshaped(1, -1), cache: prefillCache.layers)
        eval(warmup)
        eval(prefillCache.layers.flatMap { $0.state })
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 30))
        tree.store("ns", tokens: storedTokens, cache: prefillCache)
        var leaseOpt = tree.lease("ns", for: fullPrompt)
        guard let lease = leaseOpt.take() else {
            Issue.record("Expected leased prefix from PromptCacheTree")
            return
        }
        #expect(lease.reusedTokens == prefix.count)

        let cachedRecorder = HookRecorder()
        let cachedObs = TestHiddenObserver(layer: 1, injectAtStep: [1], targetToken: 42)
        let innerChain = LogitProcessorChain(single: ScriptedDecodeHook(observer: cachedObs, recorder: cachedRecorder))
        let anchored = PromptAnchoredProcessor(base: innerChain, prompt: MLXArray(fullPrompt.map(Int32.init)))
        let cachedTokens = Array(try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray([Int32(60)])),
            model: model,
            cache: lease.cache.layers,
            decoding: DecodingSettings(processor: anchored, parameters: params)))

        #expect(cachedTokens == uncachedTokens)
        #expect(cachedRecorder.prefetched.first == fullPrompt.map(UInt32.init))
        #expect(cachedRecorder.prefetched == uncachedRecorder.prefetched)
    }

    @Test("BasaltProbableModel (.flint) receives probes during both prefill and live GenerationWorker decode")
    func flintLiveDecodeReceivesProbesOutsidePrefill() async throws {
        let model = try TinyModel.make(.flint)
        let context = ModelContext(
            configuration: ModelConfiguration(id: "tiny-flint-dke"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer())
        let probeCapture = FlintProbeCapture()
        let observerEvents = Mutex<[HookEvent]>([])
        let observer = TestHiddenObserver(layer: 2, onEvent: { event in
            observerEvents.withLock { $0.append(event) }
        })
        let hook = ScriptedDecodeHook(observer: observer)
        let prompt = [10, 20, 30, 40]
        let iterator = try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
            model: context.model,
            decoding: DecodingSettings(
                processor: LogitProcessorChain(single: hook),
                parameters: GenerateParameters(maxTokens: 4, temperature: 0),
                forwardProbe: probeCapture))

        let (stream, task, _) = MLXInferenceEngine.handOff(
            promptTokenCount: prompt.count, context: context, iterator: iterator, tools: nil, toolCallPolicy: .init())
        for await _ in stream {}
        await task.value

        let probeLayer2 = probeCapture.events.withLock { $0.filter { $0.layer == 2 } }
        let hiddenDim = try #require(probeLayer2.first?.shape.last)
        #expect(probeLayer2.count >= 4)
        #expect(probeLayer2.first?.shape == [1, prompt.count - 1, hiddenDim])
        #expect(probeLayer2.dropFirst().allSatisfy { $0.shape == [1, 1, hiddenDim] })
        let hookSeen = observerEvents.withLock { $0 }
        #expect(hookSeen.count == probeLayer2.count)
        #expect(hookSeen.allSatisfy { $0.layer == 2 && $0.shape == [1, 1, hiddenDim] })
    }

    @Test("PromptLookupTokenIterator and concurrent BatchCore/ProbedTokenIterator stay race-free under TSan")
    func lookupAndConcurrentSanitizerClean() async throws {
        let lookupModel = try TinyModel.make(.qwen3)
        let prompt = [15, 25, 35, 15, 25, 35]
        let params = GenerateParameters(maxTokens: 5, temperature: 0)
        let lookupRecorder = HookRecorder()
        let lookupObserver = TestHiddenObserver(layer: 1)
        let lookupHook = ScriptedDecodeHook(observer: lookupObserver, recorder: lookupRecorder)
        var lookupIter = try PromptLookupTokenIterator(
            prompt: .init(input: LMInput(tokens: MLXArray(prompt.map(Int32.init))), history: prompt),
            model: lookupModel,
            cache: try lookupModel.newCache(parameters: nil),
            decoding: DecodingSettings(processor: LogitProcessorChain(single: lookupHook), parameters: params),
            lookup: LookupOptions(speculative: true, recycling: false, draftConditions: .nominal))
        var lookupTokens: [Int] = []
        while let token = lookupIter.next() { lookupTokens.append(token) }
        #expect(lookupTokens.count == 5)
        #expect(!lookupObserver.residuals.isEmpty && !lookupRecorder.prefetched.isEmpty)

        let outcomes = try await withThrowingTaskGroup(of: [Int].self) { group in
            for idx in 0 ..< 2 {
                group.addTask {
                    let localModel = try TinyModel.make(.qwen3)
                    let obs = TestHiddenObserver(layer: idx + 1, injectAtStep: [1], targetToken: 30 + idx)
                    let iter = try ProbedTokenIterator(
                        input: LMInput(tokens: MLXArray([Int32(10 + idx), 20, 30])),
                        model: localModel,
                        decoding: DecodingSettings(
                            processor: LogitProcessorChain(single: ScriptedDecodeHook(observer: obs)),
                            parameters: GenerateParameters(maxTokens: 4, temperature: 0)))
                    return Array(iter)
                }
            }
            var runs: [[Int]] = []
            for try await tokens in group { runs.append(tokens) }
            return runs
        }
        #expect(outcomes.count == 2)
        #expect(outcomes.allSatisfy { $0.count == 4 })
    }
}
