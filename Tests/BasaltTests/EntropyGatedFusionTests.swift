import BasaltCore
import BasaltWSC
import Foundation
import MLX
import MLXLMCommon
import Synchronization
import Testing
@testable import BasaltCLI
@testable import BasaltInference

private struct PrefetchCall: Sendable, Equatable {
    let tokens: [UInt32]
    let epoch: UInt64
}

private struct ArchiveCounters: Sendable, Equatable {
    var prefetched: [PrefetchCall] = []
    var lookups: [[UInt32]] = []
}

private final class MockWSCArchive: WSCArchiveLookup, Sendable {
    let minOrder: Int
    let maxOrder: Int
    private let state: Mutex<(table: [[UInt32]: WSCContextEntry], counters: ArchiveCounters)>

    init(minOrder: Int = 2, maxOrder: Int = 8, entries: [[UInt32]: WSCContextEntry] = [:]) {
        self.minOrder = minOrder
        self.maxOrder = maxOrder
        self.state = Mutex((entries, ArchiveCounters()))
    }

    var counters: ArchiveCounters {
        state.withLock { $0.counters }
    }

    func tryLookupSync(contextTokens: [UInt32]) -> WSCContextEntry? {
        state.withLock { box in
            box.counters.lookups.append(contextTokens)
            return box.table[contextTokens]
        }
    }

    func prefetch(contextTokens: [UInt32], epoch: UInt64) {
        state.withLock { box in
            box.counters.prefetched.append(PrefetchCall(tokens: contextTokens, epoch: epoch))
        }
    }
}

private struct MockDKEPostHook: DecodeLogitHook {
    final class State {
        var emitting: Bool
        var sawFusedValue: Float?
        var callCount = 0

        init(emitting: Bool) {
            self.emitting = emitting
        }
    }

    let targetToken: Int
    let state: State

    init(targetToken: Int = 0, emitting: Bool = false) {
        self.targetToken = targetToken
        self.state = State(emitting: emitting)
    }

    var hiddenObserver: (any DecodeHiddenObserver)? { nil }
    var bypassesStochasticFilters: Bool { state.emitting }
    var hookPlacement: DecodeHookPlacement { .postPenalty }

    mutating func prompt(_ prompt: MLXArray) {}
    mutating func prefetchTokens(_ tokens: Span<UInt32>) {}

    func process(logits: MLXArray) -> MLXArray {
        state.callCount += 1
        let row = logits.reshaped(-1)
        if targetToken >= 0, targetToken < row.dim(0) {
            state.sawFusedValue = row[targetToken].item(Float.self)
        }
        return logits
    }

    mutating func didSample(token: MLXArray) {}
}

private func makeWSCEntry(
    contextCount: UInt32,
    continuations: [(tokenID: UInt32, logProb: Float)],
    topKMass: Float16? = nil
) throws -> WSCContextEntry {
    var entries = InlineArray<32, PackedContinuation>(repeating: PackedContinuation(rawValue: 0))
    var massSum = 0.0
    for (idx, pair) in continuations.prefix(BWSTFormat.maxContinuations).enumerated() {
        entries[idx] = try PackedContinuation(tokenID: pair.tokenID, logProb: pair.logProb)
        massSum += Foundation::exp(Double(entries[idx].logProb))
    }
    let header = BWSTRecordHeader(
        fp32: 0xABCD_1234,
        contextCount: contextCount,
        topKMass: topKMass ?? Float16(min(1.0, massSum)),
        count: UInt8(min(continuations.count, BWSTFormat.maxContinuations)))
    return WSCContextEntry(header: header, entries: entries)
}

private func referenceModeA(
    logits: [Float],
    entry: WSCContextEntry,
    config: WSCFusionConfig
) -> [Float] {
    var dedup: [Int: Double] = [:]
    let count = min(Int(entry.header.count), BWSTFormat.maxContinuations)
    for idx in 0 ..< count {
        let item = entry.entries[idx]
        let tok = Int(item.tokenID)
        let lp = Double(item.logProb)
        guard tok >= 0, tok < logits.count, lp.isFinite, logits[tok].isFinite else { continue }
        if let prev = dedup[tok] {
            let hi = max(prev, lp)
            let lo = min(prev, lp)
            dedup[tok] = hi + Foundation::log1p(Foundation::exp(lo - hi))
        } else {
            dedup[tok] = lp
        }
    }
    guard !dedup.isEmpty, entry.header.contextCount > 0, config.lambdaMax > 0 else { return logits }
    let maxVal = logits.filter(\.isFinite).max() ?? -.infinity
    guard maxVal.isFinite else { return logits }
    var sumExp = 0.0
    for val in logits where val.isFinite {
        sumExp += Foundation::exp(Double(val - maxVal))
    }
    let logZ = Double(maxVal) + Foundation::log(sumExp)
    var entropy = 0.0
    for val in logits where val.isFinite {
        let logp = Double(val) - logZ
        let p = Foundation::exp(logp)
        if p > 0 { entropy -= p * logp }
    }
    entropy = max(0.0, entropy)
    let mValid = min(1.0, dedup.values.reduce(0.0) { $0 + Foundation::exp($1) })
    guard mValid > 0 else { return logits }
    let kappa = Double(entry.header.contextCount) / (Double(entry.header.contextCount) + Double(config.n0))
    let gate = 1.0 / (1.0 + Foundation::exp(-(entropy - Double(config.h0)) / Double(config.tauH)))
    let lambdaT = Double(config.lambdaMax) * kappa * gate
    let denom = 1.0 - lambdaT * mValid
    guard lambdaT > 0, denom > 0 else { return logits }
    let logMix = Foundation::log(lambdaT / denom)
    var out = logits
    for (tok, lp) in dedup {
        let a = Double(logits[tok])
        let b = logZ + logMix + lp
        let hi = max(a, b)
        let lo = min(a, b)
        out[tok] = Float(hi + Foundation::log1p(Foundation::exp(lo - hi)))
    }
    return out
}

@Suite("WSC-03 EntropyGatedFusion Mode A logaddexp mixer & CLI (#1036)", .serialized)
struct EntropyGatedFusionTests {
    @Test("ServeCommand parses --wsc-* defaults/overrides, validates bounds, and invokes injectable WSCLookupProvider")
    func cliParsingValidationAndProviderWiring() async throws {
        let defaults = try ServeCommand.parse([])
        #expect(defaults.wsc.path == nil)
        #expect(abs(defaults.wsc.lambdaMax - 0.30) < 1e-6)
        #expect(abs(defaults.wsc.h0 - 2.0) < 1e-6)
        #expect(abs(defaults.wsc.tauH - 0.5) < 1e-6)
        #expect(abs(defaults.wsc.n0 - 100) < 1e-6)
        #expect(abs(defaults.wsc.timeoutMs - 1.5) < 1e-6)
        #expect(!defaults.wsc.inThinking)

        let custom = try ServeCommand.parse([
            "--wsc", "/tmp/domain.bwst",
            "--wsc-lambda-max", "0.75",
            "--wsc-h0", "1.25",
            "--wsc-tau-h", "0.25",
            "--wsc-n0", "50",
            "--wsc-timeout-ms", "2.5",
            "--wsc-in-thinking",
        ])
        let resolved = try #require(try custom.wsc.resolvedConfig())
        #expect(resolved.bwstPath == "/tmp/domain.bwst")
        #expect(abs(resolved.lambdaMax - 0.75) < 1e-6)
        #expect(abs(resolved.h0 - 1.25) < 1e-6)
        #expect(abs(resolved.tauH - 0.25) < 1e-6)
        #expect(abs(resolved.n0 - 50) < 1e-6)
        #expect(abs(resolved.timeoutMs - 2.5) < 1e-6)
        #expect(resolved.inThinking)

        for badArgs in [
            ["--wsc", "   "],
            ["--wsc-lambda-max", "-0.01"],
            ["--wsc-lambda-max", "0.96"],
            ["--wsc-tau-h", "0"],
            ["--wsc-tau-h", "-0.5"],
            ["--wsc-n0", "-1"],
            ["--wsc-timeout-ms", "0"],
        ] {
            #expect(throws: (any Error).self) {
                _ = try ServeCommand.parse(badArgs)
            }
        }

        let engine = MLXInferenceEngine(.standard)
        let entry = try makeWSCEntry(contextCount: 500, continuations: [(11, -0.5)])
        let mock = MockWSCArchive(entries: [[1, 2]: entry])
        try await custom.prepareWSC(for: engine, modelPath: "/tmp/model") { url, modelPath, cfg in
            #expect(url.path == "/tmp/domain.bwst")
            #expect(modelPath == "/tmp/model")
            #expect(cfg.inThinking)
            return mock
        }
        let runtime = await engine.wscRuntime
        #expect(runtime.config == resolved)
        #expect(runtime.archive != nil)

        await #expect(throws: BasaltError.self) {
            try await custom.prepareWSC(for: engine, modelPath: "/tmp/model")
        }
    }

    @Test("Exact FP32 logaddexp mixture matches Double CPU reference across dtypes and preserves non-table logits")
    func exactMixtureMatchesCPUReference() throws {
        let config = WSCFusionConfig(lambdaMax: 0.45, h0: 1.5, tauH: 0.4, n0: 25)
        let entry = try makeWSCEntry(
            contextCount: 250,
            continuations: [(5, -0.625), (17, -1.25), (5, -2.0), (999, -0.5), (42, -3.5)])
        var base = [Float](repeating: -2.0, count: 64)
        base[0] = 1.5
        base[5] = -0.25
        base[17] = 0.75
        base[42] = -1.0
        base[63] = 2.0

        for dtype in [DType.float32, .float16, .bfloat16] {
            let typed = MLXArray(base).reshaped(1, 64).asType(dtype)
            eval(typed)
            let asFloat = typed.asType(.float32).reshaped(-1).asArray(Float.self)
            let expected = referenceModeA(logits: asFloat, entry: entry, config: config)
            let actual = WSCLogitMixer.fuse(logits: typed, entries: [entry], config: config)
            eval(actual)
            #expect(actual.dtype == .float32)
            #expect(actual.shape == [1, 64])
            let got = actual.reshaped(-1).asArray(Float.self)
            for idx in 0 ..< 64 {
                #expect(abs(got[idx] - expected[idx]) <= 1e-4, "dtype=\(dtype) idx=\(idx) got=\(got[idx]) expected=\(expected[idx])")
            }
        }
    }

    @Test("TinyModel (.qwen3) greedy tokens with lambda_max = 0 match stock TokenIterator bitwise and active fusion steers high-entropy steps")
    func tinyModelLambdaZeroParityAndActiveSteering() async throws {
        let model = try TinyModel.make(.qwen3)
        let prompt = [10, 20, 30, 40, 50]
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
        let params = GenerateParameters(maxTokens: 8, temperature: 0)
        let stock = Array(try TokenIterator(input: input, model: model, parameters: params))

        let targetToken = UInt32((stock[0] + 17) % 250 + 1)
        let entry = try makeWSCEntry(contextCount: 5_000, continuations: [(targetToken, 0.0)])
        let archive = MockWSCArchive(
            minOrder: 2, maxOrder: 4,
            entries: [Array(prompt.suffix(3)).map(UInt32.init): entry])

        let zeroHook = EntropyGatedFusion(archive: archive, config: WSCFusionConfig(lambdaMax: 0))
        let zeroTokens = Array(try ProbedTokenIterator(
            input: input, model: model,
            decoding: DecodingSettings(processor: LogitProcessorChain(single: zeroHook), parameters: params)))
        #expect(zeroTokens == stock)

        var engineCfg = EngineConfiguration(promptCacheBytes: 0)
        let baselineEngine = MLXInferenceEngine(engineCfg)
        await baselineEngine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen3-wsc-parity"),
            model: model, processor: ByteInputProcessor(), tokenizer: ByteTokenizer())))
        let req = GenerationRequest(prompt: "abcde", maxTokens: 8, temperature: 0)
        let engineBaseline = try await baselineEngine.generate(request: req)

        engineCfg.wscFusion = WSCFusionConfig(lambdaMax: 0)
        engineCfg.wscArchiveLookup = archive
        let wscZeroEngine = MLXInferenceEngine(engineCfg)
        await wscZeroEngine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen3-wsc-parity"),
            model: model, processor: ByteInputProcessor(), tokenizer: ByteTokenizer())))
        let engineZero = try await wscZeroEngine.generate(request: req)
        #expect(engineZero.generatedText == engineBaseline.generatedText)
        #expect(engineZero.completionTokens == engineBaseline.completionTokens)

        let activeConfig = WSCFusionConfig(lambdaMax: 0.95, h0: 0.0, tauH: 0.25, n0: 1)
        let activeHook = EntropyGatedFusion(archive: archive, config: activeConfig)
        let activeTokens = Array(try ProbedTokenIterator(
            input: input, model: model,
            decoding: DecodingSettings(processor: LogitProcessorChain(single: activeHook), parameters: params)))
        #expect(activeTokens[0] == Int(targetToken))
        #expect(!archive.counters.prefetched.isEmpty)
        #expect(!archive.counters.lookups.isEmpty)
    }

}

extension EntropyGatedFusionTests {
    @Test("Masked -inf logits produce 0 NaNs at lambda_t = 0 and lambda_t > 0, and guard empty S_K^valid or denom <= 0")
    func maskedInfAndNumericGuards() throws {
        let entry = try makeWSCEntry(contextCount: 500, continuations: [(1, -0.5), (2, -1.0)])
        let partialMasked = MLXArray([Float(1.0), -.infinity, 0.5, 1.2], [1, 4])
        let expectedPartial = referenceModeA(
            logits: [1.0, -.infinity, 0.5, 1.2], entry: entry,
            config: WSCFusionConfig(lambdaMax: 0.6, h0: 0.0, tauH: 0.5, n0: 10))
        let outPartial = WSCLogitMixer.fuse(
            logits: partialMasked, entries: [entry],
            config: WSCFusionConfig(lambdaMax: 0.6, h0: 0.0, tauH: 0.5, n0: 10))
        eval(outPartial)
        let gotPartial = outPartial.reshaped(-1).asArray(Float.self)
        #expect(gotPartial.allSatisfy { !$0.isNaN })
        #expect(gotPartial[1] == -.infinity)
        for idx in [0, 2, 3] {
            #expect(abs(gotPartial[idx] - expectedPartial[idx]) <= 1e-4)
        }

        let zeroPartial = WSCLogitMixer.fuse(
            logits: partialMasked, entries: [entry],
            config: WSCFusionConfig(lambdaMax: 0, h0: 0, tauH: 0.5, n0: 10))
        eval(zeroPartial)
        let gotZero = zeroPartial.reshaped(-1).asArray(Float.self)
        #expect(gotZero.allSatisfy { !$0.isNaN })
        #expect(gotZero[1] == -.infinity)

        let allValidMasked = MLXArray([Float(2.0), -.infinity, -.infinity, 1.0], [1, 4])
        let outEmptyValid = WSCLogitMixer.fuse(
            logits: allValidMasked, entries: [entry],
            config: WSCFusionConfig(lambdaMax: 0.5, h0: 0.0, tauH: 0.5, n0: 10))
        eval(outEmptyValid)
        let gotEmptyValid = outEmptyValid.reshaped(-1).asArray(Float.self)
        #expect(gotEmptyValid.allSatisfy { !$0.isNaN })
        #expect(gotEmptyValid[1] == -.infinity && gotEmptyValid[2] == -.infinity)
        #expect(abs(gotEmptyValid[0] - 2.0) < 1e-5 && abs(gotEmptyValid[3] - 1.0) < 1e-5)

        let allInf = MLXArray([-Float.infinity, -.infinity, -.infinity, -.infinity], [1, 4])
        let outAllInf = WSCLogitMixer.fuse(
            logits: allInf, entries: [entry],
            config: WSCFusionConfig(lambdaMax: 0.5, h0: 0.0, tauH: 0.5, n0: 10))
        eval(outAllInf)
        #expect(outAllInf.reshaped(-1).asArray(Float.self).allSatisfy { $0 == -.infinity })

        let fullMassEntry = try makeWSCEntry(contextCount: 10_000, continuations: [(0, 0.0)])
        let highEntropy = MLXArray([Float](repeating: 0.0, count: 64), [1, 64])
        let guardedDenom = WSCLogitMixer.fuse(
            logits: highEntropy, entries: [fullMassEntry],
            config: WSCFusionConfig(lambdaMax: 1.5, h0: -10.0, tauH: 0.2, n0: 0))
        eval(guardedDenom)
        let denomArr = guardedDenom.reshaped(-1).asArray(Float.self)
        #expect(denomArr.allSatisfy { $0.isFinite })
        #expect(abs(denomArr[0]) < 1e-5)
    }

    @Test("FP16 extreme logits do not collapse to +inf or NaN")
    func fp16ExtremeLogitsRemainFinite() throws {
        let entry = try makeWSCEntry(contextCount: 500, continuations: [(0, -0.25), (1, -1.5)])
        let config = WSCFusionConfig(lambdaMax: 0.85, h0: -5.0, tauH: 0.5, n0: 10)

        let highExtreme = MLXArray([Float(65504.0), 65500.0, -65504.0, -.infinity], [1, 4]).asType(.float16)
        eval(highExtreme)
        let highOut = WSCLogitMixer.fuse(logits: highExtreme, entries: [entry], config: config)
        eval(highOut)
        #expect(highOut.dtype == .float32)
        let highArr = highOut.reshaped(-1).asArray(Float.self)
        #expect(highArr[0].isFinite && highArr[1].isFinite && highArr[2].isFinite)
        #expect(highArr[3] == -.infinity)
        #expect(highArr[0] >= 65504.0)

        let negExtreme = MLXArray([Float(-65504.0), -65500.0, -65504.0, -65504.0], [1, 4]).asType(.float16)
        eval(negExtreme)
        let negOut = WSCLogitMixer.fuse(logits: negExtreme, entries: [entry], config: config)
        eval(negOut)
        let negArr = negOut.reshaped(-1).asArray(Float.self)
        #expect(negArr.allSatisfy { $0.isFinite })
    }

    @Test("No Pareto rank inversion when table mass concentrates inside or outside top LLM logits")
    func noParetoRankInversion() throws {
        let config = WSCFusionConfig(lambdaMax: 0.90, h0: 0.0, tauH: 0.25, n0: 1)
        let logitsVec: [Float] = [5.0, 4.0, 3.0, 2.0, 1.0, -4.0, -5.0, -6.0]
        let insideEntry = try makeWSCEntry(
            contextCount: 1_000,
            continuations: [(0, -0.125), (2, -2.5), (5, -1.0)])
        let outsideEntry = try makeWSCEntry(
            contextCount: 1_000,
            continuations: [(5, -0.0625), (6, -3.0)])

        for entry in [insideEntry, outsideEntry] {
            let fused = WSCLogitMixer.fuse(logits: MLXArray(logitsVec, [1, 8]), entries: [entry], config: config)
            eval(fused)
            let out = fused.reshaped(-1).asArray(Float.self)
            var tableProb = [Float](repeating: 0, count: 8)
            for idx in 0 ..< Int(entry.header.count) {
                let item = entry.entries[idx]
                tableProb[Int(item.tokenID)] = Foundation::exp(item.logProb)
            }
            for i in 0 ..< 8 {
                #expect(out[i] >= logitsVec[i] - 1e-5)
                for j in 0 ..< 8 where logitsVec[i] >= logitsVec[j] && tableProb[i] >= tableProb[j] {
                    #expect(out[i] >= out[j] - 1e-5)
                }
            }
            for i in 0 ..< 8 where tableProb[i] == 0 {
                #expect(abs(out[i] - logitsVec[i]) <= 1e-5)
            }
        }
    }

}

extension EntropyGatedFusionTests {
    @Test("Batched B=2 decoding uses independent per-row contexts on WSCLogitMixer and TinyModel BatchCore")
    func batchedTwoRowIndependentContexts() async throws {
        let entry0 = try makeWSCEntry(contextCount: 1_000, continuations: [(2, 0.0)])
        let entry1 = try makeWSCEntry(contextCount: 1_000, continuations: [(5, 0.0)])
        let rowLogits = MLXArray([Float](repeating: 0.0, count: 16), [2, 8])
        let mixedBatch = WSCLogitMixer.fuse(
            logits: rowLogits, entries: [entry0, entry1],
            config: WSCFusionConfig(lambdaMax: 0.90, h0: 0.0, tauH: 0.25, n0: 1))
        eval(mixedBatch)
        #expect(argMax(mixedBatch, axis: -1).asArray(Int32.self) == [2, 5])

        let model = try TinyModel.make(.qwen3)
        let prompt0 = [10, 20, 30, 40]
        let prompt1 = [50, 60, 70, 80, 90]
        let params = GenerateParameters(maxTokens: 4, temperature: 0)
        let base0 = Array(try TokenIterator(input: LMInput(tokens: MLXArray(prompt0.map(Int32.init))), model: model, parameters: params))
        let base1 = Array(try TokenIterator(input: LMInput(tokens: MLXArray(prompt1.map(Int32.init))), model: model, parameters: params))
        let target0 = UInt32((base0[0] + 29) % 250 + 1)
        let target1 = UInt32((base1[0] + 47) % 250 + 1)

        let archive = MockWSCArchive(
            minOrder: 2, maxOrder: 4,
            entries: [
                Array(prompt0.suffix(3)).map(UInt32.init): try makeWSCEntry(contextCount: 5_000, continuations: [(target0, 0.0)]),
                Array(prompt1.suffix(3)).map(UInt32.init): try makeWSCEntry(contextCount: 5_000, continuations: [(target1, 0.0)]),
            ])
        let cfg = WSCFusionConfig(lambdaMax: 0.95, h0: 0.0, tauH: 0.25, n0: 1)
        let solo0 = Array(try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(prompt0.map(Int32.init))), model: model,
            decoding: DecodingSettings(processor: EntropyGatedFusion(archive: archive, config: cfg), parameters: params)))
        let solo1 = Array(try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(prompt1.map(Int32.init))), model: model,
            decoding: DecodingSettings(processor: EntropyGatedFusion(archive: archive, config: cfg), parameters: params)))
        #expect(solo0[0] == Int(target0) && solo1[0] == Int(target1))

        let core = BatchCore(model: model, slots: 2)
        let context = ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen3-wsc-batch"),
            model: model, processor: ByteInputProcessor(), tokenizer: ByteTokenizer())
        let seat0 = try #require(core.decoder.seat(on: core))
        let seat1 = try #require(core.decoder.seat(on: core))
        let layers0 = try #require(BatchedTokenIterator.batchableLayers(try model.newCache(parameters: params)))
        let layers1 = try #require(BatchedTokenIterator.batchableLayers(try model.newCache(parameters: params)))
        let iter0 = try BatchedTokenIterator(
            input: LMInput(tokens: MLXArray(prompt0.map(Int32.init))), model: model, layers: layers0,
            decoding: DecodingSettings(processor: EntropyGatedFusion(archive: archive, config: cfg), parameters: params),
            stopTokens: [], seat: seat0)
        let iter1 = try BatchedTokenIterator(
            input: LMInput(tokens: MLXArray(prompt1.map(Int32.init))), model: model, layers: layers1,
            decoding: DecodingSettings(processor: EntropyGatedFusion(archive: archive, config: cfg), parameters: params),
            stopTokens: [], seat: seat1)
        let (stream0, task0, _) = MLXInferenceEngine.handOff(
            promptTokenCount: prompt0.count, context: context, iterator: iter0, tools: nil, toolCallPolicy: .init())
        let (stream1, task1, _) = MLXInferenceEngine.handOff(
            promptTokenCount: prompt1.count, context: context, iterator: iter1, tools: nil, toolCallPolicy: .init())

        var out0: [Int] = []
        var out1: [Int] = []
        for await gen in stream0 {
            if case .chunk(let text) = gen { out0.append(contentsOf: ByteTokenizer().encode(text: text, addSpecialTokens: false)) }
        }
        for await gen in stream1 {
            if case .chunk(let text) = gen { out1.append(contentsOf: ByteTokenizer().encode(text: text, addSpecialTokens: false)) }
        }
        await task0.value
        await task1.value
        #expect(out0.prefix(solo0.count).elementsEqual(solo0))
        #expect(out1.prefix(solo1.count).elementsEqual(solo1))
        #expect(core.decoder.checkInvariants() == [])
    }

    @Test("Thinking block bypass pauses fusion inside <think> unless --wsc-in-thinking is true")
    func thinkingBlockBypass() throws {
        let opener: Int32 = 14
        let closer: Int32 = 15
        let spec = WSCReasoningSpec(openerTokenIDs: [opener], closerTokenIDs: [closer])
        let entry = try makeWSCEntry(contextCount: 2_000, continuations: [(3, 0.0)])
        let archive = MockWSCArchive(minOrder: 2, maxOrder: 4, entries: [[10, 11]: entry, [10, 11, 14]: entry, [11, 14, 15]: entry])
        let uniform = MLXArray([Float](repeating: 0.0, count: 16), [1, 16])

        var bypassHook = EntropyGatedFusion(
            archive: archive,
            config: WSCFusionConfig(lambdaMax: 0.85, h0: 0.0, tauH: 0.25, n0: 1, inThinking: false),
            reasoning: spec)
        bypassHook.prompt(MLXArray([Int32(10), 11]))
        let preThinkOut = bypassHook.process(logits: uniform)
        eval(preThinkOut)
        #expect(preThinkOut[0, 3].item(Float.self) > 0.5)

        bypassHook.didSample(token: MLXArray(opener))
        let insideOut = bypassHook.process(logits: uniform)
        eval(insideOut)
        #expect(bypassHook.isInsideThinkingBlock)
        #expect(abs(insideOut[0, 3].item(Float.self)) < 1e-6)

        bypassHook.didSample(token: MLXArray(closer))
        let postThinkOut = bypassHook.process(logits: uniform)
        eval(postThinkOut)
        #expect(!bypassHook.isInsideThinkingBlock)
        #expect(postThinkOut[0, 3].item(Float.self) > 0.5)

        var allowedInThinking = EntropyGatedFusion(
            archive: archive,
            config: WSCFusionConfig(lambdaMax: 0.85, h0: 0.0, tauH: 0.25, n0: 1, inThinking: true),
            reasoning: spec)
        allowedInThinking.prompt(MLXArray([Int32(10), 11, opener]))
        let allowedOut = allowedInThinking.process(logits: uniform)
        eval(allowedOut)
        #expect(!allowedInThinking.isInsideThinkingBlock)
        #expect(allowedOut[0, 3].item(Float.self) > 0.5)

        let byteTokenizer = ByteTokenizer()
        let byteSpec = WSCReasoningSpec.from(tokenizer: byteTokenizer, includeVocabTable: false)
        let openBytes = byteTokenizer.encode(text: "<think>", addSpecialTokens: false).map(UInt32.init)
        let closeBytes = byteTokenizer.encode(text: "</think>", addSpecialTokens: false).map(UInt32.init)
        let byteEntry = try makeWSCEntry(contextCount: 2_000, continuations: [(3, 0.0)])
        let byteArchive = MockWSCArchive(
            minOrder: 2, maxOrder: 8,
            entries: [openBytes: byteEntry, Array(closeBytes.suffix(7)): byteEntry])
        var seqHook = EntropyGatedFusion(
            archive: byteArchive,
            config: WSCFusionConfig(lambdaMax: 0.85, h0: 0.0, tauH: 0.25, n0: 1, inThinking: false),
            reasoning: byteSpec)
        seqHook.prefetchTokens(openBytes.span)
        let insideSeqOut = seqHook.process(logits: uniform)
        eval(insideSeqOut)
        #expect(seqHook.isInsideThinkingBlock)
        #expect(abs(insideSeqOut[0, 3].item(Float.self)) < 1e-6)
        seqHook.prefetchTokens(closeBytes.span)
        let afterSeqOut = seqHook.process(logits: uniform)
        eval(afterSeqOut)
        #expect(!seqHook.isInsideThinkingBlock)
        #expect(afterSeqOut[0, 3].item(Float.self) > 0.5)
    }

}

extension EntropyGatedFusionTests {
    @Test("DKE.emitting bypass suppresses fusion in LogitProcessorChain and via explicit state hook, while preserving raw -> penalty -> DKE order")
    func dkeEmittingBypassAndRawOrdering() throws {
        let entry = try makeWSCEntry(contextCount: 2_000, continuations: [(3, 0.0)])
        let archive = MockWSCArchive(minOrder: 2, maxOrder: 4, entries: [[10, 20]: entry, [10, 20, 4]: entry])
        let cfg = WSCFusionConfig(lambdaMax: 0.85, h0: 0.0, tauH: 0.25, n0: 1)
        let wscHook = EntropyGatedFusion(archive: archive, config: cfg)
        let dkeHook = MockDKEPostHook(targetToken: 3, emitting: false)
        var chain = LogitProcessorChain(capacity: 3)
        chain.appendStage(.decodeHook(dkeHook))
        chain.appendStage(.dry(DRYPenalty(multiplier: 0.5, base: 1.5, allowedLength: 1, breakers: [])))
        chain.appendStage(.decodeHook(wscHook))

        let order = chain.stages.map { stage -> String in
            switch stage {
            case .decodeHook(let hook): hook.hookPlacement == .rawLogits ? "wsc" : "dke"
            case .dry: "dry"
            default: "other"
            }
        }
        #expect(order == ["wsc", "dry", "dke"])

        chain.prompt(MLXArray([Int32(10), 20]))
        chain.prefetchTokens([UInt32(10), 20].span)
        let uniform = MLXArray([Float](repeating: 0.0, count: 16), [1, 16])

        let idleOut = chain.process(logits: uniform)
        eval(idleOut)
        #expect(idleOut[0, 3].item(Float.self) > 0.5)
        #expect((dkeHook.state.sawFusedValue ?? 0) > 0.5)

        dkeHook.state.emitting = true
        chain.didSample(token: MLXArray(Int32(4)))
        let emittingOut = chain.process(logits: uniform)
        eval(emittingOut)
        #expect(abs(emittingOut[0, 3].item(Float.self)) < 1e-6)
        #expect(abs(dkeHook.state.sawFusedValue ?? 1.0) < 1e-6)

        dkeHook.state.emitting = false
        let resumedOut = chain.process(logits: uniform)
        eval(resumedOut)
        #expect(resumedOut[0, 3].item(Float.self) > 0.5)

        var flagHook = EntropyGatedFusion(archive: archive, config: cfg, isDKEEmitting: true)
        flagHook.prefetchTokens([UInt32(10), 20].span)
        let flagOut = flagHook.process(logits: uniform)
        eval(flagOut)
        #expect(abs(flagOut[0, 3].item(Float.self)) < 1e-6)
        flagHook.setDKEEmitting(false)
        let unflaggedOut = flagHook.process(logits: uniform)
        eval(unflaggedOut)
        #expect(unflaggedOut[0, 3].item(Float.self) > 0.5)
    }

    @Test("PromptAnchoredProcessor restores full context across PromptCache reuse and backoff tries longest-to-shortest order")
    func promptCacheReuseAndOrderBackoff() throws {
        let model = try TinyModel.make(.qwen3)
        let prefix = [12, 24, 36, 48]
        let stored = prefix + [99]
        let fullPrompt = prefix + [60]
        let params = GenerateParameters(maxTokens: 5, temperature: 0)
        let baseline = Array(try TokenIterator(input: LMInput(tokens: MLXArray(fullPrompt.map(Int32.init))), model: model, parameters: params))
        let targetToken = UInt32((baseline[0] + 31) % 250 + 1)

        let archiveUncached = MockWSCArchive(
            minOrder: 2, maxOrder: 5,
            entries: [[36, 48, 60]: try makeWSCEntry(contextCount: 5_000, continuations: [(targetToken, 0.0)])])
        let archiveCached = MockWSCArchive(
            minOrder: 2, maxOrder: 5,
            entries: [[36, 48, 60]: try makeWSCEntry(contextCount: 5_000, continuations: [(targetToken, 0.0)])])
        let cfg = WSCFusionConfig(lambdaMax: 0.95, h0: 0.0, tauH: 0.25, n0: 1)

        let uncached = Array(try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(fullPrompt.map(Int32.init))), model: model,
            decoding: DecodingSettings(
                processor: LogitProcessorChain(single: EntropyGatedFusion(archive: archiveUncached, config: cfg)),
                parameters: params)))

        let prefillCache = PromptCache(try model.newCache(parameters: nil))
        let warmup = model(MLXArray(stored.map(Int32.init)).reshaped(1, -1), cache: prefillCache.layers)
        eval(warmup)
        eval(prefillCache.layers.flatMap { $0.state })
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 30))
        tree.store("wsc", tokens: stored, cache: prefillCache)
        var leaseOpt = tree.lease("wsc", for: fullPrompt)
        guard let lease = leaseOpt.take() else {
            Issue.record("Expected leased prefix")
            return
        }
        #expect(lease.reusedTokens == prefix.count)

        let anchored = PromptAnchoredProcessor(
            base: LogitProcessorChain(single: EntropyGatedFusion(archive: archiveCached, config: cfg)),
            prompt: MLXArray(fullPrompt.map(Int32.init)))
        let cached = Array(try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray([Int32(60)])), model: model,
            cache: lease.cache.layers,
            decoding: DecodingSettings(processor: anchored, parameters: params)))

        #expect(cached == uncached)
        #expect(cached[0] == Int(targetToken))
        #expect(archiveCached.counters.prefetched.first?.tokens == [24, 36, 48, 60])
        #expect(archiveCached.counters.lookups.prefix(2) == [[24, 36, 48, 60], [36, 48, 60]])
    }

    @Test("Speculative draft prefetch does not commit unverified drafts or corrupt thinking state, and lambdaMax=0 skips hook")
    func speculativeDraftIsolationSingleRowParityAndZeroSkip() async throws {
        let opener: Int32 = 14
        let closer: Int32 = 15
        let spec = WSCReasoningSpec(openerTokenIDs: [opener], closerTokenIDs: [closer])
        let entry = try makeWSCEntry(contextCount: 500, continuations: [(3, -0.25), (7, -1.5)])
        let archive = MockWSCArchive(minOrder: 2, maxOrder: 4, entries: [[10, 11]: entry])
        let cfg = WSCFusionConfig(lambdaMax: 0.6, h0: 0.0, tauH: 0.5, n0: 10, inThinking: false)
        var hook = EntropyGatedFusion(archive: archive, config: cfg, reasoning: spec)
        hook.prompt(MLXArray([Int32(10), 11]))
        hook.prefetchTokens([UInt32(10), 11].span)
        #expect(hook.currentContextTokens == [10, 11])

        let draft: [UInt32] = [UInt32(opener), 99]
        hook.prefetchDraftTokens(last: 11, draft: draft.span)
        #expect(hook.currentContextTokens == [10, 11])
        #expect(!hook.isInsideThinkingBlock)

        hook.advanceSpeculativeStep(committedToken: 22, position: 1)
        #expect(hook.currentContextTokens == [10, 11, 22])

        let logits = MLXArray([Float(0.2), -0.4, 1.1, 0.5, -1.0, 0.0, 0.3, -0.2], [1, 8])
        let multi = WSCLogitMixer.fuse(logits: logits, entries: [entry], config: cfg)
        let single = WSCLogitMixer.fuseSingleRow(logits: logits, vocab: 8, entry: entry, config: cfg)
        eval(multi, single)
        #expect(abs(multi - single).max().item(Float.self) < 1e-6)

        var engineCfg = EngineConfiguration(promptCacheBytes: 0)
        engineCfg.wscFusion = WSCFusionConfig(lambdaMax: 0)
        engineCfg.wscArchiveLookup = archive
        let engine = MLXInferenceEngine(engineCfg)
        let components = await engine.attachingWSCFusion(to: GenerationComponents())
        let processor = components.makeProcessor(parameters: GenerateParameters(maxTokens: 4, temperature: 0))
        #expect(!DecodeHookPipeline.hasHooks(processor))
    }
}
