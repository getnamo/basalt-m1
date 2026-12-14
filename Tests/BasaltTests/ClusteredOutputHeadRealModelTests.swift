import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class HiddenTapEmbedding: Embedding {
    private let original: Embedding
    var captured: [MLXArray] = []

    init(wrapping original: Embedding) {
        self.original = original
        super.init(weight: original.weight)
        freeze()
        train(false)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray { original(x) }

    override func asLinear(_ x: MLXArray) -> MLXArray {
        captured.append(x)
        return original.asLinear(x)
    }
}

private final class HiddenTapLinear: Linear {
    private let original: Linear
    var captured: [MLXArray] = []

    init(wrapping original: Linear) {
        self.original = original
        super.init(weight: original.weight, bias: original.bias)
        freeze()
        train(false)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        captured.append(x)
        return original(x)
    }
}

private struct ClusteredGateRunConfig {
    let clusters: [Int]
    let probes: [Int]
    let reductions: [ClusteredHeadReduction]
    let decodeTokens: Int
    let assistantPath: String?

    static func fromEnvironment() -> ClusteredGateRunConfig {
        let env = ProcessInfo.processInfo.environment
        let clusters = parseInts(env["BASALT_E2E_CLUSTERED_HEAD_CLUSTERS"]) ?? [1024, 2048, 4096]
        let probes = parseInts(env["BASALT_E2E_CLUSTERED_HEAD_PROBES"]) ?? [8, 16, 32, 64]
        let reductions = parseReductions(env["BASALT_E2E_CLUSTERED_HEAD_REDUCTIONS"]) ?? ClusteredHeadReduction.allCases
        let decodeTokens = env["BASALT_E2E_CLUSTERED_HEAD_DECODE_TOKENS"].flatMap(Int.init).map { max(16, $0) } ?? 128
        let assistantPath = env["BASALT_E2E_CLUSTERED_HEAD_ASSISTANT_PATH"].flatMap { $0.isEmpty ? nil : $0 }
        return ClusteredGateRunConfig(
            clusters: clusters, probes: probes, reductions: reductions,
            decodeTokens: decodeTokens, assistantPath: assistantPath)
    }

    private static func parseInts(_ raw: String?) -> [Int]? {
        guard let raw, !raw.isEmpty else { return nil }
        let parsed = raw.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }.filter { $0 > 0 }
        return parsed.isEmpty ? nil : parsed
    }

    private static func parseReductions(_ raw: String?) -> [ClusteredHeadReduction]? {
        guard let raw, !raw.isEmpty else { return nil }
        let parsed = raw.split(separator: ",").compactMap { ClusteredHeadReduction(rawValue: $0.trimmingCharacters(in: .whitespaces)) }
        return parsed.isEmpty ? nil : parsed
    }
}

private struct ClusteredDecodeSummary {
    let tokens: [Int]
    let accepted: Int
    let proposed: Int
    let seconds: Double

    var acceptanceRate: Double { Double(accepted) / Double(max(1, proposed)) }
    var tokensPerSecond: Double { Double(tokens.count) / max(seconds, 1e-6) }
}

private enum ClusteredGateHarness {
    static let topK = 8
    static let rounds = 32
    static let promptTokens = 1024
    static let projectionShareFloorPercent = 15.0

    struct TargetStates {
        let tokens: MLXArray
        let hidden: MLXArray
        let bonus: MLXArray
        let sharedKV: [String: (MLXArray, MLXArray)]
    }

    static func medianMicros(_ body: () -> Void) -> Double {
        body()
        var samples: [Double] = []
        for _ in 0 ..< rounds {
            let start = ContinuousClock.now
            body()
            samples.append((ContinuousClock.now - start) / .microseconds(1))
        }
        return samples.sorted()[samples.count / 2]
    }

    static func loadDrafter(directory: URL, target: any LanguageModel, assistantPath: String?) throws -> (any MTPDrafterModel)? {
        if Gemma4AssistantDrafter.drafts(for: target) {
            let candidates = Gemma4AssistantDrafter.candidates(named: assistantPath, targetPath: directory.path)
            return try Gemma4AssistantDrafter.load(from: candidates, strict: assistantPath != nil, target: target)?.drafter
        }
        return try MTPSidecar.load(directory: directory, target: target)
    }

    static func targetStates(_ model: any LanguageModel, ids: [Int]) throws -> TargetStates {
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        let tokens = MLXArray(ids.map(Int32.init))[.newAxis]
        let output = model(LMInput.Text(tokens: tokens), cache: try model.newCache(parameters: nil), state: state)
        let hidden = try #require(output.state?[mtpLastHiddenStatesKey], "the target emits no MTP hidden states")
        let bonus = output.logits[0..., -1, 0...].argMax(axis: -1).asType(.int32)
        let sharedKV = output.state?[mtpSharedKVStatesKey] ?? [:]
        var toEval = [hidden, bonus]
        for pair in sharedKV.values { toEval.append(pair.0); toEval.append(pair.1) }
        eval(toEval)
        return TargetStates(tokens: tokens, hidden: hidden, bonus: bonus, sharedKV: sharedKV)
    }

    static func draftStepMicros(_ drafter: any MTPDrafterModel, model: any LanguageModel, prompt: TargetStates) -> Double {
        let sampler = ArgMaxSampler()
        if let stateful = drafter as? any StatefulMTPDrafterModel {
            var state = stateful.makeState(parameters: nil)
            stateful.prepareDrafterState(
                target: model, input: MTPPrefillInput(promptTokens: prompt.tokens, targetHidden: prompt.hidden, firstBonus: prompt.bonus),
                state: &state, sampler: sampler)
            let lastHidden = prompt.hidden[0..., (-1)..., 0...]
            var token = prompt.bonus
            return medianMicros {
                let input = MTPDraftInput(lastToken: token.reshaped(-1), lastHidden: lastHidden, sharedKV: [:], queryOffset: state.nextPosition, blockSize: 2)
                token = stateful.draftBlock(target: model, input: input, state: &state, sampler: sampler)
                eval(token)
            }
        }
        let lastHidden = prompt.hidden[0..., (-1)..., 0...]
        var token = prompt.bonus
        return medianMicros {
            let input = MTPDraftInput(
                lastToken: token.reshaped(-1), lastHidden: lastHidden, sharedKV: prompt.sharedKV,
                queryOffset: prompt.tokens.dim(-1), blockSize: 2)
            token = drafter.draftBlock(target: model, input: input, sampler: sampler)
            eval(token)
        }
    }

    private static func stepDrafterForCapture(
        _ drafter: any MTPDrafterModel,
        model: any LanguageModel,
        states: [TargetStates]
    ) {
        let sampler = ArgMaxSampler()
        if let stateful = drafter as? any StatefulMTPDrafterModel {
            let blockSize = max(2, min(MTPSidecar.defaultBlockSize(for: stateful), stateful.maximumBlockSize ?? 16))
            let steps = max(1, 16 / max(1, blockSize - 1))
            for prompt in states {
                var state = stateful.makeState(parameters: nil)
                stateful.prepareDrafterState(
                    target: model,
                    input: MTPPrefillInput(promptTokens: prompt.tokens, targetHidden: prompt.hidden, firstBonus: prompt.bonus),
                    state: &state,
                    sampler: sampler)
                let lastHidden = prompt.hidden[0..., (-1)..., 0...]
                var token = prompt.bonus.reshaped(-1)[(-1)...]
                for _ in 0 ..< steps {
                    let input = MTPDraftInput(
                        lastToken: token, lastHidden: lastHidden, sharedKV: [:],
                        queryOffset: state.nextPosition, blockSize: blockSize)
                    let drafted = stateful.draftBlock(target: model, input: input, state: &state, sampler: sampler)
                    eval(drafted)
                    token = drafted.reshaped(-1)[(-1)...]
                }
            }
            return
        }
        let blockSize = min(16, drafter.maximumBlockSize ?? 16)
        for prompt in states {
            let input = MTPDraftInput(
                lastToken: prompt.bonus.reshaped(-1), lastHidden: prompt.hidden[0..., (-1)..., 0...],
                sharedKV: prompt.sharedKV, queryOffset: prompt.tokens.dim(-1), blockSize: blockSize)
            eval(drafter.draftBlock(target: model, input: input, sampler: sampler))
        }
    }

    static func captureDrafterHidden(
        _ drafter: any MTPDrafterModel,
        resolved: ResolvedOutputHead,
        model: any LanguageModel,
        states: [TargetStates]
    ) throws -> MLXArray {
        let rows: [MLXArray]
        switch resolved.slot {
        case .tiedEmbedding(_, let table):
            let tap = HiddenTapEmbedding(wrapping: table)
            resolved.withDraftModule(tap, target: model) {
                stepDrafterForCapture(drafter, model: model, states: states)
            }
            rows = tap.captured
        case .linear(_, let linear):
            let tap = HiddenTapLinear(wrapping: linear)
            resolved.withDraftModule(tap, target: model) {
                stepDrafterForCapture(drafter, model: model, states: states)
            }
            rows = tap.captured
        }
        let nonEmpty = rows.filter { $0.size > 0 }
        try #require(!nonEmpty.isEmpty, "drafter did not invoke the resolved output head")
        let dim = resolved.weight?.dimensions ?? nonEmpty[0].dim(-1)
        let normalized = nonEmpty.map { $0.reshaped(1, -1, dim) }
        let hidden = concatenated(normalized, axis: 1)
        eval(hidden)
        return hidden
    }

    static func runSpeculativeDecode(
        model: any LanguageModel,
        drafter: any MTPDrafterModel,
        promptIDs: [Int],
        decodeTokens: Int
    ) throws -> ClusteredDecodeSummary {
        let input = LMInput(tokens: MLXArray(promptIDs.map(Int32.init)))
        let parameters = GenerateParameters(maxTokens: decodeTokens, temperature: 0)
        let blockSize = MTPSidecar.defaultBlockSize(for: drafter)
        var iterator = try MTPSpeculativeTokenIterator(
            input: input, mainModel: model, drafter: drafter, parameters: parameters, blockSize: blockSize)
        var tokens: [Int] = []
        tokens.reserveCapacity(decodeTokens)
        let start = ContinuousClock.now
        while let token = iterator.next() { tokens.append(token) }
        let seconds = (ContinuousClock.now - start) / .seconds(1)
        return ClusteredDecodeSummary(
            tokens: tokens, accepted: iterator.acceptedCount, proposed: iterator.proposedCount, seconds: seconds)
    }

    static func exactTop(_ project: (MLXArray) -> MLXArray, hidden: MLXArray) -> [[Int32]] {
        (0 ..< hidden.dim(1)).map { row in
            let logits = project(hidden[0..., row ..< (row + 1), 0...]).reshaped(-1).asType(.float32)
            let top = argPartition(-logits, kth: topK - 1, axis: -1)[..<topK]
            let ranked = top.take(argSort(-logits.take(top, axis: 0), axis: -1), axis: 0)
            return ranked.asType(.int32).asArray(Int32.self)
        }
    }

    static func recall(_ head: ClusteredOutputHead, hidden: MLXArray, exact: [[Int32]]) -> (top1: Double, topK: Double, wholeClusters: Double) {
        var (first, all, whole) = (0, 0, 0)
        for (row, top) in exact.enumerated() {
            let state = hidden[0..., row ..< (row + 1), 0...]
            let members = Set(head.candidates(state).tokens.asArray(Int32.self))
            first += members.contains(top[0]) ? 1 : 0
            all += top.filter { members.contains($0) }.count
            whole += head.probedSlots(state).wholeClusters.item(Int.self)
        }
        let rows = Double(max(1, exact.count))
        return (Double(first) / rows, Double(all) / Double(max(1, exact.count * topK)), Double(whole) / rows)
    }
}

@Suite("Clustered output head on a real model with an MTP head: projection share, top-1/top-k recall, and end-to-end speculative acceptance/tok/s (#937 kill criteria)", .serialized)
struct ClusteredOutputHeadRealModelTests {
    static var modelPath: String? {
        let env = ProcessInfo.processInfo.environment
        guard env["BASALT_E2E"] == "1", let path = env["BASALT_E2E_CLUSTERED_HEAD_MODEL_PATH"], !path.isEmpty else { return nil }
        return path
    }

    private struct RecallDataset {
        let hidden: MLXArray
        let exact: [[Int32]]
        let log: ModelRunLog
    }

    private static func sweep(
        _ weight: ClusteredHeadWeight,
        clusters: Int,
        reduction: ClusteredHeadReduction,
        probesList: [Int],
        dataset: RecallDataset
    ) throws -> ClusteredOutputHead {
        Memory.clearCache()
        let start = ContinuousClock.now
        var head = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: clusters, reduction: reduction))
        let seconds = (ContinuousClock.now - start) / .seconds(1)
        let sizes = (0 ..< clusters).map { head.layout.offsets[$0 + 1] - head.layout.offsets[$0] }
        dataset.log.record("build", String(
            format: "clusters %d reduction %@ %.1f s | slots %d width %d | largest cluster %d empty %d",
            clusters, reduction.rawValue, seconds, head.slotCount, head.layout.slotWidth, sizes.max() ?? 0, sizes.filter { $0 == 0 }.count))
        let probe = dataset.hidden[0..., (-1)..., 0...]
        for probes in probesList {
            head.probes = probes
            let micros = ClusteredGateHarness.medianMicros { eval(head.argMax(probe)) }
            let (top1, topK, whole) = ClusteredGateHarness.recall(head, hidden: dataset.hidden, exact: dataset.exact)
            dataset.log.record("recall", String(
                format: "clusters %d reduction %@ slot budget %d candidates %d whole clusters %.1f | clustered head %.1f us | top-1 %.4f top-%d %.4f over %d rows",
                clusters, reduction.rawValue, probes, probes * head.layout.slotWidth, whole, micros, top1, ClusteredGateHarness.topK, topK, dataset.exact.count))
        }
        return head
    }

    private static func measureEndToEnd(
        model: any LanguageModel,
        drafter: any MTPDrafterModel,
        head: ClusteredOutputHead,
        promptIDs: [Int],
        decodeTokens: Int,
        log: ModelRunLog
    ) throws {
        guard let wrapped = ClusteredOutputHead.wrap(drafter: drafter, head: head, target: model) else {
            log.record("kill-criterion-3", "skip: could not wrap drafter with clustered output head")
            return
        }
        let full = try ClusteredGateHarness.runSpeculativeDecode(
            model: model, drafter: drafter, promptIDs: promptIDs, decodeTokens: decodeTokens)
        let clustered = try ClusteredGateHarness.runSpeculativeDecode(
            model: model, drafter: wrapped, promptIDs: promptIDs, decodeTokens: decodeTokens)
        let lossless = clustered.tokens == full.tokens
        let speedup = clustered.tokensPerSecond / max(full.tokensPerSecond, 1e-6)
        log.record("kill-criterion-3", String(
            format: "clusters %d probes %d tokens %d | full accept %.3f (%d/%d) %.2f tok/s | clustered accept %.3f (%d/%d) %.2f tok/s | speedup %.3fx | lossless %@",
            head.layout.clusters, head.probes, full.tokens.count,
            full.acceptanceRate, full.accepted, full.proposed, full.tokensPerSecond,
            clustered.acceptanceRate, clustered.accepted, clustered.proposed, clustered.tokensPerSecond,
            speedup, lossless ? "true" : "false"))
        #expect(lossless, "clustered draft head must remain 100% lossless after target verification")
    }

    private static func measure(
        _ context: ModelContext,
        directory: URL,
        prompts: [String],
        config: ClusteredGateRunConfig,
        log: ModelRunLog
    ) throws {
        let model = context.model
        guard let drafter = try ClusteredGateHarness.loadDrafter(directory: directory, target: model, assistantPath: config.assistantPath) else {
            log.record("skip", "no compatible MTP or Gemma 4 assistant drafter found for \(type(of: model))")
            return
        }
        guard let found = ClusteredOutputHead.draftOutputHead(for: drafter, target: model) else {
            log.record("skip", "drafter already ships a clustered head or has no readable lm_head / embed_tokens")
            return
        }
        guard let weight = found.weight else {
            log.record("skip", "unsupported head type \(found.typeName): its forward is not a plain matmul over its stored rows")
            return
        }
        let encodedPrompts = prompts.map {
            Array(WhiteningCalibrator.encodeWithBOS($0, tokenizer: context.tokenizer).prefix(ClusteredGateHarness.promptTokens))
        }
        let states = try encodedPrompts.map { try ClusteredGateHarness.targetStates(model, ids: $0) }
        let hidden = try ClusteredGateHarness.captureDrafterHidden(drafter, resolved: found, model: model, states: states)
        let projection = ClusteredGateHarness.medianMicros { eval(found.project(hidden[0..., (-1)..., 0...])) }
        let draftStep = ClusteredGateHarness.draftStepMicros(drafter, model: model, prompt: states[0])
        let sharePercent = 100 * projection / draftStep
        let kc1Verdict = sharePercent < ClusteredGateHarness.projectionShareFloorPercent ? "NO-GO" : "GO"
        log.record("share", String(
            format: "vocabulary %d x %d | output projection %.1f us | MTP draft step at M = 1 %.1f us | projection share %.1f%% | kc1_verdict %@",
            weight.rows, weight.dimensions, projection, draftStep, sharePercent, kc1Verdict))
        let exact = ClusteredGateHarness.exactTop(found.project, hidden: hidden)
        let dataset = RecallDataset(hidden: hidden, exact: exact, log: log)
        let defaultClusters = config.clusters.contains(2048) ? 2048 : config.clusters[0]
        let defaultProbes = config.probes.contains(32) ? 32 : config.probes[0]
        let defaultReduction = config.reductions.contains(.rawRows) ? .rawRows : config.reductions[0]
        var e2eHead: ClusteredOutputHead?
        for clusters in config.clusters {
            for reduction in config.reductions {
                var built = try sweep(
                    weight, clusters: clusters, reduction: reduction, probesList: config.probes, dataset: dataset)
                if clusters == defaultClusters && reduction == defaultReduction {
                    built.probes = defaultProbes
                    e2eHead = built
                }
            }
        }
        if let e2eHead {
            try measureEndToEnd(
                model: model, drafter: drafter, head: e2eHead,
                promptIDs: encodedPrompts[0], decodeTokens: config.decodeTokens, log: log)
        }
        #expect(projection > 0 && draftStep > 0)
    }

    @Test("Kill criteria 1-3 on real MTP / Gemma 4 assistant models: output projection share (15% GO/NO-GO), top-1/top-8 recall sweep, and full vs clustered end-to-end acceptance and decode tok/s",
          .enabled(if: modelPath != nil, "set BASALT_E2E=1 and BASALT_E2E_CLUSTERED_HEAD_MODEL_PATH=<model directory with an MTP or Gemma 4 assistant drafter>"))
    func killCriterion() async throws {
        let path = try #require(Self.modelPath)
        let config = ClusteredGateRunConfig.fromEnvironment()
        let log = try await ModelRunLog("clustered-head", modelPath: path)
        defer { log.releaseGPU() }
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let prompts = try ["code", "prose", "reasoning"].map {
            try String(contentsOf: root.appending(path: "benchmarks/speculative-lookup/\($0).txt"), encoding: .utf8)
        }
        await MLXInferenceEngine.registerAliases()
        let directory = URL(fileURLWithPath: path)
        let container = try await log.step("load") { try await loadModelContainer(from: directory, using: DefaultTokenizerLoader()) }
        try await log.step("measure") {
            try await container.perform { context in
                try Self.measure(context, directory: directory, prompts: prompts, config: config, log: log)
            }
        }
        Memory.clearCache()
    }
}
