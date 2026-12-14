import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

private struct ConceptControlPlan: Sendable {
    let cbaePath: String
    let layerIndex: Int
    let hiddenDim: Int
    let unit: [Float]
    let norm: Float
    let orthogonality: Double
    let resolvedDeltas: [ConceptDelta]
    let beforeImpacts: [ConceptLogitImpact]
    let usablePrompt: String?
    let promptTokens: [Int]?
    let baselineLogProbs: [Float]?
    let baselineTopTokenId: Int?
    let heldOut: [String]
}

private struct ConceptGateOutcome: Sendable {
    let gateReport: GateReport
    let antiSteeringCheck: GateCheck?
    let afterImpacts: [ConceptLogitImpact]
    let klDivergence: Float?
    let steeredTopTokenId: Int?
}

extension MLXInferenceEngine {
    public func runConceptControl(_ request: ConceptControlRequest) async throws(BasaltError) -> ConceptControlReport {
        guard let container else { throw .modelNotLoaded }
        try request.validate(prefix: "cbae")
        if let clearId = request.clearOverlayId {
            return try await clearConceptOverlay(clearId, request: request, container: container)
        }
        let deltaMap = try ConceptDeltaParser.validate(request.deltas, prefix: "cbae")
        let epoch = modelEpoch
        let anatomy = try await self.anatomy()
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("cbae: the model changed while inspecting anatomy; retry")
        }
        let plan = try await Self.labRun(container, "concept controller prepare") { context in
            try Self.prepareConceptPlan(request, deltaMap: deltaMap, anatomy: anatomy, context: context)
        }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("cbae: the model changed while preparing concept control; retry")
        }
        switch request.mode {
        case .geodesic:
            return try await applyGeodesicConcept(request, plan: plan, anatomy: anatomy, container: container, epoch: epoch)
        case .rankOne:
            return try await applyRankOneConcept(request, plan: plan, container: container, epoch: epoch)
        }
    }

    public func undoConceptOverlay(_ overlayId: OverlayID) async throws(BasaltError) {
        guard let container else { throw .modelNotLoaded }
        let epoch = modelEpoch
        try await undo(overlayId)
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("cbae: the model changed while undoing concept overlay; retry")
        }
        await invalidateCompiledTraces(in: container)
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("cbae: the model changed after undoing concept overlay; retry")
        }
    }

    private func clearConceptOverlay(
        _ overlayId: OverlayID,
        request: ConceptControlRequest,
        container: ModelContainer
    ) async throws(BasaltError) -> ConceptControlReport {
        let epoch = modelEpoch
        try await undoConceptOverlay(overlayId)
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("cbae: the model changed while clearing concept overlay; retry")
        }
        var report = ConceptControlReport(
            cbaePath: request.cbaePath,
            mode: request.mode,
            layerIndex: request.layerIndex ?? 0,
            appliedDeltas: [],
            modelEpoch: UInt64(max(0, epoch.rawValue))
        )
        report.cleared = true
        return report
    }
}

private extension MLXInferenceEngine {
    func applyGeodesicConcept(
        _ request: ConceptControlRequest,
        plan: ConceptControlPlan,
        anatomy: ModelAnatomy,
        container: ModelContainer,
        epoch: ModelEpoch
    ) async throws(BasaltError) -> ConceptControlReport {
        let intervention = Intervention.steer(
            layer: plan.layerIndex,
            vector: plan.unit,
            scale: plan.norm,
            geometry: .geodesic,
            contextGate: request.contextGate
        )
        let overlay = try await intervene(intervention)
        guard self.container === container, modelEpoch == epoch else {
            await rollbackConceptOverlay(overlay.id, container: container)
            throw .inferenceError("cbae: the model changed while registering geodesic overlay; retry")
        }
        await invalidateCompiledTraces(in: container)
        guard self.container === container, modelEpoch == epoch else {
            await rollbackConceptOverlay(overlay.id, container: container)
            throw .inferenceError("cbae: the model changed after invalidating compiled traces; retry")
        }
        let live = modelFacts.deltas.filter { !$0.value.slice.isEmpty || $0.value.pack != nil || !$0.value.baseTensors.isEmpty }
        let outcome: ConceptGateOutcome
        do throws(BasaltError) {
            outcome = try await Self.labRun(container, "concept controller gate") { context in
                try Self.evaluateGeodesicConcept(plan: plan, request: request, anatomy: anatomy, live: live, context: context)
            }
        } catch {
            await rollbackConceptOverlay(overlay.id, container: container)
            throw error
        }
        guard self.container === container, modelEpoch == epoch else {
            await rollbackConceptOverlay(overlay.id, container: container)
            throw .inferenceError("cbae: the model changed while gating geodesic overlay; retry")
        }
        guard outcome.gateReport.passed else {
            await rollbackConceptOverlay(overlay.id, container: container)
            return Self.buildControlReport(plan: plan, mode: .geodesic, epoch: epoch, overlay: nil, outcome: outcome)
        }
        return Self.buildControlReport(plan: plan, mode: .geodesic, epoch: epoch, overlay: overlay, outcome: outcome)
    }

    func applyRankOneConcept(
        _ request: ConceptControlRequest,
        plan: ConceptControlPlan,
        container: ModelContainer,
        epoch: ModelEpoch
    ) async throws(BasaltError) -> ConceptControlReport {
        let gateReq = GateRequest(heldOut: plan.heldOut, maxKL: request.maxKL, maxPerplexityRise: request.maxPerplexityRise)
        var commit = SteeringCommit(layer: plan.layerIndex, direction: plan.unit, scale: plan.norm, gate: gateReq)
        commit.positive = plan.usablePrompt.map { [$0] } ?? plan.heldOut
        commit.polarityProbes = request.polarityProbes
        commit.maxAntiSteeringRate = request.maxAntiSteeringRate
        let verdict = try await commitSteering(commit)
        guard self.container === container, modelEpoch == epoch else {
            if let overlay = verdict.overlay {
                await rollbackConceptOverlay(overlay.id, container: container)
            }
            throw .inferenceError("cbae: the model changed while applying rank-1 concept overlay; retry")
        }
        await invalidateCompiledTraces(in: container)
        guard self.container === container, modelEpoch == epoch else {
            if let overlay = verdict.overlay {
                await rollbackConceptOverlay(overlay.id, container: container)
            }
            throw .inferenceError("cbae: the model changed after invalidating compiled traces; retry")
        }
        let antiCheck = verdict.report?.checks.first { $0.name == "anti-steering rate" }
        guard let overlay = verdict.overlay else {
            let outcome = ConceptGateOutcome(
                gateReport: verdict.report ?? GateReport(checks: []),
                antiSteeringCheck: antiCheck,
                afterImpacts: [],
                klDivergence: nil,
                steeredTopTokenId: nil
            )
            return Self.buildControlReport(plan: plan, mode: .rankOne, epoch: epoch, overlay: nil, outcome: outcome)
        }
        let post: (afterImpacts: [ConceptLogitImpact], kl: Float?, steeredTop: Int?)
        do throws(BasaltError) {
            post = try await Self.labRun(container, "concept controller post metrics") { context in
                try Self.evaluateRankOnePost(plan: plan, request: request, context: context)
            }
        } catch {
            await rollbackConceptOverlay(overlay.id, container: container)
            throw error
        }
        guard self.container === container, modelEpoch == epoch else {
            await rollbackConceptOverlay(overlay.id, container: container)
            throw .inferenceError("cbae: the model changed while measuring rank-1 concept overlay; retry")
        }
        let outcome = ConceptGateOutcome(
            gateReport: verdict.report ?? GateReport(checks: []),
            antiSteeringCheck: antiCheck,
            afterImpacts: post.afterImpacts,
            klDivergence: post.kl,
            steeredTopTokenId: post.steeredTop
        )
        return Self.buildControlReport(plan: plan, mode: .rankOne, epoch: epoch, overlay: overlay, outcome: outcome)
    }

    func rollbackConceptOverlay(_ overlayId: OverlayID, container: ModelContainer) async {
        await withTaskCancellationShield {
            try? await undo(overlayId)
            await invalidateCompiledTraces(in: container)
        }
    }

    func invalidateCompiledTraces(in container: ModelContainer) async {
        await container.perform { context in
            context.model.invalidateCompiledTraces()
        }
    }
}

private extension MLXInferenceEngine {
    static func prepareConceptPlan(
        _ request: ConceptControlRequest,
        deltaMap: [String: Float],
        anatomy: ModelAnatomy,
        context: ModelContext
    ) throws -> ConceptControlPlan {
        let (norm, hiddenDim) = try ForwardHiddenExtractor.validateSupport(model: context.model, prefix: "cbae")
        let ae = try ConceptBottleneckAE.load(from: request.cbaePath, expectedInputDim: hiddenDim)
        let layerIndex = request.layerIndex ?? ae.config.layerIndex
        guard (0 ..< anatomy.layers.count).contains(layerIndex) else {
            throw BasaltError.invalidRequestStructure(details: "cbae: layer \(layerIndex) outside 0..<\(anatomy.layers.count)")
        }
        if let contextGate = request.contextGate {
            try contextGate.validate(hiddenSize: hiddenDim)
        }
        let steering = try ae.steeringVector(for: deltaMap)
        let usablePrompt = request.prompt.flatMap {
            let trimmed = $0.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? nil : trimmed
        }
        let heldOut = request.heldOut.isEmpty ? [usablePrompt ?? "Hello"] : request.heldOut
        var promptTokens: [Int]?
        var beforeImpacts: [ConceptLogitImpact] = []
        var baselineLogProbs: [Float]?
        var baselineTopTokenId: Int?
        if let prompt = usablePrompt {
            let tokens = try tokenizeConceptPrompt(prompt, maxSeqLen: request.maxSeqLen, context: context)
            let measured = try measureConceptPrompt(
                tokens: tokens,
                ae: ae,
                norm: norm,
                intervention: nil,
                context: context,
                topK: request.topKConcepts
            )
            promptTokens = tokens
            beforeImpacts = measured.impacts
            baselineLogProbs = measured.logProbs
            baselineTopTokenId = measured.topToken
        }
        Memory.clearCache()
        return ConceptControlPlan(
            cbaePath: request.cbaePath,
            layerIndex: layerIndex,
            hiddenDim: hiddenDim,
            unit: steering.unit,
            norm: steering.norm,
            orthogonality: steering.orthogonality,
            resolvedDeltas: steering.resolved,
            beforeImpacts: beforeImpacts,
            usablePrompt: usablePrompt,
            promptTokens: promptTokens,
            baselineLogProbs: baselineLogProbs,
            baselineTopTokenId: baselineTopTokenId,
            heldOut: heldOut
        )
    }

    static func evaluateGeodesicConcept(
        plan: ConceptControlPlan,
        request: ConceptControlRequest,
        anatomy: ModelAnatomy,
        live: [String: AppliedDelta],
        context: ModelContext
    ) throws -> ConceptGateOutcome {
        let intervention = Intervention.steer(
            layer: plan.layerIndex,
            vector: plan.unit,
            scale: plan.norm,
            geometry: .geodesic,
            contextGate: request.contextGate
        )
        let gateReq = GateRequest(heldOut: plan.heldOut, maxKL: request.maxKL, maxPerplexityRise: request.maxPerplexityRise)
        let rows = try plan.heldOut.map { prompt in
            try compareRow(prompt, context: context, maxTokens: gateTokens, pristine: live) {
                InterventionProbe([intervention], anatomy: anatomy)
            }
        }
        var checks = heldOutChecks(rows, gateReq)
        var antiCheck: GateCheck?
        if let maxAnti = request.maxAntiSteeringRate {
            let probes = request.polarityProbes ?? PolarityProbe.expand(plan.heldOut)
            let check = try antiSteeringConceptCheck(
                intervention: intervention,
                probes: probes,
                anatomy: anatomy,
                maxRate: maxAnti,
                scale: plan.norm,
                context: context
            )
            antiCheck = check
            checks.append(check)
        }
        let sanitizedRows = rows.map(finite)
        let gateReport = GateReport(checks: checks, compare: sanitizedRows.isEmpty ? nil : CompareReport(rows: sanitizedRows))
        let post = try measurePostPrompt(plan: plan, request: request, probe: InterventionProbe([intervention], anatomy: anatomy), context: context)
        Memory.clearCache()
        return ConceptGateOutcome(
            gateReport: gateReport,
            antiSteeringCheck: antiCheck,
            afterImpacts: post.afterImpacts,
            klDivergence: post.kl,
            steeredTopTokenId: post.steeredTop
        )
    }

    static func evaluateRankOnePost(
        plan: ConceptControlPlan,
        request: ConceptControlRequest,
        context: ModelContext
    ) throws -> (afterImpacts: [ConceptLogitImpact], kl: Float?, steeredTop: Int?) {
        let post = try measurePostPrompt(plan: plan, request: request, probe: nil, context: context)
        Memory.clearCache()
        return post
    }

    static func measurePostPrompt(
        plan: ConceptControlPlan,
        request: ConceptControlRequest,
        probe: InterventionProbe?,
        context: ModelContext
    ) throws -> (afterImpacts: [ConceptLogitImpact], kl: Float?, steeredTop: Int?) {
        guard let tokens = plan.promptTokens else { return ([], nil, nil) }
        let (norm, hiddenDim) = try ForwardHiddenExtractor.validateSupport(model: context.model, prefix: "cbae")
        let ae = try ConceptBottleneckAE.load(from: plan.cbaePath, expectedInputDim: hiddenDim)
        let measured = try measureConceptPrompt(
            tokens: tokens,
            ae: ae,
            norm: norm,
            intervention: probe,
            context: context,
            topK: request.topKConcepts
        )
        var kl: Float?
        if let base = plan.baselineLogProbs {
            let drift = LogitDrift.metrics(logP: MLXArray(base), logQ: MLXArray(measured.logProbs))
            kl = drift.klDivergence.isFinite ? drift.klDivergence : .greatestFiniteMagnitude
        }
        return (measured.impacts, kl, measured.topToken)
    }
}

private extension MLXInferenceEngine {
    static func antiSteeringConceptCheck(
        intervention: Intervention,
        probes: [PolarityProbe],
        anatomy: ModelAnatomy,
        maxRate: Float,
        scale: Float,
        context: ModelContext
    ) throws -> GateCheck {
        let probeIds = try encode(probes.map(\.prompt), tokenizer: context.tokenizer)
        let baseProbs = try probeIds.map { try probeLastLogProbs($0, probe: nil, context: context) }
        let steeredProbs = try probeIds.map {
            try probeLastLogProbs($0, probe: InterventionProbe([intervention], anatomy: anatomy), context: context)
        }
        let pair = ContrastSearch.shiftTokenPair(baseline: baseProbs, steered: steeredProbs, scale: scale)
        let baseLD = baseProbs.map { ContrastSearch.logitDiff($0, pair: pair) }
        let steeredLD = steeredProbs.map { ContrastSearch.logitDiff($0, pair: pair) }
        let meanDelta = (steeredLD.reduce(0, +) - baseLD.reduce(0, +)) / Float(max(probeIds.count, 1))
        let refSlope = Swift.abs(scale) > 1e-12 ? meanDelta / scale : 0
        let summary = AntiSteeringGuard.summarize(
            baseline: baseLD,
            trials: [(scale: scale, steered: steeredLD)],
            kinds: probes.map(\.kind),
            referenceSlope: refSlope
        )
        return AntiSteeringGuard.gateCheck(rate: summary.antiSteeringRate, limit: maxRate)
    }

    static func probeLastLogProbs(_ ids: [Int], probe: (any ForwardProbe)?, context: ModelContext) throws -> MLXArray {
        let logits = forward(context, probe: probe, ids, cache: try context.model.newCache(parameters: nil))
        let last = logits[0, ids.count - 1].asType(.float32)
        let logP = last - logSumExp(last, axis: -1)
        eval(logP)
        return logP
    }

    static func tokenizeConceptPrompt(
        _ prompt: String,
        maxSeqLen: Int,
        context: ModelContext
    ) throws -> [Int] {
        let ids = ModelProbe.encoded(prompt, context.tokenizer)
        let trimmed = Array(ids.prefix(maxSeqLen))
        let vocab = vocabularySize(context.model)
        guard !trimmed.isEmpty, trimmed.allSatisfy({ $0 >= 0 && $0 < vocab }) else {
            throw BasaltError.invalidRequestStructure(details: "cbae: prompt tokenized to empty or out-of-vocabulary sequence")
        }
        return trimmed
    }

    static func measureConceptPrompt(
        tokens: [Int],
        ae: ConceptBottleneckAE,
        norm: any UnaryLayer,
        intervention: InterventionProbe?,
        context: ModelContext,
        topK: Int
    ) throws -> (impacts: [ConceptLogitImpact], logProbs: [Float], topToken: Int) {
        let probe = ConceptCompositeProbe(intervention)
        let cache = try context.model.newCache(parameters: nil)
        let logits = forward(context.model, probe: probe, tokens, cache: cache)
        guard let residual = probe.hidden else {
            throw BasaltError.invalidRequestStructure(details: "cbae: architecture reported no residual hidden state to ForwardProbe")
        }
        let lastSlice = residual[0 ..< 1, (tokens.count - 1) ..< tokens.count]
        let hidden = norm(lastSlice)[0, 0].asType(.float32)
        let lastLogits = logits[0, tokens.count - 1].asType(.float32)
        let logP = lastLogits - logSumExp(lastLogits, axis: -1)
        let topIdx = argMax(lastLogits, axis: -1)
        eval(hidden, logP, topIdx)
        let readout = linearReadout(of: context.model) ?? { $0 }
        let impacts = try ae.conceptLogitContributions(hidden: hidden, readout: readout, topK: topK)
        return (impacts, logP.asArray(Float.self), topIdx.item(Int.self))
    }

    static func linearReadout(of model: Module) -> ((MLXArray) -> MLXArray)? {
        let modules: [(path: String, name: String?, module: Module)] = model.namedModules()
            .map { (path: $0.0, name: $0.0.split(separator: ".").last.map(String.init), module: $0.1) }
            .sorted { $0.path.split(separator: ".").count < $1.path.split(separator: ".").count }
        if let head = modules.first(where: { $0.name == "lm_head" })?.module as? Linear {
            return { head($0) }
        }
        if let embed = ["embed_tokens", "embeddings", "word_embeddings"].lazy.compactMap({ target in
            modules.first { $0.name == target && $0.module is Embedding }?.module as? Embedding
        }).first {
            return { embed.asLinear($0) }
        }
        return nil
    }

    static func buildControlReport(
        plan: ConceptControlPlan,
        mode: ConceptControlMode,
        epoch: ModelEpoch,
        overlay: OverlayInfo?,
        outcome: ConceptGateOutcome
    ) -> ConceptControlReport {
        var report = ConceptControlReport(
            cbaePath: plan.cbaePath,
            mode: mode,
            layerIndex: plan.layerIndex,
            appliedDeltas: plan.resolvedDeltas,
            modelEpoch: UInt64(max(0, epoch.rawValue))
        )
        report.mixNorm = plan.norm
        report.orthogonalityScore = plan.orthogonality
        report.overlay = overlay
        report.gateReport = outcome.gateReport
        report.antiSteeringCheck = outcome.antiSteeringCheck
        report.activeConceptsBefore = plan.beforeImpacts
        report.activeConceptsAfter = outcome.afterImpacts
        report.klDivergence = outcome.klDivergence
        report.baselineTopTokenId = plan.baselineTopTokenId
        report.steeredTopTokenId = outcome.steeredTopTokenId
        return report
    }
}

private final class ConceptCompositeProbe: ForwardProbe {
    private let intervention: InterventionProbe?
    private(set) var hidden: MLXArray?

    init(_ intervention: InterventionProbe?) {
        self.intervention = intervention
    }

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        let edited = intervention?.residual(layer: layer, hidden) ?? hidden
        self.hidden = edited
        return edited
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { intervention?.headMask(layer: layer) }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {
        intervention?.routerTopK(layer: layer, indices: indices, gates: gates)
    }
    func expertMask(layer: Int) -> MLXArray? { intervention?.expertMask(layer: layer) }
}
