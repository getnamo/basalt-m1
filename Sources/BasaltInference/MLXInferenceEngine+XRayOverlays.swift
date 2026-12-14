import Foundation
import MLX
import MLXLMCommon
import BasaltCore

extension MLXInferenceEngine {
    static let compareTokenLimit = 256

    public func intervene(_ intervention: Intervention) async throws(BasaltError) -> OverlayInfo {
        let epoch = modelEpoch
        let anatomy = try await self.anatomy()
        guard modelEpoch == epoch else { throw .inferenceError("the model changed while the intervention was checked; retry") }
        try Self.validate(intervention, against: anatomy)
        return register(intervention, description: Self.describe(intervention))
    }

    public func overlays() async -> [OverlayInfo] {
        refreshOverlays(at: Date())
        return experiments.registry.overlays.map(\.info)
    }

    public func undo(_ overlay: OverlayID) async throws(BasaltError) {
        let restored = try await undoDelta(overlay)
        guard remove(overlay) != nil || restored else {
            throw .invalidRequestStructure(details: "no overlay \(overlay.rawValue): it expired, was undone or belonged to a previous model")
        }
    }

    public func compare(_ request: CompareRequest) async throws(BasaltError) -> CompareReport {
        guard let container else { throw .inferenceHardwareFailure(reason: "MLX engine not initialized — call load() first") }
        let epoch = modelEpoch
        refreshOverlays(at: Date())
        let interventions = try self.interventions(request.overlays)
        let anatomy = try await self.anatomy()
        guard modelEpoch == epoch else { throw .inferenceError("the model changed before the comparison started; retry") }
        let prompts = request.prompts
        let maxTokens = min(max(request.maxTokens, 1), Self.compareTokenLimit)
        do {
            let rows = try await container.performEvaluating(nonSendable: ()) { context, _ in
                try prompts.map { prompt in
                    try Self.compareRow(prompt, context: context, maxTokens: maxTokens) {
                        interventions.isEmpty ? nil : InterventionProbe(interventions, anatomy: anatomy)
                    }
                }
            }
            return CompareReport(rows: rows)
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("the comparison failed: \(Self.briefly(error))")
        }
    }

    func register(_ intervention: Intervention?, description: String, lifetime: TimeInterval? = OverlayRegistry.defaultLifetime) -> OverlayInfo {
        let now = Date()
        refreshOverlays(at: now)
        let info = experiments.registry.add(intervention, description: description, at: now, lifetime: lifetime)
        journal("add", info, at: now)
        return info
    }

    @discardableResult
    func remove(_ id: OverlayID) -> OverlayRegistry.Overlay? {
        let now = Date()
        refreshOverlays(at: now)
        guard let removed = experiments.registry.remove(id) else { return nil }
        journal("undo", removed.info, at: now)
        return removed
    }

    func activeInterventions() -> [Intervention] {
        refreshOverlays(at: Date())
        return experiments.registry.overlays.compactMap(\.intervention)
    }

    private func refreshOverlays(at now: Date) {
        if experiments.epoch != modelEpoch {
            experiments.epoch = modelEpoch
            experiments.registry.removeAll()
        }
        for overlay in experiments.registry.expire(at: now) { journal("expire", overlay.info, at: now) }
    }

    private func interventions(_ ids: [OverlayID]) throws(BasaltError) -> [Intervention] {
        var found: [Intervention] = []
        for id in ids {
            guard let overlay = experiments.registry.overlays.first(where: { $0.info.id == id }) else {
                throw .invalidRequestStructure(details: "no overlay \(id.rawValue): it expired, was undone or belonged to a previous model")
            }
            if let intervention = overlay.intervention { found.append(intervention) }
        }
        return found
    }

    private func journal(_ event: String, _ info: OverlayInfo, at now: Date) {
        let fingerprint = modelFingerprint ?? PromptCacheDiskStore.fingerprint(modelDirectory: URL(fileURLWithPath: modelDescription))
        do {
            try experiments.registry.record(event, info, at: now, fingerprint: fingerprint)
        } catch {
            BasaltLogger(module: "MLXInferenceEngine").warn("The experiment journal was not written: \(Self.briefly(error))")
        }
    }

    static func validate(_ intervention: Intervention, against anatomy: ModelAnatomy) throws(BasaltError) {
        func layer(_ index: Int) throws(BasaltError) -> LayerAnatomy {
            guard anatomy.layers.indices.contains(index) else {
                throw .invalidRequestStructure(details: "layer \(index) does not exist: the model has layers 0..<\(anatomy.layers.count)")
            }
            return anatomy.layers[index]
        }
        switch intervention {
        case .steer(let index, let vector, let scale, _, let contextGate):
            _ = try layer(index)
            guard vector.count == anatomy.hiddenSize else {
                throw .invalidRequestStructure(details: "the steering vector has \(vector.count) values; the hidden size is \(anatomy.hiddenSize)")
            }
            guard scale.isFinite, vector.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "the steering vector and its scale must be finite")
            }
            if let contextGate { try contextGate.validate(hiddenSize: anatomy.hiddenSize) }
        case .ablateHead(let index, let head):
            let heads = try layer(index).heads ?? 0
            guard (0 ..< heads).contains(head) else {
                throw .invalidRequestStructure(details: "layer \(index) has \(heads) attention heads; head \(head) does not exist")
            }
        case .ablateExpert(let index, let expert):
            let experts = try layer(index).experts ?? 0
            guard (0 ..< experts).contains(expert) else {
                throw .invalidRequestStructure(details: "layer \(index) has \(experts) experts; expert \(expert) does not exist")
            }
        case .conditional(let rule):
            try validate(rule, against: anatomy)
        }
    }

    static func describe(_ intervention: Intervention) -> String {
        switch intervention {
        case .steer(let layer, let vector, let scale, let geometry, let contextGate):
            let suffix = (geometry == .geodesic ? " (geodesic)" : "") + (contextGate != nil ? " [context-gated]" : "")
            return "steer the residual after layer \(layer) by \(scale) × a \(vector.count)-value vector\(suffix)"
        case .ablateHead(let layer, let head):
            return "ablate head \(head) of layer \(layer)"
        case .ablateExpert(let layer, let expert):
            return "ablate expert \(expert) of layer \(layer)"
        case .conditional(let rule):
            return describe(rule)
        }
    }

}

extension MLXInferenceEngine {
    static func compareRow(
        _ prompt: String, context: ModelContext, maxTokens: Int, pristine: [String: AppliedDelta]? = nil, probe: () -> InterventionProbe?
    ) throws -> CompareRow {
        let ids = ModelProbe.encoded(prompt, context.tokenizer)
        guard !ids.isEmpty else { throw BasaltError.invalidRequestStructure(details: "an empty prompt has no next token to compare") }
        let stops = stopTokenIds(context)
        let reference = { () throws -> ([Int], MLXArray) in
            let tokens = try greedy(ids, context: context, probe: nil, maxTokens: maxTokens, stops: stops)
            let base = try logProbabilities(ids + tokens, from: ids.count - 1, context: context, probe: nil)
            eval(base)
            return (tokens, base)
        }
        let (baseline, base) = try pristine.map { try lifted($0, in: context.model, reference) } ?? reference()
        let overlayProbe = probe()
        let overlay = try greedy(ids, context: context, probe: overlayProbe, maxTokens: maxTokens, stops: stops)
        let steered = try logProbabilities(ids + baseline, from: ids.count - 1, context: context, probe: probe())
        let (kl, meanFR, maxFR) = LogitDrift.tensors(logP: base, logQ: steered)
        let targets = MLXArray(baseline)[0..., .newAxis]
        let basePerplexity = exp(-takeAlong(base, targets, axis: -1).mean())
        let steeredPerplexity = exp(-takeAlong(steered, targets, axis: -1).mean())
        eval(kl, meanFR, maxFR, basePerplexity, steeredPerplexity)
        func text(_ tokens: [Int]) -> String {
            context.tokenizer.decode(tokenIds: tokens.filter { !stops.contains($0) }, skipSpecialTokens: true)
        }
        var row = CompareRow(
            prompt: prompt, baselineText: text(baseline), overlayText: text(overlay), klDivergence: kl.item(Float.self),
            baselinePerplexity: basePerplexity.item(Float.self), overlayPerplexity: steeredPerplexity.item(Float.self))
        row.fisherRaoDistance = meanFR.item(Float.self)
        row.maxFisherRaoDistance = maxFR.item(Float.self)
        row.triggerRate = overlayProbe?.triggerRate
        return row
    }

    static func greedy(
        _ ids: [Int],
        context: ModelContext,
        probe: (any ForwardProbe)?,
        maxTokens: Int,
        stops: Set<Int>
    ) throws -> [Int] {
        try greedy(ids, model: context.model, probe: probe, maxTokens: maxTokens, stops: stops)
    }

    static func greedy(
        _ ids: [Int],
        model: any LanguageModel,
        probe: (any ForwardProbe)?,
        maxTokens: Int,
        stops: Set<Int>
    ) throws -> [Int] {
        let cache = try model.newCache(parameters: nil)
        var state: LMOutput.State?
        var input = ids
        var tokens: [Int] = []
        while tokens.count < maxTokens {
            let next = argMax(forward(model, probe: probe, input, cache: cache, state: &state)[0, -1], axis: -1).item(Int.self)
            tokens.append(next)
            if stops.contains(next) { break }
            input = [next]
        }
        return tokens
    }

    static func logProbabilities(
        _ path: [Int],
        from start: Int,
        context: ModelContext,
        probe: (any ForwardProbe)?
    ) throws -> MLXArray {
        try logProbabilities(path, from: start, model: context.model, probe: probe)
    }

    static func logProbabilities(
        _ path: [Int],
        from start: Int,
        model: any LanguageModel,
        probe: (any ForwardProbe)?
    ) throws -> MLXArray {
        let logits = forward(model, probe: probe, path, cache: try model.newCache(parameters: nil))[0, start ..< (path.count - 1)]
            .asType(.float32)
        return logits - logSumExp(logits, axis: -1, keepDims: true)
    }

    static func forward(_ context: ModelContext, probe: (any ForwardProbe)?, _ tokens: [Int], cache: [KVCache]) -> MLXArray {
        var state: LMOutput.State?
        return forward(context.model, probe: probe, tokens, cache: cache, state: &state)
    }

    static func forward(
        _ context: ModelContext,
        probe: (any ForwardProbe)?,
        _ tokens: [Int],
        cache: [KVCache],
        state: inout LMOutput.State?
    ) -> MLXArray {
        forward(context.model, probe: probe, tokens, cache: cache, state: &state)
    }

    static func forward(_ model: any LanguageModel, probe: (any ForwardProbe)?, _ tokens: [Int], cache: [KVCache]) -> MLXArray {
        var state: LMOutput.State?
        return forward(model, probe: probe, tokens, cache: cache, state: &state)
    }

    static func forward(
        _ model: any LanguageModel,
        probe: (any ForwardProbe)?,
        _ tokens: [Int],
        cache: [KVCache],
        state: inout LMOutput.State?
    ) -> MLXArray {
        if let probe, state == nil, let probable = model as? any BasaltProbableModel {
            return probable.forwardWithProbe(MLXArray(tokens)[.newAxis], cache: cache, probe: probe)
        }
        return withBasaltForwardProbe(probe) {
            let out = model(LMInput.Text(tokens: MLXArray(tokens)[.newAxis]), cache: cache, state: state)
            state = out.state
            return out.logits
        }
    }
}

package protocol BasaltProbableModel {
    func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray
}

final class InterventionProbe: ForwardProbe {
    private let steering: [Int: [SteerStep]]
    private let heads: [Int: MLXArray]
    private let experts: [Int: MLXArray]
    let conditions: [ConditionalEdit]

    init(_ interventions: [Intervention], anatomy: ModelAnatomy) {
        var steering: [Int: [SteerStep]] = [:], heads: [Int: [Bool]] = [:], experts: [Int: [Bool]] = [:]
        var conditions: [ConditionalEdit] = []
        for intervention in interventions {
            switch intervention {
            case .steer(let layer, let vector, let scale, let geometry, let contextGate):
                steering[layer, default: []].append(SteerStep(direction: MLXArray(vector), scale: scale, geometry: geometry, contextGate: contextGate))
            case .ablateHead(let layer, let head):
                heads[layer, default: Array(repeating: true, count: anatomy.layers[layer].heads ?? 0)][head] = false
            case .ablateExpert(let layer, let expert):
                experts[layer, default: Array(repeating: true, count: anatomy.layers[layer].experts ?? 0)][expert] = false
            case .conditional(let rule):
                conditions.append(ConditionalEdit(rule, anatomy: anatomy))
            }
        }
        self.steering = steering
        self.heads = heads.mapValues { MLXArray($0).asType(.float32) }
        self.experts = experts.mapValues { MLXArray($0).asType(.float32) }
        self.conditions = conditions
    }

    var triggerRate: Float? { conditions.compactMap(\.gate.rate).max() }

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        let steered = (steering[layer] ?? []).reduce(hidden) { GeodesicSteer.apply(hidden: $0, step: $1) }
        return conditions.reduce(steered) { $1.residual(layer: layer, $0) }
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {}

    func wantsAttention(layer: Int) -> Bool { false }

    func headMask(layer: Int) -> MLXArray? {
        Self.product([heads[layer]] + conditions.map { $0.headMask(layer: layer) })
    }

    func routerLogits(layer: Int, _ logits: MLXArray) {}

    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {
        for condition in conditions { condition.routed(layer: layer, indices: indices, gates: gates) }
    }

    func expertMask(layer: Int) -> MLXArray? {
        Self.product([experts[layer]] + conditions.map { $0.expertMask(layer: layer) })
    }

    static func product(_ masks: [MLXArray?]) -> MLXArray? {
        masks.compactMap { $0 }.reduce(nil) { product, mask in product.map { $0 * mask } ?? mask }
    }
}
