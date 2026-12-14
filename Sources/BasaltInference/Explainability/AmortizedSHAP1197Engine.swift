import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers

public final class FastSHAPMLXHead1197: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    public let featureCount: Int

    public init(inputDim: Int, hiddenDim: Int = 64, featureCount: Int) {
        self.featureCount = featureCount
        _fc1.wrappedValue = Linear(inputDim, hiddenDim)
        _fc2.wrappedValue = Linear(hiddenDim, featureCount)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray, delta: MLXArray) -> MLXArray {
        let raw = fc2(gelu(fc1(x.asType(.float32))))
        let sumPred = raw.sum(axis: -1, keepDims: true)
        let shift = (delta.asType(.float32) - sumPred) / Float(Swift.max(1, featureCount))
        return raw + shift
    }
}

public final class InstaSHAPMLXModule1197: Module {
    @ParameterInfo(key: "w1") var w1: MLXArray
    @ParameterInfo(key: "b1") var b1: MLXArray
    @ParameterInfo(key: "w2") var w2: MLXArray
    @ParameterInfo(key: "b2") var b2: MLXArray
    @ParameterInfo(key: "intercept") var intercept: MLXArray
    public let featureCount: Int

    public init(featureCount: Int, hiddenDim: Int = 32, seed: UInt64 = 42) {
        self.featureCount = featureCount
        let k1 = MLXRandom.key(seed)
        let k2 = MLXRandom.key(seed &+ 1)
        _w1.wrappedValue = (MLXRandom.normal([featureCount, hiddenDim], key: k1) * 0.2).asType(.float32)
        _b1.wrappedValue = MLXArray.zeros([featureCount, hiddenDim], dtype: .float32)
        _w2.wrappedValue = (MLXRandom.normal([featureCount, hiddenDim], key: k2) * 0.2).asType(.float32)
        _b2.wrappedValue = MLXArray.zeros([featureCount], dtype: .float32)
        _intercept.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        super.init()
    }

    public func shapeContributions(_ x: MLXArray) -> MLXArray {
        let expanded = x.asType(.float32).expandedDimensions(axis: -1)
        let hidden = gelu(expanded * w1 + b1)
        return (hidden * w2).sum(axis: -1) + b2
    }

    public func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        let shapes = shapeContributions(x)
        return intercept + (shapes * mask.asType(.float32)).sum(axis: -1)
    }
}

public struct MLXAmortizedTrainingResult1197: Sendable, Equatable {
    public var attributions: [[Double]]
    public var lossHistory: [Double]
    public var gamDiagnostic: GAMFidelityDiagnostic?

    public init(
        attributions: [[Double]],
        lossHistory: [Double],
        gamDiagnostic: GAMFidelityDiagnostic? = nil
    ) {
        self.attributions = attributions
        self.lossHistory = lossHistory
        self.gamDiagnostic = gamDiagnostic
    }
}

public enum AmortizedSHAP1197Engine: Sendable {
    public static func trainFastSHAPOnMLXModel(
        inputs: MLXArray,
        baseline: MLXArray,
        config: AmortizedTrainingConfig = AmortizedTrainingConfig(),
        modelEval: (MLXArray) -> MLXArray
    ) throws(BasaltError) -> MLXAmortizedTrainingResult1197 {
        guard inputs.ndim == 2, inputs.dim(0) >= 1, inputs.dim(1) >= 1 else {
            throw .invalidRequestStructure(details: "trainFastSHAPOnMLXModel requires 2D inputs [N, D]")
        }
        let n = inputs.dim(0)
        let d = inputs.dim(1)
        let x32 = inputs.asType(.float32)
        let baseRow = baseline.reshaped([1, d]).asType(.float32)
        let baseBatch = broadcast(baseRow, to: [n, d])
        let vEmpty = modelEval(baseBatch).reshaped([n]).asType(.float32)
        let vFull = modelEval(x32).reshaped([n]).asType(.float32)
        let delta = (vFull - vEmpty).reshaped([n, 1])
        eval(vEmpty, vFull, delta)
        let (masks, weights) = sampleShapleyMaskBatch(featureCount: d, batchCount: Swift.max(64, n * 16), seed: config.seed)
        let head = FastSHAPMLXHead1197(inputDim: d, hiddenDim: 64, featureCount: d)
        let batch = MLXTrainingBatch1197(
            inputs: x32, baseBatch: baseBatch, vEmpty: vEmpty, delta: delta, masks: masks, weights: weights
        )
        let losses = try runFastSHAPTraining(head: head, batch: batch, config: config, modelEval: modelEval)
        let preds = head(x32, delta: delta)
        eval(preds)
        return MLXAmortizedTrainingResult1197(attributions: extractRows(preds, rows: n, cols: d), lossHistory: losses)
    }

    public static func trainInstaSHAPOnMLXModel(
        inputs: MLXArray,
        baseline: MLXArray,
        config: AmortizedTrainingConfig = AmortizedTrainingConfig(),
        modelEval: (MLXArray) -> MLXArray
    ) throws(BasaltError) -> MLXAmortizedTrainingResult1197 {
        guard inputs.ndim == 2, inputs.dim(0) >= 1, inputs.dim(1) >= 1 else {
            throw .invalidRequestStructure(details: "trainInstaSHAPOnMLXModel requires 2D inputs [N, D]")
        }
        let n = inputs.dim(0)
        let d = inputs.dim(1)
        let x32 = inputs.asType(.float32)
        let baseRow = baseline.reshaped([1, d]).asType(.float32)
        let baseBatch = broadcast(baseRow, to: [n, d])
        let (masks, weights) = sampleShapleyMaskBatch(featureCount: d, batchCount: Swift.max(64, n * 16), seed: config.seed)
        let module = InstaSHAPMLXModule1197(featureCount: d, hiddenDim: 32, seed: config.seed)
        let batch = MLXTrainingBatch1197(
            inputs: x32, baseBatch: baseBatch, vEmpty: MLXArray.zeros([n]), delta: MLXArray.zeros([n, 1]),
            masks: masks, weights: weights
        )
        let losses = try runInstaSHAPTraining(module: module, batch: batch, config: config, modelEval: modelEval)
        let shapes = module.shapeContributions(x32) - module.shapeContributions(baseBatch)
        let diagnostic = try evaluateGAMFidelity(
            module: module, batch: batch, threshold: config.gamR2Threshold, modelEval: modelEval
        )
        eval(shapes)
        return MLXAmortizedTrainingResult1197(
            attributions: extractRows(shapes, rows: n, cols: d),
            lossHistory: losses,
            gamDiagnostic: diagnostic
        )
    }

    package static func explain(
        model: any LanguageModel,
        tokenizer: any MLXLMCommon.Tokenizer,
        request: AmortizedExplainRequest
    ) throws(BasaltError) -> AmortizedExplainReport {
        try request.validate()
        if request.game != nil {
            return try AmortizedSHAP1197Core.explainInline(request)
        }
        let spans = request.resolvedSpans()
        let vocab = MLXInferenceEngine.vocabularySize(model)
        let fallbackID = Swift.max(0, Swift.min(vocab - 1, tokenizer.eosTokenId ?? tokenizer.unknownTokenId ?? 0))
        let grandIDs = LanguageModelCoalitionScorer1197.encodePrompt(
            spans.joined(separator: " "), tokenizer: tokenizer, fallbackTokenID: fallbackID
        )
        let objective = try LanguageModelCoalitionScorer1197.resolveObjective(
            request: request, model: model, tokenizer: tokenizer, grandIDs: grandIDs, vocabSize: vocab
        )
        let plan = try LanguageModelCoalitionScorer1197.buildPlan(featureCount: spans.count, request: request)
        var observations: [CoalitionObservation] = []
        observations.reserveCapacity(plan.coalitions.count)
        for (mask, weight) in zip(plan.coalitions, plan.weights) {
            if Task.isCancelled { throw .cancelled }
            let text = LanguageModelCoalitionScorer1197.renderCoalition(mask, spans: spans, baselineText: request.baselineText)
            let promptIDs = LanguageModelCoalitionScorer1197.encodePrompt(text, tokenizer: tokenizer, fallbackTokenID: fallbackID)
            let value = try LanguageModelCoalitionScorer1197.evaluateObjective(objective, model: model, promptIDs: promptIDs)
            observations.append(CoalitionObservation(mask: mask, value: value, weight: weight))
        }
        return try AmortizedSHAP1197Core.solveObservations(
            observations, featureCount: spans.count, labels: spans, request: request, isExact: plan.isExact
        )
    }
}

private struct MLXTrainingBatch1197 {
    let inputs: MLXArray
    let baseBatch: MLXArray
    let vEmpty: MLXArray
    let delta: MLXArray
    let masks: [[Float]]
    let weights: [Float]
}

private struct MaskMiniBatch1197 {
    let xRep: MLXArray
    let deltaRep: MLXArray
    let vEmptyRep: MLXArray
    let maskBatch: MLXArray
    let wBatch: MLXArray
    let maskedInput: MLXArray
    let totalCount: Int
}

extension AmortizedSHAP1197Engine {
    private static func selectMaskBatch(batch: MLXTrainingBatch1197, rng: inout SplitMix64) -> MaskMiniBatch1197 {
        let count = batch.masks.count
        let n = batch.inputs.dim(0)
        let d = batch.inputs.dim(1)
        let picks: [Int]
        if count <= 16 {
            picks = Array(0 ..< count)
        } else {
            let m = Swift.min(8, count)
            picks = (0 ..< m).map { _ in Int(rng.next() % UInt64(count)) }
        }
        let m = picks.count
        let total = m * n
        let xRep = concatenated(Array(repeating: batch.inputs, count: m), axis: 0)
        let baseRep = concatenated(Array(repeating: batch.baseBatch, count: m), axis: 0)
        let deltaRep = concatenated(Array(repeating: batch.delta, count: m), axis: 0)
        let vEmptyRep = concatenated(Array(repeating: batch.vEmpty, count: m), axis: 0)
        var flatMasks: [Float] = []
        flatMasks.reserveCapacity(m * d)
        var pickWeights: [Float] = []
        pickWeights.reserveCapacity(m)
        for pick in picks {
            flatMasks.append(contentsOf: batch.masks[pick])
            pickWeights.append(batch.weights[pick])
        }
        let maskBatch = broadcast(MLXArray(flatMasks).reshaped([m, 1, d]), to: [m, n, d]).reshaped([total, d])
        let wBatch = broadcast(MLXArray(pickWeights).reshaped([m, 1]), to: [m, n]).reshaped([total])
        let maskedInput = xRep * maskBatch + baseRep * (1.0 - maskBatch)
        return MaskMiniBatch1197(
            xRep: xRep, deltaRep: deltaRep, vEmptyRep: vEmptyRep,
            maskBatch: maskBatch, wBatch: wBatch, maskedInput: maskedInput, totalCount: total
        )
    }

    private static func runFastSHAPTraining(
        head: FastSHAPMLXHead1197,
        batch: MLXTrainingBatch1197,
        config: AmortizedTrainingConfig,
        modelEval: (MLXArray) -> MLXArray
    ) throws(BasaltError) -> [Double] {
        let optimizer = AdamW(learningRate: Float(config.learningRate), weightDecay: Float(config.l2Decay))
        let stepFn = valueAndGrad(model: head) { mod, arrays in
            let phi = mod(arrays[0], delta: arrays[1])
            let pred = (phi * arrays[2]).sum(axis: -1)
            let w = arrays[4]
            return [(w * square(pred - arrays[3])).sum() / MLX.maximum(MLXArray(1e-6), w.sum())]
        }
        var rng = SplitMix64(seed: config.seed)
        var losses: [Double] = []
        losses.reserveCapacity(config.epochs)
        for step in 0 ..< config.epochs {
            let mb = selectMaskBatch(batch: batch, rng: &rng)
            let target = modelEval(mb.maskedInput).reshaped([mb.totalCount]).asType(.float32) - mb.vEmptyRep
            let (vals, grads) = stepFn(head, [mb.xRep, mb.deltaRep, mb.maskBatch, target, mb.wBatch])
            optimizer.update(model: head, gradients: grads)
            eval(head, optimizer, vals)
            let l = Double(vals[0].item(Float.self))
            guard l.isFinite else { throw .inferenceError("FastSHAP MLX training produced non-finite loss at step \(step)") }
            losses.append(l)
        }
        return losses
    }

    private static func runInstaSHAPTraining(
        module: InstaSHAPMLXModule1197,
        batch: MLXTrainingBatch1197,
        config: AmortizedTrainingConfig,
        modelEval: (MLXArray) -> MLXArray
    ) throws(BasaltError) -> [Double] {
        let optimizer = AdamW(learningRate: Float(config.learningRate), weightDecay: Float(config.l2Decay))
        let stepFn = valueAndGrad(model: module) { mod, arrays in
            let pred = mod(arrays[0], mask: arrays[1])
            let w = arrays[3]
            return [(w * square(pred - arrays[2])).sum() / MLX.maximum(MLXArray(1e-6), w.sum())]
        }
        var rng = SplitMix64(seed: config.seed)
        var losses: [Double] = []
        losses.reserveCapacity(config.epochs)
        for step in 0 ..< config.epochs {
            let mb = selectMaskBatch(batch: batch, rng: &rng)
            let target = modelEval(mb.maskedInput).reshaped([mb.totalCount]).asType(.float32)
            let (vals, grads) = stepFn(module, [mb.xRep, mb.maskBatch, target, mb.wBatch])
            optimizer.update(model: module, gradients: grads)
            eval(module, optimizer, vals)
            let l = Double(vals[0].item(Float.self))
            guard l.isFinite else { throw .inferenceError("InstaSHAP MLX training produced non-finite loss at step \(step)") }
            losses.append(l)
        }
        return losses
    }

    private static func evaluateGAMFidelity(
        module: InstaSHAPMLXModule1197,
        batch: MLXTrainingBatch1197,
        threshold: Double,
        modelEval: (MLXArray) -> MLXArray
    ) throws(BasaltError) -> GAMFidelityDiagnostic {
        let n = batch.inputs.dim(0)
        let d = batch.inputs.dim(1)
        var preds: [Double] = []
        var targets: [Double] = []
        var wOut: [Double] = []
        for (maskVec, w) in zip(batch.masks.prefix(32), batch.weights.prefix(32)) {
            let maskBatch = broadcast(MLXArray(maskVec).reshaped([1, d]), to: [n, d])
            let maskedInput = batch.inputs * maskBatch + batch.baseBatch * (1.0 - maskBatch)
            let yPred = module(batch.inputs, mask: maskBatch)
            let yTrue = modelEval(maskedInput).reshaped([n]).asType(.float32)
            eval(yPred, yTrue)
            preds.append(contentsOf: yPred.asArray(Float.self).map(Double.init))
            targets.append(contentsOf: yTrue.asArray(Float.self).map(Double.init))
            wOut.append(contentsOf: Array(repeating: Double(w), count: n))
        }
        return GAMFidelityCheck1197.evaluate(predictions: preds, targets: targets, weights: wOut, threshold: threshold)
    }

    private static func sampleShapleyMaskBatch(
        featureCount d: Int,
        batchCount: Int,
        seed: UInt64
    ) -> (masks: [[Float]], weights: [Float]) {
        if let plan = try? CoalitionSampler.sample(
            featureCount: d, budget: Swift.min(batchCount, ExplainabilityLimits.maxBudget),
            kernel: .shapley, paired: true, seed: seed
        ) {
            var masks: [[Float]] = []
            var weights: [Float] = []
            for (mask, w) in zip(plan.coalitions, plan.weights) where !mask.isEmpty && !mask.isFull {
                masks.append((0 ..< d).map { mask.contains($0) ? 1.0 : 0.0 })
                let resolvedW = w > 0.0 ? w : LogCombinatorics.shapleyKernelWeight(featureCount: d, size: mask.count)
                weights.append(Float(Swift.max(1e-4, resolvedW)))
            }
            if !masks.isEmpty { return (masks, weights) }
        }
        return ([Array(repeating: 1.0, count: d)], [1.0])
    }

    private static func extractRows(_ arr: MLXArray, rows: Int, cols: Int) -> [[Double]] {
        let flat = arr.asType(.float32).asArray(Float.self).map(Double.init)
        var out: [[Double]] = []
        out.reserveCapacity(rows)
        for r in 0 ..< rows {
            let start = r * cols
            out.append(Array(flat[start ..< (start + cols)]))
        }
        return out
    }
}

private enum LanguageModelCoalitionScorer1197 {
    enum ResolvedObjective {
        case logitDiff(targetID: Int, foilID: Int)
        case targetLogProb(targetID: Int)
        case sequenceLogProb(completionIDs: [Int])
    }

    static func buildPlan(featureCount d: Int, request: AmortizedExplainRequest) throws(BasaltError) -> CoalitionSamplingPlan {
        if request.method == .kernelSHAPIQ {
            let cfg = KernelSHAPIQConfig(
                maxOrder: request.order, index: request.index == .banzhaf ? .kSII : request.index,
                budget: request.budget, paired: true, seed: request.seed
            )
            return try KernelSHAPIQ1197Solver.plan(featureCount: d, config: cfg)
        }
        return try CoalitionSampler.sample(featureCount: d, budget: request.budget, kernel: .shapley, paired: true, seed: request.seed)
    }

    static func renderCoalition(_ mask: CoalitionMask, spans: [String], baselineText: String?) -> String {
        var parts: [String] = []
        parts.reserveCapacity(spans.count)
        for idx in 0 ..< spans.count {
            if mask.contains(idx) {
                parts.append(spans[idx])
            } else if let baseline = baselineText, !baseline.isEmpty {
                parts.append(baseline)
            }
        }
        return parts.joined(separator: " ")
    }

    static func encodePrompt(_ text: String, tokenizer: any MLXLMCommon.Tokenizer, fallbackTokenID: Int) -> [Int] {
        guard !text.isEmpty else { return [fallbackTokenID] }
        let encoded = tokenizer.encode(text: text, addSpecialTokens: true)
        return encoded.isEmpty ? [fallbackTokenID] : encoded
    }

    static func resolveObjective(
        request: AmortizedExplainRequest,
        model: any LanguageModel,
        tokenizer: any MLXLMCommon.Tokenizer,
        grandIDs: [Int],
        vocabSize: Int
    ) throws(BasaltError) -> ResolvedObjective {
        switch request.resolvedObjective() {
        case .logitDiff:
            let target = try MLXInferenceEngine.resolveTokenID(id: request.targetTokenID, text: request.targetToken, label: "target", tokenizer: tokenizer)
            let foil = try MLXInferenceEngine.resolveTokenID(id: request.foilTokenID, text: request.foilToken, label: "foil", tokenizer: tokenizer)
            guard target != foil, (0 ..< vocabSize).contains(target), (0 ..< vocabSize).contains(foil) else {
                throw .invalidRequestStructure(details: "amortized explain target/foil invalid")
            }
            return .logitDiff(targetID: target, foilID: foil)
        case .targetLogProb:
            let target: Int
            if request.targetToken != nil || request.targetTokenID != nil {
                target = try MLXInferenceEngine.resolveTokenID(id: request.targetTokenID, text: request.targetToken, label: "target", tokenizer: tokenizer)
            } else {
                let last = try forwardLastLogits(model: model, promptIDs: grandIDs)
                let top = argMax(last, axis: -1)
                eval(top)
                target = top.item(Int.self)
            }
            guard (0 ..< vocabSize).contains(target) else {
                throw .invalidRequestStructure(details: "amortized explain target token ID out of bounds")
            }
            return .targetLogProb(targetID: target)
        case .sequenceLogProb:
            guard let completion = request.completion, !completion.isEmpty else {
                throw .invalidRequestStructure(details: "sequence_logprob requires non-empty completion")
            }
            let ids = tokenizer.encode(text: completion, addSpecialTokens: false)
            guard !ids.isEmpty, ids.allSatisfy({ (0 ..< vocabSize).contains($0) }) else {
                throw .invalidRequestStructure(details: "completion encoded to empty or out-of-vocabulary tokens")
            }
            return .sequenceLogProb(completionIDs: ids)
        }
    }

    static func evaluateObjective(_ objective: ResolvedObjective, model: any LanguageModel, promptIDs: [Int]) throws(BasaltError) -> Double {
        switch objective {
        case .logitDiff(let targetID, let foilID):
            let last = try forwardLastLogits(model: model, promptIDs: promptIDs)
            let t = last[targetID]
            let f = last[foilID]
            eval([t, f])
            let diff = Double(t.item(Float.self)) - Double(f.item(Float.self))
            guard diff.isFinite else { throw .nonFiniteLogits }
            return diff
        case .targetLogProb(let targetID):
            let last = try forwardLastLogits(model: model, promptIDs: promptIDs)
            let lse = logSumExp(last, axis: -1)
            let t = last[targetID]
            eval([t, lse])
            let lp = Double(t.item(Float.self)) - Double(lse.item(Float.self))
            guard lp.isFinite else { throw .nonFiniteLogits }
            return lp
        case .sequenceLogProb(let completionIDs):
            return try scoreSequenceLogProb(model: model, promptIDs: promptIDs, completionIDs: completionIDs)
        }
    }

    private static func forwardLastLogits(model: any LanguageModel, promptIDs: [Int]) throws(BasaltError) -> MLXArray {
        let cache: [KVCache]
        do { cache = try model.newCache(parameters: nil) } catch {
            throw .modelInferenceError(details: MLXInferenceEngine.briefly(error))
        }
        let tokens = MLXArray(promptIDs.map(Int32.init)).reshaped(1, -1)
        let output = model(LMInput.Text(tokens: tokens), cache: cache, state: nil)
        let logits = output.logits
        return logits[0, logits.dim(1) - 1].asType(.float32)
    }

    private static func scoreSequenceLogProb(model: any LanguageModel, promptIDs: [Int], completionIDs: [Int]) throws(BasaltError) -> Double {
        let cache: [KVCache]
        do { cache = try model.newCache(parameters: nil) } catch {
            throw .modelInferenceError(details: MLXInferenceEngine.briefly(error))
        }
        var state: LMOutput.State? = nil
        if promptIDs.count > 1 {
            let prefix = MLXArray(promptIDs.dropLast().map(Int32.init)).reshaped(1, -1)
            state = model(LMInput.Text(tokens: prefix), cache: cache, state: state).state
        }
        let inputs = [promptIDs[promptIDs.count - 1]] + completionIDs.dropLast()
        let chunk = MLXInferenceEngine.scoreChunk
        var total = 0.0
        for start in stride(from: 0, to: inputs.count, by: chunk) {
            let end = Swift.min(start + chunk, inputs.count)
            let tok = MLXArray(inputs[start ..< end].map(Int32.init)).reshaped(1, -1)
            let out = model(LMInput.Text(tokens: tok), cache: cache, state: state)
            state = out.state
            let logits = out.logits[0].asType(.float32)
            let logprobs = logits - logSumExp(logits, axis: -1, keepDims: true)
            let targets = MLXArray(completionIDs[start ..< end].map(Int32.init))[0..., .newAxis]
            let picked = takeAlong(logprobs, targets, axis: -1).sum()
            eval(picked)
            let val = Double(picked.item(Float.self))
            guard val.isFinite else { throw .nonFiniteLogits }
            total += val
        }
        return total / Double(Swift.max(1, completionIDs.count))
    }
}

extension MLXInferenceEngine: AmortizedSHAPModelLab {
    public func explainAmortized(_ request: AmortizedExplainRequest) async throws(BasaltError) -> AmortizedExplainReport {
        try request.validate()
        let epoch = modelEpoch
        if request.game != nil {
            let report = try AmortizedSHAP1197Core.explainInline(request)
            guard modelEpoch == epoch else {
                throw .inferenceError("the model changed while explain_amortized ran; retry")
            }
            return report
        }
        guard let container else { throw .modelNotLoaded }
        let report = try await Self.labRun(container, "amortized SHAP explanation") { context in
            try AmortizedSHAP1197Engine.explain(model: context.model, tokenizer: context.tokenizer, request: request)
        }
        guard modelEpoch == epoch else {
            throw .inferenceError("the model changed while explain_amortized ran; retry")
        }
        return report
    }
}
