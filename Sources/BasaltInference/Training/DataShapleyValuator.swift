import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers

extension QATAdapterLinear {
    package static func invalidateAllInferenceCaches(in model: Module) {
        QATAdapterApplicator.invalidateInferenceCache(in: model)
    }
}

package enum ValuationSample: Sendable {
    case sequence(tokens: [Int], maskStart: Int, label: String?)
    case preference(pair: TokenizedPreferencePair, beta: Float, refChosenLogp: Float, refRejectedLogp: Float, label: String?)
    case teacherBatch(batch: PVTeacherBatch, label: String?)

    var label: String? {
        switch self {
        case .sequence(_, _, let label): label
        case .preference(_, _, _, _, let label): label
        case .teacherBatch(_, let label): label
        }
    }
}

private struct TrainableGuardState {
    let attachedTemporaryLoRA: Bool
    let unfrozenModel: Bool
    let savedParams: [(String, MLXArray)]
    let expectedKeys: [String]
}

package enum DataShapleyValuator {
    package static func valueSamples(
        trainSamples: [ValuationSample],
        valSamples: [ValuationSample],
        model: any LanguageModel,
        request: DataValuationRequest,
        gradAccumSteps: Int = 1,
        adapterMethod: AdapterMethod? = nil
    ) throws -> DataValuationReport {
        try request.validate()
        guard gradAccumSteps == 1 else {
            throw BasaltError.invalidRequestStructure(
                details: "data_valuation: 1-run gradient valuation does not support gradAccumSteps > 1 (got \(gradAccumSteps))"
            )
        }
        guard valSamples.count >= 2 else {
            throw BasaltError.invalidRequestStructure(
                details: "data_valuation: validation set requires at least 2 samples (got \(valSamples.count))"
            )
        }
        guard !trainSamples.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "data_valuation: training set cannot be empty")
        }
        let root = model as Module
        let wasTraining = root.training
        let guardState = try prepareTrainableState(in: model, adapterMethod: adapterMethod, wasTraining: wasTraining)
        root.train(true)
        defer {
            withTaskCancellationShield {
                restoreTrainableState(guardState, in: model, wasTraining: wasTraining)
            }
        }
        return try runValuationLoop(
            trainSamples: trainSamples,
            valSamples: valSamples,
            model: model,
            request: request
        )
    }

    private static func prepareTrainableState(
        in model: any LanguageModel,
        adapterMethod: AdapterMethod? = nil,
        wasTraining: Bool
    ) throws -> TrainableGuardState {
        let root = model as Module
        let existing = root.trainableParameters().flattened()
        if !existing.isEmpty {
            eval(existing.map(\.1))
            return TrainableGuardState(
                attachedTemporaryLoRA: false,
                unfrozenModel: false,
                savedParams: ADPOTrainer.cloneTrainable(root),
                expectedKeys: existing.map(\.0)
            )
        }
        let methodToAttach = adapterMethod ?? .lora(rank: 4)
        var attachError: (any Error)?
        do {
            _ = try MLXInferenceEngine.attachConfiguredAdapter(to: model, layers: nil, method: methodToAttach)
            let attached = root.trainableParameters().flattened()
            if !attached.isEmpty {
                eval(attached.map(\.1))
                return TrainableGuardState(
                    attachedTemporaryLoRA: true,
                    unfrozenModel: false,
                    savedParams: [],
                    expectedKeys: attached.map(\.0)
                )
            }
            throw BasaltError.invalidRequestStructure(
                details: "data_valuation: adapter '\(methodToAttach.fineTuneTypeIdentifier)' exposed no trainable parameters"
            )
        } catch {
            resetFailedPrepare(in: root, wasTraining: wasTraining)
            if adapterMethod != nil {
                throw error
            }
            attachError = error
            BasaltLogger(module: "DataShapleyValuator").warn(
                "data_valuation: temporary LoRA attach failed (\(error.localizedDescription)); falling back to unfrozen parameters"
            )
        }
        root.unfreeze(recursive: true)
        PHMAdapterApplicator.reFreezeQuantizedModules(in: root)
        let unfrozen = root.trainableParameters().flattened()
        guard !unfrozen.isEmpty else {
            resetFailedPrepare(in: root, wasTraining: wasTraining)
            let detail = attachError.map { " (adapter attach error: \($0.localizedDescription))" } ?? ""
            throw BasaltError.invalidRequestStructure(details: "data_valuation: model exposes no trainable parameters\(detail)")
        }
        eval(unfrozen.map(\.1))
        return TrainableGuardState(
            attachedTemporaryLoRA: false,
            unfrozenModel: true,
            savedParams: ADPOTrainer.cloneTrainable(root),
            expectedKeys: unfrozen.map(\.0)
        )
    }

    private static func resetFailedPrepare(in root: Module, wasTraining: Bool) {
        _ = PHMAdapterApplicator.revert(in: root)
        root.freeze(recursive: true)
        PHMAdapterApplicator.reFreezeQuantizedModules(in: root)
        QATAdapterLinear.invalidateAllInferenceCaches(in: root)
        root.invalidateCompiledTraces()
        root.train(wasTraining)
    }

    private static func restoreTrainableState(
        _ state: TrainableGuardState,
        in model: any LanguageModel,
        wasTraining: Bool
    ) {
        let root = model as Module
        let currentKeys = root.trainableParameters().flattened().map(\.0)
        if state.attachedTemporaryLoRA {
            _ = PHMAdapterApplicator.revert(in: root)
            root.freeze(recursive: true)
        } else {
            if !state.savedParams.isEmpty && currentKeys == state.expectedKeys {
                ADPOTrainer.restoreTrainable(state.savedParams, into: root)
            }
            if state.unfrozenModel {
                root.freeze(recursive: true)
            }
        }
        PHMAdapterApplicator.reFreezeQuantizedModules(in: root)
        QATAdapterLinear.invalidateAllInferenceCaches(in: root)
        root.invalidateCompiledTraces()
        root.train(wasTraining)
    }

    private static func runValuationLoop(
        trainSamples: [ValuationSample],
        valSamples: [ValuationSample],
        model: any LanguageModel,
        request: DataValuationRequest
    ) throws -> DataValuationReport {
        let root = model as Module
        var accumulator = try InRunGradientAccumulator(sampleCount: trainSamples.count)
        let optimizer = SGD(learningRate: request.learningRate)
        for step in 0 ..< request.iterations {
            try Task.checkCancellation()
            QATAdapterLinear.invalidateAllInferenceCaches(in: root)
            let valResult = try accumulateValidationGradient(valSamples: valSamples, model: model)
            if valResult.norm < 1e-12 {
                accumulator.recordZeroNormStep()
                continue
            }
            let stepScale = resolvedStepScale(
                method: request.method,
                step: step,
                totalSteps: request.iterations,
                sampleCount: trainSamples.count,
                request: request
            )
            let accumulateGradients = step + 1 < request.iterations
            let meanGrads = try scoreTrainingStep(
                trainSamples: trainSamples,
                valGrads: valResult.grads,
                model: model,
                stepScale: stepScale,
                accumulateGradients: accumulateGradients,
                accumulator: &accumulator
            )
            if accumulateGradients, let meanGrads {
                let (clipped, _) = clipGradNorm(gradients: meanGrads, maxNorm: 1.0)
                optimizer.update(model: root, gradients: clipped)
                eval(root, optimizer)
                QATAdapterLinear.invalidateAllInferenceCaches(in: root)
                root.invalidateCompiledTraces()
            }
        }
        let entries = try accumulator.finalizeEntries(labels: trainSamples.map { $0.label ?? "" })
        return try DataValuationCore.buildReport(
            entries: entries,
            request: request,
            validationCount: valSamples.count,
            zeroNormSteps: accumulator.zeroNormSteps
        )
    }
}

extension DataShapleyValuator {
    private static func resolvedStepScale(
        method: DataValuationMethod,
        step: Int,
        totalSteps: Int,
        sampleCount: Int,
        request: DataValuationRequest
    ) -> Double {
        let lr = Double(request.learningRate)
        switch method {
        case .inRunShapley:
            return lr
        case .betaShapley:
            guard totalSteps > 1 else { return lr }
            let weight = DataValuationCore.betaShapleyCardinalityWeight(
                sampleCount: totalSteps,
                subsetSize: step,
                alpha: request.betaAlpha,
                beta: request.betaBeta
            )
            return lr * Double(totalSteps) * weight
        case .dataBanzhaf:
            return lr * 0.5
        case .leaveOneOut:
            return lr / Double(max(1, sampleCount))
        }
    }

    private static func accumulateValidationGradient(
        valSamples: [ValuationSample],
        model: any LanguageModel
    ) throws -> (grads: [String: MLXArray], norm: Double) {
        let root = model as Module
        let gradFn = valueAndGrad(model: root) { _, arrays in
            [sampleLoss(valSamples[Int(arrays[0].item(Int32.self))], model: model)]
        }
        var accum: [String: MLXArray] = [:]
        for idx in 0 ..< valSamples.count {
            try Task.checkCancellation()
            let (values, grads) = gradFn(root, [MLXArray(Int32(idx))])
            eval(values)
            let lossVal = values[0].item(Float.self)
            guard lossVal.isFinite else {
                throw BasaltError.inferenceError("data_valuation: non-finite validation loss at index \(idx)")
            }
            for (key, g) in grads.flattened() {
                let gf = g.asType(.float32)
                accum[key] = accum[key].map { $0 + gf } ?? gf
            }
            eval(Array(accum.values))
        }
        let inv = MLXArray(Float(1.0 / Double(valSamples.count)))
        var normSqArr = MLXArray(Float(0))
        for (key, g) in accum {
            let meanG = g * inv
            accum[key] = meanG
            normSqArr = normSqArr + (meanG * meanG).sum()
        }
        eval(Array(accum.values) + [normSqArr])
        let normSq = Double(normSqArr.item(Float.self))
        guard normSq.isFinite else {
            throw BasaltError.inferenceError("data_valuation: validation gradient norm became non-finite")
        }
        return (accum, Foundation.sqrt(max(0.0, normSq)))
    }

    private static func scoreTrainingStep(
        trainSamples: [ValuationSample],
        valGrads: [String: MLXArray],
        model: any LanguageModel,
        stepScale: Double,
        accumulateGradients: Bool,
        accumulator: inout InRunGradientAccumulator
    ) throws -> ModuleParameters? {
        let root = model as Module
        let gradFn = valueAndGrad(model: root) { _, arrays in
            [sampleLoss(trainSamples[Int(arrays[0].item(Int32.self))], model: model)]
        }
        var sumGrads: [String: MLXArray] = [:]
        for idx in 0 ..< trainSamples.count {
            try Task.checkCancellation()
            let (values, grads) = gradFn(root, [MLXArray(Int32(idx))])
            let flat = grads.flattened()
            var normSqArr = MLXArray(Float(0))
            var dotArr = MLXArray(Float(0))
            for (key, g) in flat {
                let gf = g.asType(.float32)
                normSqArr = normSqArr + (gf * gf).sum()
                if let vg = valGrads[key] {
                    dotArr = dotArr + (gf * vg).sum()
                }
                if accumulateGradients {
                    sumGrads[key] = sumGrads[key].map { $0 + gf } ?? gf
                }
            }
            if accumulateGradients, !sumGrads.isEmpty {
                eval(values + [normSqArr, dotArr] + Array(sumGrads.values))
            } else {
                eval(values + [normSqArr, dotArr])
            }
            let (lossVal, normSq, rawDot) = (
                values[0].item(Float.self),
                Double(normSqArr.item(Float.self)),
                Double(dotArr.item(Float.self))
            )
            guard lossVal.isFinite, normSq.isFinite, rawDot.isFinite else {
                throw BasaltError.inferenceError("data_valuation: non-finite gradient at sample \(idx)")
            }
            let effectiveDot = Foundation.sqrt(max(0.0, normSq)) < 1e-12 ? 0.0 : rawDot
            try accumulator.recordStep(sampleIndex: idx, dotProduct: effectiveDot, stepScale: stepScale)
        }
        guard accumulateGradients, !sumGrads.isEmpty else { return nil }
        let inv = MLXArray(Float(1.0 / Double(trainSamples.count)))
        let averaged = sumGrads.mapValues { $0 * inv }
        eval(Array(averaged.values))
        return ModuleParameters.unflattened(averaged.map { ($0.key, $0.value) })
    }
}

extension DataShapleyValuator {
    private static func sampleLoss(_ sample: ValuationSample, model: any LanguageModel) -> MLXArray {
        switch sample {
        case .sequence(let tokens, let maskStart, _):
            return sequenceCrossEntropyLoss(tokens: tokens, maskStart: maskStart, model: model)
        case .preference(let pair, let beta, let refW, let refL, _):
            let cw = ADPOTrainer.tokenLogProbs(model: model, promptIds: pair.promptIds, responseIds: pair.chosenIds)
            let cl = ADPOTrainer.tokenLogProbs(model: model, promptIds: pair.promptIds, responseIds: pair.rejectedIds)
            return OfflineDPOTrainer.pairLoss(
                chosenLogProbs: cw,
                rejectedLogProbs: cl,
                refChosenLogp: refW,
                refRejectedLogp: refL,
                beta: beta,
                labelSmoothing: 0.0
            ).loss
        case .teacherBatch(let batch, _):
            return teacherBatchLoss(batch, model: model)
        }
    }

    private static func sequenceCrossEntropyLoss(tokens: [Int], maskStart: Int, model: any LanguageModel) -> MLXArray {
        guard tokens.count >= 2 else { return MLXArray(Float(0)) }
        var inIds = Array(tokens.dropLast().map(Int32.init))
        var tgtIds = Array(tokens.dropFirst().map(Int32.init))
        var maskVals = [Float](repeating: 0, count: inIds.count)
        for pos in 0 ..< inIds.count where pos + 1 >= maskStart {
            maskVals[pos] = 1
        }
        if inIds.count < 8 {
            let pad = 8 - inIds.count
            inIds.append(contentsOf: repeatElement(Int32(0), count: pad))
            tgtIds.append(contentsOf: repeatElement(Int32(0), count: pad))
            maskVals.append(contentsOf: repeatElement(Float(0), count: pad))
        }
        let seqLen = inIds.count
        let logits = model(MLXArray(inIds).reshaped(1, seqLen), cache: nil).asType(.float32)
        let targets = MLXArray(tgtIds).reshaped(1, seqLen)
        let mask = MLXArray(maskVals).reshaped(1, seqLen)
        return (crossEntropy(logits: logits, targets: targets, reduction: .none) * mask).sum() / maximum(mask.sum(), 1)
    }

    private static func teacherBatchLoss(_ batch: PVTeacherBatch, model: any LanguageModel) -> MLXArray {
        let validLen = batch.seqLen
        if validLen >= 1,
           batch.tokens.count >= validLen,
           batch.topK > 0,
           batch.topIDs.count == validLen * batch.topK,
           batch.topLogprobs.count == validLen * batch.topK {
            let ids = MLXArray(batch.topIDs).reshaped(validLen, batch.topK)
            let tLogp = MLXArray(batch.topLogprobs).reshaped(validLen, batch.topK)
            if validLen >= 8 {
                let inputs = MLXArray(Array(batch.tokens.prefix(validLen)))[.newAxis]
                return PVTuner.klLossArrays(model, inputs: inputs, ids: ids, tLogp: tLogp)
            }
            var inIds = Array(batch.tokens.prefix(validLen))
            inIds.append(contentsOf: repeatElement(Int32(0), count: 8 - validLen))
            let logits = model(LMInput.Text(tokens: MLXArray(inIds)[.newAxis]), cache: nil, state: nil)
                .logits[0, 0 ..< validLen, 0...]
                .asType(.float32)
            return QADLossMath.lossFromLogits(logits, ids: ids, tLogp: tLogp, kind: .forwardKL)
        }
        guard batch.topIDs.isEmpty, batch.tokens.count >= 2 else {
            return MLXArray(Float(0))
        }
        return sequenceCrossEntropyLoss(tokens: batch.tokens.map(Int.init), maskStart: 1, model: model)
    }
}

extension DataShapleyValuator {
    package static func prunePreferencePairs(
        _ pairs: [PreferencePair],
        validationPairs: [PreferencePair]? = nil,
        context: ModelContext,
        request: DataValuationRequest,
        gradAccumSteps: Int = 1
    ) throws -> (kept: [PreferencePair], report: DataValuationReport) {
        let (trainPairs, valPairs) = try splitDataset(pairs, explicitVal: validationPairs, fraction: request.validationFraction)
        let trainTok = try OfflineDPOTrainer.tokenize(trainPairs, maxSeqLen: request.maxSeqLen, context: context)
        guard trainTok.count == trainPairs.count else {
            throw BasaltError.invalidRequestStructure(
                details: "data_valuation: \(trainPairs.count - trainTok.count) training preference pair(s) exceeded maxSeqLen \(request.maxSeqLen)"
            )
        }
        let valTok = try OfflineDPOTrainer.tokenize(valPairs, maxSeqLen: request.maxSeqLen, context: context)
        guard valTok.count >= 2 else {
            throw BasaltError.invalidRequestStructure(
                details: "data_valuation: validation preference pairs must retain at least 2 valid pairs within maxSeqLen \(request.maxSeqLen)"
            )
        }
        let trainCached = try OfflineDPOTrainer.cacheReference(trainTok, referenceFree: false, model: context.model)
        let valCached = try OfflineDPOTrainer.cacheReference(valTok, referenceFree: false, model: context.model)
        let trainSamples = trainCached.enumerated().map { idx, c in
            ValuationSample.preference(
                pair: c.pair, beta: 0.1, refChosenLogp: c.refChosenLogp, refRejectedLogp: c.refRejectedLogp,
                label: trainPairs[idx].prompt
            )
        }
        let valSamples = valCached.map { c in
            ValuationSample.preference(
                pair: c.pair, beta: 0.1, refChosenLogp: c.refChosenLogp, refRejectedLogp: c.refRejectedLogp, label: nil
            )
        }
        let report = try valueSamples(
            trainSamples: trainSamples, valSamples: valSamples, model: context.model,
            request: request, gradAccumSteps: gradAccumSteps
        )
        let kept = selectKept(trainPairs, report: report)
        return (kept, report)
    }

    package static func pruneRLVRTasks(
        _ tasks: [RLVRTask],
        validationTasks: [RLVRTask]? = nil,
        context: ModelContext,
        request: DataValuationRequest,
        gradAccumSteps: Int = 1
    ) throws -> (kept: [RLVRTask], report: DataValuationReport) {
        let (trainTasks, valTasks) = try splitDataset(tasks, explicitVal: validationTasks, fraction: request.validationFraction)
        let trainSamples = try tokenizeLabeledPairs(
            trainTasks.map { ($0.prompt, $0.answer) }, maxSeqLen: request.maxSeqLen, context: context
        )
        let valSamples = try tokenizeLabeledPairs(
            valTasks.map { ($0.prompt, $0.answer) }, maxSeqLen: request.maxSeqLen, context: context
        )
        let report = try valueSamples(
            trainSamples: trainSamples, valSamples: valSamples, model: context.model,
            request: request, gradAccumSteps: gradAccumSteps
        )
        return (selectKept(trainTasks, report: report), report)
    }

    package static func pruneTexts(
        _ texts: [String],
        validationTexts: [String]? = nil,
        context: ModelContext,
        request: DataValuationRequest,
        gradAccumSteps: Int = 1
    ) throws -> (kept: [String], report: DataValuationReport) {
        let (trainTexts, valTexts) = try splitDataset(texts, explicitVal: validationTexts, fraction: request.validationFraction)
        let trainSamples = tokenizePlainTexts(trainTexts, maxSeqLen: request.maxSeqLen, context: context)
        let valSamples = tokenizePlainTexts(valTexts, maxSeqLen: request.maxSeqLen, context: context)
        let report = try valueSamples(
            trainSamples: trainSamples, valSamples: valSamples, model: context.model,
            request: request, gradAccumSteps: gradAccumSteps
        )
        return (selectKept(trainTexts, report: report), report)
    }

    package static func pruneQATBatches(
        _ batches: [PVTeacherBatch],
        validationBatches: [PVTeacherBatch]? = nil,
        model: any LanguageModel,
        request: DataValuationRequest,
        gradAccumSteps: Int = 1
    ) throws -> (kept: [PVTeacherBatch], report: DataValuationReport) {
        let (trainBatches, valBatches) = try splitDataset(batches, explicitVal: validationBatches, fraction: request.validationFraction)
        let trainSamples = trainBatches.enumerated().map { idx, b in ValuationSample.teacherBatch(batch: b, label: "qat-\(idx)") }
        let valSamples = valBatches.map { ValuationSample.teacherBatch(batch: $0, label: nil) }
        let report = try valueSamples(
            trainSamples: trainSamples, valSamples: valSamples, model: model,
            request: request, gradAccumSteps: gradAccumSteps
        )
        return (selectKept(trainBatches, report: report), report)
    }

    package static func pruneMACaQBatches(
        _ batches: [[Int32]],
        validationBatches: [[Int32]]? = nil,
        model: any LanguageModel,
        request: DataValuationRequest,
        gradAccumSteps: Int = 1
    ) throws -> (kept: [[Int32]], report: DataValuationReport) {
        let (trainBatches, valBatches) = try splitDataset(batches, explicitVal: validationBatches, fraction: request.validationFraction)
        let trainSamples = trainBatches.enumerated().map { idx, b in
            ValuationSample.sequence(tokens: b.map(Int.init), maskStart: 1, label: "macaq-\(idx)")
        }
        let valSamples = valBatches.map { ValuationSample.sequence(tokens: $0.map(Int.init), maskStart: 1, label: nil) }
        let report = try valueSamples(
            trainSamples: trainSamples, valSamples: valSamples, model: model,
            request: request, gradAccumSteps: gradAccumSteps
        )
        return (selectKept(trainBatches, report: report), report)
    }
}

extension DataShapleyValuator {
    private static func splitDataset<T>(
        _ items: [T],
        explicitVal: [T]?,
        fraction: Double
    ) throws -> (train: [T], val: [T]) {
        if let explicitVal {
            return (items, explicitVal)
        }
        guard items.count >= 3 else {
            throw BasaltError.invalidRequestStructure(
                details: "data_valuation: dataset split requires at least 3 items when validation set is not provided (got \(items.count))"
            )
        }
        let valCount = max(2, Int(Foundation.round(Double(items.count) * fraction)))
        guard valCount < items.count else {
            throw BasaltError.invalidRequestStructure(
                details: "data_valuation: validation split (\(valCount)) leaves no training items"
            )
        }
        return (Array(items.dropLast(valCount)), Array(items.suffix(valCount)))
    }

    private static func selectKept<T>(_ items: [T], report: DataValuationReport) -> [T] {
        let keepSet = Set(report.keptIndices)
        return items.enumerated().compactMap { keepSet.contains($0.offset) ? $0.element : nil }
    }

    private static func tokenizeLabeledPairs(
        _ pairs: [(prompt: String, answer: String)],
        maxSeqLen: Int,
        context: ModelContext
    ) throws -> [ValuationSample] {
        let eos = context.tokenizer.eosTokenId.map { [$0] } ?? []
        var samples: [ValuationSample] = []
        samples.reserveCapacity(pairs.count)
        for pair in pairs {
            let pIds = try MLXInferenceEngine.labPrompt(pair.prompt, context)
            let aIds = context.tokenizer.encode(text: pair.answer, addSpecialTokens: false) + eos
            let full = Array((pIds + aIds).prefix(maxSeqLen))
            let maskStart = min(pIds.count, max(1, full.count - 1))
            samples.append(.sequence(tokens: full, maskStart: maskStart, label: pair.prompt))
        }
        return samples
    }

    private static func tokenizePlainTexts(
        _ texts: [String],
        maxSeqLen: Int,
        context: ModelContext
    ) -> [ValuationSample] {
        let bos = context.tokenizer.bosToken.flatMap(context.tokenizer.convertTokenToId).map { [$0] } ?? []
        return texts.map { text in
            let encoded = Array((bos + context.tokenizer.encode(text: text, addSpecialTokens: false)).prefix(maxSeqLen))
            return .sequence(tokens: encoded, maskStart: 1, label: text)
        }
    }
}
