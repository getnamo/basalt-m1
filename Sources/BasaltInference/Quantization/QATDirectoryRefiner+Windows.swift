import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers

extension QATDirectoryRefiner {
    package static func refine(
        _ model: any LanguageModel,
        train: [PVTeacherBatch],
        val: [PVTeacherBatch],
        config: QATRefineConfig,
        onStep: (@Sendable (BasaltCore::ModelConversionProgress) -> Void)? = nil
    ) throws -> ModelConversionQATSummary {
        try QATWindowRunner.refine(model, train: train, val: val, config: config, onStep: onStep)
    }
}

private enum QATWindowRunner {
    struct RunState {
        let train: [PVTeacherBatch]
        let val: [PVTeacherBatch]
        let config: QATRefineConfig
        var bestValKL: Float
    }

    static func refine(
        _ model: any LanguageModel,
        train: [PVTeacherBatch],
        val: [PVTeacherBatch],
        config: QATRefineConfig,
        onStep: (@Sendable (BasaltCore::ModelConversionProgress) -> Void)?
    ) throws -> ModelConversionQATSummary {
        let root = model as Module
        let windows = buildWindows(in: root, config: config)
        let initialValKL = QADLossMath.meanLoss(model, batches: val, kind: config.lossKind)
        var state = RunState(train: train, val: val, config: config, bestValKL: initialValKL)
        var (refinedLayers, acceptedWindows, rolledBackWindows) = (0, 0, 0)
        defer {
            root.freeze()
            root.train(false)
            MLXInferenceEngine.settle(root)
        }
        for (idx, blockGroup) in windows.enumerated() {
            try Task.checkCancellation()
            let outcome = try runWindow(model, blocks: Set(blockGroup), windowIndex: idx, state: state)
            if outcome.accepted {
                state.bestValKL = outcome.valKL
                acceptedWindows += 1
                refinedLayers += outcome.layers
            } else if outcome.layers > 0 {
                rolledBackWindows += 1
            }
            Memory.clearCache()
            onStep?(BasaltCore::ModelConversionProgress(
                phase: "qat_refine",
                completed: idx + 1,
                total: max(1, windows.count),
                message: "QAT window \(idx + 1)/\(windows.count) (\(outcome.accepted ? "accepted" : "rolled back"))",
                valKLBefore: Double(initialValKL),
                valKLCurrent: Double(state.bestValKL)))
        }
        return ModelConversionQATSummary(
            valKLBefore: Double(initialValKL),
            valKLAfter: Double(state.bestValKL.isFinite ? state.bestValKL : initialValKL),
            refinedLayers: refinedLayers,
            acceptedWindows: acceptedWindows,
            rolledBackWindows: rolledBackWindows)
    }

    private static func buildWindows(in root: Module, config: QATRefineConfig) -> [[Int]] {
        var elemsByBlock: [Int: Int] = [:]
        for (path, mod) in root.namedModules() {
            guard let bIdx = PVTuner.textBlockIndex(path), !MACaQRefiner.isExcludedTargetPath(path) else { continue }
            elemsByBlock[bIdx, default: 0] += elementCount(of: mod, maxSwitchExperts: config.maxSwitchExperts)
        }
        let ordered = Array(elemsByBlock.keys).sorted(by: >)
        let strideLimit = max(1, config.windowBlocks)
        var windows: [[Int]] = []
        var current: [Int] = []
        var used = 0
        for bIdx in ordered {
            let cost = elemsByBlock[bIdx] ?? 0
            if !current.isEmpty, current.count >= strideLimit || used + cost > config.maxActiveElements {
                windows.append(current)
                current = []
                used = 0
            }
            current.append(bIdx)
            used += cost
        }
        if !current.isEmpty { windows.append(current) }
        return windows
    }

    private static func elementCount(of mod: Module, maxSwitchExperts: Int) -> Int {
        if mod is MACaQQuantizedLinear || mod is NF4Linear || mod is Raon1GlobalScaledLinear
            || (mod as? QuantizedLinear).map({ type(of: $0) == QuantizedLinear.self }) == true {
            let shape = QATLayerCodec.logicalShape(of: mod)
            return shape.0 * shape.1
        }
        if mod is QuantizedSwitchLinear || mod is NF4SwitchLinear || mod is MACaQSwitchLinear {
            let p = Dictionary(uniqueKeysWithValues: mod.parameters().flattened())
            if let w = p["weight"], w.ndim == 3, w.dim(0) <= maxSwitchExperts {
                return w.dim(0) * w.dim(1) * w.dim(2) * 8
            }
        }
        return 0
    }

    private static func runWindow(
        _ model: any LanguageModel,
        blocks: Set<Int>,
        windowIndex: Int,
        state: RunState
    ) throws -> (accepted: Bool, valKL: Float, layers: Int) {
        let root = model as Module
        let targets = wrapWindowTargets(root: root, blocks: blocks, config: state.config)
        guard !targets.isEmpty else { return (false, state.bestValKL, 0) }
        var accepted = false
        defer {
            if !accepted {
                for item in targets { try? PVTuner.swapModule(item.path, with: item.original, in: root) }
                root.freeze()
                root.train(false)
                MLXInferenceEngine.settle(root)
            }
        }
        for item in targets { try PVTuner.swapModule(item.path, with: item.wrapper, in: root) }
        try optimizeWindow(model, blocks: blocks, train: state.train, windowIndex: windowIndex, config: state.config)
        for item in targets {
            let repacked = (item.wrapper as? QATSteLinear)?.repackedLayer()
                ?? (item.wrapper as? QATSteSwitchLinear)?.repackedLayer()
                ?? item.original
            eval(repacked)
            try PVTuner.swapModule(item.path, with: repacked, in: root)
        }
        root.freeze()
        root.train(false)
        MLXInferenceEngine.settle(root)
        let valAfter = QADLossMath.meanLoss(model, batches: state.val, kind: state.config.lossKind)
        if valAfter.isFinite && valAfter < state.bestValKL - 1e-7 {
            accepted = true
            return (true, valAfter, targets.count)
        }
        return (false, valAfter, targets.count)
    }

    private static func wrapWindowTargets(
        root: Module,
        blocks: Set<Int>,
        config: QATRefineConfig
    ) -> [(path: String, original: Module, wrapper: Module)] {
        var wrapped: [(String, Module, Module)] = []
        for (path, mod) in root.namedModules() {
            guard let bIdx = PVTuner.textBlockIndex(path), blocks.contains(bIdx),
                  !MACaQRefiner.isExcludedTargetPath(path) else { continue }
            if let lin = QATSteLinear(wrapping: mod, activationMode: config.activationMode) {
                wrapped.append((path, mod, lin))
            } else if let sw = QATSteSwitchLinear(
                wrapping: mod, maxExperts: config.maxSwitchExperts, activationMode: config.activationMode) {
                wrapped.append((path, mod, sw))
            }
        }
        return wrapped
    }

    private static func optimizeWindow(
        _ model: any LanguageModel,
        blocks: Set<Int>,
        train: [PVTeacherBatch],
        windowIndex: Int,
        config: QATRefineConfig
    ) throws {
        let root = model as Module
        root.freeze()
        for (path, mod) in root.namedModules() {
            guard let bIdx = PVTuner.textBlockIndex(path), blocks.contains(bIdx) else { continue }
            if mod is QATSteLinear || mod is QATSteSwitchLinear {
                try? mod.unfreeze(keys: ["weight"], strict: false)
            }
        }
        PVTuner.setTrainingSuffix(root, from: blocks.min() ?? 0)
        let initParams = root.trainableParameters().flattened()
        guard !initParams.isEmpty else { return }
        var master = Dictionary(uniqueKeysWithValues: initParams.map { ($0.0, $0.1.asType(.float32)) })
        var mState = Dictionary(uniqueKeysWithValues: initParams.map { ($0.0, MLXArray.zeros($0.1.shape, dtype: .float32)) })
        var vState = Dictionary(uniqueKeysWithValues: initParams.map { ($0.0, MLXArray.zeros($0.1.shape, dtype: .float32)) })
        eval(Array(master.values) + Array(mState.values) + Array(vState.values))
        let stepFn = valueAndGrad(model: root) { _, arrays in
            [QADLossMath.loss(model, inputs: arrays[0], ids: arrays[1], tLogp: arrays[2], kind: config.lossKind)]
        }
        let steps = config.stepsPerWindow
        for step in 0 ..< steps {
            try Task.checkCancellation()
            let batch = train[(windowIndex * steps + step) % train.count]
            let (vals, grads) = stepFn(root, [
                MLXArray(batch.tokens)[.newAxis],
                MLXArray(batch.topIDs).reshaped(batch.seqLen, batch.topK),
                MLXArray(batch.topLogprobs).reshaped(batch.seqLen, batch.topK),
            ])
            let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: config.maxGradNorm)
            let cosine = Float(0.5 * (1.0 + cos(.pi * Double(step) / Double(max(1, steps)))))
            let lr = config.learningRate * max(0.1, cosine)
            let biasCorr = sqrt(1.0 - pow(Float(0.999), Float(step + 1))) / (1.0 - pow(Float(0.9), Float(step + 1)))
            var updates: [(String, MLXArray)] = []
            for (k, gRaw) in clipped.flattened() {
                guard let p = master[k], let mOld = mState[k], let vOld = vState[k] else { continue }
                let g = gRaw.asType(.float32)
                let (mNew, vNew) = (Float(0.9) * mOld + Float(0.1) * g, Float(0.999) * vOld + Float(0.001) * (g * g))
                let pNew = p - (lr * biasCorr) * mNew / (sqrt(vNew) + Float(1e-8))
                (master[k], mState[k], vState[k]) = (pNew, mNew, vNew)
                updates.append((k, pNew))
            }
            root.update(parameters: ModuleParameters.unflattened(updates))
            eval(Array(master.values) + Array(mState.values) + Array(vState.values) + updates.map(\.1) + vals)
        }
    }
}
