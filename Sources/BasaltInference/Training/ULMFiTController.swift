import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import BasaltCore

package struct ULMFiTController: Sendable {
    package let config: ULMFiTConfig
    package let layerCount: Int
    package let totalSteps: Int
    package let baseLearningRate: Float

    package init(
        config: ULMFiTConfig,
        layerCount: Int,
        totalSteps: Int,
        baseLearningRate: Float
    ) {
        self.config = config
        self.layerCount = max(1, layerCount)
        self.totalSteps = max(1, totalSteps)
        self.baseLearningRate = baseLearningRate
    }

    package static func makeOptimizer(
        options: TrainingOptimizerOptions,
        learningRate: Float,
        layerCount: Int,
        ulmfit: ULMFiTConfig?,
        muonLRMultiplier: Float = TrainingOptimizerFactory.defaultMuonLRMultiplier
    ) -> sending TrainingOptimizer {
        guard let ulmfit, let discriminative = ulmfit.discriminative else {
            return TrainingOptimizerFactory.make(
                options: options,
                learningRate: learningRate,
                muonLRMultiplier: muonLRMultiplier
            )
        }
        let count = max(1, layerCount)
        let topDepth = count + 1
        var buckets: [TrainingOptimizer] = []
        buckets.reserveCapacity(topDepth + 1)
        for depth in 0...topDepth {
            let bucketLR = Float(discriminative.learningRate(
                depth: depth,
                topDepth: topDepth,
                topLearningRate: Double(learningRate)
            ))
            let opt = TrainingOptimizerFactory.make(
                options: options,
                learningRate: bucketLR,
                muonLRMultiplier: muonLRMultiplier
            )
            buckets.append(opt)
        }
        let filters: [(String, MLXArray) -> Bool] = (0..<topDepth).map { depth in
            { key, _ in DiscriminativeLRConfig.depthBucket(forKey: key, layerCount: count) == depth }
        }
        let composite = MultiOptimizer(optimizers: buckets, filters: filters)
        return TrainingOptimizer(
            kind: options.kind,
            options: options,
            learningRate: learningRate,
            muonLRMultiplier: muonLRMultiplier,
            backing: .ulmfit(
                composite: composite,
                buckets: buckets,
                discriminative: discriminative,
                topDepth: topDepth
            )
        )
    }

    package static func makeSession(
        config: ULMFiTConfig?,
        layerCount: Int,
        totalSteps: Int,
        learningRate: Float,
        options: TrainingOptimizerOptions
    ) -> sending (controller: ULMFiTController?, optimizer: TrainingOptimizer) {
        let controller = config.flatMap { cfg in
            cfg.isEnabled ? ULMFiTController(
                config: cfg,
                layerCount: max(1, layerCount),
                totalSteps: totalSteps,
                baseLearningRate: learningRate
            ) : nil
        }
        let optimizer = makeOptimizer(
            options: options,
            learningRate: learningRate,
            layerCount: layerCount,
            ulmfit: config
        )
        return (controller, optimizer)
    }

    package func scheduledLearningRate(step: Int) -> Float {
        guard let stlr = config.stlr else { return baseLearningRate }
        return Float(stlr.rate(step: step, totalSteps: totalSteps, maxLearningRate: Double(baseLearningRate)))
    }

    package func prepareStep(
        _ step: Int,
        model: Module,
        optimizer: TrainingOptimizer,
        peftKeys: Set<String>? = nil
    ) {
        optimizer.learningRate = scheduledLearningRate(step: step)
        guard let gradual = config.gradualUnfreeze else { return }
        let topDepth = layerCount + 1
        let candidates = candidateKeys(in: model, peftKeys: peftKeys)
        let depths = candidates.map { DiscriminativeLRConfig.depthBucket(forKey: $0, layerCount: layerCount) }
        let hasTopTrainable = depths.contains(topDepth)
        let rawMin = gradual.unfrozenDepthFloor(
            step: step,
            topDepth: topDepth,
            hasTopTrainable: hasTopTrainable
        )
        let minDepth = peftKeys == nil ? rawMin : min(rawMin, depths.max() ?? rawMin)
        applyDepthMask(to: model, minDepth: minDepth, peftKeys: peftKeys)
    }

    package func restorePEFTUnfrozen(model: Module, peftKeys: Set<String>) {
        guard !peftKeys.isEmpty else { return }
        applyFilteredFreeze(to: model, peftKeys: peftKeys) { _, _ in true }
    }

    package func applyDepthMask(
        to model: Module,
        minDepth: Int,
        peftKeys: Set<String>? = nil
    ) {
        let count = layerCount
        if let peftKeys {
            applyFilteredFreeze(to: model, peftKeys: peftKeys) { fullKey, _ in
                DiscriminativeLRConfig.depthBucket(forKey: fullKey, layerCount: count) >= minDepth
            }
            return
        }
        model.freeze()
        applyFilteredFreeze(to: model, peftKeys: nil) { fullKey, module in
            if module is any Quantized { return false }
            return DiscriminativeLRConfig.depthBucket(forKey: fullKey, layerCount: count) >= minDepth
        }
    }

    private func candidateKeys(in model: Module, peftKeys: Set<String>?) -> [String] {
        if let peftKeys { return Array(peftKeys) }
        return model.parameters().flattened().map(\.0)
    }

    private func applyFilteredFreeze(
        to model: Module,
        peftKeys: Set<String>?,
        isUnfrozen: (String, Module) -> Bool
    ) {
        model.visit { path, module in
            if peftKeys == nil, module is any Quantized { return }
            let ownKeys = ownParameterNames(of: module)
            guard !ownKeys.isEmpty else { return }
            var toUnfreeze: [String] = []
            var toFreeze: [String] = []
            for leaf in ownKeys {
                let fullKey = path.isEmpty ? leaf : "\(path).\(leaf)"
                if let peftKeys, !peftKeys.contains(fullKey) { continue }
                if isUnfrozen(fullKey, module) {
                    toUnfreeze.append(leaf)
                } else {
                    toFreeze.append(leaf)
                }
            }
            if !toFreeze.isEmpty {
                module.freeze(recursive: false, keys: toFreeze)
            }
            if !toUnfreeze.isEmpty {
                module.unfreeze(recursive: false, keys: toUnfreeze)
            }
        }
    }

    private func ownParameterNames(of module: Module) -> [String] {
        var names: [String] = []
        for (key, value) in module.items() {
            if case .value = value {
                names.append(key)
            }
        }
        return names
    }
}
