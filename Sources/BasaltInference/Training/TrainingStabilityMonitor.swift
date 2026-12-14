import Foundation
import MLX
import MLXNN
import BasaltCore

package struct TrainingStabilityMonitor: Sendable, Equatable {
    package static let defaultTopK = 5

    package let sampleEvery: Int
    package let topK: Int

    package var isEnabled: Bool { sampleEvery > 0 }

    package init(sampleEvery: Int = 0, topK: Int = defaultTopK) {
        self.sampleEvery = max(0, sampleEvery)
        self.topK = max(0, topK)
    }

    package func shouldSample(step: Int) -> Bool {
        sampleEvery > 0 && step >= 0 && step % sampleEvery == 0
    }

    package func snapshotWeights(_ parameters: ModuleParameters, step: Int) -> [String: MLXArray] {
        guard shouldSample(step: step) else { return [:] }
        return Self.snapshotWeights(parameters, enabled: true)
    }

    package func recordStep(
        step: Int,
        before: [String: MLXArray],
        after: ModuleParameters,
        gradients: ModuleParameters? = nil,
        logits: MLXArray? = nil,
        into accumulator: inout TrainingStabilityAccumulator
    ) {
        guard shouldSample(step: step) else { return }
        let telemetry = Self.computeStepTelemetry(
            step: step,
            before: before,
            after: after,
            gradients: gradients,
            logits: logits,
            topK: topK
        )
        accumulator.record(telemetry)
    }

    package static func snapshotWeights(
        _ parameters: ModuleParameters,
        enabled: Bool = true
    ) -> [String: MLXArray] {
        guard enabled else { return [:] }
        let flat = parameters.flattened()
        var snapshot: [String: MLXArray] = [:]
        snapshot.reserveCapacity(flat.count)
        for (key, array) in flat where isMeasurable(array) {
            snapshot[key] = stopGradient(array)
        }
        return snapshot
    }

    package struct LogitObservation {
        package let logits: MLXArray
        package let mask: MLXArray?

        package init(logits: MLXArray, mask: MLXArray? = nil) {
            self.logits = logits
            self.mask = mask
        }
    }

    package static func computeStepTelemetry(
        step: Int,
        before: [String: MLXArray],
        after: ModuleParameters,
        gradients: ModuleParameters? = nil,
        logits: MLXArray? = nil,
        topK: Int = defaultTopK
    ) -> TrainingStepTelemetry {
        computeStepTelemetry(
            step: step,
            before: before,
            after: after,
            gradients: gradients,
            logitObservation: logits.map { LogitObservation(logits: $0) },
            topK: topK
        )
    }

    package static func computeStepTelemetry(
        step: Int,
        before: [String: MLXArray],
        after: ModuleParameters,
        gradients: ModuleParameters? = nil,
        logitObservation: LogitObservation?,
        topK: Int = defaultTopK
    ) -> TrainingStepTelemetry {
        let lazyLayers = buildLayerNorms(before: before, after: after)
        let lazyGradSq = buildGradNormSquared(gradients)
        let lazyLogits = logitObservation.flatMap { lazyLogitStats($0.logits, mask: $0.mask) }
        var pending: [MLXArray] = []
        if let lazyLayers {
            pending.append(lazyLayers.deltaSqSums)
            pending.append(lazyLayers.weightSqSums)
        }
        if let lazyGradSq {
            pending.append(lazyGradSq)
        }
        if let lazyLogits {
            pending.append(lazyLogits.zLoss)
            pending.append(lazyLogits.maxLogit)
        }
        if !pending.isEmpty { eval(pending) }
        let layerRatios = lazyLayers.map(materializeLayerRatios) ?? []
        let gradNorm = lazyGradSq.map { Double($0.item(Float.self)).squareRoot() } ?? 0.0
        let logitStats = resolveLogitStats(lazyLogits, hadInput: logitObservation != nil)
        return TrainingStepTelemetry.from(
            step: step,
            gradNorm: gradNorm,
            layerRatios: layerRatios,
            logitStats: logitStats,
            topK: topK
        )
    }

    package static func computeLogitZLossStats(_ logits: MLXArray, mask: MLXArray? = nil) -> LogitZLossStats {
        guard let lazy = lazyLogitStats(logits, mask: mask) else {
            return LogitZLossStats(zLoss: 0.0, maxLogit: 0.0)
        }
        eval(lazy.zLoss, lazy.maxLogit)
        return LogitZLossStats(
            zLoss: Double(lazy.zLoss.item(Float.self)),
            maxLogit: Double(lazy.maxLogit.item(Float.self))
        )
    }

    package static func lazyLogitStats(_ logits: MLXArray, mask: MLXArray? = nil) -> (zLoss: MLXArray, maxLogit: MLXArray)? {
        guard isMeasurable(logits) else { return nil }
        let f32 = stopGradient(logits).asType(.float32)
        let lse = f32.ndim > 0 ? MLX.logSumExp(f32, axis: -1) : f32
        guard let mask, f32.ndim >= 2, mask.shape == Array(f32.shape.dropLast()) else {
            return (lse.square().mean(), f32.max())
        }
        let active = stopGradient(mask).asType(.float32) .> MLXArray(Float(0))
        let activeFloat = active.asType(.float32)
        let activeCount = activeFloat.sum()
        let zero = MLXArray(Float(0), dtype: .float32)
        let zLoss = MLX.where(activeCount .> zero, (lse.square() * activeFloat).sum() / MLX.maximum(activeCount, MLXArray(Float(1))), zero)
        let rowMax = f32.max(axis: -1)
        let negInf = MLXArray(-Float.greatestFiniteMagnitude, dtype: .float32)
        let maskedMax = MLX.where(active, rowMax, negInf).max()
        let maxLogit = MLX.where(activeCount .> zero, maskedMax, zero)
        return (zLoss, maxLogit)
    }

    package static func grpoClippedTokenCount(
        logPolicy: MLXArray,
        logOld: MLXArray,
        advantage: Float,
        clipEpsilon: Float,
        clipEpsilonHigh: Float? = nil
    ) -> (clipped: MLXArray, total: Int) {
        let total = logPolicy.size
        let high = clipEpsilonHigh ?? clipEpsilon
        guard total > 0, logOld.size == total,
              advantage.isFinite, advantage != 0.0,
              clipEpsilon.isFinite, clipEpsilon > 0.0,
              high.isFinite, high > 0.0 else {
            return (MLXArray(Int32(0)), total)
        }
        let diff = stopGradient(logPolicy).asType(.float32) - stopGradient(logOld).asType(.float32)
        let ratio = MLX.exp(MLX.clip(diff, min: Float(-20.0), max: Float(20.0)))
        let mask = advantage > 0.0
            ? (ratio .> MLXArray(Float(1.0) + high))
            : (ratio .< MLXArray(Float(1.0) - clipEpsilon))
        return (mask.asType(.int32).sum(), total)
    }
}

private struct LazyLayerNorms {
    let names: [String]
    let counts: [Int]
    let deltaSqSums: MLXArray
    let weightSqSums: MLXArray
}

extension TrainingStabilityMonitor {
    private static func isMeasurable(_ array: MLXArray) -> Bool {
        array.size > 0 && array.dtype.isFloatingPoint && !array.dtype.isComplex
    }

    private static func resolveLogitStats(
        _ lazyLogits: (zLoss: MLXArray, maxLogit: MLXArray)?,
        hadInput: Bool
    ) -> LogitZLossStats? {
        if let lazyLogits {
            return LogitZLossStats(
                zLoss: Double(lazyLogits.zLoss.item(Float.self)),
                maxLogit: Double(lazyLogits.maxLogit.item(Float.self))
            )
        }
        return hadInput ? LogitZLossStats(zLoss: 0.0, maxLogit: 0.0) : nil
    }

    private static func buildLayerNorms(
        before: [String: MLXArray],
        after: ModuleParameters
    ) -> LazyLayerNorms? {
        guard !before.isEmpty else { return nil }
        let afterMap = Dictionary(after.flattened(), uniquingKeysWith: { _, latest in latest })
        var names: [String] = []
        var counts: [Int] = []
        var deltas: [MLXArray] = []
        var weights: [MLXArray] = []
        names.reserveCapacity(before.count)
        counts.reserveCapacity(before.count)
        deltas.reserveCapacity(before.count)
        weights.reserveCapacity(before.count)
        for key in before.keys.sorted() {
            guard let beforeParam = before[key],
                  let afterParam = afterMap[key],
                  isMeasurable(beforeParam),
                  isMeasurable(afterParam),
                  beforeParam.shape == afterParam.shape else {
                continue
            }
            let b32 = stopGradient(beforeParam).asType(.float32)
            let a32 = stopGradient(afterParam).asType(.float32)
            let delta = a32 - b32
            names.append(key)
            counts.append(beforeParam.size)
            deltas.append(delta.square().sum())
            weights.append(b32.square().sum())
        }
        guard !names.isEmpty else { return nil }
        return LazyLayerNorms(
            names: names,
            counts: counts,
            deltaSqSums: stacked(deltas),
            weightSqSums: stacked(weights)
        )
    }

    private static func buildGradNormSquared(_ gradients: ModuleParameters?) -> MLXArray? {
        guard let gradients else { return nil }
        let terms: [MLXArray] = gradients.flattened().compactMap { _, array in
            guard isMeasurable(array) else { return nil }
            return stopGradient(array).asType(.float32).square().sum()
        }
        guard !terms.isEmpty else { return nil }
        return stacked(terms).sum()
    }

    private static func materializeLayerRatios(_ lazy: LazyLayerNorms) -> [LayerUpdateRatio] {
        let deltaSq = lazy.deltaSqSums.asArray(Float.self)
        let weightSq = lazy.weightSqSums.asArray(Float.self)
        var weightNormByName: [String: Double] = [:]
        weightNormByName.reserveCapacity(lazy.names.count)
        for index in lazy.names.indices {
            weightNormByName[lazy.names[index]] = Double(weightSq[index]).squareRoot()
        }
        var ratios: [LayerUpdateRatio] = []
        ratios.reserveCapacity(lazy.names.count)
        for index in lazy.names.indices {
            let name = lazy.names[index]
            let dSq = Double(deltaSq[index])
            let updateNorm = dSq.squareRoot()
            let rawNorm = weightNormByName[name] ?? 0.0
            let effectiveNorm = max(rawNorm, siblingLoraANorm(for: name, in: weightNormByName) ?? 0.0)
            guard effectiveNorm > 1e-8 else { continue }
            let ratio = updateNorm / (effectiveNorm + TrainingStabilityMath.defaultEps)
            let stepRMS = (dSq / Double(max(1, lazy.counts[index]))).squareRoot()
            ratios.append(LayerUpdateRatio(
                layerName: name,
                updateNorm: updateNorm,
                weightNorm: effectiveNorm,
                ratio: ratio,
                stepRMS: stepRMS
            ))
        }
        return ratios
    }

    private static func siblingLoraANorm(for name: String, in norms: [String: Double]) -> Double? {
        if name.hasSuffix(".lora_b") {
            return norms[String(name.dropLast(7)) + ".lora_a"]
        }
        if name.hasSuffix(".loraB") {
            return norms[String(name.dropLast(6)) + ".loraA"]
        }
        return nil
    }
}
