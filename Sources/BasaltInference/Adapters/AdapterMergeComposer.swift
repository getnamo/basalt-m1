import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

public enum AdapterMergeComposer: Sendable {
    public static func mergeDeltas(
        _ deltas: [MLXArray],
        weights: [Float],
        strategy: AdapterMergeStrategy,
        seedSalt: UInt64 = 0
    ) throws(BasaltError) -> MLXArray {
        try strategy.validate(prefix: "merge")
        guard !deltas.isEmpty, deltas.count == weights.count else {
            throw .invalidRequestStructure(details: "merge: deltas and weights must be non-empty and match in count")
        }
        let expectedShape = deltas[0].shape
        guard !expectedShape.isEmpty, deltas.allSatisfy({ $0.shape == expectedShape }) else {
            throw .invalidRequestStructure(details: "merge: all delta tensors must share shape \(expectedShape)")
        }
        switch strategy {
        case .blockStack:
            return weightedSum(deltas: deltas, weights: weights, scale: 1.0)
        case .taskArithmetic(let scale, _):
            return weightedSum(deltas: deltas, weights: weights, scale: scale)
        case .dareLinear(let dropRate, let scalingLambda, let seed, _):
            let rescaled = zip(deltas.indices, deltas).map { index, delta in
                applyDARE(delta, dropRate: dropRate, seed: mixedSeed(seed, index: index, salt: seedSalt))
            }
            return weightedSum(deltas: rescaled, weights: weights, scale: scalingLambda)
        case .ties(let density, let scalingLambda, _):
            return tiesMerge(deltas: deltas, weights: weights, density: density, scalingLambda: scalingLambda)
        case .dareTies(let density, let dropRate, let scalingLambda, let seed, _):
            let rescaled = zip(deltas.indices, deltas).map { index, delta in
                applyDARE(delta, dropRate: dropRate, seed: mixedSeed(seed, index: index, salt: seedSalt))
            }
            return tiesMerge(deltas: rescaled, weights: weights, density: density, scalingLambda: scalingLambda)
        }
    }

    static func composeMerged(
        strategy: AdapterMergeStrategy,
        loaded: [SuperAdapterComposer.LoadedSource],
        modules: [String],
        linears: [String: Linear],
        numLayers: Int
    ) throws(BasaltError) -> LoRAContainer {
        let maxSourceRank = max(1, loaded.map(\.rank).max() ?? 1)
        let targetRank = resolvedRank(for: strategy, fallback: maxSourceRank)
        var parameters: [String: MLXArray] = [:]
        var relativeKeys = Set<String>()
        for (modIndex, modulePath) in modules.enumerated() {
            guard let linear = linears[modulePath], let relative = PEFTLoRAReader.layerRelative(modulePath) else {
                throw .invalidRequestStructure(details: "super-adapter: \(modulePath) belongs to no linear layer of this model")
            }
            let (outputs, inputs) = linear.shape
            let dtype = PEFTLoRAReader.computeType(of: linear)
            let (deltas, weights) = collectModuleDeltas(loaded: loaded, modulePath: modulePath, linear: linear, inputs: inputs, outputs: outputs)
            let merged = try mergeDeltas(deltas, weights: weights, strategy: strategy, seedSalt: UInt64(modIndex + 1))
            let (a, b) = try factorizeDeltaToLoRA(merged, rank: targetRank, seed: UInt64(modIndex + 1))
            let aTyped = a.asType(dtype)
            let bTyped = b.asType(dtype)
            eval(aTyped, bTyped)
            parameters["\(modulePath).lora_a"] = aTyped
            parameters["\(modulePath).lora_b"] = bTyped
            relativeKeys.insert(relative)
        }
        let configuration = LoRAConfiguration(
            numLayers: numLayers,
            fineTuneType: .lora,
            loraParameters: .init(rank: targetRank, scale: 1.0, keys: relativeKeys.sorted())
        )
        return LoRAContainer(configuration: configuration, parameters: ModuleParameters.unflattened(parameters))
    }
}

extension AdapterMergeComposer {
    private static func mixedSeed(_ base: UInt64, index: Int, salt: UInt64) -> UInt64 {
        let raw = base ^ (UInt64(bitPattern: Int64(index)) &* 0x9E37_79B9_7F4A_7C15) ^ (salt &* 0xBF58_476D_1CE4_E5B9)
        var rng = SplitMix64(seed: raw)
        return rng.next()
    }

    private static func resolvedRank(for strategy: AdapterMergeStrategy, fallback: Int) -> Int {
        switch strategy {
        case .blockStack: fallback
        case .taskArithmetic(_, let svdRank),
             .ties(_, _, let svdRank),
             .dareLinear(_, _, _, let svdRank),
             .dareTies(_, _, _, _, let svdRank):
            svdRank ?? fallback
        }
    }

    private static func collectModuleDeltas(
        loaded: [SuperAdapterComposer.LoadedSource],
        modulePath: String,
        linear: Linear,
        inputs: Int,
        outputs: Int
    ) -> (deltas: [MLXArray], weights: [Float]) {
        var deltas: [MLXArray] = []
        var weights: [Float] = []
        deltas.reserveCapacity(loaded.count)
        weights.reserveCapacity(loaded.count)
        for source in loaded {
            if let pair = source.pairs[modulePath] {
                if pair.m != nil {
                    deltas.append(SuperAdapterComposer.effectiveDelta(pair: pair, adapterScale: source.adapterScale, linear: linear))
                    weights.append(source.sourceWeight)
                } else {
                    deltas.append(matmul(pair.a.asType(.float32), pair.b.asType(.float32)))
                    weights.append(source.effectiveScale)
                }
            } else {
                deltas.append(MLXArray.zeros([inputs, outputs], dtype: .float32))
                weights.append(0)
            }
        }
        return (deltas, weights)
    }

    private static func applyDARE(_ tensor: MLXArray, dropRate: Float, seed: UInt64) -> MLXArray {
        let t = tensor.asType(.float32)
        guard dropRate > 0 else { return t }
        let keepProb = Float(1.0 - dropRate)
        let keepMask = withRandomState(MLXRandom.RandomState(seed: seed)) {
            MLXRandom.bernoulli(keepProb, t.shape).asType(.float32)
        }
        return (t * keepMask) / MLXArray(keepProb)
    }

    private static func weightedSum(deltas: [MLXArray], weights: [Float], scale: Float) -> MLXArray {
        let scaled = zip(deltas, weights).map { delta, weight in
            delta.asType(.float32) * MLXArray(weight)
        }
        return MLXArray(scale) * stacked(scaled, axis: 0).sum(axis: 0)
    }

    private static func tiesMerge(
        deltas: [MLXArray],
        weights: [Float],
        density: Float,
        scalingLambda: Float
    ) -> MLXArray {
        let trimmedWeighted = zip(deltas, weights).map { delta, weight in
            let t = delta.asType(.float32)
            let trimmed: MLXArray
            if density < 1.0 {
                let flatAbs = abs(t).reshaped([-1])
                let k = max(1, min(flatAbs.size, Int(Float(flatAbs.size) * density)))
                let threshold = top(flatAbs, k: k, axis: -1).min()
                trimmed = MLX.where(abs(t) .>= threshold, t, MLXArray.zeros(like: t))
            } else {
                trimmed = t
            }
            return MLXArray(weight) * trimmed
        }
        let stackedDeltas = stacked(trimmedWeighted, axis: 0)
        let electedSign = sign(stackedDeltas.sum(axis: 0))
        let aligned = (sign(stackedDeltas) .== electedSign.expandedDimensions(axis: 0)) .&& (stackedDeltas .!= MLXArray(Float(0)))
        let alignedFloat = aligned.asType(.float32)
        let alignedSum = (stackedDeltas * alignedFloat).sum(axis: 0)
        let alignedCount = maximum(alignedFloat.sum(axis: 0), MLXArray(Float(1.0)))
        return MLXArray(scalingLambda) * (alignedSum / alignedCount)
    }
}

extension MLXInferenceEngine {
    public func composeAdapters(
        sources: [SuperAdapterSpec.Source],
        strategy: AdapterMergeStrategy = .blockStack,
        outputDirectory: URL
    ) async throws(BasaltError) {
        guard let container else { throw .modelNotLoaded }
        try await Self.labRun(container, "compose adapters") { context in
            let composed = try SuperAdapterComposer.compose(sources: sources, strategy: strategy, for: context.model)
            try SuperAdapterComposer.saveSuperAdapter(composed, to: outputDirectory)
        }
    }
}
