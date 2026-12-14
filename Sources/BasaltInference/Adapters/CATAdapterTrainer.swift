import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import BasaltCore

enum CATLoRAMath {
    static let trainableKeys: Set<String> = ["cat_alpha"]

    static func delta(
        x: MLXArray,
        alpha: MLXArray,
        aBlocks: [MLXArray],
        bBlocks: [MLXArray],
        normalizeWeights: Bool
    ) -> MLXArray {
        let x32 = x.asType(.float32)
        let weights = effectiveWeights(alpha: alpha, normalizeWeights: normalizeWeights)
        var total: MLXArray?
        for index in aBlocks.indices {
            let term = matmul(matmul(x32, aBlocks[index]), bBlocks[index]) * weights[index]
            total = total.map { $0 + term } ?? term
        }
        return total ?? MLXArray.zeros(like: x32)
    }

    static func effectiveWeights(alpha: MLXArray, normalizeWeights: Bool) -> MLXArray {
        let alpha32 = alpha.asType(.float32)
        return normalizeWeights ? softmax(alpha32, axis: -1) : alpha32
    }

    static func materializeDelta(
        alpha: MLXArray,
        aBlocks: [MLXArray],
        bBlocks: [MLXArray],
        normalizeWeights: Bool
    ) -> MLXArray {
        let weights = effectiveWeights(alpha: alpha, normalizeWeights: normalizeWeights)
        var total: MLXArray?
        for index in aBlocks.indices {
            let term = matmul(aBlocks[index], bBlocks[index]) * weights[index]
            total = total.map { $0 + term } ?? term
        }
        return (total ?? MLXArray.zeros([1, 1], dtype: .float32)).transposed()
    }
}

public final class CATLoRALinear: Linear, ParameterEfficientLayer {
    private let aBlocks: [MLXArray]
    private let bBlocks: [MLXArray]
    private let normalizeWeights: Bool
    @ParameterInfo(key: "cat_alpha") public var alpha: MLXArray
    public var adapterScale: Float { 1.0 }
    public var loraEnabled: Bool = true

    public init(
        linear: Linear,
        aBlocks: [MLXArray],
        bBlocks: [MLXArray],
        initialAlpha: [Float],
        normalizeWeights: Bool = false
    ) {
        self.aBlocks = aBlocks.map { $0.asType(.float32) }
        self.bBlocks = bBlocks.map { $0.asType(.float32) }
        self.normalizeWeights = normalizeWeights
        self._alpha.wrappedValue = MLXArray(initialAlpha)
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !CATLoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        CATLoRAMath.materializeDelta(
            alpha: alpha,
            aBlocks: aBlocks,
            bBlocks: bBlocks,
            normalizeWeights: normalizeWeights
        )
    }

    public func fused() -> Module {
        let updated = weight.asType(.float32) + materializeDeltaWeight()
        return Linear(weight: updated.asType(weight.dtype), bias: bias)
    }

    public func reverted() -> Module {
        Linear(weight: weight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = x.asType(weight.dtype)
        let baseOut = super.callAsFunction(baseInput)
        guard loraEnabled else { return baseOut }
        let delta = CATLoRAMath.delta(
            x: baseInput,
            alpha: alpha,
            aBlocks: aBlocks,
            bBlocks: bBlocks,
            normalizeWeights: normalizeWeights
        )
        return baseOut + delta.asType(baseOut.dtype)
    }
}

public final class QuantizedCATLoRALinear: QuantizedLinear, ParameterEfficientLayer {
    private let aBlocks: [MLXArray]
    private let bBlocks: [MLXArray]
    private let normalizeWeights: Bool
    private let baseExtras: QuantizedAdapterExtras
    @ParameterInfo(key: "cat_alpha") public var alpha: MLXArray
    public var adapterScale: Float { 1.0 }
    public var loraEnabled: Bool = true

    public init(
        linear: QuantizedLinear,
        aBlocks: [MLXArray],
        bBlocks: [MLXArray],
        initialAlpha: [Float],
        normalizeWeights: Bool = false
    ) {
        self.aBlocks = aBlocks.map { $0.asType(.float32) }
        self.bBlocks = bBlocks.map { $0.asType(.float32) }
        self.normalizeWeights = normalizeWeights
        self.baseExtras = QuantizedAdapterExtras(bias: linear.bias, globalScale: linear.globalScale)
        self._alpha.wrappedValue = MLXArray(initialAlpha)
        super.init(weight: linear.weight, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !CATLoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        CATLoRAMath.materializeDelta(
            alpha: alpha,
            aBlocks: aBlocks,
            bBlocks: bBlocks,
            normalizeWeights: normalizeWeights
        )
    }

    public func fused() -> Module {
        baseExtras.fusedLinear(layer: self, delta: materializeDeltaWeight())
    }

    public func reverted() -> Module {
        baseExtras.revertedLinear(layer: self)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let targetDType = scales.dtype.isFloatingPoint ? scales.dtype : (x.dtype.isFloatingPoint ? x.dtype : .float32)
        let baseInput = x.asType(targetDType)
        let baseOut = baseExtras.apply(to: super.callAsFunction(baseInput))
        guard loraEnabled else { return baseOut }
        let delta = CATLoRAMath.delta(
            x: baseInput,
            alpha: alpha,
            aBlocks: aBlocks,
            bBlocks: bBlocks,
            normalizeWeights: normalizeWeights
        )
        return baseOut + delta.asType(baseOut.dtype)
    }
}

public enum CATSoupTrainer: Sendable {
    public struct CalibrationSample: Sendable, Equatable {
        public let promptIds: [Int]
        public let targetIds: [Int]

        public init(promptIds: [Int], targetIds: [Int]) {
            self.promptIds = promptIds
            self.targetIds = targetIds
        }
    }

    public static func calibrate(
        sources: [SuperAdapterSpec.Source],
        samples: [CalibrationSample],
        config: CATSoupConfig = CATSoupConfig(),
        for model: any LanguageModel,
        outputDirectory: URL? = nil
    ) throws(BasaltError) -> (container: LoRAContainer, report: CATSoupReport) {
        try config.validate(prefix: "cat")
        try SuperAdapterComposer.validateSources(sources)
        guard !samples.isEmpty, samples.allSatisfy({ !$0.promptIds.isEmpty && !$0.targetIds.isEmpty }) else {
            throw .invalidRequestStructure(details: "cat: calibration requires non-empty samples with non-empty prompts and targets")
        }
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw .invalidRequestStructure(details: "cat: an adapter is already applied; revert it before CAT calibration")
        }
        guard let loraModel = model as? LoRAModel else {
            throw .invalidRequestStructure(details: "cat: the \(type(of: model)) architecture takes no LoRA adapter")
        }
        let linears = Dictionary(
            model.namedModules().compactMap { path, module in (module as? Linear).flatMap { MLXInferenceEngine.restorable($0) ? (path, $0) : nil } },
            uniquingKeysWith: { first, _ in first }
        )
        var loaded: [SuperAdapterComposer.LoadedSource] = []
        loaded.reserveCapacity(sources.count)
        for source in sources {
            loaded.append(try SuperAdapterComposer.loadSource(source, linears: linears, for: model))
        }
        _ = try SuperAdapterComposer.combinedRank(of: loaded)
        let allModules = Set(loaded.flatMap(\.pairs.keys)).sorted()
        guard !allModules.isEmpty else {
            throw .invalidRequestStructure(details: "cat: sources contain no LoRA weights")
        }
        let resolvedBlocks = try resolveCATBlocks(loaded: loaded, modules: allModules, linears: linears)
        defer { _ = PHMAdapterApplicator.revert(in: model) }
        try attachCATLayers(blocks: resolvedBlocks, modules: allModules, linears: linears, normalize: config.normalizeWeights, model: model)
        let beforeLoss = evaluateLoss(model: model, samples: samples)
        let losses = try optimizeAlphas(model: model, samples: samples, config: config)
        let afterLoss = evaluateLoss(model: model, samples: samples)
        let (container, alphas) = buildComposedContainer(
            blocks: resolvedBlocks, modules: allModules, linears: linears,
            model: model, config: config, numLayers: loraModel.loraLayers.count
        )
        if let outputDirectory {
            try SuperAdapterComposer.saveSuperAdapter(container, to: outputDirectory)
        }
        let report = CATSoupReport(
            losses: losses,
            calibrationLossBefore: beforeLoss,
            calibrationLossAfter: afterLoss,
            sourceNames: sources.map(\.name),
            learnedAlphas: alphas,
            outputPath: outputDirectory?.path ?? ""
        )
        return (container, report)
    }
}

extension CATSoupTrainer {
    private static func resolveCATBlocks(
        loaded: [SuperAdapterComposer.LoadedSource],
        modules: [String],
        linears: [String: Linear]
    ) throws(BasaltError) -> [String: (a: [MLXArray], b: [MLXArray])] {
        var resolved: [String: (a: [MLXArray], b: [MLXArray])] = [:]
        for (modIdx, modulePath) in modules.enumerated() {
            guard let linear = linears[modulePath] else {
                throw .invalidRequestStructure(details: "cat: \(modulePath) belongs to no linear layer of this model")
            }
            let (outputs, inputs) = linear.shape
            var aBlocks: [MLXArray] = []
            var bBlocks: [MLXArray] = []
            for (srcIdx, source) in loaded.enumerated() {
                if let pair = source.pairs[modulePath] {
                    let factors = try SuperAdapterComposer.resolvedFactors(
                        pair: pair,
                        source: source,
                        linear: linear,
                        seed: UInt64(modIdx * 31 + srcIdx + 1)
                    )
                    aBlocks.append(factors.a)
                    bBlocks.append(factors.b)
                } else {
                    aBlocks.append(MLXArray.zeros([inputs, source.rank], dtype: .float32))
                    bBlocks.append(MLXArray.zeros([source.rank, outputs], dtype: .float32))
                }
            }
            resolved[modulePath] = (aBlocks, bBlocks)
        }
        return resolved
    }

    private static func attachCATLayers(
        blocks: [String: (a: [MLXArray], b: [MLXArray])],
        modules: [String],
        linears: [String: Linear],
        normalize: Bool,
        model: Module
    ) throws(BasaltError) {
        let count = blocks.values.first?.a.count ?? 1
        let initialAlpha = Array(repeating: Float(1.0) / Float(max(1, count)), count: count)
        var replacements: [(String, Module)] = []
        replacements.reserveCapacity(modules.count)
        for modulePath in modules {
            guard let linear = linears[modulePath], let entry = blocks[modulePath] else {
                throw .invalidRequestStructure(details: "cat: \(modulePath) belongs to no linear layer of this model")
            }
            if let quantized = linear as? QuantizedLinear {
                replacements.append((modulePath, QuantizedCATLoRALinear(
                    linear: quantized, aBlocks: entry.a, bBlocks: entry.b,
                    initialAlpha: initialAlpha, normalizeWeights: normalize
                )))
            } else {
                replacements.append((modulePath, CATLoRALinear(
                    linear: linear, aBlocks: entry.a, bBlocks: entry.b,
                    initialAlpha: initialAlpha, normalizeWeights: normalize
                )))
            }
        }
        model.freeze()
        PHMAdapterApplicator.updateLeafModules(in: model, updates: replacements)
        model.invalidateCompiledTraces()
    }

    private static func optimizeAlphas(
        model: any LanguageModel,
        samples: [CalibrationSample],
        config: CATSoupConfig
    ) throws(BasaltError) -> [Float] {
        let optimizer = AdamW(learningRate: config.learningRate)
        let stepFn = valueAndGrad(model: model as Module) { _, batch in
            [batchLoss(model: model, batch: batch)]
        }
        var rng = SplitMix64(seed: config.seed)
        var order: [Int] = []
        var cursor = 0
        var losses: [Float] = []
        losses.reserveCapacity(config.iterations)
        for step in 0 ..< config.iterations {
            guard !Task.isCancelled else {
                throw .inferenceError("cat: calibration cancelled at step \(step)")
            }
            let batch = AdapterMergeMath.batchSlice(from: samples, batchSize: config.batchSize, order: &order, cursor: &cursor, rng: &rng)
            let (values, rawGradients) = stepFn(model as Module, batch)
            let gradients = config.perLayer ? tieLayerGradients(rawGradients) : rawGradients
            optimizer.update(model: model as Module, gradients: gradients)
            eval(model as Module, optimizer, values)
            let loss = values[0].item(Float.self)
            guard loss.isFinite else {
                throw .inferenceError("cat: calibration loss became non-finite at step \(step)")
            }
            losses.append(loss)
        }
        return losses
    }

    private static func batchLoss(model: any LanguageModel, batch: [CalibrationSample]) -> MLXArray {
        let terms = batch.map { sample in
            -ADPOTrainer.tokenLogProbs(model: model, promptIds: sample.promptIds, responseIds: sample.targetIds).mean()
        }
        return stacked(terms).mean()
    }

    private static func evaluateLoss(model: any LanguageModel, samples: [CalibrationSample]) -> Float {
        let total = batchLoss(model: model, batch: samples)
        eval(total)
        return total.item(Float.self)
    }

    private static func tieLayerGradients(_ gradients: ModuleParameters) -> ModuleParameters {
        let flat = gradients.flattened()
        var byLayer: [String: [(Int, MLXArray)]] = [:]
        for (index, entry) in flat.enumerated() where entry.0.hasSuffix(".cat_alpha") {
            let bucket = layerBucket(of: entry.0)
            byLayer[bucket, default: []].append((index, entry.1))
        }
        var updated = flat
        for entries in byLayer.values where entries.count > 1 {
            let meanGrad = stacked(entries.map(\.1)).mean(axis: 0)
            for (index, _) in entries {
                updated[index] = (updated[index].0, meanGrad)
            }
        }
        return ModuleParameters.unflattened(updated)
    }
}

extension CATSoupTrainer {
    private static func layerBucket(of path: String) -> String {
        let parts = path.split(separator: ".")
        if let idx = parts.firstIndex(of: "layers"), idx + 1 < parts.count {
            return parts[...(idx + 1)].joined(separator: ".")
        }
        return "global"
    }

    private static func buildComposedContainer(
        blocks: [String: (a: [MLXArray], b: [MLXArray])],
        modules: [String],
        linears: [String: Linear],
        model: Module,
        config: CATSoupConfig,
        numLayers: Int
    ) -> (LoRAContainer, [[Float]]) {
        let firstA = blocks.values.first?.a ?? []
        let totalRank = firstA.reduce(0) { $0 + $1.dim(1) }
        let sourceCount = max(1, firstA.count)
        let normalize = config.normalizeWeights
        let alphasByPath = Dictionary(
            uniqueKeysWithValues: model.namedModules().compactMap { path, mod -> (String, [Float])? in
                guard let layer = mod as? CATLoRALinear else {
                    if let q = mod as? QuantizedCATLoRALinear {
                        let w = CATLoRAMath.effectiveWeights(alpha: q.alpha, normalizeWeights: normalize)
                        eval(w)
                        return (path, w.asArray(Float.self))
                    }
                    return nil
                }
                let w = CATLoRAMath.effectiveWeights(alpha: layer.alpha, normalizeWeights: normalize)
                eval(w)
                return (path, w.asArray(Float.self))
            }
        )
        var parameters: [String: MLXArray] = [:]
        var relativeKeys = Set<String>()
        var learnedAlphas: [[Float]] = []
        for modulePath in modules {
            guard let linear = linears[modulePath], let entry = blocks[modulePath], let relative = PEFTLoRAReader.layerRelative(modulePath) else { continue }
            let dtype = PEFTLoRAReader.computeType(of: linear)
            let weights = alphasByPath[modulePath] ?? Array(repeating: Float(1.0) / Float(sourceCount), count: sourceCount)
            learnedAlphas.append(weights)
            let aBlocks = entry.a.map { $0.asType(dtype) }
            let bBlocks = zip(entry.b, weights).map { ($1 * $0.asType(.float32)).asType(dtype) }
            parameters["\(modulePath).lora_a"] = concatenated(aBlocks, axis: 1)
            parameters["\(modulePath).lora_b"] = concatenated(bBlocks, axis: 0)
            relativeKeys.insert(relative)
        }
        let configuration = LoRAConfiguration(
            numLayers: numLayers,
            fineTuneType: .lora,
            loraParameters: .init(rank: totalRank, scale: 1.0, keys: relativeKeys.sorted())
        )
        return (LoRAContainer(configuration: configuration, parameters: ModuleParameters.unflattened(parameters)), learnedAlphas)
    }
}

extension MLXInferenceEngine {
    public func calibrateCATAdapters(
        sources: [SuperAdapterSpec.Source],
        calibrationExamples: [CalibrationTextPair],
        config: CATSoupConfig = CATSoupConfig(),
        outputDirectory: URL? = nil
    ) async throws(BasaltError) -> CATSoupReport {
        guard let container else { throw .modelNotLoaded }
        return try await Self.labRun(container, "CAT calibration") { context in
            let eos = context.tokenizer.eosTokenId.map { [$0] } ?? []
            let samples = try calibrationExamples.compactMap { row -> CATSoupTrainer.CalibrationSample? in
                let promptIds = try Self.labPrompt(row.prompt, context)
                let targetIds = context.tokenizer.encode(text: row.completion, addSpecialTokens: false) + eos
                guard !promptIds.isEmpty, !targetIds.isEmpty else { return nil }
                let maxTarget = max(1, config.maxSeqLen - promptIds.count)
                return CATSoupTrainer.CalibrationSample(promptIds: promptIds, targetIds: Array(targetIds.prefix(maxTarget)))
            }
            return try CATSoupTrainer.calibrate(
                sources: sources, samples: samples, config: config, for: context.model, outputDirectory: outputDirectory
            ).report
        }
    }
}
