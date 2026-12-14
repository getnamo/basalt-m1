import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import BasaltCore

extension MoELoRAApplicator {
    public static func calibrateRouterOnly(
        container: MoELoRAAdapterContainer,
        samples: [CATSoupTrainer.CalibrationSample],
        spec: MoERouterCalibrationSpec = MoERouterCalibrationSpec(),
        for model: any LanguageModel,
        outputDirectory: URL? = nil
    ) throws(BasaltError) -> MoERouterCalibrationReport {
        try spec.validate(prefix: "moe_lora")
        guard !samples.isEmpty, samples.allSatisfy({ !$0.promptIds.isEmpty && !$0.targetIds.isEmpty }) else {
            throw .invalidRequestStructure(details: "moe_lora: router calibration requires non-empty samples with valid tokens")
        }
        var updatedConfig = container.configuration
        updatedConfig.moeParameters.loadBalanceWeight = spec.loadBalanceWeight
        let configuredContainer = MoELoRAAdapterContainer(configuration: updatedConfig, tensors: container.tensors)
        defer { configuredContainer.unload(from: model) }
        do {
            try configuredContainer.load(into: model)
            for layer in MoELoRAMath.moeLayers(in: model) {
                try layer.freezeExpertsKeepGateOnly()
            }
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("moe_lora: failed to prepare router calibration: \(error.localizedDescription)")
        }
        let routingBefore = captureRouting(samples: samples, for: model)
        let optimization = CATSoupConfig(
            iterations: spec.iterations,
            learningRate: spec.learningRate,
            batchSize: spec.batchSize,
            maxSeqLen: spec.maxSeqLen,
            perLayer: true,
            seed: spec.seed
        )
        let losses = try runCalibrationSteps(samples: samples, optimization: optimization, for: model)
        let routingAfter = captureRouting(samples: samples, for: model)
        let weights = collectAllMoEWeights(in: model)
        let resultContainer = MoELoRAAdapterContainer(configuration: updatedConfig, weights: weights)
        if let outputDirectory {
            do {
                try MoELoRAAdapterContainer.save(configuration: updatedConfig, weights: weights, to: outputDirectory)
            } catch {
                throw .inferenceError("moe_lora: could not save calibrated router to \(outputDirectory.path): \(error.localizedDescription)")
            }
        }
        return MoERouterCalibrationReport(
            losses: losses,
            routingBefore: routingBefore,
            routingAfter: routingAfter,
            container: resultContainer
        )
    }

    static func runCalibrationSteps(
        samples: [CATSoupTrainer.CalibrationSample],
        optimization: CATSoupConfig,
        for model: any LanguageModel
    ) throws(BasaltError) -> [Float] {
        let optimizer = AdamW(learningRate: optimization.learningRate)
        let stepFn = valueAndGrad(model: model as Module) { (_, batch: [CATSoupTrainer.CalibrationSample]) in
            let (taskLoss, auxLoss) = MoELoRAMath.withLoadBalanceCapture(in: model) {
                let terms = batch.map { sample in
                    -ADPOTrainer.tokenLogProbs(model: model, promptIds: sample.promptIds, responseIds: sample.targetIds).mean()
                }
                return stacked(terms).mean()
            }
            return [taskLoss + auxLoss]
        }
        var rng = SplitMix64(seed: optimization.seed)
        var order: [Int] = []
        var cursor = 0
        var losses: [Float] = []
        losses.reserveCapacity(optimization.iterations)
        for step in 0 ..< optimization.iterations {
            guard !Task.isCancelled else {
                throw .inferenceError("moe_lora: calibration cancelled at step \(step)")
            }
            let batch = AdapterMergeMath.batchSlice(
                from: samples, batchSize: optimization.batchSize, order: &order, cursor: &cursor, rng: &rng
            )
            let (values, gradients) = stepFn(model as Module, batch)
            optimizer.update(model: model as Module, gradients: gradients)
            eval(model as Module, optimizer, values)
            let loss = values[0].item(Float.self)
            guard loss.isFinite else {
                throw .inferenceError("moe_lora: training loss became non-finite at step \(step)")
            }
            losses.append(loss)
        }
        return losses
    }

    private static func captureRouting(samples: [CATSoupTrainer.CalibrationSample], for model: any LanguageModel) -> MoERoutingSnapshot {
        MoELoRAMath.collectRoutingSnapshot(in: model) {
            for sample in samples {
                let ids = sample.promptIds + sample.targetIds
                guard ids.count > 1 else { continue }
                let input = MLXArray(ids.dropLast().map(Int32.init)).reshaped([1, ids.count - 1])
                let logits = model(input, cache: nil)
                eval(logits)
            }
        }
    }

    private static func collectAllMoEWeights(in model: Module) -> [String: MLXArray] {
        var weights: [String: MLXArray] = [:]
        for (path, module) in model.namedModules() where !path.isEmpty {
            guard let layer = module as? any MoELoRAAdapterLayer else { continue }
            weights["\(path).moe_gate"] = layer.gateWeight
            weights["\(path).moe_a"] = layer.loraA
            weights["\(path).moe_b"] = layer.loraB
        }
        return weights
    }
}

extension MoELoRAApplicator {
    static func extractLayerIndices(from modules: [String], totalLayers: Int) -> [Int]? {
        var indices = Set<Int>()
        for path in modules {
            let parts = path.split(separator: ".")
            if let pos = parts.firstIndex(of: "layers"), pos + 1 < parts.count, let idx = Int(parts[pos + 1]) {
                indices.insert(idx)
            }
        }
        guard !indices.isEmpty, indices.count < totalLayers else { return nil }
        return indices.sorted()
    }

    static func buildExpertParameters(
        loaded: [SuperAdapterComposer.LoadedSource],
        modules: [String],
        linears: [String: Linear],
        config: MoELoRAConfig,
        options: MoEComposeOptions
    ) throws(BasaltError) -> [String: MLXArray] {
        var params: [String: MLXArray] = [:]
        for (modIdx, modulePath) in modules.enumerated() {
            guard !Task.isCancelled else {
                throw .inferenceError("moe_lora: composition cancelled")
            }
            guard let linear = linears[modulePath] else {
                throw .invalidRequestStructure(details: "moe_lora: \(modulePath) belongs to no linear layer of this model")
            }
            let (outputs, inputs) = linear.shape
            let gate: MLXArray
            if options.zeroInitGate {
                gate = MLXArray.zeros([inputs, config.numExperts], dtype: .float32)
            } else {
                gate = withRandomState(MLXRandom.RandomState(seed: options.seed ^ UInt64(modIdx + 1))) {
                    MLXRandom.normal([inputs, config.numExperts]) * Float(0.02)
                }
            }
            let expertFactors = try resolveModuleFactors(
                loaded: loaded, modulePath: modulePath, linear: linear, modIdx: modIdx
            )
            let moeA: MLXArray
            let moeB: MLXArray
            if config.sharedA {
                let (sharedA, projectedBs) = buildSharedAParameters(
                    factors: expertFactors, inputs: inputs, outputs: outputs, rank: config.rank
                )
                moeA = sharedA.expandedDimensions(axis: 0)
                moeB = stacked(projectedBs, axis: 0)
            } else {
                let aList = expertFactors.map { padColumns($0.a, inputs: inputs, rank: config.rank) }
                let bList = expertFactors.map { padRows($0.b, rank: config.rank, outputs: outputs) }
                moeA = stacked(aList, axis: 0)
                moeB = stacked(bList, axis: 0)
            }
            eval(gate, moeA, moeB)
            params["\(modulePath).moe_gate"] = gate
            params["\(modulePath).moe_a"] = moeA
            params["\(modulePath).moe_b"] = moeB
        }
        return params
    }

    private static func resolveModuleFactors(
        loaded: [SuperAdapterComposer.LoadedSource],
        modulePath: String,
        linear: Linear,
        modIdx: Int
    ) throws(BasaltError) -> [(a: MLXArray, b: MLXArray)] {
        let (outputs, inputs) = linear.shape
        var factors: [(a: MLXArray, b: MLXArray)] = []
        factors.reserveCapacity(loaded.count)
        for (srcIdx, source) in loaded.enumerated() {
            if let pair = source.pairs[modulePath] {
                let resolved = try SuperAdapterComposer.resolvedFactors(
                    pair: pair,
                    source: source,
                    linear: linear,
                    seed: UInt64(modIdx * 31 + srcIdx + 1)
                )
                factors.append(resolved)
            } else {
                factors.append((
                    MLXArray.zeros([inputs, source.rank], dtype: .float32),
                    MLXArray.zeros([source.rank, outputs], dtype: .float32)
                ))
            }
        }
        return factors
    }

    private static func buildSharedAParameters(
        factors: [(a: MLXArray, b: MLXArray)],
        inputs: Int,
        outputs: Int,
        rank: Int
    ) -> (sharedA: MLXArray, bList: [MLXArray]) {
        var zBlocks: [MLXArray] = []
        zBlocks.reserveCapacity(factors.count)
        for factor in factors {
            let gram = matmul(factor.b, factor.b.transposed())
            eval(gram)
            let (uG, sG, _) = MLXLinalg.svd(gram, stream: .cpu)
            let rootS = sqrt(maximum(sG, MLXArray(Float(0))))
            zBlocks.append(matmul(factor.a, uG * rootS.expandedDimensions(axis: 0)))
        }
        let zAll = concatenated(zBlocks, axis: 1)
        eval(zAll)
        let uAll: MLXArray
        if zAll.dim(0) > zAll.dim(1) {
            let (qZ, rZ) = MLXLinalg.qr(zAll, stream: .cpu)
            let (uR, _, _) = MLXLinalg.svd(rZ, stream: .cpu)
            uAll = matmul(qZ, uR)
        } else {
            let (uFull, _, _) = MLXLinalg.svd(zAll, stream: .cpu)
            uAll = uFull
        }
        let activeRank = min(rank, uAll.dim(1))
        let aCore = uAll[0..., ..<activeRank]
        let sharedA = padColumns(aCore, inputs: inputs, rank: rank)
        let bList = factors.map { factor -> MLXArray in
            let projected = matmul(matmul(aCore.transposed(), factor.a), factor.b)
            return padRows(projected, rank: rank, outputs: outputs)
        }
        return (sharedA, bList)
    }

    private static func padColumns(_ matrix: MLXArray, inputs: Int, rank: Int) -> MLXArray {
        let extra = rank - matrix.dim(1)
        guard extra > 0 else { return matrix }
        return concatenated([matrix, MLXArray.zeros([inputs, extra], dtype: .float32)], axis: 1)
    }

    private static func padRows(_ matrix: MLXArray, rank: Int, outputs: Int) -> MLXArray {
        let extra = rank - matrix.dim(0)
        guard extra > 0 else { return matrix }
        return concatenated([matrix, MLXArray.zeros([extra, outputs], dtype: .float32)], axis: 0)
    }
}

extension MLXInferenceEngine {
    public func composeMoELoRA(
        sources: [SuperAdapterSpec.Source],
        topK: Int? = nil,
        seed: UInt64 = 42,
        outputDirectory: URL
    ) async throws(BasaltError) {
        let options = MoEComposeOptions(topK: topK, sharedA: false, loadBalanceWeight: 0.0, zeroInitGate: true, seed: seed)
        _ = try await composeMoELoRA(
            sources: sources,
            options: options,
            calibrationExamples: nil,
            calibrationSpec: nil,
            outputDirectory: outputDirectory
        )
    }

    public func composeMoELoRA(
        sources: [SuperAdapterSpec.Source],
        options: MoEComposeOptions,
        calibrationExamples: [CalibrationTextPair]?,
        calibrationSpec: MoERouterCalibrationSpec?,
        outputDirectory: URL
    ) async throws(BasaltError) -> (routingBefore: MoERoutingSnapshot?, routingAfter: MoERoutingSnapshot?, losses: [Float]?) {
        guard let container else { throw .modelNotLoaded }
        return try await Self.labRun(container, "MoE-LoRA composition") { context in
            let hasCalibration = !(calibrationExamples ?? []).isEmpty
            var resolvedOptions = options
            if hasCalibration { resolvedOptions.zeroInitGate = false }
            let moe = try MoELoRAApplicator.composeFromSources(sources: sources, options: resolvedOptions, for: context.model)
            if let examples = calibrationExamples, !examples.isEmpty {
                let spec = calibrationSpec ?? MoERouterCalibrationSpec(loadBalanceWeight: options.loadBalanceWeight, seed: options.seed)
                let eos = context.tokenizer.eosTokenId.map { [$0] } ?? []
                let samples = try examples.compactMap { row -> CATSoupTrainer.CalibrationSample? in
                    let promptIds = try Self.labPrompt(row.prompt, context)
                    let targetIds = context.tokenizer.encode(text: row.completion, addSpecialTokens: false) + eos
                    guard !promptIds.isEmpty, !targetIds.isEmpty else { return nil }
                    let maxTarget = max(1, spec.maxSeqLen - promptIds.count)
                    return CATSoupTrainer.CalibrationSample(promptIds: promptIds, targetIds: Array(targetIds.prefix(maxTarget)))
                }
                let report = try MoELoRAApplicator.calibrateRouterOnly(
                    container: moe,
                    samples: samples,
                    spec: spec,
                    for: context.model,
                    outputDirectory: outputDirectory
                )
                return (report.routingBefore, report.routingAfter, report.losses)
            }
            do {
                try moe.save(to: outputDirectory)
            } catch {
                throw BasaltError.inferenceError("moe_lora: could not save to \(outputDirectory.path): \(error.localizedDescription)")
            }
            return (nil, nil, nil)
        }
    }
}
