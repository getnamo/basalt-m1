import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("Adapter composition value core: TIES, DARE, CAT LoRA Soups, MoE-LoRA configs, and calibration loader (#1075)")
struct AdapterCompositionCoreTests {
    @Test("AdapterMergeMath implements exact DARE seeded drop-rescale, TIES top-k trim, sign election, and disjoint merge")
    func mergeMathOracles() {
        let trimmed = AdapterMergeMath.trimTopK(values: [0.1, -0.8, 0.2, 0.6, -0.05], density: 0.4)
        #expect(trimmed == [0, -0.8, 0, 0.6, 0])

        let d0: [Float] = [1.0, -0.5, 0.2, -0.9]
        let d1: [Float] = [0.6, 0.9, -0.1, 0.1]
        let d2: [Float] = [-0.95, 0.7, 0.8, -0.6]
        let merged = AdapterMergeMath.tiesMerge(deltas: [d0, d1, d2], weights: [1.0, 1.0, 1.0], density: 0.5, scalingLambda: 2.0)
        #expect(Swift.abs(merged[0] - 1.6) < 1e-5)
        #expect(Swift.abs(merged[1] - 1.8) < 1e-5)
        #expect(Swift.abs(merged[2] - 1.6) < 1e-5)
        #expect(Swift.abs(merged[3] - (-1.8)) < 1e-5)

        let raw = Array(repeating: Float(1.0), count: 200)
        let dareA = AdapterMergeMath.dareRescale(values: raw, dropRate: 0.5, seed: 77)
        let dareB = AdapterMergeMath.dareRescale(values: raw, dropRate: 0.5, seed: 77)
        #expect(dareA == dareB)
        #expect(dareA.allSatisfy { $0 == 0.0 || $0 == 2.0 })
        #expect(dareA.contains(0.0) && dareA.contains(2.0))
    }

    @Test("AdapterMergeStrategy, MoELoRAConfig, CATSoupConfig, and AdapterCalibrationLoader validate inputs and Codable round-trip")
    func configValidationAndCalibrationLoader() throws {
        let strat = AdapterMergeStrategy.dareTies(density: 0.3, dropRate: 0.4, scalingLambda: 1.2, seed: 9, svdRank: 8)
        try strat.validate()
        let decodedStrat = try JSONDecoder().decode(AdapterMergeStrategy.self, from: JSONEncoder().encode(strat))
        #expect(decodedStrat == strat)

        let badStrats: [AdapterMergeStrategy] = [
            .ties(density: 0.0, scalingLambda: 1.0, svdRank: nil),
            .ties(density: 1.1, scalingLambda: 1.0, svdRank: nil),
            .dareLinear(dropRate: 1.0, scalingLambda: 1.0, seed: 1, svdRank: nil),
            .dareTies(density: 0.2, dropRate: -0.1, scalingLambda: 1.0, seed: 1, svdRank: nil),
            .taskArithmetic(scale: .nan, svdRank: nil),
            .ties(density: 0.2, scalingLambda: 1.0, svdRank: 0),
        ]
        for bad in badStrats {
            #expect(throws: BasaltError.self) { try bad.validate() }
        }

        let moe = MoELoRAConfig(rank: 4, numExperts: 4, topK: 2, sharedA: true, scale: 10.0)
        try moe.validate()
        #expect(moe.parameterCount(inputDim: 16, outputDim: 32) == 16 * 4 + 16 * 4 + 4 * 4 * 32)
        var badMoe = moe
        badMoe.topK = 5
        #expect(throws: BasaltError.self) { try badMoe.validate() }

        let cat = CATSoupConfig(iterations: 12, learningRate: 0.05)
        try cat.validate()
        var badCat = cat
        badCat.learningRate = 0
        #expect(throws: BasaltError.self) { try badCat.validate() }

        let jsonl = """
        {"prompt": "Hello", "completion": "World"}
        {"messages": [{"role": "user", "content": "Sum 1+1"}], "chosen": "2"}
        """
        let parsed = try AdapterCalibrationLoader.parse(jsonl: jsonl)
        #expect(parsed == [CalibrationTextPair(prompt: "Hello", completion: "World"), CalibrationTextPair(prompt: "Sum 1+1", completion: "2")])
        #expect(throws: BasaltError.self) { _ = try AdapterCalibrationLoader.parse(jsonl: #"{"prompt":"only"}"#) }
    }
}

@Suite("Adapter composition CLI flags: basalt models compose parses DARE-TIES, CAT, MoE-LoRA and rejects invalid flags (#1075)")
struct AdapterCompositionCLITests {
    @Test("ComposeAdaptersSubcommand parses dare-ties, cat, and moe modes and resolves sources")
    func parsesComposeSubcommands() throws {
        let dareTies = try ComposeAdaptersSubcommand.parse([
            "org/model",
            "--adapter", "sql=/tmp/sql:0.8",
            "--adapter", "math=/tmp/math:0.5",
            "--mode", "dare-ties",
            "--density", "0.3",
            "--dare-drop-rate", "0.4",
            "--lambda", "1.2",
            "--svd-rank", "8",
            "--output", "/tmp/out",
        ])
        let sources = try dareTies.resolveSources()
        #expect(sources.count == 2 && sources[0].name == "sql" && Swift.abs(sources[0].weight - 0.8) < 1e-6)
        #expect(dareTies.resolveMergeStrategy() == .dareTies(density: 0.3, dropRate: 0.4, scalingLambda: 1.2, seed: 42, svdRank: 8))

        let cat = try ComposeAdaptersSubcommand.parse([
            "org/model", "--adapter", "/tmp/a", "--adapter", "/tmp/b",
            "--mode", "cat", "--cat-dataset", "cal.jsonl", "--cat-iterations", "15", "--output", "/tmp/out",
        ])
        #expect(cat.mode == .cat && cat.catDataset == "cal.jsonl" && cat.catIterations == 15)

        let moe = try ComposeAdaptersSubcommand.parse([
            "org/model", "--adapter", "a=/tmp/a", "--adapter", "b=/tmp/b",
            "--mode", "moe", "--moe-top-k", "1", "--output", "/tmp/moe-out",
        ])
        #expect(moe.mode == .moe && moe.moeTopK == 1)
    }

    @Test("ComposeAdaptersSubcommand rejects invalid mode options, duplicate names, missing CAT dataset, and out-of-range top-k")
    func rejectsInvalidComposeFlags() {
        let bad: [[String]] = [
            ["org/model", "--output", "/tmp/out"],
            ["org/model", "--adapter", "dup=/tmp/a", "--adapter", "dup=/tmp/b", "--output", "/tmp/out"],
            ["org/model", "--adapter", "/tmp/a", "--mode", "cat", "--output", "/tmp/out"],
            ["org/model", "--adapter", "/tmp/a", "--mode", "moe", "--output", "/tmp/out"],
            ["org/model", "--adapter", "/tmp/a", "--adapter", "/tmp/b", "--mode", "moe", "--moe-top-k", "3", "--output", "/tmp/out"],
            ["org/model", "--adapter", "/tmp/a", "--mode", "ties", "--density", "0", "--output", "/tmp/out"],
            ["org/model", "--adapter", "/tmp/a", "--mode", "dare-linear", "--dare-drop-rate", "1.0", "--output", "/tmp/out"],
        ]
        for args in bad {
            #expect(throws: (any Error).self, "\(args)") {
                _ = try ComposeAdaptersSubcommand.parse(args)
            }
        }
    }
}

@Suite("Adapter composition MLX & TinyModel parity: DARE-TIES, CAT LoRA Soups, and MoE-LoRA (#1075, #228)", .serialized)
struct AdapterCompositionEngineTests {
    @Test("DARE-TIES, TIES, and SVD rank recovery match CPU/dense oracles and reload cleanly on TinyModel Qwen3")
    func dareTiesAndSVDCompositionParity() throws {
        let deltas = [
            MLXArray([Float(1.0), -0.5, 0.2, -0.9], [2, 2]),
            MLXArray([Float(0.6), 0.9, -0.1, 0.1], [2, 2]),
            MLXArray([Float(-0.2), 0.7, 0.8, -0.8], [2, 2]),
        ]
        let gpuTies = try AdapterMergeComposer.mergeDeltas(deltas, weights: [1, 1, 1], strategy: .ties(density: 0.5, scalingLambda: 2.0))
        eval(gpuTies)
        let cpuTies = AdapterMergeMath.tiesMerge(
            deltas: deltas.map { $0.asArray(Float.self) }, weights: [1, 1, 1], density: 0.5, scalingLambda: 2.0
        )
        for (got, expected) in zip(gpuTies.asArray(Float.self), cpuTies) {
            #expect(Swift.abs(got - expected) < 1e-5)
        }

        let wide = MLXRandom.normal([8, 4], scale: 0.1)
        let low = MLXRandom.normal([4, 6], scale: 0.1)
        let exactDelta = matmul(wide, low)
        let (aRec, bRec) = try AdapterMergeComposer.factorizeDeltaToLoRA(exactDelta, rank: 4)
        let recon = matmul(aRec, bRec)
        eval(exactDelta, recon)
        #expect(MLX.abs(recon - exactDelta).max().item(Float.self) < 1e-4)

        let model = try TinyModel.make(.qwen3)
        let numLayers = (model as? LoRAModel)?.loraLayers.count ?? 4
        let dirA = try Self.writeLoRADir(pairs: Self.makePairs(for: model, rank: 2, seed: 301), rank: 2, scale: 1.0, numLayers: numLayers)
        let dirB = try Self.writeLoRADir(pairs: Self.makePairs(for: model, rank: 2, seed: 302), rank: 2, scale: 1.0, numLayers: numLayers)
        defer {
            try? FileManager.default.removeItem(at: dirA)
            try? FileManager.default.removeItem(at: dirB)
        }

        let sources = [SuperAdapterSpec.Source(name: "a", directory: dirA, weight: 0.8), .init(name: "b", directory: dirB, weight: 0.6)]
        let dareTiesA = try SuperAdapterComposer.compose(sources: sources, strategy: .dareTies(density: 0.4, dropRate: 0.5, scalingLambda: 1.0, seed: 42, svdRank: 2), for: model)
        let dareTiesB = try SuperAdapterComposer.compose(sources: sources, strategy: .dareTies(density: 0.4, dropRate: 0.5, scalingLambda: 1.0, seed: 42, svdRank: 2), for: model)
        #expect(dareTiesA.configuration.loraParameters.rank == 2)
        let dictA = Dictionary(uniqueKeysWithValues: dareTiesA.parameters.flattened())
        let dictB = Dictionary(uniqueKeysWithValues: dareTiesB.parameters.flattened())
        for key in dictA.keys {
            #expect(MLX.abs(dictA[key]! - dictB[key]!).max().item(Float.self) == 0)
        }

        let adapted = try TinyModel.make(.qwen3)
        let tokens = MLXArray([Int32(1), 2, 3, 4]).reshaped([1, 4])
        let baseLogits = adapted(tokens, cache: nil)
        try adapted.load(adapter: dareTiesA)
        let mergedLogits = adapted(tokens, cache: nil)
        #expect(MLX.abs(mergedLogits - baseLogits).max().item(Float.self) > 1e-4)
    }

    @Test("CAT LoRA Soups optimizes layerwise mixing weights over calibration tokens, prefers aligned adapter, and exports standard LoRAContainer")
    func catSoupCalibrationAndExport() throws {
        let model = try TinyModel.make(.qwen3)
        let beforeBits = Self.parameterBits(model)
        let numLayers = (model as? LoRAModel)?.loraLayers.count ?? 4
        let sample = CATSoupTrainer.CalibrationSample(promptIds: [1, 2, 3], targetIds: [4, 5, 6])

        let oracleModel = try TinyModel.make(.qwen3)
        let oracleCfg = try MLXInferenceEngine.attachLoRA(to: oracleModel, layers: [2, 3], rank: 2, keys: ["self_attn.q_proj", "self_attn.v_proj"])
        let opt = AdamW(learningRate: 2e-2)
        let stepFn = valueAndGrad(model: oracleModel as Module) { (_, _: Int) in
            [-ADPOTrainer.tokenLogProbs(model: oracleModel, promptIds: sample.promptIds, responseIds: sample.targetIds).mean()]
        }
        for _ in 0 ..< 8 {
            let (_, grads) = stepFn(oracleModel as Module, 0)
            opt.update(model: oracleModel as Module, gradients: grads)
            eval(oracleModel as Module, opt)
        }
        let goodPairs = oracleModel.trainableParameters().flattened().reduce(into: [String: (MLXArray, MLXArray)]()) { acc, entry in
            if entry.0.hasSuffix(".lora_a") {
                let path = String(entry.0.dropLast(".lora_a".count))
                acc[path] = (entry.1, acc[path]?.1 ?? MLXArray(0))
            } else if entry.0.hasSuffix(".lora_b") {
                let path = String(entry.0.dropLast(".lora_b".count))
                acc[path] = (acc[path]?.0 ?? MLXArray(0), entry.1)
            }
        }.map { ($0.key, $0.value.0, $0.value.1) }.sorted { $0.0 < $1.0 }
        let badPairs = goodPairs.map { ($0.0, $0.1, -($0.2)) }

        let goodDir = try Self.writeLoRADir(pairs: goodPairs, rank: 2, scale: oracleCfg.loraParameters.scale, numLayers: numLayers)
        let badDir = try Self.writeLoRADir(pairs: badPairs, rank: 2, scale: oracleCfg.loraParameters.scale, numLayers: numLayers)
        let saveDir = FileManager.default.temporaryDirectory.appending(path: "cat-out-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: goodDir)
            try? FileManager.default.removeItem(at: badDir)
            try? FileManager.default.removeItem(at: saveDir)
        }

        var config = CATSoupConfig(iterations: 12, learningRate: 0.25, batchSize: 1, perLayer: true, seed: 1075)
        config.normalizeWeights = true
        let (composed, report) = try CATSoupTrainer.calibrate(
            sources: [.init(name: "good", directory: goodDir), .init(name: "bad", directory: badDir)],
            samples: [sample],
            config: config,
            for: model,
            outputDirectory: saveDir
        )
        #expect(report.losses.count == 12 && report.calibrationLossAfter < report.calibrationLossBefore)
        let meanGood = report.learnedAlphas.map { $0[0] }.reduce(0, +) / Float(report.learnedAlphas.count)
        let meanBad = report.learnedAlphas.map { $0[1] }.reduce(0, +) / Float(report.learnedAlphas.count)
        #expect(meanGood > meanBad)
        #expect(Self.parameterBits(model) == beforeBits)
        #expect(composed.configuration.loraParameters.rank == 4)

        let checkModel = try TinyModel.make(.qwen3)
        try checkModel.load(adapter: composed)
        let reloadedLoss = -ADPOTrainer.tokenLogProbs(model: checkModel, promptIds: sample.promptIds, responseIds: sample.targetIds).mean()
        eval(reloadedLoss)
        #expect(Swift.abs(reloadedLoss.item(Float.self) - report.calibrationLossAfter) < 1e-4)
        #expect(FileManager.default.fileExists(atPath: saveDir.appending(component: "adapters.safetensors").path))
    }

    @Test("MoE-LoRA supports top-k/softmax routing, HydraLoRA shared-A training, and bit-identical save/reload")
    func moeLoRARoutingAndHydraCalibration() throws {
        let logits = MLXArray([Float(3.0), 1.0, 2.0, -4.0, 0.5, 4.0, -1.0, 2.5], [2, 4])
        let sparse = MoELoRAMath.routingWeights(logits: logits, topK: 2)
        eval(sparse)
        let row0 = sparse[0].asArray(Float.self)
        #expect(Swift.abs(row0.reduce(0, +) - 1.0) < 1e-5)
        #expect(row0[1] == 0.0 && row0[3] == 0.0 && row0[0] > row0[2])
        let lbLoss = MoELoRAMath.loadBalanceLoss(routingWeights: sparse)
        eval(lbLoss)
        #expect(lbLoss.item(Float.self).isFinite && lbLoss.item(Float.self) >= 1.0)

        let model = try TinyModel.make(.qwen3)
        let beforeBits = Self.parameterBits(model)
        var config = MoELoRAConfig(rank: 4, numExperts: 3, topK: 2, sharedA: true, scale: 10.0)
        config.layers = [2, 3]
        config.targetSuffixes = ["self_attn.q_proj", "self_attn.v_proj"]
        let sample = CATSoupTrainer.CalibrationSample(promptIds: [1, 2, 3], targetIds: [4, 5, 6])
        let saveDir = FileManager.default.temporaryDirectory.appending(path: "moe-saved-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: saveDir) }

        let (losses, container) = try MoELoRAApplicator.trainCalibration(
            config: config,
            samples: [sample],
            optimization: CATSoupConfig(iterations: 8, learningRate: 2e-2, batchSize: 1, seed: 42),
            for: model,
            outputDirectory: saveDir
        )
        let firstLoss = try #require(losses.first)
        let lastLoss = try #require(losses.last)
        #expect(losses.count == 8 && lastLoss < firstLoss)
        #expect(Self.parameterBits(model) == beforeBits)

        let reloadedContainer = try MoELoRAAdapterContainer.from(directory: saveDir)
        let adaptedA = try TinyModel.make(.qwen3)
        let adaptedB = try TinyModel.make(.qwen3)
        let tokens = MLXArray([Int32(1), 2, 3, 4]).reshaped([1, 4])
        let baseLogits = adaptedA(tokens, cache: nil)
        try adaptedA.load(adapter: container)
        try adaptedB.load(adapter: reloadedContainer)
        let logitsA = adaptedA(tokens, cache: nil)
        let logitsB = adaptedB(tokens, cache: nil)
        #expect(MLX.abs(logitsA - logitsB).max().item(Float.self) == 0.0)
        #expect(MLX.abs(logitsA - baseLogits).max().item(Float.self) > 1e-4)

        reloadedContainer.unload(from: adaptedB)
        #expect(Self.parameterBits(adaptedB) == beforeBits)
    }

    @Test("MoE-LoRA supports QuantizedLinear bases and composeFromSources with bit-identical revert")
    func moeLoRAQuantizedAndSourceComposition() throws {
        let model = try TinyModel.make(.qwen3)
        let tokens = MLXArray([Int32(1), 2, 3, 4]).reshaped([1, 4])
        let baseLogits = model(tokens, cache: nil)
        let qModel = try TinyModel.make(.qwen3)
        MLXNN.quantize(model: qModel, groupSize: 32, bits: 4, mode: .affine)
        let qBefore = Self.parameterBits(qModel)
        var qCfg = MoELoRAConfig(rank: 2, numExperts: 2, topK: 1, sharedA: false)
        qCfg.layers = [2]
        qCfg.targetSuffixes = ["self_attn.q_proj"]
        _ = try MoELoRAApplicator.apply(to: qModel, config: qCfg)
        let qOut = qModel(tokens, cache: nil)
        eval(qOut)
        #expect(qOut.ndim == 3 && qOut.dim(0) == 1 && qOut.dim(1) == 4 && qOut.dim(2) > 0)
        _ = PHMAdapterApplicator.revert(in: qModel)
        #expect(Self.parameterBits(qModel) == qBefore)

        let numLayers = (model as? LoRAModel)?.loraLayers.count ?? 4
        let dir0 = try Self.writeLoRADir(pairs: Self.makePairs(for: model, rank: 2, seed: 401), rank: 2, scale: 1.0, numLayers: numLayers)
        let dir1 = try Self.writeLoRADir(pairs: Self.makePairs(for: model, rank: 2, seed: 402), rank: 2, scale: 1.0, numLayers: numLayers)
        defer {
            try? FileManager.default.removeItem(at: dir0)
            try? FileManager.default.removeItem(at: dir1)
        }
        let moeFromSources = try MoELoRAApplicator.composeFromSources(
            sources: [.init(name: "e0", directory: dir0), .init(name: "e1", directory: dir1)],
            topK: 1,
            for: model
        )
        let composedHost = try TinyModel.make(.qwen3)
        try composedHost.load(adapter: moeFromSources)
        let composedOut = composedHost(tokens, cache: nil)
        #expect(MLX.abs(composedOut - baseLogits).max().item(Float.self) > 1e-4)
    }
}

extension AdapterCompositionEngineTests {
    private static func parameterBits(_ model: Module) -> [String: [UInt32]] {
        let flat = model.parameters().flattened()
        eval(flat.map(\.1))
        var out: [String: [UInt32]] = [:]
        for (key, array) in flat {
            out[key] = array.dtype == .uint32
                ? array.asArray(UInt32.self)
                : array.asType(.float32).asArray(Float.self).map(\.bitPattern)
        }
        return out
    }

    private static func writeLoRADir(pairs: [(String, MLXArray, MLXArray)], rank: Int, scale: Float, numLayers: Int) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "comp-lora-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let keys = Array(Set(pairs.compactMap { PEFTLoRAReader.layerRelative($0.0) })).sorted()
        let config = LoRAConfiguration(numLayers: numLayers, fineTuneType: .lora, loraParameters: .init(rank: rank, scale: scale, keys: keys))
        try JSONEncoder().encode(config).write(to: dir.appending(component: "adapter_config.json"))
        var arrays: [String: MLXArray] = [:]
        for (path, a, b) in pairs {
            arrays["\(path).lora_a"] = a
            arrays["\(path).lora_b"] = b
        }
        try MLX.save(arrays: arrays, url: dir.appending(component: "adapters.safetensors"))
        return dir
    }

    private static func makePairs(for model: Module, rank: Int, seed: UInt64) -> [(String, MLXArray, MLXArray)] {
        let linears = model.namedModules()
            .compactMap { path, mod in (mod as? Linear).map { (path, $0) } }
            .filter { path, _ in path.hasSuffix("q_proj") || path.hasSuffix("v_proj") }
        return withRandomState(MLXRandom.RandomState(seed: seed)) {
            linears.map { path, linear in
                let (outDim, inDim) = linear.shape
                let a = MLXRandom.normal([inDim, rank]) * Float(0.08)
                let b = MLXRandom.normal([rank, outDim]) * Float(0.08)
                return (path, a, b)
            }
        }
    }
}
