import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("MoE-LoRA value core: AdapterSpec, MoERoutingSnapshot, MoEFusePolicy, and AdapterComposeRequest (#1136)")
struct MoELoRAValueCoreTests {
    @Test("AdapterMethod.moeLoRA validates, counts shared/independent parameters, and matches parameter budget")
    func adapterSpecMoELoRAAndBudget() throws {
        let dims = [(64, 64), (64, 128)]
        let sharedCfg = MoELoRAConfig(rank: 4, numExperts: 4, topK: 2, sharedA: true, scale: 10.0, loadBalanceWeight: 0.01)
        let indepCfg = MoELoRAConfig(rank: 4, numExperts: 4, topK: 2, sharedA: false, scale: 10.0, loadBalanceWeight: 0.01)
        let shared = AdapterMethod.moeLoRA(sharedCfg)
        let indep = AdapterMethod.moeLoRA(indepCfg)
        try shared.validate()
        try indep.validate()
        #expect(shared.scale == 10.0)
        let expectedShared = (64 * 4 + 64 * 4 + 4 * 4 * 64) + (64 * 4 + 64 * 4 + 4 * 4 * 128)
        #expect(shared.parameterCount(projections: dims) == expectedShared)
        #expect(indep.parameterCount(projections: dims) > shared.parameterCount(projections: dims))

        let loraRef = AdapterSpec(method: .lora(rank: 16, scale: 16.0))
        let matched = try loraRef.matchingBudget(
            to: .moeLoRA(numExperts: 4, topK: 2, sharedA: true, scale: 10.0, loadBalanceWeight: 0.02),
            projections: dims
        )
        if case .moeLoRA(let cfg) = matched.method {
            #expect(cfg.rank >= 1 && cfg.numExperts == 4 && cfg.topK == 2 && cfg.sharedA && cfg.scale == 10.0 && cfg.loadBalanceWeight == 0.02)
        } else {
            Issue.record("expected moeLoRA method")
        }
        #expect(throws: BasaltError.self) {
            try AdapterMethod.moeLoRA(MoELoRAConfig(rank: 4, numExperts: 1, topK: 1, sharedA: true, scale: 10.0, loadBalanceWeight: 0.01)).validate()
        }
        #expect(throws: BasaltError.self) {
            try AdapterMethod.moeLoRA(MoELoRAConfig(rank: 4, numExperts: 4, topK: 2, sharedA: true, scale: 10.0, loadBalanceWeight: -0.1)).validate()
        }
    }

    @Test("MoERoutingSnapshot computes exact entropy, load-balance score, and frequencies")
    func routingSnapshotMetrics() throws {
        let uniform = MoERoutingSnapshot.from(routingRows: [
            [0.25, 0.25, 0.25, 0.25],
            [0.25, 0.25, 0.25, 0.25],
        ])
        #expect(uniform.totalTokens == 2 && uniform.numExperts == 4)
        #expect(abs(uniform.normalizedEntropy - 1.0) < 1e-5)
        #expect(abs(uniform.loadBalanceScore - 1.0) < 1e-5)

        let collapsed = MoERoutingSnapshot.from(routingRows: [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ])
        #expect(collapsed.totalTokens == 2 && collapsed.expertFrequencies == [1.0, 0.0, 0.0, 0.0])
        #expect(abs(collapsed.normalizedEntropy) < 1e-5)
        #expect(abs(collapsed.loadBalanceScore - 4.0) < 1e-5)

        let spec = MoERouterCalibrationSpec(iterations: 10, learningRate: 1e-2, batchSize: 2, maxSeqLen: 64, loadBalanceWeight: 0.05, seed: 7)
        try spec.validate()
        var badSpec = spec
        badSpec.loadBalanceWeight = -1
        #expect(throws: BasaltError.self) { try badSpec.validate() }
        let decodedPolicy = try JSONDecoder().decode(MoEFusePolicy.self, from: JSONEncoder().encode(MoEFusePolicy.collapseMean))
        #expect(decodedPolicy == .collapseMean)
    }

    @Test("AdapterComposeRequest validates modes, source uniqueness, calibration bounds, and Codable round-trips")
    func composeRequestContracts() throws {
        var req = AdapterComposeRequest(
            model: "org/base",
            outputId: "local/moe-out",
            mode: .moe,
            sources: [.init(name: "a", adapter: "org/a", weight: 1.0), .init(name: "b", adapter: "org/b", weight: 0.5)]
        )
        req.moeTopK = 1
        req.moeSharedA = true
        req.moeLoadBalanceWeight = 0.02
        req.calibrationExamples = [CalibrationTextPair(prompt: "hi", completion: "there")]
        try req.validate()
        let roundTrip = try JSONDecoder().decode(AdapterComposeRequest.self, from: JSONEncoder().encode(req))
        #expect(roundTrip == req)
        #expect(roundTrip.moeCalibrationSpec().loadBalanceWeight == 0.02)

        var badCat = req
        badCat.mode = .cat
        badCat.calibrationExamples = nil
        badCat.calibrationDatasetPath = nil
        #expect(throws: BasaltError.self) { try badCat.validate() }

        var tooMany = req
        tooMany.calibrationExamples = Array(repeating: CalibrationTextPair(prompt: "p", completion: "c"), count: 257)
        #expect(throws: BasaltError.self) { try tooMany.validate() }

        var badTopK = req
        badTopK.moeTopK = 3
        #expect(throws: BasaltError.self) { try badTopK.validate() }
    }
}

@Suite("MoE-LoRA math: sparse decode parity, Switch top-1 gradient, load-balance entropy, and QuantizedLinear fused (#1136, #228)", .serialized)
struct MoELoRAMathAndTrainingTests {
    @Test("Sparse T==1 decode matches denseExpertDelta within 1e-5 across topK and sharedA on Linear")
    func sparseDecodeMatchesDenseOracle() throws {
        let base = Linear(32, 24, bias: true)
        let x1 = withRandomState(MLXRandom.RandomState(seed: 1136)) {
            MLXRandom.normal([1, 1, 32], dtype: .float32)
        }
        for sharedA in [false, true] {
            for topK in [1, 2] {
                let cfg = MoELoRAConfig(rank: 4, numExperts: 4, topK: topK, sharedA: sharedA, scale: 8.0)
                let layer = try withRandomState(MLXRandom.RandomState(seed: UInt64(100 + topK * 10 + (sharedA ? 1 : 0)))) {
                    try MoELoRALinear(linear: base, config: cfg)
                }
                let nonZeroB = withRandomState(MLXRandom.RandomState(seed: 999)) {
                    MLXRandom.normal(layer.loraB.shape) * Float(0.05)
                }
                layer.update(parameters: ModuleParameters.unflattened([("moe_b", nonZeroB)]))
                eval(layer)

                let sparseOut = layer(x1)
                let denseOut = base(x1) + MoELoRAMath.denseExpertDelta(
                    x: x1, gateWeight: layer.gateWeight, loraA: layer.loraA, loraB: layer.loraB, config: cfg
                )
                eval(sparseOut, denseOut)
                let diff = abs(sparseOut.asType(.float32) - denseOut.asType(.float32)).max().item(Float.self)
                #expect(diff < 1e-5, "sharedA=\(sharedA) topK=\(topK) diff=\(diff)")
            }
        }
    }

    @Test("Switch-style topK == 1 routing produces non-zero moe_gate gradients and load-balance weight increases entropy")
    func switchTopOneGradientAndLoadBalanceEntropy() throws {
        let base = Linear(16, 16, bias: false)
        let cfg = MoELoRAConfig(rank: 2, numExperts: 4, topK: 1, sharedA: true, scale: 4.0, loadBalanceWeight: 0.0)
        let layer = try withRandomState(MLXRandom.RandomState(seed: 17)) { try MoELoRALinear(linear: base, config: cfg) }
        let nonZeroB = withRandomState(MLXRandom.RandomState(seed: 18)) { MLXRandom.normal(layer.loraB.shape) * Float(0.1) }
        layer.update(parameters: ModuleParameters.unflattened([("moe_b", nonZeroB)]))
        let x = withRandomState(MLXRandom.RandomState(seed: 19)) { MLXRandom.normal([1, 4, 16]) }
        let (_, grads) = valueAndGrad(model: layer) { (m: MoELoRALinear, inp: MLXArray) in
            let out = m(inp)
            return [(out * out).mean()]
        }(layer, x)
        let gateGrad = try #require(grads.flattened().first { $0.0 == "moe_gate" }?.1)
        eval(gateGrad)
        #expect(abs(gateGrad).max().item(Float.self) > 1e-6)

        let entropyZero = try Self.trainSkewedRouterEntropy(loadBalanceWeight: 0.0)
        let entropyBalanced = try Self.trainSkewedRouterEntropy(loadBalanceWeight: 2.0)
        #expect(entropyBalanced > entropyZero + 0.05, "balanced=\(entropyBalanced) zero=\(entropyZero)")
    }

    @Test("QuantizedMoELoRALinear and QuantizedCATLoRALinear preserve bias/globalScale and fuse non-trivially")
    func quantizedFusedPreservesDeltaAndGlobalScale() throws {
        let base = Linear(64, 64, bias: true)
        let qAffine = QuantizedLinear(weight: base.weight, bias: base.bias, groupSize: 32, bits: 4, mode: .affine)
        let qNVFP4 = QuantizedLinear(weight: base.weight, bias: base.bias, groupSize: 16, bits: 4, mode: .nvfp4)
        let x = withRandomState(MLXRandom.RandomState(seed: 55)) { MLXRandom.normal([1, 2, 64]) }

        for (label, qLinear) in [("affine", qAffine), ("nvfp4", qNVFP4)] {
            var cfg = MoELoRAConfig(rank: 4, numExperts: 2, topK: 2, sharedA: false, scale: 8.0)
            cfg.loadBalanceWeight = 0.0
            let qMoE = try withRandomState(MLXRandom.RandomState(seed: 56)) { try QuantizedMoELoRALinear(linear: qLinear, config: cfg) }
            let zeroGate = MLXArray.zeros(qMoE.gateWeight.shape, dtype: .float32)
            let bigB = withRandomState(MLXRandom.RandomState(seed: 57)) { MLXRandom.normal(qMoE.loraB.shape) * Float(0.2) }
            qMoE.update(parameters: ModuleParameters.unflattened([("moe_gate", zeroGate), ("moe_b", bigB)]))
            eval(qMoE)
            let fusedQ = try #require(qMoE.fused() as? QuantizedLinear)
            #expect((fusedQ.bias != nil) == (qLinear.bias != nil), "\(label)")
            #expect((fusedQ.globalScale != nil) == (qLinear.globalScale != nil), "\(label)")
            let unfusedOut = qMoE(x).asType(.float32)
            let fusedOut = fusedQ(x).asType(.float32)
            let baseOut = qLinear(x).asType(.float32)
            eval(unfusedOut, fusedOut, baseOut)
            #expect(abs(fusedOut - baseOut).max().item(Float.self) > 1e-2, "\(label) fused must not drop delta")
            #expect(abs(fusedOut - unfusedOut).mean().item(Float.self) < abs(baseOut - unfusedOut).mean().item(Float.self), "\(label)")

            let catB = withRandomState(MLXRandom.RandomState(seed: 58)) { MLXRandom.normal([4, 64]) * Float(0.4) }
            let catA = withRandomState(MLXRandom.RandomState(seed: 59)) { MLXRandom.normal([64, 4]) * Float(0.4) }
            let qCAT = QuantizedCATLoRALinear(
                linear: qLinear,
                aBlocks: [catA],
                bBlocks: [catB],
                initialAlpha: [1.0],
                normalizeWeights: false
            )
            let fusedCAT = try #require(qCAT.fused() as? QuantizedLinear)
            #expect((fusedCAT.globalScale != nil) == (qLinear.globalScale != nil), "\(label) cat")
            let catOut = qCAT(x).asType(.float32)
            let catFusedOut = fusedCAT(x).asType(.float32)
            eval(catOut, catFusedOut)
            #expect(abs(catFusedOut - baseOut).max().item(Float.self) > 1e-2, "\(label) cat fused must not drop delta")
            #expect(abs(catFusedOut - catOut).mean().item(Float.self) < abs(baseOut - catOut).mean().item(Float.self), "\(label)")
        }
    }

    private static func trainSkewedRouterEntropy(loadBalanceWeight: Float) throws -> Float {
        let base = Linear(16, 16, bias: false)
        let cfg = MoELoRAConfig(rank: 2, numExperts: 4, topK: 1, sharedA: true, scale: 1.0, loadBalanceWeight: loadBalanceWeight)
        let layer = try withRandomState(MLXRandom.RandomState(seed: 31)) { try MoELoRALinear(linear: base, config: cfg) }
        let biasRow = MLXArray([Float(1.8), -0.6, -0.6, -0.6], [1, 4])
        let dirRows = withRandomState(MLXRandom.RandomState(seed: 34)) { MLXRandom.normal([15, 4]) * Float(0.35) }
        let skewedGate = concatenated([biasRow, dirRows], axis: 0)
        let nonZeroB = withRandomState(MLXRandom.RandomState(seed: 32)) { MLXRandom.normal(layer.loraB.shape) * Float(0.02) }
        layer.update(parameters: ModuleParameters.unflattened([("moe_gate", skewedGate), ("moe_b", nonZeroB)]))
        try layer.freezeExpertsKeepGateOnly()
        let xBias = MLXArray.ones([1, 32, 1], dtype: .float32)
        let xFeatures = withRandomState(MLXRandom.RandomState(seed: 33)) { MLXRandom.normal([1, 32, 15], dtype: .float32) }
        let x = concatenated([xBias, xFeatures], axis: -1)
        let target = base(x)
        let opt = AdamW(learningRate: 0.15)
        let step = valueAndGrad(model: layer) { (m: MoELoRALinear, inp: MLXArray) in
            let (task, aux) = MoELoRAMath.withLoadBalanceCapture(in: m) {
                let diff = m(inp) - target
                return (diff * diff).mean()
            }
            return [task + aux]
        }
        for _ in 0 ..< 25 {
            let (_, grads) = step(layer, x)
            opt.update(model: layer, gradients: grads)
            eval(layer, opt)
        }
        let snapshot = MoELoRAMath.collectRoutingSnapshot(in: layer) {
            let out = layer(x)
            eval(out)
        }
        let probSum = snapshot.meanProbabilities.reduce(0, +)
        #expect(abs(probSum - 1.0) < 1e-4, "topK=1 full softmax meanProbabilities must sum to 1, got \(probSum)")
        #expect(snapshot.loadBalanceScore >= 0.99, "Switch loadBalanceScore must be >= 1.0, got \(snapshot.loadBalanceScore)")
        return snapshot.normalizedEntropy
    }
}

@Suite("MoE-LoRA composition, randomized SVD, DoRA DARE-TIES/CAT, HydraLoRA shared-A, and router-only calibration (#1136, #228)", .serialized)
struct MoELoRACompositionAndDoRATests {
    @Test("Randomized SVD recovers exact low-rank matrices on tall and wide >=128x128 shapes within 1e-4")
    func randomizedSVDParity() throws {
        for (rows, cols) in [(192, 128), (128, 192)] {
            let (left, right) = withRandomState(MLXRandom.RandomState(seed: UInt64(rows + cols))) {
                (MLXRandom.normal([rows, 6]) * Float(0.2), MLXRandom.normal([6, cols]) * Float(0.2))
            }
            let exact = matmul(left, right)
            let (a, b) = try AdapterMergeComposer.factorizeDeltaToLoRA(exact, rank: 6, seed: 42)
            let recon = matmul(a, b)
            eval(exact, recon)
            let err = abs(recon - exact).max().item(Float.self)
            #expect(err < 1e-4, "shape \(rows)x\(cols) err=\(err)")
        }
    }

    @Test("DoRA sources compose via task-arithmetic, DARE-TIES, CAT, and HydraLoRA shared-A matching dense DoRA oracle")
    func doraCompositionAndHydraSharedA() throws {
        let model = try TinyModel.make(.qwen3)
        let linears = Dictionary(uniqueKeysWithValues: model.namedModules().compactMap { p, m in (m as? Linear).map { (p, $0) } })
        let dirA = try Self.writeDoRADir(for: model, rank: 2, seed: 701)
        let dirB = try Self.writeDoRADir(for: model, rank: 2, seed: 702)
        defer {
            try? FileManager.default.removeItem(at: dirA)
            try? FileManager.default.removeItem(at: dirB)
        }
        let sources = [
            SuperAdapterSpec.Source(name: "dora_a", directory: dirA, weight: 0.7),
            SuperAdapterSpec.Source(name: "dora_b", directory: dirB, weight: 0.5),
        ]
        let merged = try SuperAdapterComposer.compose(
            sources: sources,
            strategy: .taskArithmetic(scale: 1.0, svdRank: 64),
            for: model
        )
        let loaded = try sources.map { try SuperAdapterComposer.loadSource($0, linears: linears, for: model) }
        let mergedDict = Dictionary(uniqueKeysWithValues: merged.parameters.flattened())
        for path in loaded[0].pairs.keys.sorted() {
            let linear = try #require(linears[path])
            let d0 = SuperAdapterComposer.effectiveDelta(pair: loaded[0].pairs[path]!, adapterScale: loaded[0].adapterScale, linear: linear)
            let d1 = SuperAdapterComposer.effectiveDelta(pair: loaded[1].pairs[path]!, adapterScale: loaded[1].adapterScale, linear: linear)
            let expected = (Float(0.7) * d0 + Float(0.5) * d1).asType(.float32)
            let a = try #require(mergedDict["\(path).lora_a"])
            let b = try #require(mergedDict["\(path).lora_b"])
            let got = (merged.configuration.loraParameters.scale * matmul(a.asType(.float32), b.asType(.float32)))
            eval(expected, got)
            #expect(abs(got - expected).max().item(Float.self) < 1e-4)
        }

        let dareTies = try SuperAdapterComposer.compose(
            sources: sources,
            strategy: .dareTies(density: 0.5, dropRate: 0.3, scalingLambda: 1.0, seed: 9, svdRank: 4),
            for: model
        )
        #expect(dareTies.configuration.loraParameters.rank == 4)

        let sample = CATSoupTrainer.CalibrationSample(promptIds: [1, 2, 3], targetIds: [4, 5, 6])
        let (_, catReport) = try CATSoupTrainer.calibrate(
            sources: sources,
            samples: [sample],
            config: CATSoupConfig(iterations: 6, learningRate: 0.1, batchSize: 1, perLayer: true, seed: 11),
            for: model
        )
        #expect(catReport.losses.count == 6 && catReport.calibrationLossAfter <= catReport.calibrationLossBefore + 1e-4)

        let hydraOpts = MoEComposeOptions(topK: 2, sharedA: true, loadBalanceWeight: 0.01, zeroInitGate: true, seed: 13)
        let hydra = try MoELoRAApplicator.composeFromSources(sources: sources, options: hydraOpts, for: model)
        #expect(hydra.configuration.moeParameters.sharedA == true)
        let host = try TinyModel.make(.qwen3)
        try host.load(adapter: hydra)
        let tokens = MLXArray([Int32(1), 2, 3, 4]).reshaped([1, 4])
        let snap = MoELoRAMath.collectRoutingSnapshot(in: host) {
            let out = host(tokens, cache: nil)
            eval(out)
        }
        #expect(abs(snap.normalizedEntropy - 1.0) < 1e-5)
    }

    @Test("calibrateRouterOnly keeps moe_a/moe_b bit-identical, updates moe_gate, and container.load rejects unexpected keys")
    func routerOnlyCalibrationAndStrictLoad() throws {
        let model = try TinyModel.make(.qwen3)
        let dir0 = try Self.writeLoRADir(for: model, rank: 2, seed: 801)
        let dir1 = try Self.writeLoRADir(for: model, rank: 2, seed: 802)
        let saveDir = FileManager.default.temporaryDirectory.appending(path: "moe-router-cal-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: dir0)
            try? FileManager.default.removeItem(at: dir1)
            try? FileManager.default.removeItem(at: saveDir)
        }
        let opts = MoEComposeOptions(topK: 2, sharedA: true, loadBalanceWeight: 0.01, zeroInitGate: false, seed: 42)
        let initial = try MoELoRAApplicator.composeFromSources(
            sources: [.init(name: "e0", directory: dir0), .init(name: "e1", directory: dir1)],
            options: opts,
            for: model
        )
        let samples = [
            CATSoupTrainer.CalibrationSample(promptIds: [1, 2, 3], targetIds: [4, 5, 6]),
            CATSoupTrainer.CalibrationSample(promptIds: [2, 3, 4], targetIds: [5, 6, 7]),
        ]
        let spec = MoERouterCalibrationSpec(iterations: 8, learningRate: 5e-2, batchSize: 2, maxSeqLen: 32, loadBalanceWeight: 0.02, seed: 42)
        let report = try MoELoRAApplicator.calibrateRouterOnly(
            container: initial,
            samples: samples,
            spec: spec,
            for: model,
            outputDirectory: saveDir
        )
        #expect(report.losses.count == 8 && report.losses.last! < report.losses.first!)
        var gateChanged = false
        for (key, beforeTensor) in initial.tensors {
            let afterTensor = try #require(report.container.tensors[key])
            let beforeArr = beforeTensor.makeArray().asType(.float32)
            let afterArr = afterTensor.makeArray().asType(.float32)
            eval(beforeArr, afterArr)
            let maxDiff = abs(afterArr - beforeArr).max().item(Float.self)
            if key.hasSuffix(".moe_a") || key.hasSuffix(".moe_b") {
                #expect(maxDiff == 0.0, "expert weight \(key) must remain bit-identical")
            } else if key.hasSuffix(".moe_gate") && maxDiff > 1e-6 {
                gateChanged = true
            }
        }
        #expect(gateChanged)

        var badTensors = report.container.tensors
        badTensors["model.layers.0.self_attn.q_proj.unexpected_extra"] = .init(MLXArray([Float(1.0)]))
        let corrupted = MoELoRAAdapterContainer(configuration: report.container.configuration, tensors: badTensors)
        let victim = try TinyModel.make(.qwen3)
        let victimBefore = Self.parameterBits(victim)
        #expect(throws: BasaltError.self) { try corrupted.load(into: victim) }
        #expect(Self.parameterBits(victim) == victimBefore)
    }
}

extension MoELoRACompositionAndDoRATests {
    static func writeLoRADir(for model: Module, rank: Int, seed: UInt64) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "moe-src-lora-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let linears = model.namedModules()
            .compactMap { path, mod in (mod as? Linear).map { (path, $0) } }
            .filter { $0.0.hasSuffix("q_proj") || $0.0.hasSuffix("v_proj") }
        let keys = Array(Set(linears.compactMap { PEFTLoRAReader.layerRelative($0.0) })).sorted()
        let numLayers = (model as? LoRAModel)?.loraLayers.count ?? 4
        let config = LoRAConfiguration(numLayers: numLayers, fineTuneType: .lora, loraParameters: .init(rank: rank, scale: 2.0, keys: keys))
        try JSONEncoder().encode(config).write(to: dir.appending(component: "adapter_config.json"))
        let arrays: [String: MLXArray] = withRandomState(MLXRandom.RandomState(seed: seed)) {
            var dict: [String: MLXArray] = [:]
            for (path, linear) in linears {
                let (outDim, inDim) = linear.shape
                dict["\(path).lora_a"] = MLXRandom.normal([inDim, rank]) * Float(0.08)
                dict["\(path).lora_b"] = MLXRandom.normal([rank, outDim]) * Float(0.08)
            }
            return dict
        }
        try MLX.save(arrays: arrays, url: dir.appending(component: "adapters.safetensors"))
        return dir
    }

    static func writeDoRADir(for model: Module, rank: Int, seed: UInt64) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "moe-src-dora-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let linears = model.namedModules()
            .compactMap { path, mod in (mod as? Linear).map { (path, $0) } }
            .filter { $0.0.hasSuffix("q_proj") || $0.0.hasSuffix("v_proj") }
        let keys = Array(Set(linears.compactMap { PEFTLoRAReader.layerRelative($0.0) })).sorted()
        let numLayers = (model as? LoRAModel)?.loraLayers.count ?? 4
        let config = LoRAConfiguration(numLayers: numLayers, fineTuneType: .dora, loraParameters: .init(rank: rank, scale: 2.0, keys: keys))
        try JSONEncoder().encode(config).write(to: dir.appending(component: "adapter_config.json"))
        let arrays: [String: MLXArray] = withRandomState(MLXRandom.RandomState(seed: seed)) {
            var dict: [String: MLXArray] = [:]
            for (path, linear) in linears {
                let (outDim, inDim) = linear.shape
                dict["\(path).lora_a"] = MLXRandom.normal([inDim, rank]) * Float(0.06)
                dict["\(path).lora_b"] = MLXRandom.normal([rank, outDim]) * Float(0.06)
                let baseNorm = MLXLinalg.norm(linear.weight.asType(.float32), axis: 1)
                dict["\(path).m"] = baseNorm * (Float(1.0) + MLXRandom.normal([outDim]) * Float(0.05))
            }
            return dict
        }
        try MLX.save(arrays: arrays, url: dir.appending(component: "adapters.safetensors"))
        return dir
    }

    static func parameterBits(_ model: Module) -> [String: [UInt32]] {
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
}

@Suite("MoE-LoRA end-to-end serving, MCP overlay, training, and #546 converter parity (#1136, #228)", .serialized)
struct MoELoRAServingAndConverterTests {
    @Test("composeMoELoRA -> loadAdapters -> useAdapter -> generateStream matches direct load and reverts bit-identically")
    func serveMoELoRAAndRevert() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let model = try TinyModel.make(.qwen3)
        let dir0 = try MoELoRACompositionAndDoRATests.writeLoRADir(for: model, rank: 2, seed: 901)
        let dir1 = try MoELoRACompositionAndDoRATests.writeLoRADir(for: model, rank: 2, seed: 902)
        let moeDir = FileManager.default.temporaryDirectory.appending(path: "moe-serve-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: dir0)
            try? FileManager.default.removeItem(at: dir1)
            try? FileManager.default.removeItem(at: moeDir)
        }
        try await engine.composeMoELoRA(
            sources: [.init(name: "e0", directory: dir0), .init(name: "e1", directory: dir1)],
            topK: 1,
            seed: 42,
            outputDirectory: moeDir
        )
        let beforeLogits = try await WeightDeltaTests.logits(container)
        let epoch = await engine.modelEpoch
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        try await orchestrator.loadAdapters(["moe": moeDir])

        let refEngine = try await TinyModel.engine(.qwen3)
        let refContainer = try #require(await refEngine.container)
        try await refContainer.perform { ctx in
            try ctx.model.load(adapter: try MoELoRAAdapterContainer.from(directory: moeDir))
        }
        let expected = try await refEngine.generate(request: greedy(Conversation.firstTurn, key: nil)).generatedText
        let actual = try await orchestrator.generate(request: greedy(Conversation.firstTurn, key: nil).withAdapter("moe")).generatedText
        #expect(actual == expected)
        #expect(await engine.activeAdapter == "moe")

        try await engine.useAdapter(nil)
        #expect(try await WeightDeltaTests.logits(container) == beforeLogits)
        #expect(await engine.modelEpoch == epoch)
        #expect(await orchestrator.gate.checkInvariants(idle: true) == [])

        let verdict = try await engine.applyAdapter(.directory(moeDir.path), gate: nil)
        let overlay = try #require(verdict.overlay)
        #expect(try await WeightDeltaTests.logits(container) != beforeLogits)
        try await engine.undo(overlay.id)
        #expect(try await WeightDeltaTests.logits(container) == beforeLogits)
    }

    @Test("LabTrain with .moeLoRA lowers loss, saves 0700 moe_lora safetensors, and Stage-2 DPO resumes it cleanly")
    func labTrainAndStageTwoDPOWithMoELoRA() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let scratch = try LabTrainTests.scratch()
        defer { try? FileManager.default.removeItem(at: scratch) }
        let sftDir = scratch.appending(path: "moe-sft")
        var request = LabTrainTests.request(output: sftDir)
        request.layers = [2, 3]
        request.method = .moeLoRA(MoELoRAConfig(rank: 2, numExperts: 3, topK: 2, sharedA: true, scale: 8.0, loadBalanceWeight: 0.02))
        request.iterations = 12
        request.learningRate = 2e-2
        let pairs = TrainingTask.arithmetic(count: 4, seed: 3)
        let before = await DistillTests.baseWeights(container)
        let run = try await container.performEvaluating(nonSendable: ()) { [request] context, _ in
            try MLXInferenceEngine.trainAdapter(pairs, heldOut: Array(pairs.prefix(1)), request: request, directory: sftDir, context: context)
        }
        let first = try #require(run.losses.first)
        let last = try #require(run.losses.last)
        #expect(last < first, "\(run.losses)")
        #expect(try FileManager.default.attributesOfItem(atPath: sftDir.path)[.posixPermissions] as? Int == 0o700)
        let saved = try MoELoRAAdapterContainer.from(directory: sftDir)
        #expect(saved.configuration.moeParameters.numExperts == 3 && saved.configuration.moeParameters.sharedA == true)
        #expect(await DistillTests.baseWeights(container) == before)

        let pairsFile = scratch.appending(path: "dpo.jsonl")
        let dpoJSONL = "{\"prompt\":\"2+2=\",\"chosen\":\"4\",\"rejected\":\"5\"}\n"
        try Data(dpoJSONL.utf8).write(to: pairsFile)
        var dpoConfig = OfflineDPOConfig(pairsPath: pairsFile.path, beta: 0.1, iterations: 4, learningRate: 1e-2, batchSize: 1, maxSeqLen: 32)
        dpoConfig.initialAdapterPath = sftDir.path
        dpoConfig.output = scratch.appending(path: "moe-dpo").path
        let dpoReport = try await engine.trainOfflineDPO(dpoConfig)
        #expect(dpoReport.losses.count == 4 && dpoReport.losses.allSatisfy(\.isFinite))
        let dpoSaved = try MoELoRAAdapterContainer.from(directory: scratch.appending(path: "moe-dpo"))
        #expect(dpoSaved.configuration.fineTuneType == "moe_lora")
        #expect(await DistillTests.baseWeights(container) == before)
    }

    @Test("Converter refuses moe_lora by default and matches MoELoRAMath.materializeMeanDelta with moeFuseMean (#546, #228)")
    func converterRefusesDefaultAndFusesMeanDelta() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "moe-conv-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let srcDir = root.appending(component: "base")
        let model = try PEFTFusedExportTests.writeTinyCheckpoint(.qwen35, to: srcDir)
        let dir0 = try MoELoRACompositionAndDoRATests.writeLoRADir(for: model, rank: 2, seed: 951)
        let dir1 = try MoELoRACompositionAndDoRATests.writeLoRADir(for: model, rank: 2, seed: 952)
        defer {
            try? FileManager.default.removeItem(at: dir0)
            try? FileManager.default.removeItem(at: dir1)
        }
        let moeDir = root.appending(component: "moe-adapter")
        let moe = try MoELoRAApplicator.composeFromSources(
            sources: [.init(name: "e0", directory: dir0), .init(name: "e1", directory: dir1)],
            options: MoEComposeOptions(topK: 2, sharedA: true, zeroInitGate: true),
            for: model
        )
        try moe.save(to: moeDir)

        #expect(throws: WeightConverter.Failure.self) {
            _ = try WeightConverter(precision: .dense(.bfloat16), adapter: moeDir, moeFuseMean: false)
                .run(source: srcDir, output: root.appending(component: "refused"))
        }

        let fusedDir = root.appending(component: "fused-bf16")
        _ = try WeightConverter(precision: .dense(.bfloat16), adapter: moeDir, moeFuseMean: true)
            .run(source: srcDir, output: fusedDir)
        let baseWeights = try loadArrays(url: srcDir.appending(component: "model.safetensors"))
        let fusedWeights = try WeightConverterTests.weights(fusedDir)
        let moeCfg = moe.configuration.moeParameters
        for key in moe.tensors.keys where key.hasSuffix(".moe_b") {
            let prefix = String(key.dropLast(".moe_b".count))
            let a = try #require(moe.tensors["\(prefix).moe_a"]?.makeArray())
            let b = try #require(moe.tensors[key]?.makeArray())
            let delta = MoELoRAMath.materializeMeanDelta(loraA: a, loraB: b, config: moeCfg)
            let expected = (baseWeights["\(prefix).weight"]!.asType(.float32) + delta.asType(.float32)).asType(.bfloat16)
            let actual = try #require(fusedWeights["\(prefix).weight"])
            eval(expected, actual)
            #expect(abs(actual.asType(.float32) - expected.asType(.float32)).max().item(Float.self) < 1e-4)
        }

        let cacheRoot = root.appending(component: "hf-cache")
        let snapDir = cacheRoot.appending(path: "models--local--tiny-moe/snapshots/main")
        try FileManager.default.createDirectory(at: snapDir.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: moeDir, to: snapDir)

        var req = ModelConversionRequest(source: srcDir.path, outputId: "local/fused-moe-q4", target: .affine(bits: 4, groupSize: 32), stream: false)
        req.adapter = "local/tiny-moe"
        await #expect(throws: (any Error).self) {
            _ = try await UniversalModelConverter.convertToDirectory(
                request: req, sourceURL: srcDir, outputURL: root.appending(component: "univ-refused"), cacheRoot: cacheRoot
            ) { _ in }
        }
        req.moeFuseMean = true
        let q4Dir = root.appending(component: "univ-q4")
        _ = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: srcDir, outputURL: q4Dir, cacheRoot: cacheRoot) { _ in }
        let q4Weights = try WeightConverterTests.weights(q4Dir)
        #expect(q4Weights.keys.contains { $0.hasSuffix(".scales") })
    }
}

extension MoELoRAServingAndConverterTests {
    @Test("Gemma4 TinyModel composes HydraLoRA shared-A MoE-LoRA, serves via orchestrator, and reverts bit-identically (#1136, #228)")
    func gemma4MoELoRAServingAndRevert() async throws {
        let engine = try await TinyModel.engine(.gemma4)
        let container = try #require(await engine.container)
        let model = try TinyModel.make(.gemma4)
        let dir0 = try MoELoRACompositionAndDoRATests.writeLoRADir(for: model, rank: 2, seed: 971)
        let dir1 = try MoELoRACompositionAndDoRATests.writeLoRADir(for: model, rank: 2, seed: 972)
        let moeDir = FileManager.default.temporaryDirectory.appending(path: "gemma4-moe-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: dir0)
            try? FileManager.default.removeItem(at: dir1)
            try? FileManager.default.removeItem(at: moeDir)
        }
        let options = MoEComposeOptions(topK: 1, sharedA: true, loadBalanceWeight: 0.01, zeroInitGate: true, seed: 42)
        _ = try await engine.composeMoELoRA(
            sources: [.init(name: "g0", directory: dir0), .init(name: "g1", directory: dir1)],
            options: options,
            calibrationExamples: nil,
            calibrationSpec: nil,
            outputDirectory: moeDir
        )
        let beforeLogits = try await WeightDeltaTests.logits(container)
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        try await orchestrator.loadAdapters(["gemma_moe": moeDir])
        try await engine.useAdapter("gemma_moe")
        let adaptedLogits = try await WeightDeltaTests.logits(container)
        #expect(adaptedLogits != beforeLogits)
        try await engine.useAdapter(nil)
        #expect(try await WeightDeltaTests.logits(container) == beforeLogits)
    }

    @Test("OnPolicyDistill with .moeLoRA lowers reverse KL to teacher, saves moe_lora, and leaves base weights bit-identical")
    func onPolicyDistillWithMoELoRA() async throws {
        let directory = try DistillTests.scratch()
        defer { try? FileManager.default.removeItem(at: directory) }
        let host = try OnPolicyDistillTests.teacherHost()
        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let before = await DistillTests.baseWeights(container)
        var request = try OnPolicyDistillTests.onPolicy(host, prompts: 12, in: directory)
        request.layers = [2, 3]
        request.method = .moeLoRA(MoELoRAConfig(rank: 2, numExperts: 2, topK: 1, sharedA: true, scale: 8.0, loadBalanceWeight: 0.01))
        request.batchSize = 2
        request.iterations = 10
        request.learningRate = 1e-2
        let report = try await engine.distill(
            request,
            session: URLSession(configuration: StubURLProtocol.configuration),
            home: directory,
            environment: [:]
        )
        let klBefore = try #require(report.reverseKLBefore)
        let klAfter = try #require(report.reverseKLAfter)
        #expect(klAfter < klBefore, "\(klBefore) -> \(klAfter), losses \(report.losses)")
        let saved = try MoELoRAAdapterContainer.from(directory: directory.appending(path: "adapter"))
        #expect(saved.configuration.fineTuneType == "moe_lora" && saved.configuration.moeParameters.numExperts == 2)
        if let overlay = report.verdict?.overlay { try await engine.undo(overlay.id) }
        #expect(await DistillTests.baseWeights(container) == before)
    }
}
