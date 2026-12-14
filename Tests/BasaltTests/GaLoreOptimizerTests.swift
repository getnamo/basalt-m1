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
@testable import BasaltServer

private enum GaLoreTestSupport {
    static func deterministicMatrix(rows: Int, cols: Int, phase: Double = 0.37) -> MLXArray {
        let count = rows * cols
        let values = (0 ..< count).map { idx -> Float in
            Float(Foundation.sin(Double(idx) * 0.17 + phase) * 0.4 + Foundation.cos(Double(idx) * 0.07 - phase) * 0.25)
        }
        return MLXArray(values, [rows, cols])
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = MLX.abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func frobNorm(_ x: MLXArray) -> Float {
        let n = MLX.sqrt(MLX.sum(x.asType(.float32) * x.asType(.float32)))
        eval(n)
        return n.item(Float.self)
    }

    static func makeTwoLayerModule(shapes: [(String, [Int])]) -> TinyLinearBag {
        TinyLinearBag(shapes: shapes)
    }

    static func measureOptimizerBytes(
        kind: TrainingOptimizerKind,
        stateBits: Int,
        projBits: Int,
        gradDict: ModuleParameters
    ) -> Int64 {
        let model = makeTwoLayerModule(shapes: [("0", [1024, 1024]), ("1", [1024, 1024])])
        var opts = TrainingOptimizerOptions(kind: kind)
        if kind.isGaLore {
            opts.galore = GaLoreConfig(rank: 32, updateProjGap: 4, scale: 0.25, stateBits: stateBits, projectorBits: projBits)
        }
        let opt = TrainingOptimizerFactory.make(options: opts, learningRate: 1e-2)
        opt.update(model: model, gradients: gradDict)
        eval(model, opt.innerState())
        return opt.innerState().reduce(Int64(0)) { $0 + Int64($1.nbytes) }
    }
}

private final class TinyLinearBag: Module {
    var linears: [Linear]
    var norm: RMSNorm

    init(shapes: [(String, [Int])]) {
        self.linears = shapes.map { _, shape in
            let linear = Linear(shape[1], shape[0], bias: false)
            linear.update(parameters: ModuleParameters.unflattened([
                "weight": GaLoreTestSupport.deterministicMatrix(rows: shape[0], cols: shape[1], phase: 0.5),
            ]))
            return linear
        }
        self.norm = RMSNorm(dimensions: shapes.first?.1[1] ?? 16)
        super.init()
    }
}

private final class GaLoreOracle {
    struct State {
        var step = 0
        var projector: MLXArray?
        var m: MLXArray?
        var v: MLXArray?
    }

    let config: GaLoreConfig
    let lr: Float
    let weightDecay: Float
    var state = State()

    init(config: GaLoreConfig, lr: Float, weightDecay: Float) {
        self.config = config
        self.lr = lr
        self.weightDecay = weightDecay
    }

    func step(weight: MLXArray, grad: MLXArray) -> MLXArray {
        let rows = weight.dim(0)
        let cols = weight.dim(1)
        let flipped = rows > cols
        let gCanon = flipped ? grad.asType(.float32).transposed(1, 0) : grad.asType(.float32)
        let rEff = min(config.rank, min(rows, cols))
        if state.step % config.updateProjGap == 0 || state.projector == nil {
            let (u, _, _) = MLX.svd(gCanon, stream: .cpu)
            state.projector = SOAPOptimizer.canonicalizeColumns(u[0..., 0 ..< rEff])
        }
        let p = state.projector!
        let r = matmul(p.transposed(1, 0), gCanon)
        state.step += 1
        let mPrev = state.m ?? MLXArray.zeros(r.shape, dtype: .float32)
        let vPrev = state.v ?? MLXArray.zeros(r.shape, dtype: .float32)
        let mNew = config.beta1 * mPrev + (1 - config.beta1) * r
        let vNew = config.beta2 * vPrev + (1 - config.beta2) * (r * r)
        state.m = mNew
        state.v = vNew
        let bc1 = Float(1.0 - Foundation.pow(Double(config.beta1), Double(state.step)))
        let bc2 = Float(1.0 - Foundation.pow(Double(config.beta2), Double(state.step)))
        let normGrad = (mNew / bc1) / (MLX.sqrt(vNew / bc2) + config.eps)
        let projected = config.scale * matmul(p, normGrad)
        let delta = flipped ? projected.transposed(1, 0) : projected
        let w32 = weight.asType(.float32)
        let base = weightDecay != 0 ? w32 * (1 - lr * weightDecay) : w32
        return (base - lr * delta).asType(weight.dtype)
    }
}

@Suite("GaLoreConfig, Math, CLI & MCP Validation (#1139)")
struct GaLoreConfigAndMathTests {
    @Test("GaLoreConfig defaults, Codable compatibility, adaptive rank, and validation bounds")
    func configDefaultsAndValidation() throws {
        #expect(GaLoreConfig.galoreDefault.stateBits == 32 && GaLoreConfig.galoreDefault.projectorBits == 32)
        #expect(GaLoreConfig.qgaloreDefault.stateBits == 8 && GaLoreConfig.qgaloreDefault.projectorBits == 4)
        #expect(TrainingOptimizerKind.galore.isGaLore && TrainingOptimizerKind.qgalore.isGaLore && !TrainingOptimizerKind.soap.isGaLore)

        let decodedEmpty = try JSONDecoder().decode(GaLoreConfig.self, from: Data("{}".utf8))
        #expect(decodedEmpty == GaLoreConfig.galoreDefault)

        let legacyOptions = try JSONDecoder().decode(TrainingOptimizerOptions.self, from: Data(#"{"kind":"adamw"}"#.utf8))
        #expect(legacyOptions.galore == nil && legacyOptions.effectiveGaLoreConfig == .galoreDefault)

        var qOpts = TrainingOptimizerOptions(kind: .qgalore, weightDecay: 0.01)
        #expect(qOpts.effectiveGaLoreConfig == .qgaloreDefault)
        try qOpts.validate()

        qOpts.galore = GaLoreConfig(rank: 0)
        #expect(throws: BasaltError.self) { try qOpts.validate() }
        qOpts.galore = GaLoreConfig(updateProjGap: 0)
        #expect(throws: BasaltError.self) { try qOpts.validate() }
        qOpts.galore = GaLoreConfig(scale: 0)
        #expect(throws: BasaltError.self) { try qOpts.validate() }
        qOpts.galore = GaLoreConfig(stateBits: 16)
        #expect(throws: BasaltError.self) { try qOpts.validate() }
        qOpts.galore = GaLoreConfig(projectorBits: 8)
        #expect(throws: BasaltError.self) { try qOpts.validate() }
        var badMin = GaLoreConfig(rank: 8)
        badMin.minRank = 16
        qOpts.galore = badMin
        #expect(throws: BasaltError.self) { try qOpts.validate() }

        let adaptive = GaLoreMath.adaptedRank(singularValues: [10.0, 5.0, 0.1, 0.05], currentRank: 4, minRank: 1, maxRank: 4)
        #expect(adaptive == 2)
        #expect(GaLoreMath.orientation(rows: 32, cols: 64) == .left)
        #expect(GaLoreMath.orientation(rows: 64, cols: 32) == .right)
    }

    @Test("CLI and MCP parse galore/qgalore and --full-rank while refusing conflicting combinations")
    func cliAndMCPParsingAndRefusals() throws {
        let trainQ = try TrainSubcommand.parse([
            "org/model", "--dataset", "local.jsonl", "--full-rank", "--grad-accum-steps", "4",
            "--optimizer", "qgalore", "--galore-rank", "64", "--galore-update-proj-gap", "25",
            "--galore-scale", "0.5", "--galore-adaptive-rank", "--galore-min-rank", "16",
        ])
        #expect(trainQ.optimizer == .qgalore)
        #expect(trainQ.fullRankOptions.fullRank && trainQ.fullRankOptions.gradAccumSteps == 4)
        let built = try trainQ.optimizerOptions.resolve()
        #expect(built.effectiveGaLoreConfig.rank == 64 && built.effectiveGaLoreConfig.stateBits == 8 && built.effectiveGaLoreConfig.projectorBits == 4)
        #expect(built.effectiveGaLoreConfig.adaptiveRank && built.effectiveGaLoreConfig.minRank == 16)

        let distillG = try DistillSubcommand.parse([
            "org/model", "--prompts", "p.jsonl", "--teacher-url", "http://127.0.0.1:8080/v1", "--teacher-model", "t",
            "--optimizer", "galore", "--galore-state-bits", "8", "--galore-projector-bits", "16",
        ])
        let dOpts = distillG.optimizerOptions.buildOptions()
        #expect(dOpts.kind == .galore && dOpts.effectiveGaLoreConfig.stateBits == 8 && dOpts.effectiveGaLoreConfig.projectorBits == 16)

        #expect(throws: (any Error).self) { _ = try TrainSubcommand.parse(["org/model", "--dataset", "local.jsonl", "--optimizer", "adamw", "--galore-rank", "16"]) }
        #expect(throws: (any Error).self) { _ = try TrainSubcommand.parse(["org/model", "--dataset", "local.jsonl", "--full-rank", "--adapter-method", "oft"]) }
        #expect(throws: (any Error).self) { _ = try TrainSubcommand.parse(["org/model", "--dpo-pairs", "p.jsonl", "--full-rank"]) }
        #expect(throws: (any Error).self) { _ = try TrainSubcommand.parse(["org/model", "--dataset", "local.jsonl", "--grad-accum-steps", "4"]) }
        #expect(throws: (any Error).self) { _ = try TrainSubcommand.parse(["org/model", "--dataset", "local.jsonl", "--full-rank", "--quantized-base-bits", "4"]) }
        #expect(throws: (any Error).self) { _ = try TrainSubcommand.parse(["org/model", "--dataset", "local.jsonl", "--full-rank", "--lora-plus-ratio", "2.0"]) }
        #expect(throws: (any Error).self) { _ = try TrainSubcommand.parse(["org/model", "--dataset", "local.jsonl", "--full-rank", "--qat-target", "affine:4:64"]) }

        let mcpReq = try TrainRequest(mcp: [
            "heldOut": ["Hi"], "optimizer": "qgalore", "galoreRank": 32, "galoreUpdateProjGap": 12, "galoreAdaptiveRank": true,
        ])
        #expect(mcpReq.optimizer == .qgalore && mcpReq.effectiveOptimizerOptions.effectiveGaLoreConfig.rank == 32)
        #expect(ResearchTool.optimizerProperties["galoreRank"] != nil && ResearchTool.optimizerProperties["galoreStateBits"] != nil)
        #expect(throws: MCPFailure.self) { _ = try TrainRequest(mcp: ["heldOut": ["Hi"], "optimizer": "adamw", "galoreRank": 16]) }
        #expect(throws: MCPFailure.self) { _ = try TrainRequest(mcp: ["heldOut": ["Hi"], "optimizer": "qgalore", "galoreStateBits": 16]) }
    }
}

@Suite("GaLore & Q-GaLore Optimizer Parity, Quantization & Memory (#1139, #228)", .serialized)
struct GaLoreOptimizerParityTests {
    @Test("FP32 GaLore matches Listing B3 oracle (< 1e-5), maintains orthonormal P, and refreshes strictly at step % T == 0")
    func fp32OracleAndPeriodicRefresh() throws {
        var cfg = GaLoreConfig(rank: 8, updateProjGap: 4, scale: 0.25, stateBits: 32, projectorBits: 32)
        cfg.minMatrixDim = 1
        let shapes: [(String, [Int])] = [("tall", [64, 32]), ("wide", [32, 64]), ("square", [64, 64])]
        for (idx, (_, shape)) in shapes.enumerated() {
            let opt = GaLoreOptimizer(learningRate: 1e-2, config: cfg, weightDecay: 0.01)
            let oracle = GaLoreOracle(config: cfg, lr: 1e-2, weightDecay: 0.01)
            var wOpt = GaLoreTestSupport.deterministicMatrix(rows: shape[0], cols: shape[1], phase: Double(idx) + 0.1)
            var wRef = wOpt
            eval(wOpt)
            var state: GaLoreOptimizer.State?
            var prevP: MLXArray?
            for step in 0 ..< 9 {
                let grad = GaLoreTestSupport.deterministicMatrix(rows: shape[0], cols: shape[1], phase: Double(step) * 0.43 + Double(idx))
                (wOpt, state) = opt.applySingle(gradient: grad, parameter: wOpt, state: state)
                wRef = oracle.step(weight: wRef, grad: grad)
                eval(wOpt, wRef)
                #expect(GaLoreTestSupport.maxAbsDiff(wOpt, wRef) < 1e-5)

                let pMat = try #require(state?.projector.map(GaLoreQuantizedCodec.unpackProjector))
                let gram = matmul(pMat.transposed(1, 0), pMat)
                let eye = MLXArray.eye(8, dtype: .float32)
                #expect(GaLoreTestSupport.frobNorm(gram - eye) < 1e-5)
                if let prior = prevP {
                    let deltaP = GaLoreTestSupport.maxAbsDiff(pMat, prior)
                    if step % cfg.updateProjGap == 0 {
                        #expect(deltaP > 1e-3)
                    } else {
                        #expect(deltaP == 0)
                    }
                }
                prevP = pMat
            }
        }
    }

    @Test("8-bit moment globalScale avoids FP16 underflow, 4-bit projector packs transposed/untransposed, and memory strictly orders qgalore < 8bit < fp32 << adamw")
    func quantizationAccuracyAndMemoryOrdering() throws {
        let tinyScale = GaLoreTestSupport.deterministicMatrix(rows: 16, cols: 80, phase: 0.2) * Float(1e-11)
        let qTiny = GaLoreQuantizedCodec.quantizeMoment(tinyScale, bits: 8, isSigned: false)
        let dTiny = GaLoreQuantizedCodec.dequantizeMoment(qTiny)
        let relErr = GaLoreTestSupport.frobNorm(dTiny - MLX.maximum(tinyScale, MLXArray(Float(0))))
            / max(GaLoreTestSupport.frobNorm(MLX.maximum(tinyScale, MLXArray(Float(0)))), Float(1e-20))
        #expect(relErr < 0.02)

        for shape in [(64, 32), (64, 8), (20, 8)] {
            let mat = GaLoreTestSupport.deterministicMatrix(rows: shape.0, cols: shape.1, phase: 0.9)
            let packed = GaLoreQuantizedCodec.packProjector(mat, bits: 4)
            let unpacked = GaLoreQuantizedCodec.unpackProjector(packed)
            #expect(unpacked.shape == [shape.0, shape.1])
            #expect(GaLoreTestSupport.maxAbsDiff(mat, unpacked) < 0.15)
        }

        let bag = GaLoreTestSupport.makeTwoLayerModule(shapes: [("0", [1024, 1024]), ("1", [1024, 1024])])
        let target = GaLoreTestSupport.deterministicMatrix(rows: 1024, cols: 1024, phase: 1.7)
        let gradDict = ModuleParameters.unflattened([
            "linears.0.weight": bag.linears[0].weight - target,
            "linears.1.weight": bag.linears[1].weight - target,
            "norm.weight": bag.norm.weight,
        ])
        let qgBytes = GaLoreTestSupport.measureOptimizerBytes(kind: .qgalore, stateBits: 8, projBits: 4, gradDict: gradDict)
        let g8Bytes = GaLoreTestSupport.measureOptimizerBytes(kind: .galore, stateBits: 8, projBits: 32, gradDict: gradDict)
        let g32Bytes = GaLoreTestSupport.measureOptimizerBytes(kind: .galore, stateBits: 32, projBits: 32, gradDict: gradDict)
        let adamBytes = GaLoreTestSupport.measureOptimizerBytes(kind: .adamw, stateBits: 32, projBits: 32, gradDict: gradDict)
        #expect(qgBytes < g8Bytes)
        #expect(g8Bytes < g32Bytes)
        #expect(g32Bytes * 4 < adamBytes)

        let modelEst = GaLoreMath.memoryEstimate(shapes: [[1024, 1024], [1024, 1024], [1024]], config: .qgaloreDefault)
        #expect(modelEst.compressedFraction < 0.25)
    }

    @Test("Adaptive rank resizes moments dynamically and checkpoint state round-trips bit-identically with mismatch guards")
    func adaptiveRankAndCheckpointRoundTrip() throws {
        var adaptiveCfg = GaLoreConfig(rank: 16, updateProjGap: 2, scale: 0.25, stateBits: 8, projectorBits: 4)
        adaptiveCfg.adaptiveRank = true
        adaptiveCfg.minRank = 2
        let optAdapt = GaLoreOptimizer(learningRate: 1e-2, config: adaptiveCfg)
        let uLow = MLXArray.eye(64, dtype: .float32)[0..., 0 ..< 2]
        let vLow = GaLoreTestSupport.deterministicMatrix(rows: 2, cols: 64, phase: 0.4)
        let lowRankGrad = matmul(uLow * MLXArray([Float(10.0), Float(4.0)]).reshaped([1, 2]), vLow)
        var w = GaLoreTestSupport.deterministicMatrix(rows: 64, cols: 64, phase: 0.1)
        var st: GaLoreOptimizer.State?
        for _ in 0 ..< 3 {
            (w, st) = optAdapt.applySingle(gradient: lowRankGrad, parameter: w, state: st)
        }
        eval(w)
        #expect(try #require(st?.cachedRank) < 16 && #require(st?.cachedRank) >= 2)

        for (kind, stateBits, projBits) in [(TrainingOptimizerKind.galore, 32, 32), (.galore, 8, 32), (.qgalore, 8, 4)] {
            var cfg = GaLoreConfig(rank: 8, updateProjGap: 4, scale: 0.25, stateBits: stateBits, projectorBits: projBits)
            cfg.minMatrixDim = 1
            var opts = TrainingOptimizerOptions(kind: kind, weightDecay: 0.01)
            opts.galore = cfg
            let mA = try TinyModel.make(.qwen3Small)
            let mB = try TinyModel.make(.qwen3Small)
            try mB.update(parameters: mA.parameters(), verify: .noUnusedKeys)
            let oA = TrainingOptimizerFactory.make(options: opts, learningRate: 1e-3)
            let oB = TrainingOptimizerFactory.make(options: opts, learningRate: 1e-3)
            let fakeGrads = ModuleParameters.unflattened(
                mA.trainableParameters().flattened().map { k, v in (k, v * Float(0.01)) }
            )
            for _ in 0 ..< 4 { oA.update(model: mA, gradients: fakeGrads) }
            eval(mA, oA.innerState())
            oB.update(parameters: oA.state())
            try mB.update(parameters: mA.parameters(), verify: .noUnusedKeys)
            eval(mB, oB.innerState())
            for _ in 0 ..< 4 {
                oA.update(model: mA, gradients: fakeGrads)
                oB.update(model: mB, gradients: fakeGrads)
            }
            eval(mA, mB)
            let pA = Dictionary(uniqueKeysWithValues: mA.parameters().flattened())
            let pB = Dictionary(uniqueKeysWithValues: mB.parameters().flattened())
            for (k, v) in pA {
                #expect(GaLoreTestSupport.maxAbsDiff(v, try #require(pB[k])) < 1e-6)
            }

            let trainableShapes = Dictionary(uniqueKeysWithValues: mA.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
            let optShapes = Dictionary(uniqueKeysWithValues: oA.state().flattened().map { ($0.0, $0.1.shape) })
            #expect(AdapterCheckpoint.mismatch(weights: trainableShapes, optimizer: optShapes, trainable: trainableShapes, options: opts) == nil)
            var mismatchOpts = opts
            mismatchOpts.galore?.rank = 4
            #expect(AdapterCheckpoint.mismatch(weights: trainableShapes, optimizer: optShapes, trainable: trainableShapes, options: mismatchOpts) != nil)
        }
    }

    @Test("LoRA+ pairs combine with GaLore/Q-GaLore state buffers and adaptive rank grows back up when singular energy increases")
    func loraPlusNestedAndAdaptiveGrowth() throws {
        var opts = TrainingOptimizerOptions(kind: .qgalore, weightDecay: 0.0)
        opts.loraPlusRatio = 4.0
        opts.galore = GaLoreConfig(rank: 4, updateProjGap: 2, scale: 0.25, stateBits: 8, projectorBits: 4)
        let model = try TinyModel.make(.qwen3Small)
        _ = try MLXInferenceEngine.attachLoRA(to: model, layers: [0], rank: 8, keys: nil)
        let opt = TrainingOptimizerFactory.make(options: opts, learningRate: 1e-3)
        #expect(opt.effectiveLearningRates.fast == 4e-3 && opt.effectiveLearningRates.slow == 1e-3)
        let grads = ModuleParameters.unflattened(
            model.trainableParameters().flattened().map { k, v in (k, v * Float(0.01)) }
        )
        for _ in 0 ..< 2 { opt.update(model: model, gradients: grads) }
        eval(model, opt.innerState())
        let tShapes = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
        let oShapes = Dictionary(uniqueKeysWithValues: opt.state().flattened().map { ($0.0, $0.1.shape) })
        #expect(AdapterCheckpoint.mismatch(weights: tShapes, optimizer: oShapes, trainable: tShapes, options: opts) == nil)

        var adaptCfg = GaLoreConfig(rank: 8, updateProjGap: 1, scale: 0.25, stateBits: 8, projectorBits: 16)
        adaptCfg.adaptiveRank = true
        adaptCfg.minRank = 2
        let adaptOpt = GaLoreOptimizer(learningRate: 1e-2, config: adaptCfg)
        let u2 = MLXArray.eye(16, dtype: .float32)[0..., 0 ..< 2]
        let v2 = GaLoreTestSupport.deterministicMatrix(rows: 2, cols: 16, phase: 0.3)
        let lowG = matmul(u2 * MLXArray([Float(10), Float(5)]).reshaped([1, 2]), v2)
        let fullG = GaLoreTestSupport.deterministicMatrix(rows: 16, cols: 16, phase: 1.1)
        var w = GaLoreTestSupport.deterministicMatrix(rows: 16, cols: 16, phase: 0.2)
        var st: GaLoreOptimizer.State?
        (w, st) = adaptOpt.applySingle(gradient: lowG, parameter: w, state: st)
        let shrunkRank = try #require(st?.cachedRank)
        (w, st) = adaptOpt.applySingle(gradient: fullG, parameter: w, state: st)
        eval(w)
        let grownRank = try #require(st?.cachedRank)
        #expect(shrunkRank <= 4 && grownRank > shrunkRank)
    }

    @Test("Wide rectangular leftSingularBasis matches full SVD subspace (< 1e-4), handles zero gradients, and CorpusTrainRequest decodes legacy and full-rank JSON")
    func wideSingularBasisAndCorpusRequestCodable() throws {
        let rows = 32
        let cols = 384
        var values: [Float] = []
        values.reserveCapacity(rows * cols)
        for i in 0 ..< rows {
            for j in 0 ..< cols {
                let diag: Double = i == j ? 2.0 : 0.0
                let entry = Foundation.sin(Double((i + 1) * (j + 1)) * 0.31) * 0.4 + Foundation.cos(Double(i * 19 - j * 7) * 0.13) * 0.25 + diag
                values.append(Float(entry))
            }
        }
        let g = MLXArray(values, [rows, cols])
        let (uFast, sFast) = GaLoreOptimizer.leftSingularBasis(g)
        let (uRef, sRef, _) = MLX.svd(g, stream: .cpu)
        eval(uFast, sFast, uRef, sRef)

        let r = 8
        let pFast = uFast[0..., 0 ..< r]
        let pRef = uRef[0..., 0 ..< r]
        let subDiff = MLX.abs(matmul(pFast, pFast.transposed(1, 0)) - matmul(pRef, pRef.transposed(1, 0))).max().item(Float.self)
        let sDiff = MLX.abs(sFast[0 ..< r] - sRef[0 ..< r]).max().item(Float.self)
        #expect(subDiff < 1e-4)
        #expect(sDiff < 1e-3)

        let zeroG = MLXArray.zeros([16, 384], dtype: .float32)
        let (uZero, sZero) = GaLoreOptimizer.leftSingularBasis(zeroG)
        eval(uZero, sZero)
        #expect(uZero.shape == [16, 16])
        #expect(GaLoreTestSupport.maxAbsDiff(matmul(uZero, uZero.transposed(1, 0)), MLXArray.eye(16, dtype: .float32)) < 1e-6)
        #expect(sZero.max().item(Float.self) == 0)

        let legacyJSON = Data("{\"corpus\":{\"source\":\"local.jsonl\",\"maxRows\":16,\"includeReasoning\":true,\"seed\":42}}".utf8)
        let legacy = try JSONDecoder().decode(CorpusTrainRequest.self, from: legacyJSON)
        #expect(!legacy.fullRank)
        #expect(legacy.gradAccumSteps == 1)

        var full = CorpusTrainRequest(corpus: CorpusSourceSpec(source: "local.jsonl"))
        full.fullRank = true
        full.gradAccumSteps = 4
        full.optimizer = .qgalore
        let roundTripped = try JSONDecoder().decode(CorpusTrainRequest.self, from: JSONEncoder().encode(full))
        #expect(roundTripped.fullRank)
        #expect(roundTripped.gradAccumSteps == 4)
        #expect(roundTripped.optimizer == .qgalore)
    }
}

@Suite("GaLore 8-bit moment underflow guard and projector metadata checkpoint regressions")
struct GaLoreQuantizedStateRegressionTests {
    @Test("GaLoreQuantizedMoment preserves uniformly tiny second-moment values around 1e-24 without FP16 scale underflow")
    func tinyMomentPreservesNonZeroScale() {
        let tiny = MLXArray(Array(repeating: Float(1e-24), count: 64), [8, 8])
        let quantized = GaLoreQuantizedCodec.quantizeMoment(tiny, bits: 8, isSigned: false)
        let restored = GaLoreQuantizedCodec.dequantizeMoment(quantized)
        eval(restored)
        let values = restored.asArray(Float.self)
        #expect(values.allSatisfy { $0 > 5e-25 && $0 < 2e-24 })

        let zero = MLXArray.zeros([8, 8], dtype: .float32)
        let zeroRestored = GaLoreQuantizedCodec.dequantizeMoment(
            GaLoreQuantizedCodec.quantizeMoment(zero, bits: 8, isSigned: false)
        )
        eval(zeroRestored)
        #expect(zeroRestored.asArray(Float.self).allSatisfy { $0 == 0 })
    }

    @Test("GaLoreOptimizer state restore keeps 16-bit fallback projector bits and checks adaptiveRank p_scales pairing")
    func fallbackProjectorBitsAndAdaptivePairingRestore() {
        var cfg = GaLoreConfig(rank: 4, updateProjGap: 2, scale: 0.25, stateBits: 8, projectorBits: 4)
        cfg.minMatrixDim = 1
        let opt = GaLoreOptimizer(learningRate: 1e-2, config: cfg)
        let bag = GaLoreTestSupport.makeTwoLayerModule(shapes: [("0", [10, 12]), ("1", [10, 12])])
        let grads = ModuleParameters.unflattened([
            "linears.0.weight": GaLoreTestSupport.deterministicMatrix(rows: 10, cols: 12, phase: 0.2),
            "linears.1.weight": GaLoreTestSupport.deterministicMatrix(rows: 10, cols: 12, phase: 0.9),
        ])
        opt.update(model: bag, gradients: grads)
        eval(bag, opt.innerState())

        let restored = GaLoreOptimizer(learningRate: 1e-2, config: cfg)
        restored.update(parameters: opt.state())
        eval(restored.innerState())
        #expect(restored.states["linears.0.weight"]?.projector?.bits == 16)

        var adaptiveOpts = TrainingOptimizerOptions(kind: .qgalore)
        var adaptiveCfg = GaLoreConfig(rank: 4, updateProjGap: 2, scale: 0.25, stateBits: 8, projectorBits: 4)
        adaptiveCfg.adaptiveRank = true
        adaptiveOpts.galore = adaptiveCfg
        let trainableShapes = ["linears.0.weight": [10, 12]]
        let malformedStateShapes: [String: [Int]] = [
            "linears.0.weight.step": [1],
            "linears.0.weight.dims": [2],
            "linears.0.weight.p_wq": [10, 4],
            "linears.0.weight.p_scales": [10, 1],
            "linears.0.weight.m_q": [4, 12],
            "linears.0.weight.m_scales": [1],
            "linears.0.weight.m_gscale": [1],
            "linears.0.weight.v_q": [4, 12],
            "linears.0.weight.v_scales": [1],
            "linears.0.weight.v_gscale": [1],
        ]
        #expect(AdapterCheckpoint.mismatch(weights: trainableShapes, optimizer: malformedStateShapes, trainable: trainableShapes, options: adaptiveOpts) != nil)
    }
}
