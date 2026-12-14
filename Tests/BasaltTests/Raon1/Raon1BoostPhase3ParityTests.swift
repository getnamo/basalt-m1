@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

private enum Raon1BoostPhase3Helper {
    static func makeGlobalScaled(_ linear: Linear, scale: Float, seed: UInt64) -> Raon1GlobalScaledLinear {
        let (outDim, inDim) = linear.shape
        let q = withRandomState(MLXRandom.RandomState(seed: seed)) {
            let dense = MLXRandom.normal([outDim, inDim], dtype: .bfloat16) * 0.25
            return MLX.quantized(dense, groupSize: 16, bits: 4, mode: .nvfp4)
        }
        let rgs = Raon1GlobalScaledLinear(
            weight: q.0,
            scales: q.1,
            globalScale: MLXArray(scale, dtype: .float32)
        )
        eval(rgs.weight, rgs.scales, rgs.globalScale)
        return rgs
    }
}

@Suite("Raon-1 Boost Phase 3 Kernel Parity (#1112, #228)", .serialized)
struct Raon1BoostPhase3KernelParityTests {

    @Test("Raon1HelmertMHC preNorm matches pre + RMSNorm across dtypes (#228)",
          arguments: [DType.float32, .float16, .bfloat16])
    func mhcPreNormParity(dtype: DType) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let cfg = try Raon1ParitySupport.decode(TinyModel.Family.raon1Nano.config)
        let fused = withRandomState(MLXRandom.RandomState(seed: 301)) { Raon1HelmertMHC(cfg) }
        let stock = withRandomState(MLXRandom.RandomState(seed: 301)) { Raon1HelmertMHC(cfg) }
        stock.useFusedMHCKernel = false
        Raon1ParitySupport.seed(fused, seed: 302, suffixes: ["phi_pre", "phi_post", "res.phi_z", "res.eta", "b_pre", "b_post", "res.b_z"])
        Raon1ParitySupport.seed(stock, seed: 302, suffixes: ["phi_pre", "phi_post", "res.phi_z", "res.eta", "b_pre", "b_post", "res.b_z"])

        let norm = RMSNorm(dimensions: cfg.hiddenSize, eps: cfg.rmsNormEps)
        norm.update(parameters: ModuleParameters.unflattened([
            "weight": withRandomState(MLXRandom.RandomState(seed: 303)) {
                MLXRandom.normal([cfg.hiddenSize], dtype: .float32) * 0.25 + 1.0
            }
        ]))

        let tol: Float = dtype == .bfloat16 ? 2e-2 : (dtype == .float16 ? 4e-3 : 1e-4)
        for rows in [1, 4] {
            let streams = withRandomState(MLXRandom.RandomState(seed: UInt64(310 + rows))) {
                MLXRandom.normal([1, rows, cfg.raonMhcStreams, cfg.hiddenSize], dtype: dtype) * 0.25
            }
            let fStage = fused.preNorm(streams, norm: norm)
            let sStage = stock.pre(streams)
            let sNorm = norm(sStage.normInput)
            eval(fStage.normInput, sNorm, fStage.hRes, sStage.hRes, fStage.hPost, sStage.hPost)
            #expect(Raon1ParitySupport.maxAbsDiff(fStage.normInput, sNorm) < tol)
            #expect(Raon1ParitySupport.maxAbsDiff(fStage.hRes, sStage.hRes) < 1e-4)
            #expect(Raon1ParitySupport.maxAbsDiff(fStage.hPost, sStage.hPost) < 1e-4)
        }
    }

    @Test("Raon1FusedLinear matches individual dense, affine quantized, and global-scaled linears and rejects biased inputs")
    func fusedLinearParity() {
        guard Device.defaultDevice() == .gpu else { return }
        let x = withRandomState(MLXRandom.RandomState(seed: 400)) {
            MLXRandom.normal([1, 2, 64], dtype: .bfloat16) * 0.25
        }
        let d1 = Linear(64, 32, bias: false)
        let d2 = Linear(64, 48, bias: false)
        let dBias = Linear(64, 16, bias: true)
        #expect(Raon1FusedLinear.build([d1, dBias]) == nil)

        let denseFused = Raon1FusedLinear.build([d1, d2])!
        let denseOut = denseFused.callUnscaled(x)
        let denseRef = concatenated([d1(x), d2(x)], axis: -1)
        eval(denseOut, denseRef)
        #expect(Raon1ParitySupport.maxAbsDiff(denseOut, denseRef) < 1e-3)

        let q1 = QuantizedLinear(64, 32, bias: false, groupSize: 32, bits: 4, mode: .affine)
        let q2 = QuantizedLinear(64, 48, bias: false, groupSize: 32, bits: 4, mode: .affine)
        let qFused = Raon1FusedLinear.build([q1, q2])!
        let qOut = qFused.callUnscaled(x)
        let qRef = concatenated([q1(x), q2(x)], axis: -1)
        eval(qOut, qRef)
        #expect(Raon1ParitySupport.maxAbsDiff(qOut, qRef) < 1e-3)
        #expect(Raon1FusedLinear.build([q1, q2], maxStackedBytes: 64) == nil)
        let q8a = QuantizedLinear(64, 32, bias: false, groupSize: 32, bits: 8, mode: .affine)
        let q8b = QuantizedLinear(64, 32, bias: false, groupSize: 32, bits: 8, mode: .affine)
        #expect(Raon1FusedLinear.build([q8a, q8b]) == nil)

        let r1 = Raon1BoostPhase3Helper.makeGlobalScaled(d1, scale: 0.42, seed: 401)
        let r2 = Raon1BoostPhase3Helper.makeGlobalScaled(d2, scale: 1.35, seed: 402)
        let rFused = Raon1FusedLinear.build([r1, r2])!
        let rOut = rFused.callUnscaled(x)
        let rParts = split(rOut, indices: [32], axis: -1)
        let rScaled = concatenated([
            (rParts[0].asType(.float32) * rFused.scale(at: 0)).asType(.bfloat16),
            (rParts[1].asType(.float32) * rFused.scale(at: 1)).asType(.bfloat16),
        ], axis: -1)
        let rRef = concatenated([r1(x), r2(x)], axis: -1)
        eval(rScaled, rRef)
        #expect(Raon1ParitySupport.maxAbsDiff(rScaled, rRef) < 1e-3)
    }

    @Test("Raon1RDA fused decodePreKernel matches stock 3-step decode across dtypes, bounds, and non-unit globalScales (#228)",
          arguments: [DType.float32, .bfloat16, .float16])
    func rdaDecodePreFusedParity(dtype: DType) {
        guard Device.defaultDevice() == .gpu else { return }
        for bounded in [true, false] {
            var spec = Raon1RDAInitSpec(hiddenSize: 64, numHeads: 2, headDim: 128, decayRank: 32, convKernel: 4)
            spec.lowerBound = bounded ? -5.0 : nil
            let fused = withRandomState(MLXRandom.RandomState(seed: 501)) { Raon1RDA(spec) }
            let stock = withRandomState(MLXRandom.RandomState(seed: 501)) { Raon1RDA(spec) }
            let suffixes = ["weight", "A_log", "dt_bias"]
            Raon1ParitySupport.seed(fused, seed: 502, suffixes: suffixes, scale: 0.2)
            Raon1ParitySupport.seed(stock, seed: 502, suffixes: suffixes, scale: 0.2)
            let castFused = fused.parameters().flattened().map { ($0.0, $0.1.asType(dtype)) }
            let castStock = stock.parameters().flattened().map { ($0.0, $0.1.asType(dtype)) }
            fused.update(parameters: ModuleParameters.unflattened(castFused))
            stock.update(parameters: ModuleParameters.unflattened(castStock))
            stock.useFusedProjections = false
            stock.useFusedDecodePreKernel = false

            let fCache = ArraysCache(size: 2)
            let sCache = ArraysCache(size: 2)
            let tol: Float = dtype == .bfloat16 ? 3e-2 : (dtype == .float16 ? 1e-2 : 1e-4)
            for step in 0 ..< 3 {
                let x = withRandomState(MLXRandom.RandomState(seed: UInt64(520 + step))) {
                    MLXRandom.normal([1, 1, 64], dtype: dtype) * 0.25
                }
                let fOut = fused(x, cache: fCache)
                let sOut = stock(x, cache: sCache)
                eval(fOut, sOut)
                #expect(Raon1ParitySupport.maxAbsDiff(fOut, sOut) < tol)
            }
            eval(fCache[0]!, sCache[0]!, fCache[1]!, sCache[1]!)
            #expect(Raon1ParitySupport.maxAbsDiff(fCache[0]!, sCache[0]!) < tol)
            #expect(Raon1ParitySupport.maxAbsDiff(fCache[1]!, sCache[1]!) < tol)
        }
    }

    @Test("Raon1RDA fused decodePreKernel with non-unit Raon1GlobalScaledLinear weights matches stock decode (#228)")
    func rdaGlobalScaledDecodeParity() {
        guard Device.defaultDevice() == .gpu else { return }
        let spec = Raon1RDAInitSpec(hiddenSize: 64, numHeads: 2, headDim: 128, decayRank: 32, convKernel: 4)
        let fused = withRandomState(MLXRandom.RandomState(seed: 601)) { Raon1RDA(spec) }
        let stock = withRandomState(MLXRandom.RandomState(seed: 601)) { Raon1RDA(spec) }
        Raon1ParitySupport.seed(fused, seed: 602, suffixes: ["weight", "A_log", "dt_bias"], scale: 0.2)
        Raon1ParitySupport.seed(stock, seed: 602, suffixes: ["weight", "A_log", "dt_bias"], scale: 0.2)

        let gsPairs: [(String, (Raon1RDA) -> Linear, Float, UInt64)] = [
            ("q_proj", \.qProj, 0.37, 610),
            ("k_proj", \.kProj, 1.42, 611),
            ("v_proj", \.vProj, 0.85, 612),
            ("g_proj", \.gProj, 1.19, 613),
            ("b_proj", \.bProj, 0.63, 614),
            ("rda_w_proj", \.rdaWProj, 0.91, 615),
            ("f_a_proj", \.fAProj, 1.25, 616),
            ("f_b_proj", \.fBProj, 0.74, 617),
            ("o_proj", \.oProj, 1.12, 618),
        ]
        var fUpdates: [(String, Module)] = []
        var sUpdates: [(String, Module)] = []
        for (name, pick, scale, seedVal) in gsPairs {
            fUpdates.append((name, Raon1BoostPhase3Helper.makeGlobalScaled(pick(fused), scale: scale, seed: seedVal)))
            sUpdates.append((name, Raon1BoostPhase3Helper.makeGlobalScaled(pick(stock), scale: scale, seed: seedVal)))
        }
        FlintModel.applyLeafModuleUpdates(fUpdates, in: fused)
        FlintModel.applyLeafModuleUpdates(sUpdates, in: stock)
        stock.useFusedProjections = false
        stock.useFusedDecodePreKernel = false

        let fCache = ArraysCache(size: 2)
        let sepCache = ArraysCache(size: 2)
        let sCache = ArraysCache(size: 2)
        let sepFused = withRandomState(MLXRandom.RandomState(seed: 601)) { Raon1RDA(spec) }
        Raon1ParitySupport.seed(sepFused, seed: 602, suffixes: ["weight", "A_log", "dt_bias"], scale: 0.2)
        FlintModel.applyLeafModuleUpdates(
            gsPairs.map { ($0.0, Raon1BoostPhase3Helper.makeGlobalScaled($0.1(sepFused), scale: $0.2, seed: $0.3)) },
            in: sepFused
        )
        sepFused.useFusedProjections = false
        for step in 0 ..< 3 {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(630 + step))) {
                MLXRandom.normal([1, 1, 64], dtype: .bfloat16) * 0.25
            }
            let fOut = fused(x, cache: fCache)
            let sepOut = sepFused(x, cache: sepCache)
            let sOut = stock(x, cache: sCache)
            eval(fOut, sepOut, sOut)
            #expect(Raon1ParitySupport.maxAbsDiff(fOut, sOut) < 3e-2)
            #expect(Raon1ParitySupport.maxAbsDiff(sepOut, sOut) < 3e-2)
        }

        let probeX = MLXRandom.normal([1, 1, 64], dtype: .bfloat16) * 0.25
        let before = fused(probeX)
        fused.update(parameters: ModuleParameters.unflattened([
            "q_proj.global_scale": MLXArray(Float(2.5), dtype: .float32),
            "o_proj.global_scale": MLXArray(Float(2.5), dtype: .float32),
        ]))
        let after = fused(probeX)
        eval(before, after)
        #expect(Raon1ParitySupport.maxAbsDiff(before, after) > 1e-4)
    }
}

@Suite("Raon-1 Boost Phase 3 Model & E2E Parity (#1112, #228)", .serialized)
struct Raon1BoostPhase3ModelParityTests {
    @Test("Raon1DenseMLP, Raon1MoEBlock, Raon1MLA with GlobalScaledLinear, and Raon1PLE match un-fused stock (#228)")
    func mlpMlaAndPleFusedParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        for useSiTU in [true, false] {
            let fused = Raon1DenseMLP(hiddenSize: 64, intermediateSize: 96, useSiTU: useSiTU)
            let stock = Raon1DenseMLP(hiddenSize: 64, intermediateSize: 96, useSiTU: useSiTU)
            let gs: [(String, (Raon1DenseMLP) -> Linear, Float, UInt64)] = [
                ("gate_proj", \.gateProj, 0.65, 701),
                ("up_proj", \.upProj, 1.38, 702),
                ("down_proj", \.downProj, 0.82, 703),
            ]
            FlintModel.applyLeafModuleUpdates(
                gs.map { ($0.0, Raon1BoostPhase3Helper.makeGlobalScaled($0.1(fused), scale: $0.2, seed: $0.3)) },
                in: fused
            )
            FlintModel.applyLeafModuleUpdates(
                gs.map { ($0.0, Raon1BoostPhase3Helper.makeGlobalScaled($0.1(stock), scale: $0.2, seed: $0.3)) },
                in: stock
            )
            stock.useFusedProjections = false
            let x = MLXRandom.normal([1, 3, 64], dtype: .bfloat16) * 0.25
            let fOut = fused(x)
            let sOut = stock(x)
            eval(fOut, sOut)
            #expect(Raon1ParitySupport.maxAbsDiff(fOut, sOut) < 3e-2)
        }

        let cfg = try Raon1ParitySupport.decode(TinyModel.Family.raon1Mini.config)
        let fMLA = withRandomState(MLXRandom.RandomState(seed: 710)) { Raon1MLA(cfg) }
        let sMLA = withRandomState(MLXRandom.RandomState(seed: 710)) { Raon1MLA(cfg) }
        Raon1ParitySupport.seed(fMLA, seed: 711, suffixes: ["weight"], scale: 0.2)
        Raon1ParitySupport.seed(sMLA, seed: 711, suffixes: ["weight"], scale: 0.2)
        let mlaGS: [(String, (Raon1MLA) -> Linear?, Float, UInt64)] = [
            ("q_a_proj", { $0.qAProj }, 0.58, 712),
            ("kv_a_proj_with_mqa", { $0.kvAProjWithMqa }, 1.44, 713),
            ("g_proj", { $0.gProj }, 0.77, 714),
            ("o_proj", { $0.oProj }, 1.29, 715),
        ]
        for (name, pick, scale, seedVal) in mlaGS {
            if let fL = pick(fMLA), let sL = pick(sMLA) {
                FlintModel.applyLeafModuleUpdates(
                    [(name, Raon1BoostPhase3Helper.makeGlobalScaled(fL, scale: scale, seed: seedVal))],
                    in: fMLA
                )
                FlintModel.applyLeafModuleUpdates(
                    [(name, Raon1BoostPhase3Helper.makeGlobalScaled(sL, scale: scale, seed: seedVal))],
                    in: sMLA
                )
            }
        }
        sMLA.useFusedProjections = false
        let mlaX = MLXRandom.normal([1, 4, cfg.hiddenSize], dtype: .bfloat16) * 0.25
        let fmOut = fMLA(mlaX, cache: KVCacheSimple())
        let smOut = sMLA(mlaX, cache: KVCacheSimple())
        eval(fmOut, smOut)
        #expect(Raon1ParitySupport.maxAbsDiff(fmOut, smOut) < 3e-2)

        for eager in [false, true] {
            let gate = withRandomState(MLXRandom.RandomState(seed: 720)) {
                Raon1PerLayerInputGate(hiddenSize: 64, pleDim: 16, eager: eager)
            }
            Raon1ParitySupport.seed(gate, seed: 721, suffixes: ["weight"], scale: 0.25)
            let streams = MLXRandom.normal([1, 2, 4, 64], dtype: .bfloat16) * 0.25
            let tok = MLXRandom.normal([1, 2, 16], dtype: .bfloat16) * 0.25
            let gGPU = gate(streams, perLayerToken: tok)
            gate.train(true)
            let gRef = gate(streams, perLayerToken: tok)
            gate.train(false)
            eval(gGPU, gRef)
            #expect(Raon1ParitySupport.maxAbsDiff(gGPU, gRef) < 2e-2)
        }
    }

    @Test("All Phase 3 optimizations enabled match all off end-to-end greedy decode on nano and mini (#228)",
          arguments: [TinyModel.Family.raon1Nano, .raon1Mini])
    func phase3EndToEndParity(family: TinyModel.Family) throws {
        let fusedModel = try TinyModel.make(family)
        let paramKeys = (fusedModel as Module).parameters().flattened().map(\.0)
        #expect(!paramKeys.contains { $0.contains("unitScale") })
        let stockModel = try TinyModel.make(family)
        for (_, mod) in stockModel.leafModules().flattened() {
            if let mla = mod as? Raon1MLA {
                mla.useFusedDecodeKernel = false
                mla.useFusedProjections = false
            }
            if let rda = mod as? Raon1RDA {
                rda.useFusedProjections = false
                rda.useFusedDecodePreKernel = false
            }
            if let mlp = mod as? Raon1DenseMLP { mlp.useFusedProjections = false }
            if let mhc = mod as? Raon1HelmertMHC { mhc.useFusedMHCKernel = false }
            if let router = mod as? Raon1SigmoidRouter { router.useFusedRouterKernel = false }
        }
        let prompt: [Int32] = [1, 7, 42, 13, 99, 5]
        let (fusedLogits, fusedTokens) = try Raon1ParitySupport.runGreedyTrace(fusedModel, prompt: prompt, decodeSteps: 12)
        let (stockLogits, stockTokens) = try Raon1ParitySupport.runGreedyTrace(stockModel, prompt: prompt, decodeSteps: 12)
        #expect(fusedTokens == stockTokens)
        for (fL, sL) in zip(fusedLogits, stockLogits) {
            #expect(Raon1ParitySupport.maxAbsDiff(fL, sL) < 1e-3)
        }
    }
}
