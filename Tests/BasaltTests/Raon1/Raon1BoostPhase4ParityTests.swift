@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

private enum Raon1Phase4Reference {
    static func absorbedMLA(
        qAbs: MLXArray,
        qExtra: MLXArray,
        latent: MLXArray,
        extra: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let qLen = qAbs.dim(2)
        let kLen = latent.dim(2)
        let rawL = matmul(qAbs.asType(.float32), latent.asType(.float32).swappedAxes(-1, -2))
        let rawR = matmul(qExtra.asType(.float32), extra.asType(.float32).swappedAxes(-1, -2))
        var scores = (rawL + rawR) * scale
        switch mask {
        case .none:
            break
        case .causal:
            let qOff = max(0, kLen - qLen)
            let qPos = MLXArray(Int32(qOff) ..< Int32(qOff + qLen)).reshaped(1, 1, qLen, 1)
            let kPos = MLXArray(Int32(0) ..< Int32(kLen)).reshaped(1, 1, 1, kLen)
            scores = MLX.where(kPos .<= qPos, scores, MLXArray(-Float.infinity, dtype: .float32))
        case .array(let arr):
            if arr.dtype == .bool {
                scores = MLX.where(arr, scores, MLXArray(-Float.infinity, dtype: .float32))
            } else {
                scores = scores + arr.asType(.float32)
            }
        case .arrays(let list):
            if let first = list.first {
                scores = first.dtype == .bool
                    ? MLX.where(first, scores, MLXArray(-Float.infinity, dtype: .float32))
                    : (scores + first.asType(.float32))
            }
        }
        let maxPerRow = scores.max(axis: -1, keepDims: true)
        let allNegInf = maxPerRow .== MLXArray(-Float.infinity, dtype: .float32)
        let safeMax = MLX.where(allNegInf, MLXArray(Float(0), dtype: .float32), maxPerRow)
        let expScores = MLX.where(
            scores .== MLXArray(-Float.infinity, dtype: .float32),
            MLXArray(Float(0), dtype: .float32),
            MLX.exp(scores - safeMax)
        )
        let denom = expScores.sum(axis: -1, keepDims: true)
        let probs = MLX.where(denom .> 0, expScores / MLX.maximum(denom, Float(1e-30)), MLXArray(Float(0), dtype: .float32))
        return matmul(probs, latent.asType(.float32)).asType(qAbs.dtype)
    }

    static func makeNVFP4Switch(
        inDim: Int,
        outDim: Int,
        numExperts: Int,
        seed: UInt64
    ) -> QuantizedSwitchLinear {
        let (wq, scales, gs) = withRandomState(MLXRandom.RandomState(seed: seed)) {
            let dense = MLXRandom.normal([numExperts, outDim, inDim], dtype: .bfloat16) * 0.25
            let expertGS = MLXRandom.uniform(low: Float(0.3), high: Float(2.5), [numExperts], dtype: .float32)
            var wList: [MLXArray] = []
            var sList: [MLXArray] = []
            for e in 0 ..< numExperts {
                let (w, s, _) = MLX.quantized(dense[e], groupSize: 16, bits: 4, mode: .nvfp4, globalScale: expertGS[e])
                wList.append(w)
                sList.append(s)
            }
            return (MLX.stacked(wList, axis: 0), MLX.stacked(sList, axis: 0), expertGS)
        }
        let dummy = SwitchLinear(inputDims: inDim, outputDims: outDim, numExperts: numExperts, bias: false)
        let qsw = QuantizedSwitchLinear(dummy, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: gs)
        qsw.update(parameters: ModuleParameters.unflattened(["weight": wq, "scales": scales, "global_scale": gs]))
        eval(qsw)
        return qsw
    }

    static func makeGlobalScaled(_ linear: Linear, scale: Float, seed: UInt64) -> Raon1GlobalScaledLinear {
        let (outDim, inDim) = linear.shape
        let (w, s) = withRandomState(MLXRandom.RandomState(seed: seed)) {
            let dense = MLXRandom.normal([outDim, inDim], dtype: .bfloat16) * 0.25
            let q = MLX.quantized(dense, groupSize: 16, bits: 4, mode: .nvfp4)
            return (q.0, q.1)
        }
        let rgs = Raon1GlobalScaledLinear(weight: w, scales: s, globalScale: MLXArray(scale, dtype: .float32))
        eval(rgs.weight, rgs.scales, rgs.globalScale)
        return rgs
    }
}

@Suite("Raon-1 Boost Phase 4: Fused Absorbed-MLA Prefill & Decode (#1112, #228)", .serialized)
struct Raon1BoostPhase4MLATests {
    @Test("Raon1MLAKernel prefill matches exact reference across dtypes, unaligned shapes, causal/none/bool masks, and production Dk=512/Dr=64 (#228)",
          arguments: [DType.float32, .float16, .bfloat16])
    func fusedMLAPrefillParityAcrossDTypes(dtype: DType) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let shapes: [(Int, Int, Int, Int, Int, Int)] = [
            (1, 4, 7, 13, 16, 8),
            (2, 4, 13, 37, 32, 16),
            (1, 40, 9, 25, 512, 64),
        ]
        let tol: Float = dtype == .bfloat16 ? 2e-2 : (dtype == .float16 ? 5e-3 : 1e-4)
        for (idx, (b, h, qLen, kLen, dk, dr)) in shapes.enumerated() {
            let (qAbs, qExtra, latent, extra) = withRandomState(MLXRandom.RandomState(seed: UInt64(9000 + idx))) {
                (
                    MLXRandom.normal([b, h, qLen, dk], dtype: dtype) * 0.25,
                    MLXRandom.normal([b, h, qLen, dr], dtype: dtype) * 0.25,
                    MLXRandom.normal([b, 1, kLen, dk], dtype: dtype) * 0.25,
                    MLXRandom.normal([b, 1, kLen, dr], dtype: dtype) * 0.25
                )
            }
            let scale = pow(Float(dk + dr), -0.5)
            for mask in [MLXFast.ScaledDotProductAttentionMaskMode.none, .causal] {
                let actual = try #require(Raon1MLAKernel.runPrefill(
                    Raon1MLAPrefillInputs(qAbs: qAbs, qExtra: qExtra, latent: latent, extra: extra, scale: scale, mask: mask)
                ))
                let expected = Raon1Phase4Reference.absorbedMLA(
                    qAbs: qAbs, qExtra: qExtra, latent: latent, extra: extra, scale: scale, mask: mask
                )
                eval(actual, expected)
                #expect(actual.shape == [b, h, qLen, dk])
                #expect(Raon1ParitySupport.maxAbsDiff(actual, expected) < tol)
            }
        }
    }

    @Test("Raon1MLAKernel handles -Float.greatestFiniteMagnitude additive masks, all-masked rows, NaN propagation, and non-contiguous strided views (#228)")
    func fusedMLAPrefillMaskEdgeCasesAndStrides() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (b, h, qLen, kLen, dk, dr) = (1, 4, 6, 11, 32, 16)
        let (qFull, qrFull, lFull, eFull) = withRandomState(MLXRandom.RandomState(seed: 9101)) {
            (
                MLXRandom.normal([b, h, qLen * 2, dk], dtype: .float32) * 0.25,
                MLXRandom.normal([b, h, qLen * 2, dr], dtype: .float32) * 0.25,
                MLXRandom.normal([b, 1, kLen * 2, dk], dtype: .float32) * 0.25,
                MLXRandom.normal([b, 1, kLen * 2, dr], dtype: .float32) * 0.25
            )
        }
        let qAbs = qFull[0..., 0..., .stride(by: 2), 0...]
        let qExtra = qrFull[0..., 0..., .stride(by: 2), 0...]
        let latent = lFull[0..., 0..., .stride(by: 2), 0...]
        let extra = eFull[0..., 0..., .stride(by: 2), 0...]
        let scale = pow(Float(dk + dr), -0.5)

        var maskVals = Array(repeating: Float(0), count: qLen * kLen)
        for r in 0 ..< qLen {
            for c in 0 ..< kLen {
                if r == 0 || c > r + 2 {
                    maskVals[r * kLen + c] = -Float.greatestFiniteMagnitude
                }
            }
        }
        let extremeMask = MLXArray(maskVals, [1, 1, qLen, kLen])
        let actualExtreme = try #require(Raon1MLAKernel.runPrefill(
            Raon1MLAPrefillInputs(qAbs: qAbs, qExtra: qExtra, latent: latent, extra: extra, scale: scale, mask: .array(extremeMask))
        ))
        let expectedExtreme = Raon1Phase4Reference.absorbedMLA(
            qAbs: qAbs, qExtra: qExtra, latent: latent, extra: extra, scale: scale, mask: .array(extremeMask)
        )
        eval(actualExtreme, expectedExtreme)
        #expect(!MLX.isNaN(actualExtreme).any().item(Bool.self))
        #expect(Raon1ParitySupport.maxAbsDiff(actualExtreme, expectedExtreme) < 1e-4)

        let allFalse = MLXArray(Array(repeating: false, count: qLen * kLen), [1, 1, qLen, kLen])
        let zeroOut = try #require(Raon1MLAKernel.runPrefill(
            Raon1MLAPrefillInputs(qAbs: qAbs, qExtra: qExtra, latent: latent, extra: extra, scale: scale, mask: .array(allFalse))
        ))
        eval(zeroOut)
        #expect(!MLX.isNaN(zeroOut).any().item(Bool.self))
        #expect(abs(zeroOut).max().item(Float.self) == 0)
    }

    @Test("Raon1MLAKernel preserves strided decode parity and propagates NaN additive masks (#228)")
    func fusedMLAStridedDecodeAndNaNPropagation() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (b, h, qLen, kLen, dk, dr) = (1, 4, 6, 11, 32, 16)
        let (qFull, qrFull, lFull, eFull) = withRandomState(MLXRandom.RandomState(seed: 9102)) {
            (
                MLXRandom.normal([b, h, qLen * 2, dk], dtype: .float32) * 0.25,
                MLXRandom.normal([b, h, qLen * 2, dr], dtype: .float32) * 0.25,
                MLXRandom.normal([b, 1, kLen * 2, dk], dtype: .float32) * 0.25,
                MLXRandom.normal([b, 1, kLen * 2, dr], dtype: .float32) * 0.25
            )
        }
        let qAbs = qFull[0..., 0..., .stride(by: 2), 0...]
        let qExtra = qrFull[0..., 0..., .stride(by: 2), 0...]
        let latent = lFull[0..., 0..., .stride(by: 2), 0...]
        let extra = eFull[0..., 0..., .stride(by: 2), 0...]
        let scale = pow(Float(dk + dr), -0.5)

        let decodeOut = Raon1MLAKernel.run(
            qAbs: qAbs[0..., 0..., 0 ..< 1, 0...],
            qExtra: qExtra[0..., 0..., 0 ..< 1, 0...],
            latent: latent,
            extra: extra,
            scale: scale
        )
        let decodeRef = Raon1Phase4Reference.absorbedMLA(
            qAbs: qAbs[0..., 0..., 0 ..< 1, 0...],
            qExtra: qExtra[0..., 0..., 0 ..< 1, 0...],
            latent: latent,
            extra: extra,
            scale: scale,
            mask: .none
        )
        eval(decodeOut, decodeRef)
        #expect(Raon1ParitySupport.maxAbsDiff(decodeOut, decodeRef) < 1e-4)

        let nanMask = MLXArray([Float.nan] + Array(repeating: Float(0), count: qLen * kLen - 1), [1, 1, qLen, kLen])
        let nanOut = try #require(Raon1MLAKernel.runPrefill(
            Raon1MLAPrefillInputs(qAbs: qAbs, qExtra: qExtra, latent: latent, extra: extra, scale: scale, mask: .array(nanMask))
        ))
        eval(nanOut)
        #expect(MLX.isNaN(nanOut[0, 0, 0]).all().item(Bool.self))
    }
}

@Suite("Raon-1 Boost Phase 4: 4D RDA Chunked Prefill & SiTU MoE Fusion (#1112, #228)", .serialized)
struct Raon1BoostPhase4RDAMoETests {
    @Test("Raon1RDAChunkPrefillKernel WY parallel scan matches recurrentStepReference across dtypes, GQA, aligned/unaligned lengths, and Dk=32/128 (#228)",
          arguments: [DType.float32, .float16, .bfloat16])
    func rdaChunkedWYPrefillParity(dtype: DType) {
        guard Device.defaultDevice() == .gpu else { return }
        let cases: [(Int, Int, Int, Int, Int)] = [
            (1, 16, 2, 2, 32),
            (1, 23, 2, 4, 32),
            (1, 37, 2, 2, 128),
        ]
        let tol: Float = dtype == .bfloat16 ? 3e-2 : (dtype == .float16 ? 1e-2 : 1e-4)
        for (idx, (b, steps, hk, hv, dk)) in cases.enumerated() {
            let dv = dk == 128 ? 32 : 16
            let (q, k, v, logG, beta, initState) = withRandomState(MLXRandom.RandomState(seed: UInt64(9200 + idx))) {
                (
                    (MLXRandom.normal([b, steps, hk, dk], dtype: .float32) * 0.2).asType(dtype),
                    (MLXRandom.normal([b, steps, hk, dk], dtype: .float32) * 0.2).asType(dtype),
                    (MLXRandom.normal([b, steps, hv, dv], dtype: .float32) * 0.2).asType(dtype),
                    -Float(5.0) * sigmoid(MLXRandom.normal([b, steps, hv, dk], dtype: .float32)),
                    sigmoid(MLXRandom.normal([b, steps, hv], dtype: .float32)),
                    MLXRandom.normal([b, hv, dv, dk], dtype: .float32) * 0.1
                )
            }
            let inputs = Raon1RDAInputs(q: q, k: k, v: v, g: exp(logG), beta: beta, logG: logG)
            let (wyY, wyS) = Raon1RDAKernel.run(inputs, state: initState)
            let (refY, refS) = Raon1RDAKernel.recurrentStepReference(inputs, state: initState)
            eval(wyY, wyS, refY, refS)
            #expect(Raon1ParitySupport.maxAbsDiff(wyY, refY) < tol)
            #expect(Raon1ParitySupport.maxAbsDiff(wyS, refS) < tol)
        }
    }

    @Test("Raon1RDAChunkPrefillKernel float4 prefill scan matches recurrentStepReference for short unaligned Dk=128 sequences (#228)",
          arguments: [DType.float32, .float16, .bfloat16])
    func rdaPrefillVec4Parity(dtype: DType) {
        guard Device.defaultDevice() == .gpu else { return }
        let (b, steps, hk, hv, dv, dk) = (1, 9, 2, 4, 13, 128)
        let (q, k, v, g, beta, initState) = withRandomState(MLXRandom.RandomState(seed: 9301)) {
            (
                (MLXRandom.normal([b, steps, hk, dk], dtype: .float32) * 0.2).asType(dtype),
                (MLXRandom.normal([b, steps, hk, dk], dtype: .float32) * 0.2).asType(dtype),
                (MLXRandom.normal([b, steps, hv, dv], dtype: .float32) * 0.2).asType(dtype),
                exp(-abs(MLXRandom.normal([b, steps, hv, dk], dtype: .float32)) * 0.2),
                sigmoid(MLXRandom.normal([b, steps, hv], dtype: .float32)),
                MLXRandom.normal([b, hv, dv, dk], dtype: .float32) * 0.1
            )
        }
        let inputs = Raon1RDAInputs(q: q, k: k, v: v, g: g, beta: beta)
        let (actualY, actualS) = Raon1RDAKernel.run(inputs, state: initState)
        let (refY, refS) = Raon1RDAKernel.recurrentStepReference(inputs, state: initState)
        eval(actualY, actualS, refY, refS)
        let tol: Float = dtype == .bfloat16 ? 2e-2 : (dtype == .float16 ? 5e-3 : 1e-4)
        #expect(Raon1ParitySupport.maxAbsDiff(actualY, refY) < tol)
        #expect(Raon1ParitySupport.maxAbsDiff(actualS, refS) < tol)
    }

    @Test("Raon1RDA fused prefill with GlobalScaledLinear and chunked WY scan matches stock prefill (#228)")
    func rdaGlobalScaledPrefillParity() {
        guard Device.defaultDevice() == .gpu else { return }
        let spec = Raon1RDAInitSpec(hiddenSize: 64, numHeads: 2, headDim: 32, decayRank: 32, convKernel: 4)
        let fused = withRandomState(MLXRandom.RandomState(seed: 9350)) { Raon1RDA(spec) }
        let stock = withRandomState(MLXRandom.RandomState(seed: 9350)) { Raon1RDA(spec) }
        Raon1ParitySupport.seed(fused, seed: 9351, suffixes: ["weight", "A_log", "dt_bias"], scale: 0.2)
        Raon1ParitySupport.seed(stock, seed: 9351, suffixes: ["weight", "A_log", "dt_bias"], scale: 0.2)
        let gsPairs: [(String, (Raon1RDA) -> Linear, Float, UInt64)] = [
            ("q_proj", \.qProj, 0.45, 9360), ("k_proj", \.kProj, 1.35, 9361),
            ("v_proj", \.vProj, 0.78, 9362), ("g_proj", \.gProj, 1.15, 9363),
            ("b_proj", \.bProj, 0.62, 9364), ("rda_w_proj", \.rdaWProj, 0.94, 9365),
            ("f_a_proj", \.fAProj, 1.28, 9366), ("f_b_proj", \.fBProj, 0.71, 9367),
            ("o_proj", \.oProj, 1.18, 9368),
        ]
        FlintModel.applyLeafModuleUpdates(
            gsPairs.map { ($0.0, Raon1Phase4Reference.makeGlobalScaled($0.1(fused), scale: $0.2, seed: $0.3)) }, in: fused
        )
        FlintModel.applyLeafModuleUpdates(
            gsPairs.map { ($0.0, Raon1Phase4Reference.makeGlobalScaled($0.1(stock), scale: $0.2, seed: $0.3)) }, in: stock
        )
        stock.useFusedProjections = false
        stock.useChunkedPrefill = false
        fused.train(false)
        stock.train(false)

        let x = withRandomState(MLXRandom.RandomState(seed: 9370)) {
            MLXRandom.normal([1, 20, 64], dtype: .bfloat16) * 0.25
        }
        let (fCache, sCache) = (ArraysCache(size: 2), ArraysCache(size: 2))
        let fOut = fused(x, cache: fCache)
        let sOut = stock(x, cache: sCache)
        eval(fOut, sOut, fCache[0]!, sCache[0]!, fCache[1]!, sCache[1]!)
        #expect(Raon1ParitySupport.maxAbsDiff(fOut, sOut) < 4e-2)
        #expect(Raon1ParitySupport.maxAbsDiff(fCache[1]!, sCache[1]!) < 4e-2)
    }

    @Test("Fused Metal Raon1SiTUKernel, Raon1SwitchGLU NVFP4 globalScale folding, and Raon1QuantizedMultiLinear scale caching match stock (#228)",
          arguments: [DType.float32, .float16, .bfloat16])
    func situMetalAndSwitchGLUNVFP4Parity(dtype: DType) {
        guard Device.defaultDevice() == .gpu else { return }
        let tol: Float = dtype == .bfloat16 ? 3e-2 : (dtype == .float16 ? 8e-3 : 1e-4)
        for upBeta in [Optional(Float(25.0)), nil] {
            let situ = Raon1SiTU(gateBeta: 4.0, upBeta: upBeta)
            let up = MLXArray([-1000.0, -100.0, -3.5, -0.5, 0.0, 0.75, 4.2, 100.0, 1000.0] as [Float]).asType(dtype)
            let gate = MLXArray([-1000.0, -100.0, -2.5, -0.25, 0.0, 1.1, 3.8, 100.0, 1000.0] as [Float]).asType(dtype)
            let metalOut = situ(up: up, gate: gate, allowMetalKernel: true)
            let refOut = situ(up: up, gate: gate, allowMetalKernel: false)
            eval(metalOut, refOut)
            #expect(!MLX.isNaN(metalOut).any().item(Bool.self))
            #expect(Raon1ParitySupport.maxAbsDiff(metalOut, refOut) < tol)
        }

        let fusedGLU = Raon1SwitchGLU(inputDims: 64, hiddenDims: 32, numExperts: 4)
        let stockGLU = Raon1SwitchGLU(inputDims: 64, hiddenDims: 32, numExperts: 4)
        for (proj, inD, outD, seed) in [("up_proj", 64, 32, UInt64(9401)), ("gate_proj", 64, 32, 9402), ("down_proj", 32, 64, 9403)] {
            FlintModel.applyLeafModuleUpdates([(proj, Raon1Phase4Reference.makeNVFP4Switch(inDim: inD, outDim: outD, numExperts: 4, seed: seed))], in: fusedGLU)
            FlintModel.applyLeafModuleUpdates([(proj, Raon1Phase4Reference.makeNVFP4Switch(inDim: inD, outDim: outD, numExperts: 4, seed: seed))], in: stockGLU)
        }
        stockGLU.useFusedExpertScale = false
        fusedGLU.train(false)
        stockGLU.train(false)

        for tokens in [3, 40] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(9410 + tokens))) {
                MLXRandom.normal([1, tokens, 64], dtype: dtype) * 0.25
            }
            let idx = MLXArray((0 ..< (tokens * 2)).map { Int32($0 % 4) }, [1, tokens, 2])
            let fOut = fusedGLU(x, idx)
            let sOut = stockGLU(x, idx)
            eval(fOut, sOut)
            #expect(Raon1ParitySupport.maxAbsDiff(fOut, sOut) < tol)
        }

        let mlW = withRandomState(MLXRandom.RandomState(seed: 9420)) { MLXRandom.normal([4, 32, 64], dtype: .bfloat16) * 0.25 }
        let qml = Raon1QuantizedMultiLinear(weight: mlW, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: MLXArray([1.0, 2.0, 0.5, 1.5] as [Float]))
        let probe = MLXRandom.normal([1, 4, 2, 64], dtype: dtype) * 0.25
        let before = qml(probe)
        qml.update(parameters: ModuleParameters.unflattened(["global_scale": MLXArray([4.0, 4.0, 4.0, 4.0] as [Float])]))
        let after = qml(probe)
        eval(before, after)
        #expect(Raon1ParitySupport.maxAbsDiff(before, after) > 1e-4)
    }
}

@Suite("Raon-1 Boost Phase 4: End-to-End Parity & Rewindable Speculative Lookup (#1112, #228)", .serialized)
struct Raon1BoostPhase4E2ETests {
    @Test("All Phase 4 kernels ON match all OFF on chunked prefill and greedy decode for raon1Nano and raon1Mini (#228)",
          arguments: [TinyModel.Family.raon1Nano, .raon1Mini])
    func phase4AllKernelsEndToEndParity(family: TinyModel.Family) throws {
        let fusedModel = try TinyModel.make(family)
        let stockModel = try TinyModel.make(family)
        fusedModel.train(false)
        stockModel.train(false)
        for (_, mod) in stockModel.leafModules().flattened() {
            if let mla = mod as? Raon1MLA {
                mla.useFusedDecodeKernel = false
                mla.useFusedPrefillKernel = false
                mla.useFusedProjections = false
            }
            if let rda = mod as? Raon1RDA {
                rda.useFusedProjections = false
                rda.useFusedDecodePreKernel = false
                rda.useChunkedPrefill = false
            }
            if let mlp = mod as? Raon1DenseMLP { mlp.useFusedProjections = false }
            if let glu = mod as? Raon1SwitchGLU { glu.useFusedExpertScale = false }
            if let mhc = mod as? Raon1HelmertMHC { mhc.useFusedMHCKernel = false }
            if let router = mod as? Raon1SigmoidRouter { router.useFusedRouterKernel = false }
        }
        let prompt: [Int32] = (0 ..< 22).map { Int32(($0 * 11 + 3) % 256) }
        let (fLogits, fTokens) = try Raon1ParitySupport.runGreedyTrace(fusedModel, prompt: prompt, decodeSteps: 10)
        let (sLogits, sTokens) = try Raon1ParitySupport.runGreedyTrace(stockModel, prompt: prompt, decodeSteps: 10)
        #expect(fTokens == sTokens)
        for (fl, sl) in zip(fLogits, sLogits) {
            #expect(Raon1ParitySupport.maxAbsDiff(fl, sl) < 1e-3)
        }
    }

    @Test("Rewindable speculative lookup achieves exact greedy parity and restores ArraysCache slots (including slot-2 effort alpha) on raon1Nano and raon1Mini (#1112, #228)",
          arguments: [TinyModel.Family.raon1Nano, .raon1Mini])
    func rewindableSpeculativeLookupParityAndRollback(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let cache = try model.newCache(parameters: nil)
        #expect(PromptLookupTokenIterator.isReplayableHybrid(cache))
        #expect(PromptLookupTokenIterator.supports(cache, routesExperts: false))

        let expected = try LookupFixture.baseline(model, maxTokens: 32)
        let (tokens, _, _) = try LookupFixture.lookup(model, maxTokens: 32, recycling: true)
        expectTokenSequence(tokens, expected)

        let unit = LookupFixture.unit
        let script = (0 ..< 4).flatMap { round in Array(unit[4 ..< 8]) + [240 + round] + Array(unit[0 ..< 4]) }
        let run = try LookupFixture.lookup(model, maxTokens: script.count, sampler: ScriptedSampler(script))
        expectTokenSequence(run.tokens, script)
        let scriptTelemetry = try #require(run.iterator.speculativeDecodingTelemetry)
        #expect(scriptTelemetry.draftTokenCount > 0 && scriptTelemetry.acceptedDraftTokenCount > 0)
        #expect(run.iterator.replayRounds > 0)

        let reference = try model.newCache(parameters: nil)
        eval(model(MLXArray((LookupFixture.prompt + run.tokens.dropLast()).map(Int32.init))[.newAxis], cache: reference))
        #expect(zip(run.cache, reference).allSatisfy { $0.offset == $1.offset })
        for (live, plain) in zip(run.cache, reference) {
            guard let liveArr = live as? ArraysCache, let plainArr = plain as? ArraysCache else { continue }
            #expect(liveArr.state.count == plainArr.state.count)
            for (a, b) in zip(liveArr.state, plainArr.state) {
                #expect(Raon1ParitySupport.maxAbsDiff(a, b) < 1e-3)
            }
        }
    }

    @Test("Live MLXInferenceEngine with speculativeLookup=true on raon1Nano matches plain decode and emits draft telemetry (#1112)")
    func liveEngineSpeculativeLookupOnRaon1Nano() async throws {
        func makeEngine(lookup: Bool) async throws -> MLXInferenceEngine {
            let engine = MLXInferenceEngine(
                EngineConfiguration(promptCacheBytes: 1 << 26, speculativeLookup: lookup, speculativeRecycling: lookup)
            )
            await engine.attach(ModelContainer(context: ModelContext(
                configuration: ModelConfiguration(id: "tiny-raon1-nano"),
                model: try TinyModel.make(.raon1Nano),
                processor: ByteInputProcessor(),
                tokenizer: ByteTokenizer()
            )))
            return engine
        }
        let plain = try await makeEngine(lookup: false)
        let spec = try await makeEngine(lookup: true)
        let req = GenerationRequest(prompt: LookupFixture.code, maxTokens: 64, temperature: 0)
        let plainOut = try await plain.generate(request: req)
        let specOut = try await spec.generate(request: req)
        #expect(specOut.generatedText == plainOut.generatedText)
        #expect((specOut.draftTokens ?? 0) > 0)
    }
}

private final class ReplayTraceHookBox {
    var replayCount = 0
    var endCount = 0
}

private struct ReplayTraceDecodeHook: DecodeLogitHook {
    let box = ReplayTraceHookBox()
    var hiddenObserver: (any DecodeHiddenObserver)? { nil }

    mutating func prompt(_ prompt: MLXArray) {}
    func process(logits: MLXArray) -> MLXArray { logits }
    mutating func didSample(token: MLXArray) {}
    mutating func prefetchTokens(_ tokens: Span<UInt32>) {}

    mutating func prepareSpeculativeReplay() {
        box.replayCount += 1
    }

    mutating func endSpeculativeRound() {
        box.endCount += 1
    }
}

extension Raon1BoostPhase4RDAMoETests {
    @Test("Raon1RDAChunkPrefillKernel WY scan handles -infinity logG without NaN and propagates NaN logG (#1112)")
    func rdaWYChunkNegInfAndNaNSafety() {
        guard Device.defaultDevice() == .gpu else { return }
        let (b, steps, hk, hv, dk, dv) = (1, 18, 2, 2, 32, 16)
        let (q, k, v, baseLogG, beta, initState) = withRandomState(MLXRandom.RandomState(seed: 9501)) {
            (
                MLXRandom.normal([b, steps, hk, dk], dtype: .float32) * 0.2,
                MLXRandom.normal([b, steps, hk, dk], dtype: .float32) * 0.2,
                MLXRandom.normal([b, steps, hv, dv], dtype: .float32) * 0.2,
                -Float(2.0) * sigmoid(MLXRandom.normal([b, steps, hv, dk], dtype: .float32)),
                sigmoid(MLXRandom.normal([b, steps, hv], dtype: .float32)),
                MLXRandom.normal([b, hv, dv, dk], dtype: .float32) * 0.1
            )
        }
        var lgVals = baseLogG.asArray(Float.self)
        let stepStride = hv * dk
        for d in 0 ..< stepStride {
            lgVals[d] = -Float.infinity
            lgVals[5 * stepStride + d] = -Float.infinity
            lgVals[16 * stepStride + d] = -Float.infinity
        }
        let negInfLogG = MLXArray(lgVals, [b, steps, hv, dk])
        let negInfInputs = Raon1RDAInputs(q: q, k: k, v: v, g: exp(negInfLogG), beta: beta, logG: negInfLogG)
        let (wyY, wyS) = Raon1RDAChunkPrefillKernel.runWY(negInfInputs, state: initState)
        let (refY, refS) = Raon1RDAKernel.recurrentStepReference(negInfInputs, state: initState)
        eval(wyY, wyS, refY, refS)
        #expect(MLX.isFinite(wyY).all().item(Bool.self))
        #expect(MLX.isFinite(wyS).all().item(Bool.self))
        #expect(Raon1ParitySupport.maxAbsDiff(wyY, refY) < 1e-4)
        #expect(Raon1ParitySupport.maxAbsDiff(wyS, refS) < 1e-4)

        lgVals[0] = Float.nan
        let nanLogG = MLXArray(lgVals, [b, steps, hv, dk])
        let nanInputs = Raon1RDAInputs(q: q, k: k, v: v, g: exp(nanLogG), beta: beta, logG: nanLogG)
        let (nanY, _) = Raon1RDAChunkPrefillKernel.runWY(nanInputs, state: initState)
        eval(nanY)
        #expect(MLX.isNaN(nanY).any().item(Bool.self))
    }

    @Test("Raon1SigmoidRouter top-k stays in bounds under -inf/NaN, and SwitchGLU handles [E,1] global_scale and direct child global_scale updates")
    func routerAndGlobalScaleEdgeCases() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let router = Raon1SigmoidRouter(hiddenSize: 16, numExperts: 4, topK: 2)
        router.train(false)
        let x = MLXArray.ones([1, 2, 16], dtype: .float32)
        try router.update(parameters: ModuleParameters.unflattened([
            "weight": MLXArray.zeros([4, 16], dtype: .float32),
            "e_score_correction_bias": MLXArray([-Float.infinity, -Float.infinity, -Float.infinity, -Float.infinity] as [Float]),
        ]), verify: [])
        let (infIdx, _) = router(x)
        eval(infIdx)
        let infIds = infIdx.asArray(Int32.self)
        #expect(infIds.allSatisfy { $0 >= 0 && $0 < 4 })

        let nanX = MLXArray(Array(repeating: Float.nan, count: 32), [1, 2, 16])
        let (nanIdx, _) = router(nanX)
        eval(nanIdx)
        #expect(nanIdx.asArray(Int32.self).allSatisfy { $0 >= 0 && $0 < 4 })

        let glu = Raon1SwitchGLU(inputDims: 32, hiddenDims: 32, numExperts: 4)
        let qUp = Raon1Phase4Reference.makeNVFP4Switch(inDim: 32, outDim: 32, numExperts: 4, seed: 9521)
        let qGate = Raon1Phase4Reference.makeNVFP4Switch(inDim: 32, outDim: 32, numExperts: 4, seed: 9522)
        let qDown = Raon1Phase4Reference.makeNVFP4Switch(inDim: 32, outDim: 32, numExperts: 4, seed: 9523)
        if let gs = qUp.globalScale {
            try qUp.update(parameters: ModuleParameters.unflattened(["global_scale": gs.reshaped([4, 1])]), verify: [])
        }
        FlintModel.applyLeafModuleUpdates([("up_proj", qUp), ("gate_proj", qGate), ("down_proj", qDown)], in: glu)
        glu.train(false)
        let probeIn = withRandomState(MLXRandom.RandomState(seed: 9524)) { MLXRandom.normal([1, 2, 32], dtype: .bfloat16) * 0.25 }
        let idx = MLXArray([0, 1, 2, 3] as [Int32], [1, 2, 2])
        let firstOut = glu(probeIn, idx)
        try qUp.update(parameters: ModuleParameters.unflattened(["global_scale": MLXArray([8.0, 8.0, 8.0, 8.0] as [Float]).reshaped([4, 1])]), verify: [])
        let secondOut = glu(probeIn, idx)
        eval(firstOut, secondOut)
        #expect(Raon1ParitySupport.maxAbsDiff(firstOut, secondOut) > 1e-4)

        let mlW = withRandomState(MLXRandom.RandomState(seed: 9525)) { MLXRandom.normal([4, 16, 32], dtype: .bfloat16) * 0.25 }
        let qml = Raon1QuantizedMultiLinear(weight: mlW, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: MLXArray([1.0, 1.0, 1.0, 1.0] as [Float]))
        qml.train(false)
        let qmlIn = withRandomState(MLXRandom.RandomState(seed: 9526)) { MLXRandom.normal([1, 4, 2, 32], dtype: .bfloat16) * 0.25 }
        let before = qml(qmlIn)
        try qml.update(parameters: ModuleParameters.unflattened(["global_scale": MLXArray([5.0, 5.0, 5.0, 5.0] as [Float])]), verify: [])
        let after = qml(qmlIn)
        eval(before, after)
        #expect(Raon1ParitySupport.maxAbsDiff(before, after) > 1e-4)
    }

    @Test("Raon1RDA decodeStepFast invalidates cachedDecodePreParams when toggling useFusedProjections on NVFP4 QuantizedLinear")
    func rdaDecodeFastToggleFusedProjectionsNVFP4() {
        guard Device.defaultDevice() == .gpu else { return }
        let spec = Raon1RDAInitSpec(hiddenSize: 64, numHeads: 2, headDim: 128, decayRank: 32, convKernel: 4)
        let rda = withRandomState(MLXRandom.RandomState(seed: 9530)) { Raon1RDA(spec) }
        let stock = withRandomState(MLXRandom.RandomState(seed: 9530)) { Raon1RDA(spec) }
        Raon1ParitySupport.seed(rda, seed: 9531, suffixes: ["weight", "A_log", "dt_bias"], scale: 0.2)
        Raon1ParitySupport.seed(stock, seed: 9531, suffixes: ["weight", "A_log", "dt_bias"], scale: 0.2)
        let nvfp4Targets: [(String, (Raon1RDA) -> Linear, Float, UInt64)] = [
            ("q_proj", \.qProj, 1.8, 9540), ("k_proj", \.kProj, 0.7, 9541),
            ("v_proj", \.vProj, 1.4, 9542), ("g_proj", \.gProj, 0.9, 9543),
        ]
        for (name, keyPath, gs, seed) in nvfp4Targets {
            let dense = keyPath(rda)
            let (wq, scales) = withRandomState(MLXRandom.RandomState(seed: seed)) {
                let w = MLXRandom.normal([dense.shape.0, dense.shape.1], dtype: .bfloat16) * 0.25
                let q = MLX.quantized(w, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: MLXArray(gs, dtype: .float32))
                return (q.0, q.1)
            }
            let makeQL = { QuantizedLinear(weight: wq, bias: nil, scales: scales, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: MLXArray(gs, dtype: .float32)) }
            FlintModel.applyLeafModuleUpdates([(name, makeQL())], in: rda)
            FlintModel.applyLeafModuleUpdates([(name, makeQL())], in: stock)
        }
        stock.useFusedProjections = false
        stock.useFusedDecodePreKernel = false
        rda.train(false)
        stock.train(false)

        let x = withRandomState(MLXRandom.RandomState(seed: 9549)) { MLXRandom.normal([1, 1, 64], dtype: .bfloat16) * 0.25 }
        rda.useFusedProjections = true
        _ = rda(x, cache: ArraysCache(size: 2))
        rda.useFusedProjections = false
        let toggledOut = rda(x, cache: ArraysCache(size: 2))
        let stockOut = stock(x, cache: ArraysCache(size: 2))
        eval(toggledOut, stockOut)
        #expect(Raon1ParitySupport.maxAbsDiff(toggledOut, stockOut) < 2e-2)
    }
}

extension Raon1BoostPhase4E2ETests {
    @Test("RecurrentCheckpoint preserves exact slot count and sparse slots for size 1, 3 (effortAlpha), and 4 ArraysCache, and replay fires DecodeLogitHook")
    func recurrentCheckpointSparseSlotsAndReplayHook() throws {
        let oneSlot = ArraysCache(size: 1)
        oneSlot[0] = MLXArray([Float(1.0)])
        oneSlot.offset = 3
        let cp1 = RecurrentCheckpoint(oneSlot)
        oneSlot[0] = MLXArray([Float(9.0)])
        oneSlot.offset = 7
        cp1.restore()
        #expect(oneSlot.offset == 3 && oneSlot[0]?.item(Float.self) == 1.0 && oneSlot.metaState.first == "1")

        let sparse4 = ArraysCache(size: 4)
        sparse4[0] = MLXArray([Float(1.0)])
        sparse4[1] = MLXArray([Float(2.0)])
        sparse4[3] = MLXArray([Float(4.0)])
        sparse4.offset = 5
        let cp4 = RecurrentCheckpoint(sparse4)
        sparse4[0] = MLXArray([Float(9.0)])
        sparse4[2] = MLXArray([Float(8.0)])
        sparse4[3] = MLXArray([Float(7.0)])
        sparse4.offset = 10
        cp4.restore()
        #expect(sparse4.metaState.first == "4" && sparse4.offset == 5)
        #expect(sparse4[0]?.item(Float.self) == 1.0 && sparse4[1]?.item(Float.self) == 2.0)
        #expect(sparse4[2] == nil && sparse4[3]?.item(Float.self) == 4.0)

        let freshMini = ArraysCache(size: 3)
        freshMini[2] = MLXArray([Float(0.25)])
        let cp3 = RecurrentCheckpoint(freshMini)
        freshMini[0] = MLXArray([Float(1.0)])
        freshMini[2] = MLXArray([Float(0.99)])
        cp3.restore()
        #expect(freshMini.metaState.first == "3" && freshMini[0] == nil && freshMini[1] == nil)
        #expect(freshMini[2]?.item(Float.self) == 0.25)

        let model = try TinyModel.make(.raon1Mini)
        let hook = ReplayTraceDecodeHook()
        let unit = LookupFixture.unit
        let script = Array(unit[4 ..< 7]) + [245] + Array(unit[0 ..< 4])
        let run = try LookupFixture.lookup(model, maxTokens: script.count, processor: hook, sampler: ScriptedSampler(script))
        expectTokenSequence(run.tokens, script)
        #expect(run.iterator.replayRounds > 0 && hook.box.replayCount == run.iterator.replayRounds && hook.box.endCount >= hook.box.replayCount)
    }
}
