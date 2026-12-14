import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("MACaQ MLX audit: fused Metal flip kernel parity, scale invariance, and NaN safety", .serialized)
struct MACaQFlipKernelAuditTests {
    private static func makeSyntheticFrame(
        rows: Int,
        cols: Int,
        seed: UInt64
    ) -> (weight: MLXArray, hessian: MLXArray) {
        let w = MLXRandom.normal([rows, cols], scale: 0.4, key: MLXRandom.key(seed)).asType(.float32)
        let x = MLXRandom.normal([max(64, cols * 2), cols], key: MLXRandom.key(seed + 1)).asType(.float32)
            * MLXRandom.uniform(low: 0.25, high: 3.5, [1, cols], key: MLXRandom.key(seed + 2))
        let rawH = matmul(x.T, x) * (Float(1.0) / Float(x.dim(0)))
        return MACaQMath.transformFrame(weight: w, hessian: rawH, preScale: nil, blockSize: nil, ridge: 0.5)
    }

    @Test("Fused Metal MACaQFlipKernel produces bit-identical codes and sweep counts to pure-MLX reference across MXFP4, affine 2/3/4-bit, NF4, and non-256 widths")
    func fusedMetalFlipMatchesReferenceBitIdentically() {
        for (idx, shape) in [(17, 96), (5, 384)].enumerated() {
            let frame = Self.makeSyntheticFrame(rows: shape.0, cols: shape.1, seed: UInt64(9001 + idx * 17))
            let optsMetal = MACaQFlipOptions(maxIterations: 40, rtol: 1e-4, recomputeEvery: 16, useMetalKernel: true)
            let optsRef = MACaQFlipOptions(maxIterations: 40, rtol: 1e-4, recomputeEvery: 16, useMetalKernel: false)

            let scr = MACaQMath.screenMXFP4Exponents(weight: frame.weight, hessianDiag: diagonal(frame.hessian))
            var mxMetal = MACaQGridState(
                codes: scr.sidx, scaleElem: scr.scaleElem, biasElem: nil,
                levelTable: MLXArray(MACaQMath.mxfp4SignedLevels), maxLevel: 14)
            var mxRef = mxMetal
            let resMxM = MACaQMath.flipRefine(state: &mxMetal, targetWeight: frame.weight, hessian: frame.hessian, options: optsMetal)
            let resMxR = MACaQMath.flipRefine(state: &mxRef, targetWeight: frame.weight, hessian: frame.hessian, options: optsRef)
            eval(mxMetal.codes, mxRef.codes)
            #expect(mxMetal.codes.asArray(Int32.self) == mxRef.codes.asArray(Int32.self))
            #expect(resMxM.flips == resMxR.flips && resMxM.sweeps == resMxR.sweeps)
            #expect(resMxM.lossAfter <= resMxM.lossBefore)

            for bits in [2, 3, 4] {
                let (wq, sc, bi) = MLX.quantized(frame.weight, groupSize: 32, bits: bits, mode: .affine)
                let spec = PVCodeGrid.Spec(groupSize: 32, bits: bits, mode: .affine)
                var affMetal = MACaQMath.makeGridState(packedWeight: wq, scales: sc, biases: bi, spec: spec).state
                var affRef = affMetal
                let resM = MACaQMath.flipRefine(state: &affMetal, targetWeight: frame.weight, hessian: frame.hessian, options: optsMetal)
                let resR = MACaQMath.flipRefine(state: &affRef, targetWeight: frame.weight, hessian: frame.hessian, options: optsRef)
                eval(affMetal.codes, affRef.codes)
                #expect(affMetal.codes.asArray(Int32.self) == affRef.codes.asArray(Int32.self))
                #expect(resM.flips == resR.flips && resM.lossAfter <= resM.lossBefore)
            }

            let (nfW, nfS) = NF4Metal.quantized(frame.weight, groupSize: 32)
            var nfMetal = MACaQMath.makeGridState(
                packedWeight: nfW, scales: nfS, biases: nil, spec: PVCodeGrid.Spec(nf4GroupSize: 32)).state
            var nfRef = nfMetal
            let resNfM = MACaQMath.flipRefine(state: &nfMetal, targetWeight: frame.weight, hessian: frame.hessian, options: optsMetal)
            let resNfR = MACaQMath.flipRefine(state: &nfRef, targetWeight: frame.weight, hessian: frame.hessian, options: optsRef)
            eval(nfMetal.codes, nfRef.codes)
            #expect(nfMetal.codes.asArray(Int32.self) == nfRef.codes.asArray(Int32.self))
            #expect(resNfM.flips == resNfR.flips && resNfM.lossAfter <= resNfM.lossBefore)
        }
    }

    @Test("Scale-invariant flip acceptance yields identical codes across 1e12 Hessian rescaling and CPU fallback matches GPU")
    func flipRefineScaleInvariantAndCPUFallbackMatches() {
        let frame = Self.makeSyntheticFrame(rows: 12, cols: 64, seed: 9101)
        let scr = MACaQMath.screenMXFP4Exponents(weight: frame.weight, hessianDiag: diagonal(frame.hessian))
        let baseState = MACaQGridState(
            codes: scr.sidx, scaleElem: scr.scaleElem, biasElem: nil,
            levelTable: MLXArray(MACaQMath.mxfp4SignedLevels), maxLevel: 14)
        let opts = MACaQFlipOptions(maxIterations: 32, rtol: 1e-4, recomputeEvery: 8, useMetalKernel: true)

        var stateLo = baseState
        var stateHi = baseState
        _ = MACaQMath.flipRefine(state: &stateLo, targetWeight: frame.weight, hessian: frame.hessian * Float(1e-6), options: opts)
        _ = MACaQMath.flipRefine(state: &stateHi, targetWeight: frame.weight, hessian: frame.hessian * Float(1e6), options: opts)
        eval(stateLo.codes, stateHi.codes)
        #expect(stateLo.codes.asArray(Int32.self) == stateHi.codes.asArray(Int32.self))

        var stateCPU = baseState
        let cpuRes = Device.withDefaultDevice(.cpu) {
            MACaQMath.flipRefine(state: &stateCPU, targetWeight: frame.weight, hessian: frame.hessian, options: opts)
        }
        var stateGPU = baseState
        let gpuRes = MACaQMath.flipRefine(state: &stateGPU, targetWeight: frame.weight, hessian: frame.hessian, options: opts)
        eval(stateCPU.codes, stateGPU.codes)
        #expect(stateCPU.codes.asArray(Int32.self) == stateGPU.codes.asArray(Int32.self))
        #expect(cpuRes.flips == gpuRes.flips)
    }

    @Test("Fused Metal MACaQFlipKernel safely rejects NaN/Inf gradients without out-of-bounds access or mutation")
    func fusedMetalFlipSafeOnNaNAndInf() {
        let rows = 4
        let cols = 64
        let q = MLXArray.full([rows, cols], values: MLXArray(Int32(7)))
        let se = MLXArray.ones([rows, cols], dtype: .float32)
        let g = MLXArray.full([rows, cols], values: MLXArray(Float.nan))
        let hf = eye(cols, dtype: .float32)
        let hd = diagonal(hf)
        let ctx = MACaQFlipKernel.StepContext(
            hDiag: hd, hessian: hf, levelTable: MLXArray(MACaQMath.mxfp4SignedLevels),
            maxLevel: 14, rtol: 1e-4)
        let out = MACaQFlipKernel.step(q: q, g: g, scaleElem: se, context: ctx)
        eval(out.q, out.g, out.improving)
        #expect(out.q.asArray(Int32.self) == Array(repeating: Int32(7), count: rows * cols))
        #expect(!out.improving.asArray(Bool.self).contains(true))
    }
}

@Suite("MACaQ MLX audit: E2M1 round-half-to-even, activation-mode fallback, extreme E8M0, and MXFP4 guard", .serialized)
struct MACaQMLXNumericsAndFallbackTests {

    @Test("MACaQMath.mxfp4RTNSignedIndex matches IEEE/OCP/MLX round-half-to-even at all 7 E2M1 midpoints")
    func mxfp4RoundHalfToEvenMatchesMLXQuantize() {
        var block = [Float](repeating: 0, count: 32)
        let midpoints: [Float] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0]
        let expected: [Float] = [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 0.0, -1.0, -1.0, -2.0, -2.0, -4.0, -4.0]
        for (i, val) in midpoints.enumerated() { block[i] = val }
        block[31] = 4.0
        let w = MLXArray(block, [1, 32])
        let rtn = MACaQMath.mxfp4RTNSignedIndex(weight: w, exponentOffset: 0)
        let packed = MACaQMath.packMXFP4(sidx: rtn.sidx, e8m0: rtn.e8m0)
        let deq = MLX.dequantized(
            packed.weight, scales: packed.scales, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4, dtype: .float32)
        let (mlxW, mlxS, _) = MLX.quantized(w, groupSize: 32, bits: 4, mode: .mxfp4)
        let mlxDeq = MLX.dequantized(
            mlxW, scales: mlxS, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4, dtype: .float32)
        eval(deq, mlxDeq)
        let got = deq.asArray(Float.self)
        for i in 0 ..< expected.count {
            #expect(got[i] == expected[i])
        }
        #expect(got == mlxDeq.asArray(Float.self))
    }

    @Test("MACaQQuantizedLinear preserves w4a4 and w4a8 activation quantization when hadamardBlock is 128 or device is CPU")
    func quantizedLinearPreservesActivationModeOnFallback() {
        let cols = 128
        let outs = 8
        let wDense = MLXRandom.normal([outs, cols], scale: 0.2, key: MLXRandom.key(9201)).asType(.float32)
        let pre = MLXRandom.uniform(low: 0.6, high: 1.4, [cols], key: MLXRandom.key(9202)).asType(.float32)
        let bias = MLXRandom.normal([outs], scale: 0.05, key: MLXRandom.key(9203)).asType(.float32)
        let (wq, sc, bi) = MLX.quantized(wDense, groupSize: 32, bits: 4, mode: .affine)
        let x = MLXRandom.normal([3, cols], scale: 1.5, key: MLXRandom.key(9204)).asType(.float32)

        let spec128 = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 128)
        let fp16Layer = MACaQQuantizedLinear(
            packed: MACaQPackedWeights(weight: wq, scales: sc, biases: bi),
            bias: bias, preScale: pre, spec: spec128, activationMode: .fp16)
        fp16Layer.train(false)
        let outFP16 = fp16Layer(x)

        for mode in [MACaQActivationMode.w4a4, .w4a8] {
            let layer = MACaQQuantizedLinear(
                packed: MACaQPackedWeights(weight: wq, scales: sc, biases: bi),
                bias: bias, preScale: pre, spec: spec128, activationMode: mode)
            layer.train(false)
            let inputs = MACaQFusedLinearInputs(
                packed: MACaQPackedWeights(weight: wq, scales: sc, biases: bi),
                preScale: pre, spec: spec128, bias: bias, activationMode: mode)
            let got = layer(x)
            let ref = MACaQFusedMatmul.linear(x, inputs: inputs)
            let diffRef = abs(got - ref).max()
            let diffFP16 = abs(got - outFP16).max()
            eval(diffRef, diffFP16)
            #expect(diffRef.item(Float.self) < 1e-5)
            #expect(diffFP16.item(Float.self) > 1e-4)
        }

        let spec32 = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
        let cpuLayer = MACaQQuantizedLinear(
            packed: MACaQPackedWeights(weight: wq, scales: sc, biases: bi),
            bias: bias, preScale: pre, spec: spec32, activationMode: .w4a4)
        cpuLayer.train(false)
        let (cpuGot, cpuRef) = Device.withDefaultDevice(.cpu) {
            let g = cpuLayer(x)
            let r = MACaQFusedMatmul.linear(
                x, inputs: MACaQFusedLinearInputs(
                    packed: MACaQPackedWeights(weight: wq, scales: sc, biases: bi),
                    preScale: pre, spec: spec32, bias: bias, activationMode: .w4a4))
            eval(g, r)
            return (g, r)
        }
        #expect(abs(cpuGot - cpuRef).max().item(Float.self) < 1e-5)
    }

    @Test("MACaQFusedMatmul w4a4 handles extreme high and subnormal E8M0 scales without precision loss vs CPU")
    func fusedMatmulW4A4ExtremeExponentMatchesCPU() {
        let cols = 32
        let outs = 4
        for (idx, amp) in [Float(1.0e34), Float(1.0e-37)].enumerated() {
            let wScale: Float = idx == 0 ? 1e-4 : 1e20
            let wDense = MLXRandom.normal([outs, cols], scale: wScale, key: MLXRandom.key(UInt64(9301 + idx))).asType(.float32)
            let (wq, sc, bi) = MLX.quantized(wDense, groupSize: 32, bits: 4, mode: .affine)
            let pre = MLXArray.ones([cols], dtype: .float32)
            let spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
            let inputs = MACaQFusedLinearInputs(
                packed: MACaQPackedWeights(weight: wq, scales: sc, biases: bi),
                preScale: pre, spec: spec, activationMode: .w4a4)
            var xVals = [Float](repeating: 0, count: cols)
            xVals[0] = amp
            xVals[1] = -amp
            let x = MLXArray(xVals, [1, cols])
            let gpu = MACaQFusedMatmul.linear(x, inputs: inputs)
            eval(gpu)
            let cpu = Device.withDefaultDevice(.cpu) {
                let out = MACaQFusedMatmul.linear(x, inputs: inputs)
                eval(out)
                return out
            }
            let maxRef = abs(cpu).max().item(Float.self)
            let maxGpu = abs(gpu).max().item(Float.self)
            let relErr = abs(gpu - cpu).max().item(Float.self) / max(maxRef, 1e-30)
            #expect(maxRef > 0, "idx=\(idx) amp=\(amp) maxRef=\(maxRef) maxGpu=\(maxGpu)")
            #expect(relErr < 1e-4, "idx=\(idx) amp=\(amp) maxRef=\(maxRef) maxGpu=\(maxGpu) relErr=\(relErr)")
        }
    }

    @Test("MACaQRefiner MXFP4 quantization on TinyModel.qwen35 and TinyModel.qwen3Moe keeps finite weights and reduces Hessian loss")
    func mxfp4ConversionRegressionGuardOnTinyModels() throws {
        for family in [TinyModel.Family.qwen35, .qwen3Moe] {
            let model = try TinyModel.make(family)
            let batches: [[Int32]] = [(0 ..< 24).map { Int32(($0 * 13 + 7) % 180) }]
            var cfg = MACaQConfig()
            cfg.hadamardBlock = 32
            cfg.maxFlipIterations = 16
            let (summary, manifest) = try MACaQRefiner.quantizeModel(
                model, targetMode: .mxfp4, calibrationTokenBatches: batches, config: cfg)
            #expect(summary.refinedLayers > 0 && manifest.count == summary.refinedLayers)
            #expect(summary.meanLossRatio.isFinite && summary.meanLossRatio <= 1.0001)
            let logits = model(LMInput.Text(tokens: MLXArray([Int32(3), 11, 29])[.newAxis]), cache: nil, state: nil).logits
            eval(logits)
            let allFinite = logits.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
            #expect(allFinite)
        }
    }
}
