import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4 Fused Primitives & MoE Router Parity", .serialized)
struct Qwen4FusedPrimitivesTests {
    @Test("Fused Qwen4RMSNorm matches float32 reference across grouped and ungrouped dtypes")
    func qwen4RMSNormFusedMatchesReference() throws {
        let cases: [([Int], Int, Int?)] = [
            ([1, 1, 2048], 2048, nil),
            ([1, 8, 128], 128, nil),
            ([1, 3, 256], 256, 64),
            ([2, 1, 8192], 8192, 2048),
        ]
        for (shape, dims, groupSize) in cases {
            for dtype in [DType.float32, .float16, .bfloat16] {
                let norm = Qwen4RMSNorm(dimensions: dims, groupSize: groupSize, eps: 1e-6)
                let w = MLXRandom.normal([dims], scale: 0.25, key: MLXRandom.key(UInt64(dims + (groupSize ?? 0)))).asType(dtype)
                try norm.update(parameters: ModuleParameters.unflattened(["weight": w]), verify: [.all])
                let x = MLXRandom.normal(shape, scale: 1.5, key: MLXRandom.key(UInt64(shape.reduce(1, *) + dims))).asType(dtype)
                let got = norm(x).asType(.float32)
                let ref = norm.referenceForward(x).asType(.float32)
                eval(got, ref)
                let tol: Float = dtype == .float32 ? 1e-5 : (dtype == .float16 ? 5e-3 : 4e-2)
                let diff = abs(got - ref).max().item(Float.self)
                #expect(diff <= tol, "RMSNorm diff=\(diff) shape=\(shape) dtype=\(dtype)")
            }
        }
    }

    @Test("TinyModel.qwen4Moe MACaQ 3-bit MoE decode keeps prefill greedy parity through fused kernels")
    func qwen4MoeMACaQFusedParity() throws {
        let model = try TinyModel.make(.qwen4Moe)
        let batches: [[Int32]] = [
            (0 ..< 16).map { Int32(($0 * 5 + 1) % 200) },
            (0 ..< 16).map { Int32(($0 * 9 + 7) % 200) },
        ]
        var cfg = MACaQConfig()
        cfg.hadamardBlock = 32
        cfg.maxFlipIterations = 4
        _ = try MACaQRefiner.quantizeModel(
            model, targetMode: .affine(bits: 3, groupSize: 32),
            calibrationTokenBatches: batches, config: cfg)
        let prompt: [Int32] = [3, 14, 27, 8, 55, 19, 42]
        let prefillOut = model(LMInput.Text(tokens: MLXArray(prompt)[.newAxis]), cache: nil, state: nil)
        let cache = try model.newCache(parameters: nil)
        var state: LMOutput.State?
        var stepLogits = MLXArray.zeros([1])
        for tok in prompt {
            let out = model(LMInput.Text(tokens: MLXArray([tok])[.newAxis]), cache: cache, state: state)
            state = out.state
            stepLogits = out.logits[0, -1]
        }
        let prefillLast = prefillOut.logits[0, -1]
        let tokPrefill = argMax(prefillLast, axis: -1)
        let tokStep = argMax(stepLogits, axis: -1)
        let maxLogitDiff = abs(prefillLast.asType(.float32) - stepLogits.asType(.float32)).max()
        eval(tokPrefill, tokStep, maxLogitDiff)
        #expect(tokPrefill.item(Int32.self) == tokStep.item(Int32.self))
        #expect(maxLogitDiff.item(Float.self) < 8e-2)
    }
}

@Suite("Qwen4 Fused HC, PLE, MoE, and Conv1d Kernels", .serialized)
struct Qwen4FusedOperatorTests {
    @Test("Qwen4 fused primitive kernels match float32 references across dtypes")
    func qwen4FusedPrimitiveKernelsMatchReferences() throws {
        for dtype in [DType.float32, .float16, .bfloat16] {
            let tol: Float = dtype == .float32 ? 1e-5 : (dtype == .float16 ? 5e-3 : 4e-2)
            let gatedNorm = Qwen4RMSNormGated(dimensions: 256, eps: 1e-6, activation: "silu")
            let gw = MLXRandom.uniform(low: 0.5, high: 1.5, [256], key: MLXRandom.key(71)).asType(dtype)
            try gatedNorm.update(parameters: ModuleParameters.unflattened(["weight": gw]), verify: [.all])
            let gx = MLXRandom.normal([1, 2, 256], scale: 1.2, key: MLXRandom.key(72)).asType(dtype)
            let gate = MLXRandom.normal([1, 2, 256], scale: 1.2, key: MLXRandom.key(73)).asType(dtype)
            let gGot = gatedNorm(gx, gate: gate).asType(.float32)
            let gRef = gatedNorm.referenceForward(gx, gate: gate).asType(.float32)
            eval(gGot, gRef)
            #expect(abs(gGot - gRef).max().item(Float.self) <= tol)

            let upRaw = MLXRandom.normal([1, 2, 4 * 128], key: MLXRandom.key(74)).asType(dtype)
            let normed = MLXRandom.normal([1, 2, 4 * 128], key: MLXRandom.key(75)).asType(dtype)
            let mixGot = try #require(Qwen4FusedOps.hcMixReduceGPU(upRaw: upRaw, normed: normed, hcCount: 4, hiddenSize: 128)).asType(.float32)
            let mixRef = (sigmoid(upRaw).reshaped(1, 2, 4, 128) * normed.reshaped(1, 2, 4, 128)).mean(axis: -2).asType(.float32)
            eval(mixGot, mixRef)
            #expect(abs(mixGot - mixRef).max().item(Float.self) <= tol)

            let inj = MLXRandom.uniform(low: 0.1, high: 1.9, [1, 2, 4], key: MLXRandom.key(76)).asType(dtype)
            let sub = MLXRandom.normal([1, 2, 128], key: MLXRandom.key(77)).asType(dtype)
            let combGot = try #require(Qwen4FusedOps.hcCombineGPU(hyperInput: normed, sublayerOutput: sub, injectionWeights: inj)).asType(.float32)
            let combRef = (normed + (sub.expandedDimensions(axis: -2) * inj.expandedDimensions(axis: -1)).reshaped(1, 2, 4 * 128)).asType(.float32)
            eval(combGot, combRef)
            #expect(abs(combGot - combRef).max().item(Float.self) <= tol)

            let pKey = MLXRandom.normal([1, 2, 4, 128], key: MLXRandom.key(78)).asType(dtype)
            let pQuery = MLXRandom.normal([1, 2, 4, 128], key: MLXRandom.key(79)).asType(dtype)
            let pVal = MLXRandom.normal([1, 2, 128], key: MLXRandom.key(80)).asType(dtype)
            let pleGot = try #require(Qwen4FusedOps.pleGateGPU(key: pKey, query: pQuery, value: pVal, hcCount: 4, hiddenSize: 128)).asType(.float32)
            let invSqrt = Float(1.0 / Double(128).squareRoot())
            let rawG = (pKey.asType(.float32) * pQuery.asType(.float32)).sum(axis: -1, keepDims: true) * invSqrt
            let signedG = sqrt(maximum(abs(rawG), Float(1e-6))) * sign(rawG)
            let pleRef = (sigmoid(signedG) * pVal.asType(.float32).expandedDimensions(axis: -2)).asType(dtype).reshaped(1, 2, 512).asType(.float32)
            eval(pleGot, pleRef)
            #expect(abs(pleGot - pleRef).max().item(Float.self) <= tol)

            let addSiluGot = try #require(Qwen4FusedOps.addSiluGPU(normed, upRaw)).asType(.float32)
            let addSiluRef = (normed + silu(upRaw)).asType(.float32)
            eval(addSiluGot, addSiluRef)
            #expect(abs(addSiluGot - addSiluRef).max().item(Float.self) <= tol)

            let l2In = MLXRandom.normal([1, 2, 8, 128], key: MLXRandom.key(81)).asType(dtype)
            let l2Scale = Float(1.0 / Double(128).squareRoot())
            let l2Got = try #require(Qwen4FusedOps.l2NormScaledGPU(l2In, scale: l2Scale, outDType: dtype)).asType(.float32)
            let fp = l2In.asType(.float32)
            let l2Ref = ((fp * rsqrt((fp * fp).sum(axis: -1, keepDims: true) + 1e-6)) * l2Scale).asType(dtype).asType(.float32)
            eval(l2Got, l2Ref)
            #expect(abs(l2Got - l2Ref).max().item(Float.self) <= tol)
        }

        let logits = MLXRandom.normal([1, 256], scale: 2.0, key: MLXRandom.key(82)).asType(.bfloat16)
        let fused = FusedMoERouterKernel.route(logits, k: 8, normTopkProb: true, softmaxBeforeTopK: true, weightDType: .float32)
        let ref = LatentMoEReduction.routeSoftmax(logits: logits, topK: 8, normTopkProb: true)
        eval(fused.indices, fused.weights, ref.indices, ref.weights)
        #expect(fused.indices.asArray(Int32.self) == ref.indices.asArray(Int32.self))
        #expect(abs(fused.weights - ref.weights).max().item(Float.self) < 1e-4)
    }

    @Test("Qwen4 extra fused kernels (siluScale, scaledTwoSigmoid, moeReduceAddShared, depthwiseConv1dStep) match references")
    func qwen4ExtraFusedKernelsMatchReferences() throws {
        for dtype in [DType.float32, .float16, .bfloat16] {
            let tol: Float = dtype == .float32 ? 1e-5 : (dtype == .float16 ? 5e-3 : 4e-2)
            let x = MLXRandom.normal([1, 2, 64], scale: 1.5, key: MLXRandom.key(201)).asType(dtype)
            let ssGot = try #require(Qwen4FusedOps.siluScaleGPU(x, scale: 0.25)).asType(.float32)
            let ssRef = silu(x * Float(0.25)).asType(.float32)
            eval(ssGot, ssRef)
            #expect(abs(ssGot - ssRef).max().item(Float.self) <= tol)

            let sigGot = try #require(Qwen4FusedOps.scaledTwoSigmoidGPU(x, scale: 0.25)).asType(.float32)
            let sigRef = (2.0 * sigmoid(x * Float(0.25))).asType(.float32)
            eval(sigGot, sigRef)
            #expect(abs(sigGot - sigRef).max().item(Float.self) <= tol)

            let expOut = MLXRandom.normal([1, 1, 8, 128], scale: 0.2, key: MLXRandom.key(202)).asType(dtype)
            let wts = softmax(MLXRandom.normal([1, 1, 8], key: MLXRandom.key(203)), axis: -1)
            let shOut = MLXRandom.normal([1, 1, 128], scale: 0.2, key: MLXRandom.key(204)).asType(dtype)
            let shGate = MLXRandom.normal([1, 1, 1], scale: 0.5, key: MLXRandom.key(205)).asType(dtype)
            let moeGot = try #require(Qwen4FusedOps.moeReduceAddSharedGPU(expertOut: expOut, weights: wts, sharedOut: shOut, sharedGate: shGate)).asType(.float32)
            let moeBase = (expOut.asType(.float32) * wts.expandedDimensions(axis: -1)).sum(axis: -2).asType(dtype)
            let moeRef = (moeBase + sigmoid(shGate.asType(.float32)).asType(dtype) * shOut).asType(.float32)
            eval(moeGot, moeRef)
            #expect(abs(moeGot - moeRef).max().item(Float.self) <= tol)

            for dilation in [1, 3] {
                let ks = 4
                let stateLen = (ks - 1) * dilation
                let conv = Conv1d(inputChannels: 64, outputChannels: 64, kernelSize: ks, stride: 1, padding: 0, dilation: dilation, groups: 64, bias: false)
                let prior = MLXRandom.normal([1, stateLen, 64], scale: 0.3, key: MLXRandom.key(UInt64(210 + dilation))).asType(dtype)
                let cur = MLXRandom.normal([1, 1, 64], scale: 0.3, key: MLXRandom.key(UInt64(220 + dilation))).asType(dtype)
                let cw = conv.weight.asType(dtype)
                try conv.update(parameters: ModuleParameters.unflattened(["weight": cw]), verify: [.all])
                let stepGot = try #require(Qwen4FusedOps.depthwiseConv1dStepGPU(
                    prior: prior, stepInput: cur, weight: cw, kernelSize: ks, dilation: dilation, applySilu: dilation == 1))
                let combined = concatenated([prior, cur], axis: 1)
                let refState = contiguous(combined[0..., (combined.dim(1) - stateLen)..., 0...])
                let convRaw = conv(combined)
                let refOut = (dilation == 1 ? silu(convRaw) : convRaw).asType(.float32)
                eval(stepGot.out, stepGot.nextState, refOut, refState)
                #expect(abs(stepGot.out.asType(.float32) - refOut).max().item(Float.self) <= tol)
                #expect(abs(stepGot.nextState.asType(.float32) - refState.asType(.float32)).max().item(Float.self) == 0)
            }
        }
    }
}
