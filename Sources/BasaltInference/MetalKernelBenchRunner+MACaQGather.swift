import BasaltCore
import Foundation
import MLX

// Qwen4-35B-A3B routed-expert decode shapes (MACaQ 3-bit affine, g=64, WHT-64,
// per-expert pre_scale): gate/up K=2048->N=512, down K=512->N=2048, E=256, top-8.
//
// Compares the current production 2-pass expert projection
// (switchBlockHadamard + MLX.gatherQuantizedMM) against the single-kernel
// MACaQFusedMatmul.gather (WHT + dequant + QMM in one launch), which today is
// only exercised by unit tests.
extension MetalKernelBenchRunner {
    static func benchMACaQExpertGather(
        profile: MetalKernelBenchProfile, spec: TimingSpec
    ) -> [MetalKernelBenchRow] {
        let experts = profile == .production ? 256 : 16
        let topK = profile == .production ? 8 : 4
        let shapes: [(label: String, k: Int, n: Int)] = profile == .production
            ? [("gateup", 2048, 512), ("down", 512, 2048)]
            : [("gateup", 512, 256), ("down", 256, 512)]
        var rows: [MetalKernelBenchRow] = []
        for shape in shapes {
            rows.append(
                contentsOf: benchMACaQExpertGatherShape(
                    label: shape.label, experts: experts, topK: topK, k: shape.k, n: shape.n, spec: spec))
            Memory.clearCache()
        }
        return rows
    }

    // Dense MACaQ linear decode shapes (Qwen4 dense linears: K=2048 hidden).
    // Compares the fused MACaQFusedMatmul.linear (what production dispatches
    // at M=1) against the two-pass fallback (blockHadamard + quantizedMM).
    // The M sweep at N=2048 locates the tiling-utilization crossover
    // (rowsPerThreadgroup = 4).
    static func benchMACaQDenseLinear(
        profile: MetalKernelBenchProfile, spec: TimingSpec
    ) -> [MetalKernelBenchRow] {
        let k = profile == .production ? 2048 : 512
        var rows: [MetalKernelBenchRow] = []
        if profile == .production {
            for (n, m) in [(512, 1), (2048, 1), (4096, 1), (2048, 2), (2048, 4), (2048, 8)] {
                rows.append(contentsOf: benchMACaQDenseLinearShape(nOut: n, k: k, m: m, spec: spec))
                Memory.clearCache()
            }
        } else {
            rows.append(contentsOf: benchMACaQDenseLinearShape(nOut: 256, k: k, m: 1, spec: spec))
            Memory.clearCache()
        }
        return rows
    }

    // Qwen4-35B-A3B's ACTUAL dense linear shape mix (extracted from the MACaQ
    // pack config: all 424 dense linears, 4-bit affine g=64, WHT-64). Benchmarks
    // the production two-pass path at M=1 per distinct shape so per-token matmul
    // time can be predicted as sum(medianMs * countPerToken).
    static func benchMACaQDenseEngineMix(
        profile: MetalKernelBenchProfile, spec: TimingSpec
    ) -> [MetalKernelBenchRow] {
        // (k, n) — counts live in the report; every shape runs once per token.
        let production: [(k: Int, n: Int)] = [
            (2048, 512), (8192, 256), (256, 8192), (2048, 8192), (4096, 2048),
            (512, 2048), (2048, 4096), (2048, 640), (2048, 2048),
        ]
        let quick: [(k: Int, n: Int)] = [(2048, 512), (8192, 256), (256, 8192)]
        var rows: [MetalKernelBenchRow] = []
        for shape in profile == .production ? production : quick {
            rows.append(
                contentsOf: benchMACaQDenseLinearShape(
                    nOut: shape.n, k: shape.k, m: 1, bits: 4, spec: spec))
            Memory.clearCache()
        }
        return rows
    }
}

private extension MetalKernelBenchRunner {
    static func benchMACaQDenseLinearShape(
        nOut: Int, k: Int, m: Int, bits: Int = 3, spec: TimingSpec
    ) -> [MetalKernelBenchRow] {
        let groupSize = 64
        let blockSize = 64
        let rng = MLXRandom.RandomState(seed: 1900)
        let wDense = (MLXRandom.normal([nOut, k], dtype: .float32, key: rng) * 0.05)
        let pre = MLXRandom.uniform(low: 0.7, high: 1.3, [k], dtype: .float32, key: rng).asType(.bfloat16)
        // Mirror the MACaQ pack transform: weight rotated by WHT after pre-scale division.
        let wRot = MACaQMath.rotateBlocks(wDense / pre.asType(.float32).reshaped(1, k), blockSize: blockSize)
        let (wq, ws, wb) = MLX.quantized(wRot, groupSize: groupSize, bits: bits, mode: .affine)
        let x = MLXRandom.normal([m, k], key: rng).asType(.bfloat16)
        eval(x, wq, ws, pre)

        let macaqSpec = MACaQLayerSpec(bits: bits, groupSize: groupSize, mode: .affine, hadamardBlock: blockSize)
        let inputs = MACaQFusedLinearInputs(
            packed: MACaQPackedWeights(weight: wq, scales: ws, biases: wb), preScale: pre, spec: macaqSpec)
        let fusedSupported = MACaQFusedMatmul.supportsLinear(x, inputs: inputs)

        // Production path: fused single-kernel linear.
        let fused = { MACaQFusedMatmul.linear(x, inputs: inputs) }
        // Two-pass fallback (same math as MACaQFusedMatmul.linearFallback).
        let fallback = {
            let rotated = MACaQFusedKernels.blockHadamard(x, scaleVector: pre, blockSize: blockSize, isInverse: false)
            return MLX.quantizedMM(
                rotated.asType(.float32), wq, scales: ws.asType(.float32), biases: wb?.asType(.float32),
                transpose: true, groupSize: groupSize, bits: bits, mode: .affine).asType(x.dtype)
        }

        let gotFused = fused().asType(.float32)
        let gotFallback = fallback().asType(.float32)
        eval(gotFused, gotFallback)
        let diff = relMaxDiff(gotFused, gotFallback)

        let timingFused = measureBatched(spec: spec) {
            eval((0 ..< spec.callsPerSample).map { _ in fused() })
        }
        let timingFallback = measureBatched(spec: spec) {
            eval((0 ..< spec.callsPerSample).map { _ in fallback() })
        }

        let activeBytes = Double(wq.nbytes + ws.nbytes + (wb?.nbytes ?? 0) + x.nbytes + pre.nbytes)
        let supported = Device.defaultDevice() == .gpu
        return [
            makeRow(
                name: "macaq_dense_k\(k)_n\(nOut)_b\(bits)_m\(m)_fused", family: "MACaQDenseLinear",
                shape: "M=\(m) K=\(k) N=\(nOut) \(bits)bit-affine-g64 fusedDispatch=\(fusedSupported)",
                timing: timingStats(timingFused, bytes: activeBytes),
                parity: ParityResult(maxDiff: diff, tolerance: 3e-2, passed: supported),
                gate: .reportOnly("candidate production dispatch")),
            makeRow(
                name: "macaq_dense_k\(k)_n\(nOut)_b\(bits)_m\(m)_2pass", family: "MACaQDenseLinear",
                shape: "M=\(m) K=\(k) N=\(nOut) \(bits)bit-affine-g64",
                timing: timingStats(timingFallback, bytes: activeBytes),
                parity: ParityResult(maxDiff: diff, tolerance: 3e-2, passed: supported),
                gate: .reportOnly("two-pass fallback baseline")),
        ]
    }

    static func benchMACaQExpertGatherShape(
        label: String, experts: Int, topK: Int, k: Int, n: Int, spec: TimingSpec
    ) -> [MetalKernelBenchRow] {
        let groupSize = 64
        let blockSize = 64
        let packedRowWords = (k * 3) / 32
        let groups = k / groupSize

        // Synthetic MACaQ tensors mirroring the Qwen4 pack layout.
        let weight = fullRandomUInt32(shape: [experts, n, packedRowWords], seed: 1800)
        let scales = MLXRandom.uniform(0.01 ..< 0.05, [experts, n, groups], key: MLXRandom.key(1801))
            .asType(.bfloat16)
        let biases = MLXRandom.uniform(low: -0.02, high: 0.02, [experts, n, groups], key: MLXRandom.key(1802))
            .asType(.bfloat16)
        let preScale = MLXRandom.uniform(0.7 ..< 1.3, [experts, k], key: MLXRandom.key(1803))
            .asType(.bfloat16)
        // Decode topology: one hidden row broadcast across topK expert assignments.
        let x = MLXRandom.normal([1, 1, k], key: MLXRandom.key(1804)).asType(.bfloat16)
        let picks = (0 ..< spec.callsPerSample).map { call in
            MLXArray((0 ..< topK).map { Int32(($0 * 37 + call * 11) % experts) })
        }
        eval([x, weight, scales, biases, preScale] + picks)

        var macaqSpec = MACaQLayerSpec(bits: 3, groupSize: groupSize, mode: .affine, hadamardBlock: blockSize)
        macaqSpec.perExpertPreScale = true
        let layer = MACaQSwitchLinear(
            geometry: MACaQSwitchGeometry(experts: experts, outputs: n, inputs: k),
            packed: MACaQPackedWeights(weight: weight, scales: scales, biases: biases),
            bias: nil, preScale: preScale, spec: macaqSpec)
        let fusedDispatch = MACaQFusedMatmul.supportsGather(x, indices: picks[0], switchLayer: layer, bias: nil)

        // Parity reference: dequantize picked experts, rotate x by pre_scale + WHT-64, matmul.
        let pickedIdx = picks[0].asType(.int32)
        let pickedHost = picks[0].asArray(Int32.self).map(Int.init)
        var deqList: [MLXArray] = []
        deqList.reserveCapacity(topK)
        for expert in pickedHost {
            deqList.append(
                MLX.dequantized(
                    weight[expert], scales: scales[expert].asType(.float32),
                    biases: biases[expert].asType(.float32),
                    groupSize: groupSize, bits: 3, mode: .affine, dtype: .float32))
        }
        let wDeq = stacked(deqList, axis: 0)  // [topK, n, k] rotated weights
        let xRow = x.reshaped(k).asType(.float32)
        let prePicked = preScale.take(pickedIdx, axis: 0).asType(.float32)  // [topK, k]
        let invSqrt = 1.0 / Float(blockSize).squareRoot()
        let xRot = hadamardTransform((xRow * prePicked).reshaped(-1, blockSize), scale: invSqrt).reshaped(topK, k)
        let ref = matmul(xRot.reshaped(topK, 1, k), wDeq.transposed(0, 2, 1)).reshaped(topK, 1, n)

        // Current production path: switchBlockHadamard + gatherQuantizedMM (two launches).
        let twoPass = { (idx: MLXArray) -> MLXArray in
            let rotated = MACaQFusedKernels.switchBlockHadamard(
                x, indices: idx, preScale: preScale, blockSize: blockSize, numExperts: experts)
            return MLX.gatherQuantizedMM(
                rotated, weight, scales: scales, biases: biases, rhsIndices: idx,
                transpose: true, groupSize: groupSize, bits: 3, mode: .affine)
        }
        // Candidate: single fused kernel (WHT + dequant + QMM, one launch).
        let fused = { (idx: MLXArray) -> MLXArray in
            MACaQFusedMatmul.gather(x, indices: idx, weight: weight, switchLayer: layer, bias: nil)
        }

        let gotTwo = twoPass(pickedIdx).asType(.float32)
        let gotFused = fused(pickedIdx).asType(.float32)
        eval(gotTwo, gotFused, ref)
        let diffTwo = relMaxDiff(gotTwo, ref)
        let diffFused = relMaxDiff(gotFused, ref)

        let timingTwo = measureBatched(spec: spec, callsPerSample: picks.count) {
            eval(picks.map { twoPass($0) })
        }
        let timingFused = measureBatched(spec: spec, callsPerSample: picks.count) {
            eval(picks.map { fused($0) })
        }

        let activeBytes = Double(
            topK * (n * packedRowWords * 4 + n * groups * 2 * 2) + topK * k * 2 + x.nbytes)
        let supported = Device.defaultDevice() == .gpu
        return [
            makeRow(
                name: "macaq_qwen4_\(label)_2pass", family: "MACaQExpertGather",
                shape: "E=\(experts) top\(topK) K=\(k) N=\(n) 3bit-affine-g64",
                timing: timingStats(timingTwo, bytes: activeBytes),
                parity: ParityResult(maxDiff: diffTwo, tolerance: 3e-2, passed: supported),
                gate: .reportOnly("2-pass production baseline")),
            makeRow(
                name: "macaq_qwen4_\(label)_fused", family: "MACaQExpertGather",
                shape: "E=\(experts) top\(topK) K=\(k) N=\(n) fusedDispatch=\(fusedDispatch)",
                timing: timingStats(timingFused, bytes: activeBytes),
                parity: ParityResult(maxDiff: diffFused, tolerance: 3e-2, passed: supported),
                gate: .reportOnly("candidate single-kernel dispatch")),
        ]
    }
}