import BasaltCore
import Foundation
import MLX

extension MetalKernelBenchRunner {
    static func runExtendedFamilies(
        profile: MetalKernelBenchProfile,
        denseN: Int,
        denseSpec: TimingSpec,
        matmulSpec: TimingSpec
    ) -> [MetalKernelBenchRow] {
        var rows: [MetalKernelBenchRow] = []
        rows.append(benchMACaQWHT(profile: profile, width: denseN, spec: denseSpec))
        Memory.clearCache()
        rows.append(contentsOf: benchMACaQExpertGather(profile: profile, spec: matmulSpec))
        Memory.clearCache()
        rows.append(contentsOf: benchMACaQDenseLinear(profile: profile, spec: matmulSpec))
        Memory.clearCache()
        rows.append(contentsOf: benchMACaQDenseEngineMix(profile: profile, spec: matmulSpec))
        Memory.clearCache()
        rows.append(benchLearnedLevels(k: denseN, n: denseN, spec: denseSpec))
        Memory.clearCache()
        rows.append(benchE8P(k: denseN, n: denseN, spec: denseSpec))
        Memory.clearCache()
        rows.append(benchKDAStep(profile: profile, spec: denseSpec))
        Memory.clearCache()
        rows.append(benchGDN2Step(profile: profile, spec: denseSpec))
        Memory.clearCache()
        rows.append(benchKVarNDecode(profile: profile, spec: matmulSpec))
        Memory.clearCache()
        rows.append(benchGSQRCOGather(profile: profile, spec: matmulSpec))
        Memory.clearCache()
        return rows
    }
}

private extension MetalKernelBenchRunner {
    static func benchMACaQWHT(profile: MetalKernelBenchProfile, width: Int, spec: TimingSpec) -> MetalKernelBenchRow {
        let rows = profile == .production ? 512 : 16
        let blockSize = 64
        let x = MLXRandom.normal([rows, width], key: MLXRandom.key(1100)).asType(.bfloat16)
        let scale = MLXRandom.uniform(0.5 ..< 1.5, [width], key: MLXRandom.key(1101)).asType(.bfloat16)
        eval(x, scale)

        let supported = Device.defaultDevice() == .gpu
            && MACaQFusedKernels.supportsSingleSimdHadamard(blockSize: blockSize, dtype: x.dtype)
        let invSqrt = 1.0 / Float(blockSize).squareRoot()
        let scaled = x.asType(.float32) * scale.asType(.float32)
        let ref = hadamardTransform(scaled.reshaped(-1, blockSize), scale: invSqrt).reshaped(x.shape)
        let got = MACaQFusedKernels.blockHadamard(x, scaleVector: scale, blockSize: blockSize, isInverse: false)
            .asType(.float32)
        let diff = relMaxDiff(got, ref)

        let timing = measureBatched(spec: spec) {
            eval((0 ..< spec.callsPerSample).map { _ in
                MACaQFusedKernels.blockHadamard(x, scaleVector: scale, blockSize: blockSize, isInverse: false)
            })
        }
        return makeRow(
            name: "macaq_wht_64",
            family: "MACaQFusedKernels",
            shape: "M=\(rows) K=\(width) blk=\(blockSize)",
            timing: timingStats(timing, bytes: Double(2 * x.nbytes + scale.nbytes)),
            parity: ParityResult(maxDiff: diff, tolerance: 1.5e-2, passed: supported)
        )
    }

    static func benchLearnedLevels(k: Int, n: Int, spec: TimingSpec) -> MetalKernelBenchRow {
        let groupSize = 64
        let levelValues: [Float] = [
            -1.0, -0.78, -0.61, -0.46, -0.34, -0.23, -0.13, -0.04,
            0.04, 0.13, 0.23, 0.34, 0.46, 0.61, 0.78, 1.0,
        ]
        let codes = fullRandomUInt32(shape: [n, k / 8], seed: 1200)
        let scales = MLXRandom.uniform(0.01 ..< 0.05, [n, k / groupSize], key: MLXRandom.key(1201)).asType(.bfloat16)
        let biases = MLXRandom.uniform(low: -0.02, high: 0.02, [n, k / groupSize], key: MLXRandom.key(1202)).asType(.bfloat16)
        let levels = MLXArray(levelValues).asType(.bfloat16)
        let x = MLXRandom.normal([1, k], key: MLXRandom.key(1203)).asType(.bfloat16)
        let weights = LearnedLevelsWeights(
            codes: codes, scales: scales, biases: biases, levels: levels, groupSize: groupSize
        )
        eval(codes, scales, biases, levels, x)

        let denseW = LearnedLevelsMetal.dequantized(weights, dtype: .float32)
        let ref = matmul(x.asType(.float32), denseW.T)
        let got = LearnedLevelsMetal.matmul(x, weights: weights, training: false).asType(.float32)
        let diff = relMaxDiff(got, ref)

        let timing = measureBatched(spec: spec) {
            eval((0 ..< spec.callsPerSample).map { _ in
                LearnedLevelsMetal.matmul(x, weights: weights, training: false)
            })
        }
        let bytes = Double(codes.nbytes + scales.nbytes + biases.nbytes + levels.nbytes + x.nbytes)
        return makeRow(
            name: "learned_levels_m1",
            family: "LearnedLevelsMetal",
            shape: "M=1 K=\(k) N=\(n)",
            timing: timingStats(timing, bytes: bytes),
            parity: ParityResult(maxDiff: diff, tolerance: 1.5e-2, passed: Device.defaultDevice() == .gpu)
        )
    }

    static func benchE8P(k: Int, n: Int, spec: TimingSpec) -> MetalKernelBenchRow {
        let packedCodes = fullRandomUInt32(shape: [n, k / 16], seed: 1300)
        let rhtSigns = (
            MLXRandom.randInt(low: 0, high: 2, [k], key: MLXRandom.key(1301)).asType(.float32) * Float(2.0) - Float(1.0)
        ).asType(.bfloat16)
        let rowScale = MLXRandom.uniform(0.05 ..< 0.15, [n], key: MLXRandom.key(1302)).asType(.bfloat16)
        let x = MLXRandom.normal([1, k], key: MLXRandom.key(1303)).asType(.bfloat16)
        let pack = E8PMetalKernels.QuantizedPack(packedCodes: packedCodes, rowScale: rowScale, rhtSigns: rhtSigns)
        eval(packedCodes, rhtSigns, rowScale, x)

        let ref = e8pReference(x: x, pack: pack, k: k, n: n)
        let got = E8PMetalKernels.matmul(x, pack: pack).asType(.float32)
        let diff = relMaxDiff(got, ref)

        let timing = measureBatched(spec: spec) {
            eval((0 ..< spec.callsPerSample).map { _ in
                E8PMetalKernels.matmul(x, pack: pack)
            })
        }
        let bytes = Double(packedCodes.nbytes + rowScale.nbytes + rhtSigns.nbytes + x.nbytes)
        return makeRow(
            name: "e8p_decode",
            family: "E8PMetalKernels",
            shape: "M=1 K=\(k) N=\(n)",
            timing: timingStats(timing, bytes: bytes),
            parity: ParityResult(maxDiff: diff, tolerance: 1.5e-2, passed: Device.defaultDevice() == .gpu)
        )
    }

    static func e8pReference(x: MLXArray, pack: E8PMetalKernels.QuantizedPack, k: Int, n: Int) -> MLXArray {
        let shift16 = MLXArray([UInt32(0), UInt32(16)]).reshaped(1, 1, 2)
        let codes16 = ((pack.packedCodes.expandedDimensions(axis: -1) >> shift16) & UInt32(0xFFFF)).reshaped(n, k / 8)
        let baseIds = (codes16 & UInt32(0xFF)).asType(.int32)
        let signMasks = ((codes16 >> UInt32(8)) & UInt32(0xFF)).expandedDimensions(axis: -1)
        let shell = MLXArray(E8PLattice.baseShellHalfUnits, [256, 8]).asType(.float32) * Float(0.5)
        let mag = shell.take(baseIds.reshaped(-1), axis: 0).reshaped(n, k / 8, 8)
        let bitShifts = MLXArray((0 ..< 8).map(UInt32.init)).reshaped(1, 1, 8)
        let signs = ((signMasks >> bitShifts) & UInt32(1)).asType(.float32) * Float(-2.0) + Float(1.0)
        let wDeq = (mag * signs).reshaped(n, k)
        let invSqrt32 = 1.0 / Float(32).squareRoot()
        let xScaled = x.asType(.float32) * pack.rhtSigns.asType(.float32)
        let xRot = hadamardTransform(xScaled.reshaped(-1, 32), scale: invSqrt32).reshaped(x.shape)
        return matmul(xRot, wDeq.T) * pack.rowScale.asType(.float32).reshaped(1, n)
    }
}

private extension MetalKernelBenchRunner {
    static func benchKDAStep(profile: MetalKernelBenchProfile, spec: TimingSpec) -> MetalKernelBenchRow {
        let (hk, hv, dk, dv) = profile == .production ? (16, 48, 128, 128) : (4, 8, 64, 64)
        let qScale = 1.0 / Float(dk).squareRoot()
        let q = BailingHybridKDAOps.l2Normalize(MLXRandom.normal([1, 1, hk, dk], key: MLXRandom.key(1400))) * qScale
        let k = BailingHybridKDAOps.l2Normalize(MLXRandom.normal([1, 1, hk, dk], key: MLXRandom.key(1401)))
        let v = MLXRandom.normal([1, 1, hv, dv], key: MLXRandom.key(1402)).asType(.float32)
        let decay = MLXRandom.uniform(0.7 ..< 0.99, [1, 1, hv, dk], key: MLXRandom.key(1403)).asType(.float32)
        let beta = MLXRandom.uniform(0.05 ..< 0.5, [1, 1, hv], key: MLXRandom.key(1404)).asType(.float32)
        let state = (MLXRandom.normal([1, hv, dv, dk], key: MLXRandom.key(1405)) * Float(0.1)).asType(.float32)
        let inputs = BailingHybridKDAInputs(q: q, k: k, v: v, decay: decay, beta: beta)
        eval(q, k, v, decay, beta, state)

        let supported = BailingHybridKDAKernel.canUseKernel(inputs, state: state)
        let (gotOut, gotState) = BailingHybridKDAKernel.run(inputs, state: state)
        let (refOut, refState) = BailingHybridKDAOps.recurrentUpdateOps(inputs, state: state)
        let diff = max(
            relMaxDiff(gotOut.asType(.float32), refOut.asType(.float32)),
            relMaxDiff(gotState.asType(.float32), refState.asType(.float32))
        )

        let timing = measureBatched(spec: spec) {
            eval((0 ..< spec.callsPerSample).flatMap { _ -> [MLXArray] in
                let (out, next) = BailingHybridKDAKernel.run(inputs, state: state)
                return [out, next]
            })
        }
        let bytes = Double(2 * state.nbytes + q.nbytes + k.nbytes + 2 * v.nbytes + decay.nbytes + beta.nbytes)
        return makeRow(
            name: "kda_step",
            family: "BailingHybridKDAKernel",
            shape: "B=1 T=1 Hk=\(hk) Hv=\(hv) D=\(dk)x\(dv)",
            timing: timingStats(timing, bytes: bytes),
            parity: ParityResult(maxDiff: diff, tolerance: 1e-3, passed: supported)
        )
    }

    static func benchGDN2Step(profile: MetalKernelBenchProfile, spec: TimingSpec) -> MetalKernelBenchRow {
        let (hk, hv, dk, dv) = profile == .production ? (16, 48, 128, 128) : (4, 8, 64, 64)
        let qScale = 1.0 / Float(dk).squareRoot()
        let q = BailingHybridKDAOps.l2Normalize(MLXRandom.normal([1, 1, hk, dk], key: MLXRandom.key(1500))) * qScale
        let k = BailingHybridKDAOps.l2Normalize(MLXRandom.normal([1, 1, hk, dk], key: MLXRandom.key(1501)))
        let v = MLXRandom.normal([1, 1, hv, dv], key: MLXRandom.key(1502)).asType(.float32)
        let gLog = MLXRandom.uniform(low: -0.35, high: -0.01, [1, 1, hv, dk], key: MLXRandom.key(1503)).asType(.float32)
        let erase = MLXRandom.uniform(0.1 ..< 1.8, [1, 1, hv, dk], key: MLXRandom.key(1504)).asType(.float32)
        let write = MLXRandom.uniform(0.05 ..< 0.5, [1, 1, hv, dv], key: MLXRandom.key(1505)).asType(.float32)
        let state = (MLXRandom.normal([1, hv, dv, dk], key: MLXRandom.key(1506)) * Float(0.1)).asType(.float32)
        let inputs = GatedDeltaNet2Inputs(q: q, k: k, v: v, gLog: gLog, erase: erase, write: write).withBetaGuard(true)
        eval(q, k, v, gLog, erase, write, state)

        let supported = GatedDeltaNet2Kernel.canUseKernel(inputs, state: state)
        let (gotOut, gotState) = GatedDeltaNet2Kernel.run(inputs, state: state)
        let (refOut, refState) = GatedDeltaNet2Ops.recurrentOps(inputs, state: state)
        let diff = max(
            relMaxDiff(gotOut.asType(.float32), refOut.asType(.float32)),
            relMaxDiff(gotState.asType(.float32), refState.asType(.float32))
        )

        let timing = measureBatched(spec: spec) {
            eval((0 ..< spec.callsPerSample).flatMap { _ -> [MLXArray] in
                let (out, next) = GatedDeltaNet2Kernel.run(inputs, state: state)
                return [out, next]
            })
        }
        let bytes = Double(
            2 * state.nbytes + q.nbytes + k.nbytes + 2 * v.nbytes + gLog.nbytes + erase.nbytes + write.nbytes
        )
        return makeRow(
            name: "gdn2_step",
            family: "GatedDeltaNet2Kernel",
            shape: "B=1 T=1 Hk=\(hk) Hv=\(hv) D=\(dk)x\(dv)",
            timing: timingStats(timing, bytes: bytes),
            parity: ParityResult(maxDiff: diff, tolerance: 1e-3, passed: supported)
        )
    }
}

private extension MetalKernelBenchRunner {
    static func benchKVarNDecode(profile: MetalKernelBenchProfile, spec: TimingSpec) -> MetalKernelBenchRow {
        let (heads, tokens, headDim) = profile == .production ? (32, 4096, 128) : (8, 128, 64)
        let q = MLXRandom.normal([heads, headDim], key: MLXRandom.key(1600)).asType(.bfloat16)
        let k = MLXRandom.normal([tokens, headDim], key: MLXRandom.key(1601)).asType(.float32)
        let v = MLXRandom.normal([tokens, headDim], key: MLXRandom.key(1602)).asType(.float32)
        let sJL = KVarNTileCodec.makeJLMatrix(dim: headDim, seed: 1603)
        let kTile = KVarNTileCodec.encodeTile(k, useQJL: true, jlMatrix: sJL)
        let vTile = KVarNTileCodec.encodeTile(v, useQJL: false)
        let scale = 1.0 / Float(headDim).squareRoot()
        eval(q, sJL)

        let inputs = KVarNFlashDecodeMetal.Inputs(
            queries: q, keyTile: kTile, valueTile: vTile, jlMatrix: sJL, scale: scale
        )
        let supported = Device.defaultDevice() == .gpu
            && KVarNFlashDecodeMetal.supportedDTypes.contains(q.dtype)
            && headDim <= KVarNFlashDecodeMetal.maxHeadDim
        let got = KVarNFlashDecodeMetal.flashDecode(inputs).asType(.float32)
        let ref = kvarnReference(q: q, kTile: kTile, vTile: vTile, sJL: sJL, scale: scale)
        let diff = relMaxDiff(got, ref)

        let timing = measureBatched(spec: spec) {
            eval((0 ..< spec.callsPerSample).map { _ in
                KVarNFlashDecodeMetal.flashDecode(inputs)
            })
        }
        let tileBytes = kTile.packedCodes.nbytes + kTile.tokenScale.nbytes + kTile.channelScale.nbytes
            + (kTile.qjlBits?.nbytes ?? 0) + (kTile.qjlNorm?.nbytes ?? 0)
            + vTile.packedCodes.nbytes + vTile.tokenScale.nbytes + vTile.channelScale.nbytes
        return makeRow(
            name: "kvarn_decode",
            family: "KVarNFlashDecodeMetal",
            shape: "H=\(heads) T=\(tokens) D=\(headDim) qjl=1",
            timing: timingStats(timing, bytes: Double(tileBytes + q.nbytes + sJL.nbytes)),
            parity: ParityResult(maxDiff: diff, tolerance: 2.5e-2, passed: supported)
        )
    }

    static func kvarnReference(
        q: MLXArray,
        kTile: KVarNEncodedTile,
        vTile: KVarNEncodedTile,
        sJL: MLXArray,
        scale: Float
    ) -> MLXArray {
        let (heads, t, d) = (q.dim(0), kTile.tokens, kTile.headDim)
        let invSqrt32 = 1.0 / Float(32).squareRoot()
        let qRot = hadamardTransform(q.asType(.float32).reshaped(-1, 32), scale: invSqrt32).reshaped(heads, d)
        let lm2 = MLXArray(KVarNTileCodec.lloydMax2Bit)
        let kCodes = PVCodeGrid.unpackCodes(kTile.packedCodes, bits: 2).asType(.int32)
        let kRot = (lm2.take(kCodes) * kTile.channelScale.reshaped(1, d)) * kTile.tokenScale.reshaped(t, 1)
        var scores = matmul(qRot, kRot.T)
        if let qjlBits = kTile.qjlBits, let qjlNorm = kTile.qjlNorm {
            let qJL = matmul(qRot, sJL.asType(.float32).T)
            let bitShifts = MLXArray((0 ..< 32).map(UInt32.init)).reshaped(1, 1, 32)
            let qjlSigns = (
                ((qjlBits.expandedDimensions(axis: -1) >> bitShifts) & UInt32(1)).asType(.float32) * Float(-2.0)
                    + Float(1.0)
            ).reshaped(t, d)
            let qjlScale = qjlNorm.asType(.float32).reshaped(1, t) * (KVarNTileCodec.qjlScaleFactor / Float(d))
            scores = scores + matmul(qJL, qjlSigns.T) * qjlScale
        }
        let probs = softmax(scores * scale, axis: -1, precise: true)
        let vCodes = PVCodeGrid.unpackCodes(vTile.packedCodes, bits: 2).asType(.int32)
        let vRot = (lm2.take(vCodes) * vTile.channelScale.reshaped(1, d)) * vTile.tokenScale.reshaped(t, 1)
        let outRot = matmul(probs, vRot)
        return hadamardTransform(outRot.reshaped(-1, 32), scale: invSqrt32).reshaped(heads, d)
    }

    static func benchGSQRCOGather(profile: MetalKernelBenchProfile, spec: TimingSpec) -> MetalKernelBenchRow {
        let type = GGMLType.iq3S
        let experts = profile == .production ? 128 : 16
        let topK = profile == .production ? 8 : 4
        let k = profile == .production ? 2816 : 256
        let n = profile == .production ? 704 : 256
        let switchSpec: GSQRCOSwitchSpec
        do {
            switchSpec = try GSQRCOSwitchSpec(numExperts: experts, outputDims: n, inputDims: k, type: type)
        } catch {
            preconditionFailure("Invalid GSQRCOSwitchSpec for \(type.name): \(error.localizedDescription)")
        }
        let x = MLXRandom.normal([1, k], key: MLXRandom.key(1700)).asType(.bfloat16)
        let packed = makeIQPacked(type: type, rows: experts * n, k: k, seed: 1701)
            .reshaped(experts, n, switchSpec.packedRowBytes)
        let picks = (0 ..< spec.callsPerSample).map { call in
            MLXArray((0 ..< topK).map { UInt32(($0 * 37 + call * 11) % experts) }, [1, topK])
        }
        eval([x, packed] + picks)

        let supported = Device.defaultDevice() == .gpu && GSQRCOExpertMetal.supports(type)
        let got = GSQRCOExpertMetal.gatherMatmul(x, packed: packed, indices: picks[0], spec: switchSpec).asType(.float32)
        let pickedPacked = packed.take(picks[0].reshaped(topK).asType(.int32), axis: 0)
        eval(pickedPacked)
        let rawPicked = pickedPacked.asArray(UInt8.self)
        let refW = MLXArray(
            GGUFDequant.floats(rawPicked.span.bytes, type: type, count: topK * n * k),
            [topK, n, k]
        )
        let ref = matmul(x.asType(.float32).reshaped(1, 1, k), refW.transposed(0, 2, 1)).reshaped(1, topK, n)
        let diff = relMaxDiff(got, ref)

        let timing = measureBatched(spec: spec, callsPerSample: picks.count) {
            eval(picks.map { GSQRCOExpertMetal.gatherMatmul(x, packed: packed, indices: $0, spec: switchSpec) })
        }
        let activeBytes = Double(topK * n * switchSpec.packedRowBytes + x.nbytes)
        return makeRow(
            name: "gsq_rco_gather",
            family: "GSQRCOExpertMetal",
            shape: "E=\(experts) top\(topK) K=\(k) N=\(n) \(type.name)",
            timing: timingStats(timing, bytes: activeBytes),
            parity: ParityResult(maxDiff: diff, tolerance: 1.5e-2, passed: supported)
        )
    }
}
