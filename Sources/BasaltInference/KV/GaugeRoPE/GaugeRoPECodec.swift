import BasaltCore
import Foundation
import MLX

struct WhitenedPCACodec {
    let encoder: MLXArray
    let decoder: MLXArray

    var maxRank: Int { encoder.dim(1) }

    static func fit(_ matrix: MLXArray, metric: MLXArray? = nil) -> WhitenedPCACodec {
        let x = matrix.asType(.float32)
        let dim = x.dim(1)
        let pair = metric.map { InputWhitenedSVD.computeWhiteningPair(hessian: $0) }
        let s = pair?.s ?? MLXArray.eye(dim, dtype: .float32)
        let sInv = pair?.sInv ?? MLXArray.eye(dim, dtype: .float32)
        let (_, _, vt) = MLXLinalg.svd(matmul(x, s), stream: .cpu)
        eval(vt)
        return WhitenedPCACodec(encoder: matmul(s, vt.T), decoder: matmul(vt, sInv))
    }
}

struct GaugeRoPEKV {
    let keys: MLXArray
    let values: MLXArray
}

struct GaugeRoPECodes {
    let carrier: MLXArray
    let joint: MLXArray
}

struct GaugeRoPEQueryMetric {
    let rotPairEnergy: MLXArray
    let nopeGram: MLXArray?
    let rotaryDims: Int
}

struct GaugeRoPEQueryAccumulator {
    private var rotPairEnergySum: MLXArray?
    private var nopeGramSum: MLXArray?
    private var totalRows = 0
    private var rotaryDims = 0

    var arrays: [MLXArray] {
        [rotPairEnergySum, nopeGramSum].compactMap { $0 }
    }

    mutating func observe(queries: MLXArray, kvHeads: Int, rotaryDims: Int) {
        guard queries.dim(0) == 1, queries.dim(2) > 0, kvHeads > 0, queries.dim(1).isMultiple(of: kvHeads) else { return }
        let group = queries.dim(1) / kvHeads
        let rows = group * queries.dim(2)
        let headDim = queries.dim(3)
        let q = queries[0].asType(.float32).reshaped([kvHeads, rows, headDim])
        let qRot = q[0..., 0..., 0 ..< rotaryDims].reshaped([kvHeads, rows, 2, rotaryDims / 2])
        let pairEnergy = 0.5 * MLX.sum(MLX.square(qRot), axes: [1, 2])
        rotPairEnergySum = rotPairEnergySum.map { $0 + pairEnergy } ?? pairEnergy
        if headDim > rotaryDims {
            let qNope = q[0..., 0..., rotaryDims...]
            let gram = matmul(qNope.transposed(0, 2, 1), qNope)
            nopeGramSum = nopeGramSum.map { $0 + gram } ?? gram
        }
        totalRows += rows
        self.rotaryDims = rotaryDims
    }

    func finish() -> GaugeRoPEQueryMetric? {
        guard totalRows > 0, let rotSum = rotPairEnergySum else { return nil }
        let inv = Float(1.0) / Float(totalRows)
        return GaugeRoPEQueryMetric(
            rotPairEnergy: rotSum * inv,
            nopeGram: nopeGramSum.map { $0 * inv },
            rotaryDims: rotaryDims)
    }
}

struct GaugeRoPERuntimeProjections {
    let dtype: DType
    let encoder: MLXArray
    let decoderK: MLXArray
    let decoderV: MLXArray
    let meanJoint: MLXArray
    let meanV: MLXArray
    let carrierBasisView: MLXArray
}

struct GaugeRoPECodec: Sendable {
    static let carrierBits = 8
    static let jointBits = 4
    static let quantizationGroupSize = 64
    static let whiteningEpsilonFloor: Float = 1e-2
    static let phaseSymmetryReferenceContext: Float = 32_768
    static let phaseSymmetryMinAngle: Float = 0.25

    let carrier: GaugeRoPECarrier
    let encoder: MaterializedArray
    let decoder: MaterializedArray
    let mean: MaterializedArray
    let ropeBase: Float
    let keyDim: Int
    let valueDim: Int

    var codeRank: Int { encoder.dim(1) }
    var totalJointDims: Int { carrier.numKVHeads * (keyDim + valueDim) }
    var elementsPerToken: Int { carrier.elementsPerToken + codeRank }
    var usesQuantizedCarrier: Bool { codeRank < totalJointDims && Self.canQuantize(width: carrier.elementsPerToken) }
    var usesQuantizedJoint: Bool { codeRank < totalJointDims && Self.canQuantize(width: codeRank) }

    var bytesPerToken: Double {
        let carrierBPE = usesQuantizedCarrier
            ? KVCacheGeometry.bytesPerElement(kvBits: Self.carrierBits, groupSize: Self.quantizationGroupSize)
            : KVCacheGeometry.activationBytes
        let jointBPE = usesQuantizedJoint
            ? KVCacheGeometry.bytesPerElement(kvBits: Self.jointBits, groupSize: Self.quantizationGroupSize)
            : KVCacheGeometry.activationBytes
        return Double(carrier.elementsPerToken) * carrierBPE + Double(codeRank) * jointBPE
    }

    static func canQuantize(width: Int) -> Bool {
        width >= quantizationGroupSize && width.isMultiple(of: quantizationGroupSize)
    }

    static func defaultCodeRank(heads: Int, keyDim: Int, valueDim: Int, carrierElements: Int) -> Int {
        let k8v4 = Double(heads) * (Double(keyDim) * KVCacheGeometry.bytesPerElement(kvBits: 8)
            + Double(valueDim) * KVCacheGeometry.bytesPerElement(kvBits: 4))
        let budgetBytes = KVPrecision.gaugeRoPEBudgetVsK8v4 * k8v4
        if canQuantize(width: carrierElements) {
            let carrierBytes = Double(carrierElements)
                * KVCacheGeometry.bytesPerElement(kvBits: carrierBits, groupSize: quantizationGroupSize)
            let jointBPE = KVCacheGeometry.bytesPerElement(kvBits: jointBits, groupSize: quantizationGroupSize)
            let raw = Int(((budgetBytes - carrierBytes) / jointBPE).rounded(.down))
            let aligned = (raw / quantizationGroupSize) * quantizationGroupSize
            if aligned >= quantizationGroupSize { return aligned }
        }
        let budgetElems = budgetBytes / KVCacheGeometry.activationBytes
        return max(1, Int((budgetElems - Double(carrierElements)).rounded(.down)))
    }

    static func calibrate(
        keys: MLXArray, values: MLXArray, layout: GaugeRoPELayout, queryMetric: GaugeRoPEQueryMetric? = nil
    ) -> GaugeRoPECodec {
        let (heads, keyDim, valueDim) = (keys.dim(1), keys.dim(2), values.dim(2))
        let carrier = GaugeRoPECarrier.calibrate(keys: keys, rotaryDims: layout.rotaryDims, carrierHeads: layout.carrierRank)
        let totalJoint = heads * (keyDim + valueDim)
        let budgeted = defaultCodeRank(heads: heads, keyDim: keyDim, valueDim: valueDim, carrierElements: carrier.elementsPerToken)
        let rank = min(max(1, layout.codeRank ?? budgeted), totalJoint)
        let quantizeCarrier = rank < totalJoint && canQuantize(width: carrier.elementsPerToken)
        let quantizeJoint = rank < totalJoint && canQuantize(width: rank)
        let matrix = jointMatrix(keys: keys, values: values, carrier: carrier, quantizeCarrier: quantizeCarrier).matrix
        let mean = computeJointMean(matrix, rotaryWidth: heads * layout.rotaryDims)
        let centered = matrix - mean
        let whitening = queryMetric.map {
            buildQueryWhitening(centered: centered, metric: $0, heads: heads, keyDim: keyDim, valueDim: valueDim)
        }
        let xw = whitening.map { matmul(centered, $0.s) } ?? centered
        let xwRot = phaseRotatedCopy(xw, heads: heads, rotaryDims: layout.rotaryDims, ropeBase: layout.ropeBase)
        let cov = 0.5 * (matmul(xw.T, xw) + matmul(xwRot.T, xwRot)) / Float(max(centered.dim(0), 1))
        let sym = 0.5 * (cov + cov.T)
        let (_, eigVecs) = MLXLinalg.eigh(sym, stream: .cpu)
        let topV = eigVecs[0..., (totalJoint - rank) ..< totalJoint]
        var enc = whitening.map { matmul($0.s, topV) } ?? topV
        var dec = whitening.map { matmul(topV.T, $0.sInv) } ?? topV.T
        if quantizeJoint {
            let q = signedDCT4(rank: rank)
            enc = matmul(enc, q)
            dec = matmul(q.T, dec)
        }
        return GaugeRoPECodec(
            carrier: carrier, encoder: contiguous(enc).materialized(), decoder: contiguous(dec).materialized(),
            mean: contiguous(mean).materialized(), ropeBase: layout.ropeBase, keyDim: keyDim, valueDim: valueDim)
    }

    func encode(keys: MLXArray, values: MLXArray, offset: Int = 0) -> GaugeRoPECodes {
        _ = offset
        let parts = Self.jointMatrix(keys: keys, values: values, carrier: carrier, quantizeCarrier: usesQuantizedCarrier)
        return GaugeRoPECodes(carrier: parts.code, joint: matmul(parts.matrix - mean, encoder))
    }

    func decode(_ codes: GaugeRoPECodes) -> GaugeRoPEKV {
        let n = codes.joint.dim(0)
        let (heads, r) = (carrier.numKVHeads, carrier.rotaryDims)
        let nope = keyDim - r
        let hat = matmul(codes.joint.asType(.float32), decoder) + mean
        let residual = hat[0..., 0 ..< (heads * r)].reshaped([n, heads, r])
        let rotated = carrier.decode(codes.carrier.asType(.float32)) + residual
        let values = hat[0..., (heads * keyDim)...].reshaped([n, heads, valueDim])
        guard nope > 0 else { return GaugeRoPEKV(keys: rotated, values: values) }
        let kNope = hat[0..., (heads * r) ..< (heads * keyDim)].reshaped([n, heads, nope])
        return GaugeRoPEKV(keys: concatenated([rotated, kNope], axis: -1), values: values)
    }

    func runtimeProjections(dtype: DType) -> GaugeRoPERuntimeProjections {
        let (heads, r, nope, rank) = (carrier.numKVHeads, carrier.rotaryDims, keyDim - carrier.rotaryDims, codeRank)
        let decRes = decoder[0..., 0 ..< (heads * r)].reshaped([rank, heads, r]).transposed(1, 2, 0)
        let decK: MLXArray
        if nope > 0 {
            let decNope = decoder[0..., (heads * r) ..< (heads * keyDim)].reshaped([rank, heads, nope]).transposed(1, 2, 0)
            decK = concatenated([decRes, decNope], axis: 1)
        } else {
            decK = decRes
        }
        let decV = decoder[0..., (heads * keyDim)...].reshaped([rank, heads, valueDim]).transposed(1, 0, 2)
        let meanV = mean[(heads * keyDim)...].reshaped([heads, 1, valueDim])
        return GaugeRoPERuntimeProjections(
            dtype: dtype,
            encoder: contiguous(encoder.asType(dtype)),
            decoderK: contiguous(decK.asType(dtype)),
            decoderV: contiguous(decV.asType(dtype)),
            meanJoint: mean.reshaped([1, totalJointDims]),
            meanV: contiguous(meanV.asType(dtype)),
            carrierBasisView: carrier.basisForQueryAbsorption(dtype: dtype))
    }
}

extension GaugeRoPECodec {
    static func jointMatrix(
        keys: MLXArray, values: MLXArray, carrier: GaugeRoPECarrier, quantizeCarrier: Bool
    ) -> (code: MLXArray, matrix: MLXArray) {
        let (n, heads, r) = (keys.dim(0), keys.dim(1), carrier.rotaryDims)
        let code = carrier.encode(keys)
        let effectiveCode: MLXArray
        if quantizeCarrier {
            let flat = code.reshaped([n, carrier.elementsPerToken]).asType(.float32)
            let q = MLX.quantized(flat, groupSize: quantizationGroupSize, bits: carrierBits, mode: .affine)
            effectiveCode = MLX.dequantized(
                q.wq, scales: q.scales, biases: q.biases, groupSize: quantizationGroupSize, bits: carrierBits, mode: .affine
            ).reshaped([n, carrier.carrierHeads, r])
        } else {
            effectiveCode = code
        }
        let residual = keys[0..., 0..., 0 ..< r].asType(.float32) - carrier.decode(effectiveCode)
        var parts: [MLXArray] = [residual.reshaped([n, heads * r])]
        if keys.dim(2) > r {
            parts.append(keys[0..., 0..., r...].reshaped([n, heads * (keys.dim(2) - r)]).asType(.float32))
        }
        parts.append(values.reshaped([n, heads * values.dim(2)]).asType(.float32))
        return (code, concatenated(parts, axis: -1))
    }

    static func signedDCT4(rank: Int) -> MLXArray {
        let idx = MLXArray(0 ..< rank).asType(.float32) + Float(0.5)
        let angles = matmul(idx.reshaped([rank, 1]), idx.reshaped([1, rank])) * (Float.pi / Float(rank))
        let dct = MLX.cos(angles) * Float(2.0 / Double(rank)).squareRoot()
        let signs = MLXArray((0 ..< rank).map { index -> Float in
            var x = UInt64(index) &* 0x9E37_79B9_7F4A_7C15
            x ^= x >> 30
            x &*= 0xBF58_476D_1CE4_E5B9
            x ^= x >> 27
            return (x & 1) == 0 ? 1.0 : -1.0
        }).reshaped([rank, 1])
        return signs * dct
    }

    private static func computeJointMean(_ matrix: MLXArray, rotaryWidth: Int) -> MLXArray {
        let total = matrix.dim(1)
        let zeroRot = MLXArray.zeros([rotaryWidth], dtype: .float32)
        guard total > rotaryWidth else { return zeroRot }
        let restMean = MLX.mean(matrix[0..., rotaryWidth...], axis: 0)
        return concatenated([zeroRot, restMean], axis: 0)
    }

    private static func phaseRotatedCopy(_ x: MLXArray, heads: Int, rotaryDims: Int, ropeBase: Float) -> MLXArray {
        let (n, half, resWidth) = (x.dim(0), rotaryDims / 2, heads * rotaryDims)
        let invFreq = MLX.exp(MLXArray(0 ..< half).asType(.float32) * (-2.0 * log(ropeBase) / Float(rotaryDims)))
        let mask = ((invFreq * phaseSymmetryReferenceContext) .>= phaseSymmetryMinAngle).reshaped([1, 1, half])
        let res = x[0..., 0 ..< resWidth].reshaped([n, heads, rotaryDims])
        let x0 = res[0..., 0..., 0 ..< half]
        let x1 = res[0..., 0..., half ..< rotaryDims]
        let rotatedRes = concatenated([MLX.which(mask, -x1, x0), MLX.which(mask, x0, x1)], axis: -1).reshaped([n, resWidth])
        if resWidth == x.dim(1) { return rotatedRes }
        return concatenated([rotatedRes, x[0..., resWidth...]], axis: -1)
    }

    private static func buildQueryWhitening(
        centered: MLXArray, metric: GaugeRoPEQueryMetric, heads: Int, keyDim: Int, valueDim: Int
    ) -> (s: MLXArray, sInv: MLXArray) {
        let (r, nope) = (metric.rotaryDims, keyDim - metric.rotaryDims)
        let (resWidth, keyWidth, valWidth) = (heads * r, heads * keyDim, heads * valueDim)
        let total = keyWidth + valWidth
        var trace = Float(2.0) * MLX.sum(metric.rotPairEnergy).item(Float.self)
        if nope > 0, let nopeGram = metric.nopeGram {
            let eye = MLXArray.eye(nope, dtype: .float32).reshaped([1, nope, nope])
            trace += MLX.sum(nopeGram * eye).item(Float.self)
        }
        let qNorm = max(trace / Float(max(1, keyWidth)), 1e-12)
        let pairSqrt = MLX.sqrt(MLX.maximum(metric.rotPairEnergy / qNorm, whiteningEpsilonFloor))
        let rotDiag = concatenated([pairSqrt, pairSqrt], axis: -1).reshaped([resWidth])
        let rotInvDiag = MLX.reciprocal(rotDiag)
        var sNope: [MLXArray] = []
        var sInvNope: [MLXArray] = []
        if nope > 0, let nopeGram = metric.nopeGram {
            for h in 0 ..< heads {
                let pair = nopeWhiteningPair(nopeGram[h] / qNorm)
                sNope.append(pair.s)
                sInvNope.append(pair.sInv)
            }
        }
        let vScale = computeValueBalanceScale(centered: centered, rotDiag: rotDiag, sNope: sNope, heads: heads, keyDim: keyDim, rotaryDims: r)
        let s = MLXArray.zeros([total, total], dtype: .float32)
        let sInv = MLXArray.zeros([total, total], dtype: .float32)
        let resEye = MLXArray.eye(resWidth, dtype: .float32)
        s[0 ..< resWidth, 0 ..< resWidth] = resEye * rotDiag.reshaped([1, resWidth])
        sInv[0 ..< resWidth, 0 ..< resWidth] = resEye * rotInvDiag.reshaped([1, resWidth])
        for h in 0 ..< sNope.count {
            let start = resWidth + h * nope
            s[start ..< (start + nope), start ..< (start + nope)] = sNope[h]
            sInv[start ..< (start + nope), start ..< (start + nope)] = sInvNope[h]
        }
        let valEye = MLXArray.eye(valWidth, dtype: .float32)
        s[keyWidth ..< total, keyWidth ..< total] = valEye * vScale
        sInv[keyWidth ..< total, keyWidth ..< total] = valEye * (Float(1.0) / vScale)
        return (s, sInv)
    }

    private static func nopeWhiteningPair(_ hNorm: MLXArray) -> (s: MLXArray, sInv: MLXArray) {
        let h = hNorm.asType(.float32)
        let dim = h.dim(0)
        let sym = 0.5 * (h + h.T)
        let (eigVals, eigVecs) = MLXLinalg.eigh(sym, stream: .cpu)
        let clamped = MLX.maximum(eigVals, whiteningEpsilonFloor)
        let sqrtVals = MLX.sqrt(clamped)
        let invSqrtVals = MLX.reciprocal(sqrtVals)
        let s = eigVecs * sqrtVals.reshaped([1, dim])
        let sInv = invSqrtVals.reshaped([dim, 1]) * eigVecs.T
        eval(s, sInv)
        return (s, sInv)
    }

    private static func computeValueBalanceScale(
        centered: MLXArray, rotDiag: MLXArray, sNope: [MLXArray], heads: Int, keyDim: Int, rotaryDims: Int
    ) -> Float {
        let (resWidth, keyWidth, nope) = (heads * rotaryDims, heads * keyDim, keyDim - rotaryDims)
        let resW = centered[0..., 0 ..< resWidth] * rotDiag.reshaped([1, resWidth])
        var keyEnergy = Double(MLX.mean(MLX.sum(MLX.square(resW), axis: -1)).item(Float.self))
        for h in 0 ..< sNope.count {
            let start = resWidth + h * nope
            let nopeW = matmul(centered[0..., start ..< (start + nope)], sNope[h])
            keyEnergy += Double(MLX.mean(MLX.sum(MLX.square(nopeW), axis: -1)).item(Float.self))
        }
        let valEnergy = Double(MLX.mean(MLX.sum(MLX.square(centered[0..., keyWidth...]), axis: -1)).item(Float.self))
        guard keyEnergy > 1e-12, valEnergy > 1e-12 else { return 1.0 }
        return Float(min(10.0, max(0.1, (keyEnergy / valEnergy).squareRoot())))
    }
}
