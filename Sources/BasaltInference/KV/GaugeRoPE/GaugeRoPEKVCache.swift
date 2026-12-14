import Foundation
import MLX
import MLXLMCommon

final class GaugeRoPEKVCache: KVCacheAttentionProtocol {
    let layout: GaugeRoPELayout
    private(set) var codec: GaugeRoPECodec?
    private var exactKeys: MLXArray?
    private var exactValues: MLXArray?
    private var queryAccumulator: GaugeRoPEQueryAccumulator?
    private var buffer = GaugeRoPECodeBuffer()
    private var runtimeProjections: GaugeRoPERuntimeProjections?
    private(set) var compressedAttentionSteps = 0
    private(set) var materializedForCaller = false

    var requiresAttentionThroughCache: Bool { true }

    init(layout: GaugeRoPELayout, codec: GaugeRoPECodec? = nil) {
        self.layout = layout
        self.codec = codec
    }

    static func replacingFullAttention(
        _ caches: [any KVCache], layout: GaugeRoPELayout, codecs: [Int: GaugeRoPECodec] = [:]
    ) -> [any KVCache] {
        caches.enumerated().map { index, cache in
            type(of: cache) == KVCacheSimple.self ? GaugeRoPEKVCache(layout: layout, codec: codecs[index]) : cache
        }
    }

    var encodedTokens: Int { buffer.count }
    var offset: Int { encodedTokens + (exactKeys?.dim(2) ?? 0) }
    var storedBytes: Int { buffer.activeBytes + (exactKeys?.nbytes ?? 0) + (exactValues?.nbytes ?? 0) }
    var maxSize: Int? { nil }
    var isTrimmable: Bool { false }

    func innerState() -> [MLXArray] {
        var arrays = [exactKeys, exactValues].compactMap { $0 }
        if let acc = queryAccumulator { arrays.append(contentsOf: acc.arrays) }
        arrays.append(contentsOf: buffer.stateArrays())
        return arrays
    }

    var state: [MLXArray] {
        get { innerState() }
        set { preconditionFailure("GaugeRoPEKVCache is never restored from a serialized prompt cache") }
    }

    var metaState: [String] {
        get { ["gaugerope", String(offset)] }
        set { preconditionFailure("GaugeRoPEKVCache is never restored from a serialized prompt cache") }
    }

    @discardableResult
    func trim(_ n: Int) -> Int { 0 }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard n > 1 else { return .none }
        if returnArray || (windowSize.map { n > $0 } ?? false) {
            return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
        }
        return .causal
    }

    func copy() -> any KVCache {
        let copied = GaugeRoPEKVCache(layout: layout, codec: codec)
        copied.exactKeys = exactKeys
        copied.exactValues = exactValues
        copied.queryAccumulator = queryAccumulator
        copied.buffer = buffer.copy()
        copied.runtimeProjections = runtimeProjections
        copied.compressedAttentionSteps = compressedAttentionSteps
        copied.materializedForCaller = materializedForCaller
        return copied
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        materializedForCaller = true
        if let codec {
            appendEncoded(keys: keys, values: values, codec: codec)
            let decoded = codec.decode(buffer.decodedCodes(carrierHeads: codec.carrier.carrierHeads, rotaryDims: codec.carrier.rotaryDims))
            return (Self.headMajor(decoded.keys, like: keys), Self.headMajor(decoded.values, like: values))
        }
        let (pendingKeys, pendingValues) = appendExact(keys: keys, values: values)
        guard pendingKeys.dim(2) >= layout.calibrationTokens else { return (pendingKeys, pendingValues) }
        let calibrated = calibrateAndEncode(pendingKeys: pendingKeys, pendingValues: pendingValues)
        let decoded = calibrated.decode(
            buffer.decodedCodes(carrierHeads: calibrated.carrier.carrierHeads, rotaryDims: calibrated.carrier.rotaryDims))
        return (Self.headMajor(decoded.keys, like: keys), Self.headMajor(decoded.values, like: values))
    }

    func updateAndAttend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        guard queries.dim(0) == 1, keys.dim(0) == 1 else {
            let (fullK, fullV) = update(keys: keys, values: values)
            return MLXFast.scaledDotProductAttention(queries: queries, keys: fullK, values: fullV, scale: scale, mask: mask)
        }
        if let codec {
            appendEncoded(keys: keys, values: values, codec: codec)
            return attendCompressed(queries: queries, scale: scale, mask: mask, codec: codec)
        }
        let prevCount = exactKeys?.dim(2) ?? 0
        let remaining = max(0, layout.calibrationTokens - prevCount)
        if remaining > 0 {
            let takeCount = min(remaining, queries.dim(2))
            var acc = queryAccumulator ?? GaugeRoPEQueryAccumulator()
            acc.observe(queries: queries[0..., 0..., 0 ..< takeCount, 0...], kvHeads: keys.dim(1), rotaryDims: layout.rotaryDims)
            queryAccumulator = acc
        }
        let (pendingKeys, pendingValues) = appendExact(keys: keys, values: values)
        guard pendingKeys.dim(2) >= layout.calibrationTokens else {
            return MLXFast.scaledDotProductAttention(queries: queries, keys: pendingKeys, values: pendingValues, scale: scale, mask: mask)
        }
        let calibrated = calibrateAndEncode(pendingKeys: pendingKeys, pendingValues: pendingValues)
        return attendCompressed(queries: queries, scale: scale, mask: mask, codec: calibrated)
    }

    static func tokenMajor(_ x: MLXArray) -> MLXArray {
        x[0].transposed(1, 0, 2)
    }

    static func headMajor(_ x: MLXArray, like reference: MLXArray) -> MLXArray {
        x.transposed(1, 0, 2).expandedDimensions(axis: 0).asType(reference.dtype)
    }
}

extension GaugeRoPEKVCache {
    private func appendExact(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let pendingKeys = exactKeys.map { concatenated([$0, keys], axis: 2) } ?? keys
        let pendingValues = exactValues.map { concatenated([$0, values], axis: 2) } ?? values
        exactKeys = pendingKeys
        exactValues = pendingValues
        return (pendingKeys, pendingValues)
    }

    private func calibrateAndEncode(pendingKeys: MLXArray, pendingValues: MLXArray) -> GaugeRoPECodec {
        let n = layout.calibrationTokens
        let metric = queryAccumulator?.finish()
        let calibrated = GaugeRoPECodec.calibrate(
            keys: Self.tokenMajor(pendingKeys[0..., 0..., 0 ..< n]),
            values: Self.tokenMajor(pendingValues[0..., 0..., 0 ..< n]),
            layout: layout,
            queryMetric: metric)
        exactKeys = nil
        exactValues = nil
        queryAccumulator = nil
        codec = calibrated
        runtimeProjections = nil
        appendEncoded(keys: pendingKeys, values: pendingValues, codec: calibrated)
        return calibrated
    }

    private func projections(for codec: GaugeRoPECodec, dtype: DType) -> GaugeRoPERuntimeProjections {
        if let existing = runtimeProjections, existing.dtype == dtype { return existing }
        let fresh = codec.runtimeProjections(dtype: dtype)
        runtimeProjections = fresh
        return fresh
    }

    private func appendEncoded(keys: MLXArray, values: MLXArray, codec: GaugeRoPECodec) {
        let storageDType = keys.dtype
        let quantDType: DType = storageDType == .float16 ? .float16 : .bfloat16
        let projDType: DType = (codec.usesQuantizedJoint || codec.usesQuantizedCarrier) ? quantDType : storageDType
        let proj = projections(for: codec, dtype: projDType)
        let kTok = Self.tokenMajor(keys)
        let vTok = Self.tokenMajor(values)
        let (n, heads, r) = (kTok.dim(0), kTok.dim(1), codec.carrier.rotaryDims)
        let carrierCode = codec.carrier.encode(kTok)
        let carrierFlat = carrierCode.reshaped([n, codec.carrier.elementsPerToken]).asType(projDType)
        let carrierQuantized: GaugeRoPEQuantizedRows?
        let effectiveCarrier: MLXArray
        if codec.usesQuantizedCarrier {
            let q = MLX.quantized(
                carrierFlat.asType(quantDType), groupSize: GaugeRoPECodec.quantizationGroupSize,
                bits: GaugeRoPECodec.carrierBits, mode: .affine)
            carrierQuantized = GaugeRoPEQuantizedRows(
                wq: q.wq, scales: q.scales, biases: q.biases,
                bits: GaugeRoPECodec.carrierBits, groupSize: GaugeRoPECodec.quantizationGroupSize)
            effectiveCarrier = MLX.dequantized(
                q.wq, scales: q.scales, biases: q.biases,
                groupSize: GaugeRoPECodec.quantizationGroupSize, bits: GaugeRoPECodec.carrierBits, mode: .affine
            ).reshaped([n, codec.carrier.carrierHeads, r])
        } else {
            carrierQuantized = nil
            effectiveCarrier = carrierCode
        }
        let residual = kTok[0..., 0..., 0 ..< r].asType(.float32) - codec.carrier.decode(effectiveCarrier)
        var parts: [MLXArray] = [residual.reshaped([n, heads * r])]
        if codec.keyDim > r {
            parts.append(kTok[0..., 0..., r...].reshaped([n, heads * (codec.keyDim - r)]).asType(.float32))
        }
        parts.append(vTok.reshaped([n, heads * codec.valueDim]).asType(.float32))
        let matrix = concatenated(parts, axis: -1)
        let joint = matmul((matrix - proj.meanJoint).asType(projDType), proj.encoder)
        let jointQuantized: GaugeRoPEQuantizedRows?
        if codec.usesQuantizedJoint {
            let q = MLX.quantized(
                joint.asType(quantDType), groupSize: GaugeRoPECodec.quantizationGroupSize,
                bits: GaugeRoPECodec.jointBits, mode: .affine)
            jointQuantized = GaugeRoPEQuantizedRows(
                wq: q.wq, scales: q.scales, biases: q.biases,
                bits: GaugeRoPECodec.jointBits, groupSize: GaugeRoPECodec.quantizationGroupSize)
        } else {
            jointQuantized = nil
        }
        buffer.append(
            carrierDense: carrierQuantized == nil ? carrierFlat : nil,
            carrierQuantized: carrierQuantized,
            jointDense: jointQuantized == nil ? joint : nil,
            jointQuantized: jointQuantized)
    }

    private func attendCompressed(
        queries: MLXArray, scale: Float, mask: MLXFast.ScaledDotProductAttentionMaskMode, codec: GaugeRoPECodec
    ) -> MLXArray {
        compressedAttentionSteps += 1
        let storageDType = buffer.storageDType ?? queries.dtype
        let proj = projections(for: codec, dtype: storageDType)
        let (qHeads, totalQ, kvHeads, totalK) = (queries.dim(1), queries.dim(2), codec.carrier.numKVHeads, buffer.count)
        let group = qHeads / kvHeads
        let chunkSize = totalQ <= 64 ? totalQ : (totalK >= 8192 ? 32 : 64)
        var outputs: [MLXArray] = []
        outputs.reserveCapacity((totalQ + chunkSize - 1) / chunkSize)
        for qStart in stride(from: 0, to: totalQ, by: chunkSize) {
            let qEnd = min(totalQ, qStart + chunkSize)
            let qLen = qEnd - qStart
            let qSlice = (queries[0, 0..., qStart ..< qEnd, 0...].asType(.float32) * scale).asType(storageDType)
            let qCar = codec.carrier.absorbQueries(qSlice, basisView: proj.carrierBasisView)
            let qHeadsGrouped = qSlice.reshaped([kvHeads, group * qLen, codec.keyDim])
            let qRKV = matmul(qHeadsGrouped, proj.decoderK).reshaped([qHeads * qLen, codec.codeRank])
            let rawScores = (buffer.scoreCarrier(qCar).asType(.float32) + buffer.scoreJoint(qRKV).asType(.float32))
                .reshaped([1, qHeads, qLen, totalK])
            let masked = Self.applyMask(scores: rawScores, mask: mask, qStart: qStart, totalQ: totalQ, totalK: totalK)
            let probs = softmax(masked, axis: -1, precise: true).reshaped([qHeads * qLen, totalK]).asType(storageDType)
            let zOut = buffer.aggregateJoint(probs).reshaped([kvHeads, group * qLen, codec.codeRank])
            let vOut = (matmul(zOut, proj.decoderV) + proj.meanV).reshaped([1, qHeads, qLen, codec.valueDim])
            outputs.append(vOut)
        }
        let result = outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 2)
        return result.asType(queries.dtype)
    }

    private static func applyMask(
        scores: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, qStart: Int, totalQ: Int, totalK: Int
    ) -> MLXArray {
        let qLen = scores.dim(2)
        let negInf = MLXArray(-Float.greatestFiniteMagnitude, dtype: .float32)
        switch mask {
        case .none:
            return scores
        case .causal:
            let base = totalK - totalQ + qStart
            let qPos = MLXArray(Int32(base) ..< Int32(base + qLen)).reshaped([1, 1, qLen, 1])
            let kPos = MLXArray(Int32(0) ..< Int32(totalK)).reshaped([1, 1, 1, totalK])
            return MLX.which(kPos .<= qPos, scores, negInf)
        default:
            guard let maskArray = mask.mask else { return scores }
            return applyExplicitMask(scores: scores, maskArray: maskArray, qStart: qStart, totalQ: totalQ, negInf: negInf)
        }
    }

    private static func applyExplicitMask(
        scores: MLXArray, maskArray: MLXArray, qStart: Int, totalQ: Int, negInf: MLXArray
    ) -> MLXArray {
        let qLen = scores.dim(2)
        let sliced: MLXArray
        if maskArray.ndim >= 2, maskArray.dim(-2) == totalQ, qLen < totalQ {
            sliced = maskArray[.ellipsis, qStart ..< (qStart + qLen), 0...]
        } else {
            sliced = maskArray
        }
        if sliced.dtype == .bool {
            return MLX.which(sliced, scores, negInf)
        }
        return scores + sliced.asType(.float32)
    }
}
