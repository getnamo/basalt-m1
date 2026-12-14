import Foundation
import MLX
import MLXLMCommon

final class Tucker3DGaugeRoPEKVCache: KVCacheAttentionProtocol {
    static let bufferStep = 256

    let codec: Tucker3DLayerCodec
    private var kLatentBuffer: MLXArray?
    private var vLatentBuffer: MLXArray?
    private var storageDType: DType = .float32
    private(set) var count = 0
    private(set) var compressedAttentionSteps = 0
    private(set) var flashDecodeSteps = 0
    private(set) var materializedForCaller = false

    var requiresAttentionThroughCache: Bool { true }

    init(codec: Tucker3DLayerCodec) {
        self.codec = codec
    }

    static func replacingFullAttention(
        _ caches: [any KVCache],
        codecs: [Int: Tucker3DLayerCodec]
    ) -> [any KVCache] {
        caches.enumerated().map { index, cache in
            guard type(of: cache) == KVCacheSimple.self, let codec = codecs[index] else { return cache }
            return Tucker3DGaugeRoPEKVCache(codec: codec)
        }
    }

    var offset: Int { count }
    var maxSize: Int? { nil }
    var isTrimmable: Bool { false }

    var storedBytes: Int {
        guard count > 0 else { return 0 }
        let kBytes = kLatentBuffer.map { $0[0 ..< count].nbytes } ?? 0
        let vBytes = vLatentBuffer.map { $0[0 ..< count].nbytes } ?? 0
        return kBytes + vBytes
    }

    func innerState() -> [MLXArray] {
        guard count > 0 else { return [] }
        return [kLatentBuffer?[0 ..< count], vLatentBuffer?[0 ..< count]].compactMap { $0 }
    }

    var state: [MLXArray] {
        get { innerState() }
        set { preconditionFailure("Tucker3DGaugeRoPEKVCache is never restored from a serialized prompt cache") }
    }

    var metaState: [String] {
        get { ["tucker3d-gaugerope", String(count)] }
        set { preconditionFailure("Tucker3DGaugeRoPEKVCache is never restored from a serialized prompt cache") }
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
        let copied = Tucker3DGaugeRoPEKVCache(codec: codec)
        copied.storageDType = storageDType
        copied.count = count
        copied.compressedAttentionSteps = compressedAttentionSteps
        copied.flashDecodeSteps = flashDecodeSteps
        copied.materializedForCaller = materializedForCaller
        if count > 0 {
            copied.kLatentBuffer = kLatentBuffer.map { contiguous($0[0 ..< count]) }
            copied.vLatentBuffer = vLatentBuffer.map { contiguous($0[0 ..< count]) }
        }
        return copied
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        materializedForCaller = true
        appendLatent(keys: keys, values: values)
        guard count > 0, let kBuf = kLatentBuffer, let vBuf = vLatentBuffer else {
            return (keys, values)
        }
        let kHat = decodeKeys(kBuf[0 ..< count])
        let vHat = codec.decodeValues(vBuf[0 ..< count])
        return (
            GaugeRoPEKVCache.headMajor(kHat, like: keys),
            GaugeRoPEKVCache.headMajor(vHat, like: values)
        )
    }

    func updateAndAttend(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        precondition(
            queries.dim(0) == 1 && keys.dim(0) == 1 && values.dim(0) == 1,
            "Tucker3DGaugeRoPEKVCache requires batch size 1"
        )
        appendLatent(keys: keys, values: values)
        compressedAttentionSteps += 1
        let qLen = queries.dim(2)
        let qLat = codec.transformQueries(queries[0])
        if canUseFlashDecode(qLen: qLen, mask: mask), let kBuf = kLatentBuffer, let vBuf = vLatentBuffer {
            flashDecodeSteps += 1
            let zOut = Tucker3DGauge3DFlashDecodeMetal.flashDecode(
                Tucker3DGauge3DFlashDecodeMetal.Inputs(
                    qLat: qLat.squeezed(axis: 1).asType(storageDType),
                    kLat: kBuf,
                    vLat: vBuf,
                    scale: scale,
                    activeTokens: count
                )
            ).expandedDimensions(axis: 1)
            return codec.expandValues(zOut).expandedDimensions(axis: 0).asType(queries.dtype)
        }
        return attendChunkedLatent(qLat: qLat, scale: scale, mask: mask, outputDType: queries.dtype)
    }
}

extension Tucker3DGaugeRoPEKVCache {
    private func canUseFlashDecode(qLen: Int, mask: MLXFast.ScaledDotProductAttentionMaskMode) -> Bool {
        guard qLen == 1, count > 0, Device.defaultDevice() == .gpu,
              Tucker3DGauge3DFlashDecodeMetal.supportedDTypes.contains(storageDType),
              codec.keyLatentDim <= Tucker3DGauge3DFlashDecodeMetal.maxKeyDim,
              codec.valueLatentDim <= Tucker3DGauge3DFlashDecodeMetal.maxValueDim else {
            return false
        }
        if case .none = mask { return true }
        return false
    }

    private func appendLatent(keys: MLXArray, values: MLXArray) {
        precondition(keys.dim(0) == 1 && values.dim(0) == 1, "Tucker3DGaugeRoPEKVCache requires batch size 1")
        let dtype = keys.dtype
        storageDType = dtype
        let kTok = GaugeRoPEKVCache.tokenMajor(keys)
        let vTok = GaugeRoPEKVCache.tokenMajor(values)
        let length = kTok.dim(0)
        guard length > 0 else { return }
        let kLat = codec.encodeKeys(kTok).asType(dtype)
        let vLat = codec.encodeValues(vTok).asType(dtype)
        kLatentBuffer = writeRows(existing: kLatentBuffer, incoming: kLat, count: count)
        vLatentBuffer = writeRows(existing: vLatentBuffer, incoming: vLat, count: count)
        count += length
    }

    private func writeRows(existing: MLXArray?, incoming: MLXArray, count: Int) -> MLXArray {
        let (length, width) = (incoming.dim(0), incoming.dim(1))
        let required = count + length
        let alignedCap = ((max(1, required) + Self.bufferStep - 1) / Self.bufferStep) * Self.bufferStep
        let buffer: MLXArray
        if let prev = existing, prev.dim(1) == width {
            if prev.dtype == incoming.dtype, required <= prev.dim(0) {
                buffer = prev
            } else {
                let targetCap = max(prev.dim(0), alignedCap)
                let tail = MLXArray.zeros([targetCap - count, width], dtype: incoming.dtype)
                if count > 0 {
                    let head = prev.dtype == incoming.dtype ? prev[0 ..< count] : prev[0 ..< count].asType(incoming.dtype)
                    buffer = concatenated([head, tail], axis: 0)
                } else {
                    buffer = tail
                }
            }
        } else {
            buffer = MLXArray.zeros([alignedCap, width], dtype: incoming.dtype)
        }
        buffer[count ..< required] = incoming
        return buffer
    }

    private func attendChunkedLatent(
        qLat: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        outputDType: DType
    ) -> MLXArray {
        guard count > 0, let kBuf = kLatentBuffer, let vBuf = vLatentBuffer else {
            return MLXArray.zeros([1, codec.attentionHeads, qLat.dim(1), codec.headDim], dtype: outputDType)
        }
        let (qHeads, totalQ) = (qLat.dim(0), qLat.dim(1))
        let kActive = kBuf[0 ..< count].asType(.float32)
        let vActive = vBuf[0 ..< count].asType(.float32)
        let chunkSize = totalQ <= 64 ? totalQ : (count >= 8192 ? 32 : 64)
        var outputs: [MLXArray] = []
        outputs.reserveCapacity((totalQ + chunkSize - 1) / chunkSize)
        for qStart in stride(from: 0, to: totalQ, by: chunkSize) {
            let qEnd = min(totalQ, qStart + chunkSize)
            let qLen = qEnd - qStart
            let qSlice = qLat[0..., qStart ..< qEnd, 0...].asType(.float32) * scale
            let rawScores = matmul(qSlice, kActive.T).reshaped([1, qHeads, qLen, count])
            let masked = applyMask(scores: rawScores, mask: mask, qStart: qStart, totalQ: totalQ, totalK: count)
            let probs = softmax(masked, axis: -1, precise: true).squeezed(axis: 0)
            let zOut = matmul(probs, vActive)
            outputs.append(codec.expandValues(zOut))
        }
        let result = outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 1)
        return result.expandedDimensions(axis: 0).asType(outputDType)
    }

    private func applyMask(
        scores: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        qStart: Int,
        totalQ: Int,
        totalK: Int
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

    private func decodeKeys(_ kLat: MLXArray) -> MLXArray {
        let n = kLat.dim(0)
        let half = codec.rotaryDims / 2
        let rF = codec.rF
        let rH = codec.rH
        let ropeLat = kLat[0..., 0 ..< codec.keyRopeLatentDim].asType(.float32).reshaped([n, rH, codec.rR])
        let cRe = ropeLat[0..., 0..., 0 ..< rF].transposed(1, 0, 2).reshaped([rH, n * rF])
        let cIm = ropeLat[0..., 0..., rF ..< codec.rR].transposed(1, 0, 2).reshaped([rH, n * rF])
        let (hRe, hIm) = Tucker3DMath.complexMatmul(codec.uHKRe, codec.uHKIm, cRe, cIm)
        let hReTok = hRe.reshaped([codec.kvHeads, n, rF]).transposed(1, 0, 2)
        let hImTok = hIm.reshaped([codec.kvHeads, n, rF]).transposed(1, 0, 2)
        let kRot = scatterPairs(re: hReTok, im: hImTok, n: n, half: half)
        guard let uKHNope = codec.uKHNope, let uKCNope = codec.uKCNope, codec.headDim > codec.rotaryDims else {
            return kRot
        }
        let nopeLat = kLat[0..., codec.keyRopeLatentDim...].asType(.float32)
            .reshaped([n, codec.rHNope, codec.rNope]).transposed(1, 0, 2).reshaped([codec.rHNope, n * codec.rNope])
        let kChan = matmul(uKHNope, nopeLat).reshaped([codec.kvHeads, n, codec.rNope]).transposed(1, 0, 2)
        let kNope = matmul(kChan, uKCNope.T)
        return concatenated([kRot, kNope], axis: -1)
    }

    private func scatterPairs(re: MLXArray, im: MLXArray, n: Int, half: Int) -> MLXArray {
        if codec.keptPairIndices.count == half && codec.keptPairIndices == Array(0 ..< half) {
            return concatenated([re, im], axis: -1)
        }
        let reHost = re.asArray(Float.self)
        let imHost = im.asArray(Float.self)
        let kvHeads = codec.kvHeads
        let rF = codec.rF
        var out = [Float](repeating: 0, count: n * kvHeads * codec.rotaryDims)
        for tok in 0 ..< n {
            for h in 0 ..< kvHeads {
                let srcBase = (tok * kvHeads + h) * rF
                let dstBase = (tok * kvHeads + h) * codec.rotaryDims
                for (j, pairIdx) in codec.keptPairIndices.enumerated() {
                    out[dstBase + pairIdx] = reHost[srcBase + j]
                    out[dstBase + half + pairIdx] = imHost[srcBase + j]
                }
            }
        }
        return MLXArray(out, [n, kvHeads, codec.rotaryDims])
    }
}
