import MLX
import MLXLMCommon
import BasaltCore

final class QuantizedKEqVRowKVCache: KVCacheAttentionProtocol {
    struct Quantization {
        let bits: Int
        let groupSize: Int
        let start: Int
    }

    let rows: KEqVRowKVCache
    let quantization: Quantization
    private var packed: [MLXArray] = []
    private var packedOffset = 0
    private(set) var materializedForCaller = false

    init(rows: KEqVRowKVCache, quantization: Quantization) {
        self.rows = rows
        self.quantization = quantization
    }

    var requiresAttentionThroughCache: Bool { true }
    var maxSize: Int? { nil }
    var isTrimmable: Bool { true }
    var isPacked: Bool { !packed.isEmpty }
    var offset: Int { isPacked ? packedOffset : rows.offset }

    func innerState() -> [MLXArray] { isPacked ? packed : rows.innerState() }

    var metaState: [String] {
        get { [] }
        set {}
    }

    var state: [MLXArray] {
        get { isPacked ? packed.map { $0[.ellipsis, ..<packedOffset, 0...] } : rows.state }
        set {
            guard newValue.count > 1 else {
                (packed, packedOffset, rows.state) = ([], 0, newValue)
                return
            }
            (packed, packedOffset, rows.state) = (newValue, newValue[0].dim(2), [])
        }
    }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard n > 1 else { return .none }
        if returnArray || (windowSize.map { n > $0 } ?? false) {
            return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
        }
        return .causal
    }

    func copy() -> any KVCache {
        let copied = QuantizedKEqVRowKVCache(rows: rows.copy() as? KEqVRowKVCache ?? rows.emptied(), quantization: quantization)
        copied.packed = packed.map { $0[.ellipsis] }
        copied.packedOffset = packedOffset
        copied.materializedForCaller = materializedForCaller
        return copied
    }

    @discardableResult
    func trim(_ n: Int) -> Int {
        guard isPacked else { return rows.trim(n) }
        let trimmed = min(packedOffset, max(0, n))
        packedOffset -= trimmed
        return trimmed
    }

    func updateAndAttend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        packIfDue(arriving: keys.dim(2))
        guard isPacked else { return rows.updateAndAttend(queries: queries, keys: keys, values: values, scale: scale, mask: mask) }
        write(pack(rows.row(keys: keys, values: values)))
        let out = quantizedScaledDotProductAttention(
            queries: rows.orderedQueries(queries), quantizedKeys: view(0 ..< rows.layout.headDim),
            quantizedValues: view(2 * rows.layout.rotatedHalf ..< rows.layout.rowWidth), scale: scale, mask: mask,
            groupSize: quantization.groupSize, bits: quantization.bits, mode: .affine)
        return rows.restoredOutput(out)
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        materializedForCaller = true
        packIfDue(arriving: keys.dim(2))
        guard isPacked else { return rows.update(keys: keys, values: values) }
        write(pack(rows.row(keys: keys, values: values)))
        let current = state
        return rows.views(dequantized(
            current[0], scales: current[1], biases: current.count > 2 ? current[2] : nil,
            groupSize: quantization.groupSize, bits: quantization.bits, mode: .affine))
    }

    private func packIfDue(arriving: Int) {
        guard !isPacked, arriving > 0, rows.offset > quantization.start, let current = rows.state.first else { return }
        write(pack(current))
        rows.state = []
    }

    private func pack(_ row: MLXArray) -> [MLXArray] {
        let q = quantized(row, groupSize: quantization.groupSize, bits: quantization.bits, mode: .affine)
        return [q.wq, q.scales] + (q.biases.map { [$0] } ?? [])
    }

    private func write(_ incoming: [MLXArray]) {
        let (previous, length) = (packedOffset, incoming[0].dim(2))
        if !isPacked || previous + length > packed[0].dim(2) {
            let grow = ((length + KEqVRowKVCache.step - 1) / KEqVRowKVCache.step) * KEqVRowKVCache.step
            packed = incoming.indices.map { index in
                let part = incoming[index]
                let fresh = MLXArray.zeros([part.dim(0), part.dim(1), grow, part.dim(3)], dtype: part.dtype)
                return isPacked ? concatenated([packed[index][.ellipsis, ..<previous, 0...], fresh], axis: 2) : fresh
            }
        }
        packedOffset += length
        for (part, piece) in zip(packed, incoming) {
            part[.ellipsis, previous ..< packedOffset, 0...] = piece
        }
    }

    private func view(_ columns: Range<Int>) -> (MLXArray, MLXArray, MLXArray?) {
        let words = { (count: Int) in count * self.quantization.bits / 32 }
        let groups = { (count: Int) in count / self.quantization.groupSize }
        let current = state
        let slice = { (part: MLXArray, range: Range<Int>) in part[.ellipsis, range] }
        return (
            slice(current[0], words(columns.lowerBound) ..< words(columns.upperBound)),
            slice(current[1], groups(columns.lowerBound) ..< groups(columns.upperBound)),
            current.count > 2 ? slice(current[2], groups(columns.lowerBound) ..< groups(columns.upperBound)) : nil)
    }

    static func replacingFullAttention(
        _ caches: [any KVCache], model: any LanguageModel, layout: KEqVRowLayout, parameters: GenerateParameters
    ) -> [any KVCache] {
        guard let bits = parameters.kvBits, parameters.kvScheme == nil else {
            return KEqVRowKVCache.replacingFullAttention(caches, model: model, layout: layout)
        }
        guard let fallback = layout.quantizedGroupSize else { return caches }
        let requested = parameters.kvGroupSize
        let fits = KVCacheGeometry.supportedQuantizedGroupSizes.contains(requested) && layout.headDim.isMultiple(of: requested) && (2 * layout.rotatedHalf).isMultiple(of: requested)
        let quantization = Quantization(bits: bits, groupSize: fits ? requested : fallback, start: parameters.quantizedKVStart)
        return KEqVRowKVCache.replacingFullAttention(caches, model: model, layout: layout).map { cache in
            (cache as? KEqVRowKVCache).map { QuantizedKEqVRowKVCache(rows: $0, quantization: quantization) } ?? cache
        }
    }
}
