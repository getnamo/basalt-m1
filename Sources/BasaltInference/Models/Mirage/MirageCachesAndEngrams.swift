import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class MirageKVCache: KVCache {
    var keys: MLXArray?
    var values: MLXArray?
    var qTapsHistory: MLXArray?
    var kTapsHistory: MLXArray?
    var vTapsHistory: MLXArray?
    var crossKeys: MLXArray?
    var crossValues: MLXArray?
    private(set) var offset = 0

    var maxSize: Int? { nil }
    var isTrimmable: Bool { true }
    func isTrimmable(after positions: Int) -> Bool { positions >= 0 }

    func innerState() -> [MLXArray] {
        [keys, values, qTapsHistory, kTapsHistory, vTapsHistory, crossKeys, crossValues].compactMap { $0 }
    }

    var state: [MLXArray] {
        get { innerState() }
        set {
            let slots: [MLXArray?] = (0 ..< 7).map { $0 < newValue.count ? newValue[$0] : nil }
            keys = slots[0]
            values = slots[1]
            qTapsHistory = slots[2]
            kTapsHistory = slots[3]
            vTapsHistory = slots[4]
            crossKeys = slots[5]
            crossValues = slots[6]
            offset = keys?.dim(2) ?? 0
        }
    }

    var metaState: [String] {
        get { [String(offset)] }
        set {
            if let first = newValue.first, let v = Int(first) {
                offset = max(0, v)
            }
        }
    }

    func update(keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
        if let k = keys, let v = values {
            keys = concatenated([k, newKeys], axis: 2)
            values = concatenated([v, newValues], axis: 2)
        } else {
            keys = newKeys
            values = newValues
        }
        offset += newKeys.dim(2)
        return (keys!, values!)
    }

    func appendAndConvolveTaps(
        _ current: MLXArray,
        history: inout MLXArray?,
        tapsWeight: MLXArray,
        taps: Int
    ) -> MLXArray {
        let joined = history.map { concatenated([$0, current], axis: 1) } ?? current
        history = joined
        guard taps > 1 else { return current * tapsWeight[0].asType(current.dtype) }
        let len = current.dim(1)
        let total = joined.dim(1)
        let start = max(0, total - (len + taps - 1))
        let win = joined[0..., start..., 0...]
        let w = tapsWeight.asType(current.dtype)
        var acc = win * w[0]
        for j in 1 ..< taps {
            acc = acc + MirageMath.shiftRight(win, offset: j) * w[j]
        }
        let drop = win.dim(1) - len
        return drop > 0 ? acc[0..., drop..., 0...] : acc
    }

    func trim(_ n: Int) -> Int {
        guard n > 0, offset > 0 else { return 0 }
        let removed = min(n, offset)
        let keep = offset - removed
        keys = keep > 0 ? keys?[0..., 0..., ..<keep, 0...] : nil
        values = keep > 0 ? values?[0..., 0..., ..<keep, 0...] : nil
        qTapsHistory = keep > 0 ? qTapsHistory?[0..., ..<keep, 0...] : nil
        kTapsHistory = keep > 0 ? kTapsHistory?[0..., ..<keep, 0...] : nil
        vTapsHistory = keep > 0 ? vTapsHistory?[0..., ..<keep, 0...] : nil
        offset = keep
        return removed
    }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        n > 1 ? .causal : .none
    }

    func copy() -> any KVCache {
        let cloned = MirageKVCache()
        cloned.keys = keys
        cloned.values = values
        cloned.qTapsHistory = qTapsHistory
        cloned.kTapsHistory = kTapsHistory
        cloned.vTapsHistory = vTapsHistory
        cloned.crossKeys = crossKeys
        cloned.crossValues = crossValues
        cloned.offset = offset
        return cloned
    }
}

final class MirageEngramCache: KVCache {
    let siteCount: Int
    var tokenHistory: MLXArray?
    var valueHistory: [MLXArray?]
    var crossMemory: MLXArray?
    var crossMask: MLXArray?
    private(set) var offset = 0

    init(siteCount: Int) {
        self.siteCount = siteCount
        self.valueHistory = Array(repeating: nil, count: siteCount)
    }

    var maxSize: Int? { nil }
    var isTrimmable: Bool { true }
    func isTrimmable(after positions: Int) -> Bool { positions >= 0 }

    func innerState() -> [MLXArray] {
        var out: [MLXArray] = []
        if let tokenHistory { out.append(tokenHistory) }
        out.append(contentsOf: valueHistory.compactMap { $0 })
        if let crossMemory { out.append(crossMemory) }
        if let crossMask { out.append(crossMask) }
        return out
    }

    var state: [MLXArray] {
        get { innerState() }
        set {
            tokenHistory = newValue.first
            valueHistory = Array(repeating: nil, count: siteCount)
            for idx in 0 ..< siteCount where (idx + 1) < newValue.count {
                valueHistory[idx] = newValue[idx + 1]
            }
            crossMemory = newValue.count > siteCount + 1 ? newValue[siteCount + 1] : nil
            crossMask = newValue.count > siteCount + 2 ? newValue[siteCount + 2] : nil
            offset = tokenHistory?.dim(1) ?? 0
        }
    }

    var metaState: [String] {
        get { [String(offset)] }
        set {
            if let first = newValue.first, let v = Int(first) {
                offset = max(0, v)
            }
        }
    }

    func update(keys _: MLXArray, values _: MLXArray) -> (MLXArray, MLXArray) {
        preconditionFailure("MirageEngramCache does not store attention K/V directly")
    }

    func appendTokens(_ tokens: MLXArray, maxOrder: Int) -> MLXArray {
        let joined = tokenHistory.map { concatenated([$0, tokens], axis: 1) } ?? tokens
        tokenHistory = joined
        offset = joined.dim(1)
        let len = tokens.dim(1)
        let start = max(0, joined.dim(1) - (len + max(0, maxOrder - 1)))
        return joined[0..., start...]
    }

    func appendValues(_ v: MLXArray, site: Int, taps: MLXArray, dilation: Int) -> MLXArray {
        let joined = valueHistory[site].map { concatenated([$0, v], axis: 1) } ?? v
        valueHistory[site] = joined
        let len = v.dim(1)
        let lookback = (MirageMath.engramConvTaps - 1) * dilation
        let start = max(0, joined.dim(1) - (len + lookback))
        let win = joined[0..., start..., 0...]
        let t = taps.asType(v.dtype)
        var acc = win * t[0]
        for j in 1 ..< MirageMath.engramConvTaps {
            acc = acc + MirageMath.shiftRight(win, offset: j * dilation) * t[j]
        }
        let drop = win.dim(1) - len
        return drop > 0 ? acc[0..., drop..., 0...] : acc
    }

    func trim(_ n: Int) -> Int {
        guard n > 0, offset > 0 else { return 0 }
        let removed = min(n, offset)
        let keep = offset - removed
        tokenHistory = keep > 0 ? tokenHistory?[0..., ..<keep] : nil
        for i in 0 ..< siteCount {
            valueHistory[i] = keep > 0 ? valueHistory[i]?[0..., ..<keep, 0...] : nil
        }
        offset = keep
        return removed
    }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode { .none }

    func copy() -> any KVCache {
        let cloned = MirageEngramCache(siteCount: siteCount)
        cloned.tokenHistory = tokenHistory
        cloned.valueHistory = valueHistory
        cloned.crossMemory = crossMemory
        cloned.crossMask = crossMask
        cloned.offset = offset
        return cloned
    }
}

final class MirageEngram: Module {
    @ParameterInfo(key: "embedding") var embedding: MLXArray
    @ModuleInfo(key: "key_proj") var keyProj: Linear
    @ModuleInfo(key: "value_proj") var valueProj: Linear
    @ParameterInfo(key: "taps") var taps: MLXArray

    init(_ arch: MirageArchitectureConfig) {
        self._embedding.wrappedValue = MLXArray.zeros([arch.engramTableCount, arch.slots, arch.engramSubDim], dtype: .float32)
        self._keyProj.wrappedValue = Linear(arch.dim, arch.dim, bias: false)
        self._valueProj.wrappedValue = Linear(arch.dim, arch.dim, bias: false)
        self._taps.wrappedValue = Self.identityTaps(dim: arch.dim)
        super.init()
    }

    private static func identityTaps(dim: Int) -> MLXArray {
        let head = MLXArray.ones([1, dim], dtype: .float32)
        let tail = MLXArray.zeros([MirageMath.engramConvTaps - 1, dim], dtype: .float32)
        return concatenated([head, tail], axis: 0)
    }

    struct LookupContext {
        let orders: [Int]
        let heads: Int
        let startPosition: Int
        let site: Int
        let dilation: Int
        let queryLen: Int
    }

    func computeKV(indices: MLXArray, context: LookupContext, engramCache: MirageEngramCache?) -> (MLXArray, MLXArray) {
        let numTables = embedding.dim(0)
        let slots = embedding.dim(1)
        let subDim = embedding.dim(2)
        let offsets = MLXArray((0 ..< numTables).map { Int32($0 * slots) })
        let flatIndices = (indices + offsets).reshaped(-1)
        let fetchedAll = embedding.reshaped(numTables * slots, subDim).take(flatIndices, axis: 0)
            .reshaped(indices.dim(0), indices.dim(1), numTables, subDim)
        let drop = fetchedAll.dim(1) - context.queryLen
        let fetched = drop > 0 ? fetchedAll[0..., drop..., 0..., 0...] : fetchedAll
        let pos = MLXArray(Int32(context.startPosition) ..< Int32(context.startPosition + context.queryLen))
            .reshaped(1, context.queryLen, 1, 1)
        let minPos = MLXArray(context.orders.flatMap { order in Array(repeating: Int32(order - 1), count: context.heads) })
            .reshaped(1, 1, numTables, 1)
        let ngramMask = (pos .>= minPos).asType(fetched.dtype)
        let masked = (fetched * ngramMask).reshaped(indices.dim(0), context.queryLen, numTables * subDim)
        let k = keyProj(masked)
        let vRaw = valueProj(masked)
        if let engramCache {
            return (k, engramCache.appendValues(vRaw, site: context.site, taps: taps, dilation: context.dilation))
        }
        let t = taps.asType(vRaw.dtype)
        var v = vRaw * t[0]
        for j in 1 ..< MirageMath.engramConvTaps {
            v = v + MirageMath.shiftRight(vRaw, offset: j * context.dilation) * t[j]
        }
        return (k, v)
    }
}
