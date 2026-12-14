import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class Qwen4QSACache: KVCache, Qwen4PLEHistoryCache {
    public static let maximumRewind = 16

    private struct Checkpoint {
        let offset: Int
        let compressedKeys: MLXArray?
        let tailKeys: MLXArray?
        let tailCos: MLXArray?
        let tailSin: MLXArray?
    }

    public let compressRatio: Int
    public var offset: Int = 0
    public var maxSize: Int? { nil }
    private var kv: KVCacheSimple
    fileprivate(set) public var compressedKeys: MLXArray?
    fileprivate(set) public var tailKeys: MLXArray?
    fileprivate(set) public var tailCos: MLXArray?
    fileprivate(set) public var tailSin: MLXArray?
    private var checkpoints: [Checkpoint] = []
    package var pleHistory = Qwen4PLETokenHistory()

    public init(compressRatio: Int = 16) {
        self.compressRatio = max(1, compressRatio)
        self.kv = KVCacheSimple()
    }

    var attentionStorage: [MLXArray] { kv.innerState() }

    public func innerState() -> [MLXArray] {
        kv.innerState() + [compressedKeys, tailKeys, tailCos, tailSin].compactMap { $0 }
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let pair = kv.update(keys: keys, values: values)
        self.offset = kv.offset
        return pair
    }

    public var isTrimmable: Bool { false }

    public func isTrimmable(after positions: Int) -> Bool {
        positions >= 0 && positions <= Self.maximumRewind
    }

    func prepareStepCheckpoints(tokenCount: Int, pastOffset: Int) {
        if tokenCount == 1 {
            if checkpoints.isEmpty {
                resetCheckpoints(savingCurrent: true)
            }
            return
        }
        let recordStep = tokenCount <= Self.maximumRewind && pastOffset > 0
        resetCheckpoints(savingCurrent: recordStep)
    }

    func resetCheckpoints(savingCurrent: Bool) {
        checkpoints.removeAll(keepingCapacity: true)
        if savingCurrent {
            checkpoints.append(Checkpoint(
                offset: offset,
                compressedKeys: compressedKeys,
                tailKeys: tailKeys,
                tailCos: tailCos,
                tailSin: tailSin
            ))
        }
    }

    func pushCheckpoint(at stepOffset: Int? = nil) {
        checkpoints.append(Checkpoint(
            offset: stepOffset ?? offset,
            compressedKeys: compressedKeys,
            tailKeys: tailKeys,
            tailCos: tailCos,
            tailSin: tailSin
        ))
        let limit = Self.maximumRewind + 1
        if checkpoints.count > limit {
            checkpoints.removeFirst(checkpoints.count - limit)
        }
    }

    @discardableResult
    public func trim(_ n: Int) -> Int {
        guard n > 0, checkpoints.count > n else { return 0 }
        let trimmed = kv.trim(n)
        guard trimmed == n else { return 0 }
        checkpoints.removeLast(n)
        guard let restored = checkpoints.last else { return 0 }
        offset = restored.offset
        compressedKeys = restored.compressedKeys
        tailKeys = restored.tailKeys
        tailCos = restored.tailCos
        tailSin = restored.tailSin
        pleHistory.trim(trimmed)
        return trimmed
    }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        kv.makeMask(n: n, windowSize: windowSize, returnArray: returnArray)
    }

    public func copy() -> any KVCache {
        let cloned = Qwen4QSACache(compressRatio: compressRatio)
        let kvState = kv.state
        if !kvState.isEmpty {
            cloned.kv.state = kvState.map { contiguous($0) }
        }
        cloned.offset = kv.offset
        cloned.compressedKeys = compressedKeys?[.ellipsis]
        cloned.tailKeys = tailKeys?[.ellipsis]
        cloned.tailCos = tailCos?[.ellipsis]
        cloned.tailSin = tailSin?[.ellipsis]
        cloned.pleHistory = pleHistory
        return cloned
    }

    public var state: [MLXArray] {
        get {
            kv.state + [compressedKeys, tailKeys, tailCos, tailSin].compactMap { $0 }
        }
        set {
            guard newValue.count >= 2 else {
                kv = KVCacheSimple()
                offset = 0
                (compressedKeys, tailKeys, tailCos, tailSin) = (nil, nil, nil, nil)
                return
            }
            kv.state = [newValue[0], newValue[1]]
            offset = kv.offset
            let tailCount = newValue.count - 2
            compressedKeys = (tailCount == 1 || tailCount == 4) ? newValue[2] : nil
            let tailStart = (tailCount == 4) ? 3 : 2
            if tailCount >= 3 {
                tailKeys = newValue[tailStart]
                tailCos = newValue[tailStart + 1]
                tailSin = newValue[tailStart + 2]
            } else {
                (tailKeys, tailCos, tailSin) = (nil, nil, nil)
            }
            checkpoints.removeAll()
        }
    }

    public var metaState: [String] {
        get {
            ["\(offset)", "\(compressRatio)", compressedKeys != nil ? "1" : "0", tailKeys != nil ? "1" : "0"]
                + (pleHistory.encodedMeta().map { [$0] } ?? [])
        }
        set {
            if newValue.count >= 2, let ratio = Int(newValue[1]), ratio != compressRatio {
                assertionFailure("Mismatched Qwen4QSACache compressRatio in metaState")
            }
            pleHistory.decodeMeta(from: newValue)
        }
    }

    func appendIndexerStates(
        keys: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        compressBlock: (MLXArray, MLXArray, MLXArray) -> MLXArray
    ) -> MLXArray? {
        if let baseCheckpoint = checkpoints.last, !checkpoints.isEmpty {
            let steps = keys.dim(1)
            if steps == 1 && Qwen4AttentionDecode.enabled {
                let result = appendIndexerChunk(keys: keys, cos: cos, sin: sin, compressBlock: compressBlock)
                pushCheckpoint(at: baseCheckpoint.offset + 1)
                return result
            }
            for idx in 0 ..< steps {
                let kSlice = keys[0..., idx ..< (idx + 1), 0...]
                let cSlice = cos[0..., idx ..< (idx + 1), 0...]
                let sSlice = sin[0..., idx ..< (idx + 1), 0...]
                _ = appendIndexerChunk(keys: kSlice, cos: cSlice, sin: sSlice, compressBlock: compressBlock)
                pushCheckpoint(at: baseCheckpoint.offset + idx + 1)
            }
            return compressedKeys
        }
        return appendIndexerChunk(keys: keys, cos: cos, sin: sin, compressBlock: compressBlock)
    }
}

extension Qwen4QSACache {
    func appendDecodeGroup(_ key: MLXArray, norm: Qwen4RMSNorm) -> MLXArray? {
        guard Qwen4IndexSelection.supportsCompression(key, norm: norm), compressRatio == 4,
              let tail = tailKeys, tail.shape == [1, 3, 128], tail.dtype == key.dtype,
              let cos = tailCos, cos.shape == [1, 3, 64], cos.dtype == key.dtype,
              let sin = tailSin, sin.shape == cos.shape, sin.dtype == key.dtype else { return nil }
        let group = Qwen4IndexSelection.compress(tail, key, norm.weight, cos, sin)
        let result = compressedKeys.map { concatenated([$0, group], axis: 1) } ?? group
        compressedKeys = result
        (tailKeys, tailCos, tailSin) = (nil, nil, nil)
        if let last = checkpoints.last { pushCheckpoint(at: last.offset + 1) }
        return result
    }

    private func appendIndexerChunk(
        keys: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        compressBlock: (MLXArray, MLXArray, MLXArray) -> MLXArray
    ) -> MLXArray? {
        let (allK, allCos, allSin) = Self.mergeTail(
            tail: (tailKeys, tailCos, tailSin),
            incoming: (keys, cos, sin)
        )
        let total = allK.dim(1)
        let newGroups = total / compressRatio
        let completeCount = newGroups * compressRatio
        if newGroups > 0 {
            let blocksK = allK[0..., ..<completeCount, 0...]
                .reshaped(allK.dim(0), newGroups, compressRatio, allK.dim(2))
            let blocksCos = allCos[0..., ..<completeCount, 0...]
                .reshaped(allCos.dim(0), newGroups, compressRatio, allCos.dim(2))[0..., 0..., 0, 0...]
            let blocksSin = allSin[0..., ..<completeCount, 0...]
                .reshaped(allSin.dim(0), newGroups, compressRatio, allSin.dim(2))[0..., 0..., 0, 0...]
            let compressed = compressBlock(blocksK, blocksCos, blocksSin)
            compressedKeys = compressedKeys.map { concatenated([$0, compressed], axis: 1) } ?? compressed
        }
        if total > completeCount {
            tailKeys = contiguous(allK[0..., completeCount..., 0...])
            tailCos = contiguous(allCos[0..., completeCount..., 0...])
            tailSin = contiguous(allSin[0..., completeCount..., 0...])
        } else {
            (tailKeys, tailCos, tailSin) = (nil, nil, nil)
        }
        return compressedKeys
    }

    private static func mergeTail(
        tail: (MLXArray?, MLXArray?, MLXArray?),
        incoming: (MLXArray, MLXArray, MLXArray)
    ) -> (MLXArray, MLXArray, MLXArray) {
        let b = incoming.0.dim(0)
        let cosExpanded = incoming.1.dim(0) == b ? incoming.1 : broadcast(incoming.1, to: [b, incoming.1.dim(1), incoming.1.dim(2)])
        let sinExpanded = incoming.2.dim(0) == b ? incoming.2 : broadcast(incoming.2, to: [b, incoming.2.dim(1), incoming.2.dim(2)])
        guard let tk = tail.0, let tc = tail.1, let ts = tail.2 else {
            return (incoming.0, cosExpanded, sinExpanded)
        }
        return (
            concatenated([tk, incoming.0], axis: 1),
            concatenated([tc, cosExpanded], axis: 1),
            concatenated([ts, sinExpanded], axis: 1)
        )
    }
}

package final class Qwen4QSAIndexer: Module {
    let nHeads: Int
    let kvHeads: Int
    let headDim: Int
    let tokenBudget: Int
    let compressRatio: Int

    @ModuleInfo(key: "index_qk_proj") var indexQKProj: Linear
    @ModuleInfo(key: "q_layernorm") var qLayerNorm: Qwen4RMSNorm
    @ModuleInfo(key: "k_layernorm") var kLayerNorm: Qwen4RMSNorm

    package init(_ config: Qwen4Configuration) {
        self.nHeads = config.indexerNHeads
        self.kvHeads = config.indexerKVHeads
        self.headDim = config.indexerHeadDim
        self.tokenBudget = config.indexerBudget
        self.compressRatio = config.indexerCompressRatio
        self._indexQKProj.wrappedValue = Linear(
            config.hiddenSize,
            (nHeads + kvHeads) * headDim,
            bias: false
        )
        self._qLayerNorm.wrappedValue = Qwen4RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        self._kLayerNorm.wrappedValue = Qwen4RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        super.init()
    }

    package func selectMask(
        hiddenStates: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        pastOffset: Int,
        kvLength: Int,
        cache: Qwen4QSACache?
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        let b = hiddenStates.dim(0)
        let s = hiddenStates.dim(1)
        let qk = indexQKProj(hiddenStates)
        let qDim = nHeads * headDim
        let qRaw = qk[0..., 0..., ..<qDim].reshaped(b, s, nHeads, headDim)
        let kRaw = qk[0..., 0..., qDim...]
        let qRot = Qwen4RotaryEmbedding.apply(to: qLayerNorm(qRaw), cos: cos, sin: sin, unsqueezeAxis: 2)

        let compressed = compressedBlocks(kRaw: kRaw, cos: cos, sin: sin, batch: b, cache: cache)
        let totalPositions = pastOffset + s
        guard totalPositions > tokenBudget + compressRatio - 1, let compressed else {
            return s == 1 ? .none : .causal
        }
        let boolMask = sparseMask(
            queries: qRot,
            compressedKeys: compressed,
            pastOffset: pastOffset,
            kvLength: kvLength
        )
        return .array(boolMask)
    }

    func decodeMask(
        queries: MLXArray, keys: MLXArray, cos: MLXArray, sin: MLXArray, cache: Qwen4QSACache
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        let compressed = cache.appendDecodeGroup(keys, norm: kLayerNorm)
            ?? compressedBlocks(kRaw: keys, cos: cos, sin: sin, batch: 1, cache: cache)
        guard cache.offset > tokenBudget + compressRatio - 1, let compressed else { return .none }
        if tokenBudget == 2048, compressRatio == 4,
           let mask = Qwen4IndexSelection.select(queries, keys: compressed, length: cache.offset) {
            return .array(mask)
        }
        return .array(sparseMask(
            queries: queries, compressedKeys: compressed, pastOffset: cache.offset - 1, kvLength: cache.offset))
    }

    private func compressedBlocks(
        kRaw: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        batch: Int,
        cache: Qwen4QSACache?
    ) -> MLXArray? {
        if let cache {
            return cache.appendIndexerStates(keys: kRaw, cos: cos, sin: sin) { blocks, gCos, gSin in
                compressGroupTensor(blocks, groupCos: gCos, groupSin: gSin)
            }
        }
        let complete = (kRaw.dim(1) / compressRatio) * compressRatio
        guard complete > 0 else { return nil }
        let g = complete / compressRatio
        let blocks = kRaw[0..., ..<complete, 0...].reshaped(batch, g, compressRatio, headDim)
        let cosExp = cos.dim(0) == batch ? cos : broadcast(cos, to: [batch, cos.dim(1), cos.dim(2)])
        let sinExp = sin.dim(0) == batch ? sin : broadcast(sin, to: [batch, sin.dim(1), sin.dim(2)])
        let gCos = cosExp[0..., ..<complete, 0...].reshaped(batch, g, compressRatio, cos.dim(2))[0..., 0..., 0, 0...]
        let gSin = sinExp[0..., ..<complete, 0...].reshaped(batch, g, compressRatio, sin.dim(2))[0..., 0..., 0, 0...]
        return compressGroupTensor(blocks, groupCos: gCos, groupSin: gSin)
    }

    private func compressGroupTensor(_ blocks: MLXArray, groupCos: MLXArray, groupSin: MLXArray) -> MLXArray {
        let pooled = blocks.asType(.float32).mean(axis: 2).asType(blocks.dtype)
        let normed = kLayerNorm(pooled)
        let rotated = Qwen4RotaryEmbedding.apply(
            to: normed.expandedDimensions(axis: 2),
            cos: groupCos,
            sin: groupSin,
            unsqueezeAxis: 2
        )
        return rotated.squeezed(axis: 2)
    }

    private func sparseMask(
        queries: MLXArray,
        compressedKeys: MLXArray,
        pastOffset: Int,
        kvLength: Int
    ) -> MLXArray {
        let b = queries.dim(0)
        let s = queries.dim(1)
        let gTotal = compressedKeys.dim(1)
        let scale = 1.0 / Float(headDim).squareRoot()
        let rawScores = matmul(
            queries.asType(.float32),
            compressedKeys.asType(.float32).swappedAxes(-1, -2).expandedDimensions(axis: 1)
        )
        let scores = maximum(rawScores, 0).sum(axis: -2) * scale

        if Qwen4DecodeMask.enabled, !training, b == 1, s == 1, compressRatio == 4, tokenBudget == 2048,
           kvLength == pastOffset + 1, kvLength <= 16384, gTotal == kvLength / 4, gTotal >= 512,
           Device.defaultDevice() == .gpu {
            return Qwen4DecodeMask.mask(scores: scores, length: kvLength)
        }
        let linds = MLXArray(Int32(pastOffset) ..< Int32(pastOffset + s)).reshaped(1, s, 1)
        let queryCounts = linds + 1
        let completeGroups = MLX.floorDivide(queryCounts, Int32(compressRatio))
        let groupIds = MLXArray(Int32(0) ..< Int32(gTotal)).reshaped(1, 1, gTotal)
        let validGroups = broadcast(groupIds .< completeGroups, to: [b, s, gTotal])
        let maskedScores = MLX.where(validGroups, scores, MLXArray(-Float.infinity))

        let groupBudget = min(max(1, tokenBudget / compressRatio), gTotal)
        let topIdx = argSort(-maskedScores, axis: -1)[0..., 0..., ..<groupBudget]
        let validSelected = takeAlong(validGroups, topIdx, axis: -1)
        let selectedGroups = putAlong(
            MLXArray.zeros([b, s, gTotal], dtype: .bool),
            topIdx,
            values: validSelected,
            axis: -1
        )
        let expandedBlocks = repeated(selectedGroups, count: compressRatio, axis: -1)
        let blockCover = gTotal * compressRatio
        let paddedBlocks: MLXArray
        if blockCover < kvLength {
            let tailPad = MLXArray.zeros([b, s, kvLength - blockCover], dtype: .bool)
            paddedBlocks = concatenated([expandedBlocks, tailPad], axis: -1)
        } else {
            paddedBlocks = expandedBlocks[0..., 0..., ..<kvLength]
        }

        let kPos = MLXArray(Int32(0) ..< Int32(kvLength)).reshaped(1, 1, kvLength)
        let tailStart = completeGroups * Int32(compressRatio)
        let tailMask = (kPos .>= tailStart) & (kPos .< queryCounts)
        return (paddedBlocks | tailMask).expandedDimensions(axis: 1)
    }
}

package final class Qwen4Attention: Module {
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: Qwen4RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: Qwen4RMSNorm
    @ModuleInfo(key: "indexer") var indexer: Qwen4QSAIndexer

    package init(_ config: Qwen4Configuration) {
        self.numHeads = config.numAttentionHeads
        self.numKVHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.scale = pow(Float(headDim), -0.5)

        self._qProj.wrappedValue = Linear(config.hiddenSize, numHeads * headDim * 2, bias: config.attentionBias)
        self._kProj.wrappedValue = Linear(config.hiddenSize, numKVHeads * headDim, bias: config.attentionBias)
        self._vProj.wrappedValue = Linear(config.hiddenSize, numKVHeads * headDim, bias: config.attentionBias)
        self._oProj.wrappedValue = Linear(numHeads * headDim, config.hiddenSize, bias: config.attentionBias)
        self._qNorm.wrappedValue = Qwen4RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        self._kNorm.wrappedValue = Qwen4RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        self._indexer.wrappedValue = Qwen4QSAIndexer(config)
        super.init()
    }

    package func callAsFunction(
        _ hiddenStates: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        cache: KVCache?,
        layerIdx: Int = 0,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        if Qwen4AttentionDecode.enabled, probe == nil, let cache = cache as? Qwen4QSACache,
           let result = decodeAttention(hiddenStates, cos: cos, sin: sin, cache: cache) {
            return result
        }
        return standardAttention(hiddenStates, cos: cos, sin: sin, cache: cache, layerIdx: layerIdx, probe: probe)
    }

    private func standardAttention(
        _ hiddenStates: MLXArray, cos: MLXArray, sin: MLXArray, cache: KVCache?, layerIdx: Int, probe: (any ForwardProbe)?
    ) -> MLXArray {
        let b = hiddenStates.dim(0)
        let s = hiddenStates.dim(1)

        let qGate = qProj(hiddenStates).reshaped(b, s, numHeads, headDim * 2)
        let qRaw = qGate[0..., 0..., 0..., ..<headDim]
        let gate = qGate[0..., 0..., 0..., headDim...].reshaped(b, s, numHeads * headDim)

        let qNormed = qNorm(qRaw).transposed(0, 2, 1, 3)
        let kNormed = kNorm(kProj(hiddenStates).reshaped(b, s, numKVHeads, headDim)).transposed(0, 2, 1, 3)
        let v = vProj(hiddenStates).reshaped(b, s, numKVHeads, headDim).transposed(0, 2, 1, 3)

        let qRot = Qwen4RotaryEmbedding.apply(to: qNormed, cos: cos, sin: sin, unsqueezeAxis: 1)
        let kRot = Qwen4RotaryEmbedding.apply(to: kNormed, cos: cos, sin: sin, unsqueezeAxis: 1)

        let pastOffset = cache?.offset ?? 0
        if let qsaCache = cache as? Qwen4QSACache {
            qsaCache.prepareStepCheckpoints(tokenCount: s, pastOffset: pastOffset)
        }
        let (keys, values) = cache?.update(keys: kRot, values: v) ?? (kRot, v)
        let qsaMask = indexer.selectMask(
            hiddenStates: hiddenStates,
            cos: cos,
            sin: sin,
            pastOffset: pastOffset,
            kvLength: keys.dim(2),
            cache: cache as? Qwen4QSACache
        )

        var attended: MLXArray
        if let probe, probe.wantsAttention(layer: layerIdx) {
            attended = Qwen4ForwardProbe.explicitAttention(
                Qwen4ForwardProbe.AttentionInputs(
                    queries: qRot, keys: keys, values: values, scale: scale, mask: qsaMask
                ),
                layerIdx: layerIdx,
                probe: probe
            )
        } else {
            attended = MLXFast.scaledDotProductAttention(
                queries: qRot,
                keys: keys,
                values: values,
                scale: scale,
                mask: qsaMask
            )
        }
        if let probe {
            attended = Qwen4ForwardProbe.applyHeadMask(attended, layerIdx: layerIdx, probe: probe)
        }
        let out = attended.transposed(0, 2, 1, 3).reshaped(b, s, numHeads * headDim)
        return oProj(out * sigmoid(gate))
    }
}
