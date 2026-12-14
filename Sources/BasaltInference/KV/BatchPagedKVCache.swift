import BasaltCore
import Foundation
import MLX
import MLXLMCommon

final class BatchPagedKVCache: KVCacheAttentionProtocol {
    typealias BlockID = KVBlockTable.BlockID
    typealias SequenceID = KVBlockTable.SequenceID

    let blockTokens: Int
    let requiresAttentionThroughCache: Bool
    private(set) var table: KVBlockTable
    private(set) var sequences: [SequenceID] = []
    private var poolK: MLXArray?
    private var poolV: MLXArray?
    private var physicalSlot: [BlockID: Int] = [:]
    private var freePhysicalSlots: [Int] = []
    private var nextPhysicalSlot = 0
    private var primarySourceID: UInt64?
    private var primarySharedK: MLXArray?
    private var primarySharedV: MLXArray?
    private var primaryBlockByIndex: [Int: BlockID] = [:]
    private var primaryIndexByBlock: [BlockID: Int] = [:]
    private var secondaryBlockByOrigin: [PagedKVPool.SharedOrigin: BlockID] = [:]
    private var secondaryOriginByBlock: [BlockID: PagedKVPool.SharedOrigin] = [:]
    private var allKeysEqualValues = true
    private var cachedBlockTable: MLXArray?
    private(set) var metalDecodeSteps = 0

    init(
        blockTokens: Int = KVBlockTable.defaultBlockTokens,
        requiresAttentionThroughCache: Bool = true
    ) {
        self.blockTokens = max(1, blockTokens)
        self.requiresAttentionThroughCache = requiresAttentionThroughCache
        self.table = KVBlockTable(blockTokens: self.blockTokens)
    }

    var offset: Int { sequences.map { table.tokens(of: $0) }.max() ?? 0 }
    var maxSize: Int? { nil }
    var isTrimmable: Bool { false }
    var allocatedPhysicalSlots: Int { physicalSlot.count }
    var primaryZeroCopyBlocks: Int { primaryIndexByBlock.count }
    var hasPrimarySharedPrefix: Bool { primarySharedK != nil }

    var ropeOffset: RoPEOffset {
        let lens = sequences.map { table.tokens(of: $0) }
        if let first = lens.first, lens.allSatisfy({ $0 == first }) { return .scalar(first) }
        return .batch(MLXArray(lens.map(Int32.init)))
    }

    func innerState() -> [MLXArray] { [poolK, poolV].compactMap { $0 } }

    var state: [MLXArray] {
        get {
            guard !sequences.isEmpty else { return [] }
            let (k, v) = gatheredDenseBatch()
            return [k, v]
        }
        set { preconditionFailure("BatchPagedKVCache is built by append(_:), not restored from state") }
    }

    var metaState: [String] {
        get { [] }
        set { preconditionFailure("BatchPagedKVCache is built by append(_:), not restored from state") }
    }

    func trim(_ n: Int) -> Int { 0 }

    func copy() -> any KVCache { preconditionFailure("BatchPagedKVCache is owned by one BatchedDecoder and never copied") }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if requiresAttentionThroughCache, n == 1, !returnArray, windowSize == nil { return .none }
        let width = offset
        let leftPadding = sequences.map { width - table.tokens(of: $0) }
        if n == 1, !returnArray, windowSize == nil, leftPadding.allSatisfy({ $0 == 0 }) { return .none }
        let causal = createCausalMask(n: n, offset: width, windowSize: windowSize)
        let columns = MLXArray(Int32(0) ..< Int32(width + n))
        let padding = MLXArray(leftPadding.map(Int32.init)).reshaped(-1, 1, 1, 1)
        return .array(causal & (columns .>= padding))
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        ingestStep(keys: keys, values: values)
        return gatheredDenseBatch()
    }

    func updateAndAttend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        ingestStep(keys: keys, values: values)
        if queries.dim(2) == 1, Self.isDecodeMask(mask), let pk = poolK, let pv = poolV, pk.shape == pv.shape {
            let (bt, lens, maxLen) = buildBlockTable()
            let shared: PagedAttentionMetal.KVBuffers? = if let sk = primarySharedK, let sv = primarySharedV {
                PagedAttentionMetal.KVBuffers(keys: sk, values: sv)
            } else {
                nil
            }
            let inputs = PagedAttentionMetal.Inputs(
                queries: queries,
                pool: PagedAttentionMetal.KVBuffers(keys: pk, values: pv),
                shared: shared,
                layout: PagedAttentionMetal.BlockLayout(
                    blockTable: bt, seqLens: lens, maxSeqLen: maxLen, blockTokens: blockTokens),
                scale: scale,
                kEqV: allKeysEqualValues)
            if PagedAttentionMetal.supports(inputs) {
                metalDecodeSteps += 1
                return PagedAttentionMetal.decode(inputs)
            }
            if Device.defaultDevice() != .gpu {
                return PagedAttentionMetal.decode(inputs)
            }
        }
        let (allK, allV) = gatheredDenseBatch()
        return MLXFast.scaledDotProductAttention(
            queries: queries, keys: allK, values: allV, scale: scale, mask: resolvedFallbackMask(mask, queries: queries))
    }

    func append(_ joining: [any KVCache]) {
        for raw in joining {
            let unwrapped = (raw as? FusedPrefillD512KVCache)?.base ?? raw
            let seq = table.open()
            sequences.append(seq)
            if let paged = unwrapped as? PagedKVCache {
                ingestPaged(paged, into: seq)
            } else if let simple = unwrapped as? KVCacheSimple {
                let parts = simple.state
                if parts.count == 2, parts[0].dim(2) > 0 {
                    allKeysEqualValues = allKeysEqualValues && (parts[0] === parts[1])
                    appendSingleSequence(seq, keys: parts[0], values: parts[1])
                }
            }
        }
        cachedBlockTable = nil
    }

    func filter(rows kept: [Int]) {
        guard !kept.isEmpty else {
            reset()
            return
        }
        let keepSet = Set(kept)
        for (index, seq) in sequences.enumerated() where !keepSet.contains(index) {
            reclaim(table.release(seq))
        }
        sequences = kept.map { sequences[$0] }
        cachedBlockTable = nil
        if primaryIndexByBlock.isEmpty {
            primarySourceID = nil
            primarySharedK = nil
            primarySharedV = nil
        }
    }

    func reset() {
        table = KVBlockTable(blockTokens: blockTokens)
        sequences = []
        poolK = nil
        poolV = nil
        physicalSlot = [:]
        freePhysicalSlots = []
        nextPhysicalSlot = 0
        primarySourceID = nil
        primarySharedK = nil
        primarySharedV = nil
        primaryBlockByIndex = [:]
        primaryIndexByBlock = [:]
        secondaryBlockByOrigin = [:]
        secondaryOriginByBlock = [:]
        allKeysEqualValues = true
        cachedBlockTable = nil
    }
}

extension BatchPagedKVCache {
    private static func isDecodeMask(_ mask: MLXFast.ScaledDotProductAttentionMaskMode) -> Bool {
        switch mask {
        case .none, .causal: true
        default: false
        }
    }

    private func resolvedFallbackMask(
        _ mask: MLXFast.ScaledDotProductAttentionMaskMode, queries: MLXArray
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard case .none = mask else { return mask }
        let width = offset
        let leftPadding = sequences.map { width - table.tokens(of: $0) }
        guard leftPadding.contains(where: { $0 > 0 }) else { return .none }
        let n = queries.dim(2)
        let causal = createCausalMask(n: n, offset: width - n, windowSize: nil)
        let columns = MLXArray(Int32(0) ..< Int32(width))
        let padding = MLXArray(leftPadding.map(Int32.init)).reshaped(-1, 1, 1, 1)
        return .array(causal & (columns .>= padding))
    }

    private func ingestPaged(_ paged: PagedKVCache, into seq: SequenceID) {
        for block in paged.exportBlocks() {
            switch block {
            case .shared(let origin, let kBack, let vBack, let length):
                allKeysEqualValues = allKeysEqualValues && (kBack === vBack)
                ingestSharedBlock(origin: origin, kBack: kBack, vBack: vBack, length: length, into: seq)
            case .owned(let kBlock, let vBlock, let length):
                allKeysEqualValues = allKeysEqualValues && (kBlock === vBlock)
                let kValid = kBlock.dim(2) == length ? kBlock : kBlock[.ellipsis, ..<length, 0...]
                let vValid = vBlock.dim(2) == length ? vBlock : vBlock[.ellipsis, ..<length, 0...]
                appendSingleSequence(seq, keys: kValid, values: vValid)
            }
        }
    }

    private func ingestSharedBlock(
        origin: PagedKVPool.SharedOrigin, kBack: MLXArray, vBack: MLXArray, length: Int, into seq: SequenceID
    ) {
        let canBePrimary = length == blockTokens
            && origin.range.lowerBound.isMultiple(of: blockTokens)
            && origin.range.upperBound <= kBack.dim(2)
            && kBack.dim(0) == 1 && vBack.dim(0) == 1
            && (primarySourceID == nil || primarySourceID == origin.sourceID)
        if canBePrimary {
            if primarySourceID == nil {
                primarySourceID = origin.sourceID
                primarySharedK = kBack.squeezed(axis: 0)
                primarySharedV = vBack.squeezed(axis: 0)
            }
            let sharedIdx = origin.range.lowerBound / blockTokens
            if let existing = primaryBlockByIndex[sharedIdx], table.attachShared(existing, tokens: length, to: seq) {
                return
            }
            if let blockID = table.borrow(length, into: seq) {
                primaryBlockByIndex[sharedIdx] = blockID
                primaryIndexByBlock[blockID] = sharedIdx
                return
            }
        }
        if length == blockTokens {
            if let existing = secondaryBlockByOrigin[origin], table.attachShared(existing, tokens: length, to: seq) {
                return
            }
            if let blockID = table.borrow(length, into: seq) {
                let kSlice = kBack[.ellipsis, origin.range, 0...]
                let vSlice = vBack[.ellipsis, origin.range, 0...]
                let slot = allocatePhysicalSlot(for: blockID)
                ensurePoolCapacity(nextPhysicalSlot, kTemplate: kSlice, vTemplate: vSlice)
                writeBlockSlice(slot: slot, at: 0, keys: kSlice, values: vSlice)
                secondaryBlockByOrigin[origin] = blockID
                secondaryOriginByBlock[blockID] = origin
                return
            }
        }
        let kSlice = kBack[.ellipsis, origin.range, 0...]
        let vSlice = vBack[.ellipsis, origin.range, 0...]
        appendSingleSequence(seq, keys: kSlice, values: vSlice)
    }

    private func ingestStep(keys: MLXArray, values: MLXArray) {
        let added = keys.dim(2)
        guard added > 0, !sequences.isEmpty else { return }
        allKeysEqualValues = allKeysEqualValues && (keys === values)
        if added == 1 {
            writeSingleTokenStep(keys: keys, values: values)
        } else {
            for row in sequences.indices {
                appendSingleSequence(
                    sequences[row],
                    keys: keys[row ..< (row + 1)],
                    values: values[row ..< (row + 1)])
            }
            cachedBlockTable = nil
        }
    }

    private func writeSingleTokenStep(keys: MLXArray, values: MLXArray) {
        let batch = sequences.count
        precondition(keys.dim(0) == batch && values.dim(0) == batch)
        var destBlocks = [Int32](repeating: 0, count: batch)
        var destSlots = [Int32](repeating: 0, count: batch)
        var cowCopies: [(from: BlockID, dstSlot: Int, tokens: Int)] = []
        var pendingFreed: [BlockID] = []
        var blockTableChanged = false

        for row in 0 ..< batch {
            let change = table.append(1, to: sequences[row])
            for write in change.writes {
                switch write {
                case .copy(let from, let to, let tokens):
                    let dstSlot = allocatePhysicalSlot(for: to)
                    cowCopies.append((from: from, dstSlot: dstSlot, tokens: tokens))
                    blockTableChanged = true
                case .fill(let block, let at, _):
                    let slot: Int
                    if let existing = physicalSlot[block] {
                        slot = existing
                    } else {
                        slot = allocatePhysicalSlot(for: block)
                        blockTableChanged = true
                    }
                    destBlocks[row] = Int32(slot)
                    destSlots[row] = Int32(at)
                }
            }
            pendingFreed.append(contentsOf: change.freed)
        }

        ensurePoolCapacity(nextPhysicalSlot, kTemplate: keys, vTemplate: values)
        for copy in cowCopies { copyIntoPhysicalSlot(from: copy.from, dstSlot: copy.dstSlot, tokens: copy.tokens) }
        reclaim(pendingFreed)

        let bIdx = MLXArray(destBlocks)
        let sIdx = MLXArray(destSlots)
        guard let kPool = poolK, let vPool = poolV else {
            preconditionFailure("BatchPagedKVCache pool buffers not initialized")
        }
        poolK = nil
        poolV = nil
        kPool[bIdx, 0..., sIdx, 0...] = keys.squeezed(axis: 2)
        vPool[bIdx, 0..., sIdx, 0...] = values.squeezed(axis: 2)
        poolK = kPool
        poolV = vPool
        if blockTableChanged { cachedBlockTable = nil }
    }
}

extension BatchPagedKVCache {
    private func appendSingleSequence(_ seq: SequenceID, keys: MLXArray, values: MLXArray) {
        let count = keys.dim(2)
        guard count > 0 else { return }
        let change = table.append(count, to: seq)
        var cowCopies: [(from: BlockID, dstSlot: Int, tokens: Int)] = []
        var fills: [(slot: Int, at: Int, source: Range<Int>)] = []
        for write in change.writes {
            switch write {
            case .copy(let from, let to, let tokens):
                cowCopies.append((from: from, dstSlot: allocatePhysicalSlot(for: to), tokens: tokens))
            case .fill(let block, let at, let source):
                let slot = physicalSlot[block] ?? allocatePhysicalSlot(for: block)
                fills.append((slot: slot, at: at, source: source))
            }
        }
        ensurePoolCapacity(nextPhysicalSlot, kTemplate: keys, vTemplate: values)
        for copy in cowCopies { copyIntoPhysicalSlot(from: copy.from, dstSlot: copy.dstSlot, tokens: copy.tokens) }
        reclaim(change.freed)
        for fill in fills {
            let kPart = fill.source.count == count ? keys : keys[.ellipsis, fill.source, 0...]
            let vPart = fill.source.count == count ? values : values[.ellipsis, fill.source, 0...]
            writeBlockSlice(slot: fill.slot, at: fill.at, keys: kPart, values: vPart)
        }
    }

    private func allocatePhysicalSlot(for block: BlockID) -> Int {
        if let existing = physicalSlot[block] { return existing }
        let slot: Int
        if let reused = freePhysicalSlots.popLast() {
            slot = reused
        } else {
            slot = nextPhysicalSlot
            nextPhysicalSlot += 1
        }
        physicalSlot[block] = slot
        return slot
    }

    private func ensurePoolCapacity(_ needed: Int, kTemplate: MLXArray, vTemplate: MLXArray) {
        let current = poolK?.dim(0) ?? 0
        guard needed > current else { return }
        let growChunk = max(8, sequences.count * 2)
        let target = ((needed + growChunk - 1) / growChunk) * growChunk
        let kExtra = MLXArray.zeros(
            [target - current, kTemplate.dim(1), blockTokens, kTemplate.dim(3)],
            dtype: kTemplate.dtype)
        let vExtra = MLXArray.zeros(
            [target - current, vTemplate.dim(1), blockTokens, vTemplate.dim(3)],
            dtype: vTemplate.dtype)
        if let existingK = poolK, let existingV = poolV {
            poolK = nil
            poolV = nil
            poolK = concatenated([existingK, kExtra], axis: 0)
            poolV = concatenated([existingV, vExtra], axis: 0)
        } else {
            poolK = kExtra
            poolV = vExtra
        }
    }

    private func writeBlockSlice(slot: Int, at offset: Int, keys: MLXArray, values: MLXArray) {
        let count = keys.dim(2)
        guard let kPool = poolK, let vPool = poolV else {
            preconditionFailure("BatchPagedKVCache pool buffers not initialized")
        }
        poolK = nil
        poolV = nil
        kPool[slot, 0..., offset ..< (offset + count), 0...] = keys.squeezed(axis: 0)
        vPool[slot, 0..., offset ..< (offset + count), 0...] = values.squeezed(axis: 0)
        poolK = kPool
        poolV = vPool
    }

    private func copyIntoPhysicalSlot(from sourceBlock: BlockID, dstSlot: Int, tokens: Int) {
        guard tokens > 0, let kPool = poolK, let vPool = poolV else { return }
        poolK = nil
        poolV = nil
        if let sharedIdx = primaryIndexByBlock[sourceBlock], let sk = primarySharedK, let sv = primarySharedV {
            let start = sharedIdx * blockTokens
            kPool[dstSlot, 0..., ..<tokens, 0...] = sk[0..., start ..< (start + tokens), 0...]
            vPool[dstSlot, 0..., ..<tokens, 0...] = sv[0..., start ..< (start + tokens), 0...]
        } else if let srcSlot = physicalSlot[sourceBlock] {
            kPool[dstSlot, 0..., ..<tokens, 0...] = kPool[srcSlot, 0..., ..<tokens, 0...]
            vPool[dstSlot, 0..., ..<tokens, 0...] = vPool[srcSlot, 0..., ..<tokens, 0...]
        }
        poolK = kPool
        poolV = vPool
    }

    private func reclaim(_ freed: [BlockID]) {
        for block in freed {
            if let sharedIdx = primaryIndexByBlock.removeValue(forKey: block) {
                primaryBlockByIndex.removeValue(forKey: sharedIdx)
            }
            if let origin = secondaryOriginByBlock.removeValue(forKey: block) {
                secondaryBlockByOrigin.removeValue(forKey: origin)
            }
            if let slot = physicalSlot.removeValue(forKey: block) {
                freePhysicalSlots.append(slot)
            }
        }
    }
}

extension BatchPagedKVCache {
    private func buildBlockTable() -> (table: MLXArray, seqLens: MLXArray, maxSeqLen: Int) {
        let lens = sequences.map { table.tokens(of: $0) }
        let maxSeqLen = lens.max() ?? 0
        let seqLens = MLXArray(lens.map(Int32.init))
        if let cached = cachedBlockTable { return (cached, seqLens, maxSeqLen) }
        let maxBlocks = max(1, sequences.map { table.blocks(of: $0).count }.max() ?? 1)
        var flat = [Int32](repeating: 0, count: sequences.count * maxBlocks)
        for (row, seq) in sequences.enumerated() {
            for (index, block) in table.blocks(of: seq).enumerated() {
                if let sharedIdx = primaryIndexByBlock[block] {
                    flat[row * maxBlocks + index] = Int32(-(sharedIdx + 1))
                } else if let slot = physicalSlot[block] {
                    flat[row * maxBlocks + index] = Int32(slot)
                }
            }
        }
        let bt = MLXArray(flat, [sequences.count, maxBlocks])
        cachedBlockTable = bt
        return (bt, seqLens, maxSeqLen)
    }

    private func gatheredDenseBatch() -> (MLXArray, MLXArray) {
        let width = offset
        var keyRows: [MLXArray] = []
        var valueRows: [MLXArray] = []
        keyRows.reserveCapacity(sequences.count)
        valueRows.reserveCapacity(sequences.count)
        for seq in sequences {
            let (kRow, vRow) = gatherSequence(seq)
            let pad = width - kRow.dim(2)
            keyRows.append(Self.leftPadded(kRow, by: pad))
            valueRows.append(Self.leftPadded(vRow, by: pad))
        }
        return (concatenated(keyRows, axis: 0), concatenated(valueRows, axis: 0))
    }

    private func gatherSequence(_ seq: SequenceID) -> (MLXArray, MLXArray) {
        let ids = table.blocks(of: seq)
        let tail = table.tailTokens(of: seq)
        var kPieces: [MLXArray] = []
        var vPieces: [MLXArray] = []
        for (index, block) in ids.enumerated() {
            let used = index == ids.count - 1 ? tail : blockTokens
            if let sharedIdx = primaryIndexByBlock[block], let sk = primarySharedK, let sv = primarySharedV {
                let start = sharedIdx * blockTokens
                kPieces.append(sk[0..., start ..< (start + used), 0...].expandedDimensions(axis: 0))
                vPieces.append(sv[0..., start ..< (start + used), 0...].expandedDimensions(axis: 0))
            } else if let slot = physicalSlot[block], let pk = poolK, let pv = poolV {
                kPieces.append(pk[slot, 0..., ..<used, 0...].expandedDimensions(axis: 0))
                vPieces.append(pv[slot, 0..., ..<used, 0...].expandedDimensions(axis: 0))
            }
        }
        let kAll = kPieces.count == 1 ? kPieces[0] : concatenated(kPieces, axis: 2)
        let vAll = vPieces.count == 1 ? vPieces[0] : concatenated(vPieces, axis: 2)
        return (kAll, vAll)
    }

    private static func leftPadded(_ array: MLXArray, by count: Int) -> MLXArray {
        guard count > 0 else { return array }
        var shape = array.shape
        shape[2] = count
        return concatenated([MLXArray.zeros(shape, dtype: array.dtype), array], axis: 2)
    }

    func checkInvariants() -> [String] {
        var problems = table.checkInvariants()
        if Set(physicalSlot.values).count != physicalSlot.count {
            problems.append("duplicate physical pool slot assigned to two blocks")
        }
        if Set(freePhysicalSlots).count != freePhysicalSlots.count {
            problems.append("freePhysicalSlots contains duplicate entries")
        }
        if !Set(physicalSlot.values).isDisjoint(with: Set(freePhysicalSlots)) {
            problems.append("a physical pool slot is both live and free")
        }
        if physicalSlot.count + freePhysicalSlots.count != nextPhysicalSlot {
            problems.append("physical slot count mismatch")
        }
        if primaryBlockByIndex.count != primaryIndexByBlock.count {
            problems.append("primary shared block maps are out of sync")
        }
        if secondaryBlockByOrigin.count != secondaryOriginByBlock.count {
            problems.append("secondary shared block maps are out of sync")
        }
        for (block, _) in primaryIndexByBlock where physicalSlot[block] != nil {
            problems.append("block \(block) is both primary zero-copy and physical")
        }
        return problems
    }

    static func modelAttendsThroughCache(_ model: any LanguageModel) throws -> Bool {
        let caches = try model.newCache(parameters: nil).map {
            type(of: $0) == KVCacheSimple.self ? PagedAttentionProbeCache() : $0
        }
        let probes = caches.compactMap { $0 as? PagedAttentionProbeCache }
        guard !probes.isEmpty, !model.usesLatentMLACache, LeJEPABackbone.ownsAllLayerCaches(model, caches: caches) else {
            return false
        }
        _ = model(LMInput.Text(tokens: MLXArray([Int32(0)]).reshaped(1, 1)), cache: caches, state: nil)
        return probes.allSatisfy { !$0.materializedForCaller && $0.attendedThroughCache }
    }
}

private final class PagedAttentionProbeCache: KVCacheAttentionProtocol {
    private let base = KVCacheSimple()
    private(set) var materializedForCaller = false
    private(set) var attendedThroughCache = false

    var requiresAttentionThroughCache: Bool { true }
    var offset: Int { base.offset }
    var maxSize: Int? { nil }
    var isTrimmable: Bool { true }

    func innerState() -> [MLXArray] { base.innerState() }

    var state: [MLXArray] {
        get { base.state }
        set { base.state = newValue }
    }

    var metaState: [String] {
        get { base.metaState }
        set { base.metaState = newValue }
    }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        base.makeMask(n: n, windowSize: windowSize, returnArray: returnArray)
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        materializedForCaller = true
        return base.update(keys: keys, values: values)
    }

    func updateAndAttend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        attendedThroughCache = true
        let (k, v) = base.update(keys: keys, values: values)
        return MLXFast.scaledDotProductAttention(queries: queries, keys: k, values: v, scale: scale, mask: mask)
    }

    @discardableResult
    func trim(_ n: Int) -> Int { base.trim(n) }

    func copy() -> any KVCache { PagedAttentionProbeCache() }
}
