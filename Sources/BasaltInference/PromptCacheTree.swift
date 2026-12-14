import Foundation
import MLX
import MLXLMCommon
import BasaltCore
import Synchronization

final class PromptCache {
    let layers: [KVCache]
    var state: LMOutput.State?

    init(_ layers: [KVCache]) {
        self.layers = layers
    }

    var tokenCount: Int {
        layers.map(\.offset).min() ?? 0
    }

    var byteCount: ByteCount {
        layers.reduce(ByteCount.zero) { total, layer in
            total + ByteCount(layer.innerState().reduce(0) { $0 + $1.nbytes })
        }
    }

    var isSharable: Bool {
        !layers.isEmpty && layers.allSatisfy(\.holdsWholeContext)
    }
}

final class PromptCacheNode {
    private static let nextLayersID = Synchronization::Atomic<UInt64>(1)

    static func allocateLayersID() -> UInt64 {
        nextLayersID.wrappingAdd(1, ordering: .relaxed).oldValue
    }

    var tokens: [Int]
    var layers: [[MLXArray]] {
        didSet { layersID = Self.allocateLayersID() }
    }
    private(set) var layersID: UInt64
    var snapshot: RecurrentSnapshot?
    var children: [Int: PromptCacheNode] = [:]
    weak var parent: PromptCacheNode?
    var lastUse: Int
    var pins = 0
    var orphanOffset: Int?

    init(tokens: [Int], layers: [[MLXArray]], lastUse: Int) {
        self.tokens = tokens
        self.layers = layers
        self.layersID = Self.allocateLayersID()
        self.lastUse = lastUse
    }

    var bytes: ByteCount {
        ByteCount(layers.joined().reduce(0) { $0 + $1.nbytes })
            + (snapshot?.bytes ?? 0)
    }
}

struct PromptCacheLease: ~Copyable {
    let cache: PromptCache
    let reusedTokens: Int
    let pinned: PromptCacheNode

    deinit {
        pinned.pins -= 1
    }
}

final class PromptCacheLeaseSlot {
    let lease: PromptCacheLease?

    init(_ lease: consuming PromptCacheLease?) {
        self.lease = lease
    }
}

struct PromptCacheTree {
    typealias Step = (node: PromptCacheNode, used: Int)

    static let maxLeaves = 4096

    private(set) var byteBudget: ByteCount
    let leafLimit: Int
    private(set) var anchorLimit: Int
    private(set) var snapshotByteBudget: ByteCount?
    private(set) var roots: [String: PromptCacheNode] = [:]
    private(set) var byteCount: ByteCount = 0
    private(set) var snapshotByteCount: ByteCount = 0
    private(set) var leafCount = 0
    private(set) var hits = 0
    private(set) var misses = 0
    private(set) var rowTemplates: [Int: KEqVRowKVCache] = [:]
    private(set) var evictions = 0
    private(set) var retokenizedMismatches = 0
    var reported = (hits: 0, misses: 0, evictions: 0, entries: 0, tokens: 0, bytes: Int64(0), retokenized: 0)
    private var clock = 0
    var tieredKV: TieredPromptCacheTracker
    var pagedKV = PagedKVUsage()
    var sharedA = SharedAPrefixTrie()
    var prefixPins: PrefixPinStore

    init(
        byteBudget: ByteCount,
        leafLimit: Int = PromptCacheTree.maxLeaves,
        anchorLimit: Int = 1,
        snapshotByteBudget: ByteCount? = nil,
        prefixPinPolicy: PrefixPinPolicy = .disabled
    ) {
        (self.byteBudget, self.leafLimit, self.anchorLimit, self.snapshotByteBudget) = (byteBudget, leafLimit, anchorLimit, snapshotByteBudget)
        self.tieredKV = TieredPromptCacheTracker(ramBudgetBytes: byteBudget.rawValue)
        self.prefixPins = PrefixPinStore(policy: prefixPinPolicy)
    }

    func storedPrefix(of tokens: [Int], in namespace: String) -> Int {
        roots[namespace].map { Self.walk(from: $0, along: tokens).reduce(0) { $0 + $1.used } } ?? 0
    }

    mutating func lease(_ namespace: String, for prompt: [Int], countsAccess: Bool = true, pagedBlockTokens: Int? = nil) -> PromptCacheLease? {
        guard let root = roots[namespace] else {
            if countsAccess { misses += 1 }
            return nil
        }
        let path = HybridPrefixSnapshot.restorable(Self.walk(from: root, along: Array(prompt.dropLast())))
        guard let last = path.last else {
            if countsAccess { misses += 1 }
            return nil
        }
        let deepest = last.node
        if countsAccess { hits += 1; tieredKV.recordLookup(namespace: namespace, tokens: Array(prompt.dropLast())) }
        touch(deepest, used: last.used, revive: countsAccess)
        deepest.pins += 1
        let layers = deepest.layers.indices.map { layer -> KVCache in
            if let recurrent = deepest.snapshot?.layers[layer] {
                return recurrent.copy()
            }
            if let pagedBlockTokens, let paged = PagedKVCache.borrowing(path, layer: layer, blockTokens: pagedBlockTokens) { return paged }
            let template = deepest.layers[layer].count == 1 ? rowTemplates[layer]?.emptied() : nil
            var cache: KVCache = template ?? KVCacheSimple()
            cache.state = deepest.layers[layer].indices.map { part in
                if path.count == 1 {
                    let slice = deepest.layers[layer][part]
                    return last.used == slice.dim(2) ? slice : slice[.ellipsis, ..<last.used, 0...]
                }
                return concatenated(path.map { $0.node.layers[layer][part][.ellipsis, ..<$0.used, 0...] }, axis: 2)
            }
            return cache
        }
        let cache = PromptCache(layers)
        cache.state = deepest.snapshot?.state
        return PromptCacheLease(
            cache: cache, reusedTokens: path.reduce(0) { $0 + $1.used }, pinned: deepest)
    }

    private mutating func retireSnapshots(above node: PromptCacheNode) {
        guard node.snapshot != nil else { return }
        var kept = 0
        var current = node.parent
        while let ancestor = current, !ancestor.tokens.isEmpty {
            current = ancestor.parent
            guard ancestor.snapshot != nil else { continue }
            guard kept == anchorLimit else {
                kept += 1
                continue
            }
            guard ancestor.children.count == 1, ancestor.pins == 0 else { continue }
            dropSnapshot(ancestor)
        }
    }

    private mutating func dropSnapshot(_ node: PromptCacheNode) {
        let dropped = node.snapshot?.bytes ?? 0
        byteCount -= dropped
        snapshotByteCount -= dropped
        node.snapshot = nil
        merge(node)
    }

    mutating func rebudget(_ bytes: ByteCount) {
        byteBudget = max(0, bytes)
        tieredKV.reconfigure(ramBudgetBytes: byteBudget.rawValue)
        evict()
        sharedA.trim(to: max(0, byteBudget - byteCount))
    }

    mutating func rebudget(_ bytes: ByteCount, anchorLimit: Int, snapshotByteBudget: ByteCount?) {
        byteBudget = max(0, bytes)
        self.anchorLimit = max(1, anchorLimit)
        self.snapshotByteBudget = snapshotByteBudget
        tieredKV.reconfigure(ramBudgetBytes: byteBudget.rawValue)
        evict()
        sharedA.trim(to: max(0, byteBudget - byteCount))
    }

    mutating func removeAll() {
        prefixPins.releaseAll()
        (roots, byteCount, snapshotByteCount, leafCount, rowTemplates) = ([:], 0, 0, 0, [:])
        tieredKV.reset(ramBudgetBytes: byteBudget.rawValue)
        sharedA.removeAll()
    }

    static func walk(from root: PromptCacheNode, along tokens: [Int]) -> [Step] {
        var path: [Step] = []
        var node = root
        var position = 0
        while position < tokens.count, let child = node.children[tokens[position]] {
            let used = zip(child.tokens, tokens[position...]).prefix { $0 == $1 }.count
            path.append((child, used))
            position += used
            guard used == child.tokens.count else { break }
            node = child
        }
        return path
    }

    private static func slice(_ layers: [[MLXArray]], _ range: Range<Int>) -> [[MLXArray]] {
        layers.map { layer in
            let sliced = layer.map { contiguous($0[.ellipsis, range, 0...]) }
            eval(sliced)
            return sliced
        }
    }

    private mutating func touch(_ node: PromptCacheNode, used: Int? = nil, revive: Bool = true) {
        clock += 1
        if revive, let orphan = node.orphanOffset, (used ?? node.tokens.count) > orphan {
            node.orphanOffset = nil
        }
        node.lastUse = clock
        var current = node.parent
        while let visited = current {
            visited.lastUse = clock
            if revive { visited.orphanOffset = nil }
            current = visited.parent
        }
    }

    private func attach(_ child: PromptCacheNode, to parent: PromptCacheNode) {
        parent.children[child.tokens[0]] = child
        child.parent = parent
    }

    private mutating func split(_ node: PromptCacheNode, at count: Int) -> PromptCacheNode {
        let before = node.bytes
        let head = PromptCacheNode(
            tokens: Array(node.tokens[..<count]), layers: Self.slice(node.layers, 0..<count), lastUse: node.lastUse)
        if let orphan = node.orphanOffset {
            head.orphanOffset = orphan < count ? orphan : nil
            node.orphanOffset = orphan <= count ? 0 : orphan - count
        }
        node.layers = Self.slice(node.layers, count..<node.tokens.count)
        node.tokens = Array(node.tokens[count...])
        if let parent = node.parent {
            attach(head, to: parent)
        }
        attach(node, to: head)
        byteCount += head.bytes + node.bytes - before
        return head
    }

    private mutating func remove(_ leaf: PromptCacheNode) {
        guard let parent = leaf.parent else { return }
        parent.children[leaf.tokens[0]] = nil
        if parent.tokens.isEmpty || !parent.children.isEmpty {
            leafCount -= 1
        }
        if parent.tokens.isEmpty, parent.children.isEmpty {
            roots = roots.filter { $0.value !== parent }
        }
        merge(parent)
    }

    private func merge(_ parent: PromptCacheNode) {
        guard !parent.tokens.isEmpty, parent.pins == 0, parent.snapshot == nil, parent.children.count == 1,
              let child = parent.children.values.first, let grandparent = parent.parent
        else { return }
        child.layers = zip(parent.layers, child.layers).map { head, tail in
            let joined = zip(head, tail).map { concatenated([$0, $1], axis: 2) }
            eval(joined)
            return joined
        }
        child.orphanOffset = parent.orphanOffset ?? child.orphanOffset.map { parent.tokens.count + $0 }
        child.tokens = parent.tokens + child.tokens
        child.lastUse = max(child.lastUse, parent.lastUse)
        attach(child, to: grandparent)
    }
}

extension PromptCacheTree {
    private var needsSnapshotEviction: Bool {
        snapshotByteBudget.map { snapshotByteCount > $0 } ?? false
    }

    private func evictionVictim() -> PromptCacheNode? {
        let overBytes = byteCount > byteBudget
        let overBudget = overBytes || leafCount > leafLimit
        let overSnapshots = needsSnapshotEviction
        var victim: (node: PromptCacheNode, rank: (Int, Int, Int, Int))?
        var pending = roots.values.map { (node: $0, depth: 0) }
        while let (node, depth) = pending.popLast() {
            let reach = depth + node.tokens.count
            pending.append(contentsOf: node.children.values.map { ($0, reach) })
            let isLeaf = node.children.isEmpty
            guard node.pins == 0, !node.tokens.isEmpty else { continue }
            let eligible = (overBudget && isLeaf) || ((overBytes || overSnapshots) && node.snapshot != nil)
            guard eligible else { continue }
            let rank = (node.orphanOffset == nil ? 1 : 0, node.lastUse, isLeaf ? 1 : 0, reach)
            if victim.map({ rank < $0.rank }) ?? true {
                victim = (node, rank)
            }
        }
        return victim?.node
    }

    mutating func evict() {
        while byteCount > byteBudget || leafCount > leafLimit || needsSnapshotEviction, let victim = evictionVictim() {
            evictions += 1
            guard victim.children.isEmpty else {
                dropSnapshot(victim)
                continue
            }
            evictLeaf(victim)
        }
    }

    private mutating func evictLeaf(_ victim: PromptCacheNode) {
        let before = victim.bytes
        let keep = trimmedTokenCount(for: victim)
        if keep > 0, victim.snapshot == nil {
            victim.layers = Self.slice(victim.layers, 0..<keep)
            victim.tokens = Array(victim.tokens.prefix(keep))
            if let orphan = victim.orphanOffset, keep <= orphan { victim.orphanOffset = nil }
            byteCount += victim.bytes - before
        } else {
            snapshotByteCount -= victim.snapshot?.bytes ?? 0
            remove(victim)
            byteCount -= before
        }
    }

    private func trimmedTokenCount(for victim: PromptCacheNode) -> Int {
        guard leafCount <= leafLimit, victim.orphanOffset != 0 else { return 0 }
        let bytesPerToken = max(1, victim.bytes.rawValue / Int64(victim.tokens.count))
        let needed = Int(((byteCount - byteBudget).rawValue + bytesPerToken - 1) / bytesPerToken)
        let keep = victim.tokens.count - needed
        return victim.orphanOffset.map { min(keep, $0) } ?? keep
    }
}

extension PromptCacheTree {
    @discardableResult
    mutating func makeRoom(_ bytes: ByteCount) -> ByteCount {
        makeRoom(bytes, snapshotBytes: 0)
    }

    @discardableResult
    mutating func makeRoom(_ bytes: ByteCount, snapshotBytes: ByteCount) -> ByteCount {
        let (budget, snapshotBudget, before) = (byteBudget, snapshotByteBudget, byteCount)
        byteBudget = max(0, budget - bytes)
        if let snapshotBudget, snapshotBytes > 0 {
            snapshotByteBudget = max(0, snapshotBudget - snapshotBytes)
        }
        evict()
        byteBudget = budget
        snapshotByteBudget = snapshotBudget
        return before - byteCount
    }

    mutating func store(_ namespace: String, tokens: [Int], cache: PromptCache, drainSource: Bool = false) {
        guard byteBudget > 0, !tokens.isEmpty, cache.tokenCount >= tokens.count,
              cache.isSharable || cache.isSnapshot(of: tokens.count)
        else { return }
        let snapshot = RecurrentSnapshot(of: cache)
        for (index, layer) in cache.layers.enumerated() {
            if let row = layer as? KEqVRowKVCache, rowTemplates[index] == nil { rowTemplates[index] = row.emptied() }
        }
        let root = roots[namespace] ?? PromptCacheNode(tokens: [], layers: [], lastUse: 0)
        var path = Self.walk(from: root, along: tokens)
        let matched = path.reduce(0) { $0 + $1.used }
        guard matched < tokens.count else {
            if let last = path.last { keepSnapshot(snapshot, at: last) }
            return
        }
        guard admitsLeaf(after: path) else { return }
        let range = matched ..< tokens.count
        let snapshotBytes = snapshot?.bytes ?? 0
        let estimatedBytes = Self.slicedBytes(cache.layers, range: range) + snapshotBytes
        if snapshot != nil, estimatedBytes > byteBudget { return }
        if let snapshotByteBudget, snapshotBytes > snapshotByteBudget { return }
        let splitOrphan = detachOrphanSuffix(&path)
        prepareRoom(for: estimatedBytes, snapshotBytes: snapshotBytes, preserving: path)
        if snapshot != nil, path.isEmpty {
            let overBytes = byteCount + estimatedBytes > byteBudget
            let overSnapshots = snapshotByteBudget.map { snapshotByteCount + snapshotBytes > $0 } ?? false
            if overBytes || overSnapshots { return }
        }
        let recordedBytes = cache.byteCount.rawValue
        roots[namespace] = root
        let leaf = PromptCacheNode(
            tokens: Array(tokens[matched...]),
            layers: Self.extractLayers(from: cache, range: range, drainSource: drainSource),
            lastUse: 0)
        leaf.snapshot = snapshot
        insert(leaf, under: root, along: path, mergeParent: splitOrphan)
        tieredKV.recordStore(namespace: namespace, tokens: tokens, bytes: recordedBytes, layerCount: cache.layers.count)
    }

    private mutating func detachOrphanSuffix(_ path: inout [Step]) -> Bool {
        guard let last = path.last, last.used < last.node.tokens.count, last.node.pins == 0,
              let orphan = last.node.orphanOffset, orphan <= last.used
        else { return false }
        path[path.count - 1] = (split(last.node, at: last.used), last.used)
        return true
    }

    private mutating func prepareRoom(for incoming: ByteCount, snapshotBytes: ByteCount, preserving path: [Step]) {
        if byteCount + sharedA.byteCount + incoming > byteBudget {
            sharedA.trim(to: max(0, byteBudget - byteCount - incoming))
        }
        let overBytes = byteCount + incoming > byteBudget
        let overSnapshots = snapshotBytes > 0 && (snapshotByteBudget.map { snapshotByteCount + snapshotBytes > $0 } ?? false)
        guard overBytes || overSnapshots else { return }
        for step in path { step.node.pins += 1 }
        defer { for step in path { step.node.pins -= 1 } }
        _ = makeRoom(incoming, snapshotBytes: snapshotBytes)
        sharedA.trim(to: max(0, byteBudget - byteCount - incoming))
    }

    private mutating func keepSnapshot(_ snapshot: RecurrentSnapshot?, at last: Step) {
        if let snapshot {
            if snapshot.bytes > byteBudget { return }
            if let snapshotByteBudget, snapshot.bytes > snapshotByteBudget { return }
        }
        let node = snapshot == nil || last.used == last.node.tokens.count ? last.node : split(last.node, at: last.used)
        if node.snapshot == nil, let snapshot {
            if let snapshotByteBudget, snapshotByteCount + snapshot.bytes > snapshotByteBudget {
                node.pins += 1
                defer { node.pins -= 1 }
                _ = makeRoom(0, snapshotBytes: snapshot.bytes)
                guard snapshotByteCount + snapshot.bytes <= snapshotByteBudget else { return }
            }
            node.snapshot = snapshot
            byteCount += snapshot.bytes
            snapshotByteCount += snapshot.bytes
        }
        settle(node)
    }

    private func admitsLeaf(after path: [Step]) -> Bool {
        let addsLeaf = path.last.map { $0.used < $0.node.tokens.count || !$0.node.children.isEmpty } ?? true
        return !addsLeaf || leafCount < leafLimit || leaves().contains(where: { $0.pins == 0 })
    }

    private mutating func insert(
        _ leaf: PromptCacheNode, under root: PromptCacheNode, along path: [Step], mergeParent: Bool = false
    ) {
        var parent = root
        for step in path {
            parent = step.used < step.node.tokens.count ? split(step.node, at: step.used) : step.node
        }
        if parent === root || !parent.children.isEmpty {
            leafCount += 1
        }
        attach(leaf, to: parent)
        byteCount += leaf.bytes
        snapshotByteCount += leaf.snapshot?.bytes ?? 0
        if mergeParent, parent.children.count == 1 { merge(parent) }
        settle(leaf)
    }

    private mutating func settle(_ node: PromptCacheNode) {
        touch(node)
        retireSnapshots(above: node)
        evict()
    }
}

extension PromptCacheTree {
    static func slicedBytes(_ layers: [any KVCache], range: Range<Int>) -> ByteCount {
        var total: Int64 = 0
        for layer in layers where !layer.isSnapshotOnly {
            for part in layer.state {
                let length = part.dim(2)
                guard length > 0 else { continue }
                let taken = max(0, min(range.upperBound, length) - max(0, range.lowerBound))
                total += Int64(part.nbytes / length) * Int64(taken)
            }
        }
        return ByteCount(total)
    }

    private static func releaseLayer(_ layer: any KVCache) {
        if type(of: layer) == KVCacheSimple.self, let simple = layer as? KVCacheSimple {
            simple.state = [MLXArray.zeros([1, 1, 0, 1]), MLXArray.zeros([1, 1, 0, 1])]
        } else if let fused = layer as? FusedPrefillD512KVCache {
            fused.resetStorage()
        } else if let row = layer as? KEqVRowKVCache {
            row.state = []
        } else if let sharded = layer as? ShardedKVCache {
            sharded.state = []
        } else if let paged = layer as? PagedKVCache {
            paged.release()
        }
    }

    static func extractLayers(from cache: PromptCache, range: Range<Int>, drainSource: Bool) -> [[MLXArray]] {
        cache.layers.map { layer in
            guard !layer.isSnapshotOnly else { return [] }
            return autoreleasepool {
                var parts = layer.state
                if drainSource { releaseLayer(layer) }
                var sliced: [MLXArray] = []
                sliced.reserveCapacity(parts.count)
                for index in parts.indices {
                    let copy = contiguous(parts[index][.ellipsis, range, 0...])
                    eval(copy)
                    if drainSource {
                        parts[index] = MLXArray(Int32(0))
                        Stream.defaultStream.synchronize()
                    }
                    sliced.append(copy)
                }
                return sliced
            }
        }
    }

    mutating func revokeHit() {
        guard hits > 0 else { return }
        hits -= 1
        misses += 1
    }

    mutating func recordRetokenizedMismatch() {
        retokenizedMismatches += 1
    }
}

extension PromptCacheTree {
    func checkInvariants(leases: Int? = nil) -> [String] {
        var problems: [String] = []
        var (bytes, snapshots, pins) = (ByteCount.zero, ByteCount.zero, 0)
        var pending = Array(roots.values)
        while let node = pending.popLast() {
            bytes += node.bytes
            snapshots += node.snapshot?.bytes ?? 0
            pins += node.pins
            if node.pins < 0 { problems.append("a \(node.tokens.count)-token node has \(node.pins) pins") }
            if let orphan = node.orphanOffset, orphan < 0 || orphan >= node.tokens.count {
                problems.append("a \(node.tokens.count)-token node has orphanOffset \(orphan)")
            }
            pending.append(contentsOf: node.children.values)
        }
        if bytes != byteCount { problems.append("byteCount is \(byteCount.rawValue) but the nodes hold \(bytes.rawValue) bytes") }
        if snapshots != snapshotByteCount { problems.append("snapshotByteCount is \(snapshotByteCount.rawValue) but the snapshots hold \(snapshots.rawValue) bytes") }
        if leafCount != leaves().count { problems.append("leafCount is \(leafCount) but the tree has \(leaves().count) leaves") }
        if let leases, pins != leases + prefixPins.count {
            problems.append("\(pins) pins in the tree for \(leases) live leases and \(prefixPins.count) prefix pins: a pinned node left the tree")
        }
        problems.append(contentsOf: checkPrefixPinInvariants())
        return problems
    }
}
