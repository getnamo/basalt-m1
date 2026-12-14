import BasaltCore
import Foundation
import MLX

final class SharedAPrefixNode {
    var tokens: [Int]
    var layers: [SharedALoRALayerPrefill]
    var children: [Int: SharedAPrefixNode] = [:]
    weak var parent: SharedAPrefixNode?
    var lastUse: Int

    init(tokens: [Int], layers: [SharedALoRALayerPrefill], lastUse: Int = 0) {
        self.tokens = tokens
        self.layers = layers
        self.lastUse = lastUse
    }

    var bytes: ByteCount {
        ByteCount(layers.reduce(0) { $0 + $1.byteCount })
    }

    var baseKVBytes: Int {
        layers.reduce(0) { $0 + $1.baseKVBytes }
    }
}

struct SharedAPrefixTrie {
    typealias Step = (node: SharedAPrefixNode, used: Int)

    var roots: [String: SharedAPrefixNode] = [:]
    private(set) var byteCount: ByteCount = 0
    var policy = SharedALoRACachePolicy(byteBudget: Int.max)
    private var clock = 0
    private var servedTenantsByPath: [ObjectIdentifier: Set<String>] = [:]
    private(set) var hits = 0
    private(set) var misses = 0
    private(set) var evictions = 0
    private(set) var perTenantSavedBytes = 0

    var metrics: SharedALoRACacheMetrics {
        var out = SharedALoRACacheMetrics()
        out.hits = hits
        out.misses = misses
        out.sharedEntries = leafCount
        out.sharedBytes = Int(byteCount.rawValue)
        out.perTenantSavedBytes = perTenantSavedBytes
        out.evictions = evictions
        out.rejectedMismatches = policy.metrics.rejectedMismatches
        return out
    }

    private var leafCount: Int {
        var count = 0
        var pending = Array(roots.values)
        while let node = pending.popLast() {
            if node.children.isEmpty, !node.tokens.isEmpty { count += 1 }
            pending.append(contentsOf: node.children.values)
        }
        return count
    }

    mutating func removeAll() {
        roots = [:]
        byteCount = 0
        servedTenantsByPath = [:]
        policy = SharedALoRACachePolicy(byteBudget: Int.max)
    }

    mutating func trim(to budget: ByteCount) {
        let clamped = max(0, budget)
        while byteCount > clamped, let victim = deepestLRUVictim() {
            evictions += 1
            byteCount -= victim.bytes
            servedTenantsByPath.removeValue(forKey: ObjectIdentifier(victim))
            remove(victim)
        }
    }

    mutating func store(
        rootKey: String, tokens: [Int], layers: [SharedALoRALayerPrefill], tenantID: String? = nil
    ) {
        guard !tokens.isEmpty, !layers.isEmpty else { return }
        let root = roots[rootKey] ?? SharedAPrefixNode(tokens: [], layers: [], lastUse: 0)
        let path = walk(from: root, along: tokens)
        let matched = path.reduce(0) { $0 + $1.used }
        guard matched < tokens.count else {
            if let last = path.last { touch(last.node) }
            return
        }
        let range = matched ..< tokens.count
        let sliced = Self.sliceLayers(layers, range)
        let leaf = SharedAPrefixNode(tokens: Array(tokens[range]), layers: sliced, lastUse: 0)
        roots[rootKey] = root
        var parent = root
        for step in path {
            parent = step.used < step.node.tokens.count ? split(step.node, at: step.used) : step.node
        }
        attach(leaf, to: parent)
        servedTenantsByPath[ObjectIdentifier(leaf)] = [tenantID ?? "__creator__"]
        byteCount += leaf.bytes
        touch(leaf)
    }

    mutating func lookup(
        rootKey: String, tokens: [Int], tenantID: String
    ) -> (reusedTokens: Int, layers: [SharedALoRALayerPrefill])? {
        guard let root = roots[rootKey] else {
            misses += 1
            return nil
        }
        let path = walk(from: root, along: Array(tokens.dropLast()))
        guard let last = path.last else {
            misses += 1
            return nil
        }
        hits += 1
        touch(last.node)
        let nodeId = ObjectIdentifier(last.node)
        var tenants = servedTenantsByPath[nodeId] ?? []
        if tenants.insert(tenantID).inserted, tenants.count > 1 {
            perTenantSavedBytes += path.reduce(0) { $0 + $1.node.baseKVBytes }
        }
        servedTenantsByPath[nodeId] = tenants
        let reusedTokens = path.reduce(0) { $0 + $1.used }
        let gathered = Self.gatherLayers(along: path)
        return (reusedTokens, gathered)
    }

    private func walk(from root: SharedAPrefixNode, along tokens: [Int]) -> [Step] {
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

    private mutating func touch(_ node: SharedAPrefixNode) {
        clock += 1
        var current: SharedAPrefixNode? = node
        while let visited = current {
            visited.lastUse = clock
            current = visited.parent
        }
    }

    private func attach(_ child: SharedAPrefixNode, to parent: SharedAPrefixNode) {
        parent.children[child.tokens[0]] = child
        child.parent = parent
    }

    private mutating func split(_ node: SharedAPrefixNode, at count: Int) -> SharedAPrefixNode {
        let before = node.bytes
        let head = SharedAPrefixNode(tokens: Array(node.tokens[..<count]), layers: Self.sliceLayers(node.layers, 0 ..< count), lastUse: node.lastUse)
        node.layers = Self.sliceLayers(node.layers, count ..< node.tokens.count)
        node.tokens = Array(node.tokens[count...])
        if let parent = node.parent { attach(head, to: parent) }
        attach(node, to: head)
        if let served = servedTenantsByPath[ObjectIdentifier(node)] {
            servedTenantsByPath[ObjectIdentifier(head)] = served
        }
        byteCount += head.bytes + node.bytes - before
        return head
    }

    private func deepestLRUVictim() -> SharedAPrefixNode? {
        var best: (node: SharedAPrefixNode, lastUse: Int)?
        var pending = Array(roots.values)
        while let node = pending.popLast() {
            if node.children.isEmpty, !node.tokens.isEmpty {
                if best.map({ node.lastUse < $0.lastUse }) ?? true { best = (node, node.lastUse) }
            }
            pending.append(contentsOf: node.children.values)
        }
        return best?.node
    }

    private mutating func remove(_ leaf: SharedAPrefixNode) {
        guard let parent = leaf.parent else { return }
        parent.children[leaf.tokens[0]] = nil
        if parent.tokens.isEmpty, parent.children.isEmpty {
            roots = roots.filter { $0.value !== parent }
        }
    }

    private static func sliceLayers(_ layers: [SharedALoRALayerPrefill], _ range: Range<Int>) -> [SharedALoRALayerPrefill] {
        layers.map { layer in
            let k0 = layer.preNormK0[.ellipsis, range, 0...]
            let v0 = layer.v0[.ellipsis, range, 0...]
            let uK = layer.uK.map { $0[0..., range, 0...] }
            let uV = layer.uV.map { $0[0..., range, 0...] }
            let all: [MLXArray] = [k0, v0] + [uK, uV].compactMap { $0 }
            eval(all)
            return SharedALoRALayerPrefill(layerIndex: layer.layerIndex, preNormK0: k0, v0: v0, uK: uK, uV: uV)
        }
    }

    private static func gatherLayers(along path: [Step]) -> [SharedALoRALayerPrefill] {
        guard let count = path.first?.node.layers.count else { return [] }
        return (0 ..< count).map { idx in
            let kParts = path.map { $0.node.layers[idx].preNormK0[.ellipsis, ..<$0.used, 0...] }
            let vParts = path.map { $0.node.layers[idx].v0[.ellipsis, ..<$0.used, 0...] }
            let uKParts = path.compactMap { step in step.node.layers[idx].uK.map { $0[0..., ..<step.used, 0...] } }
            let uVParts = path.compactMap { step in step.node.layers[idx].uV.map { $0[0..., ..<step.used, 0...] } }
            let k0 = kParts.count == 1 ? kParts[0] : concatenated(kParts, axis: 2)
            let v0 = vParts.count == 1 ? vParts[0] : concatenated(vParts, axis: 2)
            let uK: MLXArray? = uKParts.count == path.count ? (uKParts.count == 1 ? uKParts[0] : concatenated(uKParts, axis: 1)) : nil
            let uV: MLXArray? = uVParts.count == path.count ? (uVParts.count == 1 ? uVParts[0] : concatenated(uVParts, axis: 1)) : nil
            return SharedALoRALayerPrefill(layerIndex: path[0].node.layers[idx].layerIndex, preNormK0: k0, v0: v0, uK: uK, uV: uV)
        }
    }
}

extension PromptCacheTree {
    var sharedABytes: ByteCount { sharedA.byteCount }

    static func sharedARootKey(baseNamespace: String, fingerprint: String) -> String {
        "\(baseNamespace)|sharedA:\(fingerprint)"
    }

    mutating func storeSharedAPrefix(
        baseNamespace: String,
        fingerprint: String,
        tokens: [Int],
        layers: [SharedALoRALayerPrefill],
        tenantID: String? = nil
    ) {
        guard byteBudget > 0, !tokens.isEmpty, !layers.isEmpty else { return }
        let key = Self.sharedARootKey(baseNamespace: baseNamespace, fingerprint: fingerprint)
        sharedA.store(rootKey: key, tokens: tokens, layers: layers, tenantID: tenantID)
        let overflow = (byteCount + sharedA.byteCount) - byteBudget
        if overflow > 0 {
            _ = makeRoom(overflow)
            sharedA.trim(to: max(0, byteBudget - byteCount))
        }
    }

    mutating func leaseSharedAPrefix(
        baseNamespace: String,
        fingerprint: String,
        tenantID: String,
        for prompt: [Int]
    ) -> (reusedTokens: Int, layers: [SharedALoRALayerPrefill])? {
        guard byteBudget > 0, prompt.count >= 2 else { return nil }
        let key = Self.sharedARootKey(baseNamespace: baseNamespace, fingerprint: fingerprint)
        return sharedA.lookup(rootKey: key, tokens: prompt, tenantID: tenantID)
    }

    mutating func recordSharedAMismatch() {
        sharedA.policy.recordMismatch()
    }
}

extension MLXInferenceEngine {
    public var sharedALoRAMetrics: SharedALoRACacheMetrics { promptCaches.sharedA.metrics }
}
