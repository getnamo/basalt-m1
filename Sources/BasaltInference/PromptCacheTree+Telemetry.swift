import Foundation
import BasaltCore

extension PromptCacheTree {
    var anchorUsage: (count: Int, bytes: ByteCount) {
        var usage = (count: 0, bytes: ByteCount.zero)
        var pending = Array(roots.values)
        while let node = pending.popLast() {
            if !node.children.isEmpty, let snapshot = node.snapshot {
                usage.count += 1
                usage.bytes += snapshot.bytes
            }
            pending.append(contentsOf: node.children.values)
        }
        return usage
    }

    func report(namespace: String?) -> PromptCacheReport {
        PromptCacheReport(
            budget: byteBudget, bytes: byteCount, evictions: evictions,
            namespaces: roots.filter { namespace == nil || $0.key == namespace }.sorted { $0.key < $1.key }.map(Self.namespaceReport))
    }

    private static func namespaceReport(_ entry: (key: String, value: PromptCacheNode)) -> NamespaceReport {
        var report = NamespaceReport(name: entry.key, nodes: 0, leaves: 0, tokens: 0, bytes: 0)
        var pending = Array(entry.value.children.values)
        while let node = pending.popLast() {
            report.nodes += 1
            report.leaves += node.children.isEmpty ? 1 : 0
            report.tokens += node.tokens.count
            report.bytes += node.bytes
            report.snapshots += node.snapshot == nil ? 0 : 1
            report.pinned += node.pins > 0 ? 1 : 0
            report.lastUse = max(report.lastUse, node.lastUse)
            pending.append(contentsOf: node.children.values)
        }
        return report
    }
}

extension PromptCacheTree {
    func leaves() -> [PromptCacheNode] {
        var found: [PromptCacheNode] = []
        var pending = Array(roots.values)
        while let node = pending.popLast() {
            if node.children.isEmpty, !node.tokens.isEmpty {
                found.append(node)
            }
            pending.append(contentsOf: node.children.values)
        }
        return found
    }

    func storedPathsByRecency() -> [(namespace: String, tokens: [Int])] {
        var found: [(namespace: String, tokens: [Int], lastUse: Int)] = []
        for (namespace, root) in roots {
            var pending: [(node: PromptCacheNode, prefix: [Int])] = [(root, [])]
            while let (node, prefix) = pending.popLast() {
                let tokens = prefix + node.tokens
                if node.children.isEmpty, !node.tokens.isEmpty {
                    found.append((namespace, tokens, node.lastUse))
                }
                pending.append(contentsOf: node.children.values.map { ($0, tokens) })
            }
        }
        return found.sorted { $0.lastUse > $1.lastUse }.map { ($0.namespace, $0.tokens) }
    }

    var cachedTokenCount: Int {
        var total = 0
        var pending = Array(roots.values)
        while let node = pending.popLast() {
            total += node.tokens.count
            pending.append(contentsOf: node.children.values)
        }
        return total
    }

    var telemetry: CacheTelemetry {
        CacheTelemetry(
            hits: hits, misses: misses, evictions: evictions,
            cachedEntries: leafCount, cachedTokens: cachedTokenCount, cachedBytes: byteCount.rawValue + sharedA.byteCount.rawValue
        ).withTiered(tieredKV.metrics).withRetokenizedPrefixMismatches(retokenizedMismatches).withSharedALoRA(sharedA.byteCount > 0 || sharedA.hits > 0 || sharedA.misses > 0 || sharedA.policy.metrics.rejectedMismatches > 0 ? sharedA.metrics : nil)
    }

    mutating func takeTelemetryDelta() -> CacheTelemetry? {
        let tokens = cachedTokenCount
        let bytes = byteCount.rawValue + sharedA.byteCount.rawValue
        let shared = (sharedA.byteCount > 0 || sharedA.hits > 0 || sharedA.misses > 0 || sharedA.policy.metrics.rejectedMismatches > 0) ? sharedA.metrics : nil
        let delta = CacheTelemetry(
            hits: max(0, hits - reported.hits),
            misses: max(0, misses - reported.misses),
            evictions: max(0, evictions - reported.evictions),
            cachedEntries: leafCount,
            cachedTokens: tokens,
            cachedBytes: bytes
        ).withTiered(tieredKV.metrics).withRetokenizedPrefixMismatches(retokenizedMismatches - reported.retokenized).withSharedALoRA(shared)
        let changed = delta.hits > 0 || delta.misses > 0 || delta.evictions > 0 || retokenizedMismatches > reported.retokenized
            || reported.entries != leafCount || reported.tokens != tokens || reported.bytes != bytes || shared != nil
        guard changed else { return nil }
        reported = (
            max(reported.hits, hits),
            max(reported.misses, misses),
            max(reported.evictions, evictions),
            leafCount,
            tokens,
            bytes,
            retokenizedMismatches)
        return delta
    }
}
