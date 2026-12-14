import Foundation

extension PromptCacheNode {
    func markOrphaned(from offset: Int) {
        guard offset >= 0, offset < tokens.count else { return }
        orphanOffset = orphanOffset.map { min($0, offset) } ?? offset
        var pending = Array(children.values)
        while let node = pending.popLast() {
            node.orphanOffset = 0
            pending.append(contentsOf: node.children.values)
        }
    }
}

extension PromptCacheTree {
    static let continuationWindow = 64
    static let maxRetokenizationBranches = 8

    func storedContinuation(
        of tokens: [Int], in namespace: String, limit: Int = PromptCacheTree.continuationWindow
    ) -> (matched: Int, stored: [Int])? {
        guard let found = storedContinuations(of: tokens, in: namespace, limit: limit, maxBranches: 1),
              let first = found.branches.first
        else { return nil }
        return (found.matched, first)
    }

    func storedContinuations(
        of tokens: [Int], in namespace: String,
        limit: Int = PromptCacheTree.continuationWindow,
        maxBranches: Int = PromptCacheTree.maxRetokenizationBranches
    ) -> (matched: Int, branches: [[Int]])? {
        guard limit > 0, maxBranches > 0, let root = roots[namespace] else { return nil }
        let path = Self.walk(from: root, along: tokens)
        let matched = path.reduce(0) { $0 + $1.used }
        guard matched < tokens.count else { return nil }
        let limits = (tokens: limit, branches: maxBranches)
        var branches: [[Int]] = []
        if let last = path.last, last.used < last.node.tokens.count {
            Self.collectContinuations(from: last.node, offset: last.used, prefix: [], limits: limits, into: &branches)
        } else {
            let children = (path.last?.node ?? root).children.values.sorted {
                ($0.lastUse, $0.tokens.first ?? 0) > ($1.lastUse, $1.tokens.first ?? 0)
            }
            for child in children where branches.count < maxBranches {
                Self.collectContinuations(from: child, offset: 0, prefix: [], limits: limits, into: &branches)
            }
        }
        return branches.isEmpty ? nil : (matched, branches)
    }

    mutating func recordRetokenizedMismatch(in namespace: String, prefix: [Int], orphanedTail: [Int]) {
        recordRetokenizedMismatch()
        markOrphanedBranch(in: namespace, prefix: prefix, orphanedTail: orphanedTail)
    }

    private mutating func markOrphanedBranch(in namespace: String, prefix: [Int], orphanedTail: [Int]) {
        guard let root = roots[namespace], !orphanedTail.isEmpty else { return }
        let full = Self.walk(from: root, along: prefix + orphanedTail)
        var starts: [Int] = []
        var depth = 0
        for step in full {
            starts.append(depth)
            depth += step.used
        }
        guard depth > prefix.count else { return }
        var index = full.count - 1
        while index > 0, starts[index] > prefix.count, full[index - 1].node.children.count == 1 {
            index -= 1
        }
        let offset = max(0, prefix.count - starts[index])
        full[index].node.markOrphaned(from: offset)
    }

    private static func collectContinuations(
        from node: PromptCacheNode, offset: Int, prefix: [Int], limits: (tokens: Int, branches: Int), into results: inout [[Int]]
    ) {
        guard results.count < limits.branches else { return }
        let remaining = limits.tokens - prefix.count
        guard remaining > 0 else { return }
        var chunk = prefix
        chunk.append(contentsOf: node.tokens[offset...].prefix(remaining))
        if chunk.count >= limits.tokens || node.children.isEmpty {
            results.append(chunk)
            return
        }
        let children = node.children.values.sorted {
            ($0.lastUse, $0.tokens.first ?? 0) > ($1.lastUse, $1.tokens.first ?? 0)
        }
        for child in children where results.count < limits.branches {
            collectContinuations(from: child, offset: 0, prefix: chunk, limits: limits, into: &results)
        }
    }

    static func sameText(_ stored: String, _ prompt: String) -> Bool {
        let overlap = min(stored.unicodeScalars.count, prompt.unicodeScalars.count)
        return overlap > 0 && stored.unicodeScalars.prefix(overlap).elementsEqual(prompt.unicodeScalars.prefix(overlap))
    }
}
