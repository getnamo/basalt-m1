import Foundation
import BasaltCore

public struct PrefixPinPolicy: Sendable, Codable, Equatable {
    public var enabled: Bool
    public var maxPins: Int
    public var maxTTLSeconds: Double

    public static let disabled = PrefixPinPolicy(enabled: false, maxPins: 0, maxTTLSeconds: 0)
    public static let standard = PrefixPinPolicy(enabled: true, maxPins: 4, maxTTLSeconds: 300)

    public init(enabled: Bool = false, maxPins: Int = 4, maxTTLSeconds: Double = 300) {
        self.enabled = enabled
        self.maxPins = max(0, maxPins)
        self.maxTTLSeconds = maxTTLSeconds.isFinite ? max(0, maxTTLSeconds) : 0
    }
}

public struct PrefixPinID: Hashable, Sendable, Equatable {
    public let rawValue: UInt64

    public init(_ rawValue: UInt64) {
        self.rawValue = rawValue
    }
}

public struct PrefixPinToken: ~Copyable, Sendable {
    public let id: PrefixPinID
    public let namespace: String
    public let pinnedTokens: Int
    public let expiresAtSeconds: Double

    init(id: PrefixPinID, namespace: String, pinnedTokens: Int, expiresAtSeconds: Double) {
        self.id = id
        self.namespace = namespace
        self.pinnedTokens = pinnedTokens
        self.expiresAtSeconds = expiresAtSeconds
    }
}

struct PrefixPinRecord {
    let id: PrefixPinID
    let namespace: String
    let node: PromptCacheNode
    let pinnedTokens: Int
    let expiresAtSeconds: Double
}

struct PrefixPinStore {
    var policy: PrefixPinPolicy
    var records: [PrefixPinRecord] = []
    var nextID: UInt64 = 0

    init(policy: PrefixPinPolicy = .disabled) {
        self.policy = policy
    }

    var count: Int { records.count }

    mutating func releaseAll() {
        for record in records {
            record.node.pins -= 1
        }
        records.removeAll()
    }
}

extension PromptCacheTree {
    var activePrefixPinCount: Int { prefixPins.count }

    func longestStoredPrefixNode(in namespace: String) -> (node: PromptCacheNode, tokens: Int)? {
        guard let root = roots[namespace] else { return nil }
        var best: (node: PromptCacheNode, tokens: Int, lastUse: Int)?
        var pending: [(node: PromptCacheNode, depth: Int)] = root.children.values.map { ($0, 0) }
        while let (node, depth) = pending.popLast() {
            let reach = depth + node.tokens.count
            if !node.tokens.isEmpty {
                let isBetter = best.map { reach > $0.tokens || (reach == $0.tokens && node.lastUse > $0.lastUse) } ?? true
                if isBetter {
                    best = (node, reach, node.lastUse)
                }
            }
            pending.append(contentsOf: node.children.values.map { ($0, reach) })
        }
        return best.map { ($0.node, $0.tokens) }
    }

    @discardableResult
    mutating func expirePrefixPins(now: Double) -> Int {
        guard now.isFinite, !prefixPins.records.isEmpty else { return 0 }
        var expired = 0
        var kept: [PrefixPinRecord] = []
        kept.reserveCapacity(prefixPins.records.count)
        for record in prefixPins.records {
            if record.expiresAtSeconds <= now {
                record.node.pins -= 1
                expired += 1
            } else {
                kept.append(record)
            }
        }
        prefixPins.records = kept
        if expired > 0 {
            evict()
        }
        return expired
    }

    mutating func pinLongestPrefix(in namespace: String, ttlSeconds: Double, now: Double) -> PrefixPinToken? {
        _ = expirePrefixPins(now: now)
        let effectiveMaxTTL = prefixPins.policy.maxTTLSeconds
        guard prefixPins.policy.enabled,
              prefixPins.policy.maxPins > 0,
              effectiveMaxTTL.isFinite, effectiveMaxTTL > 0,
              ttlSeconds.isFinite, ttlSeconds > 0,
              now.isFinite,
              let target = longestStoredPrefixNode(in: namespace)
        else { return nil }
        let expiresAt = now + min(ttlSeconds, effectiveMaxTTL)
        guard expiresAt.isFinite else { return nil }
        let existingIndex = prefixPins.records.firstIndex(where: { $0.namespace == namespace })
        let neededSlots = existingIndex == nil ? prefixPins.records.count + 1 : prefixPins.records.count
        guard neededSlots <= prefixPins.policy.maxPins else { return nil }
        var replacedOtherNode = false
        if let existingIndex {
            let previous = prefixPins.records.remove(at: existingIndex)
            previous.node.pins -= 1
            replacedOtherNode = previous.node !== target.node
        }
        prefixPins.nextID += 1
        let id = PrefixPinID(prefixPins.nextID)
        target.node.pins += 1
        let record = PrefixPinRecord(
            id: id,
            namespace: namespace,
            node: target.node,
            pinnedTokens: target.tokens,
            expiresAtSeconds: expiresAt
        )
        prefixPins.records.append(record)
        if replacedOtherNode {
            evict()
        }
        return PrefixPinToken(id: id, namespace: namespace, pinnedTokens: target.tokens, expiresAtSeconds: expiresAt)
    }

    @discardableResult
    mutating func releasePrefixPin(_ token: consuming PrefixPinToken) -> Bool {
        guard let index = prefixPins.records.firstIndex(where: { $0.id == token.id }) else { return false }
        let record = prefixPins.records.remove(at: index)
        record.node.pins -= 1
        evict()
        return true
    }

    func checkPrefixPinInvariants() -> [String] {
        var problems: [String] = []
        if !prefixPins.policy.enabled && !prefixPins.records.isEmpty {
            problems.append("prefix pins are disabled but \(prefixPins.records.count) pin records exist")
        }
        if prefixPins.policy.enabled && prefixPins.records.count > prefixPins.policy.maxPins {
            problems.append("\(prefixPins.records.count) prefix pins exceed cap \(prefixPins.policy.maxPins)")
        }
        var seenIDs: Set<PrefixPinID> = []
        var seenNamespaces: Set<String> = []
        for record in prefixPins.records {
            if !seenIDs.insert(record.id).inserted {
                problems.append("duplicate prefix pin id \(record.id.rawValue)")
            }
            if !seenNamespaces.insert(record.namespace).inserted {
                problems.append("duplicate prefix pin for namespace \(record.namespace)")
            }
            if !record.expiresAtSeconds.isFinite {
                problems.append("prefix pin \(record.id.rawValue) has non-finite expiry")
            }
            if record.node.pins <= 0 {
                problems.append("prefix pin \(record.id.rawValue) points to unpinned node")
            }
            if !containsNode(record.node, in: record.namespace) {
                problems.append("prefix pin \(record.id.rawValue) points to node outside namespace \(record.namespace)")
            }
        }
        return problems
    }

    private func containsNode(_ target: PromptCacheNode, in namespace: String) -> Bool {
        guard let root = roots[namespace] else { return false }
        var pending = Array(root.children.values)
        while let node = pending.popLast() {
            if node === target { return true }
            pending.append(contentsOf: node.children.values)
        }
        return false
    }
}

extension MLXInferenceEngine {
    public func pinPrefix(namespace: String, ttlSeconds: Double) -> PrefixPinToken? {
        promptCaches.pinLongestPrefix(in: namespace, ttlSeconds: ttlSeconds, now: Self.monotonicSeconds())
    }

    @discardableResult
    public func releasePrefixPin(_ token: consuming PrefixPinToken) -> Bool {
        promptCaches.releasePrefixPin(token)
    }

    @discardableResult
    public func expirePrefixPins() -> Int {
        promptCaches.expirePrefixPins(now: Self.monotonicSeconds())
    }

    private static func monotonicSeconds() -> Double {
        ProcessInfo.processInfo.systemUptime
    }
}
