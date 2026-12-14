import Foundation

public protocol WSCArchiveLookup: Sendable {
    var minOrder: Int { get }
    var maxOrder: Int { get }
    var tier1MaxOrder: Int { get }
    func tryLookupSync(contextTokens: [UInt32]) -> WSCContextEntry?
    func tryLookupLongestSync(history: Span<UInt32>) -> WSCContextEntry?
    func tryLookupTier1Sync(contextTokens: [UInt32]) -> WSCContextEntry?
    func prefetch(contextTokens: [UInt32], epoch: UInt64)
    func prefetchTier1(contextTokens: [UInt32])
    func close() async
}

extension WSCArchiveLookup {
    public var tier1MaxOrder: Int { min(3, maxOrder) }

    public func tryLookupLongestSync(history: Span<UInt32>) -> WSCContextEntry? {
        let lower = max(1, minOrder - 1)
        let upper = min(history.count, maxOrder - 1)
        guard upper >= lower else { return nil }
        for length in stride(from: upper, through: lower, by: -1) {
            let start = history.count - length
            var suffix: [UInt32] = []
            suffix.reserveCapacity(length)
            for idx in start ..< history.count {
                suffix.append(history[idx])
            }
            if let hit = tryLookupSync(contextTokens: suffix) {
                return hit
            }
        }
        return nil
    }

    public func tryLookupTier1Sync(contextTokens: [UInt32]) -> WSCContextEntry? {
        guard !contextTokens.isEmpty, contextTokens.count + 1 <= tier1MaxOrder else {
            return nil
        }
        return tryLookupSync(contextTokens: contextTokens)
    }

    public func prefetchTier1(contextTokens: [UInt32]) {}
    public func close() async {}
}
