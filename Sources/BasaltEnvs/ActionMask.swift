public struct ActionMask: Sendable, Equatable {
    public static let wordCount = 73
    public static let capacity = wordCount * 64

    public private(set) var words: InlineArray<73, UInt64>

    public init() {
        words = InlineArray(repeating: 0)
    }

    public init(first count: Int) {
        self.init()
        guard count > 0 else { return }
        for action in 0 ..< min(count, Self.capacity) { insert(action) }
    }

    public static func == (lhs: ActionMask, rhs: ActionMask) -> Bool {
        for index in 0 ..< Self.wordCount where lhs.words[index] != rhs.words[index] { return false }
        return true
    }

    public mutating func insert(_ action: Int) {
        guard action >= 0, action < Self.capacity else { return }
        words[action >> 6] |= 1 << UInt64(action & 63)
    }

    public func contains(_ action: Int) -> Bool {
        guard action >= 0, action < Self.capacity else { return false }
        return words[action >> 6] & (1 << UInt64(action & 63)) != 0
    }

    public var count: Int {
        var total = 0
        for index in 0 ..< Self.wordCount { total += words[index].nonzeroBitCount }
        return total
    }

    public var isEmpty: Bool {
        for index in 0 ..< Self.wordCount where words[index] != 0 { return false }
        return true
    }

    public func forEach(_ body: (Int) -> Void) {
        for index in 0 ..< Self.wordCount {
            var word = words[index]
            while word != 0 {
                body(index << 6 | word.trailingZeroBitCount)
                word &= word - 1
            }
        }
    }

    public func action(atRank rank: Int) -> Int? {
        guard rank >= 0 else { return nil }
        var remaining = rank
        for index in 0 ..< Self.wordCount {
            var word = words[index]
            let population = word.nonzeroBitCount
            guard remaining < population else {
                remaining -= population
                continue
            }
            for _ in 0 ..< remaining { word &= word - 1 }
            return index << 6 | word.trailingZeroBitCount
        }
        return nil
    }

    public func randomAction(using rng: inout some RandomNumberGenerator) -> Int? {
        let total = count
        guard total > 0 else { return nil }
        return action(atRank: Int.random(in: 0 ..< total, using: &rng))
    }
}
