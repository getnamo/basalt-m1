extension DatasetSplit {
    public static func fischerRandomSplit(index: Int, seed: UInt64 = 0xC4E5_5960) -> DatasetSplit {
        let mixed = UInt64(max(0, index)) &+ (seed &* 0x9E37_79B9_7F4A_7C15)
        return assign(seed: mixed)
    }

    public static func fischerRandomIndices(for split: DatasetSplit, seed: UInt64 = 0xC4E5_5960) -> [Int] {
        (0 ..< 960).filter { fischerRandomSplit(index: $0, seed: seed) == split }
    }
}
