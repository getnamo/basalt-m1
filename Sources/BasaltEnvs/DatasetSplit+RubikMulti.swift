extension DatasetSplit {
    public static func assign(stickers: some Sequence<UInt8>) -> DatasetSplit {
        var hash: UInt64 = 14_695_981_039_346_656_037
        for sticker in stickers {
            hash ^= UInt64(sticker)
            hash &*= 1_099_511_628_211
        }
        return assign(seed: hash)
    }
}
