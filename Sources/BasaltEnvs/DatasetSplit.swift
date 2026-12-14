public enum DatasetSplit: String, Sendable, CaseIterable {
    case train
    case validation
    case test

    public static func assign(seed: UInt64) -> DatasetSplit {
        let bucket = mix64(seed) % 10
        if bucket < 8 { return .train }
        return bucket == 8 ? .validation : .test
    }

    public static func assign(identifier: String) -> DatasetSplit {
        var hash: UInt64 = 14_695_981_039_346_656_037
        for byte in identifier.utf8 {
            hash ^= UInt64(byte)
            hash &*= 1_099_511_628_211
        }
        return assign(seed: hash)
    }

    public static func assign(cubeKey: CubeKey) -> DatasetSplit {
        let combined = cubeKey.low ^ (cubeKey.middle &* 0x9E37_79B9_7F4A_7C15) ^ (cubeKey.high &* 0xBF58_476D_1CE4_E5B9)
        return assign(seed: combined)
    }

    private static func mix64(_ value: UInt64) -> UInt64 {
        var mixed = value &+ 0x9E37_79B9_7F4A_7C15
        mixed = (mixed ^ (mixed >> 30)) &* 0xBF58_476D_1CE4_E5B9
        mixed = (mixed ^ (mixed >> 27)) &* 0x94D0_49BB_1331_11EB
        return mixed ^ (mixed >> 31)
    }
}
