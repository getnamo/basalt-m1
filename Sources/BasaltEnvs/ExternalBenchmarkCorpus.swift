import Foundation

public enum LichessEloBand: String, CaseIterable, Sendable, Codable {
    case elo800To1200 = "800-1200"
    case elo1200To1600 = "1200-1600"
    case elo1600To2000 = "1600-2000"
    case elo2000Plus = "2000+"

    public static func classify(rating: Int) -> LichessEloBand {
        if rating < 1200 { return .elo800To1200 }
        if rating < 1600 { return .elo1200To1600 }
        if rating < 2000 { return .elo1600To2000 }
        return .elo2000Plus
    }
}

public struct LichessBandGauntlet: Sendable, Codable, Equatable {
    public let bands: [LichessEloBand: [VerifiedChessPuzzle]]
    public let overlapRejected: Int
    public let totalVerified: Int

    public init(bands: [LichessEloBand: [VerifiedChessPuzzle]], overlapRejected: Int) {
        self.bands = bands
        self.overlapRejected = overlapRejected
        self.totalVerified = bands.values.reduce(0) { $0 + $1.count }
    }
}

public enum LichessPuzzleBucketBuilder {
    public static func normalizedFENKey(_ fen: String) -> String {
        fen.split(separator: " ", omittingEmptySubsequences: true).prefix(4).joined(separator: " ")
    }

    public static func buildDisjointGauntlet<S: Sequence<String>>(
        csvLines: S,
        excludingFENs: Set<String> = [],
        maxPerBand: Int = 250,
        isChess960: Bool? = nil
    ) -> LichessBandGauntlet {
        var blocked = Set(excludingFENs.map(normalizedFENKey))
        var bands: [LichessEloBand: [VerifiedChessPuzzle]] = [:]
        for band in LichessEloBand.allCases { bands[band] = [] }
        var rejected = 0
        for line in csvLines where !line.isEmpty {
            guard let puzzle = PuzzleCorpusBuilder.verifiedPuzzle(csvLine: Substring(line), isChess960: isChess960) else {
                continue
            }
            let key = normalizedFENKey(puzzle.fen)
            guard !blocked.contains(key) else {
                rejected += 1
                continue
            }
            let band = LichessEloBand.classify(rating: puzzle.rating)
            guard (bands[band]?.count ?? 0) < max(1, maxPerBand) else { continue }
            blocked.insert(key)
            bands[band, default: []].append(puzzle)
        }
        return LichessBandGauntlet(bands: bands, overlapRejected: rejected)
    }
}

public struct RubikScrambleCase: Sendable, Codable, Equatable {
    public let id: String
    public let size: Int
    public let scrambleDepth: Int
    public let stickers: [UInt8]
    public let splitTag: String

    public init(id: String, size: Int, scrambleDepth: Int, stickers: [UInt8], splitTag: String = "test") {
        self.id = id
        self.size = size
        self.scrambleDepth = scrambleDepth
        self.stickers = stickers
        self.splitTag = splitTag
    }

    public func makeEnvironment() throws(EnvError) -> UnifiedRubikEnv {
        try UnifiedRubikEnv(size: size, stickers: stickers)
    }
}

public enum RubikExternalSuiteGenerator {
    public static func generateDeepCubeA3x3(
        count: Int = 1000,
        scrambleDepth: Int = 25,
        seed: UInt64 = 2026,
        excludingStickers: Set<[UInt8]> = []
    ) -> [RubikScrambleCase] {
        var seen = excludingStickers
        var cases: [RubikScrambleCase] = []
        cases.reserveCapacity(max(0, count))
        var attempt: UInt64 = 0
        while cases.count < max(0, count), attempt < UInt64(max(1, count) * 8) {
            let itemSeed = seed &+ attempt &* 0x9E37_79B9_7F4A_7C15
            attempt += 1
            guard var env = try? UnifiedRubikEnv(size: 3) else { break }
            _ = env.scramble(depth: max(1, scrambleDepth), seed: itemSeed)
            guard env.outcome == .ongoing, seen.insert(env.stickers).inserted else { continue }
            let split = DatasetSplit.assign(stickers: env.stickers)
            cases.append(RubikScrambleCase(
                id: "deepcubea_3x3_\(cases.count)", size: 3, scrambleDepth: scrambleDepth,
                stickers: env.stickers, splitTag: split.rawValue))
        }
        return cases
    }

    public static let defaultWCASizes = [2, 3, 4, 5]
    public static let defaultWCADepths = [30, 50, 80, 100]

    public static func generateWCADeepSuite(
        sizes: [Int] = defaultWCASizes,
        depths: [Int] = defaultWCADepths,
        cubesPerDepth: Int = 5,
        seed: UInt64 = 4096
    ) -> [RubikScrambleCase] {
        var cases: [RubikScrambleCase] = []
        var counter: UInt64 = 0
        for size in sizes {
            for depth in depths {
                for index in 0 ..< max(0, cubesPerDepth) {
                    counter += 1
                    guard var env = try? UnifiedRubikEnv(size: size) else { continue }
                    _ = env.scramble(depth: depth, seed: seed &+ counter &* 0xBF58_476D_1CE4_E5B9)
                    let split = DatasetSplit.assign(stickers: env.stickers)
                    cases.append(RubikScrambleCase(
                        id: "wca_\(size)x\(size)_d\(depth)_\(index)", size: size, scrambleDepth: depth,
                        stickers: env.stickers, splitTag: split.rawValue))
                }
            }
        }
        return cases
    }
}
