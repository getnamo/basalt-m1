import Foundation

public struct ExpertPlacementSettings: Sendable, Equatable {
    public static let autoProfile = "auto"
    public static let defaultDecay = 0.97
    public static let defaultSwapsPerStep = 12
    public static let defaultSaveInterval = Duration.seconds(600)

    public var profile: String
    public var decay: Double
    public var swapsPerStep: Int
    public var saveInterval: Duration

    public init(
        profile: String, decay: Double = Self.defaultDecay, swapsPerStep: Int = Self.defaultSwapsPerStep,
        saveInterval: Duration = Self.defaultSaveInterval
    ) {
        (self.profile, self.decay, self.swapsPerStep, self.saveInterval) = (profile, decay, swapsPerStep, saveInterval)
    }

    public func profileURL(modelDirectory: URL, key: ExpertProfileKey) -> URL {
        guard profile != Self.autoProfile else { return key.autoURL(modelDirectory: modelDirectory) }
        return URL(fileURLWithPath: NSString(string: profile).expandingTildeInPath)
    }
}

public struct ExpertProfileKey: Sendable, Equatable, CustomStringConvertible {
    public var model: String
    public var revision: String
    public var quantization: String

    public init(model: String, revision: String, quantization: String) {
        (self.model, self.revision, self.quantization) = (model, revision, quantization)
    }

    public init(modelDirectory: URL, config: [String: Any]?) {
        let parts = modelDirectory.standardizedFileURL.pathComponents
        let snapshot = parts.firstIndex(of: "snapshots").map { $0 + 1 }.flatMap { parts.indices.contains($0) ? parts[$0] : nil }
        self.init(
            model: ModelCache.canonicalRepoId(from: modelDirectory.path), revision: snapshot ?? "local",
            quantization: Self.quantization(in: config))
    }

    public var description: String { "\(model)@\(revision) (\(quantization))" }

    public func autoURL(modelDirectory: URL) -> URL {
        let directory = modelDirectory.standardizedFileURL
        let name = String("basalt-expert-profile-\(revision)-\(quantization).json".map { $0.isLetter || $0.isNumber || "-_.".contains($0) ? $0 : "_" })
        let parts = directory.pathComponents
        guard let snapshots = parts.firstIndex(of: "snapshots"), snapshots > 0 else {
            return directory.deletingLastPathComponent().appending(component: "\(directory.lastPathComponent).\(name)")
        }
        return URL(fileURLWithPath: NSString.path(withComponents: Array(parts[..<snapshots]))).appending(component: name)
    }

    static func quantization(in config: [String: Any]?) -> String {
        guard let entries = (config?["quantization"] ?? config?["quantization_config"]) as? [String: Any] else { return "none" }
        let scalars = entries.compactMap { key, value -> String? in
            switch value {
            case let text as String: "\(key)=\(text)"
            case let number as NSNumber: "\(key)=\(number)"
            default: nil
            }
        }
        return scalars.isEmpty ? "none" : scalars.sorted().joined(separator: ",")
    }
}

public struct ExpertSwap: Sendable, Equatable {
    public let group: Int
    public let promote: Int
    public let evict: Int

    public init(group: Int, promote: Int, evict: Int) {
        (self.group, self.promote, self.evict) = (group, promote, evict)
    }
}

public struct ExpertRoutingCounts: Sendable, Equatable {
    public static let hysteresis = 1.0

    public let decay: Double
    public let layers: [Int]
    public private(set) var scores: [[Double]]
    public private(set) var hits: [[Int]]
    public private(set) var steps = 0

    public init(layers: [Int], experts: [Int], decay: Double = ExpertPlacementSettings.defaultDecay) {
        self.decay = decay.isFinite ? min(1, max(0, decay)) : ExpertPlacementSettings.defaultDecay
        self.layers = layers
        scores = experts.map { [Double](repeating: 0, count: max(0, $0)) }
        hits = experts.map { [Int](repeating: 0, count: max(0, $0)) }
    }

    public mutating func record(group: Int, _ experts: [Int]) {
        guard scores.indices.contains(group) else { return }
        for expert in experts where scores[group].indices.contains(expert) {
            scores[group][expert] += 1
            hits[group][expert] += 1
        }
    }

    public mutating func advance() {
        steps += 1
        for group in scores.indices {
            for expert in scores[group].indices { scores[group][expert] *= decay }
        }
    }

    public func ranked(group: Int) -> [Int] {
        guard scores.indices.contains(group) else { return [] }
        let row = scores[group]
        return row.indices.filter { row[$0] > 0 }.sorted { (row[$0], -$0) > (row[$1], -$1) }
    }

    public func swaps(resident: [[Int]], pinned: [Set<Int>] = [], limit: Int) -> [ExpertSwap] {
        guard limit > 0 else { return [] }
        var found: [(score: Double, swap: ExpertSwap)] = []
        for (group, held) in resident.enumerated() where scores.indices.contains(group) {
            let row = scores[group]
            let score = { (expert: Int) in row.indices.contains(expert) ? row[expert] : 0 }
            let keep = pinned.indices.contains(group) ? pinned[group] : []
            let occupied = Set(held)
            let victims = occupied.filter { !keep.contains($0) }.sorted { (score($0), $0) < (score($1), $1) }
            guard let coldest = victims.first else { continue }
            let candidates = row.indices.filter { !occupied.contains($0) && row[$0] > score(coldest) + Self.hysteresis }
                .sorted { (row[$0], -$0) > (row[$1], -$1) }
            for (promote, evict) in zip(candidates.prefix(limit), victims) where row[promote] > score(evict) + Self.hysteresis {
                found.append((row[promote], ExpertSwap(group: group, promote: promote, evict: evict)))
            }
        }
        return found.sorted { ($0.score, -$0.swap.group, -$0.swap.promote) > ($1.score, -$1.swap.group, -$1.swap.promote) }
            .prefix(limit).map(\.swap)
    }

    public mutating func seed(from profile: ExpertRoutingProfile) {
        for (group, layer) in layers.enumerated() where scores.indices.contains(group) {
            guard let found = profile.layers.first(where: { $0.layer == layer }) else { continue }
            for entry in found.rankedExperts where scores[group].indices.contains(entry.expert) {
                guard entry.decayedScore.isFinite, entry.decayedScore >= 0 else { continue }
                scores[group][entry.expert] = entry.decayedScore
                hits[group][entry.expert] = max(0, entry.count)
            }
        }
        steps = profile.totalTokens
    }

    public func profile(key: ExpertProfileKey) -> ExpertRoutingProfile {
        let built = zip(layers, scores.indices).map { layer, group in
            ExpertRoutingProfile.LayerProfile(layer: layer, rankedExperts: ranked(group: group).map {
                ExpertRoutingProfile.RankedExpert(expert: $0, count: hits[group][$0], decayedScore: scores[group][$0])
            })
        }
        return ExpertRoutingProfile(
            modelId: key.model, revision: key.revision, quantization: key.quantization, totalTokens: steps, layers: built)
    }
}

public struct ExpertPlacementStats: Sendable, Equatable, Codable {
    public var steps = 0
    public var swaps = 0
    public var swapsPerStep = 0.0
    public var hitRate = 0.0
    public var profileLoaded = false
    public var profileWarmed = 0
    public var profileSaved = false

    public init() {}

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        steps = try container.decodeIfPresent(Int.self, forKey: .steps) ?? 0
        swaps = try container.decodeIfPresent(Int.self, forKey: .swaps) ?? 0
        swapsPerStep = try container.decodeIfPresent(Double.self, forKey: .swapsPerStep) ?? 0
        hitRate = try container.decodeIfPresent(Double.self, forKey: .hitRate) ?? 0
        profileLoaded = try container.decodeIfPresent(Bool.self, forKey: .profileLoaded) ?? false
        profileWarmed = try container.decodeIfPresent(Int.self, forKey: .profileWarmed) ?? 0
        profileSaved = try container.decodeIfPresent(Bool.self, forKey: .profileSaved) ?? false
    }

    public func reported(hitRate: Double, profileSaved: Bool = false) -> ExpertPlacementStats {
        var copy = self
        copy.hitRate = hitRate
        copy.swapsPerStep = steps > 0 ? Double(swaps) / Double(steps) : 0
        copy.profileSaved = self.profileSaved || profileSaved
        return copy
    }

    enum CodingKeys: String, CodingKey {
        case steps, swaps
        case swapsPerStep = "swaps_per_step"
        case hitRate = "hit_rate"
        case profileLoaded = "profile_loaded"
        case profileWarmed = "profile_warmed"
        case profileSaved = "profile_saved"
    }
}

public struct ExpertPlacement: Sendable, Equatable {
    public var counts: ExpertRoutingCounts
    public let swapsPerStep: Int
    public var stats = ExpertPlacementStats()

    public init(counts: ExpertRoutingCounts, swapsPerStep: Int) {
        self.counts = counts
        self.swapsPerStep = max(0, swapsPerStep)
    }
}
