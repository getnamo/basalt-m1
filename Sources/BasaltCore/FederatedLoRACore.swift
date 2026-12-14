import Foundation

public enum FederatedPEFTMode: String, Sendable, Codable, Equatable, CaseIterable {
    case perFedLoRA = "per-fedlora"
    case fedMedDualBranch = "fedmed-lora"
}

public struct PerFedLoRAConfig: Sendable, Codable, Equatable {
    public var mode: FederatedPEFTMode
    public var rounds: Int
    public var innerSteps: Int
    public var fedProxMu: Float
    public var powerSGDRank: Int
    public var dualBranchGateAlpha: Float

    public init(
        mode: FederatedPEFTMode = .perFedLoRA,
        rounds: Int = 5,
        innerSteps: Int = 4,
        fedProxMu: Float = 0.0,
        powerSGDRank: Int = 0,
        dualBranchGateAlpha: Float = 0.5
    ) {
        self.mode = mode
        self.rounds = rounds
        self.innerSteps = innerSteps
        self.fedProxMu = fedProxMu
        self.powerSGDRank = powerSGDRank
        self.dualBranchGateAlpha = dualBranchGateAlpha
    }

    public func validate() throws(ClusterError) {
        guard rounds > 0, innerSteps > 0 else {
            throw .invalidTopology("federated rounds (\(rounds)) and innerSteps (\(innerSteps)) must be positive")
        }
        guard fedProxMu.isFinite, fedProxMu >= 0, powerSGDRank >= 0 else {
            throw .invalidTopology("fedProxMu (\(fedProxMu)) and powerSGDRank (\(powerSGDRank)) must be non-negative")
        }
        guard dualBranchGateAlpha.isFinite, dualBranchGateAlpha >= 0, dualBranchGateAlpha <= 1 else {
            throw .invalidTopology("dualBranchGateAlpha must be in [0, 1], got \(dualBranchGateAlpha)")
        }
    }
}

public struct ClientAggregationContribution: Sendable, Codable, Equatable {
    public var peerId: String
    public var sampleCount: Int
    public var sharedParameters: [String: [Float]]
    public var shapes: [String: [Int]]
    public var powerSGDPackets: [String: PowerSGDLowRankPacket]
    public var isDelta: Bool

    public init(
        peerId: String,
        sampleCount: Int,
        sharedParameters: [String: [Float]],
        shapes: [String: [Int]] = [:],
        powerSGDPackets: [String: PowerSGDLowRankPacket] = [:],
        isDelta: Bool = false
    ) {
        self.peerId = peerId
        self.sampleCount = sampleCount
        self.sharedParameters = sharedParameters
        self.shapes = shapes
        self.powerSGDPackets = powerSGDPackets
        self.isDelta = isDelta
    }
}

public struct PerFedLoRAAggregator: Sendable {
    public private(set) var ef21ByKey: [String: EF21ResidualState]

    public init(ef21ByKey: [String: EF21ResidualState] = [:]) {
        self.ef21ByKey = ef21ByKey
    }

    public static func isPermittedWireKey(_ key: String, mode: FederatedPEFTMode) -> Bool {
        switch mode {
        case .perFedLoRA:
            return key.hasSuffix(".lora_a") || key == "lora_a"
        case .fedMedDualBranch:
            return key.hasSuffix(".global_lora_a") || key.hasSuffix(".global_lora_b")
                || key == "global_lora_a" || key == "global_lora_b"
        }
    }

    public static func validateWireKeys(
        _ keys: some Sequence<String>,
        mode: FederatedPEFTMode,
        peerId: String
    ) throws(ClusterError) {
        for key in keys where !isPermittedWireKey(key, mode: mode) {
            throw .malformedFrame("wire privacy violation from '\(peerId)': forbidden key '\(key)' for \(mode.rawValue)")
        }
    }

    public static func filterSharedParameters(_ parameters: [String: [Float]], mode: FederatedPEFTMode) -> [String: [Float]] {
        parameters.filter { isPermittedWireKey($0.key, mode: mode) }
    }

    public static func fedProxPenalty(local: [String: [Float]], anchor: [String: [Float]], mu: Float) -> Float {
        guard mu > 0 else { return 0 }
        var sumSq: Double = 0
        for (key, vals) in local {
            guard let ref = anchor[key], ref.count == vals.count else { continue }
            for i in vals.indices {
                let d = Double(vals[i] - ref[i])
                sumSq += d * d
            }
        }
        return Float(0.5 * Double(mu) * sumSq)
    }

    public mutating func aggregate(
        globalAnchor: [String: [Float]],
        shapes: [String: [Int]],
        contributions: [ClientAggregationContribution],
        config: PerFedLoRAConfig
    ) throws(ClusterError) -> (updatedGlobal: [String: [Float]], meanResidualNorm: Float) {
        try config.validate()
        let totalSamples = try validateAndTotalSamples(contributions, mode: config.mode)
        let orderedKeys = globalAnchor.keys.sorted().filter { Self.isPermittedWireKey($0, mode: config.mode) }
        guard !orderedKeys.isEmpty else {
            throw .invalidTopology("no shared parameters matched federated mode \(config.mode.rawValue)")
        }
        let combined = try weightedAverage(keys: orderedKeys, anchor: globalAnchor, contributions: contributions, totalSamples: Double(totalSamples))
        let compressOnCoordinator = config.powerSGDRank > 0 && contributions.allSatisfy { $0.powerSGDPackets.isEmpty }
        var updatedGlobal = globalAnchor
        var residualSum: Double = 0
        var efCount = 0
        for key in orderedKeys {
            guard let anchor = globalAnchor[key], let target = combined[key] else { continue }
            if compressOnCoordinator, let shape = shapes[key], !shape.isEmpty {
                let (rows, cols) = PowerSGDCompressor.factor2D(shape: shape, total: anchor.count)
                let delta = zip(target, anchor).map { $0 - $1 }
                var keyEF = ef21ByKey[key] ?? EF21ResidualState(dimension: anchor.count)
                let ef = keyEF.stepPowerSGD(target: delta, rows: rows, cols: cols, rank: config.powerSGDRank)
                ef21ByKey[key] = keyEF
                updatedGlobal[key] = zip(anchor, ef.estimate).map { $0 + $1 }
                residualSum += Double(ef.residualNorm)
                efCount += 1
            } else {
                updatedGlobal[key] = target
            }
        }
        return (updatedGlobal, efCount > 0 ? Float(residualSum / Double(efCount)) : 0)
    }

    private func validateAndTotalSamples(_ contributions: [ClientAggregationContribution], mode: FederatedPEFTMode) throws(ClusterError) -> Int {
        guard !contributions.isEmpty else {
            throw .invalidTopology("cannot aggregate zero federated client contributions")
        }
        var total = 0
        for item in contributions {
            guard item.sampleCount > 0 else {
                throw .invalidTopology("client '\(item.peerId)' reported non-positive sampleCount \(item.sampleCount)")
            }
            try Self.validateWireKeys(item.sharedParameters.keys, mode: mode, peerId: item.peerId)
            try Self.validateWireKeys(item.powerSGDPackets.keys, mode: mode, peerId: item.peerId)
            total += item.sampleCount
        }
        return total
    }

    private func weightedAverage(
        keys: [String],
        anchor: [String: [Float]],
        contributions: [ClientAggregationContribution],
        totalSamples: Double
    ) throws(ClusterError) -> [String: [Float]] {
        var acc: [String: [Float]] = [:]
        for key in keys {
            if let base = anchor[key] { acc[key] = [Float](repeating: 0, count: base.count) }
        }
        for item in contributions {
            let weight = Double(item.sampleCount) / totalSamples
            for key in keys {
                guard let base = anchor[key], var running = acc[key] else { continue }
                let vec = try resolveClientVector(key: key, base: base, contribution: item)
                for i in running.indices { running[i] += Float(Double(vec[i]) * weight) }
                acc[key] = running
            }
        }
        return acc
    }

    private func resolveClientVector(key: String, base: [Float], contribution: ClientAggregationContribution) throws(ClusterError) -> [Float] {
        if let packet = contribution.powerSGDPackets[key] {
            guard packet.hasValidShape else {
                throw .malformedFrame("client '\(contribution.peerId)' sent invalid PowerSGD packet shape for '\(key)'")
            }
            let raw = PowerSGDCompressor.decompress(packet)
            guard raw.count == base.count else {
                throw .malformedFrame("client '\(contribution.peerId)' length mismatch for '\(key)' (\(raw.count) vs \(base.count))")
            }
            return zip(base, raw).map { $0 + $1 }
        }
        guard let values = contribution.sharedParameters[key] else {
            throw .malformedFrame("client '\(contribution.peerId)' missing shared parameter '\(key)'")
        }
        guard values.count == base.count else {
            throw .malformedFrame("client '\(contribution.peerId)' length mismatch for '\(key)' (\(values.count) vs \(base.count))")
        }
        return contribution.isDelta ? zip(base, values).map { $0 + $1 } : values
    }
}
