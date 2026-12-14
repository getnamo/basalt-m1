import Foundation

public struct ClusterNodeConfig: Sendable, Equatable, Codable {
    public var peerId: String
    public var bindHost: String
    public var port: Int
    public var secret: String
    public var identity: ClusterFrameAuth.NodeIdentity
    public var peers: [ClusterPeerEndpoint]

    public init(
        peerId: String,
        bindHost: String,
        port: Int,
        secret: String,
        identity: ClusterFrameAuth.NodeIdentity,
        peers: [ClusterPeerEndpoint] = []
    ) {
        self.peerId = peerId
        self.bindHost = bindHost
        self.port = port
        self.secret = secret
        self.identity = identity
        self.peers = peers
    }
}

public enum RingTransportBackend: String, CaseIterable, Codable, Sendable {
    case auto
    case ring
    case jaccl

    public enum Resolved: String, CaseIterable, Codable, Sendable, Equatable {
        case ring
        case jaccl
    }

    public func resolve(
        jacclAvailable: Bool,
        ibvDevicesConfigured: Bool = true
    ) throws(BasaltError) -> Resolved {
        switch self {
        case .ring:
            return .ring
        case .jaccl:
            guard jacclAvailable else {
                throw .inferenceHardwareFailure(
                    reason: "Ring Attention backend 'jaccl' (Thunderbolt RDMA) was requested, but MLXDistributed.isAvailable(.jaccl) is false on this host"
                )
            }
            guard ibvDevicesConfigured else {
                throw .inferenceHardwareFailure(
                    reason: "Ring Attention backend 'jaccl' (Thunderbolt RDMA) requires MLX_IBV_DEVICES or JACCL_IBV_DEVICES to be configured"
                )
            }
            return .jaccl
        case .auto:
            return (jacclAvailable && ibvDevicesConfigured) ? .jaccl : .ring
        }
    }
}

public struct RingHostfilePlan: Sendable, Equatable, Codable {
    public struct RankEntry: Sendable, Equatable, Codable {
        public let rank: Int
        public let peerId: String
        public let host: String
        public let port: Int
        public let isCoordinator: Bool

        public var address: String { "\(host):\(port)" }

        public init(
            rank: Int,
            peerId: String,
            host: String,
            port: Int,
            isCoordinator: Bool
        ) {
            self.rank = rank
            self.peerId = peerId
            self.host = host
            self.port = port
            self.isCoordinator = isCoordinator
        }
    }

    public static let defaultBasePort = 29500

    public let backend: RingTransportBackend
    public let basePort: Int
    public let entries: [RankEntry]
    public let ranks: [[String]]

    public var worldSize: Int { ranks.count }
    public var coordinatorAddress: String? { ranks.first?.first }

    public init(
        backend: RingTransportBackend,
        basePort: Int,
        entries: [RankEntry]
    ) {
        self.backend = backend
        self.basePort = basePort
        self.entries = entries
        self.ranks = entries.map { [$0.address] }
    }

    public static func generate(
        from config: ClusterNodeConfig,
        backend: RingTransportBackend = .auto,
        basePort: Int = defaultBasePort
    ) throws(ClusterError) -> RingHostfilePlan {
        let coordId = config.peerId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !coordId.isEmpty else {
            throw .invalidTopology("coordinator peerId must not be empty")
        }
        guard (1 ... 65_535).contains(config.port) else {
            throw .invalidEndpoint("coordinator port \(config.port) must be in 1...65535")
        }
        let coordHost = try validateHost(config.bindHost)
        guard !config.peers.isEmpty else {
            throw .invalidTopology("ring-plan requires at least one paired peer in ClusterNodeConfig (worldSize >= 2)")
        }
        let worldSize = 1 + config.peers.count
        guard (1 ... 65_535).contains(basePort), basePort + worldSize - 1 <= 65_535 else {
            throw .invalidEndpoint("basePort \(basePort) for \(worldSize) ranks exceeds valid port range 1...65535")
        }
        let orderedPeers = try validatedOrderedPeers(config.peers, coordinatorId: coordId)
        var entries = [
            RankEntry(rank: 0, peerId: coordId, host: coordHost, port: basePort, isCoordinator: true)
        ]
        for (idx, peer) in orderedPeers.enumerated() {
            let rank = idx + 1
            entries.append(
                RankEntry(rank: rank, peerId: peer.peerId, host: peer.host, port: basePort + rank, isCoordinator: false)
            )
        }
        return RingHostfilePlan(backend: backend, basePort: basePort, entries: entries)
    }

    public func hostfileJSONData() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted]
        return try encoder.encode(ranks)
    }

    public func hostfileJSONString() throws -> String {
        String(decoding: try hostfileJSONData(), as: UTF8.self)
    }

    public func environmentHints(hostfilePath: String, ibvDevicesPath: String? = nil) -> [String: String] {
        var env: [String: String] = ["MLX_HOSTFILE": hostfilePath]
        if let coordinatorAddress, backend != .ring {
            env["MLX_JACCL_COORDINATOR"] = coordinatorAddress
        }
        if let ibvDevicesPath, !ibvDevicesPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            env["MLX_IBV_DEVICES"] = ibvDevicesPath
        }
        return env
    }

    public static func loadHostfile(path: String) throws(RingHostfileError) -> RingHostfile {
        let expanded = (path as NSString).expandingTildeInPath
        let data: Data
        do {
            data = try Data(contentsOf: URL(fileURLWithPath: expanded))
        } catch {
            throw .unreadable(path: path, reason: error.localizedDescription)
        }
        return try parseHostfile(data: data, path: path)
    }

    public static func parseHostfile(data: Data, path: String = "<hostfile>") throws(RingHostfileError) -> RingHostfile {
        let decoded: [[String]]
        do {
            decoded = try JSONDecoder().decode([[String]].self, from: data)
        } catch {
            throw .invalidJSON(path: path)
        }
        guard decoded.count >= 2 else { throw .tooFewRanks(path: path, count: decoded.count) }
        for (rank, addresses) in decoded.enumerated() {
            guard !addresses.isEmpty else { throw .emptyRank(path: path, rank: rank) }
            for address in addresses {
                try validateHostfileAddress(address, path: path, rank: rank)
            }
        }
        return RingHostfile(ranks: decoded)
    }

    private static func validatedOrderedPeers(
        _ peers: [ClusterPeerEndpoint],
        coordinatorId: String
    ) throws(ClusterError) -> [ClusterPeerEndpoint] {
        var seenIds: Set<String> = [coordinatorId]
        var normalized: [ClusterPeerEndpoint] = []
        normalized.reserveCapacity(peers.count)
        for peer in peers {
            let pid = peer.peerId.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !pid.isEmpty else {
                throw .invalidEndpoint("peerId must not be empty")
            }
            guard seenIds.insert(pid).inserted else {
                throw .invalidTopology("duplicate or coordinator-matching peerId '\(pid)'")
            }
            guard peer.scheme != "loopback", (1 ... 65_535).contains(peer.port) else {
                throw .invalidEndpoint("peer '\(pid)' requires an explicit TCP port in 1...65535 (got \(peer.scheme)://\(peer.host):\(peer.port))")
            }
            let host = try validateHost(peer.host)
            normalized.append(try ClusterPeerEndpoint(peerId: pid, scheme: peer.scheme, host: host, port: peer.port))
        }
        return normalized.sorted { lhs, rhs in
            if lhs.peerId != rhs.peerId { return lhs.peerId < rhs.peerId }
            if lhs.host != rhs.host { return lhs.host < rhs.host }
            return lhs.port < rhs.port
        }
    }

    private static func validateHost(_ rawHost: String) throws(ClusterError) -> String {
        let valid = try ClusterFrameAuth.validateBindHost(rawHost)
        guard !valid.contains(":"), !valid.contains("["), !valid.contains("]") else {
            throw .invalidEndpoint("host '\(rawHost)' must be an IPv4 address or hostname without ':' or brackets")
        }
        let labels = valid.split(separator: ".", omittingEmptySubsequences: false)
        if labels.allSatisfy({ !$0.isEmpty && $0.allSatisfy(\.isNumber) }), labels.count != 4 {
            throw .invalidEndpoint("invalid IPv4 address '\(rawHost)'")
        }
        return valid
    }

    private static func validateHostfileAddress(
        _ address: String,
        path: String,
        rank: Int
    ) throws(RingHostfileError) {
        let parts = address.split(separator: ":", omittingEmptySubsequences: false)
        guard parts.count == 2 else { throw .invalidAddress(path: path, rank: rank, address: address) }
        let rawHost = String(parts[0])
        let portString = parts[1]
        guard !rawHost.isEmpty,
              !rawHost.contains(where: \.isWhitespace),
              !rawHost.contains("["),
              !rawHost.contains("]"),
              let port = Int(portString),
              (1 ... 65_535).contains(port) else {
            throw .invalidAddress(path: path, rank: rank, address: address)
        }
        guard (try? validateHost(rawHost)) != nil else {
            throw .invalidAddress(path: path, rank: rank, address: address)
        }
    }
}

public enum RingGateVerdict: String, Codable, Sendable, Equatable {
    case go = "GO"
    case noGo = "NO-GO"
}

public struct RingGateCheck: Sendable, Equatable, Codable {
    public let id: String
    public let label: String
    public let measured: String
    public let threshold: String
    public let passed: Bool

    public init(id: String, label: String, measured: String, threshold: String, passed: Bool) {
        self.id = id
        self.label = label
        self.measured = measured
        self.threshold = threshold
        self.passed = passed
    }
}

public struct RingTwoMacGateInput: Sendable, Equatable, Codable {
    public struct NodeBenchmark: Sendable, Equatable, Codable {
        public let maxContextTokens: Int
        public let decode32kTokPerSec: Double
        public let swapBytes: UInt64

        public init(maxContextTokens: Int, decode32kTokPerSec: Double, swapBytes: UInt64 = 0) {
            self.maxContextTokens = maxContextTokens
            self.decode32kTokPerSec = decode32kTokPerSec
            self.swapBytes = swapBytes
        }
    }

    public let contextGainRatio: Double
    public let decode32kTokPerSecRatio: Double
    public let greedyTokensMatch: Bool
    public let swapBytes: UInt64
    public let backend: RingTransportBackend.Resolved

    public init(
        contextGainRatio: Double,
        decode32kTokPerSecRatio: Double,
        greedyTokensMatch: Bool,
        swapBytes: UInt64,
        backend: RingTransportBackend.Resolved = .jaccl
    ) {
        self.contextGainRatio = contextGainRatio
        self.decode32kTokPerSecRatio = decode32kTokPerSecRatio
        self.greedyTokensMatch = greedyTokensMatch
        self.swapBytes = swapBytes
        self.backend = backend
    }

    public init(
        singleMac: NodeBenchmark,
        twoMac: NodeBenchmark,
        greedyTokensMatch: Bool,
        backend: RingTransportBackend.Resolved = .jaccl
    ) {
        let contextRatio: Double = if singleMac.maxContextTokens > 0, twoMac.maxContextTokens > 0 {
            Double(twoMac.maxContextTokens) / Double(singleMac.maxContextTokens)
        } else {
            0
        }
        let decodeRatio: Double = if singleMac.decode32kTokPerSec.isFinite,
                                     singleMac.decode32kTokPerSec > 0,
                                     twoMac.decode32kTokPerSec.isFinite,
                                     twoMac.decode32kTokPerSec >= 0 {
            twoMac.decode32kTokPerSec / singleMac.decode32kTokPerSec
        } else {
            0
        }
        self.init(
            contextGainRatio: contextRatio,
            decode32kTokPerSecRatio: decodeRatio,
            greedyTokensMatch: greedyTokensMatch,
            swapBytes: twoMac.swapBytes,
            backend: backend
        )
    }
}

public struct RingTwoMacGateReport: Sendable, Equatable, Codable {
    public let verdict: RingGateVerdict
    public let input: RingTwoMacGateInput
    public let checks: [RingGateCheck]
    public let failures: [String]
    public let markdownTable: String

    public var isGo: Bool { verdict == .go }

    public init(
        verdict: RingGateVerdict,
        input: RingTwoMacGateInput,
        checks: [RingGateCheck],
        failures: [String],
        markdownTable: String
    ) {
        self.verdict = verdict
        self.input = input
        self.checks = checks
        self.failures = failures
        self.markdownTable = markdownTable
    }
}

public enum RingTwoMacGateEvaluator: Sendable {
    public static let minContextGainRatio: Double = 1.7
    public static let minDecode32kRatio: Double = 0.75
    public static let maxSwapBytes: UInt64 = 0

    private static let posixLocale = Locale(identifier: "en_US_POSIX")

    public static func evaluate(_ input: RingTwoMacGateInput) -> RingTwoMacGateReport {
        let contextPassed = input.contextGainRatio.isFinite && input.contextGainRatio >= minContextGainRatio
        let decodePassed = input.decode32kTokPerSecRatio.isFinite && input.decode32kTokPerSecRatio >= minDecode32kRatio
        let parityPassed = input.greedyTokensMatch
        let swapPassed = input.swapBytes <= maxSwapBytes

        let checks = [
            RingGateCheck(
                id: "context_gain",
                label: "Context Gain",
                measured: formatRatio(input.contextGainRatio),
                threshold: ">= 1.70x",
                passed: contextPassed
            ),
            RingGateCheck(
                id: "decode_32k_ratio",
                label: "32k Decode Speed",
                measured: formatRatio(input.decode32kTokPerSecRatio),
                threshold: ">= 0.75x",
                passed: decodePassed
            ),
            RingGateCheck(
                id: "greedy_parity",
                label: "Greedy Parity",
                measured: input.greedyTokensMatch ? "match" : "mismatch",
                threshold: "true",
                passed: parityPassed
            ),
            RingGateCheck(
                id: "swap_bytes",
                label: "Swap Bytes",
                measured: "\(input.swapBytes) B",
                threshold: "0 B",
                passed: swapPassed
            ),
        ]
        let failures = checks.filter { !$0.passed }.map { "\($0.label) (\($0.measured) vs \($0.threshold))" }
        let verdict: RingGateVerdict = failures.isEmpty ? .go : .noGo
        let table = renderMarkdownTable(checks: checks, verdict: verdict, backend: input.backend)
        return RingTwoMacGateReport(
            verdict: verdict,
            input: input,
            checks: checks,
            failures: failures,
            markdownTable: table
        )
    }

    public static func renderMarkdownTable(
        checks: [RingGateCheck],
        verdict: RingGateVerdict,
        backend: RingTransportBackend.Resolved
    ) -> String {
        var lines = [
            "| Criterion | Measured | Gate | Status |",
            "| --- | --- | --- | --- |",
        ]
        for check in checks {
            let status = check.passed ? "PASS" : "FAIL"
            lines.append("| \(check.label) | \(check.measured) | \(check.threshold) | \(status) |")
        }
        lines.append("| Verdict (`\(backend.rawValue)`) | \(verdict.rawValue) | all pass | \(verdict.rawValue) |")
        return lines.joined(separator: "\n")
    }

    private static func formatRatio(_ value: Double) -> String {
        guard value.isFinite else { return String(value) }
        return String(format: "%.2fx", locale: posixLocale, value)
    }
}
