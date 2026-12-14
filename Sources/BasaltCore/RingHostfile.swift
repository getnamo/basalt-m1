import Foundation

public enum RingHostfileError: Error, LocalizedError, Equatable, Sendable {
    case unreadable(path: String, reason: String)
    case invalidJSON(path: String)
    case tooFewRanks(path: String, count: Int)
    case emptyRank(path: String, rank: Int)
    case invalidAddress(path: String, rank: Int, address: String)
    case nonLoopbackAddress(path: String, rank: Int, address: String)

    public var errorDescription: String? {
        switch self {
        case .unreadable(let path, let reason):
            "ring hostfile \(path) could not be read: \(reason)"
        case .invalidJSON(let path):
            "ring hostfile \(path) must be a JSON array of per-rank address arrays, e.g. [[\"127.0.0.1:29500\"], [\"127.0.0.1:29501\"]]"
        case .tooFewRanks(let path, let count):
            "ring hostfile \(path) defines \(count) rank(s); a distributed ring needs at least 2"
        case .emptyRank(let path, let rank):
            "ring hostfile \(path) has no address for rank \(rank)"
        case .invalidAddress(let path, let rank, let address):
            "ring hostfile \(path) has invalid IPv4 host:port '\(address)' for rank \(rank)"
        case .nonLoopbackAddress(let path, let rank, let address):
            "ring hostfile \(path) uses non-loopback address '\(address)' for rank \(rank); the MLX ring backend is unauthenticated, so phase 2 only accepts IPv4 loopback (127.0.0.0/8)"
        }
    }
}

public struct RingHostfile: Sendable, Equatable {
    public let ranks: [[String]]

    public var worldSize: Int { ranks.count }

    public init(ranks: [[String]]) {
        self.ranks = ranks
    }

    public static func load(path: String) throws(RingHostfileError) -> RingHostfile {
        let expanded = (path as NSString).expandingTildeInPath
        let data: Data
        do {
            data = try Data(contentsOf: URL(fileURLWithPath: expanded))
        } catch {
            throw .unreadable(path: path, reason: error.localizedDescription)
        }
        return try parse(data: data, path: path)
    }

    public static func parse(data: Data, path: String = "<hostfile>") throws(RingHostfileError) -> RingHostfile {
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
                try validateAddress(address, path: path, rank: rank)
            }
        }
        return RingHostfile(ranks: decoded)
    }

    static func validateAddress(_ address: String, path: String, rank: Int) throws(RingHostfileError) {
        let parts = address.split(separator: ":", omittingEmptySubsequences: false)
        guard parts.count == 2 else { throw .invalidAddress(path: path, rank: rank, address: address) }
        let host = parts[0]
        let portString = parts[1]
        guard !host.isEmpty, !host.contains(where: \.isWhitespace),
              !host.contains("["), !host.contains("]"),
              let port = Int(portString), (1 ... 65535).contains(port) else {
            throw .invalidAddress(path: path, rank: rank, address: address)
        }
        guard isLoopbackIPv4(host) else {
            throw .nonLoopbackAddress(path: path, rank: rank, address: address)
        }
    }

    static func isLoopbackIPv4(_ host: Substring) -> Bool {
        let octets = host.split(separator: ".", omittingEmptySubsequences: false)
        guard octets.count == 4 else { return false }
        let values = octets.compactMap { Int($0) }
        guard values.count == 4, values.allSatisfy({ (0 ... 255).contains($0) }) else { return false }
        return values[0] == 127
    }
}
