import Foundation

public struct ComposeContainerSpec: Sendable, Equatable, Codable {
    public var image: String
    public var command: [String]
    public var memoryGB: Double?
    public var cpus: Int?
    public var readOnlyMounts: [String]
    public var network: String?
    public var runtime: String?
    public var environment: [String: String]

    public init(image: String, command: [String] = [], memoryGB: Double? = nil, cpus: Int? = nil) {
        self.image = image
        self.command = command
        self.memoryGB = memoryGB
        self.cpus = cpus
        self.readOnlyMounts = []
        self.network = ContainerNetworkPolicy.none.rawValue
        self.environment = [:]
    }

    enum CodingKeys: String, CodingKey {
        case image, command, cpus, network, runtime, environment
        case memoryGB = "memory_gb"
        case readOnlyMounts = "read_only_mounts"
    }
}

extension ComposeSchema {
    static let containerFields: [Field] = [
        Field("image", .string),
        Field("command", .names),
        Field("memory_gb", .number),
        Field("cpus", .integer),
        Field("read_only_mounts", .names),
        Field("network", .choice(ContainerNetworkPolicy.allCases.map(\.rawValue))),
        Field("runtime", .choice(ContainerRuntimeKind.allCases.map(\.rawValue))),
        Field("environment", .variables),
    ]
}

extension ComposeSpec {
    var containerIssues: [Issue] {
        var out: [Issue] = []
        for (name, spec) in containers.sorted(by: { $0.key < $1.key }) {
            let prefix = "containers.\(name)"
            do {
                _ = try ContainerImageRef.parse(spec.image)
            } catch {
                out.append(Issue("\(prefix).image", error.localizedDescription))
            }
            if let cpus = spec.cpus, !(1...128).contains(cpus) {
                out.append(Issue("\(prefix).cpus", "must lie between 1 and 128"))
            }
            if let mem = spec.memoryGB, mem <= 0 || mem > 1024 {
                out.append(Issue("\(prefix).memory_gb", "must be positive and realistic for Apple Silicon unified memory"))
            }
            if let net = spec.network, ContainerNetworkPolicy(rawValue: net) == nil {
                out.append(Issue("\(prefix).network", "must be none, bridge, or host"))
            }
            if let rt = spec.runtime, ContainerRuntimeKind(rawValue: rt) == nil {
                out.append(Issue("\(prefix).runtime", "must be auto, apple-container, docker, or podman"))
            }
            for mount in spec.readOnlyMounts where !Self.isValidMountMapping(mount) {
                out.append(Issue("\(prefix).read_only_mounts", "mount '\(mount)' must use host:container syntax without '..'"))
            }
        }
        return out
    }

    private static func isValidMountMapping(_ raw: String) -> Bool {
        let parts = raw.split(separator: ":", maxSplits: 2, omittingEmptySubsequences: false).map(String.init)
        guard parts.count == 2 || parts.count == 3 else { return false }
        let containerPath = parts[1]
        return !parts[0].isEmpty && containerPath.hasPrefix("/") && !containerPath.contains("..")
    }
}
