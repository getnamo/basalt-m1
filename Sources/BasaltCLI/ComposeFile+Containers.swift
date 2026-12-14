import BasaltCore
import Foundation
import Yams

extension ComposeFile.Walk {
    mutating func parseContainersV22(_ node: Node?, into spec: inout ComposeSpec) {
        guard let node else { return }
        guard case .mapping(let map) = node else {
            issue("containers", node, "containers must be a mapping")
            return
        }
        var parsed: [String: ComposeContainerSpec] = [:]
        for (keyNode, valueNode) in map {
            guard let name = keyNode.scalar?.string else {
                issue("containers", keyNode, "container service name must be a string")
                continue
            }
            guard let cf = fields(valueNode, path: "containers.\(name)", section: "compose_container") else { continue }
            var container = ComposeContainerSpec(
                image: text(cf["image"], "containers.\(name).image") ?? "",
                command: list(cf["command"], "containers.\(name).command"),
                memoryGB: number(cf["memory_gb"], "containers.\(name).memory_gb"),
                cpus: integer(cf["cpus"], "containers.\(name).cpus")
            )
            container.readOnlyMounts = list(cf["read_only_mounts"], "containers.\(name).read_only_mounts")
            container.network = text(cf["network"], "containers.\(name).network") ?? ContainerNetworkPolicy.none.rawValue
            container.runtime = text(cf["runtime"], "containers.\(name).runtime")
            container.environment = stringVariables(cf["environment"], path: "containers.\(name).environment")
            parsed[name] = container
        }
        spec.containers = parsed
    }

    private mutating func stringVariables(_ node: Node?, path: String) -> [String: String] {
        guard let node else { return [:] }
        guard case .mapping(let map) = node else {
            issue(path, node, "environment must be a key-value map")
            return [:]
        }
        var env: [String: String] = [:]
        for (kNode, vNode) in map {
            if let key = kNode.scalar?.string, let value = vNode.scalar?.string {
                env[key] = value
            } else {
                issue(path, vNode, "environment keys and values must be scalars")
            }
        }
        return env
    }
}
