import BasaltCore
import Foundation

enum ContainerTool: String, CaseIterable, Sendable {
    case list = "containers_list"
    case inspect = "containers_inspect"
    case pull = "containers_pull"
    case push = "containers_push"

    var summary: String {
        switch self {
        case .list:
            "List cached OCI/ModelPack container checkpoints, available local runtimes, and Hugging Face cr.hf.co container repos."
        case .inspect:
            "Inspect an OCI container or ModelPack artifact manifest, layers, diff_ids, platforms, and referrers on cr.hf.co."
        case .pull:
            "Pull and SHA-256 verify a container or ModelPack artifact from cr.hf.co into the local Basalt container cache."
        case .push:
            "Package and push an MLX checkpoint or directory as an OCI ModelPack artifact to cr.hf.co."
        }
    }

    var inputSchema: [String: Any] {
        switch self {
        case .list:
            [
                "type": "object",
                "properties": [
                    "org": ["type": "string", "description": "Optional Hugging Face org or user namespace"],
                    "scope": ["type": "string", "enum": ["all", "local", "hub"], "description": "Filter local cache vs Hub"],
                ],
                "additionalProperties": false,
            ]
        case .inspect:
            [
                "type": "object",
                "properties": [
                    "ref": ["type": "string", "description": "Container image ref, e.g. cr.hf.co/org/model:latest"],
                ],
                "required": ["ref"],
                "additionalProperties": false,
            ]
        case .pull:
            [
                "type": "object",
                "properties": [
                    "ref": ["type": "string", "description": "Container image ref to pull"],
                    "preserveDigests": ["type": "boolean", "description": "Preserve compressed digests and skip Xet reconstruction"],
                    "requireVerified": ["type": "boolean", "description": "Fail if any layer digest is missing or unverified"],
                ],
                "required": ["ref"],
                "additionalProperties": false,
            ]
        case .push:
            [
                "type": "object",
                "properties": [
                    "source": ["type": "string", "description": "Local checkpoint directory or cached model repo id"],
                    "ref": ["type": "string", "description": "Target container ref, e.g. cr.hf.co/org/model:latest"],
                    "private": ["type": "boolean", "description": "Create private repository on Hugging Face Hub"],
                    "preserveDigests": ["type": "boolean", "description": "Compress layers instead of uncompressed Xet diff_ids"],
                ],
                "required": ["source", "ref"],
                "additionalProperties": false,
            ]
        }
    }
}

extension MCPToolCatalog {
    static var containerDescriptors: [MCPToolDescriptor] {
        ContainerTool.allCases.map {
            MCPToolDescriptor(name: $0.rawValue, description: $0.summary, inputSchema: AnyCodable($0.inputSchema))
        }
    }
}
