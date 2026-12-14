import BasaltCore
import Foundation

extension MCPToolCatalog {
    static let graphExplain1200ToolName = "compose_explain_graph"

    static var graphExplain1200Descriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: graphExplain1200ToolName,
            description: "Experiment: Graph Neural Additive Networks (GNAN) exact distance-decomposed attribution and GraphSHAP-IQ exact receptive-field interaction indices (Shapley, SII, k-SII, Faith-SHAP, Banzhaf) for Compose v3 DAGs and scientific graphs. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "topology": [
                    "type": "object",
                    "required": ["nodeCount", "nodeFeatures"],
                    "properties": [
                        "nodeCount": ["type": "integer", "minimum": 1, "maximum": Graph1200Limits.maxNodes],
                        "nodeLabels": ["type": "array", "items": ["type": "string"]],
                        "edges": ["type": "array"],
                        "nodeFeatures": ["type": "array"],
                        "directed": ["type": "boolean"],
                        "featureLabels": ["type": "array", "items": ["type": "string"]],
                    ],
                    "description": "Graph topology (nodes, edges, and node feature matrix)",
                ],
                "method": ["type": "string", "enum": GraphExplainMethod.allCases.map(\.rawValue), "description": "gnan or graph_shap_iq (default)"],
                "kernel": [
                    "type": "object",
                    "properties": [
                        "kind": ["type": "string", "enum": GraphDistanceKernelKind.allCases.map(\.rawValue)],
                        "gamma": ["type": "number", "exclusiveMinimum": 0],
                        "alpha": ["type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1],
                        "time": ["type": "number", "minimum": 0],
                        "maxHops": ["type": "integer", "minimum": 0, "maximum": Graph1200Limits.maxHops],
                    ],
                    "description": "Distance kernel config (shortest_path, ppr, or diffusion)",
                ],
                "index": ["type": "string", "enum": InteractionIndexKind.allCases.map(\.rawValue), "description": "Interaction index: shapley, sii, k_sii, faith_shap, or banzhaf"],
                "order": ["type": "integer", "minimum": 1, "maximum": Graph1200Limits.maxOrder, "description": "Maximum interaction order (1..3)"],
                "hops": ["type": "integer", "minimum": 1, "maximum": Graph1200Limits.maxHops, "description": "Message-passing hop depth (1..6)"],
                "banzhafP": ["type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1, "description": "Banzhaf inclusion probability p"],
                "topK": ["type": "integer", "minimum": 1, "maximum": ExplainabilityLimits.maxTopK, "description": "Maximum ranked interactions returned"],
                "seed": ["type": "integer", "minimum": 0, "description": "Deterministic SplitMix64 seed"],
                "mpnnLayers": ["type": "integer", "minimum": 1, "maximum": Graph1200Limits.maxHops, "description": "Optional override for MPNN layer depth"],
            ], required: ["topology"])
        )
    }

    static var graphExplain1200ToolDefinition: ToolDefinition {
        let descriptor = graphExplain1200Descriptor
        let json = (try? MCPWire.encoder.encode(descriptor.inputSchema)).map { String(decoding: $0, as: UTF8.self) }
        return ToolDefinition(name: descriptor.name, description: descriptor.description, parametersJSON: json)
    }
}

extension GraphExplainRequest {
    init(mcp args: [String: Any]?) throws(MCPFailure) {
        let topology = try Self.decodeTopology(args?["topology"])
        let method = try Self.parseEnum("method", in: args, default: GraphExplainMethod.graphShapIQ)
        let index = try Self.parseEnum("index", in: args, default: InteractionIndexKind.faithSHAP)
        let kernel = try Self.decodeKernel(args?["kernel"])
        var request = GraphExplainRequest(topology: topology, method: method)
        request.kernel = kernel
        request.index = index
        request.order = try MCPArguments.integer("order", in: args, 1 ... Graph1200Limits.maxOrder) ?? request.order
        request.hops = try MCPArguments.integer("hops", in: args, 1 ... Graph1200Limits.maxHops) ?? request.hops
        request.banzhafP = try MCPArguments.double("banzhafP", in: args) ?? request.banzhafP
        request.topK = try MCPArguments.integer("topK", in: args, 1 ... ExplainabilityLimits.maxTopK) ?? request.topK
        if let rawSeed = try MCPArguments.integer("seed", in: args, ResearchCall.nonNegative) {
            request.seed = UInt64(rawSeed)
        }
        request.mpnnLayers = try MCPArguments.integer("mpnnLayers", in: args, 1 ... Graph1200Limits.maxHops)
        do throws(BasaltError) {
            try request.validate()
        } catch {
            throw MCPFailure(error)
        }
        self = request
    }

    private static func decodeTopology(_ raw: Any?) throws(MCPFailure) -> GraphTopologyInput {
        guard let raw, !(raw is NSNull), JSONSerialization.isValidJSONObject(raw) else {
            throw .invalidParams("compose_explain_graph requires a valid topology JSON object")
        }
        do {
            let data = try JSONSerialization.data(withJSONObject: raw)
            return try JSONDecoder().decode(GraphTopologyInput.self, from: data)
        } catch {
            throw .invalidParams("invalid topology object: \(error.localizedDescription)")
        }
    }

    private static func decodeKernel(_ raw: Any?) throws(MCPFailure) -> GraphKernelConfig {
        guard let raw, !(raw is NSNull) else { return GraphKernelConfig() }
        if let kindStr = raw as? String {
            guard let kind = GraphDistanceKernelKind(rawValue: kindStr) else {
                throw .invalidParams("invalid kernel '\(kindStr)'")
            }
            return GraphKernelConfig(kind: kind)
        }
        guard JSONSerialization.isValidJSONObject(raw) else {
            throw .invalidParams("kernel must be a string or JSON object")
        }
        do {
            let data = try JSONSerialization.data(withJSONObject: raw)
            return try JSONDecoder().decode(GraphKernelConfig.self, from: data)
        } catch {
            throw .invalidParams("invalid kernel object: \(error.localizedDescription)")
        }
    }

    private static func parseEnum<T: RawRepresentable>(
        _ key: String,
        in args: [String: Any]?,
        default fallback: T
    ) throws(MCPFailure) -> T where T.RawValue == String {
        guard let raw = try MCPArguments.string(key, in: args) else { return fallback }
        guard let parsed = T(rawValue: raw) else {
            throw .invalidParams("invalid \(key) '\(raw)'")
        }
        return parsed
    }
}

extension MCPServer {
    func composeExplainGraph1200(_ args: [String: Any]?) throws(MCPFailure) -> ToolResult {
        let request = try GraphExplainRequest(mcp: args)
        do throws(BasaltError) {
            return .json(try GraphExplain1200Core.explain(request))
        } catch {
            throw MCPFailure(error)
        }
    }
}
