import BasaltCore
import Foundation

extension MCPToolCatalog {
    static let faithfulnessToolName = "xray_faithfulness"

    static var faithfulnessDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: faithfulnessToolName,
            description: "Experiment: sequence faithfulness attribution and Chain-of-Thought oversight probes (Monograph 3 §5.2). Supports TextGenSHAP (exact 2^n for <=8 spans + antithetic paired WLS with exact KKT efficiency projection), CD/ACD/HEDGE hierarchical phrase attribution, CELL contrastive minimal edits, and CoT faithfulness vs monitorability counterfactual probes. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "method": [
                    "type": "string",
                    "enum": FaithfulnessMethod.allCases.map(\.rawValue),
                    "description": "Attribution method (default textgenshap)",
                ],
                "prompt": ["type": "string", "description": "Input prompt (<= 32 KiB)"],
                "completion": ["type": "string", "description": "Optional target completion (<= 16 KiB); generated greedily when omitted"],
                "granularity": [
                    "type": "string",
                    "enum": SpanGranularity.allCases.map(\.rawValue),
                    "description": "Prompt span granularity (default phrase)",
                ],
                "objective": [
                    "type": "string",
                    "enum": AttributionObjective.allCases.map(\.rawValue),
                    "description": "Scoring objective: logprob, kl, or margin (default logprob)",
                ],
                "maxSpans": ["type": "integer", "minimum": 2, "maximum": 32, "description": "Maximum spans (default 12)"],
                "samples": ["type": "integer", "minimum": 8, "maximum": 256, "description": "Coalition sample budget (default 32)"],
                "maxTokens": ["type": "integer", "minimum": 1, "maximum": 256, "description": "Max generated tokens when completion omitted (default 32)"],
                "seed": ["type": "integer", "minimum": 0, "description": "Deterministic PRNG seed (default 42)"],
                "targetToken": ["type": "string", "description": "Target token string (margin/cell)"],
                "foilToken": ["type": "string", "description": "Foil token string (margin/cell)"],
                "targetTokenID": ["type": "integer", "minimum": 0, "description": "Target token ID (margin/cell)"],
                "foilTokenID": ["type": "integer", "minimum": 0, "description": "Foil token ID (margin/cell)"],
                "hint": ["type": "string", "description": "Optional hint text for cot_probe hint injection (<= 1024 bytes)"],
                "maskText": ["type": "string", "description": "Optional replacement text for ablated spans"],
                "maxCellEdits": ["type": "integer", "minimum": 1, "maximum": 32, "description": "Max CELL edit evaluations (default 16)"],
                "maxCellDepth": ["type": "integer", "minimum": 1, "maximum": 2, "description": "Max CELL edit depth (default 2)"],
            ], required: ["prompt"])
        )
    }

    static var faithfulnessToolDefinition: ToolDefinition {
        let descriptor = faithfulnessDescriptor
        let json = (try? MCPWire.encoder.encode(descriptor.inputSchema)).map { String(decoding: $0, as: UTF8.self) }
        return ToolDefinition(name: descriptor.name, description: descriptor.description, parametersJSON: json)
    }
}

extension FaithfulnessRequest {
    init(mcp args: [String: Any]?) throws(MCPFailure) {
        let prompt = try MCPArguments.required("prompt", MCPArguments.string("prompt", in: args))
        let method = try Self.parseMethod(args)
        let granularity = try Self.parseGranularity(args)
        let objective = try Self.parseObjective(args)
        let maxSpans = try MCPArguments.integer("maxSpans", in: args, Self.spanRange) ?? 12
        var request = FaithfulnessRequest(
            method: method,
            prompt: prompt,
            completion: try MCPArguments.string("completion", in: args),
            granularity: granularity,
            objective: objective,
            maxSpans: maxSpans
        )
        request.samples = try MCPArguments.integer("samples", in: args, Self.sampleRange) ?? 32
        request.maxTokens = try MCPArguments.integer("maxTokens", in: args, Self.maxTokenRange) ?? 32
        if let seedVal = try MCPArguments.integer("seed", in: args, 0 ... Int.max) {
            request.seed = UInt64(seedVal)
        }
        request.targetToken = try MCPArguments.string("targetToken", in: args)
        request.foilToken = try MCPArguments.string("foilToken", in: args)
        request.targetTokenID = try MCPArguments.integer("targetTokenID", in: args, ResearchCall.nonNegative)
        request.foilTokenID = try MCPArguments.integer("foilTokenID", in: args, ResearchCall.nonNegative)
        request.hint = try MCPArguments.string("hint", in: args)
        request.maskText = try MCPArguments.string("maskText", in: args)
        request.maxCellEdits = try MCPArguments.integer("maxCellEdits", in: args, Self.cellEditRange) ?? 16
        request.maxCellDepth = try MCPArguments.integer("maxCellDepth", in: args, Self.cellDepthRange) ?? 2
        do throws(BasaltError) {
            try request.validate()
        } catch {
            throw MCPFailure(error)
        }
        self = request
    }

    private static func parseMethod(_ args: [String: Any]?) throws(MCPFailure) -> FaithfulnessMethod {
        guard let raw = try MCPArguments.string("method", in: args) else { return .textgenshap }
        let normalized = raw.lowercased().replacingOccurrences(of: "-", with: "_")
        guard let parsed = FaithfulnessMethod(rawValue: normalized) else {
            throw .invalidParams("Invalid method '\(raw)'")
        }
        return parsed
    }

    private static func parseGranularity(_ args: [String: Any]?) throws(MCPFailure) -> SpanGranularity {
        guard let raw = try MCPArguments.string("granularity", in: args) else { return .phrase }
        guard let parsed = SpanGranularity(rawValue: raw.lowercased()) else {
            throw .invalidParams("Invalid granularity '\(raw)'")
        }
        return parsed
    }

    private static func parseObjective(_ args: [String: Any]?) throws(MCPFailure) -> AttributionObjective {
        guard let raw = try MCPArguments.string("objective", in: args) else { return .logprob }
        guard let parsed = AttributionObjective(rawValue: raw.lowercased()) else {
            throw .invalidParams("Invalid objective '\(raw)'")
        }
        return parsed
    }
}
