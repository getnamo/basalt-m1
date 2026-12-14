import BasaltCore
import Foundation

extension MCPToolCatalog {
    static var conceptControlDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: "concept_control",
            description: "Surgery: map [conceptId: delta] over a trained Concept Bottleneck Autoencoder (CB-AE) to an RMSNorm-preserving GeodesicSteer or rank-1 overlay, guarded by quality gate and AntiSteeringGuard with compiled trace invalidation. Requires HITL approval when governance is active and serve --research-tools.",
            inputSchema: ResearchTool.object([
                "cbaePath": ["type": "string", "description": "Path to a saved CB-AE directory or cbae.safetensors inside an allowed root"],
                "deltas": conceptDeltasSchema,
                "prompt": ["type": "string", "description": "Optional prompt to measure before/after CB-LLM concept logit impacts and KL"],
                "heldOut": ["type": "array", "items": ["type": "string"], "maxItems": ContrastRequest.heldOutPrompts.upperBound, "description": "Held-out prompts for quality gate evaluation"],
                "layerIndex": ["type": "integer", "minimum": 0, "maximum": ConceptBottleneckConfig.maxLayerIndex, "description": "Target decoder layer index (defaults to CB-AE layerIndex)"],
                "mode": ["type": "string", "enum": ConceptControlMode.allCases.map(\.rawValue), "description": "Intervention mode: geodesic or rank_one (default: geodesic)"],
                "maxKL": ["type": "number", "minimum": 0, "description": "Quality gate ceiling on mean held-out KL divergence (default: 0.5)"],
                "maxPerplexityRise": ["type": "number", "minimum": 0, "description": "Quality gate ceiling on relative perplexity rise (default: 0.1)"],
                "maxAntiSteeringRate": ["type": "number", "minimum": 0, "maximum": 1, "description": "Optional ceiling on anti-steering rate across polarity probes"],
                "clearOverlayId": ["type": "integer", "minimum": 0, "description": "Overlay ID to undo instead of applying concept deltas"],
                "topKConcepts": ["type": "integer", "minimum": 1, "maximum": ConceptDeltaParser.maxOverrides, "description": "Top active concepts to report (default: 8)"],
                "maxSeqLen": ["type": "integer", "minimum": 16, "maximum": 32_768, "description": "Maximum sequence length cap (default: 1024)"],
                "contextGate": ResearchTool.contextGateProperty,
                "polarityProbes": ResearchTool.polarityProbesProperty,
            ], required: ["cbaePath"])
        )
    }

    private static var conceptDeltasSchema: [String: Any] {
        [
            "type": "array",
            "maxItems": ConceptDeltaParser.maxOverrides,
            "description": "Concept delta interventions [{conceptId, delta}]",
            "items": [
                "type": "object",
                "required": ["conceptId", "delta"],
                "properties": [
                    "conceptId": ["type": "string"],
                    "delta": ["type": "number"],
                ],
            ],
        ]
    }
}

extension ConceptControlRequest {
    init(mcp args: [String: Any]?) throws(MCPFailure) {
        let cbaePath = try MCPArguments.required("cbaePath", MCPArguments.string("cbaePath", in: args))
        let modeRaw = try MCPArguments.string("mode", in: args) ?? ConceptControlMode.geodesic.rawValue
        guard let mode = ConceptControlMode(rawValue: modeRaw) else {
            throw .invalidParams("mode must be one of: \(ConceptControlMode.allCases.map(\.rawValue).joined(separator: ", "))")
        }
        let deltas = try Self.parseDeltas(MCPArguments.present("deltas", in: args))
        let prompt = try MCPArguments.string("prompt", in: args)
        let heldOut = try Self.parseStringList("heldOut", in: args, maxCount: ContrastRequest.heldOutPrompts.upperBound)
        let layerIndex = try MCPArguments.integer("layerIndex", in: args, 0 ... ConceptBottleneckConfig.maxLayerIndex)
        let maxKL = try MCPArguments.number("maxKL", in: args) ?? 0.5
        let maxRise = try MCPArguments.number("maxPerplexityRise", in: args) ?? 0.1
        var request = ConceptControlRequest(
            cbaePath: cbaePath,
            deltas: deltas,
            prompt: prompt,
            heldOut: heldOut,
            mode: mode
        )
        request.layerIndex = layerIndex
        request.maxKL = maxKL
        request.maxPerplexityRise = maxRise
        request.maxAntiSteeringRate = try MCPArguments.number("maxAntiSteeringRate", in: args)
        request.clearOverlayId = try MCPArguments.integer("clearOverlayId", in: args, 0 ... Int.max).map { OverlayID(rawValue: $0) }
        request.topKConcepts = try MCPArguments.integer("topKConcepts", in: args, 1 ... ConceptDeltaParser.maxOverrides) ?? 8
        request.maxSeqLen = try MCPArguments.integer("maxSeqLen", in: args, 16 ... 32_768) ?? 1024
        request.contextGate = try ContextSteerGate.parse(in: args)
        request.polarityProbes = try PolarityProbe.parseList(in: args)
        do throws(BasaltError) {
            try request.validate(prefix: "cbae")
        } catch {
            throw MCPFailure(error)
        }
        self = request
    }

    private static func parseDeltas(_ raw: Any?) throws(MCPFailure) -> [ConceptDelta] {
        guard let raw else { return [] }
        guard let list = raw as? [[String: Any]] else {
            throw .invalidParams("deltas must be an array of {conceptId, delta} objects")
        }
        guard list.count <= ConceptDeltaParser.maxOverrides else {
            throw .invalidParams("deltas exceeds maximum of \(ConceptDeltaParser.maxOverrides)")
        }
        var out: [ConceptDelta] = []
        out.reserveCapacity(list.count)
        for item in list {
            let conceptId = try MCPArguments.required("deltas.conceptId", MCPArguments.string("conceptId", in: item))
            let delta = try MCPArguments.required("deltas.delta", MCPArguments.number("delta", in: item))
            out.append(ConceptDelta(conceptId: conceptId, delta: delta))
        }
        return out
    }

    private static func parseStringList(_ key: String, in args: [String: Any]?, maxCount: Int) throws(MCPFailure) -> [String] {
        guard let raw = MCPArguments.present(key, in: args) else { return [] }
        guard let list = raw as? [String], list.count <= maxCount else {
            throw .invalidParams("\(key) must be an array of at most \(maxCount) strings")
        }
        return list
    }
}
