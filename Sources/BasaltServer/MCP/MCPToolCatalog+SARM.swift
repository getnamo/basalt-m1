import BasaltCore
import Foundation

extension MCPToolCatalog {
    static var sarmAttributeDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: "sarm_attribute",
            description: "Experiment: score a prompt (and optional completion) through a trained Sparse Autoencoder Reward Model (SARM) head and return exact linear additive per-feature contributions with FP64 conservation error. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "prompt": ["type": "string", "description": "Prompt text to score and attribute"],
                "response": ["type": "string", "description": "Optional completion text appended after prompt"],
                "headPath": ["type": "string", "description": "Path to a saved SARM head directory or sarm_head.safetensors inside an allowed root"],
                "topK": ["type": "integer", "minimum": 1, "maximum": SARMFeatureOverrideParser.maxOverrides, "description": "Top contributing SAE features to return (default 16)"],
                "overrides": sarmOverridesSchema,
                "maxSeqLen": ["type": "integer", "minimum": 16, "maximum": 32_768, "description": "Maximum sequence length cap (default 1024)"],
            ], required: ["prompt", "headPath"])
        )
    }

    static var sarmSteerDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: "sarm_steer",
            description: "Surgery: set or clear counterfactual SAE feature activation overrides on a SARM reward head for the active model epoch, optionally evaluating before/after reward attribution on a prompt. Requires HITL approval when governance is active and serve --research-tools.",
            inputSchema: ResearchTool.object([
                "headPath": ["type": "string", "description": "Path to a saved SARM head directory or sarm_head.safetensors inside an allowed root"],
                "overrides": sarmOverridesSchema,
                "prompt": ["type": "string", "description": "Optional prompt to score before and after applying overrides"],
                "response": ["type": "string", "description": "Optional completion text appended after prompt"],
                "topK": ["type": "integer", "minimum": 1, "maximum": SARMFeatureOverrideParser.maxOverrides, "description": "Top contributing features to include when prompt is set (default 16)"],
                "clear": ["type": "boolean", "description": "Clear active SARM steering overrides for this head (default false)"],
                "maxSeqLen": ["type": "integer", "minimum": 16, "maximum": 32_768, "description": "Maximum sequence length cap (default 1024)"],
            ], required: ["headPath"])
        )
    }

    private static var sarmOverridesSchema: [String: Any] {
        [
            "type": "array",
            "maxItems": SARMFeatureOverrideParser.maxOverrides,
            "description": "Counterfactual SAE feature overrides [{index, value}]",
            "items": [
                "type": "object",
                "required": ["index", "value"],
                "properties": [
                    "index": ["type": "integer", "minimum": 0],
                    "value": ["type": "number"],
                ],
            ],
        ]
    }
}

extension SARMAttributeRequest {
    init(mcp args: [String: Any]?) throws(MCPFailure) {
        let prompt = try MCPArguments.required("prompt", MCPArguments.string("prompt", in: args))
        let headPath = try MCPArguments.required("headPath", MCPArguments.string("headPath", in: args))
        let response = try MCPArguments.string("response", in: args)
        let topK = try MCPArguments.integer("topK", in: args, 1 ... SARMFeatureOverrideParser.maxOverrides) ?? 16
        let maxSeqLen = try MCPArguments.integer("maxSeqLen", in: args, 16 ... 32_768) ?? 1024
        let overrides = try Self.parseOverrides(args?["overrides"])
        let request = SARMAttributeRequest(
            prompt: prompt,
            response: response,
            headPath: headPath,
            topK: topK,
            overrides: overrides,
            maxSeqLen: maxSeqLen
        )
        do throws(BasaltError) {
            try request.validate(prefix: "sarm")
        } catch {
            throw MCPFailure(error)
        }
        self = request
    }

    static func parseOverrides(_ raw: Any?) throws(MCPFailure) -> [SARMFeatureOverride] {
        guard let raw, !(raw is NSNull) else { return [] }
        guard let list = raw as? [[String: Any]] else {
            throw .invalidParams("overrides must be an array of {index, value} objects")
        }
        guard list.count <= SARMFeatureOverrideParser.maxOverrides else {
            throw .invalidParams("overrides exceeds maximum of \(SARMFeatureOverrideParser.maxOverrides)")
        }
        var out: [SARMFeatureOverride] = []
        out.reserveCapacity(list.count)
        for item in list {
            guard let index = try MCPArguments.integer("index", in: item, 0 ... (SARMConfig.maxSAEDim - 1)) else {
                throw .invalidParams("override index must be a non-negative integer")
            }
            guard let rawVal = try MCPArguments.number("value", in: item) else {
                throw .invalidParams("override value must be a finite number")
            }
            let value = Float(rawVal)
            guard value.isFinite else {
                throw .invalidParams("override value for feature \(index) must be finite")
            }
            out.append(SARMFeatureOverride(index: index, value: value))
        }
        return out
    }
}

extension SARMSteerRequest {
    init(mcp args: [String: Any]?) throws(MCPFailure) {
        let headPath = try MCPArguments.required("headPath", MCPArguments.string("headPath", in: args))
        let prompt = try MCPArguments.string("prompt", in: args)
        let response = try MCPArguments.string("response", in: args)
        let topK = try MCPArguments.integer("topK", in: args, 1 ... SARMFeatureOverrideParser.maxOverrides) ?? 16
        let maxSeqLen = try MCPArguments.integer("maxSeqLen", in: args, 16 ... 32_768) ?? 1024
        let clear = try MCPArguments.optionalBoolean("clear", in: args) ?? false
        let overrides = try SARMAttributeRequest.parseOverrides(args?["overrides"])
        var request = SARMSteerRequest(
            headPath: headPath,
            overrides: overrides,
            prompt: prompt,
            response: response,
            topK: topK,
            clear: clear
        )
        request.maxSeqLen = maxSeqLen
        do throws(BasaltError) {
            try request.validate(prefix: "sarm")
        } catch {
            throw MCPFailure(error)
        }
        self = request
    }
}
