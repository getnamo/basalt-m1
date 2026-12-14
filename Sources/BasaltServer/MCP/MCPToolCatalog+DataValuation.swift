import BasaltCore
import Foundation

extension MCPToolCatalog {
    static var dataValuationDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: "data_valuation",
            description: "Experiment: 1-run in-run Data Shapley, Beta Shapley, Data Banzhaf, and Leave-One-Out sample valuation and pruning, plus LOCO/SAGE/SPVIM global feature importance over inline coalition games. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "method": ["type": "string", "enum": DataValuationMethod.allCases.map(\.rawValue), "description": "Data valuation method: in_run_shapley (default), beta_shapley, data_banzhaf, or leave_one_out"],
                "importanceMethod": ["type": "string", "enum": GlobalImportanceMethod.allCases.map(\.rawValue), "description": "Global feature importance method over inline game: loco, sage, or spvim"],
                "datasetPath": ["type": "string", "description": "Path to training/calibration dataset JSONL inside allowed roots"],
                "validationPath": ["type": "string", "description": "Optional held-out validation dataset JSONL inside allowed roots"],
                "samples": ["type": "array", "items": ["type": "string"], "description": "Inline text training samples"],
                "validationSamples": ["type": "array", "items": ["type": "string"], "description": "Inline validation text samples (min 2)"],
                "pairs": ["type": "array", "items": ["type": "object"], "description": "Inline preference pairs {prompt, chosen, rejected}"],
                "validationPairs": ["type": "array", "items": ["type": "object"], "description": "Inline validation preference pairs (min 2)"],
                "game": [
                    "type": "object",
                    "required": ["featureCount", "observations"],
                    "properties": [
                        "featureCount": ["type": "integer", "minimum": 1, "maximum": ExplainabilityLimits.maxFeatures],
                        "featureLabels": ["type": "array", "items": ["type": "string"]],
                        "observations": ["type": "array", "minItems": 1, "maxItems": ExplainabilityLimits.maxObservations],
                    ],
                    "description": "Inline coalition game for cooperative valuation or global feature importance",
                ],
                "validationFraction": ["type": "number", "exclusiveMinimum": 0, "maximum": 0.9, "description": "Validation split fraction when validation set is omitted (default 0.2)"],
                "pruneBottomFraction": ["type": "number", "minimum": 0, "maximum": 0.9, "description": "Bottom fraction of low-value samples to prune in [0, 0.9] (default 0.0)"],
                "betaAlpha": ["type": "number", "exclusiveMinimum": 0, "maximum": 1000, "description": "Beta Shapley alpha parameter (default 4.0)"],
                "betaBeta": ["type": "number", "exclusiveMinimum": 0, "maximum": 1000, "description": "Beta Shapley beta parameter (default 1.0)"],
                "iterations": ["type": "integer", "minimum": 1, "maximum": 1000, "description": "1-run valuation steps (default 1)"],
                "learningRate": ["type": "number", "exclusiveMinimum": 0, "maximum": 1, "description": "Step scale for 1-run gradient valuation (default 1e-4)"],
                "maxSeqLen": ["type": "integer", "minimum": 16, "maximum": 32_768, "description": "Maximum sequence token length (default 512)"],
                "budget": ["type": "integer", "minimum": ExplainabilityLimits.minBudget, "maximum": ExplainabilityLimits.maxBudget, "description": "Coalition evaluation budget for SAGE/SPVIM (default 128)"],
                "paired": ["type": "boolean", "description": "Use paired antithetic sampling for SAGE/SPVIM (default true)"],
                "confidenceLevel": ["type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1, "description": "Confidence interval level for SPVIM/LOCO (default 0.95)"],
                "seed": ["type": "integer", "minimum": 0, "description": "Deterministic SplitMix64 seed (default 42)"],
                "outputPath": ["type": "string", "description": "Optional output path inside allowed roots for pruned dataset"],
                "topK": ["type": "integer", "minimum": 1, "maximum": 10_000, "description": "Optional limit on returned ranked entries"],
            ], required: [])
        )
    }

    static var dataValuationToolDefinition: ToolDefinition {
        let descriptor = dataValuationDescriptor
        let json = (try? MCPWire.encoder.encode(descriptor.inputSchema)).map { String(decoding: $0, as: UTF8.self) }
        return ToolDefinition(name: descriptor.name, description: descriptor.description, parametersJSON: json)
    }
}

extension TrainingValuationHTTPPayload {
    init(mcp args: [String: Any]?) throws(MCPFailure) {
        guard let args else {
            throw .invalidParams("data_valuation requires arguments")
        }
        guard JSONSerialization.isValidJSONObject(args) else {
            throw .invalidParams("data_valuation: arguments must be a valid JSON object")
        }
        let data: Data
        do {
            data = try JSONSerialization.data(withJSONObject: args)
        } catch {
            throw .invalidParams("data_valuation: failed to serialize arguments: \(error.localizedDescription)")
        }
        do {
            self = try JSONDecoder().decode(TrainingValuationHTTPPayload.self, from: data)
        } catch {
            throw .invalidParams("data_valuation: invalid arguments: \(error.localizedDescription)")
        }
    }
}
