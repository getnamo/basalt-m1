import BasaltCore
import Foundation

extension MCPToolCatalog {
    static let explainSurvivalToolName = "explain_survival"

    static var explainSurvivalDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: explainSurvivalToolName,
            description: "Experiment: Time-series and right-censored survival additive & interaction explanations (SurvNAM, CoxNAM, NATM, GATSM, OrdShap-VI/PI, SurvFD functional decomposition, and SurvSHAP-IQ). Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "method": [
                    "type": "string",
                    "enum": SurvivalExplainMethod1202.allCases.map(\.rawValue),
                    "description": "Method: survnam, coxnam, natm, gatsm, ordshap, survfd, or survshap_iq",
                ],
                "records": [
                    "type": "array",
                    "items": ["type": "object"],
                    "description": "Array of {features, time?, event?, target?, sequence?} records",
                ],
                "featureLabels": [
                    "type": "array",
                    "items": ["type": "string"],
                    "description": "Optional feature names matching featureCount",
                ],
                "targetIndex": [
                    "type": "integer",
                    "minimum": 0,
                    "description": "Record index to explain locally (default 0)",
                ],
                "timeGrid": [
                    "type": "array",
                    "items": ["type": "number"],
                    "description": "Optional evaluation time horizons",
                ],
                "order": [
                    "type": "integer",
                    "minimum": 1,
                    "maximum": SurvivalExplainLimits1202.maxOrder,
                    "description": "Maximum interaction order for survshap_iq (1..3, default 2)",
                ],
                "budget": [
                    "type": "integer",
                    "minimum": SurvivalExplainLimits1202.minBudget,
                    "maximum": SurvivalExplainLimits1202.maxBudget,
                    "description": "Coalition or permutation evaluation budget (default 128)",
                ],
                "index": [
                    "type": "string",
                    "enum": ["shapley", "sii", "k_sii", "faith_shap"],
                    "description": "Shapley interaction index (default faith_shap)",
                ],
                "seed": [
                    "type": "integer",
                    "minimum": 0,
                    "description": "Deterministic SplitMix64 seed (default 42)",
                ],
                "trainConfig": [
                    "type": "object",
                    "description": "Optional {epochs, learningRate, l2Penalty, hiddenWidth, seed}",
                ],
                "requestJSON": [
                    "type": "string",
                    "description": "Optional raw JSON string encoding SurvivalExplainRequest1202",
                ],
            ], required: [])
        )
    }

    static var explainSurvivalToolDefinition: ToolDefinition {
        let descriptor = explainSurvivalDescriptor
        let json = (try? MCPWire.encoder.encode(descriptor.inputSchema)).map { String(decoding: $0, as: UTF8.self) }
        return ToolDefinition(name: descriptor.name, description: descriptor.description, parametersJSON: json)
    }
}

extension SurvivalExplainRequest1202 {
    init(mcp args: [String: Any]?) throws(MCPFailure) {
        guard let args else {
            throw .invalidParams("explain_survival requires method and records (or requestJSON)")
        }
        let data: Data
        if let rawJSON = try MCPArguments.string("requestJSON", in: args) {
            data = Data(rawJSON.utf8)
        } else {
            guard JSONSerialization.isValidJSONObject(args) else {
                throw .invalidParams("explain_survival arguments must be a valid JSON object")
            }
            do {
                data = try JSONSerialization.data(withJSONObject: args)
            } catch {
                throw .invalidParams("explain_survival failed to serialize arguments: \(error.localizedDescription)")
            }
        }
        guard data.count <= SurvivalExplainLimits1202.maxFileBytes else {
            throw .invalidParams("explain_survival payload exceeds \(SurvivalExplainLimits1202.maxFileBytes) byte limit")
        }
        let decoded: SurvivalExplainRequest1202
        do {
            decoded = try JSONDecoder().decode(SurvivalExplainRequest1202.self, from: data)
        } catch {
            throw .invalidParams("explain_survival invalid request: \(error.localizedDescription)")
        }
        do throws(BasaltError) {
            try decoded.validate()
        } catch {
            throw MCPFailure(error)
        }
        self = decoded
    }
}

extension MCPServer {
    func explainSurvival(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let request = try SurvivalExplainRequest1202(mcp: args)
        do throws(BasaltError) {
            return .json(try SurvivalAdditive1202CoreRunner.run(request))
        } catch {
            throw MCPFailure(error)
        }
    }
}
