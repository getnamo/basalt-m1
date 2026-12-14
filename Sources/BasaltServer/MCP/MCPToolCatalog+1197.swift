import BasaltCore
import Foundation

extension MCPToolCatalog {
    static let explainMetagameToolName = "explain_metagame"

    static var explainMetagameDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: explainMetagameToolName,
            description: "Experiment: Amortized SHAP-GAM & Meta-Attribution estimators (FastSHAP, KernelSHAP-IQ, InstaSHAP + GAM R^2 leakage diagnostic, Tensor-Network TN-SHAP, and The Metagame directed 2nd-order attributions). Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "prompt": ["type": "string", "maxLength": ExplainabilityLimits.maxPromptCharacters, "description": "Prompt text split into spans when spans is omitted"],
                "spans": ["type": "array", "items": ["type": "string"], "minItems": 1, "maxItems": ExplainabilityLimits.maxSpans, "description": "Explicit prompt spans"],
                "baselineText": ["type": "string", "description": "Optional replacement text for absent spans"],
                "objective": ["type": "string", "enum": InteractionObjective.allCases.map(\.rawValue), "description": "Scoring objective: logit_diff, target_logprob, or sequence_logprob"],
                "targetToken": ["type": "string", "description": "Target token text"],
                "foilToken": ["type": "string", "description": "Foil token text"],
                "targetTokenID": ["type": "integer", "minimum": 0, "description": "Target token ID"],
                "foilTokenID": ["type": "integer", "minimum": 0, "description": "Foil token ID"],
                "completion": ["type": "string", "description": "Completion text for sequence_logprob"],
                "game": [
                    "type": "object",
                    "required": ["featureCount", "observations"],
                    "properties": [
                        "featureCount": ["type": "integer", "minimum": 1, "maximum": ExplainabilityLimits.maxFeatures],
                        "featureLabels": ["type": "array", "items": ["type": "string"]],
                        "observations": ["type": "array", "minItems": 1, "maxItems": ExplainabilityLimits.maxObservations],
                    ],
                    "description": "Precomputed inline coalition game specification",
                ],
                "method": ["type": "string", "enum": AmortizedSHAPMethod.allCases.map(\.rawValue), "description": "Estimator: fastshap, kernelshap-iq, instashap, tn-shap, or metagame"],
                "index": ["type": "string", "enum": ["shapley", "sii", "k_sii", "faith_shap"], "description": "Interaction index"],
                "order": ["type": "integer", "minimum": 1, "maximum": ExplainabilityLimits.maxOrder, "description": "Maximum interaction order"],
                "budget": ["type": "integer", "minimum": ExplainabilityLimits.minBudget, "maximum": ExplainabilityLimits.maxBudget, "description": "Coalition evaluation budget"],
                "seed": ["type": "integer", "minimum": 0, "description": "Deterministic SplitMix64 seed"],
                "epochs": ["type": "integer", "minimum": 1, "maximum": 5000, "description": "Training epochs"],
                "learningRate": ["type": "number", "exclusiveMinimum": 0, "maximum": 10, "description": "Adam learning rate"],
                "tensorRank": ["type": "integer", "minimum": 1, "maximum": 64, "description": "CP/TT rank for tn-shap"],
                "gamR2Threshold": ["type": "number", "minimum": 0, "maximum": 1, "description": "GAM R^2 threshold for InstaSHAP leakage check"],
                "topK": ["type": "integer", "minimum": 1, "maximum": ExplainabilityLimits.maxTopK, "description": "Maximum ranked entries returned"],
            ], required: [])
        )
    }

    static var explainMetagameToolDefinition: ToolDefinition {
        let descriptor = explainMetagameDescriptor
        let json = (try? MCPWire.encoder.encode(descriptor.inputSchema)).map { String(decoding: $0, as: UTF8.self) }
        return ToolDefinition(name: descriptor.name, description: descriptor.description, parametersJSON: json)
    }
}

extension AmortizedExplainRequest {
    init(mcp args: [String: Any]?) throws(MCPFailure) {
        let method = try Self.parseMethod(in: args)
        var request = try Self.initSource(args: args, method: method)
        try request.applyOptions(args, defaultMethod: method)
        do throws(BasaltError) {
            try request.validate()
        } catch {
            throw MCPFailure(error)
        }
        self = request
    }

    private static func parseMethod(in args: [String: Any]?) throws(MCPFailure) -> AmortizedSHAPMethod {
        guard let raw = try MCPArguments.string("method", in: args) else { return .metagame }
        guard let parsed = AmortizedSHAPMethod(flexible: raw) else {
            throw .invalidParams("invalid method '\(raw)'")
        }
        return parsed
    }

    private static func initSource(args: [String: Any]?, method: AmortizedSHAPMethod) throws(MCPFailure) -> AmortizedExplainRequest {
        let prompt = try MCPArguments.string("prompt", in: args)
        let spans = try Self.optionalStringArray("spans", in: args)
        let game = try Self.decodeGame(args?["game"])
        if let game {
            guard prompt == nil, spans == nil else {
                throw .invalidParams("specify either game or prompt/spans, not both")
            }
            return AmortizedExplainRequest(game: game, method: method)
        }
        if let spans {
            var req = AmortizedExplainRequest(spans: spans, method: method)
            req.prompt = prompt
            return req
        }
        if let prompt {
            return AmortizedExplainRequest(prompt: prompt, method: method)
        }
        throw .invalidParams("explain_metagame requires prompt, spans, or game")
    }

    private mutating func applyOptions(_ args: [String: Any]?, defaultMethod: AmortizedSHAPMethod) throws(MCPFailure) {
        baselineText = try MCPArguments.string("baselineText", in: args)
        if let objRaw = try MCPArguments.string("objective", in: args) {
            guard let parsed = InteractionObjective(rawValue: objRaw) else {
                throw .invalidParams("invalid objective '\(objRaw)'")
            }
            objective = parsed
        }
        if let idxRaw = try MCPArguments.string("index", in: args) {
            guard let parsed = InteractionIndexKind(rawValue: idxRaw), parsed != .banzhaf else {
                throw .invalidParams("invalid index '\(idxRaw)'")
            }
            index = parsed
        } else {
            index = defaultMethod == .kernelSHAPIQ ? .kSII : .shapley
        }
        targetToken = try MCPArguments.string("targetToken", in: args)
        foilToken = try MCPArguments.string("foilToken", in: args)
        targetTokenID = try MCPArguments.integer("targetTokenID", in: args, ResearchCall.nonNegative)
        foilTokenID = try MCPArguments.integer("foilTokenID", in: args, ResearchCall.nonNegative)
        completion = try MCPArguments.string("completion", in: args)
        order = try MCPArguments.integer("order", in: args, 1 ... ExplainabilityLimits.maxOrder) ?? order
        budget = try MCPArguments.integer("budget", in: args, ExplainabilityLimits.minBudget ... ExplainabilityLimits.maxBudget) ?? budget
        if let rawSeed = try MCPArguments.integer("seed", in: args, ResearchCall.nonNegative) {
            seed = UInt64(rawSeed)
        }
        epochs = try MCPArguments.integer("epochs", in: args, 1 ... 5_000) ?? epochs
        learningRate = try MCPArguments.double("learningRate", in: args) ?? learningRate
        tensorRank = try MCPArguments.integer("tensorRank", in: args, 1 ... 64) ?? tensorRank
        gamR2Threshold = try MCPArguments.double("gamR2Threshold", in: args) ?? gamR2Threshold
        topK = try MCPArguments.integer("topK", in: args, 1 ... ExplainabilityLimits.maxTopK) ?? topK
    }

    private static func optionalStringArray(_ key: String, in args: [String: Any]?) throws(MCPFailure) -> [String]? {
        guard let raw = MCPArguments.present(key, in: args) else { return nil }
        guard let list = raw as? [String] else {
            throw .invalidParams("\(key) must be an array of strings")
        }
        return list
    }

    private static func decodeGame(_ raw: Any?) throws(MCPFailure) -> InlineCoalitionGameSpec? {
        guard let raw, !(raw is NSNull) else { return nil }
        guard JSONSerialization.isValidJSONObject(raw) else {
            throw .invalidParams("game must be a JSON object")
        }
        do {
            let data = try JSONSerialization.data(withJSONObject: raw)
            return try JSONDecoder().decode(InlineCoalitionGameSpec.self, from: data)
        } catch {
            throw .invalidParams("invalid game object: \(error.localizedDescription)")
        }
    }
}

extension MCPServer {
    func explainMetagame(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let request = try AmortizedExplainRequest(mcp: args)
        do throws(BasaltError) {
            if request.game != nil {
                return .json(try AmortizedSHAP1197Core.explainInline(request))
            }
            return .json(try await orchestrator.research { model throws(BasaltError) in
                let lab = try ResearchCall.lab(model)
                guard let amortizedLab = lab as? any AmortizedSHAPModelLab else {
                    throw .inferenceError("amortized SHAP explanation is unavailable on this engine")
                }
                return try await amortizedLab.explainAmortized(request)
            })
        } catch {
            throw MCPFailure(error)
        }
    }
}
