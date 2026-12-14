import BasaltCore
import Foundation

extension MCPToolCatalog {
    static var explainInteractionsDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: "explain_interactions",
            description: "Experiment: PolySHAP, OddSHAP, and ProxySHAP+MSR higher-order feature interaction attribution (Shapley, SII, k-SII, Faith-SHAP, and p-weighted Banzhaf) over prompt spans or an inline coalition game. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "prompt": ["type": "string", "maxLength": ExplainabilityLimits.maxPromptCharacters, "description": "Prompt text split into spans when spans is omitted"],
                "spans": ["type": "array", "items": ["type": "string"], "minItems": 1, "maxItems": ExplainabilityLimits.maxSpans, "description": "Explicit prompt spans to treat as coalition features"],
                "baselineText": ["type": "string", "description": "Optional replacement text for absent spans"],
                "objective": ["type": "string", "enum": InteractionObjective.allCases.map(\.rawValue), "description": "Scoring objective: logit_diff, target_logprob, or sequence_logprob"],
                "targetToken": ["type": "string", "description": "Single target token text (mutually exclusive with targetTokenID)"],
                "foilToken": ["type": "string", "description": "Single foil token text (mutually exclusive with foilTokenID)"],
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
                    "description": "Precomputed inline coalition game specification (alternative to prompt/spans)",
                ],
                "method": ["type": "string", "enum": InteractionMethod.allCases.map(\.rawValue), "description": "Estimator: poly_shap, odd_shap, or proxy_shap"],
                "index": ["type": "string", "enum": InteractionIndexKind.allCases.map(\.rawValue), "description": "Interaction index: shapley, sii, k_sii, faith_shap, or banzhaf"],
                "order": ["type": "integer", "minimum": 1, "maximum": ExplainabilityLimits.maxOrder, "description": "Maximum interaction order"],
                "kernel": ["type": "string", "enum": ["shapley", "banzhaf"], "description": "Coalition kernel weighting"],
                "banzhafP": ["type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1, "description": "Inclusion probability p for banzhaf kernel"],
                "budget": ["type": "integer", "minimum": ExplainabilityLimits.minBudget, "maximum": ExplainabilityLimits.maxBudget, "description": "Coalition evaluation budget"],
                "seed": ["type": "integer", "minimum": 0, "description": "Deterministic SplitMix64 seed"],
                "pairedSampling": ["type": "boolean", "description": "Use paired antithetic coalition sampling (required by odd_shap)"],
                "msrPolicy": ["type": "string", "enum": MSRPolicy.allCases.map(\.rawValue), "description": "MSR policy for proxy_shap: disabled, auto, or forced"],
                "treeCount": ["type": "integer", "minimum": 1, "maximum": ExplainabilityLimits.maxTreeCount, "description": "Boosted CART tree count for proxy_shap"],
                "maxTreeDepth": ["type": "integer", "minimum": 1, "maximum": ExplainabilityLimits.maxTreeDepth, "description": "Maximum CART depth for proxy_shap"],
                "topK": ["type": "integer", "minimum": 1, "maximum": ExplainabilityLimits.maxTopK, "description": "Maximum ranked interactions returned"],
                "bipartiteLeft": ["type": "array", "items": ["type": "integer", "minimum": 0], "description": "Left feature indices for bipartite frontier"],
                "bipartiteRight": ["type": "array", "items": ["type": "integer", "minimum": 0], "description": "Right feature indices for bipartite frontier"],
                "includeMainEffects": ["type": "boolean", "description": "Include main effects in bipartite frontier (default true)"],
            ], required: [])
        )
    }

    static var explainInteractionsToolDefinition: ToolDefinition {
        let descriptor = explainInteractionsDescriptor
        let json = (try? MCPWire.encoder.encode(descriptor.inputSchema)).map { String(decoding: $0, as: UTF8.self) }
        return ToolDefinition(name: descriptor.name, description: descriptor.description, parametersJSON: json)
    }
}

extension InteractionExplainRequest {
    init(mcp args: [String: Any]?) throws(MCPFailure) {
        let method = try Self.parseEnum("method", in: args, default: InteractionMethod.polySHAP)
        let defaultIndex: InteractionIndexKind = method == .oddSHAP ? .shapley : .faithSHAP
        let index = try Self.parseEnum("index", in: args, default: defaultIndex)
        let defaultOrder = method == .oddSHAP ? 1 : 2
        let order = try MCPArguments.integer("order", in: args, 1 ... ExplainabilityLimits.maxOrder) ?? defaultOrder
        let kernel = try Self.parseKernel(args, defaultFor: index)
        var request = try Self.initSource(args: args, method: method, index: index, order: order)
        request.kernel = kernel
        try request.applyOptionalFields(args)
        do throws(BasaltError) {
            try request.validate()
        } catch {
            throw MCPFailure(error)
        }
        self = request
    }

    private static func initSource(
        args: [String: Any]?,
        method: InteractionMethod,
        index: InteractionIndexKind,
        order: Int
    ) throws(MCPFailure) -> InteractionExplainRequest {
        let prompt = try MCPArguments.string("prompt", in: args)
        let spans = try Self.optionalStringArray("spans", in: args)
        let game = try Self.decodeGame(args?["game"])
        if let game {
            guard prompt == nil, spans == nil else {
                throw .invalidParams("specify either game or prompt/spans, not both")
            }
            return InteractionExplainRequest(game: game, method: method, index: index, order: order)
        }
        if let spans {
            var req = InteractionExplainRequest(spans: spans, method: method, index: index, order: order)
            req.prompt = prompt
            return req
        }
        if let prompt {
            return InteractionExplainRequest(prompt: prompt, method: method, index: index, order: order)
        }
        throw .invalidParams("explain_interactions requires prompt, spans, or game")
    }

    private mutating func applyOptionalFields(_ args: [String: Any]?) throws(MCPFailure) {
        baselineText = try MCPArguments.string("baselineText", in: args)
        if let objRaw = try MCPArguments.string("objective", in: args) {
            guard let parsed = InteractionObjective(rawValue: objRaw) else {
                throw .invalidParams("invalid objective '\(objRaw)'")
            }
            objective = parsed
        }
        targetToken = try MCPArguments.string("targetToken", in: args)
        foilToken = try MCPArguments.string("foilToken", in: args)
        targetTokenID = try MCPArguments.integer("targetTokenID", in: args, ResearchCall.nonNegative)
        foilTokenID = try MCPArguments.integer("foilTokenID", in: args, ResearchCall.nonNegative)
        completion = try MCPArguments.string("completion", in: args)
        budget = try MCPArguments.integer("budget", in: args, ExplainabilityLimits.minBudget ... ExplainabilityLimits.maxBudget) ?? budget
        if let rawSeed = try MCPArguments.integer("seed", in: args, ResearchCall.nonNegative) {
            seed = UInt64(rawSeed)
        }
        pairedSampling = try MCPArguments.optionalBoolean("pairedSampling", in: args) ?? pairedSampling
        msrPolicy = try Self.parseEnum("msrPolicy", in: args, default: msrPolicy)
        treeCount = try MCPArguments.integer("treeCount", in: args, 1 ... ExplainabilityLimits.maxTreeCount) ?? treeCount
        maxTreeDepth = try MCPArguments.integer("maxTreeDepth", in: args, 1 ... ExplainabilityLimits.maxTreeDepth) ?? maxTreeDepth
        topK = try MCPArguments.integer("topK", in: args, 1 ... ExplainabilityLimits.maxTopK) ?? topK
        bipartiteLeft = try MCPArguments.integers("bipartiteLeft", in: args)
        bipartiteRight = try MCPArguments.integers("bipartiteRight", in: args)
        includeMainEffects = try MCPArguments.optionalBoolean("includeMainEffects", in: args) ?? includeMainEffects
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

    private static func parseKernel(_ args: [String: Any]?, defaultFor index: InteractionIndexKind) throws(MCPFailure) -> CoalitionKernel {
        let raw = try MCPArguments.string("kernel", in: args) ?? (index == .banzhaf ? "banzhaf" : "shapley")
        let p = try MCPArguments.double("banzhafP", in: args)
        switch raw {
        case "shapley":
            guard p == nil else { throw .invalidParams("banzhafP requires kernel = banzhaf") }
            return .shapley
        case "banzhaf":
            return .banzhaf(p: p ?? 0.5)
        default:
            throw .invalidParams("invalid kernel '\(raw)'; expected shapley or banzhaf")
        }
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
    func explainInteractions(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let request = try InteractionExplainRequest(mcp: args)
        do throws(BasaltError) {
            return .json(try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).explainInteractions(request)
            })
        } catch {
            throw MCPFailure(error)
        }
    }
}
