import BasaltCore
import Foundation

extension MCPToolCatalog {
    static var rewardSHAPDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: "reward_shap",
            description: "Experiment: SHAP-RM coalitional Shapley (exact, paired KernelSHAP, OddSHAP) and 2nd-order Faith-SHAP reward attribution over dialogue turns, sentences, or spans for a saved reward head, SARM head, or implicit DPO log-ratio. Uses token-length-preserving baseline replacement without mutating model weights. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "prompt": ["type": "string", "description": "Prompt or multi-turn dialogue context (max 32 KiB)"],
                "response": ["type": "string", "description": "Assistant response to attribute (max 32 KiB)"],
                "source": ["type": "string", "enum": RewardSHAPSource.allCases.map(\.rawValue), "description": "Reward source: implicit_dpo (default), reward_head, or sarm_head"],
                "headPath": ["type": "string", "description": "Path to saved reward_head or sarm_head inside an allowed root (required for reward_head/sarm_head, forbidden for implicit_dpo)"],
                "granularity": ["type": "string", "enum": RewardSHAPGranularity.allCases.map(\.rawValue), "description": "Segmentation unit: turn, sentence (default), or span"],
                "estimator": ["type": "string", "enum": RewardSHAPEstimator.allCases.map(\.rawValue), "description": "Shapley estimator: exact (d<=10), paired_kernel (default, d<=32), odd_shap (d<=32), or faith_shap (2nd-order, d<=16)"],
                "baseline": ["type": "string", "enum": RewardSHAPBaseline.allCases.map(\.rawValue), "description": "Token-length-preserving baseline replacement: neutral (default), pad, or mask"],
                "samples": ["type": "integer", "minimum": RewardSHAPRequest.sampleRange.lowerBound, "maximum": RewardSHAPRequest.sampleRange.upperBound, "description": "Number of coalition samples (default 64; even required for paired_kernel and odd_shap)"],
                "seed": ["type": "integer", "minimum": 0, "description": "Deterministic SplitMix64 sampling seed (default 42)"],
                "maxSeqLen": ["type": "integer", "minimum": RewardSHAPRequest.maxSeqLenRange.lowerBound, "maximum": RewardSHAPRequest.maxSeqLenRange.upperBound, "description": "Maximum sequence token length (default 1024)"],
                "batchSize": ["type": "integer", "minimum": RewardSHAPRequest.batchSizeRange.lowerBound, "maximum": RewardSHAPRequest.batchSizeRange.upperBound, "description": "Coalition evaluation batch size (default 4)"],
                "dpoBeta": ["type": "number", "minimum": 0.0001, "maximum": 100.0, "description": "Beta inverse-temperature for implicit_dpo reward (default 0.1)"],
                "topK": ["type": "integer", "minimum": RewardSHAPRequest.topKRange.lowerBound, "maximum": RewardSHAPRequest.topKRange.upperBound, "description": "Top segments, interactions, and concepts to include (default 10)"],
                "spans": ["type": "array", "items": ["type": "string"], "description": "Optional explicit ordered spans (only valid when granularity is span)"],
            ], required: ["prompt", "response"])
        )
    }

    static var rewardSHAPToolDefinition: ToolDefinition {
        let descriptor = rewardSHAPDescriptor
        let json = (try? MCPWire.encoder.encode(descriptor.inputSchema)).map { String(decoding: $0, as: UTF8.self) }
        return ToolDefinition(name: descriptor.name, description: descriptor.description, parametersJSON: json)
    }
}

extension RewardSHAPRequest {
    init(mcp args: [String: Any]?) throws(MCPFailure) {
        let prompt = try MCPArguments.required("prompt", MCPArguments.string("prompt", in: args))
        let response = try MCPArguments.required("response", MCPArguments.string("response", in: args))
        let sourceRaw = try MCPArguments.string("source", in: args) ?? RewardSHAPSource.implicitDPO.rawValue
        guard let source = RewardSHAPSource(rawValue: sourceRaw) else {
            throw .invalidParams("source must be one of: \(RewardSHAPSource.allCases.map(\.rawValue).joined(separator: ", "))")
        }
        let granularityRaw = try MCPArguments.string("granularity", in: args) ?? RewardSHAPGranularity.sentence.rawValue
        guard let granularity = RewardSHAPGranularity(rawValue: granularityRaw) else {
            throw .invalidParams("granularity must be one of: \(RewardSHAPGranularity.allCases.map(\.rawValue).joined(separator: ", "))")
        }
        let estimatorRaw = try MCPArguments.string("estimator", in: args) ?? RewardSHAPEstimator.pairedKernel.rawValue
        guard let estimator = RewardSHAPEstimator(rawValue: estimatorRaw) else {
            throw .invalidParams("estimator must be one of: \(RewardSHAPEstimator.allCases.map(\.rawValue).joined(separator: ", "))")
        }
        let baselineRaw = try MCPArguments.string("baseline", in: args) ?? RewardSHAPBaseline.neutral.rawValue
        guard let baseline = RewardSHAPBaseline(rawValue: baselineRaw) else {
            throw .invalidParams("baseline must be one of: \(RewardSHAPBaseline.allCases.map(\.rawValue).joined(separator: ", "))")
        }
        var request = RewardSHAPRequest(
            prompt: prompt,
            response: response,
            source: source,
            headPath: try MCPArguments.string("headPath", in: args),
            granularity: granularity,
            estimator: estimator
        )
        request.baseline = baseline
        request.samples = try MCPArguments.integer("samples", in: args, Self.sampleRange) ?? request.samples
        if let seedInt = try MCPArguments.integer("seed", in: args, ResearchCall.nonNegative) {
            request.seed = UInt64(seedInt)
        }
        request.maxSeqLen = try MCPArguments.integer("maxSeqLen", in: args, Self.maxSeqLenRange) ?? request.maxSeqLen
        request.batchSize = try MCPArguments.integer("batchSize", in: args, Self.batchSizeRange) ?? request.batchSize
        request.dpoBeta = try MCPArguments.double("dpoBeta", in: args) ?? request.dpoBeta
        request.topK = try MCPArguments.integer("topK", in: args, Self.topKRange) ?? request.topK
        if let rawSpans = MCPArguments.present("spans", in: args) {
            guard let spans = rawSpans as? [String] else {
                throw .invalidParams("spans must be an array of strings")
            }
            request.spans = spans
        }
        do throws(BasaltError) {
            try request.validate()
        } catch {
            throw MCPFailure(error)
        }
        self = request
    }
}
