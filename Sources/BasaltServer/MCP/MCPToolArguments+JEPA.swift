import BasaltCore

extension LeJEPATrainRequest {
    init(mcp args: [String: Any]?) throws(MCPFailure) {
        self.init(
            datasetPath: try MCPArguments.required("datasetPath", MCPArguments.string("datasetPath", in: args)),
            iterations: try MCPArguments.integer("iterations", in: args, ResearchCall.nonNegative) ?? 100)
        output = try MCPArguments.string("output", in: args)
        layers = try MCPArguments.integers("layers", in: args)
        loraTopLayers = try MCPArguments.integer("loraTopLayers", in: args, 1...Int.max)
        rank = try MCPArguments.integer("rank", in: args, ResearchCall.nonNegative) ?? rank
        batchSize = try MCPArguments.integer("batchSize", in: args, ResearchCall.nonNegative) ?? batchSize
        maxSeqLen = try MCPArguments.integer("maxSeqLen", in: args, ResearchCall.nonNegative) ?? maxSeqLen
        learningRate = try MCPArguments.number("learningRate", in: args) ?? learningRate
        optimizer = try TrainingOptimizerKind.fromMCP(args) ?? optimizer
        weightDecay = try MCPArguments.number("weightDecay", in: args) ?? weightDecay
        optimizerOptions = try TrainingOptimizerOptions.fromMCP(args, kind: optimizer, weightDecay: weightDecay)
        warmupRatio = try MCPArguments.number("warmupRatio", in: args) ?? warmupRatio
        lambda = try MCPArguments.number("lambda", in: args) ?? lambda
        maxGradNorm = try MCPArguments.number("maxGradNorm", in: args) ?? maxGradNorm
        isCausal = try MCPArguments.optionalBoolean("isCausal", in: args) ?? isCausal
        servedSigReg = try MCPArguments.number("servedSigReg", in: args) ?? servedSigReg
    }
}

extension PlatonicViewSearchRequest {
    init(mcp args: [String: Any]?) throws(MCPFailure) {
        self.init(
            corpusPath: try MCPArguments.required("corpusPath", MCPArguments.string("corpusPath", in: args)),
            outputPath: try MCPArguments.string("outputPath", in: args))
        if let rawStrategies = try MCPArguments.string("strategies", in: args) {
            do throws(BasaltError) {
                strategies = try PlatonicViewStrategy.parseList(rawStrategies)
            } catch {
                throw .invalidParams(error.localizedDescription)
            }
        }
        validationScenes = try MCPArguments.integer("validationScenes", in: args, 1...512) ?? validationScenes
        maxCorpusScenes = try MCPArguments.integer("maxCorpusScenes", in: args, 1...50_000) ?? maxCorpusScenes
        maxSeqLen = try MCPArguments.integer("maxSeqLen", in: args, 4...512) ?? maxSeqLen
        includeOriginal = try MCPArguments.optionalBoolean("includeOriginal", in: args) ?? includeOriginal
        samplesPerStrategy = try MCPArguments.integer("samplesPerStrategy", in: args, 1...8) ?? samplesPerStrategy
        sliceCount = try MCPArguments.integer("sliceCount", in: args, 16...4096) ?? sliceCount
        seed = try MCPArguments.integer("seed", in: args, ResearchCall.nonNegative).map(UInt64.init) ?? seed
        isCausal = try MCPArguments.optionalBoolean("isCausal", in: args) ?? isCausal
        probeAnchorsPath = try MCPArguments.string("probeAnchorsPath", in: args)
        probeTextsPath = try MCPArguments.string("probeTextsPath", in: args)
        do throws(BasaltError) {
            try PlatonicViewSearchCore.validate(self)
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
    }
}

extension PlatonicReasonRequest {
    init(mcp args: [String: Any]?) throws(MCPFailure) {
        let modeRaw = try MCPArguments.string("mode", in: args) ?? PlatonicReasonMode.inContext.rawValue
        guard let resolvedMode = PlatonicReasonMode(rawValue: modeRaw) else {
            throw .invalidParams("mode must be one of: \(PlatonicReasonMode.allCases.map(\.rawValue).joined(separator: ", "))")
        }
        let bridgePath = try MCPArguments.required("bridgePath", MCPArguments.string("bridgePath", in: args))
        let anchorPath = try MCPArguments.required("anchorPath", MCPArguments.string("anchorPath", in: args))
        let prompt = try MCPArguments.required("prompt", MCPArguments.string("prompt", in: args))
        var request = PlatonicReasonRequest(
            bridgePath: bridgePath,
            anchorPath: anchorPath,
            prompt: prompt,
            mode: resolvedMode)
        try Self.applyOptionalFields(&request, args: args)
        do {
            try PlatonicPromptBuilder.validate(request)
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
        self = request
    }

    private static func applyOptionalFields(
        _ request: inout PlatonicReasonRequest,
        args: [String: Any]?
    ) throws(MCPFailure) {
        request.anchorKey = try MCPArguments.string("anchorKey", in: args)
        request.bankPath = try MCPArguments.string("bankPath", in: args)
        request.bankEmbeddingsPath = try MCPArguments.string("bankEmbeddingsPath", in: args)
        request.decoderPath = try MCPArguments.string("decoderPath", in: args)
        request.topK = try MCPArguments.integer("topK", in: args, 1...64) ?? request.topK
        request.eMeansClusters = try MCPArguments.integer("eMeansClusters", in: args, 1...65_536)
        request.nprobe = try MCPArguments.integer("nprobe", in: args, 1...65_536) ?? request.nprobe
        request.maxTokens = try MCPArguments.integer("maxTokens", in: args, 1...2048) ?? request.maxTokens
        request.temperature = try MCPArguments.double("temperature", in: args) ?? request.temperature
    }
}

extension ResearchTool {
    static let platonicViewSearchSummary = "Experiment: Platonic View Search (PVS). Evaluates candidate view-generation strategies over unpaired text via LeJEPA invariance, SIGReg Epps-Pulley isotropy, effective rank, and optional probe alignment, then writes a GoodViewDataset JSONL."
    static let platonicReasonSummary = "Experiment: open-world cross-modal reasoning over a fitted PlatonicBridge without paired multimodal training, using in-context exemplar retrieval or a trained text-only latent decoder."

    static var platonicViewSearchProperties: [String: Any] {
        [
            "corpusPath": ["type": "string", "description": "Unpaired domain corpus (.txt or .jsonl)"],
            "outputPath": ["type": "string", "description": "Optional output path for GoodViewDataset JSONL"],
            "strategies": ["type": "string", "description": "Comma-separated strategies (structural,causal,counterfactual,multi-scale)"],
            "validationScenes": ["type": "integer", "minimum": 1, "maximum": 512, "description": "Validation passages scored per candidate (default 16)"],
            "maxCorpusScenes": ["type": "integer", "minimum": 1, "maximum": 50_000, "description": "Maximum passages exported (default 256)"],
            "maxSeqLen": ["type": "integer", "minimum": 4, "maximum": 512, "description": "Maximum tokens per view (default 64)"],
            "includeOriginal": ["type": "boolean", "description": "Include original passage as a view (default true)"],
            "samplesPerStrategy": ["type": "integer", "minimum": 1, "maximum": 8, "description": "Generated views per strategy (default 1)"],
            "sliceCount": ["type": "integer", "minimum": 16, "maximum": 4096, "description": "SIGReg slices (default 256)"],
            "seed": ["type": "integer", "minimum": 0, "description": "Deterministic SplitMix64 seed (default 42)"],
            "isCausal": ["type": "boolean", "description": "Causal attention encoding (default false)"],
            "probeAnchorsPath": ["type": "string", "description": "Optional probe anchor matrix (.safetensors/.npy/.jsonl)"],
            "probeTextsPath": ["type": "string", "description": "Optional paired probe texts (.txt/.jsonl)"],
        ]
    }

    static var platonicReasonProperties: [String: Any] {
        [
            "bridgePath": ["type": "string", "description": "Directory containing bridge.safetensors and bridge_metadata.json"],
            "anchorPath": ["type": "string", "description": "External modality anchor embedding file (.safetensors/.npy/.jsonl)"],
            "anchorKey": ["type": "string", "description": "Optional tensor key inside .safetensors anchor file"],
            "prompt": ["type": "string", "description": "Question or captioning prompt"],
            "mode": ["type": "string", "enum": PlatonicReasonMode.allCases.map(\.rawValue), "description": "Reasoning mode (in-context or latent-decoder)"],
            "bankPath": ["type": "string", "description": "Text exemplar bank (.txt/.jsonl) for in-context mode"],
            "bankEmbeddingsPath": ["type": "string", "description": "Optional precomputed bank embeddings (.safetensors/.npy/.jsonl)"],
            "decoderPath": ["type": "string", "description": "Trained latent decoder directory for latent-decoder mode"],
            "topK": ["type": "integer", "minimum": 1, "maximum": 64, "description": "Retrieved exemplars (default 5)"],
            "eMeansClusters": ["type": "integer", "minimum": 1, "maximum": 65_536, "description": "Optional EMeans coarse index cluster count"],
            "nprobe": ["type": "integer", "minimum": 1, "maximum": 65_536, "description": "Coarse IVF lists probed (default 4)"],
            "maxTokens": ["type": "integer", "minimum": 1, "maximum": 2048, "description": "Maximum generated tokens (default 128)"],
            "temperature": ["type": "number", "minimum": 0, "maximum": 2, "description": "Sampling temperature (default 0)"],
        ]
    }
}
