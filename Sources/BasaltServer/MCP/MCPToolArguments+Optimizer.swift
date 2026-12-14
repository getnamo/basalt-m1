import BasaltCore

extension TrainingOptimizerKind {
    static func fromMCP(_ args: [String: Any]?) throws(MCPFailure) -> TrainingOptimizerKind? {
        guard let raw = try MCPArguments.string("optimizer", in: args) else { return nil }
        guard let parsed = TrainingOptimizerKind(rawValue: raw) else {
            let valid = Self.allCases.map(\.rawValue).joined(separator: ", ")
            throw .invalidParams("optimizer must be one of: \(valid)")
        }
        return parsed
    }
}

extension TrainingOptimizerOptions {
    static func fromMCP(
        _ args: [String: Any]?,
        kind: TrainingOptimizerKind,
        weightDecay: Float = defaultWeightDecay
    ) throws(MCPFailure) -> TrainingOptimizerOptions? {
        var options = TrainingOptimizerOptions(kind: kind, weightDecay: weightDecay)
        let overrides = try applyOverrides(from: args, to: &options)
        guard overrides || kind == .muonclip || kind == .soap || kind.isGaLore else { return nil }
        do {
            try options.validateAdapterCompatible(prefix: "optimizer")
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
        return options
    }

    private static func applyOverrides(
        from args: [String: Any]?,
        to options: inout TrainingOptimizerOptions
    ) throws(MCPFailure) -> Bool {
        var qkSet = false
        var loraPlusSet = false
        if let v = try MCPArguments.number("qkClipTau", in: args) { options.qkClipTau = v; qkSet = true }
        if let v = try MCPArguments.number("qkClipAlpha", in: args) { options.qkClipAlpha = v; qkSet = true }
        if qkSet && options.kind != .muonclip {
            throw .invalidParams("qkClipTau and qkClipAlpha require optimizer 'muonclip'")
        }
        let soapSet = try applySOAPOverrides(from: args, to: &options)
        let galoreSet = try applyGaLoreOverrides(from: args, to: &options)
        if let v = try MCPArguments.number("loraPlusRatio", in: args) { options.loraPlusRatio = v; loraPlusSet = true }
        return qkSet || soapSet || galoreSet || loraPlusSet
    }

    private static func applySOAPOverrides(
        from args: [String: Any]?,
        to options: inout TrainingOptimizerOptions
    ) throws(MCPFailure) -> Bool {
        var soapSet = false
        if let v = try MCPArguments.integer("soapPrecondFreq", in: args, Self.precondFreqRange) { options.soapPrecondFreq = v; soapSet = true }
        if let v = try MCPArguments.integer("soapMaxPrecondDim", in: args, Self.maxPrecondDimRange) { options.soapMaxPrecondDim = v; soapSet = true }
        if let v = try MCPArguments.number("soapShampooBeta", in: args) { options.soapShampooBeta = v; soapSet = true }
        if let v = try MCPArguments.number("soapBeta1", in: args) { options.soapBeta1 = v; soapSet = true }
        if let v = try MCPArguments.number("soapBeta2", in: args) { options.soapBeta2 = v; soapSet = true }
        if let v = try MCPArguments.number("soapEps", in: args) { options.soapEps = v; soapSet = true }
        if soapSet && options.kind != .soap {
            throw .invalidParams("soap* parameters require optimizer 'soap'")
        }
        return soapSet
    }

    private static func applyGaLoreOverrides(
        from args: [String: Any]?,
        to options: inout TrainingOptimizerOptions
    ) throws(MCPFailure) -> Bool {
        var galore = GaLoreConfig.default(for: options.kind)
        var galoreSet = false
        if let v = try MCPArguments.integer("galoreRank", in: args, GaLoreConfig.rankRange) { galore.rank = v; galoreSet = true }
        if let v = try MCPArguments.integer("galoreUpdateProjGap", in: args, GaLoreConfig.updateProjGapRange) { galore.updateProjGap = v; galoreSet = true }
        if let v = try MCPArguments.number("galoreScale", in: args) { galore.scale = v; galoreSet = true }
        if let v = try MCPArguments.integer("galoreStateBits", in: args, 8 ... 32) { galore.stateBits = v; galoreSet = true }
        if let v = try MCPArguments.integer("galoreProjectorBits", in: args, 4 ... 32) { galore.projectorBits = v; galoreSet = true }
        if let v = try MCPArguments.integer("galoreMinMatrixDim", in: args, 1 ... 65_536) { galore.minMatrixDim = v; galoreSet = true }
        if let v = try MCPArguments.optionalBoolean("galoreAdaptiveRank", in: args) { galore.adaptiveRank = v; galoreSet = true }
        if let v = try MCPArguments.integer("galoreMinRank", in: args, GaLoreConfig.rankRange) { galore.minRank = v; galoreSet = true }
        if galoreSet && !options.kind.isGaLore {
            throw .invalidParams("galore* parameters require optimizer 'galore' or 'qgalore'")
        }
        if options.kind.isGaLore || galoreSet {
            options.galore = galore
        }
        return galoreSet
    }
}

extension ResearchTool {
    static var optimizerProperties: [String: Any] {
        baseOptimizerProperties.merging(galoreOptimizerProperties) { _, rhs in rhs }
    }

    private static var baseOptimizerProperties: [String: Any] {
        [
            "optimizer": [
                "type": "string",
                "enum": TrainingOptimizerKind.allCases.map(\.rawValue),
                "description": "Optimizer: adamw, muon, muonclip, soap, galore or qgalore (default: adamw)",
            ],
            "qkClipTau": ["type": "number", "description": "muonclip: max pre-softmax attention logit threshold tau (> 0, default 100.0)"],
            "qkClipAlpha": ["type": "number", "description": "muonclip: Q/K clip split exponent alpha in [0, 1] (default 0.5)"],
            "soapPrecondFreq": [
                "type": "integer",
                "minimum": TrainingOptimizerOptions.precondFreqRange.lowerBound,
                "maximum": TrainingOptimizerOptions.precondFreqRange.upperBound,
                "description": "soap: eigenbasis refresh interval in steps (default 10)",
            ],
            "soapMaxPrecondDim": [
                "type": "integer",
                "minimum": TrainingOptimizerOptions.maxPrecondDimRange.lowerBound,
                "maximum": TrainingOptimizerOptions.maxPrecondDimRange.upperBound,
                "description": "soap: max matrix axis dimension to precondition before AdamW fallback (default 1024)",
            ],
            "soapShampooBeta": ["type": "number", "description": "soap: preconditioner EMA decay in [0, 1) (default 0.95)"],
            "soapBeta1": ["type": "number", "description": "soap: first-moment Adam beta1 in [0, 1) (default 0.95)"],
            "soapBeta2": ["type": "number", "description": "soap: rotated second-moment Adam beta2 in [0, 1) (default 0.95)"],
            "soapEps": ["type": "number", "description": "soap: numerical stability epsilon (> 0, default 1e-8)"],
            "loraPlusRatio": [
                "type": "number",
                "description": "LoRA+ asymmetric LR multiplier lambda for B/output vectors (eta_B = lambda * eta_A, in (0, 256], default 1.0)",
            ],
        ]
    }

    private static var galoreOptimizerProperties: [String: Any] {
        [
            "galoreRank": [
                "type": "integer",
                "minimum": GaLoreConfig.rankRange.lowerBound,
                "maximum": GaLoreConfig.rankRange.upperBound,
                "description": "galore/qgalore: SVD subspace rank r (default 128)",
            ],
            "galoreUpdateProjGap": [
                "type": "integer",
                "minimum": GaLoreConfig.updateProjGapRange.lowerBound,
                "maximum": GaLoreConfig.updateProjGapRange.upperBound,
                "description": "galore/qgalore: SVD projector refresh interval T in steps (default 200)",
            ],
            "galoreScale": ["type": "number", "description": "galore/qgalore: back-projection scale alpha (> 0, default 0.25)"],
            "galoreStateBits": ["type": "integer", "enum": [8, 32], "description": "galore/qgalore: optimizer state bits (8 or 32)"],
            "galoreProjectorBits": ["type": "integer", "enum": [4, 16, 32], "description": "galore/qgalore: projector bits (4, 16 or 32)"],
            "galoreMinMatrixDim": ["type": "integer", "minimum": 1, "description": "galore/qgalore: minimum matrix dimension (>= 1, default 1)"],
            "galoreAdaptiveRank": ["type": "boolean", "description": "galore/qgalore: dynamically adjust rank via 99% singular energy"],
            "galoreMinRank": ["type": "integer", "minimum": 1, "description": "galore/qgalore: minimum adaptive rank floor"],
        ]
    }
}
