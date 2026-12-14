import BasaltCore

private struct MCPAdapterOptions {
    let qaloraGroupSize: Int?
    let adaLoRATargetRank: Int?
    let oftBlock: Int?
    let oftParamText: String?
    let oftShared: Bool?
    let phmDim: Int?
    let phmShared: Bool?
    let loraAlpha: Float?
    let useRSLoRA: Bool?
    let moeExperts: Int?
    let moeTopK: Int?
    let moeSharedA: Bool?
    let moeLoadBalanceWeight: Float?
    let veraRank: Int?
    let veraDInitial: Float?

    var hasMoE: Bool {
        moeExperts != nil || moeTopK != nil || moeSharedA != nil || moeLoadBalanceWeight != nil
    }
}

extension AdapterMethod {
    static func fromMCP(_ args: [String: Any]?, fallbackRank: Int) throws(MCPFailure) -> AdapterMethod? {
        let methodText = try MCPArguments.string("adapterMethod", in: args)
        let options = MCPAdapterOptions(
            qaloraGroupSize: try MCPArguments.integer("qaloraGroupSize", in: args, 1...1024),
            adaLoRATargetRank: try MCPArguments.integer("adaloraTargetRank", in: args, Self.allowedRanks),
            oftBlock: try MCPArguments.integer("oftBlockSize", in: args, Self.allowedBlockSizes),
            oftParamText: try MCPArguments.string("oftParameterization", in: args),
            oftShared: try MCPArguments.optionalBoolean("oftBlockShared", in: args),
            phmDim: try MCPArguments.integer("phmHypercomplexDim", in: args, Self.allowedHypercomplexDims),
            phmShared: try MCPArguments.optionalBoolean("phmSharedBasis", in: args),
            loraAlpha: try MCPArguments.number("loraAlpha", in: args),
            useRSLoRA: try MCPArguments.optionalBoolean("useRSLoRA", in: args),
            moeExperts: try MCPArguments.integer("moeExperts", in: args, 2...32),
            moeTopK: try MCPArguments.integer("moeTopK", in: args, 1...32),
            moeSharedA: try MCPArguments.optionalBoolean("moeSharedA", in: args),
            moeLoadBalanceWeight: try MCPArguments.number("moeLoadBalanceWeight", in: args),
            veraRank: try MCPArguments.integer("veraRank", in: args, VeRAConfig.allowedRanks),
            veraDInitial: try MCPArguments.number("veraDInitial", in: args)
        )
        guard let chosen = resolvedMethodName(explicit: methodText, options: options) else {
            return nil
        }
        let method = try buildFromMCP(chosen: chosen, fallbackRank: fallbackRank, options: options, args: args)
        do {
            try method.validate(prefix: "adapter")
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
        return method
    }

    private static func resolvedMethodName(explicit: String?, options: MCPAdapterOptions) -> String? {
        if let explicit { return explicit }
        if options.hasMoE { return "moe_lora" }
        if options.adaLoRATargetRank != nil { return "adalora" }
        if options.veraRank != nil || options.veraDInitial != nil { return "vera" }
        if options.qaloraGroupSize != nil { return "qalora" }
        if options.oftBlock != nil || options.oftParamText != nil || options.oftShared != nil { return "oft" }
        if options.phmDim != nil || options.phmShared != nil { return "phm" }
        if options.loraAlpha != nil || options.useRSLoRA != nil { return "lora" }
        return nil
    }

    private static func validateCompatibility(chosen: String, options: MCPAdapterOptions) throws(MCPFailure) {
        let loraScaled = ["lora", "dora", "qalora", "adalora", "moe_lora", "moe-lora", "unipelt"]
        if (options.loraAlpha != nil || options.useRSLoRA != nil), !loraScaled.contains(chosen) {
            throw .invalidParams("loraAlpha and useRSLoRA apply to lora, dora, qalora, adalora, moe_lora or unipelt only")
        }
        if options.qaloraGroupSize != nil, chosen != "qalora" {
            throw .invalidParams("qaloraGroupSize applies to qalora only")
        }
        if options.hasMoE, chosen != "moe_lora", chosen != "moe-lora" {
            throw .invalidParams("moeExperts, moeTopK, moeSharedA and moeLoadBalanceWeight apply to moe_lora only")
        }
    }

    private static func buildFromMCP(
        chosen: String,
        fallbackRank: Int,
        options: MCPAdapterOptions,
        args: [String: Any]?
    ) throws(MCPFailure) -> AdapterMethod {
        try validateCompatibility(chosen: chosen, options: options)
        switch chosen {
        case "lora":
            return .lora(rank: fallbackRank, scale: try resolveMCPScale(rank: fallbackRank, options: options))
        case "dora":
            return .dora(rank: fallbackRank, scale: try resolveMCPScale(rank: fallbackRank, options: options))
        case "qalora":
            let gs = options.qaloraGroupSize ?? 64
            return .qalora(rank: fallbackRank, groupSize: gs, scale: try resolveMCPScale(rank: fallbackRank, options: options))
        case "adalora":
            return .adalora(
                initRank: fallbackRank,
                targetAverageRank: options.adaLoRATargetRank ?? max(1, fallbackRank / 2),
                scale: try resolveMCPScale(rank: fallbackRank, options: options)
            )
        case "phm":
            return .phm(hypercomplexDim: options.phmDim ?? 8, factorRank: fallbackRank, sharedBasis: options.phmShared ?? true)
        case "oft":
            let param = try parseOFTParameterization(options.oftParamText)
            return .oft(blockSize: options.oftBlock ?? 16, parameterization: param, blockShared: options.oftShared ?? false)
        case "moe_lora", "moe-lora":
            let experts = options.moeExperts ?? 4
            let topK = options.moeTopK ?? min(2, experts)
            let scale = try resolveMCPScale(rank: fallbackRank, options: options)
            return .moeLoRA(MoELoRAConfig(
                rank: fallbackRank,
                numExperts: experts,
                topK: topK,
                sharedA: options.moeSharedA ?? true,
                scale: scale,
                loadBalanceWeight: options.moeLoadBalanceWeight ?? 0.01
            ))
        default:
            if let alt = try buildAlternativeFromMCP(chosen: chosen, fallbackRank: fallbackRank, args: args, options: options) {
                return alt
            }
            let scale = chosen == "unipelt" ? try resolveMCPScale(rank: fallbackRank, options: options) : nil
            if let classic = try MCPClassicPEFTHelper.parseMethod(
                chosen: chosen, fallbackRank: fallbackRank, loraScale: scale, args: args
            ) {
                return classic
            }
            throw .invalidParams("unsupported adapterMethod '\(chosen)'")
        }
    }
}

private extension AdapterMethod {
    static func buildAlternativeFromMCP(
        chosen: String,
        fallbackRank: Int,
        args: [String: Any]?,
        options: MCPAdapterOptions
    ) throws(MCPFailure) -> AdapterMethod? {
        let _ = options
        let seedVal = try MCPArguments.integer("basisSeed", in: args, 0...Int.max) ?? 42
        let scale = try MCPArguments.number("adapterScale", in: args)
        switch chosen {
        case "vera":
            let r = options.veraRank ?? fallbackRank
            let d0 = options.veraDInitial ?? 0.1
            return .vera(VeRAConfig(rank: r, dInitial: d0, scale: scale ?? 1.0, seed: UInt64(seedVal)))
        case "fourierft":
            let n = try MCPArguments.integer("fourierftN", in: args, FourierFTConfig.allowedModeCounts) ?? 1000
            return .fourierFT(FourierFTConfig(n: n, scale: scale ?? 20.0, seed: UInt64(seedVal)))
        case "hira":
            let allowAll = try MCPArguments.optionalBoolean("hiraAllowAllLayers", in: args) ?? false
            return .hira(HiRAConfig(rank: fallbackRank, scale: scale ?? 20.0, allowAllLayers: allowAll))
        case "rora":
            let p = try MCPArguments.number("roraRankPower", in: args) ?? 0.5
            let gamma = try MCPArguments.optionalBoolean("roraGamma", in: args) ?? true
            return .rora(RoRAConfig(rank: fallbackRank, scale: scale ?? 20.0, rankScalePower: p, learnableResidualScale: gamma))
        case "lrlora":
            let knots = try MCPArguments.integer("lrloraKnots", in: args, LRLoRAConfig.allowedKnots) ?? 4
            return .lrLoRA(LRLoRAConfig(rank: fallbackRank, scale: scale ?? 20.0, numKnots: knots))
        case "red":
            return .red(REDConfig(scale: scale ?? 1.0))
        case "bitfit":
            let modeText = try MCPArguments.string("bitfitMode", in: args) ?? BitFitMode.injectMissing.rawValue
            guard let mode = BitFitMode(rawValue: modeText) else {
                throw .invalidParams("bitfitMode must be inject_missing or existing_only")
            }
            return .bitFit(BitFitConfig(mode: mode))
        case "shira", "waveft", "fishmask", "diff_pruning":
            return try buildMCPSparse(chosen: chosen, args: args, scale: scale, seed: UInt64(seedVal))
        default:
            return nil
        }
    }

    private static func buildMCPSparse(
        chosen: String,
        args: [String: Any]?,
        scale: Float?,
        seed: UInt64
    ) throws(MCPFailure) -> AdapterMethod? {
        guard let kind = SparseBasisKind(rawValue: chosen) else { return nil }
        let count = try MCPArguments.integer("sparseCount", in: args, 1...Int.max)
        let ratio = try MCPArguments.number("sparseRatio", in: args).map(Double.init)
        let maskRaw = try MCPArguments.string("shiraMask", in: args) ?? SHiRAMaskStrategy.random.rawValue
        let waveletRaw = try MCPArguments.string("waveftWavelet", in: args) ?? WaveletFamily.haar.rawValue
        guard let mask = SHiRAMaskStrategy(rawValue: maskRaw) else {
            throw .invalidParams("shiraMask must be random or magnitude_top_k")
        }
        guard let wavelet = WaveletFamily(rawValue: waveletRaw) else {
            throw .invalidParams("waveftWavelet must be haar or db2")
        }
        let l0 = try MCPArguments.number("l0Weight", in: args) ?? 1e-3
        let samples = try MCPArguments.integer("fishmaskSamples", in: args, 1...512) ?? 8
        let allowAll = try MCPArguments.optionalBoolean("diffPruningAllowAllLayers", in: args) ?? false
        let tuning = SparseTuning(maskStrategy: mask, wavelet: wavelet, calibrationSamples: samples, l0Weight: l0, allowAllLayers: allowAll)
        return .sparse(SparseWeightConfig(kind: kind, sparsityCount: count, sparsityRatio: ratio, scale: scale ?? 1.0, seed: seed, tuning: tuning))
    }
}

extension AdapterMethod {
    private static func resolveMCPScale(rank: Int, options: MCPAdapterOptions) throws(MCPFailure) -> Float {
        do {
            return try AdapterScalePolicy.resolveScale(
                rank: rank,
                loraAlpha: options.loraAlpha,
                useRSLoRA: options.useRSLoRA ?? false,
                prefix: "adapter"
            )
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
    }

    private static func parseOFTParameterization(_ text: String?) throws(MCPFailure) -> OrthogonalParameterization {
        guard let text else { return .cayley }
        guard let parsed = OrthogonalParameterization(rawValue: text) else {
            throw .invalidParams("oftParameterization must be cayley or matrixExp")
        }
        return parsed
    }
}

extension AdapterMethod {
    static func adaLoRAScheduleFromMCP(
        _ args: [String: Any]?,
        method: AdapterMethod?,
        fallbackRank: Int,
        iterations: Int
    ) throws(MCPFailure) -> AdaLoRARankScheduleConfig? {
        guard case .adalora(let initRank, let targetAvg, _) = method ?? .lora(rank: fallbackRank) else {
            return nil
        }
        var cfg = AdaLoRARankScheduler.defaultConfig(
            initRank: initRank,
            targetAverageRank: targetAvg,
            totalSteps: iterations
        )
        if let w = try MCPArguments.number("adaloraOrthRegWeight", in: args) { cfg.orthRegWeight = w }
        if let wu = try MCPArguments.integer("adaloraWarmupSteps", in: args, ResearchCall.nonNegative) { cfg.warmupSteps = wu }
        if let pi = try MCPArguments.integer("adaloraPruneInterval", in: args, 1...10_000) { cfg.pruneInterval = pi }
        if let b1 = try MCPArguments.number("adaloraBeta1", in: args) { cfg.importanceBeta = b1 }
        if let b2 = try MCPArguments.number("adaloraBeta2", in: args) { cfg.uncertaintyBeta = b2 }
        if let ff = try MCPArguments.number("adaloraFinalFraction", in: args) { cfg.finalPruneFraction = ff }
        do {
            try cfg.validate()
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
        return cfg
    }

    static func spectralInitFromMCP(
        _ args: [String: Any]?
    ) throws(MCPFailure) -> (initMethod: AdapterInitMethod?, options: SpectralInitOptions?) {
        var initMethod: AdapterInitMethod?
        if let raw = try MCPArguments.string("adapterInit", in: args) {
            guard let parsed = AdapterInitMethod(rawValue: raw) else {
                throw .invalidParams("adapterInit must be one of: \(AdapterInitMethod.allCases.map(\.rawValue).joined(separator: ", "))")
            }
            initMethod = parsed
        }
        var opts = SpectralInitOptions()
        var hasOpts = false
        if let niter = try MCPArguments.integer("svdNiter", in: args, 0...16) { opts.svdNiter = niter; hasOpts = true }
        if let cal = try MCPArguments.integer("calibrationSamples", in: args, 1...512) { opts.calibrationSamples = cal; hasOpts = true }
        if let redist = try MCPArguments.optionalBoolean("evaRedistributeRanks", in: args) { opts.evaRedistributeRanks = redist; hasOpts = true }
        if let prot = try MCPArguments.string("cordaProtectedPrompts", in: args) { opts.cordaProtectedPromptsPath = prot; hasOpts = true }
        if let sel = try MCPArguments.optionalBoolean("loramEnergySelect", in: args) { opts.loramEnergySelect = sel; hasOpts = true }
        if let expRaw = try MCPArguments.string("spectralExport", in: args) {
            guard let exp = SpectralExportMode(rawValue: expRaw) else {
                throw .invalidParams("spectralExport must be compensated, svd-compressed or residual-base")
            }
            opts.exportMode = exp
            hasOpts = true
        }
        return (initMethod, hasOpts ? opts : nil)
    }
}

extension TrainRequest {
    static let taskCounts = 2...10_000

    init(mcp args: [String: Any]?) throws(MCPFailure) {
        let heldOut = MCPArguments.present("heldOut", in: args)
        guard let heldOut = heldOut as? [String], ResearchCall.comparePrompts.contains(heldOut.count) else {
            throw .invalidParams("heldOut must be an array of \(ResearchCall.comparePrompts) general prompts the quality gate checks the adapter on")
        }
        var gate = GateRequest(heldOut: heldOut)
        try gate.readLimits(args)
        let count = try MCPArguments.integer("count", in: args, Self.taskCounts) ?? 200
        let seed = try MCPArguments.integer("seed", in: args, ResearchCall.nonNegative) ?? 0
        let file = try MCPArguments.string("file", in: args)
        let trainTasks: TrainingTasks = file.map(TrainingTasks.file) ?? .arithmetic(count: count, seed: UInt64(seed))
        self = TrainRequest(tasks: trainTasks, gate: gate)
        teacher = try MCPArguments.string("teacher", in: args)
        teacherModel = try MCPArguments.string("teacherModel", in: args)
        layers = try MCPArguments.integers("layers", in: args)
        experts = try MCPArguments.integers("experts", in: args)
        rank = try MCPArguments.integer("rank", in: args, ResearchCall.nonNegative) ?? rank
        method = try AdapterMethod.fromMCP(args, fallbackRank: rank)
        iterations = try MCPArguments.integer("iterations", in: args, ResearchCall.nonNegative) ?? iterations
        adaLoRASchedule = try AdapterMethod.adaLoRAScheduleFromMCP(args, method: method, fallbackRank: rank, iterations: iterations)
        let spectral = try AdapterMethod.spectralInitFromMCP(args)
        adapterInit = spectral.initMethod
        spectralOptions = spectral.options
        learningRate = try MCPArguments.number("learningRate", in: args) ?? learningRate
        optimizer = try TrainingOptimizerKind.fromMCP(args) ?? optimizer
        optimizerOptions = try TrainingOptimizerOptions.fromMCP(args, kind: optimizer)
        output = try MCPArguments.string("output", in: args)
        ulmfit = try MCPClassicPEFTHelper.parseULMFiT(args)
    }
}

private enum MCPAlternativeBasisProperties {
    static var schemaProperties: [String: Any] {
        [
            "qaloraGroupSize": [
                "type": "integer",
                "enum": Array(QALoRAConfig.allowedGroupSizes).sorted(),
                "description": "qalora: column grouping size L (32, 64 or 128, default 64)",
            ],
            "basisSeed": ["type": "integer", "minimum": 0, "description": "Shared random basis seed for vera, fourierft, shira, waveft, fishmask, or diff_pruning"],
            "adapterScale": ["type": "number", "description": "Scaling factor alpha for alternative or sparse basis adapters"],
            "veraRank": [
                "type": "integer",
                "minimum": VeRAConfig.allowedRanks.lowerBound,
                "maximum": VeRAConfig.allowedRanks.upperBound,
                "description": "vera: shared frozen random projection rank (default 256)",
            ],
            "veraDInitial": ["type": "number", "description": "vera: initial non-zero lambda_d vector scale (default 0.1)"],
            "fourierftN": [
                "type": "integer",
                "minimum": FourierFTConfig.allowedModeCounts.lowerBound,
                "maximum": FourierFTConfig.allowedModeCounts.upperBound,
                "description": "fourierft: number of learnable 2D spectral modes per matrix (default 1000)",
            ],
            "roraRankPower": ["type": "number", "minimum": 0, "maximum": 2, "description": "rora: rank-power exponent p in alpha / r^p (default 0.5)"],
            "roraGamma": ["type": "boolean", "description": "rora: enable learnable per-layer residual scale gamma (default true)"],
            "lrloraKnots": [
                "type": "integer",
                "minimum": LRLoRAConfig.allowedKnots.lowerBound,
                "maximum": LRLoRAConfig.allowedKnots.upperBound,
                "description": "lrlora: learnable shifted-sinc knot count K (default 4)",
            ],
            "bitfitMode": [
                "type": "string",
                "enum": BitFitMode.allCases.map(\.rawValue),
                "description": "bitfit: bias tuning mode (inject_missing or existing_only)",
            ],
            "sparseCount": ["type": "integer", "minimum": 1, "description": "shira/waveft/fishmask: explicit sparse nonzero coordinate count"],
            "sparseRatio": ["type": "number", "description": "shira/waveft/fishmask: fraction of weights in (0, 1] to adapt"],
            "shiraMask": [
                "type": "string",
                "enum": SHiRAMaskStrategy.allCases.map(\.rawValue),
                "description": "shira: sparse mask strategy (random or magnitude_top_k)",
            ],
            "waveftWavelet": [
                "type": "string",
                "enum": WaveletFamily.allCases.map(\.rawValue),
                "description": "waveft: 2D wavelet family (haar or db2)",
            ],
            "fishmaskSamples": ["type": "integer", "minimum": 1, "maximum": 512, "description": "fishmask: empirical Fisher calibration batch count (default 8)"],
            "l0Weight": ["type": "number", "minimum": 0, "description": "diff_pruning: Hard-Concrete L0 penalty weight (default 1e-3)"],
            "hiraAllowAllLayers": ["type": "boolean", "description": "hira: override >3B memory guard when adapting all layers"],
            "diffPruningAllowAllLayers": ["type": "boolean", "description": "diff_pruning: override >3B memory guard when adapting all layers"],
        ]
    }
}

extension ResearchTool {
    static var adapterMethodProperties: [String: Any] {
        var props: [String: Any] = [
            "adapterMethod": [
                "type": "string",
                "enum": [
                    "lora", "dora", "qalora", "adalora", "phm", "oft", "moe_lora",
                    "vera", "fourierft", "hira", "rora", "lrlora", "red",
                    "bitfit", "shira", "waveft", "fishmask", "diff_pruning",
                ] + MCPClassicPEFTHelper.methodNames,
                "description": "Adapter parameterization (default lora)",
            ],
            "adaloraTargetRank": [
                "type": "integer",
                "minimum": AdapterMethod.allowedRanks.lowerBound,
                "maximum": AdapterMethod.allowedRanks.upperBound,
                "description": "adalora: target average rank after importance pruning (default rank / 2)",
            ],
            "adaloraOrthRegWeight": [
                "type": "number",
                "minimum": 0.0,
                "description": "adalora: orthogonality regularizer weight (default 0.05)",
            ],
            "adaloraWarmupSteps": [
                "type": "integer",
                "minimum": 0,
                "description": "adalora: warmup steps before rank pruning begins",
            ],
            "adaloraPruneInterval": [
                "type": "integer",
                "minimum": 1,
                "description": "adalora: pruning step interval deltaT",
            ],
            "adaloraBeta1": [
                "type": "number",
                "minimum": 0.0,
                "description": "adalora: sensitivity EMA beta1 in [0, 1) (default 0.85)",
            ],
            "adaloraBeta2": [
                "type": "number",
                "minimum": 0.0,
                "description": "adalora: uncertainty EMA beta2 in [0, 1) (default 0.85)",
            ],
            "adaloraFinalFraction": [
                "type": "number",
                "minimum": 0.01,
                "description": "adalora: fraction of steps where pruning finishes (default 0.8)",
            ],
            "adapterInit": [
                "type": "string",
                "enum": AdapterInitMethod.allCases.map(\.rawValue),
                "description": "Adapter initialization: standard, pissa, olora, loftq, qpissa, ir-qlora, eva, corda-ipm, corda-kpm or loram",
            ],
            "svdNiter": [
                "type": "integer",
                "minimum": 0,
                "maximum": 16,
                "description": "Randomized SVD power iterations for PiSSA/CorDA (default 4)",
            ],
            "calibrationSamples": [
                "type": "integer",
                "minimum": 1,
                "maximum": 512,
                "description": "Calibration sample count for EVA/CorDA initialization (default 16)",
            ],
            "evaRedistributeRanks": [
                "type": "boolean",
                "description": "eva: globally reallocate layer ranks by explained variance ratio",
            ],
            "cordaProtectedPrompts": [
                "type": "string",
                "description": "corda-kpm: optional JSONL path of protected general-knowledge prompts",
            ],
            "loramEnergySelect": [
                "type": "boolean",
                "description": "loram: select top-r energy DST-II basis rows via chunked projection",
            ],
            "spectralExport": [
                "type": "string",
                "enum": SpectralExportMode.allCases.map(\.rawValue),
                "description": "Spectral export mode: compensated, svd-compressed or residual-base",
            ],
            "oftBlockSize": [
                "type": "integer",
                "minimum": AdapterMethod.allowedBlockSizes.lowerBound,
                "maximum": AdapterMethod.allowedBlockSizes.upperBound,
                "description": "oft: diagonal block size dividing adapted input dimensions (default 16)",
            ],
            "oftParameterization": [
                "type": "string",
                "enum": OrthogonalParameterization.allCases.map(\.rawValue),
                "description": "oft: orthogonal map from skew-symmetric generators (default cayley)",
            ],
            "oftBlockShared": [
                "type": "boolean",
                "description": "oft: share one orthogonal block across all blocks within each projection (default false)",
            ],
            "phmHypercomplexDim": [
                "type": "integer",
                "minimum": AdapterMethod.allowedHypercomplexDims.lowerBound,
                "maximum": AdapterMethod.allowedHypercomplexDims.upperBound,
                "description": "phm: hypercomplex algebra dimension (default 8)",
            ],
            "phmSharedBasis": [
                "type": "boolean",
                "description": "phm: share hypercomplex basis across adapted projections (default true)",
            ],
            "loraAlpha": [
                "type": "number",
                "description": "lora/dora/adalora/moe_lora: LoRA scaling alpha (scale = alpha / r, or alpha / sqrt(r) with useRSLoRA)",
            ],
            "useRSLoRA": [
                "type": "boolean",
                "description": "lora/dora/adalora/moe_lora: use rank-stabilized scaling alpha / sqrt(r) (default false)",
            ],
        ]
        for extra in [moeAdapterProperties, MCPClassicPEFTHelper.schemaProperties, MCPAlternativeBasisProperties.schemaProperties] {
            props.merge(extra) { _, rhs in rhs }
        }
        return props
    }

    private static var moeAdapterProperties: [String: Any] {
        [
            "moeExperts": [
                "type": "integer",
                "minimum": 2,
                "maximum": 32,
                "description": "moe_lora: number of routed LoRA experts (default 4)",
            ],
            "moeTopK": [
                "type": "integer",
                "minimum": 1,
                "maximum": 32,
                "description": "moe_lora: active experts routed per token (default min(2, moeExperts))",
            ],
            "moeSharedA": [
                "type": "boolean",
                "description": "moe_lora: share projection A across experts (HydraLoRA, default true)",
            ],
            "moeLoadBalanceWeight": [
                "type": "number",
                "minimum": 0,
                "description": "moe_lora: Switch-style auxiliary load-balance loss weight (default 0.01)",
            ],
        ]
    }
}
