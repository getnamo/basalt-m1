import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

struct AlternativeApplyContext {
    var targetSuffixes: [String]? = nil
    var calibrationBatches: [MLXArray] = []
    var precomputedSparseMasks: [String: (rows: MLXArray, cols: MLXArray)] = [:]
    var allowedPaths: Set<String>? = nil
}

extension PHMAdapterApplicator {
    @discardableResult
    static func applyAlternative(
        to model: Module,
        spec: AdapterSpec,
        context: AlternativeApplyContext = AlternativeApplyContext()
    ) throws(BasaltError) -> [String] {
        try AlternativeBasisApplicator.apply(to: model, spec: spec, context: context)
    }
}

private enum AlternativeBasisApplicator {
    static func apply(
        to model: Module,
        spec: AdapterSpec,
        context: AlternativeApplyContext
    ) throws(BasaltError) -> [String] {
        try spec.validate(prefix: "adapter")
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw .invalidRequestStructure(details: "adapter: an adapter is already applied; revert it before applying another")
        }
        var targets = try PHMAdapterApplicator.resolveTargets(in: model, spec: spec, targetSuffixes: context.targetSuffixes)
        if let allowed = context.allowedPaths {
            targets = targets.filter { allowed.contains($0.fullPath) }
            guard !targets.isEmpty else {
                throw .invalidRequestStructure(details: "adapter: none of the stored target paths matched this model")
            }
        }
        targets = try filterAndGuardTargets(in: model, targets: targets, spec: spec)
        for target in targets {
            let (outDim, inDim) = target.linear.shape
            try spec.method.validate(inputDim: inDim, outputDim: outDim, prefix: "adapter (\(target.fullPath))")
        }
        let replacements = try buildReplacements(in: model, targets: targets, spec: spec, context: context)
        model.freeze()
        PHMAdapterApplicator.updateLeafModules(in: model, updates: replacements)
        MLXInferenceEngine.settle(model)
        return replacements.map(\.0)
    }

    private static func filterAndGuardTargets(
        in model: Module,
        targets: [PHMAdapterApplicator.TargetProjection],
        spec: AdapterSpec
    ) throws(BasaltError) -> [PHMAdapterApplicator.TargetProjection] {
        let modelLinearWeights = BasisLayerSupport.totalLinearWeights(in: model)
        let shapes = targets.map(\.linear.shape)
        switch spec.method {
        case .bitFit(let cfg) where cfg.mode == .existingOnly:
            let withBias = targets.filter { $0.linear.bias != nil }
            guard !withBias.isEmpty else {
                throw .invalidRequestStructure(
                    details: "bitfit (existing-only): found 0 target Linear layers with bias parameters; pass --bitfit-mode inject-missing for bias-free models"
                )
            }
            return withBias
        case .hira(let cfg) where targets.contains(where: { $0.linear is QuantizedLinear }):
            let req = DenseMemoryRequest(
                methodName: "hira",
                allowFlag: "hira-allow-all-layers",
                bytesPerWeight: 16,
                hasExplicitLayers: spec.layers != nil,
                allowAllLayers: cfg.allowAllLayers
            )
            try BasisLayerSupport.validateDenseMemory(req, modelLinearWeights: modelLinearWeights, adaptedTargets: shapes)
            return targets
        case .sparse(let cfg) where cfg.kind == .diffPruning:
            let req = DenseMemoryRequest(
                methodName: "diff_pruning",
                allowFlag: "diff-pruning-allow-all-layers",
                bytesPerWeight: 24,
                hasExplicitLayers: spec.layers != nil,
                allowAllLayers: cfg.allowAllLayers
            )
            try BasisLayerSupport.validateDenseMemory(req, modelLinearWeights: modelLinearWeights, adaptedTargets: shapes)
            return targets
        default:
            return targets
        }
    }

    static func buildReplacements(
        in model: Module,
        targets: [PHMAdapterApplicator.TargetProjection],
        spec: AdapterSpec,
        context: AlternativeApplyContext
    ) throws(BasaltError) -> [(String, Module)] {
        if case .vera(let veraCfg) = spec.method {
            return try buildVeRAReplacements(targets: targets, config: veraCfg)
        }
        if case .sparse(let sparseCfg) = spec.method {
            return try buildSparseReplacements(in: model, targets: targets, config: sparseCfg, context: context)
        }
        return try buildDenseBasisReplacements(targets: targets, method: spec.method)
    }

    private static func buildVeRAReplacements(
        targets: [PHMAdapterApplicator.TargetProjection],
        config: VeRAConfig
    ) throws(BasaltError) -> [(String, Module)] {
        let maxIn = targets.map(\.linear.shape.1).max() ?? 1
        let maxOut = targets.map(\.linear.shape.0).max() ?? 1
        let basis = VeRAMath.makeSharedBasis(maxIn: maxIn, maxOut: maxOut, config: config)
        var replacements: [(String, Module)] = []
        replacements.reserveCapacity(targets.count)
        for target in targets {
            let wrapped = try VeRALinear.wrappedModule(
                linear: target.linear,
                config: config,
                sharedA: basis.sharedA,
                sharedB: basis.sharedB
            )
            replacements.append((target.fullPath, wrapped))
        }
        return replacements
    }

    private static func buildDenseBasisReplacements(
        targets: [PHMAdapterApplicator.TargetProjection],
        method: AdapterMethod
    ) throws(BasaltError) -> [(String, Module)] {
        var replacements: [(String, Module)] = []
        replacements.reserveCapacity(targets.count)
        for target in targets {
            let wrapped: Module = switch method {
            case .fourierFT(let cfg):
                try FourierFTMath.wrappedModule(linear: target.linear, config: cfg, layerSeed: BasisLayerSupport.layerSeed(baseSeed: cfg.seed, path: target.fullPath))
            case .hira(let cfg):
                try HiRAMath.wrappedModule(linear: target.linear, config: cfg, layerSeed: BasisLayerSupport.layerSeed(baseSeed: 42, path: target.fullPath))
            case .rora(let cfg):
                try RoRAMath.wrappedModule(linear: target.linear, config: cfg, layerSeed: BasisLayerSupport.layerSeed(baseSeed: 42, path: target.fullPath))
            case .lrLoRA(let cfg):
                try LRLoRAMath.wrappedModule(linear: target.linear, config: cfg, layerSeed: BasisLayerSupport.layerSeed(baseSeed: 42, path: target.fullPath))
            case .red(let cfg):
                try REDMath.wrappedModule(linear: target.linear, config: cfg)
            case .bitFit(let cfg):
                try BitFitMath.wrappedModule(linear: target.linear, config: cfg)
            default:
                throw BasaltError.invalidRequestStructure(details: "adapter: unexpected method \(method.fineTuneType) in basis builder")
            }
            replacements.append((target.fullPath, wrapped))
        }
        return replacements
    }

    private static func buildSparseReplacements(
        in model: Module,
        targets: [PHMAdapterApplicator.TargetProjection],
        config: SparseWeightConfig,
        context: AlternativeApplyContext
    ) throws(BasaltError) -> [(String, Module)] {
        var replacements: [(String, Module)] = []
        replacements.reserveCapacity(targets.count)
        if config.kind == .diffPruning {
            for target in targets {
                replacements.append((target.fullPath, try DiffPruningMath.wrappedModule(linear: target.linear, config: config)))
            }
            return replacements
        }
        if config.kind == .waveft {
            for target in targets {
                let seed = BasisLayerSupport.layerSeed(baseSeed: config.seed, path: target.fullPath)
                replacements.append((target.fullPath, try WaveFTMath.wrappedModule(linear: target.linear, config: config, layerSeed: seed)))
            }
            return replacements
        }
        if config.kind == .fishmask, context.precomputedSparseMasks.isEmpty {
            return try FishMaskCalibrator.selectAndBuildReplacements(
                in: model,
                targets: targets,
                config: config,
                calibrationBatches: context.calibrationBatches
            )
        }
        for target in targets {
            let mask = context.precomputedSparseMasks[target.fullPath]
                ?? SHiRAMath.buildMask(for: target.linear, config: config, layerSeed: BasisLayerSupport.layerSeed(baseSeed: config.seed, path: target.fullPath))
            replacements.append((target.fullPath, try SHiRAMath.wrappedModule(linear: target.linear, rows: mask.rows, cols: mask.cols, scale: config.scale)))
        }
        return replacements
    }
}
