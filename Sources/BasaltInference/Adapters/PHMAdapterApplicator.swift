import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

public enum PHMAdapterApplicator {
    struct TargetProjection {
        let fullPath: String
        let relativeKey: String
        let linear: Linear
    }

    @discardableResult
    public static func apply(
        to model: Module,
        spec: AdapterSpec,
        targetSuffixes: [String]? = nil
    ) throws(BasaltError) -> [String] {
        if spec.method.alternativeBasis != nil {
            return try applyAlternative(
                to: model,
                spec: spec,
                context: AlternativeApplyContext(targetSuffixes: targetSuffixes)
            )
        }
        try spec.validate(prefix: "adapter")
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer || $0.1 is any WSCResidualLayer }) else {
            throw .invalidRequestStructure(details: "adapter: an adapter is already applied; revert it before applying another")
        }
        let allowGlobal: Bool = switch spec.method {
        case .adalora, .ia3: true
        default: false
        }
        let targets = try resolveTargets(in: model, spec: spec, targetSuffixes: targetSuffixes, allowGlobalScale: allowGlobal)
        for target in targets {
            let (outputDim, inputDim) = target.linear.shape
            try spec.method.validate(inputDim: inputDim, outputDim: outputDim, prefix: "adapter (\(target.fullPath))")
        }
        model.freeze()
        let replacements = try buildReplacements(for: targets, method: spec.method)
        updateLeafModules(in: model, updates: replacements)
        MLXInferenceEngine.settle(model)
        return replacements.map(\.0)
    }

    @discardableResult
    public static func revert(in model: Module) -> [String] {
        let updates: [(String, Module)] = model.namedModules().compactMap { path, module in
            guard !path.isEmpty else { return nil }
            if let layer = module as? LoRALayer {
                return (path, layer.reverted())
            }
            if let wsc = module as? any WSCResidualLayer {
                return (path, wsc.reverted())
            }
            return nil
        }
        updateLeafModules(in: model, updates: updates)
        model.unfreeze()
        reFreezeQuantizedModules(in: model)
        MLXInferenceEngine.settle(model)
        return updates.map(\.0)
    }

    static func reFreezeQuantizedModules(in model: Module) {
        for (_, module) in model.namedModules()
        where module is Quantized || module is NF4Linear || module is NF4SwitchLinear {
            module.freeze(recursive: false)
        }
    }

    @discardableResult
    public static func fuse(in model: Module) -> [String] {
        let updates: [(String, Module)] = model.namedModules().compactMap { path, module in
            guard !path.isEmpty, let layer = module as? LoRALayer else { return nil }
            return (path, layer.fused())
        }
        updateLeafModules(in: model, updates: updates)
        MLXInferenceEngine.settle(model)
        return updates.map(\.0)
    }

    static func updateLeafModules(in model: Module, updates: [(String, Module)]) {
        guard !updates.isEmpty else { return }
        var parents: [String: Module] = ["": model]
        for (path, module) in model.namedModules() where !path.isEmpty {
            parents[path] = module
        }
        var grouped: [String: [(String, Module)]] = [:]
        var order: [String] = []
        for (fullPath, replacement) in updates {
            let parentPath: String
            let leafKey: String
            if let dot = fullPath.lastIndex(of: ".") {
                parentPath = String(fullPath[..<dot])
                leafKey = String(fullPath[fullPath.index(after: dot)...])
            } else {
                parentPath = ""
                leafKey = fullPath
            }
            if grouped[parentPath] == nil { order.append(parentPath) }
            grouped[parentPath, default: []].append((leafKey, replacement))
        }
        for parentPath in order {
            if let parent = parents[parentPath], let leafUpdates = grouped[parentPath] {
                parent.update(modules: .unflattened(leafUpdates))
            }
        }
    }

    public static func parameterCount(in model: Module) -> Int {
        model.trainableParameters().flattened().reduce(0) { $0 + $1.1.size }
    }

    public static func projectionDims(
        in model: Module,
        spec: AdapterSpec,
        targetSuffixes: [String]? = nil
    ) throws(BasaltError) -> [(inputDim: Int, outputDim: Int)] {
        try spec.validate(prefix: "adapter")
        return try resolveTargets(in: model, spec: spec, targetSuffixes: targetSuffixes).map { target in
            let (outputDim, inputDim) = target.linear.shape
            return (inputDim: inputDim, outputDim: outputDim)
        }
    }
}

extension PHMAdapterApplicator {
    static func resolveTargets(
        in model: Module,
        spec: AdapterSpec,
        targetSuffixes: [String]?,
        includeExtendedQuantized: Bool = false,
        allowGlobalScale: Bool = false
    ) throws(BasaltError) -> [TargetProjection] {
        let blocks = LeJEPABackbone.layers(of: model)
        let explicitSuffixes = targetSuffixes ?? spec.targetSuffixes
        let useExtended: Bool = if includeExtendedQuantized {
            true
        } else {
            switch spec.method {
            case .qalora: true
            default: false
            }
        }
        if !blocks.isEmpty {
            return try resolveBlockTargets(
                in: model,
                blocks: blocks,
                layers: spec.layers,
                suffixes: explicitSuffixes,
                includeExtendedQuantized: useExtended,
                allowGlobalScale: allowGlobalScale
            )
        }
        if let requested = spec.layers, requested != [0] {
            throw .invalidRequestStructure(details: "adapter: model has no transformer layer array for layers \(requested)")
        }
        let candidates = model.namedModules()
            .filter { !$0.0.isEmpty }
            .sorted { $0.0 < $1.0 }
            .compactMap { path, module -> TargetProjection? in
                guard let linear = module as? Linear else { return nil }
                let allowed = useExtended
                    ? MLXInferenceEngine.restorableForLoRA(linear)
                    : MLXInferenceEngine.restorable(linear, allowGlobalScale: allowGlobalScale)
                guard allowed else { return nil }
                if let explicitSuffixes, !matchesKey(path, suffixes: explicitSuffixes) { return nil }
                return TargetProjection(fullPath: path, relativeKey: path, linear: linear)
            }
        guard !candidates.isEmpty else {
            throw .invalidRequestStructure(details: "adapter: no plain or quantized Linear layer matched target suffixes")
        }
        return candidates
    }

    private static func resolveBlockTargets(
        in model: Module,
        blocks: [Module],
        layers: [Int]?,
        suffixes: [String]?,
        includeExtendedQuantized: Bool = false,
        allowGlobalScale: Bool = false
    ) throws(BasaltError) -> [TargetProjection] {
        let chosen = (layers ?? Array(blocks.indices)).sorted()
        guard !chosen.isEmpty, chosen.allSatisfy(blocks.indices.contains) else {
            throw .invalidRequestStructure(details: "adapter: layers must be a non-empty subset of 0..<\(blocks.count)")
        }
        let defaultKeys = (model as? LoRAModel)?.loraDefaultKeys
            ?? Array(Set(blocks.flatMap { $0.namedModules() }.compactMap { $0.1 is Linear ? $0.0 : nil }))
        let activeSuffixes = (suffixes ?? defaultKeys).sorted()
        let blockPaths = Dictionary(
            model.namedModules().map { (ObjectIdentifier($0.1), $0.0) },
            uniquingKeysWith: { first, _ in first }
        )
        var targets: [TargetProjection] = []
        for index in Set(chosen).sorted() {
            let block = blocks[index]
            let prefix = blockPaths[ObjectIdentifier(block)] ?? ""
            let blockModules = block.namedModules().filter { !$0.0.isEmpty }.sorted { $0.0 < $1.0 }
            for (key, child) in blockModules {
                guard matchesKey(key, suffixes: activeSuffixes),
                      let linear = child as? Linear else { continue }
                let allowed = includeExtendedQuantized
                    ? MLXInferenceEngine.restorableForLoRA(linear)
                    : MLXInferenceEngine.restorable(linear, allowGlobalScale: allowGlobalScale)
                guard allowed else { continue }
                let fullPath = prefix.isEmpty ? key : "\(prefix).\(key)"
                targets.append(TargetProjection(fullPath: fullPath, relativeKey: key, linear: linear))
            }
        }
        guard !targets.isEmpty else {
            throw .invalidRequestStructure(details: "adapter: the chosen layers have no plain or quantized linear projection to adapt")
        }
        return targets
    }

    private static func matchesKey(_ key: String, suffixes: [String]) -> Bool {
        suffixes.contains { suffix in
            suffix.contains(".") ? key == suffix : (key == suffix || key.hasSuffix(".\(suffix)"))
        }
    }

    private static func buildReplacements(
        for targets: [TargetProjection],
        method: AdapterMethod
    ) throws(BasaltError) -> [(String, Module)] {
        switch method {
        case .lora(let rank, let scale):
            return targets.map { ($0.fullPath, LoRALinear.from(linear: $0.linear, rank: rank, scale: scale)) }
        case .dora(let rank, let scale):
            return targets.map { ($0.fullPath, DoRALinear.from(linear: $0.linear, rank: rank, scale: scale)) }
        case .qalora(let rank, let groupSize, let scale):
            return try mapReplacements(targets) { try QALoRALinear.from(linear: $0.linear, rank: rank, groupSize: groupSize, scale: scale) }
        case .adalora(let initRank, _, let scale):
            return try buildAdaLoRAReplacements(for: targets, defaultRank: initRank, scale: scale)
        case .phm(let hypercomplexDim, let factorRank, let sharedBasis, let scale):
            return try buildPHMReplacements(for: targets, hypercomplexDim: hypercomplexDim, factorRank: factorRank, sharedBasis: sharedBasis, scale: scale)
        case .oft(let blockSize, let parameterization, let blockShared):
            return try mapReplacements(targets) { try OFTLinear.from(linear: $0.linear, blockSize: blockSize, parameterization: parameterization, blockShared: blockShared) }
        case .moeLoRA(let moeConfig):
            return try mapReplacements(targets) { try MoELoRALinear.wrappedModule(linear: $0.linear, config: moeConfig) }
        case .ia3(let ia3Config):
            return try mapReplacements(targets) { try IA3Linear.from(linear: $0.linear, axis: ia3Config.axis(forKey: $0.relativeKey), config: ia3Config) }
        case .softPrompt, .bottleneck:
            throw .invalidRequestStructure(details: "adapter: \(method.fineTuneTypeIdentifier) uses dedicated applicator")
        default:
            throw .invalidRequestStructure(details: "adapter: method \(method.fineTuneType) requires applyAlternative")
        }
    }
}

extension PHMAdapterApplicator {
    private static func mapReplacements(
        _ targets: [TargetProjection],
        make: (TargetProjection) throws -> Module
    ) throws(BasaltError) -> [(String, Module)] {
        var replacements: [(String, Module)] = []
        replacements.reserveCapacity(targets.count)
        for target in targets {
            do {
                replacements.append((target.fullPath, try make(target)))
            } catch let err as BasaltError {
                throw err
            } catch {
                throw .invalidRequestStructure(details: MLXInferenceEngine.briefly(error))
            }
        }
        return replacements
    }

    private static func buildPHMReplacements(
        for targets: [TargetProjection],
        hypercomplexDim: Int,
        factorRank: Int,
        sharedBasis: Bool,
        scale: Float
    ) throws(BasaltError) -> [(String, Module)] {
        let sharedBank = sharedBasis ? PHMBasisBank(hypercomplexDim: hypercomplexDim) : nil
        var replacements: [(String, Module)] = []
        replacements.reserveCapacity(targets.count)
        for (offset, target) in targets.enumerated() {
            let mode: PHMBasisMode = if let sharedBank {
                offset == 0 ? .owned(sharedBank) : .borrowed(sharedBank)
            } else {
                .independent
            }
            let adapted = try PHMLinear.from(
                linear: target.linear, hypercomplexDim: hypercomplexDim, factorRank: factorRank, scale: scale, basisMode: mode
            )
            replacements.append((target.fullPath, adapted))
        }
        return replacements
    }
}

extension PHMAdapterApplicator {
    struct AdaLoRAApplyLayout {
        var allocatedRanks: [String: Int]?
        var perLayerScales: [String: Float]?
        var activeRankScaling: Bool = true
        var referenceRank: Int?
        var skipRandomInit: Bool = false
    }

    static func applyAdaLoRA(
        to model: Module,
        spec: AdapterSpec,
        allocatedRanks: [String: Int]? = nil,
        targetSuffixes: [String]? = nil,
        skipRandomInit: Bool = false
    ) throws(BasaltError) -> [String] {
        try applyAdaLoRA(
            to: model,
            spec: spec,
            layout: AdaLoRAApplyLayout(allocatedRanks: allocatedRanks, skipRandomInit: skipRandomInit),
            targetSuffixes: targetSuffixes
        )
    }

    static func applyAdaLoRA(
        to model: Module,
        spec: AdapterSpec,
        layout: AdaLoRAApplyLayout,
        targetSuffixes: [String]? = nil
    ) throws(BasaltError) -> [String] {
        try spec.validate(prefix: "adapter")
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer || $0.1 is any WSCResidualLayer }) else {
            throw .invalidRequestStructure(details: "adapter: an adapter is already applied; revert it before applying another")
        }
        guard case .adalora(let initRank, _, let scale) = spec.method else {
            throw .invalidRequestStructure(details: "adapter: applyAdaLoRA requires .adalora method")
        }
        var targets = try resolveTargets(in: model, spec: spec, targetSuffixes: targetSuffixes, allowGlobalScale: true)
        if let allocated = layout.allocatedRanks {
            let filtered = targets.filter { allocated[$0.fullPath] != nil }
            if !filtered.isEmpty { targets = filtered }
        }
        model.freeze()
        let replacements = try buildAdaLoRAReplacements(
            for: targets,
            defaultRank: initRank,
            scale: scale,
            layout: layout
        )
        updateLeafModules(in: model, updates: replacements)
        MLXInferenceEngine.settle(model)
        return replacements.map(\.0)
    }

    private static func buildAdaLoRAReplacements(
        for targets: [TargetProjection],
        defaultRank: Int,
        scale: Float,
        layout: AdaLoRAApplyLayout = AdaLoRAApplyLayout()
    ) throws(BasaltError) -> [(String, Module)] {
        var replacements: [(String, Module)] = []
        replacements.reserveCapacity(targets.count)
        for target in targets {
            let rank = layout.allocatedRanks?[target.fullPath] ?? defaultRank
            let layerScale = layout.perLayerScales?[target.fullPath] ?? scale
            let adapted = try AdaLoRALinear.from(
                linear: target.linear,
                rank: rank,
                scale: layerScale,
                activeRankScaling: layout.activeRankScaling,
                referenceRank: layout.referenceRank ?? defaultRank,
                skipRandomInit: layout.skipRandomInit
            )
            replacements.append((target.fullPath, adapted))
        }
        return replacements
    }
}
