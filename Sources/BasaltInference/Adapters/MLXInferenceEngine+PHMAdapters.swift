import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

enum ConfiguredAdapter: Sendable {
    case lora(LoRAConfiguration)
    case qalora(QALoRAAdapterConfiguration)
    case irQLoRA(IRQLoRAAdapterConfiguration)
    case adalora(AdaLoRAAdapterConfiguration)
    case phm(PHMAdapterConfiguration)
    case oft(OFTAdapterConfiguration)
    case moeLoRA(MoELoRAConfiguration)
    case vera(VeRAAdapterConfiguration)
    case basis(GenericBasisAdapterConfiguration)
    case ia3(IA3AdapterConfiguration)
    case bottleneck(BottleneckAdapterConfiguration)
    case softPrompt(SoftPromptAdapterConfiguration)
    case mamAndUniPELT(MAMAndUniPELTConfiguration)
}

private struct AdapterTypeProbe: Decodable {
    let fineTuneType: String?

    enum CodingKeys: String, CodingKey {
        case fineTuneType = "fine_tune_type"
    }
}

extension MLXInferenceEngine {
    static func configuredMethod(explicit: AdapterMethod?, fallbackRank: Int) -> AdapterMethod {
        explicit ?? .lora(rank: fallbackRank, scale: 10.0)
    }

    static func attachConfiguredAdapter(
        to model: Module,
        layers: [Int]?,
        method: AdapterMethod,
        keys: [String]? = nil,
        skipRandomInit: Bool = false,
        calibrationBatches: [MLXArray] = []
    ) throws(BasaltError) -> ConfiguredAdapter {
        try attachConfiguredAdapter(
            to: model,
            layers: layers,
            method: method,
            alternativeContext: AlternativeApplyContext(targetSuffixes: keys, calibrationBatches: calibrationBatches),
            skipRandomInit: skipRandomInit
        )
    }

    static func attachConfiguredAdapter(
        to model: Module,
        layers: [Int]?,
        method: AdapterMethod,
        alternativeContext: AlternativeApplyContext,
        skipRandomInit: Bool = false
    ) throws(BasaltError) -> ConfiguredAdapter {
        if method.alternativeBasis != nil {
            return try attachAlternativeConfigured(
                to: model,
                layers: layers,
                method: method,
                context: alternativeContext
            )
        }
        let keys = alternativeContext.targetSuffixes
        switch method {
        case .lora(let rank, let scale):
            return .lora(try attachLoRA(to: model, layers: layers, rank: rank, scale: scale, fineTuneType: .lora, keys: keys))
        case .dora(let rank, let scale):
            return .lora(try attachLoRA(to: model, layers: layers, rank: rank, scale: scale, fineTuneType: .dora, keys: keys))
        case .qalora(let rank, let groupSize, let scale):
            let sel = try resolveAdapterSelection(in: model, layers: layers, keys: keys)
            let spec = AdapterSpec(
                method: .qalora(rank: rank, groupSize: groupSize, scale: scale),
                layers: sel.chosen,
                targetSuffixes: sel.targetKeys
            )
            _ = try PHMAdapterApplicator.apply(to: model, spec: spec, targetSuffixes: sel.targetKeys)
            let params = QALoRAAdapterConfiguration.Parameters(
                rank: rank,
                groupSize: groupSize,
                scale: scale,
                layers: sel.chosen.sorted(),
                keys: sel.targetKeys
            )
            return .qalora(QALoRAAdapterConfiguration(numLayers: sel.blocks.count - sel.first, qaloraParameters: params))
        case .adalora(let initRank, let targetAverageRank, let scale):
            return try attachAdaLoRAConfig(
                to: model,
                layers: layers,
                method: .adalora(initRank: initRank, targetAverageRank: targetAverageRank, scale: scale),
                keys: keys,
                skipRandomInit: skipRandomInit
            )
        case .phm, .oft, .moeLoRA, .ia3, .bottleneck, .softPrompt:
            return try attachStructuredConfig(to: model, layers: layers, method: method, keys: keys)
        default:
            return try attachAlternativeConfigured(
                to: model,
                layers: layers,
                method: method,
                context: alternativeContext
            )
        }
    }

    private static func attachStructuredConfig(
        to model: Module,
        layers: [Int]?,
        method: AdapterMethod,
        keys: [String]?
    ) throws(BasaltError) -> ConfiguredAdapter {
        if method.isCoDesignGraphAdapter {
            guard let languageModel = model as? LanguageModel else {
                throw .invalidRequestStructure(details: "adapter: \(method.fineTuneTypeIdentifier) requires a LanguageModel")
            }
            return try CoDesignPEFTTrainer.attachExternalModule(to: languageModel, method: method).config
        }
        let sel = try resolveAdapterSelection(in: model, layers: layers, keys: keys)
        let spec = AdapterSpec(method: method, layers: sel.chosen, targetSuffixes: sel.targetKeys)
        let numLayers = sel.blocks.count - sel.first
        switch method {
        case .phm(let hypercomplexDim, let factorRank, let sharedBasis, let scale):
            _ = try PHMAdapterApplicator.apply(to: model, spec: spec, targetSuffixes: sel.targetKeys)
            let params = PHMAdapterConfiguration.Parameters(
                hypercomplexDim: hypercomplexDim,
                factorRank: factorRank,
                sharedBasis: sharedBasis,
                scale: scale,
                layers: sel.chosen.sorted(),
                keys: sel.targetKeys
            )
            return .phm(PHMAdapterConfiguration(numLayers: numLayers, phmParameters: params))
        case .oft(let blockSize, let parameterization, let blockShared):
            _ = try PHMAdapterApplicator.apply(to: model, spec: spec, targetSuffixes: sel.targetKeys)
            let params = OFTAdapterConfiguration.Parameters(
                blockSize: blockSize,
                parameterization: parameterization,
                blockShared: blockShared,
                layers: sel.chosen.sorted(),
                keys: sel.targetKeys
            )
            return .oft(OFTAdapterConfiguration(numLayers: numLayers, oftParameters: params))
        case .moeLoRA(let moeConfig):
            return try attachMoELoRAConfig(to: model, layers: layers, keys: keys, config: moeConfig)
        case .ia3(let ia3Config):
            return try attachIA3Config(to: model, layers: layers, keys: keys, config: ia3Config)
        case .bottleneck(let bnConfig):
            return try attachBottleneckConfig(to: model, layers: layers, keys: keys, config: bnConfig)
        case .softPrompt:
            guard let lm = model as? LanguageModel else {
                throw .invalidRequestStructure(details: "adapter: \(method.fineTuneTypeIdentifier) requires a LanguageModel")
            }
            let external = try CoDesignPEFTTrainer.attachExternalModule(to: lm, method: method)
            return external.config
        default:
            throw .invalidRequestStructure(details: "adapter: unexpected adapter method \(method.fineTuneTypeIdentifier)")
        }
    }
}

extension MLXInferenceEngine {
    static func attachStructure(of configuration: ConfiguredAdapter, to model: Module) throws(BasaltError) {
        switch configuration {
        case .lora(let cfg):
            let p = cfg.loraParameters
            let chosen = Array(max(0, loraBlocks(of: model).count - cfg.numLayers) ..< loraBlocks(of: model).count)
            _ = try attachLoRA(to: model, layers: chosen, rank: p.rank, scale: p.scale, fineTuneType: cfg.fineTuneType, keys: p.keys)
        case .qalora(let cfg):
            let p = cfg.qaloraParameters
            let spec = AdapterSpec(method: .qalora(rank: p.rank, groupSize: p.groupSize, scale: p.scale), layers: p.layers, targetSuffixes: p.keys)
            _ = try PHMAdapterApplicator.apply(to: model, spec: spec, targetSuffixes: p.keys)
        case .irQLoRA(let cfg):
            _ = try IRQLoRAApplicator.apply(to: model, configuration: cfg)
        case .adalora(let cfg):
            let p = cfg.adaloraParameters
            let spec = AdapterSpec(
                method: .adalora(initRank: p.initRank, targetAverageRank: p.targetAverageRank, scale: p.scale),
                layers: p.layers,
                targetSuffixes: p.keys
            )
            _ = try PHMAdapterApplicator.applyAdaLoRA(to: model, spec: spec, allocatedRanks: p.allocatedRanks, targetSuffixes: p.keys, skipRandomInit: true)
        case .phm(let cfg):
            let p = cfg.phmParameters
            let spec = AdapterSpec(
                method: .phm(hypercomplexDim: p.hypercomplexDim, factorRank: p.factorRank, sharedBasis: p.sharedBasis, scale: p.scale),
                layers: p.layers,
                targetSuffixes: p.keys
            )
            _ = try PHMAdapterApplicator.apply(to: model, spec: spec, targetSuffixes: p.keys)
        case .oft(let cfg):
            let p = cfg.oftParameters
            let spec = AdapterSpec(
                method: .oft(blockSize: p.blockSize, parameterization: p.parameterization, blockShared: p.blockShared),
                layers: p.layers,
                targetSuffixes: p.keys
            )
            _ = try PHMAdapterApplicator.apply(to: model, spec: spec, targetSuffixes: p.keys)
        case .moeLoRA(let cfg):
            _ = try MoELoRAApplicator.apply(to: model, config: cfg.moeParameters)
        case .vera, .basis:
            try attachAlternativeStructure(of: configuration, to: model)
        case .ia3(let cfg):
            _ = try IA3Applicator.apply(to: model, config: cfg.ia3Parameters, layers: cfg.layers, targetSuffixes: cfg.keys)
        case .bottleneck(let cfg):
            _ = try BottleneckApplicator.apply(to: model, config: cfg.bottleneckParameters, layers: cfg.layers, targetSuffixes: cfg.keys)
        case .softPrompt, .mamAndUniPELT:
            return
        }
    }

    private static func attachAdaLoRAConfig(
        to model: Module,
        layers: [Int]?,
        method: AdapterMethod,
        keys: [String]?,
        skipRandomInit: Bool
    ) throws(BasaltError) -> ConfiguredAdapter {
        guard case .adalora(let initRank, let targetAverageRank, let scale) = method else {
            throw .invalidRequestStructure(details: "adapter: expected .adalora method")
        }
        let sel = try resolveAdapterSelection(in: model, layers: layers, keys: keys)
        let spec = AdapterSpec(method: method, layers: sel.chosen, targetSuffixes: sel.targetKeys)
        _ = try PHMAdapterApplicator.applyAdaLoRA(
            to: model,
            spec: spec,
            allocatedRanks: nil,
            targetSuffixes: sel.targetKeys,
            skipRandomInit: skipRandomInit
        )
        let params = AdaLoRAAdapterConfiguration.Parameters(
            initRank: initRank,
            targetAverageRank: targetAverageRank,
            scale: scale,
            layers: sel.chosen.sorted(),
            keys: sel.targetKeys
        )
        return .adalora(AdaLoRAAdapterConfiguration(numLayers: sel.blocks.count - sel.first, adaloraParameters: params))
    }

    private static func resolveAdapterSelection(
        in model: Module,
        layers: [Int]?,
        keys: [String]?
    ) throws(BasaltError) -> (blocks: [Module], chosen: [Int], first: Int, targetKeys: [String]) {
        let blocks = loraBlocks(of: model)
        guard !blocks.isEmpty else {
            throw .invalidRequestStructure(details: "train: this architecture has no LoRA layers in the fork")
        }
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw .invalidRequestStructure(details: "train: an adapter is applied; undo it before training another")
        }
        let chosen = layers ?? Array(blocks.indices)
        guard let first = chosen.min(), chosen.allSatisfy(blocks.indices.contains) else {
            throw .invalidRequestStructure(details: "train: layers must be a non-empty subset of 0..<\(blocks.count)")
        }
        let defaultKeys = (model as? LoRAModel)?.loraDefaultKeys
            ?? Array(Set(blocks.flatMap { $0.namedModules() }.compactMap { $0.1 is Linear ? $0.0 : nil }))
        return (blocks, chosen, first, (keys ?? defaultKeys).sorted())
    }
}

extension MLXInferenceEngine {
    private static func attachPHMConfig(
        to model: Module,
        layers: [Int]?,
        keys: [String]?,
        method: AdapterMethod
    ) throws(BasaltError) -> ConfiguredAdapter {
        guard case .phm(let hypercomplexDim, let factorRank, let sharedBasis, let scale) = method else {
            throw .invalidRequestStructure(details: "adapter: expected .phm method")
        }
        let sel = try resolveAdapterSelection(in: model, layers: layers, keys: keys)
        let spec = AdapterSpec(method: method, layers: sel.chosen, targetSuffixes: sel.targetKeys)
        _ = try PHMAdapterApplicator.apply(to: model, spec: spec, targetSuffixes: sel.targetKeys)
        let params = PHMAdapterConfiguration.Parameters(
            hypercomplexDim: hypercomplexDim, factorRank: factorRank, sharedBasis: sharedBasis,
            scale: scale, layers: sel.chosen.sorted(), keys: sel.targetKeys
        )
        return .phm(PHMAdapterConfiguration(numLayers: sel.blocks.count - sel.first, phmParameters: params))
    }

    private static func attachOFTConfig(
        to model: Module,
        layers: [Int]?,
        keys: [String]?,
        method: AdapterMethod
    ) throws(BasaltError) -> ConfiguredAdapter {
        guard case .oft(let blockSize, let parameterization, let blockShared) = method else {
            throw .invalidRequestStructure(details: "adapter: expected .oft method")
        }
        let sel = try resolveAdapterSelection(in: model, layers: layers, keys: keys)
        let spec = AdapterSpec(method: method, layers: sel.chosen, targetSuffixes: sel.targetKeys)
        _ = try PHMAdapterApplicator.apply(to: model, spec: spec, targetSuffixes: sel.targetKeys)
        let params = OFTAdapterConfiguration.Parameters(
            blockSize: blockSize, parameterization: parameterization, blockShared: blockShared,
            layers: sel.chosen.sorted(), keys: sel.targetKeys
        )
        return .oft(OFTAdapterConfiguration(numLayers: sel.blocks.count - sel.first, oftParameters: params))
    }

    private static func attachMoELoRAConfig(
        to model: Module,
        layers: [Int]?,
        keys: [String]?,
        config: MoELoRAConfig
    ) throws(BasaltError) -> ConfiguredAdapter {
        let sel = try resolveAdapterSelection(in: model, layers: layers ?? config.layers, keys: keys ?? config.targetSuffixes)
        var resolved = config
        resolved.layers = sel.chosen.sorted()
        resolved.targetSuffixes = sel.targetKeys
        _ = try MoELoRAApplicator.apply(to: model, config: resolved)
        return .moeLoRA(MoELoRAConfiguration(numLayers: sel.blocks.count - sel.first, moeParameters: resolved))
    }
}

extension MLXInferenceEngine {
    static func saveConfiguredAdapter(
        _ configuration: ConfiguredAdapter,
        model: Module,
        externalModule: Module? = nil,
        spectral: SpectralSaveOptions? = nil,
        to directory: URL
    ) throws {
        try withTaskCancellationShield {
            if try saveBasisOrVeRAConfigured(configuration, model: model, to: directory) { return }
            if try saveClassicConfigured(configuration, model: model, externalModule: externalModule, to: directory) { return }
            switch configuration {
            case .lora(let loraConfig):
                if let spectral, model.namedModules().contains(where: { $0.1 is SpectralLoRAAdapterLayer }) {
                    try SpectralLoRAApplicator.saveAdapter(configuration: loraConfig, model: model, options: spectral, to: directory)
                } else {
                    try saveAdapter(loraConfig, model: model, to: directory)
                }
            case .qalora(let qaConfig):
                try QALoRAAdapterContainer.save(configuration: qaConfig, model: model, to: directory)
            case .irQLoRA(let irConfig):
                try IRQLoRAAdapterContainer.save(configuration: irConfig, model: model, to: directory)
            case .adalora(let adaConfig):
                try AdaLoRAAdapterContainer.save(configuration: adaConfig, model: model, to: directory)
            case .phm(let phmConfig):
                try PHMAdapterContainer.save(configuration: phmConfig, model: model, to: directory)
            case .oft(let oftConfig):
                try OFTAdapterContainer.save(configuration: oftConfig, model: model, to: directory)
            case .moeLoRA(let moeConfig):
                try MoELoRAAdapterContainer.save(configuration: moeConfig, model: model, to: directory)
            case .vera, .basis, .ia3, .bottleneck, .softPrompt, .mamAndUniPELT:
                break
            }
        }
    }

    static func probeFineTuneType(_ directory: URL) -> String? {
        let configURL = directory.appending(component: "adapter_config.json")
        guard let data = try? Data(contentsOf: configURL),
              let probe = try? JSONDecoder().decode(AdapterTypeProbe.self, from: data) else {
            return nil
        }
        return probe.fineTuneType
    }

    static func isPHMAdapterDirectory(_ directory: URL) -> Bool {
        probeFineTuneType(directory) == "phm"
    }

    static func isOFTAdapterDirectory(_ directory: URL) -> Bool {
        probeFineTuneType(directory) == "oft"
    }

    private static func loadCustomAdapter(
        at directory: URL,
        for model: Module,
        baseContext: PEFTBaseContext = PEFTBaseContext(),
        refused: (String) -> BasaltError
    ) throws(BasaltError) -> (any ModelAdapter)? {
        try CustomAdapterDirectoryLoader.load(at: directory, for: model, baseContext: baseContext, refused: refused)
    }
}

extension MLXInferenceEngine {
    static func attachAnyAdapterDirectory(
        _ directory: URL,
        to model: any LanguageModel,
        baseContext: PEFTBaseContext = PEFTBaseContext(),
        allowExperimentalWSC: Bool = false
    ) throws(BasaltError) -> [String] {
        func refused(_ reason: String) -> BasaltError { .invalidRequestStructure(details: "adapter_apply \(directory.path): \(reason)") }
        if EditAdapter.isEditAdapterDirectory(directory) {
            throw refused("edit adapters are served through --adapter / loadAdapters or applied to a WeightCopy, not live adapter_apply")
        }
        if !allowExperimentalWSC, probeFineTuneType(directory) == "wsc_residual" {
            throw refused("wsc_residual is experimental; start the server with --experimental-wsc-adapter to use it")
        }
        guard let custom = try loadCustomAdapter(at: directory, for: model, baseContext: baseContext, refused: refused) else {
            return try attachContainer(
                try loraContainer(at: directory, for: model, baseContext: baseContext, refused),
                to: model,
                refused
            )
        }
        if custom is WSCResidualAdapterContainer, !allowExperimentalWSC {
            throw refused("wsc_residual is experimental; start the server with --experimental-wsc-adapter to use it")
        }
        if let uniform = custom as? LoRAContainer {
            return try attachContainer(uniform, to: model, refused)
        }
        guard loraModules(of: model).isEmpty, WSCResidualApplicator.activeLayer(in: model) == nil else {
            throw refused("another adapter is applied; undo it first")
        }
        do {
            try model.load(adapter: custom)
        } catch {
            _ = PHMAdapterApplicator.revert(in: model)
            throw refused(briefly(error))
        }
        if let fullRank = custom as? FullRankDeltaAdapterContainer {
            return fullRank.deltas.keys.sorted()
        }
        if custom is SoftPromptAdapterContainer || custom is MAMAndUniPELTContainer {
            custom.unload(from: model)
            throw refused("soft-prompt and CoDesign bottleneck adapters serve through --adapter / loadAdapters, not live linear overlay attach")
        }
        if let wsc = WSCResidualApplicator.activeLayer(in: model) {
            return [wsc.path]
        }
        let modules = loraModules(of: model)
        guard !modules.isEmpty else { throw refused("it matches no linear layer of this model") }
        return modules
    }

    static func loadServedAdapter(
        at directory: URL,
        into model: any LanguageModel,
        baseContext: PEFTBaseContext = PEFTBaseContext(),
        allowExperimentalWSC: Bool = false,
        refused: (String) -> BasaltError
    ) throws(BasaltError) -> any ModelAdapter {
        if !allowExperimentalWSC, probeFineTuneType(directory) == "wsc_residual" {
            throw refused("wsc_residual is experimental; start the server with --experimental-wsc-adapter to use it")
        }
        let saved = snapshotDirectoryBaseTensors(directory, in: model)
        defer { try? restoreBaseTensors(saved, in: model) }
        guard let custom = try loadCustomAdapter(at: directory, for: model, baseContext: baseContext, refused: refused) else {
            let weights = try loraContainer(at: directory, for: model, baseContext: baseContext, refused)
            let isExtended = ExtendedLoRAContainer.needsExtendedWrapper(in: model, adapter: weights)
            _ = try attachContainer(weights, to: model, refused)
            if isExtended {
                let ext = ExtendedLoRAContainer(configuration: weights.configuration, parameters: weights.parameters)
                ext.unload(from: model)
                settle(model)
                return ext
            }
            weights.unload(from: model)
            settle(model)
            return weights
        }
        if custom is WSCResidualAdapterContainer, !allowExperimentalWSC {
            throw refused("wsc_residual is experimental; start the server with --experimental-wsc-adapter to use it")
        }
        if let uniform = custom as? LoRAContainer {
            _ = try attachContainer(uniform, to: model, refused)
            uniform.unload(from: model)
            settle(model)
            return uniform
        }
        do {
            try model.load(adapter: custom)
        } catch {
            custom.unload(from: model)
            settle(model)
            throw refused(briefly(error))
        }
        custom.unload(from: model)
        settle(model)
        return custom
    }
}

private enum CustomAdapterDirectoryLoader {
    static func load(
        at directory: URL,
        for model: Module,
        baseContext: PEFTBaseContext,
        refused: (String) -> BasaltError
    ) throws(BasaltError) -> (any ModelAdapter)? {
        if EditAdapter.isEditAdapterDirectory(directory) {
            return try loadApprovedEditAdapter(at: directory, refused: refused)
        }
        if LoopedQwen4AdapterContainer.isLoopedQwen4Directory(directory) {
            do {
                return try LoopedQwen4AdapterContainer.from(directory: directory)
            } catch {
                throw refused("invalid Looped-Qwen4 adapter directory: \(MLXInferenceEngine.briefly(error))")
            }
        }
        if LongLoRAAdapterContainer.isLongLoRADirectory(directory) {
            do {
                return try LongLoRAAdapterContainer.from(directory: directory)
            } catch {
                throw refused("invalid LongLoRA adapter directory: \(MLXInferenceEngine.briefly(error))")
            }
        }
        if PEFTLoRAReader.isPEFT(directory) {
            do throws(PEFTLoRAReader.Refused) {
                return try PEFTLoRAReader.adapter(at: directory, for: model, baseContext: baseContext)
            } catch {
                throw refused(error.reason)
            }
        }
        if let refusal = baseContext.basaltSpectralResidualRefusal(at: directory) {
            throw refused(refusal)
        }
        if let hetero = try loadHeterogeneousBasaltLoRA(at: directory, refused: refused) {
            return hetero
        }
        return try loadTypedContainer(at: directory, refused: refused)
    }

    private static func loadApprovedEditAdapter(
        at directory: URL,
        refused: (String) -> BasaltError
    ) throws(BasaltError) -> EditAdapter {
        let adapter: EditAdapter
        do {
            adapter = try EditAdapter.from(directory: directory)
        } catch {
            throw refused("invalid edit adapter directory: \(MLXInferenceEngine.briefly(error))")
        }
        guard adapter.program.approval == .approved else {
            throw refused("edit adapter '\(directory.lastPathComponent)' has approval status '\(adapter.program.approval.rawValue)'; approve explicitly via `basalt selfedit --accept-edit \(directory.path)` before serving")
        }
        return adapter
    }

    private static func loadTypedContainer(
        at directory: URL,
        refused: (String) -> BasaltError
    ) throws(BasaltError) -> (any ModelAdapter)? {
        guard let kind = MLXInferenceEngine.probeFineTuneType(directory) else { return nil }
        do {
            switch kind {
            case "full_rank": return try FullRankDeltaAdapterContainer.from(directory: directory)
            case "qalora": return try QALoRAAdapterContainer.from(directory: directory)
            case "ir_qlora": return try IRQLoRAAdapterContainer.from(directory: directory)
            case "adalora": return try AdaLoRAAdapterContainer.from(directory: directory)
            case "phm": return try PHMAdapterContainer.from(directory: directory)
            case "oft": return try OFTAdapterContainer.from(directory: directory)
            case "vera": return try VeRAAdapterContainer.from(directory: directory)
            case "moe_lora": return try MoELoRAAdapterContainer.from(directory: directory)
            case "wsc_residual": return try WSCResidualAdapterContainer.from(directory: directory)
            default:
                if let classic = try MLXInferenceEngine.loadClassicTypedContainer(kind: kind, at: directory) {
                    return classic
                }
                return try MLXInferenceEngine.loadBasisFineTuneType(kind, at: directory, refused: refused)
            }
        } catch {
            throw refused("invalid \(kind) adapter directory: \(MLXInferenceEngine.briefly(error))")
        }
    }

    private static func loadHeterogeneousBasaltLoRA(
        at directory: URL,
        refused: (String) -> BasaltError
    ) throws(BasaltError) -> HeterogeneousLoRAContainer? {
        let cfgURL = directory.appending(component: "adapter_config.json")
        guard let data = try? Data(contentsOf: cfgURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let perLayerRanks = json["per_layer_ranks"] as? [String: Int],
              let perLayerScales = json["per_layer_scales"] as? [String: Double] else {
            return nil
        }
        let fineTuneRaw = (json["fine_tune_type"] as? String) ?? "lora"
        let fineTuneType: LoRAConfiguration.FineTuneType = fineTuneRaw == "dora" ? .dora : .lora
        let weightsURL = directory.appending(component: "adapters.safetensors")
        let arrays: [String: MLXArray]
        do {
            arrays = try MLX.loadArrays(url: weightsURL)
        } catch {
            throw refused("invalid heterogeneous adapter weights: \(MLXInferenceEngine.briefly(error))")
        }
        eval(Array(arrays.values))
        return HeterogeneousLoRAContainer(
            fineTuneType: fineTuneType,
            layerRanks: perLayerRanks,
            layerScales: perLayerScales.mapValues(Float.init),
            tensors: arrays.mapValues { PHMAdapterContainer.SavedTensor($0) }
        )
    }
}
