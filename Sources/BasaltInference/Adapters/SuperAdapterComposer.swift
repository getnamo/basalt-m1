import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

public struct SuperAdapterSpec: Sendable, Equatable {
    public struct Source: Sendable, Equatable {
        public let name: String
        public let directory: URL
        public let weight: Float

        public init(name: String, directory: URL, weight: Float = 1.0) {
            self.name = name
            self.directory = directory
            self.weight = weight
        }
    }

    public let sources: [Source]
    public let strategy: AdapterMergeStrategy

    public init(sources: [Source], strategy: AdapterMergeStrategy = .blockStack) {
        self.sources = sources
        self.strategy = strategy
    }
}

public enum SuperAdapterComposer: Sendable {
    struct LoadedPair {
        let a: MLXArray
        let b: MLXArray
        let m: MLXArray?
    }

    struct LoadedSource {
        let rank: Int
        let adapterScale: Float
        let sourceWeight: Float
        let effectiveScale: Float
        let isDoRA: Bool
        let pairs: [String: LoadedPair]
    }

    public static func compose(_ spec: SuperAdapterSpec, for model: Module) throws(BasaltError) -> LoRAContainer {
        try spec.strategy.validate(prefix: "super-adapter")
        return try compose(sources: spec.sources, strategy: spec.strategy, for: model)
    }

    public static func compose(
        sources: [SuperAdapterSpec.Source],
        strategy: AdapterMergeStrategy = .blockStack,
        for model: Module
    ) throws(BasaltError) -> LoRAContainer {
        try strategy.validate(prefix: "super-adapter")
        try validateSources(sources)
        guard let loraModel = model as? LoRAModel else {
            throw .invalidRequestStructure(details: "super-adapter: the \(type(of: model)) architecture takes no LoRA adapter")
        }
        let linears = Dictionary(
            model.namedModules().compactMap { path, module in (module as? Linear).flatMap { MLXInferenceEngine.restorable($0) ? (path, $0) : nil } },
            uniquingKeysWith: { first, _ in first }
        )
        var loaded: [LoadedSource] = []
        loaded.reserveCapacity(sources.count)
        for source in sources {
            loaded.append(try loadSource(source, linears: linears, for: model))
        }
        var moduleSet = Set<String>()
        for item in loaded {
            moduleSet.formUnion(item.pairs.keys)
        }
        let allModules = moduleSet.sorted()
        guard !allModules.isEmpty else {
            throw .invalidRequestStructure(details: "super-adapter: sources contain no LoRA weights")
        }
        if strategy != .blockStack {
            return try AdapterMergeComposer.composeMerged(
                strategy: strategy,
                loaded: loaded,
                modules: allModules,
                linears: linears,
                numLayers: loraModel.loraLayers.count
            )
        }
        let totalRank = try combinedRank(of: loaded)
        let (parameters, relativeKeys) = try composeParameters(loaded: loaded, modules: allModules, linears: linears)
        let configuration = LoRAConfiguration(
            numLayers: loraModel.loraLayers.count,
            fineTuneType: .lora,
            loraParameters: .init(rank: totalRank, scale: 1.0, keys: relativeKeys)
        )
        return LoRAContainer(
            configuration: configuration,
            parameters: ModuleParameters.unflattened(parameters)
        )
    }

    public static func saveSuperAdapter(_ container: LoRAContainer, to directory: URL) throws(BasaltError) {
        let weights = Dictionary(uniqueKeysWithValues: container.parameters.flattened())
        guard !weights.isEmpty else {
            throw .invalidRequestStructure(details: "super-adapter: cannot save an adapter with no LoRA weights")
        }
        guard container.configuration.loraParameters.rank > 0, container.configuration.loraParameters.scale.isFinite else {
            throw .invalidRequestStructure(details: "super-adapter: rank must be positive and scale must be finite")
        }
        do {
            try withTaskCancellationShield {
                try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                let configData = try encoder.encode(container.configuration)
                try configData.write(to: directory.appending(component: "adapter_config.json"), options: .atomic)
                try MLX.save(arrays: weights, url: directory.appending(component: "adapters.safetensors"))
            }
        } catch {
            throw .inferenceError("super-adapter: could not save to \(directory.path): \(error.localizedDescription)")
        }
    }
}

extension SuperAdapterComposer {
    static func validateSources(_ sources: [SuperAdapterSpec.Source]) throws(BasaltError) {
        guard !sources.isEmpty else {
            throw .invalidRequestStructure(details: "super-adapter: at least one source adapter is required")
        }
        var seenNames = Set<String>()
        for source in sources {
            let name = source.name.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty else {
                throw .invalidRequestStructure(details: "super-adapter: source adapter name must not be empty")
            }
            guard seenNames.insert(name).inserted else {
                throw .invalidRequestStructure(details: "super-adapter: duplicate source adapter name '\(name)'")
            }
            guard source.weight.isFinite else {
                throw .invalidRequestStructure(details: "super-adapter: weight for '\(name)' must be finite, got \(source.weight)")
            }
        }
    }

    static func combinedRank(of loaded: [LoadedSource]) throws(BasaltError) -> Int {
        var total = 0
        for item in loaded {
            let (next, overflow) = total.addingReportingOverflow(item.rank)
            guard !overflow, next > 0 else {
                throw .invalidRequestStructure(details: "super-adapter: combined rank overflows Int")
            }
            total = next
        }
        return total
    }

    static func loadSource(
        _ source: SuperAdapterSpec.Source,
        linears: [String: Linear],
        for model: Module
    ) throws(BasaltError) -> LoadedSource {
        func refused(_ reason: String) -> BasaltError {
            .invalidRequestStructure(details: "super-adapter \(source.name): \(reason)")
        }
        let container = try MLXInferenceEngine.loraContainer(at: source.directory, for: model, refused)
        let fineTuneType = container.configuration.fineTuneType
        guard fineTuneType == .lora || fineTuneType == .dora else {
            throw refused("fine_tune_type \(fineTuneType.rawValue) is not lora or dora; super-adapter only composes LoRA/DoRA adapters")
        }
        let rank = container.configuration.loraParameters.rank
        let scale = container.configuration.loraParameters.scale
        guard rank > 0, scale.isFinite else {
            throw refused("rank \(rank) must be positive and scale \(scale) must be finite")
        }
        let effectiveScale = source.weight * scale
        guard effectiveScale.isFinite else {
            throw refused("effective scale \(source.weight) * \(scale) is not finite")
        }
        let isDoRA = fineTuneType == .dora
        let pairs = try extractPairs(from: container, rank: rank, isDoRA: isDoRA, linears: linears, refused: refused)
        return LoadedSource(
            rank: rank,
            adapterScale: scale,
            sourceWeight: source.weight,
            effectiveScale: effectiveScale,
            isDoRA: isDoRA,
            pairs: pairs
        )
    }

    static func effectiveDelta(pair: LoadedPair, adapterScale: Float, linear: Linear) -> MLXArray {
        let linearDelta = matmul(pair.a.asType(.float32), pair.b.asType(.float32))
        guard let m = pair.m else {
            return linearDelta * MLXArray(adapterScale)
        }
        let w0 = SpectralLoRAMath.baseDenseWeight(of: linear)
        let adapted = w0 + MLXArray(adapterScale) * linearDelta.transposed()
        let denom = MLX.maximum(MLXLinalg.norm(adapted, axis: 1), MLXArray(Float(1e-8)))
        let wPrime = adapted * (m.asType(.float32) / denom).reshaped([-1, 1])
        return (wPrime - w0).transposed()
    }

    static func resolvedFactors(
        pair: LoadedPair,
        source: LoadedSource,
        linear: Linear,
        seed: UInt64 = 42
    ) throws(BasaltError) -> (a: MLXArray, b: MLXArray) {
        guard pair.m != nil else {
            return (pair.a.asType(.float32), pair.b.asType(.float32) * MLXArray(source.effectiveScale))
        }
        let delta = effectiveDelta(pair: pair, adapterScale: source.adapterScale, linear: linear) * MLXArray(source.sourceWeight)
        return try AdapterMergeComposer.factorizeDeltaToLoRA(delta, rank: source.rank, seed: seed)
    }
}

extension SuperAdapterComposer {
    private static func extractPairs(
        from container: LoRAContainer,
        rank: Int,
        isDoRA: Bool,
        linears: [String: Linear],
        refused: (String) -> BasaltError
    ) throws(BasaltError) -> [String: LoadedPair] {
        var aByPath: [String: MLXArray] = [:]
        var bByPath: [String: MLXArray] = [:]
        var mByPath: [String: MLXArray] = [:]
        for (key, tensor) in container.parameters.flattened() {
            let (modulePath, kind) = try parseAdapterTensorKey(key, isDoRA: isDoRA, refused: refused)
            guard let linear = linears[modulePath], PEFTLoRAReader.layerRelative(modulePath) != nil else {
                throw refused("\(key) belongs to no linear layer of this model")
            }
            let (outputs, inputs) = linear.shape
            switch kind {
            case .loraA:
                guard tensor.shape == [inputs, rank] else {
                    throw refused("\(key) has shape \(tensor.shape), the layer needs \([inputs, rank])")
                }
                aByPath[modulePath] = tensor
            case .loraB:
                guard tensor.shape == [rank, outputs] else {
                    throw refused("\(key) has shape \(tensor.shape), the layer needs \([rank, outputs])")
                }
                bByPath[modulePath] = tensor
            case .doraMagnitude:
                guard let normM = PEFTLoRAReader.normalizedMagnitude(tensor, expectedOutputs: outputs) else {
                    throw refused("\(key) has shape \(tensor.shape), the layer needs \([outputs])")
                }
                mByPath[modulePath] = normM
            case .loraE, .rankNum:
                throw refused("\(key) AdaLoRA triplets are not supported here")
            }
        }
        return try assemblePairs(aByPath: aByPath, bByPath: bByPath, mByPath: mByPath, isDoRA: isDoRA, refused: refused)
    }

    private static func parseAdapterTensorKey(
        _ key: String,
        isDoRA: Bool,
        refused: (String) -> BasaltError
    ) throws(BasaltError) -> (modulePath: String, kind: PEFTWeightKind) {
        if key.hasSuffix(".lora_a") { return (String(key.dropLast(".lora_a".count)), .loraA) }
        if key.hasSuffix(".lora_b") { return (String(key.dropLast(".lora_b".count)), .loraB) }
        if key.hasSuffix(".m") {
            guard isDoRA else { throw refused("\(key) requires fine_tune_type dora") }
            return (String(key.dropLast(".m".count)), .doraMagnitude)
        }
        throw refused("\(key) is neither a lora_a, lora_b, nor DoRA magnitude m weight")
    }

    private static func assemblePairs(
        aByPath: [String: MLXArray],
        bByPath: [String: MLXArray],
        mByPath: [String: MLXArray],
        isDoRA: Bool,
        refused: (String) -> BasaltError
    ) throws(BasaltError) -> [String: LoadedPair] {
        let paths = Set(aByPath.keys).union(bByPath.keys).union(mByPath.keys)
        guard !paths.isEmpty else { throw refused("adapter holds no LoRA weights") }
        var pairs: [String: LoadedPair] = [:]
        for path in paths {
            guard let a = aByPath[path], let b = bByPath[path] else {
                throw refused("\(path) has only one of lora_a and lora_b")
            }
            if isDoRA && mByPath[path] == nil {
                throw refused("\(path) has fine_tune_type dora but is missing magnitude m")
            }
            pairs[path] = LoadedPair(a: a, b: b, m: isDoRA ? mByPath[path] : nil)
        }
        return pairs
    }

    private static func composeParameters(
        loaded: [LoadedSource],
        modules: [String],
        linears: [String: Linear]
    ) throws(BasaltError) -> ([String: MLXArray], [String]) {
        var parameters: [String: MLXArray] = [:]
        var relativeKeys = Set<String>()
        for (modIdx, modulePath) in modules.enumerated() {
            guard let linear = linears[modulePath], let relative = PEFTLoRAReader.layerRelative(modulePath) else {
                throw .invalidRequestStructure(details: "super-adapter: \(modulePath) belongs to no linear layer of this model")
            }
            let (outputs, inputs) = linear.shape
            let dtype = PEFTLoRAReader.computeType(of: linear)
            var aBlocks: [MLXArray] = []
            var bBlocks: [MLXArray] = []
            aBlocks.reserveCapacity(loaded.count)
            bBlocks.reserveCapacity(loaded.count)
            for (srcIdx, source) in loaded.enumerated() {
                if let pair = source.pairs[modulePath] {
                    let factors = try resolvedFactors(
                        pair: pair,
                        source: source,
                        linear: linear,
                        seed: UInt64(modIdx * 31 + srcIdx + 1)
                    )
                    aBlocks.append(factors.a.asType(dtype))
                    bBlocks.append(factors.b.asType(dtype))
                } else {
                    aBlocks.append(MLXArray.zeros([inputs, source.rank], dtype: dtype))
                    bBlocks.append(MLXArray.zeros([source.rank, outputs], dtype: dtype))
                }
            }
            let catA = concatenated(aBlocks, axis: 1)
            let catB = concatenated(bBlocks, axis: 0)
            eval(catA, catB)
            parameters["\(modulePath).lora_a"] = catA
            parameters["\(modulePath).lora_b"] = catB
            relativeKeys.insert(relative)
        }
        return (parameters, relativeKeys.sorted())
    }
}
