import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

struct HeterogeneousLoRAContainer: ModelAdapter, Sendable {
    let fineTuneType: LoRAConfiguration.FineTuneType
    let layerRanks: [String: Int]
    let layerScales: [String: Float]
    let tensors: [String: PHMAdapterContainer.SavedTensor]

    func load(into model: any LanguageModel) throws {
        guard model is LoRAModel else {
            throw BasaltError.invalidRequestStructure(details: "the \(type(of: model)) architecture takes no LoRA adapter")
        }
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw BasaltError.invalidRequestStructure(details: "adapter: another adapter is applied; undo it first")
        }
        let linears = Dictionary(
            model.namedModules().compactMap { path, module in
                (module as? Linear).flatMap { MLXInferenceEngine.restorable($0, allowGlobalScale: true) ? (path, $0) : nil }
            },
            uniquingKeysWith: { first, _ in first }
        )
        var replacements: [(String, Module)] = []
        for path in layerRanks.keys.sorted() {
            guard let linear = linears[path],
                  let rank = layerRanks[path],
                  let scale = layerScales[path] else {
                throw BasaltError.invalidRequestStructure(details: "adapter layer \(path) is missing on target model")
            }
            let wrapped: Module = try Self.makeHeterogeneousLayer(linear: linear, rank: rank, scale: scale, fineTuneType: fineTuneType)
            replacements.append((path, wrapped))
        }
        model.freeze()
        PHMAdapterApplicator.updateLeafModules(in: model, updates: replacements)
        MLXInferenceEngine.settle(model)
        let arrays = tensors.mapValues { $0.makeArray() }
        do {
            try model.update(parameters: .unflattened(arrays), verify: [.noUnusedKeys, .shapeMismatch])
            eval(model.trainableParameters().flattened().map(\.1))
        } catch {
            _ = PHMAdapterApplicator.revert(in: model)
            throw error
        }
    }

    func fuse(with model: any LanguageModel) throws {
        try load(into: model)
        _ = PHMAdapterApplicator.fuse(in: model)
    }

    func unload(from model: any LanguageModel) {
        _ = PHMAdapterApplicator.revert(in: model)
    }

    private static func makeHeterogeneousLayer(
        linear: Linear,
        rank: Int,
        scale: Float,
        fineTuneType: LoRAConfiguration.FineTuneType
    ) throws -> Module {
        if let quantized = linear as? QuantizedLinear, quantized.globalScale != nil {
            let (outDims, inDims) = quantized.shape
            let zeroA = MLXArray.zeros([inDims, rank], dtype: .float32)
            let zeroB = MLXArray.zeros([rank, outDims], dtype: .float32)
            let zeroFactors = SpectralPreparedFactors(a: zeroA, b: zeroB)
            return fineTuneType == .dora
                ? try SpectralDoRALinear.wrappedPrepared(linear: quantized, scale: scale, initMethod: .standard, factors: zeroFactors)
                : try SpectralLoRALinear.wrappedPrepared(linear: quantized, scale: scale, initMethod: .standard, factors: zeroFactors)
        }
        return withRandomState(MLXRandom.RandomState(seed: 0)) {
            fineTuneType == .dora
                ? DoRALinear.from(linear: linear, rank: rank, scale: scale)
                : LoRALinear.from(linear: linear, rank: rank, scale: scale)
        }
    }
}

extension PEFTLoRAReader {
    static func adapter(
        at directory: URL,
        for model: Module,
        baseContext: PEFTBaseContext = PEFTBaseContext()
    ) throws(Refused) -> any ModelAdapter {
        let configuration = try loadConfiguration(at: directory)
        let raw = try loadWeights(at: directory)
        if let refusal = configuration.refusal(baseContext: baseContext) {
            throw Refused(reason: refusal)
        }
        if configuration.isAdaLoRA {
            return try adaLoRAContainer(configuration: configuration, raw: raw, for: model)
        }
        if !configuration.hasPatternOverrides {
            return try uniformContainer(configuration: configuration, raw: raw, for: model)
        }
        return try heterogeneousContainer(configuration: configuration, raw: raw, for: model)
    }

    static func adaLoRAContainer(
        configuration: PEFTLoRAConfiguration,
        raw: [String: MLXArray],
        for model: Module
    ) throws(Refused) -> AdaLoRAAdapterContainer {
        guard model is LoRAModel else {
            throw Refused(reason: "the \(type(of: model)) architecture takes no AdaLoRA adapter")
        }
        let linears = restorableLinears(in: model, allowGlobalScale: true)
        var byPath: [String: (a: MLXArray?, b: MLXArray?, e: MLXArray?, ranknum: Float?)] = [:]
        var keys = Set<String>()
        for (key, tensor) in raw {
            guard let parsed = parseWeightKey(key) else {
                throw Refused(reason: "\(key) is not an AdaLoRA tensor")
            }
            guard let path = modulePath(parsed.peftPath, in: linears),
                  let linear = linears[path],
                  let relative = layerRelative(path) else {
                throw Refused(reason: "\(key) belongs to no linear layer of this model")
            }
            keys.insert(relative)
            let dtype = computeType(of: linear)
            var entry = byPath[path] ?? (nil, nil, nil, nil)
            switch parsed.kind {
            case .loraA: entry.a = tensor.transposed().asType(dtype)
            case .loraB: entry.b = tensor.transposed().asType(dtype)
            case .loraE: entry.e = normalizedAdaLoRAE(tensor, dtype: dtype, key: key)
            case .rankNum: entry.ranknum = scalarRankNum(tensor)
            case .doraMagnitude:
                throw Refused(reason: "\(key) is not valid inside ADALORA adapter")
            }
            byPath[path] = entry
        }
        return try buildAdaLoRAContainer(configuration: configuration, byPath: byPath, keys: keys.sorted())
    }

    private static func buildAdaLoRAContainer(
        configuration: PEFTLoRAConfiguration,
        byPath: [String: (a: MLXArray?, b: MLXArray?, e: MLXArray?, ranknum: Float?)],
        keys: [String]
    ) throws(Refused) -> AdaLoRAAdapterContainer {
        guard !byPath.isEmpty else {
            throw Refused(reason: "\(weightsFile) holds no AdaLoRA weights")
        }
        var tensors: [String: PHMAdapterContainer.SavedTensor] = [:]
        var allocatedRanks: [String: Int] = [:]
        var perLayerScales: [String: Float] = [:]
        for (path, entry) in byPath {
            guard let a = entry.a, let b = entry.b, let e = entry.e else {
                throw Refused(reason: "\(path) is missing lora_A, lora_B, or lora_E")
            }
            let r = a.dim(1)
            guard b.dim(0) == r, e.ndim == 1, e.dim(0) == r else {
                throw Refused(reason: "\(path) has mismatched AdaLoRA shapes a=\(a.shape), e=\(e.shape), b=\(b.shape)")
            }
            let effRankNum = max(Float(1), entry.ranknum ?? Float(max(1, r)))
            allocatedRanks[path] = r
            perLayerScales[path] = configuration.alpha / effRankNum
            tensors["\(path).lora_a"] = PHMAdapterContainer.SavedTensor(a)
            tensors["\(path).lora_b"] = PHMAdapterContainer.SavedTensor(b)
            tensors["\(path).lora_e"] = PHMAdapterContainer.SavedTensor(e)
        }
        let initR = max(1, configuration.initRank ?? configuration.rank)
        let targetR = min(initR, max(1, configuration.targetRank ?? configuration.rank))
        var params = AdaLoRAAdapterConfiguration.Parameters(
            initRank: initR,
            targetAverageRank: targetR,
            scale: configuration.alpha / Float(initR),
            keys: keys
        )
        params.allocatedRanks = allocatedRanks
        params.activeRankScaling = false
        params.perLayerScales = perLayerScales
        return AdaLoRAAdapterContainer(
            configuration: AdaLoRAAdapterConfiguration(numLayers: max(1, allocatedRanks.count), adaloraParameters: params),
            tensors: tensors
        )
    }

    private static func heterogeneousContainer(
        configuration: PEFTLoRAConfiguration,
        raw: [String: MLXArray],
        for model: Module
    ) throws(Refused) -> HeterogeneousLoRAContainer {
        guard model is LoRAModel else {
            throw Refused(reason: "the \(type(of: model)) architecture takes no LoRA adapter")
        }
        let linears = restorableLinears(in: model, allowGlobalScale: true)
        let (parameters, _) = try mapped(raw, linears: linears, dora: configuration.dora)
        let paths = Set(parameters.keys.map { $0.split(separator: ".").dropLast().joined(separator: ".") })
        var layerRanks: [String: Int] = [:]
        var layerScales: [String: Float] = [:]
        for path in paths {
            guard let a = parameters["\(path).lora_a"] else { continue }
            let expectedRank = configuration.resolvedRank(for: path)
            let actualRank = a.dim(1)
            guard actualRank == expectedRank else {
                throw Refused(reason: "\(path).lora_a has rank \(actualRank), expected \(expectedRank)")
            }
            layerRanks[path] = actualRank
            layerScales[path] = configuration.resolvedScale(for: path, rank: actualRank)
        }
        return HeterogeneousLoRAContainer(
            fineTuneType: configuration.dora ? .dora : .lora,
            layerRanks: layerRanks,
            layerScales: layerScales,
            tensors: parameters.mapValues { PHMAdapterContainer.SavedTensor($0) }
        )
    }

    static func normalizedAdaLoRAE(_ tensor: MLXArray, dtype: DType, key: String) -> MLXArray {
        let count = tensor.size
        return tensor.reshaped([count]).asType(dtype)
    }

    static func scalarRankNum(_ tensor: MLXArray) -> Float? {
        let f = tensor.asType(.float32)
        eval(f)
        return f.asArray(Float.self).first
    }
}
