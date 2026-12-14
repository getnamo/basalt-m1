import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

public protocol AdaLoRAAdapterLayer: ParameterEfficientLayer {
    var initRank: Int { get }
    var referenceRank: Int { get }
    var activeRank: Int { get }
    var activeRankScaling: Bool { get }
    var effectiveAdapterScale: Float { get }
    var rankMask: MLXArray { get set }
    var loraA: MLXArray { get }
    var loraB: MLXArray { get }
    var loraE: MLXArray { get }
    func setActiveRank(_ rank: Int)
    func updateMask(_ mask: [Int])
}

public extension AdaLoRAAdapterLayer {
    func updateMask(_ mask: [Int]) {
        guard mask.count == initRank else { return }
        let array = MLXArray(mask.map(Float.init), [initRank])
        rankMask = array
        setActiveRank(mask.filter { $0 == 1 }.count)
        let masked = (loraE * array).asType(loraE.dtype)
        _ = try? update(parameters: ModuleParameters.unflattened(["lora_e": masked]), verify: [.noUnusedKeys, .shapeMismatch])
    }
}

public enum AdaLoRAMath {
    public static let trainableKeys: Set<String> = ["lora_a", "lora_b", "lora_e"]
    public static let defaultOrthRegWeight: Float = 0.05

    public static func validate(rank: Int, scale: Float) throws(BasaltError) {
        guard AdapterMethod.allowedRanks.contains(rank) else {
            throw .invalidRequestStructure(details: "adalora: rank must be in \(AdapterMethod.allowedRanks)")
        }
        guard scale.isFinite else {
            throw .invalidRequestStructure(details: "adalora: scale must be finite")
        }
    }

    public static func initialTriplets(
        inputDims: Int,
        outputDims: Int,
        rank: Int,
        skipRandomInit: Bool = false
    ) -> (a: MLXArray, b: MLXArray, e: MLXArray) {
        let zerosE = MLXArray.zeros([rank], dtype: .float32)
        if skipRandomInit {
            return (
                MLXArray.zeros([inputDims, rank], dtype: .float32),
                MLXArray.zeros([rank, outputDims], dtype: .float32),
                zerosE
            )
        }
        let a: MLXArray
        if inputDims >= rank {
            let (q, _) = MLXLinalg.qr(MLXRandom.normal([inputDims, rank], dtype: .float32), stream: .cpu)
            a = q
        } else {
            a = MLXRandom.normal([inputDims, rank], dtype: .float32) * (Float(1.0) / Float(inputDims).squareRoot())
        }
        let b: MLXArray
        if outputDims >= rank {
            let (q, _) = MLXLinalg.qr(MLXRandom.normal([outputDims, rank], dtype: .float32), stream: .cpu)
            b = q.transposed(1, 0)
        } else {
            b = MLXRandom.normal([rank, outputDims], dtype: .float32) * (Float(1.0) / Float(outputDims).squareRoot())
        }
        eval(a, b, zerosE)
        return (a, b, zerosE)
    }

    public static func forward(
        _ x: MLXArray,
        loraA: MLXArray,
        loraB: MLXArray,
        loraE: MLXArray,
        rankMask: MLXArray
    ) -> MLXArray {
        let xTyped = x.asType(loraA.dtype)
        let effE = (loraE * rankMask).asType(loraA.dtype)
        let latent = matmul(xTyped, loraA) * effE
        return matmul(latent, loraB)
    }

    public static func materializeDelta(
        loraA: MLXArray,
        loraB: MLXArray,
        loraE: MLXArray,
        rankMask: MLXArray
    ) -> MLXArray {
        let effE = (loraE * rankMask).asType(.float32)
        let scaledA = loraA.asType(.float32) * effE.reshaped([1, -1])
        return matmul(scaledA, loraB.asType(.float32)).T
    }

    public static func orthogonalityLoss(in model: Module) -> MLXArray {
        var terms: [MLXArray] = []
        for (_, module) in model.namedModules() {
            guard let layer = module as? any AdaLoRAAdapterLayer else { continue }
            let r = layer.initRank
            let mask = layer.rankMask.asType(.float32)
            let active = maximum(mask.sum(), MLXArray(Float(1)))
            let eyeMask = MLXArray.eye(r, dtype: .float32) * mask
            let a = layer.loraA.asType(.float32)
            let b = layer.loraB.asType(.float32)
            if a.dim(0) >= r {
                let aEff = a * mask.reshaped([1, r])
                terms.append(square(matmul(aEff.T, aEff) - eyeMask).sum() / active)
            }
            if b.dim(1) >= r {
                let bEff = b * mask.reshaped([r, 1])
                terms.append(square(matmul(bEff, bEff.T) - eyeMask).sum() / active)
            }
        }
        guard !terms.isEmpty else { return MLXArray(Float(0)) }
        return stacked(terms).mean()
    }

    public static func gradientSensitivities(
        in model: Module,
        gradients: ModuleParameters
    ) -> [String: MLXArray] {
        let flatGrads = Dictionary(gradients.flattened(), uniquingKeysWith: { first, _ in first })
        var scores: [String: MLXArray] = [:]
        for (path, module) in model.namedModules() {
            guard let layer = module as? any AdaLoRAAdapterLayer,
                  let gA = flatGrads["\(path).lora_a"],
                  let gB = flatGrads["\(path).lora_b"],
                  let gE = flatGrads["\(path).lora_e"] else {
                continue
            }
            let sA = MLX.abs(stopGradient(layer.loraA).asType(.float32) * stopGradient(gA).asType(.float32)).mean(axis: 0)
            let sB = MLX.abs(stopGradient(layer.loraB).asType(.float32) * stopGradient(gB).asType(.float32)).mean(axis: 1)
            let sE = MLX.abs(stopGradient(layer.loraE).asType(.float32) * stopGradient(gE).asType(.float32))
            scores[path] = (sA + sE + sB) * layer.rankMask.asType(.float32)
        }
        return scores
    }

    public static func evaluateSensitivities(_ raw: [String: MLXArray]) -> [String: [Float]] {
        let sorted = raw.sorted { $0.key < $1.key }
        guard !sorted.isEmpty else { return [:] }
        let stackedScores = stacked(sorted.map(\.value))
        eval(stackedScores)
        let flat = stackedScores.asArray(Float.self)
        let rank = stackedScores.dim(1)
        var result: [String: [Float]] = [:]
        result.reserveCapacity(sorted.count)
        for (index, entry) in sorted.enumerated() {
            let start = index * rank
            result[entry.key] = Array(flat[start ..< (start + rank)])
        }
        return result
    }

    public static func applyMasks(_ masks: [String: [Int]], to model: Module) {
        var updated: [MLXArray] = []
        for (path, module) in model.namedModules() {
            guard let layer = module as? any AdaLoRAAdapterLayer, let mask = masks[path] else { continue }
            layer.updateMask(mask)
            updated.append(layer.rankMask)
            updated.append(layer.loraE)
        }
        if !updated.isEmpty { eval(updated) }
    }

    public static func modulePaths(in model: Module) -> [String] {
        model.namedModules()
            .filter { $0.1 is any AdaLoRAAdapterLayer }
            .map(\.0)
            .sorted()
    }

    public static func compactedParameters(
        from model: Module
    ) -> (parameters: [String: MLXArray], allocatedRanks: [String: Int]) {
        var params: [String: MLXArray] = [:]
        var ranks: [String: Int] = [:]
        for (path, module) in model.namedModules() {
            guard let layer = module as? any AdaLoRAAdapterLayer else { continue }
            eval(layer.rankMask)
            let maskValues = layer.rankMask.asArray(Float.self)
            let activeIndices = maskValues.indices.filter { maskValues[$0] > 0.5 }
            let kept = activeIndices.isEmpty ? [0] : activeIndices
            let idx = MLXArray(kept.map(Int32.init))
            let aSlice = take(layer.loraA, idx, axis: 1)
            let bSlice = take(layer.loraB, idx, axis: 0)
            let eSlice = take(layer.loraE, idx, axis: 0)
            params["\(path).lora_a"] = aSlice
            params["\(path).lora_b"] = bSlice
            params["\(path).lora_e"] = eSlice
            ranks[path] = kept.count
        }
        eval(Array(params.values))
        return (params, ranks)
    }
}

extension AdaLoRAMath {
    static func initializeScheduleIfNeeded(
        _ state: inout AdapterState,
        method: AdapterMethod,
        scheduleOverride: AdaLoRARankScheduleConfig?,
        totalSteps: Int,
        modulePaths: [String]
    ) throws(BasaltError) {
        guard state.adaLoRA == nil, case .adalora(let initRank, let targetAvg, _) = method else { return }
        let config = scheduleOverride ?? AdaLoRARankScheduler.defaultConfig(
            initRank: initRank,
            targetAverageRank: targetAvg,
            totalSteps: totalSteps
        )
        state.adaLoRA = try AdaLoRAScheduleState(
            modulePaths: modulePaths,
            config: config,
            totalSteps: totalSteps
        )
    }

    static func advanceScheduleWithScoresIfNeeded(
        _ state: inout AdapterState,
        completedStep: Int,
        scores: [String: [Float]]
    ) throws(BasaltError) {
        guard state.adaLoRA != nil else { return }
        if try state.adaLoRA!.stepWithAggregatedScores(completedStep: completedStep, scores: scores) {
            maskStateWeights(&state.weights, masks: state.adaLoRA!.activeMasks)
        }
    }

    static func advanceScheduleIfNeeded(
        _ state: inout AdapterState,
        completedStep: Int,
        sensitivities: [String: [Float]]
    ) throws(BasaltError) {
        guard state.adaLoRA != nil else { return }
        if try state.adaLoRA!.step(completedStep: completedStep, sensitivities: sensitivities) {
            maskStateWeights(&state.weights, masks: state.adaLoRA!.activeMasks)
        }
    }

    private static func maskStateWeights(_ weights: inout [(String, MLXArray)], masks: [String: [Int]]) {
        var changed: [MLXArray] = []
        for index in weights.indices {
            let key = weights[index].0
            guard key.hasSuffix(".lora_e") else { continue }
            let path = String(key.dropLast(".lora_e".count))
            guard let mask = masks[path], weights[index].1.dim(0) == mask.count else { continue }
            let masked = weights[index].1 * MLXArray(mask.map(Float.init), [mask.count]).asType(weights[index].1.dtype)
            weights[index].1 = masked
            changed.append(masked)
        }
        if !changed.isEmpty { eval(changed) }
    }
}

public struct AdaLoRAAdapterConfiguration: Sendable, Codable, Equatable {
    public struct Parameters: Sendable, Codable, Equatable {
        public var initRank: Int
        public var targetAverageRank: Int
        public var scale: Float
        public var allocatedRanks: [String: Int]?
        public var activeRankScaling: Bool?
        public var perLayerScales: [String: Float]?
        public var orthRegWeight: Float?
        public var layers: [Int]?
        public var keys: [String]?

        enum CodingKeys: String, CodingKey {
            case initRank = "init_rank"
            case targetAverageRank = "target_average_rank"
            case scale
            case allocatedRanks = "allocated_ranks"
            case activeRankScaling = "active_rank_scaling"
            case perLayerScales = "per_layer_scales"
            case orthRegWeight = "orth_reg_weight"
            case layers
            case keys
        }

        public init(
            initRank: Int,
            targetAverageRank: Int,
            scale: Float = 10.0,
            layers: [Int]? = nil,
            keys: [String]? = nil
        ) {
            self.initRank = initRank
            self.targetAverageRank = targetAverageRank
            self.scale = scale
            self.allocatedRanks = nil
            self.activeRankScaling = nil
            self.perLayerScales = nil
            self.orthRegWeight = nil
            self.layers = layers
            self.keys = keys
        }
    }

    public var fineTuneType: String
    public var numLayers: Int
    public var adaloraParameters: Parameters

    enum CodingKeys: String, CodingKey {
        case fineTuneType = "fine_tune_type"
        case numLayers = "num_layers"
        case adaloraParameters = "adalora_parameters"
    }

    public init(numLayers: Int, adaloraParameters: Parameters) {
        self.fineTuneType = "adalora"
        self.numLayers = numLayers
        self.adaloraParameters = adaloraParameters
    }

    public var spec: AdapterSpec {
        AdapterSpec(
            method: .adalora(
                initRank: adaloraParameters.initRank,
                targetAverageRank: adaloraParameters.targetAverageRank,
                scale: adaloraParameters.scale
            ),
            layers: adaloraParameters.layers,
            targetSuffixes: adaloraParameters.keys
        )
    }
}

public struct AdaLoRAAdapterContainer: ModelAdapter, Sendable, Equatable {
    public typealias SavedTensor = PHMAdapterContainer.SavedTensor

    public let configuration: AdaLoRAAdapterConfiguration
    public let tensors: [String: SavedTensor]

    public init(configuration: AdaLoRAAdapterConfiguration, tensors: [String: SavedTensor]) {
        self.configuration = configuration
        self.tensors = tensors
    }

    public static func from(directory: URL) throws -> AdaLoRAAdapterContainer {
        let configURL = directory.appending(component: "adapter_config.json")
        let data = try Data(contentsOf: configURL)
        let config = try JSONDecoder().decode(AdaLoRAAdapterConfiguration.self, from: data)
        guard config.fineTuneType == "adalora" else {
            throw ModelAdapterError.unsupportedAdapterType(config.fineTuneType)
        }
        let weightsURL = directory.appending(component: "adapters.safetensors")
        let arrays = try MLX.loadArrays(url: weightsURL)
        eval(Array(arrays.values))
        return AdaLoRAAdapterContainer(configuration: config, tensors: arrays.mapValues { SavedTensor($0) })
    }

    public static func save(configuration: AdaLoRAAdapterConfiguration, model: Module, to directory: URL) throws {
        var resolved = configuration
        let (compacted, ranks) = AdaLoRAMath.compactedParameters(from: model)
        resolved.adaloraParameters.allocatedRanks = ranks
        let usesActiveScaling = model.namedModules().contains { ($0.1 as? any AdaLoRAAdapterLayer)?.activeRankScaling == true }
        if resolved.adaloraParameters.activeRankScaling == nil, usesActiveScaling {
            resolved.adaloraParameters.activeRankScaling = true
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(resolved).write(to: directory.appending(component: "adapter_config.json"))
        try MLX.save(arrays: compacted, url: directory.appending(component: "adapters.safetensors"))
    }

    public func load(into model: any LanguageModel) throws {
        let params = configuration.adaloraParameters
        let scales = resolvedLayerScales(params: params)
        let layout = PHMAdapterApplicator.AdaLoRAApplyLayout(
            allocatedRanks: params.allocatedRanks,
            perLayerScales: scales,
            activeRankScaling: false,
            referenceRank: params.initRank,
            skipRandomInit: true
        )
        _ = try PHMAdapterApplicator.applyAdaLoRA(
            to: model,
            spec: configuration.spec,
            layout: layout,
            targetSuffixes: params.keys
        )
        let expected = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
        let actual = tensors.mapValues(\.shape)
        guard expected.count == actual.count, expected.allSatisfy({ actual[$0.key] == $0.value }) else {
            _ = PHMAdapterApplicator.revert(in: model)
            throw BasaltError.invalidRequestStructure(details: "adalora adapter weights do not match target model shapes")
        }
        do {
            let arrays = tensors.mapValues { $0.makeArray() }
            try model.update(parameters: .unflattened(arrays), verify: [.noUnusedKeys, .shapeMismatch])
            eval(model.trainableParameters().flattened().map(\.1))
        } catch {
            _ = PHMAdapterApplicator.revert(in: model)
            throw error
        }
    }

    private func resolvedLayerScales(params: AdaLoRAAdapterConfiguration.Parameters) -> [String: Float]? {
        if let explicit = params.perLayerScales { return explicit }
        guard params.activeRankScaling == true, let ranks = params.allocatedRanks else { return nil }
        return ranks.mapValues { rank in
            params.scale * Float(params.initRank) / Float(max(rank, 1))
        }
    }

    public func fuse(with model: any LanguageModel) throws {
        try load(into: model)
        _ = PHMAdapterApplicator.fuse(in: model)
    }

    public func unload(from model: any LanguageModel) {
        _ = PHMAdapterApplicator.revert(in: model)
    }
}
