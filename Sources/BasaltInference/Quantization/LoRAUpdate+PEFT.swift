import BasaltCore
import Foundation
import MLX
import MLXLMCommon

struct LoRAUpdate {
    struct Pair {
        let a: MLXArray
        let b: MLXArray
        let m: MLXArray?
        let e: MLXArray?
        let moeConfig: MoELoRAConfig?
        let qaGroupSize: Int?
        let ircGamma: MLXArray?
        let scaleOverride: Float?

        init(
            a: MLXArray,
            b: MLXArray,
            m: MLXArray? = nil,
            e: MLXArray? = nil,
            moeConfig: MoELoRAConfig? = nil,
            scaleOverride: Float? = nil
        ) {
            self.a = a
            self.b = b
            self.m = m
            self.e = e
            self.moeConfig = moeConfig
            self.qaGroupSize = nil
            self.ircGamma = nil
            self.scaleOverride = scaleOverride
        }

        init(a: MLXArray, b: MLXArray, qaGroupSize: Int) {
            self.a = a
            self.b = b
            self.m = nil
            self.e = nil
            self.moeConfig = nil
            self.qaGroupSize = qaGroupSize
            self.ircGamma = nil
            self.scaleOverride = nil
        }

        init(a: MLXArray, b: MLXArray, ircGamma: MLXArray?) {
            self.a = a
            self.b = b
            self.m = nil
            self.e = nil
            self.moeConfig = nil
            self.qaGroupSize = nil
            self.ircGamma = ircGamma
            self.scaleOverride = nil
        }
    }

    let scale: Float
    let pairs: [String: Pair]
    let extras: [String: MLXArray]
    let denseDeltas: [String: MLXArray]
    let ia3Vectors: [String: (scale: MLXArray, axis: IA3Axis)]

    init(
        scale: Float,
        pairs: [String: Pair],
        extras: [String: MLXArray] = [:],
        denseDeltas: [String: MLXArray] = [:],
        ia3Vectors: [String: (scale: MLXArray, axis: IA3Axis)] = [:]
    ) {
        self.scale = scale
        self.pairs = pairs
        self.extras = extras
        self.denseDeltas = denseDeltas
        self.ia3Vectors = ia3Vectors
    }

    init(
        directory: URL,
        keys: [String: URL],
        baseContext: PEFTBaseContext = PEFTBaseContext(),
        moeFuseMean: Bool = false
    ) throws {
        if PEFTLoRAReader.isPEFT(directory) {
            self = try LoRAUpdate(peftDirectory: directory, keys: keys, baseContext: baseContext)
            return
        }
        let configURL = directory.appending(component: "adapter_config.json")
        let configData = try Data(contentsOf: configURL)
        let fineTuneType = MLXInferenceEngine.probeFineTuneType(directory)
        try Self.checkMergeableFineTuneType(fineTuneType, directory: directory)
        switch fineTuneType {
        case "full_rank":
            self = try LoRAUpdate(fullRankData: configData, directory: directory, keys: keys)
        case "ia3":
            self = try LoRAUpdate(ia3Data: configData, directory: directory, keys: keys)
        case "adalora":
            self = try LoRAUpdate(adaLoRAData: configData, directory: directory, keys: keys)
        case "qalora":
            self = try LoRAUpdate(qaLoRAData: configData, directory: directory, keys: keys)
        case "ir_qlora":
            self = try LoRAUpdate(irQLoRAData: configData, directory: directory, keys: keys)
        case "moe_lora":
            guard moeFuseMean else {
                throw WeightConverter.Failure.refused(
                    "adapter '\(directory.lastPathComponent)' is a dynamic token-routed MoE-LoRA adapter and cannot be statically folded without collapsing routing; pass --moe-fuse-mean (or moe_fuse_mean: true) to fold the uniform mean expert delta"
                )
            }
            self = try LoRAUpdate(moeLoRAData: configData, directory: directory, keys: keys)
        default:
            self = try LoRAUpdate(mlxLoRAData: configData, directory: directory, keys: keys, baseContext: baseContext)
        }
    }

    private init(mlxLoRAData: Data, directory: URL, keys: [String: URL], baseContext: PEFTBaseContext) throws {
        let configuration = try JSONDecoder().decode(LoRAConfiguration.self, from: mlxLoRAData)
        let jsonObject = (try? JSONSerialization.jsonObject(with: mlxLoRAData)) as? [String: Any]
        if let refusal = baseContext.basaltSpectralResidualRefusal(in: jsonObject) {
            throw WeightConverter.Failure.malformed(refusal)
        }
        let perLayerScales = jsonObject?["per_layer_scales"] as? [String: Double]
        let arrays = try loadArrays(url: directory.appending(component: "adapters.safetensors"))
        let isDoRA = configuration.fineTuneType == .dora
        var pairs: [String: Pair] = [:]
        for (key, a) in arrays where key.hasSuffix(".lora_a") {
            let base = String(key.dropLast(".lora_a".count))
            guard let b = arrays[base + ".lora_b"], let sourceBase = Self.matchedWeightBase(base, in: keys) else {
                throw WeightConverter.Failure.malformed("adapter layer \(base) has no lora_b or is not in the model")
            }
            let mag = try Self.resolveMagnitude(in: arrays, base: base, isDoRA: isDoRA)
            let overrideScale = (perLayerScales?[base] ?? perLayerScales?[sourceBase]).map(Float.init)
            pairs[sourceBase] = Pair(a: a, b: b, m: mag, scaleOverride: overrideScale)
        }
        guard !pairs.isEmpty else { throw WeightConverter.Failure.malformed("\(directory.path) holds no lora_a/lora_b pairs") }
        if let orphanM = arrays.keys.first(where: { $0.hasSuffix(".m") && arrays[String($0.dropLast(2)) + ".lora_a"] == nil }) {
            throw WeightConverter.Failure.malformed("adapter layer \(orphanM) has magnitude m without matching lora_a/lora_b")
        }
        self.scale = configuration.loraParameters.scale
        self.pairs = pairs
        self.extras = try Self.loadLongLoRAExtras(in: directory, modelKeys: keys)
        self.denseDeltas = [:]
        self.ia3Vectors = [:]
    }

    private static func resolveMagnitude(in arrays: [String: MLXArray], base: String, isDoRA: Bool) throws -> MLXArray? {
        if isDoRA {
            guard let rawM = arrays[base + ".m"], let normM = PEFTLoRAReader.normalizedMagnitude(rawM) else {
                throw WeightConverter.Failure.malformed("DoRA adapter layer \(base) has missing or invalid magnitude m")
            }
            return normM
        }
        guard arrays[base + ".m"] == nil else {
            throw WeightConverter.Failure.malformed("adapter layer \(base) has magnitude m without fine_tune_type dora")
        }
        return nil
    }

    private init(adaLoRAData: Data, directory: URL, keys: [String: URL]) throws {
        let configuration = try JSONDecoder().decode(AdaLoRAAdapterConfiguration.self, from: adaLoRAData)
        let arrays = try loadArrays(url: directory.appending(component: "adapters.safetensors"))
        let params = configuration.adaloraParameters
        var pairs: [String: Pair] = [:]
        for (key, a) in arrays where key.hasSuffix(".lora_a") {
            let base = String(key.dropLast(".lora_a".count))
            guard let b = arrays[base + ".lora_b"], let e = arrays[base + ".lora_e"],
                  let sourceBase = Self.matchedWeightBase(base, in: keys) else {
                throw WeightConverter.Failure.malformed("AdaLoRA layer \(base) is missing lora_b, lora_e, or matching base weight")
            }
            let explicitScale = params.perLayerScales?[base] ?? params.perLayerScales?[sourceBase]
            let rankVal = params.allocatedRanks?[base] ?? params.allocatedRanks?[sourceBase] ?? e.dim(0)
            let layerScale: Float? = explicitScale
                ?? (params.activeRankScaling == true ? params.scale * Float(params.initRank) / Float(max(rankVal, 1)) : nil)
            pairs[sourceBase] = Pair(a: a, b: b, e: e, scaleOverride: layerScale)
        }
        guard !pairs.isEmpty else { throw WeightConverter.Failure.malformed("\(directory.path) holds no AdaLoRA weights") }
        self.scale = params.scale
        self.pairs = pairs
        self.extras = try Self.loadLongLoRAExtras(in: directory, modelKeys: keys)
        self.denseDeltas = [:]
        self.ia3Vectors = [:]
    }

    private init(moeLoRAData: Data, directory: URL, keys: [String: URL]) throws {
        let configuration = try JSONDecoder().decode(MoELoRAConfiguration.self, from: moeLoRAData)
        let cfg = configuration.moeParameters
        try cfg.validate(prefix: "moe_lora")
        let arrays = try loadArrays(url: directory.appending(component: "adapters.safetensors"))
        let expectedARows = cfg.sharedA ? 1 : cfg.numExperts
        var pairs: [String: Pair] = [:]
        for (key, b) in arrays where key.hasSuffix(".moe_b") {
            let base = String(key.dropLast(".moe_b".count))
            guard let a = arrays[base + ".moe_a"], let sourceBase = Self.matchedWeightBase(base, in: keys) else {
                throw WeightConverter.Failure.malformed("MoE-LoRA layer \(base) is missing moe_a or matching base weight")
            }
            guard a.ndim == 3, b.ndim == 3, a.dim(0) == expectedARows, b.dim(0) == cfg.numExperts, a.dim(2) == b.dim(1) else {
                throw WeightConverter.Failure.malformed("MoE-LoRA \(base): incompatible moe_a \(a.shape) and moe_b \(b.shape)")
            }
            pairs[sourceBase] = Pair(a: a, b: b, moeConfig: cfg)
        }
        for key in arrays.keys where key.hasSuffix(".moe_a") {
            let base = String(key.dropLast(".moe_a".count))
            guard arrays[base + ".moe_b"] != nil else {
                throw WeightConverter.Failure.malformed("MoE-LoRA layer \(base) has moe_a without matching moe_b")
            }
        }
        guard !pairs.isEmpty else { throw WeightConverter.Failure.malformed("\(directory.path) holds no MoE-LoRA weights") }
        self.scale = 1.0
        self.pairs = pairs
        self.extras = try Self.loadLongLoRAExtras(in: directory, modelKeys: keys)
        self.denseDeltas = [:]
        self.ia3Vectors = [:]
    }
}

extension LoRAUpdate {
    private init(fullRankData: Data, directory: URL, keys: [String: URL]) throws {
        let config = try JSONDecoder().decode(FullRankAdapterConfig.self, from: fullRankData)
        guard config.fineTuneType == "full_rank" else {
            throw WeightConverter.Failure.malformed("\(directory.path): expected fine_tune_type 'full_rank'")
        }
        let raw = try loadArrays(url: directory.appending(component: FullRankDeltaAdapterContainer.deltasFile))
        guard !raw.isEmpty else {
            throw WeightConverter.Failure.malformed("\(directory.path) holds empty \(FullRankDeltaAdapterContainer.deltasFile)")
        }
        var resolved: [String: MLXArray] = [:]
        for name in raw.keys.sorted() {
            guard let sourceName = Self.matchedKey(name, in: keys), let tensor = raw[name] else {
                throw WeightConverter.Failure.malformed("full_rank delta '\(name)' does not exist in source model")
            }
            resolved[sourceName] = tensor
        }
        self.scale = 1.0
        self.pairs = [:]
        self.extras = [:]
        self.denseDeltas = resolved
        self.ia3Vectors = [:]
    }
}

extension LoRAUpdate {
    static func merged(_ weight: MLXArray, _ pair: Pair, scale: Float, layer: String) throws -> MLXArray {
        let effectiveScale = pair.scaleOverride ?? scale
        if let moeConfig = pair.moeConfig {
            let denseDelta = MoELoRAMath.materializeMeanDelta(loraA: pair.a, loraB: pair.b, config: moeConfig)
            guard denseDelta.shape == weight.shape else {
                throw WeightConverter.Failure.malformed("adapter \(layer): update \(denseDelta.shape) does not fit weight \(weight.shape)")
            }
            return (weight.asType(.float32) + MLXArray(effectiveScale) * denseDelta.asType(.float32)).asType(weight.dtype)
        }
        let a = pair.a.asType(.float32)
        let b = pair.b.asType(.float32)
        let delta = try resolveLoRADelta(weight: weight, a: a, b: b, pair: pair, layer: layer)
        var adapted = weight.asType(.float32) + effectiveScale * delta
        if let ircGamma = pair.ircGamma {
            guard weight.ndim == 2, ircGamma.ndim == 1, ircGamma.dim(0) == weight.dim(1) else {
                throw WeightConverter.Failure.malformed("IR-QLoRA \(layer): irc_gamma \(ircGamma.shape) does not fit weight \(weight.shape)")
            }
            adapted = adapted + IRQLoRAMath.ircDenseMatrix(
                inputDim: weight.dim(1), outputDim: weight.dim(0), gamma: ircGamma
            )
        }
        guard let m = pair.m else {
            return adapted.asType(weight.dtype)
        }
        let m32 = m.asType(.float32)
        guard adapted.ndim == 2, m32.ndim == 1, m32.dim(0) == adapted.dim(0) else {
            throw WeightConverter.Failure.malformed("DoRA \(layer): magnitude \(m32.shape) does not fit weight \(adapted.shape)")
        }
        let denom = MLX.maximum(MLXLinalg.norm(adapted, axis: 1), MLXArray(Float(1e-8)))
        return (adapted * (m32 / denom).reshaped([-1, 1])).asType(weight.dtype)
    }

    private static func resolveLoRADelta(
        weight: MLXArray, a: MLXArray, b: MLXArray, pair: Pair, layer: String
    ) throws -> MLXArray {
        if let e = pair.e {
            let e32 = e.asType(.float32)
            guard weight.ndim == 2, a.ndim == 2, b.ndim == 2, e32.ndim == 1,
                  a.dim(0) == weight.dim(1), b.dim(1) == weight.dim(0), a.dim(1) == e32.dim(0), b.dim(0) == e32.dim(0) else {
                throw WeightConverter.Failure.malformed("AdaLoRA \(layer): incompatible triplet shapes \(a.shape), \(e32.shape), \(b.shape) for \(weight.shape)")
            }
            return matmul(a * e32.reshaped([1, -1]), b).T
        }
        if let qaGroupSize = pair.qaGroupSize {
            let delta = qaLoRADelta(a: a, b: b, qaGroupSize: qaGroupSize)
            guard delta.shape == weight.shape else {
                throw WeightConverter.Failure.malformed("QA-LoRA \(layer): update \(delta.shape) does not fit weight \(weight.shape)")
            }
            return delta
        }
        if weight.ndim == 3, a.ndim == 3, b.ndim == 3, a.dim(0) == weight.dim(0), b.dim(0) == weight.dim(0) {
            if a.dim(1) == weight.dim(2), b.dim(2) == weight.dim(1), a.dim(2) == b.dim(1) {
                return matmul(a, b).swappedAxes(-1, -2)
            }
            if b.dim(1) == weight.dim(1), a.dim(2) == weight.dim(2), b.dim(2) == a.dim(1) {
                return matmul(b, a)
            }
        }
        if weight.ndim == 2, a.ndim == 2, b.ndim == 2, a.dim(0) == weight.dim(1), b.dim(1) == weight.dim(0), a.dim(1) == b.dim(0) {
            return matmul(a, b).T
        }
        throw WeightConverter.Failure.malformed("adapter \(layer): incompatible factor shapes \(a.shape), \(b.shape) for \(weight.shape)")
    }
}

extension LoRAUpdate {
    init(peftDirectory directory: URL, keys: [String: URL], baseContext: PEFTBaseContext = PEFTBaseContext()) throws {
        let configuration = try Self.loadPEFTConfig(at: directory)
        if let refusal = configuration.refusal(baseContext: baseContext) {
            throw WeightConverter.Failure.malformed(refusal)
        }
        let raw = try Self.loadPEFTWeights(at: directory)
        let resolved = try Self.collectPEFTPairs(raw: raw, config: configuration, keys: keys, directory: directory)
        self.scale = configuration.scale
        self.pairs = resolved
        self.extras = try Self.loadLongLoRAExtras(in: directory, modelKeys: keys)
        self.denseDeltas = [:]
        self.ia3Vectors = [:]
    }

    private static func loadPEFTConfig(at directory: URL) throws -> PEFTLoRAConfiguration {
        let configURL = directory.appending(component: "adapter_config.json")
        do {
            return try JSONDecoder().decode(PEFTLoRAConfiguration.self, from: Data(contentsOf: configURL))
        } catch {
            throw WeightConverter.Failure.malformed("adapter_config.json is not a PEFT LoRA config: \(error.localizedDescription)")
        }
    }

    private static func loadPEFTWeights(at directory: URL) throws -> [String: MLXArray] {
        do {
            return try loadArrays(url: directory.appending(component: PEFTLoRAReader.weightsFile))
        } catch {
            throw WeightConverter.Failure.malformed("\(PEFTLoRAReader.weightsFile) is unreadable: \(error.localizedDescription)")
        }
    }

    private static func collectPEFTPairs(
        raw: [String: MLXArray],
        config: PEFTLoRAConfiguration,
        keys: [String: URL],
        directory: URL
    ) throws -> [String: Pair] {
        var collected = PEFTCollectedTensors()
        for (key, tensor) in raw {
            guard let parsed = PEFTLoRAReader.parseWeightKey(key) else {
                throw WeightConverter.Failure.malformed("\(key) is not a recognized PEFT adapter tensor")
            }
            if parsed.kind == .doraMagnitude && !config.dora {
                throw WeightConverter.Failure.malformed("\(key) requires use_dora: true")
            }
            guard let matched = matchedWeightBase(parsed.peftPath, in: keys) else {
                throw WeightConverter.Failure.malformed("\(key) belongs to no linear weight in the source model")
            }
            switch parsed.kind {
            case .loraA: collected.a[matched] = tensor.transposed()
            case .loraB: collected.b[matched] = tensor.transposed()
            case .loraE: collected.e[matched] = PEFTLoRAReader.normalizedAdaLoRAE(tensor, dtype: .float32, key: key)
            case .rankNum: collected.rankNum[matched] = PEFTLoRAReader.scalarRankNum(tensor)
            case .doraMagnitude:
                guard let normalized = PEFTLoRAReader.normalizedMagnitude(tensor) else {
                    throw WeightConverter.Failure.malformed("PEFT DoRA magnitude \(key) has unsupported shape \(tensor.shape)")
                }
                collected.m[matched] = normalized
            }
        }
        return try buildPEFTPairs(layers: collected, config: config, directory: directory)
    }

    private struct PEFTCollectedTensors {
        var a: [String: MLXArray] = [:]
        var b: [String: MLXArray] = [:]
        var e: [String: MLXArray] = [:]
        var rankNum: [String: Float] = [:]
        var m: [String: MLXArray] = [:]
    }

    private static func buildPEFTPairs(
        layers: PEFTCollectedTensors,
        config: PEFTLoRAConfiguration,
        directory: URL
    ) throws -> [String: Pair] {
        let allLayers = Set(layers.a.keys).union(layers.b.keys).union(layers.m.keys).union(layers.e.keys)
        guard !allLayers.isEmpty else {
            throw WeightConverter.Failure.malformed("\(directory.path) holds no PEFT lora_A/lora_B pairs")
        }
        var resolved: [String: Pair] = [:]
        for layer in allLayers {
            guard let a = layers.a[layer], let b = layers.b[layer] else {
                throw WeightConverter.Failure.malformed("PEFT adapter layer \(layer) has only one of lora_A and lora_B")
            }
            if config.isAdaLoRA {
                guard let e = layers.e[layer] else {
                    throw WeightConverter.Failure.malformed("PEFT AdaLoRA layer \(layer) is missing lora_E")
                }
                let effRank = max(Float(1), layers.rankNum[layer] ?? Float(max(1, e.dim(0))))
                resolved[layer] = Pair(a: a, b: b, e: e, scaleOverride: config.alpha / effRank)
            } else {
                if config.dora && layers.m[layer] == nil {
                    throw WeightConverter.Failure.malformed("PEFT DoRA layer \(layer) is missing lora_magnitude_vector")
                }
                if config.hasPatternOverrides {
                    let expectedRank = config.resolvedRank(for: layer)
                    guard a.dim(1) == expectedRank else {
                        throw WeightConverter.Failure.malformed(
                            "PEFT adapter layer \(layer) has rank \(a.dim(1)), expected \(expectedRank) from rank_pattern"
                        )
                    }
                }
                let layerScale = config.hasPatternOverrides ? config.resolvedScale(for: layer, rank: a.dim(1)) : nil
                resolved[layer] = Pair(a: a, b: b, m: config.dora ? layers.m[layer] : nil, scaleOverride: layerScale)
            }
        }
        return resolved
    }

    static func matchedKey(_ key: String, in keys: [String: URL]) -> String? {
        PEFTLoRAReader.prefixRewrites.lazy.compactMap { rewrite -> String? in
            guard key.hasPrefix(rewrite.from) else { return nil }
            let candidate = rewrite.to + key.dropFirst(rewrite.from.count)
            return keys[candidate] == nil ? nil : candidate
        }.first
    }

    static func matchedWeightBase(_ peftPath: String, in keys: [String: URL]) -> String? {
        matchedKey(peftPath + ".weight", in: keys).map { String($0.dropLast(".weight".count)) }
    }
}
