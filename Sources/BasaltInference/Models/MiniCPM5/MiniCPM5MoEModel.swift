import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

public final class MiniCPM5MoEModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [MiniCPM5DecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    let scaleEmb: Float

    public init(_ config: MiniCPM5Configuration) {
        self.scaleEmb = config.scaleEmb
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize,
            dimensions: config.hiddenSize
        )
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { idx in
            MiniCPM5DecoderLayer(config, layerIdx: idx)
        }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        cache: [KVCache]? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        var hidden = embedTokens(inputs)
        if scaleEmb != 1.0 {
            hidden = hidden * scaleEmb
        }
        let mask = createAttentionMask(h: hidden, cache: cache?.first)
        for (index, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            hidden = layer(hidden, mask: mask, cache: layerCache, probe: probe)
            if let probe {
                hidden = probe.residual(layer: index, hidden)
            }
        }
        return norm(hidden)
    }
}

public final class MiniCPM5MoEModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel {
    public static let modelType = MiniCPM5Configuration.modelType
    public static let supportedModelTypes = MiniCPM5Configuration.supportedModelTypes

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: MiniCPM5Configuration

    @ModuleInfo(key: "model") public var model: MiniCPM5MoEModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: MiniCPM5Configuration) {
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = Array(repeating: config.numKeyValueHeads, count: config.numHiddenLayers)
        self._model.wrappedValue = MiniCPM5MoEModelInner(config)
        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        }
    }

    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(MiniCPM5Configuration.self, from: data).validated()
        self.init(config)
    }

    public var loraLayers: [Module] {
        model.layers
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    package func forwardWithProbe(
        _ inputs: MLXArray,
        cache: [KVCache]?,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        var out = model(inputs, cache: cache, probe: probe ?? currentBasaltForwardProbe)
        let logitScale = configuration.logitScale
        if logitScale != 1.0 {
            out = out * logitScale
        }
        if let lmHead {
            return lmHead(out)
        }
        return model.embedTokens.asLinear(out)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try (0 ..< configuration.numHiddenLayers).map { _ in
            try makeAttentionKVCache(parameters: parameters)
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = MiniCPM5MoECheckpoint.sanitize(weights, config: configuration)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }
}

enum MiniCPM5MoECheckpoint {
    private static let quantParts = ["weight", "scales", "biases", "global_scale"]
    private static let expertProjections = ["gate_proj", "up_proj", "down_proj"]

    static func sanitize(_ weights: [String: MLXArray], config: MiniCPM5Configuration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            guard !isIgnoredRawKey(rawKey) else { continue }
            let key = canonicalizeKey(rawKey)
            guard !shouldDropCanonical(key, config: config) else { continue }
            out[key] = value
        }
        for layerIdx in 0 ..< config.numHiddenLayers where config.isMoELayer(layerIdx) {
            canonicalizeMoELayer(&out, layerIdx: layerIdx, config: config)
        }
        return out
    }

    private static func isIgnoredRawKey(_ key: String) -> Bool {
        key.contains("rotary_emb.inv_freq")
            || key.hasPrefix("mtp.")
            || key.contains(".mtp.")
            || key.hasPrefix("mtp_")
            || key.contains(".mtp_")
            || key.hasPrefix("vision_tower.")
            || key.contains(".vision_tower.")
            || key.hasPrefix("visual.")
            || key.contains(".visual.")
    }

    private static func canonicalizeKey(_ rawKey: String) -> String {
        var key = rawKey
        if key.hasPrefix("language_model.lm_head.") {
            key = "lm_head." + key.dropFirst("language_model.lm_head.".count)
        } else if key.hasPrefix("language_model.model.") {
            key = "model." + key.dropFirst("language_model.model.".count)
        } else if key.hasPrefix("language_model.") {
            key = "model." + key.dropFirst("language_model.".count)
        } else if !key.hasPrefix("model."), !key.hasPrefix("lm_head.") {
            key = "model." + key
        }
        key = key.replacingOccurrences(of: ".self_attn.q_gate_proj.", with: ".self_attn.q_proj.")
        key = key.replacingOccurrences(of: ".mlp.shared_expert.", with: ".mlp.shared_experts.")
        key = key.replacingOccurrences(of: ".mlp.gate.expert_bias", with: ".mlp.gate.e_score_correction_bias")
        return key.replacingOccurrences(of: ".mlp.e_score_correction_bias", with: ".mlp.gate.e_score_correction_bias")
    }

    private static func shouldDropCanonical(_ key: String, config: MiniCPM5Configuration) -> Bool {
        if config.tieWordEmbeddings && key.hasPrefix("lm_head.") {
            return true
        }
        if (!config.routerExpertBias || config.scoringFunc != "sigmoid")
            && key.hasSuffix(".mlp.gate.e_score_correction_bias")
        {
            return true
        }
        let parts = key.split(separator: ".", maxSplits: 3)
        if parts.count >= 3, parts[0] == "model", parts[1] == "layers",
           let layerIndex = Int(parts[2]), layerIndex >= config.numHiddenLayers
        {
            return true
        }
        return false
    }

    private static func canonicalizeMoELayer(
        _ out: inout [String: MLXArray],
        layerIdx: Int,
        config: MiniCPM5Configuration
    ) {
        let mlpPrefix = "model.layers.\(layerIdx).mlp"
        let expertsPrefix = "\(mlpPrefix).experts"
        let switchPrefix = "\(mlpPrefix).switch_mlp"
        splitFusedExperts(&out, expertsPrefix: expertsPrefix, switchPrefix: switchPrefix)
        moveStackedExperts(&out, expertsPrefix: expertsPrefix, switchPrefix: switchPrefix)
        stackUnmergedExperts(&out, expertsPrefix: expertsPrefix, switchPrefix: switchPrefix, count: config.numExperts)
        if config.scoringFunc == "sigmoid",
           config.routerExpertBias,
           out["\(mlpPrefix).gate.weight"] != nil,
           out["\(mlpPrefix).gate.e_score_correction_bias"] == nil
        {
            out["\(mlpPrefix).gate.e_score_correction_bias"] = MLXArray.zeros([config.numExperts], dtype: .float32)
        }
    }

    private static func splitFusedExperts(
        _ out: inout [String: MLXArray],
        expertsPrefix: String,
        switchPrefix: String
    ) {
        if let bareGateUp = out.removeValue(forKey: "\(expertsPrefix).gate_up_proj") {
            let mid = bareGateUp.dim(-2) / 2
            out["\(switchPrefix).gate_proj.weight"] = bareGateUp[.ellipsis, ..<mid, 0...]
            out["\(switchPrefix).up_proj.weight"] = bareGateUp[.ellipsis, mid..., 0...]
        }
        if let bareDown = out.removeValue(forKey: "\(expertsPrefix).down_proj") {
            out["\(switchPrefix).down_proj.weight"] = bareDown
        }
        for part in quantParts {
            if let gateUp = out.removeValue(forKey: "\(expertsPrefix).gate_up_proj.\(part)") {
                if part == "global_scale" && gateUp.ndim < 3 {
                    out["\(switchPrefix).gate_proj.\(part)"] = gateUp
                    out["\(switchPrefix).up_proj.\(part)"] = gateUp
                } else {
                    let mid = gateUp.dim(-2) / 2
                    out["\(switchPrefix).gate_proj.\(part)"] = gateUp[.ellipsis, ..<mid, 0...]
                    out["\(switchPrefix).up_proj.\(part)"] = gateUp[.ellipsis, mid..., 0...]
                }
            }
            if let down = out.removeValue(forKey: "\(expertsPrefix).down_proj.\(part)") {
                out["\(switchPrefix).down_proj.\(part)"] = down
            }
        }
    }

    private static func moveStackedExperts(
        _ out: inout [String: MLXArray],
        expertsPrefix: String,
        switchPrefix: String
    ) {
        for proj in expertProjections {
            for part in quantParts {
                if let value = out.removeValue(forKey: "\(expertsPrefix).\(proj).\(part)") {
                    out["\(switchPrefix).\(proj).\(part)"] = value
                }
            }
        }
    }

    private static func stackUnmergedExperts(
        _ out: inout [String: MLXArray],
        expertsPrefix: String,
        switchPrefix: String,
        count: Int
    ) {
        guard count > 0 else { return }
        for proj in expertProjections {
            for part in quantParts {
                guard out["\(expertsPrefix).0.\(proj).\(part)"] != nil else { continue }
                let keys = (0 ..< count).map { "\(expertsPrefix).\($0).\(proj).\(part)" }
                guard keys.allSatisfy({ out[$0] != nil }) else { continue }
                let slices = keys.compactMap { out.removeValue(forKey: $0) }
                out["\(switchPrefix).\(proj).\(part)"] = MLX.stacked(slices)
            }
        }
    }
}

extension MLXInferenceEngine {
    static func registerMiniCPM5Aliases() async {
        for type in MiniCPM5MoEModel.supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try MiniCPM5MoEModel(configurationData: data)
            }
            await VLMTypeRegistry.shared.registerModelType(type) { data in
                try MiniCPM5MoEModel(configurationData: data)
            }
        }
    }
}
