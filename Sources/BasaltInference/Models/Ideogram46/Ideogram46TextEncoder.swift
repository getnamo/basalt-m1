import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum Ideogram46Schedule: Sendable {
    package static let defaultMu: Double = 1.25
    package static let defaultStd: Double = 2.25
    package static let defaultAlpha: Double = 0.25
    package static let knownArea: Double = 512.0 * 512.0
    package static let logSNRMin: Double = -15.0
    package static let logSNRMax: Double = 18.0

    package static func sigmas(steps: Int, height: Int, width: Int) -> [Float] {
        let n = max(1, steps)
        let area = Double(max(1, height) * max(1, width))
        let mean = defaultMu + defaultAlpha * log(area / knownArea)
        let tMin = 1.0 / (1.0 + exp(logSNRMax * 0.5))
        let tMax = 1.0 / (1.0 + exp(logSNRMin * 0.5))
        var out: [Float] = []
        out.reserveCapacity(n + 1)
        for step in 0 ... n {
            let u = Double(n - step) / Double(n)
            let val: Double
            if u <= 0.0 {
                val = tMax
            } else if u >= 1.0 {
                val = tMin
            } else {
                let z = mean + defaultStd * ndtri(u)
                let sig = 1.0 / (1.0 + exp(-z))
                val = min(tMax, max(tMin, 1.0 - sig))
            }
            out.append(Float(val))
        }
        return out
    }

    package static func ndtri(_ p: Double) -> Double {
        let clamped = min(1.0 - 1e-15, max(1e-15, p))
        let pLow = 0.02425
        let pHigh = 1.0 - pLow
        if clamped < pLow {
            return ndtriTail(sqrt(-2.0 * log(clamped)))
        }
        if clamped > pHigh {
            return -ndtriTail(sqrt(-2.0 * log(1.0 - clamped)))
        }
        return ndtriCentral(clamped - 0.5)
    }

    private static func ndtriCentral(_ q: Double) -> Double {
        let r = q * q
        let num = ((((
            -3.969683028665376e+01 * r + 2.209460984245205e+02) * r
            - 2.759285104469687e+02) * r + 1.383577518672690e+02) * r
            - 3.066479806614716e+01) * r + 2.506628277459239e+00
        let den = ((((
            -5.447609879822406e+01 * r + 1.615858368580409e+02) * r
            - 1.556989798598866e+02) * r + 6.680131188771972e+01) * r
            - 1.328068155288572e+01) * r + 1.0
        return (num * q) / den
    }

    private static func ndtriTail(_ q: Double) -> Double {
        let num = ((((
            -7.784894002430293e-03 * q - 3.223964580411365e-01) * q
            - 2.400758277161838e+00) * q - 2.549732539343734e+00) * q
            + 4.374664141464968e+00) * q + 2.938163982698783e+00
        let den = (((
            7.784695709041462e-03 * q + 3.224671290700398e-01) * q
            + 2.445134137142996e+00) * q + 3.754408661907416e+00) * q + 1.0
        return num / den
    }
}

package struct Ideogram46TextEncoderConfig: Sendable, Equatable {
    package static let defaultActivationLayers: [Int] = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35]

    package var vocabSize: Int = 151_936
    package var hiddenSize: Int = 4096
    package var intermediateSize: Int = 12_288
    package var numHiddenLayers: Int = 36
    package var numAttentionHeads: Int = 32
    package var numKeyValueHeads: Int = 8
    package var headDim: Int = 128
    package var rmsNormEps: Float = 1e-6
    package var ropeTheta: Float = 5_000_000.0

    package func resolvedActivationLayers(expectedFeatureDim: Int) -> [Int] {
        let maxLayer = max(0, numHiddenLayers - 1)
        if numHiddenLayers >= 36 && expectedFeatureDim == hiddenSize * Self.defaultActivationLayers.count {
            return Self.defaultActivationLayers
        }
        let needed = max(1, expectedFeatureDim / max(1, hiddenSize))
        if needed <= numHiddenLayers {
            if needed == 1 { return [maxLayer] }
            return (0 ..< needed).map { idx in
                min(maxLayer, (idx * maxLayer) / max(1, needed - 1))
            }
        }
        return (0 ..< needed).map { $0 % max(1, numHiddenLayers) }
    }

    package static func load(from directory: URL) throws(BasaltError) -> Ideogram46TextEncoderConfig {
        let cfgURL = directory.appending(component: "config.json")
        guard ImageStrictWeightLoader.isRegularFile(cfgURL) else {
            throw .modelConfigurationInvalid(path: cfgURL.path, reason: "missing text_encoder/config.json")
        }
        let data: Data
        do {
            data = try Data(contentsOf: cfgURL.resolvingSymlinksInPath())
        } catch {
            throw .modelConfigurationInvalid(path: cfgURL.path, reason: error.localizedDescription)
        }
        guard let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: cfgURL.path, reason: "invalid JSON in text_encoder/config.json")
        }
        let text = (root["text_config"] as? [String: Any]) ?? root
        var cfg = Ideogram46TextEncoderConfig()
        cfg.vocabSize = max(16, intField(text, "vocab_size") ?? cfg.vocabSize)
        cfg.hiddenSize = max(4, intField(text, "hidden_size") ?? cfg.hiddenSize)
        cfg.intermediateSize = max(8, intField(text, "intermediate_size") ?? cfg.intermediateSize)
        cfg.numHiddenLayers = max(1, intField(text, "num_hidden_layers") ?? cfg.numHiddenLayers)
        cfg.numAttentionHeads = max(1, intField(text, "num_attention_heads") ?? cfg.numAttentionHeads)
        cfg.numKeyValueHeads = max(1, intField(text, "num_key_value_heads") ?? cfg.numAttentionHeads)
        let fallbackHeadDim = max(4, cfg.hiddenSize / cfg.numAttentionHeads)
        cfg.headDim = max(4, intField(text, "head_dim") ?? fallbackHeadDim)
        if let eps = floatField(text, "rms_norm_eps"), eps.isFinite, eps > 0 {
            cfg.rmsNormEps = eps
        }
        let ropeParams = text["rope_parameters"] as? [String: Any]
        if let theta = floatField(ropeParams, "rope_theta") ?? floatField(text, "rope_theta"), theta.isFinite, theta > 1 {
            cfg.ropeTheta = theta
        }
        return cfg
    }

    private static func intField(_ dict: [String: Any]?, _ key: String) -> Int? {
        guard let raw = dict?[key] else { return nil }
        if let n = raw as? Int { return n }
        if let num = raw as? NSNumber { return num.intValue }
        return nil
    }

    private static func floatField(_ dict: [String: Any]?, _ key: String) -> Float? {
        guard let raw = dict?[key] else { return nil }
        if let d = raw as? Double { return Float(d) }
        if let num = raw as? NSNumber { return num.floatValue }
        return nil
    }
}

final class Ideogram46Qwen3Attention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    let rope: RoPE
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    init(_ config: Ideogram46TextEncoderConfig) {
        self.heads = config.numAttentionHeads
        self.kvHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.scale = 1.0 / Float(config.headDim).squareRoot()
        self.rope = RoPE(dimensions: config.headDim, traditional: false, base: config.ropeTheta)
        self._qProj.wrappedValue = Linear(config.hiddenSize, heads * headDim, bias: false)
        self._kProj.wrappedValue = Linear(config.hiddenSize, kvHeads * headDim, bias: false)
        self._vProj.wrappedValue = Linear(config.hiddenSize, kvHeads * headDim, bias: false)
        self._oProj.wrappedValue = Linear(heads * headDim, config.hiddenSize, bias: false)
        self._qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        self._kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let l = x.dim(1)
        let q = rope(qNorm(qProj(x).reshaped(b, l, heads, headDim)).transposed(0, 2, 1, 3))
        let k = rope(kNorm(kProj(x).reshaped(b, l, kvHeads, headDim)).transposed(0, 2, 1, 3))
        let v = vProj(x).reshaped(b, l, kvHeads, headDim).transposed(0, 2, 1, 3)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = l > 1 ? .causal : .none
        let attended = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: mask
        ).transposed(0, 2, 1, 3).reshaped(b, l, heads * headDim)
        return oProj(attended)
    }
}

final class Ideogram46Qwen3MLP: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ config: Ideogram46TextEncoderConfig) {
        self._gateProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(MLXNN.silu(gateProj(x)) * upProj(x))
    }
}

final class Ideogram46Qwen3Layer: Module {
    @ModuleInfo(key: "input_layernorm") var inputLayernorm: RMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: Ideogram46Qwen3Attention
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: Ideogram46Qwen3MLP

    init(_ config: Ideogram46TextEncoderConfig) {
        self._inputLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._selfAttn.wrappedValue = Ideogram46Qwen3Attention(config)
        self._postAttentionLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._mlp.wrappedValue = Ideogram46Qwen3MLP(config)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + selfAttn(inputLayernorm(x))
        return h + mlp(postAttentionLayernorm(h))
    }
}

package final class Ideogram46Qwen3TextEncoder: Module {
    package let config: Ideogram46TextEncoderConfig
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Ideogram46Qwen3Layer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    package init(_ config: Ideogram46TextEncoderConfig) {
        self.config = config
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in Ideogram46Qwen3Layer(config) }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        super.init()
        train(false)
    }

    package func extractInterleavedFeatures(
        tokenIDs: [Int32],
        expectedFeatureDim: Int
    ) -> (features: MLXArray, pooled: [Float]) {
        let clamped = tokenIDs.isEmpty
            ? [Int32(0)]
            : tokenIDs.map { min(Int32(config.vocabSize - 1), max(Int32(0), $0)) }
        let seqLen = clamped.count
        let tapLayers = config.resolvedActivationLayers(expectedFeatureDim: expectedFeatureDim)
        let tapSet = Set(tapLayers)
        let maxTap = tapLayers.max() ?? max(0, layers.count - 1)
        var h = embedTokens(MLXArray(clamped).reshaped(1, seqLen))
        var captured: [Int: MLXArray] = [:]
        captured.reserveCapacity(tapSet.count)
        for idx in 0 ... min(maxTap, layers.count - 1) {
            h = layers[idx](h)
            if tapSet.contains(idx) {
                captured[idx] = h.asType(.float32)
            }
            if (idx + 1).isMultiple(of: 6) {
                eval(h)
            }
        }
        let ordered = tapLayers.compactMap { captured[$0] }
        let interleaved = stacked(ordered, axis: -1).reshaped(1, seqLen, config.hiddenSize * ordered.count)
        let lastHidden = (ordered.last ?? h.asType(.float32))
        let pooledMean = mean(lastHidden, axis: 1).reshaped(-1)
        eval(interleaved, pooledMean)
        let pooledSlice = pooledMean[..<min(256, pooledMean.dim(0))].asArray(Float.self)
        let fitted = fitFeatureDim(interleaved, targetDim: expectedFeatureDim)
        return (fitted, FourierTextEmbedder.projectAndNormalize(pooledSlice, to: min(256, expectedFeatureDim)))
    }

    private func fitFeatureDim(_ features: MLXArray, targetDim: Int) -> MLXArray {
        let cur = features.dim(2)
        if cur == targetDim { return features }
        if cur > targetDim { return features[0..., 0..., ..<targetDim] }
        let pad = MLXArray.zeros([features.dim(0), features.dim(1), targetDim - cur], dtype: features.dtype)
        return concatenated([features, pad], axis: -1)
    }
}

package enum Ideogram46TextEncoderLoader {
    package static func formatChatMLPrompt(_ prompt: String, hasReferences: Bool) -> String {
        if hasReferences {
            return "<|im_start|>user\n\(prompt)<|im_end|>\n"
        }
        return "<|im_start|>user\n\(prompt)<|im_end|>\n<|im_start|>assistant\n"
    }

    package static func loadIfPresent(in directory: URL) throws(BasaltError) -> Ideogram46Qwen3TextEncoder? {
        let textDir = directory.appending(component: "text_encoder")
        guard MediaDiTStrictLoader.hasCheckpointFiles(in: textDir) else {
            return nil
        }
        let cfg = try Ideogram46TextEncoderConfig.load(from: textDir)
        let encoder = Ideogram46Qwen3TextEncoder(cfg)
        let (rawTensors, sourcePath) = try MediaDiTStrictLoader.loadDirectoryTensors(
            in: textDir,
            tag: "ideogram_4_6.text_encoder"
        )
        let scaleKeys = Set(rawTensors.keys.filter { $0.hasSuffix(".scales") }.map(stripPrefix))
        try installQuantizationIfPresent(in: textDir, encoder: encoder, scaleKeys: scaleKeys)
        let sanitized = sanitizeWeights(rawTensors)
        let expected = Dictionary(uniqueKeysWithValues: encoder.parameters().flattened())
        try MediaDiTStrictLoader.applyStrictUpdate(
            expected: expected,
            sanitized: sanitized,
            into: encoder,
            path: sourcePath,
            tag: "ideogram_4_6.text_encoder"
        )
        return encoder
    }

    package static func stripPrefix(_ raw: String) -> String {
        var key = raw
        let prefixes = ["model.language_model.", "language_model.", "text_encoder.", "model."]
        var changed = true
        while changed {
            changed = false
            for prefix in prefixes where key.hasPrefix(prefix) {
                key = String(key.dropFirst(prefix.count))
                changed = true
                break
            }
        }
        return key
    }

    private static func sanitizeWeights(_ raw: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(raw.count)
        for (rawKey, tensor) in raw {
            if rawKey.hasPrefix("visual.") || rawKey.hasPrefix("model.visual.") || rawKey.hasPrefix("lm_head.") {
                continue
            }
            let key = stripPrefix(rawKey)
            if key.hasSuffix(".inv_freq") || key.hasSuffix(".position_ids") || key.hasPrefix("lm_head.") {
                continue
            }
            out[key] = tensor
        }
        return out
    }

    private static func installQuantizationIfPresent(
        in textDir: URL,
        encoder: Ideogram46Qwen3TextEncoder,
        scaleKeys: Set<String>
    ) throws(BasaltError) {
        let named = Dictionary(encoder.namedModules(), uniquingKeysWith: { first, _ in first })
        if let manifest = try MACaQNativeLoader.manifest(in: textDir) {
            var mapped: [String: MACaQLayerSpec] = [:]
            mapped.reserveCapacity(manifest.modules.count)
            for (rawPath, spec) in manifest.modules {
                let clean = stripPrefix(rawPath)
                if let target = named[clean], target is Linear || target is SwitchLinear {
                    mapped[clean] = spec
                }
            }
            if !mapped.isEmpty {
                try MACaQNativeLoader.install(mapped, in: encoder)
            }
            return
        }
        let cfgURL = textDir.appending(component: "config.json")
        guard ImageStrictWeightLoader.isRegularFile(cfgURL),
              let data = try? Data(contentsOf: cfgURL.resolvingSymlinksInPath()),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              json["quantization"] != nil || json["quantization_config"] != nil,
              let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: data),
              let perLayer = base.perLayerQuantization else {
            return
        }
        let linearScales = Set(scaleKeys.filter { key in
            guard key.hasSuffix(".scales") else { return false }
            let modKey = String(key.dropLast(".scales".count))
            return named[modKey] is Linear || named[modKey] is SwitchLinear
        })
        try MACaQNativeLoader.installUntouchedQuantized(perLayer: perLayer, scaleKeys: linearScales, in: encoder)
    }
}
