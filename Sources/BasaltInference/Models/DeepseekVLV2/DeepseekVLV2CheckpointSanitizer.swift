import BasaltCore
import Foundation
import MLX

enum DeepseekVLV2CheckpointSanitizer {
    private static let quantParts = ["weight", "scales", "biases", "global_scale", "pre_scale"]
    private static let expertProjections = ["gate_proj", "up_proj", "down_proj"]

    static func sanitize(_ weights: [String: MLXArray], config: DeepseekVLV2Configuration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        let sequentialMap = buildSequentialProjectorMap(weights: weights, config: config)
        for (rawKey, value) in weights {
            guard !isIgnoredKey(rawKey, config: config) else { continue }
            let key = remapProjectorKey(canonicalizeKey(rawKey), sequentialMap: sequentialMap, depth: config.projectorConfig.depth)
            guard !shouldDropCanonical(key, config: config) else { continue }
            out[key] = canonicalVisionTensor(key: key, value: value, config: config)
        }
        let lang = config.languageConfig
        for layerIdx in 0 ..< lang.numHiddenLayers where lang.isMoELayer(layerIdx) {
            canonicalizeMoELayer(&out, layerIdx: layerIdx, config: lang)
        }
        return out
    }

    private static func isIgnoredKey(_ key: String, config: DeepseekVLV2Configuration) -> Bool {
        if key.contains("rotary_emb.inv_freq") || key.hasPrefix("mtp.") || key.contains(".mtp.") { return true }
        return config.languageConfig.tieWordEmbeddings && (key.hasSuffix("lm_head.weight") || key.contains("lm_head."))
    }

    private static func canonicalizeKey(_ rawKey: String) -> String {
        if let visionKey = canonicalizeVisionKey(rawKey) { return visionKey }
        if rawKey.hasPrefix("language_model.model.") || rawKey.hasPrefix("language_model.lm_head.") { return rawKey }
        if rawKey.hasPrefix("language_model.") { return "language_model.model." + rawKey.dropFirst("language_model.".count) }
        if rawKey.hasPrefix("language.model.") || rawKey.hasPrefix("language.lm_head.") { return "language_model." + rawKey.dropFirst("language.".count) }
        if rawKey.hasPrefix("language.") { return "language_model.model." + rawKey.dropFirst("language.".count) }
        if rawKey.hasPrefix("lm_head.") || rawKey.hasPrefix("model.") { return "language_model." + rawKey }
        return "language_model.model." + rawKey
    }

    private static func canonicalizeVisionKey(_ rawKey: String) -> String? {
        if rawKey == "vision_tower.view_seperator" { return "vision_tower.view_separator" }
        if rawKey.hasPrefix("vision_tower.") { return rawKey }
        let prefixes: [(String, String)] = [
            ("vision_model.sam_model.", "vision_tower.sam_model."),
            ("model.sam_model.", "vision_tower.sam_model."),
            ("sam_model.", "vision_tower.sam_model."),
            ("vision_model.vision_model.", "vision_tower.vision_model."),
            ("model.vision_model.", "vision_tower.vision_model."),
            ("vision_model.projector.", "vision_tower.projector."),
            ("vision_model.aligner.", "vision_tower.projector."),
            ("vision_model.view_separator", "vision_tower.view_separator"),
            ("vision_model.view_seperator", "vision_tower.view_separator"),
            ("vision_model.image_newline", "vision_tower.image_newline"),
            ("vision_model.", "vision_tower.vision_model."),
            ("model.projector.", "vision_tower.projector."),
            ("projector.", "vision_tower.projector."),
            ("model.aligner.", "vision_tower.projector."),
            ("aligner.", "vision_tower.projector."),
            ("model.mm_projector.", "vision_tower.projector."),
            ("mm_projector.", "vision_tower.projector."),
            ("model.view_separator", "vision_tower.view_separator"),
            ("model.view_seperator", "vision_tower.view_separator"),
            ("view_separator", "vision_tower.view_separator"),
            ("view_seperator", "vision_tower.view_separator"),
            ("model.image_newline", "vision_tower.image_newline"),
            ("image_newline", "vision_tower.image_newline"),
        ]
        for (prefix, target) in prefixes where rawKey.hasPrefix(prefix) {
            return target + rawKey.dropFirst(prefix.count)
        }
        return nil
    }

    private static func canonicalVisionTensor(key: String, value: MLXArray, config: DeepseekVLV2Configuration) -> MLXArray {
        let sam = config.visionConfig.sam
        let clip = config.visionConfig.clip
        switch key {
        case "vision_tower.sam_model.patch_embed.proj.weight":
            return transposeNCHWIfNeeded(value, inChannels: 3, kernel: sam.patchSize)
        case "vision_tower.sam_model.neck.0.weight":
            return transposeNCHWIfNeeded(value, inChannels: sam.width, kernel: 1)
        case "vision_tower.sam_model.neck.2.weight", "vision_tower.sam_model.net_2.weight":
            return transposeNCHWIfNeeded(value, inChannels: sam.neckChannels, kernel: 3)
        case "vision_tower.sam_model.net_3.weight":
            return transposeNCHWIfNeeded(value, inChannels: sam.downsampleChannels.first ?? 0, kernel: 3)
        case "vision_tower.vision_model.embeddings.patch_embedding.weight":
            return transposeNCHWIfNeeded(value, inChannels: 3, kernel: clip.patchSize)
        default:
            return value
        }
    }

    private static func transposeNCHWIfNeeded(_ value: MLXArray, inChannels: Int, kernel: Int) -> MLXArray {
        guard value.ndim == 4, inChannels != kernel,
              value.dim(1) == inChannels, value.dim(2) == kernel, value.dim(3) == kernel else {
            return value
        }
        return value.transposed(0, 2, 3, 1)
    }

    private static func buildSequentialProjectorMap(weights: [String: MLXArray], config: DeepseekVLV2Configuration) -> [Int: Int] {
        guard config.projectorConfig.depth > 1 else { return [:] }
        var indices: Set<Int> = []
        let prefix = "vision_tower.projector.layers."
        for raw in weights.keys {
            let key = canonicalizeKey(raw)
            guard key.hasPrefix(prefix) else { continue }
            let rest = key.dropFirst(prefix.count)
            if let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]) { indices.insert(idx) }
        }
        guard indices.contains(where: { $0 >= config.projectorConfig.depth }) else { return [:] }
        return Dictionary(uniqueKeysWithValues: indices.sorted().enumerated().map { ($1, $0) })
    }

    private static func remapProjectorKey(_ key: String, sequentialMap: [Int: Int], depth: Int) -> String {
        let prefix = "vision_tower.projector.layers."
        guard key.hasPrefix(prefix) else { return key }
        let rest = key.dropFirst(prefix.count)
        if depth == 1, !rest.contains(".") { return "\(prefix)0.\(rest)" }
        if let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]), let mapped = sequentialMap[idx] {
            return "\(prefix)\(mapped)\(rest[dot...])"
        }
        return key
    }

    private static func shouldDropCanonical(_ key: String, config: DeepseekVLV2Configuration) -> Bool {
        let parts = key.split(separator: ".", maxSplits: 4)
        return parts.count >= 4 && parts[0] == "language_model" && parts[1] == "model" && parts[2] == "layers"
            && (Int(parts[3]) ?? -1) >= config.languageConfig.numHiddenLayers
    }

    private static func canonicalizeMoELayer(_ out: inout [String: MLXArray], layerIdx: Int, config: DeepseekVLV2LanguageConfig) {
        let mlpPrefix = "language_model.model.layers.\(layerIdx).mlp"
        let (expertsPrefix, switchPrefix) = ("\(mlpPrefix).experts", "\(mlpPrefix).switch_mlp")
        if let gateBias = out.removeValue(forKey: "\(mlpPrefix).gate.expert_bias") ?? out.removeValue(forKey: "\(mlpPrefix).expert_bias") {
            out["\(mlpPrefix).gate.e_score_correction_bias"] = gateBias
        }
        if let count = config.nRoutedExperts, count > 0 {
            for proj in expertProjections {
                for part in quantParts where out["\(expertsPrefix).0.\(proj).\(part)"] != nil {
                    let keys = (0 ..< count).map { "\(expertsPrefix).\($0).\(proj).\(part)" }
                    guard keys.allSatisfy({ out[$0] != nil }) else { continue }
                    out["\(switchPrefix).\(proj).\(part)"] = MLX.stacked(keys.compactMap { out.removeValue(forKey: $0) })
                }
            }
        }
        for proj in expertProjections {
            for part in quantParts {
                if let stacked = out.removeValue(forKey: "\(expertsPrefix).\(proj).\(part)") {
                    out["\(switchPrefix).\(proj).\(part)"] = stacked
                }
            }
        }
    }
}
