import BasaltCore
import Foundation
import MLX

package enum Flux3KleinSanitizer {
    package static func hasRealFlux3Keys<C: Collection>(_ keys: C) -> Bool where C.Element == String {
        keys.contains { key in
            let k = stripOuterPrefix(key)
            return k.hasPrefix("x_embedders.")
                || k.hasPrefix("mode_blocks.")
                || k.hasPrefix("txt_mode_blocks.")
                || k.hasPrefix("single_transformer_blocks.")
                || k.hasPrefix("early_stream_modulations.")
        }
    }

    package static func sanitizeTransformerWeights(
        _ weights: [String: MLXArray],
        config: Flux3KleinConfiguration
    ) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            if isIgnoredNonTransformerKey(rawKey) { continue }
            var key = stripOuterPrefix(rawKey)
            key = key.replacingOccurrences(of: ".attn.to_out.0.", with: ".attn.to_out.")
            if !config.flowMap && key.hasPrefix("target_timestep_embedder.") {
                continue
            }
            if isOutOfRangeBlockKey(key, config: config) {
                continue
            }
            out[key] = value
        }
        return out
    }

    package static func sanitizeTextEncoderKey(_ rawKey: String, maxLayers: Int = 32) -> String? {
        let prefix = "model.language_model."
        guard rawKey.hasPrefix(prefix) else { return nil }
        let tail = String(rawKey.dropFirst(prefix.count))
        if tail.hasPrefix("layers.") {
            let parts = tail.split(separator: ".", maxSplits: 2)
            if parts.count >= 2, let idx = Int(parts[1]), idx >= maxLayers {
                return nil
            }
        }
        return "model." + tail
    }

    private static func stripOuterPrefix(_ raw: String) -> String {
        var key = raw
        let prefixes = ["transformer.", "model."]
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

    private static func isIgnoredNonTransformerKey(_ rawKey: String) -> Bool {
        rawKey.hasSuffix(".inv_freq")
            || rawKey.hasSuffix(".position_ids")
            || rawKey.hasPrefix("vae.")
            || rawKey.hasPrefix("text_encoder.")
            || rawKey.hasPrefix("model.language_model.")
            || rawKey.hasPrefix("model.visual.")
            || rawKey == "initted"
            || rawKey == "step"
    }

    private static func isOutOfRangeBlockKey(_ key: String, config: Flux3KleinConfiguration) -> Bool {
        let parts = key.split(separator: ".")
        if parts.count >= 3, parts[0] == "mode_blocks", let idx = Int(parts[2]) {
            return idx < 0 || idx >= config.numLayers
        }
        if parts.count >= 2, parts[0] == "txt_mode_blocks", let idx = Int(parts[1]) {
            return idx < 0 || idx >= config.numLayers
        }
        if parts.count >= 2, parts[0] == "single_transformer_blocks", let idx = Int(parts[1]) {
            return idx < 0 || idx >= config.numSingleLayers
        }
        return false
    }
}
