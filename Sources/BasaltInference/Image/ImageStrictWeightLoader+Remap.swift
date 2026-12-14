import Foundation
import MLX
import MLXNN
import BasaltCore

extension ImageStrictWeightLoader {
    struct MLXQuantSpec {
        let bits: Int
        let groupSize: Int
        let mode: QuantizationMode
    }

    static func collectScaleModulePaths(batches: [ComponentBatch]) -> Set<String> {
        var paths: Set<String> = []
        for batch in batches {
            for key in batch.tensors.keys where key.hasSuffix(".scales") {
                paths.insert(String(key.dropLast(".scales".count)))
                let remapped = remapDiffusersKey(key)
                if remapped.hasSuffix(".scales") {
                    paths.insert(String(remapped.dropLast(".scales".count)))
                }
            }
        }
        return paths
    }

    static func installQuantizationIfPresent(
        directory: URL,
        into module: Module,
        vaeModule: Module?,
        externalDecoderDirectory: URL?,
        scaleModulePaths: Set<String>
    ) throws(BasaltError) {
        let rootDirs = [directory.appending(component: "transformer"), directory]
        let rootHasMACaQ = try installMACaQManifestIfPresent(in: rootDirs, into: module)
        if !rootHasMACaQ {
            if let rootSpec = readQuantizationSpec(in: rootDirs) {
                applyMLXQuantization(
                    to: module,
                    spec: rootSpec,
                    scaleModulePaths: scaleModulePaths,
                    keyPrefix: "",
                    requiredPathPrefix: nil
                )
            }
            let textDirs = [
                directory.appending(component: "text_encoder"),
                directory.appending(component: "text_encoder_2"),
            ]
            for textDir in textDirs {
                if let textSpec = readQuantizationSpec(in: [textDir]) {
                    applyMLXQuantization(
                        to: module,
                        spec: textSpec,
                        scaleModulePaths: scaleModulePaths,
                        keyPrefix: "",
                        requiredPathPrefix: "text_enc."
                    )
                }
            }
        }
        guard let vaeModule else { return }
        let vaeDirs: [URL] = if let externalDecoderDirectory {
            [externalDecoderDirectory.appending(component: "vae"), externalDecoderDirectory]
        } else {
            [directory.appending(component: "vae")]
        }
        let vaeHasMACaQ = try installMACaQManifestIfPresent(in: vaeDirs, into: vaeModule, stripPrefix: "vae.")
        if !vaeHasMACaQ, let vaeSpec = readQuantizationSpec(in: vaeDirs) {
            applyMLXQuantization(
                to: vaeModule,
                spec: vaeSpec,
                scaleModulePaths: scaleModulePaths,
                keyPrefix: "vae.",
                requiredPathPrefix: nil
            )
        }
    }

    @discardableResult
    private static func installMACaQManifestIfPresent(
        in candidates: [URL],
        into module: Module,
        stripPrefix: String? = nil
    ) throws(BasaltError) -> Bool {
        for candidate in candidates {
            if let manifest = try MACaQNativeLoader.manifest(in: candidate) {
                let modules: [String: MACaQLayerSpec]
                if let stripPrefix {
                    modules = Dictionary(uniqueKeysWithValues: manifest.modules.map { key, spec in
                        let clean = key.hasPrefix(stripPrefix) ? String(key.dropFirst(stripPrefix.count)) : key
                        return (clean, spec)
                    })
                } else {
                    modules = manifest.modules
                }
                try MACaQNativeLoader.install(modules, in: module)
                return true
            }
        }
        return false
    }

    private static func readQuantizationSpec(in directories: [URL]) -> MLXQuantSpec? {
        for dir in directories {
            let cfgURL = dir.appending(component: "config.json")
            guard isRegularFile(cfgURL),
                  let data = try? Data(contentsOf: cfgURL.resolvingSymlinksInPath()),
                  let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                  let quant = (json["quantization"] as? [String: Any]) ?? (json["quantization_config"] as? [String: Any]) else {
                continue
            }
            let rawBits = quant["bits"] as? Int
            let rawGroup = quant["group_size"] as? Int
            guard rawBits != nil || rawGroup != nil else { continue }
            let bits = max(2, min(8, rawBits ?? 4))
            let groupSize = max(16, rawGroup ?? 64)
            let modeStr = (quant["mode"] as? String)?.lowercased() ?? "affine"
            let mode: QuantizationMode = switch modeStr {
            case "mxfp4": .mxfp4
            case "nvfp4": .nvfp4
            default: .affine
            }
            return MLXQuantSpec(bits: bits, groupSize: groupSize, mode: mode)
        }
        return nil
    }

    private static func applyMLXQuantization(
        to module: Module,
        spec: MLXQuantSpec,
        scaleModulePaths: Set<String>,
        keyPrefix: String,
        requiredPathPrefix: String?
    ) {
        quantize(model: module, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode) { path, mod in
            guard type(of: mod) == Linear.self, let lin = mod as? Linear else { return false }
            guard lin.weight.dim(-1).isMultiple(of: spec.groupSize) else { return false }
            if let requiredPathPrefix, !path.hasPrefix(requiredPathPrefix) { return false }
            if scaleModulePaths.isEmpty { return true }
            let fullPath = keyPrefix.isEmpty ? path : (keyPrefix + path)
            return scaleModulePaths.contains(fullPath) || scaleModulePaths.contains(path)
        }
    }
}

extension ImageStrictWeightLoader {
    static func isIgnoredMetadataKey(_ key: String) -> Bool {
        key.hasSuffix(".position_ids")
            || key.hasSuffix(".inv_freq")
            || key == "encoder.embed_tokens.weight"
            || key.hasSuffix(".encoder.embed_tokens.weight")
            || key == "initted"
            || key == "step"
    }

    static func remapDiffusersKey(_ key: String) -> String {
        let prefixRules: [(from: String, to: String)] = [
            ("transformer_blocks.", "dual_blocks."),
            ("single_transformer_blocks.", "single_blocks."),
            ("x_embedder.", "patch_in."),
            ("pos_embed.proj.", "patch_in."),
            ("norm_out.", "final_norm."),
            ("proj_out.", "vel_head."),
            ("context_embedder.", "text_enc.txt_in."),
            ("text_enc.model.", "text_enc."),
            ("text_enc.clip.text_model.embeddings.", "text_enc.clip."),
            ("text_enc.clip.text_model.encoder.", "text_enc.clip."),
            ("text_enc.clip.text_model.", "text_enc.clip."),
            ("text_enc.t5.encoder.block.", "text_enc.t5.blocks."),
            ("text_enc.t5.encoder.", "text_enc.t5."),
            ("vae.encoder.conv_in.", "vae.enc_conv_in."),
            ("vae.encoder.down_blocks.", "vae.down_blocks."),
            ("vae.encoder.mid_block.resnets.0.", "vae.enc_mid_res1."),
            ("vae.encoder.mid_block.resnets.1.", "vae.enc_mid_res2."),
            ("vae.encoder.mid_block.attentions.0.", "vae.enc_mid_attn."),
            ("vae.encoder.conv_norm_out.", "vae.enc_norm_out."),
            ("vae.encoder.conv_out.", "vae.enc_conv_out."),
            ("vae.decoder.conv_in.", "vae.dec_conv_in."),
            ("vae.decoder.mid_block.resnets.0.", "vae.dec_mid_res1."),
            ("vae.decoder.mid_block.resnets.1.", "vae.dec_mid_res2."),
            ("vae.decoder.mid_block.attentions.0.", "vae.dec_mid_attn."),
            ("vae.decoder.up_blocks.", "vae.up_blocks."),
            ("vae.decoder.conv_norm_out.", "vae.dec_norm_out."),
            ("vae.decoder.conv_out.", "vae.dec_conv_out."),
        ]
        let subkeyRules: [(from: String, to: String)] = [
            (".self_attn.", "."),
            (".mlp.", "."),
            (".layer.0.SelfAttention.", "."),
            (".layer.0.layer_norm.", ".attn_norm."),
            (".layer.1.DenseReluDense.", "."),
            (".layer.1.layer_norm.", ".ff_norm."),
            (".downsamplers.0.conv.", ".downsample."),
            (".upsamplers.0.conv.", ".upsample."),
            (".attn.to_out.0.", ".attn.to_out."),
            (".to_out.0.", ".to_out."),
        ]
        var current = key
        for rule in prefixRules where current.hasPrefix(rule.from) {
            current = rule.to + current.dropFirst(rule.from.count)
        }
        for rule in subkeyRules where current.contains(rule.from) {
            current = current.replacingOccurrences(of: rule.from, with: rule.to)
        }
        return current
    }
}
