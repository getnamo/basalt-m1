import BasaltCore
import Foundation
import MLX
import MLXNN

package struct Ideogram46VAELatentNorm {
    package let mean: MLXArray
    package let std: MLXArray
}

package enum Ideogram46VAELoader {
    package static func loadVAEIfPresent(
        directory: URL,
        externalDecoderDirectory: URL?,
        modelConfig: Ideogram46Configuration
    ) throws(BasaltError) -> (DiffusionAutoencoderKL, Ideogram46VAELatentNorm?) {
        let patchArea = max(1, modelConfig.patchSize * modelConfig.patchSize)
        let latCh = max(4, modelConfig.inChannels / patchArea)
        let (baseCfg, bnEps) = resolveVAEConfig(
            directory: directory,
            externalDecoderDirectory: externalDecoderDirectory,
            fallbackLatentChannels: latCh
        )
        let vaeDirs = [
            externalDecoderDirectory?.appending(component: "vae"),
            externalDecoderDirectory,
            directory.appending(component: "vae"),
        ].compactMap { $0 }
        guard let activeVAEDir = vaeDirs.first(where: { !MediaDiTStrictLoader.safetensorsFiles(in: $0).isEmpty }) else {
            return (DiffusionAutoencoderKL(baseCfg), nil)
        }
        let (rawVAE, vaePath) = try MediaDiTStrictLoader.loadDirectoryTensors(in: activeVAEDir, tag: "ideogram_4_6.vae")
        let isFlux2 = rawVAE.keys.contains {
            $0.hasPrefix("bn.") || $0.hasPrefix("quant_conv.") || $0.hasPrefix("post_quant_conv.")
        }
        if !isFlux2 {
            let builtVAE = DiffusionAutoencoderKL(baseCfg)
            _ = try ImageStrictWeightLoader.loadStrict(
                directory: externalDecoderDirectory ?? directory,
                into: builtVAE,
                vaeModule: builtVAE,
                externalDecoderDirectory: externalDecoderDirectory,
                family: "ideogram_4_6.vae"
            )
            return (builtVAE, nil)
        }
        var flux2Cfg = baseCfg
        flux2Cfg.scalingFactor = 1.0
        flux2Cfg.shiftFactor = 0.0
        flux2Cfg.useQuantConv = rawVAE["quant_conv.weight"] != nil
        flux2Cfg.usePostQuantConv = rawVAE["post_quant_conv.weight"] != nil
        flux2Cfg.asymmetricDownsamplePadding = true
        let builtVAE = DiffusionAutoencoderKL(flux2Cfg)
        let latentNorm = try loadFlux2VAEWeights(rawVAE, into: builtVAE, path: vaePath, bnEps: bnEps)
        return (builtVAE, latentNorm)
    }

    private static func loadFlux2VAEWeights(
        _ rawVAE: [String: MLXArray],
        into vae: DiffusionAutoencoderKL,
        path: String,
        bnEps: Float
    ) throws(BasaltError) -> Ideogram46VAELatentNorm? {
        let expected = Dictionary(uniqueKeysWithValues: vae.parameters().flattened())
        var mapped: [String: MLXArray] = [:]
        mapped.reserveCapacity(expected.count)
        for (rawKey, tensor) in rawVAE where !rawKey.hasPrefix("bn.") {
            let prefixed = rawKey.hasPrefix("vae.") ? rawKey : "vae." + rawKey
            let remapped = ImageStrictWeightLoader.remapDiffusersKey(prefixed)
            let localKey = remapped.hasPrefix("vae.") ? String(remapped.dropFirst("vae.".count)) : remapped
            guard let target = expected[localKey] else { continue }
            if target.shape == tensor.shape {
                mapped[localKey] = tensor.dtype == target.dtype ? tensor : tensor.asType(target.dtype)
            } else if tensor.ndim == 4, target.ndim == 4,
                      [tensor.dim(0), tensor.dim(2), tensor.dim(3), tensor.dim(1)] == target.shape {
                let nhwc = tensor.transposed(0, 2, 3, 1)
                mapped[localKey] = nhwc.dtype == target.dtype ? nhwc : nhwc.asType(target.dtype)
            }
        }
        fillOptionalConvBiases(expected: expected, mapped: &mapped)
        guard mapped.count == expected.count else {
            let missing = Set(expected.keys).subtracting(mapped.keys).sorted().prefix(6).joined(separator: ", ")
            throw .weightsCorrupted(
                path: path,
                reason: "ideogram_4_6.vae: AutoencoderKLFlux2 parameter mismatch (loaded \(mapped.count)/\(expected.count), missing: [\(missing)])"
            )
        }
        do {
            try vae.update(parameters: ModuleParameters.unflattened(Array(mapped)), verify: .all)
        } catch {
            throw .weightsCorrupted(path: path, reason: "ideogram_4_6.vae: \(error.localizedDescription)")
        }
        eval(vae)
        guard let mean = rawVAE["bn.running_mean"], let variance = rawVAE["bn.running_var"] else {
            return nil
        }
        let meanArr = mean.asType(.float32).reshaped(1, 1, -1)
        let stdArr = sqrt(variance.asType(.float32) + bnEps).reshaped(1, 1, -1)
        eval(meanArr, stdArr)
        return Ideogram46VAELatentNorm(mean: meanArr, std: stdArr)
    }

    private static func fillOptionalConvBiases(expected: [String: MLXArray], mapped: inout [String: MLXArray]) {
        for key in ["quant_conv.bias", "post_quant_conv.bias"] where expected[key] != nil && mapped[key] == nil {
            if let target = expected[key] {
                mapped[key] = MLXArray.zeros(target.shape, dtype: target.dtype)
            }
        }
    }

    private static func resolveVAEConfig(
        directory: URL,
        externalDecoderDirectory: URL?,
        fallbackLatentChannels: Int
    ) -> (DiffusionVAEConfig, Float) {
        let candidates = [
            externalDecoderDirectory?.appending(component: "config.json"),
            externalDecoderDirectory?.appending(path: "vae/config.json"),
            directory.appending(path: "vae/config.json"),
        ].compactMap { $0 }
        for cfgURL in candidates where ImageStrictWeightLoader.isRegularFile(cfgURL) {
            guard let data = try? Data(contentsOf: cfgURL.resolvingSymlinksInPath()),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let blocks = json["block_out_channels"] as? [Int], blocks.count == 4 else {
                continue
            }
            var cfg = DiffusionVAEConfig(
                inChannels: json["in_channels"] as? Int ?? 3,
                outChannels: json["out_channels"] as? Int ?? 3,
                latentChannels: json["latent_channels"] as? Int ?? fallbackLatentChannels,
                blockOutChannels: blocks,
                layersPerBlock: json["layers_per_block"] as? Int ?? 1,
                normNumGroups: json["norm_num_groups"] as? Int ?? 32
            )
            let isDiffusersKL = (json["_class_name"] as? String)?.lowercased().contains("autoencoderkl") == true
                || json["up_block_types"] != nil
            if let explicitDoubleZ = json["double_z"] as? Bool {
                cfg.doubleZ = explicitDoubleZ
            } else if isDiffusersKL || json["use_quant_conv"] as? Bool == true {
                cfg.doubleZ = true
            }
            if let decLayers = json["decoder_layers_per_block"] as? Int, decLayers >= 1 {
                cfg.decoderLayersPerBlock = decLayers
            } else if isDiffusersKL {
                cfg.decoderLayersPerBlock = cfg.layersPerBlock + 1
            }
            let bnEps = (json["batch_norm_eps"] as? NSNumber)?.floatValue ?? 1e-4
            return (cfg, bnEps)
        }
        return (DiffusionVAEConfig.tiny(latentChannels: fallbackLatentChannels, decoderChannels: 24), 1e-4)
    }
}
