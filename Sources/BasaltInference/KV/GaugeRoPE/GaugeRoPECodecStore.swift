import BasaltCore
import CryptoKit
import Foundation
import MLX

extension GaugeRoPECodec {
    struct StoredTensors {
        let basis: MLXArray
        let encoder: MLXArray
        let decoder: MLXArray
        let mean: MLXArray
    }

    static func stored(_ tensors: StoredTensors, layout: GaugeRoPELayout, keyDim: Int, valueDim: Int) -> GaugeRoPECodec? {
        guard tensors.basis.ndim == 3, tensors.encoder.ndim == 2, tensors.decoder.ndim == 2, tensors.mean.ndim == 1,
              tensors.basis.dim(0) * 2 == layout.rotaryDims,
              tensors.basis.dim(1) > 0, tensors.basis.dim(2) > 0,
              tensors.basis.dim(2) == min(max(1, layout.carrierRank), tensors.basis.dim(1)),
              keyDim >= layout.rotaryDims, valueDim > 0 else { return nil }
        let jointWidth = tensors.basis.dim(1) * (keyDim + valueDim)
        guard tensors.encoder.dim(0) == jointWidth, tensors.encoder.dim(1) > 0,
              tensors.decoder.dim(0) == tensors.encoder.dim(1), tensors.decoder.dim(1) == jointWidth,
              tensors.mean.dim(0) == jointWidth else { return nil }
        return GaugeRoPECodec(
            carrier: GaugeRoPECarrier(
                basis: tensors.basis.asType(.float32).materialized(), rotaryDims: layout.rotaryDims,
                numKVHeads: tensors.basis.dim(1), carrierHeads: tensors.basis.dim(2)),
            encoder: tensors.encoder.asType(.float32).materialized(),
            decoder: tensors.decoder.asType(.float32).materialized(),
            mean: tensors.mean.asType(.float32).materialized(),
            ropeBase: layout.ropeBase, keyDim: keyDim, valueDim: valueDim)
    }
}

enum GaugeRoPECodecStore {
    static let fileName = "gaugerope.safetensors"
    static let formatVersion = "2"

    static func fingerprint(modelDirectory: URL) -> String {
        var hasher = SHA256()
        let files = (try? FileManager.default.contentsOfDirectory(at: modelDirectory, includingPropertiesForKeys: nil)) ?? []
        for file in files.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
        where file.pathExtension == PromptCacheDiskStore.fileExtension && file.lastPathComponent != fileName {
            let resolved = file.resolvingSymlinksInPath()
            let size = ((try? FileManager.default.attributesOfItem(atPath: resolved.path))?[.size] as? Int) ?? -1
            let line = "\(file.lastPathComponent) \(size) \(PromptCacheDiskStore.sampledContentHash(resolved, size: size))\n"
            hasher.update(data: Data(line.utf8))
        }
        return PromptCacheDiskStore.hex(hasher.finalize())
    }

    static func save(
        _ codecs: [Int: GaugeRoPECodec], layout: GaugeRoPELayout, fingerprint: String, to directory: URL
    ) throws(BasaltError) {
        let url = directory.appending(component: fileName)
        guard let first = codecs.values.first else {
            throw .modelConfigurationInvalid(path: url.path, reason: "no full-attention layer was calibrated, so there is no GaugeRoPE codec to store (#647)")
        }
        var arrays: [String: MLXArray] = [:]
        for (index, codec) in codecs {
            arrays["layers.\(index).carrier_basis"] = codec.carrier.basis
            arrays["layers.\(index).encoder"] = codec.encoder
            arrays["layers.\(index).decoder"] = codec.decoder
            arrays["layers.\(index).mean"] = codec.mean
        }
        let metadata = [
            "format_version": formatVersion, "fingerprint": fingerprint,
            "rope_base": String(layout.ropeBase), "rotary_dims": String(layout.rotaryDims),
            "key_dim": String(first.keyDim), "value_dim": String(first.valueDim),
            "carrier_rank": String(layout.carrierRank),
            "calibration_tokens": String(max(layout.calibrationTokens, GaugeRoPECalibration.storedCalibrationTokens)),
        ]
        do {
            try MLX.save(arrays: arrays, metadata: metadata, url: url)
        } catch {
            throw .modelConfigurationInvalid(path: url.path, reason: "the GaugeRoPE codec could not be written: \(error.localizedDescription)")
        }
    }

    static func load(from directory: URL, layout: GaugeRoPELayout, fingerprint: String) throws(BasaltError) -> [Int: GaugeRoPECodec]? {
        let url = directory.appending(component: fileName)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        func refusal(_ why: String) -> BasaltError {
            .modelConfigurationInvalid(
                path: url.path,
                reason: "the stored GaugeRoPE codec \(why); run basalt models convert --to gaugerope again, or delete \(fileName) to calibrate on each request (#647)")
        }
        guard let (arrays, metadata) = try? loadArraysAndMetadata(url: url) else { throw refusal("cannot be read") }
        guard metadata["format_version"] == formatVersion else {
            throw refusal("has format version \(metadata["format_version"] ?? "none") and this build reads version \(formatVersion)")
        }
        guard metadata["fingerprint"] == fingerprint else { throw refusal("was calibrated on other weights (the weight fingerprint differs)") }
        guard let keyDim = metadata["key_dim"].flatMap({ Int($0) }), let valueDim = metadata["value_dim"].flatMap({ Int($0) }),
              metadata["rotary_dims"].flatMap({ Int($0) }) == layout.rotaryDims,
              metadata["rope_base"].flatMap({ Float($0) }) == layout.ropeBase,
              metadata["carrier_rank"].flatMap({ Int($0) }) == layout.carrierRank else {
            throw refusal("does not match this model's RoPE layout (\(layout.rotaryDims) rotary dims, base \(layout.ropeBase), carrier rank \(layout.carrierRank))")
        }
        var codecs: [Int: GaugeRoPECodec] = [:]
        for (key, encoder) in arrays where key.hasSuffix(".encoder") {
            let parts = key.split(separator: ".")
            guard parts.count == 3, parts[0] == "layers", let index = Int(parts[1]), index >= 0,
                  let basis = arrays["layers.\(index).carrier_basis"],
                  let decoder = arrays["layers.\(index).decoder"],
                  let mean = arrays["layers.\(index).mean"],
                  let codec = GaugeRoPECodec.stored(
                    GaugeRoPECodec.StoredTensors(basis: basis, encoder: encoder, decoder: decoder, mean: mean),
                    layout: layout, keyDim: keyDim, valueDim: valueDim) else {
                throw refusal("has a layer entry '\(key)' whose tensors do not fit the stored dimensions")
            }
            codecs[index] = codec
        }
        guard !codecs.isEmpty else { throw refusal("holds no layer") }
        return codecs
    }
}
