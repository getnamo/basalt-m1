import BasaltCore
import Foundation
import MLX

enum SAM3Checkpoint {
    private static let ignoredSubstrings = [
        ".rotary_emb.inv_freq",
        ".rotary_emb.original_inv_freq",
        ".position_ids",
    ]

    private static let transposedConvMarkers = [
        "upscale_conv1.weight",
        "upscale_conv2.weight",
        "scale_layers.0.weight",
        "scale_layers.2.weight",
    ]

    static func sanitize(
        _ weights: [String: MLXArray],
        config: SAM3Configuration,
        metadata: [String: String] = [:],
        expectedKeys: Set<String>,
        expectedShapes: [String: [Int]] = [:]
    ) -> [String: MLXArray] {
        let isMLXFormat = metadata["format"] == "mlx"
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for rawKey in weights.keys.sorted() {
            guard let value = weights[rawKey] else { continue }
            if ignoredSubstrings.contains(where: { rawKey.contains($0) }) { continue }
            let mapped = mapKey(rawKey)
            guard expectedKeys.contains(mapped) else { continue }
            out[mapped] = convertTensor(
                value,
                key: mapped,
                config: config,
                isMLXFormat: isMLXFormat,
                expectedShape: expectedShapes[mapped]
            )
        }
        return out
    }

    static func mapKey(_ rawKey: String) -> String {
        var key = rawKey
        if key.hasPrefix("model.") {
            key = String(key.dropFirst("model.".count))
        }
        if key.hasPrefix("detector_model.vision_encoder.") {
            key = "vision_encoder." + key.dropFirst("detector_model.vision_encoder.".count)
        } else if key.hasPrefix("tracker_model.") {
            key = String(key.dropFirst("tracker_model.".count))
        } else if key.hasPrefix("detector_model.mask_decoder.") {
            key = "mask_decoder." + key.dropFirst("detector_model.mask_decoder.".count)
        }
        if key.hasPrefix("mask_decoder.transformer.") {
            var s = key + "."
            s = s.replacingOccurrences(of: ".o_proj.", with: ".out_proj.")
            key = String(s.dropLast())
        }
        return key
    }

    private static func convertTensor(
        _ value: MLXArray,
        key: String,
        config: SAM3Configuration,
        isMLXFormat: Bool,
        expectedShape: [Int]?
    ) -> MLXArray {
        guard value.ndim == 4, key.hasSuffix(".weight"), value.dtype.isFloatingPoint else { return value }
        if transposedConvMarkers.contains(where: { key.hasSuffix($0) }) {
            return convertTransposedConv(value, isMLXFormat: isMLXFormat, expectedShape: expectedShape)
        }
        if let expectedShape, expectedShape.count == 4 {
            return convertConvToExpected(value, expectedShape: expectedShape, isMLXFormat: isMLXFormat)
        }
        if key.hasSuffix("patch_embeddings.projection.weight") {
            return convertPatchEmbedding(value, patch: config.visionConfig.backboneConfig.patchSize, isMLXFormat: isMLXFormat)
        }
        let kernelSizes: Set<Int> = [1, 2, 3, config.trackerConfig.memoryFuserKernelSize]
        return convertSquareConv(value, kernelSizes: kernelSizes, isMLXFormat: isMLXFormat)
    }

    static func convertConvToExpected(
        _ value: MLXArray,
        expectedShape: [Int],
        isMLXFormat: Bool
    ) -> MLXArray {
        let oihw = [value.dim(0), value.dim(2), value.dim(3), value.dim(1)]
        if value.shape == expectedShape {
            return (!isMLXFormat && oihw == expectedShape) ? value.transposed(0, 2, 3, 1) : value
        }
        return oihw == expectedShape ? value.transposed(0, 2, 3, 1) : value
    }

    private static func convertTransposedConv(
        _ value: MLXArray,
        isMLXFormat: Bool,
        expectedShape: [Int]?
    ) -> MLXArray {
        if let expectedShape, expectedShape.count == 4 {
            let iohw = [value.dim(1), value.dim(2), value.dim(3), value.dim(0)]
            if value.shape == expectedShape {
                return (!isMLXFormat && iohw == expectedShape) ? value.transposed(1, 2, 3, 0) : value
            }
            return iohw == expectedShape ? value.transposed(1, 2, 3, 0) : value
        }
        let s = value.shape
        if s[1] == 2 && s[2] == 2 && s[3] != 2 { return value }
        if (s[2] == 2 && s[3] == 2 && s[1] != 2) || !isMLXFormat {
            return value.transposed(1, 2, 3, 0)
        }
        return value
    }

    static func convertPatchEmbedding(_ value: MLXArray, patch: Int, isMLXFormat: Bool) -> MLXArray {
        let s = value.shape
        if patch != 3 {
            if [s[1], s[2], s[3]] == [patch, patch, 3] { return value }
            if [s[1], s[2], s[3]] == [3, patch, patch] { return value.transposed(0, 2, 3, 1) }
        }
        return isMLXFormat ? value : value.transposed(0, 2, 3, 1)
    }

    static func convertSquareConv(_ value: MLXArray, kernelSizes: Set<Int>, isMLXFormat: Bool) -> MLXArray {
        let s = value.shape
        let ohwi = s[1] == s[2] && kernelSizes.contains(s[1])
        let oihw = s[2] == s[3] && kernelSizes.contains(s[2])
        if ohwi && !oihw { return value }
        if oihw && (!ohwi || !isMLXFormat) { return value.transposed(0, 2, 3, 1) }
        return value
    }
}
