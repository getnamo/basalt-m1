import Foundation
import ImageIO
import MLX
import BasaltCore

enum VisionImageResampler {
    static func antialiasedBilinear(from input: Int, to output: Int) -> [[Double]] {
        let stretch = output < input ? Double(input) / Double(output) : 1.0
        return (0 ..< output).map { o in
            let center = (Double(o) + 0.5) / Double(output) * Double(input) - 0.5
            let weights = (0 ..< input).map { i in
                max(0.0, 1.0 - abs(Double(i) - center) / stretch)
            }
            let total = weights.reduce(0, +)
            return total > 1e-8 ? weights.map { $0 / total } : weights
        }
    }

    static func weights(mode: VisionResampleMode, from input: Int, to output: Int) -> MLXArray {
        let rows: [[Double]] = switch mode {
        case .bilinear: antialiasedBilinear(from: input, to: output)
        case .bicubic: DeepSeekOCRResample.antialiased(from: input, to: output)
        }
        return DeepSeekOCRResample.matrix(rows)
    }

    static func resizeHWC(_ grid: MLXArray, height outH: Int, width outW: Int, mode: VisionResampleMode) -> MLXArray {
        let inH = grid.dim(0)
        let inW = grid.dim(1)
        let channels = grid.dim(2)
        guard inH != outH || inW != outW else { return grid }
        let dtype = grid.dtype
        let floatGrid = grid.asType(.float32)
        let vertical: MLXArray
        if inH != outH {
            let wH = weights(mode: mode, from: inH, to: outH)
            vertical = matmul(wH, floatGrid.reshaped(inH, inW * channels)).reshaped(outH, inW, channels)
        } else {
            vertical = floatGrid
        }
        let horizontal: MLXArray
        if inW != outW {
            let wW = weights(mode: mode, from: inW, to: outW)
            horizontal = matmul(vertical.transposed(0, 2, 1), wW.transposed(1, 0)).transposed(0, 2, 1)
        } else {
            horizontal = vertical
        }
        return horizontal.asType(dtype)
    }
}

struct PreparedVisionImage {
    let pixelValuesHWC: MLXArray
    let gridHeight: Int
    let gridWidth: Int
}

enum VisionImagePreprocessor {
    static let maxDimension = 16_384

    static func preprocess(_ image: ImageInput, config: VisionPreprocessorConfig) throws(BasaltError) -> PreparedVisionImage {
        try ImageInput.checkPixels(image.data)
        let orientation = try inspectOrientationAndBounds(image.data)
        let decoded = try ImagePNGCodec.decodePixels(image.data)
        return try preprocessDecoded(decoded, config: config, orientation: orientation)
    }

    static func preprocessDecoded(
        _ decoded: DecodedImageBuffer,
        config: VisionPreprocessorConfig,
        orientation: UInt32 = 1
    ) throws(BasaltError) -> PreparedVisionImage {
        guard decoded.width > 0, decoded.height > 0,
              decoded.width <= maxDimension, decoded.height <= maxDimension else {
            throw .invalidRequestStructure(
                details: "image dimensions \(decoded.width)x\(decoded.height) exceed the \(maxDimension)px per-axis limit"
            )
        }
        let rgba = MLXArray(decoded.pixels, [decoded.height, decoded.width, decoded.channels])
        let oriented = applyOrientation(rgba[0..., 0..., 0 ..< 3].asType(.float32), orientation: orientation)
        let orientedH = oriented.dim(0)
        let orientedW = oriented.dim(1)
        let (targetH, targetW) = config.targetImageSize(originalWidth: orientedW, originalHeight: orientedH)
        var resized = VisionImageResampler.resizeHWC(oriented, height: targetH, width: targetW, mode: config.resample)
        if targetH != orientedH || targetW != orientedW {
            resized = clip(resized, min: Float(0.0), max: Float(1.0))
        }
        if config.scaleBeforeNormalize != 1.0 {
            resized = resized * config.scaleBeforeNormalize
        }
        let mean = MLXArray(config.mean, [1, 1, 3])
        let std = MLXArray(config.std, [1, 1, 3])
        let normalized = (resized - mean) / std
        eval(normalized)
        let patchSize = max(1, config.patchSize)
        return PreparedVisionImage(
            pixelValuesHWC: normalized,
            gridHeight: max(1, targetH / patchSize),
            gridWidth: max(1, targetW / patchSize))
    }

    static func pixelValuesNHWC(_ images: [PreparedVisionImage], dtype: DType = .float32) -> MLXArray {
        stacked(images.map(\.pixelValuesHWC), axis: 0).asType(dtype)
    }

    static func patchify(pixelValuesHWC: MLXArray, patchSize: Int, gridHeight: Int, gridWidth: Int) -> MLXArray {
        let channels = pixelValuesHWC.dim(2)
        let usedHeight = gridHeight * patchSize
        let usedWidth = gridWidth * patchSize
        let cropped = (pixelValuesHWC.dim(0) == usedHeight && pixelValuesHWC.dim(1) == usedWidth)
            ? pixelValuesHWC
            : pixelValuesHWC[0 ..< usedHeight, 0 ..< usedWidth, 0...]
        return cropped
            .reshaped(gridHeight, patchSize, gridWidth, patchSize, channels)
            .transposed(0, 2, 1, 3, 4)
            .reshaped(gridHeight * gridWidth, patchSize * patchSize * channels)
    }

    private static func inspectOrientationAndBounds(_ data: Data) throws(BasaltError) -> UInt32 {
        guard !data.isEmpty,
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any] else {
            return 1
        }
        if let width = props[kCGImagePropertyPixelWidth] as? Int,
           let height = props[kCGImagePropertyPixelHeight] as? Int,
           (width > maxDimension || height > maxDimension) {
            throw .invalidRequestStructure(
                details: "image dimensions \(width)x\(height) exceed the \(maxDimension)px per-axis limit"
            )
        }
        if let raw = props[kCGImagePropertyOrientation] as? UInt32 {
            return raw
        }
        if let raw = props[kCGImagePropertyOrientation] as? Int, raw >= 1, raw <= 8 {
            return UInt32(raw)
        }
        return 1
    }

    private static func applyOrientation(_ rgb: MLXArray, orientation: UInt32) -> MLXArray {
        switch orientation {
        case 2: rgb[0..., .stride(by: -1), 0...]
        case 3: rgb[.stride(by: -1), .stride(by: -1), 0...]
        case 4: rgb[.stride(by: -1), 0..., 0...]
        case 5: rgb.transposed(1, 0, 2)
        case 6: rgb.transposed(1, 0, 2)[0..., .stride(by: -1), 0...]
        case 7: rgb.transposed(1, 0, 2)[.stride(by: -1), .stride(by: -1), 0...]
        case 8: rgb.transposed(1, 0, 2)[.stride(by: -1), 0..., 0...]
        default: rgb
        }
    }
}
