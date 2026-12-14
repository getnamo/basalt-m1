import Foundation
import MLX
import BasaltCore

public struct GaLoreQuantizedMoment: Updatable {
    public var data: MLXArray
    public var scales: MLXArray?
    public var globalScale: MLXArray?
    public var bits: Int
    public var rows: Int
    public var cols: Int

    public init(
        data: MLXArray,
        scales: MLXArray?,
        globalScale: MLXArray?,
        bits: Int,
        rows: Int,
        cols: Int
    ) {
        self.data = data
        self.scales = scales
        self.globalScale = globalScale
        self.bits = bits
        self.rows = rows
        self.cols = cols
    }

    public func innerState() -> [MLXArray] {
        [data] + [scales, globalScale].compactMap { $0 }
    }
}

public struct GaLoreQuantizedProjector: Updatable {
    public var wq: MLXArray
    public var scales: MLXArray?
    public var biases: MLXArray?
    public var rows: Int
    public var cols: Int
    public var bits: Int
    public var transposed: Bool

    public init(
        wq: MLXArray,
        scales: MLXArray?,
        biases: MLXArray?,
        rows: Int,
        cols: Int,
        bits: Int
    ) {
        self.wq = wq
        self.scales = scales
        self.biases = biases
        self.rows = rows
        self.cols = cols
        self.bits = bits
        self.transposed = (scales != nil && biases != nil)
            && GaLoreMath.isProjectorPackTransposed(mEff: rows, rEff: cols)
    }

    public func innerState() -> [MLXArray] {
        [wq] + [scales, biases].compactMap { $0 }
    }
}

public enum GaLoreQuantizedCodec {
    public static func quantizeMoment(
        _ tensor: MLXArray,
        bits: Int,
        isSigned: Bool
    ) -> GaLoreQuantizedMoment {
        let f32 = tensor.asType(.float32)
        let rows = f32.dim(0)
        let cols = f32.dim(1)
        guard bits == 8 else {
            return GaLoreQuantizedMoment(
                data: f32,
                scales: nil,
                globalScale: nil,
                bits: 32,
                rows: rows,
                cols: cols
            )
        }
        let groupSize = GaLoreConfig.momentQuantGroupSize
        let count = rows * cols
        let numGroups = (count + groupSize - 1) / groupSize
        let paddedCount = numGroups * groupSize
        var flat = f32.reshaped([count])
        if paddedCount > count {
            let pad = MLXArray.zeros([paddedCount - count], dtype: .float32)
            flat = MLX.concatenated([flat, pad], axis: 0)
        }
        let grouped = flat.reshaped([numGroups, groupSize])
        let globalMax = MLX.maximum(MLX.max(MLX.abs(grouped)), MLXArray(Float(1e-30)))
        let globalScale = globalMax / MLXArray(Float(4_194_304.0))
        let normalized = grouped / globalScale
        return packEightBitGroups(
            normalized,
            globalScale: globalScale,
            isSigned: isSigned,
            rows: rows,
            cols: cols
        )
    }

    public static func dequantizeMoment(_ moment: GaLoreQuantizedMoment) -> MLXArray {
        guard moment.bits == 8,
              let scales = moment.scales,
              let globalScale = moment.globalScale else {
            return moment.data.asType(.float32)
        }
        let restored = moment.data.asType(.float32) * (scales.asType(.float32) * globalScale)
        let flat = restored.reshaped([restored.size])
        let count = moment.rows * moment.cols
        let sliced = flat.size > count ? flat[0 ..< count] : flat
        return sliced.reshaped([moment.rows, moment.cols])
    }

    public static func resizeMoment(
        _ moment: GaLoreQuantizedMoment,
        newRows: Int,
        isSigned: Bool
    ) -> GaLoreQuantizedMoment {
        guard newRows != moment.rows else { return moment }
        let dense = dequantizeMoment(moment)
        let cols = moment.cols
        let resized: MLXArray
        if newRows < moment.rows {
            resized = dense[0 ..< newRows, 0...]
        } else {
            let pad = MLXArray.zeros([newRows - moment.rows, cols], dtype: .float32)
            resized = MLX.concatenated([dense, pad], axis: 0)
        }
        return quantizeMoment(resized, bits: moment.bits, isSigned: isSigned)
    }

    public static func packProjector(
        _ matrix: MLXArray,
        bits: Int
    ) -> GaLoreQuantizedProjector {
        let mEff = matrix.dim(0)
        let rEff = matrix.dim(1)
        if GaLoreMath.isProjectorPackedQuantized(mEff: mEff, rEff: rEff, bits: bits) {
            let transposed = GaLoreMath.isProjectorPackTransposed(mEff: mEff, rEff: rEff)
            let source = (transposed ? matrix.transposed(1, 0) : matrix).asType(.float16)
            let (wq, scales, biases) = MLX.quantized(
                source,
                groupSize: GaLoreConfig.projectorQuantGroupSize,
                bits: 4,
                mode: .affine
            )
            return GaLoreQuantizedProjector(
                wq: wq,
                scales: scales,
                biases: biases,
                rows: mEff,
                cols: rEff,
                bits: 4
            )
        }
        let targetDType: DType = bits == 32 ? .float32 : .float16
        return GaLoreQuantizedProjector(
            wq: matrix.asType(targetDType),
            scales: nil,
            biases: nil,
            rows: mEff,
            cols: rEff,
            bits: bits == 32 ? 32 : 16
        )
    }

    public static func unpackProjector(_ projector: GaLoreQuantizedProjector) -> MLXArray {
        guard let scales = projector.scales,
              let biases = projector.biases else {
            return projector.wq.asType(.float32)
        }
        let raw = MLX.dequantized(
            projector.wq,
            scales: scales,
            biases: biases,
            groupSize: GaLoreConfig.projectorQuantGroupSize,
            bits: 4,
            mode: .affine,
            dtype: .float32
        )
        return projector.transposed ? raw.transposed(1, 0) : raw
    }

    private static func packEightBitGroups(
        _ normalized: MLXArray,
        globalScale: MLXArray,
        isSigned: Bool,
        rows: Int,
        cols: Int
    ) -> GaLoreQuantizedMoment {
        let clamped = isSigned ? normalized : MLX.maximum(normalized, MLXArray(Float(0)))
        let groupMax = isSigned
            ? MLX.max(MLX.abs(clamped), axis: 1, keepDims: true)
            : MLX.max(clamped, axis: 1, keepDims: true)
        let qMax: Float = isSigned ? 127.0 : 255.0
        let scales = (groupMax / qMax).asType(.float16)
        let denom = MLX.maximum(scales.asType(.float32), MLXArray(Float(1e-12)))
        let qMin: Float = isSigned ? -127.0 : 0.0
        let rounded = MLX.clip(MLX.round(clamped / denom), min: qMin, max: qMax)
        let data = rounded.asType(isSigned ? .int8 : .uint8)
        return GaLoreQuantizedMoment(
            data: data,
            scales: scales,
            globalScale: globalScale,
            bits: 8,
            rows: rows,
            cols: cols
        )
    }
}
