import Foundation
import MLX

public enum FP8NGramRowCodec: Sendable {
    public static let maxFinite: Float = 448.0
    public static let smallestSubnormal: Float = Float(bitPattern: 118 << 23)
    public static let smallestNormal: Float = Float(bitPattern: 121 << 23)
    public static let nanCode: UInt8 = 0x7F
    public static let maxMagnitudeCode: UInt8 = 0x7E
    public static let decodeLUT: [Float] = buildDecodeLUT()

    public static func decodeScalar(_ byte: UInt8) -> Float {
        decodeLUT[Int(byte)]
    }

    public static func encodeScalar(_ value: Float) -> UInt8 {
        if value.isNaN { return nanCode }
        let signBit: UInt8 = value.sign == .minus ? 0x80 : 0x00
        let magnitude = abs(value)
        if magnitude == 0 { return signBit }
        if magnitude >= maxFinite { return signBit | maxMagnitudeCode }
        let lut = decodeLUT
        var low = 0
        var high = Int(maxMagnitudeCode)
        while low + 1 < high {
            let mid = (low + high) >> 1
            if lut[mid] <= magnitude {
                low = mid
            } else {
                high = mid
            }
        }
        let distLow = magnitude - lut[low]
        let distHigh = lut[high] - magnitude
        let code: Int
        if distLow < distHigh {
            code = low
        } else if distHigh < distLow {
            code = high
        } else {
            code = (low & 1) == 0 ? low : high
        }
        return signBit | UInt8(code)
    }

    private static func buildDecodeLUT() -> [Float] {
        (0 ..< 256).map { raw in
            let byte = UInt8(raw)
            let negative = (byte & 0x80) != 0
            let exponent = Int((byte >> 3) & 0x0F)
            let mantissa = Int(byte & 0x07)
            if exponent == 15 && mantissa == 7 {
                return Float.nan
            }
            let magnitude: Float
            if exponent == 0 {
                magnitude = Float(mantissa) * smallestSubnormal
            } else {
                let scale = Float(bitPattern: UInt32(120 + exponent) << 23)
                magnitude = scale * (1.0 + Float(mantissa) * 0.125)
            }
            return Float(bitPattern: magnitude.bitPattern | (negative ? 0x8000_0000 : 0))
        }
    }
}

extension FP8NGramRowCodec {
    public static func blocksPerRow(rowWidth: Int, blockSize: Int) -> Int {
        precondition(rowWidth >= 0 && blockSize > 0, "rowWidth must be non-negative and blockSize positive")
        return rowWidth == 0 ? 0 : (rowWidth + blockSize - 1) / blockSize
    }

    public static func decodeRowsToFloats(
        bytes: Span<UInt8>,
        rowCount: Int,
        rowWidth: Int,
        scales: [Float],
        blockSize: Int
    ) -> [Float] {
        precondition(rowCount >= 0 && rowWidth >= 0 && blockSize > 0, "invalid row geometry or blockSize")
        guard rowCount > 0, rowWidth > 0 else { return [] }
        let (total, overflow) = rowCount.multipliedReportingOverflow(by: rowWidth)
        precondition(!overflow && bytes.count == total, "byte count must equal rowCount * rowWidth")
        let rowBlocks = blocksPerRow(rowWidth: rowWidth, blockSize: blockSize)
        precondition(scales.count == rowCount * rowBlocks, "scales count must equal rowCount * blocksPerRow")
        let lut = decodeLUT
        var output = [Float](repeating: 0, count: total)
        for row in 0 ..< rowCount {
            let rowByteBase = row * rowWidth
            let rowScaleBase = row * rowBlocks
            for block in 0 ..< rowBlocks {
                let scale = scales[rowScaleBase + block]
                let colStart = block * blockSize
                let colEnd = min(colStart + blockSize, rowWidth)
                for col in colStart ..< colEnd {
                    let index = rowByteBase + col
                    output[index] = lut[Int(bytes[index])] * scale
                }
            }
        }
        return output
    }

    public static func decodeRows(
        bytes: Span<UInt8>,
        rowCount: Int,
        rowWidth: Int,
        scales: [Float],
        blockSize: Int,
        outputDType: DType = .bfloat16
    ) -> MLXArray {
        precondition(rowCount >= 0 && rowWidth >= 0 && blockSize > 0, "invalid row geometry or blockSize")
        guard rowCount > 0, rowWidth > 0 else {
            return MLXArray.zeros([rowCount, rowWidth], dtype: outputDType)
        }
        let floats = decodeRowsToFloats(
            bytes: bytes,
            rowCount: rowCount,
            rowWidth: rowWidth,
            scales: scales,
            blockSize: blockSize
        )
        let decoded = MLXArray(floats, [rowCount, rowWidth])
        return outputDType == .float32 ? decoded : decoded.asType(outputDType)
    }

    public static func decodeRows(
        bytes: RawSpan,
        rowCount: Int,
        rowWidth: Int,
        scales: [Float],
        blockSize: Int,
        outputDType: DType = .bfloat16
    ) -> MLXArray {
        decodeRows(
            bytes: Span<UInt8>(viewing: bytes),
            rowCount: rowCount,
            rowWidth: rowWidth,
            scales: scales,
            blockSize: blockSize,
            outputDType: outputDType
        )
    }

    public static func decodeRows(
        bytes: [UInt8],
        rowCount: Int,
        rowWidth: Int,
        scales: [Float],
        blockSize: Int,
        outputDType: DType = .bfloat16
    ) -> MLXArray {
        decodeRows(
            bytes: bytes.span,
            rowCount: rowCount,
            rowWidth: rowWidth,
            scales: scales,
            blockSize: blockSize,
            outputDType: outputDType
        )
    }
}

extension FP8NGramRowCodec {
    public static func encodeRows(
        _ rows: MLXArray,
        blockSize: Int
    ) -> (bytes: [UInt8], scales: [Float]) {
        precondition(rows.ndim == 2, "encodeRows expects a 2D [rowCount, rowWidth] array")
        precondition(blockSize > 0, "blockSize must be positive")
        let rowCount = rows.dim(0)
        let rowWidth = rows.dim(1)
        guard rowCount > 0, rowWidth > 0 else { return ([], []) }
        let floats = rows.asType(.float32)
        eval(floats)
        return encodeRows(
            values: floats.asArray(Float.self),
            rowCount: rowCount,
            rowWidth: rowWidth,
            blockSize: blockSize
        )
    }

    public static func encodeRows(
        values: [Float],
        rowCount: Int,
        rowWidth: Int,
        blockSize: Int
    ) -> (bytes: [UInt8], scales: [Float]) {
        precondition(rowCount >= 0 && rowWidth >= 0 && blockSize > 0, "invalid row geometry or blockSize")
        guard rowCount > 0, rowWidth > 0 else { return ([], []) }
        let (total, overflow) = rowCount.multipliedReportingOverflow(by: rowWidth)
        precondition(!overflow && values.count == total, "values count must equal rowCount * rowWidth")
        let rowBlocks = blocksPerRow(rowWidth: rowWidth, blockSize: blockSize)
        var bytes = [UInt8](repeating: 0, count: total)
        var scales = [Float](repeating: 1.0, count: rowCount * rowBlocks)
        for row in 0 ..< rowCount {
            let rowBase = row * rowWidth
            let scaleBase = row * rowBlocks
            for block in 0 ..< rowBlocks {
                let start = rowBase + block * blockSize
                let end = rowBase + min((block + 1) * blockSize, rowWidth)
                let scale = blockScale(values: values, range: start ..< end)
                scales[scaleBase + block] = scale
                for idx in start ..< end {
                    let v = values[idx]
                    bytes[idx] = encodeScalar(v.isNaN ? .nan : v / scale)
                }
            }
        }
        return (bytes: bytes, scales: scales)
    }

    private static func blockScale(values: [Float], range: Range<Int>) -> Float {
        var maxAbs: Float = 0
        for idx in range {
            let v = values[idx]
            if v.isFinite {
                let a = abs(v)
                if a > maxAbs { maxAbs = a }
            }
        }
        return maxAbs > 0 ? max(maxAbs / maxFinite, Float.leastNormalMagnitude) : 1.0
    }
}
