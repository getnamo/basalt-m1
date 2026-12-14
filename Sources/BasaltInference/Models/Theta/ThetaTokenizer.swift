import BasaltCore
import Foundation
import MLX

public struct ThetaTensorSpec: Sendable, Equatable {
    public let key: String
    public let shape: [Int]
    public let dtype: DType

    public init(key: String, shape: [Int], dtype: DType) {
        self.key = key
        self.shape = shape
        self.dtype = dtype
    }
}

public struct ThetaTokenizedWeights {
    public let tokens: MLXArray
    public let mask: MLXArray
    public let positions: MLXArray
    public let keys: [String]
    public let shapes: [[Int]]
    public let dtypes: [DType]
}

public struct ThetaWindow {
    public let tokens: MLXArray
    public let mask: MLXArray
    public let positions: MLXArray
    public let lape: MLXArray?
    public let description: MLXArray?

    public init(
        tokens: MLXArray,
        mask: MLXArray,
        positions: MLXArray,
        lape: MLXArray? = nil,
        description: MLXArray? = nil
    ) {
        self.tokens = tokens
        self.mask = mask
        self.positions = positions
        self.lape = lape
        self.description = description
    }
}

public enum ThetaTokenizer {
    public static let tokenSize = 256
    public static let packMaxRowWidth = 2
    public static let positionNames = ["layer", "row", "col"]

    public static func layerString(key: String, shape: [Int]) -> String {
        let formatted = shape.count == 1
            ? "(\(shape[0]),)"
            : "(" + shape.map(String.init).joined(separator: ", ") + ")"
        return "name: \(key), shape: \(formatted)"
    }

    public static func tokenize(
        _ tensors: [(key: String, array: MLXArray)],
        tokenSize: Int = Self.tokenSize
    ) throws(BasaltError) -> ThetaTokenizedWeights {
        guard tokenSize > 0 else {
            throw .invalidRequestStructure(details: "theta tokenSize must be positive")
        }
        var keys: [String] = []
        var shapes: [[Int]] = []
        var dtypes: [DType] = []
        var tokenSlices: [MLXArray] = []
        var maskSlices: [MLXArray] = []
        var posSlices: [MLXArray] = []
        var layerIdx = 0
        for (key, tensor) in tensors where tensor.dtype.isFloatingPoint && tensor.size > 0 {
            let matrix = tensor.ndim <= 1
                ? tensor.reshaped(1, tensor.size)
                : tensor.reshaped(tensor.dim(0), tensor.size / tensor.dim(0))
            let slice = matrix.dim(1) <= packMaxRowWidth
                ? slicePacked(matrix, layerIdx: layerIdx, tokenSize: tokenSize)
                : sliceWide(matrix, layerIdx: layerIdx, tokenSize: tokenSize)
            keys.append(key)
            shapes.append(tensor.shape)
            dtypes.append(tensor.dtype)
            tokenSlices.append(slice.tokens)
            maskSlices.append(slice.mask)
            posSlices.append(slice.positions)
            layerIdx += 1
        }
        guard !tokenSlices.isEmpty else {
            throw .invalidRequestStructure(details: "theta state dict contains no non-empty floating tensors")
        }
        return ThetaTokenizedWeights(
            tokens: concatenated(tokenSlices, axis: 0),
            mask: concatenated(maskSlices, axis: 0),
            positions: concatenated(posSlices, axis: 0),
            keys: keys,
            shapes: shapes,
            dtypes: dtypes
        )
    }

    public static func makeWindows(
        from tokenized: ThetaTokenizedWeights,
        windowSize: Int = ThetaConfiguration.defaultWindowSize,
        tokenSize: Int = Self.tokenSize
    ) throws(BasaltError) -> [ThetaWindow] {
        guard windowSize > 0 else {
            throw .invalidRequestStructure(details: "theta windowSize must be positive")
        }
        let total = tokenized.tokens.dim(0)
        var windows: [ThetaWindow] = []
        var start = 0
        while start < total {
            let end = min(total, start + windowSize)
            let wTok = tokenized.tokens[start ..< end]
            let wMask = tokenized.mask[start ..< end]
            let wPos = tokenized.positions[start ..< end]
            let pad = windowSize - (end - start)
            if pad > 0 {
                let padTok = MLXArray.zeros([pad, tokenSize], dtype: wTok.dtype)
                let padMask = MLXArray.zeros([pad, tokenSize], dtype: .bool)
                let padPos = buildPadPositions(last: wPos[wPos.dim(0) - 1], pad: pad)
                windows.append(ThetaWindow(
                    tokens: concatenated([wTok, padTok], axis: 0),
                    mask: concatenated([wMask, padMask], axis: 0),
                    positions: concatenated([wPos, padPos], axis: 0)
                ))
            } else {
                windows.append(ThetaWindow(tokens: wTok, mask: wMask, positions: wPos))
            }
            start = end
        }
        return windows
    }

    public static func stitchWindows(
        _ windows: [ThetaWindow]
    ) throws(BasaltError) -> (tokens: MLXArray, mask: MLXArray, positions: MLXArray) {
        guard !windows.isEmpty else {
            throw .invalidRequestStructure(details: "theta cannot stitch an empty window list")
        }
        let allTok = concatenated(windows.map(\.tokens), axis: 0)
        let allMask = concatenated(windows.map(\.mask), axis: 0)
        let allPos = concatenated(windows.map(\.positions), axis: 0)
        let rowMask = any(allMask, axis: -1)
        eval(rowMask)
        let validFlags = rowMask.asArray(Bool.self)
        let validIndices = validFlags.enumerated().compactMap { $0.element ? Int32($0.offset) : nil }
        guard !validIndices.isEmpty else {
            throw .invalidRequestStructure(details: "theta stitched windows contain zero valid tokens")
        }
        let idx = MLXArray(validIndices)
        return (allTok[idx], allMask[idx], allPos[idx])
    }

    public static func detokenize(
        tokens: MLXArray,
        mask: MLXArray,
        positions: MLXArray,
        reference: [ThetaTensorSpec],
        tokenSize: Int = Self.tokenSize
    ) throws(BasaltError) -> [(key: String, array: MLXArray)] {
        let refTensors = reference.map { item in
            (item.key, MLXArray.zeros(item.shape, dtype: .float32))
        }
        let refTokenized = try tokenize(refTensors, tokenSize: tokenSize)
        eval(positions, refTokenized.positions)
        guard positions.shape == refTokenized.positions.shape else {
            throw .invalidRequestStructure(details: "theta detokenize position shape mismatch")
        }
        let posMatch = all(positions .== refTokenized.positions).item(Bool.self)
        guard posMatch else {
            throw .invalidRequestStructure(details: "theta positions do not follow reference token order")
        }
        eval(tokens, refTokenized.mask)
        let maskHost = refTokenized.mask.asArray(Bool.self)
        let tokenHost = tokens.asType(.float32).asArray(Float.self)
        var flatValues: [Float] = []
        flatValues.reserveCapacity(maskHost.count)
        for (idx, keep) in maskHost.enumerated() where keep {
            flatValues.append(tokenHost[idx])
        }
        return try rebuildTensors(flatValues: flatValues, reference: reference)
    }

    public static func normalizeSignal(
        _ vector: MLXArray,
        dim: Int,
        label: String
    ) throws(BasaltError) -> MLXArray {
        guard vector.ndim == 1, vector.size >= dim, dim > 0 else {
            throw .invalidRequestStructure(details: "\(label): expected 1D vector with at least \(dim) values")
        }
        let f32 = vector.asType(.float32)
        eval(f32)
        let allVals = f32.asArray(Float.self)
        guard allVals.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "\(label): expected finite values")
        }
        let prefix = Array(allVals.prefix(dim))
        let normSq = prefix.reduce(0.0) { $0 + Double($1) * Double($1) }
        let norm = Float(normSq.squareRoot())
        guard norm.isFinite else {
            throw .invalidRequestStructure(details: "\(label): non-finite norm")
        }
        if norm == 0, allVals.contains(where: { $0 != 0 }) {
            throw .invalidRequestStructure(details: "\(label): expected finite positive prefix norm")
        }
        let normalized = norm > 0 ? prefix.map { $0 / norm } : prefix
        return MLXArray(normalized, [dim])
    }
}

extension ThetaTokenizer {
    private static func sliceWide(
        _ w: MLXArray,
        layerIdx: Int,
        tokenSize: Int
    ) -> (tokens: MLXArray, mask: MLXArray, positions: MLXArray) {
        let channels = w.dim(0)
        let features = w.dim(1)
        let tokensPerChannel = (features + tokenSize - 1) / tokenSize
        let paddedWidth = tokensPerChannel * tokenSize
        let padCols = paddedWidth - features
        let wPadded = padCols > 0
            ? padded(w, widths: [IntOrPair(0), IntOrPair((0, padCols))])
            : w
        let tokens = wPadded.reshaped(-1, tokenSize).asType(.float32)
        let rowTrue = MLXArray(Array(repeating: true, count: features), [1, features])
        let rowMask = padCols > 0
            ? concatenated([rowTrue, MLXArray.zeros([1, padCols], dtype: .bool)], axis: 1)
            : rowTrue
        let mask = repeated(rowMask, count: channels, axis: 0).reshaped(-1, tokenSize)
        var posRows: [Int32] = []
        posRows.reserveCapacity(channels * tokensPerChannel * 3)
        for row in 0 ..< channels {
            for col in 0 ..< tokensPerChannel {
                posRows.append(Int32(layerIdx))
                posRows.append(Int32(row))
                posRows.append(Int32(col))
            }
        }
        let positions = MLXArray(posRows, [channels * tokensPerChannel, 3])
        return (tokens, mask, positions)
    }

    private static func slicePacked(
        _ w: MLXArray,
        layerIdx: Int,
        tokenSize: Int
    ) -> (tokens: MLXArray, mask: MLXArray, positions: MLXArray) {
        let flat = w.reshaped(-1)
        let numel = flat.size
        let nTokens = (numel + tokenSize - 1) / tokenSize
        let padCount = nTokens * tokenSize - numel
        let flatPadded = padCount > 0 ? padded(flat, widths: [IntOrPair((0, padCount))]) : flat
        let tokens = flatPadded.reshaped(nTokens, tokenSize).asType(.float32)
        let truePart = MLXArray(Array(repeating: true, count: numel), [numel])
        let maskFlat = padCount > 0
            ? concatenated([truePart, MLXArray.zeros([padCount], dtype: .bool)], axis: 0)
            : truePart
        let mask = maskFlat.reshaped(nTokens, tokenSize)
        var posRows: [Int32] = []
        posRows.reserveCapacity(nTokens * 3)
        for row in 0 ..< nTokens {
            posRows.append(Int32(layerIdx))
            posRows.append(Int32(row))
            posRows.append(Int32(0))
        }
        let positions = MLXArray(posRows, [nTokens, 3])
        return (tokens, mask, positions)
    }

    private static func buildPadPositions(last: MLXArray, pad: Int) -> MLXArray {
        eval(last)
        let vals = last.asArray(Int32.self)
        let layer = vals[0]
        let rowBase = vals[1]
        var rows: [Int32] = []
        rows.reserveCapacity(pad * 3)
        for offset in 1 ... pad {
            rows.append(layer)
            rows.append(rowBase + Int32(offset))
            rows.append(0)
        }
        return MLXArray(rows, [pad, 3])
    }

    private static func rebuildTensors(
        flatValues: [Float],
        reference: [ThetaTensorSpec]
    ) throws(BasaltError) -> [(key: String, array: MLXArray)] {
        var cursor = 0
        var out: [(key: String, array: MLXArray)] = []
        for item in reference where item.dtype.isFloatingPoint {
            let count = item.shape.reduce(1, *)
            guard count > 0 else { continue }
            guard cursor + count <= flatValues.count else {
                throw .invalidRequestStructure(details: "theta detokenize buffer underflow for '\(item.key)'")
            }
            let slice = Array(flatValues[cursor ..< (cursor + count)])
            cursor += count
            let tensor = MLXArray(slice, item.shape).asType(item.dtype)
            out.append((item.key, tensor))
        }
        guard cursor == flatValues.count else {
            throw .invalidRequestStructure(details: "theta detokenize buffer length mismatch")
        }
        return out
    }
}
