import Foundation
import MLX
import MLXNN

final class MirageZCRMSNorm: Module, UnaryLayer {
    @ParameterInfo(key: "scale") var scale: MLXArray
    let eps: Float

    init(dimensions: Int, eps: Float = 1e-6) {
        self.eps = eps
        self._scale.wrappedValue = MLXArray.zeros([dimensions], dtype: .float32)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xf = x.asType(.float32)
        let rms = sqrt(mean(xf * xf, axis: -1, keepDims: true) + eps)
        let scaled = (Float(1) + scale.asType(.float32)) * xf / rms
        return scaled.asType(x.dtype)
    }
}

enum MirageMath {
    static let engramSeed: UInt32 = 0x9E3779B9
    static let engramPrime: UInt32 = 0x01000193
    static let engramConvTaps = 4

    static func rmsUnit(_ x: MLXArray, eps: Float = 1e-6) -> MLXArray {
        let xf = x.asType(.float32)
        return xf * rsqrt(mean(xf * xf, axis: -1, keepDims: true) + eps)
    }

    static func walshSequency(_ x: MLXArray) -> MLXArray {
        let n = x.dim(-1)
        guard n >= 1, (n & (n - 1)) == 0 else { return x }
        let lead = Array(x.shape.dropLast())
        var cur = x.asType(.float32)
        var width = 1
        while width < n {
            let blocks = cur.reshaped(lead + [n / (2 * width), 2, width])
            let left = blocks[.ellipsis, 0, 0...]
            let signs = MLXArray((0 ..< width).map { $0.isMultiple(of: 2) ? Float(1) : Float(-1) })
            let right = blocks[.ellipsis, 1, 0...] * signs
            cur = stacked([left + right, left - right], axis: -1).reshaped(lead + [n])
            width *= 2
        }
        return (cur * (Float(1) / Float(n).squareRoot())).asType(x.dtype)
    }

    static func walshMatrix(size n: Int) -> MLXArray {
        var h = MLXArray([Float(1)]).reshaped(1, 1)
        var cur = 1
        let invSqrt2 = Float(1) / Float(2).squareRoot()
        while cur < n {
            let top = concatenated([h, h], axis: 1)
            let bot = concatenated([h, -h], axis: 1)
            h = concatenated([top, bot], axis: 0) * invSqrt2
            cur *= 2
        }
        return h
    }

    static func bandedIndexGrid(dim n: Int, kernel k: Int) -> MLXArray {
        var flat: [Int32] = []
        flat.reserveCapacity(n * k)
        for j in 0 ..< n {
            for t in 0 ..< k {
                flat.append(Int32(j + t))
            }
        }
        return MLXArray(flat).reshaped(n, k)
    }

    static func bandedApply(_ u: MLXArray, weights: MLXArray, indexGrid: MLXArray, radius: Int) -> MLXArray {
        let n = u.dim(-1)
        let k = weights.dim(-1)
        let lead = Array(u.shape.dropLast())
        let widths = Array(repeating: IntOrPair(0), count: max(0, u.ndim - 1)) + [IntOrPair((radius, radius))]
        let paddedU = padded(u, widths: widths)
        let gathered = paddedU.take(indexGrid.reshaped(-1), axis: -1).reshaped(lead + [n, k])
        return (gathered * weights.asType(u.dtype)).sum(axis: -1)
    }

    static func sinkhorn(_ logits: MLXArray, iterations: Int = 20) -> MLXArray {
        var logK = logits.asType(.float32)
        for _ in 0 ..< iterations {
            logK = logK - logSumExp(logK, axis: -1, keepDims: true)
            logK = logK - logSumExp(logK, axis: -2, keepDims: true)
        }
        return exp(logK)
    }

    static func shiftRight(_ x: MLXArray, offset: Int) -> MLXArray {
        guard offset > 0 else { return x }
        let seq = x.dim(1)
        var widths = Array(repeating: IntOrPair(0), count: x.ndim)
        widths[1] = IntOrPair((offset, 0))
        let paddedX = padded(x, widths: widths)
        return paddedX[0..., ..<seq]
    }

    static func engramIndices(tokens: MLXArray, orders: [Int], heads: Int, slots: Int) -> MLXArray {
        let u = tokens.asType(.uint32)
        let prime = MLXArray(engramPrime)
        let slotMod = MLXArray(UInt32(max(1, slots)))
        let shift15 = MLXArray(UInt32(15))
        var columns: [MLXArray] = []
        columns.reserveCapacity(orders.count * heads)
        for (oi, order) in orders.enumerated() {
            for h in 0 ..< heads {
                let seed = engramSeed &* UInt32(oi * heads + h + 1)
                var acc = MLXArray.full(u.shape, values: MLXArray(seed), dtype: .uint32)
                for j in 0 ..< order {
                    acc = (acc ^ shiftRight(u, offset: j)) * prime
                }
                acc = acc ^ (acc >> shift15)
                columns.append((acc % slotMod).asType(.int32))
            }
        }
        return stacked(columns, axis: -1)
    }

    static func apply2DRoPE(_ x: MLXArray, gridSize: Int, registers: Int, theta: Float) -> MLXArray {
        let headDim = x.dim(-1)
        let halfPair = headDim / 4
        guard halfPair > 0, x.dim(2) == registers + gridSize * gridSize else { return x }
        let regPart = registers > 0 ? x[0..., 0..., ..<registers, 0...] : nil
        let sp = x[0..., 0..., registers..., 0...]
        let invFreq = 1.0 / pow(MLXArray(theta), MLXArray(stride(from: 0, to: halfPair * 2, by: 2)).asType(.float32) / Float(halfPair * 2))
        let coords = MLXArray(0 ..< gridSize).asType(.float32)
        let gy = broadcast(coords.reshaped(gridSize, 1), to: [gridSize, gridSize]).reshaped(-1)
        let gx = broadcast(coords.reshaped(1, gridSize), to: [gridSize, gridSize]).reshaped(-1)
        let ay = (gy.expandedDimensions(axis: -1) * invFreq.expandedDimensions(axis: 0))
        let ax = (gx.expandedDimensions(axis: -1) * invFreq.expandedDimensions(axis: 0))
        let angles = concatenated([ay, ax], axis: -1).reshaped(1, 1, gridSize * gridSize, halfPair * 2)
        let cosA = cos(angles)
        let sinA = sin(angles)
        let rotDim = halfPair * 4
        let spRot = sp[0..., 0..., 0..., ..<rotDim].asType(.float32)
        let h2 = rotDim / 2
        let x1 = spRot[0..., 0..., 0..., ..<h2]
        let x2 = spRot[0..., 0..., 0..., h2...]
        let rotated = concatenated([x1 * cosA - x2 * sinA, x2 * cosA + x1 * sinA], axis: -1).asType(x.dtype)
        let spFull = rotDim < headDim ? concatenated([rotated, sp[0..., 0..., 0..., rotDim...]], axis: -1) : rotated
        return regPart.map { concatenated([$0, spFull], axis: 2) } ?? spFull
    }

    static func numpyPermutation(n: Int, seed: UInt32) -> [Int32] {
        var rng = MirageMT19937(seed: seed)
        var arr = (0 ..< n).map(Int32.init)
        if n <= 1 { return arr }
        for i in stride(from: n - 1, through: 1, by: -1) {
            let j = Int(rng.interval(UInt32(i)))
            arr.swapAt(i, j)
        }
        return arr
    }
}

private struct MirageMT19937 {
    private var mt = [UInt32](repeating: 0, count: 624)
    private var idx = 624

    init(seed: UInt32) {
        mt[0] = seed
        for i in 1 ..< 624 {
            let prev = mt[i - 1]
            mt[i] = 1_812_433_253 &* (prev ^ (prev >> 30)) &+ UInt32(i)
        }
    }

    mutating func nextUInt32() -> UInt32 {
        if idx >= 624 { twist() }
        var y = mt[idx]
        idx += 1
        y ^= (y >> 11)
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= (y >> 18)
        return y
    }

    mutating func interval(_ maxVal: UInt32) -> UInt32 {
        if maxVal == 0 { return 0 }
        var mask = maxVal
        mask |= mask >> 1
        mask |= mask >> 2
        mask |= mask >> 4
        mask |= mask >> 8
        mask |= mask >> 16
        while true {
            let value = nextUInt32() & mask
            if value <= maxVal { return value }
        }
    }

    private mutating func twist() {
        for i in 0 ..< 624 {
            let y = (mt[i] & 0x80000000) | (mt[(i + 1) % 624] & 0x7FFFFFFF)
            mt[i] = mt[(i + 397) % 624] ^ (y >> 1) ^ (y & 1 != 0 ? 0x9908B0DF : 0)
        }
        idx = 0
    }
}
