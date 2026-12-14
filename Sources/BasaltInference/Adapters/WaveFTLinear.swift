import Foundation
import MLX
import MLXNN
import BasaltCore

public enum WaveletTransform2D: Sendable {
    private static let invSqrt2 = Float(1.0) / Float(2.0).squareRoot()
    private static let db2Scale = Float(1.0) / (Float(4.0) * Float(2.0).squareRoot())
    private static let db2H0 = (Float(1.0) + Float(3.0).squareRoot()) * db2Scale
    private static let db2H1 = (Float(3.0) + Float(3.0).squareRoot()) * db2Scale
    private static let db2H2 = (Float(3.0) - Float(3.0).squareRoot()) * db2Scale
    private static let db2H3 = (Float(1.0) - Float(3.0).squareRoot()) * db2Scale

    public static func nextPowerOfTwo(_ n: Int) -> Int {
        guard n > 1 else { return 1 }
        var p = 1
        while p < n { p <<= 1 }
        return p
    }

    public static func maxLevels(height: Int, width: Int) -> Int {
        var levels = 0
        var h = height
        var w = width
        while h >= 2 && w >= 2 && h.isMultiple(of: 2) && w.isMultiple(of: 2) {
            levels += 1
            h /= 2
            w /= 2
        }
        return levels
    }

    private static func rollAxis0(_ x: MLXArray, shift: Int) -> MLXArray {
        let len = x.dim(0)
        guard len > 1 else { return x }
        let s = ((shift % len) + len) % len
        guard s != 0 else { return x }
        let split = len - s
        return concatenated([x[split..<len], x[0..<split]], axis: 0)
    }

    private static func dwt1DAxis0(_ x: MLXArray, family: WaveletFamily) -> (approx: MLXArray, detail: MLXArray) {
        let len = x.dim(0)
        let half = len / 2
        let reshaped = x.reshaped([half, 2, -1])
        let e = reshaped[0..., 0, 0...].reshaped([half, x.dim(1)])
        let o = reshaped[0..., 1, 0...].reshaped([half, x.dim(1)])
        switch family {
        case .haar:
            return ((e + o) * invSqrt2, (e - o) * invSqrt2)
        case .db2:
            let eNext = rollAxis0(e, shift: -1)
            let oNext = rollAxis0(o, shift: -1)
            let approx = db2H0 * e + db2H1 * o + db2H2 * eNext + db2H3 * oNext
            let detail = db2H3 * e - db2H2 * o + db2H1 * eNext - db2H0 * oNext
            return (approx, detail)
        }
    }

    private static func idwt1DAxis0(approx: MLXArray, detail: MLXArray, family: WaveletFamily) -> MLXArray {
        let half = approx.dim(0)
        let cols = approx.dim(1)
        let e: MLXArray
        let o: MLXArray
        switch family {
        case .haar:
            e = (approx + detail) * invSqrt2
            o = (approx - detail) * invSqrt2
        case .db2:
            let aPrev = rollAxis0(approx, shift: 1)
            let dPrev = rollAxis0(detail, shift: 1)
            e = db2H0 * approx + db2H2 * aPrev + db2H3 * detail + db2H1 * dPrev
            o = db2H1 * approx + db2H3 * aPrev - db2H2 * detail - db2H0 * dPrev
        }
        return stacked([e, o], axis: 1).reshaped([half * 2, cols])
    }

    private static func decomposeLevel(_ x: MLXArray, family: WaveletFamily) -> (ll: MLXArray, lh: MLXArray, hl: MLXArray, hh: MLXArray) {
        let (lowR, highR) = dwt1DAxis0(x, family: family)
        let (llT, lhT) = dwt1DAxis0(lowR.T, family: family)
        let (hlT, hhT) = dwt1DAxis0(highR.T, family: family)
        return (llT.T, lhT.T, hlT.T, hhT.T)
    }

    private static func reconstructLevel(ll: MLXArray, lh: MLXArray, hl: MLXArray, hh: MLXArray, family: WaveletFamily) -> MLXArray {
        let lowR = idwt1DAxis0(approx: ll.T, detail: lh.T, family: family).T
        let highR = idwt1DAxis0(approx: hl.T, detail: hh.T, family: family).T
        return idwt1DAxis0(approx: lowR, detail: highR, family: family)
    }

    public static func dwt2D(_ input: MLXArray, family: WaveletFamily, levels: Int? = nil) -> MLXArray {
        let x = input.asType(.float32)
        let maxL = maxLevels(height: x.dim(0), width: x.dim(1))
        let count = min(levels ?? maxL, maxL)
        guard count > 0 else { return x }
        let (ll, lh, hl, hh) = decomposeLevel(x, family: family)
        let llNext = dwt2D(ll, family: family, levels: count - 1)
        let top = concatenated([llNext, lh], axis: 1)
        let bot = concatenated([hl, hh], axis: 1)
        return concatenated([top, bot], axis: 0)
    }

    public static func idwt2D(_ coeffs: MLXArray, family: WaveletFamily, levels: Int? = nil) -> MLXArray {
        let c = coeffs.asType(.float32)
        let maxL = maxLevels(height: c.dim(0), width: c.dim(1))
        let count = min(levels ?? maxL, maxL)
        guard count > 0 else { return c }
        let h2 = c.dim(0) / 2
        let w2 = c.dim(1) / 2
        let llSub = c[0..<h2, 0..<w2]
        let lh = c[0..<h2, w2..<c.dim(1)]
        let hl = c[h2..<c.dim(0), 0..<w2]
        let hh = c[h2..<c.dim(0), w2..<c.dim(1)]
        let ll = idwt2D(llSub, family: family, levels: count - 1)
        return reconstructLevel(ll: ll, lh: lh, hl: hl, hh: hh, family: family)
    }
}

public struct WaveFTPlan {
    public let flatIndices: MLXArray
    public let paddedH: Int
    public let paddedW: Int
    public let outDim: Int
    public let inDim: Int
    public let family: WaveletFamily
}

public enum WaveFTMath: Sendable {
    public static let trainableKeys: Set<String> = ["wave_coeffs"]

    static func paddedDimensions(outDim: Int, inDim: Int) -> (paddedH: Int, paddedW: Int) {
        (max(2, WaveletTransform2D.nextPowerOfTwo(outDim)), max(2, WaveletTransform2D.nextPowerOfTwo(inDim)))
    }

    static func buildPlan(
        outDim: Int,
        inDim: Int,
        count: Int,
        seed: UInt64,
        family: WaveletFamily
    ) -> WaveFTPlan {
        let (paddedH, paddedW) = paddedDimensions(outDim: outDim, inDim: inDim)
        let totalPadded = paddedH * paddedW
        let sampled = BasisLayerSupport.sampleUniqueIndices(count: min(count, totalPadded), total: totalPadded, seed: seed)
        return WaveFTPlan(
            flatIndices: MLXArray(sampled.map(Int32.init)),
            paddedH: paddedH,
            paddedW: paddedW,
            outDim: outDim,
            inDim: inDim,
            family: family
        )
    }

    static func materializeDelta(waveCoeffs: MLXArray, plan: WaveFTPlan, scale: Float) -> MLXArray {
        guard plan.flatIndices.size > 0 else {
            return MLXArray.zeros([plan.outDim, plan.inDim], dtype: .float32)
        }
        let grid = MLXArray.zeros([plan.paddedH * plan.paddedW], dtype: .float32)
            .at[plan.flatIndices].add(waveCoeffs.asType(.float32))
            .reshaped([plan.paddedH, plan.paddedW])
        let spatial = WaveletTransform2D.idwt2D(grid, family: plan.family)
        return MLXArray(scale) * spatial[0..<plan.outDim, 0..<plan.inDim]
    }

    static func wrappedModule(
        linear: Linear,
        config: SparseWeightConfig,
        layerSeed: UInt64
    ) throws(BasaltError) -> any ParameterEfficientLayer {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedWaveFTLinear(linear: quantized, config: config, layerSeed: layerSeed)
        }
        if linear is any Quantized {
            throw .invalidRequestStructure(details: "waveft: unsupported quantized linear layer \(type(of: linear))")
        }
        return try WaveFTLinear(linear: linear, config: config, layerSeed: layerSeed)
    }
}

public final class WaveFTLinear: Linear, ParameterEfficientLayer {
    public let config: SparseWeightConfig
    public var loraEnabled: Bool = true
    public var adapterScale: Float { config.scale }
    @ParameterInfo(key: "wave_coeffs") public var waveCoeffs: MLXArray
    public let plan: WaveFTPlan

    public init(linear: Linear, config: SparseWeightConfig, layerSeed: UInt64? = nil) throws(BasaltError) {
        let (outDim, inDim) = linear.shape
        try config.validate(inputDim: inDim, outputDim: outDim, prefix: "waveft")
        let count = config.resolvedEntryCount(inputDim: inDim, outputDim: outDim)
        self.config = config
        self.plan = WaveFTMath.buildPlan(outDim: outDim, inDim: inDim, count: count, seed: layerSeed ?? config.seed, family: config.wavelet)
        self._waveCoeffs.wrappedValue = MLXArray.zeros([count], dtype: .float32)
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: WaveFTMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        WaveFTMath.materializeDelta(waveCoeffs: waveCoeffs, plan: plan, scale: config.scale)
    }

    public func fused() -> Module {
        BasisLayerSupport.fusedDenseLinear(linear: self, deltaWeight: materializeDeltaWeight())
    }

    public func reverted() -> Module {
        Linear(weight: weight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = x.asType(weight.dtype)
        let y = super.callAsFunction(baseInput)
        guard loraEnabled, plan.flatIndices.size > 0 else { return y }
        let delta = matmul(baseInput.asType(.float32), materializeDeltaWeight().T)
        return y + delta.asType(y.dtype)
    }
}

public final class QuantizedWaveFTLinear: QuantizedLinear, ParameterEfficientLayer {
    public let config: SparseWeightConfig
    public var loraEnabled: Bool = true
    public var adapterScale: Float { config.scale }
    @ParameterInfo(key: "wave_coeffs") public var waveCoeffs: MLXArray
    public let plan: WaveFTPlan
    private let baseExtras: QuantizedAdapterExtras

    public init(linear: QuantizedLinear, config: SparseWeightConfig, layerSeed: UInt64? = nil) throws(BasaltError) {
        let (outDim, inDim) = linear.shape
        try config.validate(inputDim: inDim, outputDim: outDim, prefix: "waveft")
        let count = config.resolvedEntryCount(inputDim: inDim, outputDim: outDim)
        self.config = config
        self.baseExtras = QuantizedAdapterExtras(bias: linear.bias, globalScale: linear.globalScale)
        self.plan = WaveFTMath.buildPlan(outDim: outDim, inDim: inDim, count: count, seed: layerSeed ?? config.seed, family: config.wavelet)
        self._waveCoeffs.wrappedValue = MLXArray.zeros([count], dtype: .float32)
        super.init(weight: linear.weight, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: WaveFTMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        WaveFTMath.materializeDelta(waveCoeffs: waveCoeffs, plan: plan, scale: config.scale)
    }

    public func fused() -> Module {
        BasisLayerSupport.fusedQuantizedLinear(self, extras: baseExtras, deltaWeight: materializeDeltaWeight())
    }

    public func reverted() -> Module {
        baseExtras.revertedLinear(layer: self)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = BasisLayerSupport.quantizedForwardInput(x, scales: scales)
        let y = baseExtras.apply(to: super.callAsFunction(baseInput))
        guard loraEnabled, plan.flatIndices.size > 0 else { return y }
        let delta = matmul(baseInput.asType(.float32), materializeDeltaWeight().T)
        return y + delta.asType(y.dtype)
    }
}
