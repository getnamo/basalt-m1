import Foundation
import MLX
import MLXNN
import BasaltCore

public final class SparseAutoencoderModule: Module {
    public static let jumpReLUBandwidth: Float = 0.05
    public static let minLogThreshold: Float = Float(Foundation.log(Double(SARMSparsityMode.jumpThresholdMin)))
    public static let maxLogThreshold: Float = Float(Foundation.log(Double(SARMSparsityMode.jumpThresholdMax)))

    @ModuleInfo(key: "encoder") public var encoder: Linear
    @ModuleInfo(key: "decoder") public var decoder: Linear
    @ParameterInfo(key: "pre_bias") public var preBias: MLXArray
    @ParameterInfo(key: "log_threshold") public var logThreshold: MLXArray?

    public let inputDim: Int
    public let saeDim: Int
    public let sparsityMode: SARMSparsityMode

    public init(inputDim: Int, saeDim: Int, sparsityMode: SARMSparsityMode = .topK(32)) {
        self.inputDim = inputDim
        self.saeDim = saeDim
        self.sparsityMode = sparsityMode
        _encoder.wrappedValue = Linear(inputDim, saeDim, bias: true)
        _decoder.wrappedValue = Linear(saeDim, inputDim, bias: false)
        _preBias.wrappedValue = MLXArray.zeros([inputDim], dtype: .float32)
        switch sparsityMode {
        case .topK:
            _logThreshold.wrappedValue = nil
        case .jumpReLU(let initialThreshold):
            let clamped = Self.clampedLogThreshold(initialThreshold)
            _logThreshold.wrappedValue = MLXArray(Array(repeating: clamped, count: saeDim))
        }
        super.init()
        projectDecoderColumnsToUnitNorm()
        eval(self)
    }

    public func encode(_ x: MLXArray) -> MLXArray {
        let x32 = x.asType(.float32)
        let centered = x32 - preBias.asType(.float32)
        let preAct = relu(encoder(centered).asType(.float32))
        switch sparsityMode {
        case .topK(let k):
            return applyTopK(preAct, k: k)
        case .jumpReLU(let initialThreshold):
            return applyJumpReLU(preAct, fallbackThreshold: initialThreshold)
        }
    }

    public func decode(_ z: MLXArray) -> MLXArray {
        decoder(z.asType(.float32)).asType(.float32) + preBias.asType(.float32)
    }

    public func callAsFunction(_ x: MLXArray) -> (latents: MLXArray, reconstruction: MLXArray) {
        let z = encode(x)
        return (z, decode(z))
    }

    public func projectDecoderColumnsToUnitNorm() {
        let w = decoder.weight.asType(.float32)
        let sumSq = sum(w * w, axis: 0, keepDims: true)
        let denom = maximum(sqrt(sumSq), MLXArray(Float(1e-12)))
        let normalized = w / denom
        decoder.update(parameters: ModuleParameters.unflattened(["weight": normalized]))
    }

    public func decoderDirection(forFeature index: Int) throws(BasaltError) -> [Float] {
        guard (0 ..< saeDim).contains(index) else {
            throw .invalidRequestStructure(details: "sarm: feature index \(index) out of range 0..<\(saeDim)")
        }
        let col = decoder.weight[0..., index].asType(.float32)
        let sumSq = sum(col * col)
        let unit = col / maximum(sqrt(sumSq), MLXArray(Float(1e-12)))
        eval(unit)
        return unit.asArray(Float.self)
    }

    public func currentJumpThresholds() -> MLXArray? {
        guard case .jumpReLU = sparsityMode, let logThreshold else { return nil }
        return exp(clip(logThreshold.asType(.float32), min: Self.minLogThreshold, max: Self.maxLogThreshold))
    }

    private func applyTopK(_ preAct: MLXArray, k: Int) -> MLXArray {
        let clampedK = max(1, min(k, saeDim))
        guard clampedK < saeDim else { return preAct }
        let topIdx = stopGradient(argPartition(-preAct, kth: clampedK - 1, axis: -1)[.ellipsis, ..<clampedK])
        let zeros = MLXArray.zeros(preAct.shape, dtype: .float32)
        let ones = MLXArray.ones(topIdx.shape, dtype: .float32)
        let mask = stopGradient(putAlong(zeros, topIdx, values: ones, axis: -1))
        return preAct * mask
    }

    private func applyJumpReLU(_ preAct: MLXArray, fallbackThreshold: Float) -> MLXArray {
        let rawLog = logThreshold?.asType(.float32)
            ?? MLXArray(Array(repeating: Self.clampedLogThreshold(fallbackThreshold), count: saeDim))
        let theta = exp(clip(rawLog, min: Self.minLogThreshold, max: Self.maxLogThreshold))
        let hardMask = (preAct .> theta).asType(.float32)
        let softMask = sigmoid((stopGradient(preAct) - theta) / Self.jumpReLUBandwidth)
        let steMask = stopGradient(hardMask - softMask) + softMask
        return preAct * steMask
    }

    static func clampedLogThreshold(_ value: Float) -> Float {
        let safe = value.isFinite
            ? min(SARMSparsityMode.jumpThresholdMax, max(SARMSparsityMode.jumpThresholdMin, value))
            : Float(0.1)
        return Float(Foundation.log(Double(safe)))
    }
}
