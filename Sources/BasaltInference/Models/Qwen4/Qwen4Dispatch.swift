import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4Dispatch {
    static let enabled = ProcessInfo.processInfo.environment["BASALT_QWEN4_DISPATCH"] == "1"

    struct Projection {
        let preScale: MLXArray
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray

        init(_ inputs: [MLXArray], at index: Int) {
            preScale = inputs[index]
            weight = inputs[index + 1]
            scales = inputs[index + 2]
            biases = inputs[index + 3]
        }

        func multiply(_ rotated: MLXArray) -> MLXArray {
            quantizedMM(rotated, weight, scales: scales, biases: biases, transpose: true, groupSize: 64, bits: 4, mode: .affine)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            multiply(MACaQFusedKernels.blockHadamard(x, scaleVector: preScale, blockSize: 64))
        }
    }

    fileprivate static let shared: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile { a in
        let gate = Projection(a, at: 1)(a[0])
        let up = Projection(a, at: 5)(a[0])
        return [Projection(a, at: 9)(silu(gate) * up)]
    }

    fileprivate static let delta: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile { a in
        let (x, prior, state, conv, norm) = (a[0], a[1], a[2], a[3], a[4])
        let (betaWeight, aWeight, aLog, dtBias) = (a[5], a[6], a[7], a[8])
        let qkv = Projection(a, at: 9)(x)
        let z = Projection(a, at: 13)(x).reshaped(1, 1, 32, 128)
        let beta = matmul(x, betaWeight.T)
        let alpha = matmul(x, aWeight.T)
        let parts = Qwen4DeltaFusion.prepare(qkv, prior, conv)
        let (y, next) = gatedDeltaUpdate(
            q: parts[0], k: parts[1], v: parts[2], a: alpha, b: beta,
            aLog: aLog, dtBias: dtBias, state: state, useKernel: true)
        let out = Projection(a, at: 17)
        let rotated = Qwen4DeltaFusion.rotate(y, z, norm, out.preScale)
        return [out.multiply(rotated), parts[3], next]
    }
}

extension Qwen4MLP {
    func decodeShared(_ x: MLXArray) -> MLXArray? {
        guard !training, x.shape == [1, 1, 2048], x.dtype == .bfloat16, Device.defaultDevice() == .gpu,
              let g = (gateProj as? MACaQQuantizedLinear)?.affineDecodeWeights(width: 2048, rows: 512),
              let u = (upProj as? MACaQQuantizedLinear)?.affineDecodeWeights(width: 2048, rows: 512),
              let d = (downProj as? MACaQQuantizedLinear)?.affineDecodeWeights(width: 512, rows: 2048) else { return nil }
        return Qwen4Dispatch.shared([x] + g + u + d)[0]
    }
}

extension Qwen4GatedDeltaNet {
    private var supportsDeltaFusion: Bool {
        hiddenSize == 2048 && numKHeads == 16 && numVHeads == 32 && headKDim == 128 && headVDim == 128 &&
            convKernelSize == 4 && conv1d.bias == nil && conv1d.groups == 8192 && conv1d.padding == 0 &&
            conv1d.stride == 1 && conv1d.dilation == 1 && conv1d.weight.shape == [8192, 4, 1] &&
            norm.eps == 1e-6 && norm.useSigmoid && norm.weight.shape == [128] &&
            aLog.shape == [32] && dtBias.shape == [32]
    }

    private func supportsGate(_ projection: Linear) -> Bool {
        type(of: projection) == Linear.self && projection.bias == nil &&
            projection.weight.shape == [32, 2048] && projection.weight.dtype == .bfloat16
    }

    func decodeDelta(_ x: MLXArray, cache: Qwen4GDNCache) -> MLXArray? {
        guard !training, x.shape == [1, 1, 2048], x.dtype == .bfloat16, Device.defaultDevice() == .gpu, supportsDeltaFusion,
              let prior = cache[0], prior.shape == [1, 3, 8192], prior.dtype == x.dtype,
              let state = cache[1], state.shape == [1, 32, 128, 128], state.dtype == .float32,
              supportsGate(inProjA), supportsGate(inProjB),
              norm.weight.dtype == x.dtype, conv1d.weight.dtype == x.dtype,
              let q = (inProjQKV as? MACaQQuantizedLinear)?.affineDecodeWeights(width: 2048, rows: 8192),
              let z = (inProjZ as? MACaQQuantizedLinear)?.affineDecodeWeights(width: 2048, rows: 4096),
              let o = (outProj as? MACaQQuantizedLinear)?.affineDecodeWeights(width: 4096, rows: 2048) else { return nil }
        let fixed = [x, prior, state, conv1d.weight, norm.weight, inProjB.weight, inProjA.weight, aLog, dtBias]
        let output = Qwen4Dispatch.delta(fixed + q + z + o)
        cache[0] = output[1]
        cache[1] = output[2]
        cache.advance(1)
        return output[0]
    }
}
