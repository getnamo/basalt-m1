import MLX
import MLXNN

extension Qwen4DecodeMetal {
    fileprivate static let mixer: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile { a in
        let (x, normWeight, downPre, downCodes, downScales, downOffsets) = (a[0], a[1], a[2], a[3], a[4], a[5])
        let (upPre, upCodes, upScales, upOffsets, injectionWeight) = (a[6], a[7], a[8], a[9], a[10])
        let dtype = x.dtype
        let pair = Qwen4DecodeMetal.normRotate(
            [x, normWeight, downPre], template: [("T", dtype)],
            grid: (128, 4, 1), threadGroup: (128, 1, 1),
            outputShapes: [x.shape, x.shape], outputDTypes: [dtype, dtype])
        let down = quantizedMM(
            pair[1], downCodes, scales: downScales, biases: downOffsets, transpose: true, groupSize: 64, bits: 4, mode: .affine)
        let rotated = Qwen4DecodeMetal.siluRotate(
            [down, upPre], template: [("T", dtype)], grid: (32, 4, 1), threadGroup: (32, 4, 1),
            outputShapes: [down.shape], outputDTypes: [dtype])[0]
        let mixed = Qwen4DecodeMetal.mix(
            [rotated, upCodes, upScales, upOffsets, pair[0]], template: [("T", dtype)],
            grid: (32, 2048, 1), threadGroup: (32, 4, 1),
            outputShapes: [[1, 1, 2048]], outputDTypes: [dtype])[0]
        let injection = Qwen4FusedOps.scaledTwoSigmoidGPU(matmul(pair[0], injectionWeight.T), scale: 0.25)!
        return [mixed, injection]
    }
}

extension MACaQQuantizedLinear {
    func affineDecodeWeights(width: Int, rows: Int) -> [MLXArray]? {
        guard !training, activationMode == .fp16, !useSmallMKernel, !useQ3Kernel,
              bits == 4, groupSize == 64, hadamardBlock == 64, mode == .affine,
              rowScale == nil, bias == nil, globalScale == nil, levels == nil, codebook == nil,
              let biases, weight.dtype == .uint32, weight.shape == [rows, width / 8],
              scales.dtype == .bfloat16, scales.shape == [rows, width / 64],
              biases.dtype == .bfloat16, biases.shape == scales.shape,
              preScale.dtype == .bfloat16, preScale.shape == [width] else { return nil }
        return [preScale, weight, scales, biases]
    }
}

extension Qwen4GatedResidual {
    func decodeMix(_ x: MLXArray) -> (mixed: MLXArray, injectionWeights: MLXArray?)? {
        guard !training, hcCount == 4, hiddenSize == 2048, hcNorm.groupSize == 2048, hcNorm.eps == 1e-6,
              x.dtype == .bfloat16, x.shape == [1, 1, 8192], Device.defaultDevice() == .gpu,
              hcNorm.weight.dtype == .bfloat16, hcNorm.weight.shape == [8192],
              let inject = blockInjectWeight, type(of: inject) == Linear.self, inject.bias == nil,
              inject.weight.shape == [4, 8192], inject.weight.dtype == .bfloat16,
              let down = inputMixWeightDown as? MACaQQuantizedLinear,
              let up = inputMixWeightUp as? MACaQQuantizedLinear,
              let d = down.affineDecodeWeights(width: 8192, rows: 256),
              let u = up.affineDecodeWeights(width: 256, rows: 8192) else { return nil }
        let outputs = Qwen4DecodeMetal.mixer([x, hcNorm.weight] + d + u + [inject.weight])
        return (outputs[0], outputs[1])
    }
}
