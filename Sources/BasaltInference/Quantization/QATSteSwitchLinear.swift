import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package final class QATSteSwitchLinear: SwitchLinear {
    package enum Origin {
        case quantized(mode: QuantizationMode, scaleDType: DType, globalScale: MLXArray?)
        case nf4
        case macaq(hadamardBlock: Int, preScale: MLXArray, levels: MLXArray?, scaleDType: DType)
    }

    package let grid: QATGridSpec
    package let activationMode: QATActivationMode
    package let origin: Origin
    package let savedBias: MLXArray?

    package init?(wrapping module: Module, maxExperts: Int, activationMode: QATActivationMode = .w4a16) {
        self.activationMode = activationMode
        let params = Dictionary(uniqueKeysWithValues: module.parameters().flattened())
        guard let rawW = params["weight"], rawW.ndim == 3, rawW.dim(0) <= max(1, maxExperts) else { return nil }
        self.savedBias = params["bias"]
        if let macs = module as? MACaQSwitchLinear, let inferred = Self.inferMACaQGrid(macs) {
            self.grid = inferred
            let preCopy = macs.preScale + MLXArray(0, dtype: macs.preScale.dtype)
            let lvCopy = macs.levels.map { $0 + MLXArray(0, dtype: $0.dtype) }
            let denseRot = Self.dequantizeMACaQSwitch(macs, weight: rawW)
            eval(denseRot, preCopy)
            if let lvCopy { eval(lvCopy) }
            self.origin = .macaq(hadamardBlock: macs.hadamardBlock, preScale: preCopy, levels: lvCopy, scaleDType: macs.scales.dtype)
            super.init(inputDims: denseRot.dim(2), outputDims: denseRot.dim(1), numExperts: denseRot.dim(0), weight: denseRot, bias: savedBias)
        } else if let nf4s = module as? NF4SwitchLinear, let scales = params["scales"] {
            self.grid = QATGridSpec(kind: .nf4, bits: 4, groupSize: nf4s.groupSize)
            let dense = NF4Metal.dequantized(rawW, scales: scales, groupSize: nf4s.groupSize, dtype: .float32)
            eval(dense)
            self.origin = .nf4
            super.init(inputDims: dense.dim(2), outputDims: dense.dim(1), numExperts: dense.dim(0), weight: dense, bias: savedBias)
        } else if let qs = module as? QuantizedSwitchLinear, let scales = params["scales"], let inferred = Self.inferQuantizedGrid(qs) {
            self.grid = inferred
            let quant = BaseConfiguration.Quantization(groupSize: qs.groupSize, bits: qs.bits, mode: qs.mode)
            let dense = UniversalSourceReader.dequantizeWithGlobalScale(
                rawW, scales: scales, biases: params["biases"], globalScale: qs.globalScale, quantization: quant, dtype: .float32)
            eval(dense)
            let gsCopy = qs.globalScale.map { $0 + MLXArray(0, dtype: $0.dtype) }
            if let gsCopy { eval(gsCopy) }
            self.origin = .quantized(mode: qs.mode, scaleDType: scales.dtype, globalScale: gsCopy)
            super.init(inputDims: dense.dim(2), outputDims: dense.dim(1), numExperts: dense.dim(0), weight: dense, bias: savedBias)
        } else {
            return nil
        }
        self.freeze()
        try? self.unfreeze(keys: ["weight"], strict: false)
    }

    override package func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        let act = QATFakeQuantizer.fakeQuantizeActivation(x, mode: activationMode)
        let params = parameters()
        guard case .value(let w)? = params["weight"] else { return x }
        let input: MLXArray
        let wHat: MLXArray
        switch origin {
        case .macaq(let blk, let preScale, let levels, let scaleDType):
            input = MACaQFusedKernels.differentiableSwitchHadamard(act, indices: indices, preScale: preScale, blockSize: blk)
            wHat = Self.fakeQuantizeMACaQ(w, grid: grid, levels: levels, scaleDType: scaleDType)
        case .quantized(_, let scaleDType, _):
            input = act
            wHat = QATFakeQuantizer.fakeQuantize(w, grid: grid, scaleDType: scaleDType)
        case .nf4:
            input = act
            wHat = QATFakeQuantizer.fakeQuantize(w, grid: grid)
        }
        var out = MLX.gatherMM(input.asType(.float32), wHat.asType(.float32).swappedAxes(-1, -2), rhsIndices: indices, sortedIndices: sortedIndices)
            .asType(x.dtype)
        if case .value(let b)? = params["bias"] {
            out = out + expandedDimensions(b[indices], axis: -2).asType(x.dtype)
        }
        return out
    }

    package func repackedLayer() -> Module {
        let params = parameters()
        let w = (params["weight"].flatMap { if case .value(let arr) = $0 { return arr } else { return nil } })
            ?? MLXArray.zeros([1, 1, grid.groupSize], dtype: .float32)
        switch origin {
        case .quantized(let mode, let scaleDType, let globalScale):
            if mode == .nvfp4 {
                if globalScale != nil {
                    let (wq, scales, rawGlobal) = WeightConverter.quantizedNVFP4(w)
                    return QuantizedSwitchLinear(
                        weight: wq, scales: scales, biases: nil, bias: savedBias,
                        inputDims: w.dim(2), outputDims: w.dim(1), numExperts: w.dim(0),
                        groupSize: 16, bits: 4, mode: .nvfp4, globalScale: rawGlobal)
                }
                let (wq, scales, biases) = MLX.quantized(w.asType(.bfloat16), groupSize: 16, bits: 4, mode: .nvfp4)
                return QuantizedSwitchLinear(
                    weight: wq, scales: scales, biases: biases, bias: savedBias,
                    inputDims: w.dim(2), outputDims: w.dim(1), numExperts: w.dim(0),
                    groupSize: 16, bits: 4, mode: .nvfp4, globalScale: nil)
            }
            let src = mode == .affine ? w.asType(scaleDType) : w.asType(.bfloat16)
            let (wq, scales, biases) = MLX.quantized(src, groupSize: grid.groupSize, bits: grid.bits, mode: mode)
            return QuantizedSwitchLinear(
                weight: wq, scales: scales, biases: biases, bias: savedBias,
                inputDims: w.dim(2), outputDims: w.dim(1), numExperts: w.dim(0),
                groupSize: grid.groupSize, bits: grid.bits, mode: mode, globalScale: nil)
        case .nf4:
            let sw = SwitchLinear(inputDims: w.dim(2), outputDims: w.dim(1), numExperts: w.dim(0), weight: w, bias: savedBias)
            return NF4SwitchLinear(sw, groupSize: grid.groupSize)
        case .macaq(let blk, let preScale, let levels, let scaleDType):
            let qMode: QuantizationMode = grid.kind == .macaqMXFP4 ? .mxfp4 : .affine
            var spec = MACaQLayerSpec(bits: grid.bits, groupSize: grid.groupSize, mode: qMode, hadamardBlock: blk)
            spec.scaleDType = "\(scaleDType)"
            spec.hasBias = savedBias != nil
            if levels != nil { spec.levels = true }
            let packed = packMACaQSwitch(w: w, levels: levels, qMode: qMode, scaleDType: scaleDType)
            let geo = MACaQSwitchGeometry(experts: w.dim(0), outputs: w.dim(1), inputs: w.dim(2))
            return MACaQSwitchLinear(geometry: geo, packed: packed, bias: savedBias, preScale: preScale, spec: spec)
        }
    }

    private func packMACaQSwitch(w: MLXArray, levels: MLXArray?, qMode: QuantizationMode, scaleDType: DType) -> MACaQPackedWeights {
        if let levels {
            let experts = (0 ..< w.dim(0)).map { e -> LearnedLevelsWeights in
                let lv = levels.ndim == 2 ? levels[e] : levels
                return LearnedLevelsMetal.quantized(w[e], levels: lv, groupSize: grid.groupSize)
            }
            let biases = experts.first?.biases != nil ? stacked(experts.compactMap(\.biases), axis: 0).asType(scaleDType) : nil
            return MACaQPackedWeights(
                weight: stacked(experts.map(\.codes), axis: 0),
                scales: stacked(experts.map(\.scales), axis: 0).asType(scaleDType),
                biases: biases,
                levels: levels)
        }
        return MACaQPackedWeights.quantized(
            w, groupSize: grid.groupSize, bits: grid.bits, mode: qMode, scaleDType: scaleDType)
    }

    private static func fakeQuantizeMACaQ(
        _ w: MLXArray,
        grid: QATGridSpec,
        levels: MLXArray?,
        scaleDType: DType
    ) -> MLXArray {
        guard let levels, levels.ndim == 2, w.ndim == 3 else {
            return QATFakeQuantizer.fakeQuantize(
                w, grid: grid, preScale: nil, levels: levels, alreadyRotated: true, scaleDType: scaleDType)
        }
        let slices = (0 ..< w.dim(0)).map { e in
            QATFakeQuantizer.fakeQuantize(
                w[e], grid: grid, preScale: nil, levels: levels[e], alreadyRotated: true, scaleDType: scaleDType)
        }
        return stacked(slices, axis: 0)
    }

    private static func inferQuantizedGrid(_ qs: QuantizedSwitchLinear) -> QATGridSpec? {
        switch qs.mode {
        case .mxfp4: return QATGridSpec(kind: .mxfp4, bits: 4, groupSize: 32)
        case .nvfp4: return QATGridSpec(kind: .nvfp4, bits: 4, groupSize: 16)
        case .affine: return QATGridSpec(kind: .affine, bits: qs.bits, groupSize: qs.groupSize)
        case .mxfp8: return QATGridSpec(kind: .affine, bits: 8, groupSize: qs.groupSize)
        }
    }

    private static func inferMACaQGrid(_ macs: MACaQSwitchLinear) -> QATGridSpec? {
        guard macs.codebook == nil else { return nil }
        if macs.levels != nil {
            return QATGridSpec(kind: .macaqLearnedLevels, bits: 4, groupSize: macs.groupSize, hadamardBlock: macs.hadamardBlock)
        }
        if macs.mode == .mxfp4 {
            return QATGridSpec(kind: .macaqMXFP4, bits: 4, groupSize: 32, hadamardBlock: macs.hadamardBlock)
        }
        return QATGridSpec(kind: .macaqAffine, bits: macs.bits, groupSize: macs.groupSize, hadamardBlock: macs.hadamardBlock)
    }

    private static func dequantizeMACaQSwitch(_ macs: MACaQSwitchLinear, weight: MLXArray) -> MLXArray {
        guard let levels = macs.levels else {
            return dequantized(weight, scales: macs.scales, biases: macs.biases, groupSize: macs.groupSize, bits: macs.bits, mode: macs.mode, dtype: .float32)
        }
        let slices = (0 ..< weight.dim(0)).map { e -> MLXArray in
            let lv = levels.ndim == 2 ? levels[e] : levels
            let lw = LearnedLevelsWeights(
                codes: weight[e], scales: macs.scales[e], biases: macs.biases?[e], levels: lv, groupSize: macs.groupSize)
            return LearnedLevelsMetal.dequantized(lw, dtype: .float32)
        }
        return stacked(slices, axis: 0)
    }
}
