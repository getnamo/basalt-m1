import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum QATLayerCodec {
    private static let nvfp4Quant = BaseConfiguration.Quantization(groupSize: 16, bits: 4, mode: .nvfp4)

    package static func inferGrid(from module: Module, hadamardBlock: Int? = nil) -> QATGridSpec? {
        if let mac = module as? MACaQQuantizedLinear {
            guard mac.codebook == nil else { return nil }
            if mac.levels != nil {
                return QATGridSpec(kind: .macaqLearnedLevels, bits: 4, groupSize: mac.groupSize, hadamardBlock: hadamardBlock ?? mac.hadamardBlock)
            }
            if mac.mode == .mxfp4 {
                return QATGridSpec(kind: .macaqMXFP4, bits: 4, groupSize: 32, hadamardBlock: hadamardBlock ?? mac.hadamardBlock)
            }
            return QATGridSpec(kind: .macaqAffine, bits: mac.bits, groupSize: mac.groupSize, hadamardBlock: hadamardBlock ?? mac.hadamardBlock)
        }
        if let nf4 = module as? NF4Linear {
            return QATGridSpec(kind: .nf4, bits: 4, groupSize: nf4.groupSize)
        }
        if module is Raon1GlobalScaledLinear {
            return QATGridSpec(kind: .nvfp4, bits: 4, groupSize: 16)
        }
        if let ql = module as? QuantizedLinear {
            switch ql.mode {
            case .mxfp4: return QATGridSpec(kind: .mxfp4, bits: 4, groupSize: 32)
            case .nvfp4: return QATGridSpec(kind: .nvfp4, bits: 4, groupSize: 16)
            case .affine: return QATGridSpec(kind: .affine, bits: ql.bits, groupSize: ql.groupSize)
            case .mxfp8: return QATGridSpec(kind: .affine, bits: 8, groupSize: ql.groupSize)
            }
        }
        return nil
    }

    package static func dequantizeDense(_ module: Module, dtype: DType = .float32) -> MLXArray {
        if let mac = module as? MACaQQuantizedLinear {
            let out = mac.unrotatedDenseWeight()
            return out.dtype == dtype ? out : out.asType(dtype)
        }
        if let rgs = module as? Raon1GlobalScaledLinear {
            let base = dequantized(rgs.weight, scales: rgs.scales, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, dtype: dtype)
            return (base.asType(.float32) * rgs.globalScale.asType(.float32)).asType(dtype)
        }
        if let nf4 = module as? NF4Linear {
            return NF4Metal.dequantized(nf4.weight, scales: nf4.scales, groupSize: nf4.groupSize, dtype: dtype)
        }
        if let ql = module as? QuantizedLinear {
            let quant = BaseConfiguration.Quantization(groupSize: ql.groupSize, bits: ql.bits, mode: ql.mode)
            return UniversalSourceReader.dequantizeWithGlobalScale(
                ql.weight, scales: ql.scales, biases: ql.biases, globalScale: ql.globalScale, quantization: quant, dtype: dtype)
        }
        if let lin = module as? Linear {
            return lin.weight.dtype == dtype ? lin.weight : lin.weight.asType(dtype)
        }
        preconditionFailure("Unsupported QAT base module: \(type(of: module))")
    }

    package static func callBase(_ module: Module, _ x: MLXArray) -> MLXArray {
        if let mac = module as? MACaQQuantizedLinear { return mac(x) }
        if let rgs = module as? Raon1GlobalScaledLinear { return rgs(x) }
        if let nf4 = module as? NF4Linear { return nf4(x) }
        if let ql = module as? QuantizedLinear { return ql(x) }
        if let lin = module as? Linear { return lin(x) }
        preconditionFailure("Unsupported QAT base module: \(type(of: module))")
    }

    package static func logicalShape(of module: Module) -> (Int, Int) {
        if let rgs = module as? Raon1GlobalScaledLinear { return rgs.shape }
        if let nf4 = module as? NF4Linear { return nf4.shape }
        if let ql = module as? QuantizedLinear { return ql.shape }
        if let lin = module as? Linear { return lin.shape }
        return (1, 1)
    }

    package static func moduleBias(of module: Module) -> MLXArray? {
        (module as? Linear)?.bias
    }

    package static func scaleDType(of module: Module) -> DType {
        if let ql = module as? QuantizedLinear { return ql.scales.dtype }
        if let mac = module as? MACaQQuantizedLinear { return mac.scales.dtype }
        return .float32
    }

    package struct MACaQPackContext {
        let hadamardBlock: Int
        let preScale: MLXArray
        let rowScale: MLXArray?
        let levels: MLXArray?
        let actMode: MACaQActivationMode
    }

    package struct QuantizePackSpec {
        let mode: QuantizationMode
        let bits: Int
        let groupSize: Int
        let scaleDType: DType
        let globalShape: [Int]?
        let globalDType: DType?
    }

    package static func repackMACaQLinear(
        rotatedWeight: MLXArray,
        bias: MLXArray?,
        grid: QATGridSpec,
        scaleDType: DType,
        context: MACaQPackContext
    ) -> MACaQQuantizedLinear {
        let qMode: QuantizationMode = grid.kind == .macaqMXFP4 ? .mxfp4 : .affine
        var spec = MACaQLayerSpec(bits: grid.bits, groupSize: grid.groupSize, mode: qMode, hadamardBlock: context.hadamardBlock)
        spec.scaleDType = "\(scaleDType)"
        spec.hasBias = bias != nil
        if context.levels != nil { spec.levels = true }
        let packed: MACaQPackedWeights
        if let levels = context.levels {
            let lw = LearnedLevelsMetal.quantized(rotatedWeight, levels: levels, groupSize: grid.groupSize)
            packed = MACaQPackedWeights(
                weight: lw.codes, scales: lw.scales.asType(scaleDType),
                biases: lw.biases?.asType(scaleDType), levels: levels)
        } else {
            packed = MACaQPackedWeights.quantized(
                rotatedWeight, groupSize: grid.groupSize, bits: grid.bits, mode: qMode, scaleDType: scaleDType)
        }
        return MACaQQuantizedLinear(
            packed: packed, bias: bias, preScale: context.preScale,
            spec: spec, rowScale: context.rowScale, activationMode: context.actMode)
    }

    package static func repackQuantizedLinear(
        weight: MLXArray,
        bias: MLXArray?,
        spec: QuantizePackSpec
    ) -> QuantizedLinear {
        if spec.mode == .nvfp4 {
            if let targetShape = spec.globalShape {
                let (wq, scales, rawGlobal) = WeightConverter.quantizedNVFP4(weight)
                let casted = rawGlobal.asType(.float32)
                let gs = targetShape.isEmpty ? casted.reshaped([]) : casted.reshaped([1])
                let ql = QuantizedLinear(
                    weight: wq, bias: bias, scales: scales, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: gs)
                ql.freeze()
                return ql
            }
            let (wq, scales, biases) = MLX.quantized(weight.asType(.bfloat16), groupSize: 16, bits: 4, mode: .nvfp4)
            let ql = QuantizedLinear(
                weight: wq, bias: bias, scales: scales, biases: biases, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: nil)
            ql.freeze()
            return ql
        }
        let source = spec.mode == .affine ? weight.asType(spec.scaleDType) : weight.asType(.bfloat16)
        let (wq, scales, biases) = MLX.quantized(source, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode)
        let ql = QuantizedLinear(
            weight: wq, bias: bias, scales: scales, biases: biases, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode, globalScale: nil)
        ql.freeze()
        return ql
    }
}

package final class QATSteLinear: Linear {
    package enum Origin {
        case quantized(mode: QuantizationMode, scaleDType: DType, globalShape: [Int]?, globalDType: DType?)
        case nf4
        case macaq(hadamardBlock: Int, preScale: MLXArray, rowScale: MLXArray?, levels: MLXArray?, scaleDType: DType, actMode: MACaQActivationMode)
        case raon1GlobalScaled(globalShape: [Int], globalDType: DType)
    }

    package let grid: QATGridSpec
    package let activationMode: QATActivationMode
    package let origin: Origin

    package init?(wrapping module: Module, activationMode: QATActivationMode = .w4a16) {
        self.activationMode = activationMode
        if let mac = module as? MACaQQuantizedLinear, let inferred = QATLayerCodec.inferGrid(from: mac) {
            self.grid = inferred
            let preCopy = mac.preScale + MLXArray(0, dtype: mac.preScale.dtype)
            let rowCopy = mac.rowScale.map { $0 + MLXArray(0, dtype: $0.dtype) }
            let lvCopy = mac.levels.map { $0 + MLXArray(0, dtype: $0.dtype) }
            let denseRot: MLXArray
            if let lv = mac.levels {
                let lw = LearnedLevelsWeights(codes: mac.weight, scales: mac.scales, biases: mac.biases, levels: lv, groupSize: mac.groupSize)
                denseRot = LearnedLevelsMetal.dequantized(lw, dtype: .float32)
            } else {
                denseRot = dequantized(mac.weight, scales: mac.scales, biases: mac.biases, groupSize: mac.groupSize, bits: mac.bits, mode: mac.mode, dtype: .float32)
            }
            eval(denseRot, preCopy)
            if let rowCopy { eval(rowCopy) }
            if let lvCopy { eval(lvCopy) }
            self.origin = .macaq(
                hadamardBlock: mac.hadamardBlock, preScale: preCopy, rowScale: rowCopy,
                levels: lvCopy, scaleDType: mac.scales.dtype, actMode: mac.activationMode)
            super.init(weight: denseRot, bias: mac.bias)
        } else if let rgs = module as? Raon1GlobalScaledLinear {
            self.grid = QATGridSpec(kind: .nvfp4, bits: 4, groupSize: 16)
            let dense = QATLayerCodec.dequantizeDense(rgs)
            eval(dense)
            self.origin = .raon1GlobalScaled(globalShape: rgs.globalScale.shape, globalDType: rgs.globalScale.dtype)
            super.init(weight: dense, bias: rgs.bias)
        } else if let nf4 = module as? NF4Linear {
            self.grid = QATGridSpec(kind: .nf4, bits: 4, groupSize: nf4.groupSize)
            let dense = QATLayerCodec.dequantizeDense(nf4)
            eval(dense)
            self.origin = .nf4
            super.init(weight: dense, bias: nf4.bias)
        } else if let ql = module as? QuantizedLinear, type(of: ql) == QuantizedLinear.self || ql is SmallMQuantizedLinear,
                  let inferred = QATLayerCodec.inferGrid(from: ql) {
            self.grid = inferred
            let dense = QATLayerCodec.dequantizeDense(ql)
            eval(dense)
            self.origin = .quantized(
                mode: ql.mode, scaleDType: ql.scales.dtype,
                globalShape: ql.globalScale?.shape, globalDType: ql.globalScale?.dtype)
            super.init(weight: dense, bias: ql.bias)
        } else {
            return nil
        }
        self.freeze()
        try? self.unfreeze(keys: ["weight"], strict: false)
    }

    override package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let act = QATFakeQuantizer.fakeQuantizeActivation(x, mode: activationMode)
        switch origin {
        case .macaq(let blk, let preScale, let rowScale, let levels, let scaleDType, _):
            let rotated = MACaQFusedKernels.differentiableBlockHadamard(act, scaleVector: preScale, blockSize: blk)
            let wHat = QATFakeQuantizer.fakeQuantize(
                weight, grid: grid, preScale: nil, levels: levels, alreadyRotated: true, scaleDType: scaleDType)
            var y = matmul(rotated.asType(.float32), wHat.asType(.float32).T)
            if let rowScale { y = y * rowScale.asType(.float32) }
            var out = y.asType(x.dtype)
            if let bias { out = out + bias.asType(x.dtype) }
            return out
        case .quantized(_, let scaleDType, _, _):
            let wHat = QATFakeQuantizer.fakeQuantize(weight, grid: grid, scaleDType: scaleDType)
            var y = matmul(act.asType(.float32), wHat.asType(.float32).T).asType(x.dtype)
            if let bias { y = y + bias.asType(x.dtype) }
            return y
        case .nf4, .raon1GlobalScaled:
            let wHat = QATFakeQuantizer.fakeQuantize(weight, grid: grid)
            var y = matmul(act.asType(.float32), wHat.asType(.float32).T).asType(x.dtype)
            if let bias { y = y + bias.asType(x.dtype) }
            return y
        }
    }

    package func repackedLayer() -> Module {
        switch origin {
        case .quantized(let mode, let scaleDType, let globalShape, let globalDType):
            return QATLayerCodec.repackQuantizedLinear(
                weight: weight, bias: bias,
                spec: .init(mode: mode, bits: grid.bits, groupSize: grid.groupSize, scaleDType: scaleDType, globalShape: globalShape, globalDType: globalDType))
        case .nf4:
            return NF4Linear(dense: weight, bias: bias, groupSize: grid.groupSize)
        case .macaq(let blk, let preScale, let rowScale, let levels, let scaleDType, let actMode):
            return QATLayerCodec.repackMACaQLinear(
                rotatedWeight: weight, bias: bias, grid: grid, scaleDType: scaleDType,
                context: .init(hadamardBlock: blk, preScale: preScale, rowScale: rowScale, levels: levels, actMode: actMode))
        case .raon1GlobalScaled(let globalShape, let globalDType):
            let (wq, scales, rawGlobal) = WeightConverter.quantizedNVFP4(weight)
            let directGS = (rawGlobal / Float(448 * 6)).asType(globalDType)
            let shaped = globalShape.isEmpty ? directGS.reshaped([]) : directGS.reshaped(globalShape)
            return Raon1GlobalScaledLinear(weight: wq, scales: scales, globalScale: shaped, bias: bias)
        }
    }
}
