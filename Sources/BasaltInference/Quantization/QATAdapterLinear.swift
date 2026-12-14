import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

private enum QATBaseKind: Sendable {
    case quantized
    case nf4
    case raon1GlobalScaled
    case macaq
    case dense
}

private struct QATAdapterConfig: Sendable {
    let kind: QATBaseKind
    let scale: Float
    let grid: QATGridSpec
    let activationMode: QATActivationMode
    let scaleDType: DType
    let computeDType: DType
    let groupSize: Int
    let bits: Int
    let mode: QuantizationMode
    let hadamardBlock: Int
    let hasBias: Bool
    let hasMagnitude: Bool
    let hasBiasesTensor: Bool
    let hasGlobalScale: Bool
    let hasLevels: Bool
    let hasRowScale: Bool
}

private struct QATCaptureMeta: Sendable {
    let scale: Float
    let grid: QATGridSpec
    let act: QATActivationMode
    let hasBias: Bool
    let hasMag: Bool
}

package final class QATAdapterLinear: Linear, LoRALayer {
    fileprivate final class InferenceCache {
        var active: Bool = false
        var layer: Module?
    }

    package struct Backing {
        let innerLoRA: any LoRALayer
        let baseLayer: Module
        fileprivate let cache = InferenceCache()
    }

    package let backing: Backing
    package let scale: Float
    package let grid: QATGridSpec
    package let activationMode: QATActivationMode
    package let logicalShape: (Int, Int)
    package let baseBias: MLXArray?
    package let preScale: MLXArray?
    package let levels: MLXArray?
    package var loraEnabled: Bool = true

    private let config: QATAdapterConfig
    private let baseArrays: [MLXArray]
    private let checkpointedForward: @Sendable ([MLXArray]) -> [MLXArray]

    package var innerLoRA: any LoRALayer { backing.innerLoRA }
    package var baseLayer: Module { backing.baseLayer }

    @ParameterInfo(key: "lora_a") package var loraA: MLXArray
    @ParameterInfo(key: "lora_b") package var loraB: MLXArray
    @ParameterInfo(key: "m") package var magnitude: MLXArray?

    package override var shape: (Int, Int) { logicalShape }

    package init?(wrapping loraLayer: any LoRALayer, scale: Float, grid: QATGridSpec, activationMode: QATActivationMode = .w4a16) {
        let params = Dictionary(uniqueKeysWithValues: loraLayer.parameters().flattened())
        guard let a = params["lora_a"], let b = params["lora_b"] else { return nil }
        let base = loraLayer.reverted()
        let bias = QATLayerCodec.moduleBias(of: base)
        let mag = params["m"].map { $0 + MLXArray(0, dtype: $0.dtype) }
        guard let (cfg, arrays) = QATCheckpointedCodec.capture(
            base: base, bias: bias, scale: scale, grid: grid,
            activationMode: activationMode, hasMagnitude: mag != nil) else {
            return nil
        }
        let mac = base as? MACaQQuantizedLinear
        self.backing = Backing(innerLoRA: loraLayer, baseLayer: base)
        self.scale = scale
        self.grid = grid
        self.activationMode = activationMode
        self.logicalShape = QATLayerCodec.logicalShape(of: base)
        self.baseBias = bias
        self.preScale = mac?.preScale
        self.levels = mac?.levels
        self.config = cfg
        self.baseArrays = arrays
        self.checkpointedForward = QATCheckpointedCodec.makeForward(config: cfg)
        self._loraA.wrappedValue = a + MLXArray(0, dtype: a.dtype)
        self._loraB.wrappedValue = b + MLXArray(0, dtype: b.dtype)
        self._magnitude.wrappedValue = mag
        super.init(weight: MLXArray.zeros([1, 1], dtype: .bfloat16), bias: nil)
        self.freeze()
    }

    package override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let targetKeys = (keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0))
            .filter { $0 != "lora_a" && $0 != "lora_b" && $0 != "m" }
        try super.freeze(recursive: recursive, keys: targetKeys, strict: strict)
    }

    package func reverted() -> Module {
        baseLayer
    }

    package func fused() -> Module {
        repackFused(weight: effectiveMergedWeight(dtype: .float32), activationModeOverride: nil)
    }

    private func effectiveMergedWeight(dtype dt: DType) -> MLXArray {
        let wBase = stopGradient(QATLayerCodec.dequantizeDense(baseLayer, dtype: dt))
        let delta = MLXArray(scale, dtype: dt) * matmul(loraB.T.asType(dt), loraA.T.asType(dt))
        var wEff = wBase + delta
        if let magnitude {
            wEff = QATCheckpointedCodec.applyDoRAMagnitude(wEff, magnitude: magnitude, targetDType: dt, detachNorm: true)
        }
        return wEff
    }

    package override func callAsFunction(_ x: MLXArray) -> MLXArray {
        if !loraEnabled {
            return QATLayerCodec.callBase(baseLayer, x)
        }
        if backing.cache.active {
            let layer = cachedInferenceLayer()
            let act = activationMode == .w4a16 ? x : QATFakeQuantizer.fakeQuantizeActivation(x, mode: activationMode)
            return QATLayerCodec.callBase(layer, act)
        }
        var inputs = [x, loraA, loraB]
        if let magnitude { inputs.append(magnitude) }
        inputs.append(contentsOf: baseArrays)
        return checkpointedForward(inputs)[0]
    }

    package func setInferenceCaching(_ enabled: Bool) {
        backing.cache.active = enabled
        backing.cache.layer = nil
    }

    package func invalidateInferenceCache() {
        backing.cache.layer = nil
    }

    @discardableResult
    package override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        _ = try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
        invalidateInferenceCache()
        return self
    }

    private func cachedInferenceLayer() -> Module {
        if let existing = backing.cache.layer {
            return existing
        }
        let sameGrid = QATLayerCodec.inferGrid(from: baseLayer) == grid
        let hasDelta = magnitude != nil || abs(loraB).max().item(Float.self) > 0
        let baseMacMode = (baseLayer as? MACaQQuantizedLinear)?.activationMode ?? .fp16
        let avoidsDoubleActQuant = baseMacMode == .fp16 || activationMode == .w4a16
        let built: Module
        if sameGrid && !hasDelta && avoidsDoubleActQuant {
            built = baseLayer
        } else if sameGrid {
            let override: MACaQActivationMode? = activationMode == .w4a16 ? nil : .fp16
            built = repackFused(weight: effectiveMergedWeight(dtype: .float32), activationModeOverride: override)
            eval(built)
        } else {
            let dt = config.computeDType
            let wHat = QATFakeQuantizer.fakeQuantize(
                effectiveMergedWeight(dtype: dt), grid: grid, preScale: preScale, levels: levels,
                alreadyRotated: false, scaleDType: config.scaleDType).asType(dt)
            built = Linear(weight: wHat, bias: baseBias)
            eval(built)
        }
        backing.cache.layer = built
        return built
    }
}

extension QATAdapterLinear {
    private func repackFused(weight wEff: MLXArray, activationModeOverride: MACaQActivationMode?) -> Module {
        if let mac = baseLayer as? MACaQQuantizedLinear {
            let noRow: MLXArray
            if let rs = mac.rowScale {
                let rsf = rs.asType(.float32)
                noRow = wEff / which(abs(rsf) .> Float(1e-6), rsf, MLXArray(Float(1.0)))
            } else {
                noRow = wEff
            }
            let invScale = MLXArray(Float(1.0)) / clip(mac.preScale.asType(.float32), min: Float(1e-4), max: Float(1e4))
            let rotated = MACaQFusedKernels.differentiableBlockHadamard(noRow, scaleVector: invScale, blockSize: mac.hadamardBlock)
            return QATLayerCodec.repackMACaQLinear(
                rotatedWeight: rotated, bias: baseBias, grid: grid, scaleDType: mac.scales.dtype,
                context: .init(hadamardBlock: mac.hadamardBlock, preScale: mac.preScale, rowScale: mac.rowScale, levels: mac.levels, actMode: activationModeOverride ?? mac.activationMode))
        }
        if let rgs = baseLayer as? Raon1GlobalScaledLinear {
            let (wq, scales, rawGlobal) = WeightConverter.quantizedNVFP4(wEff)
            let directGS = (rawGlobal / Float(448 * 6)).asType(rgs.globalScale.dtype)
            let shaped = rgs.globalScale.shape.isEmpty ? directGS.reshaped([]) : directGS.reshaped(rgs.globalScale.shape)
            return Raon1GlobalScaledLinear(weight: wq, scales: scales, globalScale: shaped, bias: baseBias)
        }
        if let ql = baseLayer as? QuantizedLinear {
            return QATLayerCodec.repackQuantizedLinear(
                weight: wEff, bias: baseBias,
                spec: .init(mode: ql.mode, bits: ql.bits, groupSize: ql.groupSize, scaleDType: ql.scales.dtype, globalShape: ql.globalScale?.shape, globalDType: ql.globalScale?.dtype))
        }
        if let nf4 = baseLayer as? NF4Linear {
            return NF4Linear(dense: wEff, bias: baseBias, groupSize: nf4.groupSize)
        }
        let targetDType = (baseLayer as? Linear)?.weight.dtype ?? .bfloat16
        return Linear(weight: wEff.asType(targetDType), bias: baseBias)
    }
}

private enum QATCheckpointedCodec {
    static func capture(
        base: Module,
        bias: MLXArray?,
        scale: Float,
        grid: QATGridSpec,
        activationMode: QATActivationMode,
        hasMagnitude: Bool
    ) -> (QATAdapterConfig, [MLXArray])? {
        let sDType = QATLayerCodec.scaleDType(of: base)
        var arrs: [MLXArray] = bias.map { [$0] } ?? []
        if let mac = base as? MACaQQuantizedLinear {
            arrs.append(contentsOf: [mac.weight, mac.scales, mac.preScale])
            if let b = mac.biases { arrs.append(b) }
            if let l = mac.levels { arrs.append(l) }
            if let r = mac.rowScale { arrs.append(r) }
            let cfg = QATAdapterConfig(
                kind: .macaq, scale: scale, grid: grid, activationMode: activationMode,
                scaleDType: sDType, computeDType: .float32, groupSize: mac.groupSize, bits: mac.bits,
                mode: mac.mode, hadamardBlock: mac.hadamardBlock, hasBias: bias != nil,
                hasMagnitude: hasMagnitude, hasBiasesTensor: mac.biases != nil,
                hasGlobalScale: false, hasLevels: mac.levels != nil, hasRowScale: mac.rowScale != nil)
            return (cfg, arrs)
        }
        return captureNonMACaQ(
            base: base, arrs: &arrs, sDType: sDType,
            meta: QATCaptureMeta(
                scale: scale, grid: grid, act: activationMode,
                hasBias: bias != nil, hasMag: hasMagnitude))
    }

    private static func captureNonMACaQ(
        base: Module,
        arrs: inout [MLXArray],
        sDType: DType,
        meta: QATCaptureMeta
    ) -> (QATAdapterConfig, [MLXArray])? {
        if let rgs = base as? Raon1GlobalScaledLinear {
            arrs.append(contentsOf: [rgs.weight, rgs.scales, rgs.globalScale])
            return (QATAdapterConfig(
                kind: .raon1GlobalScaled, scale: meta.scale, grid: meta.grid, activationMode: meta.act,
                scaleDType: sDType, computeDType: .bfloat16, groupSize: 16, bits: 4, mode: .nvfp4,
                hadamardBlock: 64, hasBias: meta.hasBias, hasMagnitude: meta.hasMag,
                hasBiasesTensor: false, hasGlobalScale: true, hasLevels: false, hasRowScale: false), arrs)
        }
        if let nf4 = base as? NF4Linear {
            arrs.append(contentsOf: [nf4.weight, nf4.scales])
            return (QATAdapterConfig(
                kind: .nf4, scale: meta.scale, grid: meta.grid, activationMode: meta.act,
                scaleDType: sDType, computeDType: .bfloat16, groupSize: nf4.groupSize, bits: 4, mode: .affine,
                hadamardBlock: 64, hasBias: meta.hasBias, hasMagnitude: meta.hasMag,
                hasBiasesTensor: false, hasGlobalScale: false, hasLevels: false, hasRowScale: false), arrs)
        }
        if let ql = base as? QuantizedLinear {
            arrs.append(contentsOf: [ql.weight, ql.scales])
            if let b = ql.biases { arrs.append(b) }
            if let gs = ql.globalScale { arrs.append(gs) }
            let cDT: DType = sDType.isFloatingPoint ? sDType : .bfloat16
            return (QATAdapterConfig(
                kind: .quantized, scale: meta.scale, grid: meta.grid, activationMode: meta.act,
                scaleDType: sDType, computeDType: cDT, groupSize: ql.groupSize, bits: ql.bits, mode: ql.mode,
                hadamardBlock: 64, hasBias: meta.hasBias, hasMagnitude: meta.hasMag,
                hasBiasesTensor: ql.biases != nil, hasGlobalScale: ql.globalScale != nil,
                hasLevels: false, hasRowScale: false), arrs)
        }
        guard let lin = base as? Linear else { return nil }
        arrs.append(lin.weight)
        let cDT: DType = lin.weight.dtype.isFloatingPoint ? lin.weight.dtype : .bfloat16
        return (QATAdapterConfig(
            kind: .dense, scale: meta.scale, grid: meta.grid, activationMode: meta.act,
            scaleDType: sDType, computeDType: cDT, groupSize: meta.grid.groupSize, bits: meta.grid.bits, mode: .affine,
            hadamardBlock: 64, hasBias: meta.hasBias, hasMagnitude: meta.hasMag,
            hasBiasesTensor: false, hasGlobalScale: false, hasLevels: false, hasRowScale: false), arrs)
    }

    static func makeForward(config: QATAdapterConfig) -> @Sendable ([MLXArray]) -> [MLXArray] {
        CustomFunction {
            Forward { primals in
                [evalForward(config: config, primals: primals)]
            }
            VJP { primals, cotangents in
                evalVJP(config: config, primals: primals, cotangent: cotangents[0])
            }
        }
    }

    private static func unpackDense(
        config: QATAdapterConfig,
        primals: [MLXArray],
        offset: Int
    ) -> (dense: MLXArray, bias: MLXArray?, preScale: MLXArray?, levels: MLXArray?) {
        let bias: MLXArray? = config.hasBias ? primals[offset] : nil
        let idx = offset + (config.hasBias ? 1 : 0)
        let dt = config.computeDType
        switch config.kind {
        case .quantized:
            let biases: MLXArray? = config.hasBiasesTensor ? primals[idx + 2] : nil
            let gsIdx = idx + 2 + (config.hasBiasesTensor ? 1 : 0)
            let gs: MLXArray? = config.hasGlobalScale ? primals[gsIdx] : nil
            let q = BaseConfiguration.Quantization(groupSize: config.groupSize, bits: config.bits, mode: config.mode)
            let d = UniversalSourceReader.dequantizeWithGlobalScale(
                primals[idx], scales: primals[idx + 1], biases: biases, globalScale: gs, quantization: q, dtype: dt)
            return (d, bias, nil, nil)
        case .nf4:
            return (NF4Metal.dequantized(primals[idx], scales: primals[idx + 1], groupSize: config.groupSize, dtype: dt), bias, nil, nil)
        case .raon1GlobalScaled:
            let base = dequantized(primals[idx], scales: primals[idx + 1], biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, dtype: dt)
            return ((base.asType(.float32) * primals[idx + 2].asType(.float32)).asType(dt), bias, nil, nil)
        case .macaq:
            return unpackMACaQ(config: config, primals: primals, idx: idx, bias: bias)
        case .dense:
            let w = primals[idx]
            return (w.dtype == dt ? w : w.asType(dt), bias, nil, nil)
        }
    }

    private static func unpackMACaQ(
        config: QATAdapterConfig,
        primals: [MLXArray],
        idx: Int,
        bias: MLXArray?
    ) -> (dense: MLXArray, bias: MLXArray?, preScale: MLXArray?, levels: MLXArray?) {
        let (w, scales, pre) = (primals[idx], primals[idx + 1], primals[idx + 2])
        var cur = idx + 3
        let biases: MLXArray? = config.hasBiasesTensor ? primals[cur] : nil
        if config.hasBiasesTensor { cur += 1 }
        let levels: MLXArray? = config.hasLevels ? primals[cur] : nil
        if config.hasLevels { cur += 1 }
        let row: MLXArray? = config.hasRowScale ? primals[cur] : nil
        let qRot: MLXArray = if let levels {
            LearnedLevelsMetal.dequantized(
                LearnedLevelsWeights(codes: w, scales: scales, biases: biases, levels: levels, groupSize: config.groupSize),
                dtype: .float32)
        } else {
            dequantized(w, scales: scales, biases: biases, groupSize: config.groupSize, bits: config.bits, mode: config.mode, dtype: .float32)
        }
        let fwd = clip(pre.asType(.float32), min: Float(1e-4), max: Float(1e4))
        var dense = MACaQFusedKernels.differentiableBlockHadamard(
            qRot, scaleVector: MLXArray.ones([qRot.dim(-1)], dtype: .float32), blockSize: config.hadamardBlock) * fwd
        if let row { dense = dense * row.asType(.float32) }
        let dt = config.computeDType
        return (dense.dtype == dt ? dense : dense.asType(dt), bias, pre, levels)
    }

    fileprivate static func applyDoRAMagnitude(
        _ weight: MLXArray,
        magnitude: MLXArray,
        targetDType: DType,
        detachNorm: Bool
    ) -> MLXArray {
        let wf = weight.asType(.float32)
        let normSq = (wf * wf).sum(axis: -1, keepDims: true)
        let rawNorm = sqrt(maximum(normSq, Float(1e-16)))
        let denom = detachNorm ? stopGradient(rawNorm) : rawNorm
        return (wf * (magnitude.asType(.float32).reshaped([-1, 1]) / denom)).asType(targetDType)
    }

    private static func quantizedWeight(config: QATAdapterConfig, primals: [MLXArray]) -> (wHat: MLXArray, bias: MLXArray?) {
        let baseIdx = config.hasMagnitude ? 4 : 3
        let unpacked = unpackDense(config: config, primals: primals, offset: baseIdx)
        let dt = config.computeDType
        let delta = MLXArray(config.scale, dtype: dt) * matmul(primals[2].T.asType(dt), primals[1].T.asType(dt))
        var wEff = stopGradient(unpacked.dense) + delta
        if config.hasMagnitude {
            wEff = applyDoRAMagnitude(wEff, magnitude: primals[3], targetDType: dt, detachNorm: true)
        }
        let wHat = QATFakeQuantizer.fakeQuantize(
            wEff, grid: config.grid, preScale: unpacked.preScale, levels: unpacked.levels,
            alreadyRotated: false, scaleDType: config.scaleDType)
        return (wHat.asType(dt), unpacked.bias)
    }

    private static func evalForward(config: QATAdapterConfig, primals: [MLXArray]) -> MLXArray {
        let x = primals[0]
        let dt = config.computeDType
        let act = QATFakeQuantizer.fakeQuantizeActivation(x, mode: config.activationMode).asType(dt)
        let (wHat, bias) = quantizedWeight(config: config, primals: primals)
        var y = matmul(act, wHat.T).asType(x.dtype)
        if let bias { y = y + bias.asType(x.dtype) }
        return y
    }

    private static func evalVJP(config: QATAdapterConfig, primals: [MLXArray], cotangent: MLXArray) -> [MLXArray] {
        let zeroTail = primals.dropFirst(3).map { MLXArray.zeros(like: $0) }
        if config.hasMagnitude {
            let (_, vjps) = MLX.vjp(
                { [evalForward(config: config, primals: $0)] },
                primals: primals, cotangents: [cotangent])
            return Array(vjps.prefix(4)) + Array(zeroTail.dropFirst())
        }
        let x = primals[0]
        let dt = config.computeDType
        let act = QATFakeQuantizer.fakeQuantizeActivation(x, mode: config.activationMode).asType(dt)
        let (wHat, _) = quantizedWeight(config: config, primals: primals)
        let dy = cotangent.asType(dt)
        let dx = matmul(dy, wHat).asType(x.dtype)
        let x2d = act.ndim == 1 ? act.reshaped(1, act.dim(-1)) : act.reshaped(-1, act.dim(-1))
        let dy2d = dy.ndim == 1 ? dy.reshaped(1, dy.dim(-1)) : dy.reshaped(-1, dy.dim(-1))
        let sDt = MLXArray(config.scale, dtype: dt)
        let gradB = (sDt * matmul(matmul(x2d, primals[1].asType(dt)).T, dy2d)).asType(primals[2].dtype)
        let gradA = (sDt * matmul(x2d.T, matmul(dy2d, primals[2].asType(dt).T))).asType(primals[1].dtype)
        return [dx, gradA, gradB] + zeroTail
    }
}