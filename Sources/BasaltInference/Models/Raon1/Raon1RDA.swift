import Foundation
import MLX
import MLXLMCommon
import MLXNN

private let compiledShortConvStep: @Sendable (MLXArray, MLXArray) -> MLXArray = MLX.compile(
    shapeless: true
) { signal, weightT in
    let acc = (signal.asType(.float32) * weightT.asType(.float32)).sum(axis: 1, keepDims: true)
    return silu(acc).asType(signal.dtype)
}

private let compiledRDAPrepareQK: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile(
    shapeless: true
) { args in
    let (qRaw, kRaw, invSqrtDArr, epsArr) = (args[0], args[1], args[2], args[3])
    let qf = qRaw.asType(.float32)
    let kf = kRaw.asType(.float32)
    let qNorm = MLX.maximum(MLX.sqrt((qf * qf).sum(axis: -1, keepDims: true)), epsArr)
    let kNorm = MLX.maximum(MLX.sqrt((kf * kf).sum(axis: -1, keepDims: true)), epsArr)
    return [
        ((qf / qNorm) * invSqrtDArr).asType(qRaw.dtype),
        (kf / kNorm).asType(kRaw.dtype),
    ]
}

private let compiledRDAL2Normalize: @Sendable (MLXArray) -> MLXArray = MLX.compile(
    shapeless: true
) { x in
    let xf = x.asType(.float32)
    let norm = MLX.sqrt((xf * xf).sum(axis: -1, keepDims: true))
    let clamped = MLX.maximum(norm, MLXArray(Float(1e-6), dtype: .float32))
    return (xf / clamped).asType(x.dtype)
}

private let compiledRDAOEpilogueScaled: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile(
    shapeless: true
) { args in
    let (out, weight, gateRaw, epsArr, gateScale, outScale) = (
        args[0], args[1], args[2], args[3], args[4], args[5]
    )
    let o32 = out.asType(.float32)
    let inv = rsqrt((o32 * o32).mean(axis: -1, keepDims: true) + epsArr)
    let normed = o32 * inv * weight.asType(.float32)
    let activated = normed * sigmoid(gateRaw.asType(.float32) * gateScale)
    return [(activated * outScale).asType(gateRaw.dtype)]
}

private let compiledRDAScaleQKV: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile(
    shapeless: true
) { args in
    let (q, k, v, sQ, sK, sV) = (args[0], args[1], args[2], args[3], args[4], args[5])
    let dtype = q.dtype
    return [concatenated([
        (q.asType(.float32) * sQ).asType(dtype),
        (k.asType(.float32) * sK).asType(dtype),
        (v.asType(.float32) * sV).asType(dtype),
    ], axis: -1)]
}

private let compiledRDAGateBounded: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile(
    shapeless: true
) { args in
    let (v, betaRaw, delta, fBReshaped, dt32, aExp, lb) = (
        args[0], args[1], args[2], args[3], args[4], args[5], args[6]
    )
    let (sB, sD, sFB) = (args[7], args[8], args[9])
    let betaF32 = betaRaw.asType(.float32) * sB
    let deltaF32 = delta.asType(.float32) * sD
    let ratio = exp(-softplus(-betaF32 - deltaF32) + softplus(-betaF32))
    let gatedV = (v.asType(.float32) * ratio.expandedDimensions(axis: -1)).asType(v.dtype)
    let decay = (fBReshaped.asType(.float32) * sFB + dt32) * aExp
    let logG = lb * sigmoid(decay)
    let g = exp(logG)
    let beta = sigmoid(betaF32).asType(v.dtype)
    return [gatedV, g, beta, logG]
}

private let compiledRDAGateUnbounded: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile(
    shapeless: true
) { args in
    let (v, betaRaw, delta, fBReshaped, dt32, aExp) = (
        args[0], args[1], args[2], args[3], args[4], args[5]
    )
    let (sB, sD, sFB) = (args[6], args[7], args[8])
    let betaF32 = betaRaw.asType(.float32) * sB
    let deltaF32 = delta.asType(.float32) * sD
    let ratio = exp(-softplus(-betaF32 - deltaF32) + softplus(-betaF32))
    let gatedV = (v.asType(.float32) * ratio.expandedDimensions(axis: -1)).asType(v.dtype)
    let decay = (fBReshaped.asType(.float32) * sFB + dt32) * aExp
    let logG = -softplus(decay)
    let g = exp(logG)
    let beta = sigmoid(betaF32).asType(v.dtype)
    return [gatedV, g, beta, logG]
}

package struct Raon1RDAInitSpec: Sendable, Equatable {
    package var hiddenSize: Int
    package var numHeads: Int
    package var headDim: Int
    package var decayRank: Int
    package var convKernel: Int
    package var rmsNormEps: Float
    package var lowerBound: Float?

    package init(
        hiddenSize: Int,
        numHeads: Int,
        headDim: Int,
        decayRank: Int = 128,
        convKernel: Int = 4,
        rmsNormEps: Float = 1e-6
    ) {
        self.hiddenSize = hiddenSize
        self.numHeads = numHeads
        self.headDim = headDim
        self.decayRank = decayRank
        self.convKernel = convKernel
        self.rmsNormEps = rmsNormEps
        self.lowerBound = -5.0
    }

    package init(_ config: Raon1Configuration) {
        self.hiddenSize = config.hiddenSize
        self.numHeads = config.rdaNumHeads
        self.headDim = config.rdaHeadDim
        self.decayRank = config.rdaDecayRank
        self.convKernel = config.rdaConfig.convKernelSize
        self.rmsNormEps = config.rmsNormEps
        self.lowerBound = config.rdaConfig.gateLowerBound
    }
}

package final class Raon1ShortConv: Module {
    package let channels: Int
    package let kernelSize: Int

    @ParameterInfo(key: "weight") var weight: MLXArray
    private var cachedFlatWeight: MLXArray?

    package init(channels: Int, kernelSize: Int) {
        self.channels = channels
        self.kernelSize = kernelSize
        self._weight.wrappedValue = MLXArray.zeros([channels, kernelSize, 1], dtype: .float32)
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        cachedFlatWeight = nil
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public override func updateModule(key: String, _ value: Any) throws {
        cachedFlatWeight = nil
        try super.updateModule(key: key, value)
    }

    package func flatWeightF32() -> MLXArray {
        if !training, let cachedFlatWeight {
            return cachedFlatWeight
        }
        let flat = weight.squeezed(axis: -1).asType(.float32)
        if !training {
            cachedFlatWeight = flat
        }
        return flat
    }

    package func callAsFunction(
        _ x: MLXArray,
        state: MLXArray?,
        mask: MLXArray? = nil,
        lengths: MLXArray? = nil
    ) -> (MLXArray, MLXArray) {
        let batch = x.dim(0)
        let steps = x.dim(1)
        let keep = max(kernelSize - 1, 0)
        let prevState = state?.asType(x.dtype) ?? MLXArray.zeros([batch, keep, channels], dtype: x.dtype)
        guard steps > 0 else {
            return (MLXArray.zeros([batch, 0, channels], dtype: x.dtype), prevState)
        }
        if steps == 1 && keep > 0 && mask == nil && lengths == nil
            && x.dtype != .float64 && Device.defaultDevice() == .gpu {
            let signal = concatenated([prevState, x], axis: 1)
            let out = compiledShortConvStep(signal, weight.squeezed(axis: -1).T)
            let nextState = contiguous(signal[0..., 1..., 0...])
            return (out, nextState)
        }
        var masked = x
        if let mask {
            let boolMask = mask.asType(.bool).expandedDimensions(axis: -1)
            masked = MLX.where(boolMask, masked, MLXArray.zeros(like: masked))
        }
        let signal = keep > 0 ? concatenated([prevState, masked], axis: 1) : masked
        let out = silu(MLX.conv1d(signal.asType(.float32), weight.asType(.float32), groups: channels)).asType(x.dtype)
        let nextState = extractState(signal: signal, steps: steps, keep: keep, lengths: lengths, dtype: x.dtype)
        return (out, nextState)
    }

    private func extractState(
        signal: MLXArray,
        steps: Int,
        keep: Int,
        lengths: MLXArray?,
        dtype: DType
    ) -> MLXArray {
        guard keep > 0 else {
            return MLXArray.zeros([signal.dim(0), 0, channels], dtype: dtype)
        }
        if let lengths {
            let ends = MLX.clip(lengths.asType(.int32), min: Int32(0), max: Int32(steps))
            let offsets = MLXArray(0 ..< keep).asType(.int32)
            let indices = (ends.reshaped([-1, 1]) + offsets.reshaped([1, -1])).expandedDimensions(axis: -1)
            return takeAlong(signal, indices, axis: 1)
        }
        let total = signal.dim(1)
        return contiguous(signal[0..., (total - keep)..., 0...])
    }
}

package final class Raon1RDA: Module {
    package let unitScale = Raon1ScalarOne()

    package let hiddenSize: Int
    package let numHeads: Int
    package let headDim: Int
    package let projSize: Int
    package let decayRank: Int
    package let lowerBound: Float?
    package let invSqrtD: Float
    package var useFusedProjections: Bool = true {
        didSet {
            if useFusedProjections != oldValue {
                cachedDecodePreParams = nil
            }
        }
    }
    package var useFusedDecodePreKernel: Bool = true
    package var useChunkedPrefill: Bool = true

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "g_proj") var gProj: Linear
    @ModuleInfo(key: "qkv_conv1d") var qkvConv1d: Raon1ShortConv
    @ModuleInfo(key: "f_a_proj") var fAProj: Linear
    @ModuleInfo(key: "f_b_proj") var fBProj: Linear
    @ModuleInfo(key: "b_proj") var bProj: Linear
    @ModuleInfo(key: "rda_w_proj") var rdaWProj: Linear
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ModuleInfo(key: "o_norm") var oNorm: RMSNorm
    @ModuleInfo(key: "o_proj") var oProj: Linear
    private var cachedAExp: MLXArray?
    private var cachedDt32: MLXArray?
    private var cachedQKVG: Raon1FusedLinear?
    private var qkvgChecked = false
    private var cachedBWF: Raon1FusedLinear?
    private var bwfChecked = false
    var cachedDecodePreParams: MLXArray?

    package init(_ spec: Raon1RDAInitSpec) {
        self.hiddenSize = spec.hiddenSize
        self.numHeads = spec.numHeads
        self.headDim = spec.headDim
        self.projSize = spec.numHeads * spec.headDim
        self.decayRank = spec.decayRank
        self.lowerBound = spec.lowerBound
        self.invSqrtD = pow(Float(spec.headDim), -0.5)

        let h = spec.hiddenSize
        let p = self.projSize
        self._qProj.wrappedValue = Linear(h, p, bias: false)
        self._kProj.wrappedValue = Linear(h, p, bias: false)
        self._vProj.wrappedValue = Linear(h, p, bias: false)
        self._gProj.wrappedValue = Linear(h, p, bias: false)
        self._qkvConv1d.wrappedValue = Raon1ShortConv(channels: 3 * p, kernelSize: spec.convKernel)
        self._fAProj.wrappedValue = Linear(h, spec.decayRank, bias: false)
        self._fBProj.wrappedValue = Linear(spec.decayRank, p, bias: false)
        self._bProj.wrappedValue = Linear(h, spec.numHeads, bias: false)
        self._rdaWProj.wrappedValue = Linear(h, spec.numHeads, bias: false)
        self._aLog.wrappedValue = MLXArray.zeros([spec.numHeads], dtype: .float32)
        self._dtBias.wrappedValue = MLXArray.zeros([p], dtype: .float32)
        self._oNorm.wrappedValue = RMSNorm(dimensions: spec.headDim, eps: spec.rmsNormEps)
        self._oProj.wrappedValue = Linear(p, h, bias: false)
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidateCaches()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public override func updateModule(key: String, _ value: Any) throws {
        invalidateCaches()
        try super.updateModule(key: key, value)
    }

    private func invalidateCaches() {
        cachedAExp = nil
        cachedDt32 = nil
        cachedQKVG = nil
        qkvgChecked = false
        cachedBWF = nil
        bwfChecked = false
        cachedDecodePreParams = nil
    }

    package func resolvedQKVG() -> Raon1FusedLinear? {
        guard useFusedProjections, !training else { return nil }
        if qkvgChecked { return cachedQKVG }
        cachedQKVG = Raon1FusedLinear.build([qProj, kProj, vProj, gProj])
        qkvgChecked = true
        return cachedQKVG
    }

    package func resolvedBWF() -> Raon1FusedLinear? {
        guard useFusedProjections, !training else { return nil }
        if bwfChecked { return cachedBWF }
        cachedBWF = Raon1FusedLinear.build([bProj, rdaWProj, fAProj])
        bwfChecked = true
        return cachedBWF
    }

    package func resolvedDecayConstants() -> (aExp: MLXArray, dt32: MLXArray) {
        if !training, let cachedAExp, let cachedDt32 {
            return (cachedAExp, cachedDt32)
        }
        let aExp = exp(aLog.asType(.float32)).expandedDimensions(axis: -1)
        let dt32 = dtBias.asType(.float32).reshaped(numHeads, headDim)
        if !training {
            cachedAExp = aExp
            cachedDt32 = dt32
        }
        return (aExp, dt32)
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXArray? = nil,
        cache: ArraysCache? = nil
    ) -> MLXArray {
        let batch = x.dim(0)
        let steps = x.dim(1)
        let dtype = x.dtype
        guard steps > 0 else {
            return MLXArray.zeros([batch, 0, hiddenSize], dtype: dtype)
        }
        let resolvedMask = mask ?? cache?.makeMask(N: steps)
        var hidden = x
        if let resolvedMask {
            let boolMask = resolvedMask.asType(.bool).expandedDimensions(axis: -1)
            hidden = MLX.where(boolMask, hidden, MLXArray.zeros(like: hidden))
        }
        if canRunDecodeStepFast(steps: steps, resolvedMask: resolvedMask, cache: cache, dtype: dtype) {
            return decodeStepFast(hidden: hidden, cache: cache)
        }
        return forwardGeneral(
            hidden: hidden,
            batch: batch,
            steps: steps,
            dtype: dtype,
            resolvedMask: resolvedMask,
            cache: cache
        )
    }

    package static func l2Normalize(_ x: MLXArray) -> MLXArray {
        if Device.defaultDevice() == .gpu && x.dtype != .float64 {
            return compiledRDAL2Normalize(x)
        }
        let xf = x.asType(.float32)
        let norm = MLX.sqrt((xf * xf).sum(axis: -1, keepDims: true))
        let clamped = MLX.maximum(norm, MLXArray(Float(1e-6), dtype: .float32))
        return (xf / clamped).asType(x.dtype)
    }
}

extension Raon1RDA {
    private func projectGeneralQKVG(
        _ hidden: MLXArray,
        dtype: DType
    ) -> (qkvIn: MLXArray, gateRaw: MLXArray, gateScale: MLXArray) {
        if Device.defaultDevice() == .gpu && dtype != .float64 && !training,
           let fused = resolvedQKVG() {
            let stacked = fused.callUnscaled(hidden)
            if fused.hasAnyGlobalScale {
                let parts = MLX.split(stacked, parts: 4, axis: -1)
                let qkvIn = compiledRDAScaleQKV([
                    parts[0], parts[1], parts[2],
                    fused.scale(at: 0), fused.scale(at: 1), fused.scale(at: 2),
                ])[0]
                return (qkvIn, parts[3], fused.scale(at: 3))
            }
            return (stacked[0..., 0..., ..<(3 * projSize)], stacked[0..., 0..., (3 * projSize)...], unitScale.array)
        }
        let qkvIn = concatenated([qProj(hidden), kProj(hidden), vProj(hidden)], axis: -1)
        return (qkvIn, gProj(hidden), unitScale.array)
    }

    private func forwardGeneral(
        hidden: MLXArray,
        batch: Int,
        steps: Int,
        dtype: DType,
        resolvedMask: MLXArray?,
        cache: ArraysCache?
    ) -> MLXArray {
        let (qkvIn, gateRawFlat, gateScale) = projectGeneralQKVG(hidden, dtype: dtype)
        let (qkv, convState) = qkvConv1d(qkvIn, state: cache?[0], mask: resolvedMask, lengths: cache?.currentLengths)
        let parts = MLX.split(qkv, parts: 3, axis: -1)
        let shape = [batch, steps, numHeads, headDim]
        let updateDType: DType = dtype == .float16 ? .float32 : dtype
        let (q, k) = prepareGeneralQK(parts[0], parts[1], shape: shape, updateDType: updateDType)
        let vRaw = parts[2].reshaped(shape).asType(updateDType)
        let (v, g, beta, logG) = computeGates(hidden: hidden, v: vRaw, batch: batch, steps: steps, updateDType: updateDType)
        let inputs = Raon1RDAInputs(q: q, k: k, v: v, g: g, beta: beta, logG: useChunkedPrefill && !training ? logG : nil)
        let (out, nextState) = Raon1RDAKernel.run(inputs, state: cache?[1], mask: resolvedMask, isTraining: training)
        if let cache {
            cache[0] = convState
            cache[1] = nextState
            cache.offset += steps
            cache.advance(steps)
        }
        return finalizeGeneralOutput(
            out,
            gateRaw: gateRawFlat.reshaped(shape),
            gateScale: gateScale,
            dtype: dtype,
            outShape: (batch, steps)
        )
    }

    private func prepareGeneralQK(
        _ qPart: MLXArray,
        _ kPart: MLXArray,
        shape: [Int],
        updateDType: DType
    ) -> (q: MLXArray, k: MLXArray) {
        if Device.defaultDevice() == .gpu && updateDType != .float64 && !training {
            let prepared = compiledRDAPrepareQK([
                qPart.reshaped(shape).asType(updateDType),
                kPart.reshaped(shape).asType(updateDType),
                MLXArray(invSqrtD, dtype: .float32),
                MLXArray(Float(1e-6), dtype: .float32),
            ])
            return (prepared[0], prepared[1])
        }
        return (
            (Self.l2Normalize(qPart.reshaped(shape)) * invSqrtD).asType(updateDType),
            Self.l2Normalize(kPart.reshaped(shape)).asType(updateDType)
        )
    }

    private func finalizeGeneralOutput(
        _ out: MLXArray,
        gateRaw: MLXArray,
        gateScale: MLXArray,
        dtype: DType,
        outShape: (batch: Int, steps: Int)
    ) -> MLXArray {
        let useCompiled = Device.defaultDevice() == .gpu && dtype != .float64 && !training
        if useCompiled {
            let foldO = Raon1GlobalScaledLinear.canFoldOutputScale(oProj, dtype: dtype)
            let oScale = foldO ? (Raon1GlobalScaledLinear.globalScaleArray(for: oProj) ?? unitScale.array) : unitScale.array
            let gated = compiledRDAOEpilogueScaled([
                out, oNorm.weight, gateRaw, MLXArray(oNorm.eps, dtype: .float32), gateScale, oScale,
            ])[0].reshaped(outShape.batch, outShape.steps, projSize)
            return foldO ? (oProj as! Raon1GlobalScaledLinear).callUnscaled(gated) : oProj(gated)
        }
        let normed = MLXFast.rmsNorm(out.asType(.float32), weight: oNorm.weight.asType(.float32), eps: oNorm.eps)
        let gated = (normed * sigmoid(gateRaw.asType(.float32) * gateScale)).asType(dtype)
        return oProj(gated.reshaped(outShape.batch, outShape.steps, projSize))
    }
}

extension Raon1RDA {
    private func projectGateInputs(
        _ hidden: MLXArray,
        useCompiled: Bool
    ) -> (beta: MLXArray, delta: MLXArray, fB: MLXArray, sB: MLXArray, sD: MLXArray, sFB: MLXArray) {
        if useCompiled, let bwf = resolvedBWF() {
            let stacked = bwf.callUnscaled(hidden)
            let chunks = MLX.split(stacked, indices: [numHeads, 2 * numHeads], axis: -1)
            let (fbOut, fbScale): (MLXArray, MLXArray)
            if let rgs = fBProj as? Raon1GlobalScaledLinear, rgs.bias == nil {
                fbOut = rgs.callUnscaled(chunks[2])
                fbScale = bwf.scale(at: 2) * rgs.globalScale.asType(.float32).reshaped([])
            } else {
                let fa = bwf.globalScales[2].map { (chunks[2].asType(.float32) * $0).asType(chunks[2].dtype) } ?? chunks[2]
                fbOut = fBProj(fa)
                fbScale = unitScale.array
            }
            return (chunks[0], chunks[1], fbOut, bwf.scale(at: 0), bwf.scale(at: 1), fbScale)
        }
        return (bProj(hidden), rdaWProj(hidden), fBProj(fAProj(hidden)), unitScale.array, unitScale.array, unitScale.array)
    }

    private func computeGates(
        hidden: MLXArray,
        v: MLXArray,
        batch: Int,
        steps: Int,
        updateDType: DType
    ) -> (v: MLXArray, g: MLXArray, beta: MLXArray, logG: MLXArray) {
        let useCompiled = Device.defaultDevice() == .gpu && updateDType != .float64 && !training
        let (betaRaw, delta, fBRaw, sB, sD, sFB) = projectGateInputs(hidden, useCompiled: useCompiled)
        let fBReshaped = fBRaw.reshaped(batch, steps, numHeads, headDim)
        let (aExp, dt32) = resolvedDecayConstants()
        if useCompiled {
            if let lowerBound {
                let lb = MLXArray(lowerBound, dtype: .float32)
                let res = compiledRDAGateBounded([v, betaRaw, delta, fBReshaped, dt32, aExp, lb, sB, sD, sFB])
                return (res[0], res[1], res[2], res[3])
            }
            let res = compiledRDAGateUnbounded([v, betaRaw, delta, fBReshaped, dt32, aExp, sB, sD, sFB])
            return (res[0], res[1], res[2], res[3])
        }
        let decay = (fBReshaped.asType(.float32) * sFB + dt32) * aExp
        let beta32 = betaRaw.asType(.float32) * sB
        let ratio = exp(-softplus(-beta32 - delta.asType(.float32) * sD) + softplus(-beta32))
        let gatedV = (v.asType(.float32) * ratio.expandedDimensions(axis: -1)).asType(updateDType)
        let logDecay = lowerBound.map { MLXArray($0, dtype: .float32) * sigmoid(decay) } ?? -softplus(decay)
        let g = exp(logDecay)
        let beta = sigmoid(beta32).asType(updateDType)
        return (gatedV, g, beta, logDecay)
    }
}
