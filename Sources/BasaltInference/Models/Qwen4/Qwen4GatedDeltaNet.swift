import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class Qwen4GDNCache: KVCache, Qwen4PLEHistoryCache {
    public static let maximumRewind = 16

    private struct Checkpoint {
        let slots: [MLXArray?]
        let offset: Int
    }

    private var slots: [MLXArray?] = [nil, nil, nil, nil]
    private var checkpoints: [Checkpoint] = []
    package var pleHistory = Qwen4PLETokenHistory()
    package var suppressMultiStepCheckpoints = false
    public var offset: Int = 0
    public var maxSize: Int? { nil }

    public init() {}

    public var isTrimmable: Bool { false }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        (keys, values)
    }

    public func isTrimmable(after positions: Int) -> Bool {
        positions >= 0 && positions <= Self.maximumRewind
    }

    public subscript(_ index: Int) -> MLXArray? {
        get { slots[index] }
        set { slots[index] = newValue }
    }

    public func advance(_ steps: Int) {
        offset += steps
    }

    public var hasCheckpoints: Bool { !checkpoints.isEmpty }

    public func resetCheckpoints(savingCurrent: Bool) {
        checkpoints.removeAll(keepingCapacity: true)
        if savingCurrent {
            checkpoints.append(Checkpoint(slots: slots, offset: offset))
        }
    }

    public func pushCheckpoint() {
        checkpoints.append(Checkpoint(slots: slots, offset: offset))
        let limit = Self.maximumRewind + 1
        if checkpoints.count > limit {
            checkpoints.removeFirst(checkpoints.count - limit)
        }
    }

    @discardableResult
    public func trim(_ n: Int) -> Int {
        guard n > 0, checkpoints.count > n else { return 0 }
        checkpoints.removeLast(n)
        guard let restored = checkpoints.last else { return 0 }
        slots = restored.slots
        offset = restored.offset
        pleHistory.trim(n)
        return n
    }

    public func innerState() -> [MLXArray] {
        slots.compactMap { $0 }
    }

    public var state: [MLXArray] {
        get { slots.compactMap { $0 } }
        set {
            slots = [nil, nil, nil, nil]
            for index in 0 ..< min(4, newValue.count) {
                slots[index] = newValue[index]
            }
            checkpoints.removeAll()
        }
    }

    public var metaState: [String] {
        get { [String(offset)] + (pleHistory.encodedMeta().map { [$0] } ?? []) }
        set {
            if let first = newValue.first, let parsed = Int(first) {
                offset = parsed
            }
            pleHistory.decodeMeta(from: newValue)
        }
    }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        .none
    }

    public func copy() -> any KVCache {
        let copied = Qwen4GDNCache()
        copied.slots = slots.map { $0?[.ellipsis] }
        copied.offset = offset
        copied.pleHistory = pleHistory
        return copied
    }
}

package final class Qwen4GatedDeltaNet: Module {
    let hiddenSize: Int
    let numVHeads: Int
    let numKHeads: Int
    let headKDim: Int
    let headVDim: Int
    let keyDim: Int
    let valueDim: Int
    let convKernelSize: Int
    let convDim: Int

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") var inProjA: Linear
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ModuleInfo(key: "norm") var norm: Qwen4RMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear

    package init(_ config: Qwen4Configuration) {
        self.hiddenSize = config.hiddenSize
        self.numVHeads = config.linearNumValueHeads
        self.numKHeads = config.linearNumKeyHeads
        self.headKDim = config.linearKeyHeadDim
        self.headVDim = config.linearValueHeadDim
        self.keyDim = headKDim * numKHeads
        self.valueDim = headVDim * numVHeads
        self.convKernelSize = config.linearConvKernelDim
        self.convDim = keyDim * 2 + valueDim

        self._conv1d.wrappedValue = Conv1d(
            inputChannels: convDim,
            outputChannels: convDim,
            kernelSize: convKernelSize,
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: convDim,
            bias: false
        )
        self._inProjQKV.wrappedValue = Linear(hiddenSize, convDim, bias: false)
        self._inProjZ.wrappedValue = Linear(hiddenSize, valueDim, bias: false)
        self._inProjB.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)
        self._inProjA.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)
        self._dtBias.wrappedValue = MLXArray.ones([numVHeads])
        self._aLog.wrappedValue = log(MLXRandom.uniform(low: 0.01, high: 16.0, [numVHeads]))
        self._norm.wrappedValue = Qwen4RMSNormGated(
            dimensions: headVDim,
            eps: config.rmsNormEps,
            activation: config.effectiveOutputGateType
        )
        self._outProj.wrappedValue = Linear(valueDim, hiddenSize, bias: false)
        super.init()
    }

    package func callAsFunction(
        _ x: MLXArray,
        cache: (any KVCache)? = nil,
        mask: MLXArray? = nil,
        useKernel: Bool? = nil,
        layerIdx: Int = 0,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let steps = x.dim(1)
        if let gdnCache = cache as? Qwen4GDNCache,
           !gdnCache.suppressMultiStepCheckpoints,
           steps > 1,
           steps <= Qwen4GDNCache.maximumRewind,
           gdnCache.offset > 0
        {
            gdnCache.resetCheckpoints(savingCurrent: true)
            var pieces: [MLXArray] = []
            pieces.reserveCapacity(steps)
            for idx in 0 ..< steps {
                let slice = x[0..., idx ..< (idx + 1), 0...]
                pieces.append(forwardStep(slice, cache: cache, mask: nil, useKernel: useKernel))
                gdnCache.pushCheckpoint()
            }
            return concatenated(pieces, axis: 1)
        }
        if let gdnCache = cache as? Qwen4GDNCache {
            if steps == 1 {
                if !gdnCache.hasCheckpoints {
                    gdnCache.resetCheckpoints(savingCurrent: true)
                }
            } else {
                gdnCache.resetCheckpoints(savingCurrent: false)
            }
        }
        let out: MLXArray
        if Qwen4Dispatch.enabled, mask == nil, probe == nil, useKernel != false, let cache = cache as? Qwen4GDNCache,
           let projected = decodeDelta(x, cache: cache) {
            out = projected
        } else {
            out = forwardStep(x, cache: cache, mask: mask, useKernel: useKernel, layerIdx: layerIdx, probe: probe)
        }
        if let gdnCache = cache as? Qwen4GDNCache, steps == 1 {
            gdnCache.pushCheckpoint()
        }
        return out
    }

    package func forwardStep(
        _ x: MLXArray,
        cache: (any KVCache)?,
        mask: MLXArray?,
        useKernel: Bool?,
        layerIdx: Int = 0,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let (b, s, dtype) = (x.dim(0), x.dim(1), x.dtype)
        var qkv = inProjQKV(x)
        let z = inProjZ(x).reshaped(b, s, numVHeads, headVDim)
        let betaIn = inProjB(x)
        let aIn = inProjA(x)
        let arraysCache = cache as? ArraysCache
        let gdnCache = cache as? Qwen4GDNCache
        let effectiveMask = mask ?? arraysCache?.makeMask(N: s)
        if let effectiveMask {
            qkv = MLX.where(effectiveMask[.ellipsis, .newAxis], qkv, 0)
        }
        let (convOut, newConvState) = applyConv(qkv: qkv, convState: gdnCache?[0] ?? arraysCache?[0], batch: b, dtype: dtype)
        let parts = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let qRaw = parts[0].reshaped(b, s, numKHeads, headKDim)
        let kRaw = parts[1].reshaped(b, s, numKHeads, headKDim)
        let v = parts[2].reshaped(b, s, numVHeads, headVDim)
        let qScale = pow(Float(headKDim), -0.5)
        let qNorm = Qwen4FusedOps.l2NormScaledGPU(qRaw, scale: qScale, outDType: dtype)
            ?? (Self.l2Norm(qRaw) * qScale).asType(dtype)
        let kNorm = Qwen4FusedOps.l2NormScaledGPU(kRaw, scale: 1.0, outDType: dtype)
            ?? Self.l2Norm(kRaw).asType(dtype)
        let (y, newRecState) = gatedDeltaUpdate(
            q: qNorm, k: kNorm, v: v, a: aIn, b: betaIn,
            aLog: aLog, dtBias: dtBias, state: gdnCache?[1] ?? arraysCache?[1],
            mask: effectiveMask, useKernel: useKernel ?? !training
        )
        if let gdnCache {
            gdnCache[0] = newConvState
            gdnCache[1] = newRecState
            gdnCache.advance(s)
        } else if let arraysCache {
            arraysCache[0] = newConvState
            arraysCache[1] = newRecState
            arraysCache.offset += s
            arraysCache.advance(s)
        }
        var gated = norm(y, gate: z)
        if let probe {
            let perHead = Qwen4ForwardProbe.applyHeadMask(gated.transposed(0, 2, 1, 3), layerIdx: layerIdx, probe: probe)
            gated = perHead.transposed(0, 2, 1, 3)
        }
        return outProj(gated.reshaped(b, s, valueDim))
    }

    private func applyConv(
        qkv: MLXArray,
        convState: MLXArray?,
        batch: Int,
        dtype: DType
    ) -> (out: MLXArray, nextState: MLXArray) {
        let stateLen = max(0, convKernelSize - 1)
        guard stateLen > 0 else {
            let out = silu(conv1d(qkv))
            return (out, MLXArray.zeros([batch, 0, convDim], dtype: dtype))
        }
        if !training, qkv.dim(1) == 1, conv1d.bias == nil, conv1d.groups == convDim,
           conv1d.padding == 0, conv1d.stride == 1, conv1d.dilation == 1,
           let step = Qwen4FusedOps.depthwiseConv1dStepGPU(
               prior: convState, stepInput: qkv, weight: conv1d.weight,
               kernelSize: convKernelSize, dilation: 1, applySilu: true
           ) {
            return (step.out, step.nextState)
        }
        let prior = convState ?? MLXArray.zeros([batch, stateLen, convDim], dtype: dtype)
        let combined = concatenated([prior, qkv], axis: 1)
        let nextState = contiguous(combined[0..., (combined.dim(1) - stateLen)..., 0...])
        let out = silu(conv1d(combined))
        return (out, nextState)
    }

    private static func l2Norm(_ x: MLXArray) -> MLXArray {
        let fp = x.asType(.float32)
        return fp * rsqrt((fp * fp).sum(axis: -1, keepDims: true) + 1e-6)
    }
}
