import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum GigaChat4ProbeHelper {
    package static func applyHeadProbe(
        _ perHead: MLXArray,
        layerIdx: Int,
        heads: Int,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        guard let probe else { return perHead }
        var out = perHead
        if let mask = probe.headMask(layer: layerIdx) {
            let shaped = mask.ndim == 2
                ? mask.transposed(1, 0).reshaped(1, heads, mask.dim(0), 1)
                : mask.reshaped(1, heads, 1, 1)
            out = out * shaped.asType(out.dtype)
        }
        probe.headOutputs(layer: layerIdx, out)
        return out
    }
}

package final class GigaChat4MLAAttention: Module {
    let layerIdx: Int
    let mla: MLAConfig
    let numHeads: Int
    let qLoraRank: Int?
    let kvLoraRank: Int
    let qkNopeHeadDim: Int
    let qkRopeHeadDim: Int
    let vHeadDim: Int
    let qHeadDim: Int
    let rope: any RoPELayer
    private weak var validatedKvBProj: Linear?

    @ModuleInfo(key: "q_proj") var qProj: Linear?
    @ModuleInfo(key: "q_a_proj") var qAProj: Linear?
    @ModuleInfo(key: "q_a_layernorm") var qALayerNorm: RMSNorm?
    @ModuleInfo(key: "q_b_proj") var qBProj: Linear?
    @ModuleInfo(key: "kv_a_proj_with_mqa") var kvAProjWithMqa: Linear
    @ModuleInfo(key: "kv_a_layernorm") var kvALayerNorm: RMSNorm
    @ModuleInfo(key: "embed_q") var embedQ: Module?
    @ModuleInfo(key: "unembed_out") var unembedOut: Module?
    @ModuleInfo(key: "kv_b_proj") var kvBProj: Linear?
    @ModuleInfo(key: "g_proj") var gProj: Linear?
    @ModuleInfo(key: "o_proj") var oProj: Linear

    package init(_ config: GigaChat4Configuration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.numHeads = config.numAttentionHeads
        self.qLoraRank = config.qLoraRank
        self.kvLoraRank = config.kvLoraRank
        self.qkNopeHeadDim = config.qkNopeHeadDim
        self.qkRopeHeadDim = config.qkRopeHeadDim
        self.vHeadDim = config.vHeadDim
        self.qHeadDim = config.qkHeadDim
        let ropeScaling = Self.mlxRoPEScaling(config.ropeScaling)
        self.mla = MLAConfig(
            heads: numHeads,
            kvLoraRank: kvLoraRank,
            qkNopeHeadDim: qkNopeHeadDim,
            qkRopeHeadDim: qkRopeHeadDim,
            vHeadDim: vHeadDim,
            ropeScaling: ropeScaling
        )
        let hidden = config.hiddenSize
        let bias = config.attentionBias
        if let qLoraRank {
            self._qAProj.wrappedValue = Linear(hidden, qLoraRank, bias: bias)
            self._qALayerNorm.wrappedValue = RMSNorm(dimensions: qLoraRank, eps: config.rmsNormEps)
            self._qBProj.wrappedValue = Linear(qLoraRank, numHeads * qHeadDim, bias: false)
        } else {
            self._qProj.wrappedValue = Linear(hidden, numHeads * qHeadDim, bias: bias)
        }
        self._kvAProjWithMqa.wrappedValue = Linear(hidden, kvLoraRank + qkRopeHeadDim, bias: bias)
        self._kvALayerNorm.wrappedValue = RMSNorm(dimensions: kvLoraRank, eps: config.rmsNormEps)
        self._embedQ.wrappedValue = MultiLinear(inputDims: qkNopeHeadDim, outputDims: kvLoraRank, numHeads: numHeads)
        self._unembedOut.wrappedValue = MultiLinear(inputDims: kvLoraRank, outputDims: vHeadDim, numHeads: numHeads)
        if config.attentionGate {
            self._gProj.wrappedValue = Linear(hidden, numHeads * vHeadDim, bias: false)
        }
        self._oProj.wrappedValue = Linear(numHeads * vHeadDim, hidden, bias: bias)
        self.rope = initializeRope(
            dims: qkRopeHeadDim,
            base: config.ropeTheta,
            traditional: config.ropeInterleave,
            scalingConfig: ropeScaling,
            maxPositionEmbeddings: config.maxPositionEmbeddings
        )
    }

    package var projections: MLAProjections {
        if let kvBProj { return .combined(kvBProj) }
        guard let embedQ, let unembedOut else {
            preconditionFailure("GigaChat4MLAAttention missing MLA output projections")
        }
        return .perHead(embedQ: embedQ, unembedOut: unembedOut)
    }

    package func useCombinedProjection() {
        guard kvBProj == nil else { return }
        update(
            modules: ModuleChildren(values: [
                "embed_q": .none,
                "unembed_out": .none,
                "kv_b_proj": .value(Linear(kvLoraRank, numHeads * (qkNopeHeadDim + vHeadDim), bias: false)),
            ])
        )
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let offset = cache?.ropeOffset
        let (qNope, qPe) = projectQuery(x, batch: batch, length: length, offset: offset)
        let (kvLatent, kPe) = projectLatentKV(x, batch: batch, length: length, offset: offset)
        let (latent, pe) = cache?.update(keys: kvLatent, values: kPe) ?? (kvLatent, kPe)
        var attended = mla.attention(
            qNope: qNope,
            qPe: qPe,
            latent: latent,
            pe: pe,
            mask: mask,
            projections: checkedProjections()
        )
        attended = GigaChat4ProbeHelper.applyHeadProbe(attended, layerIdx: layerIdx, heads: numHeads, probe: probe)
        var merged = attended.transposed(0, 2, 1, 3).reshaped(batch, length, -1)
        if let gProj {
            merged = merged * sigmoid(gProj(x).asType(.float32)).asType(merged.dtype)
        }
        return oProj(merged)
    }

    private func projectQuery(
        _ x: MLXArray,
        batch: Int,
        length: Int,
        offset: RoPEOffset?
    ) -> (qNope: MLXArray, qPe: MLXArray) {
        let qRaw: MLXArray
        if let qAProj, let qALayerNorm, let qBProj {
            qRaw = qBProj(qALayerNorm(qAProj(x)))
        } else if let qProj {
            qRaw = qProj(x)
        } else {
            preconditionFailure("GigaChat4MLAAttention missing query projection")
        }
        let shaped = qRaw.reshaped(batch, length, numHeads, qHeadDim).transposed(0, 2, 1, 3)
        let parts = split(shaped, indices: [qkNopeHeadDim], axis: -1)
        return (parts[0], applyRotaryPosition(rope, to: parts[1], offset: offset))
    }

    private func projectLatentKV(
        _ x: MLXArray,
        batch: Int,
        length: Int,
        offset: RoPEOffset?
    ) -> (kvLatent: MLXArray, kPe: MLXArray) {
        let splitKV = split(kvAProjWithMqa(x), indices: [kvLoraRank], axis: -1)
        let kvLatent = expandedDimensions(kvALayerNorm(splitKV[0]), axis: 1)
        let kPeRaw = splitKV[1].reshaped(batch, length, 1, qkRopeHeadDim).transposed(0, 2, 1, 3)
        return (kvLatent, applyRotaryPosition(rope, to: kPeRaw, offset: offset))
    }

    private func checkedProjections() -> MLAProjections {
        let current = projections
        if let kvBProj, validatedKvBProj === kvBProj { return current }
        do {
            try current.validate(mla, context: "gigachat4")
        } catch {
            preconditionFailure("\(error)")
        }
        validatedKvBProj = kvBProj
        return current
    }

    private static func mlxRoPEScaling(_ raw: [String: GigaChat4ConfigScalar]?) -> [String: StringOrNumber]? {
        raw?.mapValues { scalar in
            switch scalar {
            case .bool(let v): .bool(v)
            case .int(let v): .int(v)
            case .float(let v): .float(v)
            case .ints(let v): .ints(v)
            case .floats(let v): .floats(v)
            case .string(let v): .string(v)
            }
        }
    }
}

package final class GigaChat4RMSNormGated: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let eps: Float

    package init(dimensions: Int, eps: Float) {
        self.eps = eps
        self._weight.wrappedValue = MLXArray.ones([dimensions])
        super.init()
    }

    package func callAsFunction(_ hiddenStates: MLXArray, gate: MLXArray? = nil) -> MLXArray {
        var x = MLXFast.rmsNorm(hiddenStates, weight: weight, eps: eps)
        if let gate {
            x = (silu(gate.asType(.float32)) * x.asType(.float32)).asType(hiddenStates.dtype)
        }
        return x
    }
}

package final class GigaChat4LinearAttention: Module {
    let layerIdx: Int
    let hiddenSize: Int
    let numKHeads: Int
    let numVHeads: Int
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
    @ModuleInfo(key: "norm") var norm: GigaChat4RMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear

    package init(_ config: GigaChat4Configuration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.hiddenSize = config.hiddenSize
        self.numKHeads = config.linearNumKeyHeads
        self.numVHeads = config.linearNumValueHeads
        self.headKDim = config.linearKeyHeadDim
        self.headVDim = config.linearValueHeadDim
        self.keyDim = numKHeads * headKDim
        self.valueDim = numVHeads * headVDim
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
        self._dtBias.wrappedValue = MLXArray.ones([numVHeads], dtype: .float32)
        self._aLog.wrappedValue = log(MLXRandom.uniform(low: 0.01, high: 16, [numVHeads], dtype: .float32))
        self._norm.wrappedValue = GigaChat4RMSNormGated(dimensions: headVDim, eps: config.rmsNormEps)
        self._outProj.wrappedValue = Linear(valueDim, hiddenSize, bias: false)
    }

    package func callAsFunction(
        _ x: MLXArray,
        cache: ArraysCache? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let batch = x.dim(0)
        let steps = x.dim(1)
        guard steps > 0 else { return MLXArray.zeros([batch, 0, hiddenSize], dtype: x.dtype) }
        let ssmMask = cache?.makeMask(N: steps)
        let (convOut, newConvState) = convolveQKV(x, batch: batch, cache: cache, mask: ssmMask)
        let (qNormed, kNormed, v) = normalizeQKV(convOut, batch: batch, steps: steps)
        let (out, newRecState) = gatedDeltaUpdate(
            q: qNormed,
            k: kNormed,
            v: v,
            a: inProjA(x),
            b: inProjB(x),
            aLog: aLog,
            dtBias: dtBias,
            state: cache?[1],
            mask: ssmMask,
            useKernel: !training
        )
        if let cache {
            cache[0] = newConvState
            cache[1] = newRecState
            cache.advance(steps)
        }
        let z = inProjZ(x).reshaped(batch, steps, numVHeads, headVDim)
        var gated = norm(out, gate: z)
        if let probe {
            let perHead = GigaChat4ProbeHelper.applyHeadProbe(
                gated.transposed(0, 2, 1, 3),
                layerIdx: layerIdx,
                heads: numVHeads,
                probe: probe
            )
            gated = perHead.transposed(0, 2, 1, 3)
        }
        return outProj(gated.reshaped(batch, steps, -1))
    }

    private func convolveQKV(
        _ x: MLXArray,
        batch: Int,
        cache: ArraysCache?,
        mask: MLXArray?
    ) -> (convOut: MLXArray, newState: MLXArray) {
        var qkv = inProjQKV(x)
        if let mask {
            qkv = MLX.where(mask[.ellipsis, .newAxis], qkv, 0)
        }
        let history = max(convKernelSize - 1, 0)
        let prevConv = cache?[0] ?? MLXArray.zeros([batch, history, convDim], dtype: qkv.dtype)
        let convInput = concatenated([prevConv, qkv], axis: 1)
        let newState = history == 0
            ? MLXArray.zeros([batch, 0, convDim], dtype: qkv.dtype)
            : contiguous(convInput[0..., (convInput.dim(1) - history)..., 0...])
        return (silu(conv1d(convInput)), newState)
    }

    private func normalizeQKV(_ convOut: MLXArray, batch: Int, steps: Int) -> (MLXArray, MLXArray, MLXArray) {
        let splitConv = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let q = splitConv[0].reshaped(batch, steps, numKHeads, headKDim)
        let k = splitConv[1].reshaped(batch, steps, numKHeads, headKDim)
        let v = splitConv[2].reshaped(batch, steps, numVHeads, headVDim)
        let invScale = pow(Float(headKDim), -0.5)
        let qNormed = MLXArray(invScale * invScale).asType(q.dtype) * MLXFast.rmsNorm(q, weight: MLXArray.mlxNone, eps: 1e-6)
        let kNormed = MLXArray(invScale).asType(k.dtype) * MLXFast.rmsNorm(k, weight: MLXArray.mlxNone, eps: 1e-6)
        return (qNormed, kNormed, v)
    }
}

package final class GigaChat4MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    package init(hiddenSize: Int, intermediateSize: Int, bias: Bool = false) {
        self._gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: bias)
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: bias)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: bias)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

package enum GigaChat4Router {
    package struct Config: Sendable, Equatable {
        package let topK: Int
        package let nGroup: Int
        package let topkGroup: Int
        package let normTopkProb: Bool
        package let routedScalingFactor: Float
        package let scoringFunc: String

        package init(_ config: GigaChat4Configuration) {
            self.topK = config.numExpertsPerTok
            self.nGroup = config.nGroup ?? 1
            self.topkGroup = config.topkGroup ?? 1
            self.normTopkProb = config.normTopkProb
            self.routedScalingFactor = config.routedScalingFactor
            self.scoringFunc = config.scoringFunc
        }
    }

    package static func route(
        logits: MLXArray,
        expertBias: MLXArray?,
        config: Config,
        expertMask: MLXArray? = nil
    ) -> FusedMoERouterOutput {
        let k = min(max(1, config.topK), max(1, logits.dim(-1)))
        let z = logits.asType(.float32)
        var safeZ = MLX.where(isNaN(z), MLXArray(-Float.infinity, dtype: .float32), z)
        if config.scoringFunc == "softmax" {
            if let expertMask {
                safeZ = MLX.where(expertMask .> 0, safeZ, MLXArray(-Float.infinity, dtype: .float32))
            }
            let scores = FusedMoERouterKernel.safeSoftmax(safeZ)
            return selectTopK(scores: scores, expertBias: expertBias, config: config, k: k, expertMask: expertMask)
        }
        let scores = sigmoid(safeZ)
        return selectTopK(scores: scores, expertBias: expertBias, config: config, k: k, expertMask: expertMask)
    }

    private static func selectTopK(
        scores rawScores: MLXArray,
        expertBias: MLXArray?,
        config: Config,
        k: Int,
        expertMask: MLXArray?
    ) -> FusedMoERouterOutput {
        var scores = rawScores
        var choice = expertBias.map { scores + sanitizedBias($0) } ?? scores
        if let expertMask {
            let keep = expertMask .> 0
            scores = MLX.where(keep, scores, MLXArray(Float(0), dtype: .float32))
            choice = MLX.where(keep, choice, MLXArray(-Float.infinity, dtype: .float32))
        }
        if config.nGroup > 1, config.nGroup > config.topkGroup {
            choice = maskInactiveGroups(choice, nGroup: config.nGroup, topkGroup: config.topkGroup)
        }
        let indices = stopGradient(argSort(-choice, axis: -1)[.ellipsis, ..<k]).asType(.int32)
        var selected = takeAlong(scores, indices, axis: -1)
        if config.normTopkProb {
            let denom = selected.sum(axis: -1, keepDims: true) + MLXArray(Float(1e-20), dtype: .float32)
            selected = selected / denom
        }
        let weighted = config.routedScalingFactor == 1.0 ? selected : (selected * config.routedScalingFactor)
        return FusedMoERouterOutput(indices: indices, weights: weighted)
    }

    private static func maskInactiveGroups(_ choice: MLXArray, nGroup: Int, topkGroup: Int) -> MLXArray {
        let experts = choice.dim(-1)
        let perGroup = experts / max(1, nGroup)
        let prefix = Array(choice.shape.dropLast())
        let grouped = choice.reshaped(prefix + [nGroup, perGroup])
        let groupScores = MLX.top(grouped, k: min(2, perGroup), axis: -1).sum(axis: -1, keepDims: true)
        let dropCount = nGroup - topkGroup
        let dropIdx = stopGradient(argPartition(groupScores, kth: dropCount - 1, axis: -2)[.ellipsis, ..<dropCount, 0...])
        let expandedDrop = broadcast(dropIdx, to: prefix + [dropCount, perGroup])
        let masked = putAlong(grouped, expandedDrop, values: MLXArray(-Float.infinity, dtype: grouped.dtype), axis: -2)
        return masked.reshaped(choice.shape)
    }

    private static func sanitizedBias(_ expertBias: MLXArray) -> MLXArray {
        let bias = expertBias.asType(.float32)
        return MLX.where(isFinite(bias), bias, MLXArray(Float(0), dtype: .float32))
    }
}

package final class GigaChat4MoEGate: Module {
    let routerConfig: GigaChat4Router.Config

    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "e_score_correction_bias") var eScoreCorrectionBias: MLXArray?

    package init(_ config: GigaChat4Configuration) {
        self.routerConfig = GigaChat4Router.Config(config)
        self._weight.wrappedValue = MLXRandom.normal([config.nRoutedExperts, config.hiddenSize], dtype: .float32) * Float(0.02)
        if config.usesExpertBias {
            self._eScoreCorrectionBias.wrappedValue = MLXArray.zeros([config.nRoutedExperts], dtype: .float32)
        }
    }

    package func callAsFunction(
        _ x: MLXArray,
        layerIdx: Int = 0,
        probe: (any ForwardProbe)? = nil
    ) -> FusedMoERouterOutput {
        let logits = matmul(x.asType(.float32), weight.asType(.float32).T)
        probe?.routerLogits(layer: layerIdx, logits)
        let routed = GigaChat4Router.route(
            logits: logits,
            expertBias: eScoreCorrectionBias,
            config: routerConfig,
            expertMask: probe?.expertMask(layer: layerIdx)
        )
        probe?.routerTopK(layer: layerIdx, indices: routed.indices, gates: routed.weights)
        return routed
    }
}

package final class GigaChat4SparseMoE: Module, UnaryLayer {
    let layerIdx: Int

    @ModuleInfo(key: "gate") var gate: GigaChat4MoEGate
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_experts") var sharedExperts: GigaChat4MLP?

    package init(_ config: GigaChat4Configuration, layerIdx: Int = 0) {
        self.layerIdx = layerIdx
        self._gate.wrappedValue = GigaChat4MoEGate(config)
        self._switchMLP.wrappedValue = SwitchGLU(
            inputDims: config.hiddenSize,
            hiddenDims: config.moeIntermediateSize,
            numExperts: config.nRoutedExperts
        )
        if config.nSharedExperts > 0 {
            self._sharedExperts.wrappedValue = GigaChat4MLP(
                hiddenSize: config.hiddenSize,
                intermediateSize: config.resolvedSharedExpertIntermediateSize
            )
        }
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        callAsFunction(x, probe: nil)
    }

    package func callAsFunction(_ x: MLXArray, probe: (any ForwardProbe)?) -> MLXArray {
        let routed = gate(x, layerIdx: layerIdx, probe: probe)
        let expertOut = switchMLP(x, routed.indices)
        var out = (expertOut.asType(.float32) * routed.weights.expandedDimensions(axis: -1))
            .sum(axis: -2)
            .asType(x.dtype)
        if let sharedExperts {
            out = out + sharedExperts(x)
        }
        return out
    }
}
