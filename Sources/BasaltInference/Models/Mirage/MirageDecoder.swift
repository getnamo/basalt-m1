import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class MirageDecoderSelfAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ParameterInfo(key: "q_taps") var qTaps: MLXArray
    @ParameterInfo(key: "k_taps") var kTaps: MLXArray
    @ParameterInfo(key: "v_taps") var vTaps: MLXArray
    @ModuleInfo(key: "q_norm") var qNorm: MirageZCRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: MirageZCRMSNorm
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    let heads: Int
    let kvHeads: Int
    let qkDim: Int
    let vDim: Int
    let taps: Int
    let scale: Float
    let rope: RoPE

    init(_ arch: MirageArchitectureConfig) {
        self.heads = arch.numHeads
        self.kvHeads = arch.kvHeads
        self.qkDim = arch.qkDim
        self.vDim = arch.vDim
        self.taps = arch.taps
        self.scale = 1.0 / Float(arch.qkDim).squareRoot()
        self.rope = RoPE(dimensions: arch.qkDim, traditional: false, base: arch.rope)
        let qOut = heads * qkDim
        let kOut = kvHeads * qkDim
        let vOut = kvHeads * vDim
        let outDim = heads * vDim
        self._qProj.wrappedValue = Linear(arch.dim, qOut, bias: false)
        self._kProj.wrappedValue = Linear(arch.dim, kOut, bias: false)
        self._vProj.wrappedValue = Linear(arch.dim, vOut, bias: false)
        self._qTaps.wrappedValue = Self.identityTaps(taps: arch.taps, width: qOut)
        self._kTaps.wrappedValue = Self.identityTaps(taps: arch.taps, width: kOut)
        self._vTaps.wrappedValue = Self.identityTaps(taps: arch.taps, width: vOut)
        self._qNorm.wrappedValue = MirageZCRMSNorm(dimensions: qkDim, eps: arch.rmsNormEps)
        self._kNorm.wrappedValue = MirageZCRMSNorm(dimensions: qkDim, eps: arch.rmsNormEps)
        self._gateProj.wrappedValue = Linear(arch.dim, outDim, bias: false)
        self._outProj.wrappedValue = Linear(outDim, arch.dim, bias: false)
        super.init()
    }

    private static func identityTaps(taps: Int, width: Int) -> MLXArray {
        let head = MLXArray.ones([1, width], dtype: .float32)
        if taps <= 1 { return head }
        return concatenated([head, MLXArray.zeros([taps - 1, width], dtype: .float32)], axis: 0)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: MirageKVCache?) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        var q = qProj(x)
        var k = kProj(x)
        var v = vProj(x)
        if let cache {
            q = cache.appendAndConvolveTaps(q, history: &cache.qTapsHistory, tapsWeight: qTaps, taps: taps)
            k = cache.appendAndConvolveTaps(k, history: &cache.kTapsHistory, tapsWeight: kTaps, taps: taps)
            v = cache.appendAndConvolveTaps(v, history: &cache.vTapsHistory, tapsWeight: vTaps, taps: taps)
        } else if taps > 1 {
            q = applyUncachedTaps(q, weight: qTaps)
            k = applyUncachedTaps(k, weight: kTaps)
            v = applyUncachedTaps(v, weight: vTaps)
        }
        q = qNorm(q.reshaped(b, l, heads, qkDim).transposed(0, 2, 1, 3))
        k = kNorm(k.reshaped(b, l, kvHeads, qkDim).transposed(0, 2, 1, 3))
        v = v.reshaped(b, l, kvHeads, vDim).transposed(0, 2, 1, 3)
        q = applyRotaryPosition(rope, to: q, offset: cache?.ropeOffset)
        k = applyRotaryPosition(rope, to: k, offset: cache?.ropeOffset)
        let attended = attentionWithCacheUpdate(queries: q, keys: k, values: v, cache: cache, scale: scale, mask: mask)
        let merged = attended.transposed(0, 2, 1, 3).reshaped(b, l, heads * vDim)
        return outProj(merged * sigmoid(gateProj(x)))
    }

    private func applyUncachedTaps(_ z: MLXArray, weight: MLXArray) -> MLXArray {
        let w = weight.asType(z.dtype)
        var acc = z * w[0]
        for j in 1 ..< taps {
            acc = acc + MirageMath.shiftRight(z, offset: j) * w[j]
        }
        return acc
    }
}

final class MirageDecoderCrossAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: MirageZCRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: MirageZCRMSNorm
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    let heads: Int
    let qkDim: Int
    let vDim: Int
    let scale: Float

    init(_ arch: MirageArchitectureConfig) {
        self.heads = arch.numHeads
        self.qkDim = arch.qkDim
        self.vDim = arch.vDim
        self.scale = 1.0 / Float(arch.qkDim).squareRoot()
        let qDim = heads * qkDim
        let outDim = heads * vDim
        self._qProj.wrappedValue = Linear(arch.dim, qDim, bias: false)
        self._kProj.wrappedValue = Linear(arch.dim, qDim, bias: false)
        self._vProj.wrappedValue = Linear(arch.dim, outDim, bias: false)
        self._qNorm.wrappedValue = MirageZCRMSNorm(dimensions: qkDim, eps: arch.rmsNormEps)
        self._kNorm.wrappedValue = MirageZCRMSNorm(dimensions: qkDim, eps: arch.rmsNormEps)
        self._gateProj.wrappedValue = Linear(arch.dim, outDim, bias: false)
        self._outProj.wrappedValue = Linear(outDim, arch.dim, bias: false)
    }

    func callAsFunction(_ x: MLXArray, memory: MLXArray, memoryMask: MLXArray? = nil, cache: MirageKVCache?) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let q = qNorm(qProj(x).reshaped(b, l, heads, qkDim).transposed(0, 2, 1, 3))
        let k: MLXArray
        let v: MLXArray
        if let ck = cache?.crossKeys, let cv = cache?.crossValues {
            k = ck
            v = cv
        } else {
            let m = memory.dim(1)
            k = kNorm(kProj(memory).reshaped(b, m, heads, qkDim).transposed(0, 2, 1, 3))
            v = vProj(memory).reshaped(b, m, heads, vDim).transposed(0, 2, 1, 3)
            cache?.crossKeys = k
            cache?.crossValues = v
        }
        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode = memoryMask.map { .array($0) } ?? .none
        let attended = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: maskMode)
        let merged = attended.transposed(0, 2, 1, 3).reshaped(b, l, heads * vDim)
        return outProj(merged * sigmoid(gateProj(x)))
    }
}

final class MirageHadamardMLP: Module, UnaryLayer {
    static let condRank = 8

    @ParameterInfo(key: "w1a") var w1a: MLXArray
    @ParameterInfo(key: "w1b") var w1b: MLXArray
    @ParameterInfo(key: "w2a") var w2a: MLXArray
    @ParameterInfo(key: "w2b") var w2b: MLXArray
    @ParameterInfo(key: "w3a") var w3a: MLXArray
    @ParameterInfo(key: "w3b") var w3b: MLXArray
    @ParameterInfo(key: "d1") var d1: MLXArray
    @ParameterInfo(key: "d2") var d2: MLXArray
    @ParameterInfo(key: "b2") var b2: MLXArray
    @ParameterInfo(key: "d3") var d3: MLXArray
    @ParameterInfo(key: "d4") var d4: MLXArray
    @ParameterInfo(key: "cond_v") var condV: MLXArray
    @ParameterInfo(key: "cond_u") var condU: MLXArray

    private struct PermutationBox {
        let perm1: MLXArray
        let perm2: MLXArray
    }

    let dim: Int
    let paddedDim: Int
    private let perms: PermutationBox

    init(_ arch: MirageArchitectureConfig) {
        self.dim = arch.dim
        self.paddedDim = arch.hadamardPaddedDim
        let (ba, bb) = arch.hadamardBlockDims
        self.perms = PermutationBox(
            perm1: MLXArray(MirageMath.numpyPermutation(n: paddedDim, seed: 11)),
            perm2: MLXArray(MirageMath.numpyPermutation(n: paddedDim, seed: 13))
        )
        self._w1a.wrappedValue = MirageMath.walshMatrix(size: ba)
        self._w1b.wrappedValue = MirageMath.walshMatrix(size: bb)
        self._w2a.wrappedValue = MirageMath.walshMatrix(size: ba)
        self._w2b.wrappedValue = MirageMath.walshMatrix(size: bb)
        self._w3a.wrappedValue = MirageMath.walshMatrix(size: ba)
        self._w3b.wrappedValue = MirageMath.walshMatrix(size: bb)
        self._d1.wrappedValue = MLXArray.ones([paddedDim], dtype: .float32)
        self._d2.wrappedValue = MLXArray.ones([paddedDim], dtype: .float32)
        self._b2.wrappedValue = MLXArray.zeros([paddedDim], dtype: .float32)
        self._d3.wrappedValue = MLXArray.ones([paddedDim], dtype: .float32)
        self._d4.wrappedValue = MLXArray.full([paddedDim], values: MLXArray(Float(0.02)), dtype: .float32)
        self._condV.wrappedValue = MLXArray.zeros([dim, Self.condRank], dtype: .float32)
        self._condU.wrappedValue = MLXArray.zeros([Self.condRank, paddedDim], dtype: .float32)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let dt = x.dtype
        let cond = Float(1) + matmul(softmax(matmul(x, condV.asType(dt)), axis: -1), condU.asType(dt))
        var z: MLXArray
        if paddedDim > dim {
            let widths = Array(repeating: IntOrPair(0), count: max(0, x.ndim - 1)) + [IntOrPair((0, paddedDim - dim))]
            z = padded(x, widths: widths)
        } else {
            z = x
        }
        z = kronApply(d1.asType(dt) * z, a: w1a.asType(dt), b: w1b.asType(dt)).take(perms.perm1, axis: -1)
        z = kronApply(silu(d2.asType(dt) * cond * z + b2.asType(dt)), a: w2a.asType(dt), b: w2b.asType(dt)).take(perms.perm2, axis: -1)
        z = kronApply(d3.asType(dt) * z, a: w3a.asType(dt), b: w3b.asType(dt))
        let out = d4.asType(dt) * z
        return paddedDim > dim ? out[.ellipsis, ..<dim] : out
    }

    private func kronApply(_ z: MLXArray, a: MLXArray, b: MLXArray) -> MLXArray {
        let lead = Array(z.shape.dropLast())
        let reshaped = z.reshaped(lead + [a.dim(0), b.dim(0)])
        return matmul(matmul(a.T, reshaped), b).reshaped(lead + [a.dim(0) * b.dim(0)])
    }
}

final class MirageDecoderBlock: Module {
    @ModuleInfo(key: "ZCRMSNorm_0") var zcNorm0: MirageZCRMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: MirageDecoderSelfAttention
    @ModuleInfo(key: "post_attn_norm") var postAttnNorm: MirageZCRMSNorm
    @ParameterInfo(key: "attn_gate") var attnGate: MLXArray
    @ModuleInfo(key: "cross_norm") var crossNorm: MirageZCRMSNorm
    @ModuleInfo(key: "cross_attn") var crossAttn: MirageDecoderCrossAttention
    @ModuleInfo(key: "post_cross_norm") var postCrossNorm: MirageZCRMSNorm
    @ParameterInfo(key: "cross_gate") var crossGate: MLXArray
    @ModuleInfo(key: "pre_hada_norm") var preHadaNorm: MirageZCRMSNorm
    @ModuleInfo(key: "hadamard_mlp") var hadamardMLP: MirageHadamardMLP

    let dim: Int

    init(_ arch: MirageArchitectureConfig) {
        self.dim = arch.dim
        self._zcNorm0.wrappedValue = MirageZCRMSNorm(dimensions: arch.dim, eps: arch.rmsNormEps)
        self._selfAttn.wrappedValue = MirageDecoderSelfAttention(arch)
        self._postAttnNorm.wrappedValue = MirageZCRMSNorm(dimensions: arch.dim, eps: arch.rmsNormEps)
        self._attnGate.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        self._crossNorm.wrappedValue = MirageZCRMSNorm(dimensions: arch.dim, eps: arch.rmsNormEps)
        self._crossAttn.wrappedValue = MirageDecoderCrossAttention(arch)
        self._postCrossNorm.wrappedValue = MirageZCRMSNorm(dimensions: arch.dim, eps: arch.rmsNormEps)
        self._crossGate.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        self._preHadaNorm.wrappedValue = MirageZCRMSNorm(dimensions: arch.dim, eps: arch.rmsNormEps)
        self._hadamardMLP.wrappedValue = MirageHadamardMLP(arch)
        super.init()
    }

    func callAsFunction(
        _ input: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        memory: MLXArray?,
        memoryMask: MLXArray? = nil,
        engramPair: (MLXArray, MLXArray)?,
        cache: MirageKVCache?
    ) -> MLXArray {
        var x = input
        if let (ek, ev) = engramPair {
            let dot = (MirageMath.rmsUnit(x) * MirageMath.rmsUnit(ek)).sum(axis: -1)
            let alpha = sigmoid(dot / Float(dim).squareRoot())
            x = x + (alpha.expandedDimensions(axis: -1) * ev.asType(.float32)).asType(x.dtype)
        }
        let sa = postAttnNorm(selfAttn(zcNorm0(x), mask: mask, cache: cache))
        x = x + sigmoid(attnGate.asType(x.dtype)) * sa
        if let memory {
            let ca = postCrossNorm(crossAttn(crossNorm(x), memory: memory, memoryMask: memoryMask, cache: cache))
            x = x + sigmoid(crossGate.asType(x.dtype)) * ca
        }
        return x + hadamardMLP(preHadaNorm(x))
    }
}

final class MirageDecoderLayer: Module {
    @ModuleInfo(key: "block") var block: MirageDecoderBlock
    @ParameterInfo(key: "mhc_a_pre") var aPre: MLXArray
    @ParameterInfo(key: "mhc_a_post") var aPost: MLXArray
    @ParameterInfo(key: "mhc_a_res") var aRes: MLXArray
    @ParameterInfo(key: "mhc_b_pre") var bPre: MLXArray
    @ParameterInfo(key: "mhc_b_post") var bPost: MLXArray
    @ParameterInfo(key: "mhc_b_res") var bRes: MLXArray
    @ParameterInfo(key: "mhc_phi_pre") var phiPre: MLXArray
    @ParameterInfo(key: "mhc_phi_post") var phiPost: MLXArray
    @ParameterInfo(key: "mhc_phi_res") var phiRes: MLXArray

    private struct LaneOffsetBox {
        let pre: MLXArray
        let post: MLXArray
    }

    let lanes: Int
    let laneIndex: Int
    private let offsets: LaneOffsetBox

    init(_ arch: MirageArchitectureConfig, layerIndex: Int) {
        self.lanes = arch.lanes
        self.laneIndex = layerIndex % max(1, arch.lanes)
        let n = arch.lanes
        let nC = n * arch.dim
        var lane = [Float](repeating: 0, count: n)
        lane[self.laneIndex] = 1
        self.offsets = LaneOffsetBox(
            pre: MLXArray(lane.map { 8 * $0 - 4 }),
            post: MLXArray(lane.map { -4 * (1 - $0) })
        )
        self._block.wrappedValue = MirageDecoderBlock(arch)
        self._aPre.wrappedValue = MLXArray.full([1], values: MLXArray(Float(0.01)), dtype: .float32)
        self._aPost.wrappedValue = MLXArray.full([1], values: MLXArray(Float(0.01)), dtype: .float32)
        self._aRes.wrappedValue = MLXArray.full([1], values: MLXArray(Float(0.01)), dtype: .float32)
        self._bPre.wrappedValue = MLXArray.zeros([n], dtype: .float32)
        self._bPost.wrappedValue = MLXArray.zeros([n], dtype: .float32)
        self._bRes.wrappedValue = MLXArray.eye(n, dtype: .float32) * Float(4)
        self._phiPre.wrappedValue = MLXArray.zeros([nC, n], dtype: .float32)
        self._phiPost.wrappedValue = MLXArray.zeros([nC, n], dtype: .float32)
        self._phiRes.wrappedValue = MLXArray.zeros([nC, n * n], dtype: .float32)
        super.init()
    }

    func callAsFunction(
        _ stream: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        memory: MLXArray?,
        memoryMask: MLXArray? = nil,
        engramPair: (MLXArray, MLXArray)?,
        cache: MirageKVCache?
    ) -> MLXArray {
        let (b, t, n, c) = (stream.dim(0), stream.dim(1), stream.dim(2), stream.dim(3))
        let xf = stream.asType(.float32)
        let nx = MirageMath.rmsUnit(stream.reshaped(b, t, n * c))
        let hPre = sigmoid(aPre.asType(.float32) * matmul(nx, phiPre.asType(.float32)) + bPre.asType(.float32) + offsets.pre)
        let u = (hPre.expandedDimensions(axis: -1) * xf).sum(axis: 2).asType(stream.dtype)
        let y = block(u, mask: mask, memory: memory, memoryMask: memoryMask, engramPair: engramPair, cache: cache) - u
        let hPost = Float(2) * sigmoid(aPost.asType(.float32) * matmul(nx, phiPost.asType(.float32)) + bPost.asType(.float32) + offsets.post)
        let resLogits = (aRes.asType(.float32) * matmul(nx, phiRes.asType(.float32))).reshaped(b, t, n, n) + bRes.asType(.float32)
        let hRes = MirageMath.sinkhorn(resLogits)
        let out = matmul(hRes, xf) + hPost.expandedDimensions(axis: -1) * y.asType(.float32).expandedDimensions(axis: 2)
        return out.asType(stream.dtype)
    }
}

final class MirageDecoderStack: Module {
    @ModuleInfo(key: "layers") var layers: [MirageDecoderLayer]
    @ModuleInfo(key: "final_norm") var finalNorm: MirageZCRMSNorm

    let lanes: Int

    init(_ arch: MirageArchitectureConfig) {
        self.lanes = arch.lanes
        self._layers.wrappedValue = (0 ..< arch.decLayers).map { MirageDecoderLayer(arch, layerIndex: $0) }
        self._finalNorm.wrappedValue = MirageZCRMSNorm(dimensions: arch.dim, eps: arch.rmsNormEps)
    }

    func callAsFunction(
        _ input: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        memory: MLXArray?,
        memoryMask: MLXArray? = nil,
        engramPairs: [Int: (MLXArray, MLXArray)],
        caches: [MirageKVCache?]
    ) -> MLXArray {
        let (b, t, c) = (input.dim(0), input.dim(1), input.dim(2))
        var stream = broadcast(input.expandedDimensions(axis: 2), to: [b, t, lanes, c])
        for (idx, layer) in layers.enumerated() {
            let layerCache = idx < caches.count ? caches[idx] : nil
            stream = layer(stream, mask: mask, memory: memory, memoryMask: memoryMask, engramPair: engramPairs[idx], cache: layerCache)
        }
        return finalNorm(stream.mean(axis: 2))
    }
}
