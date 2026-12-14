import BasaltCore
import Foundation
import MLX
import MLXNN

final class MirageHConvGLU: Module, UnaryLayer {
    @ParameterInfo(key: "gate_conv") var gateConv: MLXArray
    @ParameterInfo(key: "gate_bias") var gateBias: MLXArray
    @ParameterInfo(key: "value_conv") var valueConv: MLXArray
    @ParameterInfo(key: "out_conv") var outConv: MLXArray

    private struct IndexGridBox {
        let array: MLXArray
    }

    let dim: Int
    let paddedDim: Int
    let radius: Int
    private let indexGrid: IndexGridBox

    init(dim: Int, kernel: Int) {
        self.dim = dim
        var n = 1
        while n < max(1, dim) { n <<= 1 }
        self.paddedDim = n
        self.radius = kernel / 2
        self.indexGrid = IndexGridBox(array: MirageMath.bandedIndexGrid(dim: n, kernel: kernel))
        self._gateConv.wrappedValue = MLXArray.zeros([n, kernel], dtype: .float32)
        self._gateBias.wrappedValue = MLXArray.zeros([n], dtype: .float32)
        self._valueConv.wrappedValue = MLXArray.zeros([n, kernel], dtype: .float32)
        self._outConv.wrappedValue = MLXArray.zeros([n, kernel], dtype: .float32)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let paddedX: MLXArray
        if paddedDim > dim {
            let widths = Array(repeating: IntOrPair(0), count: max(0, x.ndim - 1)) + [IntOrPair((0, paddedDim - dim))]
            paddedX = padded(x, widths: widths)
        } else {
            paddedX = x
        }
        let u = MirageMath.walshSequency(paddedX)
        let a = MirageMath.bandedApply(u, weights: gateConv, indexGrid: indexGrid.array, radius: radius) + gateBias.asType(u.dtype)
        let v = MirageMath.bandedApply(u, weights: valueConv, indexGrid: indexGrid.array, radius: radius)
        let gated = geluApproximate(a) * v
        let out = MirageMath.walshSequency(MirageMath.bandedApply(gated, weights: outConv, indexGrid: indexGrid.array, radius: radius))
        return paddedDim > dim ? out[.ellipsis, ..<dim] : out
    }
}

final class MirageGRN: Module, UnaryLayer {
    @ParameterInfo(key: "gamma") var gamma: MLXArray
    @ParameterInfo(key: "beta") var beta: MLXArray
    let eps: Float

    init(dimensions: Int, eps: Float = 1e-6) {
        self.eps = eps
        self._gamma.wrappedValue = MLXArray.zeros([dimensions], dtype: .float32)
        self._beta.wrappedValue = MLXArray.zeros([dimensions], dtype: .float32)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xf = x.asType(.float32)
        let gx = sqrt((xf * xf).sum(axes: [1, 2], keepDims: true) + eps)
        let nx = gx / (mean(gx, axis: -1, keepDims: true) + eps)
        let y = xf * (gamma.asType(.float32) * nx) + beta.asType(.float32) + xf
        return y.asType(x.dtype)
    }
}

final class MirageConvStem: Module {
    struct Outputs {
        let s4: MLXArray
        let stem2: MLXArray
        let stem3: MLXArray
        let stem4: MLXArray
    }

    @ModuleInfo(key: "w0") var w0: Conv2d
    @ModuleInfo(key: "norm_0") var norm0: MirageZCRMSNorm
    @ModuleInfo(key: "dw_1") var dw1: Conv2d
    @ModuleInfo(key: "pw_1") var pw1: Linear
    @ModuleInfo(key: "norm_1") var norm1: MirageZCRMSNorm
    @ModuleInfo(key: "dw_2") var dw2: Conv2d
    @ModuleInfo(key: "pw_2") var pw2: Linear
    @ModuleInfo(key: "norm_2") var norm2: MirageZCRMSNorm
    @ModuleInfo(key: "dw_3") var dw3: Conv2d
    @ModuleInfo(key: "pw_3") var pw3: Linear
    @ModuleInfo(key: "norm_3") var norm3: MirageZCRMSNorm
    @ModuleInfo(key: "dw_4") var dw4: Conv2d
    @ModuleInfo(key: "pw_4") var pw4: Linear
    @ModuleInfo(key: "norm_4") var norm4: MirageZCRMSNorm

    init(_ arch: MirageArchitectureConfig) {
        let s = arch.stem
        let eps = arch.rmsNormEps
        self._w0.wrappedValue = Conv2d(inputChannels: 3, outputChannels: s[0], kernelSize: 3, stride: 2, padding: 1, bias: false)
        self._norm0.wrappedValue = MirageZCRMSNorm(dimensions: s[0], eps: eps)
        self._dw1.wrappedValue = Conv2d(inputChannels: s[0], outputChannels: s[0], kernelSize: 3, stride: 2, padding: 1, groups: s[0], bias: false)
        self._pw1.wrappedValue = Linear(s[0], s[1], bias: false)
        self._norm1.wrappedValue = MirageZCRMSNorm(dimensions: s[1], eps: eps)
        self._dw2.wrappedValue = Conv2d(inputChannels: s[1], outputChannels: s[1], kernelSize: 3, stride: 2, padding: 1, groups: s[1], bias: false)
        self._pw2.wrappedValue = Linear(s[1], s[2], bias: false)
        self._norm2.wrappedValue = MirageZCRMSNorm(dimensions: s[2], eps: eps)
        self._dw3.wrappedValue = Conv2d(inputChannels: s[2], outputChannels: s[2], kernelSize: 3, stride: 2, padding: 1, groups: s[2], bias: false)
        self._pw3.wrappedValue = Linear(s[2], s[3], bias: false)
        self._norm3.wrappedValue = MirageZCRMSNorm(dimensions: s[3], eps: eps)
        self._dw4.wrappedValue = Conv2d(inputChannels: s[3], outputChannels: s[3], kernelSize: 3, stride: 2, padding: 1, groups: s[3], bias: false)
        self._pw4.wrappedValue = Linear(s[3], s[4], bias: false)
        self._norm4.wrappedValue = MirageZCRMSNorm(dimensions: s[4], eps: eps)
    }

    func callAsFunction(_ image: MLXArray, validSize: (height: Int, width: Int)? = nil, canvas: Int = 512) -> Outputs {
        let v256 = MirageVisionEncoder.validMask(validSize: validSize, canvas: canvas, gridSize: image.dim(1) / 2)
        let v128 = MirageVisionEncoder.validMask(validSize: validSize, canvas: canvas, gridSize: image.dim(1) / 4)
        let v64 = MirageVisionEncoder.validMask(validSize: validSize, canvas: canvas, gridSize: image.dim(1) / 8)
        let v32 = MirageVisionEncoder.validMask(validSize: validSize, canvas: canvas, gridSize: image.dim(1) / 16)
        let v16 = MirageVisionEncoder.validMask(validSize: validSize, canvas: canvas, gridSize: image.dim(1) / 32)
        var h0 = silu(norm0(w0(image)))
        if let v256 { h0 = h0 * v256.asType(h0.dtype) }
        var s4 = silu(norm1(pw1(dw1(h0))))
        if let v128 { s4 = s4 * v128.asType(s4.dtype) }
        var stem2 = silu(norm2(pw2(dw2(s4))))
        if let v64 { stem2 = stem2 * v64.asType(stem2.dtype) }
        var stem3 = silu(norm3(pw3(dw3(stem2))))
        if let v32 { stem3 = stem3 * v32.asType(stem3.dtype) }
        var stem4 = silu(norm4(pw4(dw4(stem3))))
        if let v16 { stem4 = stem4 * v16.asType(stem4.dtype) }
        return Outputs(s4: s4, stem2: stem2, stem3: stem3, stem4: stem4)
    }
}

final class MirageSpatialMix: Module, UnaryLayer {
    @ModuleInfo(key: "dw_gate") var dwGate: Conv2d
    @ParameterInfo(key: "b_gate") var bGate: MLXArray
    @ModuleInfo(key: "dw_value") var dwValue: Conv2d
    @ParameterInfo(key: "b_value") var bValue: MLXArray
    @ModuleInfo(key: "dw_down") var dwDown: Conv2d

    init(dim: Int, kernel: Int) {
        let pad = kernel / 2
        self._dwGate.wrappedValue = Conv2d(inputChannels: dim, outputChannels: dim, kernelSize: IntOrPair(kernel), stride: 1, padding: IntOrPair(pad), groups: dim, bias: false)
        self._bGate.wrappedValue = MLXArray.zeros([dim], dtype: .float32)
        self._dwValue.wrappedValue = Conv2d(inputChannels: dim, outputChannels: dim, kernelSize: IntOrPair(kernel), stride: 1, padding: IntOrPair(pad), groups: dim, bias: false)
        self._bValue.wrappedValue = MLXArray.zeros([dim], dtype: .float32)
        self._dwDown.wrappedValue = Conv2d(inputChannels: dim, outputChannels: dim, kernelSize: IntOrPair(kernel), stride: 1, padding: IntOrPair(pad), groups: dim, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let g = silu(dwGate(x) + bGate.asType(x.dtype))
        let v = dwValue(x) + bValue.asType(x.dtype)
        return dwDown(g * v)
    }
}

final class MirageBodyBlock: Module, UnaryLayer {
    @ModuleInfo(key: "mix_norm") var mixNorm: MirageZCRMSNorm
    @ModuleInfo(key: "mix") var mix: MirageSpatialMix
    @ModuleInfo(key: "hconv_norm") var hconvNorm: MirageZCRMSNorm
    @ModuleInfo(key: "hconv") var hconv: MirageHConvGLU
    @ModuleInfo(key: "grn") var grn: MirageGRN

    init(_ arch: MirageArchitectureConfig) {
        self._mixNorm.wrappedValue = MirageZCRMSNorm(dimensions: arch.dim, eps: arch.rmsNormEps)
        self._mix.wrappedValue = MirageSpatialMix(dim: arch.dim, kernel: arch.mixKernel)
        self._hconvNorm.wrappedValue = MirageZCRMSNorm(dimensions: arch.dim, eps: arch.rmsNormEps)
        self._hconv.wrappedValue = MirageHConvGLU(dim: arch.dim, kernel: arch.hconvKernel)
        self._grn.wrappedValue = MirageGRN(dimensions: arch.dim, eps: arch.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        callAsFunction(x, validMask: nil)
    }

    func callAsFunction(_ x: MLXArray, validMask: MLXArray?) -> MLXArray {
        var normedMix = mixNorm(x)
        if let validMask { normedMix = normedMix * validMask.asType(normedMix.dtype) }
        var h = x + mix(normedMix)
        if let validMask { h = h * validMask.asType(h.dtype) }
        let mixed = hconv(hconvNorm(h))
        var out = h + grn(mixed)
        if let validMask { out = out * validMask.asType(out.dtype) }
        return out
    }
}

final class MirageEncoderAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: MirageZCRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: MirageZCRMSNorm
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    let heads: Int
    let kvHeads: Int
    let qkDim: Int
    let vDim: Int
    let registers: Int
    let ropeTheta: Float
    let scale: Float

    init(_ arch: MirageArchitectureConfig) {
        self.heads = arch.attnHeads
        self.kvHeads = arch.attnKvHeads
        self.qkDim = arch.attnQkDim
        self.vDim = arch.attnVDim
        self.registers = arch.registers
        self.ropeTheta = arch.encRope
        self.scale = 1.0 / Float(arch.attnQkDim).squareRoot()
        self._qProj.wrappedValue = Linear(arch.dim, heads * qkDim, bias: false)
        self._kProj.wrappedValue = Linear(arch.dim, kvHeads * qkDim, bias: false)
        self._vProj.wrappedValue = Linear(arch.dim, kvHeads * vDim, bias: false)
        self._qNorm.wrappedValue = MirageZCRMSNorm(dimensions: qkDim, eps: arch.rmsNormEps)
        self._kNorm.wrappedValue = MirageZCRMSNorm(dimensions: qkDim, eps: arch.rmsNormEps)
        self._gateProj.wrappedValue = Linear(arch.dim, heads * vDim, bias: false)
        self._outProj.wrappedValue = Linear(heads * vDim, arch.dim, bias: false)
    }

    func callAsFunction(_ x: MLXArray, gridSize: Int, attentionMask: MLXArray? = nil) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        var q = qNorm(qProj(x).reshaped(b, l, heads, qkDim).transposed(0, 2, 1, 3))
        var k = kNorm(kProj(x).reshaped(b, l, kvHeads, qkDim).transposed(0, 2, 1, 3))
        let v = vProj(x).reshaped(b, l, kvHeads, vDim).transposed(0, 2, 1, 3)
        q = MirageMath.apply2DRoPE(q, gridSize: gridSize, registers: registers, theta: ropeTheta)
        k = MirageMath.apply2DRoPE(k, gridSize: gridSize, registers: registers, theta: ropeTheta)
        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode = attentionMask.map { .array($0) } ?? .none
        let attended = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: maskMode)
        let merged = attended.transposed(0, 2, 1, 3).reshaped(b, l, heads * vDim)
        return outProj(merged * sigmoid(gateProj(x)))
    }
}

final class MirageTopBlock: Module {
    @ModuleInfo(key: "attn_norm") var attnNorm: MirageZCRMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: MirageEncoderAttention
    @ModuleInfo(key: "post_attn_norm") var postAttnNorm: MirageZCRMSNorm
    @ParameterInfo(key: "attn_gate") var attnGate: MLXArray
    @ModuleInfo(key: "hconv_norm") var hconvNorm: MirageZCRMSNorm
    @ModuleInfo(key: "hconv") var hconv: MirageHConvGLU

    init(_ arch: MirageArchitectureConfig) {
        self._attnNorm.wrappedValue = MirageZCRMSNorm(dimensions: arch.dim, eps: arch.rmsNormEps)
        self._selfAttn.wrappedValue = MirageEncoderAttention(arch)
        self._postAttnNorm.wrappedValue = MirageZCRMSNorm(dimensions: arch.dim, eps: arch.rmsNormEps)
        self._attnGate.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        self._hconvNorm.wrappedValue = MirageZCRMSNorm(dimensions: arch.dim, eps: arch.rmsNormEps)
        self._hconv.wrappedValue = MirageHConvGLU(dim: arch.dim, kernel: arch.hconvKernel)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, gridSize: Int, attentionMask: MLXArray? = nil) -> MLXArray {
        let aOut = postAttnNorm(selfAttn(attnNorm(x), gridSize: gridSize, attentionMask: attentionMask))
        let afterAttn = x + sigmoid(attnGate.asType(x.dtype)) * aOut
        return afterAttn + hconv(hconvNorm(afterAttn))
    }
}

final class MirageVisionEncoder: Module {
    struct Outputs {
        let memory: MLXArray
        let stemOutputs: MirageConvStem.Outputs
        let validMask16: MLXArray?
    }

    @ModuleInfo(key: "stem") var stem: MirageConvStem
    @ModuleInfo(key: "body") var body: [MirageBodyBlock]
    @ParameterInfo(key: "registers") var registers: MLXArray
    @ModuleInfo(key: "top") var top: [MirageTopBlock]
    @ModuleInfo(key: "level_norm") var levelNorm: [MirageZCRMSNorm]
    @ParameterInfo(key: "level_gates") var levelGates: MLXArray
    @ModuleInfo(key: "enc_norm") var encNorm: MirageZCRMSNorm

    let registerCount: Int
    let canvas: Int

    init(_ arch: MirageArchitectureConfig) {
        self.registerCount = arch.registers
        self.canvas = arch.canvas
        self._stem.wrappedValue = MirageConvStem(arch)
        self._body.wrappedValue = (0 ..< arch.bodyLayers).map { _ in MirageBodyBlock(arch) }
        self._registers.wrappedValue = MLXArray.zeros([arch.registers, arch.dim], dtype: .float32)
        self._top.wrappedValue = (0 ..< arch.attnLayers).map { _ in MirageTopBlock(arch) }
        self._levelNorm.wrappedValue = (0 ..< arch.attnLayers).map { _ in MirageZCRMSNorm(dimensions: arch.dim, eps: arch.rmsNormEps) }
        self._levelGates.wrappedValue = MLXArray.zeros([arch.attnLayers, arch.dim], dtype: .float32)
        self._encNorm.wrappedValue = MirageZCRMSNorm(dimensions: arch.dim, eps: arch.rmsNormEps)
        super.init()
    }

    func callAsFunction(_ image: MLXArray, validSize: (height: Int, width: Int)? = nil) -> Outputs {
        let stemOut = stem(image, validSize: validSize, canvas: canvas)
        var grid = stemOut.stem4
        let (b, h, w, c) = (grid.dim(0), grid.dim(1), grid.dim(2), grid.dim(3))
        let v16 = Self.validMask(validSize: validSize, canvas: canvas, gridSize: h)
        for block in body {
            grid = block(grid, validMask: v16)
        }
        let tokens = grid.reshaped(b, h * w, c)
        let regs = broadcast(registers.asType(tokens.dtype).expandedDimensions(axis: 0), to: [b, registerCount, c])
        var x = concatenated([regs, tokens], axis: 1)
        let topMask = Self.encoderAttentionMask(validMask16: v16, registers: registerCount)
        var blended = MLXArray.zeros(tokens.shape, dtype: tokens.dtype)
        for (idx, layer) in top.enumerated() {
            let spatialIn = x[0..., registerCount..., 0...]
            let gate = levelGates[idx].asType(tokens.dtype).reshaped(1, 1, c)
            blended = blended + gate * levelNorm[idx](spatialIn)
            x = layer(x, gridSize: h, attentionMask: topMask)
        }
        var memory = encNorm(x[0..., registerCount..., 0...]) + blended
        if let v16 {
            memory = memory * v16.reshaped(1, h * w, 1).asType(memory.dtype)
        }
        return Outputs(memory: memory, stemOutputs: stemOut, validMask16: v16)
    }

    static func validMask(validSize: (height: Int, width: Int)?, canvas: Int, gridSize: Int) -> MLXArray? {
        guard let validSize, gridSize > 0, canvas > 0 else { return nil }
        let rows = max(1, min(gridSize, Int(ceil(Double(validSize.height) * Double(gridSize) / Double(canvas)))))
        let cols = max(1, min(gridSize, Int(ceil(Double(validSize.width) * Double(gridSize) / Double(canvas)))))
        if rows >= gridSize && cols >= gridSize { return nil }
        var values = [Float](repeating: 0, count: gridSize * gridSize)
        for r in 0 ..< rows {
            for col in 0 ..< cols {
                values[r * gridSize + col] = 1
            }
        }
        return MLXArray(values).reshaped(1, gridSize, gridSize, 1)
    }

    private static func encoderAttentionMask(validMask16: MLXArray?, registers: Int) -> MLXArray? {
        guard let validMask16 else { return nil }
        let spatialValid = validMask16.reshaped(1, -1)
        let combined = registers > 0
            ? concatenated([MLXArray.ones([1, registers], dtype: .float32), spatialValid], axis: 1)
            : spatialValid
        return which(combined .> Float(0), MLXArray(Float(0)), MLXArray(Float(-1e9))).reshaped(1, 1, 1, combined.dim(1))
    }
}
