import BasaltCore
import Foundation
import MLX
import MLXNN

final class MirageDenseHead: Module {
    struct Outputs {
        let fineFeatures: MLXArray
        let detections: MLXArray
        let prototypes: MLXArray
        let coefficients: MLXArray
    }

    @ModuleInfo(key: "coarse") var coarse: Linear
    @ModuleInfo(key: "mid") var mid: Linear
    @ModuleInfo(key: "fine") var fine: Linear
    @ModuleInfo(key: "neck_dw") var neckDW: Conv2d
    @ModuleInfo(key: "neck_norm") var neckNorm: MirageZCRMSNorm
    @ModuleInfo(key: "neck_pw") var neckPW: Linear
    @ModuleInfo(key: "dw_0") var dw0: Conv2d
    @ModuleInfo(key: "block_norm_0") var blockNorm0: MirageZCRMSNorm
    @ModuleInfo(key: "pw_0") var pw0: Linear
    @ModuleInfo(key: "dw_1") var dw1: Conv2d
    @ModuleInfo(key: "block_norm_1") var blockNorm1: MirageZCRMSNorm
    @ModuleInfo(key: "pw_1") var pw1: Linear
    @ModuleInfo(key: "dw_2") var dw2: Conv2d
    @ModuleInfo(key: "block_norm_2") var blockNorm2: MirageZCRMSNorm
    @ModuleInfo(key: "pw_2") var pw2: Linear
    @ModuleInfo(key: "final_norm") var finalNorm: MirageZCRMSNorm
    @ModuleInfo(key: "out") var out: Linear
    @ParameterInfo(key: "bias") var bias: MLXArray
    @ModuleInfo(key: "edge") var edge: Linear
    @ModuleInfo(key: "proto_dw_0") var protoDW0: Conv2d
    @ModuleInfo(key: "proto_norm_0") var protoNorm0: MirageZCRMSNorm
    @ModuleInfo(key: "proto_pw_0") var protoPW0: Linear
    @ModuleInfo(key: "proto_dw_1") var protoDW1: Conv2d
    @ModuleInfo(key: "proto_norm_1") var protoNorm1: MirageZCRMSNorm
    @ModuleInfo(key: "proto_pw_1") var protoPW1: Linear
    @ModuleInfo(key: "proto_final_norm") var protoFinalNorm: MirageZCRMSNorm
    @ModuleInfo(key: "protos") var protos: Linear
    @ModuleInfo(key: "coef_dw_0") var coefDW0: Conv2d
    @ModuleInfo(key: "coef_norm_0") var coefNorm0: MirageZCRMSNorm
    @ModuleInfo(key: "coef_pw_0") var coefPW0: Linear
    @ModuleInfo(key: "coef_dw_1") var coefDW1: Conv2d
    @ModuleInfo(key: "coef_norm_1") var coefNorm1: MirageZCRMSNorm
    @ModuleInfo(key: "coef_pw_1") var coefPW1: Linear
    @ModuleInfo(key: "coef_final_norm") var coefFinalNorm: MirageZCRMSNorm
    @ModuleInfo(key: "coef") var coef: Linear

    init(_ arch: MirageArchitectureConfig) {
        let d = arch.denseDim
        let eps = arch.rmsNormEps
        let dw = { Conv2d(inputChannels: d, outputChannels: d, kernelSize: 3, stride: 1, padding: 1, groups: d, bias: false) }
        let norm = { MirageZCRMSNorm(dimensions: d, eps: eps) }
        let pw = { Linear(d, d, bias: false) }
        self._coarse.wrappedValue = Linear(arch.dim, d, bias: false)
        self._mid.wrappedValue = Linear(arch.stem[3], d, bias: false)
        self._fine.wrappedValue = Linear(arch.stem[2], d, bias: false)
        self._neckDW.wrappedValue = dw()
        self._neckNorm.wrappedValue = norm()
        self._neckPW.wrappedValue = pw()
        self._dw0.wrappedValue = dw()
        self._blockNorm0.wrappedValue = norm()
        self._pw0.wrappedValue = pw()
        self._dw1.wrappedValue = dw()
        self._blockNorm1.wrappedValue = norm()
        self._pw1.wrappedValue = pw()
        self._dw2.wrappedValue = dw()
        self._blockNorm2.wrappedValue = norm()
        self._pw2.wrappedValue = pw()
        self._finalNorm.wrappedValue = norm()
        self._out.wrappedValue = Linear(d, arch.denseOutChannels, bias: false)
        self._bias.wrappedValue = MLXArray.zeros([arch.denseOutChannels], dtype: .float32)
        self._edge.wrappedValue = Linear(arch.stem[1], d, bias: false)
        self._protoDW0.wrappedValue = dw()
        self._protoNorm0.wrappedValue = norm()
        self._protoPW0.wrappedValue = pw()
        self._protoDW1.wrappedValue = dw()
        self._protoNorm1.wrappedValue = norm()
        self._protoPW1.wrappedValue = pw()
        self._protoFinalNorm.wrappedValue = norm()
        self._protos.wrappedValue = Linear(d, arch.maskPrototypes, bias: false)
        self._coefDW0.wrappedValue = dw()
        self._coefNorm0.wrappedValue = norm()
        self._coefPW0.wrappedValue = pw()
        self._coefDW1.wrappedValue = dw()
        self._coefNorm1.wrappedValue = norm()
        self._coefPW1.wrappedValue = pw()
        self._coefFinalNorm.wrappedValue = norm()
        self._coef.wrappedValue = Linear(d, arch.maskPrototypes, bias: false)
        super.init()
    }

    func callAsFunction(
        coarseMemory: MLXArray,
        stemOutputs: MirageConvStem.Outputs,
        validSize: (height: Int, width: Int)? = nil,
        canvas: Int = 512
    ) -> Outputs {
        let b = coarseMemory.dim(0)
        let h4 = stemOutputs.stem4.dim(1)
        let w4 = stemOutputs.stem4.dim(2)
        let v32 = MirageVisionEncoder.validMask(validSize: validSize, canvas: canvas, gridSize: h4 * 2)
        let v64 = MirageVisionEncoder.validMask(validSize: validSize, canvas: canvas, gridSize: h4 * 4)
        let v128 = MirageVisionEncoder.validMask(validSize: validSize, canvas: canvas, gridSize: h4 * 8)
        let cMap = coarse(coarseMemory).reshaped(b, h4, w4, -1)
        var fpnMid = upsampleNearest2x(cMap) + mid(stemOutputs.stem3)
        if let v32 { fpnMid = fpnMid * v32.asType(fpnMid.dtype) }
        var fpnFine = upsampleNearest2x(fpnMid) + fine(stemOutputs.stem2)
        if let v64 { fpnFine = fpnFine * v64.asType(fpnFine.dtype) }
        let fineFeat = residualNormDW(fpnFine, norm: neckNorm, dw: neckDW, pw: neckPW, validMask: v64)
        var det = residualNormDW(fineFeat, norm: blockNorm0, dw: dw0, pw: pw0, validMask: v64)
        det = residualNormDW(det, norm: blockNorm1, dw: dw1, pw: pw1, validMask: v64)
        det = residualNormDW(det, norm: blockNorm2, dw: dw2, pw: pw2, validMask: v64)
        let detections = out(silu(finalNorm(det))) + bias.asType(det.dtype)
        var u0 = upsampleNearest2x(fineFeat) + edge(stemOutputs.s4)
        if let v128 { u0 = u0 * v128.asType(u0.dtype) }
        var p = residualNormDW(u0, norm: protoNorm0, dw: protoDW0, pw: protoPW0, validMask: v128)
        p = residualNormDW(p, norm: protoNorm1, dw: protoDW1, pw: protoPW1, validMask: v128)
        let prototypes = protos(silu(protoFinalNorm(p)))
        var c = residualNormDW(fineFeat, norm: coefNorm0, dw: coefDW0, pw: coefPW0, validMask: v64)
        c = residualNormDW(c, norm: coefNorm1, dw: coefDW1, pw: coefPW1, validMask: v64)
        let coefficients = coef(silu(coefFinalNorm(c)))
        return Outputs(fineFeatures: fineFeat, detections: detections, prototypes: prototypes, coefficients: coefficients)
    }

    private func residualNormDW(
        _ x: MLXArray,
        norm: MirageZCRMSNorm,
        dw: Conv2d,
        pw: Linear,
        validMask: MLXArray? = nil
    ) -> MLXArray {
        let out = x + pw(dw(silu(norm(x))))
        return validMask.map { out * $0.asType(out.dtype) } ?? out
    }

    private func upsampleNearest2x(_ x: MLXArray) -> MLXArray {
        let (b, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let exp = x.reshaped(b, h, 1, w, 1, c)
        return broadcast(exp, to: [b, h, 2, w, 2, c]).reshaped(b, h * 2, w * 2, c)
    }
}

final class MirageTextReader: Module {
    @ModuleInfo(key: "w0") var w0: Conv2d
    @ModuleInfo(key: "stage_norm_0") var stageNorm0: MirageZCRMSNorm
    @ModuleInfo(key: "dw_0") var dw0: Conv2d
    @ModuleInfo(key: "pw_0") var pw0: Linear
    @ModuleInfo(key: "stage_norm_1") var stageNorm1: MirageZCRMSNorm
    @ModuleInfo(key: "dw_1") var dw1: Conv2d
    @ModuleInfo(key: "pw_1") var pw1: Linear
    @ModuleInfo(key: "stage_norm_2") var stageNorm2: MirageZCRMSNorm
    @ModuleInfo(key: "dw_2") var dw2: Conv2d
    @ModuleInfo(key: "pw_2") var pw2: Linear
    @ModuleInfo(key: "stage_norm_3") var stageNorm3: MirageZCRMSNorm
    @ModuleInfo(key: "norm_0") var norm0: MirageZCRMSNorm
    @ModuleInfo(key: "mix_0") var mix0: Conv2d
    @ModuleInfo(key: "up_0") var up0: Linear
    @ModuleInfo(key: "down_0") var down0: Linear
    @ModuleInfo(key: "norm_1") var norm1: MirageZCRMSNorm
    @ModuleInfo(key: "mix_1") var mix1: Conv2d
    @ModuleInfo(key: "up_1") var up1: Linear
    @ModuleInfo(key: "down_1") var down1: Linear
    @ModuleInfo(key: "norm_2") var norm2: MirageZCRMSNorm
    @ModuleInfo(key: "mix_2") var mix2: Conv2d
    @ModuleInfo(key: "up_2") var up2: Linear
    @ModuleInfo(key: "down_2") var down2: Linear
    @ModuleInfo(key: "norm_3") var norm3: MirageZCRMSNorm
    @ModuleInfo(key: "mix_3") var mix3: Conv2d
    @ModuleInfo(key: "up_3") var up3: Linear
    @ModuleInfo(key: "down_3") var down3: Linear
    @ModuleInfo(key: "final_norm") var finalNorm: MirageZCRMSNorm
    @ModuleInfo(key: "out") var out: Linear

    init(_ arch: MirageArchitectureConfig) {
        let s0 = arch.stem[0]
        let s1 = arch.stem[1]
        let s2 = arch.stem[2]
        let rd = arch.readerDim
        let eps = arch.rmsNormEps
        self._w0.wrappedValue = Conv2d(inputChannels: 3, outputChannels: s0, kernelSize: 3, stride: 2, padding: 1, bias: false)
        self._stageNorm0.wrappedValue = MirageZCRMSNorm(dimensions: s0, eps: eps)
        self._dw0.wrappedValue = Conv2d(inputChannels: s0, outputChannels: s0, kernelSize: 3, stride: 2, padding: 1, groups: s0, bias: false)
        self._pw0.wrappedValue = Linear(s0, s1, bias: false)
        self._stageNorm1.wrappedValue = MirageZCRMSNorm(dimensions: s1, eps: eps)
        self._dw1.wrappedValue = Conv2d(inputChannels: s1, outputChannels: s1, kernelSize: 3, stride: IntOrPair((2, 1)), padding: 1, groups: s1, bias: false)
        self._pw1.wrappedValue = Linear(s1, s2, bias: false)
        self._stageNorm2.wrappedValue = MirageZCRMSNorm(dimensions: s2, eps: eps)
        self._dw2.wrappedValue = Conv2d(inputChannels: s2, outputChannels: s2, kernelSize: 3, stride: IntOrPair((2, 1)), padding: 1, groups: s2, bias: false)
        self._pw2.wrappedValue = Linear(s2, rd, bias: false)
        self._stageNorm3.wrappedValue = MirageZCRMSNorm(dimensions: rd, eps: eps)
        let mixConv = { Conv2d(inputChannels: rd, outputChannels: rd, kernelSize: IntOrPair((1, 5)), stride: 1, padding: IntOrPair((0, 2)), groups: rd, bias: false) }
        self._norm0.wrappedValue = MirageZCRMSNorm(dimensions: rd, eps: eps)
        self._mix0.wrappedValue = mixConv()
        self._up0.wrappedValue = Linear(rd, rd * 2, bias: false)
        self._down0.wrappedValue = Linear(rd, rd, bias: false)
        self._norm1.wrappedValue = MirageZCRMSNorm(dimensions: rd, eps: eps)
        self._mix1.wrappedValue = mixConv()
        self._up1.wrappedValue = Linear(rd, rd * 2, bias: false)
        self._down1.wrappedValue = Linear(rd, rd, bias: false)
        self._norm2.wrappedValue = MirageZCRMSNorm(dimensions: rd, eps: eps)
        self._mix2.wrappedValue = mixConv()
        self._up2.wrappedValue = Linear(rd, rd * 2, bias: false)
        self._down2.wrappedValue = Linear(rd, rd, bias: false)
        self._norm3.wrappedValue = MirageZCRMSNorm(dimensions: rd, eps: eps)
        self._mix3.wrappedValue = mixConv()
        self._up3.wrappedValue = Linear(rd, rd * 2, bias: false)
        self._down3.wrappedValue = Linear(rd, rd, bias: false)
        self._finalNorm.wrappedValue = MirageZCRMSNorm(dimensions: rd, eps: eps)
        self._out.wrappedValue = Linear(rd, arch.readerVocabSize, bias: true)
        super.init()
    }

    func callAsFunction(_ crop: MLXArray) -> MLXArray {
        var x = silu(stageNorm0(w0(crop)))
        x = silu(stageNorm1(pw0(dw0(x))))
        x = silu(stageNorm2(pw1(dw1(x))))
        x = silu(stageNorm3(pw2(dw2(x))))
        let seq = x.mean(axis: 1, keepDims: true)
        var s = seq
        s = seqBlock(s, norm: norm0, mix: mix0, up: up0, down: down0)
        s = seqBlock(s, norm: norm1, mix: mix1, up: up1, down: down1)
        s = seqBlock(s, norm: norm2, mix: mix2, up: up2, down: down2)
        s = seqBlock(s, norm: norm3, mix: mix3, up: up3, down: down3)
        return out(finalNorm(s.squeezed(axis: 1)))
    }

    private func seqBlock(_ x: MLXArray, norm: MirageZCRMSNorm, mix: Conv2d, up: Linear, down: Linear) -> MLXArray {
        let h = mix(norm(x))
        let vg = up(h)
        let half = vg.dim(-1) / 2
        let v = vg[.ellipsis, ..<half]
        let g = vg[.ellipsis, half...]
        return x + down(v * silu(g))
    }

    static func collapseCTC(_ frameIds: [Int]) -> [Int] {
        var out: [Int] = []
        var prev = 0
        for label in frameIds {
            if label != 0 && label != prev {
                out.append(label)
            }
            prev = label
        }
        return out
    }
}
