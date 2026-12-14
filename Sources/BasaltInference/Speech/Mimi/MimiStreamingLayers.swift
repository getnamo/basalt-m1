import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct MimiStreamingState {
    var convBuffers: [String: MLXArray] = [:]
    var convTransposeBuffers: [String: MLXArray] = [:]
    var encoderCache: [KVCache] = []
    var decoderCache: [KVCache] = []

    public init() {}

    public mutating func reset() {
        convBuffers.removeAll(keepingCapacity: true)
        convTransposeBuffers.removeAll(keepingCapacity: true)
        encoderCache.removeAll(keepingCapacity: true)
        decoderCache.removeAll(keepingCapacity: true)
    }
}

final class MimiCausalConv1d: Module {
    @ModuleInfo(key: "conv") var conv: Conv1d
    let contextSize: Int

    init(
        inChannels: Int,
        outChannels: Int,
        kernelSize: Int,
        stride: Int = 1,
        dilation: Int = 1,
        bias: Bool = true
    ) {
        let s = max(1, stride)
        let d = max(1, dilation)
        let k = max(1, kernelSize)
        let effectiveKernel = (k - 1) * d + 1
        self.contextSize = max(0, effectiveKernel - s)
        self._conv.wrappedValue = Conv1d(
            inputChannels: inChannels,
            outputChannels: outChannels,
            kernelSize: k,
            stride: s,
            padding: 0,
            dilation: d,
            groups: 1,
            bias: bias
        )
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let x32 = x.asType(.float32)
        let xPad = contextSize > 0
            ? padded(x32, widths: [IntOrPair((0, 0)), IntOrPair((contextSize, 0)), IntOrPair((0, 0))])
            : x32
        return conv(xPad).asType(.float32)
    }

    func step(_ x: MLXArray, key: String, state: inout MimiStreamingState) -> MLXArray {
        let x32 = x.asType(.float32)
        guard contextSize > 0 else { return conv(x32).asType(.float32) }
        let prev = state.convBuffers[key] ?? MLXArray.zeros([x32.dim(0), contextSize, x32.dim(2)], dtype: .float32)
        let combined = concatenated([prev, x32], axis: 1)
        state.convBuffers[key] = combined[0..., (combined.dim(1) - contextSize)..., 0...]
        return conv(combined).asType(.float32)
    }
}

final class MimiCausalConvTranspose1d: Module {
    @ModuleInfo(key: "conv") var conv: ConvTransposed1d
    let overlapSize: Int

    init(
        inChannels: Int,
        outChannels: Int,
        kernelSize: Int,
        stride: Int = 1,
        groups: Int = 1,
        bias: Bool = true
    ) {
        let s = max(1, stride)
        let k = max(1, kernelSize)
        self.overlapSize = max(0, k - s)
        self._conv.wrappedValue = ConvTransposed1d(
            inputChannels: inChannels,
            outputChannels: outChannels,
            kernelSize: k,
            stride: s,
            padding: 0,
            outputPadding: 0,
            dilation: 1,
            groups: groups,
            bias: bias
        )
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let x32 = x.asType(.float32)
        guard x32.dim(1) > 0 else {
            return MLXArray.zeros([x32.dim(0), 0, conv.weight.dim(0)], dtype: .float32)
        }
        let y = conv(x32).asType(.float32)
        let targetLen = x32.dim(1) * conv.stride
        return overlapSize > 0 && y.dim(1) > targetLen ? y[0..., ..<targetLen, 0...] : y
    }

    func step(_ x: MLXArray, key: String, state: inout MimiStreamingState) -> MLXArray {
        let x32 = x.asType(.float32)
        let outCh = conv.weight.dim(0)
        guard x32.dim(1) > 0 else {
            return MLXArray.zeros([x32.dim(0), 0, outCh], dtype: .float32)
        }
        let targetLen = x32.dim(1) * conv.stride
        let raw = convTransposed1d(
            x32,
            conv.weight.asType(.float32),
            stride: conv.stride,
            padding: 0,
            dilation: conv.dilation,
            outputPadding: conv.outputPadding,
            groups: conv.groups
        ).asType(.float32)
        guard overlapSize > 0, raw.dim(1) >= targetLen else {
            let trimmed = raw.dim(1) > targetLen ? raw[0..., ..<targetLen, 0...] : raw
            return conv.bias.map { trimmed + $0.asType(.float32) } ?? trimmed
        }
        let prev = state.convTransposeBuffers[key] ?? MLXArray.zeros([x32.dim(0), overlapSize, outCh], dtype: .float32)
        let addLen = min(overlapSize, targetLen)
        let head = raw[0..., ..<addLen, 0...] + prev[0..., ..<addLen, 0...]
        let body = addLen < targetLen
            ? concatenated([head, raw[0..., addLen ..< targetLen, 0...]], axis: 1)
            : head
        state.convTransposeBuffers[key] = raw[0..., targetLen..., 0...]
        return conv.bias.map { body + $0.asType(.float32) } ?? body
    }
}

final class MimiSeaNetResBlock: Module {
    @ModuleInfo(key: "conv1") var conv1: MimiCausalConv1d
    @ModuleInfo(key: "conv2") var conv2: MimiCausalConv1d

    init(channels: Int, kernelSize: Int, compress: Int, dilation: Int, bias: Bool) {
        let hidden = max(4, channels / max(1, compress))
        self._conv1.wrappedValue = MimiCausalConv1d(
            inChannels: channels,
            outChannels: hidden,
            kernelSize: kernelSize,
            stride: 1,
            dilation: dilation,
            bias: bias
        )
        self._conv2.wrappedValue = MimiCausalConv1d(
            inChannels: hidden,
            outChannels: channels,
            kernelSize: 1,
            stride: 1,
            dilation: 1,
            bias: bias
        )
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        x + conv2(MLXNN.elu(conv1(MLXNN.elu(x))))
    }

    func step(_ x: MLXArray, key: String, state: inout MimiStreamingState) -> MLXArray {
        let h = conv1.step(MLXNN.elu(x), key: "\(key).c1", state: &state)
        return x + conv2.step(MLXNN.elu(h), key: "\(key).c2", state: &state)
    }
}

final class MimiSeaNetEncoderStage: Module {
    @ModuleInfo(key: "residuals") var residuals: [MimiSeaNetResBlock]
    @ModuleInfo(key: "downsample") var downsample: MimiCausalConv1d

    init(channels: Int, stride: Int, arch: MimiArchitectureConfig) {
        self._residuals.wrappedValue = (0 ..< arch.residualLayers).map { idx in
            let dilation = max(1, 1 << idx)
            return MimiSeaNetResBlock(
                channels: channels,
                kernelSize: arch.residualKernelSize,
                compress: arch.compress,
                dilation: dilation,
                bias: arch.useConvBias
            )
        }
        self._downsample.wrappedValue = MimiCausalConv1d(
            inChannels: channels,
            outChannels: channels * 2,
            kernelSize: stride * 2,
            stride: stride,
            bias: arch.useConvBias
        )
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for res in residuals { h = res(h) }
        return downsample(MLXNN.elu(h))
    }

    func step(_ x: MLXArray, key: String, state: inout MimiStreamingState) -> MLXArray {
        var h = x
        for (idx, res) in residuals.enumerated() {
            h = res.step(h, key: "\(key).r\(idx)", state: &state)
        }
        return downsample.step(MLXNN.elu(h), key: "\(key).ds", state: &state)
    }
}

final class MimiSeaNetEncoder: Module {
    @ModuleInfo(key: "init_conv") var initConv: MimiCausalConv1d
    @ModuleInfo(key: "stages") var stages: [MimiSeaNetEncoderStage]
    @ModuleInfo(key: "final_conv") var finalConv: MimiCausalConv1d

    init(_ config: MimiCodecConfig) {
        let arch = config.architecture
        var ch = arch.nFilters
        self._initConv.wrappedValue = MimiCausalConv1d(
            inChannels: 1,
            outChannels: ch,
            kernelSize: arch.kernelSize,
            bias: arch.useConvBias
        )
        var builtStages: [MimiSeaNetEncoderStage] = []
        for s in config.strides.reversed() {
            builtStages.append(MimiSeaNetEncoderStage(channels: ch, stride: s, arch: arch))
            ch *= 2
        }
        self._stages.wrappedValue = builtStages
        self._finalConv.wrappedValue = MimiCausalConv1d(
            inChannels: ch,
            outChannels: config.latentDim,
            kernelSize: arch.lastKernelSize,
            bias: arch.useConvBias
        )
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = initConv(x)
        for stage in stages { h = stage(h) }
        return finalConv(MLXNN.elu(h))
    }

    func step(_ x: MLXArray, state: inout MimiStreamingState) -> MLXArray {
        var h = initConv.step(x, key: "enc.init", state: &state)
        for (idx, stage) in stages.enumerated() {
            h = stage.step(h, key: "enc.s\(idx)", state: &state)
        }
        return finalConv.step(MLXNN.elu(h), key: "enc.final", state: &state)
    }
}

final class MimiSeaNetDecoderStage: Module {
    @ModuleInfo(key: "upsample") var upsample: MimiCausalConvTranspose1d
    @ModuleInfo(key: "residuals") var residuals: [MimiSeaNetResBlock]

    init(channels: Int, stride: Int, arch: MimiArchitectureConfig) {
        let outCh = max(4, channels / 2)
        self._upsample.wrappedValue = MimiCausalConvTranspose1d(
            inChannels: channels,
            outChannels: outCh,
            kernelSize: stride * 2,
            stride: stride,
            bias: arch.useConvBias
        )
        self._residuals.wrappedValue = (0 ..< arch.residualLayers).map { idx in
            let dilation = max(1, 1 << idx)
            return MimiSeaNetResBlock(
                channels: outCh,
                kernelSize: arch.residualKernelSize,
                compress: arch.compress,
                dilation: dilation,
                bias: arch.useConvBias
            )
        }
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = upsample(MLXNN.elu(x))
        for res in residuals { h = res(h) }
        return h
    }

    func step(_ x: MLXArray, key: String, state: inout MimiStreamingState) -> MLXArray {
        var h = upsample.step(MLXNN.elu(x), key: "\(key).us", state: &state)
        for (idx, res) in residuals.enumerated() {
            h = res.step(h, key: "\(key).r\(idx)", state: &state)
        }
        return h
    }
}

final class MimiSeaNetDecoder: Module {
    @ModuleInfo(key: "init_conv") var initConv: MimiCausalConv1d
    @ModuleInfo(key: "stages") var stages: [MimiSeaNetDecoderStage]
    @ModuleInfo(key: "final_conv") var finalConv: MimiCausalConv1d

    init(_ config: MimiCodecConfig) {
        let arch = config.architecture
        var ch = arch.nFilters * (1 << config.strides.count)
        self._initConv.wrappedValue = MimiCausalConv1d(
            inChannels: config.latentDim,
            outChannels: ch,
            kernelSize: arch.kernelSize,
            bias: arch.useConvBias
        )
        var builtStages: [MimiSeaNetDecoderStage] = []
        for s in config.strides {
            builtStages.append(MimiSeaNetDecoderStage(channels: ch, stride: s, arch: arch))
            ch = max(4, ch / 2)
        }
        self._stages.wrappedValue = builtStages
        self._finalConv.wrappedValue = MimiCausalConv1d(
            inChannels: ch,
            outChannels: 1,
            kernelSize: arch.lastKernelSize,
            bias: arch.useConvBias
        )
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = initConv(x)
        for stage in stages { h = stage(h) }
        return finalConv(MLXNN.elu(h))
    }

    func step(_ x: MLXArray, state: inout MimiStreamingState) -> MLXArray {
        var h = initConv.step(x, key: "dec.init", state: &state)
        for (idx, stage) in stages.enumerated() {
            h = stage.step(h, key: "dec.s\(idx)", state: &state)
        }
        return finalConv.step(MLXNN.elu(h), key: "dec.final", state: &state)
    }
}
