import Foundation
import MLX
import MLXNN

final class GigaAMConvolution: Module {
    @ModuleInfo(key: "pointwise_conv1") var pointwise1: Conv1d
    @ModuleInfo(key: "depthwise_conv") var depthwise: Conv1d
    @ModuleInfo(key: "batch_norm") var norm: LayerNorm
    @ModuleInfo(key: "pointwise_conv2") var pointwise2: Conv1d

    init(size: Int, kernel: Int) {
        _pointwise1.wrappedValue = Conv1d(inputChannels: size, outputChannels: 2 * size, kernelSize: 1)
        _depthwise.wrappedValue = Conv1d(
            inputChannels: size, outputChannels: size, kernelSize: kernel, padding: (kernel - 1) / 2, groups: size)
        _norm.wrappedValue = LayerNorm(dimensions: size)
        _pointwise2.wrappedValue = Conv1d(inputChannels: size, outputChannels: size, kernelSize: 1)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        pointwise2(silu(norm(depthwise(glu(pointwise1(x), axis: -1)))))
    }
}

final class GigaAMAttention: Module {
    let heads: Int
    let chunk: Int
    let base: Float
    @ModuleInfo(key: "linear_q") var wq: Linear
    @ModuleInfo(key: "linear_k") var wk: Linear
    @ModuleInfo(key: "linear_v") var wv: Linear
    @ModuleInfo(key: "linear_out") var wo: Linear

    init(_ encoder: GigaChatAudioConfiguration.Conformer) {
        heads = encoder.heads
        chunk = encoder.chunkSize
        base = encoder.base
        let size = encoder.modelSize
        _wq.wrappedValue = Linear(size, size)
        _wk.wrappedValue = Linear(size, size)
        _wv.wrappedValue = Linear(size, size)
        _wo.wrappedValue = Linear(size, size)
    }

    func inChunks(_ inputs: [MLXArray], _ body: ([MLXArray]) -> MLXArray) -> MLXArray {
        let (batch, length, size) = (inputs[0].dim(0), inputs[0].dim(1), inputs[0].dim(2))
        let whole = length / chunk * chunk
        let spans = [(0, whole, chunk), (whole, length, length - whole)].filter { $0.0 < $0.1 }
        let parts = spans.map { start, end, span in
            let blocks = inputs.map {
                $0[0..., start ..< end].reshaped(batch * (end - start) / span, span, heads, -1).transposed(0, 2, 1, 3)
            }
            return body(blocks).transposed(0, 2, 1, 3).reshaped(batch, end - start, size)
        }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 1)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let rotated = inChunks([x]) {
            MLXFast.RoPE($0[0], dimensions: $0[0].dim(-1), traditional: false, base: base, scale: 1, offset: 0)
        }
        let scale = 1 / Float(x.dim(-1) / heads).squareRoot()
        let attended = inChunks([wq(rotated), wk(rotated), wv(x)]) {
            MLXFast.scaledDotProductAttention(queries: $0[0], keys: $0[1], values: $0[2], scale: scale, mask: nil)
        }
        return wo(attended)
    }
}

final class GigaAMConformerLayer: Module {
    @ModuleInfo(key: "norm_feed_forward1") var feedForward1Norm: LayerNorm
    @ModuleInfo(key: "feed_forward1") var feedForward1: ParakeetFeedForward
    @ModuleInfo(key: "norm_self_att") var attentionNorm: LayerNorm
    @ModuleInfo(key: "self_attn") var attention: GigaAMAttention
    @ModuleInfo(key: "norm_conv") var convolutionNorm: LayerNorm
    @ModuleInfo(key: "conv") var convolution: GigaAMConvolution
    @ModuleInfo(key: "norm_feed_forward2") var feedForward2Norm: LayerNorm
    @ModuleInfo(key: "feed_forward2") var feedForward2: ParakeetFeedForward
    @ModuleInfo(key: "norm_out") var outputNorm: LayerNorm

    init(_ encoder: GigaChatAudioConfiguration.Conformer) {
        let size = encoder.modelSize
        let hidden = size * encoder.feedForwardExpansion
        _feedForward1Norm.wrappedValue = LayerNorm(dimensions: size)
        _feedForward1.wrappedValue = ParakeetFeedForward(size: size, hidden: hidden, bias: true)
        _attentionNorm.wrappedValue = LayerNorm(dimensions: size)
        _attention.wrappedValue = GigaAMAttention(encoder)
        _convolutionNorm.wrappedValue = LayerNorm(dimensions: size)
        _convolution.wrappedValue = GigaAMConvolution(size: size, kernel: encoder.convKernelSize)
        _feedForward2Norm.wrappedValue = LayerNorm(dimensions: size)
        _feedForward2.wrappedValue = ParakeetFeedForward(size: size, hidden: hidden, bias: true)
        _outputNorm.wrappedValue = LayerNorm(dimensions: size)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x + Float(0.5) * feedForward1(feedForward1Norm(x))
        h = h + attention(attentionNorm(h))
        h = h + convolution(convolutionNorm(h))
        h = h + Float(0.5) * feedForward2(feedForward2Norm(h))
        return outputNorm(h)
    }
}

final class GigaAMSubsampling: Module {
    @ModuleInfo(key: "conv") var conv: [Module]

    init(_ encoder: GigaChatAudioConfiguration.Conformer) {
        let kernel = encoder.subsamplingKernel
        let stages = encoder.subsamplingStages
        _conv.wrappedValue = (0 ..< stages).flatMap { stage -> [Module] in
            [
                Conv1d(
                    inputChannels: stage == 0 ? encoder.featuresIn : encoder.convChannels,
                    outputChannels: stage == stages - 1 ? encoder.modelSize : encoder.convChannels,
                    kernelSize: kernel, stride: 2, padding: (kernel - 1) / 2),
                ReLU(),
            ]
        }
    }

    var dtype: DType { conv.lazy.compactMap { ($0 as? Conv1d)?.weight.dtype }.first ?? .float32 }

    func callAsFunction(_ mel: MLXArray) -> MLXArray {
        var x = mel
        for case let layer as any UnaryLayer in conv {
            x = layer(x)
        }
        return x
    }
}

final class GigaAMEncoder: Module {
    @ModuleInfo(key: "pre_encode") var preEncode: GigaAMSubsampling
    @ModuleInfo(key: "layers") var layers: [GigaAMConformerLayer]

    init(_ encoder: GigaChatAudioConfiguration.Conformer) {
        _preEncode.wrappedValue = GigaAMSubsampling(encoder)
        _layers.wrappedValue = (0 ..< encoder.layers).map { _ in GigaAMConformerLayer(encoder) }
    }

    func callAsFunction(_ mel: MLXArray) -> MLXArray {
        layers.reduce(preEncode(mel.asType(preEncode.dtype))) { x, layer in layer(x) }
    }
}

final class GigaAMProjector: Module {
    @ModuleInfo(key: "linear") var linear: Linear

    init(_ projector: GigaChatAudioConfiguration.Projector) {
        _linear.wrappedValue = Linear(projector.encoderOutSize, projector.hiddenSize)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { linear(x) }
}

final class GigaAMAdapter: Module {
    let factor: Int
    @ModuleInfo(key: "projector") var projector: GigaAMProjector

    init(_ configuration: GigaChatAudioConfiguration) {
        factor = configuration.subsampler.factor
        _projector.wrappedValue = GigaAMProjector(configuration.projector)
    }

    func callAsFunction(_ encoded: MLXArray) -> MLXArray {
        let (batch, length, size) = (encoded.dim(0), encoded.dim(1), encoded.dim(2))
        let padding = (factor - length % factor) % factor
        let stacked = padding == 0 ? encoded : padded(encoded, widths: [.init((0, 0)), .init((0, padding)), .init((0, 0))])
        return projector(stacked.reshaped(batch, (length + padding) / factor, size * factor))
    }
}
