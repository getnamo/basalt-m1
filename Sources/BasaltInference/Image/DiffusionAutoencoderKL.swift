import Foundation
import MLX
import MLXNN
import BasaltCore

package struct DiffusionVAEConfig: Sendable, Codable, Equatable {
    package var inChannels: Int
    package var outChannels: Int
    package var latentChannels: Int
    package var blockOutChannels: [Int]
    package var layersPerBlock: Int
    package var normNumGroups: Int
    package var scalingFactor: Float
    package var shiftFactor: Float
    package var doubleZ: Bool
    package var decoderLayersPerBlock: Int?
    package var useQuantConv: Bool
    package var usePostQuantConv: Bool
    package var asymmetricDownsamplePadding: Bool

    package var resolvedDecoderLayersPerBlock: Int {
        max(1, decoderLayersPerBlock ?? layersPerBlock)
    }

    package static let defaultBlockOutChannels: [Int] = [16, 24, 24, 24]

    package init(
        inChannels: Int = 3,
        outChannels: Int = 3,
        latentChannels: Int = 16,
        blockOutChannels: [Int] = DiffusionVAEConfig.defaultBlockOutChannels,
        layersPerBlock: Int = 1,
        normNumGroups: Int = 4
    ) {
        self.inChannels = max(3, min(4, inChannels))
        self.outChannels = max(3, min(4, outChannels))
        self.latentChannels = max(4, latentChannels)
        let normalizedBlocks = blockOutChannels.count == 4
            ? blockOutChannels.map { max(8, $0) }
            : [16, 24, 24, 24]
        self.blockOutChannels = normalizedBlocks
        self.layersPerBlock = max(1, layersPerBlock)
        self.normNumGroups = max(1, normNumGroups)
        self.scalingFactor = 0.3611
        self.shiftFactor = 0.1159
        self.doubleZ = false
        self.decoderLayersPerBlock = nil
        self.useQuantConv = false
        self.usePostQuantConv = false
        self.asymmetricDownsamplePadding = false
    }

    package static func tiny(
        latentChannels: Int = 16,
        decoderChannels: Int = 24,
        includeAlphaChannel: Bool = false
    ) -> DiffusionVAEConfig {
        let ch = max(8, decoderChannels)
        let ioCh = includeAlphaChannel ? 4 : 3
        let baseCh = ch.isMultiple(of: 2) ? ch : ch + 1
        return DiffusionVAEConfig(
            inChannels: ioCh,
            outChannels: ioCh,
            latentChannels: latentChannels,
            blockOutChannels: [baseCh, baseCh, baseCh, baseCh],
            layersPerBlock: 1,
            normNumGroups: Self.resolvedGroupCount(for: baseCh, requested: 6)
        )
    }

    package static func resolvedGroupCount(for channels: Int, requested: Int) -> Int {
        let upper = min(max(1, requested), max(1, channels))
        for candidate in stride(from: upper, through: 1, by: -1) where channels.isMultiple(of: candidate) {
            return candidate
        }
        return 1
    }
}

final class VAEResnetBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: GroupNorm
    @ModuleInfo(key: "conv1") var conv1: Conv2d
    @ModuleInfo(key: "norm2") var norm2: GroupNorm
    @ModuleInfo(key: "conv2") var conv2: Conv2d
    @ModuleInfo(key: "conv_shortcut") var convShortcut: Conv2d?

    init(inChannels: Int, outChannels: Int, normGroups: Int) {
        let g1 = DiffusionVAEConfig.resolvedGroupCount(for: inChannels, requested: normGroups)
        let g2 = DiffusionVAEConfig.resolvedGroupCount(for: outChannels, requested: normGroups)
        self._norm1.wrappedValue = GroupNorm(groupCount: g1, dimensions: inChannels, eps: 1e-6, affine: true, pytorchCompatible: true)
        self._conv1.wrappedValue = Conv2d(inputChannels: inChannels, outputChannels: outChannels, kernelSize: 3, padding: 1)
        self._norm2.wrappedValue = GroupNorm(groupCount: g2, dimensions: outChannels, eps: 1e-6, affine: true, pytorchCompatible: true)
        self._conv2.wrappedValue = Conv2d(inputChannels: outChannels, outputChannels: outChannels, kernelSize: 3, padding: 1)
        self._convShortcut.wrappedValue = inChannels != outChannels
            ? Conv2d(inputChannels: inChannels, outputChannels: outChannels, kernelSize: 1)
            : nil
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h1 = conv1(MLXNN.silu(norm1(x)))
        let h2 = conv2(MLXNN.silu(norm2(h1)))
        let residual = convShortcut?(x) ?? x
        return residual + h2
    }
}

final class VAEMidAttentionBlock: Module {
    let channels: Int
    let scale: Float
    @ModuleInfo(key: "group_norm") var groupNorm: GroupNorm
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_out") var toOut: Linear

    init(channels: Int, normGroups: Int) {
        self.channels = channels
        self.scale = 1.0 / Float(max(1, channels)).squareRoot()
        let g = DiffusionVAEConfig.resolvedGroupCount(for: channels, requested: normGroups)
        self._groupNorm.wrappedValue = GroupNorm(groupCount: g, dimensions: channels, eps: 1e-6, affine: true, pytorchCompatible: true)
        self._toQ.wrappedValue = Linear(channels, channels)
        self._toK.wrappedValue = Linear(channels, channels)
        self._toV.wrappedValue = Linear(channels, channels)
        self._toOut.wrappedValue = Linear(channels, channels)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let h = x.dim(1)
        let w = x.dim(2)
        let normed = groupNorm(x).reshaped(b, h * w, channels)
        let q = toQ(normed).asType(.float32)
        let k = toK(normed).asType(.float32)
        let v = toV(normed).asType(.float32)
        let scores = matmul(q, k.transposed(0, 2, 1)) * scale
        let weights = softmax(scores, axis: -1)
        let attn = matmul(weights, v).asType(x.dtype)
        return x + toOut(attn).reshaped(b, h, w, channels)
    }
}

final class VAEDownBlock: Module {
    let asymmetricPadding: Bool
    @ModuleInfo(key: "resnets") var resnets: [VAEResnetBlock]
    @ModuleInfo(key: "downsample") var downsample: Conv2d?

    init(
        inChannels: Int,
        outChannels: Int,
        layers: Int,
        normGroups: Int,
        addDownsample: Bool,
        asymmetricPadding: Bool = false
    ) {
        self.asymmetricPadding = asymmetricPadding
        var blocks: [VAEResnetBlock] = []
        blocks.reserveCapacity(layers)
        for idx in 0 ..< layers {
            blocks.append(
                VAEResnetBlock(
                    inChannels: idx == 0 ? inChannels : outChannels,
                    outChannels: outChannels,
                    normGroups: normGroups
                )
            )
        }
        self._resnets.wrappedValue = blocks
        self._downsample.wrappedValue = addDownsample
            ? Conv2d(
                inputChannels: outChannels,
                outputChannels: outChannels,
                kernelSize: 3,
                stride: 2,
                padding: asymmetricPadding ? 0 : 1
            )
            : nil
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for block in resnets {
            h = block(h)
        }
        if let downsample {
            if asymmetricPadding {
                h = padded(h, widths: [.init(0), .init((0, 1)), .init((0, 1)), .init(0)])
            }
            h = downsample(h)
        }
        return h
    }
}

final class VAEUpBlock: Module {
    @ModuleInfo(key: "resnets") var resnets: [VAEResnetBlock]
    @ModuleInfo(key: "upsample") var upsample: Conv2d?

    init(inChannels: Int, outChannels: Int, layers: Int, normGroups: Int, addUpsample: Bool) {
        var blocks: [VAEResnetBlock] = []
        blocks.reserveCapacity(layers)
        for idx in 0 ..< layers {
            blocks.append(
                VAEResnetBlock(
                    inChannels: idx == 0 ? inChannels : outChannels,
                    outChannels: outChannels,
                    normGroups: normGroups
                )
            )
        }
        self._resnets.wrappedValue = blocks
        self._upsample.wrappedValue = addUpsample
            ? Conv2d(inputChannels: outChannels, outputChannels: outChannels, kernelSize: 3, padding: 1)
            : nil
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for block in resnets {
            h = block(h)
        }
        if let upsample {
            let up = Upsample(scaleFactor: 2.0, mode: .nearest)
            h = upsample(up(h))
        }
        return h
    }
}

package final class DiffusionAutoencoderKL: Module {
    package let config: DiffusionVAEConfig
    @ModuleInfo(key: "enc_conv_in") var encConvIn: Conv2d
    @ModuleInfo(key: "down_blocks") var downBlocks: [VAEDownBlock]
    @ModuleInfo(key: "enc_mid_res1") var encMidRes1: VAEResnetBlock
    @ModuleInfo(key: "enc_mid_attn") var encMidAttn: VAEMidAttentionBlock
    @ModuleInfo(key: "enc_mid_res2") var encMidRes2: VAEResnetBlock
    @ModuleInfo(key: "enc_norm_out") var encNormOut: GroupNorm
    @ModuleInfo(key: "enc_conv_out") var encConvOut: Conv2d
    @ModuleInfo(key: "quant_conv") var quantConv: Conv2d?
    @ModuleInfo(key: "post_quant_conv") var postQuantConv: Conv2d?
    @ModuleInfo(key: "dec_conv_in") var decConvIn: Conv2d
    @ModuleInfo(key: "dec_mid_res1") var decMidRes1: VAEResnetBlock
    @ModuleInfo(key: "dec_mid_attn") var decMidAttn: VAEMidAttentionBlock
    @ModuleInfo(key: "dec_mid_res2") var decMidRes2: VAEResnetBlock
    @ModuleInfo(key: "up_blocks") var upBlocks: [VAEUpBlock]
    @ModuleInfo(key: "dec_norm_out") var decNormOut: GroupNorm
    @ModuleInfo(key: "dec_conv_out") var decConvOut: Conv2d

    package init(_ config: DiffusionVAEConfig) {
        self.config = config
        let chs = config.blockOutChannels
        let firstCh = chs[0]
        let lastCh = chs[chs.count - 1]
        let g = config.normNumGroups
        self._encConvIn.wrappedValue = Conv2d(inputChannels: config.inChannels, outputChannels: firstCh, kernelSize: 3, padding: 1)
        self._downBlocks.wrappedValue = Self.makeDownBlocks(
            channels: chs,
            layers: config.layersPerBlock,
            normGroups: g,
            asymmetricPadding: config.asymmetricDownsamplePadding
        )
        self._encMidRes1.wrappedValue = VAEResnetBlock(inChannels: lastCh, outChannels: lastCh, normGroups: g)
        self._encMidAttn.wrappedValue = VAEMidAttentionBlock(channels: lastCh, normGroups: g)
        self._encMidRes2.wrappedValue = VAEResnetBlock(inChannels: lastCh, outChannels: lastCh, normGroups: g)
        self._encNormOut.wrappedValue = Self.makeGroupNorm(channels: lastCh, requestedGroups: g)
        let encOutChannels = config.doubleZ ? (config.latentChannels * 2) : config.latentChannels
        self._encConvOut.wrappedValue = Conv2d(inputChannels: lastCh, outputChannels: encOutChannels, kernelSize: 3, padding: 1)
        self._quantConv.wrappedValue = config.useQuantConv
            ? Conv2d(inputChannels: encOutChannels, outputChannels: encOutChannels, kernelSize: 1)
            : nil
        self._postQuantConv.wrappedValue = config.usePostQuantConv
            ? Conv2d(inputChannels: config.latentChannels, outputChannels: config.latentChannels, kernelSize: 1)
            : nil
        self._decConvIn.wrappedValue = Conv2d(inputChannels: config.latentChannels, outputChannels: lastCh, kernelSize: 3, padding: 1)
        self._decMidRes1.wrappedValue = VAEResnetBlock(inChannels: lastCh, outChannels: lastCh, normGroups: g)
        self._decMidAttn.wrappedValue = VAEMidAttentionBlock(channels: lastCh, normGroups: g)
        self._decMidRes2.wrappedValue = VAEResnetBlock(inChannels: lastCh, outChannels: lastCh, normGroups: g)
        self._upBlocks.wrappedValue = Self.makeUpBlocks(channels: chs, layers: config.resolvedDecoderLayersPerBlock, normGroups: g)
        self._decNormOut.wrappedValue = Self.makeGroupNorm(channels: firstCh, requestedGroups: g)
        self._decConvOut.wrappedValue = Conv2d(inputChannels: firstCh, outputChannels: config.outChannels, kernelSize: 3, padding: 1)
        super.init()
    }

    private static func makeGroupNorm(channels: Int, requestedGroups: Int) -> GroupNorm {
        GroupNorm(
            groupCount: DiffusionVAEConfig.resolvedGroupCount(for: channels, requested: requestedGroups),
            dimensions: channels,
            eps: 1e-6,
            affine: true,
            pytorchCompatible: true
        )
    }

    private static func makeDownBlocks(
        channels: [Int],
        layers: Int,
        normGroups: Int,
        asymmetricPadding: Bool
    ) -> [VAEDownBlock] {
        var downs: [VAEDownBlock] = []
        var prev = channels[0]
        for idx in channels.indices {
            downs.append(
                VAEDownBlock(
                    inChannels: prev,
                    outChannels: channels[idx],
                    layers: layers,
                    normGroups: normGroups,
                    addDownsample: idx < channels.count - 1,
                    asymmetricPadding: asymmetricPadding
                )
            )
            prev = channels[idx]
        }
        return downs
    }

    private static func makeUpBlocks(channels: [Int], layers: Int, normGroups: Int) -> [VAEUpBlock] {
        let rev = Array(channels.reversed())
        var ups: [VAEUpBlock] = []
        var prev = rev[0]
        for idx in rev.indices {
            ups.append(
                VAEUpBlock(
                    inChannels: prev,
                    outChannels: rev[idx],
                    layers: layers,
                    normGroups: normGroups,
                    addUpsample: idx < rev.count - 1
                )
            )
            prev = rev[idx]
        }
        return ups
    }

    package func encode(_ image: MLXArray) -> MLXArray {
        let nhwc = image.ndim == 3 ? image[.newAxis] : image
        let aligned = alignInputChannels(nhwc)
        let targetDType = encConvIn.weight.dtype
        let prepared = (targetDType.isFloatingPoint && aligned.dtype != targetDType) ? aligned.asType(targetDType) : aligned
        var h = encConvIn(prepared * 2.0 - 1.0)
        for block in downBlocks {
            h = block(h)
        }
        h = encMidRes2(encMidAttn(encMidRes1(h)))
        let rawLatent = encConvOut(MLXNN.silu(encNormOut(h)))
        let projectedLatent = quantConv?(rawLatent) ?? rawLatent
        let latent = config.doubleZ ? projectedLatent[0..., 0..., 0..., ..<config.latentChannels] : projectedLatent
        return (latent - config.shiftFactor) * config.scalingFactor
    }

    package func decode(_ latents: MLXArray, includeAlpha: Bool, tileLatentSize: Int = 32) -> MLXArray {
        let nhwc = latents.ndim == 3 ? latents[.newAxis] : latents
        let invScale = config.scalingFactor != 0 ? (1.0 / config.scalingFactor) : 1.0
        let targetDType = decConvIn.weight.dtype
        let typed = (targetDType.isFloatingPoint && nhwc.dtype != targetDType) ? nhwc.asType(targetDType) : nhwc
        let unscaled = typed * invScale + config.shiftFactor
        let raw: MLXArray
        if unscaled.dim(1) <= tileLatentSize && unscaled.dim(2) <= tileLatentSize {
            raw = decodeRawTile(unscaled)
        } else {
            raw = decodeTiled(unscaled, tileSize: max(8, tileLatentSize))
        }
        let rgb = clip((raw[0..., 0..., 0..., ..<3] + 1.0) * 0.5, min: 0.0, max: 1.0)
        guard includeAlpha else { return rgb }
        let prior = PatchVAECodec.subjectMattePrior(height: raw.dim(1), width: raw.dim(2)).asType(raw.dtype)
        let alphaLogit = raw.dim(3) >= 4
            ? (raw[0..., 0..., 0..., 3...] + prior)
            : (mean(raw[0..., 0..., 0..., ..<3], axis: 3, keepDims: true) * 0.25 + prior)
        let alpha = sigmoid(alphaLogit)
        return concatenated([rgb, alpha], axis: 3)
    }

    private func alignInputChannels(_ nhwc: MLXArray) -> MLXArray {
        let srcCh = nhwc.dim(3)
        if srcCh == config.inChannels { return nhwc }
        if config.inChannels == 3 {
            return nhwc[0..., 0..., 0..., ..<3]
        }
        let alpha = MLXArray.ones([nhwc.dim(0), nhwc.dim(1), nhwc.dim(2), 1], dtype: nhwc.dtype)
        return concatenated([nhwc[0..., 0..., 0..., ..<3], alpha], axis: 3)
    }

    private func decodeRawTile(_ z: MLXArray) -> MLXArray {
        let prepared = postQuantConv?(z) ?? z
        var h = decConvIn(prepared)
        h = decMidRes2(decMidAttn(decMidRes1(h)))
        for block in upBlocks {
            h = block(h)
        }
        return decConvOut(MLXNN.silu(decNormOut(h)))
    }

    private func decodeTiled(_ z: MLXArray, tileSize: Int) -> MLXArray {
        let hLat = z.dim(1)
        let wLat = z.dim(2)
        var rowStrips: [MLXArray] = []
        var r = 0
        while r < hLat {
            let rEnd = min(hLat, r + tileSize)
            var colTiles: [MLXArray] = []
            var c = 0
            while c < wLat {
                let cEnd = min(wLat, c + tileSize)
                let tile = decodeRawTile(z[0..., r ..< rEnd, c ..< cEnd, 0...])
                eval(tile)
                colTiles.append(tile)
                c = cEnd
            }
            rowStrips.append(concatenated(colTiles, axis: 2))
            r = rEnd
        }
        return concatenated(rowStrips, axis: 1)
    }
}
