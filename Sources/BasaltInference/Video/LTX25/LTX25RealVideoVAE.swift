import BasaltCore
import Foundation
import MLX
import MLXNN

package struct LTX25RealVideoVAEConfig: Sendable, Equatable {
    package var latentChannels: Int = 128
    package var outChannels: Int = 3
    package var patchSize: Int = 4
    package var decoderBlockOutChannels: [Int] = [256, 512, 512, 1024]
    package var decoderLayersPerBlock: [Int] = [4, 6, 4, 2, 2]
    package var upsampleTypes: [String] = ["spatiotemporal", "spatiotemporal", "temporal", "spatial"]
    package var normEps: Float = 1e-6

    package static func tiny() -> LTX25RealVideoVAEConfig {
        var c = LTX25RealVideoVAEConfig()
        c.latentChannels = 16
        c.patchSize = 2
        c.decoderBlockOutChannels = [8, 16, 16, 32]
        c.decoderLayersPerBlock = [1, 1, 1, 1, 1]
        return c
    }

    package static func load(from vaeDir: URL) throws(BasaltError) -> LTX25RealVideoVAEConfig {
        let url = vaeDir.appending(component: "config.json")
        guard ImageStrictWeightLoader.isRegularFile(url) else {
            return LTX25RealVideoVAEConfig()
        }
        let data: Data
        do {
            data = try Data(contentsOf: url.resolvingSymlinksInPath())
        } catch {
            throw .modelConfigurationInvalid(path: url.path, reason: error.localizedDescription)
        }
        guard let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: url.path, reason: "invalid JSON in LTX-2.5 vae/config.json")
        }
        var c = LTX25RealVideoVAEConfig()
        if let v = (json["latent_channels"] as? NSNumber)?.intValue { c.latentChannels = max(4, v) }
        if let v = (json["out_channels"] as? NSNumber)?.intValue { c.outChannels = max(1, v) }
        if let v = (json["patch_size"] as? NSNumber)?.intValue { c.patchSize = max(1, v) }
        if let v = json["decoder_block_out_channels"] as? [Int], v.count == 4 { c.decoderBlockOutChannels = v }
        if let v = json["decoder_layers_per_block"] as? [Int], v.count == 5 { c.decoderLayersPerBlock = v }
        if let v = json["upsample_type"] as? [String], v.count == 4 { c.upsampleTypes = v }
        if let v = (json["resnet_norm_eps"] as? NSNumber)?.floatValue, v > 0 { c.normEps = v }
        return c
    }
}

final class LTX25Conv3dLeaf: Module {
    @ModuleInfo(key: "conv") var conv: Conv3d

    init(inChannels: Int, outChannels: Int) {
        self._conv.wrappedValue = Conv3d(
            inputChannels: inChannels,
            outputChannels: outChannels,
            kernelSize: 3,
            stride: 1,
            padding: 1,
            bias: true
        )
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        conv(x)
    }
}

final class LTX25VAEResnet3D: Module {
    let normEps: Float
    @ModuleInfo(key: "conv1") var conv1: LTX25Conv3dLeaf
    @ModuleInfo(key: "conv2") var conv2: LTX25Conv3dLeaf

    init(channels: Int, normEps: Float) {
        self.normEps = normEps
        self._conv1.wrappedValue = LTX25Conv3dLeaf(inChannels: channels, outChannels: channels)
        self._conv2.wrappedValue = LTX25Conv3dLeaf(inChannels: channels, outChannels: channels)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h1 = conv1(MLXNN.silu(pixelRMSNorm(x)))
        let h2 = conv2(MLXNN.silu(pixelRMSNorm(h1)))
        return x + h2
    }

    private func pixelRMSNorm(_ x: MLXArray) -> MLXArray {
        let xf = x.asType(.float32)
        return (xf * rsqrt(mean(xf * xf, axis: -1, keepDims: true) + normEps)).asType(x.dtype)
    }
}

final class LTX25VAEDepthToSpaceUpsampler3D: Module {
    let strideT: Int
    let strideH: Int
    let strideW: Int
    let outChannels: Int
    @ModuleInfo(key: "conv") var conv: LTX25Conv3dLeaf

    init(inChannels: Int, outChannels: Int, upsampleType: String) {
        switch upsampleType {
        case "spatiotemporal":
            self.strideT = 2; self.strideH = 2; self.strideW = 2
        case "temporal":
            self.strideT = 2; self.strideH = 1; self.strideW = 1
        case "spatial":
            self.strideT = 1; self.strideH = 2; self.strideW = 2
        default:
            self.strideT = 1; self.strideH = 1; self.strideW = 1
        }
        self.outChannels = outChannels
        let expanded = outChannels * strideT * strideH * strideW
        self._conv.wrappedValue = LTX25Conv3dLeaf(inChannels: inChannels, outChannels: expanded)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = conv(x)
        let (b, t, y, w) = (h.dim(0), h.dim(1), h.dim(2), h.dim(3))
        var out = h
            .reshaped(b, t, y, w, outChannels, strideT, strideH, strideW)
            .transposed(0, 1, 5, 2, 6, 3, 7, 4)
            .reshaped(b, t * strideT, y * strideH, w * strideW, outChannels)
        if strideT > 1 && out.dim(1) > 1 {
            out = out[0..., (strideT - 1)..., 0..., 0..., 0...]
        }
        return out
    }
}

final class LTX25VAEMidBlock3D: Module {
    @ModuleInfo(key: "resnets") var resnets: [LTX25VAEResnet3D]

    init(channels: Int, layers: Int, normEps: Float) {
        self._resnets.wrappedValue = (0 ..< max(1, layers)).map { _ in
            LTX25VAEResnet3D(channels: channels, normEps: normEps)
        }
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for block in resnets { h = block(h) }
        return h
    }
}

final class LTX25VAEUpBlock3D: Module {
    @ModuleInfo(key: "upsamplers") var upsamplers: [LTX25VAEDepthToSpaceUpsampler3D]
    @ModuleInfo(key: "resnets") var resnets: [LTX25VAEResnet3D]

    init(inChannels: Int, outChannels: Int, layers: Int, upsampleType: String, normEps: Float) {
        self._upsamplers.wrappedValue = [
            LTX25VAEDepthToSpaceUpsampler3D(inChannels: inChannels, outChannels: outChannels, upsampleType: upsampleType)
        ]
        self._resnets.wrappedValue = (0 ..< max(1, layers)).map { _ in
            LTX25VAEResnet3D(channels: outChannels, normEps: normEps)
        }
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for up in upsamplers { h = up(h) }
        for block in resnets { h = block(h) }
        return h
    }
}

final class LTX25VAEDecoderBody: Module {
    let normEps: Float
    let patchSize: Int
    let outChannels: Int
    @ModuleInfo(key: "conv_in") var convIn: LTX25Conv3dLeaf
    @ModuleInfo(key: "mid_block") var midBlock: LTX25VAEMidBlock3D
    @ModuleInfo(key: "up_blocks") var upBlocks: [LTX25VAEUpBlock3D]
    @ModuleInfo(key: "conv_out") var convOut: LTX25Conv3dLeaf

    init(_ cfg: LTX25RealVideoVAEConfig) {
        self.normEps = cfg.normEps
        self.patchSize = cfg.patchSize
        self.outChannels = cfg.outChannels
        let revCh = Array(cfg.decoderBlockOutChannels.reversed())
        let revLayers = Array(cfg.decoderLayersPerBlock.reversed())
        let upOutCh = [revCh[1], revCh[2], revCh[3], max(4, revCh[3] / 2)]
        self._convIn.wrappedValue = LTX25Conv3dLeaf(inChannels: cfg.latentChannels, outChannels: revCh[0])
        self._midBlock.wrappedValue = LTX25VAEMidBlock3D(channels: revCh[0], layers: revLayers[0], normEps: cfg.normEps)
        var ups: [LTX25VAEUpBlock3D] = []
        var curIn = revCh[0]
        for idx in 0 ..< 4 {
            let nextOut = upOutCh[idx]
            ups.append(LTX25VAEUpBlock3D(
                inChannels: curIn,
                outChannels: nextOut,
                layers: revLayers[idx + 1],
                upsampleType: cfg.upsampleTypes[idx],
                normEps: cfg.normEps
            ))
            curIn = nextOut
        }
        self._upBlocks.wrappedValue = ups
        self._convOut.wrappedValue = LTX25Conv3dLeaf(inChannels: curIn, outChannels: cfg.outChannels * cfg.patchSize * cfg.patchSize)
        super.init()
    }

    func callAsFunction(_ z: MLXArray) -> MLXArray {
        var h = convIn(z)
        h = midBlock(h)
        for up in upBlocks {
            h = up(h)
            eval(h)
        }
        let xf = h.asType(.float32)
        let normed = (xf * rsqrt(mean(xf * xf, axis: -1, keepDims: true) + normEps)).asType(h.dtype)
        let packed = convOut(MLXNN.silu(normed))
        let (b, t, y, w) = (packed.dim(0), packed.dim(1), packed.dim(2), packed.dim(3))
        let p = patchSize
        let unpatched = packed
            .reshaped(b, t, y, w, outChannels, p, p)
            .transposed(0, 1, 2, 6, 3, 5, 4)
            .reshaped(b, t, y * p, w * p, outChannels)
        return clip((unpatched.asType(.float32) + Float(1.0)) * Float(0.5), min: 0.0, max: 1.0)
    }
}

package final class LTX25RealVideoVAEDecoder: Module {
    package let config: LTX25RealVideoVAEConfig
    @ParameterInfo(key: "latents_mean") var latentsMean: MLXArray
    @ParameterInfo(key: "latents_std") var latentsStd: MLXArray
    @ModuleInfo(key: "decoder") var decoder: LTX25VAEDecoderBody

    package init(_ config: LTX25RealVideoVAEConfig) {
        self.config = config
        self._latentsMean.wrappedValue = MLXArray.zeros([config.latentChannels], dtype: .bfloat16)
        self._latentsStd.wrappedValue = MLXArray.ones([config.latentChannels], dtype: .bfloat16)
        self._decoder.wrappedValue = LTX25VAEDecoderBody(config)
        super.init()
        train(false)
    }

    package func decodeLatents(_ zNDHWC: MLXArray) -> MLXArray {
        let dtype = latentsMean.dtype
        let denorm = zNDHWC.asType(.float32) * latentsStd.asType(.float32) + latentsMean.asType(.float32)
        return decoder(denorm.asType(dtype))
    }

    package static func loadIfPresent(in directory: URL) throws(BasaltError) -> LTX25RealVideoVAEDecoder? {
        let vaeDir = directory.appending(component: "vae")
        guard MediaDiTStrictLoader.hasCheckpointFiles(in: vaeDir) else { return nil }
        let cfg = try LTX25RealVideoVAEConfig.load(from: vaeDir)
        let vae = LTX25RealVideoVAEDecoder(cfg)
        let (raw, sourcePath) = try MediaDiTStrictLoader.loadDirectoryTensors(in: vaeDir, tag: "ltx_2_5.vae")
        let expected = Dictionary(uniqueKeysWithValues: vae.parameters().flattened())
        var mapped: [String: MLXArray] = [:]
        mapped.reserveCapacity(expected.count)
        for (key, tensor) in raw {
            guard let target = expected[key] else { continue }
            if target.shape == tensor.shape {
                mapped[key] = tensor.dtype == target.dtype ? tensor : tensor.asType(target.dtype)
            } else if tensor.ndim == 5, target.ndim == 5,
                      [tensor.dim(0), tensor.dim(2), tensor.dim(3), tensor.dim(4), tensor.dim(1)] == target.shape {
                let odhwi = tensor.transposed(0, 2, 3, 4, 1)
                mapped[key] = odhwi.dtype == target.dtype ? odhwi : odhwi.asType(target.dtype)
            }
        }
        try MediaDiTStrictLoader.applyStrictUpdate(
            expected: expected, sanitized: mapped, into: vae, path: sourcePath, tag: "ltx_2_5.vae"
        )
        return vae
    }
}
