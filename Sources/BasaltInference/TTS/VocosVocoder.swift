import Foundation
import MLX
import MLXNN
import BasaltCore

final class VocosConvNeXtBlock: Module {
    @ModuleInfo(key: "dwconv") var dwconv: Conv1d
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "pwconv1") var pwconv1: Linear
    @ModuleInfo(key: "pwconv2") var pwconv2: Linear
    @ParameterInfo(key: "gamma") var gamma: MLXArray

    init(dim: Int = 512, intermediateDim: Int = 1536) {
        self._dwconv.wrappedValue = Conv1d(inputChannels: dim, outputChannels: dim, kernelSize: 7, padding: 3, groups: dim)
        self._norm.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-6)
        self._pwconv1.wrappedValue = Linear(dim, intermediateDim)
        self._pwconv2.wrappedValue = Linear(intermediateDim, dim)
        self._gamma.wrappedValue = MLXArray.ones([dim], dtype: .float32)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let residual = x
        var h = dwconv(x)
        h = norm(h)
        h = gelu(pwconv1(h))
        h = pwconv2(h) * gamma
        return residual + h
    }
}

final class VocosBackbone: Module {
    @ModuleInfo(key: "embed") var embed: Conv1d
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "convnext") var convnext: [VocosConvNeXtBlock]
    @ModuleInfo(key: "final_layer_norm") var finalLayerNorm: LayerNorm

    init(inputChannels: Int = 100, dim: Int = 512, intermediateDim: Int = 1536, numLayers: Int = 8) {
        self._embed.wrappedValue = Conv1d(inputChannels: inputChannels, outputChannels: dim, kernelSize: 7, padding: 3)
        self._norm.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-6)
        self._convnext.wrappedValue = (0 ..< numLayers).map { _ in
            VocosConvNeXtBlock(dim: dim, intermediateDim: intermediateDim)
        }
        self._finalLayerNorm.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-6)
        super.init()
    }

    func callAsFunction(_ mel: MLXArray) -> MLXArray {
        var x = norm(embed(mel))
        for block in convnext {
            x = block(x)
        }
        return finalLayerNorm(x)
    }
}

final class VocosISTFTHead: Module {
    @ModuleInfo(key: "out") var out: Linear
    let nFFT: Int
    let hopLength: Int

    init(dim: Int = 512, nFFT: Int = 1024, hopLength: Int = 256) {
        self.nFFT = nFFT
        self.hopLength = hopLength
        self._out.wrappedValue = Linear(dim, nFFT + 2)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let projected = out(x)[0].asType(.float32)
        let bins = nFFT / 2 + 1
        let mag = clip(exp(clip(projected[0..., ..<bins], max: Float(10.0))), max: Float(1e2))
        let phase = projected[0..., bins...]
        let rawWave = ISTFTNetSynthesizer.mlxInverseSTFT(
            magnitude: mag,
            phase: phase,
            nFFT: nFFT,
            hopLength: hopLength
        )
        let pad = nFFT / 2
        if rawWave.dim(0) > 2 * pad {
            return rawWave[pad ..< (rawWave.dim(0) - pad)]
        }
        return rawWave
    }
}

package final class VocosModel: Module {
    @ModuleInfo(key: "backbone") var backbone: VocosBackbone
    @ModuleInfo(key: "head") var head: VocosISTFTHead
    @ParameterInfo(key: "mel_fb") var melFilterbank: MLXArray

    package init(nMels: Int = 100, dim: Int = 512, intermediateDim: Int = 1536, numLayers: Int = 8, nFFT: Int = 1024, hopLength: Int = 256) {
        self._backbone.wrappedValue = VocosBackbone(inputChannels: nMels, dim: dim, intermediateDim: intermediateDim, numLayers: numLayers)
        self._head.wrappedValue = VocosISTFTHead(dim: dim, nFFT: nFFT, hopLength: hopLength)
        self._melFilterbank.wrappedValue = MLXArray.zeros([nFFT / 2 + 1, nMels], dtype: .float32)
        super.init()
    }

    package func decode(mel: MLXArray) -> MLXArray {
        head(backbone(mel))
    }

    package func logMelSpectrogram(audio: MLXArray) -> MLXArray {
        let spec = ISTFTNetSynthesizer.mlxForwardSTFT(audio, nFFT: head.nFFT, hopLength: head.hopLength)
        let mag = sqrt(spec.realPart().square() + spec.imaginaryPart().square() + Float(1e-9))
        let mel = matmul(mag, melFilterbank)
        return log(maximum(mel, MLXArray(Float(1e-5))))
    }

    package static func loadStrict(from directory: URL, into targetModel: VocosModel? = nil) throws(BasaltError) -> VocosModel {
        let (raw, sourcePath) = try TTSStrictWeightLoader.loadDirectoryTensors(
            in: directory,
            preferredSingleFiles: ["model.safetensors"],
            allowMultiFileFallback: false,
            family: "vocos"
        )
        let model = targetModel ?? VocosModel()
        let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let skipWindowKeys: Set<String> = ["feature_extractor.mel_spec.spectrogram.window", "head.istft.window"]
        var mapped: [String: MLXArray] = [:]
        mapped.reserveCapacity(expected.count)
        for (rawKey, tensor) in raw where !skipWindowKeys.contains(rawKey) {
            let targetKey = rawKey == "feature_extractor.mel_spec.mel_scale.fb" ? "mel_fb" : rawKey
            guard mapped[targetKey] == nil else {
                throw .weightsCorrupted(path: sourcePath, reason: "vocos: duplicate mapped tensor '\(targetKey)'")
            }
            if let target = expected[targetKey], rawKey.hasSuffix(".weight") {
                mapped[targetKey] = TTSStrictWeightLoader.alignConvWeight(
                    tensor,
                    targetShape: target.shape,
                    isTransposedConv: false
                )
            } else {
                mapped[targetKey] = tensor.asType(.float32)
            }
        }
        try TTSStrictWeightLoader.applyStrictUpdates(
            expected: expected,
            mapped: mapped,
            into: model,
            family: "vocos",
            path: sourcePath
        )
        return model
    }
}
