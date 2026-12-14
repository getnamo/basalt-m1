import Foundation
import MLX
import MLXNN
import BasaltCore

final class SpectroStreamEncoderBlock: Module {
    let timeStride: Int
    let freqStride: Int

    @ModuleInfo(key: "conv_3x3") var conv3x3: Conv2d
    @ModuleInfo(key: "conv_resample") var convResample: Conv2d
    @ModuleInfo(key: "shortcut_conv") var shortcutConv: Conv2d?

    init(inChannels: Int, outChannels: Int, timeStride: Int, freqStride: Int) {
        self.timeStride = max(1, timeStride)
        self.freqStride = max(1, freqStride)
        let kT = max(3, 2 * self.timeStride)
        let kF = max(3, 2 * self.freqStride)
        self._conv3x3.wrappedValue = Conv2d(
            inputChannels: inChannels,
            outputChannels: inChannels,
            kernelSize: IntOrPair((3, 3)),
            stride: IntOrPair((1, 1)),
            padding: IntOrPair((0, 0)),
            bias: true
        )
        self._convResample.wrappedValue = Conv2d(
            inputChannels: inChannels,
            outputChannels: outChannels,
            kernelSize: IntOrPair((kT, kF)),
            stride: IntOrPair((self.timeStride, self.freqStride)),
            padding: IntOrPair((0, 0)),
            bias: true
        )
        if inChannels != outChannels {
            self._shortcutConv.wrappedValue = Conv2d(
                inputChannels: inChannels,
                outputChannels: outChannels,
                kernelSize: IntOrPair((1, 1)),
                stride: IntOrPair((1, 1)),
                padding: IntOrPair((0, 0)),
                bias: true
            )
        } else {
            self._shortcutConv.wrappedValue = nil
        }
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = conv3x3(SpectroStreamPadding.pad2D(elu(x), kT: 3, kF: 3, sT: 1, sF: 1))
        let kT = max(3, 2 * timeStride)
        let kF = max(3, 2 * freqStride)
        h = convResample(SpectroStreamPadding.pad2D(elu(h), kT: kT, kF: kF, sT: timeStride, sF: freqStride))

        var sc = x
        if timeStride > 1 || freqStride > 1 {
            let b = sc.dim(0), t = sc.dim(1), f = sc.dim(2), c = sc.dim(3)
            let tTrim = (t / timeStride) * timeStride
            let fTrim = (f / freqStride) * freqStride
            sc = sc[0..., 0 ..< tTrim, 0 ..< fTrim, 0...]
                .reshaped(b, tTrim / timeStride, timeStride, fTrim / freqStride, freqStride, c)
                .mean(axes: [2, 4])
        }
        if let shortcutConv {
            sc = shortcutConv(sc)
        }
        return sc + h
    }
}

final class SpectroStreamDecoderBlock: Module {
    let timeStride: Int
    let freqStride: Int

    @ModuleInfo(key: "conv_resample") var convResample: Conv2d?
    @ModuleInfo(key: "conv_transpose") var convTranspose: ConvTransposed2d?
    @ModuleInfo(key: "conv_3x3") var conv3x3: Conv2d
    @ModuleInfo(key: "shortcut_conv") var shortcutConv: Conv2d?

    init(inChannels: Int, outChannels: Int, timeStride: Int, freqStride: Int) {
        self.timeStride = max(1, timeStride)
        self.freqStride = max(1, freqStride)
        if self.timeStride == 1 && self.freqStride == 1 {
            self._convResample.wrappedValue = Conv2d(
                inputChannels: inChannels,
                outputChannels: outChannels,
                kernelSize: IntOrPair((3, 3)),
                stride: IntOrPair((1, 1)),
                padding: IntOrPair((0, 0)),
                bias: true
            )
            self._convTranspose.wrappedValue = nil
        } else {
            let kT = max(3, 2 * self.timeStride)
            let kF = max(3, 2 * self.freqStride)
            self._convResample.wrappedValue = nil
            self._convTranspose.wrappedValue = ConvTransposed2d(
                inputChannels: inChannels,
                outputChannels: outChannels,
                kernelSize: IntOrPair((kT, kF)),
                stride: IntOrPair((self.timeStride, self.freqStride)),
                padding: IntOrPair((0, 0)),
                bias: true
            )
        }
        self._conv3x3.wrappedValue = Conv2d(
            inputChannels: outChannels,
            outputChannels: outChannels,
            kernelSize: IntOrPair((3, 3)),
            stride: IntOrPair((1, 1)),
            padding: IntOrPair((0, 0)),
            bias: true
        )
        if inChannels != outChannels {
            self._shortcutConv.wrappedValue = Conv2d(
                inputChannels: inChannels,
                outputChannels: outChannels,
                kernelSize: IntOrPair((1, 1)),
                stride: IntOrPair((1, 1)),
                padding: IntOrPair((0, 0)),
                bias: true
            )
        } else {
            self._shortcutConv.wrappedValue = nil
        }
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let t = x.dim(1)
        let f = x.dim(2)
        var h = elu(x)
        if let convTranspose {
            h = convTranspose(h)
            let targetT = t * timeStride
            let targetF = f * freqStride
            let fDrop = max(0, (h.dim(2) - targetF) / 2)
            h = h[0..., 0 ..< targetT, fDrop ..< (fDrop + targetF), 0...]
        } else if let convResample {
            h = convResample(SpectroStreamPadding.pad2D(h, kT: 3, kF: 3, sT: 1, sF: 1))
        }
        h = conv3x3(SpectroStreamPadding.pad2D(elu(h), kT: 3, kF: 3, sT: 1, sF: 1))

        var sc = shortcutConv?(x) ?? x
        if timeStride > 1 {
            sc = repeated(sc, count: timeStride, axis: 1)
        }
        if freqStride > 1 {
            sc = repeated(sc, count: freqStride, axis: 2)
        }
        return sc[0..., 0 ..< (t * timeStride), 0 ..< (f * freqStride), 0...] + h
    }
}

enum SpectroStreamPadding {
    static func pad2D(_ x: MLXArray, kT: Int, kF: Int, sT: Int, sF: Int) -> MLXArray {
        let padT = max(0, kT - sT)
        let padF = max(0, kF - sF)
        let padFLeft = padF / 2
        let padFRight = padF - padFLeft
        guard padT > 0 || padF > 0 else { return x }
        return padded(
            x,
            widths: [
                IntOrPair((0, 0)),
                IntOrPair((padT, 0)),
                IntOrPair((padFLeft, padFRight)),
                IntOrPair((0, 0)),
            ]
        )
    }

    static func complexChannelCount(_ audioChannels: Int) -> Int {
        max(1, audioChannels) * 2
    }
}

final class SpectroStreamEncoderNet: Module {
    let channelSplits: Int
    let recomboBlock: Int
    let flattenedBinsDim: Int

    @ModuleInfo(key: "base_conv_first") var baseConvFirst: Conv2d
    @ModuleInfo(key: "blocks") var blocks: [SpectroStreamEncoderBlock]
    @ModuleInfo(key: "bottleneck") var bottleneck: SpectroStreamEncoderBlock
    @ModuleInfo(key: "output_conv_last") var outputConvLast: Conv2d
    @ModuleInfo(key: "output_shortcut_b1") var outputShortcutB1: Conv2d
    @ModuleInfo(key: "output_shortcut_b2") var outputShortcutB2: Conv2d

    init(_ config: MagentaRealtime3AudioConfig) {
        let splits = max(1, config.channelSplits)
        let numBlocks = config.ratios.count + 1
        let recombo = ((config.channelRecomboBlock % numBlocks) + numBlocks) % numBlocks
        self.channelSplits = splits
        self.recomboBlock = recombo

        let stftChannels = SpectroStreamPadding.complexChannelCount(config.channels)
        let baseInChannels = max(1, stftChannels / splits)
        self._baseConvFirst.wrappedValue = Conv2d(
            inputChannels: baseInChannels,
            outputChannels: config.encoderBaseConvDepth,
            kernelSize: IntOrPair((7, 7)),
            stride: IntOrPair((1, 1)),
            padding: IntOrPair((0, 0)),
            bias: true
        )
        var builtBlocks: [SpectroStreamEncoderBlock] = []
        var inCh = config.encoderBaseConvDepth
        var outCh = config.encoderBaseConvDepth
        var currBins = config.numFreqBins
        for (idx, pair) in config.ratios.enumerated() {
            if splits > 1 && recombo == idx { inCh *= splits }
            outCh *= config.mults[idx]
            currBins /= max(1, pair[1])
            builtBlocks.append(SpectroStreamEncoderBlock(inChannels: inCh, outChannels: outCh, timeStride: pair[0], freqStride: pair[1]))
            inCh = outCh
        }
        if splits > 1 && recombo == numBlocks - 1 { inCh *= splits }
        self._blocks.wrappedValue = builtBlocks
        self._bottleneck.wrappedValue = SpectroStreamEncoderBlock(inChannels: inCh, outChannels: outCh, timeStride: 1, freqStride: 1)
        let flatDim = max(1, currBins) * outCh
        self.flattenedBinsDim = flatDim
        self._outputConvLast.wrappedValue = Conv2d(inputChannels: flatDim, outputChannels: config.codecEmbeddingDim, kernelSize: 1)
        self._outputShortcutB1.wrappedValue = Conv2d(inputChannels: flatDim, outputChannels: flatDim, kernelSize: 1)
        self._outputShortcutB2.wrappedValue = Conv2d(inputChannels: flatDim, outputChannels: config.codecEmbeddingDim, kernelSize: 1)
        super.init()
    }

    func callAsFunction(_ spec: MLXArray) -> MLXArray {
        let b = spec.dim(0), t = spec.dim(1), f = spec.dim(2), c = spec.dim(3)
        var h: MLXArray
        if channelSplits > 1 && c.isMultiple(of: channelSplits) {
            let perGroup = c / channelSplits
            h = spec.reshaped(b, t, f, channelSplits, perGroup).transposed(3, 0, 1, 2, 4).reshaped(b * channelSplits, t, f, perGroup)
        } else {
            h = spec
        }
        h = baseConvFirst(SpectroStreamPadding.pad2D(h, kT: 7, kF: 7, sT: 1, sF: 1))
        for (idx, block) in blocks.enumerated() {
            if channelSplits > 1 && recomboBlock == idx {
                h = mergeSplitChannels(h, batchSize: b)
            }
            h = block(h)
        }
        if channelSplits > 1 && recomboBlock >= blocks.count {
            h = mergeSplitChannels(h, batchSize: b)
        }
        h = bottleneck(h)
        let bt = h.dim(1)
        let flat = h.reshaped(b, bt, 1, flattenedBinsDim)
        let mainPath = outputConvLast(flat)
        let shortcut = outputShortcutB2(elu(outputShortcutB1(elu(flat))))
        return (mainPath + shortcut).reshaped(b, bt, -1)
    }

    private func mergeSplitChannels(_ x: MLXArray, batchSize: Int) -> MLXArray {
        let t = x.dim(1), f = x.dim(2), ch = x.dim(3)
        return x.reshaped(channelSplits, batchSize, t, f, ch)
            .transposed(1, 2, 3, 0, 4)
            .reshaped(batchSize, t, f, channelSplits * ch)
    }
}

final class SpectroStreamDecoderNet: Module {
    let channelSplits: Int
    let recomboBlock: Int
    let inputBins: Int
    let initialChannels: Int

    @ModuleInfo(key: "input_conv_first") var inputConvFirst: Conv2d
    @ModuleInfo(key: "input_shortcut_b1") var inputShortcutB1: Conv2d
    @ModuleInfo(key: "input_shortcut_b2") var inputShortcutB2: Conv2d
    @ModuleInfo(key: "input_residual") var inputResidual: SpectroStreamDecoderBlock
    @ModuleInfo(key: "blocks") var blocks: [SpectroStreamDecoderBlock]
    @ModuleInfo(key: "output_conv_last") var outputConvLast: Conv2d

    init(_ config: MagentaRealtime3AudioConfig) {
        let splits = max(1, config.channelSplits)
        let numBlocks = config.ratios.count + 1
        let recombo = ((config.channelRecomboBlock % numBlocks) + numBlocks) % numBlocks
        self.channelSplits = splits
        self.recomboBlock = recombo

        let totalFreqStride = config.ratios.reduce(1) { $0 * max(1, $1[1]) }
        let startBins = max(1, config.numFreqBins / max(1, totalFreqStride))
        var outCh = config.decoderBaseConvDepth * config.mults.reduce(1, *)
        self.inputBins = startBins
        let preSplitChannels = (splits > 1 && recombo == numBlocks - 1) ? outCh * splits : outCh
        self.initialChannels = preSplitChannels
        let projFilters = startBins * preSplitChannels
        self._inputConvFirst.wrappedValue = Conv2d(inputChannels: config.codecEmbeddingDim, outputChannels: projFilters, kernelSize: 1)
        self._inputShortcutB1.wrappedValue = Conv2d(inputChannels: config.codecEmbeddingDim, outputChannels: projFilters, kernelSize: 1)
        self._inputShortcutB2.wrappedValue = Conv2d(inputChannels: projFilters, outputChannels: projFilters, kernelSize: 1)
        self._inputResidual.wrappedValue = SpectroStreamDecoderBlock(inChannels: preSplitChannels, outChannels: preSplitChannels, timeStride: 1, freqStride: 1)

        var builtBlocks: [SpectroStreamDecoderBlock] = []
        var inCh = outCh
        for (idx, pair) in config.ratios.reversed().enumerated() {
            let mult = config.mults.reversed()[idx]
            outCh = max(1, outCh / max(1, mult))
            let targetBlock = numBlocks - 2 - idx
            let blockOut = (splits > 1 && recombo == targetBlock) ? outCh * splits : outCh
            builtBlocks.append(SpectroStreamDecoderBlock(inChannels: inCh, outChannels: blockOut, timeStride: pair[0], freqStride: pair[1]))
            inCh = outCh
        }
        self._blocks.wrappedValue = builtBlocks
        let stftChannels = SpectroStreamPadding.complexChannelCount(config.channels)
        let finalOutCh = max(1, stftChannels / splits)
        self._outputConvLast.wrappedValue = Conv2d(
            inputChannels: inCh,
            outputChannels: finalOutCh,
            kernelSize: IntOrPair((7, 7)),
            stride: IntOrPair((1, 1)),
            padding: IntOrPair((0, 0)),
            bias: true
        )
        super.init()
    }

    func callAsFunction(_ latents: MLXArray) -> MLXArray {
        let b = latents.dim(0), t = latents.dim(1), d = latents.dim(2)
        let x4 = latents.reshaped(b, t, 1, d)
        let main = inputConvFirst(x4)
        let sc = inputShortcutB2(elu(inputShortcutB1(x4)))
        var h = inputResidual((main + sc).reshaped(b, t, inputBins, initialChannels))
        let numBlocks = blocks.count + 1
        var didSplit = channelSplits > 1 && recomboBlock == numBlocks - 1
        if didSplit { h = splitChannels(h, batchSize: b) }
        for (idx, block) in blocks.enumerated() {
            h = block(h)
            let targetBlock = numBlocks - 2 - idx
            if !didSplit && channelSplits > 1 && recomboBlock == targetBlock {
                h = splitChannels(h, batchSize: b)
                didSplit = true
            }
        }
        let out = outputConvLast(SpectroStreamPadding.pad2D(elu(h), kT: 7, kF: 7, sT: 1, sF: 1))
        if didSplit {
            let ot = out.dim(1), of = out.dim(2), oc = out.dim(3)
            return out.reshaped(channelSplits, b, ot, of, oc)
                .transposed(1, 2, 3, 0, 4)
                .reshaped(b, ot, of, channelSplits * oc)
        }
        return out
    }

    private func splitChannels(_ x: MLXArray, batchSize: Int) -> MLXArray {
        let t = x.dim(1), f = x.dim(2), ch = x.dim(3)
        let perGroup = ch / channelSplits
        return x.reshaped(batchSize, t, f, channelSplits, perGroup)
            .transposed(3, 0, 1, 2, 4)
            .reshaped(batchSize * channelSplits, t, f, perGroup)
    }
}

final class MagentaRealtime3SpectroStream: Module {
    private struct WindowHolder {
        let array: MLXArray
    }

    let config: MagentaRealtime3AudioConfig
    private let windowHolder: WindowHolder
    var stftWindow: MLXArray { windowHolder.array }

    @ParameterInfo(key: "quantizer") var quantizer: MLXArray
    @ModuleInfo(key: "encoder") var encoder: SpectroStreamEncoderNet
    @ModuleInfo(key: "decoder") var decoder: SpectroStreamDecoderNet

    init(_ config: MagentaRealtime3AudioConfig) {
        self.config = config
        self.windowHolder = WindowHolder(array: Self.hannWindow(length: config.stftFrameLength))
        self._quantizer.wrappedValue = MLXRandom.normal([
            config.codecNumQuantizers,
            config.codecCodebookSize,
            config.codecEmbeddingDim,
        ]) * Float(0.02)
        self._encoder.wrappedValue = SpectroStreamEncoderNet(config)
        self._decoder.wrappedValue = SpectroStreamDecoderNet(config)
        super.init()
    }

    func encodeCodes(fromLatents latents: MLXArray, numQuantizers: Int) -> MLXArray {
        let qCount = max(1, min(numQuantizers, config.codecNumQuantizers))
        var residual = latents.asType(.float32)
        let qTable = quantizer.asType(.float32)
        var codes: [MLXArray] = []
        codes.reserveCapacity(qCount)
        for q in 0 ..< qCount {
            let cb = qTable[q]
            let rSq = (residual * residual).sum(axis: -1, keepDims: true)
            let cSq = (cb * cb).sum(axis: -1).reshaped(1, 1, config.codecCodebookSize)
            let dist = rSq - Float(2.0) * matmul(residual, cb.T) + cSq
            let idx = argMin(dist, axis: -1).asType(.int32)
            codes.append(idx)
            residual = residual - cb[idx]
        }
        return stacked(codes, axis: -1)
    }

    func decodeLatents(fromCodes codes: MLXArray) -> MLXArray {
        let qCount = min(codes.dim(-1), config.codecNumQuantizers)
        let qTable = quantizer.asType(.float32)
        var sum = MLXArray.zeros([codes.dim(0), codes.dim(1), config.codecEmbeddingDim], dtype: .float32)
        let maxIdx = Int32(config.codecCodebookSize - 1)
        for q in 0 ..< qCount {
            let clamped = clip(codes[0..., 0..., q].asType(.int32), min: Int32(0), max: maxIdx)
            sum = sum + qTable[q][clamped]
        }
        return sum
    }

    func encodeAudio(_ waveform: MLXArray, numQuantizers: Int) -> MLXArray {
        let spec = stft(waveform.asType(.float32))
        let latents = encoder(spec)
        return encodeCodes(fromLatents: latents, numQuantizers: numQuantizers)
    }

    func decodeCodes(_ codes: MLXArray) -> MLXArray {
        let latents = decodeLatents(fromCodes: codes)
        let spec = decoder(latents)
        return inverseSTFT(spec)
    }

    private func stft(_ waveform: MLXArray) -> MLXArray {
        let b = waveform.dim(0), totalSamples = waveform.dim(1), ch = waveform.dim(2)
        let step = config.stftFrameStep
        let winLen = config.stftFrameLength
        let padLeft = max(0, winLen - step)
        let paddedWave = padded(waveform, widths: [IntOrPair((0, 0)), IntOrPair((padLeft, 0)), IntOrPair((0, 0))])
        let numSteps = max(1, totalSamples / step)
        let nFFT = config.stftFFTLength
        let bins = config.numFreqBins
        var stepSlices: [MLXArray] = []
        stepSlices.reserveCapacity(numSteps)
        for s in 0 ..< numSteps {
            let start = s * step
            let frame = paddedWave[0..., start ..< (start + winLen), 0...]
            let windowed = frame * stftWindow.reshaped(1, winLen, 1)
            let paddedFFT = winLen < nFFT
                ? padded(windowed, widths: [IntOrPair((0, 0)), IntOrPair((0, nFFT - winLen)), IntOrPair((0, 0))])
                : windowed
            let flat = paddedFFT.transposed(0, 2, 1).reshaped(b * ch, nFFT)
            let spec = MLXFFT.rfft(flat, n: nFFT, axis: -1)[0..., 0 ..< bins]
            let ri = stacked([spec.realPart(), spec.imaginaryPart()], axis: -1)
                .reshaped(b, ch, bins, 2)
                .transposed(0, 2, 1, 3)
                .reshaped(b, 1, bins, ch * 2)
            stepSlices.append(ri)
        }
        return concatenated(stepSlices, axis: 1)
    }

    private func inverseSTFT(_ spec: MLXArray) -> MLXArray {
        let b = spec.dim(0), steps = spec.dim(1), bins = spec.dim(2), ch2 = spec.dim(3)
        let ch = max(1, ch2 / 2)
        let nFFT = config.stftFFTLength
        let winLen = config.stftFrameLength
        let step = config.stftFrameStep
        let fullBins = nFFT / 2 + 1
        let ri = spec.asType(.float32).reshaped(b, steps, bins, ch, 2)
        let real = ri[0..., 0..., 0..., 0..., 0]
        let imag = ri[0..., 0..., 0..., 0..., 1]
        var complexSpec = real.asType(.complex64) + MLXArray(real: 0, imaginary: 1) * imag.asType(.complex64)
        if bins < fullBins {
            let padBins = fullBins - bins
            complexSpec = padded(complexSpec, widths: [IntOrPair((0, 0)), IntOrPair((0, 0)), IntOrPair((0, padBins)), IntOrPair((0, 0))])
        }
        let flat = complexSpec.transposed(0, 1, 3, 2).reshaped(b * steps * ch, fullBins)
        let timeFrames = MLXFFT.irfft(flat, n: nFFT, axis: -1)[0..., 0 ..< winLen]
            .reshaped(b, steps, ch, winLen)
            .transposed(0, 1, 3, 2)
        let win = stftWindow.reshaped(1, 1, winLen, 1)
        let windowed = timeFrames * win
        let winSq = broadcast((win * win).reshaped(1, winLen), to: [steps, winLen])
        let outLen = (steps - 1) * step + winLen
        let frameStarts = MLXArray(Int32(0) ..< Int32(steps)).expandedDimensions(axis: 1) * Int32(step)
        let sampleOffsets = MLXArray(Int32(0) ..< Int32(winLen)).expandedDimensions(axis: 0)
        let idx1D = (frameStarts + sampleOffsets).reshaped(-1)
        let denom = MLXArray.zeros([outLen], dtype: .float32).at[idx1D].add(winSq.reshaped(-1))
        let safeDenom = maximum(denom, MLXArray(Float(1e-4))).reshaped(1, outLen, 1)
        var outBatches: [MLXArray] = []
        outBatches.reserveCapacity(b)
        for batchIdx in 0 ..< b {
            var chOutputs: [MLXArray] = []
            chOutputs.reserveCapacity(ch)
            for cIdx in 0 ..< ch {
                let vals = windowed[batchIdx, 0..., 0..., cIdx].reshaped(-1)
                let num = MLXArray.zeros([outLen], dtype: .float32).at[idx1D].add(vals)
                chOutputs.append(num)
            }
            outBatches.append(stacked(chOutputs, axis: -1))
        }
        let acc = stacked(outBatches, axis: 0) / safeDenom
        let trim = max(0, winLen - step)
        let targetLen = steps * step
        return clip(acc[0..., trim ..< min(outLen, trim + targetLen), 0...], min: Float(-1.0), max: Float(1.0))
    }

    private static func hannWindow(length: Int) -> MLXArray {
        let n = max(1, length)
        let values = (0 ..< n).map { idx -> Float in
            Float(0.5 * (1.0 - Foundation.cos(2.0 * Double.pi * Double(idx) / Double(n))))
        }
        return MLXArray(values)
    }
}
