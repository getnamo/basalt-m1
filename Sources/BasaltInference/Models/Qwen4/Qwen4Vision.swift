import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

package final class Qwen4VisionPatchEmbed: Module {
    let inChannels: Int
    let temporalPatchSize: Int
    let patchSize: Int
    let embedDim: Int

    @ModuleInfo(key: "proj") var proj: Conv3d

    package init(_ config: Qwen4VisionConfiguration) {
        self.inChannels = config.inChannels
        self.temporalPatchSize = config.temporalPatchSize
        self.patchSize = config.patchSize
        self.embedDim = config.hiddenSize
        self._proj.wrappedValue = Conv3d(
            inputChannels: inChannels,
            outputChannels: embedDim,
            kernelSize: [temporalPatchSize, patchSize, patchSize],
            stride: [temporalPatchSize, patchSize, patchSize],
            padding: 0,
            bias: true
        )
        super.init()
    }

    package func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        let x: MLXArray
        if hiddenStates.ndim == 2 {
            x = hiddenStates
                .reshaped(-1, inChannels, temporalPatchSize, patchSize, patchSize)
                .transposed(0, 2, 3, 4, 1)
        } else if hiddenStates.ndim == 5 && hiddenStates.dim(1) == inChannels && hiddenStates.dim(4) != inChannels {
            x = hiddenStates.transposed(0, 2, 3, 4, 1)
        } else {
            x = hiddenStates
        }
        return proj(x.asType(proj.weight.dtype)).reshaped(-1, embedDim)
    }
}

package final class Qwen4VisionMLP: Module, UnaryLayer {
    @ModuleInfo(key: "linear_fc1") var linearFC1: Linear
    @ModuleInfo(key: "linear_fc2") var linearFC2: Linear

    package init(_ config: Qwen4VisionConfiguration) {
        self._linearFC1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: true)
        self._linearFC2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: true)
        super.init()
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        linearFC2(geluFastApproximate(linearFC1(x)))
    }
}

package final class Qwen4VisionAttention: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "qkv") var qkv: Linear
    @ModuleInfo(key: "proj") var proj: Linear

    package init(_ config: Qwen4VisionConfiguration) {
        self.numHeads = config.numHeads
        self.headDim = config.hiddenSize / config.numHeads
        self.scale = pow(Float(headDim), -0.5)
        self._qkv.wrappedValue = Linear(config.hiddenSize, config.hiddenSize * 3, bias: true)
        self._proj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        super.init()
    }

    package func callAsFunction(
        _ hiddenStates: MLXArray,
        cuSeqlens: [Int],
        cos: MLXArray,
        sin: MLXArray
    ) -> MLXArray {
        let seqLen = hiddenStates.dim(0)
        let qkvOut = qkv(hiddenStates).reshaped(seqLen, 3, numHeads, headDim)
        let q = qkvOut[0..., 0, 0..., 0...]
        let k = qkvOut[0..., 1, 0..., 0...]
        let v = qkvOut[0..., 2, 0..., 0...]

        let cosExp = cos.expandedDimensions(axis: 1).asType(.float32)
        let sinExp = sin.expandedDimensions(axis: 1).asType(.float32)
        let qRot = ((q.asType(.float32) * cosExp) + (Qwen4RotaryEmbedding.rotateHalf(q).asType(.float32) * sinExp)).asType(q.dtype)
        let kRot = ((k.asType(.float32) * cosExp) + (Qwen4RotaryEmbedding.rotateHalf(k).asType(.float32) * sinExp)).asType(k.dtype)

        let qBatched = qRot.transposed(1, 0, 2).expandedDimensions(axis: 0)
        let kBatched = kRot.transposed(1, 0, 2).expandedDimensions(axis: 0)
        let vBatched = v.transposed(1, 0, 2).expandedDimensions(axis: 0)

        var chunks: [MLXArray] = []
        chunks.reserveCapacity(max(1, cuSeqlens.count - 1))
        for i in 0 ..< max(0, cuSeqlens.count - 1) {
            let start = cuSeqlens[i]
            let end = cuSeqlens[i + 1]
            let attn = MLXFast.scaledDotProductAttention(
                queries: qBatched[0..., 0..., start ..< end, 0...],
                keys: kBatched[0..., 0..., start ..< end, 0...],
                values: vBatched[0..., 0..., start ..< end, 0...],
                scale: scale,
                mask: .none
            )
            chunks.append(attn)
        }
        let merged = chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: 2)
        let out = merged.squeezed(axis: 0).transposed(1, 0, 2).reshaped(seqLen, numHeads * headDim)
        return proj(out)
    }
}

package final class Qwen4VisionBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "attn") var attn: Qwen4VisionAttention
    @ModuleInfo(key: "mlp") var mlp: Qwen4VisionMLP

    package init(_ config: Qwen4VisionConfiguration) {
        self._norm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: 1e-6)
        self._norm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: 1e-6)
        self._attn.wrappedValue = Qwen4VisionAttention(config)
        self._mlp.wrappedValue = Qwen4VisionMLP(config)
        super.init()
    }

    package func callAsFunction(
        _ hiddenStates: MLXArray,
        cuSeqlens: [Int],
        cos: MLXArray,
        sin: MLXArray
    ) -> MLXArray {
        let afterAttn = hiddenStates + attn(norm1(hiddenStates), cuSeqlens: cuSeqlens, cos: cos, sin: sin)
        return afterAttn + mlp(norm2(afterAttn))
    }
}

package final class Qwen4VisionPatchMerger: Module {
    let mergedHiddenSize: Int

    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "linear_fc1") var linearFC1: Linear
    @ModuleInfo(key: "linear_fc2") var linearFC2: Linear

    package init(_ config: Qwen4VisionConfiguration) {
        self.mergedHiddenSize = config.hiddenSize * config.spatialMergeSize * config.spatialMergeSize
        self._norm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: 1e-6)
        self._linearFC1.wrappedValue = Linear(mergedHiddenSize, mergedHiddenSize, bias: true)
        self._linearFC2.wrappedValue = Linear(mergedHiddenSize, config.outHiddenSize, bias: true)
        super.init()
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let reshaped = norm(x).reshaped(-1, mergedHiddenSize)
        return linearFC2(MLXNN.gelu(linearFC1(reshaped)))
    }
}

public final class Qwen4VisionModel: Module {
    let config: Qwen4VisionConfiguration
    private let numGridPerSide: Int
    private let spatialDim: Int

    @ModuleInfo(key: "patch_embed") var patchEmbed: Qwen4VisionPatchEmbed
    @ModuleInfo(key: "pos_embed") var posEmbed: Embedding
    @ModuleInfo(key: "blocks") var blocks: [Qwen4VisionBlock]
    @ModuleInfo(key: "merger") var merger: Qwen4VisionPatchMerger

    public init(_ config: Qwen4VisionConfiguration) {
        self.config = config
        self.numGridPerSide = max(1, Int(Double(config.numPositionEmbeddings).squareRoot().rounded()))
        self.spatialDim = (config.hiddenSize / config.numHeads) / 2
        self._patchEmbed.wrappedValue = Qwen4VisionPatchEmbed(config)
        self._posEmbed.wrappedValue = Embedding(
            embeddingCount: config.numPositionEmbeddings,
            dimensions: config.hiddenSize
        )
        self._blocks.wrappedValue = (0 ..< config.depth).map { _ in Qwen4VisionBlock(config) }
        self._merger.wrappedValue = Qwen4VisionPatchMerger(config)
        super.init()
    }

    public func callAsFunction(_ hiddenStates: MLXArray, gridTHW: [THW]) -> (lastHiddenState: MLXArray, poolerOutput: MLXArray) {
        let patched = patchEmbed(hiddenStates)
        let posAdded = patched + interpolatedPosEmbeds(gridTHW, dtype: patched.dtype)
        let posIds = visionPositionIds(gridTHW)
        let (cos, sin) = axialRoPE(posIds)
        let cuSeqlens = computeCuSeqlens(gridTHW)

        var hidden = posAdded
        for block in blocks {
            hidden = block(hidden, cuSeqlens: cuSeqlens, cos: cos, sin: sin)
        }
        return (hidden, merger(hidden))
    }

    private func axialRoPE(_ posIds: MLXArray) -> (MLXArray, MLXArray) {
        let exponent = MLXArray(stride(from: 0, to: spatialDim, by: 2)).asType(.float32) / Float(spatialDim)
        let invFreq = 1.0 / pow(MLXArray(config.ropeTheta), exponent)
        let freqs = posIds.asType(.float32).expandedDimensions(axis: -1) * invFreq
        let flat = freqs.reshaped(freqs.dim(0), -1)
        let full = concatenated([flat, flat], axis: -1)
        return (MLX.cos(full), MLX.sin(full))
    }

    private func computeCuSeqlens(_ gridTHW: [THW]) -> [Int] {
        var result = [0]
        for frame in gridTHW {
            let count = frame.h * frame.w
            for _ in 0 ..< frame.t {
                result.append(result[result.count - 1] + count)
            }
        }
        return result
    }

    private func visionPositionIds(_ gridTHW: [THW]) -> MLXArray {
        let merge = config.spatialMergeSize
        var values: [Int32] = []
        values.reserveCapacity(gridTHW.reduce(0) { $0 + $1.product } * 2)
        for frame in gridTHW {
            let mhCount = frame.h / merge
            let mwCount = frame.w / merge
            var frameCoords: [Int32] = []
            frameCoords.reserveCapacity(frame.h * frame.w * 2)
            for mh in 0 ..< mhCount {
                for mw in 0 ..< mwCount {
                    for sh in 0 ..< merge {
                        for sw in 0 ..< merge {
                            frameCoords.append(Int32(mh * merge + sh))
                            frameCoords.append(Int32(mw * merge + sw))
                        }
                    }
                }
            }
            for _ in 0 ..< frame.t {
                values.append(contentsOf: frameCoords)
            }
        }
        return MLXArray(values, [values.count / 2, 2])
    }

    private func interpolatedPosEmbeds(_ gridTHW: [THW], dtype: DType) -> MLXArray {
        let total = gridTHW.reduce(0) { $0 + $1.product }
        var indices = [Int32](repeating: 0, count: 4 * total)
        var weights = [Float](repeating: 0, count: 4 * total)
        var cursor = 0
        for frame in gridTHW {
            appendFramePosEmbeds(frame, total: total, cursor: &cursor, indices: &indices, weights: &weights)
        }
        let table = posEmbed(MLXArray(indices, [4, total])).asType(.float32)
        let w = MLXArray(weights, [4, total]).expandedDimensions(axis: -1)
        return (table * w).sum(axis: 0).asType(dtype)
    }

    private func appendFramePosEmbeds(
        _ frame: THW,
        total: Int,
        cursor: inout Int,
        indices: inout [Int32],
        weights: inout [Float]
    ) {
        let side = numGridPerSide
        let merge = config.spatialMergeSize
        let hAxis = alignCornersAxis(count: frame.h, side: side)
        let wAxis = alignCornersAxis(count: frame.w, side: side)
        let mhCount = frame.h / merge
        let mwCount = frame.w / merge
        for _ in 0 ..< frame.t {
            for idx in 0 ..< (mhCount * mwCount * merge * merge) {
                let block = idx / (merge * merge)
                let rem = idx % (merge * merge)
                let y = (block / mwCount) * merge + (rem / merge)
                let x = (block % mwCount) * merge + (rem % merge)
                let (h0, h1, dh) = hAxis[y]
                let (w0, w1, dw) = wAxis[x]
                let corners = [
                    (h0 * side + w0, (1 - dh) * (1 - dw)),
                    (h0 * side + w1, (1 - dh) * dw),
                    (h1 * side + w0, dh * (1 - dw)),
                    (h1 * side + w1, dh * dw),
                ]
                for (cIdx, corner) in corners.enumerated() {
                    indices[cIdx * total + cursor] = Int32(corner.0)
                    weights[cIdx * total + cursor] = corner.1
                }
                cursor += 1
            }
        }
    }

    private func alignCornersAxis(count: Int, side: Int) -> [(Int, Int, Float)] {
        (0 ..< count).map { i in
            let g: Float = count > 1 ? Float(i) * Float(side - 1) / Float(count - 1) : 0
            let low = min(max(Int(g.rounded(.down)), 0), side - 1)
            let high = min(low + 1, side - 1)
            return (low, high, g - Float(low))
        }
    }
}

public final class Qwen4MultimodalInnerModel: Module {
    @ModuleInfo(key: "visual") public var visual: Qwen4VisionModel
    @ModuleInfo(key: "language_model") public var languageModel: Qwen4TextModel

    public init(_ config: Qwen4Configuration) {
        self._visual.wrappedValue = Qwen4VisionModel(config.visionConfig ?? Qwen4VisionConfiguration())
        self._languageModel.wrappedValue = Qwen4TextModel(config)
        super.init()
    }
}

public final class Qwen4VLModel: Module, VLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel {
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: Qwen4Configuration

    @ModuleInfo(key: "model") public var model: Qwen4MultimodalInnerModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: Qwen4Configuration) {
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = (0 ..< config.numHiddenLayers).map { index in
            config.isLinearLayer(index) ? config.linearNumValueHeads : config.numKeyValueHeads
        }
        self._model.wrappedValue = Qwen4MultimodalInnerModel(config)
        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        }
        super.init()
    }

    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(Qwen4Configuration.self, from: data).validated()
        self.init(config)
    }

    public var loraLayers: [Module] { model.languageModel.layers }

    public func newCache(parameters _: GenerateParameters?) throws -> [any KVCache] {
        model.languageModel.layers.map { layer in
            if layer.isLinear {
                return MambaCache()
            }
            return Qwen4QSACache(compressRatio: configuration.indexerCompressRatio)
        }
    }

    public func prepare(
        _ input: LMInput,
        cache: [any KVCache],
        state _: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let tokens = input.text.tokens.ndim == 1 ? input.text.tokens.expandedDimensions(axis: 0) : input.text.tokens
        let embeds = try mergedEmbeddings(inputIds: tokens, pixelValues: input.image?.pixels, frames: input.image?.frames ?? [])
        let totalPositions = embeds.dim(1)
        let processed = try prefill.forEachChunk(total: totalPositions) { range in
            _ = model.languageModel(inputsEmbeds: embeds[0..., range, 0...], cache: cache, probe: currentBasaltForwardProbe)
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }
        let logits = projectLogits(model.languageModel(inputsEmbeds: embeds[0..., processed..., 0...], cache: cache, probe: currentBasaltForwardProbe))
        prefill.progress?(totalPositions, totalPositions)
        return .logits(LMOutput(logits: logits))
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        projectLogits(model.languageModel(inputs, cache: cache, probe: probe ?? currentBasaltForwardProbe))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = Qwen4Checkpoint.sanitizeMultimodal(weights, config: configuration)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }

    private func projectLogits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.languageModel.embedTokens.asLinear(hidden)
    }

    private func mergedEmbeddings(inputIds: MLXArray, pixelValues: MLXArray?, frames: [THW]) throws -> MLXArray {
        let embeds = model.languageModel.embedTokens(inputIds)
        guard let pixelValues else { return embeds }
        let visionOut = model.visual(pixelValues, gridTHW: frames).poolerOutput.asType(embeds.dtype)
        let flatIds = inputIds.asArray(Int.self)
        let positions = flatIds.enumerated().compactMap { index, tokenId in
            (tokenId == configuration.imageTokenId || tokenId == configuration.videoTokenId) ? Int32(index) : nil
        }
        guard positions.count == visionOut.dim(0) else {
            throw VLMError.processing("Qwen4 image tokens (\(positions.count)) != vision features (\(visionOut.dim(0)))")
        }
        guard !positions.isEmpty else { return embeds }
        embeds[0..., MLXArray(positions), 0...] = visionOut.expandedDimensions(axis: 0)
        return embeds
    }
}
