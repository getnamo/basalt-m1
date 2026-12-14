import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public struct Flux3ForwardRequest {
    public struct Conditioning {
        public let targetTimestep: MLXArray?
        public let hiddenStates: MLXArray?
        public let ids: MLXArray?

        public init(targetTimestep: MLXArray? = nil, hiddenStates: MLXArray? = nil, ids: MLXArray? = nil) {
            self.targetTimestep = targetTimestep
            self.hiddenStates = hiddenStates
            self.ids = ids
        }
    }

    public let hiddenStates: MLXArray
    public let imgIDs: MLXArray
    public let encoderHiddenStates: MLXArray
    public let txtIDs: MLXArray
    public let timestep: MLXArray
    public let conditioning: Conditioning

    public var targetTimestep: MLXArray? { conditioning.targetTimestep }
    public var condHiddenStates: MLXArray? { conditioning.hiddenStates }
    public var condIDs: MLXArray? { conditioning.ids }

    public init(
        hiddenStates: MLXArray,
        imgIDs: MLXArray,
        encoderHiddenStates: MLXArray,
        txtIDs: MLXArray,
        timestep: MLXArray,
        conditioning: Conditioning = Conditioning()
    ) {
        self.hiddenStates = hiddenStates
        self.imgIDs = imgIDs
        self.encoderHiddenStates = encoderHiddenStates
        self.txtIDs = txtIDs
        self.timestep = timestep
        self.conditioning = conditioning
    }
}

public final class Flux3KleinModel: Module, LLMModel, KVCacheDimensionProvider {
    public static let modelType = Flux3KleinConfiguration.modelType
    public static let supportedModelTypes = Flux3KleinConfiguration.supportedModelTypes

    public let configuration: Flux3KleinConfiguration
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "timestep_embedder") var timestepEmbedder: Flux3TimestepEmbedder
    @ModuleInfo(key: "target_timestep_embedder") var targetTimestepEmbedder: Flux3TimestepEmbedder?
    @ModuleInfo(key: "early_stream_modulations") var earlyStreamModulations: Flux3ModulationModes
    @ModuleInfo(key: "single_stream_modulations") var singleStreamModulations: Flux3ModulationModes
    @ModuleInfo(key: "x_embedders") var xEmbedders: Flux3XEmbedders
    @ModuleInfo(key: "context_embedder") var contextEmbedder: Linear
    @ModuleInfo(key: "mode_blocks") var modeBlocks: Flux3ModeBlocks
    @ModuleInfo(key: "txt_mode_blocks") var txtModeBlocks: [Flux3Block]
    @ModuleInfo(key: "single_transformer_blocks") var singleTransformerBlocks: [Flux3Block]
    @ModuleInfo(key: "norm_out") var normOut: Flux3NormOut
    @ModuleInfo(key: "proj_out") var projOut: Linear

    public init(_ configuration: Flux3KleinConfiguration) {
        self.configuration = configuration
        self.vocabularySize = configuration.vocabSize
        let totalBlocks = configuration.numLayers + configuration.numSingleLayers
        self.kvHeads = Array(repeating: configuration.numAttentionHeads, count: totalBlocks)
        let d = configuration.innerDim
        self._timestepEmbedder.wrappedValue = Flux3TimestepEmbedder(
            inChannels: configuration.timestepChannels, embeddingDim: d
        )
        self._targetTimestepEmbedder.wrappedValue = configuration.flowMap
            ? Flux3TimestepEmbedder(inChannels: configuration.timestepChannels, embeddingDim: d)
            : nil
        self._earlyStreamModulations.wrappedValue = Flux3ModulationModes(dim: d)
        self._singleStreamModulations.wrappedValue = Flux3ModulationModes(dim: d)
        self._xEmbedders.wrappedValue = Flux3XEmbedders(
            inChannels: configuration.inChannels,
            condInChannels: configuration.condInChannels,
            innerDim: d
        )
        self._contextEmbedder.wrappedValue = Linear(configuration.jointAttentionDim, d, bias: false)
        self._modeBlocks.wrappedValue = Flux3ModeBlocks(
            count: configuration.numLayers,
            dim: d,
            heads: configuration.numAttentionHeads,
            headDim: configuration.attentionHeadDim,
            mlpRatio: configuration.mlpRatio
        )
        self._txtModeBlocks.wrappedValue = (0 ..< configuration.numLayers).map { _ in
            Flux3Block(
                dim: d,
                heads: configuration.numAttentionHeads,
                headDim: configuration.attentionHeadDim,
                mlpRatio: configuration.mlpRatio
            )
        }
        self._singleTransformerBlocks.wrappedValue = (0 ..< configuration.numSingleLayers).map { _ in
            Flux3Block(
                dim: d,
                heads: configuration.numAttentionHeads,
                headDim: configuration.attentionHeadDim,
                mlpRatio: configuration.mlpRatio
            )
        }
        self._normOut.wrappedValue = Flux3NormOut(dim: d)
        self._projOut.wrappedValue = Linear(d, configuration.inChannels, bias: false)
        super.init()
        train(false)
    }

    public convenience init(configurationData data: Data) throws {
        let decoded = try JSONDecoder.json5().decode(Flux3KleinConfiguration.self, from: data).validated()
        self.init(decoded)
    }

    public var loraLayers: [Module] {
        modeBlocks.image + modeBlocks.imageCond + txtModeBlocks + singleTransformerBlocks
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        []
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let modelDType = projOut.weight.dtype
        let batch = inputs.ndim >= 2 ? inputs.dim(0) : 1
        let seqLen = inputs.ndim >= 2 ? inputs.dim(1) : inputs.dim(0)
        let latents: MLXArray
        if inputs.ndim == 3, inputs.dim(-1) == configuration.inChannels, inputs.dtype.isFloatingPoint {
            latents = inputs.asType(modelDType)
        } else {
            let ids = (inputs.ndim == 1 ? inputs.expandedDimensions(axis: 0) : inputs).asType(.float32)
            let norm = (ids / Float(max(1, configuration.vocabSize))).expandedDimensions(axis: -1)
            latents = broadcast(norm, to: [batch, seqLen, configuration.inChannels]).asType(modelDType)
        }
        let imgIDs = Flux3PosEmbed.buildImageIDs(height: 1, width: seqLen, streamIndex: 0)
        let txtIDs = Flux3PosEmbed.buildTextIDs(length: 1)
        let txt = MLXArray.zeros([batch, 1, configuration.jointAttentionDim], dtype: modelDType)
        let t = MLXArray.ones([batch], dtype: .float32)
        let targetT = configuration.flowMap ? MLXArray.zeros([batch], dtype: .float32) : nil
        let vel = predictVelocity(
            Flux3ForwardRequest(
                hiddenStates: latents,
                imgIDs: imgIDs,
                encoderHiddenStates: txt,
                txtIDs: txtIDs,
                timestep: t,
                conditioning: .init(targetTimestep: targetT)
            )
        )
        return vel.asType(.float32)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let sanitized = Flux3KleinSanitizer.sanitizeTransformerWeights(weights, config: configuration)
        let expected = Dictionary(parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var filtered: [String: MLXArray] = [:]
        filtered.reserveCapacity(sanitized.count)
        for (key, value) in sanitized where expected[key] != nil {
            filtered[key] = value
        }
        return filtered
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try Flux3KleinModel(configurationData: data)
            }
        }
    }
}

extension Flux3KleinModel {
    private struct ConditioningVectors {
        let imageVec: MLXArray
        let earlyImage: (shift: MLXArray, scale: MLXArray, gate: MLXArray)
        let earlyCond: (shift: MLXArray, scale: MLXArray, gate: MLXArray)?
        let earlyTxt: (shift: MLXArray, scale: MLXArray, gate: MLXArray)
        let singleImage: (shift: MLXArray, scale: MLXArray, gate: MLXArray)
        let singleCond: (shift: MLXArray, scale: MLXArray, gate: MLXArray)?
        let singleTxt: (shift: MLXArray, scale: MLXArray, gate: MLXArray)
    }

    private struct StreamBundle {
        let tokens: MLXArray
        let ids: MLXArray
        let mod: (shift: MLXArray, scale: MLXArray, gate: MLXArray)
    }

    public func predictVelocity(_ req: Flux3ForwardRequest) -> MLXArray {
        let streamDType = xEmbedders.image.weight.dtype
        let numImage = req.hiddenStates.dim(1)
        let hasCond = (req.condHiddenStates?.dim(1) ?? 0) > 0
        let conds = buildConditioningVectors(timestep: req.timestep, targetTimestep: req.targetTimestep, hasCond: hasCond)
        var imgStream = xEmbedders.image(req.hiddenStates.asType(streamDType))
        var condStream = hasCond ? req.condHiddenStates.map { xEmbedders.imageCond($0.asType(streamDType)) } : nil
        var txtStream = contextEmbedder(req.encoderHiddenStates.asType(streamDType))
        let imgRoPE = Flux3PosEmbed.frequencies(ids: req.imgIDs, axesDims: configuration.axesDimsRope, theta: configuration.ropeTheta)
        let txtRoPE = Flux3PosEmbed.frequencies(ids: req.txtIDs, axesDims: configuration.axesDimsRope, theta: configuration.ropeTheta)
        let condRoPE = condStream != nil
            ? req.condIDs.map { Flux3PosEmbed.frequencies(ids: $0, axesDims: configuration.axesDimsRope, theta: configuration.ropeTheta) }
            : nil
        for idx in 0 ..< configuration.numLayers {
            let eImg = conds.earlyImage
            imgStream = modeBlocks.image[idx](imgStream, cos: imgRoPE.cos, sin: imgRoPE.sin, shift: eImg.shift, scale: eImg.scale, gate: eImg.gate)
            if let curCond = condStream, let cRoPE = condRoPE, let eCond = conds.earlyCond {
                condStream = modeBlocks.imageCond[idx](curCond, cos: cRoPE.cos, sin: cRoPE.sin, shift: eCond.shift, scale: eCond.scale, gate: eCond.gate)
            }
            let eTxt = conds.earlyTxt
            txtStream = txtModeBlocks[idx](txtStream, cos: txtRoPE.cos, sin: txtRoPE.sin, shift: eTxt.shift, scale: eTxt.scale, gate: eTxt.gate)
        }
        let condBundle: StreamBundle? = if let cTok = condStream, let cIDs = req.condIDs, let cMod = conds.singleCond, cTok.dim(1) > 0 {
            StreamBundle(tokens: cTok, ids: cIDs, mod: cMod)
        } else {
            nil
        }
        let merged = mergeStreams(
            image: StreamBundle(tokens: imgStream, ids: req.imgIDs, mod: conds.singleImage),
            cond: condBundle,
            txt: StreamBundle(tokens: txtStream, ids: req.txtIDs, mod: conds.singleTxt)
        )
        let singleRoPE = Flux3PosEmbed.frequencies(ids: merged.ids, axesDims: configuration.axesDimsRope, theta: configuration.ropeTheta)
        var x = merged.tokens
        for block in singleTransformerBlocks {
            x = block(x, cos: singleRoPE.cos, sin: singleRoPE.sin, shift: merged.shift, scale: merged.scale, gate: merged.gate)
        }
        let imgOut = normOut(x[0..., ..<numImage, 0...], conditioning: conds.imageVec)
        return projOut(imgOut)
    }

    private func buildConditioningVectors(
        timestep: MLXArray,
        targetTimestep: MLXArray?,
        hasCond: Bool
    ) -> ConditioningVectors {
        var imgVec = timestepEmbedder(timestep)
        var ctxVec = timestepEmbedder(MLXArray.zeros(like: timestep))
        if configuration.flowMap, let targetEmbed = targetTimestepEmbedder {
            let tTarget = targetTimestep ?? MLXArray.zeros(like: timestep)
            let targetVec = targetEmbed(tTarget)
            imgVec = imgVec + targetVec
            ctxVec = ctxVec + targetVec
        }
        return ConditioningVectors(
            imageVec: imgVec,
            earlyImage: earlyStreamModulations.image(imgVec),
            earlyCond: hasCond ? earlyStreamModulations.imageCond(ctxVec) : nil,
            earlyTxt: earlyStreamModulations.txt(ctxVec),
            singleImage: singleStreamModulations.image(imgVec),
            singleCond: hasCond ? singleStreamModulations.imageCond(ctxVec) : nil,
            singleTxt: singleStreamModulations.txt(ctxVec)
        )
    }

    private func mergeStreams(
        image: StreamBundle,
        cond: StreamBundle?,
        txt: StreamBundle
    ) -> (tokens: MLXArray, ids: MLXArray, shift: MLXArray, scale: MLXArray, gate: MLXArray) {
        let bundles = [image, cond, txt].compactMap { $0 }
        let batch = image.tokens.dim(0)
        let dim = image.tokens.dim(2)
        let tokens = concatenated(bundles.map(\.tokens), axis: 1)
        let ids = concatenated(bundles.map(\.ids), axis: 0)
        let shift = concatenated(bundles.map { broadcast($0.mod.shift, to: [batch, $0.tokens.dim(1), dim]) }, axis: 1)
        let scale = concatenated(bundles.map { broadcast($0.mod.scale, to: [batch, $0.tokens.dim(1), dim]) }, axis: 1)
        let gate = concatenated(bundles.map { broadcast($0.mod.gate, to: [batch, $0.tokens.dim(1), dim]) }, axis: 1)
        return (tokens: tokens, ids: ids, shift: shift, scale: scale, gate: gate)
    }

    public static func packLatents(_ nhwc: MLXArray) -> MLXArray {
        let b = nhwc.dim(0)
        let h = nhwc.dim(1)
        let w = nhwc.dim(2)
        let c = nhwc.dim(3)
        let ph = h / 2
        let pw = w / 2
        return nhwc
            .reshaped(b, ph, 2, pw, 2, c)
            .transposed(0, 1, 3, 5, 2, 4)
            .reshaped(b, ph * pw, c * 4)
    }

    public static func unpackLatents(_ tokens: MLXArray, height: Int, width: Int) -> MLXArray {
        let b = tokens.dim(0)
        let ph = height / 2
        let pw = width / 2
        let c = tokens.dim(2) / 4
        return tokens
            .reshaped(b, ph, pw, c, 2, 2)
            .transposed(0, 1, 4, 2, 5, 3)
            .reshaped(b, height, width, c)
    }
}
