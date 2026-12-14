import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct LTX25BlockContext {
    let videoMod: MLXArray
    let audioMod: MLXArray
    let videoPromptMod: MLXArray
    let audioPromptMod: MLXArray
    let a2vScaleShift: MLXArray
    let a2vGate: MLXArray
    let v2aScaleShift: MLXArray
    let v2aGate: MLXArray
    let videoContext: MLXArray
    let audioContext: MLXArray
    let videoRoPE: (cos: MLXArray, sin: MLXArray)
    let audioRoPE: (cos: MLXArray, sin: MLXArray)
    let crossVideoRoPE: (cos: MLXArray, sin: MLXArray)
    let crossAudioRoPE: (cos: MLXArray, sin: MLXArray)
}

final class LTX25RealBlock: Module {
    let videoDim: Int
    let audioDim: Int
    let normEps: Float

    @ModuleInfo(key: "attn1") var attn1: LTX25Attention
    @ModuleInfo(key: "attn2") var attn2: LTX25Attention
    @ModuleInfo(key: "audio_attn1") var audioAttn1: LTX25Attention
    @ModuleInfo(key: "audio_attn2") var audioAttn2: LTX25Attention
    @ModuleInfo(key: "audio_to_video_attn") var audioToVideoAttn: LTX25Attention
    @ModuleInfo(key: "video_to_audio_attn") var videoToAudioAttn: LTX25Attention
    @ModuleInfo(key: "ff") var ff: LTX25FeedForward
    @ModuleInfo(key: "audio_ff") var audioFF: LTX25FeedForward
    @ParameterInfo(key: "scale_shift_table") var scaleShiftTable: MLXArray
    @ParameterInfo(key: "audio_scale_shift_table") var audioScaleShiftTable: MLXArray
    @ParameterInfo(key: "prompt_scale_shift_table") var promptScaleShiftTable: MLXArray
    @ParameterInfo(key: "audio_prompt_scale_shift_table") var audioPromptScaleShiftTable: MLXArray
    @ParameterInfo(key: "video_a2v_cross_attn_scale_shift_table") var videoA2VTable: MLXArray
    @ParameterInfo(key: "audio_a2v_cross_attn_scale_shift_table") var audioA2VTable: MLXArray

    init(_ cfg: LTX25RealConfig) {
        self.videoDim = cfg.videoDim
        self.audioDim = cfg.audioDim
        self.normEps = cfg.normEps
        self._attn1.wrappedValue = LTX25Attention(
            queryDim: cfg.videoDim, contextDim: cfg.videoDim,
            heads: cfg.numAttentionHeads, headDim: cfg.attentionHeadDim,
            normEps: cfg.normEps, gated: cfg.gatedAttn
        )
        self._attn2.wrappedValue = LTX25Attention(
            queryDim: cfg.videoDim, contextDim: cfg.crossAttentionDim,
            heads: cfg.numAttentionHeads, headDim: cfg.attentionHeadDim,
            normEps: cfg.normEps, gated: cfg.gatedAttn
        )
        self._audioAttn1.wrappedValue = LTX25Attention(
            queryDim: cfg.audioDim, contextDim: cfg.audioDim,
            heads: cfg.audioNumAttentionHeads, headDim: cfg.audioAttentionHeadDim,
            normEps: cfg.normEps, gated: cfg.audioGatedAttn
        )
        self._audioAttn2.wrappedValue = LTX25Attention(
            queryDim: cfg.audioDim, contextDim: cfg.audioCrossAttentionDim,
            heads: cfg.audioNumAttentionHeads, headDim: cfg.audioAttentionHeadDim,
            normEps: cfg.normEps, gated: cfg.audioGatedAttn
        )
        self._audioToVideoAttn.wrappedValue = LTX25Attention(
            queryDim: cfg.videoDim, contextDim: cfg.audioDim,
            heads: cfg.audioNumAttentionHeads, headDim: cfg.audioAttentionHeadDim,
            normEps: cfg.normEps, gated: cfg.gatedAttn
        )
        self._videoToAudioAttn.wrappedValue = LTX25Attention(
            queryDim: cfg.audioDim, contextDim: cfg.videoDim,
            heads: cfg.audioNumAttentionHeads, headDim: cfg.audioAttentionHeadDim,
            normEps: cfg.normEps, gated: cfg.audioGatedAttn
        )
        self._ff.wrappedValue = LTX25FeedForward(dim: cfg.videoDim, innerDim: cfg.videoFFDim, bias: cfg.ffBias)
        self._audioFF.wrappedValue = LTX25FeedForward(dim: cfg.audioDim, innerDim: cfg.audioFFDim, bias: cfg.audioFFBias)
        self._scaleShiftTable.wrappedValue = MLXArray.zeros([9, cfg.videoDim], dtype: .bfloat16)
        self._audioScaleShiftTable.wrappedValue = MLXArray.zeros([9, cfg.audioDim], dtype: .bfloat16)
        self._promptScaleShiftTable.wrappedValue = MLXArray.zeros([2, cfg.videoDim], dtype: .bfloat16)
        self._audioPromptScaleShiftTable.wrappedValue = MLXArray.zeros([2, cfg.audioDim], dtype: .bfloat16)
        self._videoA2VTable.wrappedValue = MLXArray.zeros([5, cfg.videoDim], dtype: .bfloat16)
        self._audioA2VTable.wrappedValue = MLXArray.zeros([5, cfg.audioDim], dtype: .bfloat16)
        super.init()
    }

    func callAsFunction(video: MLXArray, audio: MLXArray, ctx: LTX25BlockContext) -> (video: MLXArray, audio: MLXArray) {
        let vSlots = (scaleShiftTable.expandedDimensions(axis: 0) + ctx.videoMod.reshaped(-1, 9, videoDim)).split(parts: 9, axis: 1)
        let aSlots = (audioScaleShiftTable.expandedDimensions(axis: 0) + ctx.audioMod.reshaped(-1, 9, audioDim)).split(parts: 9, axis: 1)
        let vPromptSlots = (promptScaleShiftTable.expandedDimensions(axis: 0) + ctx.videoPromptMod.reshaped(-1, 2, videoDim)).split(parts: 2, axis: 1)
        let aPromptSlots = (audioPromptScaleShiftTable.expandedDimensions(axis: 0) + ctx.audioPromptMod.reshaped(-1, 2, audioDim)).split(parts: 2, axis: 1)

        var vx = video
        let vNorm1 = rmsNorm(vx) * (Float(1.0) + vSlots[1]) + vSlots[0]
        vx = vx + vSlots[2] * attn1(vNorm1, qRoPE: ctx.videoRoPE, kRoPE: ctx.videoRoPE)
        let vCrossIn = rmsNorm(vx) * (Float(1.0) + vSlots[7]) + vSlots[6]
        let vTxt = rmsNorm(ctx.videoContext) * (Float(1.0) + vPromptSlots[1]) + vPromptSlots[0]
        vx = vx + vSlots[8] * attn2(vCrossIn, context: vTxt)

        var ax = audio
        let aNorm1 = rmsNorm(ax) * (Float(1.0) + aSlots[1]) + aSlots[0]
        ax = ax + aSlots[2] * audioAttn1(aNorm1, qRoPE: ctx.audioRoPE, kRoPE: ctx.audioRoPE)
        let aCrossIn = rmsNorm(ax) * (Float(1.0) + aSlots[7]) + aSlots[6]
        let aTxt = rmsNorm(ctx.audioContext) * (Float(1.0) + aPromptSlots[1]) + aPromptSlots[0]
        ax = ax + aSlots[8] * audioAttn2(aCrossIn, context: aTxt)

        (vx, ax) = applyAVCrossAttention(vx: vx, ax: ax, ctx: ctx)

        let vFFIn = rmsNorm(vx) * (Float(1.0) + vSlots[4]) + vSlots[3]
        vx = vx + vSlots[5] * ff(vFFIn)
        let aFFIn = rmsNorm(ax) * (Float(1.0) + aSlots[4]) + aSlots[3]
        ax = ax + aSlots[5] * audioFF(aFFIn)
        return (vx, ax)
    }

    private func applyAVCrossAttention(vx: MLXArray, ax: MLXArray, ctx: LTX25BlockContext) -> (MLXArray, MLXArray) {
        let vBase = rmsNorm(vx)
        let aBase = rmsNorm(ax)
        let vSS = (videoA2VTable[0 ..< 4].expandedDimensions(axis: 0) + ctx.a2vScaleShift.reshaped(-1, 4, videoDim)).split(parts: 4, axis: 1)
        let aSS = (audioA2VTable[0 ..< 4].expandedDimensions(axis: 0) + ctx.v2aScaleShift.reshaped(-1, 4, audioDim)).split(parts: 4, axis: 1)
        let vGate = videoA2VTable[4 ..< 5].expandedDimensions(axis: 0) + ctx.a2vGate.reshaped(-1, 1, videoDim)
        let aGate = audioA2VTable[4 ..< 5].expandedDimensions(axis: 0) + ctx.v2aGate.reshaped(-1, 1, audioDim)
        let vQ = vBase * (Float(1.0) + vSS[1]) + vSS[0]
        let aKV = aBase * (Float(1.0) + aSS[3]) + aSS[2]
        let vOut = vx + vGate * audioToVideoAttn(vQ, context: aKV, qRoPE: ctx.crossVideoRoPE, kRoPE: ctx.crossAudioRoPE)
        let aQ = aBase * (Float(1.0) + aSS[1]) + aSS[0]
        let vKV = vBase * (Float(1.0) + vSS[3]) + vSS[2]
        let aOut = ax + aGate * videoToAudioAttn(aQ, context: vKV, qRoPE: ctx.crossAudioRoPE, kRoPE: ctx.crossVideoRoPE)
        return (vOut, aOut)
    }

    private func rmsNorm(_ x: MLXArray) -> MLXArray {
        let xf = x.asType(.float32)
        return (xf * rsqrt(mean(xf * xf, axis: -1, keepDims: true) + normEps)).asType(x.dtype)
    }
}

package final class LTX25RealTransformer: Module {
    package let config: LTX25RealConfig

    @ModuleInfo(key: "proj_in") var projIn: Linear
    @ModuleInfo(key: "proj_out") var projOut: Linear
    @ModuleInfo(key: "audio_proj_in") var audioProjIn: Linear
    @ModuleInfo(key: "audio_proj_out") var audioProjOut: Linear
    @ModuleInfo(key: "time_embed") var timeEmbed: LTX25AdaLNSingle
    @ModuleInfo(key: "audio_time_embed") var audioTimeEmbed: LTX25AdaLNSingle
    @ModuleInfo(key: "prompt_adaln") var promptAdaLN: LTX25AdaLNSingle
    @ModuleInfo(key: "audio_prompt_adaln") var audioPromptAdaLN: LTX25AdaLNSingle
    @ModuleInfo(key: "av_cross_attn_video_scale_shift") var avVideoScaleShift: LTX25AdaLNSingle
    @ModuleInfo(key: "av_cross_attn_video_a2v_gate") var avVideoGate: LTX25AdaLNSingle
    @ModuleInfo(key: "av_cross_attn_audio_scale_shift") var avAudioScaleShift: LTX25AdaLNSingle
    @ModuleInfo(key: "av_cross_attn_audio_v2a_gate") var avAudioGate: LTX25AdaLNSingle
    @ModuleInfo(key: "transformer_blocks") var transformerBlocks: [LTX25RealBlock]
    @ParameterInfo(key: "scale_shift_table") var scaleShiftTable: MLXArray
    @ParameterInfo(key: "audio_scale_shift_table") var audioScaleShiftTable: MLXArray
    @ParameterInfo(key: "keyframes_abs_pos_embedding") var keyframesAbsPosEmbedding: MLXArray

    package init(_ config: LTX25RealConfig) {
        self.config = config
        let dv = config.videoDim
        let da = config.audioDim
        self._projIn.wrappedValue = Linear(config.inChannels, dv, bias: true)
        self._projOut.wrappedValue = Linear(dv, config.outChannels, bias: true)
        self._audioProjIn.wrappedValue = Linear(config.audioInChannels, da, bias: true)
        self._audioProjOut.wrappedValue = Linear(da, config.audioOutChannels, bias: true)
        self._timeEmbed.wrappedValue = LTX25AdaLNSingle(dim: dv, coefficientCount: 9)
        self._audioTimeEmbed.wrappedValue = LTX25AdaLNSingle(dim: da, coefficientCount: 9)
        self._promptAdaLN.wrappedValue = LTX25AdaLNSingle(dim: dv, coefficientCount: 2)
        self._audioPromptAdaLN.wrappedValue = LTX25AdaLNSingle(dim: da, coefficientCount: 2)
        self._avVideoScaleShift.wrappedValue = LTX25AdaLNSingle(dim: dv, coefficientCount: 4)
        self._avVideoGate.wrappedValue = LTX25AdaLNSingle(dim: dv, coefficientCount: 1)
        self._avAudioScaleShift.wrappedValue = LTX25AdaLNSingle(dim: da, coefficientCount: 4)
        self._avAudioGate.wrappedValue = LTX25AdaLNSingle(dim: da, coefficientCount: 1)
        self._transformerBlocks.wrappedValue = (0 ..< config.numLayers).map { _ in LTX25RealBlock(config) }
        self._scaleShiftTable.wrappedValue = MLXArray.zeros([2, dv], dtype: .bfloat16)
        self._audioScaleShiftTable.wrappedValue = MLXArray.zeros([2, da], dtype: .bfloat16)
        self._keyframesAbsPosEmbedding.wrappedValue = MLXArray.zeros([1, dv], dtype: .bfloat16)
        super.init()
        train(false)
    }

    package func predictVelocity(
        videoLatents: MLXArray,
        audioLatents: MLXArray,
        videoContext: MLXArray,
        audioContext: MLXArray,
        timestep: Float,
        grid: (frames: Int, height: Int, width: Int)
    ) -> (video: MLXArray, audio: MLXArray) {
        let modelDType = scaleShiftTable.dtype
        let sinT = LTX25RoPE.sinusoidalTimestep(MLXArray([timestep * config.timestepScaleMultiplier]), dim: 256).asType(modelDType)
        let (vMod, vEmb) = timeEmbed(sinT)
        let (aMod, aEmb) = audioTimeEmbed(sinT)
        let (vpMod, _) = promptAdaLN(sinT)
        let (apMod, _) = audioPromptAdaLN(sinT)
        let (a2vSS, _) = avVideoScaleShift(sinT)
        let (a2vG, _) = avVideoGate(sinT)
        let (v2aSS, _) = avAudioScaleShift(sinT)
        let (v2aG, _) = avAudioGate(sinT)
        let vRoPE = LTX25RoPE.video3D(
            frames: grid.frames, height: grid.height, width: grid.width, config: config
        )
        let aRoPE = LTX25RoPE.audio1D(
            length: audioLatents.dim(1), dim: config.audioDim,
            theta: config.ropeTheta, maxPos: config.audioPosEmbedMaxPos
        )
        let crossVRoPE = LTX25RoPE.audio1D(
            length: videoLatents.dim(1), dim: config.audioDim,
            theta: config.ropeTheta, maxPos: config.audioPosEmbedMaxPos
        )
        let ctx = LTX25BlockContext(
            videoMod: vMod, audioMod: aMod, videoPromptMod: vpMod, audioPromptMod: apMod,
            a2vScaleShift: a2vSS, a2vGate: a2vG, v2aScaleShift: v2aSS, v2aGate: v2aG,
            videoContext: videoContext.asType(modelDType), audioContext: audioContext.asType(modelDType),
            videoRoPE: vRoPE, audioRoPE: aRoPE, crossVideoRoPE: crossVRoPE, crossAudioRoPE: aRoPE
        )
        var vx = projIn(videoLatents.asType(modelDType))
        var ax = audioProjIn(audioLatents.asType(modelDType))
        for (idx, block) in transformerBlocks.enumerated() {
            (vx, ax) = block(video: vx, audio: ax, ctx: ctx)
            if (idx + 1).isMultiple(of: 8) { eval(vx, ax) }
        }
        let vFinal = finalizeStream(vx, emb: vEmb, table: scaleShiftTable, proj: projOut)
        let aFinal = finalizeStream(ax, emb: aEmb, table: audioScaleShiftTable, proj: audioProjOut)
        return (vFinal, aFinal)
    }

    private func finalizeStream(_ x: MLXArray, emb: MLXArray, table: MLXArray, proj: Linear) -> MLXArray {
        let xf = x.asType(.float32)
        let normed = (xf * rsqrt(mean(xf * xf, axis: -1, keepDims: true) + config.normEps)).asType(x.dtype)
        let shift = table[0 ..< 1].expandedDimensions(axis: 0) + emb.expandedDimensions(axis: 1)
        let scale = table[1 ..< 2].expandedDimensions(axis: 0) + emb.expandedDimensions(axis: 1)
        return proj(normed * (Float(1.0) + scale) + shift)
    }
}

package enum LTX25RealLoader {
    package static func isRealLTX25Directory(_ directory: URL) -> Bool {
        for rel in ["transformer/config.json", "config.json"] {
            let url = directory.appending(path: rel)
            guard let data = try? Data(contentsOf: url.resolvingSymlinksInPath()),
                  let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
                continue
            }
            let cls = (json["_class_name"] as? String)?.lowercased() ?? ""
            if cls == "ltx2videotransformer3dmodel" { return true }
            if (json["cross_attn_mod"] as? Bool) == true && (json["audio_in_channels"] as? Int) != nil {
                return true
            }
        }
        return false
    }

    package static func loadTransformer(in directory: URL) throws(BasaltError) -> LTX25RealTransformer {
        let cfg = try LTX25RealConfig.load(from: directory)
        let model = LTX25RealTransformer(cfg)
        let weightDir = MediaDiTStrictLoader.resolveTransformerWeightDir(in: directory)
        let (rawTensors, sourcePath) = try MediaDiTStrictLoader.loadDirectoryTensors(in: weightDir, tag: "ltx_2_5.transformer")
        try installQuantizationIfPresent(in: [weightDir, directory], model: model)
        let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        var mapped: [String: MLXArray] = [:]
        mapped.reserveCapacity(expected.count)
        for (rawKey, tensor) in rawTensors {
            let key = stripPrefix(rawKey)
            if expected[key] != nil {
                mapped[key] = tensor
            }
        }
        try MediaDiTStrictLoader.applyStrictUpdate(
            expected: expected, sanitized: mapped, into: model, path: sourcePath, tag: "ltx_2_5.transformer"
        )
        return model
    }

    private static func installQuantizationIfPresent(in dirs: [URL], model: LTX25RealTransformer) throws(BasaltError) {
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        for dir in dirs {
            if let manifest = try MACaQNativeLoader.manifest(in: dir) {
                var mapped: [String: MACaQLayerSpec] = [:]
                mapped.reserveCapacity(manifest.modules.count)
                for (rawPath, spec) in manifest.modules {
                    let clean = stripPrefix(rawPath)
                    if let target = named[clean], target is Linear || target is SwitchLinear {
                        mapped[clean] = spec
                    }
                }
                if !mapped.isEmpty {
                    try MACaQNativeLoader.install(mapped, in: model)
                }
                return
            }
        }
        LTX25CheckpointSanitizer.installStandardQuantizedIfPresent(in: dirs, module: model)
    }

    private static func stripPrefix(_ raw: String) -> String {
        var key = raw
        for prefix in ["model.diffusion_model.", "diffusion_model.", "transformer."] where key.hasPrefix(prefix) {
            key = String(key.dropFirst(prefix.count))
        }
        return key
    }
}
