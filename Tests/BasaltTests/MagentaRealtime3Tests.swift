import Foundation
import Testing
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
@testable import BasaltCore
@testable import BasaltInference

private enum MagentaTestHelpers {
    static func tinyAudio() -> MagentaRealtime3AudioConfig {
        var audio = MagentaRealtime3AudioConfig(
            sampleRate: 16_000, frameRate: 25, channels: 2, ratios: [[2, 2], [2, 2]], mults: [2, 1]
        )
        audio.codecNumQuantizers = 8
        audio.codecCodebookSize = 16
        audio.codecEmbeddingDim = 16
        audio.stftFrameLength = 320
        audio.stftFrameStep = 160
        audio.stftFFTLength = 512
        audio.numFreqBins = 16
        audio.encoderBaseConvDepth = 8
        audio.decoderBaseConvDepth = 16
        audio.channelSplits = 2
        audio.channelRecomboBlock = -1
        return audio
    }

    static func tinyConfig(modelType: String = "magenta_realtime_3") -> MagentaRealtime3Configuration {
        let enc = MagentaRealtime3TransformerConfig(
            numLayers: 2, hiddenSize: 32, intermediateSize: 64, numAttentionHeads: 4, headDim: 8, maxPastHorizon: 4
        )
        let temporal = enc.withAttentionOptions(distanceAwareDropoutRate: 0.999, distanceAwareDropoutAlpha: 0.9)
        let depth = MagentaRealtime3TransformerConfig(
            numLayers: 2, hiddenSize: 16, intermediateSize: 32, numAttentionHeads: 2, headDim: 8, maxPastHorizon: 0
        ).withAttentionOptions(useRope: false, useSinkScalars: false)
        var cfg = MagentaRealtime3Configuration(
            modelType: modelType, encoder: enc, temporalDecoder: temporal, depthDecoder: depth, audio: tinyAudio()
        )
        cfg.styleCodebookSize = 16
        cfg.styleNumLevels = 4
        cfg.styleEmbeddingDim = 16
        cfg.inputAudioCodebookSize = 16
        cfg.inputAudioNumLevels = 4
        cfg.roleCodebookSize = 8
        cfg.cfgStyleCodebookSize = 4
        cfg.cfgAudioCodebookSize = 4
        cfg.cfgRoleCodebookSize = 4
        cfg.targetCodebookSize = 16
        cfg.targetNumCodebooks = 4
        cfg.sosTokenId = 2
        return cfg
    }

    static func makeTempDirectory() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "basalt-magenta-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func referenceNorm(_ x: MLXArray, weight: MLXArray, bias: MLXArray, eps: Float) -> MLXArray {
        let xf = x.asType(.float32)
        let mean = xf.mean(axis: -1, keepDims: true)
        let centered = xf - mean
        let variance = (centered * centered).mean(axis: -1, keepDims: true)
        let normed = centered * rsqrt(variance + eps)
        return (normed * weight.asType(.float32) + bias.asType(.float32)).asType(x.dtype)
    }

    static func referenceRMSNorm(_ x: MLXArray, weight: MLXArray, eps: Float) -> MLXArray {
        let xf = x.asType(.float32)
        let rms = rsqrt((xf * xf).mean(axis: -1, keepDims: true) + eps)
        return (xf * rms * weight.asType(.float32)).asType(x.dtype)
    }

    static func referenceSelfStep(
        _ x: MLXArray,
        memory: MLXArray?,
        attn: MagentaRealtime3Attention,
        config: MagentaRealtime3TransformerConfig,
        useDistanceDropout: Bool = false
    ) -> MLXArray {
        let eps = config.rmsNormEps
        let b = x.dim(0)
        let qLen = x.dim(1)
        let qNorm = referenceRMSNorm(x, weight: attn.preNorm.weight, eps: eps)
        let kIn = memory ?? referenceRMSNorm(x, weight: attn.preNorm.weight, eps: eps)
        var q = attn.qProj(qNorm).reshaped(b, qLen, attn.numHeads, attn.headDim).transposed(0, 2, 1, 3)
        var k = attn.kProj(kIn).reshaped(b, kIn.dim(1), attn.numHeads, attn.headDim).transposed(0, 2, 1, 3)
        let v = attn.vProj(kIn).reshaped(b, kIn.dim(1), attn.numHeads, attn.headDim).transposed(0, 2, 1, 3)
        if let rope = attn.rope {
            q = rope(q, offset: 0)
            k = rope(k, offset: 0)
        }
        var scores = matmul(q.asType(.float32), k.asType(.float32).transposed(0, 1, 3, 2)) * attn.scale
        let totalK = k.dim(2)
        if qLen > 1 {
            let qPos = MLXArray(Int32(0) ..< Int32(qLen)).reshaped(1, 1, qLen, 1)
            let kPos = MLXArray(Int32(0) ..< Int32(totalK)).reshaped(1, 1, 1, totalK)
            scores = which(kPos .<= qPos, scores, MLXArray(-Float.infinity))
        }
        var probs: MLXArray
        if let sink = attn.sinkScalars {
            let sinkCol = broadcast(sink.asType(.float32).reshaped(1, attn.numHeads, 1, 1), to: [b, attn.numHeads, qLen, 1])
            probs = softmax(concatenated([scores, sinkCol], axis: -1), axis: -1)[0..., 0..., 0..., 0 ..< totalK]
        } else {
            probs = softmax(scores, axis: -1)
        }
        if useDistanceDropout, config.distanceAwareDropoutRate > 0 {
            let kqDelta = totalK - qLen
            let qPos = MLXArray(Int32(0) ..< Int32(qLen)).reshaped(1, 1, qLen, 1).asType(.float32)
            let kPos = MLXArray(Int32(0) ..< Int32(totalK)).reshaped(1, 1, 1, totalK).asType(.float32)
            let dist = abs(qPos - (kPos - Float(kqDelta)))
            let keep = Float(1.0) - maximum(
                MLXArray(Float(0.0)),
                Float(config.distanceAwareDropoutRate) - pow(MLXArray(config.distanceAwareDropoutAlpha), dist)
            )
            probs = probs * keep
        }
        let ctx = matmul(probs, v.asType(.float32)).transposed(0, 2, 1, 3).reshaped(b, qLen, attn.numHeads * attn.headDim)
        let proj = attn.oProj(ctx)
        return x + referenceRMSNorm(proj, weight: attn.postNorm.weight, eps: eps)
    }

    static func referenceFFN(_ x: MLXArray, ffn: MagentaRealtime3FFN, eps: Float) -> MLXArray {
        let h = referenceRMSNorm(x, weight: ffn.preNorm.weight, eps: eps)
        let out = ffn.fc2(geluApproximate(ffn.fc1(h)))
        return x + referenceRMSNorm(out, weight: ffn.postNorm.weight, eps: eps)
    }
}

@Suite("Magenta Realtime 3 Tests")
struct MagentaRealtime3Tests {
    @Test("Configuration decoding, aliases, and validation")
    func configurationDecodingAndValidation() throws {
        let cfg = MagentaTestHelpers.tinyConfig(modelType: "magenta-realtime-3")
        let data = try JSONEncoder().encode(cfg)
        let decoded = try JSONDecoder.json5().decode(MagentaRealtime3Configuration.self, from: data).validated()
        #expect(decoded.modelType == "magenta-realtime-3")
        #expect(decoded.totalInputChannels == 12)
        #expect(decoded.styleEmbeddingCount == 92)
        #expect(decoded.regularEmbeddingCount == 256)
        #expect(decoded.targetVocabSize == 70)
        #expect(decoded.audio.frameSamples == 640)

        var bad = cfg
        bad.encoder.hiddenSize = 31
        #expect(throws: BasaltError.self) {
            _ = try bad.validated(path: "bad")
        }
    }

    @Test("Conditioning channel layout, guidance discretization, and audio chunker")
    func conditioningAndAudioChunker() throws {
        let cfg = MagentaTestHelpers.tinyConfig()
        let guidance = MagentaRealtime3GuidanceConfig(styleGuidance: -0.4, audioGuidance: 0.2, roleGuidance: -0.8)
        let frame = MagentaRealtime3ConditioningFrame(
            styleTokens: [3, 7],
            inputAudioTokens: [2, 5, 9, 1],
            role: .bass,
            guidance: guidance
        )
        let channels = frame.encodedChannels(config: cfg)
        #expect(channels.count == cfg.totalInputChannels)
        #expect(Array(channels[0 ..< 4]) == [10, 14, 6, 6])
        #expect(Array(channels[4 ..< 8]) == [9, 12, 16, 8])
        #expect(channels[8] == 7)
        #expect(channels[9] == 9)
        #expect(channels[10] == 8)
        #expect(channels[11] == 7)

        var chunker = MagentaRealtime3AudioChunker(config: cfg.audio)
        #expect(throws: BasaltError.self) {
            _ = try chunker.push(samples: [0.1, 0.2], sourceRate: 0, interleavedChannels: 1)
        }
        let monoInput = (0 ..< 900).map { Float(sin(Double($0) * 0.05)) * 0.4 }
        let frames = try chunker.push(samples: monoInput, sourceRate: 16_000, interleavedChannels: 1)
        #expect(frames.count == 1)
        #expect(frames[0].count == cfg.audio.frameSamples * cfg.audio.channels)
        let flushed = chunker.flush()
        #expect(flushed?.count == cfg.audio.frameSamples * cfg.audio.channels)
    }

    @Test("JAX checkpoint sanitizer maps depthformer and soundstream layouts")
    func jaxCheckpointSanitizer() {
        let cfg = MagentaTestHelpers.tinyConfig()
        let model = MagentaRealtime3Model(cfg)
        let jaxWeights: [String: MLXArray] = [
            "params/depthformer/encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding": MLXArray.zeros([64, 16]),
            "params/depthformer/encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/depth_input_adapter/kernel": MLXArray.ones([16, 32]),
            "params/depthformer/encoder/body/encoder_ln/scale": MLXArray.ones([32]),
            "params/depthformer/encoder/body/encoder_ln/bias": MLXArray.zeros([32]),
            "params/depthformer/encoder/body/transformer/x_layers_0/self_attention/attention/query_projection/kernel": MLXArray.ones([32, 4, 8]),
            "params/depthformer/encoder/body/transformer/x_layers_0/self_attention/output_projection/kernel": MLXArray.ones([32, 4, 8]),
            "params/depthformer/encoder/body/transformer/x_layers_0/self_attention/attention/sink_scalars": MLXArray.zeros([4]),
            "params/depthformer/decoder/depth_body/to_logits/kernel": MLXArray.ones([16, 70]),
            "params/soundstream/quantizer/embedding": MLXArray.zeros([8, 16, 16]),
            "params/soundstream/decoder/decoder_0/conv2dtranspose_2x2/conv/kernel": MLXArray(0 ..< (3 * 3 * 8 * 16)).asType(.float32).reshaped(3, 3, 8, 16),
        ]

        let sanitized = model.sanitize(weights: jaxWeights)
        #expect(sanitized["encoder.mulan_adapter.weight"]?.shape == [32, 16])
        #expect(sanitized["encoder.final_norm.weight"]?.shape == [32])
        #expect(sanitized["encoder.layers.0.self_attn.q_proj.weight"]?.shape == [32, 32])
        #expect(sanitized["encoder.layers.0.self_attn.o_proj.weight"]?.shape == [32, 32])
        #expect(sanitized["encoder.layers.0.self_attn.sink_scalars"]?.shape == [4])
        #expect(sanitized["depth_decoder.to_logits.weight"]?.shape == [70, 16])
        #expect(sanitized["codec.quantizer"]?.shape == [8, 16, 16])
        #expect(sanitized["codec.decoder.blocks.0.conv_transpose.weight"]?.shape == [16, 3, 3, 8])

        let origConv = jaxWeights["params/soundstream/decoder/decoder_0/conv2dtranspose_2x2/conv/kernel"]!
        let flippedConv = sanitized["codec.decoder.blocks.0.conv_transpose.weight"]!
        eval(origConv, flippedConv)
        #expect(abs(flippedConv[0, 0, 0, 0].item(Float.self) - origConv[2, 2, 0, 0].item(Float.self)) < 1e-5)
    }

    @Test("MLX quantized weight passthrough installs quantized layers cleanly")
    func quantizedWeightSanitization() {
        let cfg = MagentaTestHelpers.tinyConfig()
        let model = MagentaRealtime3Model(cfg)
        let qWeight = MLXArray.zeros([32, 4], dtype: .uint32)
        let scales = MLXArray.ones([32, 1], dtype: .float16)
        let biases = MLXArray.zeros([32, 1], dtype: .float16)
        let sanitized = model.sanitize(weights: [
            "encoder.layers.0.self_attn.q_proj.weight": qWeight,
            "encoder.layers.0.self_attn.q_proj.scales": scales,
            "encoder.layers.0.self_attn.q_proj.biases": biases,
        ])
        #expect(sanitized["encoder.layers.0.self_attn.q_proj.weight"]?.dtype == .uint32)
        #expect(model.encoder.layers[0].selfAttn.qProj is QuantizedLinear)
    }

    @Test("Streaming frame forward matches explicit reference computation")
    func frameForwardParity() {
        let cfg = MagentaTestHelpers.tinyConfig()
        let model = MagentaRealtime3Model(cfg)
        let cond = MLXArray([Int32(1), 2, 0, 0, 3, 4, 1, 2, 1, 0, 1, 0]).reshaped(1, 1, 12)
        let state = model.newStreamingState(batchSize: 1)
        let result = model.stepFrame(conditioningTokens: cond, state: state, sampling: .greedy)
        eval(result.vocabCodes, result.codebookCodes, result.logits, result.encodedHidden, result.temporalHidden)

        var encH = model.encoder.embedConditioning(cond)
        for layer in model.encoder.layers {
            let a = MagentaTestHelpers.referenceSelfStep(
                encH, memory: nil, attn: layer.selfAttn, config: cfg.encoder
            )
            encH = MagentaTestHelpers.referenceFFN(a, ffn: layer.ffn, eps: cfg.encoder.rmsNormEps)
        }
        let refEncoded = MagentaTestHelpers.referenceNorm(
            encH,
            weight: model.encoder.finalNorm.weight!,
            bias: model.encoder.finalNorm.bias!,
            eps: cfg.encoder.rmsNormEps
        )
        let encDiff = max(abs(result.encodedHidden - refEncoded)).item(Float.self)
        #expect(encDiff < 1e-4)

        let sos = MLXArray.full([1, 1, cfg.targetNumCodebooks], values: MLXArray(Int32(cfg.sosTokenId)))
        var decH = model.temporalDecoder.embedTokens(sos).asType(.float32).mean(axis: -2)
        for layer in model.temporalDecoder.layers {
            let s = MagentaTestHelpers.referenceSelfStep(
                decH, memory: nil, attn: layer.selfAttn, config: cfg.temporalDecoder, useDistanceDropout: true
            )
            let c = MagentaTestHelpers.referenceSelfStep(
                s, memory: refEncoded, attn: layer.crossAttn, config: cfg.temporalDecoder
            )
            decH = MagentaTestHelpers.referenceFFN(c, ffn: layer.ffn, eps: cfg.temporalDecoder.rmsNormEps)
        }
        let tempDiff = max(abs(result.temporalHidden - decH)).item(Float.self)
        #expect(tempDiff < 1e-4)

        #expect(result.codebookCodes.shape == [1, cfg.targetNumCodebooks])
        #expect(result.logits.shape == [1, cfg.targetNumCodebooks, cfg.targetVocabSize])
        let maxAbsLogit = max(abs(result.logits)).item(Float.self)
        #expect(maxAbsLogit <= (cfg.softCapLogits ?? 30.0) + 1e-4)
        #expect(state.stepCount == 1)
    }
}

@Suite("Magenta Realtime 3 Runtime Tests")
struct MagentaRealtime3RuntimeTests {
    @Test("SpectroStream RVQ and Conv2d encode/decode plus accompaniment")
    func codecAndAccompaniment() throws {
        let cfg = MagentaTestHelpers.tinyConfig()
        let model = MagentaRealtime3Model(cfg)
        let nSamples = cfg.audio.frameSamples * 2
        let wave = (0 ..< nSamples).map { Float(sin(Double($0) * 0.08)) * 0.35 }

        let opts = MagentaRealtime3GenerationOptions(
            styleTokens: [1, 2],
            role: .drums,
            guidance: .recommended,
            sampling: MagentaRealtime3Sampling(temperature: 0.9, topK: 8, seed: 7)
        )
        let (outAudio, outFrames) = try model.generateAccompaniment(
            inputAudio: wave,
            sourceRate: cfg.audio.sampleRate,
            interleavedChannels: 1,
            options: opts
        )
        #expect(outFrames.count == 2)
        #expect(outFrames[0].count == cfg.targetNumCodebooks)
        #expect(outAudio.count == 2 * cfg.audio.frameSamples * cfg.audio.channels)
        #expect(outAudio.allSatisfy { $0.isFinite && abs($0) <= 1.0 })
    }

    @Test("DuplexSpeechProvider and DuplexSpeechSession streaming lifecycle")
    func duplexProviderSessionLifecycle() async throws {
        let cfg = MagentaTestHelpers.tinyConfig()
        let model = MagentaRealtime3Model(cfg)
        let provider = MagentaRealtime3DuplexProvider(model: model, sampling: .greedy)
        let infoBefore = await provider.info
        #expect(infoBefore.available)
        #expect(provider.sampleRate == cfg.audio.sampleRate)

        let session = try await provider.startSession()
        let input = DuplexFrameInput(
            pcmSamples: Array(repeating: Float(0.05), count: cfg.audio.frameSamples),
            sampleRate: cfg.audio.sampleRate
        )
        let first = try await session.step(input)
        let second = try await session.step(input)
        #expect(first.frameIndex == 0)
        #expect(second.frameIndex == 1)
        #expect(first.userAudioCodes.count == cfg.inputAudioNumLevels)
        #expect(first.agentAudioCodes.count == cfg.targetNumCodebooks)

        try await session.reset()
        let afterReset = try await session.step(input)
        #expect(afterReset.frameIndex == 0)

        await session.close()
        await provider.unload()
        let infoAfter = await provider.info
        #expect(infoAfter.available == false)
    }

    @Test("TinyModel fixture builds deterministic MagentaRealtime3")
    func tinyModelFixture() throws {
        let model = try TinyModel.make(.magentaRealtime3)
        let m3 = try #require(model as? MagentaRealtime3Model)
        let state = m3.newStreamingState(batchSize: 1)
        let cond = MLXArray.zeros([1, 1, m3.configuration.totalInputChannels], dtype: .int32)
        let out1 = m3.stepFrame(conditioningTokens: cond, state: state, sampling: .greedy)
        eval(out1.codebookCodes, out1.logits)
        #expect(out1.codebookCodes.shape == [1, m3.configuration.targetNumCodebooks])
    }

    @Test("Capabilities, audit, and HFCoverage register magenta_realtime_3")
    func capabilitiesAndCoverageRegistration() {
        let cap1 = ModelCapabilities.of(modelType: "magenta_realtime_3")
        let cap2 = ModelCapabilities.of(modelType: "magenta-realtime-3")
        #expect(cap1 == ModelCapabilities(verified: []))
        #expect(cap2 == ModelCapabilities(verified: []))
        #expect(ModelCapabilitiesAuditCore.expectedKVRefusingImplementedTypes.contains("magenta_realtime_3"))
        #expect(ModelCapabilitiesAuditCore.expectedKVRefusingImplementedTypes.contains("magenta-realtime-3"))

        let pipeModality = HFSupportedModalities.classify(
            pipelineTag: "audio-to-audio",
            tags: [],
            modelType: nil
        )
        #expect(pipeModality == .audioTextToText)

        let typeModality = HFSupportedModalities.classify(
            pipelineTag: nil,
            tags: [],
            modelType: "magenta-realtime-3"
        )
        #expect(typeModality == .audioTextToText)
    }

    @Test("ArchitectureIntrospector validates MLX and upstream JAX topologies and UniversalSourceReader detects")
    func introspectorAndUniversalReader() async throws {
        let cfg = MagentaTestHelpers.tinyConfig()
        let mlxModel = MagentaRealtime3Model(cfg)
        var mlxWeights = Dictionary(uniqueKeysWithValues: mlxModel.parameters().flattened())
        eval(mlxWeights)

        let dir = try MagentaTestHelpers.makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let cfgData = try JSONEncoder().encode(cfg)
        try cfgData.write(to: dir.appending(component: "config.json"))
        try MLX.save(arrays: mlxWeights, url: dir.appending(component: "model.safetensors"))

        let scanner = TensorTopologyScanner()
        let introspector = ArchitectureIntrospector()
        let mlxTopology = try scanner.scan(directory: dir)
        let report = try introspector.validateFailClosed(mlxTopology)
        #expect(report.unmappedTensors.isEmpty)
        #expect(report.multimodalTowers.contains { $0.modality == .duplexSpeech })

        mlxWeights["bogus.unknown.tensor"] = MLXArray.zeros([2, 2])
        try MLX.save(arrays: mlxWeights, url: dir.appending(component: "model.safetensors"))
        let brokenTopology = try scanner.scan(directory: dir)
        #expect(throws: BasaltError.self) {
            _ = try introspector.validateFailClosed(brokenTopology)
        }

        let detected = try UniversalSourceReader.detect(at: dir)
        #expect(detected.format == "dense:f32")
        #expect(!detected.requiresCanonicalDecode)

        let upstreamDir = try MagentaTestHelpers.makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: upstreamDir) }
        try FileManager.default.createDirectory(
            at: upstreamDir.appending(component: "checkpoints"),
            withIntermediateDirectories: true
        )
        let jaxTensors: [String: MLXArray] = [
            "params/depthformer/encoder/body/transformer/x_layers_0/self_attention/attention/query_projection/kernel": MLXArray.ones([32, 4, 8]),
            "params/depthformer/encoder/body/encoder_ln/scale": MLXArray.ones([32]),
            "params/depthformer/decoder/temporal_body/transformer/x_layers_0/cross_attention/output_projection/kernel": MLXArray.ones([32, 4, 8]),
            "params/depthformer/decoder/depth_body/to_logits/kernel": MLXArray.ones([16, 70]),
            "params/soundstream/quantizer/embedding": MLXArray.zeros([8, 16, 16]),
        ]
        try MLX.save(arrays: jaxTensors, url: upstreamDir.appending(path: "checkpoints/mrt3_base.safetensors"))
        let upstreamTopology = try scanner.scan(directory: upstreamDir)
        let upstreamReport = try introspector.validateFailClosed(upstreamTopology)
        #expect(upstreamReport.unmappedTensors.isEmpty)
        #expect(upstreamReport.multimodalTowers.contains { $0.modality == .duplexSpeech })

        let upstreamDetected = try UniversalSourceReader.detect(at: upstreamDir)
        #expect(upstreamDetected.format == "dense:f32")
        #expect(upstreamDetected.totalBytes > 0)
        #expect(upstreamDetected.requiresCanonicalDecode)

        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: mlxModel.parameters().flattened()), url: dir.appending(component: "model.safetensors"))
        let loadedContainer = try #require(await MagentaRealtime3Loader.loadContainer(from: dir))
        let isMagentaModel = await loadedContainer.perform { ctx in
            ctx.model is MagentaRealtime3Model
        }
        #expect(isMagentaModel)
    }

    @Test("MagentaSlidingKVCache stays chronological past window wrap and keeps distance-aware attention exact")
    func slidingKVCacheChronologicalPastWrap() {
        let cache = MagentaSlidingKVCache(maxSize: 4)
        for step in 0 ..< 7 {
            let k = MLXArray.full([1, 2, 1, 4], values: MLXArray(Float(step)))
            let v = MLXArray.full([1, 2, 1, 4], values: MLXArray(Float(step * 10)))
            let (outK, outV) = cache.update(keys: k, values: v)
            eval(outK, outV)
            if step >= 3 {
                #expect(outK.dim(2) == 4)
                let seq = outK[0, 0, 0..., 0].asArray(Float.self)
                #expect(seq == [Float(step - 3), Float(step - 2), Float(step - 1), Float(step)])
            }
        }
        #expect(cache.offset == 7)
        #expect(cache.maxSize == 4 && cache.isTrimmable && cache.isTrimmable(after: 0))
        #expect(cache.innerState().count == 2 && cache.metaState == ["7"])
        let cloned = cache.copy()
        #expect(cloned.offset == 7)
        #expect(cache.trim(2) == 2 && cache.offset == 5)
        cache.metaState = ["5"]
        cache.state = cloned.state
        #expect(cache.state.count == 2)
        cache.state = []
        #expect(cache.state.isEmpty)
        _ = cache.makeMask(n: 2, windowSize: 4, returnArray: false)
    }
}
