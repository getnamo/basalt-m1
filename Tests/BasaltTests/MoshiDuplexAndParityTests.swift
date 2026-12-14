import Foundation
import Hummingbird
import HummingbirdTesting
import HTTPTypes
import MLX
import MLXLMCommon
import MLXNN
import NIOCore
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer
@testable import BasaltSpeech

private struct MoshiReference {
    let weights: [String: MLXArray]
    let config: MoshiConfiguration

    init(_ model: MoshiModel) {
        self.weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.asType(.float32)) })
        self.config = model.configuration
    }

    func forwardText(_ tokens: [Int32]) throws -> MLXArray {
        var h = try weight("text_emb.weight")[MLXArray(tokens)].expandedDimensions(axis: 0)
        h = try runTemporal(h, offset: 0)
        return try linear(try rmsNorm(h, "out_norm.weight"), "text_linear")
    }

    func stepSequence(
        textTokens: [Int32],
        agentAudio: [[Int32]],
        userAudio: [[Int32]]
    ) throws -> [(textToken: Int32, agentCodes: [Int32], textLogits: MLXArray, audioLogits: MLXArray)] {
        var fusedRows: [MLXArray] = []
        for t in 0 ..< textTokens.count {
            var v = try weight("text_emb.weight")[MLXArray([textTokens[t]])]
            for q in 0 ..< config.numAgentCodebooks {
                v = v + (try weight("emb.\(q).weight")[MLXArray([agentAudio[t][q]])])
            }
            for q in 0 ..< config.numUserCodebooks {
                v = v + (try weight("emb.\(config.numAgentCodebooks + q).weight")[MLXArray([userAudio[t][q]])])
            }
            fusedRows.append(v)
        }
        let hSeq = try runTemporal(concatenated(fusedRows, axis: 0).expandedDimensions(axis: 0), offset: 0)
        var out: [(Int32, [Int32], MLXArray, MLXArray)] = []
        for t in 0 ..< textTokens.count {
            let hT = try rmsNorm(hSeq[0 ..< 1, t ..< (t + 1)], "out_norm.weight").squeezed(axis: 1)
            let txtLogits = try linear(hT, "text_linear")
            let nextTxt = argMax(txtLogits, axis: -1).asType(.int32).item(Int32.self)
            let dep = try runDepformer(temporalHidden: hT, textToken: nextTxt)
            out.append((nextTxt, dep.codes, txtLogits, dep.logits))
        }
        return out
    }

    private func runTemporal(_ x: MLXArray, offset: Int) throws -> MLXArray {
        var h = x
        let rope = RoPE(dimensions: config.headDim, traditional: false, base: config.ropeTheta)
        for layer in 0 ..< config.numHiddenLayers {
            let p = "transformer.\(layer)."
            let xn = try rmsNorm(h, p + "input_layernorm.weight")
            let attn = try gqa(xn, prefix: p + "self_attn.", heads: config.numAttentionHeads, kvHeads: config.numKeyValueHeads, headDim: config.headDim, rope: rope)
            h = h + attn
            let mn = try rmsNorm(h, p + "post_attention_layernorm.weight")
            let mlp = try linear(silu(try linear(mn, p + "mlp.gate_proj")) * (try linear(mn, p + "mlp.up_proj")), p + "mlp.down_proj")
            h = h + mlp
        }
        return h
    }

    private func runDepformer(temporalHidden: MLXArray, textToken: Int32) throws -> (codes: [Int32], logits: MLXArray) {
        let dep = config.depformer
        let qCount = config.numAgentCodebooks
        var seqInputs: [MLXArray] = []
        var codes: [Int32] = []
        var stepLogits: [MLXArray] = []
        var keysByLayer = Array(repeating: [MLXArray](), count: dep.numHiddenLayers)
        var valsByLayer = Array(repeating: [MLXArray](), count: dep.numHiddenLayers)

        for s in 0 ..< qCount {
            let tokEmb = s == 0
                ? try weight("depformer.depformer_text_emb.weight")[MLXArray([textToken])]
                : try weight("depformer.depformer_emb.\(s - 1).weight")[MLXArray([codes[s - 1]])]
            var h = (try linear(temporalHidden, "depformer.depformer_in.\(s)") + tokEmb).expandedDimensions(axis: 1)
            for l in 0 ..< dep.numHiddenLayers {
                let stepIdx = dep.weightsPerStep ? s : 0
                let p = "depformer.layers.\(l).steps.\(stepIdx)."
                let xn = try rmsNorm(h, p + "input_layernorm.weight")
                let (attnOut, kNew, vNew) = try stepAttention(xn, prefix: p + "self_attn.", pastK: keysByLayer[l], pastV: valsByLayer[l], dep: dep)
                keysByLayer[l] = kNew
                valsByLayer[l] = vNew
                h = h + attnOut
                let mn = try rmsNorm(h, p + "post_attention_layernorm.weight")
                h = h + (try linear(silu(try linear(mn, p + "mlp.gate_proj")) * (try linear(mn, p + "mlp.up_proj")), p + "mlp.down_proj"))
            }
            let normed = weights["depformer.out_norm.weight"] != nil
                ? try rmsNorm(h, "depformer.out_norm.weight")
                : h
            let logits = try linear(normed.squeezed(axis: 1), "depformer.linears.\(s)")
            let code = argMax(logits, axis: -1).asType(.int32).item(Int32.self)
            codes.append(code)
            stepLogits.append(logits)
            seqInputs.append(h)
        }
        return (codes, stacked(stepLogits, axis: 1))
    }

    private func stepAttention(
        _ x: MLXArray,
        prefix: String,
        pastK: [MLXArray],
        pastV: [MLXArray],
        dep: MoshiDepformerConfiguration
    ) throws -> (out: MLXArray, keys: [MLXArray], vals: [MLXArray]) {
        let q = try linear(x, prefix + "q_proj").reshaped(1, 1, dep.numAttentionHeads, dep.headDim).transposed(0, 2, 1, 3)
        let k = try linear(x, prefix + "k_proj").reshaped(1, 1, dep.numKeyValueHeads, dep.headDim).transposed(0, 2, 1, 3)
        let v = try linear(x, prefix + "v_proj").reshaped(1, 1, dep.numKeyValueHeads, dep.headDim).transposed(0, 2, 1, 3)
        let nextK = pastK + [k]
        let nextV = pastV + [v]
        let allK = concatenated(nextK, axis: 2)
        let allV = concatenated(nextV, axis: 2)
        let scale = 1.0 / Float(dep.headDim).squareRoot()
        let attn = MLXFast.scaledDotProductAttention(queries: q, keys: allK, values: allV, scale: scale, mask: .none)
        let out = try linear(attn.transposed(0, 2, 1, 3).reshaped(1, 1, -1), prefix + "o_proj")
        return (out, nextK, nextV)
    }

    private func gqa(
        _ x: MLXArray,
        prefix: String,
        heads: Int,
        kvHeads: Int,
        headDim: Int,
        rope: RoPE
    ) throws -> MLXArray {
        let b = x.dim(0), t = x.dim(1)
        let q = rope(try linear(x, prefix + "q_proj").reshaped(b, t, heads, headDim).transposed(0, 2, 1, 3))
        let k = rope(try linear(x, prefix + "k_proj").reshaped(b, t, kvHeads, headDim).transposed(0, 2, 1, 3))
        let v = try linear(x, prefix + "v_proj").reshaped(b, t, kvHeads, headDim).transposed(0, 2, 1, 3)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = t > 1 ? .causal : .none
        let attn = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1.0 / Float(headDim).squareRoot(), mask: mask)
        return try linear(attn.transposed(0, 2, 1, 3).reshaped(b, t, -1), prefix + "o_proj")
    }

    private func rmsNorm(_ x: MLXArray, _ key: String) throws -> MLXArray {
        let w = try weight(key)
        return x * rsqrt(mean(x * x, axis: -1, keepDims: true) + config.rmsNormEps) * w
    }

    private func weight(_ key: String) throws -> MLXArray {
        try #require(weights[key], "Missing reference weight \(key)")
    }

    private func linear(_ x: MLXArray, _ key: String) throws -> MLXArray {
        matmul(x, try weight(key + ".weight").T)
    }
}

private enum MoshiTestCheckpoint {
    static func writeCombined(moshi: MoshiModel, mimi: MimiStreamingCodec, to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var configDict = try #require(
            JSONSerialization.jsonObject(with: Data(TinyModel.Family.moshiConfig.utf8)) as? [String: Any]
        )
        let mimiData = try JSONEncoder().encode(mimi.config)
        configDict["mimi_config"] = try JSONSerialization.jsonObject(with: mimiData)
        let merged = try JSONSerialization.data(withJSONObject: configDict)
        try merged.write(to: dir.appending(component: "config.json"))

        var raw: [String: MLXArray] = [:]
        for (k, v) in moshi.parameters().flattened() { raw[k] = v.asType(.float32) }
        for (k, v) in mimi.parameters().flattened() { raw["mimi." + k] = v.asType(.float32) }
        try MLX.save(arrays: raw, url: dir.appending(component: "moshi.safetensors"))
    }
}

@Suite("Moshi-7B temporal + depth transformers, inner monologue, duplex session, and /v1/audio/duplex routes (#826, #228)", .serialized)
struct MoshiDuplexAndParityTests {
    static func relativeGap(_ got: MLXArray, _ reference: MLXArray) -> Float {
        MLX.abs(got - reference).max().item(Float.self) / max(MLX.abs(reference).max().item(Float.self), 1e-12)
    }

    @Test("TinyModel.Family.moshi is registered in ModelCapabilities and type registries and matches stock MLX temporal + depth ops")
    func moshiTemporalAndDepthParityAgainstStockMLX() async throws {
        #expect(ModelCapabilities.of(modelType: "moshi")?.allows(.promptCacheReuse) == true)
        let loadable = await MLXInferenceEngine.loadableModelTypes(among: ["moshi", "moshiko", "personaplex"])
        #expect(Set(loadable) == Set(["moshi", "moshiko", "personaplex"]))

        let model = try #require(try TinyModel.make(.moshi) as? MoshiModel)
        let reference = MoshiReference(model)

        let prompt: [Int32] = [1, 17, 42, 99, 5, 13]
        let gotTextLogits = model(MLXArray(prompt).reshaped(1, -1), cache: nil)
        let refTextLogits = try reference.forwardText(prompt)
        eval(gotTextLogits, refTextLogits)
        #expect(Self.relativeGap(gotTextLogits, refTextLogits) <= 1e-4)

        let textSteps: [Int32] = [1, 14, 29, 77]
        let agentAudio: [[Int32]] = [
            [64, 64, 64, 64, 64, 64, 64, 64],
            [3, 12, 21, 30, 41, 52, 7, 19],
            [8, 17, 26, 35, 44, 53, 62, 11],
            [15, 24, 33, 42, 51, 60, 4, 28],
        ]
        let userAudio: [[Int32]] = [
            [5, 10, 15, 20, 25, 30, 35, 40],
            [6, 11, 16, 21, 26, 31, 36, 41],
            [7, 12, 17, 22, 27, 32, 37, 42],
            [8, 13, 18, 23, 28, 33, 38, 43],
        ]
        let refSteps = try reference.stepSequence(textTokens: textSteps, agentAudio: agentAudio, userAudio: userAudio)
        let cache = try model.newCache(parameters: nil)
        for t in 0 ..< textSteps.count {
            let step = model.stepFrame(
                textToken: MLXArray([textSteps[t]]),
                agentAudioCodes: MLXArray(agentAudio[t]).reshaped(1, -1),
                userAudioCodes: MLXArray(userAudio[t]).reshaped(1, -1),
                cache: cache,
                sampling: .greedy
            )
            eval(step.textToken, step.agentAudioCodes, step.textLogits, step.audioLogits)
            #expect(step.textToken.item(Int32.self) == refSteps[t].textToken)
            #expect(step.agentAudioCodes.reshaped(-1).asArray(Int32.self) == refSteps[t].agentCodes)
            #expect(Self.relativeGap(step.textLogits, refSteps[t].textLogits) <= 1e-4)
            #expect(Self.relativeGap(step.audioLogits, refSteps[t].audioLogits) <= 1e-4)
        }
    }

    @Test("MoshiWeightSanitizer splits Kyutai packed QKV and SwiGLU tensors and ignores mimi.* prefix")
    func moshiSanitizeKyutaiLayout() throws {
        let model = try #require(try TinyModel.make(.moshi) as? MoshiModel)
        let cfg = model.configuration
        let dep = cfg.depformer
        var kyutai: [String: MLXArray] = [
            "mimi.encoder.init_conv.conv.weight": MLXArray.zeros([1], dtype: .float32),
            "text_emb.weight": model.textEmb.weight,
            "out_norm.alpha": model.outNorm.weight,
            "text_linear.weight": try #require(model.textLinear).weight,
            "depformer_text_emb.weight": model.depformer.depformerTextEmb.weight,
        ]
        for (i, emb) in model.audioEmbs.enumerated() { kyutai["emb.\(i).weight"] = emb.weight }
        for (i, lin) in model.depformer.depformerIn.enumerated() { kyutai["depformer_in.\(i).weight"] = lin.weight }
        for (i, emb) in model.depformer.depformerEmb.enumerated() { kyutai["depformer_emb.\(i).weight"] = emb.weight }
        for (i, lin) in model.depformer.linears.enumerated() { kyutai["linears.\(i).weight"] = lin.weight }
        for (i, layer) in model.transformer.enumerated() {
            let p = "transformer.layers.\(i)."
            kyutai[p + "input_layernorm.weight"] = layer.inputLayernorm.weight
            kyutai[p + "post_attention_layernorm.weight"] = layer.postAttentionLayernorm.weight
            kyutai[p + "self_attn.in_proj_weight"] = concatenated([layer.selfAttn.qProj.weight, layer.selfAttn.kProj.weight, layer.selfAttn.vProj.weight], axis: 0)
            kyutai[p + "self_attn.out_proj.weight"] = layer.selfAttn.oProj.weight
            kyutai[p + "gating.linear_in.weight"] = concatenated([layer.mlp.gateProj.weight, layer.mlp.upProj.weight], axis: 0)
            kyutai[p + "gating.linear_out.weight"] = layer.mlp.downProj.weight
        }
        for (l, dLayer) in model.depformer.layers.enumerated() {
            let p = "depformer.layers.\(l)."
            var inProjs: [MLXArray] = []
            var outProjs: [MLXArray] = []
            for (s, step) in dLayer.steps.enumerated() {
                kyutai[p + "norm1.alpha"] = step.inputLayernorm.weight
                kyutai[p + "norm2.alpha"] = step.postAttentionLayernorm.weight
                inProjs.append(concatenated([step.selfAttn.qProj.weight, step.selfAttn.kProj.weight, step.selfAttn.vProj.weight], axis: 0))
                outProjs.append(step.selfAttn.oProj.weight)
                kyutai[p + "gating.\(s).linear_in.weight"] = concatenated([step.mlp.gateProj.weight, step.mlp.upProj.weight], axis: 0)
                kyutai[p + "gating.\(s).linear_out.weight"] = step.mlp.downProj.weight
            }
            if dep.weightsPerStep {
                kyutai[p + "self_attn.in_proj_weight"] = concatenated(inProjs, axis: 0)
                kyutai[p + "self_attn.out_proj.weight"] = concatenated(outProjs, axis: 0)
            }
        }
        let sanitized = model.sanitize(weights: kyutai)
        #expect(!sanitized.keys.contains { $0.hasPrefix("mimi.") })
        #expect(sanitized["transformer.0.self_attn.q_proj.weight"] != nil)
        #expect(sanitized["transformer.0.mlp.gate_proj.weight"] != nil)
        #expect(sanitized["depformer.layers.0.steps.3.self_attn.v_proj.weight"] != nil)
    }

    @Test("MoshiDuplexProvider runs 80 ms streaming frames end-to-end and BasaltServer serves /v1/audio/duplex routes")
    func fullDuplexSessionAndRESTRoutes() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "moshi-duplex-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let moshi = try #require(try TinyModel.make(.moshi) as? MoshiModel)
        let mimi = MimiStreamingCodec(config: .tinyReal, seed: 826)
        try MoshiTestCheckpoint.writeCombined(moshi: moshi, mimi: mimi, to: dir)

        let provider = try await MoshiDuplexProvider(directory: dir, modelID: "kyutai/moshiko-tiny")
        let info = await provider.info
        #expect(info.sampleRate == 24_000 && info.frameSamples == 1_920 && abs(info.frameStrideMs - 80.0) < 1e-6)

        let session = try await provider.startSession()
        let pcm = (0 ..< (1_920 * 2)).map { Float(0.35 * sin(2.0 * .pi * 260.0 * Double($0) / 24_000.0)) }
        let inputStream = DuplexAudioFrameChunker.streamFrames(from: pcm, sourceRate: 24_000, targetRate: 24_000, frameSamples: 1_920)
        var outputs: [DuplexFrameOutput] = []
        for try await step in await session.stream(inputStream) {
            outputs.append(step)
        }
        #expect(outputs.count == 2)
        #expect(outputs.allSatisfy { $0.pcmSamples.count == 1_920 && $0.userAudioCodes.count == 8 && $0.agentAudioCodes.count == 8 && $0.textToken != nil })
        await #expect(throws: BasaltError.self) {
            _ = try await session.step(DuplexFrameInput(pcmSamples: Array(repeating: 0, count: 1_920)))
        }

        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: TelemetryTracker())
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "org/mock-model"))
            .withDuplexSpeech(provider)
        let wavData = WAVEncoder.encode(samples: Array(pcm.prefix(1_920)), sampleRate: 24_000)

        try await Application(router: server.makeRouter()).test(.router) { client in
            let modelsRes = try await client.execute(uri: "/v1/audio/duplex/models", method: .get) { res in
                (res.status, Data(res.body.readableBytesView))
            }
            #expect(modelsRes.0 == .ok)
            let modelsJSON = try #require(JSONSerialization.jsonObject(with: modelsRes.1) as? [String: Any])
            let models = try #require(modelsJSON["models"] as? [[String: Any]])
            #expect(models.first?["model_id"] as? String == "kyutai/moshiko-tiny")

            let sseBody = #"{"audio":"\#(wavData.base64EncodedString())","format":"wav","stream_format":"sse"}"#
            let sseRes = try await client.execute(
                uri: "/v1/audio/duplex",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: sseBody)
            ) { res in (res.status, res.headers[.contentType], String(buffer: res.body)) }
            #expect(sseRes.0 == .ok && sseRes.1 == "text/event-stream")
            #expect(sseRes.2.contains("event: duplex.delta"))
            #expect(sseRes.2.contains("event: duplex.done"))

            let wavBody = #"{"audio":"\#(wavData.base64EncodedString())","format":"wav","stream_format":"audio"}"#
            let wavRes = try await client.execute(
                uri: "/v1/audio/duplex",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: wavBody)
            ) { res in (res.status, res.headers[.contentType], Data(res.body.readableBytesView)) }
            #expect(wavRes.0 == .ok && wavRes.1 == "audio/wav")
            let decoded = try WAVEncoder.decode(wavRes.2)
            #expect(decoded.sampleRate == 24_000 && decoded.samples.count == 1_920)
        }
    }

    @Test("BasaltSpeech DuplexAudioFrameChunker resamples 16 kHz audio and SpeechPipelineDuplexSession runs turn commits")
    func basaltSpeechChunkerAndPipelineSession() async throws {
        var chunker = DuplexAudioFrameChunker(sampleRate: 24_000, frameSamples: 1_920)
        let pcm16k = (0 ..< 1_600).map { Float(0.4 * sin(2.0 * .pi * 220.0 * Double($0) / 16_000.0)) }
        var frames = chunker.push(pcm16k, sourceRate: 16_000)
        if let tail = chunker.flush() { frames.append(tail) }
        #expect(frames.count == 2)
        #expect(frames.allSatisfy { $0.pcmSamples.count == 1_920 && $0.sampleRate == 24_000 })

        let pipeline = SpeechPipelineDuplexSession(
            sampleRate: 24_000,
            frameSamples: 1_920,
            synthesizer: SineSpeechSynthesizer(sampleRate: 24_000, chunkSizes: [240])
        )
        _ = try await pipeline.step(DuplexFrameInput(pcmSamples: frames[0].pcmSamples, vadOverride: 0.9, eotOverride: 0.1))
        _ = try await pipeline.step(DuplexFrameInput(pcmSamples: frames[0].pcmSamples, vadOverride: 0.9, eotOverride: 0.1))
        let committed = try await pipeline.step(DuplexFrameInput(pcmSamples: frames[1].pcmSamples, vadOverride: 0.05, eotOverride: 0.9))
        #expect(committed.turnDecision == .commitTurn(speakerId: 0))
        #expect(committed.pcmSamples.count == 240)
        await pipeline.close()
    }
}

private enum MoshiKyutaiFixtureBuilder {
    static func buildRealKyutaiWeights(
        from model: MoshiModel,
        extraTextRow: Bool,
        includeDepOutNorm: Bool,
        lmPrefix: String = ""
    ) throws -> [String: MLXArray] {
        var raw: [String: MLXArray] = [
            "mimi.encoder.init_conv.conv.weight": MLXArray.zeros([1], dtype: .float32),
            lmPrefix + "out_norm.alpha": model.outNorm.weight.reshaped(1, 1, -1),
        ]
        if let textLinear = model.textLinear {
            raw[lmPrefix + "text_linear.weight"] = textLinear.weight
        }
        let textW = model.textEmb.weight
        raw[lmPrefix + "text_emb.weight"] = extraTextRow
            ? concatenated([textW, MLXArray.zeros([1, textW.dim(1)], dtype: textW.dtype)], axis: 0)
            : textW
        let depTextW = model.depformer.depformerTextEmb.weight
        raw[lmPrefix + "depformer_text_emb.weight"] = extraTextRow
            ? concatenated([depTextW, MLXArray.zeros([1, depTextW.dim(1)], dtype: depTextW.dtype)], axis: 0)
            : depTextW
        if includeDepOutNorm {
            raw[lmPrefix + "depformer.out_norm.alpha"] = MLXArray.ones([1, 1, model.configuration.depformer.hiddenSize], dtype: .float32)
        }
        for (i, emb) in model.audioEmbs.enumerated() { raw[lmPrefix + "emb.\(i).weight"] = emb.weight }
        for (i, lin) in model.depformer.depformerIn.enumerated() { raw[lmPrefix + "depformer_in.\(i).weight"] = lin.weight }
        for (i, emb) in model.depformer.depformerEmb.enumerated() { raw[lmPrefix + "depformer_emb.\(i).weight"] = emb.weight }
        for (i, lin) in model.depformer.linears.enumerated() { raw[lmPrefix + "linears.\(i).weight"] = lin.weight }
        appendLayerWeights(from: model, lmPrefix: lmPrefix, into: &raw)
        return raw
    }

    private static func appendLayerWeights(from model: MoshiModel, lmPrefix: String, into raw: inout [String: MLXArray]) {
        for (i, layer) in model.transformer.enumerated() {
            let p = lmPrefix + "transformer.layers.\(i)."
            raw[p + "norm1.alpha"] = layer.inputLayernorm.weight.reshaped(1, 1, -1)
            raw[p + "norm2.alpha"] = layer.postAttentionLayernorm.weight.reshaped(1, 1, -1)
            raw[p + "self_attn.in_proj_weight"] = concatenated([layer.selfAttn.qProj.weight, layer.selfAttn.kProj.weight, layer.selfAttn.vProj.weight], axis: 0)
            raw[p + "self_attn.out_proj.weight"] = layer.selfAttn.oProj.weight
            raw[p + "gating.linear_in.weight"] = concatenated([layer.mlp.gateProj.weight, layer.mlp.upProj.weight], axis: 0)
            raw[p + "gating.linear_out.weight"] = layer.mlp.downProj.weight
        }
        for (l, dLayer) in model.depformer.layers.enumerated() {
            let p = lmPrefix + "depformer.layers.\(l)."
            raw[p + "norm1.alpha"] = dLayer.steps[0].inputLayernorm.weight.reshaped(1, 1, -1)
            raw[p + "norm2.alpha"] = dLayer.steps[0].postAttentionLayernorm.weight.reshaped(1, 1, -1)
            let inProjs = dLayer.steps.map { concatenated([$0.selfAttn.qProj.weight, $0.selfAttn.kProj.weight, $0.selfAttn.vProj.weight], axis: 0) }
            let outProjs = dLayer.steps.map { $0.selfAttn.oProj.weight }
            raw[p + "self_attn.in_proj_weight"] = concatenated(inProjs, axis: 0)
            raw[p + "self_attn.out_proj.weight"] = concatenated(outProjs, axis: 0)
            for (s, step) in dLayer.steps.enumerated() {
                raw[p + "gating.\(s).linear_in.weight"] = concatenated([step.mlp.gateProj.weight, step.mlp.upProj.weight], axis: 0)
                raw[p + "gating.\(s).linear_out.weight"] = step.mlp.downProj.weight
            }
        }
    }

    static func packQuantizedKyutaiWeights(from quantized: MoshiModel) -> [String: MLXArray] {
        let flat = Dictionary(uniqueKeysWithValues: quantized.parameters().flattened())
        var raw: [String: MLXArray] = ["out_norm.alpha": flat["out_norm.weight"]!.reshaped(1, 1, -1)]
        for (k, v) in flat {
            if k.hasPrefix("text_emb.") || k.hasPrefix("emb.") || k.hasPrefix("text_linear.") {
                raw[k] = v
            } else if k.hasPrefix("depformer.depformer_in.") || k.hasPrefix("depformer.depformer_emb.")
                || k.hasPrefix("depformer.depformer_text_emb.") || k.hasPrefix("depformer.linears.") {
                raw[String(k.dropFirst("depformer.".count))] = v
            }
        }
        packQuantizedTemporal(flat, layers: quantized.transformer.count, into: &raw)
        packQuantizedDepformer(flat, model: quantized, into: &raw)
        return raw
    }

    private static func packQuantizedTemporal(_ flat: [String: MLXArray], layers: Int, into raw: inout [String: MLXArray]) {
        for l in 0 ..< layers {
            let src = "transformer.\(l).", dst = "transformer.layers.\(l)."
            raw[dst + "norm1.alpha"] = flat[src + "input_layernorm.weight"]!.reshaped(1, 1, -1)
            raw[dst + "norm2.alpha"] = flat[src + "post_attention_layernorm.weight"]!.reshaped(1, 1, -1)
            for part in ["weight", "scales", "biases"] {
                raw[dst + "self_attn.in_proj.\(part)"] = concatenated([
                    flat[src + "self_attn.q_proj.\(part)"]!,
                    flat[src + "self_attn.k_proj.\(part)"]!,
                    flat[src + "self_attn.v_proj.\(part)"]!,
                ], axis: 0)
                raw[dst + "self_attn.out_proj.\(part)"] = flat[src + "self_attn.o_proj.\(part)"]!
                raw[dst + "gating.linear_in.\(part)"] = concatenated([
                    flat[src + "mlp.gate_proj.\(part)"]!,
                    flat[src + "mlp.up_proj.\(part)"]!,
                ], axis: 0)
                raw[dst + "gating.linear_out.\(part)"] = flat[src + "mlp.down_proj.\(part)"]!
            }
        }
    }

    private static func packQuantizedDepformer(_ flat: [String: MLXArray], model: MoshiModel, into raw: inout [String: MLXArray]) {
        let depQ = model.configuration.numAgentCodebooks
        for l in 0 ..< model.depformer.layers.count {
            let srcBase = "depformer.layers.\(l).", dst = "depformer.layers.\(l)."
            raw[dst + "norm1.alpha"] = flat[srcBase + "steps.0.input_layernorm.weight"]!.reshaped(1, 1, -1)
            raw[dst + "norm2.alpha"] = flat[srcBase + "steps.0.post_attention_layernorm.weight"]!.reshaped(1, 1, -1)
            for part in ["weight", "scales", "biases"] {
                let inSlices = (0 ..< depQ).map { s in
                    let sp = srcBase + "steps.\(s).self_attn."
                    return concatenated([flat[sp + "q_proj.\(part)"]!, flat[sp + "k_proj.\(part)"]!, flat[sp + "v_proj.\(part)"]!], axis: 0)
                }
                let outSlices = (0 ..< depQ).map { flat[srcBase + "steps.\($0).self_attn.o_proj.\(part)"]! }
                raw[dst + "self_attn.in_proj.\(part)"] = concatenated(inSlices, axis: 0)
                raw[dst + "self_attn.out_proj.\(part)"] = concatenated(outSlices, axis: 0)
                for s in 0 ..< depQ {
                    let mp = srcBase + "steps.\(s).mlp."
                    raw[dst + "gating.\(s).linear_in.\(part)"] = concatenated([flat[mp + "gate_proj.\(part)"]!, flat[mp + "up_proj.\(part)"]!], axis: 0)
                    raw[dst + "gating.\(s).linear_out.\(part)"] = flat[mp + "down_proj.\(part)"]!
                }
            }
        }
    }
}

extension MoshiDuplexAndParityTests {
    @Test("Real Kyutai Moshi checkpoint sanitizes 3D alpha norms, broadcasts depformer norms, supports +1 text row and optional depformer out_norm")
    func realKyutaiCheckpointPassesStrictVerifyAll() throws {
        let source = try #require(try TinyModel.make(.moshi) as? MoshiModel)
        let target = MoshiModel(source.configuration)
        let kyutai = try MoshiKyutaiFixtureBuilder.buildRealKyutaiWeights(from: source, extraTextRow: true, includeDepOutNorm: false)
        let sanitized = target.sanitize(weights: kyutai)

        #expect(target.depformer.outNorm == nil)
        #expect(target.textEmb.weight.dim(0) == source.configuration.textVocabSize + 1)
        #expect(target.depformer.depformerTextEmb.weight.dim(0) == source.configuration.textVocabSize + 1)
        #expect(sanitized["depformer.layers.0.steps.7.input_layernorm.weight"]?.shape == [source.configuration.depformer.hiddenSize])
        try target.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)

        let cache = try target.newCache(parameters: nil)
        let extraToken = Int32(source.configuration.textVocabSize)
        let step = target.stepFrame(
            textToken: MLXArray([extraToken]),
            agentAudioCodes: MLXArray.zeros([1, 8], dtype: .int32),
            userAudioCodes: MLXArray.zeros([1, 8], dtype: .int32),
            cache: cache
        )
        eval(step.textToken, step.agentAudioCodes)
        #expect(step.agentAudioCodes.shape == [1, 8])

        let withOutNormTarget = MoshiModel(source.configuration)
        let withOutNormRaw = try MoshiKyutaiFixtureBuilder.buildRealKyutaiWeights(from: source, extraTextRow: false, includeDepOutNorm: true)
        let withOutNormSanitized = withOutNormTarget.sanitize(weights: withOutNormRaw)
        #expect(withOutNormTarget.depformer.outNorm != nil)
        try withOutNormTarget.update(parameters: ModuleParameters.unflattened(withOutNormSanitized), verify: .all)

        let tiedJSON = TinyModel.Family.moshiConfig.replacingOccurrences(of: "\"tie_word_embeddings\": false", with: "\"tie_word_embeddings\": true")
        let tiedModel = try MoshiModel(configurationData: Data(tiedJSON.utf8))
        var tiedRaw = try MoshiKyutaiFixtureBuilder.buildRealKyutaiWeights(from: source, extraTextRow: false, includeDepOutNorm: false, lmPrefix: "lm.")
        tiedRaw["lm.text_linear.scales"] = MLXArray.ones([source.configuration.textVocabSize, 2], dtype: .float32)
        let tiedSanitized = tiedModel.sanitize(weights: tiedRaw)
        #expect(!tiedSanitized.keys.contains { $0.hasPrefix("text_linear.") })
        try tiedModel.update(parameters: ModuleParameters.unflattened(tiedSanitized), verify: .all)
    }

    @Test("Quantized Moshi loading preserves uint32 packed weights and updates array-indexed quantized modules")
    func quantizedMoshiStrictLoadPreservesDtypesAndArrayModules() throws {
        let source = try #require(try TinyModel.make(.moshi) as? MoshiModel)
        MLXNN.quantize(model: source, groupSize: 32, bits: 4)
        eval(source)

        let packed = MoshiKyutaiFixtureBuilder.packQuantizedKyutaiWeights(from: source)
        let target = MoshiModel(source.configuration)
        let sanitized = target.sanitize(weights: packed)
        #expect(target.textEmb is QuantizedEmbedding)
        #expect(target.audioEmbs.allSatisfy { $0 is QuantizedEmbedding })
        #expect(target.depformer.depformerIn.allSatisfy { $0 is QuantizedLinear })
        #expect(target.depformer.depformerEmb.allSatisfy { $0 is QuantizedEmbedding })
        #expect(target.depformer.linears.allSatisfy { $0 is QuantizedLinear })

        let expected = Dictionary(uniqueKeysWithValues: target.parameters().flattened())
        try TTSStrictWeightLoader.applyStrictUpdates(
            expected: expected,
            mapped: sanitized,
            into: target,
            family: "moshi",
            path: "quantized-test"
        )
        #expect(target.textEmb.weight.dtype == .uint32)
        #expect(target.audioEmbs[0].weight.dtype == .uint32)
        #expect(target.depformer.linears[0].weight.dtype == .uint32)

        let cache = try target.newCache(parameters: nil)
        let step = target.stepFrame(
            textToken: MLXArray([Int32(1)]),
            agentAudioCodes: MLXArray.zeros([1, 8], dtype: .int32),
            userAudioCodes: MLXArray.zeros([1, 8], dtype: .int32),
            cache: cache
        )
        eval(step.textToken, step.agentAudioCodes)
        #expect(step.agentAudioCodes.shape == [1, 8])
    }

    @Test("MoshiModel.newCache honors kvBits and maxKVSize, sampling seed advances per frame, and depformerHeadDim decodes")
    func moshiCacheParametersSamplingProgressionAndDepformerHeadDim() throws {
        let model = try #require(try TinyModel.make(.moshi) as? MoshiModel)
        let rotatingCache = try model.newCache(parameters: GenerateParameters(maxKVSize: 32))
        #expect(rotatingCache.count == model.configuration.numHiddenLayers)
        #expect(rotatingCache.allSatisfy { ($0 as? RotatingKVCache)?.maxSize == 32 })
        #expect(throws: (any Error).self) {
            _ = try model.newCache(parameters: GenerateParameters(maxKVSize: 0))
        }

        let qConfigJSON = TinyModel.Family.moshiConfig
            .replacingOccurrences(of: "\"num_attention_heads\": 4", with: "\"num_attention_heads\": 2")
            .replacingOccurrences(of: "\"head_dim\": 16", with: "\"head_dim\": 32")
        let qModel = try MoshiModel(configurationData: Data(qConfigJSON.utf8))
        let qParams = GenerateParameters(kvBits: 4, kvGroupSize: 32, quantizedKVStart: 0)
        var quantCache = try qModel.newCache(parameters: qParams)
        let prompt = MLXArray([Int32(1), 5, 11, 17]).reshaped(1, 4)
        _ = qModel(prompt, cache: quantCache)
        maybeQuantizeKVCache(cache: &quantCache, kvBits: 4, kvGroupSize: 32, quantizedKVStart: 0)
        #expect(quantCache.allSatisfy { $0 is QuantizedKVCacheProtocol })
        let qNext = qModel(MLXArray([Int32(9)]).reshaped(1, 1), cache: quantCache)
        eval(qNext)
        #expect(!any(isNaN(qNext)).item(Bool.self))

        let sampling = MoshiStepSampling(temperature: 1.0, topK: 0, seed: 42)
        let flatLogits = MLXArray.zeros([1, 256], dtype: .float32)
        let draws = (0 ..< 6).map { sampling.sample(flatLogits, stepOffset: $0 * 9).item(Int32.self) }
        #expect(Set(draws).count > 1)

        let flatJSON = """
        {"model_type":"moshi","vocab_size":256,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"head_dim":16,
         "depformer_dim":32,"depformer_num_layers":2,"depformer_num_heads":4,"depformer_head_dim":16}
        """
        let flatCfg = try JSONDecoder.json5().decode(MoshiConfiguration.self, from: Data(flatJSON.utf8)).validated()
        #expect(flatCfg.depformer.headDim == 16)

        let partialNested = #"{"depformer_dim":64,"depformer_head_dim":16}"#
        let nestedDep = try JSONDecoder.json5().decode(MoshiDepformerConfiguration.self, from: Data(partialNested.utf8))
        #expect(nestedDep.hiddenSize == 64 && nestedDep.headDim == 16 && nestedDep.numHiddenLayers == 6 && nestedDep.weightsPerStep)
    }
}
