import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("Flux3KleinRealWeight")
struct Flux3KleinRealWeightTests {
    @Test("Configuration defaults and validation guards")
    func configurationValidation() throws {
        let cfg = Flux3KleinConfiguration()
        #expect(cfg.innerDim == 3072)
        #expect(cfg.ffHiddenDim == 9216)
        #expect(cfg.flowMap == true)
        #expect(try cfg.validated().inChannels == 128)

        var bad = cfg
        bad.axesDimsRope = [32, 32]
        #expect(throws: BasaltError.self) { _ = try bad.validated() }

        var badTime = cfg
        badTime.timestepChannels = 3
        #expect(throws: BasaltError.self) { _ = try badTime.validated() }
    }

    @Test("Sanitizer strips prefixes maps attention out and gates flowMap keys")
    func sanitizerBehavior() {
        let cfgFlow = Flux3KleinConfiguration {
            $0.numLayers = 1
            $0.numSingleLayers = 1
            $0.flowMap = true
        }
        let raw: [String: MLXArray] = [
            "transformer.x_embedders.image.weight": MLXArray.zeros([8, 4]),
            "model.mode_blocks.image.0.attn.to_out.0.weight": MLXArray.zeros([8, 8]),
            "mode_blocks.image.1.attn.to_q.weight": MLXArray.zeros([8, 8]),
            "single_transformer_blocks.1.attn.to_q.weight": MLXArray.zeros([8, 8]),
            "target_timestep_embedder.linear_1.weight": MLXArray.zeros([8, 4]),
            "vae.encoder.conv_in.weight": MLXArray.zeros([4, 3, 3, 3]),
            "model.language_model.layers.0.self_attn.q_proj.weight": MLXArray.zeros([8, 8]),
            "rope.inv_freq": MLXArray.zeros([4]),
        ]
        let sanitizedFlow = Flux3KleinSanitizer.sanitizeTransformerWeights(raw, config: cfgFlow)
        #expect(sanitizedFlow["x_embedders.image.weight"] != nil)
        #expect(sanitizedFlow["mode_blocks.image.0.attn.to_out.weight"] != nil)
        #expect(sanitizedFlow["target_timestep_embedder.linear_1.weight"] != nil)
        #expect(sanitizedFlow["mode_blocks.image.1.attn.to_q.weight"] == nil)
        #expect(sanitizedFlow["single_transformer_blocks.1.attn.to_q.weight"] == nil)
        #expect(sanitizedFlow["vae.encoder.conv_in.weight"] == nil)
        #expect(sanitizedFlow["model.language_model.layers.0.self_attn.q_proj.weight"] == nil)
        #expect(sanitizedFlow["rope.inv_freq"] == nil)

        var cfgNoFlow = cfgFlow
        cfgNoFlow.flowMap = false
        let sanitizedBase = Flux3KleinSanitizer.sanitizeTransformerWeights(raw, config: cfgNoFlow)
        #expect(sanitizedBase["target_timestep_embedder.linear_1.weight"] == nil)
        #expect(Flux3KleinSanitizer.sanitizeTextEncoderKey("model.language_model.layers.3.mlp.gate_proj.weight") == "model.layers.3.mlp.gate_proj.weight")
        #expect(Flux3KleinSanitizer.sanitizeTextEncoderKey("model.language_model.layers.32.mlp.gate_proj.weight") == nil)
    }

    @Test("Forward T2I and I2I velocity matches independent reference math and pack round-trip")
    func forwardReferenceParity() throws {
        let cfg = Flux3TestFixtures.tinyConfig()
        let model = withRandomState(MLXRandom.RandomState(seed: 12591)) { Flux3KleinModel(cfg) }
        let x = MLXArray(Array(0 ..< 64).map { Float($0) * 0.015 - 0.4 }).reshaped(1, 4, 16)
        let imgIDs = Flux3PosEmbed.buildImageIDs(height: 2, width: 2, streamIndex: 0)
        let txt = MLXArray(Array(0 ..< 24).map { Float($0) * 0.02 - 0.2 }).reshaped(1, 2, 12)
        let txtIDs = Flux3PosEmbed.buildTextIDs(length: 2)
        let cond = MLXArray(Array(0 ..< 64).map { Float($0) * 0.01 + 0.1 }).reshaped(1, 4, 16)
        let condIDs = Flux3PosEmbed.buildImageIDs(height: 2, width: 2, streamIndex: 1)
        let reqT2I = Flux3ForwardRequest(
            hiddenStates: x, imgIDs: imgIDs, encoderHiddenStates: txt, txtIDs: txtIDs,
            timestep: MLXArray([Float(0.65)]), conditioning: .init(targetTimestep: MLXArray([Float(0.10)]))
        )
        verifyVelocityMatches(model: model, config: cfg, req: reqT2I)

        let reqI2I = Flux3ForwardRequest(
            hiddenStates: x, imgIDs: imgIDs, encoderHiddenStates: txt, txtIDs: txtIDs,
            timestep: MLXArray([Float(0.65)]),
            conditioning: .init(targetTimestep: MLXArray([Float(0.10)]), hiddenStates: cond, ids: condIDs)
        )
        verifyVelocityMatches(model: model, config: cfg, req: reqI2I)

        let grid = MLXArray(Array(0 ..< 32).map { Float($0) }).reshaped(1, 4, 4, 2)
        let unpacked = Flux3KleinModel.unpackLatents(Flux3KleinModel.packLatents(grid), height: 4, width: 4)
        #expect(Float(max(abs(unpacked - grid)).item(Float.self)) < 1e-6)
    }

    private func verifyVelocityMatches(model: Flux3KleinModel, config: Flux3KleinConfiguration, req: Flux3ForwardRequest) {
        let actual = model.predictVelocity(req).asType(.float32)
        let reference = Flux3ReferenceMath.predictVelocity(model: model, config: config, req: req)
        eval(actual, reference)
        #expect(Float(max(abs(actual - reference)).item(Float.self)) < 1e-4)
    }

    @Test("Strict load from sharded transformer directory, UniversalSourceReader, and Introspector")
    func strictLoadSourceReaderAndIntrospector() async throws {
        let dir = try Flux3TestFixtures.writeTinyDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        #expect(Flux3KleinLoader.isRealFlux3Directory(dir))
        let cfg = try Flux3KleinConfiguration.load(from: dir)
        let (model, report) = try Flux3KleinLoader.loadTransformer(directory: dir, config: cfg)
        #expect(report.loadedParameterCount == report.modelParameterCount)
        #expect(report.loadedParameterCount > 0)
        #expect(model(MLXArray([Int32(1), Int32(2)]).reshaped(1, 2), cache: nil).dim(-1) == cfg.inChannels)

        let container = try await Flux3KleinLoader.loadContainer(from: dir)
        #expect(container != nil)

        let legacyDir = try Flux3TestFixtures.writeLegacyKleinDirectory()
        defer { try? FileManager.default.removeItem(at: legacyDir) }
        #expect(!Flux3KleinLoader.isRealFlux3Directory(legacyDir))
        await #expect(throws: BasaltError.self) {
            _ = try await ImageSynthesizerLoader.load(identifier: "black-forest-labs/flux-3-image-klein", directory: legacyDir)
        }

        let realSynth = try await ImageSynthesizerLoader.load(identifier: "black-forest-labs/flux-3-image-klein", directory: dir)
        #expect((realSynth as? Flux3KleinSynthesizer) != nil)
        let probe = try await ImageSynthesizerLoader.probeImageSynthesizer(realSynth)
        #expect(!probe.imageData.isEmpty)

        let detected = try UniversalSourceReader.detect(at: dir)
        #expect(detected.format == "dense:bf16" || detected.format == "dense:f32")
        let outDir = dir.appending(component: "dense_export")
        let summary = try await UniversalSourceReader.exportCanonicalDense(from: dir, to: outDir, dtype: .bfloat16)
        #expect(summary.outputTensors == report.modelParameterCount)

        let topology = try TensorTopologyScanner().scan(directory: dir)
        let spec = try ArchitectureIntrospector().validateFailClosed(topology)
        #expect(spec.outcome.unmappedTensors.isEmpty)
        #expect(spec.backbone.dimensions.dModel == cfg.innerDim)
        #expect(ModelCapabilities.of(modelType: "flux3_klein")?.verified.isEmpty == true)
        let hf = HFReadinessClassifier.classify(
            entry: HFRepoSnapshotEntry(
                id: "black-forest-labs/flux-3-image-klein",
                metadata: HFRepoMetadata(modelType: "flux3_klein", tags: ["safetensors"])
            )
        )
        #expect(hf == .go)
    }
}

private enum Flux3ReferenceMath {
    private struct BlockContext {
        let params: [String: MLXArray]
        let mod: (MLXArray, MLXArray, MLXArray)
        let rope: (cos: MLXArray, sin: MLXArray)
        let config: Flux3KleinConfiguration
    }

    private struct SinglePhaseInputs {
        let img: MLXArray
        let cond: MLXArray?
        let txt: MLXArray
        let vecs: (img: MLXArray, ctx: MLXArray)
    }

    static func predictVelocity(model: Flux3KleinModel, config: Flux3KleinConfiguration, req: Flux3ForwardRequest) -> MLXArray {
        let params = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let (imgVec, ctxVec) = computeConditioning(params: params, req: req, config: config)
        var img = linear(req.hiddenStates.asType(.float32), weight: params["x_embedders.image.weight"]!)
        var cond = req.condHiddenStates.map { linear($0.asType(.float32), weight: params["x_embedders.image_cond.weight"]!) }
        var txt = linear(req.encoderHiddenStates.asType(.float32), weight: params["context_embedder.weight"]!)
        let eImg = modVec(params["early_stream_modulations.image.linear.weight"]!, vec: imgVec)
        let eTxt = modVec(params["early_stream_modulations.txt.linear.weight"]!, vec: ctxVec)
        let eCond = cond != nil ? modVec(params["early_stream_modulations.image_cond.linear.weight"]!, vec: ctxVec) : nil
        let imgRoPE = Flux3PosEmbed.frequencies(ids: req.imgIDs, axesDims: config.axesDimsRope, theta: config.ropeTheta)
        let txtRoPE = Flux3PosEmbed.frequencies(ids: req.txtIDs, axesDims: config.axesDimsRope, theta: config.ropeTheta)
        let condRoPE = req.condIDs.map { Flux3PosEmbed.frequencies(ids: $0, axesDims: config.axesDimsRope, theta: config.ropeTheta) }
        for idx in 0 ..< config.numLayers {
            img = runBlock(img, prefix: "mode_blocks.image.\(idx)", ctx: BlockContext(params: params, mod: eImg, rope: imgRoPE, config: config))
            if let c = cond, let cm = eCond, let cr = condRoPE {
                cond = runBlock(c, prefix: "mode_blocks.image_cond.\(idx)", ctx: BlockContext(params: params, mod: cm, rope: cr, config: config))
            }
            txt = runBlock(txt, prefix: "txt_mode_blocks.\(idx)", ctx: BlockContext(params: params, mod: eTxt, rope: txtRoPE, config: config))
        }
        return runSinglePhase(SinglePhaseInputs(img: img, cond: cond, txt: txt, vecs: (imgVec, ctxVec)), params: params, req: req, config: config)
    }

    private static func computeConditioning(
        params: [String: MLXArray], req: Flux3ForwardRequest, config: Flux3KleinConfiguration
    ) -> (MLXArray, MLXArray) {
        var imgVec = timestepEmbed(params: params, prefix: "timestep_embedder", t: req.timestep, dim: config.timestepChannels)
        var ctxVec = timestepEmbed(params: params, prefix: "timestep_embedder", t: MLXArray.zeros(like: req.timestep), dim: config.timestepChannels)
        if config.flowMap {
            let tTarget = req.targetTimestep ?? MLXArray.zeros(like: req.timestep)
            let targetVec = timestepEmbed(params: params, prefix: "target_timestep_embedder", t: tTarget, dim: config.timestepChannels)
            imgVec = imgVec + targetVec
            ctxVec = ctxVec + targetVec
        }
        return (imgVec, ctxVec)
    }

    private static func runSinglePhase(
        _ input: SinglePhaseInputs,
        params: [String: MLXArray],
        req: Flux3ForwardRequest,
        config: Flux3KleinConfiguration
    ) -> MLXArray {
        let d = config.innerDim
        let sImg = modVec(params["single_stream_modulations.image.linear.weight"]!, vec: input.vecs.img)
        let sTxt = modVec(params["single_stream_modulations.txt.linear.weight"]!, vec: input.vecs.ctx)
        var tokList = [input.img]
        var idList = [req.imgIDs]
        var shiftList = [broadcast(sImg.0, to: [1, input.img.dim(1), d])]
        var scaleList = [broadcast(sImg.1, to: [1, input.img.dim(1), d])]
        var gateList = [broadcast(sImg.2, to: [1, input.img.dim(1), d])]
        if let c = input.cond, let cid = req.condIDs {
            let sCond = modVec(params["single_stream_modulations.image_cond.linear.weight"]!, vec: input.vecs.ctx)
            tokList.append(c)
            idList.append(cid)
            shiftList.append(broadcast(sCond.0, to: [1, c.dim(1), d]))
            scaleList.append(broadcast(sCond.1, to: [1, c.dim(1), d]))
            gateList.append(broadcast(sCond.2, to: [1, c.dim(1), d]))
        }
        tokList.append(input.txt)
        idList.append(req.txtIDs)
        shiftList.append(broadcast(sTxt.0, to: [1, input.txt.dim(1), d]))
        scaleList.append(broadcast(sTxt.1, to: [1, input.txt.dim(1), d]))
        gateList.append(broadcast(sTxt.2, to: [1, input.txt.dim(1), d]))

        var single = concatenated(tokList, axis: 1)
        let sMod = (concatenated(shiftList, axis: 1), concatenated(scaleList, axis: 1), concatenated(gateList, axis: 1))
        let singleRoPE = Flux3PosEmbed.frequencies(ids: concatenated(idList, axis: 0), axesDims: config.axesDimsRope, theta: config.ropeTheta)
        let blockCtx = BlockContext(params: params, mod: sMod, rope: singleRoPE, config: config)
        for idx in 0 ..< config.numSingleLayers {
            single = runBlock(single, prefix: "single_transformer_blocks.\(idx)", ctx: blockCtx)
        }
        let imgOut = single[0..., ..<input.img.dim(1), 0...]
        let outMod = linear(MLXNN.silu(input.vecs.img), weight: params["norm_out.linear.weight"]!).expandedDimensions(axis: 1).split(parts: 2, axis: -1)
        let normed = layerNorm(imgOut, eps: 1e-6) * (1.0 + outMod[0]) + outMod[1]
        return linear(normed, weight: params["proj_out.weight"]!)
    }

    private static func linear(_ x: MLXArray, weight: MLXArray) -> MLXArray {
        matmul(x, weight.asType(.float32).transposed(1, 0))
    }

    private static func layerNorm(_ x: MLXArray, eps: Float) -> MLXArray {
        let m = mean(x, axis: -1, keepDims: true)
        let centered = x - m
        let v = mean(centered * centered, axis: -1, keepDims: true)
        return centered / sqrt(v + eps)
    }

    private static func rmsNorm(_ x: MLXArray, weight: MLXArray, eps: Float) -> MLXArray {
        let v = mean(x * x, axis: -1, keepDims: true)
        return (x / sqrt(v + eps)) * weight.asType(.float32)
    }

    private static func timestepEmbed(params: [String: MLXArray], prefix: String, t: MLXArray, dim: Int) -> MLXArray {
        let half = dim / 2
        let freqs = (0 ..< half).map { Float(exp(-log(10_000.0) * Double($0) / Double(half))) }
        let args = (t.asType(.float32) * 1000.0).reshaped(-1, 1) * MLXArray(freqs).reshaped(1, half)
        let emb = concatenated([MLX.cos(args), MLX.sin(args)], axis: -1)
        let h = MLXNN.silu(linear(emb, weight: params["\(prefix).linear_1.weight"]!))
        return linear(h, weight: params["\(prefix).linear_2.weight"]!)
    }

    private static func modVec(_ weight: MLXArray, vec: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let parts = linear(MLXNN.silu(vec), weight: weight).expandedDimensions(axis: 1).split(parts: 3, axis: -1)
        return (parts[0], parts[1], parts[2])
    }

    private static func runBlock(_ x: MLXArray, prefix: String, ctx: BlockContext) -> MLXArray {
        let xMod = (1.0 + ctx.mod.1) * layerNorm(x, eps: 1e-6) + ctx.mod.0
        let b = xMod.dim(0)
        let l = xMod.dim(1)
        let h = ctx.config.numAttentionHeads
        let d = ctx.config.attentionHeadDim
        let q = Flux3PosEmbed.applyRoPE(
            rmsNorm(linear(xMod, weight: ctx.params["\(prefix).attn.to_q.weight"]!).reshaped(b, l, h, d).transposed(0, 2, 1, 3), weight: ctx.params["\(prefix).attn.norm_q.weight"]!, eps: 1e-6),
            cos: ctx.rope.cos, sin: ctx.rope.sin
        )
        let k = Flux3PosEmbed.applyRoPE(
            rmsNorm(linear(xMod, weight: ctx.params["\(prefix).attn.to_k.weight"]!).reshaped(b, l, h, d).transposed(0, 2, 1, 3), weight: ctx.params["\(prefix).attn.norm_k.weight"]!, eps: 1e-6),
            cos: ctx.rope.cos, sin: ctx.rope.sin
        )
        let v = linear(xMod, weight: ctx.params["\(prefix).attn.to_v.weight"]!).reshaped(b, l, h, d).transposed(0, 2, 1, 3)
        let scores = softmax(matmul(q, k.transposed(0, 1, 3, 2)) / Float(d).squareRoot(), axis: -1)
        let attnOut = linear(matmul(scores, v).transposed(0, 2, 1, 3).reshaped(b, l, h * d), weight: ctx.params["\(prefix).attn.to_out.weight"]!)
        let ffIn = linear(xMod, weight: ctx.params["\(prefix).ff.linear_in.weight"]!).split(parts: 2, axis: -1)
        let ffOut = linear(MLXNN.silu(ffIn[0]) * ffIn[1], weight: ctx.params["\(prefix).ff.linear_out.weight"]!)
        return x + ctx.mod.2 * (attnOut + ffOut)
    }
}

private enum Flux3TestFixtures {
    static func tinyConfig() -> Flux3KleinConfiguration {
        Flux3KleinConfiguration {
            $0.inChannels = 16
            $0.condInChannels = 16
            $0.numLayers = 1
            $0.numSingleLayers = 1
            $0.attentionHeadDim = 8
            $0.numAttentionHeads = 2
            $0.jointAttentionDim = 12
            $0.timestepChannels = 8
            $0.mlpRatio = 2.0
            $0.axesDimsRope = [2, 2, 2, 2]
            $0.ropeTheta = 10_000.0
            $0.flowMap = true
        }
    }

    static func writeTinyDirectory() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appending(component: "flux3-real-\(UUID().uuidString)")
        let tfDir = root.appending(component: "transformer")
        try FileManager.default.createDirectory(at: tfDir, withIntermediateDirectories: true)
        let cfg = tinyConfig()
        try JSONEncoder().encode(cfg).write(to: tfDir.appending(component: "config.json"))
        let model = withRandomState(MLXRandom.RandomState(seed: 12591)) { Flux3KleinModel(cfg) }
        var arrays: [String: MLXArray] = [:]
        for (k, v) in model.parameters().flattened() {
            let ckptKey = k.replacingOccurrences(of: ".attn.to_out.", with: ".attn.to_out.0.")
            arrays[ckptKey] = v.dtype.isFloatingPoint ? v.asType(.bfloat16) : v
        }
        let keys = Array(arrays.keys.sorted())
        let mid = keys.count / 2
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: keys[..<mid].map { ($0, arrays[$0]!) }), url: tfDir.appending(component: "diffusion_pytorch_model-00001-of-00002.safetensors"))
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: keys[mid...].map { ($0, arrays[$0]!) }), url: tfDir.appending(component: "diffusion_pytorch_model-00002-of-00002.safetensors"))
        var weightMap: [String: String] = [:]
        for k in keys[..<mid] { weightMap[k] = "diffusion_pytorch_model-00001-of-00002.safetensors" }
        for k in keys[mid...] { weightMap[k] = "diffusion_pytorch_model-00002-of-00002.safetensors" }
        try JSONSerialization.data(withJSONObject: ["weight_map": weightMap], options: [.sortedKeys])
            .write(to: tfDir.appending(component: "diffusion_pytorch_model.safetensors.index.json"))
        return root
    }

    static func writeLegacyKleinDirectory() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appending(component: "flux3-legacy-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let cfgData = Data(#"{"model_type":"flux3_klein","hidden_size":32,"num_layers":1,"num_attention_heads":2,"latent_channels":4,"text_embed_dim":16}"#.utf8)
        try cfgData.write(to: root.appending(component: "config.json"))
        return root
    }
}
