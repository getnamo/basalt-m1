import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum ThetaTestFixtures {
    static let upstreamRootConfig = """
        {
          "model_type": "theta",
          "pipeline_class": "WeightSpacePipeline",
          "model_config": "model/config.json"
        }
        """

    static let upstreamModelConfig = """
        {
          "d_model": 3072,
          "num_layers": 14
        }
        """

    static func makeTempDirectory(prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func referenceRMSNorm(_ x: MLXArray, weight: MLXArray, eps: Float = 1e-6) -> MLXArray {
        let x32 = x.asType(.float32)
        let rms = rsqrt(mean(x32 * x32, axis: -1, keepDims: true) + eps)
        return (x32 * rms * weight.asType(.float32)).asType(x.dtype)
    }

    static func referenceBlockForward(_ block: ThetaBlock, x: MLXArray, condition: MLXArray?) -> MLXArray {
        let mod = condition.map { block.adaln?($0) } ?? nil
        let h1 = if let mod {
            block.ln1(x) * (MLXArray(Float(1), dtype: mod[1].dtype) + mod[1]) + mod[0]
        } else {
            block.ln1(x)
        }
        let batch = h1.dim(0)
        let seqLen = h1.dim(1)
        let heads = block.attn.numHeads
        let headDim = block.attn.headDim
        let qkv = block.attn.cAttn(h1).split(parts: 3, axis: -1)
        let q = referenceRMSNorm(qkv[0].reshaped(batch, seqLen, heads, headDim).transposed(0, 2, 1, 3), weight: block.attn.qNorm.weight)
        let k = referenceRMSNorm(qkv[1].reshaped(batch, seqLen, heads, headDim).transposed(0, 2, 1, 3), weight: block.attn.kNorm.weight)
        let v = qkv[2].reshaped(batch, seqLen, heads, headDim).transposed(0, 2, 1, 3)
        let scores = matmul(q, k.transposed(0, 1, 3, 2)) * (1.0 / Float(headDim).squareRoot())
        let probs = softmax(scores.asType(.float32), axis: -1).asType(v.dtype)
        let attnOut = block.attn.cProj(matmul(probs, v).transposed(0, 2, 1, 3).reshaped(batch, seqLen, block.attn.dModel))
        let mid = if let mod { x + mod[2] * attnOut } else { x + attnOut }
        let h2 = if let mod {
            block.ln2(mid) * (MLXArray(Float(1), dtype: mod[4].dtype) + mod[4]) + mod[3]
        } else {
            block.ln2(mid)
        }
        let mlpOut = block.mlp.cProj(gelu(block.mlp.cFc(h2)))
        return if let mod { mid + mod[5] * mlpOut } else { mid + mlpOut }
    }

    static func deterministicRoundTrip(_ theta: ThetaModel, seed: UInt64 = 99) -> [Float] {
        let kSplit = MLXRandom.split(key: MLXRandom.key(seed), into: 2)
        let tokens = MLXRandom.normal([1, 4, 256], dtype: .float32, key: kSplit[0])
        let pos = MLXArray([Int32(0), 0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0], [1, 4, 3])
        let lape = MLXRandom.normal([1, 4, 512], dtype: .float32, key: kSplit[1])
        let latents = theta.encode(tokens: tokens, positions: pos, lape: lape)
        let decoded = theta.decode(latents: latents, positions: pos, lape: lape)
        eval(decoded)
        return decoded.asType(.float32).asArray(Float.self)
    }
}

@Suite("Theta weight-space autoencoder (weightspacelabs/theta-3B) config, tokenizer, model, and registries (#1258)", .serialized)
struct ThetaModelTests {

    @Test("ThetaConfiguration decodes upstream root + model/config.json layout and rejects invalid configs and path traversal")
    func configurationLoadingAndValidation() throws {
        let dir = try ThetaTestFixtures.makeTempDirectory(prefix: "theta-cfg")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir.appending(component: "model"), withIntermediateDirectories: true)
        try Data(ThetaTestFixtures.upstreamRootConfig.utf8).write(to: dir.appending(component: "config.json"))
        try Data(ThetaTestFixtures.upstreamModelConfig.utf8).write(to: dir.appending(path: "model/config.json"))

        let loaded = try ThetaConfiguration.load(from: dir)
        #expect(loaded.modelType == "theta")
        #expect(loaded.dModel == 3072)
        #expect(loaded.numLayers == 14)
        #expect(loaded.numAttentionHeads == 24)
        #expect(loaded.headDim == 128)
        #expect(loaded.mlpIntermediateSize == 12_288)
        #expect(loaded.inputDim == 256)
        #expect(loaded.latentDim == 128)
        #expect(loaded.conditionDim == 128)
        #expect(loaded.signalDims.description == 512)
        #expect(loaded.signalDims.lape == 512)

        let badDim = #"{"model_type":"theta","d_model":300,"num_layers":2}"#
        #expect(throws: BasaltError.self) {
            _ = try JSONDecoder.json5().decode(ThetaConfiguration.self, from: Data(badDim.utf8)).validated()
        }
        let badPad = TinyModel.Family.theta.config.replacingOccurrences(of: #""pad_windows":true"#, with: #""pad_windows":false"#)
        #expect(throws: BasaltError.self) {
            _ = try JSONDecoder.json5().decode(ThetaConfiguration.self, from: Data(badPad.utf8)).validated()
        }

        let traversalDir = try ThetaTestFixtures.makeTempDirectory(prefix: "theta-trav")
        defer { try? FileManager.default.removeItem(at: traversalDir) }
        let travJSON = #"{"model_type":"theta","model_config":"../outside.json"}"#
        try Data(travJSON.utf8).write(to: traversalDir.appending(component: "config.json"))
        #expect(throws: BasaltError.self) {
            _ = try ThetaConfiguration.load(from: traversalDir)
        }

        let hubRoot = try ThetaTestFixtures.makeTempDirectory(prefix: "models--theta-hf")
        defer { try? FileManager.default.removeItem(at: hubRoot) }
        let blobs = hubRoot.appending(component: "blobs")
        let snap = hubRoot.appending(path: "snapshots/rev1")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snap.appending(component: "model"), withIntermediateDirectories: true)
        try Data(ThetaTestFixtures.upstreamRootConfig.utf8).write(to: blobs.appending(component: "rootblob"))
        try Data(ThetaTestFixtures.upstreamModelConfig.utf8).write(to: blobs.appending(component: "modelblob"))
        try FileManager.default.createSymbolicLink(atPath: snap.appending(component: "config.json").path, withDestinationPath: "../../blobs/rootblob")
        try FileManager.default.createSymbolicLink(atPath: snap.appending(path: "model/config.json").path, withDestinationPath: "../../../blobs/modelblob")
        let hfTheta = try ThetaConfiguration.load(from: snap)
        #expect(hfTheta.dModel == 3072 && hfTheta.numLayers == 14)
    }

    @Test("ThetaTokenizer matches Python tuple strings, packed/wide slicing, windowing, detokenize, and signal normalization")
    func tokenizerAndWindowingRoundTrip() throws {
        #expect(ThetaTokenizer.layerString(key: "bias", shape: [1]) == "name: bias, shape: (1,)")
        #expect(ThetaTokenizer.layerString(key: "proj.weight", shape: [3072, 128]) == "name: proj.weight, shape: (3072, 128)")

        let key = MLXRandom.key(12582)
        let keys = MLXRandom.split(key: key, into: 4)
        let t0 = MLXRandom.normal([12], dtype: .float32, key: keys[0])
        let t1 = MLXRandom.normal([64, 2], dtype: .float32, key: keys[1])
        let t2 = MLXRandom.normal([3, 300], dtype: .float32, key: keys[2])
        let t3 = MLXRandom.normal([2, 3, 2, 2], dtype: .float16, key: keys[3])
        let state: [(key: String, array: MLXArray)] = [
            ("norm.bias", t0),
            ("narrow.weight", t1),
            ("wide.weight", t2),
            ("conv.weight", t3),
        ]

        let tokenized = try ThetaTokenizer.tokenize(state)
        #expect(tokenized.tokens.shape == [10, 256])
        #expect(tokenized.positions.shape == [10, 3])
        let windows = try ThetaTokenizer.makeWindows(from: tokenized, windowSize: 6)
        #expect(windows.count == 2)
        #expect(windows[0].tokens.shape == [6, 256] && windows[1].tokens.shape == [6, 256])
        let stitched = try ThetaTokenizer.stitchWindows(windows)
        #expect(stitched.tokens.shape == [10, 256])

        let reference = state.map { ThetaTensorSpec(key: $0.key, shape: $0.array.shape, dtype: $0.array.dtype) }
        let rebuilt = try ThetaTokenizer.detokenize(
            tokens: stitched.tokens, mask: stitched.mask, positions: stitched.positions, reference: reference)
        #expect(rebuilt.count == state.count)
        for (orig, rec) in zip(state, rebuilt) {
            #expect(orig.key == rec.key)
            #expect(orig.array.shape == rec.array.shape)
            #expect(orig.array.dtype == rec.array.dtype)
            let maxDiff = abs(orig.array.asType(.float32) - rec.array.asType(.float32)).max().item(Float.self)
            #expect(maxDiff == 0)
        }

        let normVec = try ThetaTokenizer.normalizeSignal(MLXArray([Float(3), Float(4), Float(0), Float(0)], [4]), dim: 4, label: "test")
        #expect(abs(normVec.asArray(Float.self)[0] - 0.6) < 1e-6)
        #expect(abs(normVec.asArray(Float.self)[1] - 0.8) < 1e-6)
        let zeroVec = try ThetaTokenizer.normalizeSignal(MLXArray.zeros([4], dtype: .float32), dim: 4, label: "zero")
        #expect(abs(zeroVec).max().item(Float.self) == 0)
    }

    @Test("#228 TinyModel.make(.theta) matches theta-3B parameter schema, deterministic seed, reference math, and null-signal dropout")
    func tinyModelParityAndForwardMath() throws {
        let model = try #require(try TinyModel.make(.theta) as? ThetaModel)
        let modelCopy = try #require(try TinyModel.make(.theta) as? ThetaModel)
        let paramKeys = Set(model.parameters().flattened().map(\.0))

        #expect(paramKeys.contains("autoencoder.conditioning_dropout.nulls.description"))
        #expect(paramKeys.contains("autoencoder.sampler.fc_mean.weight"))
        #expect(paramKeys.contains("autoencoder.sampler.fc_std.weight"))
        #expect(paramKeys.contains("autoencoder.signal_modules.encoder.position_encoding_concat.lape.weight"))
        #expect(paramKeys.contains("autoencoder.signal_modules.decoder.position_encoding_concat.lape.weight"))
        #expect(paramKeys.contains("autoencoder.signal_modules.decoder.adaln.description.bottleneck.0.weight"))
        #expect(paramKeys.contains("autoencoder.signal_modules.decoder.adaln.description.bottleneck.2.weight"))
        #expect(paramKeys.contains("autoencoder.signal_modules.decoder.adaln.description.bottleneck.3.weight"))
        #expect(paramKeys.contains("autoencoder.decoder.transformer.final_adaln.linear.weight"))
        #expect(paramKeys.contains("autoencoder.encoder.transformer.transformer.0.ln_1.weight"))
        #expect(!paramKeys.contains("autoencoder.encoder.transformer.transformer.0.ln_1.bias"))
        #expect(!paramKeys.contains("autoencoder.decoder.transformer.transformer.0.ln_1.weight"))
        #expect(paramKeys.contains("autoencoder.decoder.transformer.transformer.0.adaln.linear.weight"))
        #expect(paramKeys.contains("autoencoder.encoder.position_embedding.div_term"))

        let kSplit = MLXRandom.split(key: MLXRandom.key(12582), into: 4)
        let tokens = MLXRandom.normal([2, 8, 256], dtype: .float32, key: kSplit[0])
        let pos = repeated(MLXArray(Array(0 ..< 24).map(Int32.init), [1, 8, 3]), count: 2, axis: 0)
        let lape = MLXRandom.normal([2, 8, 512], dtype: .float32, key: kSplit[1])
        let desc = concatenated([
            MLXArray.zeros([1, 512], dtype: .float32),
            MLXRandom.normal([1, 512], dtype: .float32, key: kSplit[2]),
        ], axis: 0)

        let latents = model.encode(tokens: tokens, positions: pos, lape: lape)
        let latentsCopy = modelCopy.encode(tokens: tokens, positions: pos, lape: lape)
        #expect(latents.shape == [2, 8, 128])
        let latDiff = abs(latents - latentsCopy).max().item(Float.self)
        #expect(latDiff == 0)

        let decoded = model.decode(latents: latents, positions: pos, lape: lape, description: desc)
        #expect(decoded.shape == [2, 8, 256])
        #expect(isFinite(decoded).all().item(Bool.self))

        let nullApplied = model.autoencoder.conditioningDropout.applyDescription(desc)
        let row0Diff = abs(nullApplied[0] - model.autoencoder.conditioningDropout.nulls.description).max().item(Float.self)
        let row1Diff = abs(nullApplied[1] - desc[1]).max().item(Float.self)
        #expect(row0Diff == 0 && row1Diff == 0)
    }

    @Test("Theta encoder and AdaLN decoder blocks match direct reference math")
    func tinyModelBlockReferenceMath() throws {
        let model = try #require(try TinyModel.make(.theta) as? ThetaModel)
        let kSplit = MLXRandom.split(key: MLXRandom.key(12582), into: 4)
        let blockInput = MLXRandom.normal([1, 6, 256], dtype: .float32, key: kSplit[3])
        let encOut = model.autoencoder.encoder.transformer.transformer[0](blockInput, condition: nil)
        let encRef = ThetaTestFixtures.referenceBlockForward(model.autoencoder.encoder.transformer.transformer[0], x: blockInput, condition: nil)
        #expect(abs(encOut - encRef).max().item(Float.self) < 1e-4)

        let condVec = MLXRandom.normal([1, 1, 128], dtype: .float32, key: kSplit[2])
        let decBlock = model.autoencoder.decoder.transformer.transformer[0]
        decBlock.adaln?.linear.update(parameters: ModuleParameters.unflattened([
            ("weight", MLXRandom.normal([6 * 256, 128], dtype: .float32, key: kSplit[0]) * 0.1),
            ("bias", MLXRandom.normal([6 * 256], dtype: .float32, key: kSplit[1]) * 0.1),
        ]))
        eval(decBlock)
        let decOut = decBlock(blockInput, condition: condVec)
        let decRef = ThetaTestFixtures.referenceBlockForward(decBlock, x: blockInput, condition: condVec)
        #expect(abs(decOut - decRef).max().item(Float.self) < 1e-4)
    }
}

@Suite("Theta loader & registry integration (#1258)", .serialized)
struct ThetaLoaderTests {
    @Test("ThetaLoader loads upstream model/model.safetensors F32 layout with exact parity")
    func loaderRoundTripDenseUpstream() async throws {
        let model = try #require(try TinyModel.make(.theta) as? ThetaModel)
        let refFloats = ThetaTestFixtures.deterministicRoundTrip(model)

        let upstreamDir = try ThetaTestFixtures.makeTempDirectory(prefix: "theta-upstream")
        defer { try? FileManager.default.removeItem(at: upstreamDir) }
        try FileManager.default.createDirectory(at: upstreamDir.appending(component: "model"), withIntermediateDirectories: true)
        try Data(ThetaTestFixtures.upstreamRootConfig.utf8).write(to: upstreamDir.appending(component: "config.json"))
        try Data(#"{"d_model":256,"num_layers":2}"#.utf8).write(to: upstreamDir.appending(path: "model/config.json"))
        let weights = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        try save(arrays: weights, metadata: ["format": "pt"], url: upstreamDir.appending(path: "model/model.safetensors"))

        let detected = try UniversalSourceReader.detect(at: upstreamDir)
        #expect(detected.format == "dense:f32")
        #expect(detected.effectiveBPW == 32.0)
        #expect(detected.totalBytes > 0)

        let loadedContainer = try #require(try await ThetaLoader.loadContainer(from: upstreamDir))
        let reloadedFloats = await loadedContainer.perform { ctx -> [Float]? in
            guard let theta = ctx.model as? ThetaModel else { return nil }
            return ThetaTestFixtures.deterministicRoundTrip(theta)
        }
        let gotFloats = try #require(reloadedFloats)
        #expect(gotFloats.count == refFloats.count)
        let maxDiff = zip(gotFloats, refFloats).map { abs($0 - $1) }.max() ?? 0
        #expect(maxDiff == 0)
    }

    @Test("ThetaLoader loads MACaQ 4-bit affine g=64 layout with parity")
    func loaderRoundTripMACaQ() async throws {
        let model = try #require(try TinyModel.make(.theta) as? ThetaModel)
        let refFloats = ThetaTestFixtures.deterministicRoundTrip(model)

        let sourceDir = try ThetaTestFixtures.makeTempDirectory(prefix: "theta-macaq-src")
        let macaqDir = try ThetaTestFixtures.makeTempDirectory(prefix: "theta-macaq")
        defer {
            try? FileManager.default.removeItem(at: sourceDir)
            try? FileManager.default.removeItem(at: macaqDir)
        }
        try Data(TinyModel.Family.theta.config.utf8).write(to: sourceDir.appending(component: "config.json"))
        var manifest: [String: MACaQLayerSpec] = [:]
        for (path, mod) in model.namedModules() {
            guard (path.contains(".attn.") || path.contains(".mlp.")),
                let lin = mod as? Linear,
                type(of: lin) == Linear.self,
                lin.shape.1.isMultiple(of: 64)
            else {
                continue
            }
            let dense = lin.weight.asType(.float32)
            let pre = MLXArray.ones([lin.shape.1], dtype: .bfloat16)
            let rotated = MACaQMath.rotateBlocks(dense, blockSize: 64).asType(.bfloat16)
            let (wq, sc, bi) = MLX.quantized(rotated, groupSize: 64, bits: 4, mode: .affine)
            var spec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
            spec.scaleDType = "bfloat16"
            let qLayer = MACaQQuantizedLinear(packed: MACaQPackedWeights(weight: wq, scales: sc, biases: bi), bias: lin.bias, preScale: pre, spec: spec)
            try PVTuner.swapModule(path, with: qLayer, in: model)
            manifest[path] = spec
        }
        #expect(manifest.count == 16)
        _ = try MACaQRefiner.writeMACaQDirectory(
            model: model, manifest: manifest, alpha: 0.75, source: sourceDir, output: macaqDir)

        let detMacaq = try UniversalSourceReader.detect(at: macaqDir)
        #expect(detMacaq.format == "macaq:affine:4:64")
        let macaqContainer = try #require(try await ThetaLoader.loadContainer(from: macaqDir))
        let macaqFloats = await macaqContainer.perform { ctx -> [Float]? in
            guard let theta = ctx.model as? ThetaModel else { return nil }
            return ThetaTestFixtures.deterministicRoundTrip(theta)
        }
        let qFloats = try #require(macaqFloats)
        #expect(qFloats.count == refFloats.count)
        let allFinite = qFloats.allSatisfy(\.isFinite)
        #expect(allFinite)
        let maxDiff = zip(qFloats, refFloats).map { abs($0 - $1) }.max() ?? 0
        #expect(maxDiff < 0.25)
    }

    @Test("theta is registered across LLMTypeRegistry, ModelCapabilities, HFCoverage, TensorTopologyScanner, and ArchitectureIntrospector")
    func registriesCapabilitiesAndIntrospection() async throws {
        await MLXInferenceEngine.registerAliases()
        let loadable = await MLXInferenceEngine.loadableModelTypes(among: ["theta"])
        #expect(loadable == ["theta"])
        #expect(ModelCapabilities.of(modelType: "theta")?.verified == [])
        #expect(throws: BasaltError.self) {
            try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: "theta", path: "theta")
        }
        let entry = HFRepoSnapshotEntry(
            id: "weightspacelabs/theta-3B",
            downloads: 1000,
            metadata: HFRepoMetadata(pipelineTag: "other", modelType: "theta", tags: ["safetensors"]),
            readiness: .blocked(reason: "pending")
        )
        #expect(HFReadinessClassifier.classify(entry: entry, loadableModelTypes: ["theta"]) == .go)

        let model = try #require(try TinyModel.make(.theta) as? ThetaModel)
        let dir = try ThetaTestFixtures.makeTempDirectory(prefix: "theta-topo")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir.appending(component: "model"), withIntermediateDirectories: true)
        try Data(ThetaTestFixtures.upstreamRootConfig.utf8).write(to: dir.appending(component: "config.json"))
        try Data(#"{"d_model":256,"num_layers":2}"#.utf8).write(to: dir.appending(path: "model/config.json"))
        let weights = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        try save(arrays: weights, metadata: ["format": "pt"], url: dir.appending(path: "model/model.safetensors"))

        let topology = try TensorTopologyScanner().scan(directory: dir)
        let spec = try ArchitectureIntrospector().validateFailClosed(topology)
        #expect(spec.unmappedTensors.isEmpty)
        #expect(spec.confidence == 1.0)
        #expect(spec.dimensions.dModel == 256)
        #expect(spec.attention?.geometry.headDim == 128)
        #expect(spec.attention?.geometry.nHeads == 2)
        #expect(spec.attention?.features.qkNorm.hasQNorm == true)
        #expect(spec.attention?.features.qkNorm.hasKNorm == true)
        #expect(spec.mlp?.variant == .standard)
        #expect(spec.mlp?.intermediateSize == 1024)
    }
}
