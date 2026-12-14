import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum UniversalBrainTestFixtures {
    static let upstreamBaseConfig = """
        {
          "brain_model_config": {
            "name": "PretrainedModel",
            "encoder": {"name": "TitanTransformer", "heads": 12, "depth": 12, "causal": false, "pos_embed": "none"},
            "encoder_dim": 768,
            "decoder": null,
            "decoders": {},
            "decoder_dim": null,
            "n_register_tokens": 4,
            "modality_embedding": true,
            "tokenizers": {
              "eeg": {
                "extractor": {"name": "EegExtractor", "frequency": 200.0},
                "patchifiers": {
                  "space": {"pos_embed": {"name": "ChannelPositionEmbeddings", "n_spatial_dims": 3, "coordinate_scale": 5.0, "min_frequency": 1.0, "max_frequency": 32.0, "unknown_position": true}},
                  "time": {"patch_size": 100, "pos_embed": {"name": "TimeInSeconds", "start_seconds": 0.0, "base": 640.0, "max_frequency": 10.0, "token_time": "center"}}
                },
                "input_proj": {"name": "ConvStackPatchCnn", "channels": [128, 128, 128, 128], "kernel_sizes": [9, 7, 3, 3], "strides": [5, 4, 2, 2], "paddings": [4, 3, 1, 1], "groups": 8}
              },
              "meg": {
                "extractor": {"name": "MegExtractor", "frequency": 200.0},
                "patchifiers": {
                  "space": {"pos_embed": {"name": "MegSensorEmbeddings", "n_spatial_dims": 3, "n_direction_features": 3, "n_coil_classes": 2, "coordinate_scale": 5.0, "min_frequency": 1.0, "max_frequency": 32.0, "unknown_position": true, "encoding": "xyz"}},
                  "time": {"patch_size": 100, "pos_embed": {"name": "TimeInSeconds", "start_seconds": 0.0, "base": 640.0, "max_frequency": 10.0, "token_time": "center"}}
                },
                "input_proj": {"name": "ConvStackPatchCnn", "channels": [128, 128, 128, 128], "kernel_sizes": [9, 7, 3, 3], "strides": [5, 4, 2, 2], "paddings": [4, 3, 1, 1], "groups": 8}
              },
              "ieeg": {
                "extractor": {"name": "IeegExtractor", "frequency": 500.0},
                "patchifiers": {
                  "space": {"pos_embed": {"name": "ChannelFeatureEmbeddings", "n_spatial_dims": 3, "n_regions": 105, "coordinate_scale": 1.15, "min_frequency": 1.0, "max_frequency": 32.0, "unknown_position": true}},
                  "time": {"patch_size": 250, "pos_embed": {"name": "TimeInSeconds", "start_seconds": 0.0, "base": 640.0, "max_frequency": 10.0, "token_time": "center"}}
                },
                "input_proj": {"name": "ConvStackPatchCnn", "channels": [128, 128, 128, 128], "kernel_sizes": [9, 7, 3, 3], "strides": [5, 4, 2, 2], "paddings": [4, 3, 1, 1], "groups": 8}
              },
              "fmri": {
                "extractor": {"name": "FmriExtractor", "frequency": 1.0},
                "patchifiers": {
                  "space": {"pos_embed": {"name": "ChannelPositionEmbeddings", "n_spatial_dims": 3, "coordinate_scale": 5.0, "min_frequency": 1.0, "max_frequency": 32.0, "unknown_position": true}},
                  "time": {"patch_size": 2, "pos_embed": {"name": "TimeInSeconds", "start_seconds": 0.0, "base": 640.0, "max_frequency": 10.0, "token_time": "center"}}
                },
                "input_proj": {"name": "PatchLayers", "dim": "space", "bias": true, "rank": 64, "shared_stage": "second"}
              },
              "fnirs": {
                "extractor": {"name": "PairedFnirsExtractor", "frequency": 5.0},
                "patchifiers": {
                  "space": {"pos_embed": {"name": "ChannelFeatureEmbeddings", "n_spatial_dims": 3, "n_regions": 105, "coordinate_scale": 5.0, "min_frequency": 1.0, "max_frequency": 32.0, "unknown_position": true}},
                  "time": {"patch_size": 10, "pos_embed": {"name": "TimeInSeconds", "start_seconds": 0.0, "base": 640.0, "max_frequency": 10.0, "token_time": "center"}}
                },
                "input_proj": {"name": "Mlp", "input_size": null, "hidden_sizes": null, "bias": true}
              }
            }
          }
        }
        """

    static func makeTempDirectory(prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func referenceRMSNorm(_ x: MLXArray, weight: MLXArray, eps: Float = 1e-5) -> MLXArray {
        let x32 = x.asType(.float32)
        let denom = rsqrt(mean(x32 * x32, axis: -1, keepDims: true) + eps)
        return (x32 * denom * weight.asType(.float32)).asType(x.dtype)
    }

    static func referenceBlock(_ block: UniversalBrainTransformerBlock, x: MLXArray) -> MLXArray {
        let hNorm = referenceRMSNorm(x, weight: block.attentionNorm.weight)
        let b = hNorm.dim(0)
        let s = hNorm.dim(1)
        let heads = block.attention.heads
        let hd = block.attention.headDim
        let q = block.attention.wq(hNorm).reshaped(b, s, heads, hd).transposed(0, 2, 1, 3)
        let k = block.attention.wk(hNorm).reshaped(b, s, heads, hd).transposed(0, 2, 1, 3)
        let v = block.attention.wv(hNorm).reshaped(b, s, heads, hd).transposed(0, 2, 1, 3)
        let probs = softmax((matmul(q, k.transposed(0, 1, 3, 2)) * (1.0 / Float(hd).squareRoot())).asType(.float32), axis: -1).asType(v.dtype)
        let attn = block.attention.wo(matmul(probs, v).transposed(0, 2, 1, 3).reshaped(b, s, heads * hd))
        let mid = x + attn
        let fNorm = referenceRMSNorm(mid, weight: block.ffnNorm.weight)
        let ff = block.feedForward.w2(silu(block.feedForward.w1(fNorm)) * block.feedForward.w3(fNorm))
        return mid + ff
    }

    static func deterministicEEGOutput(_ model: UniversalBrainBaseModel, seed: UInt64 = 12601) throws -> [Float] {
        let kSplit = MLXRandom.split(key: MLXRandom.key(seed), into: 2)
        let signal = MLXRandom.normal([1, 3, 32], dtype: .float32, key: kSplit[0])
        let pos = MLXRandom.normal([1, 3, 3], dtype: .float32, key: kSplit[1]) * 0.05
        let out = try model.encode(device: .eeg, signal: signal, positions: pos)
        eval(out)
        return out.asType(.float32).asArray(Float.self)
    }
}

@Suite("Universal Brain Base (facebook/universal-brain-base) config, architecture, and parity (#1260)", .serialized)
struct UniversalBrainBaseModelTests {
    @Test("UniversalBrainBaseConfiguration decodes upstream HF brain_model_config without model_type and rejects invalid configs")
    func upstreamConfigDecodingAndValidation() throws {
        let dir = try UniversalBrainTestFixtures.makeTempDirectory(prefix: "ub-cfg")
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(UniversalBrainTestFixtures.upstreamBaseConfig.utf8).write(to: dir.appending(component: "config.json"))

        let cfg = try UniversalBrainBaseConfiguration.load(from: dir)
        #expect(cfg.modelType == "universal_brain")
        #expect(cfg.encoderDim == 768)
        #expect(cfg.encoder.heads == 12)
        #expect(cfg.encoder.depth == 12)
        #expect(cfg.encoder.causal == false)
        #expect(cfg.intermediateSize == 2048)
        #expect(cfg.nRegisterTokens == 4)
        #expect(cfg.tokenizers[.eeg]?.patchSize == 100)
        #expect(cfg.tokenizers[.eeg]?.inputProj.convStackFlatDim(patchSize: 100) == 256)
        #expect(cfg.tokenizers[.ieeg]?.patchSize == 250)
        #expect(cfg.tokenizers[.ieeg]?.inputProj.convStackFlatDim(patchSize: 250) == 512)
        #expect(cfg.tokenizers[.fmri]?.inputProj == .patchLayers(numPatches: 407, inFeatures: 1678, rank: 64, sharedStage: "second", bias: true))
        #expect(cfg.tokenizers[.fnirs]?.inputProj == .mlp(inFeatures: 20, hiddenSizes: [], bias: true))
        let eegOffset = try #require(cfg.tokenizers[.eeg]).timePosEmbed.tokenOffsetSeconds(sampleRateHz: 200.0, patchSize: 100)
        #expect(abs(eegOffset - (99.0 / 400.0)) < 1e-6)

        for alias in UniversalBrainBaseConfiguration.supportedModelTypes {
            let aliasJSON = """
                {"model_type":"\(alias)","encoder_dim":128,"depth":2,"heads":4,"tokenizers":{"fnirs":{"patchSize":4,"sampleRateHz":5.0,"inputProj":{"mlp":{"inFeatures":8,"hiddenSizes":[],"bias":true}},"spacePosEmbed":{"channelPosition":{"nSpatialDims":3,"coordinateScale":5.0,"minFrequency":1.0,"maxFrequency":32.0,"unknownPosition":true}}}}}
                """
            let parsed = try JSONDecoder().decode(UniversalBrainBaseConfiguration.self, from: Data(aliasJSON.utf8)).validated()
            #expect(parsed.modelType == alias)
            #expect(parsed.intermediateSize == 512)
        }

        let badHeads = #"{"model_type":"universal_brain","encoder_dim":64,"heads":3,"depth":2,"tokenizers":{"fnirs":{"patchSize":4,"sampleRateHz":5.0,"inputProj":{"mlp":{"inFeatures":8,"hiddenSizes":[],"bias":true}},"spacePosEmbed":{"channelPosition":{"nSpatialDims":3,"coordinateScale":5.0,"minFrequency":1.0,"maxFrequency":32.0,"unknownPosition":true}}}}}"#
        #expect(throws: BasaltError.self) {
            _ = try JSONDecoder().decode(UniversalBrainBaseConfiguration.self, from: Data(badHeads.utf8)).validated()
        }

        let hubRoot = try UniversalBrainTestFixtures.makeTempDirectory(prefix: "models--ub-hf")
        defer { try? FileManager.default.removeItem(at: hubRoot) }
        let blobs = hubRoot.appending(component: "blobs")
        let snap = hubRoot.appending(path: "snapshots/rev1")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snap, withIntermediateDirectories: true)
        let blobFile = blobs.appending(component: "cfgblob")
        try Data(UniversalBrainTestFixtures.upstreamBaseConfig.utf8).write(to: blobFile)
        try FileManager.default.createSymbolicLink(atPath: snap.appending(component: "config.json").path, withDestinationPath: "../../blobs/cfgblob")
        let hfLoaded = try UniversalBrainBaseConfiguration.load(from: snap)
        #expect(hfLoaded.encoderDim == 768)
    }

    @Test("#228 TinyModel.make(.universalBrainBase) matches deterministic seed, all 5 modalities, registers, masking, and reference math")
    func tinyModelAllModalitiesAndReferenceMath() throws {
        let model = try #require(try TinyModel.make(.universalBrainBase) as? UniversalBrainBaseModel)
        let modelCopy = try #require(try TinyModel.make(.universalBrainBase) as? UniversalBrainBaseModel)
        let kSplit = MLXRandom.split(key: MLXRandom.key(12601), into: 6)

        let eegA = try UniversalBrainTestFixtures.deterministicEEGOutput(model)
        let eegB = try UniversalBrainTestFixtures.deterministicEEGOutput(modelCopy)
        #expect(eegA.count == 1 * 6 * 64)
        #expect(zip(eegA, eegB).map { abs($0 - $1) }.max() == 0)

        let megSig = MLXRandom.normal([1, 2, 32], dtype: .float32, key: kSplit[0])
        let megPos = MLXRandom.normal([1, 2, 8], dtype: .float32, key: kSplit[1]) * 0.1
        let megOut = try model.encode(device: .meg, signal: megSig, positions: megPos)
        #expect(megOut.shape == [1, 4, 64])

        let ieegSig = MLXRandom.normal([1, 2, 40], dtype: .float32, key: kSplit[2])
        let ieegPos = MLXArray([Float(0.01), 0.02, 0.03, 1.0, -0.1, 0.0, 0.0, 0.0, 0.0, -0.1, -0.1, 2.0], [1, 2, 6])
        let ieegOut = try model.encode(device: .ieeg, signal: ieegSig, positions: ieegPos)
        #expect(ieegOut.shape == [1, 4, 64])

        let fmriSig = MLXRandom.normal([1, 4, 16], dtype: .float32, key: kSplit[3])
        let fmriPos = MLXArray([Float(0), 0, 0, -0.1, -0.1, -0.1, 0.02, 0.01, -0.01, 0.05, 0.0, 0.02], [1, 4, 3])
        let fmriOut = try model.encode(device: .fmri, signal: fmriSig, positions: fmriPos)
        #expect(fmriOut.shape == [1, 8, 64])

        let fnirsSig = MLXRandom.normal([1, 4, 8], dtype: .float32, key: kSplit[4])
        let fnirsPos = MLXArray([Float(0.01), 0.02, 0.03, 2.0, 3.0, 1.0, 0.02, -0.01, 0.01, -0.1, -0.1, -0.1], [1, 2, 6])
        let fnirsMask = MLXArray([true, true, false, false], [1, 4])
        let fnirsOut = try model.encode(device: .fnirs, signal: fnirsSig, positions: fnirsPos, validMask: fnirsMask)
        #expect(fnirsOut.shape == [1, 4, 64])
        let maskedTail = abs(fnirsOut[0, 2..., 0...]).max().item(Float.self)
        #expect(maskedTail == 0)

        let multiRegs = try model.encode(
            inputs: [
                (.eeg, MLXRandom.normal([1, 2, 16], dtype: .float32, key: kSplit[0]), nil, nil),
                (.fmri, fmriSig, fmriPos, nil),
            ],
            returnRegisters: true
        )
        #expect(multiRegs.shape == [1, 4, 64])
        #expect(isFinite(multiRegs).all().item(Bool.self))

        let blockInput = MLXRandom.normal([1, 6, 64], dtype: .float32, key: kSplit[5])
        let block = model.encoder.layers[0]
        let actual = block(blockInput)
        let ref = UniversalBrainTestFixtures.referenceBlock(block, x: blockInput)
        #expect(abs(actual - ref).max().item(Float.self) < 1e-4)
    }

    @Test("UniversalBrainBaseModel sanitizer transposes PyTorch Conv1d weights and PatchLayers matches per-patch matmul")
    func convAndPatchLayersParity() throws {
        let model = try #require(try TinyModel.make(.universalBrainBase) as? UniversalBrainBaseModel)
        let eegTok = try #require(model.tokenizers.eeg)
        let fmriTok = try #require(model.tokenizers.fmri)
        let patchLayers = try #require(fmriTok.inputProj.module as? UniversalBrainPatchLayers)

        let xFmri = MLXRandom.normal([1, 4, 2, 8], dtype: .float32, key: MLXRandom.key(77))
        let actualFmri = patchLayers(xFmri)
        var manualPatches: [MLXArray] = []
        for p in 0 ..< 4 {
            let xp = xFmri[0, p, 0..., 0...]
            let wp = patchLayers.weight[p]
            var yp = matmul(xp, wp)
            if let bp = patchLayers.bias { yp = yp + bp[p] }
            if let up = patchLayers.up { yp = up(yp) }
            manualPatches.append(yp)
        }
        let expectedFmri = stacked(manualPatches, axis: 0).expandedDimensions(axis: 0)
        #expect(abs(actualFmri - expectedFmri).max().item(Float.self) < 1e-4)

        let flat = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var ptWeights = flat
        for (k, v) in flat where k.contains(".input_proj.module.layers.") && k.hasSuffix(".weight") && v.ndim == 3 {
            ptWeights[k] = v.transposed(0, 2, 1)
        }
        ptWeights["decoder.layers.0.weight"] = MLXArray.zeros([64, 64])
        ptWeights["mask_tokens.eeg"] = MLXArray.zeros([64])
        let sanitized = model.sanitize(weights: ptWeights, isPyTorch: true)
        #expect(sanitized["decoder.layers.0.weight"] == nil)
        #expect(sanitized["mask_tokens.eeg"] == nil)
        let convKey = "tokenizers.eeg.input_proj.module.layers.0.weight"
        #expect(sanitized[convKey]?.shape == flat[convKey]?.shape)
        #expect(eegTok.spec.patchSize == 16)
    }
}

@Suite("Universal Brain Base loader, registry, capabilities, and topology introspection (#1260)", .serialized)
struct UniversalBrainBaseIntegrationTests {
    @Test("UniversalBrainBaseLoader loads upstream PyTorch F32 layout with UniversalSourceReader and ArchitectureIntrospector parity")
    func loaderSourceReaderAndTopologyParity() async throws {
        let model = try #require(try TinyModel.make(.universalBrainBase) as? UniversalBrainBaseModel)
        let ref = try UniversalBrainTestFixtures.deterministicEEGOutput(model)

        let dir = try UniversalBrainTestFixtures.makeTempDirectory(prefix: "ub-upstream")
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(TinyModel.Family.universalBrainBase.config.utf8).write(to: dir.appending(component: "config.json"))
        var ptWeights = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        for (k, v) in ptWeights where k.contains(".input_proj.module.layers.") && k.hasSuffix(".weight") && v.ndim == 3 {
            ptWeights[k] = v.transposed(0, 2, 1)
        }
        try save(arrays: ptWeights, metadata: ["format": "pt"], url: dir.appending(component: "model.safetensors"))

        let detected = try UniversalSourceReader.detect(at: dir)
        #expect(detected.format == "dense:f32")
        #expect(detected.effectiveBPW == 32.0)

        let container = try #require(try await UniversalBrainBaseLoader.loadContainer(from: dir))
        let got = try await container.perform { ctx -> [Float]? in
            guard let brain = ctx.model as? UniversalBrainBaseModel else { return nil }
            return try UniversalBrainTestFixtures.deterministicEEGOutput(brain)
        }
        let reloaded = try #require(got)
        #expect(reloaded.count == ref.count)
        let maxDiff = zip(reloaded, ref).map { abs($0 - $1) }.max() ?? 1
        #expect(maxDiff == 0)

        let topology = try TensorTopologyScanner().scan(directory: dir)
        let spec = try ArchitectureIntrospector().validateFailClosed(topology)
        #expect(spec.unmappedTensors.isEmpty)
        #expect(spec.confidence == 1.0)
        #expect(spec.dimensions.dModel == 64)
        #expect(spec.dimensions.numLayers == 2)
        #expect(spec.attention?.variant == .mha)
        #expect(spec.attention?.geometry.nHeads == 4)
        #expect(spec.attention?.geometry.headDim == 16)
        #expect(spec.mlp?.variant == .swiglu)
        #expect(spec.mlp?.layout == .w1w2w3)
        #expect(spec.mlp?.intermediateSize == 128)
    }

    @Test("universal_brain aliases are registered across LLMTypeRegistry, ModelCapabilities, and HFCoverageSnapshotCore")
    func aliasesAndCapabilities() async {
        await MLXInferenceEngine.registerAliases()
        let aliases = ["universal_brain", "universal_brain_base", "universal-brain-base"]
        let loadable = await MLXInferenceEngine.loadableModelTypes(among: aliases)
        #expect(loadable == aliases)

        for alias in aliases {
            #expect(ModelCapabilities.of(modelType: alias)?.verified == [])
            #expect(throws: BasaltError.self) {
                try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: alias, path: alias)
            }
            let entry = HFRepoSnapshotEntry(
                id: "facebook/universal-brain-base",
                downloads: 5000,
                metadata: HFRepoMetadata(pipelineTag: nil, modelType: alias, tags: ["safetensors"]),
                readiness: .blocked(reason: "pending")
            )
            #expect(HFReadinessClassifier.classify(entry: entry, loadableModelTypes: Set(aliases)) == .go)
            #expect(HFSupportedModalities.inferFromModelType(alias) == .featureExtraction)
        }
    }
}
