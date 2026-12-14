import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("AliceAI-Foundation-80B-A3B (alice_ai) P1/P2: sanitize, UniversalConverter & 24 GB streaming (#982)", .serialized)
struct AliceAIConverterAndStreamingTests {
    @Test("Sanitize canonicalizes HF A_log and 2D dt_bias shapes for AliceAI linear attention (#982)")
    func sanitizeCanonicalizesALogAndDtBias() throws {
        let source = try #require(try TinyModel.make(.aliceAI) as? AliceAIModel)
        let config = source.configuration
        var weights = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
        for layerIdx in 0 ..< config.numHiddenLayers where config.isLinearLayer(layerIdx) {
            let prefix = "model.layers.\(layerIdx).linear_attn"
            let rawALog = weights.removeValue(forKey: "\(prefix).a_log_bias")
            let aLog = try #require(rawALog)
            weights["\(prefix).A_log"] = aLog.reshaped(1, 1, config.linearNumKeyHeads, 1)
            let rawDtBias = weights.removeValue(forKey: "\(prefix).dt_bias")
            let dtBias = try #require(rawDtBias)
            weights["\(prefix).dt_bias"] = dtBias.reshaped(config.linearNumKeyHeads, config.linearKeyHeadDim)
        }
        let restored = AliceAIModel(config)
        let sanitized = restored.sanitize(weights: weights)
        try restored.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(restored)
        let expected = source(MLXArray(AliceAIModelTests.sequenceTokens)[.newAxis], cache: nil).asType(.float32)
        let actual = restored(MLXArray(AliceAIModelTests.sequenceTokens)[.newAxis], cache: nil).asType(.float32)
        #expect(abs(actual - expected).max().item(Float.self) < 1e-5)
    }

    @Test("UniversalModelConverter converts bare-expert AliceAI to macaq:moe and q2_0 and back to dense:bf16 cleanly (#982, #546)")
    func universalConverterMoERWAndQ20RoundTrip() async throws {
        await MLXInferenceEngine.registerAliases()
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("alice-uconv-\(UUID().uuidString)")
        let srcDir = root.appendingPathComponent("src")
        let macaqDir = root.appendingPathComponent("macaq-moe")
        let macaqDenseDir = root.appendingPathComponent("macaq-dense")
        let q20Dir = root.appendingPathComponent("q2_0")
        let q20DenseDir = root.appendingPathComponent("q2_0-dense")
        defer { try? FileManager.default.removeItem(at: root) }
        try Self.writeTokenizableBareHFDirectory(at: srcDir)

        var reqMac = ModelConversionRequest(
            source: srcDir.path, outputId: "local/alice-macaq-moe",
            target: .macaqMoEBudget(bpw: 2.8), recipe: "moe-rw", stream: false
        )
        reqMac.hadamardBlock = 32
        reqMac.calibrationText = String(repeating: "ab a b ", count: 160)
        _ = try await UniversalModelConverter.convertToDirectory(
            request: reqMac, sourceURL: srcDir, outputURL: macaqDir
        ) { _ in }
        #expect(try UniversalSourceReader.detect(at: macaqDir).format.hasPrefix("macaq:moe:"))
        let macContainer = try #require(try await MACaQNativeLoader.loadContainer(from: macaqDir, tokenizerLoader: ByteTokenizerLoader()))
        let macShape = await macContainer.perform { $0.model(MLXArray([Int32](arrayLiteral: 1, 2, 3))[.newAxis], cache: nil).shape }
        #expect(macShape == [1, 3, 256])

        let reqMacDense = ModelConversionRequest(source: macaqDir.path, outputId: "local/alice-macaq-bf16", target: .denseBF16, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: reqMacDense, sourceURL: macaqDir, outputURL: macaqDenseDir) { _ in }
        #expect(try UniversalSourceReader.detect(at: macaqDenseDir).format == "dense:bf16")

        let reqQ20 = ModelConversionRequest(source: srcDir.path, outputId: "local/alice-q2_0", target: .ggufQ2_0, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: reqQ20, sourceURL: srcDir, outputURL: q20Dir) { _ in }
        #expect(try UniversalSourceReader.detect(at: q20Dir).format == "gguf-native:q2_0")
        let q20Container = try #require(try await GGUFNativeLoader.loadContainer(from: q20Dir, tokenizerLoader: ByteTokenizerLoader()))
        let q20Shape = await q20Container.perform { $0.model(MLXArray([Int32](arrayLiteral: 1, 2, 3))[.newAxis], cache: nil).shape }
        #expect(q20Shape == [1, 3, 256])

        let reqQ20Dense = ModelConversionRequest(source: q20Dir.path, outputId: "local/alice-q2_0-bf16", target: .denseBF16, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: reqQ20Dense, sourceURL: q20Dir, outputURL: q20DenseDir) { _ in }
        #expect(try UniversalSourceReader.detect(at: q20DenseDir).format == "dense:bf16")
    }

    @Test("ExpertArenaPlanner admits 80B AliceAI Q4 (44.9 GB) and Q2 (30.4 GB) via SSD expert streaming on 24 GB Mac (#982)")
    func streamingBudgetFits80BQ4AndQ2On24GB() throws {
        let gib = ExpertArenaPlanner.gib
        let host24 = ExpertArenaHost(
            totalRAMBytes: ByteCount(24 * gib),
            availableMemoryBytes: ByteCount(18 * gib),
            metalWorkingSetBytes: ByteCount(18 * gib)
        )
        let dense = ByteCount(Int64(1.8 * Double(gib)))
        let scratch = ExpertStreaming.defaultStreamingScratchBytes
        let kv = ByteCount(Int64(0.3 * Double(gib)))
        for totalGB in [44.9, 30.4] {
            let experts = ByteCount(Int64((totalGB - 1.8) * Double(gib)))
            let plan = ExpertArenaPlanner.plan(ExpertArenaInput(
                host: host24,
                workload: ExpertArenaWorkload(
                    denseWeightsBytes: dense, kvCacheBytes: kv,
                    scratchOverheadBytes: scratch, expertBytesTotal: experts
                )
            ))
            #expect(plan.mode == .streaming)
            #expect(plan.fitsBudget)
            #expect(plan.arenaBytes > .zero)
            #expect(plan.projectedFootprintBytes <= ExpertArenaPlanner.cap24GB)
        }
    }

    private static func writeTokenizableBareHFDirectory(at dir: URL) throws {
        let tmp = try AliceAIStreamingAndConversionTests.writeBareHFDirectory()
        try FileManager.default.createDirectory(at: dir.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FileManager.default.moveItem(at: tmp, to: dir)
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: dir.appendingPathComponent("tokenizer_config.json"))
        try Data(#"{"model": {"type": "BPE", "vocab": {"<unk>": 0, "a": 1, "b": 2, "ab": 3, " ": 4}, "merges": ["a b"], "unk_token": "<unk>"}, "added_tokens": []}"#.utf8)
            .write(to: dir.appendingPathComponent("tokenizer.json"))
    }
}

extension AliceAIConverterAndStreamingTests {
    @Test("StreamedSwitchLinear short-circuits zero tokens cleanly and detects GroupLatent gate_proj entry")
    func streamedSwitchLinearZeroTokensAndGroupLatentEntry() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("stream-zero-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let weightURL = dir.appendingPathComponent("weights.bin")
        let expertBytes = 4 * 8 * MemoryLayout<Float>.size
        try Data(repeating: 0, count: 4 * expertBytes).write(to: weightURL)
        let makeLayout: (String) -> ExpertLayout = { path in
            ExpertLayout(
                path: path, numExperts: 4,
                weight: ExpertTensor(file: 0, offset: 0, expertBytes: expertBytes, shape: [4, 8], dtype: .float32))
        }
        let layouts = [
            makeLayout("model.layers.0.mlp.switch_mlp.up_proj"),
            makeLayout("model.layers.0.mlp.switch_mlp.gate_proj"),
            makeLayout("model.layers.0.mlp.switch_mlp.down_proj"),
        ]
        let store = try ExpertStore(files: [weightURL], layouts: layouts, capacity: ByteCount(1 << 20))
        let streamed = StreamedSwitchLinear(store: store, module: 0)
        let emptyX = MLXArray.zeros([1, 0, 1, 1, 8], dtype: .float32)
        let emptyIdx = MLXArray([Int32](), [1, 0, 2])
        let emptyOut = streamed(emptyX, emptyIdx, sortedIndices: false)
        #expect(emptyOut.shape == [1, 0, 2, 1, 4])
        #expect(emptyOut.dtype == .float32)
        #expect(store.stats.hits == 0 && store.stats.misses == 0 && store.stats.bytesRead == .zero)

        let glConfig = GroupLatentMoEConfig(
            dimensions: .init(hiddenSize: 16, latentSize: 8, moeIntermediateSize: 4),
            routing: .init(numExperts: 4, numGroups: 2, topK: 2))
        let mixer = GroupLatentMoEMixer(config: glConfig)
        let standaloneLayouts = [
            makeLayout("switch_mlp.up_proj"),
            makeLayout("switch_mlp.gate_proj"),
            makeLayout("switch_mlp.down_proj"),
        ]
        let standaloneStore = try ExpertStore(files: [weightURL], layouts: standaloneLayouts, capacity: ByteCount(1 << 20))
        standaloneStore.attachRouters(in: mixer)
        #expect(standaloneStore.groups.count == 1)
        #expect(standaloneStore.layouts[standaloneStore.groups[0].entry].path == "switch_mlp.gate_proj")

        let qwen4Latent = try TinyModel.make(.qwen4ExpLatent) as Module
        store.attachRouters(in: qwen4Latent)
        #expect(store.groups.count == 1)
        #expect(store.layouts[store.groups[0].entry].path.hasSuffix(".gate_proj"))
    }

    @Test("KVCacheGeometry 3:1 fallback, WeightConverter exclusions, LayerRouter zero-centered norm and BasisTransform inference")
    func kvGeometryExclusionsZeroCenteredNormAndUntouchedInference() throws {
        let raw = try #require(
            try JSONSerialization.jsonObject(with: Data(AliceAIModelTests.foundation80BConfigJSON.utf8)) as? [String: Any])
        #expect(raw["layer_types"] == nil)
        let geom = try #require(KVCacheGeometry(config: raw))
        #expect(geom.elementsPerToken == 12_288 && geom.fixedStateBytes == 78_151_680)

        var aliasRaw = raw
        aliasRaw["model_type"] = "alice-ai"
        let aliasGeom = try #require(KVCacheGeometry(config: aliasRaw))
        #expect(aliasGeom == geom)

        for excluded in [
            "model.layers.0.linear_attn.b_proj.weight",
            "model.layers.1.attn_res_proj.weight",
            "model.layers.0.mlp_res_proj.weight",
            "model.attnres_final.res_proj.weight",
            "model.layers.0.mlp.shared_expert_gate.weight",
        ] {
            #expect(!WeightConverter.isLinearPath(excluded), "\(excluded) must be excluded")
        }

        let alice = try #require(try TinyModel.make(.aliceAI) as? AliceAIModel)
        let moduleMap = Dictionary(alice.namedModules(), uniquingKeysWith: { first, _ in first })
        let paramMap = Dictionary(alice.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let resolved = LayerRouter.resolve(parent: "model.layers.0.mlp.experts", modules: moduleMap, parameters: paramMap)
        let normW = try #require(resolved.normWeight)
        let rawNormW = try #require(paramMap["model.layers.0.post_attention_layernorm.weight"])
        let diff = abs(normW.asType(.float32) - (MLXArray(Float(1), dtype: .float32) + rawNormW.asType(.float32))).max()
        eval(diff)
        #expect(diff.item(Float.self) < 1e-5)

        let nvPacked = MLXArray.zeros([32, 8], dtype: .uint32)
        let nvScales = MLXArray.zeros([32, 4], dtype: .uint8)
        let nvGS = MLXArray(Float(1.0))
        let nvSpec = BasisTransformConverter.inferUntouchedQuantization(
            packed: nvPacked, scales: nvScales, biases: nil, globalScale: nvGS, configured: nil, isDirectGlobalScale: false)
        #expect(nvSpec.mode == .nvfp4 && nvSpec.groupSize == 16 && nvSpec.bits == 4)

        let mx8Packed = MLXArray.zeros([32, 16], dtype: .uint32)
        let mx8Scales = MLXArray.zeros([32, 2], dtype: .uint8)
        let mx8Spec = BasisTransformConverter.inferUntouchedQuantization(
            packed: mx8Packed, scales: mx8Scales, biases: nil, globalScale: nil, configured: nil, isDirectGlobalScale: false)
        #expect(mx8Spec.mode == .mxfp8 && mx8Spec.groupSize == 32 && mx8Spec.bits == 8)
    }
}
