import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum DynamicGraphTestFixtures {
    static func materializeCheckpoint(
        from stockModel: any LanguageModel,
        configJSON: String,
        in directory: URL
    ) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(configJSON.utf8).write(to: directory.appending(component: "config.json"))
        let flat = Dictionary(uniqueKeysWithValues: stockModel.parameters().flattened())
        try MLX.save(arrays: flat, metadata: ["format": "mlx"], url: directory.appending(component: "model.safetensors"))
    }

    static func configString(for family: TinyModel.Family, extra: String = "") -> String {
        "{" + extra + String(family.config.dropFirst())
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32))
        eval(diff)
        return diff.max().item(Float.self)
    }

    static func greedyTokenIDs(_ logits: MLXArray) -> [Int32] {
        let ids = argMax(logits, axis: -1).asType(.int32)
        eval(ids)
        return ids.asArray(Int32.self)
    }

    static func writeSafetensors(
        tensors: [(name: String, array: MLXArray)],
        to url: URL
    ) throws {
        var dict: [String: MLXArray] = [:]
        for item in tensors {
            dict[item.name] = item.array
        }
        try MLX.save(arrays: dict, metadata: ["format": "mlx"], url: url)
    }

    static func buildIndexedMoESpec(numExperts: Int = 4, numLayers: Int = 1) -> InferredModelSpec {
        let dims = ModelDimensionsSpec(vocabSize: 32, dModel: 16, numLayers: numLayers, intermediateSize: 32)
        let emb = EmbeddingsAndHeadSpec(hasTokenEmbeddings: true, hasLMHead: true, hasFinalNorm: true)
        let norms = ModelNormProfile(primaryNorm: .rmsNorm, eps: 1e-5)
        let backbone = ArchitectureBackbone(dimensions: dims, embeddingsAndHead: emb, norms: norms)
        let attn = AttentionSpec(
            variant: .gqa,
            projectionLayout: .splitQKV,
            geometry: AttentionGeometry(dModel: 16, nHeads: 2, nKV: 1, headDim: 8)
        )
        let moe = MoESpec(
            routingKind: .sparse,
            expertLayout: .indexedExperts,
            details: MoERoutingDetails(numExperts: numExperts, numExpertsPerToken: 2, moeIntermediateSize: 16),
            layerIndices: Array(0 ..< numLayers)
        )
        let schedule = (0 ..< numLayers).map { idx in
            LayerArchitectureSpec(
                layerIndex: idx,
                components: LayerComponentKinds(mixerKind: .attention, attentionVariant: .gqa, normKind: .rmsNorm, mlpVariant: .swiglu),
                capabilities: LayerCapabilities(isMoE: true, headDim: 8)
            )
        }
        let vision = MultimodalTowerSpec(modality: .vision, prefix: "vision_tower", layerCount: 1, hiddenSize: 16)
        let components = ArchitectureComponents(attention: attn, moe: moe, layerSchedule: schedule, multimodalTowers: [vision])
        let outcome = ArchitectureInspectionOutcome(confidence: 1.0, resolvedExecutionPath: .composedNative)
        return InferredModelSpec(backbone: backbone, components: components, outcome: outcome)
    }

    static func makeKernelMatrixSpec() -> InferredModelSpec {
        let dims = ModelDimensionsSpec(vocabSize: 64, dModel: 64, numLayers: 2, intermediateSize: 64)
        let emb = EmbeddingsAndHeadSpec(hasTokenEmbeddings: true, hasLMHead: true, hasFinalNorm: true)
        let norms = ModelNormProfile(primaryNorm: .rmsNorm, eps: 1e-5)
        let attn = AttentionSpec(
            variant: .gqa,
            projectionLayout: .splitQKV,
            geometry: AttentionGeometry(dModel: 64, nHeads: 4, nKV: 2, headDim: 16),
            layerIndices: [1]
        )
        let rec = RecurrenceSpec(
            kind: .gatedDeltaNet,
            dimensions: RecurrenceDimensions(numKeyHeads: 2, numValueHeads: 4, keyHeadDim: 16, valueHeadDim: 16, convKernelSize: 4),
            layerIndices: [0]
        )
        let moe = MoESpec(
            routingKind: .sparse,
            expertLayout: .switchMLP,
            details: MoERoutingDetails(numExperts: 4, numExpertsPerToken: 2, moeIntermediateSize: 64),
            layerIndices: [1]
        )
        let schedule = [
            LayerArchitectureSpec(layerIndex: 0, components: LayerComponentKinds(mixerKind: .recurrence, recurrenceKind: .gatedDeltaNet, mlpVariant: .swiglu)),
            LayerArchitectureSpec(layerIndex: 1, components: LayerComponentKinds(mixerKind: .attention, attentionVariant: .gqa, mlpVariant: .swiglu), capabilities: LayerCapabilities(isMoE: true, headDim: 16)),
        ]
        return InferredModelSpec(
            backbone: ArchitectureBackbone(dimensions: dims, embeddingsAndHead: emb, norms: norms),
            components: ArchitectureComponents(attention: attn, recurrence: rec, moe: moe, layerSchedule: schedule),
            quantization: QuantizationMetadataHint(primaryScheme: .affine, details: QuantizationMetadataHint.Details(bits: 4, groupSize: 64)),
            outcome: ArchitectureInspectionOutcome(confidence: 1.0, resolvedExecutionPath: .composedNative)
        )
    }
}

@Suite("DynamicGraphAssembler #228 numerical parity vs stock MLX TinyModel fixtures", .serialized)
struct DynamicGraphParityTests {
    @Test("Dense GQA TinyModel(.qwen3Small) matches stock logits and greedy tokens across prefill and decode")
    func denseGQAParity() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "dg-qwen3-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let stock = try TinyModel.make(.qwen3Small)
        try DynamicGraphTestFixtures.materializeCheckpoint(from: stock, configJSON: TinyModel.Family.qwen3Small.config, in: dir)

        let assembled = try await DynamicGraphAssembler.assemble(from: dir)
        defer { await assembled.store.close() }

        let prompt = MLXArray([Int32(1), 5, 11, 23, 7]).reshaped(1, 5)
        let stockCache = try stock.newCache(parameters: nil)
        let dynCache = try assembled.model.newCache(parameters: nil)
        let stockPrefill = stock(LMInput.Text(tokens: prompt), cache: stockCache, state: nil)
        let dynPrefill = assembled.model(LMInput.Text(tokens: prompt), cache: dynCache, state: nil)

        #expect(DynamicGraphTestFixtures.maxAbsDiff(stockPrefill.logits, dynPrefill.logits) < 1e-4)
        #expect(DynamicGraphTestFixtures.greedyTokenIDs(stockPrefill.logits) == DynamicGraphTestFixtures.greedyTokenIDs(dynPrefill.logits))

        let nextToken = MLXArray([Int32(42)]).reshaped(1, 1)
        let stockStep = stock(LMInput.Text(tokens: nextToken), cache: stockCache, state: stockPrefill.state)
        let dynStep = assembled.model(LMInput.Text(tokens: nextToken), cache: dynCache, state: dynPrefill.state)

        #expect(DynamicGraphTestFixtures.maxAbsDiff(stockStep.logits, dynStep.logits) < 1e-4)
        #expect(DynamicGraphTestFixtures.greedyTokenIDs(stockStep.logits) == DynamicGraphTestFixtures.greedyTokenIDs(dynStep.logits))
        await assembled.store.close()
    }

    @Test("QK-norm, sliding-window, and zero-centered RMSNorm TinyModel(.gemma3) matches stock parity (#228)")
    func gemma3SlidingWindowAndQKNormParity() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "dg-gemma3-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let extra = "\"rope_theta\": 1000000.0, \"rope_local_base_freq\": 10000.0, \"rms_norm_eps\": 1e-6, \"tie_word_embeddings\": false,"
        let stock = try TinyModel.make(.gemma3, adding: extra)
        let cfg = DynamicGraphTestFixtures.configString(for: .gemma3, extra: extra)
        try DynamicGraphTestFixtures.materializeCheckpoint(from: stock, configJSON: cfg, in: dir)

        let assembled = try await DynamicGraphAssembler.assemble(from: dir)
        let prompt = MLXArray([Int32(2), 9, 17, 4, 19, 31]).reshaped(1, 6)
        let stockCache = try stock.newCache(parameters: nil)
        let dynCache = try assembled.model.newCache(parameters: nil)
        let stockOut = stock(LMInput.Text(tokens: prompt), cache: stockCache, state: nil)
        let dynOut = assembled.model(LMInput.Text(tokens: prompt), cache: dynCache, state: nil)

        #expect(DynamicGraphTestFixtures.maxAbsDiff(stockOut.logits, dynOut.logits) < 1e-4)
        #expect(DynamicGraphTestFixtures.greedyTokenIDs(stockOut.logits) == DynamicGraphTestFixtures.greedyTokenIDs(dynOut.logits))
        #expect(assembled.plan.layers[0].isSlidingWindow)
        #expect(!assembled.plan.layers[1].isSlidingWindow)
        await assembled.store.close()
    }

    @Test("Sparse MoE TinyModel(.qwen3Moe) matches stock logits, greedy tokens, and FusedMoERouterKernel indices (#228)")
    func qwen3MoEParityAndRouterIndices() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "dg-qwen3moe-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let extra = "\"rope_theta\": 1000000.0,"
        let stock = try TinyModel.make(.qwen3Moe, adding: extra)
        let cfg = DynamicGraphTestFixtures.configString(for: .qwen3Moe, extra: extra)
        try DynamicGraphTestFixtures.materializeCheckpoint(from: stock, configJSON: cfg, in: dir)

        let assembled = try await DynamicGraphAssembler.assemble(from: dir)
        let prompt = MLXArray([Int32(3), 12, 27, 8]).reshaped(1, 4)
        let stockCache = try stock.newCache(parameters: nil)
        let dynCache = try assembled.model.newCache(parameters: nil)
        let stockOut = stock(LMInput.Text(tokens: prompt), cache: stockCache, state: nil)
        let dynOut = assembled.model(LMInput.Text(tokens: prompt), cache: dynCache, state: nil)

        #expect(DynamicGraphTestFixtures.maxAbsDiff(stockOut.logits, dynOut.logits) < 1e-4)
        #expect(DynamicGraphTestFixtures.greedyTokenIDs(stockOut.logits) == DynamicGraphTestFixtures.greedyTokenIDs(dynOut.logits))

        let moe = try #require(assembled.model.model.layers.first?.mlp as? DynamicMoEBlock)
        let routerIndices = try #require(moe.lastRouterIndices)
        eval(routerIndices)
        #expect(routerIndices.shape == [1, 4, 2])
        let probeOut = FusedMoERouterKernel.reference(moe.gate(MLXRandom.normal([1, 2, 64], key: MLXRandom.RandomState(seed: 1))), k: 2)
        eval(probeOut.indices)
        #expect(probeOut.indices.shape == [1, 2, 2])
        await assembled.store.close()
    }

    @Test("Hybrid GatedDeltaNet + Attention TinyModel(.qwen35) matches stock parity and threads LMOutput.state (#228, DJ-13)")
    func qwen35HybridGatedDeltaParity() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "dg-qwen35-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let extra = "\"partial_rotary_factor\": 0.25, \"rope_theta\": 100000.0,"
        let stock = try TinyModel.make(.qwen35, adding: extra)
        let cfg = DynamicGraphTestFixtures.configString(for: .qwen35, extra: extra)
        try DynamicGraphTestFixtures.materializeCheckpoint(from: stock, configJSON: cfg, in: dir)

        let assembled = try await DynamicGraphAssembler.assemble(from: dir)
        let prompt = MLXArray([Int32(4), 15, 22, 9]).reshaped(1, 4)
        let stockCache = try stock.newCache(parameters: nil)
        let dynCache = try assembled.model.newCache(parameters: nil)
        let stockOut = stock(LMInput.Text(tokens: prompt), cache: stockCache, state: nil)
        let dynOut = assembled.model(LMInput.Text(tokens: prompt), cache: dynCache, state: nil)

        #expect(DynamicGraphTestFixtures.maxAbsDiff(stockOut.logits, dynOut.logits) < 1e-4)
        #expect(DynamicGraphTestFixtures.greedyTokenIDs(stockOut.logits) == DynamicGraphTestFixtures.greedyTokenIDs(dynOut.logits))
        #expect(dynOut.state?[DynamicGraphModel.recurrentStepsKey] == 4)

        let nextTok = MLXArray([Int32(18)]).reshaped(1, 1)
        let stockNext = stock(LMInput.Text(tokens: nextTok), cache: stockCache, state: stockOut.state)
        let dynNext = assembled.model(LMInput.Text(tokens: nextTok), cache: dynCache, state: dynOut.state)

        #expect(DynamicGraphTestFixtures.maxAbsDiff(stockNext.logits, dynNext.logits) < 1e-4)
        #expect(DynamicGraphTestFixtures.greedyTokenIDs(stockNext.logits) == DynamicGraphTestFixtures.greedyTokenIDs(dynNext.logits))
        #expect(dynNext.state?[DynamicGraphModel.recurrentStepsKey] == 5)
        await assembled.store.close()
    }
}

@Suite("LazyWeightStore mmap isolation, cold-expert skipping, and DJ-16 bounds checks", .serialized)
struct LazyWeightStoreTests {
    @Test("LazyWeightStore leaves cold indexed experts and inactive vision tower unmaterialized until requested")
    func lazyMmapColdExpertsAndInactiveTowers() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "dg-lazy-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let spec = DynamicGraphTestFixtures.buildIndexedMoESpec(numExperts: 4, numLayers: 1)
        var tensors: [(String, MLXArray)] = [
            ("model.embed_tokens.weight", MLXArray.ones([32, 16], dtype: .float32)),
            ("model.norm.weight", MLXArray.ones([16], dtype: .float32)),
            ("lm_head.weight", MLXArray.ones([32, 16], dtype: .float32)),
            ("model.layers.0.mlp.gate.weight", MLXArray.ones([4, 16], dtype: .float32)),
            ("vision_tower.blocks.0.attn.weight", MLXArray.ones([16, 16], dtype: .float32)),
        ]
        for expertIdx in 0 ..< 4 {
            let val = Float(expertIdx + 1)
            tensors.append(("model.layers.0.mlp.experts.\(expertIdx).gate_proj.weight", MLXArray.ones([16, 16], dtype: .float32) * val))
            tensors.append(("model.layers.0.mlp.experts.\(expertIdx).up_proj.weight", MLXArray.ones([16, 16], dtype: .float32) * val))
            tensors.append(("model.layers.0.mlp.experts.\(expertIdx).down_proj.weight", MLXArray.ones([16, 16], dtype: .float32) * val))
        }
        try DynamicGraphTestFixtures.writeSafetensors(tensors: tensors, to: dir.appending(component: "model.safetensors"))

        let store = try LazyWeightStore(directory: dir)
        let initialStats = await store.stats()
        #expect(initialStats.mappedShardCount == 0)
        #expect(initialStats.materializedTensorCount == 0)

        let plan = try DynamicGraphPlan.compile(from: spec)
        var options = DynamicKernelBindingOptions.default
        options.lazyMoEExperts = true
        options.warmExpertIndicesByLayer = [0: [1]]

        let loaded = try await store.loadNonColdTensors(plan: plan, options: options)
        #expect(loaded["model.layers.0.mlp.experts.1.gate_proj.weight"] != nil)
        #expect(loaded["model.layers.0.mlp.experts.0.gate_proj.weight"] == nil)
        #expect(loaded["model.layers.0.mlp.experts.2.gate_proj.weight"] == nil)
        #expect(loaded["vision_tower.blocks.0.attn.weight"] == nil)
        #expect(await !store.isMaterialized("model.layers.0.mlp.experts.0.gate_proj.weight"))
        #expect(await !store.isMaterialized("vision_tower.blocks.0.attn.weight"))
        #expect(await store.isMapped(shardID: "model.safetensors"))

        let model = DynamicGraphModel(plan: plan)
        try await DynamicGraphAssembler.hydrateIndexedExpert(layerIndex: 0, expertIndex: 2, into: model, from: store)
        #expect(await store.isMaterialized("model.layers.0.mlp.experts.2.gate_proj.weight"))
        #expect(await !store.isMaterialized("model.layers.0.mlp.experts.3.gate_proj.weight"))

        await store.close()
        let closedStats = await store.stats()
        #expect(closedStats.mappedShardCount == 0)
        #expect(closedStats.materializedTensorCount == 0)
    }

    @Test("loadExpertSlice slices single expert from packed 3D tensor without materializing full bank")
    func lazyExpertSliceFromPacked3D() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "dg-slice-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let packed = MLXArray(Array(0 ..< 4 * 2 * 4).map(Float.init), [4, 2, 4])
        try DynamicGraphTestFixtures.writeSafetensors(
            tensors: [("model.layers.0.mlp.switch_mlp.gate_proj.weight", packed)],
            to: dir.appending(component: "model.safetensors")
        )
        let store = try LazyWeightStore(directory: dir)
        let slice = try await store.loadExpertSlice("model.layers.0.mlp.switch_mlp.gate_proj.weight", expertIndex: 2)
        #expect(slice.shape == [1, 2, 4])
        #expect(slice.toArray(as: Float.self) == Array(16 ..< 24).map(Float.init))
        #expect(await !store.isMaterialized("model.layers.0.mlp.switch_mlp.gate_proj.weight"))
        await store.close()
    }

    @Test("LazyWeightStore and DynamicGraphPlan reject symlinks, traversal, oversized tensors, and BSL-401 unmapped tensors (DJ-16)")
    func securityAndBoundsRejections() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "dg-sec-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let outside = FileManager.default.temporaryDirectory.appending(path: "dg-outside-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: outside) }
        try DynamicGraphTestFixtures.writeSafetensors(
            tensors: [("model.norm.weight", MLXArray.ones([16], dtype: .float32))],
            to: outside
        )
        let symlinkURL = dir.appending(component: "model.safetensors")
        try FileManager.default.createSymbolicLink(at: symlinkURL, withDestinationURL: outside)
        #expect(throws: BasaltError.self) {
            _ = try LazyWeightStore(directory: dir)
        }

        try FileManager.default.removeItem(at: symlinkURL)
        try DynamicGraphTestFixtures.writeSafetensors(
            tensors: [("model.norm.weight", MLXArray.ones([16], dtype: .float32))],
            to: symlinkURL
        )
        #expect(throws: BasaltError.self) {
            _ = try LazyWeightStore(directory: dir, maxTensorBytes: 16)
        }

        let traversalURL = dir.appending(component: "..")
        #expect(throws: BasaltError.self) {
            _ = try LazyWeightStore(directory: traversalURL)
        }

        let exoticSpec = InferredModelSpec(
            backbone: ArchitectureBackbone(
                dimensions: ModelDimensionsSpec(vocabSize: 32, dModel: 16, numLayers: 1),
                embeddingsAndHead: EmbeddingsAndHeadSpec(),
                norms: ModelNormProfile(primaryNorm: .rmsNorm)
            ),
            components: ArchitectureComponents(),
            outcome: ArchitectureInspectionOutcome(
                confidence: 0.5,
                unmappedTensors: ["exotic.unknown.tensor"],
                resolvedExecutionPath: .exoticIRFallbackRequired
            )
        )
        #expect(throws: BasaltError.self) {
            _ = try DynamicGraphPlan.compile(from: exoticSpec)
        }
    }
}

@Suite("DynamicGraphKernelBinder, Speculative HiddenStateTap/DraftHeadBinding, and Dispatch Timing", .serialized)
struct DynamicGraphKernelAndSpeculativeTests {
    @Test("DynamicGraphKernelBinder attaches Affine, MXFP4, NVFP4, MACaQ, FlatQuant, LIRQuant, FusedMoERouter, and GatedDeltaFastPath with explainable report")
    func kernelBindingMatrixAndExplainReport() throws {
        let spec = DynamicGraphTestFixtures.makeKernelMatrixSpec()

        var options = DynamicKernelBindingOptions.default
        options.macaqSpecs["model.layers.1.self_attn.q_proj"] = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .mxfp4, hadamardBlock: 64)
        options.flatQuantSpecs["model.layers.1.self_attn.k_proj"] = FlatQuantLayerSpec(bits: 4, groupSize: 32, mode: .affine, d1: 8, d2: 8)
        options.lirQuantSpecs["model.layers.1.self_attn.v_proj"] = LIRQuantLayerSpec(bits: 4, groupSize: 32, mode: .affine, subspaceDim: 64, numLayers: 1, pairsPerLayer: 1)

        let descriptors = [
            TensorDescriptor(name: "model.layers.1.self_attn.o_proj.scales", shape: [64, 2], dtype: "U8", byteOffset: 0, byteLength: 128, shardID: "s0"),
            TensorDescriptor(name: "model.layers.0.mlp.gate_proj.scales", shape: [64, 4], dtype: "U8", byteOffset: 128, byteLength: 256, shardID: "s0"),
            TensorDescriptor(name: "model.layers.0.mlp.gate_proj.global_scale", shape: [1], dtype: "F32", byteOffset: 384, byteLength: 4, shardID: "s0"),
        ]
        let compiled = try DynamicGraphAssembler.compile(spec: spec, options: options, descriptors: descriptors)
        let named = Dictionary(uniqueKeysWithValues: compiled.model.namedModules())

        #expect(named["model.layers.1.self_attn.q_proj"] is MACaQQuantizedLinear)
        #expect(named["model.layers.1.self_attn.k_proj"] is FlatQuantLinear)
        #expect(named["model.layers.1.self_attn.v_proj"] is LIRQuantLinear)
        #expect((named["model.layers.1.self_attn.o_proj"] as? QuantizedLinear)?.mode == .mxfp4)
        #expect((named["model.layers.0.mlp.gate_proj"] as? QuantizedLinear)?.mode == .nvfp4)
        #expect((named["model.layers.0.mlp.up_proj"] as? QuantizedLinear)?.mode == .affine)

        let explanation = compiled.report.explain()
        #expect(explanation.contains("macaq"))
        #expect(explanation.contains("flat_quant"))
        #expect(explanation.contains("lir_quant"))
        #expect(explanation.contains("mxfp4"))
        #expect(explanation.contains("nvfp4"))
        #expect(explanation.contains("fused_moe_router"))
        #expect(explanation.contains("gated_delta_fast_path"))
        #expect(compiled.timing.totalAssemblyNs > 0)
        #expect(compiled.timing.totalAssemblyNs < 10_000_000_000)
    }

    @Test("HiddenStateTap and DraftHeadBinding attach EAGLE-3 and SpecTr OT cleanly without architecture adapters")
    func speculativeHiddenStateTapAndDraftHeadBinding() throws {
        let dims = ModelDimensionsSpec(vocabSize: 64, dModel: 32, numLayers: 4, intermediateSize: 64)
        let emb = EmbeddingsAndHeadSpec(hasTokenEmbeddings: true, hasLMHead: true, hasFinalNorm: true)
        let norms = ModelNormProfile(primaryNorm: .rmsNorm, eps: 1e-5)
        let attn = AttentionSpec(
            variant: .gqa,
            projectionLayout: .splitQKV,
            geometry: AttentionGeometry(dModel: 32, nHeads: 4, nKV: 2, headDim: 8)
        )
        let schedule = (0 ..< 4).map { idx in
            LayerArchitectureSpec(
                layerIndex: idx,
                components: LayerComponentKinds(mixerKind: .attention, attentionVariant: .gqa, normKind: .rmsNorm, mlpVariant: .swiglu),
                capabilities: LayerCapabilities(headDim: 8)
            )
        }
        let spec = InferredModelSpec(
            backbone: ArchitectureBackbone(dimensions: dims, embeddingsAndHead: emb, norms: norms),
            components: ArchitectureComponents(attention: attn, layerSchedule: schedule),
            outcome: ArchitectureInspectionOutcome(confidence: 1.0, resolvedExecutionPath: .composedNative)
        )
        let compiled = try DynamicGraphAssembler.compile(spec: spec)
        let eagleHead = EAGLE3FusionHead(hiddenSize: 32, vocabSize: 64, tapConfig: EAGLE3LayerTapConfig(lowLayer: 0, midLayer: 2, highLayer: 3))
        let eagleBinding = EAGLE3DraftHeadBinding(head: eagleHead)
        compiled.model.attachDraftHead(eagleBinding)

        let tokens = MLXArray([Int32(1), 2, 3]).reshaped(1, 3)
        let out = compiled.model(LMInput.Text(tokens: tokens), cache: nil, state: nil)
        eval(out.logits)
        let eagleCandidates = try #require(try compiled.model.draftCandidatesFromLastForward(k: 4))
        eval(eagleCandidates.tokens, eagleCandidates.logits)
        #expect(eagleCandidates.tokens.shape == [1, 3, 4])
        #expect(eagleCandidates.logits.shape == [1, 3, 64])

        let specTrBinding = SpecTrDraftHeadBinding(draftHead: Linear(32, 64, bias: false), temperature: 0.0, seed: 77)
        compiled.model.attachDraftHead(specTrBinding)
        _ = compiled.model(LMInput.Text(tokens: tokens), cache: nil, state: nil)
        let specTrCandidates = try #require(try compiled.model.draftCandidatesFromLastForward(k: 2))
        eval(specTrCandidates.tokens, specTrCandidates.logits)
        #expect(specTrCandidates.tokens.shape == [1, 3, 2])
    }
}
