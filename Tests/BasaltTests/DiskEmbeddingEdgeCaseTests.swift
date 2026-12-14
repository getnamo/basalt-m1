import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import MLXNN
import NIOCore
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

extension DiskEmbeddingTests {
    static func quantizedCheckpoint(groupSize: Int, bits: Int, hiddenPerLayer: Int = 32) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("ple-q-\(groupSize)-\(bits)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var config = try #require(try JSONSerialization.jsonObject(with: Data(TinyModel.Family.gemma4.config.utf8)) as? [String: Any])
        config["hidden_size_per_layer_input"] = hiddenPerLayer
        let modelData = try JSONSerialization.data(withJSONObject: config)
        let model = try withRandomState(MLXRandom.RandomState(seed: TinyModel.Family.gemma4.seed)) {
            let built = try TinyModel.Family.gemma4.model(modelData)
            TinyModel.seedSpecialParameters(built, family: .gemma4)
            return built
        }
        try model.prepare()
        eval(model)
        config["quantization"] = ["group_size": groupSize, "bits": bits, "mode": "affine"]
        quantize(model: model, groupSize: groupSize, bits: bits, filter: { path, _ in path.hasSuffix(DiskEmbeddingLoader.tableName) })
        eval(model)
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appendingPathComponent("config.json"))
        try save(arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()), url: directory.appendingPathComponent("model.safetensors"))
        return directory
    }

    @Test("Quantized disk-backed PLE matches resident logits bitwise and 16 greedy tokens across group sizes 32, 64, 128 and 4/8-bit (#940)", arguments: [
        (32, 4),
        (64, 4),
        (128, 4),
        (64, 8),
    ] as [(Int, Int)])
    func quantizedGroupSizesParity(groupSize: Int, bits: Int) async throws {
        let directory = try Self.quantizedCheckpoint(groupSize: groupSize, bits: bits)
        defer { try? FileManager.default.removeItem(at: directory) }
        let resident = try await ExpertStreamingParityTests.outputs(try await loadModelContainer(from: directory, using: ByteTokenizerLoader()))
        let container = try await Self.onDisk(directory)
        let disk = try await ExpertStreamingParityTests.outputs(container)
        #expect(disk.tokens == resident.tokens)
        #expect(disk.logits == resident.logits)
        let quantization = await container.perform { Self.store(in: $0.model)?.index.quantization }
        #expect(quantization == NGramQuantization(groupSize: groupSize, bits: bits, mode: .affine))
    }

    @Test("Batched prefill rows [2, 5] match resident logits bitwise and deduplicate unique tokens across the batch (#940)", arguments: [false, true])
    func batchedPrefillParity(quantized: Bool) async throws {
        let directory = try Self.checkpoint(quantized: quantized)
        defer { try? FileManager.default.removeItem(at: directory) }
        let resident = try await loadModelContainer(from: directory, using: ByteTokenizerLoader())
        let disk = try await Self.onDisk(directory)
        let batchTokens: [Int32] = [7, 3, 200, 7, 15, 3, 42, 200, 15, 9]
        let residentLogits = try await resident.perform { (context: ModelContext) throws -> [Float] in
            let batch = MLXArray(batchTokens).reshaped(2, 5)
            return context.model(batch, cache: try context.model.newCache(parameters: nil)).asType(.float32).flattened().asArray(Float.self)
        }
        let (diskLogits, stats) = try await disk.perform { (context: ModelContext) throws -> ([Float], NGramRowCacheStats) in
            let store = try #require(Self.store(in: context.model))
            store.resetStats()
            let batch = MLXArray(batchTokens).reshaped(2, 5)
            let logits = context.model(batch, cache: try context.model.newCache(parameters: nil)).asType(.float32).flattened().asArray(Float.self)
            return (logits, store.stats)
        }
        #expect(diskLogits == residentLogits)
        #expect(stats.misses == 6 && stats.hits == 4)
    }

    @Test("Out-of-range token IDs clamp cleanly to [0, vocab - 1] and empty batches return zero-length output (#940)")
    func outOfRangeAndEmptyInput() async throws {
        let directory = try Self.checkpoint(quantized: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let container = try await Self.onDisk(directory)
        try await container.perform { (context: ModelContext) throws in
            let embedding = try #require(context.model.namedModules().compactMap { $0.1 as? DiskEmbedding }.first)
            let lastRow = embedding.store.index.totalRows - 1
            let probed = embedding(MLXArray([Int32(-5), -1, 0, Int32(lastRow), Int32(lastRow + 1), Int32(lastRow + 99)])).asType(.float32)
            eval(probed)
            let width = embedding.store.index.embedDim
            #expect(probed.shape == [6, width])
            let rows = (0 ..< 6).map { probed[$0].asArray(Float.self) }
            #expect(rows[0] == rows[2] && rows[1] == rows[2])
            #expect(rows[4] == rows[3] && rows[5] == rows[3])
            embedding.store.resetStats()
            let empty = embedding(MLXArray.zeros([1, 0], dtype: .int32))
            #expect(empty.shape == [1, 0, width])
            #expect(embedding.store.stats.misses == 0)
        }
    }

    @Test("Symlinked extensionless read-only HF blob shards load with exact parity and intact fit accounting (#940)")
    func symlinkedReadOnlyBlobShardParityAndFit() async throws {
        let source = try Self.checkpoint(quantized: true)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ple-hf-symlink-\(UUID().uuidString)")
        let blobs = root.appending(component: "blobs")
        let snapshot = root.appending(component: "snapshots/main")
        defer {
            try? FileManager.default.removeItem(at: source)
            try? FileManager.default.removeItem(at: root)
        }
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
        let blob = blobs.appending(component: "sha256_deadbeef_no_extension")
        let sourceShard = source.appending(component: "model.safetensors")
        let originalBytes = try Data(contentsOf: sourceShard)
        try FileManager.default.copyItem(at: sourceShard, to: blob)
        try FileManager.default.setAttributes([.posixPermissions: 0o444], ofItemAtPath: blob.path)
        try FileManager.default.copyItem(at: source.appending(component: "config.json"), to: snapshot.appending(component: "config.json"))
        try FileManager.default.createSymbolicLink(at: snapshot.appending(component: "model.safetensors"), withDestinationURL: blob)

        let resident = try await ExpertStreamingParityTests.outputs(try await loadModelContainer(from: snapshot, using: ByteTokenizerLoader()))
        let disk = try await ExpertStreamingParityTests.outputs(try await Self.onDisk(snapshot))
        #expect(disk.tokens == resident.tokens)
        #expect(disk.logits == resident.logits)
        #expect(try Data(contentsOf: blob) == originalBytes)
        #expect(ModelFitAnalyzer.ssdResidentBytes(in: snapshot, perLayerTableOnDisk: true) == ModelFitAnalyzer.perLayerTableBytes(in: source))
    }
}

extension DiskEmbeddingTests {
    @Test("Bidirectional language_model. prefix resolution picks per-layer quantization overrides and rejects non-affine modes (#940)")
    func bidirectionalPerLayerQuantizationResolution() throws {
        let strippedOverride = """
        {"model_type": "gemma4", "quantization": {"group_size": 64, "bits": 4, "model.embed_tokens_per_layer": {"group_size": 32, "bits": 8}}}
        """
        let baseStripped = try JSONDecoder.json5().decode(BaseConfiguration.self, from: Data(strippedOverride.utf8))
        let resolvedStripped = try DiskEmbeddingLoader.quantization(
            baseStripped, path: "language_model.model.embed_tokens_per_layer",
            sourcePrefix: "language_model.model.embed_tokens_per_layer", quantized: true)
        #expect(resolvedStripped == NGramQuantization(groupSize: 32, bits: 8, mode: .affine))

        let prefixedOverride = """
        {"model_type": "gemma4_text", "quantization": {"group_size": 64, "bits": 4, "language_model.model.embed_tokens_per_layer": {"group_size": 128, "bits": 4}}}
        """
        let basePrefixed = try JSONDecoder.json5().decode(BaseConfiguration.self, from: Data(prefixedOverride.utf8))
        let resolvedPrefixed = try DiskEmbeddingLoader.quantization(
            basePrefixed, path: "model.embed_tokens_per_layer",
            sourcePrefix: "model.embed_tokens_per_layer", quantized: true)
        #expect(resolvedPrefixed == NGramQuantization(groupSize: 128, bits: 4, mode: .affine))

        let mxfp4 = """
        {"model_type": "gemma4_text", "quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"}}
        """
        let baseMXFP4 = try JSONDecoder.json5().decode(BaseConfiguration.self, from: Data(mxfp4.utf8))
        #expect(throws: (any Error).self) {
            _ = try DiskEmbeddingLoader.quantization(baseMXFP4, path: "model.embed_tokens_per_layer", quantized: true)
        }
    }

    @Test("ModelFitAnalyzer, MemoryEvaluator and auto-enable reflect PLE-on-disk fit improvement on tight 8–16 GB budgets (#940)")
    func fitAndAutoEnableOnTightBudget() async throws {
        let directory = try Self.checkpoint(quantized: false)
        let moe = try Self.checkpoint(quantized: false, family: .gemma4Moe)
        defer {
            try? FileManager.default.removeItem(at: directory)
            try? FileManager.default.removeItem(at: moe)
        }
        let shard = directory.appending(component: "model.safetensors")
        let totalBytes = try #require(FileManager.default.attributesOfItem(atPath: shard.path)[.size] as? Int64)
        let pleBytes = ModelFitAnalyzer.perLayerTableBytes(in: directory).rawValue
        #expect(pleBytes > 0 && pleBytes < totalBytes)

        let tightBudget = ByteCount(totalBytes - pleBytes / 2)
        let roomyBudget = ByteCount(totalBytes * 3)
        #expect(ModelFitAnalyzer.classifyDirectory(directory, workingSetBudget: tightBudget, perLayerTableOnDisk: false).fitLevel == .tooTight)
        #expect(ModelFitAnalyzer.classifyDirectory(directory, workingSetBudget: tightBudget, perLayerTableOnDisk: true).fitLevel.fitsResident)
        #expect(ModelFitAnalyzer.shouldAutoEnablePLEOnDisk(directory: directory, workingSetBudget: tightBudget))
        #expect(!ModelFitAnalyzer.shouldAutoEnablePLEOnDisk(directory: directory, workingSetBudget: roomyBudget))
        #expect(!ModelFitAnalyzer.shouldAutoEnablePLEOnDisk(directory: ExpertStreamingParityTests.fixtures.appendingPathComponent("qwen3"), workingSetBudget: tightBudget))
        #expect(!ModelFitAnalyzer.shouldAutoEnablePLEOnDisk(directory: moe, workingSetBudget: tightBudget))

        let nonAffine = FileManager.default.temporaryDirectory.appendingPathComponent("ple-mxfp4-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: nonAffine) }
        try FileManager.default.copyItem(at: directory, to: nonAffine)
        var nonAffineConfig = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: nonAffine.appending(component: "config.json"))) as? [String: Any])
        nonAffineConfig["quantization"] = ["group_size": 32, "bits": 4, "mode": "mxfp4"]
        try JSONSerialization.data(withJSONObject: nonAffineConfig).write(to: nonAffine.appending(component: "config.json"))
        #expect(!ModelFitAnalyzer.shouldAutoEnablePLEOnDisk(directory: nonAffine, workingSetBudget: tightBudget))

        let localSize = OrchestratorPolicy.resolvedDirectorySize(at: directory)
        let diskLoaded = Int64(Double(localSize - pleBytes) * 1.15)
        let residentLoaded = Int64(Double(localSize) * 1.15)
        let gpuBudget = (diskLoaded + residentLoaded) / 2
        let resources = SystemProfiler.SystemResources(
            totalRAM: gpuBudget * 2, availableRAM: gpuBudget, cpuCores: 8,
            gpuName: "Apple M4", gpuMemory: gpuBudget, diskSpace: 0, osVersion: "15", chipModel: "M4")
        let residentFit = await MemoryEvaluator(perLayerTableOnDisk: false).evaluate(directory: directory, resources: resources, contextLength: 0)
        let diskFit = await MemoryEvaluator(perLayerTableOnDisk: true).evaluate(directory: directory, resources: resources, contextLength: 0)
        #expect(!residentFit.fitsInMemory)
        #expect(residentFit.recommendation?.contains("--experimental-ple-on-disk") == true)
        #expect(diskFit.fitsInMemory)
        #expect(diskFit.requiredRAMBytes < residentFit.requiredRAMBytes)
        #expect(diskFit.maxContextBudgetTokens > residentFit.maxContextBudgetTokens)
    }

    @Test("/v1/models/preview accepts ple_on_disk query parameter and reports it in JSON (#940)")
    func previewModelPLEOnDiskQueryParam() async throws {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine, maxTokens: 65536, telemetry: TelemetryTracker())
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "org/mock-model"))
        let app = Application(router: server.makeRouter())
        try await app.test(.router) { client in
            try await client.execute(uri: "/v1/models/preview?model_id=mlx-community/Qwen3.6-27B-4bit&ple_on_disk=true", method: .get) { res in
                #expect(res.status == .ok)
                let body = try #require(try JSONSerialization.jsonObject(with: Data(String(buffer: res.body).utf8)) as? [String: Any])
                #expect(body["ple_on_disk"] as? Bool == true)
            }
            try await client.execute(uri: "/v1/models/preview?model_id=mlx-community/Qwen3.6-27B-4bit", method: .get) { res in
                #expect(res.status == .ok)
                let body = try #require(try JSONSerialization.jsonObject(with: Data(String(buffer: res.body).utf8)) as? [String: Any])
                #expect(body["ple_on_disk"] as? Bool == false)
            }
        }
    }
}

extension DiskEmbeddingTests {
    private static func copyWithConfigPatch(from source: URL, label: String, patch: (inout [String: Any]) -> Void) throws -> URL {
        let target = FileManager.default.temporaryDirectory.appendingPathComponent("ple-\(label)-\(UUID().uuidString)")
        try FileManager.default.copyItem(at: source, to: target)
        let configURL = target.appending(component: "config.json")
        var config = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: configURL)) as? [String: Any])
        patch(&config)
        try JSONSerialization.data(withJSONObject: config).write(to: configURL)
        return target
    }

    @Test("supportsDiskPerLayerTable, shouldAutoEnablePLEOnDisk and MemoryEvaluator reject incompatible quantization configs (#940)")
    func rejectsIncompatibleQuantizationConfigs() async throws {
        let base = try Self.checkpoint(quantized: false)
        defer { try? FileManager.default.removeItem(at: base) }
        let shard = base.appending(component: "model.safetensors")
        let totalBytes = try #require(FileManager.default.attributesOfItem(atPath: shard.path)[.size] as? Int64)
        let pleBytes = ModelFitAnalyzer.perLayerTableBytes(in: base).rawValue
        let tightBudget = ByteCount(totalBytes - pleBytes / 2)
        let localSize = OrchestratorPolicy.resolvedDirectorySize(at: base)
        let gpuBudget = (Int64(Double(localSize - pleBytes) * 1.15) + Int64(Double(localSize) * 1.15)) / 2
        let resources = SystemProfiler.SystemResources(
            totalRAM: gpuBudget * 2, availableRAM: gpuBudget, cpuCores: 8,
            gpuName: "Apple M4", gpuMemory: gpuBudget, diskSpace: 0, osVersion: "15", chipModel: "M4")

        let incompatiblePatches: [(String, (inout [String: Any]) -> Void)] = [
            ("mxfp4-qcfg", { $0["quantization_config"] = ["group_size": 32, "bits": 4, "mode": "mxfp4"] }),
            ("nf4-method", { $0["quantization"] = ["quant_method": "nf4", "group_size": 64, "bits": 4] }),
            ("qtip", { $0["qtip_quantization"] = ["bpw": 2.0] }),
            ("qat-static", { $0["qat_static_activations"] = ["version": 1] }),
        ]
        for (label, patch) in incompatiblePatches {
            let dir = try Self.copyWithConfigPatch(from: base, label: label, patch: patch)
            defer { try? FileManager.default.removeItem(at: dir) }
            #expect(!ModelFitAnalyzer.supportsDiskPerLayerTable(in: dir))
            #expect(!ModelFitAnalyzer.shouldAutoEnablePLEOnDisk(directory: dir, workingSetBudget: tightBudget))
            let assessment = await MemoryEvaluator(perLayerTableOnDisk: false).evaluate(directory: dir, resources: resources, contextLength: 0)
            #expect(!assessment.fitsInMemory)
            #expect(assessment.recommendation == nil)
        }

        let mlxAffine = try Self.copyWithConfigPatch(from: base, label: "mlx-affine") {
            $0["quantization_config"] = ["quant_method": "mlx", "group_size": 64, "bits": 4, "mode": "affine"]
        }
        defer { try? FileManager.default.removeItem(at: mlxAffine) }
        #expect(ModelFitAnalyzer.supportsDiskPerLayerTable(in: mlxAffine))
        #expect(ModelFitAnalyzer.shouldAutoEnablePLEOnDisk(directory: mlxAffine, workingSetBudget: tightBudget))
        let compatibleAssessment = await MemoryEvaluator(perLayerTableOnDisk: false).evaluate(directory: mlxAffine, resources: resources, contextLength: 0)
        #expect(compatibleAssessment.recommendation?.contains("--experimental-ple-on-disk") == true)
    }

    @Test("Gemma4AssistantAdmission and mtpAssistantPlan skip drafter that overcommits an auto-PLE tight budget (#940)")
    func mtpAssistantAdmissionRespectsAutoPLETightBudget() async throws {
        let directory = try Self.checkpoint(quantized: false, family: .gemma4Unified)
        let assistant = try Gemma4AssistantMTPTests.checkpoint()
        defer {
            try? FileManager.default.removeItem(at: directory)
            try? FileManager.default.removeItem(at: assistant)
        }
        let shard = directory.appending(component: "model.safetensors")
        let totalBytes = try #require(FileManager.default.attributesOfItem(atPath: shard.path)[.size] as? Int64)
        let pleBytes = ModelFitAnalyzer.perLayerTableBytes(in: directory).rawValue
        let kvBytes = ModelFitAnalyzer.estimatedKVBytes(directory: directory)
        let drafterBytes = MLXInferenceEngine.drafterBytes([assistant])
        #expect(pleBytes > 2 && drafterBytes.rawValue > 1)

        let headroom = min(pleBytes / 2, max(Int64(1), drafterBytes.rawValue - 1))
        let tightBudget = ByteCount(totalBytes - pleBytes + kvBytes.rawValue + headroom)
        #expect(ModelFitAnalyzer.shouldAutoEnablePLEOnDisk(directory: directory, workingSetBudget: tightBudget, kvBytes: kvBytes))

        let skipped = Gemma4AssistantAdmission.evaluate(Gemma4AssistantAdmission.Request(
            directory: directory, isMoE: false, drafterBytes: drafterBytes, explicitModel: true,
            workingSet: tightBudget, kvBytes: kvBytes, explicitStreaming: nil, disableStreaming: false,
            environment: [:], perLayerTableOnDisk: true))
        #expect(skipped == .skipExceedsWorkingSet(drafterBytes: drafterBytes, workingSet: tightBudget))
        #expect(!skipped.admitsDrafter && skipped.reserveBytes == .zero)

        let smallDrafter = ByteCount(max(1, headroom / 2))
        let admitted = Gemma4AssistantAdmission.evaluate(Gemma4AssistantAdmission.Request(
            directory: directory, isMoE: false, drafterBytes: smallDrafter, explicitModel: true,
            workingSet: tightBudget, kvBytes: kvBytes, explicitStreaming: nil, disableStreaming: false,
            environment: [:], perLayerTableOnDisk: true))
        #expect(admitted == .admit(reserving: smallDrafter))

        let engine = MLXInferenceEngine(EngineConfiguration(mtp: true, mtpModel: assistant.path))
        let tightPlan = await engine.mtpAssistantPlan(
            target: directory, source: directory, modelPath: directory.path, workingSet: tightBudget)
        #expect(tightPlan.skipDrafterLoad && tightPlan.assistants.isEmpty && tightPlan.reserveBytes == .zero)

        let roomyBudget = ByteCount(totalBytes + drafterBytes.rawValue + kvBytes.rawValue * 4 + 1_048_576)
        let roomyPlan = await engine.mtpAssistantPlan(
            target: directory, source: directory, modelPath: directory.path, workingSet: roomyBudget)
        #expect(!roomyPlan.skipDrafterLoad && roomyPlan.assistants.map(\.path) == [assistant.path] && roomyPlan.reserveBytes == drafterBytes)
    }
}
