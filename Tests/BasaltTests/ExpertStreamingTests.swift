import Foundation
import Testing
import ArgumentParser
import MLX
import MLXNN
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltCLI
@testable import BasaltInference

@Suite("Expert slot table and the Streaming fit tier behind --experimental-expert-streaming (#225)")
struct ExpertLRUTests {
    @Test("A repeat is a hit, a new expert a miss into a free slot, then the least recently used slot is reused; the experts of the current call keep their slots")
    func leastRecentlyUsedSlotGoesFirst() throws {
        var table = ExpertSlotTable(slots: 3)
        let placements = [table.place([1, 2]), table.place([3]), table.place([1]), table.place([1, 4])]
        let (first, third, again, next) = (try #require(placements[0]), try #require(placements[1]), try #require(placements[2]), try #require(placements[3]))
        #expect(first.loads == [.init(expert: 1, slot: 0), .init(expert: 2, slot: 1)] && first.misses == 2 && first.evictions == 0)
        #expect(third.slots == [2])
        #expect(again.loads.isEmpty && again.misses == 0 && again.slots == [0])
        #expect(next.loads == [.init(expert: 4, slot: 1)] && next.evictions == 1 && next.slots == [0, 1])
        #expect(table.slot(of: 2) == nil && table.slot(of: 3) == 2)
    }

    @Test("A call routed to more experts than there are slots, or naming one twice, is refused so the caller reads them without caching")
    func overflowRefused() {
        var table = ExpertSlotTable(slots: 2)
        #expect(table.place([1, 2, 3]) == nil)
        #expect(table.place([1, 1]) == nil)
        #expect(ExpertSlotTable(slots: 0).capacity == 0)
    }

    @Test("A prefetch for a sibling projection loads without counting; that projection's own call then counts the prefetched experts as misses once, not as hits")
    func prefetchCountsOnce() throws {
        var table = ExpertSlotTable(slots: 4)
        let placements = [table.place([5, 6], prefetch: true), table.place([5, 6]), table.place([5, 6])]
        let (ahead, own, later) = (try #require(placements[0]), try #require(placements[1]), try #require(placements[2]))
        #expect(ahead.loads.count == 2 && ahead.misses == 0)
        #expect(own.loads.isEmpty && own.misses == 2)
        #expect(later.misses == 0)
    }

    @Test("Warm start seeds ranked prefill experts without re-reading resident ones and orders LRU so the coldest rank evicts first")
    func warmStartRanksEvictionOrder() throws {
        var table = ExpertSlotTable(slots: 3)
        _ = table.place([20])
        let warmed = table.warm([10, 20, 30, 40])
        #expect(warmed.loads.map(\.expert) == [10, 30] && warmed.evictions == 0)
        #expect(table.slot(of: 10) != nil && table.slot(of: 20) != nil && table.slot(of: 30) != nil && table.slot(of: 40) == nil)
        let afterMissPlacement = table.place([99])
        let afterMiss = try #require(afterMissPlacement)
        #expect(afterMiss.evictions == 1 && table.slot(of: 30) == nil && table.slot(of: 10) != nil && table.slot(of: 20) != nil)
    }

    @Test("Per-layer prefetch gating throttles misses to zero and promotes consistently accurate ranks")
    func prefetchGateAdaptsByPrecision() throws {
        var gate = ExpertPrefetchGate(topK: 4)
        #expect(gate.select([7, 8, 9, 10]) == [7, 8])
        for _ in 0 ..< 3 { gate.observe(predicted: [7, 8, 9, 10], actual: [0, 1, 2, 3]) }
        #expect(gate.budget == 0 && gate.select([7, 8, 9, 10]).isEmpty)
        for _ in 0 ..< 6 { gate.observe(predicted: [7, 8, 9, 10], actual: [7, 8, 9, 10]) }
        #expect(gate.budget == 4 && gate.select([7, 8, 9, 10]) == [7, 8, 9, 10])
        var table = ExpertSlotTable(slots: 4)
        let placements = [table.place([7, 8], prefetch: true, speculative: true), table.place([7, 1])]
        let (ahead, used) = (try #require(placements[0]), try #require(placements[1]))
        #expect(ahead.loads.count == 2 && ahead.prefetchHits == 0)
        #expect(used.prefetchHits == 1)
    }

    @Test("The expert cache is the 25% placeholder of the expert weights unless --expert-cache-gb sets it")
    func cacheSize() throws {
        let weights = ByteCount(35_000)
        let share = try #require(ExpertStreamingFootprint(weights: weights, totalParameters: 35, activeParameters: 3, kv: .zero))
        #expect(share.expertCache == ByteCount(8_000))
        let fixed = try #require(ExpertStreamingFootprint(
            weights: weights, totalParameters: 35, activeParameters: 3, kv: .zero, streaming: ExpertStreaming(cacheBytes: ByteCount(1_000))))
        #expect(fixed.expertCache == ByteCount(1_000))
        #expect(fixed.required == ByteCount(4_000))
    }

    @Test("--expert-cache-gb sets the cache in bytes and is refused without --experimental-expert-streaming or when not positive")
    func options() async throws {
        #expect(try ExpertStreamingOptions.parse([]).setting == nil)
        #expect(try ExpertStreamingOptions.parse(["--experimental-expert-streaming"]).setting == ExpertStreaming())
        #expect(try ExpertStreamingOptions.parse(["--experimental-expert-streaming", "--expert-cache-gb", "2"]).setting == ExpertStreaming(cacheBytes: ByteCount(2 << 30)))
        #expect(throws: (any Error).self) { try ExpertStreamingOptions.parse(["--expert-cache-gb", "2"]) }
        #expect(throws: (any Error).self) { try ExpertStreamingOptions.parse(["--experimental-expert-streaming", "--expert-cache-gb", "0"]) }
        let engine = MLXInferenceEngine(EngineConfiguration(expertStreaming: ExpertStreaming()))
        #expect(await engine.expertCacheStats() == nil)
    }

    @Test("models check and serve --dry-run admit a Streaming-tier MoE only with --experimental-expert-streaming, sizing the context after resident weights and cache")
    func admission() async throws {
        let mac24 = SystemProfiler.SystemResources(
            totalRAM: 24 << 30, availableRAM: 16 << 30, cpuCores: 12, gpuName: "Apple M4 Pro",
            gpuMemory: 18 << 30, diskSpace: 0, osVersion: "26", chipModel: "M4 Pro")
        let moe = ModelDefinition(id: "org/Sparse-35B-A3B-8bit", name: "Sparse", family: .qwen, task: .chat, modality: .text,
                                  spec: .init(ramMB: 37_000, contextWindow: 131072, quantization: "8bit", quality: 0.9))
        let refused = await MemoryEvaluator().evaluate(definition: moe, resources: mac24, contextLength: 4096)
        #expect(refused.fitLevel == .moeTieredStreaming)
        #expect(!refused.fitsInMemory)
        #expect(refused.maxContextBudgetTokens == 0)
        let admitted = await MemoryEvaluator(expertStreaming: ExpertStreaming(cacheBytes: ByteCount(2 << 30)))
            .evaluate(definition: moe, resources: mac24, contextLength: 4096)
        #expect(admitted.fitLevel == .moeTieredStreaming)
        #expect(admitted.fitsInMemory)
        #expect(admitted.warning == nil)
        #expect(admitted.expertStreaming?.expertCache == ByteCount(2 << 30))
        #expect(admitted.maxContextBudgetTokens > 0)
        #expect(admitted.reportLines(kvZones: false, kvEvict: nil, fits: "ok", exceeds: "no").contains { $0.contains("Loads with experimental expert streaming") })
    }
}

@Suite("A tiny MoE loaded with experts streamed from its safetensors matches the resident model (#225)", .serialized)
struct ExpertStreamingParityTests {
    static let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/ReferenceLogits")
    static let prompt = (0 ..< 48).map { 1 + ($0 * 37 + 11) % 250 }

    static func outputs(_ container: ModelContainer) async throws -> (logits: [Float], tokens: [Int]) {
        try await container.perform { (context: ModelContext) throws -> ([Float], [Int]) in
            let inputs = MLXArray(prompt.map(Int32.init)).reshaped(1, -1)
            let logits = context.model(inputs, cache: try context.model.newCache(parameters: nil)).asType(.float32)
            return (logits.flattened().asArray(Float.self), try LookupFixture.baseline(context.model, prompt: prompt, maxTokens: 16))
        }
    }

    static func streamed(_ directory: URL, cache: ByteCount) async throws -> ModelContainer {
        try #require(try await streamedIfRouted(directory, cache: cache))
    }

    static func streamedIfRouted(_ directory: URL, cache: ByteCount) async throws -> ModelContainer? {
        try await ExpertStreamingLoader.loadContainer(
            from: directory, streaming: ExpertStreaming(cacheBytes: cache), tokenizerLoader: ByteTokenizerLoader())
    }

    static func refusal(_ directory: URL) async -> String? {
        do {
            _ = try await streamedIfRouted(directory, cache: ByteCount(1))
            return nil
        } catch {
            return "\(error)"
        }
    }

    static func rewriteHeader(of shard: URL, _ change: (inout [String: Any], Int) -> Void) throws {
        let data = try Data(contentsOf: shard)
        let length = Int(RawSpan(elements: Array(data.prefix(8)).span).load(fromByteOffset: 0, as: UInt64.self).littleEndian)
        var header = try #require(try JSONSerialization.jsonObject(with: data.subdata(in: 8 ..< 8 + length)) as? [String: Any])
        change(&header, data.count - 8 - length)
        let rewritten = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        try #require(rewritten.count <= length)
        try (data.prefix(8) + rewritten + Data(repeating: 0x20, count: length - rewritten.count) + data.suffix(from: 8 + length)).write(to: shard)
    }

    static func copy(_ family: String) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("expert-streaming-\(family)-\(UUID().uuidString)")
        try FileManager.default.copyItem(at: fixtures.appendingPathComponent(family), to: directory)
        return directory
    }

    static func quantized(_ source: URL) async throws -> URL {
        let family = source.lastPathComponent
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("expert-streaming-\(family)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var config = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: source.appendingPathComponent("config.json"))) as? [String: Any])
        config["quantization"] = ["group_size": 32, "bits": 4]
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appendingPathComponent("config.json"))
        let container = try await loadModelContainer(from: source, using: ByteTokenizerLoader())
        try await container.perform { context in
            quantize(model: context.model, groupSize: 32, bits: 4)
            try save(arrays: Dictionary(uniqueKeysWithValues: context.model.parameters().flattened()), url: directory.appendingPathComponent("model.safetensors"))
        }
        return directory
    }

    @Test("Logits are bitwise equal and 16 greedy tokens identical with a cache that holds every expert, half of them, or none beyond the current call",
          arguments: ["lfm2_moe", "gemma4_moe", "qwen3_moe", "qwen3_5_moe", "qwen3_next"], [false, true])
    func parity(family: String, quantized: Bool) async throws {
        let source = try Self.source(family)
        let directory = quantized ? try await Self.quantized(source) : source
        defer { Self.removeGenerated(source, directory) }
        let resident = try await Self.outputs(try await loadModelContainer(from: directory, using: ByteTokenizerLoader()))
        let full = try await Self.streamed(directory, cache: ByteCount(1 << 30))
        let total = try #require(await full.perform { ExpertStreamingLoader.store(in: $0.model)?.expertBytes })
        let quantizedLayouts = await full.perform { ExpertStreamingLoader.store(in: $0.model)?.layouts.map { $0.quantization != nil } }
        #expect(quantizedLayouts?.isEmpty == false && quantizedLayouts?.allSatisfy { $0 == quantized } == true)
        for cache in [ByteCount(1 << 30), total / 2, ByteCount(1)] {
            let container = cache == ByteCount(1 << 30) ? full : try await Self.streamed(directory, cache: cache)
            let streamed = try await Self.outputs(container)
            #expect(streamed.tokens == resident.tokens, "\(family) quantized \(quantized) cache \(cache)")
            #expect(streamed.logits == resident.logits, "\(family) quantized \(quantized) cache \(cache)")
            let stats = try #require(await container.perform { ExpertStreamingLoader.store(in: $0.model)?.stats })
            #expect(stats.misses > 0)
            #expect(cache == ByteCount(1) ? stats.hits == 0 : stats.hits > 0)
            #expect(cache == ByteCount(1 << 30) ? stats.evictions == 0 : stats.evictions > 0)
        }
    }

    @Test("With no --expert-cache-gb the loader sizes the cache itself and the streamed model still equals the resident one",
          arguments: ["qwen3_5_moe", "qwen3_next"])
    func automaticCache(family: String) async throws {
        let source = try Self.source(family)
        defer { Self.removeGenerated(source, source) }
        let resident = try await Self.outputs(try await loadModelContainer(from: source, using: ByteTokenizerLoader()))
        let loaded = try await ExpertStreamingLoader.loadContainer(from: source, streaming: ExpertStreaming(), tokenizerLoader: ByteTokenizerLoader())
        let container = try #require(loaded)
        let streamed = try await Self.outputs(container)
        #expect(streamed.tokens == resident.tokens && streamed.logits == resident.logits)
        let store = try #require(await container.perform { ExpertStreamingLoader.store(in: $0.model).map { ($0.stats, $0.capacity, $0.expertBytes) } })
        #expect(store.0.misses > 0)
        #expect(store.1 > .zero && store.1 <= ExpertStreaming().cache(forExperts: store.2))
    }

    @Test("The streamed model holds no expert weights: each expert projection keeps a one-element placeholder")
    func expertsStayOnDisk() async throws {
        let container = try await Self.streamed(Self.fixtures.appendingPathComponent("qwen3_moe"), cache: ByteCount(1))
        let shapes = await container.perform { context in
            context.model.parameters().flattened().filter { $0.0.contains("switch_mlp") }.map(\.1.shape)
        }
        #expect(!shapes.isEmpty)
        #expect(shapes.allSatisfy { $0 == [1] })
    }

    @Test("A Hugging Face snapshot whose shards are relative symlinks into blobs/ streams like the files themselves")
    func symlinkedSnapshot() async throws {
        let source = Self.fixtures.appendingPathComponent("lfm2_moe")
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("expert-streaming-hub-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let blobs = root.appendingPathComponent("blobs"), snapshot = root.appendingPathComponent("snapshots/rev")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
        for (index, name) in ["config.json", "model.safetensors"].enumerated() {
            try FileManager.default.copyItem(at: source.appendingPathComponent(name), to: blobs.appendingPathComponent("blob\(index)"))
            try FileManager.default.createSymbolicLink(atPath: snapshot.appendingPathComponent(name).path, withDestinationPath: "../../blobs/blob\(index)")
        }
        let resident = try await Self.outputs(try await loadModelContainer(from: source, using: ByteTokenizerLoader()))
        let streamed = try await Self.outputs(try await Self.streamed(snapshot, cache: ByteCount(1)))
        #expect(streamed.tokens == resident.tokens)
        #expect(streamed.logits == resident.logits)
    }

    @Test("The compacted expert tensor runs the quantized kernel the full one would: MLX picks gather_qmm_rhs by assignments per expert, so a sorted call over few of many experts passes sortedIndices only when the resident call would take that kernel")
    func residentKernelChoice() throws {
        let (x, weights, used) = withRandomState(MLXRandom.RandomState(seed: 7)) {
            (MLXRandom.normal([64, 1, 64]).asType(.bfloat16), MLXRandom.normal([32, 64, 64]).asType(.bfloat16), [3, 9, 17])
        }
        let (packed, scales, biases) = MLX.quantized(weights, groupSize: 32, bits: 4)
        let routed = (0 ..< 64).map { used[$0 * used.count / 64] }
        func multiply(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray?, _ indices: [Int], sorted: Bool) -> MLXArray {
            MLX.gatherQuantizedMM(
                x, w, scales: s, biases: b, rhsIndices: MLXArray(indices.map(UInt32.init)), transpose: true,
                groupSize: 32, bits: 4, sortedIndices: sorted)
        }
        let resident = multiply(packed, scales, biases, routed, sorted: true)
        let pick = MLXArray(used.map(Int32.init))
        let local = routed.map { used.firstIndex(of: $0)! }
        let compact = { (sorted: Bool) in multiply(packed[pick], scales[pick], biases.map { $0[pick] }, local, sorted: sorted) }
        #expect(!StreamedSwitchLinear.residentKernel(sorted: true, assignments: 64, experts: 32, quantized: true))
        #expect(StreamedSwitchLinear.residentKernel(sorted: true, assignments: 128, experts: 32, quantized: true))
        #expect(!StreamedSwitchLinear.residentKernel(sorted: false, assignments: 128, experts: 32, quantized: true))
        #expect(MLX.arrayEqual(compact(StreamedSwitchLinear.residentKernel(sorted: true, assignments: 64, experts: 32, quantized: true)), resident).item(Bool.self))
        #expect(!MLX.arrayEqual(compact(true), resident).item(Bool.self))
    }

    @Test("The streaming loader tries the model factories in the stock loader's order, MLXVLM first, so a model_type both register (gemma4) gets the implementation a resident load gets")
    func factoryOrder() async {
        let stock = ModelFactoryRegistry.shared.modelFactories().map { String(describing: type(of: $0)) }
        let streaming = ExpertStreamingLoader.families.map { String(describing: type(of: $0.factory($0.types))) }
        #expect(Array(stock.prefix(streaming.count)) == streaming)
        #expect(streaming.count == 2)
    }

    @Test("A dense model is refused: there are no routed experts to stream")
    func denseRefused() async throws {
        #expect(try await Self.streamedIfRouted(Self.fixtures.appendingPathComponent("qwen3"), cache: ByteCount(1)) == nil)
    }

    @Test("An expert tensor whose data_offsets disagree with its shape, or reach past the end of the shard, is refused at load instead of failing a read mid-forward")
    func truncatedExpertRefused() async throws {
        let key = "model.layers.1.feed_forward.switch_mlp.gate_proj.weight"
        for pastEnd in [false, true] {
            let directory = try Self.copy("lfm2_moe")
            defer { try? FileManager.default.removeItem(at: directory) }
            try Self.rewriteHeader(of: directory.appendingPathComponent("model.safetensors")) { header, dataLength in
                var entry = header[key] as! [String: Any]
                let offsets = entry["data_offsets"] as! [Int]
                let length = offsets[1] - offsets[0]
                entry["data_offsets"] = pastEnd ? [dataLength - length / 2, dataLength + length / 2] : [offsets[0], offsets[0] + 1]
                header[key] = entry
            }
            let refusal = await Self.refusal(directory)
            #expect(refusal?.contains("expert streaming") == true, "\(refusal ?? "loaded")")
        }
    }

    @Test("A resident view that fails while it is being built leaves no clone directory behind")
    func failedViewIsRemoved() throws {
        let directory = try Self.copy("lfm2_moe")
        defer { try? FileManager.default.removeItem(at: directory) }
        let shard = directory.appendingPathComponent("model.safetensors")
        let shards = [try SafetensorsShard(url: shard)]
        let model = try TinyModel.make(.lfm2Moe)
        let plan = try ExpertPlan(model: model, shards: shards, quantization: nil)
        try FileManager.default.removeItem(at: shard)
        try FileManager.default.createSymbolicLink(atPath: shard.path, withDestinationPath: "missing.safetensors")
        let scratch = directory.deletingLastPathComponent().appending(component: "view-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        #expect(throws: (any Error).self) { _ = try ExpertStreamingLoader.residentView(of: directory, shards: shards, plan: plan, in: scratch) }
        #expect(!FileManager.default.fileExists(atPath: scratch.path))
    }

    @Test("The float gatherMM kernel choice has no expert-count term, so the compacted tensor keeps the caller's sorted flag and stays bitwise equal")
    func residentFloatKernelChoice() {
        let (x, weights) = withRandomState(MLXRandom.RandomState(seed: 11)) {
            (MLXRandom.normal([64, 1, 64]).asType(.bfloat16), MLXRandom.normal([32, 64, 64]).asType(.bfloat16))
        }
        let used = [3, 9, 17]
        let routed = (0 ..< 64).map { used[$0 * used.count / 64] }
        let sorted = StreamedSwitchLinear.residentKernel(sorted: true, assignments: 64, experts: 32, quantized: false)
        let resident = MLX.gatherMM(x, weights.swappedAxes(-1, -2), rhsIndices: MLXArray(routed.map(UInt32.init)), sortedIndices: true)
        let compact = MLX.gatherMM(
            x, weights[MLXArray(used.map(Int32.init))].swappedAxes(-1, -2),
            rhsIndices: MLXArray(routed.map { UInt32(used.firstIndex(of: $0)!) }), sortedIndices: sorted)
        #expect(sorted)
        #expect(MLX.arrayEqual(compact, resident).item(Bool.self))
    }

    @Test("The expert cache and three stacked layers' worth of experts are held out of the prompt-cache and KV budgets")
    func reserveLowersBudgets() async throws {
        let store = try #require(await Self.streamed(Self.fixtures.appendingPathComponent("qwen3_moe"), cache: ByteCount(1 << 20))
            .perform { ExpertStreamingLoader.store(in: $0.model).map { ($0.reserve, $0.capacity, $0.layouts.map(\.totalBytes).max()!) } })
        #expect(store.0 == store.1 + store.2 * 3)
        func kvBudget(_ reserve: ByteCount) async throws -> ByteCount {
            let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 64 << 20))
            await engine.record(.loadStarted(path: "tiny"))
            await engine.attach(try TinyModel.container(.qwen3Moe), facts: ModelFacts(expertReserve: reserve), epoch: await engine.modelEpoch)
            return try #require(await engine.kvMemoryBudget)
        }
        let plain = try await kvBudget(.zero)
        let reserved = try await kvBudget(ByteCount(8 << 30))
        #expect(reserved < plain)
    }
}

@Suite("Expert streaming prefill warm-start and next-layer speculative prefetch (#225)", .serialized)
struct ExpertStreamingPrefetchTests {
    @Test("Warm start from prefill seeds empty decode slots after an overflowing prefill and raises first-decode hit rate without changing tokens")
    func warmStartLiftsDecodeHitRate() async throws {
        let directory = ExpertStreamingParityTests.fixtures.appendingPathComponent("qwen3_5_moe")
        let full = try await ExpertStreamingParityTests.streamed(directory, cache: ByteCount(1 << 30))
        let total = try #require(await full.perform { ExpertStreamingLoader.store(in: $0.model)?.expertBytes })
        func decodeStats(warm: Bool) async throws -> (tokens: [Int], stats: ExpertCacheStats) {
            let container = try await ExpertStreamingParityTests.streamed(directory, cache: total / 2)
            return try await container.perform { context in
                let store = try #require(ExpertStreamingLoader.store(in: context.model))
                store.warmStart = warm
                let cache = try context.model.newCache(parameters: nil)
                var logits = context.model(MLXArray(ExpertStreamingParityTests.prompt.map(Int32.init)).reshaped(1, -1), cache: cache)
                var next = logits[0, -1].argMax().item(Int.self)
                store.resetStats()
                var generated = [next]
                for _ in 0 ..< 15 {
                    logits = context.model(MLXArray([Int32(next)]).reshaped(1, 1), cache: cache)
                    next = logits[0, -1].argMax().item(Int.self)
                    generated.append(next)
                }
                return (generated, store.stats)
            }
        }
        let cold = try await decodeStats(warm: false)
        let warm = try await decodeStats(warm: true)
        #expect(warm.tokens == cold.tokens)
        #expect(warm.stats.warmed > 0 && cold.stats.warmed == 0)
        #expect(warm.stats.hitRate > cold.stats.hitRate)
    }

    @Test("Next-layer speculative prefetch resolves routers across all six MoE families including hy_v3, issues async reads, and matches unprefetched greedy decode bitwise",
          arguments: ["lfm2_moe", "gemma4_moe", "qwen3_moe", "qwen3_5_moe", "qwen3_next", "hy_v3"])
    func nextLayerPrefetchParity(family: String) async throws {
        let directory = try ExpertStreamingParityTests.source(family)
        defer { ExpertStreamingParityTests.removeGenerated(directory) }
        func runSingleToken(prefetch: Bool) async throws -> (tokens: [Int], logits: [Float], stats: ExpertCacheStats) {
            let container = try await ExpertStreamingParityTests.streamed(directory, cache: ByteCount(1 << 30))
            return try await container.perform { context in
                let store = try #require(ExpertStreamingLoader.store(in: context.model))
                store.nextLayerPrefetch = prefetch
                let cache = try context.model.newCache(parameters: nil)
                var current = 17
                var tokens: [Int] = []
                var lastLogits: [Float] = []
                for step in 0 ..< 8 {
                    let logits = context.model(MLXArray([Int32(current)]).reshaped(1, 1), cache: cache)
                    current = logits[0, -1].argMax().item(Int.self)
                    tokens.append(current)
                    if step == 7 { lastLogits = logits[0, -1].asType(.float32).asArray(Float.self) }
                }
                return (tokens, lastLogits, store.stats)
            }
        }
        let plain = try await runSingleToken(prefetch: false)
        let prefetched = try await runSingleToken(prefetch: true)
        #expect(prefetched.tokens == plain.tokens, "\(family)")
        #expect(prefetched.logits == plain.logits, "\(family)")
        #expect(prefetched.stats.prefetched > 0 && plain.stats.prefetched == 0, "\(family)")
        if family == "hy_v3" {
            #expect(prefetched.stats.prefetchHitRate > 0.5, "hy_v3 prefetch hit rate \(prefetched.stats.prefetchHitRate)")
        }
    }
}

extension ExpertStreamingParityTests {
    static func source(_ family: String) throws -> URL {
        guard let tiny = ["qwen3_next": TinyModel.Family.qwen3Next, "deepseek_v3": .deepseekV3, "hy_v3": .hyV3, "deepseek": .deepseekV1][family] else { return fixtures.appendingPathComponent(family) }
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("expert-streaming-\(family)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(tiny.config.utf8).write(to: directory.appendingPathComponent("config.json"))
        let model = try TinyModel.make(tiny)
        try save(arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()), url: directory.appendingPathComponent("model.safetensors"))
        return directory
    }

    static func removeGenerated(_ directories: URL...) {
        for directory in directories where !directory.path.hasPrefix(fixtures.path) {
            try? FileManager.default.removeItem(at: directory)
        }
    }
}

@Suite("ExpertSlotTable frequency-aware eviction and speculative prefetch protection (#909)")
struct ExpertCacheEvictionPolicyTests {
    @Test("Speculative prefetch refuses to evict recently used live experts")
    func speculativePrefetchProtectsRecentExperts() throws {
        var table = ExpertSlotTable(slots: 4)
        let first = table.place([1, 2, 3, 4])
        _ = try #require(first)
        let rawSpec = table.place([90, 91], prefetch: true, speculative: true)
        let spec = try #require(rawSpec)
        #expect(spec.loads.isEmpty && spec.evictions == 0)
        for id in [1, 2, 3, 4] { #expect(table.slot(of: id) != nil) }
        #expect(table.slot(of: 90) == nil && table.slot(of: 91) == nil)
    }

    @Test("Unused speculative slot is recycled before live demand slots")
    func unusedSpeculativeEvictedBeforeLive() throws {
        var table = ExpertSlotTable(slots: 3)
        let first = table.place([1, 2])
        _ = try #require(first)
        let rawSpec = table.place([90], prefetch: true, speculative: true)
        let spec = try #require(rawSpec)
        #expect(spec.loads.count == 1 && spec.evictions == 0)
        let rawDemand = table.place([50])
        let demand = try #require(rawDemand)
        #expect(demand.evictions == 1 && table.slot(of: 90) == nil)
        #expect(table.slot(of: 1) != nil && table.slot(of: 2) != nil && table.slot(of: 50) != nil)
    }

    @Test("Frequency-aware eviction protects hot experts from one-hit tail scans")
    func frequencyProtectsHotExpertsFromTailScan() throws {
        var table = ExpertSlotTable(slots: 4)
        for _ in 0 ..< 4 {
            let hit = table.place([1, 2])
            _ = try #require(hit)
        }
        for tail in 10 ... 18 {
            let scan = table.place([tail])
            _ = try #require(scan)
        }
        #expect(table.slot(of: 1) != nil && table.slot(of: 2) != nil)
        let rawHot = table.place([1, 2])
        let hotCheck = try #require(rawHot)
        #expect(hotCheck.misses == 0 && hotCheck.loads.isEmpty)
    }
}
