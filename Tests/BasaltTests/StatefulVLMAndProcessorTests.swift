import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum StatefulVLMFixture {
    static func qwen35ConfigData(modelType: String, moe: Bool) -> Data {
        let baseText = moe ? TinyModel.Family.qwen35Moe.config : TinyModel.Family.qwen35.config
        let textConfig = baseText.replacingOccurrences(
            of: "\"model_type\": \"qwen3_5_text\"",
            with: "\"model_type\": \"\(moe ? "qwen3_5_moe_text" : "qwen3_5_text")\""
        )
        return Data("""
            {"model_type":"\(modelType)","text_config":\(textConfig),
             "vision_config":{"model_type":"qwen3_5","depth":1,"hidden_size":16,"intermediate_size":32,
              "out_hidden_size":64,"num_heads":2,"patch_size":2,"spatial_merge_size":2,
              "temporal_patch_size":2,"num_position_embeddings":16}}
            """.utf8)
    }

    static func makeQwen35VLM(modelType: String, moe: Bool) async throws -> any LanguageModel {
        await MLXInferenceEngine.registerAliases()
        let data = qwen35ConfigData(modelType: modelType, moe: moe)
        let model = try await VLMTypeRegistry.shared.createModel(configuration: data, modelType: modelType)
        try model.prepare()
        eval(model)
        return model
    }

    static func container(_ model: any LanguageModel, id: String) -> ModelContainer {
        ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: id),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer()))
    }

    static func soloGreedy(_ model: any LanguageModel, prompt: [Int], steps: Int) throws -> [Int] {
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
        let decoding = DecodingSettings(
            processor: nil,
            sampler: GenerateParameters(temperature: 0).sampler(),
            prefill: PrefillParameters(),
            maxTokens: steps)
        var iterator = try ProbedTokenIterator(
            input: input, model: model, cache: try model.newCache(parameters: nil), state: nil, decoding: decoding)
        var tokens: [Int] = []
        while let token = iterator.next() {
            tokens.append(token)
        }
        return tokens
    }

    static func preprocessorJSON(includeProcessorClass: Bool) -> Data {
        var payload: [String: Any] = [
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "merge_size": 2,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "image_processor_type": "Qwen2VLImageProcessorFast",
            "size": ["shortest_edge": 65_536, "longest_edge": 16_777_216],
        ]
        if includeProcessorClass {
            payload["processor_class"] = "Qwen3VLProcessor"
        }
        return (try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])) ?? Data()
    }
}

@Suite("Stateful VLMs stay out of BatchCore and resolve VLM processors cleanly", .serialized)
struct StatefulVLMAndProcessorTests {
    @Test("Stateful VLMs are rejected from BatchedTokenIterator.batchableLayers and ModelCapabilities.resolving while text Qwen3.5 stays batchable",
          arguments: [("qwen3_5", false), ("qwen3_8", false), ("qwen3_8_moe", true)])
    func statefulVLMsRejectBatching(modelType: String, moe: Bool) async throws {
        let vlm = try await StatefulVLMFixture.makeQwen35VLM(modelType: modelType, moe: moe)
        let cache = try vlm.newCache(parameters: nil)
        #expect(!BatchedTokenIterator.supportsBatchedDecode(vlm))
        #expect(BatchedTokenIterator.batchableLayers(cache, for: vlm) == nil)
        let baseCaps = try #require(ModelCapabilities.of(modelType: modelType))
        #expect(baseCaps.allows(.batchedDecode))
        #expect(!baseCaps.resolving(for: vlm).allows(.batchedDecode))

        let textModel = try TinyModel.make(moe ? .qwen35Moe : .qwen35)
        let textCache = try textModel.newCache(parameters: nil)
        #expect(BatchedTokenIterator.supportsBatchedDecode(textModel))
        #expect(BatchedTokenIterator.batchableLayers(textCache, for: textModel) != nil)
        #expect(baseCaps.resolving(for: textModel).allows(.batchedDecode))
    }

    @Test("GenerationLauncher stock and cached cold/1-token/warm paths route MLXVLM.Qwen35 safely without crashing",
          .timeLimit(.minutes(5)),
          arguments: [("qwen3_5", false), ("qwen3_8", false), ("qwen3_8_moe", true)])
    func stockAndCachedPathsNeverCrash(modelType: String, moe: Bool) async throws {
        let vlm = try await StatefulVLMFixture.makeQwen35VLM(modelType: modelType, moe: moe)
        let soloEngine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 24, batchSlots: 1))
        await soloEngine.attach(StatefulVLMFixture.container(vlm, id: "solo-\(modelType)"))
        let batchEngine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 24, batchSlots: 4))
        await batchEngine.attach(StatefulVLMFixture.container(vlm, id: "batch-\(modelType)"))

        let stockExpected = try await soloEngine.generate(request: greedy("hello world", key: nil, maxTokens: 6))
        let stockMulti = try await batchEngine.generate(request: greedy("hello world", key: nil, maxTokens: 6))
        #expect(stockMulti.generatedText == stockExpected.generatedText)
        #expect(await batchEngine.batchedRows == 0)

        let oneCharExpected = try await soloEngine.generate(request: greedy("x", key: nil, maxTokens: 6))
        let stockOne = try await batchEngine.generate(request: greedy("x", key: nil, maxTokens: 6))
        #expect(stockOne.generatedText == oneCharExpected.generatedText)
        #expect(await batchEngine.batchedRows == 0)

        let cachedCold = try await batchEngine.generate(request: greedy("hello world", key: "vlm-cold", maxTokens: 6))
        #expect(cachedCold.generatedText == stockExpected.generatedText)
        let cachedOne = try await batchEngine.generate(request: greedy("x", key: "vlm-one", maxTokens: 6))
        #expect(cachedOne.generatedText == oneCharExpected.generatedText)
        let warm = try await batchEngine.generate(request: greedy("hello world again", key: "vlm-cold", maxTokens: 6))
        #expect(warm.completionTokens == 6)
        #expect(await batchEngine.batchedRows == 0)

        try await assertDirectLauncherRoutesSolo(vlm: vlm, modelType: modelType)
    }

    private func assertDirectLauncherRoutesSolo(vlm: any LanguageModel, modelType: String) async throws {
        let core = BatchCore(model: vlm, slots: 4)
        var context = ModelContext(
            configuration: ModelConfiguration(id: "direct-\(modelType)"),
            model: vlm, processor: ByteInputProcessor(), tokenizer: ByteTokenizer())
        context.batch = core
        for rawTokens in [[5, 9, 13, 17, 21], [5]] {
            let expected = ByteTokenizer().decode(
                tokenIds: try StatefulVLMFixture.soloGreedy(vlm, prompt: rawTokens, steps: 6), skipSpecialTokens: false)
            let launcher = GenerationLauncher(
                input: LMInput(tokens: MLXArray(rawTokens.map(Int32.init))),
                params: GenerateParameters(maxTokens: 6, temperature: 0),
                components: GenerationComponents(), tools: nil, context: context, started: .now)
            let stockLaunch = try launcher.stock(batch: core.decoder, lookup: LookupOptions())
            #expect(await collectTokens(stockLaunch.stream) == expected)
            let cachedLaunch = try launcher.cached(
                CachedPrompt(reuse: nil, cuts: [], boundary: max(0, rawTokens.count - 1), blend: nil),
                batch: core.decoder, lookup: LookupOptions())
            #expect(await collectTokens(cachedLaunch.stream) == expected)
        }
        #expect(core.decoder.admittedRows == 0)
    }

    private func collectTokens(_ stream: AsyncStream<Generation>) async -> String {
        var chunks: [String] = []
        for await item in stream {
            if case .chunk(let text) = item { chunks.append(text) }
        }
        return chunks.joined()
    }

    @Test("Direct BatchedTokenIterator on stateful MLXVLM.Qwen35 preserves LMOutput.State instead of dropping it into BatchCore")
    func directBatchedTokenIteratorPreservesState() async throws {
        let vlm = try await StatefulVLMFixture.makeQwen35VLM(modelType: "qwen3_8", moe: false)
        let prompt = [5, 9, 13, 17]
        let expected = try StatefulVLMFixture.soloGreedy(vlm, prompt: prompt, steps: 5)
        let core = BatchCore(model: vlm, slots: 2)
        let seat = try #require(core.decoder.seat(on: core))
        let layers = try vlm.newCache(parameters: nil)
        let decoding = DecodingSettings(
            processor: nil,
            sampler: GenerateParameters(temperature: 0).sampler(),
            prefill: PrefillParameters(),
            maxTokens: 5)
        var iterator = try BatchedTokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
            model: vlm,
            layers: layers,
            decoding: decoding,
            stopTokens: [],
            seat: seat)
        var produced: [Int] = []
        while let token = iterator.next() {
            produced.append(token)
        }
        #expect(produced == expected)
        #expect(iterator.state != nil)
        #expect(core.decoder.admittedRows == 0)
        #expect(core.decoder.checkInvariants() == [])
    }

    @Test("Qwen3VariantProcessorLoadingResolver resolves qwen3_6 and qwen3_8 fallback configs and Qwen2VLImageProcessorFast processor types",
          arguments: ["qwen3_6", "qwen3.6", "qwen3_6_moe", "qwen3_8", "qwen3.8", "qwen3_8_moe", "qwen3.8_moe"])
    func processorLoadingResolverHandlesQwen36AndQwen38(modelType: String) async throws {
        await MLXInferenceEngine.registerAliases()
        let moe = modelType.contains("moe")
        let configData = StatefulVLMFixture.qwen35ConfigData(modelType: modelType, moe: moe)
        let context = VLMProcessorLoadingContext(modelId: "test/\(modelType)", modelType: modelType, configurationData: configData)
        let resolver = Qwen3VariantProcessorLoadingResolver()

        let fallback = try #require(try resolver.fallbackProcessorConfiguration(for: context))
        #expect(fallback.processorType == "Qwen3VLProcessor")
        let decoded = try JSONDecoder().decode(Qwen3VLProcessorConfiguration.self, from: fallback.data)
        #expect(decoded.patchSize == 2 && decoded.mergeSize == 2 && decoded.temporalPatchSize == 2)

        #expect(try resolver.processorType(for: context, declaredProcessorType: nil) == "Qwen3VLProcessor")
        #expect(try resolver.processorType(for: context, declaredProcessorType: "Qwen2VLImageProcessorFast") == "Qwen3VLProcessor")
        #expect(try resolver.processorType(for: context, declaredProcessorType: "Qwen2VLImageProcessor") == "Qwen3VLProcessor")
        #expect(try resolver.processorType(for: context, declaredProcessorType: "Qwen3VLProcessor") == "Qwen3VLProcessor")
    }

    @Test("VLMModelFactory.shared loads qwen3_6 and qwen3_8 VLM containers with Qwen3VLProcessor even without processor_config files",
          arguments: ["qwen3_6", "qwen3_8", "qwen3_8_moe"])
    func vlmFactoryLoadsQwen36AndQwen38WithoutProcessorFiles(modelType: String) async throws {
        await MLXInferenceEngine.registerAliases()
        let moe = modelType.contains("moe")
        let configData = StatefulVLMFixture.qwen35ConfigData(modelType: modelType, moe: moe)
        let model = try await VLMTypeRegistry.shared.createModel(configuration: configData, modelType: modelType)
        let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qwen3-vlm-proc-\(modelType)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try configData.write(to: dir.appendingPathComponent("config.json"))
        try save(arrays: weights, url: dir.appendingPathComponent("model.safetensors"))

        let container = try await VLMModelFactory.shared.loadContainer(from: dir, using: ByteTokenizerLoader())
        let loaded = await container.perform { ($0.model is MLXVLM.Qwen35, $0.processor is Qwen3VLProcessor) }
        #expect(loaded.0 && loaded.1)
    }

    @Test("Qwen35MoEUnfusedLoader.buildProcessor resolves Qwen3VLProcessor for MLXVLM.Qwen35MoE and throws instead of falling back to text-only on invalid VLM metadata")
    func unfusedLoaderBuildProcessorNeverSwallowsVLMErrors() async throws {
        let vlm = try await StatefulVLMFixture.makeQwen35VLM(modelType: "qwen3_8_moe", moe: true)
        let configData = StatefulVLMFixture.qwen35ConfigData(modelType: "qwen3_8_moe", moe: true)
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qwen3-unfused-proc-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try configData.write(to: dir.appendingPathComponent("config.json"))
        let modelConfig = ModelConfiguration(directory: dir)

        let fallbackProc = try await Qwen35MoEUnfusedLoader.buildProcessor(
            directory: dir, model: vlm, configuration: modelConfig, tokenizer: ByteTokenizer())
        #expect(fallbackProc is Qwen3VLProcessor)

        try StatefulVLMFixture.preprocessorJSON(includeProcessorClass: false)
            .write(to: dir.appendingPathComponent("preprocessor_config.json"))
        let fastImageProc = try await Qwen35MoEUnfusedLoader.buildProcessor(
            directory: dir, model: vlm, configuration: modelConfig, tokenizer: ByteTokenizer())
        #expect(fastImageProc is Qwen3VLProcessor)

        try Data("{\"processor_class\":\"NonExistentProcessor\"}".utf8)
            .write(to: dir.appendingPathComponent("preprocessor_config.json"))
        await #expect(throws: (any Error).self) {
            _ = try await Qwen35MoEUnfusedLoader.buildProcessor(
                directory: dir, model: vlm, configuration: modelConfig, tokenizer: ByteTokenizer())
        }
    }
}
