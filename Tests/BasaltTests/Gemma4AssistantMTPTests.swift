import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Gemma 4 MTP with Google's separate assistant checkpoint: the drafter loads from its own directory and leaves the target's output unchanged (#935, #228)", .serialized)
struct Gemma4AssistantMTPTests {
    static let drafterConfig = """
        {"model_type": "gemma4_unified_assistant", "backbone_hidden_size": 64, "tie_word_embeddings": true, "use_ordered_embeddings": false,
         "text_config": {"model_type": "gemma4_unified_text", "hidden_size": 32, "num_hidden_layers": 2, "intermediate_size": 64,
          "num_attention_heads": 4, "num_key_value_heads": 2, "num_global_key_value_heads": 2, "head_dim": 16, "global_head_dim": 16,
          "num_kv_shared_layers": 2, "hidden_size_per_layer_input": 0, "vocab_size": 256, "sliding_window": \(TinyModel.slidingWindow),
          "attention_k_eq_v": true, "use_double_wide_mlp": false, "layer_types": ["sliding_attention", "full_attention"], "tie_word_embeddings": true}}
        """

    static let targets: [TinyModel.Family] = [.gemma4Unified, .gemma4Vision]

    static func drafterConfig(for family: TinyModel.Family) -> String {
        family == .gemma4Vision ? drafterConfig.replacingOccurrences(of: "gemma4_unified_", with: "gemma4_") : drafterConfig
    }

    static func otherWidth(_ config: String) -> String {
        config.replacingOccurrences(of: "\"backbone_hidden_size\": 64", with: "\"backbone_hidden_size\": 32")
    }

    static var prompt: LMInput { LMInput(tokens: MLXArray(TinyModel.tokens(Conversation.firstTurn).map(Int32.init))) }

    static func parameters(_ temperature: Float) -> GenerateParameters {
        GenerateParameters(maxTokens: 32, temperature: temperature, topP: temperature > 0 ? 0.9 : 1, seed: 11)
    }

    static func assistant(_ config: String = drafterConfig) throws -> Gemma4AssistantDraftModel {
        let configuration = try JSONDecoder.json5().decode(Gemma4AssistantConfiguration.self, from: Data(config.utf8))
        let model = withRandomState(MLXRandom.RandomState(seed: 935)) { Gemma4AssistantDraftModel(configuration) }
        eval(model)
        return model
    }

    static func drafter() throws -> any MTPDrafterModel {
        GreedySharedKVDrafter(try assistant())
    }

    static func write(_ config: String, to directory: URL, weights: Bool = true) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(config.utf8).write(to: directory.appending(component: "config.json"))
        guard weights else { return }
        let arrays = Dictionary(uniqueKeysWithValues: try assistant(config).parameters().flattened())
        try save(arrays: arrays, url: directory.appending(component: "model.safetensors"))
    }

    static func checkpoint(_ config: String = drafterConfig) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appending(path: "gemma4-assistant-\(UUID().uuidString)")
        try write(config, to: directory)
        return directory
    }

    @Test("A random-weight assistant loaded from its directory drafts against the tiny Gemma 4 unified and VLM (MoE, vision tower) targets, and the tokens equal plain decoding, greedy and seeded at T = 0.7",
          arguments: targets, [Float(0), 0.7])
    func parity(family: TinyModel.Family, temperature: Float) throws {
        let target = try TinyModel.make(family)
        #expect(Gemma4AssistantDrafter.drafts(for: target))
        let directory = try Self.checkpoint(Self.drafterConfig(for: family))
        defer { try? FileManager.default.removeItem(at: directory) }
        let drafter = try Gemma4AssistantDrafter.load(directory: directory, target: target)
        let expected = Array(IteratorSequence(try TokenIterator(input: Self.prompt, model: target, parameters: Self.parameters(temperature))))
        var iterator = try MTPSpeculativeTokenIterator(
            input: Self.prompt, mainModel: target, drafter: drafter, parameters: Self.parameters(temperature), blockSize: 4)
        var tokens: [Int] = []
        while let token = iterator.next() { tokens.append(token) }
        expectTokenSequence(tokens, expected)
        #expect(iterator.passthroughReason == nil)
        #expect(iterator.proposedCount > 0)
    }

    @Test("The loader reads the assistant's weights unchanged and wraps it to draft greedily; a text-only Gemma 4 target or a drafter of another width is refused")
    func loadsAndRefusesMismatch() throws {
        let target = try TinyModel.make(.gemma4Unified)
        let directory = try Self.checkpoint()
        defer { try? FileManager.default.removeItem(at: directory) }
        let drafter = try #require(try Gemma4AssistantDrafter.load(directory: directory, target: target) as? GreedySharedKVDrafter)
        let assistant = try #require(drafter.inner as? Gemma4AssistantDraftModel)
        let saved = try MLX.loadArrays(url: directory.appending(component: "model.safetensors"))
        let loaded = Dictionary(uniqueKeysWithValues: assistant.parameters().flattened())
        for key in ["pre_projection.weight", "post_projection.weight", "model.embed_tokens.weight"] {
            #expect(abs(try #require(loaded[key]) - (try #require(saved[key]))).max().item(Float.self) == 0, "\(key)")
        }
        #expect(drafter.requiresSharedTargetKV && !drafter.requiresGreedySampling)
        let textTarget = try TinyModel.make(.gemma4)
        #expect(!Gemma4AssistantDrafter.drafts(for: textTarget))
        #expect(throws: MTPSidecarError.self) { try Gemma4AssistantDrafter.load(directory: directory, target: textTarget) }
        let narrow = try Self.checkpoint(Self.otherWidth(Self.drafterConfig))
        defer { try? FileManager.default.removeItem(at: narrow) }
        #expect(throws: MTPSidecarError.malformed("the drafter's backbone_hidden_size 32 does not match the target's 64")) {
            try Gemma4AssistantDrafter.load(directory: narrow, target: target)
        }
    }

    @Test("The cache scan reads only config.json, keeps registered assistants in the order <target>-assistant, google/gemma-4-*-it-assistant, the rest, and picks the first whose geometry fits the target")
    func scansCacheForFittingAssistant() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "gemma4-assistant-cache-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        func snapshot(_ repo: String) -> URL {
            root.appending(path: "models--\(repo.replacingOccurrences(of: "/", with: "--"))/snapshots/main")
        }
        let targetPath = snapshot("mlx-community/gemma-4-12B-it-qat-4bit").path
        try Self.write(TinyModel.Family.gemma4Unified.config, to: snapshot("mlx-community/gemma-4-12B-it-qat-4bit"), weights: false)
        try Self.write(Self.otherWidth(Self.drafterConfig), to: snapshot("aaa/wide-assistant"), weights: false)
        try Self.write(Self.drafterConfig, to: snapshot("zzz/fitting-assistant"))
        let found = Gemma4AssistantDrafter.candidates(named: nil, targetPath: targetPath, root: root)
        #expect(found.map(\.path) == [snapshot("aaa/wide-assistant").path, snapshot("zzz/fitting-assistant").path])
        let target = try TinyModel.make(.gemma4Unified)
        let chosen = try #require(try Gemma4AssistantDrafter.load(from: found, strict: false, target: target))
        #expect(chosen.source.path == snapshot("zzz/fitting-assistant").path)
        #expect(throws: MTPSidecarError.self) { try Gemma4AssistantDrafter.load(from: found, strict: true, target: target) }
        try Self.write(Self.otherWidth(Self.drafterConfig), to: snapshot("google/gemma-4-12B-it-assistant"), weights: false)
        try Self.write(Self.otherWidth(Self.drafterConfig), to: snapshot("mlx-community/gemma-4-12B-it-qat-4bit-assistant"), weights: false)
        let ranked = Gemma4AssistantDrafter.candidates(named: nil, targetPath: targetPath, root: root).map(\.path)
        #expect(Array(ranked.prefix(2)) == [snapshot("mlx-community/gemma-4-12B-it-qat-4bit-assistant").path, snapshot("google/gemma-4-12B-it-assistant").path])
        #expect(try Gemma4AssistantDrafter.load(from: ranked.map { URL(fileURLWithPath: $0) }, strict: false, target: target)?.source.path == snapshot("zzz/fitting-assistant").path)
    }

    @Test("An explicit --mtp-model resolves a repo id or a path and nothing else; the refusal names the flag and, for a known width, the official repo to download")
    func explicitNameAndRefusal() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "gemma4-assistant-named-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let drafter = root.appending(path: "models--org--drafter/snapshots/main")
        try Self.write(Self.drafterConfig, to: drafter, weights: false)
        let notDrafter = root.appending(path: "models--org--gemma/snapshots/main")
        try Self.write(TinyModel.Family.gemma4Unified.config, to: notDrafter, weights: false)
        #expect(Gemma4AssistantDrafter.candidates(named: "org/drafter", targetPath: "t", root: root).map(\.path) == [drafter.path])
        #expect(Gemma4AssistantDrafter.candidates(named: drafter.path, targetPath: "t", root: root).map(\.path) == [drafter.path])
        #expect(Gemma4AssistantDrafter.candidates(named: "org/gemma", targetPath: "t", root: root).isEmpty)
        #expect(Gemma4AssistantDrafter.candidates(named: "org/missing", targetPath: "t", root: root).isEmpty)
        #expect(Gemma4AssistantDrafter.officialRepo(hiddenSize: 2816) == "google/gemma-4-26B-A4B-it-assistant")
        #expect(Gemma4AssistantDrafter.officialRepo(hiddenSize: 3840) == "google/gemma-4-12B-it-assistant")
        #expect(Gemma4AssistantDrafter.officialRepo(hiddenSize: 64) == nil)
        let refusal = Gemma4AssistantDrafter.refusal(named: nil, targetPath: "t", target: try TinyModel.make(.gemma4Vision))
        #expect(refusal.contains("--mtp-model") && refusal.contains("gemma4_assistant"))
    }

    @Test("Through the engine --mtp with --mtp-model drafts gemma4_unified and gemma4 requests and answers like plain decoding; a missing drafter or the text-only gemma4_text family decodes plainly",
          arguments: [(TinyModel.Family.gemma4Unified, "gemma4_unified"), (.gemma4Vision, "gemma4")])
    func engineDrafts(family: TinyModel.Family, modelType: String) async throws {
        #expect(ModelCapabilities.of(modelType: modelType)?.allows(.mtp) == true)
        #expect(ModelCapabilities.of(modelType: "gemma4_text")?.allows(.mtp) == false)
        let directory = try Self.checkpoint(Self.drafterConfig(for: family))
        defer { try? FileManager.default.removeItem(at: directory) }
        func engine(mtpModel: String?, modelType: String) async throws -> (engine: MLXInferenceEngine, drafts: Bool) {
            let engine = MLXInferenceEngine(EngineConfiguration(mtp: mtpModel != nil, mtpModel: mtpModel))
            let container = try TinyModel.container(family)
            await engine.attach(container)
            guard mtpModel != nil else { return (engine, false) }
            let drafts = await engine.loadMTPDrafter(
                for: container, directory: directory, modelPath: "tiny-\(family)", capabilities: ModelCapabilities.of(modelType: modelType),
                assistants: Gemma4AssistantDrafter.candidates(named: mtpModel, targetPath: "tiny-\(family)"))
            return (engine, drafts)
        }
        let plain = try await engine(mtpModel: nil, modelType: modelType).engine.generate(request: greedy(Conversation.firstTurn, key: nil, maxTokens: 24))
        let drafting = try await engine(mtpModel: directory.path, modelType: modelType)
        #expect(drafting.drafts)
        let drafted = try await drafting.engine.generate(request: greedy(Conversation.firstTurn, key: nil, maxTokens: 24))
        #expect((drafted.draftTokens ?? 0) > 0)
        #expect(drafted.generatedText == plain.generatedText)
        #expect(try await engine(mtpModel: directory.appending(path: "missing").path, modelType: modelType).drafts == false)
        #expect(try await engine(mtpModel: directory.path, modelType: "gemma4_text").drafts == false)
    }
}
