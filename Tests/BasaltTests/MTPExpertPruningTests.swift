import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("MTP draft-layer MoE expert pruning and multi-width greedy parity (#959, #781, #130/#131)", .serialized)
struct MTPExpertPruningTests {
    static let qwen35MoE10Config = """
        {"model_type": "qwen3_5_text", "hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128,
         "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
         "linear_num_value_heads": 4, "linear_num_key_heads": 2,
         "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
         "full_attention_interval": 2, "rms_norm_eps": 1e-5, "vocab_size": 256,
         "num_experts": 16, "num_experts_per_tok": 10, "moe_intermediate_size": 32,
         "shared_expert_intermediate_size": 32, "norm_topk_prob": true, "tie_word_embeddings": false}
        """

    static func makeDirectory() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "mtp-prune-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    @Test("MTPSidecar.prunedMoEConfigData rewrites top-K experts on root and text_config MoE specs and skips dense")
    func configJSONPruning() throws {
        let rootData = Data(Self.qwen35MoE10Config.utf8)
        let pruned5 = try #require(MTPSidecar.prunedMoEConfigData(rootData, draftExperts: 5))
        #expect(pruned5.original == 10 && pruned5.pruned == 5)
        let rootObject = try #require(try JSONSerialization.jsonObject(with: pruned5.data) as? [String: Any])
        #expect(rootObject["num_experts_per_tok"] as? Int == 5 && rootObject["num_experts"] as? Int == 16)
        _ = try JSONDecoder.json5().decode(Qwen35TextConfiguration.self, from: pruned5.data)

        let vlmJSON = "{\"model_type\":\"qwen3_5\",\"text_config\":\(Self.qwen35MoE10Config)}"
        let pruned6 = try #require(MTPSidecar.prunedMoEConfigData(Data(vlmJSON.utf8), draftExperts: 6))
        #expect(pruned6.original == 10 && pruned6.pruned == 6)
        let vlmObject = try #require(try JSONSerialization.jsonObject(with: pruned6.data) as? [String: Any])
        let vlmText = try #require(vlmObject["text_config"] as? [String: Any])
        #expect(vlmText["num_experts_per_tok"] as? Int == 6)
        _ = try JSONDecoder.json5().decode(MLXLLM.Qwen35Configuration.self, from: pruned6.data)

        #expect(MTPSidecar.prunedMoEConfigData(Data(TinyModel.Family.qwen35.config.utf8), draftExperts: 5) == nil)
        #expect(MTPSidecar.prunedMoEConfigData(rootData, draftExperts: 10) == nil)
        #expect(MTPSidecar.prunedMoEConfigData(rootData, draftExperts: nil) == nil)
    }

    @Test("Qwen3.5/3.6 MoE MTP head pruned from 10 to 5 or 6 experts loads with verify: [.all] and matches plain greedy tokens across widths 2, 4, and 7",
          arguments: [5, 6], [2, 4, 7])
    func qwenMoEPrunedWidthsParity(draftExperts: Int, blockSize: Int) throws {
        let dir = try Self.makeDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let configData = Data(Self.qwen35MoE10Config.utf8)
        try configData.write(to: dir.appending(component: "config.json"))
        let textCfg = try JSONDecoder.json5().decode(Qwen35TextConfiguration.self, from: configData)
        let target = withRandomState(MLXRandom.RandomState(seed: 781)) { Qwen35TextModel(textCfg) }
        let unprunedHead = withRandomState(MLXRandom.RandomState(seed: 782)) {
            Qwen35MTPDraftModel(textCfg, preconvertedNorms: true)
        }
        eval(target, unprunedHead)
        let arrays = Dictionary(uniqueKeysWithValues: unprunedHead.parameters().flattened())
        try save(arrays: arrays, url: dir.appending(component: "mtp.safetensors"))

        let loaded = try #require(try MTPSidecar.load(directory: dir, target: target, draftExperts: draftExperts))
        let greedy = try #require(loaded as? GreedyDraftingMTPDrafter)
        let qwenHead = try #require(greedy.inner as? Qwen35MTPDraftModel)
        let activeExperts = Mirror(reflecting: qwenHead.configuration).children.first { $0.label == "numExpertsPerTok" }?.value as? Int
        #expect(activeExperts == draftExperts)

        let prompt = TinyModel.tokens(Conversation.firstTurn)
        let parameters = GenerateParameters(maxTokens: WidthParity.maxTokens, temperature: 0)
        let plain = try WidthParity.plain(target, prompt, parameters)
        let run = try SpeculativeWidthParityTests.mtp(target, greedy, prompt, blockSize: blockSize, recorder: GreedyMarginRecorder())
        expectTokenSequence(run.trace.tokens, plain.tokens)
        #expect(run.iterator.proposedCount > 0)
        #expect(run.trace.relativeDrift(from: plain) < WidthParity.relativeTolerance)
    }

    @Test("AliceAI MoE MTP head pruned from 10 to 5 active experts loads and matches plain greedy tokens")
    func aliceAIMoEPrunedParity() throws {
        let dir = try Self.makeDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let alice10JSON = TinyModel.Family.aliceAIConfig
            .replacingOccurrences(of: "\"num_experts\": 4", with: "\"num_experts\": 12")
            .replacingOccurrences(of: "\"num_experts_per_tok\": 2", with: "\"num_experts_per_tok\": 10")
        let target = try AliceAIModel(configurationData: Data(alice10JSON.utf8))
        let head10 = withRandomState(MLXRandom.RandomState(seed: 9591)) { AliceAIMTPDraftModel(target.configuration) }
        eval(target, head10)
        let arrays = Dictionary(uniqueKeysWithValues: head10.parameters().flattened())
        try save(arrays: arrays, url: dir.appending(component: "mtp.safetensors"))

        let loaded = try #require(try MTPSidecar.load(directory: dir, target: target, draftExperts: 5))
        let greedy = try #require(loaded as? GreedyDraftingMTPDrafter)
        let aliceHead = try #require(greedy.inner as? AliceAIMTPDraftModel)
        #expect(aliceHead.configuration.numExpertsPerTok == 5)

        let prompt = Array(AliceAIMTPTests.promptTokens.map(Int.init))
        let parameters = GenerateParameters(maxTokens: 16, temperature: 0)
        let plain = try AliceAIMTPTests.greedyPlain(target, prompt: AliceAIMTPTests.promptTokens, steps: 16)
        var iterator = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))), mainModel: target,
            drafter: greedy, parameters: parameters, blockSize: 4)
        var tokens: [Int] = []
        while let tok = iterator.next() { tokens.append(tok) }
        expectTokenSequence(tokens, plain)
        #expect(iterator.proposedCount > 0)
    }
}
