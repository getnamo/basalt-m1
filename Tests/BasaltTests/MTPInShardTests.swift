import Foundation
import Testing
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon
@testable import BasaltInference

@Suite("In-shard MTP head loading and per-layer mixed-precision quantization (#926)")
struct MTPInShardTests {
    static func makeDirectory(prefix: String) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    static func makeHead(seed: UInt64 = 7, preconvertedNorms: Bool = true) throws -> Qwen35MTPDraftModel {
        let configuration = try JSONDecoder.json5().decode(
            Qwen35TextConfiguration.self, from: Data(TinyModel.Family.qwen35.config.utf8))
        let head = withRandomState(MLXRandom.RandomState(seed: seed)) {
            Qwen35MTPDraftModel(configuration, preconvertedNorms: preconvertedNorms)
        }
        eval(head)
        return head
    }

    private static func greedyTokens(target: any LanguageModel, drafter: (any MTPDrafterModel)?) throws -> [Int] {
        let prompt = LMInput(tokens: MLXArray([5, 9, 5, 9, 5, 9, 5].map(Int32.init)))
        let parameters = GenerateParameters(maxTokens: 12, temperature: 0)
        guard let drafter else {
            return Array(IteratorSequence(try TokenIterator(input: prompt, model: target, parameters: parameters)))
        }
        var iterator = try MTPSpeculativeTokenIterator(
            input: prompt, mainModel: target, drafter: drafter, parameters: parameters, blockSize: 4)
        var tokens: [Int] = []
        while let token = iterator.next() { tokens.append(token) }
        #expect(iterator.proposedCount > 0)
        return tokens
    }

    private static func saveSplitShards(
        directory: URL, arrays: [String: MLXArray], prefix: String
    ) throws {
        let sorted = arrays.keys.sorted()
        let split = sorted.count / 2
        var shard1: [String: MLXArray] = ["language_model.model.norm.weight": MLXArray.ones([64])]
        var shard2: [String: MLXArray] = ["language_model.lm_head.weight": MLXArray.zeros([256, 64])]
        var weightMap: [String: String] = [
            "language_model.model.norm.weight": "model-00001-of-00002.safetensors",
            "language_model.lm_head.weight": "model-00002-of-00002.safetensors",
        ]
        for (index, key) in sorted.enumerated() {
            let fullKey = prefix + key
            if index < split {
                shard1[fullKey] = arrays[key]
                weightMap[fullKey] = "model-00001-of-00002.safetensors"
            } else {
                shard2[fullKey] = arrays[key]
                weightMap[fullKey] = "model-00002-of-00002.safetensors"
            }
        }
        try save(arrays: shard1, url: directory.appending(path: "model-00001-of-00002.safetensors"))
        try save(arrays: shard2, url: directory.appending(path: "model-00002-of-00002.safetensors"))
        let indexJSON = try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
        try indexJSON.write(to: directory.appending(path: "model.safetensors.index.json"))
    }

    @Test("In-shard language_model.mtp.* split across two shards loads and matches plain greedy decoding", arguments: [false, true])
    func loadsMultiShardLanguageModelMTP(textOnly: Bool) throws {
        let directory = try Self.makeDirectory(prefix: "mtp-inshard")
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = textOnly ? TinyModel.Family.qwen35.config : TinyPrism.config()
        try Data(config.utf8).write(to: directory.appending(path: "config.json"))
        let head = try Self.makeHead(seed: 13)
        let flat = Dictionary(uniqueKeysWithValues: head.parameters().flattened())
        try Self.saveSplitShards(directory: directory, arrays: flat, prefix: textOnly ? "" : "language_model.")
        let target: any LanguageModel = textOnly ? try TinyModel.make(.qwen35) : try TinyModel.make(.prism)
        let loaded = try #require(try MTPSidecar.loadWithSource(directory: directory, target: target))
        #expect(loaded.source == directory)
        let plain = try Self.greedyTokens(target: target, drafter: nil)
        let speculative = try Self.greedyTokens(target: target, drafter: loaded.drafter)
        #expect(speculative == plain)
    }

    @Test("Mixed-precision in-shard MTP (float fc + 4/5/8-bit affine layers) loads per-layer bit widths and matches plain greedy decode")
    func loadsMixedPrecisionInShardSlonikLayout() throws {
        let directory = try Self.makeDirectory(prefix: "mtp-mixed")
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(TinyPrism.config().utf8).write(to: directory.appending(path: "config.json"))
        let head = try Self.makeHead(seed: 19)
        quantize(model: head) { (path: String, _: Module) -> (groupSize: Int, bits: Int, mode: QuantizationMode)? in
            switch path {
            case "mtp.fc": nil
            case "mtp.layers.0.self_attn.k_proj", "mtp.layers.0.self_attn.v_proj": (64, 8, .affine)
            case "mtp.layers.0.self_attn.o_proj": (64, 5, .affine)
            default: (64, 4, .affine)
            }
        }
        eval(head)
        var shard: [String: MLXArray] = ["language_model.model.norm.weight": MLXArray.ones([64])]
        for (key, value) in head.parameters().flattened() {
            shard["language_model.\(key)"] = value
        }
        try save(arrays: shard, url: directory.appending(path: "model-00001-of-00001.safetensors"))
        let target = try TinyModel.make(.prism)
        let loaded = try #require(try MTPSidecar.loadWithSource(directory: directory, target: target))
        #expect(loaded.source.lastPathComponent == "model-00001-of-00001.safetensors")
        let greedy = try #require(loaded.drafter as? GreedyDraftingMTPDrafter)
        let model = try #require(greedy.inner as? Qwen35MTPDraftModel)
        let leaves = Dictionary(uniqueKeysWithValues: model.leafModules().flattened())
        #expect(!(leaves["mtp.fc"] is QuantizedLinear))
        #expect((leaves["mtp.layers.0.self_attn.k_proj"] as? QuantizedLinear)?.bits == 8)
        #expect((leaves["mtp.layers.0.self_attn.v_proj"] as? QuantizedLinear)?.bits == 8)
        #expect((leaves["mtp.layers.0.self_attn.o_proj"] as? QuantizedLinear)?.bits == 5)
        #expect((leaves["mtp.layers.0.self_attn.q_proj"] as? QuantizedLinear)?.bits == 4)
        #expect((leaves["mtp.layers.0.mlp.down_proj"] as? QuantizedLinear)?.bits == 4)
        let plain = try Self.greedyTokens(target: target, drafter: nil)
        let speculative = try Self.greedyTokens(target: target, drafter: loaded.drafter)
        #expect(speculative == plain)
    }

    @Test("An explicit mtp.safetensors sidecar takes precedence over in-shard tensors, a corrupt sidecar throws without falling back, and shards without MTP return nil")
    func sidecarPrecedenceAndAbsentMTP() throws {
        let directory = try Self.makeDirectory(prefix: "mtp-precedence")
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(TinyPrism.config().utf8).write(to: directory.appending(path: "config.json"))
        let target = try TinyModel.make(.prism)
        try save(arrays: ["language_model.model.norm.weight": MLXArray.ones([64])], url: directory.appending(path: "model.safetensors"))
        #expect(try MTPSidecar.loadWithSource(directory: directory, target: target) == nil)
        let head = try Self.makeHead(seed: 23)
        let flat = Dictionary(uniqueKeysWithValues: head.parameters().flattened())
        var combined: [String: MLXArray] = ["language_model.model.norm.weight": MLXArray.ones([64])]
        for (k, v) in flat { combined["language_model.\(k)"] = v }
        try save(arrays: combined, url: directory.appending(path: "model.safetensors"))
        let fromShard = try #require(try MTPSidecar.loadWithSource(directory: directory, target: target))
        #expect(fromShard.source.lastPathComponent == "model.safetensors")
        try save(arrays: flat, url: directory.appending(path: "mtp.safetensors"))
        let fromSidecar = try #require(try MTPSidecar.loadWithSource(directory: directory, target: target))
        #expect(fromSidecar.source.lastPathComponent == "mtp.safetensors")
        try Data("not-a-safetensors-file".utf8).write(to: directory.appending(path: "mtp.safetensors"))
        #expect(throws: (any Error).self) {
            try MTPSidecar.loadWithSource(directory: directory, target: target)
        }
    }
}

@Suite("In-shard MTP key normalization, weight_map filtering and malformed weights (#926)")
struct MTPInShardValidationTests {
    @Test("normalizedMTPKey strips language_model prefix and ignores non-MTP tensor keys")
    func normalizesMTPKeys() {
        #expect(MTPSidecar.normalizedMTPKey("mtp.fc.weight") == "mtp.fc.weight")
        #expect(MTPSidecar.normalizedMTPKey("language_model.mtp.fc.weight") == "mtp.fc.weight")
        #expect(MTPSidecar.normalizedMTPKey("model.layers.0.weight") == nil)
        #expect(MTPSidecar.normalizedMTPKey("language_model.model.norm.weight") == nil)
        #expect(MTPSidecar.normalizedMTPKey("mtp") == nil)
        #expect(MTPSidecar.normalizedMTPKey("language_model.mtp") == nil)
        #expect(MTPSidecar.normalizedMTPKey("vision_tower.mtp.fc.weight") == nil)
    }

    @Test("Indexed weight_map skips non-MTP shards on disk and returns nil when no MTP keys are indexed")
    func indexedWeightMapSkipsNonMTPShards() throws {
        let directory = try MTPInShardTests.makeDirectory(prefix: "mtp-indexed")
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(TinyPrism.config().utf8).write(to: directory.appending(path: "config.json"))
        try Data("unopened-shard-placeholder".utf8).write(to: directory.appending(path: "model-00001-of-00002.safetensors"))
        let head = try MTPInShardTests.makeHead(seed: 29)
        var mtpShard: [String: MLXArray] = [:]
        var weightMap: [String: String] = ["language_model.model.norm.weight": "model-00001-of-00002.safetensors"]
        for (key, value) in head.parameters().flattened() {
            let fullKey = "language_model.\(key)"
            mtpShard[fullKey] = value
            weightMap[fullKey] = "model-00002-of-00002.safetensors"
        }
        try save(arrays: mtpShard, url: directory.appending(path: "model-00002-of-00002.safetensors"))
        try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
            .write(to: directory.appending(path: "model.safetensors.index.json"))
        let target = try TinyModel.make(.prism)
        let loaded = try #require(try MTPSidecar.loadWithSource(directory: directory, target: target))
        #expect(loaded.source.lastPathComponent == "model-00002-of-00002.safetensors")
        let emptyMap = ["weight_map": ["language_model.model.norm.weight": "model-00001-of-00002.safetensors"]]
        try JSONSerialization.data(withJSONObject: emptyMap)
            .write(to: directory.appending(path: "model.safetensors.index.json"))
        #expect(try MTPSidecar.loadWithSource(directory: directory, target: target) == nil)
    }

    @Test("Malformed quantized in-shard weights throw MTPSidecarError rather than silently loading or trapping")
    func malformedQuantizedInShardWeightsThrow() throws {
        let directory = try MTPInShardTests.makeDirectory(prefix: "mtp-malformed")
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(TinyPrism.config().utf8).write(to: directory.appending(path: "config.json"))
        let target = try TinyModel.make(.prism)
        let head = try MTPInShardTests.makeHead(seed: 31)
        let base = Dictionary(uniqueKeysWithValues: head.parameters().flattened())
        let shardURL = directory.appending(path: "model.safetensors")

        func saveCorrupted(_ mutate: (inout [String: MLXArray]) -> Void) throws {
            var arrays = base
            mutate(&arrays)
            var prefixed: [String: MLXArray] = [:]
            for (k, v) in arrays { prefixed["language_model.\(k)"] = v }
            try save(arrays: prefixed, url: shardURL)
        }

        try saveCorrupted { arrays in
            arrays["mtp.layers.0.self_attn.q_proj.weight"] = MLXArray.zeros([128, 7], dtype: .uint32)
            arrays["mtp.layers.0.self_attn.q_proj.scales"] = MLXArray.ones([128, 1], dtype: .float16)
            arrays["mtp.layers.0.self_attn.q_proj.biases"] = MLXArray.zeros([128, 1], dtype: .float16)
        }
        #expect(throws: MTPSidecarError.self) {
            try MTPSidecar.loadWithSource(directory: directory, target: target)
        }

        try saveCorrupted { arrays in
            arrays["mtp.layers.0.self_attn.q_proj.weight"] = MLXArray.zeros([128, 8], dtype: .uint32)
            arrays["mtp.layers.0.self_attn.q_proj.scales"] = MLXArray.ones([128, 4], dtype: .float16)
            arrays["mtp.layers.0.self_attn.q_proj.biases"] = MLXArray.zeros([128, 4], dtype: .float16)
        }
        #expect(throws: MTPSidecarError.self) {
            try MTPSidecar.loadWithSource(directory: directory, target: target)
        }

        try saveCorrupted { arrays in
            arrays["mtp.layers.0.self_attn.q_proj.weight"] = MLXArray.zeros([128, 8], dtype: .uint32)
            arrays["mtp.layers.0.self_attn.q_proj.scales"] = MLXArray.ones([128, 1], dtype: .float16)
        }
        #expect(throws: MTPSidecarError.self) {
            try MTPSidecar.loadWithSource(directory: directory, target: target)
        }
    }
}
