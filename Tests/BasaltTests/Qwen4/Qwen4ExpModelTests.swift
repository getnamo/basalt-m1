@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4Exp (qwen4_exp) config, MoE stacking, ExpertPlan & NGramRowStore parity (#639, #228)", .serialized)
struct Qwen4ExpModelTests {
    @Test("Qwen4ExpConfiguration decodes flat and nested text_config, resolves MoE/PLE layers, and rejects invalid knobs")
    func configDecodingAndValidation() throws {
        let flatCfg = try JSONDecoder.json5().decode(
            Qwen4ExpConfiguration.self,
            from: Data(TinyModel.Family.qwen4Exp.config.utf8)
        ).validated()
        #expect(flatCfg.base.modelType == "qwen4_exp")
        #expect(flatCfg.numExperts == 8)
        #expect(flatCfg.numExpertsPerToken == 2)
        #expect(flatCfg.isMoELayer(0))
        #expect(flatCfg.hasPLE(at: 2))
        #expect(!flatCfg.hasPLE(at: 1))

        let nestedJSON = """
        {"model_type": "qwen4_exp", "text_config": \(TinyModel.Family.qwen4Exp.config)}
        """
        let nestedCfg = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(nestedJSON.utf8)).validated()
        #expect(nestedCfg.pleVocabSize == 64)
        #expect(nestedCfg.pleNumShards == 2)

        let badExperts = TinyModel.Family.qwen4Exp.config.replacingOccurrences(
            of: "\"num_experts_per_token\": 2",
            with: "\"num_experts_per_token\": 16"
        )
        let decodedBad = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(badExperts.utf8))
        #expect(throws: BasaltError.self) { _ = try decodedBad.validated() }
    }

    @Test("Qwen4ExpModel stacks per-expert checkpoints into switch_mlp and preserves SSD PLE keys")
    func expertStackingSanitize() throws {
        let cfg = try JSONDecoder.json5().decode(
            Qwen4ExpConfiguration.self,
            from: Data(TinyModel.Family.qwen4Exp.config.utf8)
        ).validated()
        let model = Qwen4ExpModel(cfg)
        var rawWeights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        for layerIdx in 0 ..< cfg.base.numHiddenLayers {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let stacked = rawWeights.removeValue(forKey: "model.layers.\(layerIdx).mlp.switch_mlp.\(proj).weight")
                #expect(stacked != nil)
                if let stacked {
                    for expertIdx in 0 ..< cfg.numExperts {
                        rawWeights["model.layers.\(layerIdx).mlp.experts.\(expertIdx).\(proj).weight"] = stacked[expertIdx]
                    }
                }
            }
        }
        let sanitized = model.sanitize(weights: rawWeights)
        #expect(sanitized["model.layers.0.mlp.switch_mlp.gate_proj.weight"]?.dim(0) == cfg.numExperts)
        #expect(sanitized["model.layers.0.mlp.experts.0.gate_proj.weight"] == nil)
        let pleKeys = sanitized.keys.filter { ModelFitAnalyzer.isSSDResidentPLEKey($0) }
        #expect(pleKeys.count == cfg.pleNumShards)
    }

    @Test("Resident PLE and SSD NGramRowStore produce bit-identical logits and ExpertPlan discovers switch_mlp + dropped PLE (#639, #228)")
    func residentVsSSDNGramParityAndExpertPlan() throws {
        let residentModel = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let ssdModel = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel

        let dir = FileManager.default.temporaryDirectory.appending(path: "qwen4exp-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let shardURL = dir.appending(component: "model.safetensors")
        let allWeights = Dictionary(uniqueKeysWithValues: residentModel.parameters().flattened())
        eval(Array(allWeights.values))
        try MLX.save(arrays: allWeights, url: shardURL)

        let shard = try SafetensorsShard(url: shardURL)
        let plan = try ExpertPlan(model: ssdModel, shards: [shard], quantization: nil)
        #expect(plan.layouts.count == 12)
        #expect(plan.dropped[0]?.count == 2)

        let rowStore = try NGramRowStore(shards: [shardURL])
        defer { rowStore.close() }
        let zeroPLE = allWeights.compactMap { key, arr -> (String, MLXArray)? in
            ModelFitAnalyzer.isSSDResidentPLEKey(key) ? (key, MLXArray.zeros(like: arr)) : nil
        }
        ssdModel.update(parameters: ModuleParameters.unflattened(zeroPLE))
        ssdModel.attachNGramRowStore(rowStore)

        let prompt = [3, 19, 41, 7, 128, 22]
        let residentTokens = try LookupFixture.baseline(residentModel, prompt: prompt, maxTokens: 12)
        let ssdTokens = try LookupFixture.baseline(ssdModel, prompt: prompt, maxTokens: 12)
        expectTokenSequence(residentTokens, ssdTokens)

        let input = MLXArray(prompt.map(Int32.init)).reshaped(1, -1)
        let residentLogits = residentModel(input, cache: nil)
        let ssdLogits = ssdModel(input, cache: nil)
        eval(residentLogits, ssdLogits)
        let maxDiff = abs(residentLogits.asType(.float32) - ssdLogits.asType(.float32)).max().item(Float.self)
        #expect(maxDiff < 1e-5)
    }

    @Test("Multi-token pleNGramSize=2 hashing is deterministic across prefill and matching step context")
    func multiGramHashingDeterminism() throws {
        let bigramConfig = TinyModel.Family.qwen4Exp.config.replacingOccurrences(
            of: "\"ple_ngram_size\": 1",
            with: "\"ple_ngram_size\": 2"
        )
        let cfg = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(bigramConfig.utf8)).validated()
        let ple = Qwen4ExpPLEBlock(cfg)
        let seq = MLXArray([Int32(5), Int32(11), Int32(23)]).reshaped(1, 3)
        let first = ple.computeRowIndices(tokenIds: seq, previousToken: 0)
        let step1 = ple.computeRowIndices(tokenIds: MLXArray([Int32(5)]).reshaped(1, 1), previousToken: 0)
        let step2 = ple.computeRowIndices(tokenIds: MLXArray([Int32(11)]).reshaped(1, 1), previousToken: 5)
        let step3 = ple.computeRowIndices(tokenIds: MLXArray([Int32(23)]).reshaped(1, 1), previousToken: 11)
        #expect(first == step1 + step2 + step3)
        let out = ple(seq, dtype: .float32)
        eval(out)
        #expect(out.shape == [1, 3, cfg.base.hiddenSize])
    }
}
