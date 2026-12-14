import BasaltCore
@testable import BasaltInference
import BasaltWSC
import Foundation
import MLX
import MLXLMCommon
import Testing

private struct EmptyWSCLookup: WSCArchiveLookup {
    var minOrder: Int { 2 }
    var maxOrder: Int { 4 }
    var tier1MaxOrder: Int { 4 }
    func tryLookupSync(contextTokens: [UInt32]) -> WSCContextEntry? { nil }
    func tryLookupLongestSync(history: Span<UInt32>) -> WSCContextEntry? { nil }
    func tryLookupTier1Sync(contextTokens: [UInt32]) -> WSCContextEntry? { nil }
    func prefetch(contextTokens: [UInt32], epoch: UInt64) {}
    func prefetchTier1(contextTokens: [UInt32]) {}
    func close() async {}
}

@Suite("Gate C real-model regression guards (#768, #1033, #1038)")
struct GateCRegressionTests {
    @Test("WSCPreparedSequenceBatch pads 2-token sequences to >= 8 so MLX SDPA VJP never hits vector kernel (#1038)")
    func wscModeBShortSequencePaddingAndVJP() async throws {
        let batch = WSCPreparedSequenceBatch.make(sequences: [[5, 6], [7, 8]], maxSeqLen: 64)
        #expect(batch.inputs.shape == [2, WSCPreparedSequenceBatch.minimumTrainingWidth])
        #expect(batch.targets.shape == [2, WSCPreparedSequenceBatch.minimumTrainingWidth])
        #expect(batch.mask.shape == [2, WSCPreparedSequenceBatch.minimumTrainingWidth])
        let maskValues = batch.mask.asArray(Float.self)
        #expect(maskValues[0] == 1)
        #expect(maskValues[1 ..< WSCPreparedSequenceBatch.minimumTrainingWidth].allSatisfy { $0 == 0 })
        #expect(maskValues[WSCPreparedSequenceBatch.minimumTrainingWidth] == 1)

        let model = try TinyModel.make(.qwen3Small)
        let lookup = EmptyWSCLookup()
        let config = WSCModeBTrainConfig(
            residualConfig: WSCResidualConfig(bottleneckDim: 8, tableDropout: 0, n0: 10, topK: 4),
            iterations: 2,
            batchSize: 2,
            learningRate: 1e-3,
            maxSeqLen: 32,
            seed: 7
        )
        let result = try await WSCModeBTrainer.train(
            model: model,
            source: .lookup(lookup),
            corpus: WSCModeBCorpus(domain: [[5, 6], [7, 8]], eval: [[5, 6]]),
            config: config
        )
        #expect(result.finalLoss.isFinite)
    }

    @Test("FusedPrefillD512Kernel stays opt-in by default on non-NAX GPUs until prefill beats unfused (#768)")
    func fusedPrefillD512OptInByDefault() {
        #expect(!FusedPrefillD512Kernel.shouldFuseRuntime(nax: false, optIn: false))
        #expect(FusedPrefillD512Kernel.shouldFuseRuntime(nax: false, optIn: true))
        #expect(!FusedPrefillD512Kernel.shouldFuseRuntime(nax: true, optIn: true))
        let gemma12B: [String: Any] = [
            "model_type": "gemma4",
            "text_config": [
                "num_hidden_layers": 6,
                "num_attention_heads": 16,
                "head_dim": 256,
                "global_head_dim": 512,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            ],
        ]
        #expect(FusedPrefillD512Plan.detect(config: gemma12B, nax: false, optIn: false) == nil)
        #expect(FusedPrefillD512Plan.detect(config: gemma12B, nax: false, optIn: true) != nil)
    }
}
