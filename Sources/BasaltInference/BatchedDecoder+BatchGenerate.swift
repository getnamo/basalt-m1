import BasaltCore
import Foundation
import MLX
import MLXLMCommon

struct BatchedGenerationOutput {
    let tokens: [Int]
    let stoppedByStopToken: Bool
}

extension BatchedDecoder {
    static func generateBatch(
        prompts: [[Int]],
        model: any LanguageModel,
        maxTokens: Int,
        temperature: Float,
        stopTokenIds: Set<Int>,
        maxBatchSize: Int = 16
    ) throws -> [BatchedGenerationOutput]? {
        guard temperature == 0,
              prompts.count > 1,
              prompts.allSatisfy({ !$0.isEmpty }),
              BatchedTokenIterator.batchableLayers(try model.newCache(parameters: nil), for: model) != nil else {
            return nil
        }
        let tokenLimit = max(1, maxTokens)
        let batchCap = max(2, maxBatchSize)
        var results: [BatchedGenerationOutput] = []
        results.reserveCapacity(prompts.count)
        for start in stride(from: 0, to: prompts.count, by: batchCap) {
            try Task.checkCancellation()
            let chunk = Array(prompts[start ..< min(start + batchCap, prompts.count)])
            guard let chunkResults = try runBatchChunk(
                prompts: chunk,
                model: model,
                maxTokens: tokenLimit,
                stopTokenIds: stopTokenIds
            ) else {
                return nil
            }
            results.append(contentsOf: chunkResults)
        }
        return results
    }

    private static func runBatchChunk(
        prompts: [[Int]],
        model: any LanguageModel,
        maxTokens: Int,
        stopTokenIds: Set<Int>
    ) throws -> [BatchedGenerationOutput]? {
        let core = BatchCore(model: model, slots: prompts.count)
        defer {
            core.reset()
            Memory.clearCache()
        }
        let decoding = DecodingSettings(processor: nil, parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0))
        var arrivals: [BatchRow] = []
        arrivals.reserveCapacity(prompts.count)
        for (index, promptIds) in prompts.enumerated() {
            let prepared = try prepareArrival(id: index, promptIds: promptIds, core: core, decoding: decoding, stopTokenIds: stopTokenIds)
            if prepared.carriesState {
                return nil
            }
            arrivals.append(prepared.row)
        }
        var collected = [[Int]](repeating: [], count: prompts.count)
        var stopped = [Bool](repeating: false, count: prompts.count)
        var delivered = core.model.evaluating { core.step(keeping: [], admitting: arrivals) }
        while !delivered.isEmpty {
            try Task.checkCancellation()
            for item in delivered {
                if stopTokenIds.contains(item.token) {
                    stopped[item.id] = true
                } else {
                    collected[item.id].append(item.token)
                }
            }
            let keeping = Array(repeating: true, count: core.ids.count)
            delivered = core.model.evaluating { core.step(keeping: keeping, admitting: []) }
        }
        return (0 ..< prompts.count).map {
            BatchedGenerationOutput(tokens: collected[$0], stoppedByStopToken: stopped[$0])
        }
    }

    private static func prepareArrival(
        id: Int,
        promptIds: [Int],
        core: BatchCore,
        decoding: DecodingSettings,
        stopTokenIds: Set<Int>
    ) throws -> (row: BatchRow, carriesState: Bool) {
        try Task.checkCancellation()
        guard let layers = BatchedTokenIterator.batchableLayers(try core.model.newCache(parameters: nil), for: core.model) else {
            throw BasaltError.inferenceError("model cache became unbatchable")
        }
        let input = LMInput(tokens: MLXArray(promptIds.map(Int32.init)))
        var state: LMOutput.State?
        let first = try core.model.evaluating {
            let logits = try BatchedTokenIterator.prefillLogits(
                input: input, model: core.model, layers: layers, state: &state, decoding: decoding, probe: nil
            )
            let last = logits[0..., -1, 0...]
            let firstToken = decoding.sampler.sample(logits: last)
            eval([firstToken] + layers.flatMap { $0.innerState() })
            return firstToken
        }
        let row = BatchRow(id: id, first: first, layers: layers, decoding: decoding, stopTokens: stopTokenIds)
        return (row, state != nil)
    }
}
