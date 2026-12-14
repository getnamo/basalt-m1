import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXEmbedders
import BasaltCore

extension VisionEmbeddingContainer {
    struct PreparedInputs {
        var images: [(index: Int, item: PreparedVisionImage)] = []
        var texts: [(index: Int, tokens: [Int])] = []
    }

    func prepareInputs(_ inputs: [EmbeddingInput]) throws(BasaltError) -> PreparedInputs {
        var prepared = PreparedInputs()
        var totalTextTokens = 0
        for (index, input) in inputs.enumerated() {
            switch input {
            case .image(let image):
                let item = try VisionImagePreprocessor.preprocess(image, config: preprocessor)
                prepared.images.append((index, item))
            case .text(let text):
                guard case .siglip2(_, let textRuntime, let tokenizer) = model else {
                    throw .invalidRequestStructure(details: "vision-only model '\(modelId)' accepts only image inputs; load a dual-encoder model such as SigLIP 2 for text embeddings")
                }
                guard let tokenizer else {
                    throw .invalidRequestStructure(details: "'\(modelId)' was loaded without tokenizer files; send token IDs or images, or include tokenizer.json in the checkpoint directory")
                }
                let ids = tokenizer.encode(text: text, addSpecialTokens: true)
                try validateTokens(ids, runtime: textRuntime)
                totalTextTokens += ids.count
                prepared.texts.append((index, ids))
            case .tokens(let ids):
                guard case .siglip2(_, let textRuntime, _) = model else {
                    throw .invalidRequestStructure(details: "vision-only model '\(modelId)' accepts only image inputs; load a dual-encoder model such as SigLIP 2 for token embeddings")
                }
                try validateTokens(ids, runtime: textRuntime)
                totalTextTokens += ids.count
                prepared.texts.append((index, ids))
            }
        }
        if totalTextTokens > EmbeddingLimits.maxTokens {
            throw .contextLengthExceeded(maxTokens: EmbeddingLimits.maxTokens, requested: totalTextTokens)
        }
        return prepared
    }

    private func validateTokens(_ ids: [Int], runtime: SigLIPTextRuntimeConfig) throws(BasaltError) {
        guard !ids.isEmpty else {
            throw .invalidRequestStructure(details: "every text or token input must contain at least one token")
        }
        guard ids.count <= runtime.maxPositionEmbeddings else {
            throw .contextLengthExceeded(maxTokens: runtime.maxPositionEmbeddings, requested: ids.count)
        }
        let upper = runtime.vocabSize
        guard ids.allSatisfy({ $0 >= 0 && $0 < upper }) else {
            throw .invalidRequestStructure(details: "every token ID must be in 0 ..< \(upper)")
        }
    }

    func runImageBatches(
        _ items: [(index: Int, item: PreparedVisionImage)],
        yieldingTo gate: GenerationGate?,
        into vectors: inout [[Float]]
    ) async throws(BasaltError) -> Int {
        guard !items.isEmpty else { return 0 }
        let batchLimit = preprocessor.isNaFlex ? 8 : 16
        var pending: [[(index: Int, item: PreparedVisionImage)]] = []
        var offset = 0
        while offset < items.count {
            let end = min(items.count, offset + batchLimit)
            pending.append(Array(items[offset ..< end]))
            offset = end
        }
        var totalImageTokens = 0
        while !pending.isEmpty {
            do { try Task.checkCancellation() } catch { throw BasaltError.cancelled }
            var batch = pending.removeFirst()
            if let gate, await !gate.idle(within: EmbeddingService.generationWait), batch.count > 1 {
                pending.insert(contentsOf: batch.dropFirst().map { [$0] }, at: 0)
                batch = [batch[0]]
            }
            let preparedBatch = batch.map(\.item)
            let rows = encodeNormalizedImages(preparedBatch)
            for (row, entry) in batch.enumerated() {
                vectors[entry.index] = rows[row]
                totalImageTokens += entry.item.gridHeight * entry.item.gridWidth
            }
        }
        return totalImageTokens
    }

    func runTextBatches(
        _ items: [(index: Int, tokens: [Int])],
        yieldingTo gate: GenerationGate?,
        into vectors: inout [[Float]]
    ) async throws(BasaltError) -> Int {
        guard !items.isEmpty, case .siglip2(let net, let textRuntime, _) = model else { return 0 }
        var pending = EmbeddingService.microBatches(items.map { $0.tokens.count })
        var totalTokens = 0
        while !pending.isEmpty {
            do { try Task.checkCancellation() } catch { throw BasaltError.cancelled }
            var batchIndices = pending.removeFirst()
            if let gate, await !gate.idle(within: EmbeddingService.generationWait), batchIndices.count > 1 {
                pending.insert(contentsOf: batchIndices.dropFirst().map { [$0] }, at: 0)
                batchIndices = [batchIndices[0]]
            }
            let batchTokens = batchIndices.map { items[$0].tokens }
            let rows = encodeNormalizedTexts(batchTokens, model: net, runtime: textRuntime)
            for (row, listIndex) in batchIndices.enumerated() {
                vectors[items[listIndex].index] = rows[row]
                totalTokens += items[listIndex].tokens.count
            }
        }
        return totalTokens
    }
}

private extension VisionEmbeddingContainer {
    func encodeNormalizedImages(_ images: [PreparedVisionImage]) -> [[Float]] {
        let pooled: MLXArray
        switch model {
        case .dinov3(let net):
            let batch = VisionImagePreprocessor.pixelValuesNHWC(images)
            pooled = net.forward(batch).poolerOutput
        case .siglip2(let net, _, _):
            pooled = net.encodeImages(images)
        case .siglip2Vision(let net):
            pooled = net.encodeImages(images)
        }
        return extractNormalizedRows(pooled, count: images.count)
    }

    private func encodeNormalizedTexts(
        _ batch: [[Int]],
        model: SigLIP2Model,
        runtime: SigLIPTextRuntimeConfig
    ) -> [[Float]] {
        let maxLen = runtime.maxPositionEmbeddings
        let padId = runtime.padTokenId
        let ids = MLXArray(batch.flatMap { tokens in
            tokens + Array(repeating: padId, count: maxLen - tokens.count)
        }).reshaped(batch.count, maxLen)
        let mask: MLXArray? = runtime.useAttentionMask ? MLXArray(batch.flatMap { tokens in
            Array(repeating: Int32(1), count: tokens.count) + Array(repeating: Int32(0), count: maxLen - tokens.count)
        }).reshaped(batch.count, maxLen) : nil
        let pooled = model.encodeText(inputIds: ids, attentionMask: mask)
        return extractNormalizedRows(pooled, count: batch.count)
    }

    private func extractNormalizedRows(_ pooled: MLXArray, count: Int) -> [[Float]] {
        let width = pooled.dim(1)
        let flat = pooled.asType(.float32).MLXEmbedders::l2Normalized().asArray(Float.self)
        return (0 ..< count).map { row in
            Array(flat[row * width ..< (row + 1) * width])
        }
    }
}
