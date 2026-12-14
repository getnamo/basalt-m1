import Foundation
import BasaltCore
import MLXLMCommon

extension MLXInferenceEngine {
    func probeAttentionCaches(directory: URL, epoch: ModelEpoch) async {
        await probeQuest()
        await probeKEqVRow(config: ModelCache.config(at: directory))
        await probePagedKV()
        await probeRingAttention()
    }

    var kvRowRequested: Bool { configuration.kvSharedRow || configuration.kvUnrotatedKey }

    var kvSharedRowApplies: Bool { kvRowRequested && modelFacts.kEqVRow != nil }

    public var sharedKVRowLayout: KEqVRowLayout? { kvSharedRowApplies ? modelFacts.kEqVRow : nil }

    func probeKEqVRow(config: [String: Any]?) async {
        guard kvRowRequested, let container = warmingContainer else { return }
        let epoch = modelEpoch
        let flag = configuration.kvUnrotatedKey ? "--experimental-kv-unrotated-key" : "--experimental-kv-shared-row"
        guard var layout = config.flatMap(KEqVRowLayout.init(config:)) else {
            return logger.warn("\(flag) does not apply: the model's config has no attention_k_eq_v with partial RoPE on its global layers (Gemma 4 12B, 26B-A4B and 31B have it); the KV cache stays stock")
        }
        layout.unrotatedKey = configuration.kvUnrotatedKey
        let probed = layout
        do {
            guard try await container.perform({ try KEqVRowKVCache.modelAttendsThroughCache($0.model, layout: probed) }) else {
                return logger.warn("\(flag) does not apply: the global layers did not attend through the row cache; the KV cache stays stock")
            }
        } catch {
            return logger.warn("\(flag) probe failed (\(error.localizedDescription)); the KV cache stays stock")
        }
        record(.learned(epoch) { $0.kEqVRow = probed })
        let bytes = layout.globalBytesPerToken()
        let quantized = layout.quantizedGroupSize.map { "; uniform --kv-bits quantizes the row in groups of \($0)" } ?? "; --kv-bits keeps the stock cache"
        logger.info("KV shared row (experimental, #645, #938): \(layout.globalLayers) global layers store one \(layout.storedWidth)-value row per KV head instead of \(2 * layout.headDim) values, \(bytes.stock) → \(bytes.row) bytes per token at fp16\(quantized); the in-memory prompt cache keeps fp16 rows, the disk prompt cache is skipped")
    }

    func probeQuest() async {
        let sageMode = SageMXKVCache.Mode.from(
            backend: configuration.attentionBackend, topBlocks: configuration.mobaTopK, nsaWindow: configuration.nsaWindow)
        let probeQuestCache = configuration.questTopK != nil
        let kvarnPrecision = configuration.kvPrecision?.isKVarN == true ? configuration.kvPrecision : nil
        guard probeQuestCache || sageMode != nil || kvarnPrecision != nil,
              modelFacts.capabilities.allows(.quest), let container = warmingContainer else { return }
        let epoch = modelEpoch
        do {
            let (attends, blockedSageDim) = try await container.perform { context in
                try Self.runCustomCacheProbe(
                    model: context.model, quest: probeQuestCache, sageMode: sageMode, kvarnPrecision: kvarnPrecision)
            }
            guard attends else {
                logCustomCacheRefusal(blockedSageDim: blockedSageDim)
                return
            }
        } catch {
            logger.warn("Custom full-attention cache probe failed (\(error.localizedDescription)); attention stays dense")
            return
        }
        record(.learned(epoch) { $0.questApplies = true })
        logCustomCacheEnabled()
    }

    private static func runCustomCacheProbe(
        model: any LanguageModel, quest: Bool, sageMode: SageMXKVCache.Mode?, kvarnPrecision: KVPrecision?
    ) throws -> (attends: Bool, blockedSageDim: Int?) {
        if quest, try !QuestKVCache.modelAttendsThroughCache(model) { return (false, nil) }
        if let sageMode {
            let result = try SageMXKVCache.probe(model, mode: sageMode)
            if !result.attendsThroughCache {
                let tooWide = sageMode == .sagemx && result.headDim > SageMXKVCache.maxDenseSageMXHeadDim
                return (false, tooWide ? result.headDim : nil)
            }
        }
        if let prec = kvarnPrecision, try !KVarNKVCache.modelAttendsThroughCache(model, useQJL: prec.useQJL) {
            return (false, nil)
        }
        return (true, nil)
    }

    private func logCustomCacheRefusal(blockedSageDim: Int?) {
        if let dim = blockedSageDim {
            logger.warn("Attention backend: sagemx does not apply to this model (full-attention head_dim \(dim) > \(SageMXKVCache.maxDenseSageMXHeadDim), where dense SageMX prefill is slower than stock SDPA); attention stays standard (use --attention-backend moba or nsa for d=512)")
        } else {
            logger.warn("Custom full-attention cache does not apply to this model: its full-attention layers read the whole cache through cache.update or share KV across layers (e.g. Gemma 4 E2B/E4B), so attention stays dense")
        }
    }

    private func logCustomCacheEnabled() {
        if let questTopK = configuration.questTopK {
            logger.info("Quest: a decode step attends to \(QuestKVCache.sinkTokens) sink tokens, the last \(QuestKVCache.windowTokens) or more, and the \(questTopK) best \(QuestKVCache.blockTokens)-token blocks between them")
        } else if configuration.attentionBackend != .standard {
            logger.info("Attention backend: \(configuration.attentionBackend.rawValue)\(configuration.attentionBackendLogDetail) enabled on full-attention layers")
        } else if let prec = configuration.kvPrecision, prec.isKVarN {
            logger.info("KV cache: \(prec) 2-bit tile compression enabled on full-attention layers")
        }
    }
}
