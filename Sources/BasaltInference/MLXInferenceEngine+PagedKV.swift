import Foundation
import BasaltCore
import MLXLMCommon

extension MLXInferenceEngine {
    var pagedKVConflict: String? {
        if configuration.promptCacheBytes == 0 { return "the prompt cache turned off" }
        if configuration.kvPrecision != nil || configuration.kvZones != nil { return "KV quantization or zones" }
        if configuration.kvHeadSplit != nil || configuration.questTopK != nil || configuration.attentionBackend != .standard {
            return "a head-split, Quest or sparse-attention cache"
        }
        if kvRowRequested { return "the Gemma 4 K=V row cache" }
        if configuration.ringShards != nil { return "Ring Attention shards" }
        if configuration.mtp || configuration.speculativeLookup || configuration.cacheBlendRatio != nil {
            return "MTP drafting, speculative lookup or CacheBlend"
        }
        return nil
    }

    var pagedKVBlockTokens: Int? {
        configuration.pagedKV && pagedKVConflict == nil ? KVBlockTable.defaultBlockTokens : nil
    }

    func probePagedKV() async {
        guard configuration.pagedKV, let container = warmingContainer else { return }
        if let conflict = pagedKVConflict {
            return logger.warn("--experimental-paged-kv does not apply with \(conflict); the KV cache stays stock")
        }
        let layers = (try? await container.perform { context -> (paged: Int, total: Int) in
            let caches = try context.model.newCache(parameters: nil)
            return (PagedKVCache.replacingFullAttention(caches).filter { $0 is PagedKVCache }.count, caches.count)
        }) ?? (paged: 0, total: 0)
        guard layers.paged > 0 else {
            return logger.warn("--experimental-paged-kv does not apply: the model has no full-attention KV cache layer, and sliding-window or recurrent state is not paged; the KV cache stays stock")
        }
        logger.info("Paged KV (experimental, #999): a request that reuses a cached prefix leases \(layers.paged) of \(layers.total) cache layers as shared \(KVBlockTable.defaultBlockTokens)-token blocks instead of copying them and copies only the partial tail block it appends into; batched decode shares prefix blocks zero-copy across concurrent rows via the Metal paged-decode kernel; the other \(layers.total - layers.paged) layers (sliding-window or recurrent state) and cold requests keep the stock cache")
    }
}
