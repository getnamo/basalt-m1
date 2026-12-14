import ArgumentParser
import BasaltCore
import BasaltInference

extension ServeCommand {
    func validatePagedKV() throws {
        guard experimental.pagedKV else { return }
        if kvCache.bits != nil || kvCache.zoned || kvCache.headSplit != nil || kvCache.questTopK != nil || kvCache.attentionBackend != .standard {
            throw ValidationError("--experimental-paged-kv pages plain full-precision keys and values; it does not combine with --kv-bits, --kv-zones, --kv-head-split, --quest-top-k or --attention-backend")
        }
        if experimental.kvSharedRow || experimental.kvUnrotatedKey {
            throw ValidationError("--experimental-paged-kv does not combine with --experimental-kv-shared-row or --experimental-kv-unrotated-key: a K=V row is one tensor per layer, not a key block and a value block")
        }
        if speculative.mtp || speculative.speculativeLookup || promptCache.cacheBlend {
            throw ValidationError("--experimental-paged-kv does not combine with --mtp, --speculative-lookup or --cache-blend: they roll back or rewrite the leased prefix, which the paged reference path does not cover yet")
        }
        if experimental.ringAttention != nil {
            throw ValidationError("--experimental-paged-kv does not combine with --experimental-ring-attention: each replaces the stock full-attention cache with its own layout")
        }
        if promptCache.promptCacheMB == 0 {
            throw ValidationError("--experimental-paged-kv shares blocks leased from the prompt cache, which --prompt-cache-mb 0 turns off")
        }
    }
}
