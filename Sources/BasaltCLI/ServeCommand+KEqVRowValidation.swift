import Foundation
import ArgumentParser
import BasaltCore
import BasaltCloud
import BasaltInference
import BasaltServer

extension ServeCommand {
    func validateKVSharedRow() throws {
        guard experimental.kvSharedRow || experimental.kvUnrotatedKey else { return }
        if experimental.kvSharedRow && experimental.kvUnrotatedKey {
            throw ValidationError("--experimental-kv-shared-row and --experimental-kv-unrotated-key are two layouts of the same cache; pick one")
        }
        if kvCache.zoned || kvCache.headSplit != nil || kvCache.questTopK != nil || kvCache.attentionBackend != .standard {
            throw ValidationError("the Gemma 4 K=V row cache does not combine with --kv-zones, --kv-head-split, --quest-top-k or --attention-backend")
        }
        guard let bits = kvCache.bits else { return }
        if experimental.kvUnrotatedKey {
            throw ValidationError("--experimental-kv-unrotated-key does not combine with --kv-bits: the reference path rebuilds keys from fp16 values")
        }
        if bits != .auto, bits.fixedPrecision?.isUniformAffine != true {
            throw ValidationError("--experimental-kv-shared-row combines only with uniform --kv-bits (2-8 or auto), not \(bits.fixedPrecision?.description ?? "this format")")
        }
    }

    func validateMTPCombination() throws {
        if speculative.mtpModel != nil, !speculative.mtp {
            throw ValidationError("--mtp-model names a drafter for --mtp; it does nothing without --mtp")
        }
        if speculative.mtp, experimental.kvSharedRow || experimental.kvUnrotatedKey {
            throw ValidationError("--experimental-kv-shared-row and --experimental-kv-unrotated-key do not combine with --mtp: drafting requests build a stock KV cache and would silently lose the shared K=V row")
        }
    }
}
