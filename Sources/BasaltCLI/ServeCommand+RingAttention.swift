import ArgumentParser
import BasaltCore

extension ServeCommand {
    func validateRingAttention(deferHostfileIfCompose: Bool = false) throws {
        if !(deferHostfileIfCompose && experimental.ringAttention == nil) {
            try validateRingHostfile()
            try validateRingBackend()
        }
        guard let shards = experimental.ringAttention else { return }
        let range = RingAttentionShards.range
        guard range.contains(shards) else {
            throw ValidationError("--experimental-ring-attention takes a number of shards in \(range.lowerBound)...\(range.upperBound), got \(shards)")
        }
        if kvCache.bits != nil || kvCache.zoned || kvCache.headSplit != nil || kvCache.questTopK != nil || kvCache.attentionBackend != .standard {
            throw ValidationError("--experimental-ring-attention shards the stock full-precision KV cache; it does not combine with --kv-bits, --kv-zones, --kv-head-split, --quest-top-k or --attention-backend")
        }
        if experimental.kvSharedRow || experimental.kvUnrotatedKey {
            throw ValidationError("--experimental-ring-attention does not combine with --experimental-kv-shared-row or --experimental-kv-unrotated-key")
        }
        if speculative.mtp {
            throw ValidationError("--experimental-ring-attention does not combine with --mtp: drafting requests build a stock KV cache and would not be sharded")
        }
    }

    private func validateRingHostfile() throws {
        guard let hostfile = experimental.ringHostfile else { return }
        guard let shards = experimental.ringAttention, shards >= 2 else {
            throw ValidationError("--experimental-ring-hostfile requires --experimental-ring-attention with at least 2 shards")
        }
        guard maxConcurrent == 1 else {
            throw ValidationError("--experimental-ring-hostfile requires --max-concurrent 1 because all ranks execute each forward step in lockstep")
        }
        try validateRingHostfileIncompatibilities()
        let parsed: RingHostfile
        do {
            parsed = try RingHostfilePlan.loadHostfile(path: hostfile)
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        guard parsed.worldSize == shards else {
            throw ValidationError("--experimental-ring-hostfile \(hostfile) defines \(parsed.worldSize) ranks, but --experimental-ring-attention asked for \(shards)")
        }
    }

    private func validateRingBackend() throws {
        guard experimental.ringBackend != nil else { return }
        guard experimental.ringAttention != nil else {
            throw ValidationError("--experimental-ring-backend requires --experimental-ring-attention")
        }
    }

    private func validateRingHostfileIncompatibilities() throws {
        if !adapters.isEmpty || !harnessAdapters.isEmpty || defaultAdapter != nil {
            throw ValidationError("--experimental-ring-hostfile does not combine with --adapter, --harness-adapter or --default-adapter: all ranks must run identical base weights")
        }
        if kvCache.ropeYarn != nil {
            throw ValidationError("--experimental-ring-hostfile does not combine with --rope-yarn: workers load the un-staged model directory and would run a different RoPE configuration")
        }
        if researchTools || !overlays.isEmpty {
            throw ValidationError("--experimental-ring-hostfile does not combine with --research-tools or --overlay: rank-0 weight mutations would diverge from worker ranks")
        }
    }
}
