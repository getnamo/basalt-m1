public enum RingAttentionShards {
    public static let range = 1 ... 64
}

extension ComposeSpec {
    var ringAttentionIssues: [Issue] {
        guard let shards = experimental.ringAttention else { return [] }
        var issues: [Issue] = []
        if !RingAttentionShards.range.contains(shards) {
            issues.append(Issue("experimental.ring_attention", "must lie between \(RingAttentionShards.range.lowerBound) and \(RingAttentionShards.range.upperBound)"))
        }
        if experimental.kvHeadSplit != nil || experimental.questTopK != nil || experimental.kvSharedRow || experimental.kvUnrotatedKey {
            issues.append(Issue("experimental.ring_attention", "does not combine with experimental.kv_head_split, quest_top_k, kv_shared_row or kv_unrotated_key"))
        }
        return issues
    }
}
