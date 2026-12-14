import Foundation

extension ArchitectureIntrospector {
    func inspectLayer(index: Int, entries: [IndexedLayerEntry], context: LayerInferenceContext) -> LayerInspectionResult {
        var normSites: Set<NormSite> = []
        var (hasBiasNorm, hasAdaLN, hasFlowMod, hasHC, hasPLE) = (false, false, false, false, false)
        var unmapped: [String] = []
        for entry in entries {
            let sub = entry.subpath.lowercased()
            if isRecognizedLayerNorm(sub, leaf: entry.leafName, sites: &normSites, biasNorm: &hasBiasNorm, adaLN: &hasAdaLN) { continue }
            if sub == "mod1.lin" || sub == "mod2.lin" { hasFlowMod = true; continue }
            if isRecognizedLayerResidual(sub, hc: &hasHC, ple: &hasPLE) { continue }
            if isRecognizedVideoDiTSubpath(sub, adaLN: &hasAdaLN) || isRecognizedBlockSubpath(sub) { continue }
            unmapped.append(entry.descriptor.name)
        }
        let attention = detectAttentionInLayer(entries: entries, context: context)
        let normKind: NormKind = (hasAdaLN || hasFlowMod) ? .adaLN : (hasBiasNorm ? .layerNorm : (isZeroCenteredModel(config: context.config) ? .zeroCenteredRMSNorm : .rmsNorm))
        return LayerInspectionResult(
            layerIndex: index, attention: attention, recurrence: detectRecurrenceInLayer(entries: entries, context: context),
            mlp: detectMLPInLayer(entries: entries, context: context), moe: detectMoEInLayer(entries: entries, context: context),
            normKind: normKind, normSites: normSites, hasHyperConnection: hasHC, hasPerLayerEmbedding: hasPLE,
            hasAdaLN: hasAdaLN, hasVideoCrossAttention: attention?.isCrossAttention ?? false, unmappedNames: unmapped)
    }

    private func isRecognizedBlockSubpath(_ sub: String) -> Bool {
        isRecognizedAttentionSubpath(sub) || isRecognizedRecurrenceSubpath(sub)
            || isRecognizedMoESubpath(sub) || isRecognizedMLPSubpath(sub) || isRecognizedMediaDiTSubpath(sub)
    }

    private func isRecognizedLayerNorm(_ sub: String, leaf: String?, sites: inout Set<NormSite>, biasNorm: inout Bool, adaLN: inout Bool) -> Bool {
        guard ArchKeyCatalog.layerNormNames.contains(sub) else { return false }
        if leaf == "bias" && sub != "ada_ln" { biasNorm = true }
        if sub == "ada_ln" { adaLN = true }
        if sub == "post_attention_layernorm" || sub == "post_attention_norm" { sites.insert(.postAttention) }
        if sub == "pre_ff_layernorm" || sub.hasPrefix("pre_feedforward_layernorm") || sub == "ffn_norm" { sites.insert(.preFeedforward) }
        if sub == "post_ff_layernorm" || sub.hasPrefix("post_feedforward_layernorm") || sub == "post_ffn_norm" { sites.insert(.postFeedforward) }
        return true
    }

    private func isRecognizedLayerResidual(_ sub: String, hc: inout Bool, ple: inout Bool) -> Bool {
        let parts = sub.split(separator: ".").map(String.init)
        guard let first = parts.first else { return false }
        let hcRoots: Set<String> = ["attn_hyper_connection", "mlp_hyper_connection", "self_attn_raon_mhc", "mlp_raon_mhc"]
        let hcLeaves: Set<String> = ["alpha_pre", "alpha_post", "b_pre", "b_post", "h_res", "h_pre", "h_post", "res", "hc_norm", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight", "proj", "weight"]
        let pleLeaves: Set<String> = ["per_layer_input_gate", "per_layer_projection", "ple_embedding", "ple_proj", "ple_norm", "ngram_embedding", "shards"]
        if hcRoots.contains(first) { hc = true; return parts.last.map { hcLeaves.contains($0) || parts.contains("res") } ?? false }
        if first == "attn_res_proj" || first == "attn_res_norm_weight" { hc = true; return true }
        if ["post_attention_residual", "post_ffn_residual", "attention_residual_gate", "feedforward_residual_gate", "adaln"].contains(first) { return true }
        if first == "per_layer_input_gate" || first == "per_layer_projection" { ple = true; return true }
        if first == "ple" { ple = true; return parts.contains { pleLeaves.contains($0) || $0.hasPrefix("shard_") } }
        return false
    }

    private func isRecognizedAttentionSubpath(_ sub: String) -> Bool {
        let parts = sub.split(separator: ".").map(String.init)
        guard let first = parts.first else { return false }
        if parts.count == 1 { return ArchKeyCatalog.rootAttnLeaves.contains(first) }
        guard ["self_attn", "cross_attn", "attention", "attn", "encoder_attn", "self_attention", "attn1", "attn2", "audio_attn1", "audio_attn2"].contains(first) else { return false }
        if parts.count >= 3 && parts[1] == "indexer" { return ArchKeyCatalog.indexerLeaves.contains(parts[2]) }
        if parts.count == 3 && parts[1] == "to_out" && parts[2] == "0" { return true }
        if parts.count == 4 && parts[1] == "norm" && ["query_norm", "key_norm"].contains(parts[2]) && parts[3] == "scale" { return true }
        return parts.count == 2 && ArchKeyCatalog.attnLeaves.contains(parts[1])
    }

    private func isRecognizedRecurrenceSubpath(_ sub: String) -> Bool {
        let parts = sub.split(separator: ".").map(String.init)
        guard let first = parts.first, ["linear_attn", "mixer", "mamba", "ssm", "conv", "rda"].contains(first) else { return false }
        return parts.last.map { ArchKeyCatalog.recurrenceLeaves.contains($0) } ?? false
    }

    private func isRecognizedMoESubpath(_ sub: String) -> Bool {
        let parts = sub.split(separator: ".").map(String.init)
        let hasContainer = !ArchKeyCatalog.moeContainers.isDisjoint(with: parts)
            || (parts.contains("gate") && !parts.contains("gate_proj"))
            || (parts.contains("feed_forward") && !ArchKeyCatalog.ergoMoEOnlyLeaves.isDisjoint(with: parts))
        guard hasContainer, let last = parts.last else { return false }
        return ArchKeyCatalog.moeLeaves.contains(last)
    }

    private func isRecognizedMLPSubpath(_ sub: String) -> Bool {
        guard !isRecognizedMoESubpath(sub) else { return false }
        let parts = sub.split(separator: ".").map(String.init)
        guard let root = parts.first else { return false }
        if parts.count == 1 { return ArchKeyCatalog.standardTwoLayerLeaves.contains(root) }
        let isSeqMLP = parts.count == 2 && ["0", "2"].contains(parts[1])
        return ["mlp", "feed_forward", "ffn", "gating"].contains(root) && (isSeqMLP || (parts.last.map { ArchKeyCatalog.denseMLPLeaves.contains($0) } ?? false))
    }
}

extension ArchitectureIntrospector {
    func detectMLPInLayer(entries: [IndexedLayerEntry], context: LayerInferenceContext) -> DetectedLayerMLP? {
        guard !hasMoEMarkers(in: entries) else { return nil }
        let mlpEntries = entries.filter { isRecognizedMLPSubpath($0.subpath.lowercased()) }
        guard !mlpEntries.isEmpty else { return nil }
        let leaves = Set(mlpEntries.compactMap { $0.subpath.lowercased().split(separator: ".").last.map(String.init) })
        if leaves.contains("0") && leaves.contains("2") {
            return detectSequentialMLP(mlpEntries, context: context)
        }
        return detectNamedMLP(mlpEntries, leaves: leaves, entries: entries, context: context)
    }

    private func detectNamedMLP(
        _ mlpEntries: [IndexedLayerEntry],
        leaves: Set<String>,
        entries: [IndexedLayerEntry],
        context: LayerInferenceContext
    ) -> DetectedLayerMLP {
        let isStandard = (!leaves.isDisjoint(with: ArchKeyCatalog.standardTwoLayerLeaves) && leaves.isDisjoint(with: ["gate_proj", "w1", "gate_up_proj"]))
            || (leaves.contains("up") && leaves.contains("down"))
        let layout: MLPProjectionLayout = isStandard ? .twoLayerStandard : (leaves.contains("gate_up_proj") ? .fusedGateUpDown : (leaves.contains("w1") && leaves.contains("w3") ? .w1w2w3 : .splitGateUpDown))
        let act = IntrospectorConfigReader.string(forKeys: ["hidden_act", "hidden_activation"], in: context.config)?.lowercased() ?? ""
        let gemmaNorms = entries.contains { $0.subpath.lowercased().hasPrefix("pre_feedforward_layernorm") }
        let variant: MLPVariant = isStandard ? .standard : ((act.contains("gelu") || act.contains("geglu") || gemmaNorms) ? .geglu : .swiglu)
        let interKeys: Set<String> = ["gate_proj", "up_proj", "up", "w1", "w3", "c_fc", "fc1", "mlp_in", "ffn_in", "linear_fc1", "dense_h_to_4h", "linear_in"]
        let interEntry = mlpEntries.first { $0.subpath.lowercased().split(separator: ".").last.map { interKeys.contains(String($0)) } ?? false }
        let interDim = interEntry.flatMap { inferLinearShape($0, quant: context.quant, byBase: context.tensorMapByBase)?.out }
        return DetectedLayerMLP(variant: variant, layout: layout, intermediateSize: interDim, hasBias: mlpEntries.contains { $0.leafName == "bias" })
    }

    private func hasMoEMarkers(in entries: [IndexedLayerEntry]) -> Bool {
        entries.contains {
            isRecognizedMoESubpath($0.subpath.lowercased())
                || ($0.subpath.lowercased().hasPrefix("feed_forward.") && $0.descriptor.shape.count >= 3)
        }
    }

    func detectMoEInLayer(entries: [IndexedLayerEntry], context: LayerInferenceContext) -> DetectedLayerMoE? {
        let isFeedForwardMoE = hasMoEMarkers(in: entries)
        let moeEntries = entries.filter {
            let sub = $0.subpath.lowercased()
            return isRecognizedMoESubpath(sub) || (isFeedForwardMoE && sub.hasPrefix("feed_forward."))
        }
        guard !moeEntries.isEmpty else { return nil }
        let indexed = moeIndexedStats(moeEntries, context: context)
        let packed = moePackedStats(moeEntries)
        let numExperts = max(moeRouterCount(moeEntries, context: context), indexed.count, packed.count, context.config?.numExperts ?? 0)
        guard numExperts > 0 || packed.hasSwitch || packed.hasPacked3D || indexed.count > 0 else { return nil }
        let sharedTokens: Set<String> = ["shared_expert", "shared_experts", "shared_mlp", "shared_up_proj", "shared_down_proj", "shared_expert_output_norm"]
        let biasTokens: Set<String> = ["e_score_correction_bias", "expert_bias", "router_bias", "per_expert_scale", "scale"]
        let hasShared = moeEntries.contains { !sharedTokens.isDisjoint(with: $0.subpath.lowercased().split(separator: ".").map(String.init)) }
        let hasGate = moeEntries.contains { $0.subpath.lowercased().contains("shared_expert_gate") }
        let hasBias = moeEntries.contains { biasTokens.contains($0.subpath.lowercased().split(separator: ".").last.map(String.init) ?? "") }
        let layout: MoEExpertLayout = indexed.count > 0 ? .indexedExperts : (packed.hasPacked3D ? .packed3DExperts : .switchMLP)
        let sharedCount = hasShared ? (IntrospectorConfigReader.int(forKeys: ["n_shared_experts"], in: context.config) ?? 1) : 0
        return DetectedLayerMoE(
            routingKind: hasShared ? .sparsePlusShared : .sparse, expertLayout: layout,
            numExperts: max(1, numExperts), numSharedExperts: sharedCount,
            moeIntermediateSize: indexed.inter ?? packed.inter, hasSharedExpertGate: hasGate, hasRouterCorrectionBias: hasBias
        )
    }

    private func moeIndexedStats(_ entries: [IndexedLayerEntry], context: LayerInferenceContext) -> (count: Int, inter: Int?) {
        var (maxIdx, inter): (Int, Int?) = (-1, nil)
        for entry in entries {
            let parts = entry.subpath.lowercased().split(separator: ".").map(String.init)
            guard let expIdx = parts.firstIndex(of: "experts"), expIdx + 1 < parts.count, let idx = Int(parts[expIdx + 1]) else { continue }
            maxIdx = max(maxIdx, idx)
            if inter == nil, parts.last == "gate_proj" || parts.last == "w1" {
                inter = inferLinearShape(entry, quant: context.quant, byBase: context.tensorMapByBase)?.out
            }
        }
        return (maxIdx >= 0 ? maxIdx + 1 : 0, inter)
    }

    private func moePackedStats(_ entries: [IndexedLayerEntry]) -> (count: Int, inter: Int?, hasSwitch: Bool, hasPacked3D: Bool) {
        var (count, inter, hasSwitch, hasPacked): (Int, Int?, Bool, Bool) = (0, nil, false, false)
        for entry in entries {
            let parts = entry.subpath.lowercased().split(separator: ".").map(String.init)
            let shape = entry.descriptor.shape
            if parts.contains("switch_mlp") || parts.contains("switch_glu") {
                hasSwitch = true
                if shape.count >= 3 { count = max(count, shape[0]) }
                if inter == nil, shape.count >= 3, parts.last == "gate_proj" || parts.last == "fc1" { inter = shape[1] }
            } else if parts.contains("experts"), parts.last == "gate_up_proj" || parts.last == "down_proj" {
                hasPacked = true
                if shape.count >= 3 { count = max(count, shape[0]) }
                if inter == nil, shape.count >= 3, parts.last == "down_proj" { inter = shape[2] }
            } else if parts.contains("feed_forward"), shape.count >= 3, parts.last == "up_proj" || parts.last == "down_proj" {
                hasPacked = true
                count = max(count, shape[0])
                if inter == nil, parts.last == "up_proj", entry.descriptor.dtype.uppercased() == "U8" { inter = shape[1] }
                else if inter == nil, parts.last == "down_proj", entry.descriptor.dtype.uppercased() != "U8" { inter = shape[1] }
            }
        }
        return (count, inter, hasSwitch, hasPacked)
    }

    private func moeRouterCount(_ entries: [IndexedLayerEntry], context: LayerInferenceContext) -> Int {
        var best = 0
        for entry in entries {
            let parts = entry.subpath.lowercased().split(separator: ".").map(String.init)
            guard !parts.contains("experts"), let last = parts.last else { continue }
            if last == "gate_kernel", entry.descriptor.shape.count == 2 {
                best = max(best, entry.descriptor.shape[1])
            } else if last == "router_bias", let dim = entry.descriptor.shape.first {
                best = max(best, dim)
            } else if ["gate", "router", "proj", "layer"].contains(last) {
                if let out = inferLinearShape(entry, quant: context.quant, byBase: context.tensorMapByBase)?.out { best = max(best, out) }
                else if entry.descriptor.shape.count >= 2 { best = max(best, entry.descriptor.shape[0]) }
            }
        }
        return best
    }
}

extension ArchitectureIntrospector {
    func detectAttentionInLayer(entries: [IndexedLayerEntry], context: LayerInferenceContext) -> DetectedLayerAttention? {
        let attnEntries = entries.filter { isRecognizedAttentionSubpath($0.subpath.lowercased()) }
        guard !attnEntries.isEmpty else { return nil }
        let byLeaf = Dictionary(grouping: attnEntries) { $0.subpath.lowercased().split(separator: ".").last.map(String.init) ?? "" }
        if byLeaf["kv_a_proj_with_mqa"] != nil || byLeaf["kv_b_proj"] != nil {
            return detectMLAInLayer(byLeaf: byLeaf, entries: attnEntries, context: context)
        }
        let fusedKeys: Set<String> = ["qkv", "qkv_proj", "wqkv", "c_attn", "query_key_value", "in_proj", "in_proj_weight", "self_qkv", "a_qkv", "c_qkv", "to_qkv"]
        if let fused = attnEntries.first(where: { fusedKeys.contains($0.subpath.lowercased().split(separator: ".").last.map(String.init) ?? "") }) {
            return detectFusedAttention(fused: fused, byLeaf: byLeaf, entries: attnEntries, context: context)
        }
        guard firstEntry(in: byLeaf, keys: ["q_proj", "wq", "linear_q", "cross_q", "to_q", "to_query"]) != nil else { return nil }
        return detectSplitAttention(byLeaf: byLeaf, entries: attnEntries, context: context)
    }

    private func detectMLAInLayer(
        byLeaf: [String: [IndexedLayerEntry]], entries: [IndexedLayerEntry], context: LayerInferenceContext
    ) -> DetectedLayerAttention {
        let kvAOut = byLeaf["kv_a_proj_with_mqa"]?.first.flatMap { inferLinearShape($0, quant: context.quant, byBase: context.tensorMapByBase)?.out }
        let kvLora = byLeaf["kv_a_layernorm"]?.first?.descriptor.shape.first
            ?? IntrospectorConfigReader.int(forKeys: ["kv_lora_rank"], in: context.config)
        let qLora = byLeaf["q_a_layernorm"]?.first?.descriptor.shape.first
            ?? byLeaf["q_a_proj"]?.first.flatMap { inferLinearShape($0, quant: context.quant, byBase: context.tensorMapByBase)?.out }
            ?? IntrospectorConfigReader.int(forKeys: ["q_lora_rank"], in: context.config)
        let ropeDim = (kvAOut != nil && kvLora != nil) ? max(0, kvAOut! - kvLora!) : IntrospectorConfigReader.int(forKeys: ["qk_rope_head_dim"], in: context.config)
        let oIn = firstEntry(in: byLeaf, keys: ["o_proj", "dense"]).flatMap { inferLinearShape($0, quant: context.quant, byBase: context.tensorMapByBase)?.in }
        let nHeads = IntrospectorConfigReader.int(forKeys: ["num_attention_heads"], in: context.config) ?? max(1, context.dModel / 128)
        let vHead = IntrospectorConfigReader.int(forKeys: ["v_head_dim"], in: context.config) ?? oIn.map { max(1, $0 / nHeads) }
        let nopeDim = IntrospectorConfigReader.int(forKeys: ["qk_nope_head_dim"], in: context.config)
        let mla = MLADimensions(
            kvLoraRank: kvLora, qLoraRank: qLora, qkNopeHeadDim: nopeDim, qkRopeHeadDim: ropeDim,
            vHeadDim: vHead, hasIndexer: entries.contains { $0.subpath.lowercased().contains("indexer") }
        )
        let qkNorm = QKNormSpec(hasQNorm: qLora != nil, hasKNorm: kvLora != nil, hasVNorm: false, normKind: .rmsNorm)
        return DetectedLayerAttention(
            variant: .mla, layout: .latentMLA, nHeads: nHeads, nKV: 1, headDim: vHead ?? ((nopeDim ?? 64) + (ropeDim ?? 64)),
            hasOutputGate: byLeaf["g_proj"] != nil, hasBias: entries.contains { $0.leafName == "bias" },
            qkNorm: qkNorm, mlaDims: mla, isKVShared: false, isCrossAttention: false
        )
    }

    private func detectFusedAttention(
        fused: IndexedLayerEntry, byLeaf: [String: [IndexedLayerEntry]], entries: [IndexedLayerEntry], context: LayerInferenceContext
    ) -> DetectedLayerAttention {
        let shape = inferLinearShape(fused, quant: context.quant, byBase: context.tensorMapByBase)
        let rawOut = shape?.out ?? 0
        let totalOut = (rawOut == context.dModel && (shape?.in ?? 0) > context.dModel) ? (shape?.in ?? rawOut) : rawOut
        let oEntry = firstEntry(in: byLeaf, keys: ["out_proj", "self_out", "c_proj", "o_proj", "wo", "proj", "a_proj", "to_out"])
        let oIn = oEntry.flatMap { inferLinearShape($0, quant: context.quant, byBase: context.tensorMapByBase)?.in }
        let cfgH = IntrospectorConfigReader.int(forKeys: ["num_attention_heads", "num_heads", "n_head", "n_heads"], in: context.config)
        let cfgKV = IntrospectorConfigReader.int(forKeys: ["num_key_value_heads", "n_kv_heads"], in: context.config)
        let qWidth = oIn ?? (cfgH != nil && cfgKV != nil ? (totalOut * cfgH!) / max(1, cfgH! + 2 * cfgKV!) : totalOut / 3)
        let kvWidth = max(0, totalOut - qWidth) / 2
        let headDim = IntrospectorConfigReader.int(forKeys: ["head_dim"], in: context.config)
            ?? cfgH.map { max(1, qWidth / $0) } ?? inferStandardHeadDim(qOut: qWidth, kOut: max(1, kvWidth))
        let nHeads = cfgH ?? max(1, qWidth / max(1, headDim))
        let nKV = cfgKV ?? (kvWidth > 0 ? max(1, kvWidth / max(1, headDim)) : nHeads)
        let variant: AttentionVariant = nKV == 1 && nHeads > 1 ? .mqa : (nKV < nHeads ? .gqa : .mha)
        return DetectedLayerAttention(
            variant: variant, layout: .fusedQKV, nHeads: nHeads, nKV: nKV, headDim: headDim,
            hasOutputGate: false, hasBias: entries.contains { $0.leafName == "bias" },
            qkNorm: extractQKNorm(byLeaf: byLeaf, entries: entries), mlaDims: nil, isKVShared: false,
            isCrossAttention: byLeaf["cross_q"] != nil && byLeaf["cross_kv"] != nil
        )
    }

    private func detectSplitAttention(
        byLeaf: [String: [IndexedLayerEntry]], entries: [IndexedLayerEntry], context: LayerInferenceContext
    ) -> DetectedLayerAttention {
        let qEntry = firstEntry(in: byLeaf, keys: ["q_proj", "wq", "linear_q", "cross_q", "to_q", "to_query"])
        let kEntry = firstEntry(in: byLeaf, keys: ["k_proj", "wk", "linear_k", "to_k", "to_key"])
        let vEntry = firstEntry(in: byLeaf, keys: ["v_proj", "wv", "linear_v", "to_v", "to_value"])
        let oEntry = firstEntry(in: byLeaf, keys: ["o_proj", "out_proj", "wo", "dense", "linear_out", "0", "to_out", "out_layer"])
        let isCross = entries.contains { $0.subpath.lowercased().hasPrefix("encoder_attn.") || $0.subpath.lowercased() == "cross_q" }
        let isKVShared = kEntry == nil && vEntry == nil && !isCross
        let qOut = qEntry.flatMap { inferLinearShape($0, quant: context.quant, byBase: context.tensorMapByBase)?.out }
        let kOut = kEntry.flatMap { inferLinearShape($0, quant: context.quant, byBase: context.tensorMapByBase)?.out }
        let oIn = oEntry.flatMap { inferLinearShape($0, quant: context.quant, byBase: context.tensorMapByBase)?.in }
        let gatedQ = oIn != nil && qOut != nil && qOut == 2 * oIn!
        let effQOut = gatedQ ? qOut! / 2 : qOut
        let headDim = resolveSplitHeadDim(byLeaf: byLeaf, effQOut: effQOut, kOut: kOut, context: context)
        let cfgH = IntrospectorConfigReader.int(forKeys: ["num_attention_heads", "num_heads", "n_head", "heads"], in: context.config)
        let cfgKV = IntrospectorConfigReader.int(forKeys: ["num_key_value_heads"], in: context.config)
        let nHeads = effQOut.map { max(1, $0 / max(1, headDim)) } ?? cfgH ?? max(1, context.dModel / max(1, headDim))
        let nKV = isKVShared ? 0 : (kOut.map { max(1, $0 / max(1, headDim)) } ?? cfgKV ?? nHeads)
        let variant = resolveAttentionVariant(isKVShared: isKVShared, isCross: isCross, nHeads: nHeads, nKV: nKV)
        let layout: AttentionProjectionLayout = isKVShared ? .kvSharedQueryOnly : (isCross ? .crossAttention : .splitQKV)
        return DetectedLayerAttention(
            variant: variant, layout: layout, nHeads: nHeads, nKV: nKV, headDim: headDim,
            hasOutputGate: gatedQ || byLeaf["g_proj"] != nil, hasBias: entries.contains { $0.leafName == "bias" },
            qkNorm: extractQKNorm(byLeaf: byLeaf), mlaDims: nil, isKVShared: isKVShared, isCrossAttention: isCross
        )
    }

    private func resolveSplitHeadDim(byLeaf: [String: [IndexedLayerEntry]], effQOut: Int?, kOut: Int?, context: LayerInferenceContext) -> Int {
        if let normDim = firstEntry(in: byLeaf, keys: ["q_norm", "q_layernorm", "k_norm", "k_layernorm", "norm_q", "norm_k", "query_norm", "key_norm"])?.descriptor.shape.first {
            return normDim
        }
        if let cfgHD = IntrospectorConfigReader.int(forKeys: ["head_dim"], in: context.config) { return cfgHD }
        if let cfgH = IntrospectorConfigReader.int(forKeys: ["num_attention_heads", "num_heads", "n_head", "heads"], in: context.config),
           let effQOut, cfgH > 0 { return max(1, effQOut / cfgH) }
        let q = effQOut ?? context.dModel
        let k = kOut ?? q
        if let rotary = context.rotaryDimHint, q % rotary == 0, k % rotary == 0 { return rotary }
        return inferStandardHeadDim(qOut: q, kOut: k)
    }

    private func resolveAttentionVariant(isKVShared: Bool, isCross: Bool, nHeads: Int, nKV: Int) -> AttentionVariant {
        if isKVShared { return .kvShared }
        if isCross { return .crossAttention }
        if nKV == 1 && nHeads > 1 { return .mqa }
        return nKV < nHeads ? .gqa : .mha
    }

    private func firstEntry(in byLeaf: [String: [IndexedLayerEntry]], keys: [String]) -> IndexedLayerEntry? {
        for key in keys {
            if let list = byLeaf[key] {
                return list.first(where: { $0.leafName == "weight" || $0.leafName == "qweight" }) ?? list.first
            }
        }
        return nil
    }

    private func extractQKNorm(byLeaf: [String: [IndexedLayerEntry]], entries: [IndexedLayerEntry] = []) -> QKNormSpec {
        let hasQ = firstEntry(in: byLeaf, keys: ["q_norm", "q_layernorm", "norm_query", "norm_q", "query_norm"]) != nil
            || entries.contains { $0.subpath.lowercased().contains("norm.query_norm") }
        let hasK = firstEntry(in: byLeaf, keys: ["k_norm", "k_layernorm", "norm_key", "norm_k", "key_norm"]) != nil
            || entries.contains { $0.subpath.lowercased().contains("norm.key_norm") }
        return QKNormSpec(hasQNorm: hasQ, hasKNorm: hasK, hasVNorm: byLeaf["v_norm"] != nil, normKind: (hasQ || hasK) ? .rmsNorm : nil)
    }

    private func inferStandardHeadDim(qOut: Int, kOut: Int) -> Int {
        let candidates = [128, 64, 256, 96, 80, 512, 32, 16, 8, 4]
        if kOut < qOut {
            for cand in candidates where qOut % cand == 0 && kOut % cand == 0 && kOut / cand >= 2 { return cand }
        }
        for cand in candidates where qOut % cand == 0 && kOut % cand == 0 { return cand }
        return max(1, min(qOut, kOut))
    }
}

extension ArchitectureIntrospector {
    func detectRecurrenceInLayer(entries: [IndexedLayerEntry], context: LayerInferenceContext) -> DetectedLayerRecurrence? {
        let recEntries = entries.filter { isRecognizedRecurrenceSubpath($0.subpath.lowercased()) }
        guard !recEntries.isEmpty else { return nil }
        let leaves = Set(recEntries.compactMap { $0.subpath.lowercased().split(separator: ".").last.map(String.init) })
        var sigs: Set<RecurrenceSignal> = []
        if !leaves.isDisjoint(with: ["a_log", "a_log_bias"]) { sigs.insert(.aLog) }
        if !leaves.isDisjoint(with: ["dt_proj", "x_proj"]) { sigs.insert(.dtProj) }
        if leaves.contains("dt_bias") { sigs.insert(.dtBias) }
        if !leaves.isDisjoint(with: ["conv1d", "q_conv1d", "k_conv1d", "v_conv1d"]) || recEntries.contains(where: { $0.subpath.lowercased().hasSuffix(".conv") }) { sigs.insert(.conv1d) }
        if sigs.contains(.aLog) || !leaves.isDisjoint(with: ["a_proj", "in_proj_a", "f_a_proj", "f_proj"]) { sigs.insert(.decay) }
        if !leaves.isDisjoint(with: ["b_proj", "in_proj_b", "in_proj_ba"]) { sigs.insert(.beta) }
        if leaves.contains("d") { sigs.insert(.skipD) }
        if !leaves.isDisjoint(with: ["mimo_x", "mimo_z", "mimo_o", "b_norm", "c_norm"]) { sigs.insert(.mimo) }
        let flags = RecurrenceSignalFlags(activeSignals: sigs)
        return DetectedLayerRecurrence(
            kind: inferRecurrenceKind(leaves: leaves, entries: recEntries, signals: flags),
            dimensions: extractRecurrenceDimensions(entries: recEntries, context: context), signals: flags
        )
    }

    private func inferRecurrenceKind(leaves: Set<String>, entries: [IndexedLayerEntry], signals: RecurrenceSignalFlags) -> RecurrenceKind {
        if signals.hasMIMO { return .mamba3 }
        if !leaves.isDisjoint(with: ["f_a_proj", "f_b_proj", "f_proj", "g_a_proj", "g_b_proj", "a_log_bias"]) { return .kda }
        if !leaves.isDisjoint(with: ["in_proj_qkv", "in_proj_qkvz", "in_proj_b", "in_proj_a", "in_proj_ba", "w_proj", "a_proj"]) { return .gatedDeltaNet }
        if signals.hasDtProj { return .ssm }
        if entries.contains(where: { $0.subpath.lowercased().hasPrefix("conv.") }) && !signals.hasALog { return .shortConv }
        return .mamba2
    }

    private func extractRecurrenceDimensions(entries: [IndexedLayerEntry], context: LayerInferenceContext) -> RecurrenceDimensions {
        let aLogDim = entries.first { ["a_log", "a_log_bias", "dt_bias"].contains($0.subpath.lowercased().split(separator: ".").last.map(String.init) ?? "") }?.descriptor.shape.first
        let oNormDim = entries.first { ["o_norm", "norm"].contains($0.subpath.lowercased().split(separator: ".").last.map(String.init) ?? "") }?.descriptor.shape.first
        let bNormDim = entries.first { ["b_norm", "b_layernorm"].contains($0.subpath.lowercased().split(separator: ".").last.map(String.init) ?? "") }?.descriptor.shape.first
        let convShape = entries.first { ["conv1d", "q_conv1d", "conv"].contains($0.subpath.lowercased().split(separator: ".").last.map(String.init) ?? "") }?.descriptor.shape
        let convK: Int? = convShape.flatMap { s in s.count >= 3 ? (s[1] == 1 ? s[2] : s[1]) : (s.count == 2 ? s[1] : nil) }
        return RecurrenceDimensions(
            numKeyHeads: IntrospectorConfigReader.int(forKeys: ["linear_num_key_heads", "n_groups"], in: context.config),
            numValueHeads: IntrospectorConfigReader.int(forKeys: ["linear_num_value_heads", "num_heads"], in: context.config) ?? aLogDim,
            keyHeadDim: IntrospectorConfigReader.int(forKeys: ["linear_key_head_dim"], in: context.config) ?? oNormDim,
            valueHeadDim: IntrospectorConfigReader.int(forKeys: ["linear_value_head_dim", "head_dim"], in: context.config) ?? oNormDim,
            stateSize: IntrospectorConfigReader.int(forKeys: ["ssm_state_size", "state_size"], in: context.config) ?? bNormDim,
            convKernelSize: IntrospectorConfigReader.int(forKeys: ["linear_conv_kernel_dim", "conv_kernel"], in: context.config) ?? convK
        )
    }

    func aggregateAttention(results: [LayerInspectionResult], buckets: PartitionedBuckets, config: ConfigSnapshot?, dModel: Int) -> AttentionSpec? {
        let attnLayers = results.filter { $0.attention != nil }
        guard let first = attnLayers.compactMap(\.attention).first else { return nil }
        let owning = attnLayers.compactMap(\.attention).filter { !$0.isKVShared }
        let primary = owning.first(where: { $0.variant == .mla }) ?? owning.first ?? first
        let headDims = Set(owning.map(\.headDim)).sorted()
        let baseHeadDim = headDims.first ?? primary.headDim
        let globalHeadDim = headDims.count > 1 ? headDims.last : IntrospectorConfigReader.int(forKeys: ["global_head_dim"], in: config)
        let attnIndices = attnLayers.map(\.layerIndex)
        let sliding = detectSlidingWindowPattern(results: attnLayers, attnIndices: attnIndices, headDims: headDims, config: config)
        let posEnc = detectPositionalEncoding(buckets: buckets, headDim: globalHeadDim ?? baseHeadDim, nHeads: primary.nHeads, hasAttention: true, config: config)
        let qkNorm = QKNormSpec(
            hasQNorm: attnLayers.contains { $0.attention?.qkNorm.hasQNorm == true },
            hasKNorm: attnLayers.contains { $0.attention?.qkNorm.hasKNorm == true },
            hasVNorm: attnLayers.contains { $0.attention?.qkNorm.hasVNorm == true }, normKind: primary.qkNorm.normKind
        )
        let geom = AttentionGeometry(dModel: dModel, nHeads: primary.nHeads, nKV: primary.nKV, headDim: baseHeadDim, globalHeadDim: globalHeadDim)
        let feats = AttentionFeatures(
            hasOutputGate: attnLayers.contains { $0.attention?.hasOutputGate == true },
            hasAttentionBias: attnLayers.contains { $0.attention?.hasBias == true },
            qkNorm: qkNorm, slidingWindow: sliding, positionalEncoding: posEnc, mlaDims: primary.mlaDims
        )
        return AttentionSpec(variant: primary.variant, projectionLayout: primary.layout, geometry: geom, features: feats, layerIndices: attnIndices)
    }

    func detectSlidingWindowPattern(results: [LayerInspectionResult], attnIndices: [Int], headDims: [Int], config: ConfigSnapshot?) -> SlidingWindowPattern? {
        let windowSize = IntrospectorConfigReader.int(forKeys: ["sliding_window", "local_attention_window"], in: config)
        let stride = IntrospectorConfigReader.int(forKeys: ["sliding_window_pattern", "global_attention_every_n_layers"], in: config)
        let layerTypes = IntrospectorConfigReader.stringArray(forKey: "layer_types", in: config) ?? []
        if layerTypes.contains("sliding_attention") {
            let sliding = attnIndices.filter { $0 < layerTypes.count && layerTypes[$0] == "sliding_attention" }
            let global = attnIndices.filter { $0 < layerTypes.count && layerTypes[$0] != "sliding_attention" }
            return SlidingWindowPattern(windowSize: windowSize, stridePattern: stride, globalLayerIndices: global, slidingLayerIndices: sliding, isInterleaved: !sliding.isEmpty && !global.isEmpty)
        }
        if headDims.count > 1, let small = headDims.first, let large = headDims.last {
            let sliding = results.filter { $0.attention?.headDim == small && $0.attention?.isKVShared == false }.map(\.layerIndex)
            let global = results.filter { $0.attention?.headDim == large || $0.attention?.isKVShared == true }.map(\.layerIndex)
            return SlidingWindowPattern(windowSize: windowSize, stridePattern: stride ?? global.first.map { $0 + 1 }, globalLayerIndices: global, slidingLayerIndices: sliding, isInterleaved: !sliding.isEmpty && !global.isEmpty)
        }
        if let stride, stride > 1 {
            let global = attnIndices.filter { ($0 + 1).isMultiple(of: stride) }
            let sliding = attnIndices.filter { !($0 + 1).isMultiple(of: stride) }
            return SlidingWindowPattern(windowSize: windowSize, stridePattern: stride, globalLayerIndices: global, slidingLayerIndices: sliding, isInterleaved: !sliding.isEmpty && !global.isEmpty)
        }
        return windowSize.map { SlidingWindowPattern(windowSize: $0, stridePattern: nil, globalLayerIndices: [], slidingLayerIndices: attnIndices, isInterleaved: false) }
    }

    func detectPositionalEncoding(buckets: PartitionedBuckets, headDim: Int, nHeads: Int, hasAttention: Bool, config: ConfigSnapshot?) -> PositionalEncodingSpec {
        let isAlibiConfig = IntrospectorConfigReader.bool(forKeys: ["alibi", "use_alibi"], in: config) == true
            || IntrospectorConfigReader.string(forKeys: ["position_embedding_type"], in: config)?.lowercased() == "alibi"
        if isAlibiConfig || buckets.topLevelEntries.contains(where: { $0.basePath.lowercased().hasPrefix("alibi") }) {
            return PositionalEncodingSpec(kind: .alibi, alibiSlopeCount: nHeads)
        }
        if !hasAttention { return PositionalEncodingSpec(kind: .none) }
        return resolveRopeEncoding(buckets: buckets, headDim: headDim, config: config)
    }

    private func resolveRopeEncoding(buckets: PartitionedBuckets, headDim: Int, config: ConfigSnapshot?) -> PositionalEncodingSpec {
        let ropeObj = IntrospectorConfigReader.object(forKey: "rope_parameters", in: config) ?? IntrospectorConfigReader.object(forKey: "rope_scaling", in: config)
        let fullObj = ropeObj?["full_attention"]?.objectValue ?? ropeObj
        let ropeType = (fullObj?["rope_type"]?.stringValue ?? fullObj?["type"]?.stringValue ?? "").lowercased()
        let theta = fullObj?["rope_theta"]?.doubleValue ?? IntrospectorConfigReader.double(forKeys: ["rope_theta"], in: config)
        let partial = resolvePartialRotaryFactor(fullObj: fullObj, buckets: buckets, headDim: headDim, config: config)
        if let mrope = (fullObj?["mrope_section"] ?? config?.rawFields["mrope_section"])?.arrayValue?.compactMap(\.intValue), !mrope.isEmpty {
            return PositionalEncodingSpec(kind: .mrope, ropeTheta: theta, partialRotaryFactor: partial, mropeSection: mrope)
        }
        if ropeType.contains("yarn") { return PositionalEncodingSpec(kind: .yarn, ropeTheta: theta, partialRotaryFactor: partial, yarnFactor: fullObj?["factor"]?.doubleValue) }
        if ropeType == "proportional" || IntrospectorConfigReader.double(forKeys: ["global_partial_rotary_factor"], in: config) != nil {
            return PositionalEncodingSpec(kind: .proportionalRope, ropeTheta: theta, partialRotaryFactor: partial)
        }
        let hasLearnedPos = buckets.topLevelEntries.contains { ["wpe", "position_embeddings"].contains($0.basePath.lowercased()) }
        let hasInvFreq = buckets.ignoredBuffers.contains { $0.normalizedPath.contains("inv_freq") || $0.normalizedPath.contains("freqs_cis") }
        return hasLearnedPos && !hasInvFreq && theta == nil
            ? PositionalEncodingSpec(kind: .learned)
            : PositionalEncodingSpec(kind: .rope, ropeTheta: theta, partialRotaryFactor: partial ?? 1.0)
    }

    private func resolvePartialRotaryFactor(
        fullObj: [String: TopologyConfigValue]?, buckets: PartitionedBuckets, headDim: Int, config: ConfigSnapshot?
    ) -> Double? {
        if let explicit = fullObj?["partial_rotary_factor"]?.doubleValue { return explicit }
        if let cfg = IntrospectorConfigReader.double(forKeys: ["global_partial_rotary_factor", "partial_rotary_factor"], in: config) { return cfg }
        guard headDim > 0, let inv = buckets.ignoredBuffers.first(where: { $0.normalizedPath.contains("inv_freq") }),
              let dim = inv.shape.first, dim * 2 < headDim else { return nil }
        return Double(dim * 2) / Double(headDim)
    }
}

extension ArchitectureIntrospector {
    func detectMultimodalTowers(
        buckets: PartitionedBuckets, layerResults: [LayerInspectionResult], dModel: Int, config: ConfigSnapshot?
    ) -> (towers: [MultimodalTowerSpec], unmapped: [String]) {
        let outcomes = [
            detectMediaTower(entries: buckets.visionTensors, modality: .vision, recognizedLeaves: ArchKeyCatalog.visionLeaves),
            detectMediaTower(entries: buckets.audioTensors, modality: .audio, recognizedLeaves: ArchKeyCatalog.audioLeaves),
            detectVideoDiTTower(topEntries: buckets.videoDiTTopTensors, layerResults: layerResults, config: config),
            detectDuplexSpeechTower(entries: buckets.duplexSpeechTensors, layerResults: layerResults),
            detectSpeculativeDraftTower(entries: buckets.draftHeadTensors, dModel: dModel),
        ]
        var towers: [MultimodalTowerSpec] = []
        var unmapped: [String] = []
        for outcome in outcomes {
            if let tower = outcome.tower { towers.append(tower) }
            unmapped.append(contentsOf: outcome.unmapped)
        }
        return (towers, unmapped)
    }

    private func detectMediaTower(
        entries: [IndexedLayerEntry], modality: TowerModality, recognizedLeaves: Set<String>
    ) -> (tower: MultimodalTowerSpec?, unmapped: [String]) {
        guard !entries.isEmpty else { return (nil, []) }
        var layerIndices: Set<Int> = []
        var (hiddenSize, patchSize, hasProjector): (Int?, Int?, Bool) = (nil, nil, false)
        var unmapped: [String] = []
        let projectorTokens: Set<String> = ["merger", "mm_projector", "multi_modal_projector", "audio_projector", "connector", "deepstack_merger_list", "projector"]
        for entry in entries {
            let parts = entry.basePath.split(separator: ".").map { $0.lowercased() }
            if !projectorTokens.isDisjoint(with: parts) { hasProjector = true }
            if let idx = parts.enumerated().first(where: { $0.offset + 1 < parts.count && ["blocks", "layers"].contains($0.element) }).flatMap({ Int(parts[$0.offset + 1]) }) {
                layerIndices.insert(idx)
            }
            if hiddenSize == nil, entry.descriptor.shape.count == 1, let last = parts.last,
               ["norm", "norm1", "ln_post", "post_layernorm", "layer_norm1", "ln_in"].contains(last)
                || (last == "layer_norm" && !parts.contains("deepstack_mergers") && !parts.contains("connector")) {
                hiddenSize = entry.descriptor.shape[0]
            }
            if modality == .vision, parts.contains("patch_embed"), entry.descriptor.shape.count >= 4 { patchSize = entry.descriptor.shape.last }
            if !recognizedLeaves.contains(leafToken(of: parts)) { unmapped.append(entry.descriptor.name) }
        }
        let prefix = entries.first?.basePath.split(separator: ".").first.map(String.init) ?? modality.rawValue
        let tower = MultimodalTowerSpec(modality: modality, prefix: prefix, layerCount: layerIndices.count, hiddenSize: hiddenSize, hasProjector: hasProjector, details: modality == .vision ? .vision(patchSize: patchSize) : .none)
        return (tower, unmapped)
    }

    private func detectVideoDiTTower(topEntries: [IndexedLayerEntry], layerResults: [LayerInspectionResult], config: ConfigSnapshot?) -> (tower: MultimodalTowerSpec?, unmapped: [String]) {
        let hasAdaLN = layerResults.contains { $0.hasAdaLN }, hasCross = layerResults.contains { $0.hasVideoCrossAttention }
        guard !topEntries.isEmpty || hasAdaLN || hasCross else { return (nil, []) }
        let unmapped = topEntries.filter { !isRecognizedVideoDiTTopEntry($0.basePath) }.map(\.descriptor.name)
        let roots = Set(topEntries.compactMap { $0.basePath.split(separator: ".").first.map { $0.lowercased() } })
        let hasAudio = mediaDiTVectorHasAudio(roots: roots, topEntries: topEntries)
        let hasTemporal = mediaDiTVectorHasTemporal(roots: roots)
        let latentCh = IntrospectorConfigReader.int(forKeys: ["latent_channels", "in_channels", "video_channels"], in: config)
        let caps = VideoDiTModalCapabilities(hasAdaLN: hasAdaLN, hasCrossAttention: hasCross, hasAudioTrack: hasAudio, hasTemporalMix: hasTemporal, latentChannels: latentCh)
        let hidden = topEntries.first { $0.basePath.lowercased() == "final_norm" }?.descriptor.shape.first
        return (MultimodalTowerSpec(modality: .videoDiT, prefix: "blocks", layerCount: layerResults.count, hiddenSize: hidden, hasProjector: roots.contains("cond_in") || roots.contains("llm_cond_proj"), details: .videoDiT(caps)), unmapped)
    }

    private func detectDuplexSpeechTower(entries: [IndexedLayerEntry], layerResults: [LayerInspectionResult]) -> (tower: MultimodalTowerSpec?, unmapped: [String]) {
        guard !entries.isEmpty else { return (nil, []) }
        if entries.contains(where: {
            let low = $0.basePath.lowercased()
            return low.hasPrefix("temporal_decoder.") || low.hasPrefix("depth_decoder.") || low.hasPrefix("codec.")
                || low.hasPrefix("depthformer/") || low.hasPrefix("soundstream/")
        }) {
            return detectMagentaDuplexTower(entries: entries, layerResults: layerResults)
        }
        let validRoots: Set<String> = ["text_emb", "emb", "text_linear", "out_norm", "depformer", "mimi"]
        let mimiValid: Set<String> = ["encoder", "decoder", "encoder_transformer", "decoder_transformer", "downsample", "upsample", "quantizer", "conv", "convtr", "layers", "in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "codebook", "embed", "embed_sum", "cluster_usage", "embedding_sum", "output_proj", "input_proj", "layer_scale", "norm", "norm1", "norm2", "linear1", "linear2", "self_attn", "mlp"]
        let depValid: Set<String> = ["depformer_in", "depformer_text_emb", "depformer_emb", "layers", "steps", "linears", "out_norm", "self_attn", "mlp", "input_layernorm", "post_attention_layernorm", "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_weight", "in_proj_bias", "gate_proj", "up_proj", "down_proj", "linear_in", "linear_out"]
        var (embIdxMax, hasDep, hasMimi) = (-1, false, false)
        var unmapped: [String] = []
        for entry in entries {
            let parts = entry.basePath.split(separator: ".").map { $0.lowercased() }
            let first = parts.first ?? ""
            guard validRoots.contains(first) else { unmapped.append(entry.descriptor.name); continue }
            let targetLeaf = leafToken(of: parts)
            if first == "emb", parts.count >= 2, let idx = Int(parts[1]) { embIdxMax = max(embIdxMax, idx) }
            if first == "depformer" { hasDep = true; if !depValid.contains(targetLeaf) { unmapped.append(entry.descriptor.name) } }
            else if first == "mimi" { hasMimi = true; if !mimiValid.contains(targetLeaf) { unmapped.append(entry.descriptor.name) } }
        }
        let caps = DuplexSpeechCapabilities(numAudioCodebooks: embIdxMax >= 0 ? embIdxMax + 1 : 0, hasDepthTransformer: hasDep, hasAudioCodec: hasMimi)
        return (MultimodalTowerSpec(modality: .duplexSpeech, prefix: "moshi", layerCount: layerResults.count, hiddenSize: nil, hasProjector: hasDep, details: .duplexSpeech(caps)), unmapped)
    }

    private func detectSpeculativeDraftTower(entries: [IndexedLayerEntry], dModel: Int) -> (tower: MultimodalTowerSpec?, unmapped: [String]) {
        guard !entries.isEmpty else { return (nil, []) }
        let draftDirect: Set<String> = ["fc_fuse", "fc", "pre_fc_norm_embedding", "pre_fc_norm_hidden", "embed_tokens", "lm_head", "draft_head", "spec_head", "norm", "gate_proj", "up_proj", "down_proj", "eh_proj", "enorm", "hnorm", "post_norm"]
        var (draftLayers, tapCount, hasEmb, hasHead, isEagle, isSpecTr): (Set<Int>, Int?, Bool, Bool, Bool, Bool) = ([], nil, false, false, false, false)
        var unmapped: [String] = []
        for entry in entries {
            let parts = entry.basePath.split(separator: ".").map { $0.lowercased() }
            if parts.contains("fc_fuse") { isEagle = true }
            if parts.contains("spec_head") { isSpecTr = true }
            if parts.contains("embed_tokens") { hasEmb = true }
            if parts.contains("lm_head") || parts.contains("draft_head") || parts.contains("spec_head") { hasHead = true }
            if (parts.first == "fc_fuse" || parts.last == "fc"), dModel > 0, let inW = entry.descriptor.shape.dropFirst().first, inW >= dModel { tapCount = inW / dModel }
            if let lIdx = parts.firstIndex(of: "layers"), lIdx + 1 < parts.count, let idx = Int(parts[lIdx + 1]) {
                draftLayers.insert(idx)
                let sub = parts.dropFirst(lIdx + 2).joined(separator: ".")
                if isRecognizedAttentionSubpath(sub) || isRecognizedMLPSubpath(sub) || isRecognizedMoESubpath(sub)
                    || ArchKeyCatalog.layerNormNames.contains(sub) || draftDirect.contains(leafToken(of: parts)) { continue }
            } else if draftDirect.contains(leafToken(of: parts)) { continue }
            unmapped.append(entry.descriptor.name)
        }
        let kind: SpeculativeDraftKind = isSpecTr ? .specTr : (isEagle ? .eagle3 : .mtp)
        let caps = SpeculativeDraftCapabilities(kind: kind, tapLayerCount: tapCount, draftLayerCount: max(1, draftLayers.count), hasDedicatedEmbeddings: hasEmb, hasDedicatedHead: hasHead)
        let prefix = entries.first?.basePath.split(separator: ".").first.map(String.init) ?? "draft"
        return (MultimodalTowerSpec(modality: .speculativeDraftHead, prefix: prefix, layerCount: draftLayers.count, hiddenSize: dModel > 0 ? dModel : nil, hasProjector: tapCount != nil, details: .speculativeDraft(caps)), unmapped)
    }

    private func leafToken(of parts: [String]) -> String {
        guard let last = parts.last else { return "" }
        return Int(last) != nil ? (parts.dropLast().last ?? last) : last
    }
}
