import Foundation

public enum Wave19FamilyKind: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case gigachat35Omni = "gigachat3_5_omni", gigachat35 = "gigachat3_5"
    case deepseekV4 = "deepseek_v4", deepseekV41 = "deepseek_v41"
}

public struct Wave19AttentionSignals: Sendable, Equatable, Codable, Hashable {
    public let hasDSAIndexer: Bool
    public let hasMQA512: Bool
    public let hasOLoRA: Bool
    public let oLoraRank: Int?

    public init(hasDSAIndexer: Bool = false, hasMQA512: Bool = false, hasOLoRA: Bool = false, oLoraRank: Int? = nil) {
        (self.hasDSAIndexer, self.hasMQA512, self.hasOLoRA, self.oLoraRank) = (hasDSAIndexer, hasMQA512, hasOLoRA, oLoraRank)
    }
}

public struct Wave19RoutingAndResidualSignals: Sendable, Equatable, Codable, Hashable {
    public let hasSinkhornHyperConnections: Bool
    public let hasHashRouter: Bool
    public let hasRoutedExperts: Bool
    public let hasMTPHead: Bool

    public init(
        hasSinkhornHyperConnections: Bool = false, hasHashRouter: Bool = false,
        hasRoutedExperts: Bool = false, hasMTPHead: Bool = false
    ) {
        (self.hasSinkhornHyperConnections, self.hasHashRouter) = (hasSinkhornHyperConnections, hasHashRouter)
        (self.hasRoutedExperts, self.hasMTPHead) = (hasRoutedExperts, hasMTPHead)
    }
}

public struct Wave19ArchitectureHints: Sendable, Equatable, Codable, Hashable {
    public let family: Wave19FamilyKind?
    public let hasInternViTVisionTower: Bool
    public let hasAudioTower: Bool
    public let attention: Wave19AttentionSignals
    public let routingAndResidual: Wave19RoutingAndResidualSignals
    public let diagnostics: [String]

    public init(
        family: Wave19FamilyKind? = nil, hasInternViTVisionTower: Bool = false, hasAudioTower: Bool = false,
        attention: Wave19AttentionSignals = Wave19AttentionSignals(),
        routingAndResidual: Wave19RoutingAndResidualSignals = Wave19RoutingAndResidualSignals(),
        diagnostics: [String] = []
    ) {
        (self.family, self.hasInternViTVisionTower, self.hasAudioTower) = (family, hasInternViTVisionTower, hasAudioTower)
        (self.attention, self.routingAndResidual, self.diagnostics) = (attention, routingAndResidual, diagnostics)
    }

    public var hasDSAIndexer: Bool { attention.hasDSAIndexer }
    public var hasMQA512: Bool { attention.hasMQA512 }
    public var hasOLoRA: Bool { attention.hasOLoRA }
    public var oLoraRank: Int? { attention.oLoraRank }
    public var hasSinkhornHyperConnections: Bool { routingAndResidual.hasSinkhornHyperConnections }
    public var hasHashRouter: Bool { routingAndResidual.hasHashRouter }
    public var hasRoutedExperts: Bool { routingAndResidual.hasRoutedExperts }
    public var hasMTPHead: Bool { routingAndResidual.hasMTPHead }
}

private enum Wave19Catalog {
    static let visionProjectorRoots: Set<String> = ["vision_projector", "vision_connector", "vision_adapter"]
    static let audioExtraRoots: Set<String> = ["audio_projector", "modality_adapter", "audio_adapter", "speech_projector"]
    static let internViTVisionLeaves: Set<String> = ArchKeyCatalog.visionLeaves.union([
        "patch_embedding", "patch_embeddings", "position_embedding", "position_embeddings", "q_norm", "k_norm", "q_layernorm", "k_layernorm",
        "ls1", "ls2", "layer_scale", "layer_scale1", "layer_scale2", "gamma1", "gamma2", "mlp1", "vision_projector", "vision_connector",
        "vision_adapter", "projector", "proj", "encoder", "embeddings", "act", "linear", "linear1", "linear2", "norm_layer", "weight", "bias",
    ])
    static let audioTowerLeaves: Set<String> = ArchKeyCatalog.audioLeaves.union([
        "out", "proj", "projector", "audio_projector", "modality_adapter", "audio_adapter", "speech_projector", "q_norm", "k_norm",
        "q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "input_layernorm", "post_attention_layernorm", "gate_proj", "up_proj", "down_proj",
        "linear1", "linear2", "linear_1", "linear_2", "positional_embedding", "pos_emb", "rel_pos", "conv_in", "conv_out", "norm_in", "mlp", "layers", "blocks", "encoder",
    ])
    static let indexerLeaves: Set<String> = ArchKeyCatalog.indexerLeaves.union([
        "wq_a", "wk_b", "weight_proj", "q_norm", "index_q_proj", "index_k_proj", "index_proj", "q_a_proj", "q_a_layernorm", "q_b_proj",
        "k_a_proj", "k_b_proj", "q_proj", "k_proj", "norm", "layernorm", "scale", "scale_proj", "gate", "proj", "k_cache_norm", "hadamard",
    ])
    static let attnLeaves: Set<String> = ArchKeyCatalog.attnLeaves.union(["o_a_proj", "o_b_proj", "o_a_layernorm", "o_norm"])
    static let hcRoots: Set<String> = ["attn_hc", "mlp_hc", "mhc", "mhc_attn", "mhc_mlp", "attn_hyper_connection", "mlp_hyper_connection", "self_attn_raon_mhc", "mlp_raon_mhc", "hyper_connection"]
    static let hcLeaves: Set<String> = [
        "alpha_pre", "alpha_post", "alpha_res", "alpha", "b_pre", "b_post", "b_res", "bias_pre", "bias_post", "bias_res", "bias",
        "h_pre", "h_post", "h_res", "h_pre_proj", "h_post_proj", "h_res_proj", "res", "hc_norm", "pre_norm", "post_norm", "res_norm",
        "phi_weight", "phi_proj", "phi", "norm", "proj", "weight", "sinkhorn", "scale", "gate", "linear", "down", "up", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight",
    ]
    static let moeContainers: Set<String> = ArchKeyCatalog.moeContainers.union(["routed_experts", "hash_router", "moe", "block_sparse_moe"])
    static let moeLeaves: Set<String> = ArchKeyCatalog.moeLeaves.union(["hash_router", "buckets", "hash_keys", "hash_proj", "table", "seed", "seeds", "lookup", "bias", "norm", "weight", "scales"])
    static let hashRouterLeaves: Set<String> = ["hash_router", "weight", "bias", "proj", "gate", "buckets", "hash_keys", "hash_proj", "table", "seed", "seeds", "lookup", "e_score_correction_bias", "scale", "scales", "norm"]
    static let mtpDirectLeaves: Set<String> = [
        "fc_fuse", "fc", "pre_fc_norm_embedding", "pre_fc_norm_hidden", "embed_tokens", "lm_head", "draft_head", "spec_head",
        "norm", "gate_proj", "up_proj", "down_proj", "eh_proj", "enorm", "hnorm", "post_norm", "shared_head", "head", "fc_norm", "final_layernorm",
    ]
    static let familyByName: [String: Wave19FamilyKind] = [
        "gigachat3_5_omni": .gigachat35Omni, "gigachat-3.5-omni": .gigachat35Omni, "gigachat3_5": .gigachat35, "gigachat-3.5": .gigachat35,
        "deepseek_v4": .deepseekV4, "deepseek-v4": .deepseekV4, "deepseek_v41": .deepseekV41, "deepseek-v4.1": .deepseekV41,
    ]
    static func resolveFamily(_ modelType: String?) -> Wave19FamilyKind? {
        modelType.flatMap { familyByName[$0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()] }
    }
}

private struct Wave19ScanState: Sendable {
    var totalParameterCount = 0
    var tensorMapByBase: [String: [TensorDescriptor]] = [:]
    var ignoredBuffers: [TensorDescriptor] = []
    var visionEntries: [IndexedLayerEntry] = [], audioEntries: [IndexedLayerEntry] = []
    var mtpEntries: [IndexedLayerEntry] = [], topLevelHCEntries: [IndexedLayerEntry] = []
    var layerEntries: [Int: [IndexedLayerEntry]] = [:]
    var attnLayers: Set<Int> = [], hcLayers: Set<Int> = [], moeLayers: Set<Int> = []
    var hasInternViT = false, hasAudioTower = false, hasDSAIndexer = false, hasOLoRA = false, hasQLoRA = false, hasMLA = false
    var hasHashRouter = false, hasRoutedExperts = false, hasHCPrefix = false, hasMTPHead = false, hasWave19CoreMarker = false
    var anyWave19Present: Bool { hasWave19CoreMarker || hasInternViT || hasAudioTower || hasOLoRA || hasHashRouter || hasRoutedExperts || hasHCPrefix }
}

private struct Wave19MoEStats {
    var indexedMax = -1
    var packedCount = 0, routerCount = 0
    var inter: Int?
    var hasShared = false, hasGate = false, hasBias = false, hasSwitch = false
}

private struct Wave19MQAContext {
    let byLeaf: [String: [IndexedLayerEntry]]
    let qOut: Int?, kOut: Int?, vOut: Int?, oIn: Int?
    let dModel: Int
    let attnIndices: [Int]
    let oLoraRank: Int?
}

private struct Wave19MediaSpec {
    let modality: TowerModality
    let defaultPrefix: String
    let projKeys: Set<String>
    let normKeys: Set<String>
}

extension ArchitectureIntrospector {
    func refineWave19Spec(_ base: InferredModelSpec, topology: CheckpointTopology, config: ConfigSnapshot?) -> InferredModelSpec {
        let state = scanWave19State(topology: topology)
        let cfgFamily = Wave19Catalog.resolveFamily(config?.modelType)
        guard cfgFamily != nil || state.anyWave19Present else { return base }
        let recognizedNames = Set(base.unmappedTensors.filter { isRecognizedWave19TensorName($0, topology: topology) })
        let remaining = base.unmappedTensors.filter { !recognizedNames.contains($0) }
        let dModel = base.dimensions.dModel > 0 ? base.dimensions.dModel : inferWave19DModel(state: state, quant: topology.quantization)
        let attnResult = resolveWave19Attention(base: base.attention, state: state, config: config, quant: topology.quantization, dModel: dModel)
        let moe = resolveWave19MoE(base: base.moe, state: state, config: config, quant: topology.quantization)
        let towers = resolveWave19Towers(base: base.multimodalTowers, state: state, dModel: dModel)
        let schedule = resolveWave19Schedule(base: base.layerSchedule, state: state, attention: attnResult.spec)
        let hints = buildWave19Hints(cfgFamily: cfgFamily, state: state, attention: attnResult.spec, mqa512: attnResult.isMQA512, oLoraRank: attnResult.oLoraRank)
        let dims = ModelDimensionsSpec(vocabSize: base.dimensions.vocabSize, dModel: dModel, numLayers: max(base.dimensions.numLayers, state.layerEntries.count), intermediateSize: base.dimensions.intermediateSize ?? moe?.moeIntermediateSize, limits: base.dimensions.limits)
        let emb = EmbeddingsAndHeadSpec(
            hasTokenEmbeddings: base.embeddingsAndHead.hasTokenEmbeddings, hasLMHead: base.embeddingsAndHead.hasLMHead,
            hasFinalNorm: base.embeddingsAndHead.hasFinalNorm, finalNormKind: base.embeddingsAndHead.finalNormKind,
            hasPerLayerEmbeddings: base.embeddingsAndHead.hasPerLayerEmbeddings,
            hasHyperConnectionMixer: base.embeddingsAndHead.hasHyperConnectionMixer || !state.topLevelHCEntries.isEmpty
        )
        let components = ArchitectureComponents(attention: attnResult.spec, recurrence: base.recurrence, mlp: base.mlp, moe: moe, layerSchedule: schedule, multimodalTowers: towers)
        let outcome = buildWave19Outcome(base: base.outcome, remainingUnmapped: remaining, totalParamCount: state.totalParameterCount, hasStructure: !schedule.isEmpty || !towers.isEmpty, hints: hints)
        return InferredModelSpec(backbone: ArchitectureBackbone(dimensions: dims, embeddingsAndHead: emb, norms: base.norms), components: components, quantization: topology.quantization, outcome: outcome)
    }

    private func scanWave19State(topology: CheckpointTopology) -> Wave19ScanState {
        var state = Wave19ScanState()
        for tensor in topology.allTensors {
            let quantStripped = stripQuantSuffix(tensor.normalizedPath)
            let stripped = stripLeafSuffix(quantStripped)
            state.tensorMapByBase[stripped.base, default: []].append(tensor)
            let parts = quantStripped.split(separator: ".").map { $0.lowercased() }
            if isWave19IgnoredBuffer(parts: parts, base: quantStripped) { state.ignoredBuffers.append(tensor); continue }
            state.totalParameterCount += 1
            let baseParts = stripped.base.split(separator: ".").map { $0.lowercased() }
            let entry = IndexedLayerEntry(descriptor: tensor, basePath: stripped.base, leafName: stripped.leaf, subpath: stripped.base)
            recordWave19Entry(entry, parts: parts, baseParts: baseParts, into: &state)
        }
        return state
    }

    private func recordWave19Entry(_ entry: IndexedLayerEntry, parts: [String], baseParts: [String], into state: inout Wave19ScanState) {
        if recordWave19NonLayerEntry(entry, parts: parts, baseParts: baseParts, into: &state) { return }
        if let (idx, subParts) = extractWave19LayerParts(baseParts: baseParts) {
            let subEntry = IndexedLayerEntry(descriptor: entry.descriptor, basePath: entry.basePath, leafName: entry.leafName, subpath: subParts.joined(separator: "."))
            state.layerEntries[idx, default: []].append(subEntry)
            recordWave19AttentionLayer(idx: idx, subParts: subParts, into: &state)
            recordWave19RoutingAndResidualLayer(idx: idx, subParts: subParts, into: &state)
            return
        }
        if let first = baseParts.first, isWave19TopHCToken(first) {
            state.topLevelHCEntries.append(entry)
            if first.hasPrefix("hc_") || first.hasPrefix("mhc") { state.hasHCPrefix = true }
        }
    }

    private func recordWave19NonLayerEntry(_ entry: IndexedLayerEntry, parts: [String], baseParts: [String], into state: inout Wave19ScanState) -> Bool {
        if !Self.draftTokens.isDisjoint(with: parts) || parts.first == "fc_fuse" {
            state.mtpEntries.append(entry)
            state.hasMTPHead = state.hasMTPHead || parts.contains("mtp")
            if ["eh_proj", "enorm", "hnorm", "shared_head"].contains(where: baseParts.contains) { state.hasWave19CoreMarker = true }
            return true
        }
        if isWave19VisionPath(parts: parts, baseParts: baseParts) {
            state.visionEntries.append(entry)
            if parts.contains("vision_model") || baseParts.first == "mlp1" || !Wave19Catalog.visionProjectorRoots.isDisjoint(with: parts) { state.hasInternViT = true }
            return true
        }
        if isWave19AudioPath(parts: parts, baseParts: baseParts) {
            state.audioEntries.append(entry)
            if parts.contains("audio_tower") || !Wave19Catalog.audioExtraRoots.isDisjoint(with: parts) { state.hasAudioTower = true }
            return true
        }
        return false
    }

    private func recordWave19AttentionLayer(idx: Int, subParts: [String], into state: inout Wave19ScanState) {
        guard let first = subParts.first else { return }
        if first == "indexer" { state.hasDSAIndexer = true; state.hasWave19CoreMarker = true; state.attnLayers.insert(idx); return }
        guard ["self_attn", "attention", "attn"].contains(first) else { return }
        state.attnLayers.insert(idx)
        state.hasDSAIndexer = state.hasDSAIndexer || (subParts.count >= 2 && subParts[1] == "indexer")
        state.hasOLoRA = state.hasOLoRA || subParts.contains("o_a_proj") || subParts.contains("o_b_proj")
        state.hasQLoRA = state.hasQLoRA || subParts.contains("q_a_proj") || subParts.contains("q_b_proj")
        state.hasMLA = state.hasMLA || subParts.contains("kv_a_proj_with_mqa") || subParts.contains("kv_b_proj")
    }

    private func recordWave19RoutingAndResidualLayer(idx: Int, subParts: [String], into state: inout Wave19ScanState) {
        guard let first = subParts.first else { return }
        if first.hasPrefix("hc_") || Wave19Catalog.hcRoots.contains(first) {
            state.hcLayers.insert(idx)
            if first.hasPrefix("hc_") || first.hasPrefix("mhc") { state.hasHCPrefix = true }
        }
        if subParts.contains("hash_router") { state.hasHashRouter = true; state.moeLayers.insert(idx) }
        if subParts.contains("routed_experts") { state.hasRoutedExperts = true; state.moeLayers.insert(idx) }
        if !ArchKeyCatalog.moeContainers.isDisjoint(with: subParts) { state.moeLayers.insert(idx) }
    }
}

extension ArchitectureIntrospector {
    private func isRecognizedWave19TensorName(_ name: String, topology: CheckpointTopology) -> Bool {
        guard let desc = topology.allTensors.first(where: { $0.name == name }) else { return false }
        let quantStripped = stripQuantSuffix(desc.normalizedPath)
        let stripped = stripLeafSuffix(quantStripped)
        let parts = quantStripped.split(separator: ".").map { $0.lowercased() }
        let baseParts = stripped.base.split(separator: ".").map { $0.lowercased() }
        if isWave19IgnoredBuffer(parts: parts, base: quantStripped) { return true }
        if !Self.draftTokens.isDisjoint(with: parts) || parts.first == "fc_fuse" { return isRecognizedWave19MTP(baseParts: baseParts) }
        if isWave19VisionPath(parts: parts, baseParts: baseParts) { return Wave19Catalog.internViTVisionLeaves.contains(wave19LeafToken(of: baseParts)) }
        if isWave19AudioPath(parts: parts, baseParts: baseParts) { return Wave19Catalog.audioTowerLeaves.contains(wave19LeafToken(of: baseParts)) }
        if let (_, subParts) = extractWave19LayerParts(baseParts: baseParts) { return isRecognizedWave19LayerSubpath(subParts) }
        if let first = baseParts.first, isWave19TopHCToken(first) { return baseParts.count == 1 || Wave19Catalog.hcLeaves.contains(wave19LeafToken(of: baseParts)) }
        return false
    }

    private func isRecognizedWave19MTP(baseParts: [String]) -> Bool {
        if let lIdx = baseParts.firstIndex(of: "layers"), lIdx + 1 < baseParts.count, Int(baseParts[lIdx + 1]) != nil {
            let subParts = Array(baseParts.dropFirst(lIdx + 2))
            return isRecognizedWave19LayerSubpath(subParts) || ArchKeyCatalog.layerNormNames.contains(subParts.joined(separator: "."))
                || ArchKeyCatalog.denseMLPLeaves.contains(wave19LeafToken(of: subParts))
                || Wave19Catalog.mtpDirectLeaves.contains(wave19LeafToken(of: subParts))
        }
        return Wave19Catalog.mtpDirectLeaves.contains(wave19LeafToken(of: baseParts))
    }

    private func isRecognizedWave19LayerSubpath(_ subParts: [String]) -> Bool {
        guard let first = subParts.first else { return false }
        let leaf = wave19LeafToken(of: subParts)
        if first == "indexer" || (subParts.count >= 3 && ["self_attn", "attention", "attn", "encoder_attn"].contains(first) && subParts[1] == "indexer") {
            return Wave19Catalog.indexerLeaves.contains(leaf)
        }
        if ["self_attn", "attention", "attn"].contains(first), subParts.count == 2 { return Wave19Catalog.attnLeaves.contains(subParts[1]) }
        if first.hasPrefix("hc_") || Wave19Catalog.hcRoots.contains(first) { return subParts.count == 1 || Wave19Catalog.hcLeaves.contains(leaf) }
        if !Wave19Catalog.moeContainers.isDisjoint(with: subParts) {
            return (subParts.contains("hash_router") && Wave19Catalog.hashRouterLeaves.contains(leaf)) || Wave19Catalog.moeLeaves.contains(leaf)
        }
        if ["mlp", "feed_forward", "ffn", "gating"].contains(first) { return ArchKeyCatalog.denseMLPLeaves.contains(leaf) }
        return ArchKeyCatalog.layerNormNames.contains(subParts.joined(separator: "."))
    }
}

extension ArchitectureIntrospector {
    private func resolveWave19Attention(
        base: AttentionSpec?, state: Wave19ScanState, config: ConfigSnapshot?, quant: QuantizationMetadataHint, dModel: Int
    ) -> (spec: AttentionSpec?, isMQA512: Bool, oLoraRank: Int?) {
        let oLoraRank = inferWave19OLoRARank(state: state, config: config, quant: quant)
        if let base, base.variant == .mla || state.hasMLA { return (refreshMLAIndexer(base: base, hasIndexer: state.hasDSAIndexer), false, oLoraRank) }
        let attnIndices = state.attnLayers.sorted()
        guard let firstIdx = firstWave19AttentionLayerIndex(attnIndices: attnIndices, state: state),
              let entries = state.layerEntries[firstIdx] else { return (base, false, oLoraRank) }
        let byLeaf = groupAttentionEntriesByLeaf(entries)
        let qOut = inferWave19LinearDim(byLeaf: byLeaf, keys: ["q_b_proj", "q_proj", "wq"], useOut: true, quant: quant, byBase: state.tensorMapByBase)
        let kOut = inferWave19LinearDim(byLeaf: byLeaf, keys: ["k_proj", "wk"], useOut: true, quant: quant, byBase: state.tensorMapByBase)
        let vOut = inferWave19LinearDim(byLeaf: byLeaf, keys: ["v_proj", "wv"], useOut: true, quant: quant, byBase: state.tensorMapByBase)
        let oIn = inferWave19LinearDim(byLeaf: byLeaf, keys: ["o_a_proj", "o_proj", "out_proj"], useOut: false, quant: quant, byBase: state.tensorMapByBase)
        let family = Wave19Catalog.resolveFamily(config?.modelType)
        let isSingle512 = (kOut == 512 || vOut == 512) && ((qOut ?? oIn ?? 0) > 512)
        let shouldOverride = base == nil || state.hasOLoRA || state.hasQLoRA || isSingle512 || family == .deepseekV4 || family == .deepseekV41
        guard shouldOverride, (qOut ?? oIn ?? kOut) != nil else { return (base, isSingle512, oLoraRank) }
        let ctx = Wave19MQAContext(byLeaf: byLeaf, qOut: qOut, kOut: kOut, vOut: vOut, oIn: oIn, dModel: dModel, attnIndices: attnIndices, oLoraRank: oLoraRank)
        return buildWave19MQASpec(base: base, ctx: ctx, state: state, config: config)
    }

    private func refreshMLAIndexer(base: AttentionSpec, hasIndexer: Bool) -> AttentionSpec {
        guard hasIndexer, let mla = base.mlaDims, !mla.hasIndexer else { return base }
        let updatedMLA = MLADimensions(kvLoraRank: mla.kvLoraRank, qLoraRank: mla.qLoraRank, qkNopeHeadDim: mla.qkNopeHeadDim, qkRopeHeadDim: mla.qkRopeHeadDim, vHeadDim: mla.vHeadDim, hasIndexer: true)
        let feats = AttentionFeatures(hasOutputGate: base.hasOutputGate, hasAttentionBias: base.hasAttentionBias, qkNorm: base.qkNorm, slidingWindow: base.slidingWindow, positionalEncoding: base.positionalEncoding, mlaDims: updatedMLA)
        return AttentionSpec(variant: base.variant, projectionLayout: base.projectionLayout, geometry: base.geometry, features: feats, layerIndices: base.layerIndices)
    }

    private func buildWave19MQASpec(
        base: AttentionSpec?, ctx: Wave19MQAContext, state: Wave19ScanState, config: ConfigSnapshot?
    ) -> (spec: AttentionSpec?, isMQA512: Bool, oLoraRank: Int?) {
        let geom = resolveWave19MQAGeometry(base: base, ctx: ctx, config: config)
        let gatedQ = ctx.oIn != nil && ctx.qOut != nil && ctx.qOut == 2 * ctx.oIn!
        let variant: AttentionVariant = geom.nKV == 1 && geom.nHeads > 1 ? .mqa : (geom.nKV < geom.nHeads ? .gqa : .mha)
        let feats = AttentionFeatures(
            hasOutputGate: (base?.hasOutputGate == true) || gatedQ || ctx.byLeaf["g_proj"] != nil,
            hasAttentionBias: (base?.hasAttentionBias == true) || ctx.byLeaf.values.joined().contains { $0.leafName == "bias" },
            qkNorm: extractWave19QKNorm(byLeaf: ctx.byLeaf), slidingWindow: base?.slidingWindow,
            positionalEncoding: base?.positionalEncoding ?? resolveWave19PositionalEncoding(state: state, config: config), mlaDims: nil
        )
        let spec = AttentionSpec(variant: variant, projectionLayout: .splitQKV, geometry: geom, features: feats, layerIndices: ctx.attnIndices)
        return (spec, variant == .mqa && (geom.headDim == 512 || ctx.kOut == 512 || ctx.vOut == 512), ctx.oLoraRank)
    }

    private func resolveWave19MQAGeometry(base: AttentionSpec?, ctx: Wave19MQAContext, config: ConfigSnapshot?) -> AttentionGeometry {
        let cfgH = IntrospectorConfigReader.int(forKeys: ["num_attention_heads", "num_heads", "n_head"], in: config)
        let cfgKV = IntrospectorConfigReader.int(forKeys: ["num_key_value_heads"], in: config)
        let cfgHD = IntrospectorConfigReader.int(forKeys: ["head_dim", "v_head_dim"], in: config)
        let normDim = ["k_norm", "k_layernorm", "q_norm"].compactMap { ctx.byLeaf[$0]?.first?.descriptor.shape.first }.first
        let gatedQ = ctx.oIn != nil && ctx.qOut != nil && ctx.qOut == 2 * ctx.oIn!
        let effQ = gatedQ ? ctx.qOut! / 2 : (ctx.qOut ?? ctx.oIn)
        let isSingle512 = (ctx.vOut == 512 || ctx.kOut == 512) && (effQ ?? 0) > 512
        let headDim: Int = (cfgKV == 1 || isSingle512)
            ? (cfgHD ?? ctx.vOut ?? ctx.kOut ?? normDim ?? 512)
            : (cfgHD ?? normDim ?? ctx.vOut ?? ctx.kOut ?? base?.headDim ?? 128)
        let nKV: Int = (cfgKV == 1 || isSingle512) ? 1 : (cfgKV ?? ctx.kOut.map { max(1, $0 / max(1, headDim)) } ?? base?.nKV ?? 1)
        let nHeads = cfgH ?? effQ.map { max(1, $0 / max(1, headDim)) } ?? base?.nHeads ?? max(1, ctx.dModel / max(1, headDim))
        return AttentionGeometry(dModel: ctx.dModel, nHeads: nHeads, nKV: nKV, headDim: headDim, globalHeadDim: base?.globalHeadDim)
    }

    private func groupAttentionEntriesByLeaf(_ entries: [IndexedLayerEntry]) -> [String: [IndexedLayerEntry]] {
        let attnEntries = entries.filter { ["self_attn", "attention", "attn", "indexer"].contains($0.subpath.lowercased().split(separator: ".").first.map(String.init) ?? "") }
        return Dictionary(grouping: attnEntries) { $0.subpath.lowercased().split(separator: ".").last.map(String.init) ?? "" }
    }

    private func inferWave19LinearDim(byLeaf: [String: [IndexedLayerEntry]], keys: [String], useOut: Bool, quant: QuantizationMetadataHint, byBase: [String: [TensorDescriptor]]) -> Int? {
        for key in keys {
            guard let entry = byLeaf[key]?.first, let shape = inferLinearShape(entry, quant: quant, byBase: byBase) else { continue }
            return useOut ? shape.out : shape.in
        }
        return nil
    }

    private func extractWave19QKNorm(byLeaf: [String: [IndexedLayerEntry]]) -> QKNormSpec {
        let hasQ = byLeaf["q_norm"] != nil || byLeaf["q_layernorm"] != nil || byLeaf["norm_query"] != nil
        let hasK = byLeaf["k_norm"] != nil || byLeaf["k_layernorm"] != nil || byLeaf["norm_key"] != nil
        return QKNormSpec(hasQNorm: hasQ, hasKNorm: hasK, hasVNorm: byLeaf["v_norm"] != nil, normKind: (hasQ || hasK) ? .rmsNorm : nil)
    }

    private func firstWave19AttentionLayerIndex(attnIndices: [Int], state: Wave19ScanState) -> Int? {
        attnIndices.first { idx in (state.layerEntries[idx] ?? []).contains { ["q_proj", "q_b_proj", "k_proj", "o_a_proj"].contains($0.subpath.lowercased().split(separator: ".").last.map(String.init) ?? "") } } ?? attnIndices.first
    }
}

extension ArchitectureIntrospector {
    private func resolveWave19MoE(base: MoESpec?, state: Wave19ScanState, config: ConfigSnapshot?, quant: QuantizationMetadataHint) -> MoESpec? {
        guard state.hasHashRouter || state.hasRoutedExperts else { return base }
        let moeIndices = state.moeLayers.sorted()
        var stats = Wave19MoEStats()
        for idx in moeIndices {
            for entry in state.layerEntries[idx] ?? [] {
                let parts = entry.subpath.lowercased().split(separator: ".").map(String.init)
                guard !Wave19Catalog.moeContainers.isDisjoint(with: parts) else { continue }
                updateWave19MoEFlags(parts: parts, stats: &stats)
                updateWave19MoECounts(entry, parts: parts, quant: quant, byBase: state.tensorMapByBase, stats: &stats)
            }
        }
        let indexedCount = stats.indexedMax >= 0 ? stats.indexedMax + 1 : 0
        let cfgExperts = IntrospectorConfigReader.int(forKeys: ["n_routed_experts", "num_local_experts", "num_experts"], in: config) ?? 0
        let numExperts = max(1, max(indexedCount, stats.packedCount, cfgExperts, base?.numExperts ?? 0, stats.routerCount))
        let layout: MoEExpertLayout = indexedCount > 0 ? .indexedExperts : (stats.hasSwitch ? .switchMLP : .packed3DExperts)
        let sharedCount = stats.hasShared ? (IntrospectorConfigReader.int(forKeys: ["n_shared_experts"], in: config) ?? 1) : (base?.numSharedExperts ?? 0)
        let details = MoERoutingDetails(
            numExperts: numExperts, numExpertsPerToken: base?.numExpertsPerToken ?? IntrospectorConfigReader.int(forKeys: ["num_experts_per_tok", "top_k_experts"], in: config),
            numSharedExperts: sharedCount, moeIntermediateSize: stats.inter ?? base?.moeIntermediateSize ?? IntrospectorConfigReader.int(forKeys: ["moe_intermediate_size"], in: config),
            hasSharedExpertGate: stats.hasGate || (base?.hasSharedExpertGate == true), hasRouterCorrectionBias: stats.hasBias || (base?.hasRouterCorrectionBias == true)
        )
        return MoESpec(routingKind: sharedCount > 0 ? .sparsePlusShared : .sparse, expertLayout: layout, details: details, layerIndices: moeIndices)
    }

    private func updateWave19MoEFlags(parts: [String], stats: inout Wave19MoEStats) {
        if ["shared_expert", "shared_experts", "shared_mlp"].contains(where: parts.contains) { stats.hasShared = true }
        if parts.contains("shared_expert_gate") { stats.hasGate = true }
        if ["e_score_correction_bias", "expert_bias", "per_expert_scale"].contains(parts.last ?? "") { stats.hasBias = true }
        if parts.contains("switch_mlp") || parts.contains("switch_glu") { stats.hasSwitch = true }
    }

    private func updateWave19MoECounts(_ entry: IndexedLayerEntry, parts: [String], quant: QuantizationMetadataHint, byBase: [String: [TensorDescriptor]], stats: inout Wave19MoEStats) {
        if let expPos = parts.firstIndex(where: { $0 == "routed_experts" || $0 == "experts" }), expPos + 1 < parts.count, let eIdx = Int(parts[expPos + 1]) {
            stats.indexedMax = max(stats.indexedMax, eIdx)
            if stats.inter == nil, parts.last == "gate_proj" || parts.last == "w1" { stats.inter = inferLinearShape(entry, quant: quant, byBase: byBase)?.out }
            return
        }
        let shape = entry.descriptor.shape
        if ["routed_experts", "experts", "switch_mlp", "switch_glu"].contains(where: parts.contains), shape.count >= 3 {
            stats.packedCount = max(stats.packedCount, shape[0])
            if stats.inter == nil, ["gate_proj", "fc1", "w1"].contains(parts.last ?? "") { stats.inter = shape[1] }
            if stats.inter == nil, ["down_proj", "w2"].contains(parts.last ?? "") { stats.inter = shape[2] }
            return
        }
        if ["hash_router", "gate", "router"].contains(where: parts.contains), let out = inferLinearShape(entry, quant: quant, byBase: byBase)?.out ?? (shape.count >= 2 ? shape[0] : nil) {
            stats.routerCount = max(stats.routerCount, out)
        }
    }

    private func resolveWave19Towers(base: [MultimodalTowerSpec], state: Wave19ScanState, dModel: Int) -> [MultimodalTowerSpec] {
        var towers = base.filter { existing in
            switch existing.modality {
            case .vision: state.visionEntries.isEmpty
            case .audio: state.audioEntries.isEmpty
            case .speculativeDraftHead: state.mtpEntries.isEmpty
            case .videoDiT, .duplexSpeech: true
            }
        }
        if !state.visionEntries.isEmpty {
            let spec = Wave19MediaSpec(modality: .vision, defaultPrefix: "vision_model", projKeys: ["mlp1", "vision_projector", "vision_connector", "vision_adapter", "mm_projector", "multi_modal_projector", "merger", "connector", "projector"], normKeys: ["norm", "norm1", "layernorm", "post_layernorm", "ln_post", "ls1"])
            towers.append(buildWave19MediaTower(entries: state.visionEntries, spec: spec, fallback: base.first { $0.modality == .vision }))
        }
        if !state.audioEntries.isEmpty {
            let spec = Wave19MediaSpec(modality: .audio, defaultPrefix: "audio_tower", projKeys: ["audio_projector", "modality_adapter", "audio_adapter", "speech_projector", "projector"], normKeys: ["norm", "norm1", "norm_out", "ln_post", "layer_norm", "norm_self_att", "input_layernorm"])
            towers.append(buildWave19MediaTower(entries: state.audioEntries, spec: spec, fallback: base.first { $0.modality == .audio }))
        }
        if !state.mtpEntries.isEmpty { towers.append(buildWave19MTPTower(entries: state.mtpEntries, dModel: dModel, fallback: base.first { $0.modality == .speculativeDraftHead })) }
        return towers
    }

    private func buildWave19MediaTower(entries: [IndexedLayerEntry], spec: Wave19MediaSpec, fallback: MultimodalTowerSpec?) -> MultimodalTowerSpec {
        var layerIndices: Set<Int> = []
        var (hidden, patchSize, hasProj): (Int?, Int?, Bool) = (fallback?.hiddenSize, fallback?.patchSize, fallback?.hasProjector ?? false)
        for entry in entries {
            let parts = entry.basePath.split(separator: ".").map { $0.lowercased() }
            if !spec.projKeys.isDisjoint(with: parts) || (spec.modality == .audio && parts.last == "proj") { hasProj = true }
            if let pos = parts.indices.first(where: { $0 + 1 < parts.count && ["layers", "blocks"].contains(parts[$0]) }), let idx = Int(parts[pos + 1]) { layerIndices.insert(idx) }
            if spec.modality == .vision, patchSize == nil, parts.contains(where: { $0.hasPrefix("patch_embed") }), entry.descriptor.shape.count >= 4 { patchSize = entry.descriptor.shape.last }
            if hidden == nil, let last = parts.last, spec.normKeys.contains(last), entry.descriptor.shape.count == 1 { hidden = entry.descriptor.shape[0] }
        }
        let prefix = entries.contains { $0.basePath.lowercased().hasPrefix(spec.defaultPrefix) } ? spec.defaultPrefix : (fallback?.prefix ?? entries.first?.basePath.split(separator: ".").first.map(String.init) ?? spec.defaultPrefix)
        let details: TowerModalDetails = spec.modality == .vision ? .vision(patchSize: patchSize) : .none
        return MultimodalTowerSpec(modality: spec.modality, prefix: prefix, layerCount: max(fallback?.layerCount ?? 0, layerIndices.count), hiddenSize: hidden, hasProjector: hasProj, details: details)
    }

    private func buildWave19MTPTower(entries: [IndexedLayerEntry], dModel: Int, fallback: MultimodalTowerSpec?) -> MultimodalTowerSpec {
        var draftLayers: Set<Int> = []
        var (hasEmb, hasHead, hasProj) = (false, false, fallback?.hasProjector ?? false)
        for entry in entries {
            let parts = entry.basePath.split(separator: ".").map { $0.lowercased() }
            hasEmb = hasEmb || parts.contains("embed_tokens")
            hasHead = hasHead || ["lm_head", "draft_head", "spec_head", "head"].contains(where: parts.contains)
            hasProj = hasProj || ["fc", "fc_fuse", "eh_proj"].contains(where: parts.contains)
            if let pos = parts.firstIndex(of: "layers"), pos + 1 < parts.count, let idx = Int(parts[pos + 1]) { draftLayers.insert(idx) }
        }
        let existing = fallback?.speculativeDraft
        let caps = SpeculativeDraftCapabilities(kind: existing?.kind ?? .mtp, tapLayerCount: existing?.tapLayerCount, draftLayerCount: max(1, max(existing?.draftLayerCount ?? 0, draftLayers.count)), hasDedicatedEmbeddings: hasEmb || (existing?.hasDedicatedEmbeddings == true), hasDedicatedHead: hasHead || (existing?.hasDedicatedHead == true))
        return MultimodalTowerSpec(modality: .speculativeDraftHead, prefix: fallback?.prefix ?? "mtp", layerCount: max(fallback?.layerCount ?? 0, draftLayers.count), hiddenSize: fallback?.hiddenSize ?? (dModel > 0 ? dModel : nil), hasProjector: hasProj, details: .speculativeDraft(caps))
    }
}

extension ArchitectureIntrospector {
    private func resolveWave19Schedule(base: [LayerArchitectureSpec], state: Wave19ScanState, attention: AttentionSpec?) -> [LayerArchitectureSpec] {
        let baseMap = Dictionary(uniqueKeysWithValues: base.map { ($0.layerIndex, $0) })
        return Set(baseMap.keys).union(state.layerEntries.keys).sorted().map { idx in
            let item = baseMap[idx]
            let hasAttn = state.attnLayers.contains(idx) || item?.attentionVariant != nil
            let hasRec = item?.recurrenceKind != nil
            let mixer: LayerMixerKind = (hasAttn && hasRec) ? .hybridParallel : (hasAttn ? .attention : (hasRec ? .recurrence : .feedForwardOnly))
            let comp = LayerComponentKinds(mixerKind: mixer, attentionVariant: hasAttn ? (attention?.variant ?? item?.attentionVariant) : nil, recurrenceKind: item?.recurrenceKind, normKind: item?.normKind ?? .rmsNorm, mlpVariant: item?.mlpVariant ?? (state.moeLayers.contains(idx) ? .swiglu : nil))
            let caps = LayerCapabilities(isMoE: (item?.isMoE == true) || state.moeLayers.contains(idx), isSlidingWindow: item?.isSlidingWindow == true, isKVShared: item?.isKVShared == true, hasHyperConnection: (item?.hasHyperConnection == true) || state.hcLayers.contains(idx), hasPerLayerEmbedding: item?.hasPerLayerEmbedding == true, headDim: hasAttn ? (attention?.headDim ?? item?.headDim) : item?.headDim)
            return LayerArchitectureSpec(layerIndex: idx, components: comp, capabilities: caps)
        }
    }

    private func buildWave19Hints(cfgFamily: Wave19FamilyKind?, state: Wave19ScanState, attention: AttentionSpec?, mqa512: Bool, oLoraRank: Int?) -> Wave19ArchitectureHints {
        let isOmni = state.hasAudioTower && state.hasInternViT && (attention?.variant == .mla || state.hasMLA)
        let isV4 = mqa512 || (state.hasOLoRA && (state.hasHCPrefix || state.hasHashRouter || state.hasRoutedExperts))
        let family = cfgFamily ?? (isOmni ? .gigachat35Omni : (isV4 ? .deepseekV4 : nil))
        let hasIndexer = state.hasDSAIndexer || (attention?.mlaDims?.hasIndexer == true)
        let hasHC = state.hasHCPrefix || !state.hcLayers.isEmpty
        let oLoraTag = oLoraRank.map { "wave19:o_lora(rank=\($0))" } ?? "wave19:o_lora"
        let pairs: [(Bool, String)] = [(state.hasInternViT, "wave19:internvit_vision_tower"), (state.hasAudioTower, "wave19:audio_tower"), (hasIndexer, "wave19:dsa_indexer"), (mqa512, "wave19:mqa_512"), (state.hasOLoRA, oLoraTag), (hasHC, "wave19:sinkhorn_hc"), (state.hasHashRouter, "wave19:hash_router"), (state.hasRoutedExperts, "wave19:routed_experts"), (state.hasMTPHead, "wave19:mtp_head")]
        let diags = (family.map { ["wave19:family=\($0.rawValue)"] } ?? []) + pairs.compactMap { $0.0 ? $0.1 : nil }
        return Wave19ArchitectureHints(
            family: family, hasInternViTVisionTower: state.hasInternViT, hasAudioTower: state.hasAudioTower,
            attention: Wave19AttentionSignals(hasDSAIndexer: hasIndexer, hasMQA512: mqa512, hasOLoRA: state.hasOLoRA, oLoraRank: oLoraRank),
            routingAndResidual: Wave19RoutingAndResidualSignals(hasSinkhornHyperConnections: hasHC, hasHashRouter: state.hasHashRouter, hasRoutedExperts: state.hasRoutedExperts, hasMTPHead: state.hasMTPHead),
            diagnostics: diags
        )
    }

    private func buildWave19Outcome(base: ArchitectureInspectionOutcome, remainingUnmapped: [String], totalParamCount: Int, hasStructure: Bool, hints: Wave19ArchitectureHints) -> ArchitectureInspectionOutcome {
        let denom = max(1, totalParamCount)
        let confidence = totalParamCount == 0 ? 0.0 : Double(max(0, totalParamCount - remainingUnmapped.count)) / Double(denom)
        let needsDiag = !remainingUnmapped.isEmpty || !hasStructure
        let diag: ArchitectureDiagnostic? = needsDiag ? ArchitectureDiagnostic(
            code: ArchitectureDiagnostic.exoticIRCode, severity: base.registryOverride == nil ? .error : .warning,
            summary: !remainingUnmapped.isEmpty ? "Unsupported or unrecognized checkpoint tensors cannot be lowered to composed native primitives." : "Checkpoint contains no recognizable transformer layers or multimodal towers.",
            unmappedTensors: remainingUnmapped, recommendedAction: "Export exotic IR (\(ArchitectureDiagnostic.exoticIRCode)) or provide an explicit registryOverride."
        ) : nil
        let mode: ArchitectureResolutionMode = base.registryOverride != nil ? .registryOverride : (needsDiag ? .exoticIRFallbackRequired : .composedNative)
        return ArchitectureInspectionOutcome(confidence: confidence, unmappedTensors: remainingUnmapped, diagnostic: diag, registryOverride: base.registryOverride, resolvedExecutionPath: mode, wave19Hints: hints)
    }

    private func inferWave19OLoRARank(state: Wave19ScanState, config: ConfigSnapshot?, quant: QuantizationMetadataHint) -> Int? {
        for idx in state.attnLayers.sorted() {
            for entry in state.layerEntries[idx] ?? [] {
                let last = entry.subpath.lowercased().split(separator: ".").last.map(String.init) ?? ""
                if last == "o_a_proj", let out = inferLinearShape(entry, quant: quant, byBase: state.tensorMapByBase)?.out { return out }
                if last == "o_b_proj", let inp = inferLinearShape(entry, quant: quant, byBase: state.tensorMapByBase)?.in { return inp }
                if last == "o_a_layernorm", let dim = entry.descriptor.shape.first { return dim }
            }
        }
        return IntrospectorConfigReader.int(forKeys: ["o_lora_rank"], in: config)
    }

    private func inferWave19DModel(state: Wave19ScanState, quant: QuantizationMetadataHint) -> Int {
        for idx in state.layerEntries.keys.sorted() {
            for entry in state.layerEntries[idx] ?? [] {
                let last = entry.subpath.lowercased().split(separator: ".").last.map(String.init) ?? ""
                if ["o_b_proj", "o_proj", "down_proj"].contains(last), let out = inferLinearShape(entry, quant: quant, byBase: state.tensorMapByBase)?.out { return out }
                if ["q_a_proj", "q_proj", "k_proj"].contains(last), let inp = inferLinearShape(entry, quant: quant, byBase: state.tensorMapByBase)?.in { return inp }
            }
        }
        return 0
    }

    private func resolveWave19PositionalEncoding(state: Wave19ScanState, config: ConfigSnapshot?) -> PositionalEncodingSpec {
        let ropeObj = IntrospectorConfigReader.object(forKey: "rope_parameters", in: config) ?? IntrospectorConfigReader.object(forKey: "rope_scaling", in: config)
        let fullObj = ropeObj?["full_attention"]?.objectValue ?? ropeObj
        let ropeType = (fullObj?["rope_type"]?.stringValue ?? fullObj?["type"]?.stringValue ?? "").lowercased()
        let theta = fullObj?["rope_theta"]?.doubleValue ?? IntrospectorConfigReader.double(forKeys: ["rope_theta"], in: config)
        let partial = fullObj?["partial_rotary_factor"]?.doubleValue ?? IntrospectorConfigReader.double(forKeys: ["global_partial_rotary_factor", "partial_rotary_factor"], in: config)
        if ropeType.contains("yarn") { return PositionalEncodingSpec(kind: .yarn, ropeTheta: theta, partialRotaryFactor: partial, yarnFactor: fullObj?["factor"]?.doubleValue) }
        let hasInvFreq = state.ignoredBuffers.contains { $0.normalizedPath.contains("inv_freq") || $0.normalizedPath.contains("freqs_cis") }
        return PositionalEncodingSpec(kind: .rope, ropeTheta: theta ?? (hasInvFreq ? 10_000.0 : nil), partialRotaryFactor: partial ?? 1.0)
    }

    private func isWave19IgnoredBuffer(parts: [String], base: String) -> Bool { !Self.ignoredBufferTokens.isDisjoint(with: parts) || Self.ignoredBufferSuffixes.contains { base.lowercased().hasSuffix($0) } }
    private func isWave19VisionPath(parts: [String], baseParts: [String]) -> Bool { !Self.visionTokens.isDisjoint(with: parts) || baseParts.first == "mlp1" || !Wave19Catalog.visionProjectorRoots.isDisjoint(with: parts) }
    private func isWave19AudioPath(parts: [String], baseParts: [String]) -> Bool { !Self.audioTokens.isDisjoint(with: parts) || Self.audioRootTokens.contains(baseParts.first ?? "") || !Wave19Catalog.audioExtraRoots.isDisjoint(with: parts) || baseParts.first == "encoder" }
    private func isWave19TopHCToken(_ first: String) -> Bool { first.hasPrefix("hc_") || Wave19Catalog.hcRoots.contains(first) || first == "hyper_connection_mixer" }

    private func extractWave19LayerParts(baseParts: [String]) -> (index: Int, subParts: [String])? {
        guard let first = baseParts.first else { return nil }
        if baseParts.count >= 3, Self.layerContainers.contains(first), let idx = Int(baseParts[1]), idx >= 0 { return (idx, Array(baseParts.dropFirst(2))) }
        if baseParts.count >= 2, let idx = Int(first), idx >= 0 { return (idx, Array(baseParts.dropFirst(1))) }
        return nil
    }

    private func wave19LeafToken(of parts: [String]) -> String {
        guard let last = parts.last else { return "" }
        return Int(last) != nil ? (parts.dropLast().last ?? last) : last
    }
}
