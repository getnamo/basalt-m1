import Foundation

struct IndexedLayerEntry: Sendable {
    let descriptor: TensorDescriptor
    let basePath: String
    let leafName: String?
    let subpath: String
}

struct PartitionedBuckets: Sendable {
    var layerEntries: [Int: [IndexedLayerEntry]] = [:]
    var topLevelEntries: [IndexedLayerEntry] = []
    var visionTensors: [IndexedLayerEntry] = []
    var audioTensors: [IndexedLayerEntry] = []
    var duplexSpeechTensors: [IndexedLayerEntry] = []
    var videoDiTTopTensors: [IndexedLayerEntry] = []
    var draftHeadTensors: [IndexedLayerEntry] = []
    var ignoredBuffers: [TensorDescriptor] = []
    var unclassifiedTensors: [TensorDescriptor] = []
    var tensorMapByBase: [String: [TensorDescriptor]] = [:]
    var totalParameterCount: Int = 0
}

struct LayerInferenceContext: Sendable {
    let config: ConfigSnapshot?
    let quant: QuantizationMetadataHint
    let dModel: Int
    let tensorMapByBase: [String: [TensorDescriptor]]
    let rotaryDimHint: Int?
}

struct DetectedLayerAttention: Sendable {
    let variant: AttentionVariant
    let layout: AttentionProjectionLayout
    let nHeads: Int
    let nKV: Int
    let headDim: Int
    let hasOutputGate: Bool
    let hasBias: Bool
    let qkNorm: QKNormSpec
    let mlaDims: MLADimensions?
    let isKVShared: Bool
    let isCrossAttention: Bool
}

struct DetectedLayerRecurrence: Sendable {
    let kind: RecurrenceKind
    let dimensions: RecurrenceDimensions
    let signals: RecurrenceSignalFlags
}

struct DetectedLayerMLP: Sendable {
    let variant: MLPVariant
    let layout: MLPProjectionLayout
    let intermediateSize: Int?
    let hasBias: Bool
}

struct DetectedLayerMoE: Sendable {
    let routingKind: MoERoutingKind
    let expertLayout: MoEExpertLayout
    let numExperts: Int
    let numSharedExperts: Int
    let moeIntermediateSize: Int?
    let hasSharedExpertGate: Bool
    let hasRouterCorrectionBias: Bool
}

struct LayerInspectionResult: Sendable {
    let layerIndex: Int
    let attention: DetectedLayerAttention?
    let recurrence: DetectedLayerRecurrence?
    let mlp: DetectedLayerMLP?
    let moe: DetectedLayerMoE?
    let normKind: NormKind
    let normSites: Set<NormSite>
    let hasHyperConnection: Bool
    let hasPerLayerEmbedding: Bool
    let hasAdaLN: Bool
    let hasVideoCrossAttention: Bool
    let unmappedNames: [String]
}

public struct ArchitectureIntrospector: Sendable {
    public init() {}

    public func inspect(
        _ topology: CheckpointTopology, config: ConfigSnapshot? = nil, registryOverride: String? = nil
    ) -> InferredModelSpec {
        let resolvedConfig = config ?? topology.config
        let trimmedOverride = registryOverride.flatMap { value -> String? in
            let cleaned = value.trimmingCharacters(in: .whitespacesAndNewlines)
            return cleaned.isEmpty ? nil : cleaned
        }
        let base = assembleSpec(topology: topology, config: resolvedConfig, registryOverride: trimmedOverride)
        let wave19 = refineWave19Spec(base, topology: topology, config: resolvedConfig)
        return refineSAM3OrBodySpec(wave19, topology: topology, config: resolvedConfig)
    }

    public func validateFailClosed(
        _ topology: CheckpointTopology, config: ConfigSnapshot? = nil, registryOverride: String? = nil
    ) throws(BasaltError) -> InferredModelSpec {
        let spec = inspect(topology, config: config, registryOverride: registryOverride)
        return try spec.validateFailClosed(sourcePath: topology.sourcePath)
    }
}

extension ArchitectureIntrospector {
    private func assembleSpec(
        topology: CheckpointTopology, config: ConfigSnapshot?, registryOverride: String?
    ) -> InferredModelSpec {
        let buckets = partitionTensors(topology: topology)
        let dModel = inferDModel(buckets: buckets, config: config, quant: topology.quantization)
        let vocabSize = inferVocabSize(buckets: buckets, config: config)
        let context = LayerInferenceContext(
            config: config, quant: topology.quantization, dModel: dModel,
            tensorMapByBase: buckets.tensorMapByBase, rotaryDimHint: resolveRotaryDimHint(buckets: buckets, config: config)
        )
        let layerResults = inspectAllLayers(buckets: buckets, context: context)
        let towerOutcome = detectMultimodalTowers(
            buckets: buckets, layerResults: layerResults, dModel: dModel, config: config
        )
        let topOutcome = inspectEmbeddingsAndHead(entries: buckets.topLevelEntries, config: config)
        let unmapped = collectUnmapped(
            buckets: buckets, layerResults: layerResults, topUnmapped: topOutcome.unmapped, towerUnmapped: towerOutcome.unmapped
        )
        let components = buildComponents(
            buckets: buckets, layerResults: layerResults, towers: towerOutcome.towers, config: config, dModel: dModel
        )
        let dims = buildModelDimensions(
            vocabSize: vocabSize, dModel: dModel, numLayers: layerResults.count,
            intermediateSize: components.mlp?.intermediateSize, config: config
        )
        let norms = inferNormProfile(
            results: layerResults, topLevel: buckets.topLevelEntries, finalNormKind: topOutcome.spec.finalNormKind, config: config
        )
        let backbone = ArchitectureBackbone(dimensions: dims, embeddingsAndHead: topOutcome.spec, norms: norms)
        let outcome = buildOutcome(
            unmapped: unmapped, totalParamCount: buckets.totalParameterCount,
            hasStructure: !layerResults.isEmpty || !towerOutcome.towers.isEmpty, registryOverride: registryOverride
        )
        return InferredModelSpec(backbone: backbone, components: components, quantization: topology.quantization, outcome: outcome)
    }

    private func inspectAllLayers(buckets: PartitionedBuckets, context: LayerInferenceContext) -> [LayerInspectionResult] {
        var out: [LayerInspectionResult] = []
        let sortedIndices = buckets.layerEntries.keys.sorted()
        out.reserveCapacity(sortedIndices.count)
        for index in sortedIndices {
            guard let entries = buckets.layerEntries[index] else { continue }
            out.append(inspectLayer(index: index, entries: entries, context: context))
        }
        return out
    }

    private func buildComponents(
        buckets: PartitionedBuckets, layerResults: [LayerInspectionResult],
        towers: [MultimodalTowerSpec], config: ConfigSnapshot?, dModel: Int
    ) -> ArchitectureComponents {
        let attention = aggregateAttention(results: layerResults, buckets: buckets, config: config, dModel: dModel)
        let recurrence = aggregateRecurrence(results: layerResults)
        let mlp = aggregateMLP(results: layerResults, config: config)
        let moe = aggregateMoE(results: layerResults, config: config)
        let schedule = buildLayerSchedule(results: layerResults, sliding: attention?.slidingWindow)
        return ArchitectureComponents(
            attention: attention, recurrence: recurrence, mlp: mlp, moe: moe, layerSchedule: schedule, multimodalTowers: towers
        )
    }

    private func buildModelDimensions(
        vocabSize: Int?, dModel: Int, numLayers: Int, intermediateSize: Int?, config: ConfigSnapshot?
    ) -> ModelDimensionsSpec {
        let resolvedLayers = max(
            numLayers, IntrospectorConfigReader.int(forKeys: ["num_hidden_layers", "num_layers", "n_layer", "depth"], in: config) ?? 0
        )
        let limits = ModelLimitsSpec(
            maxPositionEmbeddings: IntrospectorConfigReader.int(
                forKeys: ["max_position_embeddings", "n_positions", "max_seq_len"], in: config
            ),
            tieWordEmbeddings: IntrospectorConfigReader.bool(forKeys: ["tie_word_embeddings"], in: config),
            finalLogitSoftcapping: IntrospectorConfigReader.double(forKeys: ["final_logit_softcapping"], in: config),
            torchDType: config?.torchDType
        )
        return ModelDimensionsSpec(
            vocabSize: vocabSize, dModel: dModel, numLayers: resolvedLayers,
            intermediateSize: intermediateSize ?? IntrospectorConfigReader.int(forKeys: ["intermediate_size"], in: config),
            limits: limits
        )
    }

    private func collectUnmapped(
        buckets: PartitionedBuckets, layerResults: [LayerInspectionResult], topUnmapped: [String], towerUnmapped: [String]
    ) -> [String] {
        var names = Set(buckets.unclassifiedTensors.map(\.name))
        for result in layerResults { names.formUnion(result.unmappedNames) }
        names.formUnion(topUnmapped)
        names.formUnion(towerUnmapped)
        return names.sorted()
    }

    private func resolveRotaryDimHint(buckets: PartitionedBuckets, config: ConfigSnapshot?) -> Int? {
        let ropeObj = IntrospectorConfigReader.object(forKey: "rope_parameters", in: config)
            ?? IntrospectorConfigReader.object(forKey: "rope_scaling", in: config)
        let fullObj = ropeObj?["full_attention"]?.objectValue ?? ropeObj
        let partial = fullObj?["partial_rotary_factor"]?.doubleValue
            ?? IntrospectorConfigReader.double(forKeys: ["global_partial_rotary_factor", "partial_rotary_factor"], in: config)
        if let partial, partial != 1.0 { return nil }
        guard let inv = buckets.ignoredBuffers.first(where: { $0.normalizedPath.contains("inv_freq") }),
              let dim = inv.shape.first, dim > 0 else { return nil }
        return dim * 2
    }
}

extension ArchitectureIntrospector {
    private func buildLayerSchedule(results: [LayerInspectionResult], sliding: SlidingWindowPattern?) -> [LayerArchitectureSpec] {
        let slidingSet = Set(sliding?.slidingLayerIndices ?? [])
        return results.map { item in
            let mixer: LayerMixerKind
            if item.attention != nil && item.recurrence != nil { mixer = .hybridParallel }
            else if item.attention != nil { mixer = .attention }
            else if item.recurrence != nil { mixer = .recurrence }
            else { mixer = .feedForwardOnly }
            let components = LayerComponentKinds(
                mixerKind: mixer, attentionVariant: item.attention?.variant, recurrenceKind: item.recurrence?.kind,
                normKind: item.normKind, mlpVariant: item.mlp?.variant
            )
            let caps = LayerCapabilities(
                isMoE: item.moe != nil, isSlidingWindow: slidingSet.contains(item.layerIndex),
                isKVShared: item.attention?.isKVShared ?? false, hasHyperConnection: item.hasHyperConnection,
                hasPerLayerEmbedding: item.hasPerLayerEmbedding, headDim: item.attention?.headDim
            )
            return LayerArchitectureSpec(layerIndex: item.layerIndex, components: components, capabilities: caps)
        }
    }

    private func buildOutcome(
        unmapped: [String], totalParamCount: Int, hasStructure: Bool, registryOverride: String?
    ) -> ArchitectureInspectionOutcome {
        let confidence: Double = totalParamCount == 0 ? 0.0 : Double(max(0, totalParamCount - unmapped.count)) / Double(totalParamCount)
        let needsDiagnostic = !unmapped.isEmpty || !hasStructure
        let diagnostic: ArchitectureDiagnostic? = needsDiagnostic
            ? buildDiagnostic(unmapped: unmapped, registryOverride: registryOverride)
            : nil
        let mode: ArchitectureResolutionMode = registryOverride != nil ? .registryOverride : (needsDiagnostic ? .exoticIRFallbackRequired : .composedNative)
        return ArchitectureInspectionOutcome(
            confidence: confidence, unmappedTensors: unmapped, diagnostic: diagnostic,
            registryOverride: registryOverride, resolvedExecutionPath: mode
        )
    }

    func buildDiagnostic(unmapped: [String], registryOverride: String?) -> ArchitectureDiagnostic {
        let severity: ArchitectureDiagnosticSeverity = registryOverride == nil ? .error : .warning
        let summary = !unmapped.isEmpty
            ? "Unsupported or unrecognized checkpoint tensors cannot be lowered to composed native primitives."
            : "Checkpoint contains no recognizable transformer layers or multimodal towers."
        return ArchitectureDiagnostic(
            code: ArchitectureDiagnostic.exoticIRCode, severity: severity, summary: summary,
            unmappedTensors: unmapped,
            recommendedAction: "Export exotic IR (\(ArchitectureDiagnostic.exoticIRCode)) or provide an explicit registryOverride."
        )
    }
}

extension ArchitectureIntrospector {
    static let quantSuffixes: [String] = [
        ".scales", ".biases", ".qweight", ".qzeros", ".g_idx", ".global_scale", ".weight_scale_2",
        ".weight_scale_inv", ".weight_scale", ".pre_scale", ".row_scale", ".levels", ".macaq_hadamard",
        ".p1", ".p2", ".clip_bounds", ".perm", ".givens_pairs", ".givens_angles", ".diag_scale", ".tlut", ".row_scales",
    ]
    static let ignoredBufferTokens: Set<String> = [
        "inv_freq", "cos_cached", "sin_cached", "causal_mask", "attention_mask",
        "running_mean", "running_var", "num_batches_tracked", "freqs_cis", "position_ids", "alignment_heads", "div_term",
    ]
    static let ignoredBufferSuffixes: [String] = [
        ".rotary_emb.freqs", ".rope.freqs", ".layer_multipliers",
        ".ngram_heads_offsets", ".ngram_heads_vocab_sizes", ".ngram_head_offsets", ".ngram_head_vocab_sizes",
    ]
    static let visionTokens: Set<String> = [
        "vision", "vision_tower", "vision_model", "visual", "vision_encoder", "sam_model",
        "mm_projector", "multi_modal_projector", "projector", "merger", "deepstack_merger_list", "connector",
        "image_newline", "view_separator", "view_seperator", "density_router",
    ]
    static let audioTokens: Set<String> = [
        "audio_tower", "audio_model", "audio_encoder", "audio_projector", "speech", "pre_encode", "scale_codebooks",
        "subsampler", "transf_decoder", "aux_ctc", "boundary_head", "word_boundary_head", "word_timestamp_head",
    ]
    static let audioRootTokens: Set<String> = [
        "audio", "joint", "mel_proj", "mel_in", "istft_head", "text_conv", "head_norm",
        "transf_decoder", "aux_ctc", "word_boundary_head", "word_timestamp_head", "preprocessor",
    ]
    static let videoDiTRootTokens: Set<String> = [
        "patch_in", "cond_in", "proj_out", "audio_head", "video_in", "audio_in",
        "time_proj", "video_out", "audio_out", "final_norm", "temporal_mix", "rgb_out",
        "ref_patch_in", "text_proj", "vel_head", "adaln_proj", "magic_prompt_proj",
        "patchify_proj", "audio_patchify_proj", "caption_projection", "audio_caption_projection",
        "adaln_single", "audio_adaln_single", "audio_proj_out", "duration_head",
        "patch_embed", "a_embed", "c_embed", "timestep_embed", "final_layer", "t_embedding",
        "x_embedder", "context_embedder", "time_text_embed", "norm_out", "input_proj", "ref_latent_proj",
        "llm_cond_proj", "llm_cond_norm", "embed_image_indicator", "reference_latent_indicator",
    ]
    static let duplexRootTokens: Set<String> = ["mimi", "depformer", "text_emb", "emb", "text_linear", "out_norm"]
    static let draftTokens: Set<String> = ["mtp", "draft", "draft_head", "spec_head", "eagle"]
    static let layerContainers: Set<String> = [
        "layers", "layer", "h", "blocks", "block", "transformer_blocks", "decoder_layers", "encoder_layers", "vidu_blocks",
    ]
    static let topLevelTokens: Set<String> = [
        "embed_tokens", "tok_embeddings", "word_embeddings", "wte", "wpe", "position_embeddings", "embeddings",
        "embed_table", "shared", "embed_tokens_per_layer", "lm_head", "output", "output_head", "flow_velocity_head",
        "self_cond_proj", "time_embed", "ref_time_embed", "input_head", "input_norm",
        "classifier", "score", "norm", "norm_f", "final_layernorm", "ln_f", "embedding_norm",
        "per_layer_model_projection", "per_layer_projection_norm",
        "hyper_connection_mixer", "res_proj", "res_norm_weight", "res", "alibi", "alibi_slopes",
    ]
}

extension ArchitectureIntrospector {
    func partitionTensors(topology: CheckpointTopology) -> PartitionedBuckets {
        var buckets = PartitionedBuckets()
        let all = topology.allTensors
        let modelType = topology.config?.modelType?.lowercased() ?? ""
        let isUniversalBrain = UniversalBrainBaseConfiguration.supportedModelTypes.contains(modelType)
            || topology.config?.rawFields["brain_model_config"] != nil
            || all.contains {
                let low = $0.normalizedPath.lowercased()
                return low.hasPrefix("tokenizers.") || low == "register_tokens"
            }
        let hasAudioEncoder = !isUniversalBrain && all.contains {
            let low = $0.normalizedPath.lowercased()
            return low.hasPrefix("encoder.") && !low.contains("vision")
        }
        let hasVideoRoots = all.contains {
            let first = $0.normalizedPath.split(separator: ".").first.map { $0.lowercased() } ?? ""
            return Self.videoDiTRootTokens.contains(first) || first == "temporal_mix"
        }
        let hasMediaDiTRoots = Self.hasMediaDiTRootTokens(all)
        let hasMagentaRoots = Self.hasMagentaRealtime3Roots(in: all)
        let flags = ClassifyTensorFlags(
            hasAudioEncoder: hasAudioEncoder,
            hasVideoRoots: hasVideoRoots,
            isUniversalBrain: isUniversalBrain,
            hasMediaDiTRoots: hasMediaDiTRoots,
            hasMagentaRoots: hasMagentaRoots
        )
        for tensor in all {
            let quantStripped = stripQuantSuffix(tensor.normalizedPath)
            let leafStripped = stripLeafSuffix(quantStripped)
            buckets.tensorMapByBase[leafStripped.base, default: []].append(tensor)
            let parts = quantStripped.split(separator: ".").map { $0.lowercased() }
            if isKnownNonParameterBuffer(parts: parts, base: quantStripped) {
                buckets.ignoredBuffers.append(tensor)
                continue
            }
            buckets.totalParameterCount += 1
            classifyTensor(tensor, base: quantStripped, flags: flags, into: &buckets)
        }
        return buckets
    }

    private struct ClassifyTensorFlags {
        let hasAudioEncoder: Bool
        let hasVideoRoots: Bool
        let isUniversalBrain: Bool
        let hasMediaDiTRoots: Bool
        let hasMagentaRoots: Bool
    }

    private func classifyTensor(
        _ tensor: TensorDescriptor, base: String, flags: ClassifyTensorFlags, into buckets: inout PartitionedBuckets
    ) {
        let stripped = stripLeafSuffix(base)
        let entry = IndexedLayerEntry(descriptor: tensor, basePath: stripped.base, leafName: stripped.leaf, subpath: stripped.base)
        let parts = base.split(separator: ".").map { $0.lowercased() }
        let first = parts.first ?? ""
        if flags.isUniversalBrain, classifyUniversalBrainTensor(tensor, base: base, into: &buckets) { return }
        if !Self.draftTokens.isDisjoint(with: parts) || first == "fc_fuse" { buckets.draftHeadTensors.append(entry) }
        else if classifyMagentaRealtime3Tensor(tensor, base: base, hasMagentaRoots: flags.hasMagentaRoots, into: &buckets) { return }
        else if !Self.visionTokens.isDisjoint(with: parts) { buckets.visionTensors.append(entry) }
        else if Self.duplexRootTokens.contains(first) { buckets.duplexSpeechTensors.append(entry) }
        else if isAudioTensor(parts: parts, first: first, hasAudioEncoder: flags.hasAudioEncoder) { buckets.audioTensors.append(entry) }
        else if classifyMediaDiTTensor(tensor, base: base, hasMediaDiTRoots: flags.hasMediaDiTRoots, into: &buckets) { return }
        else if Self.videoDiTRootTokens.contains(first) || (first == "in_proj" && flags.hasVideoRoots) { buckets.videoDiTTopTensors.append(entry) }
        else if first == "autoencoder", classifyAutoencoderTensor(tensor, base: base, into: &buckets) { return }
        else if let layer = extractLayerIndexAndSubpath(base: stripped.base, leaf: stripped.leaf, descriptor: tensor) {
            buckets.layerEntries[layer.index, default: []].append(layer.entry)
        } else if Self.topLevelTokens.contains(first) { buckets.topLevelEntries.append(entry) }
        else { buckets.unclassifiedTensors.append(tensor) }
    }

    private func isAudioTensor(parts: [String], first: String, hasAudioEncoder: Bool) -> Bool {
        !Self.audioTokens.isDisjoint(with: parts) || Self.audioRootTokens.contains(first) || first == "encoder" || (first == "decoder" && hasAudioEncoder)
    }

    func stripQuantSuffix(_ path: String) -> String {
        for suffix in Self.quantSuffixes where path.hasSuffix(suffix) { return String(path.dropLast(suffix.count)) }
        return path
    }

    func stripLeafSuffix(_ path: String) -> (base: String, leaf: String?) {
        for suffix in [".weight", ".bias", ".alpha"] where path.hasSuffix(suffix) {
            return (String(path.dropLast(suffix.count)), String(suffix.dropFirst()))
        }
        return (path, nil)
    }

    private func isKnownNonParameterBuffer(parts: [String], base: String) -> Bool {
        if !Self.ignoredBufferTokens.isDisjoint(with: parts) { return true }
        let low = base.lowercased()
        return Self.ignoredBufferSuffixes.contains { low.hasSuffix($0) }
    }

    private func extractLayerIndexAndSubpath(base: String, leaf: String?, descriptor: TensorDescriptor) -> (index: Int, entry: IndexedLayerEntry)? {
        let parts = base.split(separator: ".")
        let lowerFirst = parts.first.map { $0.lowercased() } ?? ""
        if parts.count >= 3, Self.layerContainers.contains(lowerFirst), let idx = Int(parts[1]), idx >= 0 {
            return (idx, IndexedLayerEntry(descriptor: descriptor, basePath: base, leafName: leaf, subpath: parts.dropFirst(2).joined(separator: ".")))
        }
        if parts.count >= 2, let idx = Int(parts[0]), idx >= 0 {
            return (idx, IndexedLayerEntry(descriptor: descriptor, basePath: base, leafName: leaf, subpath: parts.dropFirst(1).joined(separator: ".")))
        }
        return nil
    }
}

extension ArchitectureIntrospector {
    func inferLinearShape(_ entry: IndexedLayerEntry, quant: QuantizationMetadataHint, byBase: [String: [TensorDescriptor]]) -> (out: Int, in: Int?)? {
        let siblings = byBase[entry.basePath] ?? []
        let target = siblings.first(where: { $0.normalizedPath.hasSuffix(".weight") || $0.normalizedPath.hasSuffix(".qweight") }) ?? entry.descriptor
        let shape = target.shape
        guard shape.count >= 2 else { return nil }
        let dtype = target.dtype.uppercased()
        if ["BF16", "F16", "F32", "F64", "F8_E4M3", "F8_E5M2"].contains(dtype) { return (shape[0], shape[1]) }
        if let scales = siblings.first(where: { $0.normalizedPath.hasSuffix(".scales") }), scales.shape.count >= 2 {
            let groupSize = quant.groupSize ?? (scales.dtype.uppercased() == "U8" ? 32 : 64)
            return target.normalizedPath.hasSuffix(".qweight")
                ? (scales.shape[1], shape[0] * (32 / max(1, quant.bits ?? 4)))
                : (shape[0], scales.shape[1] * groupSize)
        }
        return (shape[0], shape[1] * max(1, 32 / max(1, quant.bits ?? 4)))
    }

    func inferDModel(buckets: PartitionedBuckets, config: ConfigSnapshot?, quant: QuantizationMetadataHint) -> Int {
        if let configured = IntrospectorConfigReader.int(forKeys: ["hidden_size", "d_model", "n_embd", "encoder_dim"], in: config), configured > 0 { return configured }
        let normKeys: Set<String> = [
            "input_layernorm", "post_attention_layernorm", "operator_norm", "norm1", "norm2",
            "norm", "ln_1", "self_norm", "pre_norm", "post_norm", "self_attn.pre_norm", "attention_norm1",
        ]
        for index in buckets.layerEntries.keys.sorted() {
            if let hit = (buckets.layerEntries[index] ?? []).first(where: { $0.descriptor.shape.count == 1 && normKeys.contains($0.subpath.lowercased()) }) {
                return hit.descriptor.shape[0]
            }
        }
        let finalKeys: Set<String> = ["norm", "norm_f", "final_layernorm", "ln_f", "embedding_norm"]
        if let finalEntry = buckets.topLevelEntries.first(where: { $0.descriptor.shape.count == 1 && finalKeys.contains($0.basePath.lowercased()) }) {
            return finalEntry.descriptor.shape[0]
        }
        let embKeys: Set<String> = ["embed_tokens", "tok_embeddings", "word_embeddings", "wte", "embeddings", "text_emb", "embed_table"]
        for entry in buckets.topLevelEntries + buckets.duplexSpeechTensors where embKeys.contains(entry.basePath.lowercased()) {
            if let width = inferLinearShape(entry, quant: quant, byBase: buckets.tensorMapByBase)?.in { return width }
        }
        let mediaD = inferMediaDiTDModel(buckets: buckets, config: config, quant: quant)
        return mediaD > 0 ? mediaD : inferVideoDiTVectorDModel(buckets: buckets, quant: quant)
    }

    func inferVocabSize(buckets: PartitionedBuckets, config: ConfigSnapshot?) -> Int? {
        if let configured = IntrospectorConfigReader.int(forKeys: ["vocab_size", "text_vocab_size"], in: config), configured > 0 { return configured }
        let keys: Set<String> = ["embed_tokens", "tok_embeddings", "word_embeddings", "wte", "embeddings", "text_emb", "embed_table", "lm_head", "output", "output_head.proj", "text_linear"]
        for entry in buckets.topLevelEntries + buckets.duplexSpeechTensors where keys.contains(entry.basePath.lowercased()) {
            if let firstDim = entry.descriptor.shape.first, firstDim > 0 { return firstDim }
        }
        return nil
    }
}

extension ArchitectureIntrospector {
    func inspectEmbeddingsAndHead(entries: [IndexedLayerEntry], config: ConfigSnapshot?) -> (spec: EmbeddingsAndHeadSpec, unmapped: [String]) {
        let embedKeys: Set<String> = ["embed_tokens", "tok_embeddings", "word_embeddings", "wte", "wpe", "position_embeddings", "embeddings", "shared", "embed_table"]
        let headKeys: Set<String> = ["lm_head", "output", "output_head", "flow_velocity_head", "classifier", "score"]
        let normKeys: Set<String> = ["norm", "norm_f", "final_layernorm", "ln_f", "embedding_norm", "input_norm"]
        let hcKeys: Set<String> = ["hyper_connection_mixer", "res_proj", "res_norm_weight", "res"]
        let pleKeys: Set<String> = ["embed_tokens_per_layer", "per_layer_model_projection", "per_layer_projection_norm"]
        let auxTop: Set<String> = ["alibi", "alibi_slopes", "time_embed", "ref_time_embed", "self_cond_proj", "input_head"]
        var (hasEmb, hasHead, hasNorm, hasPLE, hasHC, hasBiasNorm) = (false, false, false, false, false, false)
        var unmapped: [String] = []
        for entry in entries {
            let first = entry.basePath.split(separator: ".").first.map { $0.lowercased() } ?? ""
            if embedKeys.contains(first) { hasEmb = true }
            else if headKeys.contains(first) { hasHead = true }
            else if normKeys.contains(first) { hasNorm = true; if entry.leafName == "bias" { hasBiasNorm = true } }
            else if pleKeys.contains(first) { hasPLE = true }
            else if hcKeys.contains(first) { hasHC = true }
            else if first == "autoencoder", isRecognizedAutoencoderTopLevel(entry.basePath) { continue }
            else if isRecognizedUniversalBrainTopLevel(entry.basePath) { continue }
            else if isRecognizedMediaDiTTopLevel(entry.basePath) {
                applyMediaDiTTopFlags(first, hasEmb: &hasEmb, hasHead: &hasHead, hasNorm: &hasNorm)
            }
            else if !auxTop.contains(first) { unmapped.append(entry.descriptor.name) }
        }
        let normKind: NormKind? = hasNorm ? (hasBiasNorm ? .layerNorm : (isZeroCenteredModel(config: config) ? .zeroCenteredRMSNorm : .rmsNorm)) : nil
        return (EmbeddingsAndHeadSpec(
            hasTokenEmbeddings: hasEmb, hasLMHead: hasHead, hasFinalNorm: hasNorm,
            finalNormKind: normKind, hasPerLayerEmbeddings: hasPLE, hasHyperConnectionMixer: hasHC
        ), unmapped)
    }

    func inferNormProfile(
        results: [LayerInspectionResult], topLevel: [IndexedLayerEntry], finalNormKind: NormKind?, config: ConfigSnapshot?
    ) -> ModelNormProfile {
        var sites: Set<NormSite> = []
        var counts: [NormKind: Int] = [:]
        for item in results {
            sites.formUnion(item.normSites)
            if item.normKind != .unknown { counts[item.normKind, default: 0] += 1 }
            if item.attention?.qkNorm.hasQNorm == true || item.attention?.qkNorm.hasKNorm == true { sites.insert(.qkNorm) }
        }
        if isZeroCenteredModel(config: config) { sites.insert(.zeroCentered) }
        let primary = counts.max { ($0.value, $0.key.rawValue) < ($1.value, $1.key.rawValue) }?.key
            ?? finalNormKind ?? (topLevel.contains { $0.leafName == "bias" } ? .layerNorm : .rmsNorm)
        let eps = IntrospectorConfigReader.double(forKeys: ["rms_norm_eps", "layer_norm_epsilon", "norm_eps", "layer_norm_eps"], in: config)
        return ModelNormProfile(primaryNorm: primary, placements: sites, eps: eps)
    }

    func isZeroCenteredModel(config: ConfigSnapshot?) -> Bool {
        let modelType = config?.modelType?.lowercased() ?? ""
        return modelType.hasPrefix("gemma2") || modelType.hasPrefix("gemma3") || modelType.hasPrefix("gemma4") || modelType.contains("alice")
    }

    func aggregateRecurrence(results: [LayerInspectionResult]) -> RecurrenceSpec? {
        let recLayers = results.filter { $0.recurrence != nil }
        guard let first = recLayers.compactMap(\.recurrence).first else { return nil }
        let signals = recLayers.compactMap(\.recurrence).reduce(into: Set<RecurrenceSignal>()) { $0.formUnion($1.signals.activeSignals) }
        return RecurrenceSpec(kind: first.kind, dimensions: first.dimensions, signals: RecurrenceSignalFlags(activeSignals: signals), layerIndices: recLayers.map(\.layerIndex))
    }

    func aggregateMLP(results: [LayerInspectionResult], config: ConfigSnapshot?) -> MLPSpec? {
        let mlpLayers = results.filter { $0.mlp != nil }
        guard let first = mlpLayers.compactMap(\.mlp).first else { return nil }
        let interSizes = Set(mlpLayers.compactMap { $0.mlp?.intermediateSize }).sorted()
        let doubleWide = interSizes.count > 1 && interSizes.last == interSizes.first! * 2
        return MLPSpec(
            variant: first.variant, layout: doubleWide ? .doubleWide : first.layout,
            intermediateSize: interSizes.first ?? IntrospectorConfigReader.int(forKeys: ["intermediate_size"], in: config),
            hasBias: mlpLayers.contains { $0.mlp?.hasBias == true }, hasDoubleWideLayers: doubleWide, layerIndices: mlpLayers.map(\.layerIndex)
        )
    }

    func aggregateMoE(results: [LayerInspectionResult], config: ConfigSnapshot?) -> MoESpec? {
        let moeLayers = results.filter { $0.moe != nil }
        guard let first = moeLayers.compactMap(\.moe).first else { return nil }
        let details = MoERoutingDetails(
            numExperts: moeLayers.compactMap { $0.moe?.numExperts }.max() ?? first.numExperts,
            numExpertsPerToken: IntrospectorConfigReader.int(forKeys: ["num_experts_per_tok", "top_k_experts"], in: config),
            numSharedExperts: first.numSharedExperts,
            moeIntermediateSize: first.moeIntermediateSize ?? IntrospectorConfigReader.int(forKeys: ["moe_intermediate_size"], in: config),
            hasSharedExpertGate: moeLayers.contains { $0.moe?.hasSharedExpertGate == true },
            hasRouterCorrectionBias: moeLayers.contains { $0.moe?.hasRouterCorrectionBias == true }
        )
        return MoESpec(routingKind: first.routingKind, expertLayout: first.expertLayout, details: details, layerIndices: moeLayers.map(\.layerIndex))
    }

    func detectSequentialMLP(_ mlpEntries: [IndexedLayerEntry], context: LayerInferenceContext) -> DetectedLayerMLP {
        let mlp0 = mlpEntries.first { $0.subpath.lowercased().hasSuffix(".0") }
        let mlp2 = mlpEntries.first { $0.subpath.lowercased().hasSuffix(".2") }
        let out0 = mlp0.flatMap { inferLinearShape($0, quant: context.quant, byBase: context.tensorMapByBase)?.out }
        let in2 = mlp2.flatMap { inferLinearShape($0, quant: context.quant, byBase: context.tensorMapByBase)?.in }
        let isSwiGLU = (out0 != nil && in2 != nil && out0 == 2 * in2!)
            || (IntrospectorConfigReader.string(forKeys: ["mlp_type"], in: context.config)?.lowercased() == "swiglu")
        return DetectedLayerMLP(
            variant: isSwiGLU ? .swiglu : .standard,
            layout: isSwiGLU ? .fusedGateUpDown : .twoLayerStandard,
            intermediateSize: in2 ?? out0,
            hasBias: mlpEntries.contains { $0.leafName == "bias" }
        )
    }
}

enum IntrospectorConfigReader {
    static func value(forKeys keys: [String], in config: ConfigSnapshot?) -> TopologyConfigValue? {
        guard let config else { return nil }
        let tc = config.rawFields["text_config"]?.objectValue
            ?? config.rawFields["temporal_decoder"]?.objectValue
            ?? config.rawFields["encoder"]?.objectValue
            ?? [:]
        let bmc = config.rawFields["brain_model_config"]?.objectValue ?? [:]
        let bmcEncoder = bmc["encoder"]?.objectValue ?? [:]
        for key in keys {
            if let v = config.rawFields[key] { return v }
            if let v = tc[key] { return v }
            if let v = bmc[key] { return v }
            if let v = bmcEncoder[key] { return v }
        }
        return nil
    }
    static func int(forKeys keys: [String], in config: ConfigSnapshot?) -> Int? { value(forKeys: keys, in: config)?.intValue }
    static func double(forKeys keys: [String], in config: ConfigSnapshot?) -> Double? { value(forKeys: keys, in: config)?.doubleValue }
    static func string(forKeys keys: [String], in config: ConfigSnapshot?) -> String? { value(forKeys: keys, in: config)?.stringValue }
    static func bool(forKeys keys: [String], in config: ConfigSnapshot?) -> Bool? { value(forKeys: keys, in: config)?.boolValue }
    static func stringArray(forKey key: String, in config: ConfigSnapshot?) -> [String]? { value(forKeys: [key], in: config)?.arrayValue?.compactMap(\.stringValue) }
    static func object(forKey key: String, in config: ConfigSnapshot?) -> [String: TopologyConfigValue]? { value(forKeys: [key], in: config)?.objectValue }
}
