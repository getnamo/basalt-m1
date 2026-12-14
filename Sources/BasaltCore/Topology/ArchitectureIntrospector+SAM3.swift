import Foundation

private enum SAM3TopologyCatalog {
    static let sam3ModelTypes: Set<String> = Set(SAM3Configuration.supportedModelTypes.map { $0.lowercased() })
    static let sam3DBodyModelTypes: Set<String> = Set(SAM3DBodyConfiguration.supportedModelTypes.map { $0.lowercased() })

    static let sam3Roots: Set<String> = [
        "detector_model", "tracker_model", "tracker_neck", "vision_encoder", "text_encoder",
        "text_projection", "geometry_encoder", "detr_encoder", "detr_decoder", "mask_decoder",
        "dot_product_scoring", "prompt_encoder", "memory_attention", "memory_encoder",
        "shared_image_embedding", "no_memory_embedding", "no_memory_positional_encoding",
        "memory_temporal_positional_encoding", "no_object_pointer", "mask_downsample",
        "object_pointer_proj", "temporal_positional_encoding_projection_layer",
        "occlusion_spatial_embedding_parameter",
    ]

    static let sam3Leaves: Set<String> = ArchKeyCatalog.visionLeaves.union([
        "projection", "fpn_layers", "scale_layers", "proj1", "proj2", "position_encoding",
        "position_embeddings", "patch_embeddings", "layer_norm", "layer_norm1", "layer_norm2",
        "layer_norm3", "layer_norm4", "self_attn", "cross_attn", "cross_attn_image",
        "cross_attn_token_to_image", "cross_attn_image_to_token", "final_attn_token_to_image",
        "layer_norm_final_attn", "linear1", "linear2", "mlp", "fc1", "fc2", "q_proj", "k_proj",
        "v_proj", "o_proj", "out_proj", "mask_downsampler", "final_conv", "feature_projection",
        "memory_fuser", "depthwise_conv", "pointwise_conv1", "pointwise_conv2", "scale",
        "shared_embedding", "positional_embedding", "mask_embed", "no_mask_embed", "point_embed",
        "not_a_point_embed", "iou_token", "mask_tokens", "obj_score_token", "upscale_conv1",
        "upscale_conv2", "upscale_layer_norm", "output_hypernetworks_mlps", "iou_prediction_head",
        "pred_obj_score_head", "conv_s0", "conv_s1", "conv1", "conv2", "conv3", "conv",
        "no_memory_embedding", "no_memory_positional_encoding", "memory_temporal_positional_encoding",
        "no_object_pointer", "mask_downsample", "object_pointer_proj",
        "temporal_positional_encoding_projection_layer", "occlusion_spatial_embedding_parameter",
        "label_embed", "cls_embed", "boxes_direct_project", "boxes_pool_project",
        "boxes_pos_enc_project", "vision_layer_norm", "final_proj", "prompt_layer_norm",
        "output_layer_norm", "text_projection", "token_embedding", "encoder", "decoder",
        "query_embed", "reference_points", "presence_token", "bbox_embed", "class_embed",
        "pixel_decoder", "mask_embedder", "semantic_seg_head", "inv_freq", "position_ids",
        "proj_in", "proj_out", "weight", "bias", "lambda1", "query_position_embeddings", "object_queries",
    ])

    static let sam3DBodyRoots: Set<String> = [
        "backbone", "encoder", "decoder", "decoder_hand", "head_pose", "head_pose_hand",
        "head_camera", "head_camera_hand", "init_pose", "init_pose_hand",
        "init_camera", "init_camera_hand", "init_to_token_mhr", "prev_to_token_mhr",
        "init_to_token_mhr_hand", "prev_to_token_mhr_hand", "prompt_encoder",
        "prompt_to_token", "ray_cond_emb", "ray_cond_emb_hand", "keypoint_embedding",
        "keypoint_embedding_hand", "keypoint3d_embedding", "keypoint3d_embedding_hand",
        "keypoint_feat_linear", "keypoint_feat_linear_hand", "keypoint_posemb_linear",
        "keypoint_posemb_linear_hand", "keypoint3d_posemb_linear", "keypoint3d_posemb_linear_hand",
        "hand_box_embedding", "hand_cls_embed", "bbox_embed", "hand_pe_layer",
        "image_mean", "image_std",
    ]

    static let sam3DBodyLeaves: Set<String> = ArchKeyCatalog.visionLeaves.union([
        "encoder", "cls_token", "register_tokens", "storage_tokens", "pos_embed",
        "patch_embed", "patch_embeddings", "proj", "qkv", "q_proj", "k_proj", "v_proj",
        "to_q", "to_k", "to_v", "o_proj", "out_proj", "norm", "norm1", "norm2", "ln1", "ln2_1", "ln2_2", "ln3",
        "ln_pe_1", "ln_pe_2", "norm_final", "layer_scale1", "layer_scale2", "ls1", "ls2",
        "gamma1", "gamma2", "lambda1", "gate_proj", "up_proj", "down_proj", "fc1", "fc2",
        "w1", "w2", "w3", "ffn", "self_attn", "cross_attn", "conv", "mask_downscaling",
        "point_embeddings", "not_a_point_embed", "invalid_point_embed", "no_mask_embed",
        "pe_layer", "positional_embedding", "positional_encoding_gaussian_matrix",
        "rope_embed", "periods", "hand_pose_comps", "hand_pose_comps_ori", "hand_pose_mean",
        "vertex_basis", "joint_regressor", "body_model", "base_shape", "shape_vectors",
        "face_shape_vectors", "inverse_bind_pose", "joint_parents", "joint_prerotations",
        "joint_translation_offsets", "minmax_max", "minmax_min", "minmax_parameter_index",
        "minmax_weight", "parameter_limits", "parameter_transform", "pc_linear_weight",
        "pc_sparse_indices", "pc_sparse_weight", "pmi", "pose_parameters", "rigid_parameters",
        "scaling_parameters", "skin_indices", "skin_weights", "texcoord_faces", "texcoords",
        "vert_indices", "faces", "keypoint_mapping", "scale_comps", "scale_mean",
        "joint_rotation", "local_to_world_wrist", "nonhand_param_idxs",
        "hand_joint_idxs_left", "hand_joint_idxs_right", "right_wrist_coords", "root_coords",
        "init_pose", "init_pose_hand", "init_camera",
        "init_camera_hand", "init_to_token_mhr", "prev_to_token_mhr",
        "init_to_token_mhr_hand", "prev_to_token_mhr_hand", "prompt_to_token",
        "ray_cond_emb", "ray_cond_emb_hand", "keypoint_embedding", "keypoint_embedding_hand",
        "keypoint3d_embedding", "keypoint3d_embedding_hand", "keypoint_feat_linear",
        "keypoint_feat_linear_hand", "keypoint_posemb_linear", "keypoint_posemb_linear_hand",
        "keypoint3d_posemb_linear", "keypoint3d_posemb_linear_hand",
        "hand_box_embedding", "hand_cls_embed", "bbox_embed", "hand_pe_layer",
        "image_mean", "image_std", "weight", "bias",
    ])
}

extension TensorTopologyScanner {
    func loadYAMLConfigFallback(in dirURL: URL, overrides: [String: TopologyConfigValue]) throws(BasaltError) -> ConfigSnapshot? {
        let yamlURL = dirURL.appending(component: "model_config.yaml")
        if let yamlData = try TopologyFileGuard.readChildFileNoFollow(
            at: yamlURL, under: dirURL, maxBytes: Self.maxYAMLBytes, allowMissing: true
        ) {
            var fields = try Self.parseYAMLOverrides(String(decoding: yamlData, as: UTF8.self), path: yamlURL.path)
            if fields["model_type"] == nil, fields["MODEL"] != nil {
                fields["model_type"] = TopologyConfigValue.string(SAM3DBodyConfiguration.dinov3ModelType)
            }
            return ConfigSnapshot(rawFields: fields).merging(overrides: overrides)
        }
        return overrides.isEmpty ? nil : ConfigSnapshot(rawFields: overrides, appliedOverrides: overrides)
    }
}

private struct SpecializedSpecParams {
    let base: InferredModelSpec
    let topology: CheckpointTopology
    let remainingUnmapped: [String]
    let dModel: Int
    let numLayers: Int
    let nHeads: Int
    let intermediateSize: Int
    let normKind: NormKind
    let tower: MultimodalTowerSpec
}

extension ArchitectureIntrospector {
    func refineSAM3OrBodySpec(
        _ base: InferredModelSpec,
        topology: CheckpointTopology,
        config: ConfigSnapshot?
    ) -> InferredModelSpec {
        let modelType = config?.modelType?.lowercased() ?? ""
        let isSAM3 = SAM3TopologyCatalog.sam3ModelTypes.contains(modelType)
            || hasSAM3Markers(in: topology.allTensors)
        if isSAM3 {
            return buildSAM3InferredSpec(base, topology: topology, config: config)
        }
        let isSAM3DBody = SAM3TopologyCatalog.sam3DBodyModelTypes.contains(modelType)
            || hasSAM3DBodyMarkers(in: topology.allTensors)
        if isSAM3DBody {
            return buildSAM3DBodyInferredSpec(base, topology: topology, config: config)
        }
        return base
    }

    private func hasSAM3Markers(in tensors: [TensorDescriptor]) -> Bool {
        tensors.contains { tensor in
            let parts = tensor.normalizedPath.split(separator: ".").map { $0.lowercased() }
            guard let first = parts.first else { return false }
            return first == "detector_model" || first == "tracker_model" || first == "tracker_neck"
                || first == "memory_attention" || first == "memory_encoder"
        }
    }

    private func hasSAM3DBodyMarkers(in tensors: [TensorDescriptor]) -> Bool {
        tensors.contains { tensor in
            let first = tensor.normalizedPath.split(separator: ".").first.map { $0.lowercased() } ?? ""
            return first == "head_pose" || first == "init_to_token_mhr" || first == "ray_cond_emb"
        }
    }

    private func buildSAM3InferredSpec(
        _ base: InferredModelSpec,
        topology: CheckpointTopology,
        config: ConfigSnapshot?
    ) -> InferredModelSpec {
        let recognized = Set(base.unmappedTensors.filter { isRecognizedSAM3Tensor($0, topology: topology) })
        let remaining = base.unmappedTensors.filter { !recognized.contains($0) }
        let stats = extractSAM3Stats(topology: topology, config: config)
        let dModel = stats.visionDim
        let tower = MultimodalTowerSpec(
            modality: .vision,
            prefix: "vision_encoder",
            layerCount: stats.visionLayers,
            hiddenSize: dModel,
            hasProjector: true,
            details: .vision(patchSize: stats.patchSize)
        )
        return assembleSpecializedSpec(
            SpecializedSpecParams(
                base: base, topology: topology, remainingUnmapped: remaining,
                dModel: dModel, numLayers: stats.totalLayers, nHeads: stats.numHeads,
                intermediateSize: stats.intermediateSize, normKind: .layerNorm, tower: tower
            )
        )
    }

    private func buildSAM3DBodyInferredSpec(
        _ base: InferredModelSpec,
        topology: CheckpointTopology,
        config: ConfigSnapshot?
    ) -> InferredModelSpec {
        let recognized = Set(base.unmappedTensors.filter { isRecognizedSAM3DBodyTensor($0, topology: topology) })
        let remaining = base.unmappedTensors.filter { !recognized.contains($0) }
        let stats = extractSAM3DBodyStats(topology: topology, config: config)
        let dModel = stats.backboneDim
        let tower = MultimodalTowerSpec(
            modality: .vision,
            prefix: "backbone",
            layerCount: stats.backboneLayers,
            hiddenSize: dModel,
            hasProjector: true,
            details: .vision(patchSize: stats.patchSize)
        )
        return assembleSpecializedSpec(
            SpecializedSpecParams(
                base: base, topology: topology, remainingUnmapped: remaining,
                dModel: dModel, numLayers: stats.backboneLayers + stats.decoderLayers, nHeads: stats.backboneHeads,
                intermediateSize: stats.backboneIntermediate, normKind: .layerNorm, tower: tower
            )
        )
    }

    private func isRecognizedSAM3Tensor(_ name: String, topology: CheckpointTopology) -> Bool {
        guard let desc = topology.allTensors.first(where: { $0.name == name }) else { return false }
        let clean = stripQuantSuffix(desc.normalizedPath)
        let parts = stripLeafSuffix(clean).base.split(separator: ".").map { $0.lowercased() }
        guard let first = parts.first, SAM3TopologyCatalog.sam3Roots.contains(first) else { return false }
        return SAM3TopologyCatalog.sam3Leaves.contains(specializedLeaf(parts))
    }

    private func isRecognizedSAM3DBodyTensor(_ name: String, topology: CheckpointTopology) -> Bool {
        guard let desc = topology.allTensors.first(where: { $0.name == name }) else { return false }
        let clean = stripQuantSuffix(desc.normalizedPath)
        let parts = stripLeafSuffix(clean).base.split(separator: ".").map { $0.lowercased() }
        guard let first = parts.first, SAM3TopologyCatalog.sam3DBodyRoots.contains(first) else { return false }
        return SAM3TopologyCatalog.sam3DBodyLeaves.contains(specializedLeaf(parts))
    }

    private func specializedLeaf(_ parts: [String]) -> String {
        guard let last = parts.last else { return "" }
        if Int(last) != nil, let prev = parts.dropLast().last {
            return Int(prev) != nil ? (parts.dropLast(2).last ?? prev) : prev
        }
        return last
    }

    private func layerContainerIndex(in parts: [String]) -> Int? {
        guard let pos = parts.firstIndex(where: { $0 == "layer" || $0 == "layers" || $0 == "blocks" }),
              pos + 1 < parts.count
        else { return nil }
        return Int(parts[pos + 1])
    }
}

extension ArchitectureIntrospector {
    private func extractSAM3Stats(
        topology: CheckpointTopology,
        config: ConfigSnapshot?
    ) -> (visionDim: Int, visionLayers: Int, totalLayers: Int, numHeads: Int, intermediateSize: Int, patchSize: Int) {
        let det = IntrospectorConfigReader.object(forKey: "detector_config", in: config)
        let vis = det?["vision_config"]?.objectValue ?? IntrospectorConfigReader.object(forKey: "vision_config", in: config)
        let bb = vis?["backbone_config"]?.objectValue
        let trk = IntrospectorConfigReader.object(forKey: "tracker_config", in: config)
        var layerIndices: Set<Int> = []
        var memIndices: Set<Int> = []
        var patchSize = bb?["patch_size"]?.intValue ?? 14
        var hiddenDim = bb?["hidden_size"]?.intValue ?? 0
        for tensor in topology.allTensors {
            let parts = stripQuantSuffix(tensor.normalizedPath).split(separator: ".").map { $0.lowercased() }
            if let lIdx = parts.firstIndex(of: "layers"), lIdx + 1 < parts.count, let idx = Int(parts[lIdx + 1]) {
                if parts.contains("memory_attention") { memIndices.insert(idx) }
                else { layerIndices.insert(idx) }
            }
            if hiddenDim == 0, parts.contains("patch_embeddings"), tensor.shape.count >= 4 {
                hiddenDim = tensor.shape[0]
                patchSize = min(tensor.shape[1], tensor.shape[3]) == 3 ? max(tensor.shape[1], tensor.shape[2]) : tensor.shape.last ?? patchSize
            }
        }
        let vDim = hiddenDim > 0 ? hiddenDim : 1024
        let vLayers = max(layerIndices.count, bb?["num_hidden_layers"]?.intValue ?? 1)
        let mLayers = max(memIndices.count, trk?["memory_attention_num_layers"]?.intValue ?? 1)
        let heads = bb?["num_attention_heads"]?.intValue ?? max(1, vDim / 64)
        let inter = bb?["intermediate_size"]?.intValue ?? vDim * 4
        return (vDim, vLayers, vLayers + mLayers, heads, inter, patchSize)
    }

    private func extractSAM3DBodyStats(
        topology: CheckpointTopology,
        config: ConfigSnapshot?
    ) -> (backboneDim: Int, backboneLayers: Int, decoderLayers: Int, backboneHeads: Int, backboneIntermediate: Int, patchSize: Int) {
        let bb = IntrospectorConfigReader.object(forKey: "backbone_config", in: config)
        let dec = IntrospectorConfigReader.object(forKey: "decoder_config", in: config)
        var bbIndices: Set<Int> = []
        var decIndices: Set<Int> = []
        var hiddenDim = bb?["hidden_size"]?.intValue ?? 0
        var patchSize = bb?["patch_size"]?.intValue ?? 16
        for tensor in topology.allTensors {
            let parts = stripQuantSuffix(tensor.normalizedPath).split(separator: ".").map { $0.lowercased() }
            if let idx = layerContainerIndex(in: parts) {
                if parts.first == "backbone" || parts.first == "encoder" { bbIndices.insert(idx) }
                else if parts.first == "decoder" { decIndices.insert(idx) }
            }
            if hiddenDim == 0, parts.contains(where: { $0 == "patch_embeddings" || $0 == "patch_embed" }), tensor.shape.count >= 4 {
                hiddenDim = tensor.shape[0]
                patchSize = tensor.shape[2]
            }
        }
        let dim = hiddenDim > 0 ? hiddenDim : 1280
        let bLayers = max(bbIndices.count, bb?["num_hidden_layers"]?.intValue ?? 1)
        let dLayers = max(decIndices.count, dec?["depth"]?.intValue ?? 1)
        let heads = bb?["num_attention_heads"]?.intValue ?? max(1, dim / 64)
        let inter = bb?["intermediate_size"]?.intValue ?? dim * 4
        return (dim, bLayers, dLayers, heads, inter, patchSize)
    }

    private func assembleSpecializedSpec(_ params: SpecializedSpecParams) -> InferredModelSpec {
        let dims = ModelDimensionsSpec(
            vocabSize: params.base.dimensions.vocabSize,
            dModel: params.dModel,
            numLayers: max(params.base.dimensions.numLayers, params.numLayers),
            intermediateSize: params.intermediateSize,
            limits: params.base.dimensions.limits
        )
        let emb = EmbeddingsAndHeadSpec(
            hasTokenEmbeddings: params.base.embeddingsAndHead.hasTokenEmbeddings,
            hasLMHead: params.base.embeddingsAndHead.hasLMHead,
            hasFinalNorm: true,
            finalNormKind: params.normKind,
            hasPerLayerEmbeddings: false,
            hasHyperConnectionMixer: false
        )
        let norms = ModelNormProfile(primaryNorm: params.normKind, placements: [.postAttention, .postFeedforward], eps: 1e-6)
        let components = buildSpecializedComponents(params)
        let totalCount = max(1, params.topology.allTensors.count)
        let conf = Double(max(0, totalCount - params.remainingUnmapped.count)) / Double(totalCount)
        let diag: ArchitectureDiagnostic? = params.remainingUnmapped.isEmpty
            ? nil
            : buildDiagnostic(unmapped: params.remainingUnmapped, registryOverride: params.base.outcome.registryOverride)
        let mode: ArchitectureResolutionMode = params.base.outcome.registryOverride != nil
            ? .registryOverride
            : (params.remainingUnmapped.isEmpty ? .composedNative : .exoticIRFallbackRequired)
        let outcome = ArchitectureInspectionOutcome(
            confidence: conf,
            unmappedTensors: params.remainingUnmapped,
            diagnostic: diag,
            registryOverride: params.base.outcome.registryOverride,
            resolvedExecutionPath: mode
        )
        return InferredModelSpec(backbone: ArchitectureBackbone(dimensions: dims, embeddingsAndHead: emb, norms: norms), components: components, quantization: params.topology.quantization, outcome: outcome)
    }

    private func buildSpecializedComponents(_ params: SpecializedSpecParams) -> ArchitectureComponents {
        let headDim = max(1, params.dModel / max(1, params.nHeads))
        let geom = AttentionGeometry(dModel: params.dModel, nHeads: params.nHeads, nKV: params.nHeads, headDim: headDim, globalHeadDim: nil)
        let feats = AttentionFeatures(
            hasOutputGate: false,
            hasAttentionBias: true,
            qkNorm: QKNormSpec(),
            slidingWindow: nil,
            positionalEncoding: PositionalEncodingSpec(kind: .rope, ropeTheta: 10_000.0, partialRotaryFactor: 1.0),
            mlaDims: nil
        )
        let indices = Array(0 ..< max(1, params.numLayers))
        let attn = AttentionSpec(variant: .mha, projectionLayout: .splitQKV, geometry: geom, features: feats, layerIndices: indices)
        let mlp = MLPSpec(variant: .standard, layout: .twoLayerStandard, intermediateSize: params.intermediateSize, hasBias: true, hasDoubleWideLayers: false, layerIndices: indices)
        let schedule = indices.map { idx in
            LayerArchitectureSpec(
                layerIndex: idx,
                components: LayerComponentKinds(mixerKind: .attention, attentionVariant: .mha, recurrenceKind: nil, normKind: params.normKind, mlpVariant: .standard),
                capabilities: LayerCapabilities(headDim: headDim)
            )
        }
        var towers = params.base.multimodalTowers.filter { $0.prefix != params.tower.prefix && $0.modality != .audio }
        towers.append(params.tower)
        return ArchitectureComponents(attention: attn, recurrence: nil, mlp: mlp, moe: nil, layerSchedule: schedule, multimodalTowers: towers)
    }
}
