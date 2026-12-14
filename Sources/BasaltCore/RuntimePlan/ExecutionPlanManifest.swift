import Foundation

public struct ExecutionPlanOptions: Sendable, Equatable, Codable {
    public var modelIdentifier: String?
    public var maxContextLength: Int
    public var prefillChunkSize: Int
    public var promptTokens: Int
    public var batchSlots: Int
    public var kvPrecisionArgument: String?
    public var l2DiskCapacityBytes: Int64 = 0
    public var existingReservedBytes: Int64 = 0
    public var targetBitBudget: Double?
    public var preferGatedDeltaFastPath: Bool = true
    public var preferFusedMoERouter: Bool = true
    public var safetyFactorOverride: Double?

    public init(
        modelIdentifier: String? = nil, maxContextLength: Int = 4096, prefillChunkSize: Int = 512,
        promptTokens: Int = 512, batchSlots: Int = 1, kvPrecisionArgument: String? = nil
    ) {
        (self.modelIdentifier, self.maxContextLength, self.prefillChunkSize) = (modelIdentifier, maxContextLength, prefillChunkSize)
        (self.promptTokens, self.batchSlots, self.kvPrecisionArgument) = (promptTokens, batchSlots, kvPrecisionArgument)
    }

    public mutating func applyOverrides(_ overrides: [String: TopologyConfigValue], sourcePath: String = "profile.yaml") throws(BasaltError) {
        let fb = overrides["profile"]?.objectValue ?? overrides["runtime"]?.objectValue ?? overrides["uma"]?.objectValue ?? [:]
        if let v = try checkedInt(["max_context_length", "context_length"], min: 1, overrides, fb, path: sourcePath) { maxContextLength = v }
        if let v = try checkedInt(["prefill_chunk_size", "chunk_size"], min: 1, overrides, fb, path: sourcePath) { prefillChunkSize = v }
        if let v = try checkedInt(["prompt_tokens"], min: 1, overrides, fb, path: sourcePath) { promptTokens = v }
        if let v = try checkedInt(["batch_slots"], min: 1, overrides, fb, path: sourcePath) { batchSlots = v }
        try applyExtraOverrides(overrides, fallback: fb, sourcePath: sourcePath)
    }

    private mutating func applyExtraOverrides(
        _ overrides: [String: TopologyConfigValue], fallback: [String: TopologyConfigValue], sourcePath: String
    ) throws(BasaltError) {
        if let kv = readValue(["kv_precision", "kv_bits"], overrides, fallback)?.stringValue { kvPrecisionArgument = kv }
        if let l2 = try checkedInt(["l2_disk_capacity_bytes"], min: 0, overrides, fallback, path: sourcePath) { l2DiskCapacityBytes = Int64(l2) }
        if let res = try checkedInt(["existing_reserved_bytes"], min: 0, overrides, fallback, path: sourcePath) { existingReservedBytes = Int64(res) }
        if let budget = try positiveDouble(["target_bit_budget", "max_bits_per_weight"], overrides, fallback, path: sourcePath) { targetBitBudget = budget }
        if let gamma = try positiveDouble(["safety_factor", "gamma"], overrides, fallback, path: sourcePath) {
            guard gamma <= 1.0 else { throw .modelConfigurationInvalid(path: sourcePath, reason: "safety_factor must be in (0, 1]") }
            safetyFactorOverride = gamma
        }
        if let gdn = readValue(["prefer_gated_delta_fast_path"], overrides, fallback)?.boolValue { preferGatedDeltaFastPath = gdn }
        if let moe = readValue(["prefer_fused_moe_router"], overrides, fallback)?.boolValue { preferFusedMoERouter = moe }
    }

    private func checkedInt(
        _ keys: [String], min lower: Int, _ primary: [String: TopologyConfigValue], _ fallback: [String: TopologyConfigValue], path: String
    ) throws(BasaltError) -> Int? {
        guard let v = readValue(keys, primary, fallback)?.intValue else { return nil }
        guard v >= lower else { throw .modelConfigurationInvalid(path: path, reason: "\(keys[0]) must be >= \(lower)") }
        return v
    }

    private func positiveDouble(
        _ keys: [String], _ primary: [String: TopologyConfigValue], _ fallback: [String: TopologyConfigValue], path: String
    ) throws(BasaltError) -> Double? {
        guard let v = readValue(keys, primary, fallback)?.doubleValue else { return nil }
        guard v.isFinite, v > 0 else { throw .modelConfigurationInvalid(path: path, reason: "\(keys[0]) must be positive") }
        return v
    }

    private func readValue(
        _ keys: [String], _ primary: [String: TopologyConfigValue], _ fallback: [String: TopologyConfigValue]
    ) -> TopologyConfigValue? {
        for key in keys { if let val = primary[key] ?? fallback[key] { return val } }
        return nil
    }
}

public struct ExecutionPlanModelSummary: Sendable, Equatable, Codable {
    public let modelIdentifier, checkpointPath, architectureFamily, resolutionMode: String
    public let layerCount, dModel, attentionLayerCount, recurrenceLayerCount, hybridLayerCount, feedForwardOnlyLayerCount: Int
    public let vocabSize, moeExpertCount, moeTopK: Int?
    public let attentionVariant, recurrenceKind: String?
    public let moeSharedExpertCount, moeLayerCount, unmappedTensorCount: Int
    public let multimodalTowers: [String]
    public let confidence: Double
    public let totalParameters, activeParameters: Int64

    enum CodingKeys: String, CodingKey {
        case modelIdentifier = "model_identifier", checkpointPath = "checkpoint_path"
        case architectureFamily = "architecture_family", resolutionMode = "resolution_mode"
        case layerCount = "layer_count", dModel = "d_model", vocabSize = "vocab_size"
        case attentionLayerCount = "attention_layer_count", recurrenceLayerCount = "recurrence_layer_count"
        case hybridLayerCount = "hybrid_layer_count", feedForwardOnlyLayerCount = "feed_forward_only_layer_count"
        case attentionVariant = "attention_variant", recurrenceKind = "recurrence_kind"
        case moeExpertCount = "moe_expert_count", moeTopK = "moe_top_k"
        case moeSharedExpertCount = "moe_shared_expert_count", moeLayerCount = "moe_layer_count"
        case multimodalTowers = "multimodal_towers", confidence
        case unmappedTensorCount = "unmapped_tensor_count"
        case totalParameters = "total_parameters", activeParameters = "active_parameters"
    }
}

public struct ExecutionPlanKernelSummary: Sendable, Equatable, Codable {
    public let attentionKernel, recurrenceKernel, moeDispatchKernel: String?
    public let gatedDeltaFastPath: Bool
    public let quantizedGemmModes, activeKernels: [String]
    public let macaqDescriptorCount, flatQuantDescriptorCount, lirQuantDescriptorCount: Int

    enum CodingKeys: String, CodingKey {
        case attentionKernel = "attention_kernel", gatedDeltaFastPath = "gated_delta_fast_path"
        case recurrenceKernel = "recurrence_kernel", moeDispatchKernel = "moe_dispatch_kernel"
        case quantizedGemmModes = "quantized_gemm_modes"
        case macaqDescriptorCount = "macaq_descriptor_count"
        case flatQuantDescriptorCount = "flat_quant_descriptor_count"
        case lirQuantDescriptorCount = "lir_quant_descriptor_count"
        case activeKernels = "active_kernels"
    }
}

public struct ExecutionPlanUMASummary: Sendable, Equatable, Codable {
    public let chipModel, platform, fitVerdict: String
    public let availableBytes, gammaBudgetBytes, ceilingBytes, weightsBytes: Int64
    public let attentionKVBytes, recurrentStateBytes, kvPoolBytes: Int64
    public let tieredKVL0Bytes, tieredKVL1Bytes, tieredKVL2Bytes: Int64
    public let activationsBytes, scratchBytes, totalRequiredBytes, headroomBytes: Int64
    public let gamma: Double
    public let maxContextLength, maxAdmissibleContextTokens: Int
    public let fits: Bool
    public let refusalReason: String?

    enum CodingKeys: String, CodingKey {
        case chipModel = "chip_model", platform, availableBytes = "available_bytes", gamma
        case gammaBudgetBytes = "gamma_budget_bytes", ceilingBytes = "ceiling_bytes"
        case weightsBytes = "weights_bytes", attentionKVBytes = "attention_kv_bytes"
        case recurrentStateBytes = "recurrent_state_bytes", kvPoolBytes = "kv_pool_bytes"
        case tieredKVL0Bytes = "tiered_kv_l0_bytes", tieredKVL1Bytes = "tiered_kv_l1_bytes"
        case tieredKVL2Bytes = "tiered_kv_l2_bytes", activationsBytes = "activations_bytes"
        case scratchBytes = "scratch_bytes", totalRequiredBytes = "total_required_bytes"
        case headroomBytes = "headroom_bytes", maxContextLength = "max_context_length"
        case maxAdmissibleContextTokens = "max_admissible_context_tokens"
        case fits, fitVerdict = "fit_verdict", refusalReason = "refusal_reason"
    }
}

public struct ExecutionPlanLayerQuantization: Sendable, Equatable, Codable {
    public let layerIndex, tensorCount: Int
    public let groupSize: Int?
    public let scheme: String
    public let bits, estimatedSQNRDb: Double
    public let weightBytes: Int64
    public let bitBudgetCompliant: Bool

    enum CodingKeys: String, CodingKey {
        case layerIndex = "layer_index", scheme, bits, groupSize = "group_size"
        case tensorCount = "tensor_count", weightBytes = "weight_bytes"
        case estimatedSQNRDb = "estimated_sqnr_db", bitBudgetCompliant = "bit_budget_compliant"
    }
}

public struct ExecutionPlanQuantizationSummary: Sendable, Equatable, Codable {
    public let primaryScheme: String
    public let effectiveWeightBits, meanEstimatedSQNRDb, minEstimatedSQNRDb: Double
    public let targetBitBudget: Double?
    public let bitBudgetCompliant: Bool
    public let layers: [ExecutionPlanLayerQuantization]

    enum CodingKeys: String, CodingKey {
        case primaryScheme = "primary_scheme", effectiveWeightBits = "effective_weight_bits"
        case targetBitBudget = "target_bit_budget"
        case meanEstimatedSQNRDb = "mean_estimated_sqnr_db", minEstimatedSQNRDb = "min_estimated_sqnr_db"
        case bitBudgetCompliant = "bit_budget_compliant", layers
    }
}

public struct ExecutionPlanSpeculativeSummary: Sendable, Equatable, Codable {
    public let draftHeadDetected, specTrOTCompatible, eagle3Compatible: Bool
    public let detectedDraftKind: String?
    public let compatibleTapLayers: [Int]
    public let supportedMethods: [String]

    enum CodingKeys: String, CodingKey {
        case draftHeadDetected = "draft_head_detected", detectedDraftKind = "detected_draft_kind"
        case specTrOTCompatible = "spec_tr_ot_compatible", eagle3Compatible = "eagle3_compatible"
        case compatibleTapLayers = "compatible_tap_layers", supportedMethods = "supported_methods"
    }
}

public struct ExecutionPlanPerformanceBounds: Sendable, Equatable, Codable {
    public let promptTokens: Int
    public let memoryBandwidthGBs, peakComputeTFLOPS, prefillMs, prefillTokPerSec, itlMsPerToken, decodeTokPerSec: Double
    public let activeWeightBytes, decodeKVReadBytes: Int64
    public let prefillRegime: String

    enum CodingKeys: String, CodingKey {
        case promptTokens = "prompt_tokens", memoryBandwidthGBs = "memory_bandwidth_gbs"
        case peakComputeTFLOPS = "peak_compute_tflops", activeWeightBytes = "active_weight_bytes"
        case decodeKVReadBytes = "decode_kv_read_bytes", prefillMs = "prefill_ms"
        case prefillTokPerSec = "prefill_tok_per_sec", itlMsPerToken = "itl_ms_per_token"
        case decodeTokPerSec = "decode_tok_per_sec", prefillRegime = "prefill_regime"
    }
}

public struct ExecutionPlanManifest: Sendable, Equatable, Codable {
    public static let currentSchemaVersion = "1.0.0"

    public let schemaVersion: String
    public let model: ExecutionPlanModelSummary
    public let kernels: ExecutionPlanKernelSummary
    public let uma: ExecutionPlanUMASummary
    public let quantization: ExecutionPlanQuantizationSummary
    public let speculative: ExecutionPlanSpeculativeSummary
    public let performance: ExecutionPlanPerformanceBounds

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case model, kernels, uma, quantization, speculative, performance
    }

    public func canonicalJSON() throws(BasaltError) -> String {
        String(decoding: try CanonicalManifestDigest.canonicalJSONData(self), as: UTF8.self)
    }

    public func sha256Digest() throws(BasaltError) -> String {
        try CanonicalManifestDigest.sha256Hex(of: self)
    }

    public func formatText() -> String {
        var lines = [
            "Basalt Dry-Run Execution Plan (schema \(schemaVersion))",
            "Model: \(model.modelIdentifier) [\(model.architectureFamily)] | path: \(model.checkpointPath)",
            "Topology: layers=\(model.layerCount) (attn=\(model.attentionLayerCount), rec=\(model.recurrenceLayerCount), "
                + "hybrid=\(model.hybridLayerCount), ffn=\(model.feedForwardOnlyLayerCount)) d_model=\(model.dModel) "
                + "confidence=\(String(format: "%.4f", model.confidence)) unmapped=\(model.unmappedTensorCount)",
        ]
        if let experts = model.moeExpertCount {
            lines.append("MoE: experts=\(experts) top_k=\(model.moeTopK ?? 2) shared=\(model.moeSharedExpertCount) layers=\(model.moeLayerCount)")
        }
        if !model.multimodalTowers.isEmpty { lines.append("Towers: \(model.multimodalTowers.joined(separator: ", "))") }
        lines.append("Kernels: \(kernels.activeKernels.joined(separator: ", ")) | GEMM=[\(kernels.quantizedGemmModes.joined(separator: ", "))]")
        lines.append(formatUMALine())
        lines.append(formatQuantAndSpecLines())
        lines.append(formatPerfLine())
        return lines.joined(separator: "\n")
    }

    private func formatUMALine() -> String {
        var text = "UMA [\(uma.chipModel)/\(uma.platform)]: \(uma.fitVerdict) | ceiling=\(formatRAMBytes(uma.ceilingBytes)) "
            + "(avail=\(formatRAMBytes(uma.availableBytes)), gamma=\(String(format: "%.2f", uma.gamma))) "
            + "required=\(formatRAMBytes(uma.totalRequiredBytes)) headroom=\(formatRAMBytes(uma.headroomBytes))\n"
            + "  Weights=\(formatRAMBytes(uma.weightsBytes)) KV(L0=\(formatRAMBytes(uma.tieredKVL0Bytes)) "
            + "L1=\(formatRAMBytes(uma.tieredKVL1Bytes)) L2=\(formatRAMBytes(uma.tieredKVL2Bytes))) "
            + "Act=\(formatRAMBytes(uma.activationsBytes)) Scratch=\(formatRAMBytes(uma.scratchBytes)) MaxCtx=\(uma.maxAdmissibleContextTokens)"
        if let reason = uma.refusalReason { text += "\n  Refusal: \(reason)" }
        return text
    }

    private func formatQuantAndSpecLines() -> String {
        let tapDesc = speculative.compatibleTapLayers.map(String.init).joined(separator: ",")
        return "Quantization: \(quantization.primaryScheme) eff_bits=\(String(format: "%.2f", quantization.effectiveWeightBits)) "
            + "mean_sqnr=\(String(format: "%.1f", quantization.meanEstimatedSQNRDb))dB "
            + "min_sqnr=\(String(format: "%.1f", quantization.minEstimatedSQNRDb))dB "
            + "compliant=\(quantization.bitBudgetCompliant) layers=\(quantization.layers.count)\n"
            + "Speculative: methods=[\(speculative.supportedMethods.joined(separator: ", "))] "
            + "draft_detected=\(speculative.draftHeadDetected) tap_layers=[\(tapDesc)]"
    }

    private func formatPerfLine() -> String {
        "Bounds (\(performance.promptTokens) tok, \(String(format: "%.0f", performance.memoryBandwidthGBs)) GB/s, "
            + "\(String(format: "%.1f", performance.peakComputeTFLOPS)) TFLOPS): "
            + "TTFT=\(String(format: "%.2f", performance.prefillMs))ms (\(performance.prefillRegime)) "
            + "ITL=\(String(format: "%.2f", performance.itlMsPerToken))ms Decode=\(String(format: "%.1f", performance.decodeTokPerSec)) tok/s"
    }

    public static func jsonSchemaString() -> String {
        ExecutionPlanJSONSchema.render()
    }
}

public enum ExecutionPlanBuilder {
    public static func build(
        topology: CheckpointTopology,
        config: ConfigSnapshot? = nil,
        hardware: HardwareProfile = HardwareProfile.current(),
        yamlProfile: String? = nil,
        options: ExecutionPlanOptions = ExecutionPlanOptions()
    ) throws(BasaltError) -> ExecutionPlanManifest {
        let overrides: [String: TopologyConfigValue]
        if let yamlProfile {
            overrides = try TensorTopologyScanner.parseYAMLOverrides(yamlProfile)
        } else {
            overrides = [:]
        }
        return try build(topology: topology, config: config, hardware: hardware, profileOverrides: overrides, options: options)
    }

    public static func build(
        topology: CheckpointTopology,
        config: ConfigSnapshot? = nil,
        hardware: HardwareProfile = HardwareProfile.current(),
        profileOverrides: [String: TopologyConfigValue],
        options: ExecutionPlanOptions = ExecutionPlanOptions()
    ) throws(BasaltError) -> ExecutionPlanManifest {
        var resolvedOptions = options
        try resolvedOptions.applyOverrides(profileOverrides, sourcePath: topology.sourcePath)
        let base = config ?? topology.config
        let mergedConfig = profileOverrides.isEmpty ? base : (base?.merging(overrides: profileOverrides) ?? ConfigSnapshot(rawFields: profileOverrides, appliedOverrides: profileOverrides))
        let spec = ArchitectureIntrospector().inspect(topology, config: mergedConfig)
        let hw = resolvedOptions.safetyFactorOverride.map {
            HardwareProfile(platform: hardware.platform, gpu: hardware.gpu, memory: hardware.memory, safetyFactor: $0)
        } ?? hardware
        let kvPrecision = try parseKVPrecision(resolvedOptions.kvPrecisionArgument, path: topology.sourcePath)
        let plan = UMACapacityPlanner.plan(spec: spec, hardware: hw, request: makeCapacityRequest(options: resolvedOptions, kvPrecision: kvPrecision))
        let modelSummary = buildModelSummary(topology: topology, config: mergedConfig, spec: spec, options: resolvedOptions)
        let kernelSummary = buildKernelSummary(topology: topology, spec: spec, options: resolvedOptions)
        let umaSummary = buildUMASummary(hardware: hw, plan: plan)
        let quantSummary = buildQuantSummary(topology: topology, config: mergedConfig, spec: spec, plan: plan, options: resolvedOptions)
        let specSummary = buildSpeculativeSummary(spec: spec, layerCount: modelSummary.layerCount)
        let perfBounds = buildPerformanceBounds(
            spec: spec, hardware: hw, plan: plan,
            modelSummary: modelSummary, kvPrecision: kvPrecision, options: resolvedOptions
        )
        return ExecutionPlanManifest(
            schemaVersion: ExecutionPlanManifest.currentSchemaVersion,
            model: modelSummary, kernels: kernelSummary, uma: umaSummary,
            quantization: quantSummary, speculative: specSummary, performance: perfBounds
        )
    }

    private static func parseKVPrecision(_ argument: String?, path: String) throws(BasaltError) -> KVPrecision? {
        guard let argument, !argument.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
        guard let parsed = KVPrecision(argument: argument) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported kv_precision '\(argument)'")
        }
        return parsed
    }

    private static func makeCapacityRequest(options: ExecutionPlanOptions, kvPrecision: KVPrecision?) -> UMACapacityRequest {
        var req = UMACapacityRequest(
            maxContextLength: max(1, options.maxContextLength), kvPrecision: kvPrecision,
            prefillChunkSize: max(1, options.prefillChunkSize), batchSlots: max(1, options.batchSlots),
            l2DiskCapacityBytes: max(0, options.l2DiskCapacityBytes), existingReservedBytes: max(0, options.existingReservedBytes)
        )
        if let budget = options.targetBitBudget { req.weightBitsOverride = budget }
        return req
    }
}

extension ExecutionPlanBuilder {
    private static func buildModelSummary(
        topology: CheckpointTopology, config: ConfigSnapshot?, spec: InferredModelSpec, options: ExecutionPlanOptions
    ) -> ExecutionPlanModelSummary {
        let layers = spec.layerSchedule
        let attnCount = layers.filter { $0.mixerKind == .attention }.count
        let recCount = layers.filter { $0.mixerKind == .recurrence }.count
        let hybridCount = layers.filter { $0.mixerKind == .hybridParallel }.count
        let ffnCount = layers.filter { $0.mixerKind == .feedForwardOnly }.count
        let moeLayers = layers.filter(\.isMoE).count
        let totalParams = UMACapacityPlanner.totalParameterCount(spec: spec)
        let activeParams = computeActiveParameters(spec: spec, totalParams: totalParams, moeLayers: moeLayers)
        let dirName = URL(fileURLWithPath: topology.sourcePath).lastPathComponent
        return ExecutionPlanModelSummary(
            modelIdentifier: options.modelIdentifier ?? (dirName.isEmpty ? topology.sourcePath : dirName),
            checkpointPath: topology.sourcePath,
            architectureFamily: resolveArchitectureFamily(config: config, spec: spec, hasHybrid: (recCount > 0 && attnCount > 0) || hybridCount > 0),
            resolutionMode: spec.resolvedExecutionPath.rawValue,
            layerCount: max(spec.dimensions.numLayers, layers.count), dModel: spec.dimensions.dModel,
            attentionLayerCount: attnCount, recurrenceLayerCount: recCount, hybridLayerCount: hybridCount, feedForwardOnlyLayerCount: ffnCount,
            vocabSize: spec.dimensions.vocabSize,
            moeExpertCount: spec.moe?.numExperts, moeTopK: spec.moe?.numExpertsPerToken,
            attentionVariant: spec.attention?.variant.rawValue, recurrenceKind: spec.recurrence?.kind.rawValue,
            moeSharedExpertCount: spec.moe?.numSharedExperts ?? 0, moeLayerCount: moeLayers,
            unmappedTensorCount: spec.unmappedTensors.count,
            multimodalTowers: spec.multimodalTowers.map(\.modality.rawValue).sorted(),
            confidence: cleanFinite(spec.confidence),
            totalParameters: totalParams, activeParameters: activeParams
        )
    }

    private static func resolveArchitectureFamily(config: ConfigSnapshot?, spec: InferredModelSpec, hasHybrid: Bool) -> String {
        if let mt = config?.modelType, !mt.isEmpty { return mt }
        if let arch = config?.architectures.first, !arch.isEmpty { return arch }
        if hasHybrid { return "hybrid_transformer" }
        if spec.moe != nil { return "moe_transformer" }
        if spec.attention?.variant == .mla { return "mla_transformer" }
        if let rec = spec.recurrence { return rec.kind.rawValue }
        return "transformer"
    }

    private static func computeActiveParameters(spec: InferredModelSpec, totalParams: Int64, moeLayers: Int) -> Int64 {
        guard let moe = spec.moe, moe.numExperts > 1, moeLayers > 0 else { return totalParams }
        let d = Int64(max(1, spec.dimensions.dModel))
        let inter = Int64(max(1, moe.moeIntermediateSize ?? spec.mlp?.intermediateSize ?? spec.dimensions.intermediateSize ?? Int(d) * 2))
        let mats: Int64 = (spec.mlp?.variant ?? .swiglu) == .standard ? 2 : 3
        let topK = Int64(max(1, min(moe.numExperts, moe.numExpertsPerToken ?? 2)))
        let inactivePerLayer = (Int64(moe.numExperts) - topK) * mats * d * inter
        return max(0, totalParams - Int64(moeLayers) * inactivePerLayer)
    }

    private static func buildKernelSummary(
        topology: CheckpointTopology, spec: InferredModelSpec, options: ExecutionPlanOptions
    ) -> ExecutionPlanKernelSummary {
        let attnKernel: String? = spec.attention.map { $0.variant == .mla ? "mla_latent" : "sdpa_\($0.variant.rawValue)" }
        let isGDN = spec.recurrence?.kind == .gatedDeltaNet || spec.recurrence?.kind == .kda
        let gdnFast = isGDN && options.preferGatedDeltaFastPath
        let recKernel = spec.recurrence.map { ($0.kind == .gatedDeltaNet || $0.kind == .kda) ? (gdnFast ? "GatedDeltaFastPath" : "GatedDeltaReference") : $0.kind.rawValue }
        let moeKernel = spec.moe.map { $0.hasRouterCorrectionBias || !options.preferFusedMoERouter ? "sigmoid_bias_router" : "FusedMoERouterKernel" }
        let counts = countQuantDescriptors(tensors: topology.allTensors)
        let gemmModes = resolveGemmModes(spec: spec, counts: counts)
        let active = Set(([attnKernel, recKernel, moeKernel].compactMap { $0 }) + gemmModes).sorted()
        return ExecutionPlanKernelSummary(
            attentionKernel: attnKernel, recurrenceKernel: recKernel, moeDispatchKernel: moeKernel,
            gatedDeltaFastPath: gdnFast, quantizedGemmModes: gemmModes, activeKernels: active,
            macaqDescriptorCount: counts.macaq, flatQuantDescriptorCount: counts.flatQuant, lirQuantDescriptorCount: counts.lirQuant
        )
    }

    private static func countQuantDescriptors(tensors: [TensorDescriptor]) -> (macaq: Int, flatQuant: Int, lirQuant: Int) {
        var (mac, fq, lir): (Set<String>, Set<String>, Set<String>) = ([], [], [])
        for tensor in tensors {
            let p = tensor.normalizedPath
            if let b = stripSuffix(p, [".pre_scale", ".row_scale", ".levels", ".macaq_hadamard"]) { mac.insert(b) }
            if let b = stripSuffix(p, [".p1", ".p2", ".clip_bounds"]) { fq.insert(b) }
            if let b = stripSuffix(p, [".perm", ".givens_pairs", ".givens_angles", ".diag_scale"]) { lir.insert(b) }
        }
        return (mac.count, fq.count, lir.count)
    }

    private static func stripSuffix(_ path: String, _ suffixes: [String]) -> String? {
        for suffix in suffixes where path.hasSuffix(suffix) { return String(path.dropLast(suffix.count)) }
        return nil
    }

    private static func resolveGemmModes(spec: InferredModelSpec, counts: (macaq: Int, flatQuant: Int, lirQuant: Int)) -> [String] {
        var modes: Set<String> = []
        if counts.macaq > 0 || spec.quantization.hasMACaQTensors { modes.insert("macaq") }
        if counts.flatQuant > 0 || spec.quantization.hasFlatQuantTensors { modes.insert("flat_quant") }
        if counts.lirQuant > 0 || spec.quantization.hasLIRQuantTensors { modes.insert("lir_quant") }
        for scheme in spec.quantization.detectedSchemes where scheme != .none { modes.insert(scheme.rawValue) }
        if modes.isEmpty {
            let scheme = spec.quantization.primaryScheme
            modes.insert(scheme == .none ? "dense_\(spec.dimensions.torchDType?.lowercased() ?? "bf16")" : scheme.rawValue)
        }
        return modes.sorted()
    }
}

extension ExecutionPlanBuilder {
    private static func buildUMASummary(hardware: HardwareProfile, plan: UMACapacityPlan) -> ExecutionPlanUMASummary {
        ExecutionPlanUMASummary(
            chipModel: hardware.chipModel, platform: hardware.platform.rawValue, fitVerdict: plan.fits ? "fits" : "refused",
            availableBytes: plan.availableMemoryBytes, gammaBudgetBytes: plan.gammaBudgetBytes, ceilingBytes: plan.effectiveBudgetBytes,
            weightsBytes: plan.weightsBytes, attentionKVBytes: plan.attentionKVBytes, recurrentStateBytes: plan.recurrentStateBytes,
            kvPoolBytes: plan.kvPoolBytes, tieredKVL0Bytes: plan.poolCaps.l0CapacityBytes, tieredKVL1Bytes: plan.poolCaps.l1CapacityBytes,
            tieredKVL2Bytes: plan.poolCaps.l2CapacityBytes, activationsBytes: plan.activationsBytes, scratchBytes: plan.metalOverheadBytes,
            totalRequiredBytes: plan.totalRequiredBytes, headroomBytes: plan.headroomBytes, gamma: cleanFinite(plan.safetyFactor),
            maxContextLength: plan.maxContextLength, maxAdmissibleContextTokens: plan.poolCaps.maxAdmissibleContextTokens,
            fits: plan.fits, refusalReason: plan.refusalReason
        )
    }

    private static func buildQuantSummary(
        topology: CheckpointTopology, config: ConfigSnapshot?, spec: InferredModelSpec,
        plan: UMACapacityPlan, options: ExecutionPlanOptions
    ) -> ExecutionPlanQuantizationSummary {
        let budget = options.targetBitBudget
        let layers = topology.layerIndices.map { idx -> ExecutionPlanLayerQuantization in
            let tensors = topology.layers[idx] ?? []
            let hint = TensorTopologyScanner.detectQuantization(tensors: tensors, config: config)
            let layerScheme = hint.primaryScheme == .none ? spec.quantization.primaryScheme : hint.primaryScheme
            let bits = layerEffectiveBits(hint: hint, tensors: tensors, fallbackBits: plan.effectiveWeightBits, spec: spec)
            let bytes = tensors.reduce(Int64(0)) { $0 + $1.byteLength }
            return ExecutionPlanLayerQuantization(
                layerIndex: idx, tensorCount: tensors.count, groupSize: hint.groupSize ?? spec.quantization.groupSize,
                scheme: layerScheme.rawValue, bits: cleanFinite(bits),
                estimatedSQNRDb: cleanFinite(estimateSQNRDb(scheme: layerScheme, bits: bits)),
                weightBytes: bytes, bitBudgetCompliant: budget.map { bits <= $0 + 1e-6 } ?? true
            )
        }
        let sqnrs = layers.map(\.estimatedSQNRDb)
        let meanSQNR = sqnrs.isEmpty ? estimateSQNRDb(scheme: spec.quantization.primaryScheme, bits: plan.effectiveWeightBits)
            : sqnrs.reduce(0.0, +) / Double(sqnrs.count)
        let allCompliant = layers.allSatisfy(\.bitBudgetCompliant) && (budget.map { plan.effectiveWeightBits <= $0 + 1e-6 } ?? true)
        return ExecutionPlanQuantizationSummary(
            primaryScheme: spec.quantization.primaryScheme.rawValue, effectiveWeightBits: cleanFinite(plan.effectiveWeightBits),
            meanEstimatedSQNRDb: cleanFinite(meanSQNR), minEstimatedSQNRDb: cleanFinite(sqnrs.min() ?? meanSQNR),
            targetBitBudget: budget.map(cleanFinite), bitBudgetCompliant: allCompliant, layers: layers
        )
    }

    private static func layerEffectiveBits(
        hint: QuantizationMetadataHint, tensors: [TensorDescriptor], fallbackBits: Double, spec: InferredModelSpec
    ) -> Double {
        if hint.isQuantized {
            let baseSpec = InferredModelSpec(backbone: spec.backbone, components: spec.components, quantization: hint, outcome: spec.outcome)
            return UMACapacityPlanner.effectiveWeightBits(spec: baseSpec)
        }
        let dtypes = Set(tensors.map { $0.dtype.uppercased() })
        if dtypes.contains("F32") { return 32.0 }
        if dtypes.contains("F8_E4M3") || dtypes.contains("F8_E5M2") || dtypes.contains("FP8") { return 8.0 }
        if dtypes.contains("BF16") || dtypes.contains("F16") { return 16.0 }
        return fallbackBits
    }

    private static func estimateSQNRDb(scheme: QuantizationSchemeKind, bits: Double) -> Double {
        if bits >= 31.5 { return 144.0 }
        if bits >= 15.5 { return 48.2 }
        let baseBits = min(16.0, max(1.0, bits))
        let bonus: Double = switch scheme {
        case .macaq, .flatquant, .lirquant, .qtip: 1.5
        case .nvfp4, .mxfp4: 0.8
        default: 0.0
        }
        return (6.02 * baseBits + 1.76 + bonus).rounded(.toNearestOrEven)
    }

    private static func buildSpeculativeSummary(spec: InferredModelSpec, layerCount: Int) -> ExecutionPlanSpeculativeSummary {
        let draftTower = spec.multimodalTowers.first { $0.modality == .speculativeDraftHead }
        let specTrOK = layerCount >= 1 && (spec.dimensions.vocabSize ?? 0) > 0
        let eagleOK = layerCount >= 3 && spec.dimensions.dModel > 0
        let taps = layerCount >= 3 ? Array(Set([min(2, layerCount - 3), layerCount / 2, layerCount - 1])).sorted() : Array(0 ..< max(0, layerCount))
        var methods: [String] = []
        if eagleOK { methods.append("eagle3") }
        if specTrOK { methods.append("spec_tr_ot") }
        return ExecutionPlanSpeculativeSummary(
            draftHeadDetected: draftTower != nil, specTrOTCompatible: specTrOK, eagle3Compatible: eagleOK,
            detectedDraftKind: draftTower?.speculativeDraft?.kind.rawValue, compatibleTapLayers: taps, supportedMethods: methods
        )
    }

    private static func buildPerformanceBounds(
        spec: InferredModelSpec, hardware: HardwareProfile, plan: UMACapacityPlan,
        modelSummary: ExecutionPlanModelSummary, kvPrecision: KVPrecision?, options: ExecutionPlanOptions
    ) -> ExecutionPlanPerformanceBounds {
        let bandwidth = max(1.0, hardware.memoryBandwidthGBs ?? 100.0)
        let peakTFLOPS = max(0.1, AppleSiliconChip.peakBF16TFLOPS(for: hardware.chipModel, gpuCores: hardware.gpuCoreCount))
        let promptTokens = min(max(1, options.promptTokens), max(1, options.maxContextLength))
        let activeParams = max(0, modelSummary.activeParameters)
        let activeWeightBytes = Int64((Double(activeParams) * plan.effectiveWeightBits / 8.0).rounded(.up))
        let decodeKV = UMACapacityPlanner.kvFootprint(spec: spec, contextLength: promptTokens, kvPrecision: kvPrecision, batchSlots: 1)
        let decodeKVBytes = decodeKV.attentionBytes + decodeKV.recurrentBytes
        let itlMs = activeWeightBytes + decodeKVBytes > 0 ? (Double(activeWeightBytes + decodeKVBytes) / (bandwidth * 1e9)) * 1000.0 : 0.0
        let computeMs = ((2.0 * Double(activeParams) * Double(promptTokens)) / (peakTFLOPS * 1e12)) * 1000.0
        let weightReadMs = (Double(activeWeightBytes) / (bandwidth * 1e9)) * 1000.0
        let prefillMs = max(computeMs, weightReadMs)
        return ExecutionPlanPerformanceBounds(
            promptTokens: promptTokens, memoryBandwidthGBs: cleanFinite(bandwidth), peakComputeTFLOPS: cleanFinite(peakTFLOPS),
            prefillMs: cleanFinite(prefillMs), prefillTokPerSec: cleanFinite(prefillMs > 0 ? Double(promptTokens) / (prefillMs / 1000.0) : 0.0),
            itlMsPerToken: cleanFinite(itlMs), decodeTokPerSec: cleanFinite(itlMs > 0 ? 1000.0 / itlMs : 0.0),
            activeWeightBytes: activeWeightBytes, decodeKVReadBytes: decodeKVBytes,
            prefillRegime: computeMs >= weightReadMs ? "compute_bound" : "memory_bound"
        )
    }

    private static func cleanFinite(_ value: Double) -> Double {
        guard value.isFinite else { return 0.0 }
        return value == 0.0 ? 0.0 : value
    }
}

private enum ExecutionPlanJSONSchema {
    static func render() -> String {
        let root: [String: TopologyConfigValue] = [
            "$schema": .string("https://json-schema.org/draft/2020-12/schema"),
            "$id": .string("https://basalt.local/schemas/execution-plan-manifest/1.0.0.json"),
            "title": .string("ExecutionPlanManifest"),
            "type": .string("object"),
            "additionalProperties": .bool(false),
            "required": .array([
                .string("schema_version"), .string("model"), .string("kernels"),
                .string("uma"), .string("quantization"), .string("speculative"), .string("performance"),
            ]),
            "properties": .object([
                "schema_version": .object(["type": .string("string"), "const": .string(ExecutionPlanManifest.currentSchemaVersion)]),
                "model": objectSchema(["model_identifier", "checkpoint_path", "architecture_family", "resolution_mode", "layer_count", "d_model", "confidence", "unmapped_tensor_count", "total_parameters", "active_parameters"]),
                "kernels": objectSchema(["gated_delta_fast_path", "quantized_gemm_modes", "macaq_descriptor_count", "flat_quant_descriptor_count", "lir_quant_descriptor_count", "active_kernels"]),
                "uma": objectSchema(["chip_model", "platform", "available_bytes", "gamma", "gamma_budget_bytes", "ceiling_bytes", "weights_bytes", "tiered_kv_l0_bytes", "tiered_kv_l1_bytes", "tiered_kv_l2_bytes", "activations_bytes", "scratch_bytes", "total_required_bytes", "fits", "fit_verdict"]),
                "quantization": objectSchema(["primary_scheme", "effective_weight_bits", "mean_estimated_sqnr_db", "min_estimated_sqnr_db", "bit_budget_compliant", "layers"]),
                "speculative": objectSchema(["draft_head_detected", "spec_tr_ot_compatible", "eagle3_compatible", "compatible_tap_layers", "supported_methods"]),
                "performance": objectSchema(["prompt_tokens", "memory_bandwidth_gbs", "peak_compute_tflops", "prefill_ms", "itl_ms_per_token", "decode_tok_per_sec", "prefill_regime"]),
            ]),
        ]
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        let data = (try? encoder.encode(root)) ?? Data("{}".utf8)
        return String(decoding: data, as: UTF8.self)
    }

    private static func objectSchema(_ requiredKeys: [String]) -> TopologyConfigValue {
        .object(["type": .string("object"), "required": .array(requiredKeys.map(TopologyConfigValue.string))])
    }
}
