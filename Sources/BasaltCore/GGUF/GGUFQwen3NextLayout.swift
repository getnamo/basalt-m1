import Foundation

public struct GGUFQwen3NextLayout: GGUFTensorLayout, Equatable {
    public static let modelType = "qwen3_next"
    public static let ggufArchitectures: Set<String> = ["qwen3next", "qwen3_next", "qwen3-next"]
    public static let isHalfSplitRoPE = true

    public let keyHeads, valueHeads, keyHeadDim, valueHeadDim, fullAttentionInterval: Int
    public let prefix: String
    public private(set) var normOffset: Float
    public private(set) var hiddenLayers: Int?

    public init(
        keyHeads: Int, valueHeads: Int, keyHeadDim: Int, valueHeadDim: Int,
        fullAttentionInterval: Int = 4, prefix: String = "model."
    ) {
        (self.keyHeads, self.valueHeads, self.keyHeadDim, self.valueHeadDim) = (keyHeads, valueHeads, keyHeadDim, valueHeadDim)
        (self.fullAttentionInterval, self.prefix, self.normOffset, self.hiddenLayers) = (fullAttentionInterval, prefix, 0, nil)
    }

    public init(config: Config, prefix: String = "model.", normOffset: Float = 0) {
        (self.keyHeads, self.valueHeads) = (config.linearNumKeyHeads, config.linearNumValueHeads)
        (self.keyHeadDim, self.valueHeadDim) = (config.linearKeyHeadDim, config.linearValueHeadDim)
        (self.fullAttentionInterval, self.prefix, self.normOffset, self.hiddenLayers) = (config.fullAttentionInterval, prefix, normOffset, config.hiddenLayers)
    }

    public func withNormOffset(_ offset: Float) -> Self {
        var copy = self; copy.normOffset = offset; return copy
    }

    public func withHiddenLayers(_ count: Int?) -> Self {
        var copy = self; copy.hiddenLayers = count; return copy
    }

    public var qkChannels: Int {
        guard keyHeads > 0, keyHeadDim > 0 else { return 0 }
        let (prod, o1) = keyHeads.multipliedReportingOverflow(by: keyHeadDim)
        let (twice, o2) = prod.multipliedReportingOverflow(by: 2)
        return (!o1 && !o2 && twice > 0) ? twice : 0
    }
    public var headPrefix: String { prefix.hasSuffix("model.") ? String(prefix.dropLast("model.".count)) : prefix }

    public static func layerKind(for layerIndex: Int, fullAttentionInterval: Int) -> LayerKind {
        guard fullAttentionInterval > 0 else { return .fullAttention }
        return (layerIndex + 1) % fullAttentionInterval == 0 ? .fullAttention : .linearAttention
    }

    public func layerKind(for layerIndex: Int) -> LayerKind {
        Self.layerKind(for: layerIndex, fullAttentionInterval: fullAttentionInterval)
    }

    public func tiledToGrouped(_ headDim: Int) -> [Int] {
        guard valueHeads > 0, headDim > 0 else { return [] }
        let (total, overflow) = valueHeads.multipliedReportingOverflow(by: headDim)
        guard !overflow, total <= 1_048_576 else { return [] }
        return Array(0 ..< total)
    }

    public func plan(_ tensor: GGUFTensor) -> GGUFTensorPlan? {
        spec(for: tensor).map { GGUFTensorPlan(source: $0.source, target: $0.target, transform: $0.planTransform, bits: $0.bits) }
    }
}

extension GGUFQwen3NextLayout {
    public enum LayerKind: String, Sendable, Equatable, CaseIterable { case linearAttention, fullAttention }
    public enum NativeGridKind: String, Sendable, Equatable { case dense2D, routedExpertBank3D }

    public enum TensorTransform: Sendable, Equatable {
        case none, reverse2D, reverse3DExpertBank, conv1dExpandTrailingChannel
        case logOfNegated, unsqueezeLeadingRow, normOffset(Float)
    }

    public struct TensorSpec: Sendable, Equatable {
        public let source, target: String
        public let layerIndex: Int?
        public let layerKind: LayerKind?
        public let ggufDims, targetShape: [Int]
        public let transform: TensorTransform
        public let planTransform: GGUFTensorPlan.Transform
        public let bits: Int?
        public let nativeGrid: NativeGridKind?
        public let ggmlType: GGMLType
    }

    public struct ModelPlan: Sendable, Equatable {
        public let tensors: [TensorSpec]
        public let skipped: [String]
        public let hasSplitQKVZ, hasSplitBA: Bool
    }

    public struct Polar4RoPEEligibility: Sendable, Equatable {
        public let eligible, isHalfSplitRoPE: Bool
        public let headDim, rotatedDims, affineTailDims: Int
        public let reason: String?
    }

    public static func matches(
        architecture: String? = nil, metadata: [String: GGUFValue] = [:], tensorNames: [String] = []
    ) -> Bool {
        if let raw = normalizedNonEmpty(architecture) ?? normalizedNonEmpty(metadataString("general.architecture", in: metadata)) {
            return ggufArchitectures.contains(raw)
        }
        if metadata.keys.contains(where: { $0.hasPrefix("qwen3next.") || $0.hasPrefix("qwen3_next.") }) { return true }
        if metadata.keys.contains(where: { $0.hasPrefix("qwen35.") || $0.hasPrefix("qwen3_5.") }) { return false }
        if tensorNames.contains(where: { $0.hasSuffix(".ssm_ba.weight") || $0.hasSuffix(".ssm_ba") }) { return true }
        return matchesStructuralSignature(metadata: metadata, tensorNames: tensorNames)
    }

    private static func normalizedNonEmpty(_ raw: String?) -> String? {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !trimmed.isEmpty else { return nil }
        return trimmed
    }

    private static func metadataString(_ key: String, in metadata: [String: GGUFValue]) -> String? {
        guard case .string(let value) = metadata[key] else { return nil }
        return value
    }

    private static func matchesStructuralSignature(metadata: [String: GGUFValue], tensorNames: [String]) -> Bool {
        let hasSSM = tensorNames.contains { $0.contains(".ssm_in.") || $0.contains(".ssm_conv1d.") || $0.hasSuffix(".ssm_a") }
            || metadata.keys.contains { $0.hasSuffix(".ssm.conv_kernel") || $0.hasSuffix(".ssm.group_count") }
        let hasExpertCount = metadata.contains { $0.key.hasSuffix(".expert_count") && (MetadataReader.integer($0.value) ?? 0) > 0 }
        let hasExps = tensorNames.contains { $0.contains("_exps.") }
        let hasSharedExp = tensorNames.contains { $0.contains("_shexp.") || $0.contains("ffn_gate_inp_shexp") }
        return hasSSM && (hasExps || hasExpertCount) && hasSharedExp
    }
}

extension GGUFQwen3NextLayout {
    static let sharedBlockNames: [String: String] = [
        "attn_norm.weight": "input_layernorm.weight", "post_attention_norm.weight": "post_attention_layernorm.weight",
        "ffn_norm.weight": "post_attention_layernorm.weight", "ffn_gate_inp.weight": "mlp.gate.weight",
        "ffn_gate_exps.weight": "mlp.switch_mlp.gate_proj.weight", "ffn_up_exps.weight": "mlp.switch_mlp.up_proj.weight",
        "ffn_down_exps.weight": "mlp.switch_mlp.down_proj.weight", "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
        "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight", "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
        "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight", "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight", "ffn_down.weight": "mlp.down_proj.weight",
    ]

    static let linearBlockNames: [String: String] = [
        "ssm_in.weight": "linear_attn.in_proj_qkvz.weight", "ssm_ba.weight": "linear_attn.in_proj_ba.weight",
        "ssm_conv1d.weight": "linear_attn.conv1d.weight", "ssm_a": "linear_attn.A_log",
        "ssm_dt.bias": "linear_attn.dt_bias", "ssm_norm.weight": "linear_attn.norm.weight",
        "ssm_out.weight": "linear_attn.out_proj.weight", "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
        "attn_gate.weight": "linear_attn.in_proj_z.weight", "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
        "ssm_beta.weight": "linear_attn.in_proj_b.weight",
    ]

    static let fullAttentionBlockNames: [String: String] = [
        "attn_q.weight": "self_attn.q_proj.weight", "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight", "attn_output.weight": "self_attn.o_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight", "attn_k_norm.weight": "self_attn.k_norm.weight",
    ]

    static let centeredNormSuffixes: Set<String> = [
        "input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
    ]
    static let expertBankSuffixes: Set<String> = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"]
    static let unquantizedTargetSuffixes: Set<String> = [
        "mlp.gate.weight", "mlp.shared_expert_gate.weight", "linear_attn.conv1d.weight",
        "linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.norm.weight",
    ]

    public func mapTensorName(_ ggufName: String, layerKind: LayerKind? = nil) -> String? {
        switch ggufName {
        case "token_embd.weight": return prefix + "embed_tokens.weight"
        case "output_norm.weight": return prefix + "norm.weight"
        case "output.weight": return headPrefix + "lm_head.weight"
        default: break
        }
        guard let (block, suffix) = parseBlockTensor(ggufName),
              hiddenLayers.map({ block < $0 }) ?? true,
              let targetSuffix = resolveBlockSuffix(suffix, layerKind: layerKind ?? self.layerKind(for: block)) else { return nil }
        return "\(prefix)layers.\(block).\(targetSuffix)"
    }

    public func spec(for tensor: GGUFTensor, layerKind: LayerKind? = nil) -> TensorSpec? {
        if let global = globalSpec(for: tensor) { return global }
        guard let (block, suffix) = parseBlockTensor(tensor.name) else { return nil }
        if let hiddenLayers, block >= hiddenLayers { return nil }
        let kind = layerKind ?? self.layerKind(for: block)
        guard let targetSuffix = resolveBlockSuffix(suffix, layerKind: kind) else { return nil }
        let isExpertBank = Self.expertBankSuffixes.contains(suffix)
        let (transform, planTransform, targetShape) = resolveBlockTransform(tensor: tensor, targetSuffix: targetSuffix, isExpertBank: isExpertBank)
        let unquantized = tensor.dims.count == 1 || Self.centeredNormSuffixes.contains(targetSuffix) || Self.unquantizedTargetSuffixes.contains(targetSuffix)
        let bits = unquantized ? nil : GGUFTensorPlan.bits(for: tensor.type, rank: tensor.dims.count)
        let nativeGrid = nativeGridKind(for: tensor, bits: bits, isExpertBank: isExpertBank)
        return TensorSpec(
            source: tensor.name, target: "\(prefix)layers.\(block).\(targetSuffix)", layerIndex: block, layerKind: kind,
            ggufDims: tensor.dims, targetShape: targetShape, transform: transform, planTransform: planTransform,
            bits: bits, nativeGrid: nativeGrid, ggmlType: tensor.type
        )
    }

    public func plan(tensors: [GGUFTensor], config: Config? = nil) -> ModelPlan {
        var planned: [TensorSpec] = []
        planned.reserveCapacity(tensors.count)
        var (skipped, hasSplitQKVZ, hasSplitBA) = ([String](), false, false)
        for tensor in tensors {
            let parsed = parseBlockTensor(tensor.name)
            if let limit = config?.hiddenLayers ?? hiddenLayers, let block = parsed?.block, block >= limit { skipped.append(tensor.name); continue }
            let kind = parsed.map { config?.layerKind(for: $0.block) ?? layerKind(for: $0.block) }
            guard let item = spec(for: tensor, layerKind: kind) else { skipped.append(tensor.name); continue }
            if item.target.hasSuffix("linear_attn.in_proj_qkv.weight") || item.target.hasSuffix("linear_attn.in_proj_z.weight") { hasSplitQKVZ = true }
            if item.target.hasSuffix("linear_attn.in_proj_a.weight") || item.target.hasSuffix("linear_attn.in_proj_b.weight") { hasSplitBA = true }
            planned.append(item)
        }
        return ModelPlan(tensors: planned, skipped: skipped, hasSplitQKVZ: hasSplitQKVZ, hasSplitBA: hasSplitBA)
    }

    public static func plan(tensors: [GGUFTensor], config: Config, prefix: String = "model.") -> ModelPlan {
        GGUFQwen3NextLayout(config: config, prefix: prefix).plan(tensors: tensors, config: config)
    }
}

extension GGUFQwen3NextLayout {
    private var normPlanTransform: GGUFTensorPlan.Transform { normOffset == -1 ? .subtractOne : .none }

    private func parseBlockTensor(_ name: String) -> (block: Int, suffix: String)? {
        let parts = name.split(separator: ".", maxSplits: 2)
        guard parts.count == 3, parts[0] == "blk", let block = Int(parts[1]), block >= 0 else { return nil }
        return (block, String(parts[2]))
    }

    private func resolveBlockSuffix(_ suffix: String, layerKind: LayerKind) -> String? {
        Self.sharedBlockNames[suffix] ?? (layerKind == .linearAttention ? Self.linearBlockNames[suffix] : Self.fullAttentionBlockNames[suffix])
    }

    private func globalSpec(for tensor: GGUFTensor) -> TensorSpec? {
        let (target, isNorm): (String, Bool)
        switch tensor.name {
        case "token_embd.weight": (target, isNorm) = (prefix + "embed_tokens.weight", false)
        case "output_norm.weight": (target, isNorm) = (prefix + "norm.weight", true)
        case "output.weight": (target, isNorm) = (headPrefix + "lm_head.weight", false)
        default: return nil
        }
        let bits = isNorm ? nil : GGUFTensorPlan.bits(for: tensor.type, rank: tensor.dims.count)
        let transform: TensorTransform = isNorm ? .normOffset(normOffset) : .reverse2D
        let planTransform: GGUFTensorPlan.Transform = isNorm ? normPlanTransform : .none
        let targetShape = isNorm ? tensor.dims : Array(tensor.dims.reversed())
        let nativeGrid = isNorm ? nil : nativeGridKind(for: tensor, bits: bits, isExpertBank: false)
        return TensorSpec(
            source: tensor.name, target: target, layerIndex: nil, layerKind: nil, ggufDims: tensor.dims,
            targetShape: targetShape, transform: transform, planTransform: planTransform,
            bits: bits, nativeGrid: nativeGrid, ggmlType: tensor.type
        )
    }

    private func resolveBlockTransform(
        tensor: GGUFTensor, targetSuffix: String, isExpertBank: Bool
    ) -> (TensorTransform, GGUFTensorPlan.Transform, [Int]) {
        if targetSuffix == "linear_attn.conv1d.weight" {
            let shape = tensor.dims.count == 2 ? [tensor.dims[1], tensor.dims[0], 1]
                : (tensor.dims.count == 3 && tensor.dims[1] == 1 ? [tensor.dims[2], tensor.dims[0], 1] : Array(tensor.dims.reversed()))
            return (.conv1dExpandTrailingChannel, .convChannels(from: qkChannels), shape)
        }
        if targetSuffix == "linear_attn.A_log" { return (.logOfNegated, .logOfNegated, tensor.dims) }
        if targetSuffix == "mlp.shared_expert_gate.weight" {
            if tensor.dims.count == 1, let hidden = tensor.dims.first { return (.unsqueezeLeadingRow, .none, [1, hidden]) }
            return (.reverse2D, .none, Array(tensor.dims.reversed()))
        }
        if Self.centeredNormSuffixes.contains(targetSuffix) { return (.normOffset(normOffset), normPlanTransform, tensor.dims) }
        if isExpertBank { return (.reverse3DExpertBank, .none, Array(tensor.dims.reversed())) }
        return (tensor.dims.count == 1 ? .none : .reverse2D, .none, tensor.dims.count == 1 ? tensor.dims : Array(tensor.dims.reversed()))
    }

    private func nativeGridKind(for tensor: GGUFTensor, bits: Int?, isExpertBank: Bool) -> NativeGridKind? {
        guard bits != nil, tensor.type.block.elements > 1, tensor.dims.allSatisfy({ $0 > 0 }),
              tensor.rowLength > 0, tensor.rowLength.isMultiple(of: tensor.type.block.elements) else { return nil }
        if isExpertBank, tensor.dims.count == 3 { return .routedExpertBank3D }
        if !isExpertBank, tensor.dims.count == 2 { return .dense2D }
        return nil
    }
}

extension GGUFQwen3NextLayout {
    public struct Config: Codable, Sendable, Equatable {
        public let modelType: String
        public let hiddenSize, hiddenLayers, intermediateSize, attentionHeads, kvHeads, headDim: Int
        public let linearNumKeyHeads, linearNumValueHeads, linearKeyHeadDim, linearValueHeadDim, linearConvKernelDim: Int
        public let fullAttentionInterval, numExperts, numExpertsPerTok: Int
        public let moeIntermediateSize, sharedExpertIntermediateSize, decoderSparseStep: Int
        public let mlpOnlyLayers: [Int]
        public let partialRotaryFactor, ropeTheta, rmsNormEps: Double
        public let maxPositionEmbeddings, vocabSize: Int
        public let normTopkProb, tieWordEmbeddings, attentionBias: Bool

        enum CodingKeys: String, CodingKey {
            case modelType = "model_type", hiddenSize = "hidden_size", hiddenLayers = "num_hidden_layers"
            case intermediateSize = "intermediate_size", attentionHeads = "num_attention_heads"
            case kvHeads = "num_key_value_heads", headDim = "head_dim"
            case linearNumKeyHeads = "linear_num_key_heads", linearNumValueHeads = "linear_num_value_heads"
            case linearKeyHeadDim = "linear_key_head_dim", linearValueHeadDim = "linear_value_head_dim"
            case linearConvKernelDim = "linear_conv_kernel_dim", fullAttentionInterval = "full_attention_interval"
            case numExperts = "num_experts", numExpertsPerTok = "num_experts_per_tok"
            case moeIntermediateSize = "moe_intermediate_size", sharedExpertIntermediateSize = "shared_expert_intermediate_size"
            case decoderSparseStep = "decoder_sparse_step", mlpOnlyLayers = "mlp_only_layers"
            case partialRotaryFactor = "partial_rotary_factor", ropeTheta = "rope_theta"
            case maxPositionEmbeddings = "max_position_embeddings", normTopkProb = "norm_topk_prob"
            case rmsNormEps = "rms_norm_eps", vocabSize = "vocab_size"
            case tieWordEmbeddings = "tie_word_embeddings", attentionBias = "attention_bias"
        }

        public func layerKind(for layerIndex: Int) -> LayerKind {
            GGUFQwen3NextLayout.layerKind(for: layerIndex, fullAttentionInterval: fullAttentionInterval)
        }

        public func jsonObject() -> [String: Any] {
            [
                "model_type": modelType, "hidden_size": hiddenSize, "num_hidden_layers": hiddenLayers, "intermediate_size": intermediateSize,
                "num_attention_heads": attentionHeads, "num_key_value_heads": kvHeads, "head_dim": headDim,
                "linear_num_key_heads": linearNumKeyHeads, "linear_num_value_heads": linearNumValueHeads,
                "linear_key_head_dim": linearKeyHeadDim, "linear_value_head_dim": linearValueHeadDim,
                "linear_conv_kernel_dim": linearConvKernelDim, "full_attention_interval": fullAttentionInterval,
                "num_experts": numExperts, "num_experts_per_tok": numExpertsPerTok, "moe_intermediate_size": moeIntermediateSize,
                "shared_expert_intermediate_size": sharedExpertIntermediateSize, "decoder_sparse_step": decoderSparseStep,
                "mlp_only_layers": mlpOnlyLayers, "partial_rotary_factor": partialRotaryFactor, "rope_theta": ropeTheta,
                "max_position_embeddings": maxPositionEmbeddings, "norm_topk_prob": normTopkProb, "rms_norm_eps": rmsNormEps,
                "vocab_size": vocabSize, "tie_word_embeddings": tieWordEmbeddings, "attention_bias": attentionBias,
            ]
        }
    }

    public static func config(
        from metadata: [String: GGUFValue], tensorNames: [String] = [], source: String = "<gguf>"
    ) throws(BasaltError) -> Config {
        let reader = MetadataReader(metadata: metadata, prefixes: try architecturePrefixes(in: metadata, source: source), source: source)
        let hiddenSize = try reader.requiredPositiveInt("embedding_length", max: 1_048_576)
        let hiddenLayers = try reader.requiredPositiveInt("block_count", max: 1_024)
        let attentionHeads = try reader.requiredPositiveInt("attention.head_count", max: 4_096)
        let kvHeads = try resolveKVHeads(reader, attentionHeads: attentionHeads)
        let headDim = try resolveHeadDim(reader, hiddenSize: hiddenSize, attentionHeads: attentionHeads)
        let vocabSize = try resolveVocabSize(reader, metadata: metadata)
        let ssm = try resolveLinearAttention(reader)
        let moe = try resolveMoE(reader, hiddenLayers: hiddenLayers)
        let interval = try resolveFullAttentionInterval(reader, hiddenLayers: hiddenLayers)
        let partialRotary = try resolvePartialRotaryFactor(reader, headDim: headDim)
        let ropeTheta = try reader.optionalPositiveDouble("rope.freq_base", fallback: 1_000_000.0)
        let maxPosition = try reader.optionalPositiveInt("context_length", fallback: 32_768, max: 16_777_216)
        let rmsNormEps = try reader.optionalPositiveDouble("attention.layer_norm_rms_epsilon", fallback: 1e-6)
        let tieEmbeddings = reader.bool("tie_word_embeddings") ?? (tensorNames.isEmpty ? false : !tensorNames.contains("output.weight"))
        return Config(
            modelType: Self.modelType, hiddenSize: hiddenSize, hiddenLayers: hiddenLayers, intermediateSize: moe.intermediateSize,
            attentionHeads: attentionHeads, kvHeads: kvHeads, headDim: headDim, linearNumKeyHeads: ssm.keyHeads,
            linearNumValueHeads: ssm.valueHeads, linearKeyHeadDim: ssm.keyHeadDim, linearValueHeadDim: ssm.valueHeadDim,
            linearConvKernelDim: ssm.convKernelDim, fullAttentionInterval: interval, numExperts: moe.numExperts,
            numExpertsPerTok: moe.topK, moeIntermediateSize: moe.expertIntermediateSize,
            sharedExpertIntermediateSize: moe.sharedIntermediateSize, decoderSparseStep: moe.decoderSparseStep,
            mlpOnlyLayers: moe.mlpOnlyLayers, partialRotaryFactor: partialRotary, ropeTheta: ropeTheta, rmsNormEps: rmsNormEps,
            maxPositionEmbeddings: maxPosition, vocabSize: vocabSize, normTopkProb: moe.normTopkProb,
            tieWordEmbeddings: tieEmbeddings, attentionBias: reader.bool("attention.bias") ?? false
        )
    }

    public static func configJSON(
        from metadata: [String: GGUFValue], tensorNames: [String] = [], source: String = "<gguf>"
    ) throws(BasaltError) -> [String: Any] {
        try config(from: metadata, tensorNames: tensorNames, source: source).jsonObject()
    }

    public static func configJSONData(
        from metadata: [String: GGUFValue], tensorNames: [String] = [], source: String = "<gguf>"
    ) throws(BasaltError) -> Data {
        let object = try configJSON(from: metadata, tensorNames: tensorNames, source: source)
        do { return try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys]) }
        catch { throw .modelConfigurationInvalid(path: source, reason: "cannot serialize qwen3_next config.json: \(error.localizedDescription)") }
    }
}

extension GGUFQwen3NextLayout {
    private struct MetadataReader {
        let metadata: [String: GGUFValue], prefixes: [String], source: String
        func invalid(_ reason: String) -> BasaltError { .modelConfigurationInvalid(path: source, reason: reason) }
        func value(_ suffix: String) -> GGUFValue? {
            for prefix in prefixes { if let entry = metadata["\(prefix).\(suffix)"] { return entry } }
            return nil
        }
        static func integer(_ raw: GGUFValue) -> Int? {
            switch raw {
            case .uint(let v): Int(exactly: v)
            case .int(let v): Int(exactly: v)
            case .float, .bool, .string, .array: nil
            }
        }
        func int(_ suffix: String) -> Int? { value(suffix).flatMap(Self.integer) }
        func double(_ suffix: String) -> Double? {
            switch value(suffix) {
            case .float(let v)?: v.isFinite ? v : nil
            case .uint(let v)?: Double(v)
            case .int(let v)?: Double(v)
            case .bool?, .string?, .array?, nil: nil
            }
        }
        func bool(_ suffix: String) -> Bool? {
            switch value(suffix) {
            case .bool(let v)?: v
            case .uint(let v)?: v != 0
            case .int(let v)?: v != 0
            case .float?, .string?, .array?, nil: nil
            }
        }
        func requiredPositiveInt(_ suffix: String, max limit: Int) throws(BasaltError) -> Int {
            guard let parsed = int(suffix), parsed > 0, parsed <= limit else {
                throw invalid("GGUF metadata '\(prefixes[0]).\(suffix)' must be in 1...\(limit)")
            }
            return parsed
        }
        func optionalPositiveInt(_ suffix: String, fallback: Int, max limit: Int) throws(BasaltError) -> Int {
            value(suffix) == nil ? fallback : try requiredPositiveInt(suffix, max: limit)
        }
        func optionalPositiveDouble(_ suffix: String, fallback: Double) throws(BasaltError) -> Double {
            guard value(suffix) != nil else { return fallback }
            guard let parsed = double(suffix), parsed > 0 else { throw invalid("non-positive or non-finite GGUF metadata '\(prefixes[0]).\(suffix)'") }
            return parsed
        }
    }

    private static func architecturePrefixes(in metadata: [String: GGUFValue], source: String) throws(BasaltError) -> [String] {
        guard let entry = metadata["general.architecture"] else { return ["qwen3next", "qwen3_next"] }
        guard case .string(let raw) = entry else { throw .modelConfigurationInvalid(path: source, reason: "GGUF general.architecture must be a string") }
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard Self.ggufArchitectures.contains(normalized) else { throw .modelConfigurationInvalid(path: source, reason: "GGUF general.architecture '\(raw)' is not qwen3_next") }
        var prefixes = [normalized]
        for fallback in ["qwen3next", "qwen3_next"] where !prefixes.contains(fallback) { prefixes.append(fallback) }
        return prefixes
    }

    private static func resolveKVHeads(_ reader: MetadataReader, attentionHeads: Int) throws(BasaltError) -> Int {
        let kvHeads: Int
        if case .array(let items) = reader.value("attention.head_count_kv") {
            var resolved: Int?
            for item in items {
                guard let count = MetadataReader.integer(item), count >= 0, count <= attentionHeads else {
                    throw reader.invalid("invalid entry in 'attention.head_count_kv'")
                }
                if count == 0 { continue }
                if let existing = resolved, existing != count { throw reader.invalid("non-uniform 'attention.head_count_kv' (\(existing) vs \(count))") }
                resolved = count
            }
            guard let positive = resolved else { throw reader.invalid("'attention.head_count_kv' array has no positive entry") }
            kvHeads = positive
        } else {
            kvHeads = try reader.optionalPositiveInt("attention.head_count_kv", fallback: attentionHeads, max: attentionHeads)
        }
        guard attentionHeads.isMultiple(of: kvHeads) else { throw reader.invalid("attention.head_count (\(attentionHeads)) must be divisible by attention.head_count_kv (\(kvHeads))") }
        return kvHeads
    }

    private static func resolveHeadDim(_ reader: MetadataReader, hiddenSize: Int, attentionHeads: Int) throws(BasaltError) -> Int {
        let dim: Int
        if reader.value("attention.key_length") != nil {
            dim = try reader.requiredPositiveInt("attention.key_length", max: 4_096)
        } else {
            guard hiddenSize.isMultiple(of: attentionHeads) else { throw reader.invalid("embedding_length (\(hiddenSize)) is not divisible by attention.head_count (\(attentionHeads))") }
            dim = hiddenSize / attentionHeads
        }
        guard dim > 0, dim <= 4_096, dim.isMultiple(of: 2) else { throw reader.invalid("head_dim (\(dim)) must be positive, even, and <= 4096") }
        return dim
    }

    private static func resolveVocabSize(_ reader: MetadataReader, metadata: [String: GGUFValue]) throws(BasaltError) -> Int {
        if reader.value("vocab_size") != nil { return try reader.requiredPositiveInt("vocab_size", max: 4_194_304) }
        if case .array(let tokens) = metadata["tokenizer.ggml.tokens"], !tokens.isEmpty, tokens.count <= 4_194_304 { return tokens.count }
        throw reader.invalid("missing GGUF metadata '\(reader.prefixes[0]).vocab_size' or 'tokenizer.ggml.tokens'")
    }
}

extension GGUFQwen3NextLayout {
    private static func resolveLinearAttention(_ reader: MetadataReader) throws(BasaltError) -> (
        keyHeads: Int, valueHeads: Int, keyHeadDim: Int, valueHeadDim: Int, convKernelDim: Int
    ) {
        let keyHeads = try reader.requiredPositiveInt("ssm.group_count", max: 4_096)
        let valueHeads = try reader.requiredPositiveInt("ssm.time_step_rank", max: 4_096)
        guard valueHeads.isMultiple(of: keyHeads) else { throw reader.invalid("ssm.time_step_rank (\(valueHeads)) must be a multiple of ssm.group_count (\(keyHeads))") }
        let keyHeadDim = try reader.requiredPositiveInt("ssm.state_size", max: 4_096)
        let valueHeadDim: Int
        if reader.value("ssm.inner_size") != nil {
            let innerSize = try reader.requiredPositiveInt("ssm.inner_size", max: 1_048_576)
            guard innerSize.isMultiple(of: valueHeads) else { throw reader.invalid("ssm.inner_size (\(innerSize)) is not divisible by ssm.time_step_rank (\(valueHeads))") }
            valueHeadDim = innerSize / valueHeads
            guard valueHeadDim <= 4_096 else { throw reader.invalid("linear_value_head_dim (\(valueHeadDim)) exceeds maximum 4096") }
        } else {
            valueHeadDim = keyHeadDim
        }
        return (keyHeads, valueHeads, keyHeadDim, valueHeadDim, try reader.requiredPositiveInt("ssm.conv_kernel", max: 1_024))
    }

    private static func resolveMoE(_ reader: MetadataReader, hiddenLayers: Int) throws(BasaltError) -> (
        numExperts: Int, topK: Int, expertIntermediateSize: Int, sharedIntermediateSize: Int,
        intermediateSize: Int, decoderSparseStep: Int, mlpOnlyLayers: [Int], normTopkProb: Bool
    ) {
        let numExperts = try reader.requiredPositiveInt("expert_count", max: 65_536)
        let topK = try reader.requiredPositiveInt("expert_used_count", max: numExperts)
        let expertIntermediate = try reader.requiredPositiveInt("expert_feed_forward_length", max: 1_048_576)
        let intermediate = try reader.optionalPositiveInt("feed_forward_length", fallback: expertIntermediate, max: 1_048_576)
        let sharedFallback = reader.value("feed_forward_length") != nil ? intermediate : expertIntermediate
        let sharedIntermediate = try reader.optionalPositiveInt("expert_shared_feed_forward_length", fallback: sharedFallback, max: 1_048_576)
        let sparseStep = reader.value("moe_every_n_layers") != nil
            ? try reader.requiredPositiveInt("moe_every_n_layers", max: 1_024)
            : try reader.optionalPositiveInt("interleave_moe_layer_step", fallback: 1, max: 1_024)
        let leadingDense = reader.int("leading_dense_block_count") ?? 0
        guard leadingDense >= 0, leadingDense <= hiddenLayers else {
            throw reader.invalid("GGUF metadata 'leading_dense_block_count' (\(leadingDense)) must be in 0...\(hiddenLayers)")
        }
        let mlpOnly = leadingDense > 0 ? Array(0 ..< leadingDense) : []
        return (numExperts, topK, expertIntermediate, sharedIntermediate, intermediate, sparseStep, mlpOnly, reader.bool("expert_weights_norm") ?? true)
    }

    private static func resolveFullAttentionInterval(_ reader: MetadataReader, hiddenLayers: Int) throws(BasaltError) -> Int {
        if reader.value("full_attention_interval") != nil { return try reader.requiredPositiveInt("full_attention_interval", max: 1_024) }
        if case .array(let flags) = reader.value("attention.recurrent_layers"), flags.count >= hiddenLayers {
            for index in 0 ..< hiddenLayers {
                guard case .bool(let isRecurrent) = flags[index] else { throw reader.invalid("non-boolean entry in 'attention.recurrent_layers'") }
                if !isRecurrent { return index + 1 }
            }
        }
        if case .array(let counts) = reader.value("attention.head_count_kv"), counts.count >= hiddenLayers {
            for index in 0 ..< hiddenLayers where (MetadataReader.integer(counts[index]) ?? 0) > 0 { return index + 1 }
        }
        return 4
    }

    private static func resolvePartialRotaryFactor(_ reader: MetadataReader, headDim: Int) throws(BasaltError) -> Double {
        let factor: Double
        if reader.value("rope.dimension_count") != nil {
            let ropeDims = try reader.requiredPositiveInt("rope.dimension_count", max: headDim)
            guard ropeDims.isMultiple(of: 2) else { throw reader.invalid("rope.dimension_count (\(ropeDims)) must be even and <= head_dim (\(headDim))") }
            factor = Double(ropeDims) / Double(headDim)
        } else if reader.value("partial_rotary_factor") != nil {
            let raw = try reader.optionalPositiveDouble("partial_rotary_factor", fallback: 0.25)
            guard raw <= 1.0 else { throw reader.invalid("partial_rotary_factor (\(raw)) exceeds 1.0") }
            factor = raw
        } else {
            factor = 0.25
        }
        let rotated = Int((Double(headDim) * factor).rounded())
        guard rotated > 0, rotated <= headDim, rotated.isMultiple(of: 2) else { throw reader.invalid("partial_rotary_factor (\(factor)) yields invalid rotated dims \(rotated) for head_dim \(headDim)") }
        return factor
    }
}

extension GGUFQwen3NextLayout {
    public static func isHalfSplitRoPE(modelType: String) -> Bool {
        ggufArchitectures.contains(modelType.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    }

    public static func polar4RoPEEligibility(config: Config, affineGroupSize: Int? = nil) -> Polar4RoPEEligibility {
        evaluatePolar4(modelType: config.modelType, traditional: false, headDim: config.headDim, partialRotaryFactor: config.partialRotaryFactor, affineGroupSize: affineGroupSize)
    }

    public static func polar4RoPEEligibility(config: [String: Any], affineGroupSize: Int? = nil) -> Polar4RoPEEligibility {
        let text = config["text_config"] as? [String: Any] ?? config
        let modelType = (text["model_type"] ?? config["model_type"]) as? String ?? ""
        let ropeParams = text["rope_parameters"] as? [String: Any]
        let traditional = (ropeParams?["rope_traditional"] as? Bool) ?? (ropeParams?["traditional"] as? Bool)
            ?? (text["rope_traditional"] as? Bool) ?? (text["traditional"] as? Bool) ?? false
        let headDim = extractHeadDim(from: text)
        let factor = extractDouble(ropeParams?["partial_rotary_factor"] ?? text["partial_rotary_factor"]) ?? 1.0
        return evaluatePolar4(modelType: modelType, traditional: traditional, headDim: headDim, partialRotaryFactor: factor, affineGroupSize: affineGroupSize)
    }

    private static func evaluatePolar4(
        modelType: String, traditional: Bool, headDim: Int, partialRotaryFactor: Double, affineGroupSize: Int?
    ) -> Polar4RoPEEligibility {
        func reject(_ reason: String, halfSplit: Bool = true, rotated: Int = 0, tail: Int? = nil) -> Polar4RoPEEligibility {
            Polar4RoPEEligibility(eligible: false, isHalfSplitRoPE: halfSplit, headDim: headDim, rotatedDims: rotated, affineTailDims: tail ?? max(0, headDim), reason: reason)
        }
        guard isHalfSplitRoPE(modelType: modelType), !traditional else {
            return reject(traditional ? "traditional interleaved RoPE is not half-split" : "model_type '\(modelType)' is not half-split qwen3_next", halfSplit: false)
        }
        guard headDim > 0, partialRotaryFactor.isFinite, partialRotaryFactor > 0, partialRotaryFactor <= 1.0 else {
            return reject("invalid head_dim (\(headDim)) or partial_rotary_factor (\(partialRotaryFactor))")
        }
        let rotated = Int((Double(headDim) * partialRotaryFactor).rounded())
        let tail = headDim - rotated
        guard rotated > 0, rotated <= headDim, rotated.isMultiple(of: 2) else {
            return reject("rotated dims (\(rotated)) must be positive, even, and <= head_dim (\(headDim))", rotated: rotated, tail: max(0, tail))
        }
        if let groupSize = affineGroupSize, !(groupSize > 0 && (tail == 0 || tail.isMultiple(of: groupSize))) {
            return reject("affine tail dims (\(tail)) must be a multiple of group size (\(groupSize))", rotated: rotated, tail: tail)
        }
        return Polar4RoPEEligibility(eligible: true, isHalfSplitRoPE: true, headDim: headDim, rotatedDims: rotated, affineTailDims: tail, reason: nil)
    }

    private static func extractHeadDim(from text: [String: Any]) -> Int {
        if let explicit = extractInt(text["head_dim"]), explicit > 0 { return explicit }
        if let hidden = extractInt(text["hidden_size"]), let heads = extractInt(text["num_attention_heads"]),
           hidden > 0, heads > 0, hidden.isMultiple(of: heads) { return hidden / heads }
        return 0
    }

    private static func extractInt(_ raw: Any?) -> Int? {
        (raw as? Int) ?? (raw as? UInt64).flatMap { Int(exactly: $0) } ?? (raw as? Int64).flatMap { Int(exactly: $0) }
    }

    private static func extractDouble(_ raw: Any?) -> Double? {
        (raw as? Double) ?? (raw as? Float).map { Double($0) } ?? (raw as? Int).map { Double($0) }
    }
}
