import Foundation

public struct ModelConversionRequest: Sendable, Equatable, Codable {
    public var source: String
    public var outputId: String
    public var target: QuantizationTarget
    public var recipe: String? = nil
    public var hadamardBlock: Int? = nil
    public var alpha: Float? = nil
    public var budgetGB: Double? = nil
    public var adapter: String? = nil
    public var moeFuseMean: Bool = false
    public var macaqRefine: Bool = false
    public var pvTune: Bool = false
    public var pvPreset: PVTunePreset = .balanced
    public var pvTeacher: String? = nil
    public var calibrationText: String? = nil
    public var clusterPeers: [String] = []
    public var qatRefine: Bool = false
    public var qatSteps: Int? = nil
    public var qatLoss: QADLossKind? = nil
    public var qatActMode: QATActivationMode? = nil
    public var auditSuitePath: String? = nil
    public var adapterInitOutput: String? = nil
    public var loftqIterations: Int? = nil
    public var loftqRank: Int? = nil
    public var adapterMergeMode: AdapterMergeMode = .auto
    public var assumeResidualBase: Bool = false
    public var surgery: String? = nil
    public var surgeryLatentHeads: Int? = nil
    public var surgeryRopeRank: Int? = nil
    public var surgeryValueRank: Int? = nil
    public var surgeryNopeRank: Int? = nil
    public var surgeryInputRank: Int? = nil
    public var expertPack: Bool = false
    public var containerFormat: ModelContainerFormat = .safetensors
    public var stream: Bool = true

    public var unwiredOptions: [String] {
        auditSuitePath != nil ? ["audit"] : []
    }

    public init(
        source: String,
        outputId: String,
        target: QuantizationTarget,
        recipe: String? = nil,
        pvTune: Bool = false,
        stream: Bool = true
    ) {
        self.source = source
        self.outputId = outputId
        self.target = target
        self.recipe = recipe
        self.pvTune = pvTune
        self.stream = stream
    }

    enum CodingKeys: String, CodingKey {
        case source
        case outputId = "output_id"
        case target, recipe, alpha, adapter, stream
        case moeFuseMean = "moe_fuse_mean"
        case hadamardBlock = "hadamard_block"
        case budgetGB = "budget_gb"
        case macaqRefine = "macaq_refine"
        case pvTune = "pv_tune"
        case pvPreset = "pv_preset"
        case pvTeacher = "pv_teacher"
        case calibrationText = "calibration_text"
        case clusterPeers = "cluster_peers"
        case qatRefine = "qat_refine"
        case qatSteps = "qat_steps"
        case qatLoss = "qat_loss"
        case qatActMode = "qat_act_mode"
        case auditSuitePath = "audit_suite_path"
        case adapterInitOutput = "adapter_init_output"
        case loftqIterations = "loftq_iterations"
        case loftqRank = "loftq_rank"
        case adapterMergeMode = "adapter_merge_mode"
        case assumeResidualBase = "assume_residual_base"
        case surgery
        case surgeryLatentHeads = "surgery_latent_heads"
        case surgeryRopeRank = "surgery_rope_rank"
        case surgeryValueRank = "surgery_val_rank"
        case surgeryNopeRank = "surgery_nope_rank"
        case surgeryInputRank = "surgery_input_rank"
        case expertPack = "expert_pack"
        case containerFormat = "container_format"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        source = try c.decode(String.self, forKey: .source)
        outputId = try c.decode(String.self, forKey: .outputId)
        target = try c.decode(QuantizationTarget.self, forKey: .target)
        recipe = try c.decodeIfPresent(String.self, forKey: .recipe)
        hadamardBlock = try c.decodeIfPresent(Int.self, forKey: .hadamardBlock)
        alpha = try c.decodeIfPresent(Float.self, forKey: .alpha)
        budgetGB = try c.decodeIfPresent(Double.self, forKey: .budgetGB)
        adapter = try c.decodeIfPresent(String.self, forKey: .adapter)
        moeFuseMean = try c.decodeIfPresent(Bool.self, forKey: .moeFuseMean) ?? false
        macaqRefine = try c.decodeIfPresent(Bool.self, forKey: .macaqRefine) ?? false
        pvTune = try c.decodeIfPresent(Bool.self, forKey: .pvTune) ?? false
        pvPreset = try c.decodeIfPresent(PVTunePreset.self, forKey: .pvPreset) ?? .balanced
        pvTeacher = try c.decodeIfPresent(String.self, forKey: .pvTeacher)
        calibrationText = try c.decodeIfPresent(String.self, forKey: .calibrationText)
        clusterPeers = try c.decodeIfPresent([String].self, forKey: .clusterPeers) ?? []
        qatRefine = try c.decodeIfPresent(Bool.self, forKey: .qatRefine) ?? false
        qatSteps = try c.decodeIfPresent(Int.self, forKey: .qatSteps)
        qatLoss = try c.decodeIfPresent(QADLossKind.self, forKey: .qatLoss)
        qatActMode = try c.decodeIfPresent(QATActivationMode.self, forKey: .qatActMode)
        auditSuitePath = try c.decodeIfPresent(String.self, forKey: .auditSuitePath)
        adapterInitOutput = try c.decodeIfPresent(String.self, forKey: .adapterInitOutput)
        loftqIterations = try c.decodeIfPresent(Int.self, forKey: .loftqIterations)
        loftqRank = try c.decodeIfPresent(Int.self, forKey: .loftqRank)
        adapterMergeMode = try c.decodeIfPresent(AdapterMergeMode.self, forKey: .adapterMergeMode) ?? .auto
        assumeResidualBase = try c.decodeIfPresent(Bool.self, forKey: .assumeResidualBase) ?? false
        surgery = try c.decodeIfPresent(String.self, forKey: .surgery)
        surgeryLatentHeads = try c.decodeIfPresent(Int.self, forKey: .surgeryLatentHeads)
        surgeryRopeRank = try c.decodeIfPresent(Int.self, forKey: .surgeryRopeRank)
        surgeryValueRank = try c.decodeIfPresent(Int.self, forKey: .surgeryValueRank)
        surgeryNopeRank = try c.decodeIfPresent(Int.self, forKey: .surgeryNopeRank)
        surgeryInputRank = try c.decodeIfPresent(Int.self, forKey: .surgeryInputRank)
        expertPack = try c.decodeIfPresent(Bool.self, forKey: .expertPack) ?? false
        containerFormat = try c.decodeIfPresent(ModelContainerFormat.self, forKey: .containerFormat) ?? .safetensors
        stream = try c.decodeIfPresent(Bool.self, forKey: .stream) ?? true
    }
}

public struct ModelConversionPlan: Sendable, Equatable, Codable {
    public struct MemoryFootprint: Sendable, Equatable {
        public var sourceBytes: Int64
        public var estimatedOutputBytes: Int64
        public var peakConversionRAMBytes: Int64
        public var availableRAMBytes: Int64
        public var fitsConversionOnThisMac: Bool
        public var outputFitsInference: Bool

        public init(
            sourceBytes: Int64 = 0,
            estimatedOutputBytes: Int64 = 0,
            peakConversionRAMBytes: Int64 = 0,
            availableRAMBytes: Int64 = 0,
            fitsConversionOnThisMac: Bool = true,
            outputFitsInference: Bool = true
        ) {
            self.sourceBytes = sourceBytes
            self.estimatedOutputBytes = estimatedOutputBytes
            self.peakConversionRAMBytes = peakConversionRAMBytes
            self.availableRAMBytes = availableRAMBytes
            self.fitsConversionOnThisMac = fitsConversionOnThisMac
            self.outputFitsInference = outputFitsInference
        }
    }

    public var sourceId: String
    public var sourceFormat: String
    public var sourceBytes: Int64
    public var target: String
    public var estimatedOutputBytes: Int64
    public var peakConversionRAMBytes: Int64
    public var availableRAMBytes: Int64
    public var fitsConversionOnThisMac: Bool
    public var outputFitsInference: Bool
    public var supportsPVTune: Bool
    public var supportsQAT: Bool = false
    public var containerFormat: ModelContainerFormat = .safetensors
    public var supportedTargets: [String]
    public var warnings: [String]

    public init(
        sourceId: String,
        sourceFormat: String,
        target: String,
        supportsPVTune: Bool,
        footprint: MemoryFootprint = .init(),
        warnings: [String] = []
    ) {
        self.sourceId = sourceId
        self.sourceFormat = sourceFormat
        self.sourceBytes = footprint.sourceBytes
        self.target = target
        self.estimatedOutputBytes = footprint.estimatedOutputBytes
        self.peakConversionRAMBytes = footprint.peakConversionRAMBytes
        self.availableRAMBytes = footprint.availableRAMBytes
        self.fitsConversionOnThisMac = footprint.fitsConversionOnThisMac
        self.outputFitsInference = footprint.outputFitsInference
        self.supportsPVTune = supportsPVTune
        self.supportsQAT = (try? QuantizationTarget.parse(target).supportsQAT) ?? false
        self.supportedTargets = QuantizationTarget.standardCatalogSpecs
        self.warnings = warnings
    }

    enum CodingKeys: String, CodingKey {
        case sourceId = "source_id"
        case sourceFormat = "source_format"
        case sourceBytes = "source_bytes"
        case target
        case estimatedOutputBytes = "estimated_output_bytes"
        case peakConversionRAMBytes = "peak_conversion_ram_bytes"
        case availableRAMBytes = "available_ram_bytes"
        case fitsConversionOnThisMac = "fits_conversion_on_this_mac"
        case outputFitsInference = "output_fits_inference"
        case supportsPVTune = "supports_pv_tune"
        case supportsQAT = "supports_qat"
        case containerFormat = "container_format"
        case supportedTargets = "supported_targets"
        case warnings
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sourceId = try c.decode(String.self, forKey: .sourceId)
        sourceFormat = try c.decode(String.self, forKey: .sourceFormat)
        sourceBytes = try c.decode(Int64.self, forKey: .sourceBytes)
        target = try c.decode(String.self, forKey: .target)
        estimatedOutputBytes = try c.decode(Int64.self, forKey: .estimatedOutputBytes)
        peakConversionRAMBytes = try c.decode(Int64.self, forKey: .peakConversionRAMBytes)
        availableRAMBytes = try c.decode(Int64.self, forKey: .availableRAMBytes)
        fitsConversionOnThisMac = try c.decode(Bool.self, forKey: .fitsConversionOnThisMac)
        outputFitsInference = try c.decode(Bool.self, forKey: .outputFitsInference)
        supportsPVTune = try c.decode(Bool.self, forKey: .supportsPVTune)
        supportsQAT = try c.decodeIfPresent(Bool.self, forKey: .supportsQAT) ?? ((try? QuantizationTarget.parse(target).supportsQAT) ?? false)
        containerFormat = try c.decodeIfPresent(ModelContainerFormat.self, forKey: .containerFormat) ?? .safetensors
        supportedTargets = try c.decodeIfPresent([String].self, forKey: .supportedTargets) ?? QuantizationTarget.standardCatalogSpecs
        warnings = try c.decodeIfPresent([String].self, forKey: .warnings) ?? []
    }
}

public struct ModelConversionProgress: Sendable, Equatable, Codable {
    public var phase: String
    public var completed: Int
    public var total: Int
    public var message: String
    public var valKLBefore: Double?
    public var valKLCurrent: Double?

    public init(
        phase: String,
        completed: Int,
        total: Int,
        message: String,
        valKLBefore: Double? = nil,
        valKLCurrent: Double? = nil
    ) {
        self.phase = phase
        self.completed = completed
        self.total = total
        self.message = message
        self.valKLBefore = valKLBefore
        self.valKLCurrent = valKLCurrent
    }

    enum CodingKeys: String, CodingKey {
        case phase, completed, total, message
        case valKLBefore = "val_kl_before"
        case valKLCurrent = "val_kl_current"
    }
}

public struct ModelConversionPVSummary: Sendable, Equatable, Codable {
    public var valKLBefore: Double
    public var valKLAfter: Double
    public var updatedCodes: Int

    public init(valKLBefore: Double, valKLAfter: Double, updatedCodes: Int) {
        self.valKLBefore = valKLBefore
        self.valKLAfter = valKLAfter
        self.updatedCodes = updatedCodes
    }

    enum CodingKeys: String, CodingKey {
        case valKLBefore = "val_kl_before"
        case valKLAfter = "val_kl_after"
        case updatedCodes = "updated_codes"
    }
}

public struct ModelConversionResult: Sendable, Equatable, Codable {
    public var outputId: String
    public var bytesBefore: Int64
    public var bytesAfter: Int64
    public var shards: Int
    public var pvTune: ModelConversionPVSummary?
    public var qat: ModelConversionQATSummary? = nil
    public var audit: QuantizationAuditVerdict?
    public var zeroDequantMergedLayers: Int?
    public var adapterInitPath: String?

    public init(
        outputId: String,
        bytesBefore: Int64,
        bytesAfter: Int64,
        shards: Int,
        pvTune: ModelConversionPVSummary? = nil,
        audit: QuantizationAuditVerdict? = nil
    ) {
        self.outputId = outputId
        self.bytesBefore = bytesBefore
        self.bytesAfter = bytesAfter
        self.shards = shards
        self.pvTune = pvTune
        self.audit = audit
        self.zeroDequantMergedLayers = nil
        self.adapterInitPath = nil
    }

    enum CodingKeys: String, CodingKey {
        case outputId = "output_id"
        case bytesBefore = "bytes_before"
        case bytesAfter = "bytes_after"
        case shards, qat, audit
        case pvTune = "pv_tune"
        case zeroDequantMergedLayers = "zero_dequant_merged_layers"
        case adapterInitPath = "adapter_init_path"
    }
}

public protocol ModelConversionService: Sendable {
    func plan(
        source: String,
        target: QuantizationTarget,
        budgetGB: Double?,
        pvTune: Bool,
        qatRefine: Bool,
        cacheRoot: URL
    ) async throws -> ModelConversionPlan

    func convert(
        _ request: ModelConversionRequest,
        cacheRoot: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> ModelConversionResult
}

extension ModelConversionService {
    public func plan(
        source: String,
        target: QuantizationTarget,
        budgetGB: Double?,
        pvTune: Bool,
        cacheRoot: URL
    ) async throws -> ModelConversionPlan {
        try await plan(source: source, target: target, budgetGB: budgetGB, pvTune: pvTune, qatRefine: false, cacheRoot: cacheRoot)
    }
}

extension ModelConversionRequest {
    public var hasSurgeryRankParameters: Bool {
        surgeryLatentHeads != nil
            || surgeryRopeRank != nil
            || surgeryValueRank != nil
            || surgeryNopeRank != nil
            || surgeryInputRank != nil
    }

    public func validateSurgery() throws(BasaltError) {
        if let surgery {
            guard surgery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == Tucker3DGaugeConfig.cliSurgeryName else {
                throw .invalidRequestStructure(
                    details: "Unsupported surgery '\(surgery)'. Expected '\(Tucker3DGaugeConfig.cliSurgeryName)'.")
            }
            guard case .tucker3dGaugeRoPE = target else {
                throw .invalidRequestStructure(
                    details: "Surgery '\(Tucker3DGaugeConfig.cliSurgeryName)' requires target '\(Tucker3DGaugeConfig.cliSurgeryName)'.")
            }
        }
        guard case .tucker3dGaugeRoPE(let rH, let rr, let rv) = target else {
            if hasSurgeryRankParameters {
                throw .invalidRequestStructure(
                    details: "Surgery rank parameters require target '\(Tucker3DGaugeConfig.cliSurgeryName)'.")
            }
            return
        }
        let cfg = Tucker3DGaugeConfig(
            latentHeads: surgeryLatentHeads ?? rH,
            ropeRank: surgeryRopeRank ?? rr,
            nopeRank: surgeryNopeRank,
            valueRank: surgeryValueRank ?? rv,
            inputRank: surgeryInputRank
        )
        try cfg.validate()
    }
}
