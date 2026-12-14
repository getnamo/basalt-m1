import BasaltCore
import Foundation

public enum ConversionTargetFamily: String, Sendable, CaseIterable, Identifiable {
    case macaq
    case macaqLearnedLevels
    case macaqVectorCodebook
    case macaqMoE
    case flatQuant
    case lirQuant
    case affine
    case mxfp4
    case nvfp4
    case nf4
    case qtip
    case qtipBudget
    case gsqRCO
    case ggufQ2_0
    case dense
    case gaugeRoPE
    case tucker3dGaugeRoPE

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .macaq: "MACaQ (Hadamard + Flip)"
        case .macaqLearnedLevels: "MACaQ Learned Levels (16-LUT)"
        case .macaqVectorCodebook: "MACaQ Vector Codebook (4D VQ)"
        case .macaqMoE: "MACaQ MoE (Router-Weighted)"
        case .flatQuant: "FlatQuant (Kronecker P1⊗P2)"
        case .lirQuant: "LIRQuant (Givens Subspace)"
        case .affine: "Standard Affine"
        case .mxfp4: "OCP MXFP4"
        case .nvfp4: "NVIDIA NVFP4"
        case .nf4: "NF4 NormalFloat"
        case .qtip: "QTIP Trellis"
        case .qtipBudget: "QTIP Mixed Budget"
        case .gsqRCO: "GSQ-RCO Mixed"
        case .ggufQ2_0: "GGUF Q2_0 (64-Block 2-Bit)"
        case .dense: "Dense (BF16 / FP16)"
        case .gaugeRoPE: "GaugeRoPE KV Codec (Weights Unchanged)"
        case .tucker3dGaugeRoPE: "Tucker-3D + GaugeRoPE Surgery"
        }
    }
}

public struct ConversionDraft: Sendable, Equatable {
    public var sourceId: String
    public var sourceBytes: Int64
    public var family: ConversionTargetFamily = .macaq
    public var bits: Int = 4
    public var groupSize: Int = 64
    public var useMXFP4InMACaQ: Bool = false
    public var hadamardBlock: Int = 64
    public var vqCodebookSize: Int = 65_536
    public var lirSubspaceDim: Int = 128
    public var moeBudgetBPW: Double = 2.8
    public var qtipRate: Double = 2.5
    public var budgetBPW: Double = 3.0
    public var denseFP16: Bool = false
    public var tuckerLatentHeads: Int = 2
    public var recipe: String = "sinq"
    public var loftqRank: Int = 16
    public var loftqIterations: Int = 5
    public var adapterMergeMode: AdapterMergeMode = .auto
    public var pvTune: Bool = true
    public var pvPreset: PVTunePreset = .balanced
    public var pvTeacher: String = ""
    public var adapterRepoId: String = ""
    public var moeFuseMean: Bool = false
    public var qatRefine: Bool = false
    public var qatSteps: Int = 8
    public var qatLoss: QADLossKind = .forwardKL
    public var qatActMode: QATActivationMode = .w4a16
    public var runPostQuantAudit: Bool = false
    public var containerFormat: ModelContainerFormat = .safetensors
    public var outputId: String
    public var plan: ModelConversionPlan?

    public init(sourceId: String, sourceBytes: Int64) {
        self.sourceId = sourceId
        self.sourceBytes = sourceBytes
        let lower = sourceId.lowercased()
        let baseName = sourceId.split(separator: "/").last.map(String.init) ?? "model"
        if lower.contains("seedvr2") || lower.contains("seed_vr2") {
            self.family = .affine
            self.bits = 8
            self.recipe = "sinq"
            self.pvTune = false
            self.outputId = "local/\(baseName)-8bit"
        } else if lower.contains("flux") || lower.contains("qwen-image") || lower.contains("fibo") || lower.contains("ace-step") {
            self.family = .macaq
            self.useMXFP4InMACaQ = true
            self.hadamardBlock = 32
            self.pvTune = false
            self.outputId = "local/\(baseName)-MACaQ-MXFP4"
        } else {
            self.outputId = "local/\(baseName)-MACaQ-4bit-PV"
        }
    }

    public var resolvedTarget: QuantizationTarget {
        switch family {
        case .macaq:
            useMXFP4InMACaQ ? .macaqMXFP4 : .macaqAffine(bits: min(max(bits, 2), 4), groupSize: groupSize)
        case .macaqLearnedLevels:
            .macaqLearnedLevels(groupSize: groupSize)
        case .macaqVectorCodebook:
            .macaqVectorCodebook(codebookSize: vqCodebookSize, groupSize: groupSize)
        case .macaqMoE:
            .macaqMoEBudget(bpw: moeBudgetBPW)
        case .flatQuant:
            .flatQuant(bits: [2, 3, 4, 8].contains(bits) ? bits : 4, groupSize: groupSize)
        case .lirQuant:
            .lirQuant(
                bits: [2, 3, 4, 8].contains(bits) ? bits : 4,
                groupSize: groupSize,
                subspaceDim: [32, 64, 128, 256].contains(lirSubspaceDim) ? lirSubspaceDim : 128)
        case .affine:
            .affine(bits: bits, groupSize: groupSize)
        case .mxfp4:
            .mxfp4
        case .nvfp4:
            .nvfp4
        case .nf4:
            .nf4(groupSize: groupSize)
        case .qtip:
            .qtip(bpw: qtipRate)
        case .qtipBudget:
            .qtipBudget(bpw: budgetBPW)
        case .gsqRCO:
            .gsqRCO(bpw: budgetBPW)
        case .ggufQ2_0:
            .ggufQ2_0
        case .dense:
            denseFP16 ? .denseFP16 : .denseBF16
        case .gaugeRoPE:
            .gaugeRoPE
        case .tucker3dGaugeRoPE:
            .tucker3dGaugeRoPE(latentHeads: max(1, tuckerLatentHeads), ropeRank: nil, valueRank: nil)
        }
    }

    public var supportedBits: [Int] {
        switch family {
        case .macaq: [2, 3, 4]
        case .macaqLearnedLevels, .macaqVectorCodebook: [4]
        case .flatQuant, .lirQuant: [2, 3, 4, 8]
        case .affine: [2, 3, 4, 5, 6, 8]
        case .macaqMoE, .mxfp4, .nvfp4, .nf4, .qtip, .qtipBudget, .gsqRCO, .ggufQ2_0, .dense, .gaugeRoPE, .tucker3dGaugeRoPE: [bits]
        }
    }

    public var supportedRecipes: [QuantizationRecipe] {
        let target = resolvedTarget
        return [.sinq, .asinq, .moeRW, .rtn, .loftq, .qpissa, .irQLoRA].filter { $0.supports(target: target) }
    }

    public func clampingBits() -> ConversionDraft {
        var next = self
        if !supportedBits.contains(bits) { next.bits = supportedBits.contains(4) ? 4 : supportedBits.last ?? bits }
        if next.adapterRepoId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { next.moeFuseMean = false }
        let allowed = next.supportedRecipes.map(\.rawValue)
        if !allowed.contains(next.recipe) { next.recipe = allowed.first ?? QuantizationRecipe.rtn.rawValue }
        if !AdapterMethod.allowedRanks.contains(next.loftqRank) { next.loftqRank = 16 }
        next.loftqIterations = min(max(1, next.loftqIterations), 20)
        next.vqCodebookSize = min(max(16, next.vqCodebookSize), 65_536)
        if !next.resolvedTarget.supportsZeroDequant && next.adapterMergeMode == .zeroDequant {
            next.adapterMergeMode = .auto
        }
        return next
    }

    public mutating func refreshSuggestedOutputId() {
        let rawBase = sourceId.split(separator: "/").last.map(String.init) ?? "model"
        let stripped = rawBase
            .replacingOccurrences(of: "-4bit", with: "")
            .replacingOccurrences(of: "-8bit", with: "")
            .replacingOccurrences(of: "-bf16", with: "")
        let suffix = (pvTune && resolvedTarget.supportsPVTune) ? "-PV" : ""
        let containerSuffix = containerFormat == .bslt ? "-bslt" : ""
        outputId = "local/\(stripped)-\(resolvedTarget.suggestedTag)\(suffix)\(containerSuffix)"
    }

    public func toRequest() -> ModelConversionRequest {
        let target = resolvedTarget
        let effectiveRecipe = family == .macaqMoE ? "moe-rw" : recipe
        var req = ModelConversionRequest(
            source: sourceId,
            outputId: outputId.trimmingCharacters(in: .whitespacesAndNewlines),
            target: target,
            recipe: effectiveRecipe,
            pvTune: pvTune && target.supportsPVTune,
            stream: true)
        req.hadamardBlock = (family == .macaq || family == .macaqLearnedLevels || family == .macaqVectorCodebook || family == .macaqMoE) ? hadamardBlock : nil
        if family == .tucker3dGaugeRoPE {
            req.surgery = Tucker3DGaugeConfig.cliSurgeryName
            req.surgeryLatentHeads = max(1, tuckerLatentHeads)
        }
        req.pvPreset = pvPreset
        req.pvTeacher = pvTeacher.isEmpty ? nil : pvTeacher
        applyAdapterAndQuantAlignedFields(to: &req, effectiveRecipe: effectiveRecipe)
        applyQATFields(to: &req, target: target)
        req.auditSuitePath = runPostQuantAudit ? "default" : nil
        req.containerFormat = containerFormat
        return req
    }

    private func applyAdapterAndQuantAlignedFields(to req: inout ModelConversionRequest, effectiveRecipe: String) {
        let trimmedAdapter = adapterRepoId.trimmingCharacters(in: .whitespacesAndNewlines)
        req.adapter = trimmedAdapter.isEmpty ? nil : trimmedAdapter
        req.moeFuseMean = !trimmedAdapter.isEmpty && moeFuseMean
        req.adapterMergeMode = trimmedAdapter.isEmpty ? .auto : adapterMergeMode
        if QuantizationRecipe(rawValue: effectiveRecipe)?.emitsInitialAdapter == true {
            req.loftqRank = loftqRank
            req.loftqIterations = effectiveRecipe == QuantizationRecipe.qpissa.rawValue ? 1 : loftqIterations
        }
    }

    private func applyQATFields(to req: inout ModelConversionRequest, target: QuantizationTarget) {
        req.qatRefine = qatRefine && target.supportsQAT
        guard req.qatRefine else { return }
        req.qatSteps = qatSteps
        req.qatLoss = qatLoss
        req.qatActMode = qatActMode
    }
}

public struct ConversionJobState: Sendable, Equatable {
    public var sourceId: String
    public var outputId: String
    public var targetSpec: String
    public var phase: String = "starting"
    public var completed: Int = 0
    public var total: Int = 4
    public var message: String = "Preparing conversion…"
    public var valKLBefore: Double?
    public var valKLCurrent: Double?
    public var active: Bool = true
    public var error: String?

    public init(sourceId: String, outputId: String, targetSpec: String) {
        self.sourceId = sourceId
        self.outputId = outputId
        self.targetSpec = targetSpec
    }

    public var fraction: Double {
        guard total > 0 else { return 0 }
        return min(1.0, max(0.0, Double(completed) / Double(total)))
    }
}

extension LibraryReducer {
    static func reduceConversion(_ state: inout LibraryState, _ action: LibraryAction) -> [LibraryEffect] {
        switch action {
        case .openConvert, .updateConvertDraft, .closeConvert, .conversionPlanned, .startConversion:
            return reduceDraftConversion(&state, action)
        case .conversionProgressed, .conversionCompleted, .conversionFailed, .cancelConversion:
            return reduceActiveConversion(&state, action)
        default:
            return []
        }
    }

    private static func reduceDraftConversion(_ state: inout LibraryState, _ action: LibraryAction) -> [LibraryEffect] {
        switch action {
        case .openConvert(let model):
            let draft = ConversionDraft(sourceId: model.id, sourceBytes: model.sizeBytes)
            state.convertDraft = draft
            let target = draft.resolvedTarget
            return [.planConversion(
                source: draft.sourceId, target: target, budgetGB: nil,
                pvTune: draft.pvTune && target.supportsPVTune,
                qatRefine: draft.qatRefine && target.supportsQAT)]
        case .updateConvertDraft(let proposed):
            let prev = state.convertDraft
            let next = proposed.clampingBits()
            state.convertDraft = next
            guard prev?.resolvedTarget != next.resolvedTarget
                || prev?.pvTune != next.pvTune
                || prev?.qatRefine != next.qatRefine else { return [] }
            let target = next.resolvedTarget
            return [.planConversion(
                source: next.sourceId, target: target, budgetGB: nil,
                pvTune: next.pvTune && target.supportsPVTune,
                qatRefine: next.qatRefine && target.supportsQAT)]
        case .closeConvert:
            state.convertDraft = nil
            return []
        case .conversionPlanned(let plan):
            if state.convertDraft?.sourceId == plan.sourceId { state.convertDraft?.plan = plan }
            return []
        case .startConversion:
            return startConversionFromDraft(&state)
        default:
            return []
        }
    }

    private static func startConversionFromDraft(_ state: inout LibraryState) -> [LibraryEffect] {
        guard let draft = state.convertDraft else { return [] }
        let req = draft.toRequest()
        guard isRepoID(req.outputId) else {
            state.problem = "\(req.outputId) must be an org/name repo id such as local/model-4bit"
            return []
        }
        if let rawAdapter = req.adapter {
            let repo = rawAdapter.hasPrefix(ServedAdapterSource.repositoryPrefix)
                ? String(rawAdapter.dropFirst(ServedAdapterSource.repositoryPrefix.count))
                : rawAdapter
            guard isRepoID(repo) else {
                state.problem = "\(rawAdapter) must be an org/name adapter repo id"
                return []
            }
        }
        guard state.conversions.values.allSatisfy({ !$0.active }) else {
            state.problem = "Another conversion is currently running"
            return []
        }
        state.conversions[req.outputId] = ConversionJobState(
            sourceId: req.source, outputId: req.outputId, targetSpec: req.target.specString)
        state.convertDraft = nil
        state.problem = nil
        return [.convert(req)]
    }

    private static func reduceActiveConversion(_ state: inout LibraryState, _ action: LibraryAction) -> [LibraryEffect] {
        switch action {
        case .conversionProgressed(let id, let prog):
            state.conversions[id]?.phase = prog.phase
            state.conversions[id]?.completed = prog.completed
            state.conversions[id]?.total = prog.total
            state.conversions[id]?.message = prog.message
            if let kl0 = prog.valKLBefore { state.conversions[id]?.valKLBefore = kl0 }
            if let kl1 = prog.valKLCurrent { state.conversions[id]?.valKLCurrent = kl1 }
            return []
        case .conversionCompleted(let id, _):
            state.conversions[id] = nil
            return [.list, .fit(id)]
        case .conversionFailed(let id, let msg):
            state.conversions[id]?.active = false
            state.conversions[id]?.error = msg
            return []
        case .cancelConversion(let id):
            state.conversions[id] = nil
            return [.cancelConversion(id)]
        default:
            return []
        }
    }
}
