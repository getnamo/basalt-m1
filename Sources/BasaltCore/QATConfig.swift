import Foundation

public enum QATGridKind: String, Sendable, Equatable, Codable, CaseIterable {
    case affine
    case mxfp4
    case nvfp4
    case nf4
    case macaqAffine = "macaq-affine"
    case macaqMXFP4 = "macaq-mxfp4"
    case macaqLearnedLevels = "macaq-lv"
}

public struct QATGridSpec: Sendable, Equatable, Codable {
    public var kind: QATGridKind
    public var bits: Int
    public var groupSize: Int
    public var hadamardBlock: Int?

    public init(kind: QATGridKind, bits: Int = 4, groupSize: Int = 64, hadamardBlock: Int? = nil) {
        self.kind = kind
        self.bits = bits
        self.groupSize = groupSize
        self.hadamardBlock = hadamardBlock
    }

    public static func from(target: QuantizationTarget, hadamardBlock: Int? = nil) throws(BasaltError) -> QATGridSpec {
        let block = hadamardBlock ?? 64
        switch target {
        case .affine(let b, let g):
            let spec = QATGridSpec(kind: .affine, bits: b, groupSize: g)
            try spec.validate()
            return spec
        case .mixed(_, let hi, let g):
            let spec = QATGridSpec(kind: .affine, bits: hi, groupSize: g)
            try spec.validate()
            return spec
        case .mxfp4:
            return QATGridSpec(kind: .mxfp4, bits: 4, groupSize: 32)
        case .nvfp4:
            return QATGridSpec(kind: .nvfp4, bits: 4, groupSize: 16)
        case .nf4(let g):
            let spec = QATGridSpec(kind: .nf4, bits: 4, groupSize: g)
            try spec.validate()
            return spec
        case .macaqAffine(let b, let g):
            let spec = QATGridSpec(kind: .macaqAffine, bits: b, groupSize: g, hadamardBlock: block)
            try spec.validate()
            return spec
        case .macaqLearnedLevels(let g):
            let spec = QATGridSpec(kind: .macaqLearnedLevels, bits: 4, groupSize: g, hadamardBlock: block)
            try spec.validate()
            return spec
        case .macaqMXFP4:
            let spec = QATGridSpec(kind: .macaqMXFP4, bits: 4, groupSize: 32, hadamardBlock: block)
            try spec.validate()
            return spec
        case .macaqMoEBudget:
            let spec = QATGridSpec(kind: .macaqAffine, bits: 3, groupSize: 64, hadamardBlock: block)
            try spec.validate()
            return spec
        case .denseBF16, .denseFP16, .macaqVectorCodebook, .flatQuant, .lirQuant, .qtip, .qtipBudget, .gsqRCO, .ggufQ2_0, .gaugeRoPE, .tucker3dGaugeRoPE:
            throw .invalidRequestStructure(details: "qat: target '\(target.specString)' does not support STE QAT refinement")
        }
    }

    public static func parse(_ raw: String) throws(BasaltError) -> QATGridSpec {
        let target = try QuantizationTarget.parse(raw)
        return try from(target: target)
    }

    public func validate() throws(BasaltError) {
        switch kind {
        case .affine:
            guard [2, 3, 4, 5, 6, 8].contains(bits), [32, 64, 128].contains(groupSize) else {
                throw .invalidRequestStructure(details: "qat: affine grid requires bits in 2/3/4/5/6/8 and groupSize in 32/64/128")
            }
        case .mxfp4:
            guard bits == 4, groupSize == 32 else {
                throw .invalidRequestStructure(details: "qat: mxfp4 grid requires 4 bits and groupSize 32")
            }
        case .nvfp4:
            guard bits == 4, groupSize == 16 else {
                throw .invalidRequestStructure(details: "qat: nvfp4 grid requires 4 bits and groupSize 16")
            }
        case .nf4:
            guard bits == 4, [32, 64, 128].contains(groupSize) else {
                throw .invalidRequestStructure(details: "qat: nf4 grid requires 4 bits and groupSize in 32/64/128")
            }
        case .macaqAffine:
            guard [2, 3, 4].contains(bits), [32, 64, 128].contains(groupSize), [32, 64].contains(hadamardBlock ?? 64) else {
                throw .invalidRequestStructure(details: "qat: macaq-affine requires bits in 2/3/4, groupSize in 32/64/128, block in 32/64")
            }
        case .macaqMXFP4:
            guard bits == 4, groupSize == 32, [32, 64].contains(hadamardBlock ?? 64) else {
                throw .invalidRequestStructure(details: "qat: macaq-mxfp4 requires 4 bits, groupSize 32, block in 32/64")
            }
        case .macaqLearnedLevels:
            guard bits == 4, [32, 64, 128].contains(groupSize), [32, 64].contains(hadamardBlock ?? 64) else {
                throw .invalidRequestStructure(details: "qat: macaq-lv requires 4 bits, groupSize in 32/64/128, block in 32/64")
            }
        }
    }
}

public enum QADLossKind: String, Sendable, Equatable, Codable, CaseIterable {
    case forwardKL = "forward-kl"
    case reverseKL = "reverse-kl"
    case jsd = "jsd"
}

public enum QATActivationMode: String, Sendable, Equatable, Codable, CaseIterable {
    case w4a16 = "w4a16"
    case w4a8 = "w4a8"
    case w4a4 = "w4a4"
}

public struct QATRefineConfig: Sendable, Equatable, Codable {
    public var stepsPerWindow: Int = 8
    public var learningRate: Float = 2e-5
    public var windowBlocks: Int = 2
    public var maxGradNorm: Float = 1.0
    public var lossKind: QADLossKind = .forwardKL
    public var activationMode: QATActivationMode = .w4a16
    public var calibrationBatches: Int = 16
    public var seqLen: Int = 128
    public var maxActiveElements: Int = 150_000_000
    public var maxSwitchExperts: Int = 16

    public init(
        stepsPerWindow: Int = 8,
        learningRate: Float = 2e-5,
        lossKind: QADLossKind = .forwardKL,
        activationMode: QATActivationMode = .w4a16
    ) {
        self.stepsPerWindow = stepsPerWindow
        self.learningRate = learningRate
        self.lossKind = lossKind
        self.activationMode = activationMode
    }

    public func validate() throws(BasaltError) {
        guard (1 ... 1000).contains(stepsPerWindow) else {
            throw .invalidRequestStructure(details: "qat: stepsPerWindow must be in 1...1000")
        }
        guard learningRate.isFinite, learningRate > 0, learningRate <= 1 else {
            throw .invalidRequestStructure(details: "qat: learningRate must lie in (0, 1]")
        }
        guard (1 ... 32).contains(windowBlocks) else {
            throw .invalidRequestStructure(details: "qat: windowBlocks must be in 1...32")
        }
        guard maxGradNorm.isFinite, maxGradNorm > 0 else {
            throw .invalidRequestStructure(details: "qat: maxGradNorm must be positive")
        }
        guard calibrationBatches >= 2, seqLen >= 16, maxActiveElements >= 1024, maxSwitchExperts >= 1 else {
            throw .invalidRequestStructure(details: "qat: invalid calibration or window budget")
        }
    }

    enum CodingKeys: String, CodingKey {
        case stepsPerWindow = "steps_per_window"
        case learningRate = "learning_rate"
        case windowBlocks = "window_blocks"
        case maxGradNorm = "max_grad_norm"
        case lossKind = "loss_kind"
        case activationMode = "activation_mode"
        case calibrationBatches = "calibration_batches"
        case seqLen = "seq_len"
        case maxActiveElements = "max_active_elements"
        case maxSwitchExperts = "max_switch_experts"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        stepsPerWindow = try c.decodeIfPresent(Int.self, forKey: .stepsPerWindow) ?? 8
        learningRate = try c.decodeIfPresent(Float.self, forKey: .learningRate) ?? 2e-5
        windowBlocks = try c.decodeIfPresent(Int.self, forKey: .windowBlocks) ?? 2
        maxGradNorm = try c.decodeIfPresent(Float.self, forKey: .maxGradNorm) ?? 1.0
        lossKind = try c.decodeIfPresent(QADLossKind.self, forKey: .lossKind) ?? .forwardKL
        activationMode = try c.decodeIfPresent(QATActivationMode.self, forKey: .activationMode) ?? .w4a16
        calibrationBatches = try c.decodeIfPresent(Int.self, forKey: .calibrationBatches) ?? 16
        seqLen = try c.decodeIfPresent(Int.self, forKey: .seqLen) ?? 128
        maxActiveElements = try c.decodeIfPresent(Int.self, forKey: .maxActiveElements) ?? 150_000_000
        maxSwitchExperts = try c.decodeIfPresent(Int.self, forKey: .maxSwitchExperts) ?? 16
    }
}

public struct QATTrainConfig: Sendable, Equatable, Codable {
    public var targetSpec: String?
    public var activationMode: QATActivationMode = .w4a16
    public var qadEnabled: Bool = false
    public var qadTeacher: String?
    public var qadLoss: QADLossKind = .forwardKL
    public var qadAlpha: Float = 0.5
    public var qarlEnabled: Bool = false

    public init(
        targetSpec: String? = nil,
        activationMode: QATActivationMode = .w4a16,
        qadEnabled: Bool = false,
        qadLoss: QADLossKind = .forwardKL,
        qadAlpha: Float = 0.5,
        qarlEnabled: Bool = false
    ) {
        self.targetSpec = targetSpec
        self.activationMode = activationMode
        self.qadEnabled = qadEnabled
        self.qadLoss = qadLoss
        self.qadAlpha = qadAlpha
        self.qarlEnabled = qarlEnabled
    }

    public func validate(prefix: String = "qat") throws(BasaltError) {
        if let raw = targetSpec?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty {
            _ = try QATGridSpec.parse(raw)
        }
        guard qadAlpha.isFinite, (0.0 ... 1.0).contains(qadAlpha) else {
            throw .invalidRequestStructure(details: "\(prefix): qadAlpha must lie in [0, 1]")
        }
        if let teacher = qadTeacher, teacher.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw .invalidRequestStructure(details: "\(prefix): qadTeacher must not be blank")
        }
    }

    enum CodingKeys: String, CodingKey {
        case targetSpec = "target_spec"
        case activationMode = "activation_mode"
        case qadEnabled = "qad_enabled"
        case qadTeacher = "qad_teacher"
        case qadLoss = "qad_loss"
        case qadAlpha = "qad_alpha"
        case qarlEnabled = "qarl_enabled"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        targetSpec = try c.decodeIfPresent(String.self, forKey: .targetSpec)
        activationMode = try c.decodeIfPresent(QATActivationMode.self, forKey: .activationMode) ?? .w4a16
        qadEnabled = try c.decodeIfPresent(Bool.self, forKey: .qadEnabled) ?? false
        qadTeacher = try c.decodeIfPresent(String.self, forKey: .qadTeacher)
        qadLoss = try c.decodeIfPresent(QADLossKind.self, forKey: .qadLoss) ?? .forwardKL
        qadAlpha = try c.decodeIfPresent(Float.self, forKey: .qadAlpha) ?? 0.5
        qarlEnabled = try c.decodeIfPresent(Bool.self, forKey: .qarlEnabled) ?? false
    }
}

public struct ModelConversionQATSummary: Sendable, Equatable, Codable {
    public var valKLBefore: Double
    public var valKLAfter: Double
    public var refinedLayers: Int
    public var acceptedWindows: Int
    public var rolledBackWindows: Int

    public init(
        valKLBefore: Double,
        valKLAfter: Double,
        refinedLayers: Int,
        acceptedWindows: Int,
        rolledBackWindows: Int
    ) {
        self.valKLBefore = valKLBefore
        self.valKLAfter = valKLAfter
        self.refinedLayers = refinedLayers
        self.acceptedWindows = acceptedWindows
        self.rolledBackWindows = rolledBackWindows
    }

    enum CodingKeys: String, CodingKey {
        case valKLBefore = "val_kl_before"
        case valKLAfter = "val_kl_after"
        case refinedLayers = "refined_layers"
        case acceptedWindows = "accepted_windows"
        case rolledBackWindows = "rolled_back_windows"
    }
}
