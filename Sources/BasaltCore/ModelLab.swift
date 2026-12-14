import Foundation

public protocol ModelLab: ModelResearch {
    func applyAdapter(_ source: AdapterSource, gate: GateRequest?) async throws(BasaltError) -> AdapterVerdict
    func gate(_ request: GateRequest) async throws(BasaltError) -> GateReport
    func pack(_ request: PackRequest) async throws(BasaltError) -> PackReport
    func contrast(_ request: ContrastRequest) async throws(BasaltError) -> ContrastReport
    func commitSteering(_ commit: SteeringCommit) async throws(BasaltError) -> AdapterVerdict
    func train(_ request: TrainRequest) async throws(BasaltError) -> TrainReport
    func trainJEPA(_ request: LeJEPATrainRequest) async throws(BasaltError) -> LeJEPATrainReport
    func searchPlatonicViews(_ request: PlatonicViewSearchRequest) async throws(BasaltError) -> PlatonicViewSearchReport
    func platonicReason(_ request: PlatonicReasonRequest) async throws(BasaltError) -> PlatonicReasonResponse
    func distill(_ request: DistillRequest, lease: StepLease?) async throws(BasaltError) -> DistillReport
    func score(_ request: ScoreRequest) async throws(BasaltError) -> ScoreReport
    func traceTokens(_ request: TokenTraceRequest) async throws(BasaltError) -> TokenTraceReport
    func attributeTokens(_ request: AttributedTokenTraceRequest) async throws(BasaltError) -> AttributedTokenTraceReport
    func activationContrast(_ request: ActivationContrastRequest) async throws(BasaltError) -> ActivationContrastReport
    func phasorProbe(_ request: PhasorProbeRequest) async throws(BasaltError) -> PhasorProbeSummary
    func runDepthDiagnostics(_ request: DepthDiagnosticsRequest) async throws(BasaltError) -> DepthDiagnosticsReport
    func runCausalSweep(_ request: CausalSweepRequest) async throws(BasaltError) -> CausalSweepReport
    func runFaithfulness(_ request: FaithfulnessRequest) async throws(BasaltError) -> FaithfulnessReport
    func runOutlierProfile(_ request: OutlierProfileRequest) async throws(BasaltError) -> OutlierProfileReport
    func runSARMAttribute(_ request: SARMAttributeRequest) async throws(BasaltError) -> SARMFeatureAttribution
    func runSARMSteer(_ request: SARMSteerRequest) async throws(BasaltError) -> SARMSteerReport
    func runConceptControl(_ request: ConceptControlRequest) async throws(BasaltError) -> ConceptControlReport
    func runRewardSHAP(_ request: RewardSHAPRequest) async throws(BasaltError) -> RewardSHAPReport
    func explainInteractions(_ request: InteractionExplainRequest) async throws(BasaltError) -> InteractionExplainReport
    func runDataValuation(_ request: DataValuationRequest) async throws(BasaltError) -> DataValuationReport
    func verifyCheckpoint(_ request: VerifyCheckpointRequest) async throws(BasaltError) -> VerifyCheckpointReport
    func runVLMAttribution(_ request: CrossModalAttributionRequest) async throws(BasaltError) -> CrossModalAttributionReport
    func trainCorpus(_ request: CorpusTrainRequest, lease: StepLease?) async throws(BasaltError) -> CorpusTrainReport
    func exportOverlay(_ id: OverlayID) async throws(BasaltError) -> OverlayManifest
    func importOverlay(_ manifest: OverlayManifest, gate: GateRequest?) async throws(BasaltError) -> AdapterVerdict
    func composeAdapters(_ request: AdapterComposeRequest) async throws(BasaltError) -> AdapterComposeResult
    func distillAdditiveEBM(_ request: AdditiveEBMDistillRequest) async throws(BasaltError) -> AdditiveEBMDistillReport
    func runSelfEdit(
        _ request: SelfEditRunRequest,
        editor: (any EditSessionEditor)?,
        onProgress: @escaping @Sendable (SelfEditProgressUpdate) async -> Void
    ) async throws(BasaltError) -> SelfEditRunOutcome
}

extension ModelLab {
    public func applyAdapter(_ source: AdapterSource, gate: GateRequest?) async throws(BasaltError) -> AdapterVerdict { throw Self.unavailable("adapters") }
    public func gate(_ request: GateRequest) async throws(BasaltError) -> GateReport { throw Self.unavailable("quality gate") }
    public func pack(_ request: PackRequest) async throws(BasaltError) -> PackReport { throw Self.unavailable("tensor pack") }
    public func contrast(_ request: ContrastRequest) async throws(BasaltError) -> ContrastReport { throw Self.unavailable("contrastive steering") }
    public func commitSteering(_ commit: SteeringCommit) async throws(BasaltError) -> AdapterVerdict { throw Self.unavailable("steering commit") }
    public func train(_ request: TrainRequest) async throws(BasaltError) -> TrainReport { throw Self.unavailable("expert training") }
    public func trainJEPA(_ request: LeJEPATrainRequest) async throws(BasaltError) -> LeJEPATrainReport { throw Self.unavailable("JEPA training") }
    public func searchPlatonicViews(_ request: PlatonicViewSearchRequest) async throws(BasaltError) -> PlatonicViewSearchReport {
        throw Self.unavailable("platonic view search")
    }
    public func platonicReason(_ request: PlatonicReasonRequest) async throws(BasaltError) -> PlatonicReasonResponse {
        throw Self.unavailable("platonic reasoning")
    }
    public func distill(_ request: DistillRequest, lease: StepLease?) async throws(BasaltError) -> DistillReport { throw Self.unavailable("distillation") }
    public func score(_ request: ScoreRequest) async throws(BasaltError) -> ScoreReport { throw Self.unavailable("scoring") }
    public func traceTokens(_ request: TokenTraceRequest) async throws(BasaltError) -> TokenTraceReport { throw Self.unavailable("token tracing") }
    public func attributeTokens(_ request: AttributedTokenTraceRequest) async throws(BasaltError) -> AttributedTokenTraceReport {
        throw Self.unavailable("token attribution")
    }
    public func activationContrast(_ request: ActivationContrastRequest) async throws(BasaltError) -> ActivationContrastReport {
        throw Self.unavailable("activation contrast")
    }
    public func phasorProbe(_ request: PhasorProbeRequest) async throws(BasaltError) -> PhasorProbeSummary {
        throw Self.unavailable("phasor probe")
    }
    public func runDepthDiagnostics(_ request: DepthDiagnosticsRequest) async throws(BasaltError) -> DepthDiagnosticsReport {
        throw Self.unavailable("depth diagnostics")
    }
    public func runCausalSweep(_ request: CausalSweepRequest) async throws(BasaltError) -> CausalSweepReport {
        throw Self.unavailable("causal sweep")
    }
    public func runFaithfulness(_ request: FaithfulnessRequest) async throws(BasaltError) -> FaithfulnessReport {
        throw Self.unavailable("faithfulness attribution")
    }
    public func runOutlierProfile(_ request: OutlierProfileRequest) async throws(BasaltError) -> OutlierProfileReport {
        throw Self.unavailable("outlier profile")
    }
    public func runSARMAttribute(_ request: SARMAttributeRequest) async throws(BasaltError) -> SARMFeatureAttribution {
        throw Self.unavailable("SARM attribution")
    }
    public func runSARMSteer(_ request: SARMSteerRequest) async throws(BasaltError) -> SARMSteerReport {
        throw Self.unavailable("SARM steering")
    }
    public func runConceptControl(_ request: ConceptControlRequest) async throws(BasaltError) -> ConceptControlReport {
        throw Self.unavailable("concept control")
    }
    public func runRewardSHAP(_ request: RewardSHAPRequest) async throws(BasaltError) -> RewardSHAPReport {
        throw Self.unavailable("reward SHAP")
    }
    public func explainInteractions(_ request: InteractionExplainRequest) async throws(BasaltError) -> InteractionExplainReport {
        throw Self.unavailable("interaction explanation")
    }
    public func runDataValuation(_ request: DataValuationRequest) async throws(BasaltError) -> DataValuationReport {
        throw Self.unavailable("data valuation")
    }
    public func verifyCheckpoint(_ request: VerifyCheckpointRequest) async throws(BasaltError) -> VerifyCheckpointReport {
        throw Self.unavailable("checkpoint verification")
    }
    public func runVLMAttribution(_ request: CrossModalAttributionRequest) async throws(BasaltError) -> CrossModalAttributionReport {
        throw Self.unavailable("VLM attribution")
    }
    public func trainCorpus(_ request: CorpusTrainRequest, lease: StepLease?) async throws(BasaltError) -> CorpusTrainReport {
        throw Self.unavailable("corpus training")
    }
    public func exportOverlay(_ id: OverlayID) async throws(BasaltError) -> OverlayManifest {
        throw Self.unavailable("overlay export")
    }
    public func importOverlay(_ manifest: OverlayManifest, gate: GateRequest?) async throws(BasaltError) -> AdapterVerdict {
        throw Self.unavailable("overlay import")
    }
    public func composeAdapters(_ request: AdapterComposeRequest) async throws(BasaltError) -> AdapterComposeResult {
        throw Self.unavailable("adapter composition")
    }
    public func distillAdditiveEBM(_ request: AdditiveEBMDistillRequest) async throws(BasaltError) -> AdditiveEBMDistillReport {
        throw Self.unavailable("additive EBM distillation")
    }
    public func runSelfEdit(
        _ request: SelfEditRunRequest,
        editor: (any EditSessionEditor)?,
        onProgress: @escaping @Sendable (SelfEditProgressUpdate) async -> Void
    ) async throws(BasaltError) -> SelfEditRunOutcome {
        throw Self.unavailable("self-rewrite")
    }

    static func unavailable(_ mode: String) -> BasaltError {
        .invalidRequestStructure(details: "\(mode) is not available on this engine")
    }
}

public enum AdapterSource: Sendable, Codable, Equatable {
    case directory(String)
    case rankOne(module: String, input: [Float], output: [Float], scale: Float)
}

public struct GateRequest: Sendable, Codable, Equatable {
    public var heldOut: [String]
    public var maxKL: Float = 0.5
    public var maxPerplexityRise: Float = 0.1
    public var target: [GateTarget] = []

    public init(heldOut: [String], maxKL: Float = 0.5, maxPerplexityRise: Float = 0.1) {
        self.heldOut = heldOut
        self.maxKL = maxKL
        self.maxPerplexityRise = maxPerplexityRise
    }
}

public struct GateTarget: Sendable, Codable, Equatable {
    public var prompt: String
    public var expected: String

    public init(prompt: String, expected: String) {
        self.prompt = prompt
        self.expected = expected
    }
}

public struct GateCheck: Sendable, Codable, Equatable {
    public var name: String
    public var passed: Bool
    public var value: Float
    public var limit: Float
    public var satisfaction: Double?

    public init(name: String, passed: Bool, value: Float, limit: Float, satisfaction: Double? = nil) {
        self.name = name
        self.passed = passed
        self.value = value
        self.limit = limit
        self.satisfaction = satisfaction.map(TNorm.clamp)
    }
}

public struct GateReport: Sendable, Codable {
    public var passed: Bool { checks.allSatisfy(\.passed) }
    public var checks: [GateCheck]
    public var compare: CompareReport?
    public var fisherRaoDistance: Float?
    public var tNorm: TNormSummary?

    public init(
        checks: [GateCheck],
        compare: CompareReport? = nil,
        fisherRaoDistance: Float? = nil,
        tNorm: TNormSummary? = nil
    ) {
        self.checks = checks
        self.compare = compare
        if let fisherRaoDistance {
            self.fisherRaoDistance = fisherRaoDistance
        } else if let rows = compare?.rows, !rows.isEmpty {
            self.fisherRaoDistance = rows.map(\.fisherRaoDistance).reduce(0, +) / Float(rows.count)
        }
        if let tNorm {
            self.tNorm = tNorm
        } else if !checks.isEmpty {
            let degrees = checks.map { $0.satisfaction ?? ($0.passed ? 1.0 : 0.0) }
            self.tNorm = TNormSummary(degrees.span)
        }
    }
}

public struct AdapterVerdict: Sendable, Codable {
    public var overlay: OverlayInfo?
    public var report: GateReport?

    public init(overlay: OverlayInfo?, report: GateReport?) {
        self.overlay = overlay
        self.report = report
    }
}

public enum PackFormat: Sendable, Codable, Equatable {
    case affine(bits: Int, groupSize: Int)
    case mxfp4
    case nf4(groupSize: Int)
    case ternary
    case float16
    case bfloat16
}

public struct PackRequest: Sendable, Codable, Equatable {
    public var tensor: String
    public var format: PackFormat

    public init(tensor: String, format: PackFormat) {
        self.tensor = tensor
        self.format = format
    }
}

public struct PackReport: Sendable, Codable {
    public var overlay: OverlayInfo
    public var bytesBefore: ByteCount
    public var bytesAfter: ByteCount
    public var rmse: Float
    public var maxAbsError: Float
    public var relativeError: Float

    public init(overlay: OverlayInfo, bytesBefore: ByteCount, bytesAfter: ByteCount, rmse: Float, maxAbsError: Float, relativeError: Float) {
        self.overlay = overlay
        self.bytesBefore = bytesBefore
        self.bytesAfter = bytesAfter
        self.rmse = rmse
        self.maxAbsError = maxAbsError
        self.relativeError = relativeError
    }
}

public struct ContrastRequest: Sendable, Codable, Equatable {
    public var positive: [String]
    public var negative: [String]
    public var heldOut: [String]
    public var layers: [Int]?
    public var topHeads = 8
    public var scales: [Float] = [2, 4, 8]
    public var geometry: SteerGeometry = .additive
    public var protectedPrompts: [String] = []
    public var nullspaceMaxRank: Int?
    public var contextGate: ContextSteerGate?
    public var polarityProbes: [PolarityProbe]?
    public var evaluatePolarityFlips = false

    public static let classPrompts = 2...32
    public static let heldOutPrompts = 1...16
    public static let scaleCount = 1...8

    public init(
        positive: [String], negative: [String], heldOut: [String],
        layers: [Int]? = nil, geometry: SteerGeometry = .additive
    ) {
        self.positive = positive
        self.negative = negative
        self.heldOut = heldOut
        self.layers = layers
        self.geometry = geometry
    }
}

public struct DirectionLayer: Sendable, Codable, Equatable {
    public var index: Int
    public var norm: Float
    public var separation: Float

    public init(index: Int, norm: Float, separation: Float) {
        self.index = index
        self.norm = norm
        self.separation = separation
    }
}

public struct HeadEffect: Sendable, Codable, Equatable {
    public var layer: Int
    public var head: Int
    public var effect: Float

    public init(layer: Int, head: Int, effect: Float) {
        self.layer = layer
        self.head = head
        self.effect = effect
    }
}

public struct SteerTrial: Sendable, Codable, Equatable {
    public var scale: Float
    public var klDivergence: Float
    public var fisherRaoDistance: Float
    public var projectionShift: Float
    public var meanLogitDiff: Float
    public var antiSteeringRate: Float

    public init(
        scale: Float,
        klDivergence: Float,
        projectionShift: Float,
        fisherRaoDistance: Float = 0,
        meanLogitDiff: Float = 0,
        antiSteeringRate: Float = 0
    ) {
        self.scale = scale
        self.klDivergence = klDivergence
        self.fisherRaoDistance = fisherRaoDistance
        self.projectionShift = projectionShift
        self.meanLogitDiff = meanLogitDiff
        self.antiSteeringRate = antiSteeringRate
    }
}

public struct ContrastReport: Sendable, Codable {
    public var layers: [DirectionLayer]
    public var bestLayer: Int
    public var direction: [Float]
    public var rawDirection: [Float]?
    public var heads: [HeadEffect]
    public var trials: [SteerTrial]
    public var headKurtosis: Float?
    public var gqaGroups: [GQAGroupEffect] = []
    public var recommendedIntervention: HeadInterventionMode?
    public var steerability: SteerabilitySummary?
    public var nullspaceRank: Int?

    public init(layers: [DirectionLayer], bestLayer: Int, direction: [Float], heads: [HeadEffect], trials: [SteerTrial]) {
        self.layers = layers
        self.bestLayer = bestLayer
        self.direction = direction
        self.heads = heads
        self.trials = trials
    }
}

public struct SteeringCommit: Sendable, Codable, Equatable {
    public var layer: Int
    public var direction: [Float]
    public var scale: Float
    public var gate: GateRequest
    public var positive: [String] = []
    public var negative: [String] = []
    public var protectedPrompts: [String] = []
    public var nullspaceMaxRank: Int?
    public var polarityProbes: [PolarityProbe]?
    public var maxAntiSteeringRate: Float?

    public init(layer: Int, direction: [Float], scale: Float, gate: GateRequest) {
        self.layer = layer
        self.direction = direction
        self.scale = scale
        self.gate = gate
    }
}

public enum TrainingTasks: Sendable, Codable, Equatable {
    case arithmetic(count: Int, seed: UInt64)
    case file(String)
}

public struct TrainRequest: Sendable, Codable, Equatable {
    public var tasks: TrainingTasks
    public var teacher: String?
    public var teacherModel: String?
    public var layers: [Int]?
    public var experts: [Int]?
    public var rank = 8
    public var method: AdapterMethod?
    public var iterations = 200
    public var learningRate: Float = 1e-5
    public var optimizer: TrainingOptimizerKind = .adamw
    public var optimizerOptions: TrainingOptimizerOptions?
    public var adpo: ADPOConfig?
    public var emaDecay: Float?
    public var gate: GateRequest
    public var output: String?
    public var adaLoRASchedule: AdaLoRARankScheduleConfig?
    public var stabilityTelemetryEvery: Int?
    public var adapterInit: AdapterInitMethod?
    public var spectralOptions: SpectralInitOptions?
    public var veraConfig: VeRAConfig?
    public var loftqIterations: Int?
    public var initialAdapterPath: String?
    public var assumeResidualBase: Bool?
    public var ulmfit: ULMFiTConfig?

    public var effectiveMethod: AdapterMethod { method ?? .lora(rank: rank) }
    public var effectiveOptimizerOptions: TrainingOptimizerOptions {
        var resolved = optimizerOptions ?? TrainingOptimizerOptions(kind: optimizer)
        resolved.kind = optimizer
        return resolved
    }

    public init(tasks: TrainingTasks, gate: GateRequest) {
        self.tasks = tasks
        self.gate = gate
    }
}

public struct TrainReport: Sendable, Codable {
    public var collected: Int
    public var verified: Int
    public var losses: [Float]
    public var accuracyBefore: Float
    public var accuracyAfter: Float
    public var preferenceMarginBefore: Float?
    public var preferenceMarginAfter: Float?
    public var entropyBefore: Float?
    public var entropyAfter: Float?
    public var sharpeningTax: Float?
    public var passAtKDiversity: Float?
    public var sharpeningGuardTriggered: Bool?
    public var earlyStoppedStep: Int?
    public var emaApplied: Bool?
    public var adapterDirectory: String?
    public var stabilitySummary: TrainingStabilitySummary?
    public var verdict: AdapterVerdict

    public init(collected: Int, verified: Int, losses: [Float], accuracyBefore: Float, accuracyAfter: Float, verdict: AdapterVerdict) {
        self.collected = collected
        self.verified = verified
        self.losses = losses
        self.accuracyBefore = accuracyBefore
        self.accuracyAfter = accuracyAfter
        self.verdict = verdict
    }
}

public struct LeJEPATrainRequest: Sendable, Codable, Equatable {
    public var datasetPath: String
    public var output: String?
    public var rank: Int = 16
    public var layers: [Int]?
    public var loraTopLayers: Int?
    public var batchSize: Int = 256
    public var maxSeqLen: Int = 64
    public var iterations: Int
    public var learningRate: Float = 1e-4
    public var optimizer: TrainingOptimizerKind = .adamw
    public var optimizerOptions: TrainingOptimizerOptions?
    public var weightDecay: Float = 0.05
    public var warmupRatio: Float = 0.05
    public var lambda: Float = 0.02
    public var maxGradNorm: Float = 1.0
    public var isCausal: Bool = false
    public var servedSigReg: Float = 0

    public var effectiveOptimizerOptions: TrainingOptimizerOptions {
        var resolved = optimizerOptions ?? TrainingOptimizerOptions(kind: optimizer, weightDecay: weightDecay)
        resolved.kind = optimizer
        resolved.weightDecay = weightDecay
        return resolved
    }

    public init(datasetPath: String, iterations: Int) {
        self.datasetPath = datasetPath
        self.iterations = iterations
    }
}

public struct LeJEPATrainReport: Sendable, Codable, Equatable {
    public var losses: [Float]
    public var invarianceLosses: [Float]
    public var sigRegLosses: [Float]
    public var gradNorms: [Float]
    public var servedSigRegLosses: [Float]?
    public var embeddingRankBefore: Int?
    public var embeddingRankAfter: Int?
    public var servedEffectiveRankBefore: Double?
    public var servedEffectiveRankAfter: Double?
    public var servedEppsPulleyBefore: Double?
    public var servedEppsPulleyAfter: Double?
    public var rankCollapseGuardTriggered: Bool?
    public var adapterDirectory: String?
    public var projectorPath: String?

    public init(losses: [Float] = [], invarianceLosses: [Float] = [], sigRegLosses: [Float] = [], gradNorms: [Float] = []) {
        self.losses = losses
        self.invarianceLosses = invarianceLosses
        self.sigRegLosses = sigRegLosses
        self.gradNorms = gradNorms
    }
}
