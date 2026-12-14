import Foundation

public enum ArchitectureResolutionMode: String, Sendable, Equatable, Codable, Hashable {
    case composedNative = "composed_native", registryOverride = "registry_override", exoticIRFallbackRequired = "exotic_ir_fallback_required"
}

public enum ArchitectureDiagnosticSeverity: String, Sendable, Equatable, Codable, Hashable {
    case warning, error
}

public struct ArchitectureDiagnostic: Sendable, Equatable, Codable, Hashable {
    public static let exoticIRCode = "BSL-401"
    public let code: String
    public let severity: ArchitectureDiagnosticSeverity
    public let summary: String
    public let unmappedTensors: [String]
    public let recommendedAction: String

    public init(
        code: String = ArchitectureDiagnostic.exoticIRCode, severity: ArchitectureDiagnosticSeverity = .error,
        summary: String, unmappedTensors: [String], recommendedAction: String
    ) {
        (self.code, self.severity, self.summary) = (code, severity, summary)
        (self.unmappedTensors, self.recommendedAction) = (unmappedTensors, recommendedAction)
    }

    public var formattedMessage: String {
        let preview = unmappedTensors.prefix(8).joined(separator: ", ")
        let suffix = unmappedTensors.count > 8 ? ", ..." : ""
        return "[\(code)] \(summary) Unmapped tensors (\(unmappedTensors.count)): \(preview)\(suffix). \(recommendedAction)"
    }
}

public enum NormKind: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case rmsNorm = "rms_norm", layerNorm = "layer_norm", zeroCenteredRMSNorm = "zero_centered_rms_norm"
    case gatedRMSNorm = "gated_rms_norm", adaLN = "ada_ln", batchNorm = "batch_norm", unknown
}

public enum NormSite: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case postAttention = "post_attention", preFeedforward = "pre_feedforward", postFeedforward = "post_feedforward"
    case qkNorm = "qk_norm", zeroCentered = "zero_centered"
}

public enum AttentionVariant: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case mha, gqa, mqa, mla, kvShared = "kv_shared", crossAttention = "cross_attention"
}

public enum AttentionProjectionLayout: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case splitQKV = "split_qkv", fusedQKV = "fused_qkv", latentMLA = "latent_mla"
    case kvSharedQueryOnly = "kv_shared_query_only", crossAttention = "cross_attention"
}

public struct QKNormSpec: Sendable, Equatable, Codable, Hashable {
    public let hasQNorm: Bool
    public let hasKNorm: Bool
    public let hasVNorm: Bool
    public let normKind: NormKind?

    public init(hasQNorm: Bool = false, hasKNorm: Bool = false, hasVNorm: Bool = false, normKind: NormKind? = nil) {
        (self.hasQNorm, self.hasKNorm, self.hasVNorm, self.normKind) = (hasQNorm, hasKNorm, hasVNorm, normKind)
    }
}

public enum PositionalEncodingKind: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case rope, yarn, alibi, mrope, learned, none, proportionalRope = "proportional_rope"
}

public struct PositionalEncodingSpec: Sendable, Equatable, Codable, Hashable {
    public let kind: PositionalEncodingKind
    public let ropeTheta: Double?
    public let partialRotaryFactor: Double?
    public let yarnFactor: Double?
    public let mropeSection: [Int]?
    public let alibiSlopeCount: Int?

    public init(
        kind: PositionalEncodingKind, ropeTheta: Double? = nil, partialRotaryFactor: Double? = nil,
        yarnFactor: Double? = nil, mropeSection: [Int]? = nil, alibiSlopeCount: Int? = nil
    ) {
        (self.kind, self.ropeTheta, self.partialRotaryFactor) = (kind, ropeTheta, partialRotaryFactor)
        (self.yarnFactor, self.mropeSection, self.alibiSlopeCount) = (yarnFactor, mropeSection, alibiSlopeCount)
    }
}

public struct SlidingWindowPattern: Sendable, Equatable, Codable, Hashable {
    public let windowSize: Int?
    public let stridePattern: Int?
    public let globalLayerIndices: [Int]
    public let slidingLayerIndices: [Int]
    public let isInterleaved: Bool

    public init(
        windowSize: Int? = nil, stridePattern: Int? = nil,
        globalLayerIndices: [Int] = [], slidingLayerIndices: [Int] = [], isInterleaved: Bool = false
    ) {
        (self.windowSize, self.stridePattern, self.isInterleaved) = (windowSize, stridePattern, isInterleaved)
        (self.globalLayerIndices, self.slidingLayerIndices) = (globalLayerIndices, slidingLayerIndices)
    }
}

public struct MLADimensions: Sendable, Equatable, Codable, Hashable {
    public let kvLoraRank: Int?
    public let qLoraRank: Int?
    public let qkNopeHeadDim: Int?
    public let qkRopeHeadDim: Int?
    public let vHeadDim: Int?
    public let hasIndexer: Bool

    public init(
        kvLoraRank: Int? = nil, qLoraRank: Int? = nil, qkNopeHeadDim: Int? = nil,
        qkRopeHeadDim: Int? = nil, vHeadDim: Int? = nil, hasIndexer: Bool = false
    ) {
        (self.kvLoraRank, self.qLoraRank, self.qkNopeHeadDim) = (kvLoraRank, qLoraRank, qkNopeHeadDim)
        (self.qkRopeHeadDim, self.vHeadDim, self.hasIndexer) = (qkRopeHeadDim, vHeadDim, hasIndexer)
    }
}

public struct AttentionGeometry: Sendable, Equatable, Codable, Hashable {
    public let dModel: Int
    public let nHeads: Int
    public let nKV: Int
    public let headDim: Int
    public let globalHeadDim: Int?

    public init(dModel: Int, nHeads: Int, nKV: Int, headDim: Int, globalHeadDim: Int? = nil) {
        (self.dModel, self.nHeads, self.nKV, self.headDim, self.globalHeadDim) = (dModel, nHeads, nKV, headDim, globalHeadDim)
    }
}

public struct AttentionFeatures: Sendable, Equatable, Codable, Hashable {
    public let hasOutputGate: Bool
    public let hasAttentionBias: Bool
    public let qkNorm: QKNormSpec
    public let slidingWindow: SlidingWindowPattern?
    public let positionalEncoding: PositionalEncodingSpec
    public let mlaDims: MLADimensions?

    public init(
        hasOutputGate: Bool = false, hasAttentionBias: Bool = false, qkNorm: QKNormSpec = QKNormSpec(),
        slidingWindow: SlidingWindowPattern? = nil,
        positionalEncoding: PositionalEncodingSpec = PositionalEncodingSpec(kind: .rope),
        mlaDims: MLADimensions? = nil
    ) {
        (self.hasOutputGate, self.hasAttentionBias, self.qkNorm) = (hasOutputGate, hasAttentionBias, qkNorm)
        (self.slidingWindow, self.positionalEncoding, self.mlaDims) = (slidingWindow, positionalEncoding, mlaDims)
    }
}

public struct AttentionSpec: Sendable, Equatable, Codable, Hashable {
    public let variant: AttentionVariant
    public let projectionLayout: AttentionProjectionLayout
    public let geometry: AttentionGeometry
    public let features: AttentionFeatures
    public let layerIndices: [Int]

    public init(
        variant: AttentionVariant, projectionLayout: AttentionProjectionLayout, geometry: AttentionGeometry,
        features: AttentionFeatures = AttentionFeatures(), layerIndices: [Int] = []
    ) {
        (self.variant, self.projectionLayout, self.geometry) = (variant, projectionLayout, geometry)
        (self.features, self.layerIndices) = (features, layerIndices)
    }

    public var dModel: Int { geometry.dModel }
    public var nHeads: Int { geometry.nHeads }
    public var nKV: Int { geometry.nKV }
    public var headDim: Int { geometry.headDim }
    public var globalHeadDim: Int? { geometry.globalHeadDim }
    public var qkNorm: QKNormSpec { features.qkNorm }
    public var slidingWindow: SlidingWindowPattern? { features.slidingWindow }
    public var positionalEncoding: PositionalEncodingSpec { features.positionalEncoding }
    public var hasOutputGate: Bool { features.hasOutputGate }
    public var hasAttentionBias: Bool { features.hasAttentionBias }
    public var mlaDims: MLADimensions? { features.mlaDims }
}

public enum RecurrenceKind: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case gatedDeltaNet = "gated_delta_net", mamba2, mamba3, kda, ssm, shortConv = "short_conv"
}

public enum RecurrenceSignal: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case aLog = "A_log", dtProj = "dt_proj", dtBias = "dt_bias", conv1d, decay, beta, mimo, skipD = "D"
}

public struct RecurrenceSignalFlags: Sendable, Equatable, Codable, Hashable {
    public let activeSignals: Set<RecurrenceSignal>
    public init(activeSignals: Set<RecurrenceSignal> = []) { self.activeSignals = activeSignals }
    public var hasALog: Bool { activeSignals.contains(.aLog) }
    public var hasDtProj: Bool { activeSignals.contains(.dtProj) }
    public var hasDtBias: Bool { activeSignals.contains(.dtBias) }
    public var hasConv1d: Bool { activeSignals.contains(.conv1d) }
    public var hasDecay: Bool { activeSignals.contains(.decay) }
    public var hasBeta: Bool { activeSignals.contains(.beta) }
    public var hasSkipD: Bool { activeSignals.contains(.skipD) }
    public var hasMIMO: Bool { activeSignals.contains(.mimo) }
}

public struct RecurrenceDimensions: Sendable, Equatable, Codable, Hashable {
    public let numKeyHeads: Int?
    public let numValueHeads: Int?
    public let keyHeadDim: Int?
    public let valueHeadDim: Int?
    public let stateSize: Int?
    public let convKernelSize: Int?

    public init(
        numKeyHeads: Int? = nil, numValueHeads: Int? = nil, keyHeadDim: Int? = nil,
        valueHeadDim: Int? = nil, stateSize: Int? = nil, convKernelSize: Int? = nil
    ) {
        (self.numKeyHeads, self.numValueHeads, self.keyHeadDim) = (numKeyHeads, numValueHeads, keyHeadDim)
        (self.valueHeadDim, self.stateSize, self.convKernelSize) = (valueHeadDim, stateSize, convKernelSize)
    }
}

public struct RecurrenceSpec: Sendable, Equatable, Codable, Hashable {
    public let kind: RecurrenceKind
    public let dimensions: RecurrenceDimensions
    public let signals: RecurrenceSignalFlags
    public let layerIndices: [Int]

    public init(
        kind: RecurrenceKind, dimensions: RecurrenceDimensions = RecurrenceDimensions(),
        signals: RecurrenceSignalFlags = RecurrenceSignalFlags(), layerIndices: [Int] = []
    ) {
        (self.kind, self.dimensions, self.signals, self.layerIndices) = (kind, dimensions, signals, layerIndices)
    }

    public var numKeyHeads: Int? { dimensions.numKeyHeads }
    public var numValueHeads: Int? { dimensions.numValueHeads }
    public var keyHeadDim: Int? { dimensions.keyHeadDim }
    public var valueHeadDim: Int? { dimensions.valueHeadDim }
    public var stateSize: Int? { dimensions.stateSize }
    public var convKernelSize: Int? { dimensions.convKernelSize }
}

public enum MLPVariant: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case swiglu, geglu, standard
}

public enum MLPProjectionLayout: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case splitGateUpDown = "split_gate_up_down", w1w2w3, fusedGateUpDown = "fused_gate_up_down"
    case twoLayerStandard = "two_layer_standard", doubleWide = "double_wide"
}

public struct MLPSpec: Sendable, Equatable, Codable, Hashable {
    public let variant: MLPVariant
    public let layout: MLPProjectionLayout
    public let intermediateSize: Int?
    public let hasBias: Bool
    public let hasDoubleWideLayers: Bool
    public let layerIndices: [Int]

    public init(
        variant: MLPVariant, layout: MLPProjectionLayout, intermediateSize: Int? = nil,
        hasBias: Bool = false, hasDoubleWideLayers: Bool = false, layerIndices: [Int] = []
    ) {
        (self.variant, self.layout, self.intermediateSize) = (variant, layout, intermediateSize)
        (self.hasBias, self.hasDoubleWideLayers, self.layerIndices) = (hasBias, hasDoubleWideLayers, layerIndices)
    }
}

public enum MoERoutingKind: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case sparse, sparsePlusShared = "sparse_plus_shared"
}

public enum MoEExpertLayout: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case indexedExperts = "indexed_experts", packed3DExperts = "packed_3d_experts", switchMLP = "switch_mlp"
}

public struct MoERoutingDetails: Sendable, Equatable, Codable, Hashable {
    public let numExperts: Int
    public let numExpertsPerToken: Int?
    public let numSharedExperts: Int
    public let moeIntermediateSize: Int?
    public let hasSharedExpertGate: Bool
    public let hasRouterCorrectionBias: Bool

    public init(
        numExperts: Int, numExpertsPerToken: Int? = nil, numSharedExperts: Int = 0,
        moeIntermediateSize: Int? = nil, hasSharedExpertGate: Bool = false, hasRouterCorrectionBias: Bool = false
    ) {
        (self.numExperts, self.numExpertsPerToken, self.numSharedExperts) = (numExperts, numExpertsPerToken, numSharedExperts)
        (self.moeIntermediateSize, self.hasSharedExpertGate, self.hasRouterCorrectionBias) = (moeIntermediateSize, hasSharedExpertGate, hasRouterCorrectionBias)
    }
}

public struct MoESpec: Sendable, Equatable, Codable, Hashable {
    public let routingKind: MoERoutingKind
    public let expertLayout: MoEExpertLayout
    public let details: MoERoutingDetails
    public let layerIndices: [Int]

    public init(routingKind: MoERoutingKind, expertLayout: MoEExpertLayout, details: MoERoutingDetails, layerIndices: [Int] = []) {
        (self.routingKind, self.expertLayout, self.details, self.layerIndices) = (routingKind, expertLayout, details, layerIndices)
    }

    public var numExperts: Int { details.numExperts }
    public var numExpertsPerToken: Int? { details.numExpertsPerToken }
    public var numSharedExperts: Int { details.numSharedExperts }
    public var moeIntermediateSize: Int? { details.moeIntermediateSize }
    public var hasSharedExpertGate: Bool { details.hasSharedExpertGate }
    public var hasRouterCorrectionBias: Bool { details.hasRouterCorrectionBias }
}

public enum TowerModality: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case vision, audio, videoDiT = "video_dit", duplexSpeech = "duplex_speech", speculativeDraftHead = "speculative_draft_head"
}

public enum SpeculativeDraftKind: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case eagle3, mtp, assistant, specTr = "spec_tr"
}

public struct VideoDiTModalCapabilities: Sendable, Equatable, Codable, Hashable {
    public let hasAdaLN: Bool
    public let hasCrossAttention: Bool
    public let hasAudioTrack: Bool
    public let hasTemporalMix: Bool
    public let latentChannels: Int?

    public init(
        hasAdaLN: Bool = false, hasCrossAttention: Bool = false, hasAudioTrack: Bool = false,
        hasTemporalMix: Bool = false, latentChannels: Int? = nil
    ) {
        (self.hasAdaLN, self.hasCrossAttention, self.hasAudioTrack) = (hasAdaLN, hasCrossAttention, hasAudioTrack)
        (self.hasTemporalMix, self.latentChannels) = (hasTemporalMix, latentChannels)
    }
}

public struct DuplexSpeechCapabilities: Sendable, Equatable, Codable, Hashable {
    public let numAudioCodebooks: Int
    public let hasDepthTransformer: Bool
    public let hasAudioCodec: Bool

    public init(numAudioCodebooks: Int, hasDepthTransformer: Bool, hasAudioCodec: Bool) {
        (self.numAudioCodebooks, self.hasDepthTransformer, self.hasAudioCodec) = (numAudioCodebooks, hasDepthTransformer, hasAudioCodec)
    }
}

public struct SpeculativeDraftCapabilities: Sendable, Equatable, Codable, Hashable {
    public let kind: SpeculativeDraftKind
    public let tapLayerCount: Int?
    public let draftLayerCount: Int
    public let hasDedicatedEmbeddings: Bool
    public let hasDedicatedHead: Bool

    public init(
        kind: SpeculativeDraftKind, tapLayerCount: Int? = nil, draftLayerCount: Int = 1,
        hasDedicatedEmbeddings: Bool = false, hasDedicatedHead: Bool = false
    ) {
        (self.kind, self.tapLayerCount, self.draftLayerCount) = (kind, tapLayerCount, draftLayerCount)
        (self.hasDedicatedEmbeddings, self.hasDedicatedHead) = (hasDedicatedEmbeddings, hasDedicatedHead)
    }
}

public enum TowerModalDetails: Sendable, Equatable, Codable, Hashable {
    case none
    case vision(patchSize: Int?)
    case videoDiT(VideoDiTModalCapabilities)
    case duplexSpeech(DuplexSpeechCapabilities)
    case speculativeDraft(SpeculativeDraftCapabilities)
}

public struct MultimodalTowerSpec: Sendable, Equatable, Codable, Hashable {
    public let modality: TowerModality
    public let prefix: String
    public let layerCount: Int
    public let hiddenSize: Int?
    public let hasProjector: Bool
    public let details: TowerModalDetails

    public init(
        modality: TowerModality, prefix: String, layerCount: Int,
        hiddenSize: Int? = nil, hasProjector: Bool = false, details: TowerModalDetails = .none
    ) {
        (self.modality, self.prefix, self.layerCount) = (modality, prefix, layerCount)
        (self.hiddenSize, self.hasProjector, self.details) = (hiddenSize, hasProjector, details)
    }

    public var patchSize: Int? { if case .vision(let size) = details { size } else { nil } }
    public var videoDiT: VideoDiTModalCapabilities? { if case .videoDiT(let caps) = details { caps } else { nil } }
    public var duplexSpeech: DuplexSpeechCapabilities? { if case .duplexSpeech(let caps) = details { caps } else { nil } }
    public var speculativeDraft: SpeculativeDraftCapabilities? { if case .speculativeDraft(let caps) = details { caps } else { nil } }
}

public enum LayerMixerKind: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case attention, recurrence, hybridParallel = "hybrid_parallel", feedForwardOnly = "feed_forward_only"
}

public struct LayerComponentKinds: Sendable, Equatable, Codable, Hashable {
    public let mixerKind: LayerMixerKind
    public let attentionVariant: AttentionVariant?
    public let recurrenceKind: RecurrenceKind?
    public let normKind: NormKind
    public let mlpVariant: MLPVariant?

    public init(
        mixerKind: LayerMixerKind, attentionVariant: AttentionVariant? = nil,
        recurrenceKind: RecurrenceKind? = nil, normKind: NormKind = .rmsNorm, mlpVariant: MLPVariant? = nil
    ) {
        (self.mixerKind, self.attentionVariant, self.recurrenceKind) = (mixerKind, attentionVariant, recurrenceKind)
        (self.normKind, self.mlpVariant) = (normKind, mlpVariant)
    }
}

public struct LayerCapabilities: Sendable, Equatable, Codable, Hashable {
    public let isMoE: Bool
    public let isSlidingWindow: Bool
    public let isKVShared: Bool
    public let hasHyperConnection: Bool
    public let hasPerLayerEmbedding: Bool
    public let headDim: Int?

    public init(
        isMoE: Bool = false, isSlidingWindow: Bool = false, isKVShared: Bool = false,
        hasHyperConnection: Bool = false, hasPerLayerEmbedding: Bool = false, headDim: Int? = nil
    ) {
        (self.isMoE, self.isSlidingWindow, self.isKVShared) = (isMoE, isSlidingWindow, isKVShared)
        (self.hasHyperConnection, self.hasPerLayerEmbedding, self.headDim) = (hasHyperConnection, hasPerLayerEmbedding, headDim)
    }
}

public struct LayerArchitectureSpec: Sendable, Equatable, Codable, Hashable {
    public let layerIndex: Int
    public let components: LayerComponentKinds
    public let capabilities: LayerCapabilities

    public init(layerIndex: Int, components: LayerComponentKinds, capabilities: LayerCapabilities = LayerCapabilities()) {
        (self.layerIndex, self.components, self.capabilities) = (layerIndex, components, capabilities)
    }

    public var mixerKind: LayerMixerKind { components.mixerKind }
    public var attentionVariant: AttentionVariant? { components.attentionVariant }
    public var recurrenceKind: RecurrenceKind? { components.recurrenceKind }
    public var normKind: NormKind { components.normKind }
    public var mlpVariant: MLPVariant? { components.mlpVariant }
    public var isMoE: Bool { capabilities.isMoE }
    public var isSlidingWindow: Bool { capabilities.isSlidingWindow }
    public var isKVShared: Bool { capabilities.isKVShared }
    public var hasHyperConnection: Bool { capabilities.hasHyperConnection }
    public var hasPerLayerEmbedding: Bool { capabilities.hasPerLayerEmbedding }
    public var headDim: Int? { capabilities.headDim }
}

public struct ModelLimitsSpec: Sendable, Equatable, Codable, Hashable {
    public let maxPositionEmbeddings: Int?
    public let tieWordEmbeddings: Bool?
    public let finalLogitSoftcapping: Double?
    public let torchDType: String?

    public init(
        maxPositionEmbeddings: Int? = nil, tieWordEmbeddings: Bool? = nil,
        finalLogitSoftcapping: Double? = nil, torchDType: String? = nil
    ) {
        (self.maxPositionEmbeddings, self.tieWordEmbeddings) = (maxPositionEmbeddings, tieWordEmbeddings)
        (self.finalLogitSoftcapping, self.torchDType) = (finalLogitSoftcapping, torchDType)
    }
}

public struct ModelDimensionsSpec: Sendable, Equatable, Codable, Hashable {
    public let vocabSize: Int?
    public let dModel: Int
    public let numLayers: Int
    public let intermediateSize: Int?
    public let limits: ModelLimitsSpec

    public init(
        vocabSize: Int? = nil, dModel: Int, numLayers: Int,
        intermediateSize: Int? = nil, limits: ModelLimitsSpec = ModelLimitsSpec()
    ) {
        (self.vocabSize, self.dModel, self.numLayers) = (vocabSize, dModel, numLayers)
        (self.intermediateSize, self.limits) = (intermediateSize, limits)
    }

    public var maxPositionEmbeddings: Int? { limits.maxPositionEmbeddings }
    public var tieWordEmbeddings: Bool? { limits.tieWordEmbeddings }
    public var finalLogitSoftcapping: Double? { limits.finalLogitSoftcapping }
    public var torchDType: String? { limits.torchDType }
}

public struct ModelNormProfile: Sendable, Equatable, Codable, Hashable {
    public let primaryNorm: NormKind
    public let placements: Set<NormSite>
    public let eps: Double?

    public init(primaryNorm: NormKind, placements: Set<NormSite> = [], eps: Double? = nil) {
        (self.primaryNorm, self.placements, self.eps) = (primaryNorm, placements, eps)
    }

    public var hasPostAttentionNorm: Bool { placements.contains(.postAttention) }
    public var hasPreFeedforwardNorm: Bool { placements.contains(.preFeedforward) }
    public var hasPostFeedforwardNorm: Bool { placements.contains(.postFeedforward) }
    public var hasQKNorm: Bool { placements.contains(.qkNorm) }
    public var hasZeroCenteredNorm: Bool { placements.contains(.zeroCentered) }
}

public struct EmbeddingsAndHeadSpec: Sendable, Equatable, Codable, Hashable {
    public let hasTokenEmbeddings: Bool
    public let hasLMHead: Bool
    public let hasFinalNorm: Bool
    public let finalNormKind: NormKind?
    public let hasPerLayerEmbeddings: Bool
    public let hasHyperConnectionMixer: Bool

    public init(
        hasTokenEmbeddings: Bool = false, hasLMHead: Bool = false, hasFinalNorm: Bool = false,
        finalNormKind: NormKind? = nil, hasPerLayerEmbeddings: Bool = false, hasHyperConnectionMixer: Bool = false
    ) {
        (self.hasTokenEmbeddings, self.hasLMHead, self.hasFinalNorm) = (hasTokenEmbeddings, hasLMHead, hasFinalNorm)
        (self.finalNormKind, self.hasPerLayerEmbeddings, self.hasHyperConnectionMixer) = (finalNormKind, hasPerLayerEmbeddings, hasHyperConnectionMixer)
    }
}

public struct ArchitectureBackbone: Sendable, Equatable, Codable, Hashable {
    public let dimensions: ModelDimensionsSpec
    public let embeddingsAndHead: EmbeddingsAndHeadSpec
    public let norms: ModelNormProfile

    public init(dimensions: ModelDimensionsSpec, embeddingsAndHead: EmbeddingsAndHeadSpec, norms: ModelNormProfile) {
        (self.dimensions, self.embeddingsAndHead, self.norms) = (dimensions, embeddingsAndHead, norms)
    }
}

public struct ArchitectureComponents: Sendable, Equatable, Codable, Hashable {
    public let attention: AttentionSpec?
    public let recurrence: RecurrenceSpec?
    public let mlp: MLPSpec?
    public let moe: MoESpec?
    public let layerSchedule: [LayerArchitectureSpec]
    public let multimodalTowers: [MultimodalTowerSpec]

    public init(
        attention: AttentionSpec? = nil, recurrence: RecurrenceSpec? = nil, mlp: MLPSpec? = nil,
        moe: MoESpec? = nil, layerSchedule: [LayerArchitectureSpec] = [], multimodalTowers: [MultimodalTowerSpec] = []
    ) {
        (self.attention, self.recurrence, self.mlp) = (attention, recurrence, mlp)
        (self.moe, self.layerSchedule, self.multimodalTowers) = (moe, layerSchedule, multimodalTowers)
    }
}

public struct ArchitectureInspectionOutcome: Sendable, Equatable, Codable, Hashable {
    public let confidence: Double
    public let unmappedTensors: [String]
    public let diagnostic: ArchitectureDiagnostic?
    public let registryOverride: String?
    public let resolvedExecutionPath: ArchitectureResolutionMode
    public let wave19Hints: Wave19ArchitectureHints?

    public init(
        confidence: Double, unmappedTensors: [String] = [], diagnostic: ArchitectureDiagnostic? = nil,
        registryOverride: String? = nil, resolvedExecutionPath: ArchitectureResolutionMode,
        wave19Hints: Wave19ArchitectureHints? = nil
    ) {
        (self.confidence, self.unmappedTensors, self.diagnostic) = (confidence, unmappedTensors, diagnostic)
        (self.registryOverride, self.resolvedExecutionPath, self.wave19Hints) = (registryOverride, resolvedExecutionPath, wave19Hints)
    }
}

public struct InferredModelSpec: Sendable, Equatable, Codable, Hashable {
    public let backbone: ArchitectureBackbone
    public let components: ArchitectureComponents
    public let quantization: QuantizationMetadataHint
    public let outcome: ArchitectureInspectionOutcome

    public init(
        backbone: ArchitectureBackbone, components: ArchitectureComponents,
        quantization: QuantizationMetadataHint = QuantizationMetadataHint(), outcome: ArchitectureInspectionOutcome
    ) {
        (self.backbone, self.components, self.quantization, self.outcome) = (backbone, components, quantization, outcome)
    }

    public var dimensions: ModelDimensionsSpec { backbone.dimensions }
    public var embeddingsAndHead: EmbeddingsAndHeadSpec { backbone.embeddingsAndHead }
    public var norms: ModelNormProfile { backbone.norms }
    public var attention: AttentionSpec? { components.attention }
    public var recurrence: RecurrenceSpec? { components.recurrence }
    public var mlp: MLPSpec? { components.mlp }
    public var moe: MoESpec? { components.moe }
    public var layerSchedule: [LayerArchitectureSpec] { components.layerSchedule }
    public var multimodalTowers: [MultimodalTowerSpec] { components.multimodalTowers }
    public var confidence: Double { outcome.confidence }
    public var unmappedTensors: [String] { outcome.unmappedTensors }
    public var diagnostic: ArchitectureDiagnostic? { outcome.diagnostic }
    public var registryOverride: String? { outcome.registryOverride }
    public var resolvedExecutionPath: ArchitectureResolutionMode { outcome.resolvedExecutionPath }
    public var wave19Hints: Wave19ArchitectureHints? { outcome.wave19Hints }
    public var isComplete: Bool { outcome.unmappedTensors.isEmpty && outcome.confidence == 1.0 }
    public var requiresExoticIR: Bool { outcome.resolvedExecutionPath == .exoticIRFallbackRequired }

    public func validateFailClosed(sourcePath: String) throws(BasaltError) -> InferredModelSpec {
        guard resolvedExecutionPath == .exoticIRFallbackRequired else { return self }
        let reason = diagnostic?.formattedMessage
            ?? "[\(ArchitectureDiagnostic.exoticIRCode)] Unmapped checkpoint tensors require exotic IR export."
        throw .modelConfigurationInvalid(path: sourcePath, reason: reason)
    }
}
