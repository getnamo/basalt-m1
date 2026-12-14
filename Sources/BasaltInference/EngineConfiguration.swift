import BasaltCore
import BasaltWSC

public struct EngineConfiguration: Sendable {
    public var reasoningEffort: String? = nil
    public var gpuCacheLimit: Int? = 512 << 20
    public var promptCacheBytes: Int? = nil
    public var kvPrecision: KVPrecision? = nil
    public var quantizedKVStart = KVCacheGeometry.defaultQuantizedKVStart
    public var kvZones: KVZones? = nil
    public var kvHeadSplit: Double? = nil
    public var questTopK: Int? = nil
    public var attentionBackend: AttentionBackend = .standard
    public var mobaTopK = 8
    public var nsaWindow = 256
    public var repetitionPenalty: Float? = nil
    public var topK: Int? = nil
    public var minP: Float? = nil
    public var seed: UInt64? = nil
    public var cacheBlendRatio: Float? = nil
    public var speculativeLookup = false
    public var speculativeRecycling = false
    public var mtp = false
    public var mtpBlockSize: Int?
    public var mtpDraftHead = false
    public var mtpDraftExperts: Int? = nil
    public var mtpModel: String?
    public var experimentalSamplers = false
    public var grammarJumpForward = false
    public var hybridAnchors = 8
    public var batchSlots = 1
    public var wiresWorkingSet = false
    public var expertStreaming: ExpertStreaming? = nil
    public var disableExpertStreaming = false
    public var expertPlacement: ExpertPlacementSettings? = nil
    public var probesModel = false
    public var recordConfidence = false
    public var visionTowerBundle: String? = nil
    public var imageTokenBudget: Int? = nil
    public var smallMKernel = false
    public var q3Kernel = false
    public var learnedLevelsKernel = false
    public var vectorCodebookKernel = false
    public var pleOnDisk = false
    public var kvSharedRow = false
    public var kvUnrotatedKey = false
    public var pagedKV = false
    public var ringShards: Int? = nil
    public var ringHostfile: String? = nil
    public var dllm = false
    public var expertRoutingTelemetry = false
    public var ropeYarn: Double?
    public var reasoningLoopThreshold: Double? = nil
    public var reasoningRepetitionPenalty: Double? = nil
    public var peftKVCoDesign = PEFTKVCoDesignConfig()
    public var wscFusion: WSCFusionConfig? = nil
    public var wscArchiveLookup: (any WSCArchiveLookup)? = nil
    public var experimentalWSCAdapter = false
    public var prefixPinPolicy: PrefixPinPolicy = .disabled
}

extension EngineConfiguration {
    public static let standard = EngineConfiguration()

    static let conversion = EngineConfiguration(promptCacheBytes: 0, disableExpertStreaming: true)

    var normalized: EngineConfiguration {
        var configuration = self
        configuration.batchSlots = max(1, batchSlots)
        configuration.mtpBlockSize = mtpBlockSize.map { max(2, $0) }
        configuration.mtpDraftExperts = mtpDraftExperts.map { max(1, $0) }
        configuration.mobaTopK = max(1, mobaTopK)
        configuration.nsaWindow = max(1, nsaWindow)
        configuration.questTopK = questTopK.map { max(1, $0) }
        configuration.ringShards = ringShards.map { max(1, $0) }
        return configuration
    }

    var attentionBackendLogDetail: String {
        switch attentionBackend {
        case .standard, .sagemx: ""
        case .moba: " (mobaTopK=\(mobaTopK))"
        case .nsa: " (topBlocks=\(mobaTopK), nsaWindow=\(nsaWindow))"
        }
    }
}
