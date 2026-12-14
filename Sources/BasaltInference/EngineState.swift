import MLXLMCommon
import BasaltCore

enum ModelEpochTag {}
typealias ModelEpoch = Tagged<ModelEpochTag, Int>

struct ModelFacts: Sendable {
    var profile: any ModelProfile = GenericProfile()
    var samplingDefaults = SamplingDefaults()
    var controlTokens = ControlTokenGuard.none
    var fingerprint: String?
    var description = ""
    var hasMTPDrafter = false
    var mtpDrafterKeepsState = false
    var isHybrid: Bool?
    var hasRecurrentState: Bool?
    var routesExperts: Bool?
    var expertReserve = ByteCount.zero
    var cacheLayout: [String]?
    var supportsMultiTokenForward: Bool?
    var attendsThroughZones = false
    var prefillsInChunks = false
    var evictsThroughUpdate = false
    var valueRotationUnavailable = false
    var kvHeadMask: KVHeadMask?
    var questApplies = false
    var kEqVRow: KEqVRowLayout?
    var ringApplies = false
    var ringDistributed = false
    var capabilities = ModelCapabilities.unrestricted
    var imageToken: Int?
    var transcribesAudio = false
    var prefillScratch: PrefillAttentionScratch?
    var fusedPrefillD512Plan: FusedPrefillD512Plan? = nil
    var visionTower: CoreAIVisionTower?
    var polarRotated: Int?
    var deltas: [String: AppliedDelta] = [:]
    var pristineParameterFingerprint: String?
    var cacheFence = 0
    var adapters: [String: ServedAdapter] = [:]
    var adapter: String?
    var switchingAdapter = false
    var ropeStatus = ModelRoPEStatus.empty
    var gaugeRoPE: GaugeRoPELayout?
    var gaugeRoPECodecs: [Int: GaugeRoPECodec] = [:]
    var tucker3dCodecs: [Int: Tucker3DLayerCodec] = [:]
    var coDesignHints: CoDesignModelHints?
    var patchKVResiduals: [String: [Int: PatchKVLowRankResidual]] = [:]
    var reasoningEffortSteering: Raon1SteeringConfiguration?
    var dkeOverlayStore: BWSEOverlayStore?
    var dkeOverlayNames: [String] = []
    var supportsReasoningEffortSteering: Bool { reasoningEffortSteering != nil }
}

struct LoadedModel: Sendable {
    let container: ModelContainer
    let epoch: ModelEpoch
    var facts: ModelFacts
    var warming = false
}

enum EngineEvent {
    case loadStarted(path: String)
    case loadFinished(ModelEpoch, ModelContainer, ModelFacts, warming: Bool = false)
    case warmed(ModelEpoch)
    case loadFailed(ModelEpoch, BasaltError)
    case learned(ModelEpoch, (inout ModelFacts) -> Void)
    case unloaded
}

enum EngineState: Sendable {
    case unloaded(ModelEpoch)
    case loading(epoch: ModelEpoch, path: String)
    case ready(LoadedModel)
    case failed(epoch: ModelEpoch, error: BasaltError)

    var epoch: ModelEpoch {
        switch self {
        case .unloaded(let epoch), .loading(let epoch, _), .failed(let epoch, _): epoch
        case .ready(let model): model.epoch
        }
    }

    var attached: LoadedModel? {
        if case .ready(let model) = self { model } else { nil }
    }

    var loaded: LoadedModel? { attached.flatMap { $0.warming ? nil : $0 } }

    func checkInvariants(after previous: EngineState) -> [String] {
        epoch < previous.epoch ? ["the epoch went back from \(previous.epoch) to \(epoch)"] : []
    }

    private func isActiveLoad(epoch: ModelEpoch) -> Bool {
        switch self {
        case .loading(epoch, _): true
        case .ready(let model): model.epoch == epoch && model.warming
        case .unloaded, .failed, .loading: false
        }
    }

    static func reduce(_ state: EngineState, _ event: EngineEvent) -> EngineState {
        switch event {
        case .loadStarted(let path):
            return .loading(epoch: state.epoch + 1, path: path)
        case .loadFinished(let epoch, let container, let facts, let warming):
            guard case .loading(epoch, _) = state else { return state }
            return .ready(LoadedModel(container: container, epoch: epoch, facts: facts, warming: warming))
        case .warmed(let epoch):
            guard case .ready(var model) = state, model.epoch == epoch else { return state }
            model.warming = false
            return .ready(model)
        case .loadFailed(let epoch, let error):
            guard state.isActiveLoad(epoch: epoch) else { return state }
            return .failed(epoch: epoch, error: error)
        case .learned(let epoch, let learn):
            guard case .ready(var model) = state, model.epoch == epoch else { return state }
            learn(&model.facts)
            return .ready(model)
        case .unloaded:
            return .unloaded(state.epoch + 1)
        }
    }
}

extension MLXInferenceEngine {
    var container: ModelContainer? { state.loaded?.container }
    var modelEpoch: ModelEpoch { state.epoch }
    var modelFacts: ModelFacts { state.attached?.facts ?? ModelFacts() }
    var warmingContainer: ModelContainer? { state.attached?.container }
    var profile: any ModelProfile { modelFacts.profile }
    var samplingDefaults: SamplingDefaults { modelFacts.samplingDefaults }
    var controlTokens: ControlTokenGuard { modelFacts.controlTokens }
    var modelFingerprint: String? { modelFacts.fingerprint }
    var modelDescription: String { modelFacts.description }
    var hasMTPDrafter: Bool { modelFacts.hasMTPDrafter }
    var modelIsHybrid: Bool? { modelFacts.isHybrid }
    var modelHasRecurrentState: Bool? { modelFacts.hasRecurrentState }
    var modelAttendsThroughZones: Bool { modelFacts.attendsThroughZones }
    var effectiveKVPrecision: KVPrecision? {
        guard let precision = configuration.kvPrecision, precision.isPolar else { return configuration.kvPrecision }
        return precision.resolvingPolar(rotated: modelFacts.polarRotated ?? 0)
    }
    var modelPrefillsInChunks: Bool { modelFacts.prefillsInChunks }
    public var supportsKVEviction: Bool { modelPrefillsInChunks }
    public var evictsKVInFullPrecision: Bool { modelFacts.evictsThroughUpdate }
    public var supportsKVQuantization: Bool { modelFacts.capabilities.allows(.kvQuantization) }
    var valueRotationUnavailable: Bool { modelFacts.valueRotationUnavailable }
    var kvHeadMask: KVHeadMask? { modelFacts.kvHeadMask }
    var questApplies: Bool { modelFacts.questApplies }
}
