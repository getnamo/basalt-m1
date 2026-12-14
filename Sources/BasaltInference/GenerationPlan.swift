import BasaltCore

enum PromptMedia: Equatable, Sendable {
    case text
    case images(digests: [String], end: Int)
    case uncacheable

    var end: Int {
        switch self {
        case .images(_, let end): end
        case .text, .uncacheable: 0
        }
    }

    static func of(_ messages: [ChatMessageInput]?, carriesMoreThanTokens: Bool, tokens: [Int], imageToken: Int?) -> PromptMedia {
        guard carriesMoreThanTokens else { return .text }
        let digests = messages?.flatMap(\.images).map(\.digest) ?? []
        let carriesAudio = messages?.contains { !$0.audios.isEmpty } == true
        guard !digests.isEmpty, !carriesAudio, let last = imageToken.flatMap({ tokens.lastIndex(of: $0) }) else { return .uncacheable }
        return .images(digests: digests, end: last + 1)
    }
}

struct GenerationPlan: Equatable, Sendable {
    struct Settings: Sendable {
        var kvPrecision: KVPrecision?
        var kvZones: KVZones?
        var attendsThroughZones = false
        var prefillsInChunks = false
        var evictsThroughUpdate = false
        var kvHeadMask: KVHeadMask?
        var questTopK: Int?
        var attentionBackend: AttentionBackend = .standard
        var mobaTopK = 8
        var nsaWindow = 256
        var speculativeLookup = false
        var capabilities = ModelCapabilities.unrestricted
        var adapter: String?
        var sharedALoRAKV = false
        var sharedALoRAApprox = false
        var sharedAFingerprint: String?
        var sharedANonKVMatchesBase = false
        var patchKV: PatchKVConfig?
        var adapterUsesCoDesignRuntime = false
        var polarRotated: Int?
        var kEqVRow: KEqVRowLayout?
        var ringShards: Int?
        var ringDistributed = false
        var reasoningEffortSteering: Raon1SteeringConfiguration? = nil
        var defaultReasoningEffort: String? = nil
        var ropeLabel: String? = nil
        var usesTucker3DKV = false
    }

    struct Facts: Sendable {
        var namespace: String?
        var promptTokens = 0
        var carriesMoreThanTokens = false
        var constrained = false
        var jumpsForward = false
        var hasMTPDrafter = false
        var drafterKeepsState = false
        var penalized = false
        var blendAvailable = false
        var sharedAKVAvailable = false
        var modelIsHybrid: Bool?
        var modelHasRecurrentState: Bool?
        var quantizedKVStart = 0
    }

    var kvZones: KVZones?
    var kvHeadMask: KVHeadMask?
    var questTopK: Int?
    var attentionBackend: AttentionBackend = .standard
    var mobaTopK = 8
    var nsaWindow = 256
    var kvPrecision: KVPrecision?
    var speculativeLookup = false
    var drafts = false
    var findsAnchors = false
    var blends = false
    var usesSharedAKV = false
    var usesPatchKV = false
    var usesClassicCoDesignRuntime = false
    var batchable = false
    var kEqVRow: KEqVRowLayout?
    var ringShards: Int?

    static func resolvedEffortAlpha(
        _ request: GenerationRequest,
        steering: Raon1SteeringConfiguration?,
        defaultReasoningEffort: String? = nil,
        policy: ReasoningPolicy? = nil
    ) -> Float? {
        guard let steering else { return nil }
        let resolved = policy ?? MLXInferenceEngine.reasoningPolicy(
            request: request, defaultReasoningEffort: defaultReasoningEffort)
        switch resolved {
        case .disabled:
            return steering.resolveAlpha(enableThinking: false, reasoningEffort: "none")
        case .effort(let level):
            return steering.resolveAlpha(enableThinking: level == "none" ? false : true, reasoningEffort: level)
        case .modelDefault:
            return steering.resolveAlpha(enableThinking: nil, reasoningEffort: nil)
        }
    }

    static func cacheNamespace(
        _ request: GenerationRequest, _ settings: Settings, cacheEnabled: Bool, media: PromptMedia, sameEpoch: Bool,
        reasoningPolicy: ReasoningPolicy? = nil
    ) -> String? {
        guard sameEpoch, cacheEnabled, !settings.ringDistributed, !settings.usesTucker3DKV,
              settings.capabilities.allows(.promptCacheReuse),
              (request.kvPrecision ?? settings.kvPrecision) == nil else { return nil }
        return rawNamespace(request, settings, media: media, reasoningPolicy: reasoningPolicy, includeAdapter: true)
    }

    static func baseCacheNamespace(
        _ request: GenerationRequest, _ settings: Settings, cacheEnabled: Bool, media: PromptMedia, sameEpoch: Bool,
        reasoningPolicy: ReasoningPolicy? = nil
    ) -> String? {
        guard sameEpoch, cacheEnabled, !settings.ringDistributed, !settings.usesTucker3DKV,
              settings.capabilities.allows(.promptCacheReuse),
              ((request.kvPrecision ?? settings.kvPrecision) == nil || settings.sharedALoRAKV) else { return nil }
        return rawNamespace(request, settings, media: media, reasoningPolicy: reasoningPolicy, includeAdapter: false)
    }

    private static func rawNamespace(
        _ request: GenerationRequest, _ settings: Settings, media: PromptMedia,
        reasoningPolicy: ReasoningPolicy?, includeAdapter: Bool
    ) -> String? {
        let budget = request.imageTokenBudget.map { "@\($0)" } ?? ""
        let key: String? = switch media {
        case .text: request.cacheKey
        case .images(let digests, _): request.cacheKey.map { "\($0)#images:\(digests.joined(separator: ","))\(budget)" }
        case .uncacheable: nil
        }
        return key.map { appendEffortDiscriminator(to: $0, request: request, settings: settings, policy: reasoningPolicy, includeAdapter: includeAdapter) }
    }

    private static func appendEffortDiscriminator(
        to key: String, request: GenerationRequest, settings: Settings, policy: ReasoningPolicy?, includeAdapter: Bool = true
    ) -> String {
        let adapted = includeAdapter ? (settings.adapter.map { "\(key)|adapter:\($0)" } ?? key) : key
        let roped = settings.ropeLabel.map { "\(adapted)|rope:\($0)" } ?? adapted
        guard let alpha = resolvedEffortAlpha(
            request, steering: settings.reasoningEffortSteering,
            defaultReasoningEffort: settings.defaultReasoningEffort, policy: policy)
        else { return roped }
        return "\(roped)|effort:\(alpha)"
    }

    static func plainPrompt(_ request: GenerationRequest, _ settings: Settings, carriesMoreThanTokens: Bool) -> Bool {
        settings.capabilities.allows(.grammarJumpForward) && (request.kvPrecision ?? settings.kvPrecision) == nil && !carriesMoreThanTokens
    }

    static func make(_ request: GenerationRequest, _ settings: Settings, _ facts: Facts) -> GenerationPlan {
        let rawPrecision = request.kvPrecision ?? settings.kvPrecision
        let precision = rawPrecision?.isPolar == true
            ? rawPrecision?.resolvingPolar(rotated: settings.polarRotated ?? 0)
            : rawPrecision
        var plan = cache(precision: precision, settings)
        applySpeculative(to: &plan, request, precision: precision, settings, facts)
        applyCoDesign(to: &plan, tokensOnly: !facts.carriesMoreThanTokens, precision: precision, settings: settings, facts: facts)
        plan.batchable = settings.capabilities.allows(.batchedDecode) && !settings.usesTucker3DKV && batchable(plan, request, precision: precision, facts)
        return plan
    }

    private static func applySpeculative(
        to plan: inout GenerationPlan, _ request: GenerationRequest, precision: KVPrecision?, _ settings: Settings, _ facts: Facts
    ) {
        let standardTokens = !facts.carriesMoreThanTokens && !settings.adapterUsesCoDesignRuntime
        let capabilities = settings.capabilities
        plan.speculativeLookup = standardTokens && capabilities.allows(.speculativeLookup) && (request.speculativeLookup ?? settings.speculativeLookup)
        plan.drafts = standardTokens && capabilities.allows(.mtp) && drafts(plan, request, precision: precision, settings: settings, facts)
        plan.findsAnchors = standardTokens && facts.namespace != nil && !plan.drafts && facts.modelHasRecurrentState == true
        plan.blends = standardTokens && capabilities.allows(.cacheBlend) && facts.namespace != nil && facts.modelIsHybrid == false && facts.blendAvailable
    }

    private static func applyCoDesign(
        to plan: inout GenerationPlan, tokensOnly: Bool, precision: KVPrecision?, settings: Settings, facts: Facts
    ) {
        let shared = tokensOnly && settings.sharedALoRAKV && facts.sharedAKVAvailable
            && settings.sharedAFingerprint != nil
            && (settings.sharedANonKVMatchesBase || settings.sharedALoRAApprox)
        plan.usesSharedAKV = shared
        let compressedKV = precision != nil || plan.kvZones != nil
        plan.usesPatchKV = tokensOnly && settings.patchKV != nil && (compressedKV || (shared && !settings.sharedANonKVMatchesBase))
        plan.usesClassicCoDesignRuntime = settings.adapterUsesCoDesignRuntime
    }

    private static func drafts(_ plan: GenerationPlan, _ request: GenerationRequest, precision: KVPrecision?, settings: Settings, _ facts: Facts) -> Bool {
        return !settings.usesTucker3DKV && (facts.drafterKeepsState || !facts.penalized) && !facts.constrained && !plan.speculativeLookup && plan.kvZones == nil && precision == nil
            && facts.promptTokens <= MLXInferenceEngine.mtpPromptLimit && facts.hasMTPDrafter
    }

    private static func batchable(_ plan: GenerationPlan, _ request: GenerationRequest, precision: KVPrecision?, _ facts: Facts) -> Bool {
        let batchableKV = precision == nil
            || (plan.kvZones == nil && precision?.isUniformAffine == true && (facts.quantizedKVStart == 0 || facts.promptTokens > facts.quantizedKVStart))
        return request.seed == nil && !facts.jumpsForward && !plan.speculativeLookup && !plan.drafts
            && !plan.blends && !plan.usesPatchKV && !plan.usesClassicCoDesignRuntime && batchableKV && !facts.carriesMoreThanTokens
    }

    static func cache(precision: KVPrecision?, _ settings: Settings) -> GenerationPlan {
        let capabilities = settings.capabilities
        let zones = zones(settings)
        let mask = capabilities.allows(.kvHeadSplit) ? settings.kvHeadMask : nil
        guard zones == nil else { return GenerationPlan(kvZones: zones, kvHeadMask: mask, kvPrecision: precision) }
        if let precision, precision.isKVarN || precision.isGaugeRoPE { return GenerationPlan(kvPrecision: precision) }
        guard precision == nil else {
            return GenerationPlan(kEqVRow: settings.kEqVRow.flatMap { precision?.isUniformAffine == true && $0.quantizedGroupSize != nil ? $0 : nil })
        }
        if let mask { return GenerationPlan(kvHeadMask: mask) }
        if capabilities.allows(.quest), let topK = settings.questTopK { return GenerationPlan(questTopK: topK) }
        if capabilities.allows(.quest), settings.attentionBackend != .standard {
            return GenerationPlan(
                attentionBackend: settings.attentionBackend,
                mobaTopK: settings.mobaTopK,
                nsaWindow: settings.nsaWindow)
        }
        return GenerationPlan(
            kEqVRow: settings.kEqVRow,
            ringShards: settings.adapterUsesCoDesignRuntime ? nil : settings.ringShards
        )
    }

    private static func zones(_ settings: Settings) -> KVZones? {
        guard settings.capabilities.allows(.kvZones) else { return nil }
        if settings.attendsThroughZones { return settings.prefillsInChunks ? settings.kvZones : settings.kvZones?.evicting(0) }
        return settings.evictsThroughUpdate ? settings.kvZones?.keepingMiddleFullPrecision() : nil
    }
}
