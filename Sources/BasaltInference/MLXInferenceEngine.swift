import Foundation
import MLX
import MLXLLM
import MLXVLM
import MLXLMCommon
import MLXHuggingFace
import MLXGuidedGeneration
import Tokenizers
import Hub
import Jinja
import BasaltCore
import BasaltWSC

extension Duration {
    var inSeconds: Double {
        Double(components.seconds) + Double(components.attoseconds) / 1e18
    }
}

public actor MLXInferenceEngine: InferenceEngine {

    private(set) var state = EngineState.unloaded(0)
    let logger = BasaltLogger(module: "MLXInferenceEngine")

    let configuration: EngineConfiguration
    var wiredTicket: WiredMemoryTicket?

    var promptCaches: PromptCacheTree
    private(set) var leases: [Int: PromptCacheLeaseSlot] = [:]
    private(set) var launches: [Int: GenerationLaunch] = [:]
    var faults = FaultPlan()
    var experiments = (epoch: ModelEpoch(0), registry: OverlayRegistry())
    private var leaseCount = 0
    private(set) var mtpPrefixes: [(namespace: String, tokens: [Int], prefix: MTPPrefix)] = []
    var promptCacheFullBudget: ByteCount
    var appliedMemoryDirective = MemoryDirective.relaxed
    var coordinatorDirective = MemoryDirective.relaxed
    var appliedCacheLimit: Int?
    var observedSnapshotBytes = ByteCount.zero
    var headroomProbe: (@Sendable () -> (workingSet: ByteCount, activeMemory: ByteCount))?
    private(set) var prefillPacer: PrefillPacer?
    private var kvBudget: ByteCount?
    var templateSuffixes: [String: Int] = [:]
    var grammarVocabulary: Result<GrammarVocabulary, ConstraintUnavailable>?
    var sequenceBreakers: (strings: [String], ids: Set<Int>)?
    var grammarPool = GrammarPool()
    private(set) var cacheBlend: CacheBlendStore?
    public var kvMemoryBudget: ByteCount? { kvBudget }
    var promptCacheDisk: PromptCacheDiskStore?
    let telemetry: TelemetryTracker?
    var batchDecoder: BatchedDecoder?
    var recurrentBaselineNorms: [Int: Double] = [:]
    var loadedWeightBytes: (active: UInt64, drafter: UInt64) = (0, 0)
    var expertProfiles: (keeper: ExpertProfileKeeper?, saved: Bool) = (nil, false)
    var wscRuntime: (config: WSCFusionConfig?, archive: (any WSCArchiveLookup)?) = (nil, nil)
    var wscReasoningSpec: WSCReasoningSpec?
    var sarmSteerOverrides: (epoch: ModelEpoch, generation: UInt64, byHead: [String: [Int: Float]]) = (ModelEpoch(0), 0, [:])

    public init(
        _ configuration: EngineConfiguration = .standard,
        promptCacheDisk: PromptCacheDiskStore? = nil,
        telemetry: TelemetryTracker? = nil
    ) {
        self.configuration = configuration.normalized
        self.promptCacheDisk = promptCacheDisk
        self.telemetry = telemetry
        self.wscRuntime = (configuration.wscFusion, configuration.wscArchiveLookup)
        promptCaches = PromptCacheTree(byteBudget: ByteCount(configuration.promptCacheBytes ?? 0), anchorLimit: max(1, configuration.hybridAnchors), prefixPinPolicy: configuration.prefixPinPolicy)
        promptCacheFullBudget = ByteCount(configuration.promptCacheBytes ?? 0)
    }

    func checkAdapter(_ requested: String?) throws(BasaltError) {
        guard !modelFacts.switchingAdapter else { throw .inferenceError("an adapter switch is in progress; try again when it finishes") }
        guard requested == activeAdapter else { throw .inferenceError("adapter \(requested ?? "none") was asked for while \(activeAdapter ?? "the base model") is active") }
    }

    public func generateStream(request: GenerationRequest) async throws(BasaltError) -> AsyncStream<StreamChunk> {
        guard let container else {
            throw .inferenceHardwareFailure(reason: "MLX engine not initialized — call load() first")
        }
        var request = Self.withDefaultLogitProbe(request)
        try checkAdapter(request.adapter)
        let guardState = GenerationGuard(
            epoch: modelEpoch, container: container, expectedFence: modelFacts.cacheFence, adapter: request.adapter)
        let (sampledParams, unbudgeted, shaping, exclusion, confidenceProbe) = try await checkedSampling(request)
        let toolSpecs = Self.toolSpecs(request.tools)
        let images = try await checkImages(&request, container: container)
        do {
            let rendered = try await render(request, tools: toolSpecs, images: images, container: container)
            let prompt = try await promptInput(rendered, request: request, container: container, epoch: guardState.epoch)
            let (components, closesThinking, params) = try await budgeted(
                unbudgeted, request, rendered.policy, endsWithThinking: prompt.endsWithThinking, params: sampledParams, container: container)
            try checkGenerationState(guardState)
            reconcileMemoryLimits()
            let settings = planSettings
            let cacheEnabled = promptCaches.byteBudget > 0 && !modelModified && activeServedAdapter?.usesCoDesignRuntime != true
            let namespace = GenerationPlan.cacheNamespace(request, settings, cacheEnabled: cacheEnabled, media: prompt.media, sameEpoch: guardState.epoch == modelEpoch, reasoningPolicy: rendered.policy)
            let baseNamespace = GenerationPlan.baseCacheNamespace(request, settings, cacheEnabled: cacheEnabled, media: prompt.media, sameEpoch: guardState.epoch == modelEpoch, reasoningPolicy: rendered.policy)
            let constraint = try await checkedConstraint(request, settings, prompt, container: container)
            let boundary = max(prompt.media.end, try await boundary(namespace, prompt, rendered, container: container, epoch: guardState.epoch))
            let plan = makeGenerationPlan(request, settings, namespace: namespace, prompt: prompt, constraint: constraint)
            try await restoreIfNeeded(namespace, drafts: plan.drafts, tokens: prompt.tokens, container: container, epoch: guardState.epoch)
            try checkGenerationState(guardState)
            reconcileMemoryLimits()
            let claim = try claimCache(namespace, baseNamespace: baseNamespace, plan: plan, tokens: prompt.tokens, mediaEnd: prompt.media.end)
            var unreleasedLease: Int? = claim.leaseID
            defer { await releaseClaimedLease(unreleasedLease, tokens: prompt.tokens, epoch: guardState.epoch) }
            let search = AnchorSearch(prompt: prompt.tokens, reused: claim.reuse?.reusedTokens ?? 0, boundary: boundary, limit: effectiveSearchAnchorLimit())
            let anchors = plan.findsAnchors ? await anchorOffsets(rendered, search, container: container, tools: toolSpecs) : []
            let shapedComponents = Self.shaped(components, constraint, rendered.policy, prompt, shaping: shaping, exclusion: exclusion)
            let dkeComponents = try await applyingDKEHook(to: shapedComponents, for: request, epoch: guardState.epoch, temperature: params.temperature)
            try checkGenerationState(guardState)
            let (constrained, alarm) = NonFiniteLogitGuard.guarding(dkeComponents, temperature: params.temperature)
            var options = LaunchOptions(params: params, components: constrained, tools: constraint?.toolName == nil ? toolSpecs : nil, keepsCache: namespace != nil || claim.sharedAHit != nil || claim.sharedACapture != nil, reasoningPolicy: rendered.policy, defaultReasoningEffort: configuration.reasoningEffort)
            options.promptTokens = prompt.tokens
            try await route(&options, plan, jumpForward: constraint?.fastForward == true, mtpPrefix: claim.mtpPrefix, container: container, epoch: guardState.epoch)
            let blend = plan.blends && guardState.epoch == modelEpoch ? namespace.flatMap { space in cacheBlend.map { ($0, space) } } : nil
            let cached = CachedPrompt(reuse: claim.reuse, cuts: (claim.fork.map { [$0] } ?? []) + anchors, boundary: boundary, blend: blend, sharedAHit: claim.sharedAHit, sharedACapture: claim.sharedACapture)
            unreleasedLease = nil
            let launch = try await startLaunch(guardState, prompt: prompt, cached: cached, options: options, leaseID: claim.leaseID)
            launches[claim.leaseID] = launch
            let route = RelayRoute(namespace: namespace, leaseID: claim.leaseID, epoch: guardState.epoch, container: container, alarm: alarm, startsThinking: Self.relayStartsThinking(prompt, constrained: constraint != nil, policy: rendered.policy), confidenceProbe: confidenceProbe, closesThinking: closesThinking)
            return relayStream(launch, request, prompt, constraint, plan, route: route)
        } catch let err as BasaltError {
            throw err
        } catch {
            throw error is CancellationError ? .cancelled : .inferenceHardwareFailure(reason: error.localizedDescription)
        }
    }

    private func releaseClaimedLease(_ leaseID: Int?, tokens: [Int], epoch: ModelEpoch) async {
        guard let leaseID else { return }
        await withTaskCancellationShield {
            await keep(tokens: tokens, namespace: nil, releasing: leaseID, epoch: epoch)
        }
    }

    static func drainCompletionInfo(_ generations: inout AsyncStream<Generation>.Iterator) async -> GenerateCompletionInfo? {
        var info: GenerateCompletionInfo?
        while let generation = await generations.next() {
            if case .info(let completion) = generation { info = completion }
        }
        return info
    }

    static func settle(_ task: Task<Void, Never>?, cancelled: Bool) async {
        if cancelled { task?.cancel() }
        await task?.value
    }
}

extension MLXInferenceEngine {
    func record(_ event: EngineEvent) { state = .reduce(state, event) }

    public var hybridAnchorUsage: (count: Int, bytes: Int64)? {
        guard modelIsHybrid == true else { return nil }
        let usage = promptCaches.anchorUsage
        return (usage.count, usage.bytes.rawValue)
    }

    public func apply(_ directive: MemoryDirective) async -> MemoryLimits? {
        coordinatorDirective = directive
        reconcileMemoryLimits()
        let limits = MemoryLimits(
            cacheLimitBytes: configuration.gpuCacheLimit.map { Self.cacheLimit($0, under: appliedMemoryDirective) },
            promptCacheBudgetBytes: Int(promptCaches.byteBudget.rawValue), promptCacheBytes: Int(promptCaches.byteCount.rawValue),
            promptCacheEvictions: promptCaches.evictions)
        if let telemetry, let delta = promptCaches.takeTelemetryDelta() { await telemetry.recordCache(delta) }
        return limits
    }

    public func pace(with pacer: PrefillPacer) async {
        prefillPacer = pacer
    }

    static func cacheLimit(_ relaxed: Int, under directive: MemoryDirective) -> Int {
        Int(Double(relaxed) * directive.cacheLimitShare)
    }

    @discardableResult
    func attach(_ container: ModelContainer, facts: ModelFacts, epoch: ModelEpoch, warming: Bool = false) -> Bool {
        state = .reduce(state, .loadFinished(epoch, container, facts, warming: warming))
        guard state.attached?.epoch == epoch else { return false }
        batchDecoder = nil
        grammarVocabulary = nil
        wscReasoningSpec = nil
        sarmSteerOverrides = (epoch: epoch, generation: sarmSteerOverrides.generation &+ 1, byHead: [:])
        sequenceBreakers = nil
        grammarPool = GrammarPool()
        let (workingSet, activeMemory) = currentWorkingSetAndActive()
        let weights = activeMemory + facts.expertReserve
        let gpuCacheLimit = ByteCount(configuration.gpuCacheLimit ?? 0)
        let budget = configuration.promptCacheBytes.map { ByteCount($0) }
            ?? PromptCacheBudget.automatic(
                workingSet: workingSet, weights: weights, gpuCacheLimit: gpuCacheLimit, wiresWorkingSet: configuration.wiresWorkingSet)
        let reservedGPUCache = configuration.wiresWorkingSet || max(0, workingSet - weights) < HeadroomPolicy.tightMargin ? gpuCacheLimit : .zero
        kvBudget = max(0, workingSet - weights - budget - reservedGPUCache)
        let blendBytes = configuration.cacheBlendRatio == nil ? 0 : budget / 2
        promptCacheFullBudget = budget - blendBytes
        coordinatorDirective = .relaxed
        appliedMemoryDirective = .relaxed
        observedSnapshotBytes = .zero
        promptCaches = PromptCacheTree(byteBudget: promptCacheFullBudget, anchorLimit: max(1, configuration.hybridAnchors), prefixPinPolicy: configuration.prefixPinPolicy)
        mtpPrefixes.removeAll()
        cacheBlend = configuration.cacheBlendRatio.map { CacheBlendStore(ratio: $0, byteBudget: Int(blendBytes.rawValue)) }
        templateSuffixes = [:]
        reconcileMemoryLimits(workingSet: workingSet, activeMemory: activeMemory)
        logger.info("Prompt cache budget: \(promptCaches.byteBudget.rawValue >> 20) MB")
        return true
    }

    public func unload() async {
        await unloadCurrentModel()
        if let archive = wscRuntime.archive {
            await archive.close()
        }
        wscRuntime = (nil, nil)
    }

    public func releaseCaches() async {
        dropPromptCaches()
        Memory.clearCache()
        if let telemetry, let delta = promptCaches.takeTelemetryDelta() { await telemetry.recordCache(delta) }
    }

    func drainPromptCacheTelemetry() async -> CacheTelemetry? {
        guard let delta = promptCaches.takeTelemetryDelta() else { return nil }
        guard let telemetry else { return delta }
        await telemetry.recordCache(delta)
        return nil
    }

    func unloadCurrentModel() async {
        await persistPromptCache(within: Self.modelSwitchPersistDeadline)
        await persistExpertProfile()
        await shutdownDistributedRing()
        state = .reduce(state, .unloaded)
        batchDecoder = nil
        wscReasoningSpec = nil
        sarmSteerOverrides = (epoch: ModelEpoch(0), generation: sarmSteerOverrides.generation &+ 1, byHead: [:])
        recurrentBaselineNorms.removeAll()
        loadedWeightBytes = (0, 0)
        dropPromptCaches()
        cacheBlend = nil
        await releaseWiredMemory()
        Memory.clearCache()
        if let telemetry, let delta = promptCaches.takeTelemetryDelta() { await telemetry.recordCache(delta) }
        logger.info("Previous model unloaded, GPU cache cleared.")
    }

    func dropPromptCaches() { promptCaches.removeAll(); mtpPrefixes.removeAll() }

    func hold(_ lease: consuming PromptCacheLease?) -> Int {
        leaseCount += 1
        leases[leaseCount] = PromptCacheLeaseSlot(lease)
        return leaseCount
    }

    func keep(tokens prompt: [Int], namespace: String?, releasing lease: Int, epoch: ModelEpoch) async {
        leases[lease] = nil
        let launch = launches.removeValue(forKey: lease)
        guard epoch == modelEpoch, lease > modelFacts.cacheFence, faults.point != .keep, let launch else { return }
        if let pagedUsage = launch.pagedUsage {
            promptCaches.pagedKV.add(pagedUsage)
        } else {
            promptCaches.notePaged(launch.stateLayers ?? launch.cache?.layers ?? [])
        }
        let stateHealth = telemetry != nil ? (launch.stateLayers ?? launch.cache?.layers).map {
            RecurrentStateInspector.inspect($0, baselineNorms: recurrentBaselineNorms)
        } : nil
        if let stateHealth {
            for layer in stateHealth.layers where layer.frobeniusNorm > 0 && recurrentBaselineNorms[layer.layerIndex] == nil {
                recurrentBaselineNorms[layer.layerIndex] = layer.frobeniusNorm
            }
        }
        if let shared = launch.sharedAPrefill {
            promptCaches.storeSharedAPrefix(
                baseNamespace: shared.baseNamespace, fingerprint: shared.fingerprint,
                tokens: shared.tokens, layers: shared.layers, tenantID: shared.tenantID)
        }
        if let namespace {
            let (tokens, anchors) = (Array(prompt.prefix(launch.exactTokens.rawValue)), launch.anchors)
            let snapshotBytes = launch.cache.flatMap(RecurrentSnapshot.init(of:))?.bytes
                ?? anchors.first.flatMap(RecurrentSnapshot.init(of:))?.bytes
            if let snapshotBytes, snapshotBytes > observedSnapshotBytes {
                observedSnapshotBytes = snapshotBytes
            }
            reconcileMemoryLimits()
            for anchor in anchors {
                promptCaches.store(namespace, tokens: Array(tokens.prefix(anchor.tokenCount)), cache: anchor)
            }
            if let bytes = anchors.first.flatMap(RecurrentSnapshot.init(of:))?.bytes {
                logger.info("Recurrent snapshots before the boundary at prompt tokens \(anchors.map(\.tokenCount)): \(bytes.rawValue >> 10) KB each")
            }
            if let cache = launch.cache {
                let keptTokens = Array(tokens.prefix(cache.tokenCount))
                promptCaches.store(namespace, tokens: keptTokens, cache: cache, drainSource: true)
                if let mtpPrefix = launch.mtpPrefix {
                    mtpPrefixes.removeAll { $0.namespace == namespace }
                    mtpPrefixes.append((namespace, keptTokens, mtpPrefix))
                    mtpPrefixes = Array(mtpPrefixes.suffix(Self.mtpPrefixLimit))
                }
            }
        }
        if let telemetry, let stateHealth, !stateHealth.layers.isEmpty {
            await telemetry.recordStateHealth(stateHealth)
        }
    }
}

struct GenerationGuard: Sendable {
    let epoch: ModelEpoch
    let container: ModelContainer
    let expectedFence: Int
    let adapter: String?
}

extension MLXInferenceEngine {
    static func withDefaultLogitProbe(_ request: GenerationRequest) -> GenerationRequest {
        guard request.logprobs == true, request.logitProbe == nil else { return request }
        var copy = request
        copy.logitProbe = LogitProbe(topK: max(64, request.topLogprobs ?? 5))
        return copy
    }

    func checkGenerationState(_ guardState: GenerationGuard) throws(BasaltError) {
        guard guardState.epoch == modelEpoch, self.container === guardState.container else {
            throw .inferenceError("the model changed while the request was prepared; retry")
        }
        try checkAdapter(guardState.adapter)
        guard modelFacts.cacheFence == guardState.expectedFence else {
            throw .inferenceError("the model weights changed while the request was prepared; retry")
        }
    }

    func makeGenerationPlan(
        _ request: GenerationRequest,
        _ settings: GenerationPlan.Settings,
        namespace: String?,
        prompt: PromptInput,
        constraint: OutputConstraint?
    ) -> GenerationPlan {
        GenerationPlan.make(request, settings, GenerationPlan.Facts(
            namespace: namespace, promptTokens: prompt.tokens.count, carriesMoreThanTokens: prompt.carriesMoreThanTokens,
            constrained: constraint != nil, jumpsForward: constraint?.fastForward == true,
            hasMTPDrafter: hasMTPDrafter, drafterKeepsState: modelFacts.mtpDrafterKeepsState,
            penalized: penalizes(request), blendAvailable: cacheBlend != nil,
            sharedAKVAvailable: modelFacts.adapter != nil && activeServedAdapter?.sharedALoRA != nil,
            modelIsHybrid: modelIsHybrid, modelHasRecurrentState: modelHasRecurrentState,
            quantizedKVStart: configuration.quantizedKVStart))
    }

    func startLaunch(
        _ guardState: GenerationGuard,
        prompt: PromptInput,
        cached: CachedPrompt,
        options: LaunchOptions,
        leaseID: Int
    ) async throws -> GenerationLaunch {
        do {
            try checkGenerationState(guardState)
            let launch = try await launching(prompt.input, cached, options: options, container: guardState.container)
            do {
                try checkGenerationState(guardState)
            } catch {
                await Self.settle(launch.task, cancelled: true)
                throw error
            }
            return launch
        } catch {
            await keep(tokens: prompt.tokens, namespace: nil, releasing: leaseID, epoch: guardState.epoch)
            throw error
        }
    }
}
