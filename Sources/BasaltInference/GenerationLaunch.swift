import Foundation
import MLX
import MLXLMCommon
import BasaltCore
import BasaltWSC

enum FreshCache: Equatable {
    case headSplit(KVHeadMask, HeadSplitKVCache.Zoning?)
    case quest(topK: Int)
    case sageMX(SageMXKVCache.Mode)
    case kvarn(useQJL: Bool)
    case gaugeRoPE(GaugeRoPELayout)
    case tucker3dGaugeRoPE
    case zoned(KVZones, KVPrecision)
    case evicting(KVZones)
    case kEqVRow(KEqVRowLayout)
    case stock

    static func plan(
        kvBitsSet: Bool, headMask: KVHeadMask?, questTopK: Int?, zones: KVZones?, precision: KVPrecision?
    ) -> FreshCache {
        plan(options: LaunchOptions(
            params: GenerateParameters(kvBits: kvBitsSet ? 4 : nil),
            kvZones: zones, kvHeadMask: headMask, questTopK: questTopK, kvPrecision: precision))
    }

    static func plan(options: LaunchOptions) -> FreshCache {
        let kvBitsSet = options.params.kvBits != nil || options.params.kvScheme != nil
        if let zones = options.kvZones, zones.middleStaysFullPrecision, options.kvPrecision != nil { return .evicting(zones) }
        let zoning = options.kvZones.flatMap { zones in options.kvPrecision.map { HeadSplitKVCache.Zoning(zones: zones, precision: $0) } }
        if let headMask = options.kvHeadMask, !kvBitsSet || zoning != nil { return .headSplit(headMask, zoning) }
        if let precision = options.kvPrecision, precision.isKVarN, !kvBitsSet { return .kvarn(useQJL: precision.useQJL) }
        if !options.tucker3dCodecs.isEmpty, !kvBitsSet || options.kvPrecision?.isGaugeRoPE == true { return .tucker3dGaugeRoPE }
        if options.kvPrecision?.isGaugeRoPE == true, !kvBitsSet, let layout = options.gaugeRoPE { return .gaugeRoPE(layout) }
        if !kvBitsSet, let questTopK = options.questTopK { return .quest(topK: questTopK) }
        if !kvBitsSet,
           let mode = SageMXKVCache.Mode.from(backend: options.attentionBackend, topBlocks: options.mobaTopK, nsaWindow: options.nsaWindow) {
            return .sageMX(mode)
        }
        if let zones = options.kvZones, let precision = options.kvPrecision { return .zoned(zones, precision) }
        if let layout = options.kEqVRow { return .kEqVRow(layout) }
        return .stock
    }
}

struct DraftConditions: Sendable, Equatable {
    var thermalLevel: ThermalLevel
    var isLowPowerModeEnabled: Bool

    static let nominal = DraftConditions(thermalLevel: .nominal, isLowPowerModeEnabled: false)

    static var live: DraftConditions {
        DraftConditions(
            thermalLevel: ThermalLevel(ProcessInfo.processInfo.thermalState),
            isLowPowerModeEnabled: ProcessInfo.processInfo.isLowPowerModeEnabled)
    }
}

struct LookupOptions {
    var speculative = false
    var recycling = false
    var jumpForward = false
    var routesExperts = true
    var kvQuantization: GenerateParameters?
    var draftConditions: DraftConditions?
    var maxDraftTokens: Int?
    var wscArchive: (any WSCArchiveLookup)? = nil
    var warmsWSCTier1OnCommit = false

    var requested: Bool { speculative || jumpForward }
}

struct SharedAPrefillPayload: Sendable {
    let baseNamespace: String
    let fingerprint: String
    let tenantID: String
    let tokens: [Int]
    let layers: [SharedALoRALayerPrefill]
}

struct SharedAPrefillHit: Sendable {
    let reusedTokens: Int
    let layers: [SharedALoRALayerPrefill]
    let tenant: SharedALoRATenantAdapter
    let hints: CoDesignModelHints?
}

struct SharedAPrefillCapture: Sendable {
    let baseNamespace: String
    let tenantID: String
    let basis: SharedALoRASharedBasis
    let hints: CoDesignModelHints?
}

struct CachedPrompt {
    var reuse: (cache: PromptCache, reusedTokens: Int)?
    var cuts: [Int] = []
    var boundary: Int
    var blend: (store: CacheBlendStore, namespace: String)?
    var sharedAHit: SharedAPrefillHit? = nil
    var sharedACapture: SharedAPrefillCapture? = nil
    var prefillScratch: PrefillAttentionScratch? = nil
}

struct LaunchOptions {
    var params: GenerateParameters
    var components = GenerationComponents()
    var tools: [ToolSpec]?
    var keepsCache = false
    var batch: BatchedDecoder?
    var lookup = LookupOptions()
    var kvZones: KVZones?
    var kvHeadMask: KVHeadMask?
    var questTopK: Int?
    var attentionBackend: AttentionBackend = .standard
    var mobaTopK = 8
    var nsaWindow = 256
    var kvPrecision: KVPrecision?
    var mtp = false
    var mtpBlockSize: Int?
    var mtpPrefix: MTPPrefix?
    var pacer: PrefillPacer?
    var kEqVRow: KEqVRowLayout?
    var gaugeRoPE: GaugeRoPELayout?
    var gaugeRoPECodecs: [Int: GaugeRoPECodec] = [:]
    var tucker3dCodecs: [Int: Tucker3DLayerCodec] = [:]
    var prefillScratch: PrefillAttentionScratch?
    var fusedPrefillD512Plan: FusedPrefillD512Plan? = nil
    var diffusion: BlockDiffusionConfig?
    var ringShards: Int?
    var patchResiduals: [Int: PatchKVLowRankResidual] = [:]
    var coDesignHints: CoDesignModelHints? = nil
    var servedAdapterWeights: (any ModelAdapter)? = nil
    var promptTokens: [Int] = []
    var reasoningPolicy: ReasoningPolicy? = nil
    var defaultReasoningEffort: String? = nil
}

struct MTPRequest {
    var drafter: any MTPDrafterModel
    var blockSize: Int
    var prefix: MTPPrefix?
}

extension MLXInferenceEngine {
    @TaskLocal static var prefillProgress: (@Sendable (_ processed: Int, _ total: Int) -> Void)?
}

extension GenerateParameters {
    var reportingPrefill: GenerateParameters {
        var reporting = self
        reporting.prefill.progress = MLXInferenceEngine.prefillProgress ?? prefill.progress
        return reporting
    }

    func capped(
        for model: any LanguageModel,
        promptTokens: Int,
        newTokens: Int? = nil,
        scratch: PrefillAttentionScratch? = nil,
        allowBlockedD512: Bool = false
    ) -> GenerateParameters {
        if let cap = (model as? Inkling2Model)?.prefillStepCap(keys: promptTokens) {
            var capped = self
            capped.prefill.stepSize = min(prefill.stepSize ?? PrefillParameters.defaultStepSize, cap)
            return capped
        }
        if prefill.stepSize == nil, ExpertStreamingLoader.isStreamingModel(model) {
            var capped = self
            capped.prefill.stepSize = ExpertArenaPlanner.recommendedPromptChunkTokens(
                mode: .streaming, totalRAM: ExpertArenaHost.current().totalRAMBytes)
            return capped
        }
        guard let scratch else { return self }
        var adjusted = self
        adjusted.prefill = scratch.applying(
            to: prefill,
            keys: promptTokens,
            newTokens: newTokens ?? promptTokens,
            allowBlockedD512: allowBlockedD512)
        return adjusted
    }

    var lastRowPrefill: GenerateParameters {
        var lastRow = self
        lastRow.prefill.lastRowLogitsOnly = true
        return lastRow
    }

    func paced(by pacer: PrefillPacer?) -> GenerateParameters {
        guard let pacer else { return self }
        var paced = self
        paced.prefill.stepSize = pacer.stepSize(under: prefill.stepSize)
        paced.prefill.progress = pacer.progress(chaining: prefill.progress)
        return paced
    }
}

struct GenerationLauncher {
    let input: LMInput
    let params: GenerateParameters
    let components: GenerationComponents
    let tools: [ToolSpec]?
    let context: ModelContext
    let started: ContinuousClock.Instant
    var gaugeRoPECodecs: [Int: GaugeRoPECodec] = [:]
    var tucker3dCodecs: [Int: Tucker3DLayerCodec] = [:]
    var effortSteering: ReasoningPolicy? = nil
    var patchResiduals: [Int: PatchKVLowRankResidual] = [:]
    var coDesignHints: CoDesignModelHints? = nil
    var servedAdapterWeights: (any ModelAdapter)? = nil
    var promptTokens: [Int] = []
    var fusedPrefillD512Plan: FusedPrefillD512Plan? = nil
    var blockedD512Prefill: PrefillAttentionScratch? = nil

    func fresh(_ plan: FreshCache, batch: BatchedDecoder?, lookup: LookupOptions) throws -> MLXInferenceEngine.GenerationLaunch {
        let model = context.model
        switch plan {
        case .headSplit(let mask, let zoning):
            return try launchFresh(mask.replacingFullAttention(try model.newCache(parameters: exactParams), zoning: zoning), parameters: exactParams)
        case .quest(let topK):
            return try launchFresh(QuestKVCache.replacingFullAttention(try model.newCache(parameters: params), topK: topK), parameters: params)
        case .sageMX(let mode):
            return try launchFresh(SageMXKVCache.replacingFullAttention(try model.newCache(parameters: params), mode: mode), parameters: params)
        case .kvarn(let useQJL):
            return try launchFresh(KVarNKVCache.replacingFullAttention(try model.newCache(parameters: exactParams), useQJL: useQJL), parameters: exactParams)
        case .gaugeRoPE(let layout):
            return try launchFresh(GaugeRoPEKVCache.replacingFullAttention(try model.newCache(parameters: exactParams), layout: layout, codecs: gaugeRoPECodecs), parameters: exactParams)
        case .tucker3dGaugeRoPE:
            return try launchFresh(Tucker3DGaugeRoPEKVCache.replacingFullAttention(try model.newCache(parameters: exactParams), codecs: tucker3dCodecs), parameters: exactParams)
        case .zoned(let zones, let precision):
            return try launchFresh(ZonedKVCache.replacingFullAttention(try model.newCache(parameters: exactParams), zones: zones, precision: precision), parameters: exactParams)
        case .evicting(let zones):
            return try launchFresh(EvictingKVCache.replacingFullAttention(try model.newCache(parameters: exactParams), zones: zones), parameters: exactParams)
        case .kEqVRow(let layout):
            return try launchFresh(QuantizedKEqVRowKVCache.replacingFullAttention(try model.newCache(parameters: params), model: model, layout: layout, parameters: params), parameters: params)
        case .stock:
            return try stock(batch: batch, lookup: lookup)
        }
    }

    func stock(batch: BatchedDecoder?, lookup: LookupOptions) throws -> MLXInferenceEngine.GenerationLaunch {
        let model = context.model
        let fresh = try model.newCache(parameters: params)
        let classicRuntime = try servedAdapterWeights.flatMap {
            try ClassicPEFTServingRuntime.build(from: $0, model: model, hints: coDesignHints)
        }
        if let classicRuntime {
            try classicRuntime.validatePrefixKVCompatibility(parameters: params)
            try classicRuntime.injectPrefixCachesIfNeeded(into: fresh)
        }
        applyEffortSteering(to: fresh)
        let plan = prefillKVPlan(layers: fresh)
        plan.apply(to: fresh)
        defer { plan.restore(fresh) }
        let launchParams = parameters(for: plan)
        let activeCache = applyingFusedPrefillD512(
            to: fresh, launchParams: launchParams, classicRuntime: classicRuntime)
        if patchResiduals.isEmpty, classicRuntime == nil, !MLXInferenceEngine.carriesMoreThanTokens(input),
           let batch, let layers = BatchedTokenIterator.batchableLayers(activeCache, for: model),
           let seat = batch.seat(in: context, kvBits: launchParams.kvBits) {
            try components.validate(parameters: launchParams)
            return uncached(try BatchedTokenIterator(
                input: input, model: model, layers: layers,
                decoding: decodingSettings(
                    processor: components.makeProcessor(parameters: launchParams),
                    parameters: launchParams.lastRowPrefill),
                stopTokens: MLXInferenceEngine.batchStopTokens(context), seat: seat))
        }
        guard patchResiduals.isEmpty, classicRuntime == nil, lookup.requested, !MLXInferenceEngine.carriesMoreThanTokens(input),
              PromptLookupTokenIterator.supports(activeCache, routesExperts: lookup.routesExperts) else {
            let forwardRuntime = (classicRuntime?.requiresCoDesignForward == true) ? classicRuntime : nil
            return try probed(
                input, cache: activeCache, parameters: launchParams.lastRowPrefill,
                layers: activeCache, classicPEFT: forwardRuntime)
        }
        try components.validate(parameters: launchParams)
        var quantizing = lookup
        quantizing.kvQuantization = launchParams.kvBits == nil && launchParams.kvScheme == nil ? nil : launchParams
        return uncached(try PromptLookupTokenIterator(
            prompt: PromptLookupTokenIterator.Prompt(input: input, history: input.text.tokens.asArray(Int.self)), model: model, cache: activeCache,
            decoding: decodingSettings(
                processor: components.makeProcessor(parameters: launchParams),
                parameters: launchParams.lastRowPrefill),
            lookup: quantizing), layers: activeCache)
    }

    func mtp(_ request: MTPRequest, prompt: CachedPrompt, keepsCache: Bool) throws -> MLXInferenceEngine.GenerationLaunch {
        try components.validate(parameters: params)
        let drafter = MTPSidecar.probing(request.drafter, processor: components.makeProcessor(parameters: params))
        guard let stateful = drafter as? any StatefulMTPDrafterModel else { return try sharedKVMTP(drafter, request: request, prompt: prompt, keepsCache: keepsCache) }
        let reusable = usableReuse(prompt.reuse)
        let (reused, boundary) = (reusable?.reusedTokens ?? 0, prompt.boundary)
        let staged = keepsCache && boundary >= reused && boundary < input.text.tokens.dim(-1)
        var cache: PromptCache?
        var drafterState: MTPDrafterState?
        var kept: (cache: PromptCache, prefix: MTPPrefix)?
        if staged {
            let layers = try reusable.map { PromptCache.unwrappedFusedD512($0.cache) }
                ?? PromptCache(freshSteeredLayers())
            if reused == 0 { applyEffortSteering(to: layers.layers) }
            var state = (reusable != nil ? request.prefix?.state : nil) ?? stateful.makeState(parameters: params)
            if boundary > reused {
                kept = stage(layers, drafter: stateful, state: &state, tokens: reused ..< boundary)
            }
            cache = layers
            drafterState = state
        }
        try Task.checkCancellation()
        let start = staged ? boundary : 0
        let mainCache = try cache?.layers ?? freshSteeredLayers()
        let iterator = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: input.text.tokens[.ellipsis, start...]), mainModel: context.model,
            drafter: drafter, mainCache: mainCache, drafterState: drafterState, parameters: params,
            blockSize: request.blockSize, components: components)
        let (stream, task, prefill, onyx) = handing(iterator, promptTokens: input.text.tokens.dim(-1) - (staged ? reused : 0))
        return MLXInferenceEngine.GenerationLaunch(
            stream: stream, task: task, cache: kept?.cache, reusedTokens: TokenCount(staged ? reused : 0),
            prefillSeconds: prefill, mtpPrefix: kept?.prefix, onyxReasoning: onyx)
    }

    func cached(_ prompt: CachedPrompt, batch: BatchedDecoder?, lookup: LookupOptions, options: LaunchOptions? = nil, rows: KEqVRowLayout? = nil) throws -> MLXInferenceEngine.GenerationLaunch {
        try components.validate(parameters: params)
        let resolved = try resolvedPromptCache(prompt, rows: rows)
        var (cache, reused) = (resolved.cache, resolved.reused)
        let capturedSharedA = try captureSharedPayloadIfNeeded(prompt)
        if resolved.prompt.blend != nil { cache = PromptCache.unwrappedFusedD512(cache) }
        let blended = cache.isHybrid ? nil : resolved.prompt.blend.flatMap {
            $0.store.extend(
                cache, prompt: input.text.tokens.asArray(Int.self), from: reused, namespace: $0.namespace,
                model: context.model, tokenizer: context.tokenizer, prefill: params.prefill)
        }
        try Task.checkCancellation()
        if let blended {
            cache = blended.cache
            if blended.reused > 0 {
                BasaltLogger(module: "CacheBlend").info(
                    "Blended \(blended.tokens) prompt tokens: \(blended.reused) from cached chunks, \(blended.recomputed) of them recomputed")
            }
        }
        let plan = prefillKVPlan(layers: cache.layers, reusedTokens: blended.map { reused + $0.tokens } ?? reused)
        plan.apply(to: cache.layers)
        defer { plan.restore(cache.layers) }
        let launchParams = parameters(for: plan)
        cache = applyingFusedPrefillD512(
            to: cache, launchParams: launchParams, extraPatchResiduals: options?.patchResiduals ?? [:])
        let head = try blended.map { (anchors: [PromptCache](), kept: $0.cache as PromptCache?, start: reused + $0.tokens, state: $0.cache.state) }
            ?? HybridPrefixSnapshot.prefillHead(
                input.text.tokens, into: cache, plan: resolved.prompt, model: context.model, prefill: launchParams.prefill, media: input)
        let first = head.start == 0
        let tail = LMInput(
            text: LMInput.Text(tokens: input.text.tokens[.ellipsis, head.start...]), image: first ? input.image : nil, audio: first ? input.audio : nil)
        let processor = components.makeProcessor(parameters: launchParams).map {
            PromptAnchoredProcessor(base: $0, prompt: input.text.tokens)
        }
        let hybrid = cache.isHybrid
        func launching(_ iterator: some TokenIteratorProtocol, ownsStateLayers: Bool = true, pagedUsage: PagedKVUsage? = nil) -> MLXInferenceEngine.GenerationLaunch {
            let keepable = iterator.state == nil || hybrid
            let (stream, task, prefill, onyx) = handing(iterator, promptTokens: input.text.tokens.dim(-1) - reused)
            return MLXInferenceEngine.GenerationLaunch(
                stream: stream, task: task, cache: keepable ? head.kept : nil, anchors: keepable ? head.anchors : [],
                reusedTokens: TokenCount(reused), exactTokens: TokenCount(blended?.exactPrefix ?? Int.max), prefillSeconds: prefill,
                onyxReasoning: onyx, stateLayers: ownsStateLayers ? cache.layers : nil, sharedAPrefill: capturedSharedA, pagedUsage: pagedUsage)
        }
        let patchResiduals = options?.patchResiduals ?? [:]
        if let batch, head.state == nil, patchResiduals.isEmpty, !MLXInferenceEngine.carriesMoreThanTokens(tail),
           let layers = BatchedTokenIterator.batchableLayers(cache.layers, for: context.model),
           let seat = batch.seat(in: context, kvBits: launchParams.kvBits, paged: layers.contains { $0 is PagedKVCache }) {
            let iterator = try BatchedTokenIterator(
                input: tail, model: context.model, layers: layers, decoding: decodingSettings(processor: processor, parameters: launchParams.lastRowPrefill),
                stopTokens: MLXInferenceEngine.batchStopTokens(context), seat: seat)
            return launching(iterator, ownsStateLayers: iterator.state != nil, pagedUsage: PagedKVCache.summarizeUsage(of: layers))
        }
        if lookup.requested, patchResiduals.isEmpty, PromptLookupTokenIterator.supports(cache.layers, routesExperts: lookup.routesExperts) {
            return launching(try PromptLookupTokenIterator(
                prompt: PromptLookupTokenIterator.Prompt(input: tail, history: input.text.tokens.asArray(Int.self)), model: context.model,
                cache: cache.layers, state: head.state,
                decoding: decodingSettings(processor: processor, parameters: launchParams.lastRowPrefill),
                lookup: lookup))
        }
        let patchGraph = patchResiduals.isEmpty ? nil : CoDesignModelGraph(context.model, hints: options?.coDesignHints)
        var decoding = decodingSettings(processor: processor, parameters: launchParams.lastRowPrefill)
        decoding.patchKV = patchGraph.map { PatchKVRuntime(graph: $0, residuals: patchResiduals) }
        return launching(try ProbedTokenIterator(
            input: tail, model: context.model, cache: cache.layers, state: head.state, decoding: decoding))
    }
}

extension GenerationLauncher {
    func stage(
        _ prompt: PromptCache, drafter: any StatefulMTPDrafterModel, state: inout MTPDrafterState, tokens: Range<Int>
    ) -> (cache: PromptCache, prefix: MTPPrefix)? {
        let head = input.text.tokens[.ellipsis, tokens]
        var emit = LMOutput.State()
        emit[mtpEmitFlagKey] = true
        let output = context.model(LMInput.Text(tokens: head)[text: .newAxis], cache: prompt.layers, state: emit)
        if let hidden = output.state?[mtpLastHiddenStatesKey] {
            drafter.prepareDrafterState(
                target: context.model, input: MTPPrefillInput(promptTokens: head, targetHidden: hidden, firstBonus: nil),
                state: &state, sampler: ArgMaxSampler())
        }
        eval(prompt.layers.flatMap { $0.innerState() } + state.cache.flatMap { $0.innerState() })
        return MTPPrefix(state).map { (prompt.snapshot(at: tokens.upperBound, state: nil), $0) }
    }

    func freshLayers(rows: KEqVRowLayout?) throws -> [any KVCache] {
        let layers = try context.model.newCache(parameters: params)
        return rows.map { KEqVRowKVCache.replacingFullAttention(layers, model: context.model, layout: $0) } ?? layers
    }

    func decodingSettings(
        processor: (any LogitProcessor)?,
        parameters: GenerateParameters
    ) -> DecodingSettings {
        var settings = DecodingSettings(processor: processor, parameters: parameters, forwardProbe: context.probe)
        settings.prefillScratch = blockedD512Prefill
        return settings
    }

    func handing(_ iterator: some TokenIteratorProtocol, promptTokens: Int) -> (AsyncStream<Generation>, Task<Void, Never>, TimeInterval, OnyxReasoningBox?) {
        MLXInferenceEngine.handOffWithOnyx(
            promptTokenCount: promptTokens, context: context, iterator: iterator, tools: tools, toolCallPolicy: params.toolCallPolicy, since: started)
    }

    func uncached(_ iterator: some TokenIteratorProtocol, layers: [any KVCache]? = nil) -> MLXInferenceEngine.GenerationLaunch {
        let (stream, task, prefill, onyx) = handing(iterator, promptTokens: input.text.tokens.dim(-1))
        return MLXInferenceEngine.GenerationLaunch(
            stream: stream, task: task, cache: nil, reusedTokens: 0, prefillSeconds: prefill, onyxReasoning: onyx, stateLayers: layers)
    }

    private func captureSharedPayloadIfNeeded(_ prompt: CachedPrompt) throws -> SharedAPrefillPayload? {
        guard let cap = prompt.sharedACapture, prompt.sharedAHit == nil, !MLXInferenceEngine.carriesMoreThanTokens(input) else {
            return nil
        }
        return try Self.captureSharedPayload(cap, tokens: input.text.tokens.asArray(Int.self), model: context.model)
    }

    private static func captureSharedPayload(
        _ cap: SharedAPrefillCapture, tokens: [Int], model: any LanguageModel
    ) throws -> SharedAPrefillPayload? {
        guard !tokens.isEmpty else { return nil }
        let layers = try SharedALoRAExtractor.captureBasePrefix(
            model: model, tokens: tokens, sharedBasis: cap.basis, hints: cap.hints)
        return SharedAPrefillPayload(
            baseNamespace: cap.baseNamespace, fingerprint: cap.basis.sharedAFingerprint,
            tenantID: cap.tenantID, tokens: tokens, layers: layers)
    }

    func probed(
        _ input: LMInput,
        cache: [any KVCache]?,
        parameters: GenerateParameters,
        layers: [any KVCache]? = nil,
        classicPEFT: ClassicPEFTServingRuntime? = nil
    ) throws -> MLXInferenceEngine.GenerationLaunch {
        try components.validate(parameters: parameters)
        let resolvedCache = try cache ?? context.model.newCache(parameters: parameters)
        var decoding = decodingSettings(
            processor: components.makeProcessor(parameters: parameters),
            parameters: parameters)
        if !patchResiduals.isEmpty, let patchGraph = CoDesignModelGraph(context.model, hints: coDesignHints) {
            decoding.patchKV = PatchKVRuntime(graph: patchGraph, residuals: patchResiduals)
        }
        return uncached(
            try ProbedTokenIterator(
                input: input, model: context.model, cache: resolvedCache, state: nil, decoding: decoding, classicPEFT: classicPEFT),
            layers: layers)
    }
}

extension GenerationLauncher {
    private var exactParams: GenerateParameters {
        var exact = params
        (exact.kvBits, exact.kvScheme) = (nil, nil)
        return exact
    }

    func launchFresh(_ cache: [any KVCache], parameters: GenerateParameters) throws -> MLXInferenceEngine.GenerationLaunch {
        let classicRuntime = try servedAdapterWeights.flatMap {
            try ClassicPEFTServingRuntime.build(from: $0, model: context.model, hints: coDesignHints)
        }
        if let classicRuntime, classicRuntime.prefixKVPairs != nil || classicRuntime.requiresCoDesignForward {
            throw BasaltError.invalidRequestStructure(
                details: "adapter: co-design soft-prompt/prefix/bottleneck adapters require stock KVCacheSimple without custom cache layout"
            )
        }
        applyEffortSteering(to: cache)
        return try probed(input, cache: cache, parameters: parameters.lastRowPrefill)
    }

    func freshSteeredLayers() throws -> [any KVCache] {
        let layers = try context.model.newCache(parameters: params)
        applyEffortSteering(to: layers)
        return layers
    }

    func usableReuse(_ reuse: (cache: PromptCache, reusedTokens: Int)?) -> (cache: PromptCache, reusedTokens: Int)? {
        guard let reuse else { return nil }
        let populated = reuse.reusedTokens > 0 || reuse.cache.layers.contains(where: { $0.offset > 0 })
        guard !populated || effortMatches(reuse.cache.layers) else { return nil }
        return reuse
    }

    func resolvedPromptCache(_ prompt: CachedPrompt, rows: KEqVRowLayout? = nil) throws -> (prompt: CachedPrompt, cache: PromptCache, reused: Int) {
        if let hit = prompt.sharedAHit {
            let layers = try SharedALoRAExtractor.materializeCaches(
                prefill: hit.layers, seqLen: hit.reusedTokens, tenant: hit.tenant,
                model: context.model, parameters: params, hints: hit.hints)
            let materialized = PromptCache(layers)
            var resolved = prompt
            resolved.reuse = (materialized, hit.reusedTokens)
            return (resolved, materialized, hit.reusedTokens)
        }
        let reusable = usableReuse(prompt.reuse)
        var resolved = prompt
        resolved.reuse = reusable
        let cache = try reusable?.cache ?? PromptCache(freshLayers(rows: rows))
        let reused = reusable?.reusedTokens ?? 0
        if reused == 0 { applyEffortSteering(to: cache.layers) }
        return (resolved, cache, reused)
    }

    func effortSteeringAlpha() -> Float? {
        guard let mini = context.model as? Raon1MiniModel,
              mini.reasoningEffortEnabled,
              let steering = mini.configuration.reasoningEffortSteering
        else { return nil }
        switch effortSteering ?? .modelDefault {
        case .disabled:
            return steering.resolveAlpha(enableThinking: false, reasoningEffort: "none")
        case .effort(let level):
            return steering.resolveAlpha(enableThinking: level == "none" ? false : true, reasoningEffort: level)
        case .modelDefault:
            return steering.resolveAlpha(enableThinking: nil, reasoningEffort: nil)
        }
    }

    func effortMatches(_ layers: [any KVCache]) -> Bool {
        guard let expected = effortSteeringAlpha(),
              let mini = context.model as? Raon1MiniModel,
              let linearIndex = mini.model.firstLinearIndex
        else { return true }
        guard linearIndex < layers.count,
              let rdaCache = layers[linearIndex] as? ArraysCache,
              let tail = rdaCache.state.last,
              tail.ndim == 1,
              tail.size == 1
        else { return false }
        return abs(tail.item(Float.self) - expected) <= 1e-6
    }

    func applyEffortSteering(to layers: [any KVCache]) {
        guard let effortSteering,
              let mini = context.model as? Raon1MiniModel,
              mini.reasoningEffortEnabled,
              layers.allSatisfy({ $0.offset == 0 })
        else { return }
        switch effortSteering {
        case .disabled:
            mini.setReasoningEffort("none", enableThinking: false, cache: layers)
        case .effort(let level):
            mini.setReasoningEffort(level, enableThinking: level == "none" ? false : true, cache: layers)
        case .modelDefault:
            mini.setReasoningEffort(nil, enableThinking: nil, cache: layers)
        }
    }
}
