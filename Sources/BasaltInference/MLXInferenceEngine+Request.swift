import Foundation
import CoreImage
import MLX
import MLXLMCommon
import MLXVLM
import BasaltCore

struct RenderedPrompt {
    var input: LMInput
    var makeInput: @Sendable (String) -> UserInput
    var template: String?
    var anchorTurns: [ChatMessageInput]
    var context: [String: any Sendable]?
    var policy: ReasoningPolicy
    var prefill: String?
    var images: [String: CIImage]
}

struct PromptInput {
    var input: LMInput
    var tokens: [Int]
    var renderedCount: Int
    var carriesMoreThanTokens: Bool
    var echoedPrefix: String?
    var endsWithThinking: Bool
    var prefixAnswer: String
    var media: PromptMedia
    var specialClosers: Set<String>
}

struct RelayRoute {
    var namespace: String?
    var leaseID: Int
    var epoch: ModelEpoch
    var container: ModelContainer
    var alarm: NonFiniteLogitAlarm
    var startsThinking: Bool
    var confidenceProbe: ConfidenceProbe?
    var closesThinking = false
}

struct CacheClaim {
    var leaseID: Int
    var reuse: (cache: PromptCache, reusedTokens: Int)?
    var mtpPrefix: MTPPrefix?
    var fork: Int?
    var sharedAHit: SharedAPrefillHit? = nil
    var sharedACapture: SharedAPrefillCapture? = nil
}

extension MLXInferenceEngine {
    typealias Draft = (makeInput: @Sendable (String) -> UserInput, template: String?, lastText: String)

    func render(
        _ request: GenerationRequest, tools: [ToolSpec]?, images: [String: CIImage], container: ModelContainer
    ) async throws -> RenderedPrompt {
        let continued = request.messages.flatMap(ChatMessageInput.splittingPrefill)
        let prefill = continued.flatMap { $0.prefill.isEmpty ? nil : $0.prefill }
        let requestedPolicy = Self.reasoningPolicy(request: request, defaultReasoningEffort: configuration.reasoningEffort)
        let policy = prefill.map { Self.opensThinking($0) ? requestedPolicy : .disabled } ?? requestedPolicy
        let audio = try await checkAudio(request.messages, container: container)
        let rawTurns = (continued?.turns ?? request.messages).flatMap { $0.isEmpty ? nil : controlTokens.neutralize($0) }
        try Self.validateVerificationPrecondition(request: request, turns: rawTurns)
        let turns = rawTurns.map { profile.turns($0, for: policy) }.map { audio?.marked($0) ?? $0 }
        let templateContext = profile.templateContext(for: policy).merging(request.templateContext) { $1 }
        let context = templateContext.isEmpty ? nil : templateContext
        let budget = request.imageTokenBudget
        let drafting = { (step: String, messages: [ChatMessageInput]) -> Draft in
            Self.chatInput(messages, normalisation: step, tools: tools, context: context, images: images, imageTokenBudget: budget)
        }
        var draft: Draft
        var anchorTurns: [ChatMessageInput] = []
        if turns == nil, request.prompt.contains("<|turn|>") || request.prompt.contains("<|channel|>") {
            draft = ({ UserInput(prompt: $0) }, "raw", Self.normalizedRawPrompt(request.prompt, stripTrailing: profile.stripsTrailingPromptWhitespace))
        } else {
            anchorTurns = turns ?? profile.turns(controlTokens.neutralize([ChatMessageInput(role: .user, text: Self.normalizedRawPrompt(request.prompt, stripTrailing: profile.stripsTrailingPromptWhitespace))]), for: policy)
            draft = drafting("native", anchorTurns)
        }
        try faults.check(.tokenize)
        let input: LMInput
        do {
            input = try await container.prepare(input: draft.makeInput(draft.lastText))
        } catch where !anchorTurns.isEmpty && Self.isTemplateRefusal(error) {
            (input, draft, anchorTurns) = try await renderingFallbacks(anchorTurns, refusal: error, drafting: drafting, container: container)
        }
        let encoded = try await encodingImages(input, container: container)
        return RenderedPrompt(
            input: try audio?.attach((request.messages ?? []).flatMap(\.audios).map(\.samples), to: encoded) ?? encoded,
            makeInput: draft.makeInput, template: draft.template, anchorTurns: anchorTurns, context: context,
            policy: policy, prefill: prefill, images: images)
    }

    func renderingFallbacks(
        _ turns: [ChatMessageInput], refusal native: any Error, drafting: (String, [ChatMessageInput]) -> Draft, container: ModelContainer
    ) async throws -> (LMInput, Draft, [ChatMessageInput]) {
        var refusal = native
        var previous = turns
        for (step, messages) in Self.templateFallbacks(turns) where messages != previous {
            previous = messages
            let draft = drafting(step, messages)
            do {
                let input = try await container.prepare(input: draft.makeInput(draft.lastText))
                logger.info("Chat template refused native turns (\(Self.briefly(native))); rendered with \(step) turns")
                return (input, draft, messages)
            } catch where Self.isTemplateRefusal(error) {
                refusal = error
            }
        }
        throw BasaltError.invalidRequestStructure(
            details: "Chat template rejected the conversation: \(Self.briefly(native)); after normalising: \(Self.briefly(refusal))")
    }

    func promptInput(_ rendered: RenderedPrompt, request: GenerationRequest, container: ModelContainer, epoch: ModelEpoch) async throws -> PromptInput {
        logger.trace("Input prepared. Starting MLX generation...")
        let carries = Self.carriesMoreThanTokens(rendered.input)
        if carries, rendered.prefill != nil {
            throw BasaltError.invalidRequestStructure(details: "a trailing assistant message cannot be continued on a prompt that carries media")
        }
        let echoedPrefix = carries || rendered.prefill != nil ? nil : request.assistantPrefix.flatMap { $0.isEmpty ? nil : $0 }
        let renderedTokens = rendered.input.text.tokens.asArray(Int.self)
        let tailIds = Array(renderedTokens.suffix(16))
        let (renderedTail, specialClosers) = await container.perform { ($0.tokenizer.decode(tokenIds: tailIds, skipSpecialTokens: false), Self.specialThinkingClosers($0.tokenizer)) }
        let controlTokens = controlTokens
        let assistantPrefix = rendered.prefill.map { Self.guardedPrefill($0, after: renderedTail, controlTokens: controlTokens) } ?? echoedPrefix
        var input = rendered.input
        var tokens = renderedTokens
        if let assistantPrefix {
            let ids = await container.perform { $0.tokenizer.encode(text: assistantPrefix, addSpecialTokens: false) }
            input = Self.appending(ids, to: rendered.input)
            tokens.append(contentsOf: ids)
        }
        let answer = Self.answerAfterThinking(renderedTail, assistantPrefix: assistantPrefix ?? "")
        let snapshotsCarryMedia = carries ? await cacheIsHybrid(container, epoch: epoch) : false
        return PromptInput(
            input: input, tokens: tokens, renderedCount: rendered.input.text.tokens.dim(-1),
            carriesMoreThanTokens: carries, echoedPrefix: echoedPrefix, endsWithThinking: answer == nil, prefixAnswer: String(answer ?? ""),
            media: .of(request.messages, carriesMoreThanTokens: carries, tokens: tokens, imageToken: snapshotsCarryMedia ? modelFacts.imageToken : nil),
            specialClosers: specialClosers)
    }

    func checkImages(_ request: inout GenerationRequest, container: ModelContainer) async throws(BasaltError) -> [String: CIImage] {
        guard let messages = request.messages, messages.contains(where: { !$0.images.isEmpty }) else { return [:] }
        let allImages = messages.flatMap(\.images)
        try ImageInput.checkLimits(allImages)
        let (name, takesImages, takesBudget) = await container.perform {
            ($0.configuration.name, $0.model is any VLMModel, $0.processor is Gemma4Processor || $0.processor is Gemma4UnifiedProcessor)
        }
        let model = ModelCache.canonicalRepoId(from: modelFacts.description.isEmpty ? name : modelFacts.description)
        guard takesImages else { throw .invalidRequestStructure(details: "\(model) does not take images") }
        let resolved = try ImageTokenBudget.resolve(
            request, serveDefault: configuration.imageTokenBudget, takesBudget: takesBudget, model: model)
        request.imageTokenBudget = resolved
        if takesBudget, let wiredLimit = wiredLimitBytes {
            request.imageTokenBudget = try fittedGemma4VisionBudget(
                resolved, wiredLimit: wiredLimit, imageCount: allImages.count)
        }
        return try Self.decodedImages(messages)
    }

    func checkedConstraint(
        _ request: GenerationRequest, _ settings: GenerationPlan.Settings, _ prompt: PromptInput, container: ModelContainer
    ) async throws -> OutputConstraint? {
        let constraint = try await outputConstraint(
            for: request,
            allowsFastForward: prompt.prefixAnswer.isEmpty && GenerationPlan.plainPrompt(request, settings, carriesMoreThanTokens: prompt.carriesMoreThanTokens))
        guard let constraint, !prompt.prefixAnswer.isEmpty else { return constraint }
        let prefixAnswer = prompt.prefixAnswer
        let ids = await container.perform { $0.tokenizer.encode(text: prefixAnswer, addSpecialTokens: false) }
        guard constraint.session.accepts(ids) else {
            throw BasaltError.invalidRequestStructure(details: "the assistant prefill is not a valid start of the requested JSON output")
        }
        return constraint
    }
}

extension MLXInferenceEngine {
    func claimCache(
        _ namespace: String?, baseNamespace: String? = nil, plan: GenerationPlan, tokens: [Int], mediaEnd: Int
    ) throws -> CacheClaim {
        var lease = leaseIfValid(namespace: namespace, plan: plan, tokens: tokens, mediaEnd: mediaEnd)
        let (sharedHit, sharedCapture, effectiveLeased) = resolveSharedAClaim(
            baseNamespace: baseNamespace, plan: plan, tokens: tokens, mediaEnd: mediaEnd, exactLease: &lease)
        let storedPrefix = resolveMTPPrefix(namespace: namespace, plan: plan, tokens: tokens, leasedCount: effectiveLeased, exactLease: &lease)
        let activeReused = sharedHit?.reusedTokens ?? lease?.reusedTokens ?? 0
        let rawFork = (mediaEnd > 0 || sharedHit != nil) ? nil : namespace.map { promptCaches.storedPrefix(of: tokens, in: $0) }
        let fork: Int? = if let rawFork, modelIsHybrid == true {
            (rawFork - activeReused >= HybridPrefixSnapshot.minForkTokens) ? rawFork : nil
        } else {
            rawFork
        }
        if Self.clearsBeforePrefill(newTokens: tokens.count - activeReused) { clearForLongPrefill(tokens.count) }
        try faults.check(.anchorOffsets)
        let reuse: (cache: PromptCache, reusedTokens: Int)? = switch lease {
        case let held?: (held.cache, held.reusedTokens)
        case nil: nil
        }
        return CacheClaim(
            leaseID: hold(lease), reuse: reuse, mtpPrefix: storedPrefix, fork: fork,
            sharedAHit: sharedHit, sharedACapture: sharedCapture)
    }

    private func leaseIfValid(namespace: String?, plan: GenerationPlan, tokens: [Int], mediaEnd: Int) -> PromptCacheLease? {
        guard let namespace,
              let held = promptCaches.lease(namespace, for: tokens, pagedBlockTokens: plan.drafts ? nil : pagedKVBlockTokens)
        else { return nil }
        guard held.reusedTokens >= mediaEnd else {
            promptCaches.revokeHit()
            return nil
        }
        return held
    }

    private func resolveMTPPrefix(
        namespace: String?, plan: GenerationPlan, tokens: [Int], leasedCount: Int, exactLease: inout PromptCacheLease?
    ) -> MTPPrefix? {
        guard plan.drafts, modelFacts.mtpDrafterKeepsState, let namespace else { return nil }
        let prefix = Array(tokens.prefix(leasedCount))
        let stored = mtpPrefixes.last { $0.namespace == namespace && $0.tokens == prefix }?.prefix
        if leasedCount > 0, stored == nil, exactLease != nil {
            exactLease = nil
            promptCaches.revokeHit()
        }
        return stored
    }

    private func resolveSharedAClaim(
        baseNamespace: String?, plan: GenerationPlan, tokens: [Int], mediaEnd: Int, exactLease: inout PromptCacheLease?
    ) -> (SharedAPrefillHit?, SharedAPrefillCapture?, Int) {
        let exactReused = exactLease?.reusedTokens ?? 0
        if configuration.peftKVCoDesign.sharedALoRAKV,
           let served = activeServedAdapter,
           case .exactSharedA(_, let nonKVMatches) = served.sharedALoRA?.compatibility,
           !nonKVMatches && !configuration.peftKVCoDesign.sharedALoRAApprox {
            promptCaches.recordSharedAMismatch()
        }
        guard plan.usesSharedAKV, let baseNamespace, let bundle = activeServedAdapter?.sharedALoRA, mediaEnd == 0 else {
            return (nil, nil, exactReused)
        }
        if let hit = promptCaches.leaseSharedAPrefix(
            baseNamespace: baseNamespace, fingerprint: bundle.basis.sharedAFingerprint,
            tenantID: modelFacts.adapter ?? "", for: tokens),
           hit.reusedTokens > exactReused {
            if exactLease != nil {
                exactLease = nil
                promptCaches.revokeHit()
            }
            let payload = SharedAPrefillHit(
                reusedTokens: hit.reusedTokens, layers: hit.layers, tenant: bundle.tenant, hints: modelFacts.coDesignHints)
            return (payload, nil, hit.reusedTokens)
        }
        let capture = exactReused < max(0, tokens.count - 1)
            ? SharedAPrefillCapture(
                baseNamespace: baseNamespace, tenantID: modelFacts.adapter ?? "__base__",
                basis: bundle.basis, hints: modelFacts.coDesignHints)
            : nil
        return (nil, capture, exactReused)
    }
}

extension MLXInferenceEngine {
    static func clearsBeforePrefill(newTokens: Int) -> Bool {
        newTokens >= MemoryDirective.longContextTokens
    }

    func clearForLongPrefill(_ promptTokens: Int) {
        let sampled = currentWorkingSetAndActive()
        let relaxedHeadroom = appliedMemoryDirective < .tight
            && (sampled.workingSet.rawValue - sampled.activeMemory.rawValue) >= Int64(2 << 30)
        if promptTokens > 0, relaxedHeadroom { return }
        let dropped = promptCaches.makeRoom(promptCaches.byteBudget)
        Memory.clearCache()
        logger.info("Long prefill of \(promptTokens) tokens: dropped \(dropped.rawValue >> 20) MB of unpinned prompt cache and the MLX buffer cache for prefill scratch (#741)")
    }

    func fittedGemma4VisionBudget(
        _ resolved: Int?, wiredLimit: Int, imageCount: Int
    ) throws(BasaltError) -> Int? {
        let requested = resolved ?? ImageTokenBudget.defaultBudget
        let needed = ImageTokenBudget.estimatedScratchBytes(forBudget: requested, imageCount: imageCount)
        var headroom = Int64(wiredLimit) - Int64(Memory.activeMemory)
        if headroom < needed, Memory.cacheMemory > 0 || promptCaches.byteCount > 0 {
            clearForLongPrefill(0)
            headroom = Int64(wiredLimit) - Int64(Memory.activeMemory)
        }
        let fitted = try ImageTokenBudget.fit(resolved, headroomBytes: headroom, imageCount: imageCount)
        if let fitted, fitted < requested {
            logger.warn("Gemma 4 vision headroom under wired cap (\(headroom >> 20) MB free) is below \(needed >> 20) MB for \(requested) soft tokens; capping to \(fitted) (#1014)")
        }
        return fitted
    }
}

extension MLXInferenceEngine {
    static func shaped(
        _ components: GenerationComponents, _ constraint: OutputConstraint?, _ policy: ReasoningPolicy, _ prompt: PromptInput,
        shaping: (@Sendable () -> EntropyDynamicTemperature)?, exclusion: (@Sendable () -> ExcludeTopChoices)?
    ) -> GenerationComponents {
        let masked = constraining(
            components, with: constraint,
            phase: constraintPhase(
                thinkingDisabled: policy == .disabled, endsInsideThinking: prompt.endsWithThinking, prefillAnswered: !prompt.prefixAnswer.isEmpty))
        let excluded = exclusion.map { masked.appendingBasaltProcessor($0) } ?? masked
        return shaping.map { excluded.appendingBasaltProcessor($0) } ?? excluded
    }

    func route(
        _ options: inout LaunchOptions, _ plan: GenerationPlan, jumpForward: Bool, mtpPrefix: MTPPrefix?, container: ModelContainer, epoch: ModelEpoch
    ) async throws {
        let expertRouting = (plan.speculativeLookup || jumpForward) ? await routesExperts(container, epoch: epoch) : true
        options.batch = plan.batchable ? await batchedDecoder(container, epoch: epoch) : nil
        guard epoch == modelEpoch, self.container === container else {
            throw BasaltError.inferenceError("the model changed while the request was prepared; retry")
        }
        let wscArchive = wscRuntime.archive
        options.lookup = LookupOptions(
            speculative: plan.speculativeLookup,
            recycling: configuration.speculativeRecycling,
            jumpForward: jumpForward,
            routesExperts: expertRouting,
            wscArchive: wscArchive,
            warmsWSCTier1OnCommit: wscArchive != nil)
        (options.kvZones, options.kvHeadMask, options.questTopK, options.kvPrecision) = (plan.kvZones, plan.kvHeadMask, plan.questTopK, plan.kvPrecision)
        (options.attentionBackend, options.mobaTopK, options.nsaWindow) = (plan.attentionBackend, plan.mobaTopK, plan.nsaWindow)
        (options.kEqVRow, options.gaugeRoPE, options.gaugeRoPECodecs, options.tucker3dCodecs) = (
            plan.kEqVRow, modelFacts.gaugeRoPE, modelFacts.gaugeRoPECodecs, modelFacts.tucker3dCodecs)
        (options.mtp, options.mtpBlockSize, options.mtpPrefix) = (plan.drafts, configuration.mtpBlockSize, mtpPrefix)
        (options.pacer, options.prefillScratch, options.fusedPrefillD512Plan) = (
            prefillPacer, modelFacts.prefillScratch, modelFacts.fusedPrefillD512Plan
        )
        options.diffusion = configuration.dllm ? BlockDiffusionConfig.live() : nil
        options.ringShards = plan.ringShards
        options.coDesignHints = modelFacts.coDesignHints
        options.servedAdapterWeights = activeServedAdapter?.weights
        if plan.usesPatchKV {
            options.patchResiduals = try await calibratedPatchResiduals(plan: plan, tokens: options.promptTokens, container: container, epoch: epoch)
        }
    }

    private func calibratedPatchResiduals(
        plan: GenerationPlan, tokens: [Int], container: ModelContainer, epoch: ModelEpoch
    ) async throws -> [Int: PatchKVLowRankResidual] {
        guard epoch == modelEpoch, self.container === container,
              let patchConfig = configuration.peftKVCoDesign.patchKV, tokens.count >= 2 else { return [:] }
        let expectedFence = modelFacts.cacheFence
        let expectedAdapter = modelFacts.adapter
        let cacheKey = "kv:\(plan.kvPrecision?.description ?? "dense")|z:\(plan.kvZones != nil)|a:\(expectedAdapter ?? "")"
        if let existing = modelFacts.patchKVResiduals[cacheKey] { return existing }
        let hints = modelFacts.coDesignHints
        let bits = modelFacts.capabilities.kvBits(plan.kvPrecision) ?? 4
        let computed = try await container.performEvaluating(nonSendable: ()) { context, _ in
            try PatchKVEngine.calibrateCompressedKVPatch(
                model: context.model, hints: hints, tokens: tokens, kvBits: bits, config: patchConfig)
        }
        if !computed.isEmpty,
           self.container === container, modelEpoch == epoch,
           modelFacts.cacheFence == expectedFence, modelFacts.adapter == expectedAdapter, !modelModified {
            record(.learned(epoch) { $0.patchKVResiduals[cacheKey] = computed })
        }
        return computed
    }

    func launching(_ input: LMInput, _ prompt: CachedPrompt, options: LaunchOptions, container: ModelContainer) async throws -> GenerationLaunch {
        try faults.check(.launch)
        if let warning = modelFacts.ropeStatus.contextOverflowWarning(
            promptTokens: input.text.tokens.dim(-1),
            maxTokens: options.params.maxTokens ?? 0
        ) {
            logger.warn(warning)
        }
        return try await container.performEvaluating(nonSendable: (input, prompt)) { context, values in
            var launch = try Self.launch(input: values.0, prompt: values.1, options: options, context: context)
            launch.reasoningConfig = context.configuration.reasoningConfig
            return launch
        }
    }

    var planSettings: GenerationPlan.Settings {
        let kvPrec = (effectiveKVPrecision?.isKVarN == true && !questApplies) ? nil : effectiveKVPrecision
        let bundle = activeServedAdapter?.sharedALoRA
        return GenerationPlan.Settings(
            kvPrecision: kvPrec, kvZones: configuration.kvZones, attendsThroughZones: modelAttendsThroughZones, prefillsInChunks: modelPrefillsInChunks,
            evictsThroughUpdate: modelFacts.evictsThroughUpdate, kvHeadMask: kvHeadMask, questTopK: questApplies ? configuration.questTopK : nil,
            attentionBackend: questApplies ? configuration.attentionBackend : .standard, mobaTopK: configuration.mobaTopK,
            nsaWindow: configuration.nsaWindow,
            speculativeLookup: configuration.speculativeLookup,
            capabilities: modelFacts.capabilities, adapter: adapterNamespace,
            sharedALoRAKV: configuration.peftKVCoDesign.sharedALoRAKV,
            sharedALoRAApprox: configuration.peftKVCoDesign.sharedALoRAApprox,
            sharedAFingerprint: bundle?.compatibility.fingerprint,
            sharedANonKVMatchesBase: bundle?.compatibility.isCompatibleWithExactMode ?? false,
            patchKV: configuration.peftKVCoDesign.patchKV,
            adapterUsesCoDesignRuntime: activeServedAdapter?.usesCoDesignRuntime == true,
            polarRotated: modelFacts.polarRotated,
            kEqVRow: sharedKVRowLayout, ringShards: ringShards, ringDistributed: modelFacts.ringDistributed,
            reasoningEffortSteering: modelFacts.reasoningEffortSteering,
            defaultReasoningEffort: configuration.reasoningEffort,
            ropeLabel: modelFacts.ropeStatus.ropeLabel,
            usesTucker3DKV: !modelFacts.tucker3dCodecs.isEmpty)
    }

    func checkedSampling(_ request: GenerationRequest) async throws(BasaltError) -> (
        GenerateParameters, GenerationComponents, shaping: (@Sendable () -> EntropyDynamicTemperature)?,
        exclusion: (@Sendable () -> ExcludeTopChoices)?, confidenceProbe: ConfidenceProbe?
    ) {
        if request.usesExperimentalSamplers, !configuration.experimentalSamplers {
            throw .invalidRequestStructure(
                details: "dry_* and xtc_* are experimental (DRY can turn a detectable loop into one with corrupted facts on low-bit models); start the server with --experimental-samplers to use them")
        }
        let (params, sampled, shaping, exclusion) = sampling(for: request, breakers: await sequenceBreakerIds(for: request))
        let components = await ocrNoRepeat(for: request).map { sampled.appendingBasaltProcessor($0) } ?? sampled
        let (probed, confidenceProbe) = attachConfidenceProbe(to: components, for: request)
        let fused = await attachingWSCFusion(to: probed)
        return (params, fused, shaping, exclusion, confidenceProbe)
    }

    func boundary(_ namespace: String?, _ prompt: PromptInput, _ rendered: RenderedPrompt, container: ModelContainer, epoch: ModelEpoch) async throws -> Int {
        try faults.check(.snapshotBoundary)
        guard namespace != nil else { return prompt.tokens.count - 1 }
        return await snapshotBoundary(prompt.renderedCount, container: container, epoch: epoch, template: rendered.template, policy: rendered.policy, rendered.makeInput)
    }

    func relayStream(
        _ launch: GenerationLaunch, _ request: GenerationRequest, _ prompt: PromptInput, _ constraint: OutputConstraint?, _ plan: GenerationPlan,
        route: RelayRoute
    ) -> AsyncStream<StreamChunk> {
        let relay = GenerationRelay(GenerationRelay.Setup(
            request: request.withoutAudioSamples, promptTokens: prompt.tokens.count, reusedTokens: launch.reusedTokens.rawValue, alarm: route.alarm,
            controlTokens: controlTokens.tokens, startsThinking: route.startsThinking,
            scansToolCallText: profile.writesToolCallsAsText && request.tools?.isEmpty == false,
            textToolCallStyle: request.tools?.isEmpty == false ? profile.textToolCallStyle : .none,
            stopStrings: profile.stopStrings,
            echoedPrefix: prompt.echoedPrefix, forcedTool: constraint?.toolName, prefixAnswer: prompt.prefixAnswer,
            guardsRepetition: constraint == nil, draftSource: plan.draftSource, confidenceProbe: route.confidenceProbe,
            onyxReasoning: launch.onyxReasoning, budgetClosing: Self.budgetClosing(request, profile: profile, reasoning: launch.reasoningConfig),
            specialClosers: prompt.specialClosers, closesThinking: route.closesThinking, ringFailure: launch.ringFailure))
        let inputs = RelayInputs(
            stream: launch.stream, task: launch.task, prefillSeconds: launch.prefillSeconds,
            promptTokens: prompt.tokens, namespace: route.namespace, leaseID: route.leaseID, epoch: route.epoch, constraint: constraint,
            container: route.container, faults: faults)
        return AsyncStream<StreamChunk> { continuation in
            let task = Task { @concurrent in
                await self.relay(relay, inputs, into: continuation)
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
