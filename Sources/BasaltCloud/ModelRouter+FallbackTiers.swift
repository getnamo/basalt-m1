import Foundation
import BasaltCore

extension ModelRouter {
    static func isFallbackEligible(_ request: GenerationRequest) -> Bool {
        (request.tools?.isEmpty ?? true)
            && request.responseFormat == nil
            && request.messages?.contains(where: \.carriesMedia) != true
            && (ChatMessageInput.splittingPrefill(request.messages ?? [])?.prefill.isEmpty ?? true)
    }

    static func keepingMedia(_ request: GenerationRequest, on location: ModelLocation, localFallback: String?) throws(BasaltError) -> ModelLocation {
        guard case .cloud = location, request.messages?.contains(where: \.carriesMedia) == true else { return location }
        guard let localFallback else {
            throw .invalidRequestStructure(
                details: "a request with images or audio is served only by a local model; cloud models get text alone, so name a local model")
        }
        return .local(path: localFallback)
    }

    func openRouterSyncClient() -> OpenRouterClient? {
        if let tier = state.fallback.tiers.first(where: { OpenRouterClient.isOpenRouter($0.baseURL) }) {
            return tier.client
        }
        return cloudClient
    }

    private static func isCancellation(_ error: any Error) -> Bool {
        Task.isCancelled || error is CancellationError || (error as? URLError)?.code == .cancelled
    }

    private func tierEstimatedCost(
        _ tier: FallbackTier,
        request: GenerationRequest,
        exhausted: Bool,
        remaining: Double?
    ) -> Double? {
        if tier.isFree { return 0 }
        guard !exhausted else { return nil }
        let promptTokens = Self.estimatedPromptTokens(request)
        let completionTokens = request.clientTokenLimit ?? 1_024
        let cost = estimateCost(model: tier.model, promptTokens: promptTokens, completionTokens: completionTokens)
        if let remaining, cost > remaining { return nil }
        return cost
    }

    private func reservePaidTier(_ tier: FallbackTier, request: GenerationRequest, context: RoutingContext) async -> (allowed: Bool, token: UUID?) {
        if tier.isFree { return (true, nil) }
        guard let costTracker else { return (true, nil) }
        let exhausted = await costTracker.isExhausted(scopes: context.budgetScopes)
        let remaining = await costTracker.remaining(scopes: context.budgetScopes)
        guard let cost = tierEstimatedCost(tier, request: request, exhausted: exhausted, remaining: remaining) else {
            return (false, nil)
        }
        guard let token = await costTracker.reserve(estimatedCost: cost, scopes: context.budgetScopes) else {
            return (false, nil)
        }
        return (true, token)
    }

    func assessFallbackTiers(_ request: GenerationRequest, localModel: String) async -> CloudAssessment? {
        guard Self.isFallbackEligible(request) else { return nil }
        let context = RoutingContext(request)
        let completionTokens = request.clientTokenLimit ?? 1_024
        for tier in state.fallback.orderedTiers(sessionId: context.sessionId) {
            let exhausted = if let costTracker { await costTracker.isExhausted(scopes: context.budgetScopes) } else { false }
            let remaining = await costTracker?.remaining(scopes: context.budgetScopes)
            guard let estimatedCost = tierEstimatedCost(tier, request: request, exhausted: exhausted, remaining: remaining) else {
                continue
            }
            let tierRemaining: Double? = tier.isFree ? nil : remaining
            guard await isTierHealthy(tier) else { continue }
            let choice = state.cost?.stickyTier(request, sessionId: context.sessionId, localModel: localModel, at: Date())
            return CloudAssessment(
                capabilityGap: choice?.capabilityGap ?? 0,
                estimatedCost: estimatedCost,
                remainingBudget: tierRemaining,
                latencySeconds: Double(completionTokens) / Self.assumedCloudTokensPerSecond
            )
        }
        return nil
    }
}

extension ModelRouter {
    func generateFromFallbackTiers(_ request: GenerationRequest) async throws -> GenerationResponse {
        let context = RoutingContext(request)
        var lastError: Error?
        for tier in state.fallback.orderedTiers(sessionId: context.sessionId) {
            guard await isTierHealthy(tier) else {
                if Task.isCancelled { throw CancellationError() }
                continue
            }
            let claim = await reservePaidTier(tier, request: request, context: context)
            guard claim.allowed else { continue }
            do {
                defer {
                    if let token = claim.token {
                        await withTaskCancellationShield { await costTracker?.release(reservation: token) }
                    }
                }
                let (response, reportedCost) = try await routeToCloudWithCost(client: tier.client, model: tier.model, request: request)
                state = .reduce(state, .fallback(.sessionBound(sessionId: context.sessionId, tierId: tier.id)))
                if !tier.isFree {
                    await recordCloudCost(model: tier.model, response: response, context: context, reportedCost: reportedCost)
                }
                return response
            } catch {
                if Self.isCancellation(error) { throw error }
                lastError = error
                let instant = state.fallback.probeConfig.now()
                state = .reduce(state, .fallback(.failed(id: tier.id, at: instant)))
            }
        }
        throw lastError ?? BasaltError.modelInferenceError(details: "All fallback tiers unavailable")
    }

    func generateStreamFromFallbackTiers(_ request: GenerationRequest) async throws -> AsyncThrowingStream<StreamChunk, Error> {
        let context = RoutingContext(request)
        var lastError: Error?
        for tier in state.fallback.orderedTiers(sessionId: context.sessionId) {
            guard await isTierHealthy(tier) else {
                if Task.isCancelled { throw CancellationError() }
                continue
            }
            let claim = await reservePaidTier(tier, request: request, context: context)
            guard claim.allowed else { continue }
            do {
                let startTime = ContinuousClock.now
                let source = try await tier.client.chatStream(request: Self.chatRequest(request, model: tier.model, stream: true))
                state = .reduce(state, .fallback(.sessionBound(sessionId: context.sessionId, tierId: tier.id)))
                let isFree = tier.isFree
                let model = tier.model
                let tracker = costTracker
                let token = claim.token
                return Self.relayCloudStream(source, startTime: startTime, onUsageWithCost: { [weak self] metadata, cost in
                    if !isFree {
                        await self?.recordCloudCost(model: model, response: metadata, context: context, reportedCost: cost)
                    }
                    if let token { await tracker?.release(reservation: token) }
                }, onFinish: {
                    if let token { await tracker?.release(reservation: token) }
                })
            } catch {
                if let token = claim.token { await costTracker?.release(reservation: token) }
                if Self.isCancellation(error) { throw error }
                lastError = error
                let instant = state.fallback.probeConfig.now()
                state = .reduce(state, .fallback(.failed(id: tier.id, at: instant)))
            }
        }
        throw lastError ?? BasaltError.modelInferenceError(details: "All fallback tiers unavailable")
    }

    func isTierHealthy(_ tier: FallbackTier) async -> Bool {
        let clock = state.fallback.probeConfig.now
        let timeout = state.fallback.probeConfig.timeout
        switch state.fallback.verdict(for: tier.id, at: clock()) {
        case .healthy:
            return true
        case .unhealthy:
            return false
        case .needsProbe:
            state = .reduce(state, .fallback(.probeStarted(tier.id)))
            let generation = state.fallback.probesStarted[tier.id] ?? 1
            let healthy = await Self.probeTierModels(tier, timeout: timeout)
            if Task.isCancelled { return false }
            let instant = clock()
            state = .reduce(state, .fallback(.probed(id: tier.id, generation: generation, healthy: healthy, at: instant)))
            return state.fallback.verdict(for: tier.id, at: instant) == .healthy
        }
    }

    private static func probeTierModels(_ tier: FallbackTier, timeout: Duration) async -> Bool {
        guard let models = try? await tier.client.probeModelIDs(timeout: timeout) else { return false }
        return models.contains(tier.model)
    }
}
