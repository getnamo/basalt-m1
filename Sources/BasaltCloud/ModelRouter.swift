import Foundation
import BasaltCore

public actor ModelRouter: Sendable {
    let localOrchestrator: any ModelOrchestrating
    let cloudClient: OpenRouterClient?
    private let strategy: RoutingStrategy
    private let mockAvailableRAM: Int64?
    let costTracker: CostTracker?
    private let localFallbackModel: String?
    private let fallbackCloudModel: String?
    private let cascade: CascadeExecutionMode?
    var state: RouterState

    public struct Options: Sendable {
        let strategy: RoutingStrategy
        let mockAvailableRAM: Int64?
        let costRouting: CostRouting?
        let costTracker: CostTracker?
        let localFallbackModel: String?
        let fallbackCloudModel: String?
        var cascade: CascadeExecutionMode?
        var fallbackTiers: [FallbackTier] = []
        var probeConfig = FallbackTierProbeConfig()

        public init(
            strategy: RoutingStrategy = .auto, mockAvailableRAM: Int64? = nil, costRouting: CostRouting? = nil,
            costTracker: CostTracker? = nil, localFallbackModel: String? = nil, fallbackCloudModel: String? = nil
        ) {
            self.strategy = strategy
            self.mockAvailableRAM = mockAvailableRAM
            self.costRouting = costRouting
            self.costTracker = costTracker
            self.localFallbackModel = localFallbackModel
            self.fallbackCloudModel = fallbackCloudModel
        }

        public func withCascade(_ cascade: CascadeExecutionMode?) -> Options {
            var copy = self
            copy.cascade = cascade
            return copy
        }
    }

    public init(localOrchestrator: any ModelOrchestrating, cloudClient: OpenRouterClient?, options: Options = Options()) {
        self.localOrchestrator = localOrchestrator
        self.cloudClient = cloudClient
        self.strategy = options.strategy
        self.mockAvailableRAM = options.mockAvailableRAM
        self.costTracker = options.costTracker
        self.localFallbackModel = options.localFallbackModel
        self.fallbackCloudModel = options.fallbackCloudModel
        self.cascade = options.cascade
        self.state = RouterState(
            cost: options.costRouting.map { routing in
                CostRoutingState(
                    routing: routing,
                    outcomeBias: routing.outcomeBiasURL.map(RoutingOutcomeBias.load(from:)) ?? RoutingOutcomeBias()
                )
            },
            fallback: FallbackTierState(tiers: options.fallbackTiers, probeConfig: options.probeConfig)
        )
    }

    public func syncCloudModels() async throws {
        guard let client = openRouterSyncClient() else { return }
        try await syncCloudModels { try await client.getModels() }
    }

    func syncCloudModels(fetch: @Sendable () async throws -> [OpenRouterClient.OpenRouterModel]) async throws {
        state = .reduce(state, .syncStarted)
        let generation = state.syncsStarted
        let fetchedModels = try await fetch()
        state = .reduce(state, .synced(generation, fetchedModels))
        log(state.syncApplied == generation
            ? "Synced \(fetchedModels.count) models from OpenRouter"
            : "Dropped model sync \(generation): sync \(state.syncApplied) is newer")
    }

    public func route(
        request: GenerationRequest, preferredModel: String?, context: RoutingContext = .init()
    ) async throws -> GenerationResponse {
        try await dispatch(request, preferredModel: preferredModel, context: context) { path in
            if let cascade = self.cascade, CascadeExecutionMode.isEligible(request) {
                return try await self.executeCascade(request: request, localPath: path, cascade: cascade, context: context)
            }
            return try await self.localOrchestrator.generate(request: request, modelId: path)
        } cloud: { client, model in
            try await self.routeToCloudReserved(client: client, model: model, request: request, context: context)
        }
    }

    public func routeStream(
        request: GenerationRequest, preferredModel: String?, context: RoutingContext = .init()
    ) async throws -> AsyncThrowingStream<StreamChunk, Error> {
        try await dispatch(request, preferredModel: preferredModel, context: context) { path in
            if let cascade = self.cascade, CascadeExecutionMode.isEligible(request) {
                return self.executeCascadeStream(request: request, localPath: path, cascade: cascade, context: context)
            }
            return try await self.routeToLocalStream(path: path, request: request)
        } cloud: { client, model in
            try await self.routeToCloudStream(client: client, model: model, request: request, context: context)
        }
    }

    func resolveModel(_ preferredModel: String?, request: GenerationRequest, context: RoutingContext) -> String {
        let modelId = preferredModel ?? "auto"
        guard modelId == "auto", let cost = state.cost else { return modelId }
        let tier = cost.autoTier(for: request, sessionId: context.sessionId, at: Date())
        state = .reduce(state, .tierChosen(tier, sessionId: context.sessionId, request: request))
        return cost.routing.policy.model(for: tier)
    }

    public func recordLocalOutcome(_ request: GenerationRequest, response: GenerationResponse, localModel: String) {
        if state.cost != nil {
            state = .reduce(state, .tierChosen(.weak, sessionId: request.sessionId, request: request))
        }
        let before = state.cost?.outcomeBias
        state = .reduce(state, .outcome(request, response, localModel: localModel, at: Date()))
        guard let cost = state.cost, cost.outcomeBias != before, let url = cost.routing.outcomeBiasURL else { return }
        do {
            try cost.outcomeBias.save(to: url)
        } catch {
            log("Saving the routing outcome bias to \(url.path) failed: \(error)")
        }
    }

    func sessionTier(for sessionId: String) -> StickyRoutingPolicy.Tier? {
        state.cost?.sessionTier(for: sessionId)
    }

    public var routingBias: [String: [String: Double]]? {
        state.cost?.outcomeBias.snapshot(at: Date())
    }

    public func registerLocalModel(id: String, estimatedRAM: Int64) {
        state = .reduce(state, .localRegistered(id: id, estimatedRAM: estimatedRAM))
    }

    public func makeRoutingDecision(modelId: String) async throws -> ModelLocation {
        let route = try state.catalog.route(modelId, strategy: strategy, cloudConfigured: cloudClient != nil) {
            mockAvailableRAM ?? SystemProfiler.availableSystemMemory()
        }
        switch route {
        case .local(let path):
            return .local(path: path)
        case .cloud(let models):
            return .cloud(provider: .openrouter, models: models)
        case .cloudForLowRAM(let models):
            log("⚠️ Insufficient RAM for local model, falling back to cloud")
            return .cloud(provider: .openrouter, models: models)
        }
    }

    public func knowsPrice(of model: String) -> Bool {
        state.catalog.estimateCost(model: model, promptTokens: 1_000_000, completionTokens: 0) > 0
    }

    public func estimateCost(model: String, promptTokens: Int, completionTokens: Int) -> Double {
        state.catalog.estimateCost(model: model, promptTokens: promptTokens, completionTokens: completionTokens)
    }

    private func dispatch<Output>(
        _ request: GenerationRequest, preferredModel: String?, context: RoutingContext,
        local: (String) async throws -> Output,
        cloud: (OpenRouterClient, String) async throws -> Output
    ) async throws -> Output {
        let modelId = resolveModel(preferredModel, request: request, context: context)
        switch try await Self.keepingMedia(request, on: makeRoutingDecision(modelId: modelId), localFallback: localFallbackModel) {
        case .local(let path):
            return try await local(path)
        case .cloud(_, let cloudModels):
            return try await callCloudChain(cloudModels, context: context, local: local, cloud: cloud)
        }
    }

    func callCloudChain<Output>(
        _ cloudModels: [String], context: RoutingContext,
        localFallback: String? = nil,
        local: (String) async throws -> Output,
        cloud: (OpenRouterClient, String) async throws -> Output
    ) async throws -> Output {
        let client = try requireCloudClient()
        if let fallback = try await localFallbackIfBudgetExhausted(context, override: localFallback) {
            return try await local(fallback)
        }
        var lastError: Error?
        for model in cloudModels {
            do {
                return try await cloud(client, model)
            } catch {
                if Task.isCancelled || error is CancellationError || (error as? URLError)?.code == .cancelled {
                    throw error
                }
                lastError = error
                log("Cloud model \(model) failed, trying the next in the chain: \(error)")
            }
        }
        if let fallback = localFallback ?? localFallbackModel {
            return try await local(fallback)
        }
        throw lastError ?? BasaltError.modelInferenceError(details: "Empty cloud fallback chain")
    }

    private func log(_ message: String) {
        fputs("[ModelRouter] \(message)\n", stderr)
    }
}

extension ModelRouter {
    private func requireCloudClient() throws(BasaltError) -> OpenRouterClient {
        guard let client = cloudClient else {
            throw .invalidRequestStructure(details: "Cloud models not configured. Set OPENROUTER_API_KEY")
        }
        return client
    }

    private func localFallbackIfBudgetExhausted(_ context: RoutingContext, override: String? = nil) async throws(BasaltError) -> String? {
        guard let costTracker, await costTracker.isExhausted(scopes: context.budgetScopes) else { return nil }
        guard let fallback = override ?? localFallbackModel else {
            throw .invalidRequestStructure(details: "Cloud budget exhausted and no local fallback model is configured")
        }
        log("Cloud budget exhausted, serving locally with \(fallback)")
        return fallback
    }

    func recordCloudCost(
        model: String, response: GenerationResponse, context: RoutingContext, reportedCost: Double? = nil
    ) async {
        guard let costTracker else { return }
        let cost: Double
        if let reported = reportedCost, reported.isFinite, reported >= 0 {
            cost = reported
        } else {
            cost = state.catalog.estimateCost(model: model, promptTokens: response.promptTokens, completionTokens: response.completionTokens)
        }
        do {
            try await costTracker.recordUsage(model: model, cost: cost, scopes: context.budgetScopes)
        } catch {
            log("Recording cloud cost for \(model) failed: \(error)")
        }
    }

    func routeCloudChain(
        modelId: String, request: GenerationRequest, context: RoutingContext, localFallback: String?
    ) async throws -> GenerationResponse {
        try await callCloudChain(ModelCatalog.cloudModels(for: modelId), context: context, localFallback: localFallback) { path in
            try await self.localOrchestrator.generate(request: request, modelId: path)
        } cloud: { client, model in
            try await self.routeToCloudReserved(client: client, model: model, request: request, context: context)
        }
    }

    func routeCloudChainStream(
        modelId: String, request: GenerationRequest, context: RoutingContext, localFallback: String?
    ) async throws -> AsyncThrowingStream<StreamChunk, Error> {
        try await callCloudChain(ModelCatalog.cloudModels(for: modelId), context: context, localFallback: localFallback) { path in
            try await self.routeToLocalStream(path: path, request: request)
        } cloud: { client, model in
            try await self.routeToCloudStream(client: client, model: model, request: request, context: context)
        }
    }

    private func routeToLocalStream(path: String, request: GenerationRequest) async throws -> AsyncThrowingStream<StreamChunk, Error> {
        let local = try await localOrchestrator.generateStream(request: request, modelId: path)
        return AsyncThrowingStream { continuation in
            let task = Task {
                for await chunk in local { continuation.yield(chunk) }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    func routeToCloudWithCost(
        client: OpenRouterClient, model: String, request: GenerationRequest
    ) async throws -> (GenerationResponse, Double?) {
        let startTime = ContinuousClock.now
        let chatResponse = try await client.chat(request: Self.chatRequest(request, model: model, stream: false))
        let elapsed = startTime.duration(to: ContinuousClock.now)
        guard let choice = chatResponse.choices.first else {
            throw BasaltError.modelInferenceError(details: "No response from cloud model")
        }
        let reply = GenerationResponse.cloudReply(
            text: choice.message.content ?? "",
            promptTokens: chatResponse.usage?.promptTokens ?? 0,
            completionTokens: chatResponse.usage?.completionTokens ?? 0,
            finishReason: choice.finishReason,
            elapsed: elapsed
        )
        return (reply, chatResponse.usage?.cost)
    }

    private func reserveCloudBudget(
        model: String, request: GenerationRequest, context: RoutingContext
    ) async throws(BasaltError) -> UUID? {
        guard let costTracker else { return nil }
        let estimated = estimateCost(
            model: model,
            promptTokens: Self.estimatedPromptTokens(request),
            completionTokens: request.clientTokenLimit ?? 1_024
        )
        guard let token = await costTracker.reserve(estimatedCost: estimated, scopes: context.budgetScopes) else {
            throw .invalidRequestStructure(details: "Cloud budget exhausted for \(model)")
        }
        return token
    }

    private func routeToCloudReserved(
        client: OpenRouterClient, model: String, request: GenerationRequest, context: RoutingContext
    ) async throws -> GenerationResponse {
        let reservation = try await reserveCloudBudget(model: model, request: request, context: context)
        defer {
            if let reservation {
                await withTaskCancellationShield { await costTracker?.release(reservation: reservation) }
            }
        }
        let (response, reportedCost) = try await routeToCloudWithCost(client: client, model: model, request: request)
        await recordCloudCost(model: model, response: response, context: context, reportedCost: reportedCost)
        return response
    }

    private func routeToCloudStream(
        client: OpenRouterClient, model: String, request: GenerationRequest, context: RoutingContext
    ) async throws -> AsyncThrowingStream<StreamChunk, Error> {
        let reservation = try await reserveCloudBudget(model: model, request: request, context: context)
        let startTime = ContinuousClock.now
        let sourceStream: AsyncThrowingStream<OpenRouterClient.ChatStreamResponse, Error>
        do {
            sourceStream = try await client.chatStream(request: Self.chatRequest(request, model: model, stream: true))
        } catch {
            if let reservation {
                await withTaskCancellationShield { await costTracker?.release(reservation: reservation) }
            }
            throw error
        }
        let tracker = costTracker
        return Self.relayCloudStream(sourceStream, startTime: startTime, onUsageWithCost: { [weak self] metadata, cost in
            await self?.recordCloudCost(model: model, response: metadata, context: context, reportedCost: cost)
        }, onFinish: {
            if let reservation { await tracker?.release(reservation: reservation) }
        })
    }
}

extension ModelRouter {
    static func chatRequest(_ request: GenerationRequest, model: String, stream: Bool) -> OpenRouterClient.ChatRequest {
        var req = OpenRouterClient.ChatRequest(
            model: model,
            messages: cloudMessages(request),
            temperature: request.temperature,
            maxTokens: request.clientTokenLimit,
            stream: stream
        )
        req.usage = .init(include: true)
        return req
    }

    static func relayCloudStream(
        _ source: AsyncThrowingStream<OpenRouterClient.ChatStreamResponse, Error>,
        startTime: ContinuousClock.Instant,
        onUsage: @escaping @Sendable (GenerationResponse) async -> Void = { _ in },
        onUsageWithCost: (@Sendable (GenerationResponse, Double?) async -> Void)? = nil,
        onFinish: (@Sendable () async -> Void)? = nil
    ) -> AsyncThrowingStream<StreamChunk, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                defer {
                    if let onFinish {
                        await withTaskCancellationShield { await onFinish() }
                    }
                }
                do {
                    var finishReason: String?
                    var usage: OpenRouterClient.ChatResponse.Usage?
                    for try await response in source {
                        if let reported = response.usage { usage = reported }
                        if let choice = response.choices.first {
                            if let text = choice.delta.content {
                                continuation.yield(.text(text))
                            }
                            if let reason = choice.finishReason, reason != "null" {
                                finishReason = reason
                            }
                        }
                    }
                    if finishReason != nil || usage != nil {
                        let reason = finishReason ?? "stop"
                        let metadata = GenerationResponse.cloudReply(
                            text: "",
                            promptTokens: usage?.promptTokens ?? 0,
                            completionTokens: usage?.completionTokens ?? 0,
                            finishReason: reason,
                            elapsed: startTime.duration(to: ContinuousClock.now)
                        )
                        if let onUsageWithCost {
                            await onUsageWithCost(metadata, usage?.cost)
                        } else {
                            await onUsage(metadata)
                        }
                        continuation.yield(.metadata(metadata))
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

extension ModelRouter: CloudFallback {
    static let assumedCloudTokensPerSecond = 50.0

    static func cloudMessages(_ request: GenerationRequest) -> [OpenRouterClient.ChatRequest.Message] {
        guard let messages = request.messages, !messages.isEmpty else {
            return [.init(role: "user", content: SecretRedactor.redact(request.prompt))]
        }
        let turns: [ChatMessageInput]
        if let split = ChatMessageInput.splittingPrefill(messages) {
            turns = split.prefill.isEmpty
                ? split.turns
                : split.turns + [ChatMessageInput(role: .assistant, text: split.prefill)]
        } else {
            turns = messages
        }
        return turns.map { message in
            switch message.role {
            case .tool:
                return .init(role: "user", content: SecretRedactor.redact("Result of \(message.toolName ?? "the tool"): \(message.text)"))
            case .assistant:
                let calls = (message.toolCalls ?? []).map { "\($0.name)(\($0.arguments))" }
                let joined = ([message.text] + calls).filter { !$0.isEmpty }.joined(separator: "\n")
                return .init(role: "assistant", content: SecretRedactor.redact(joined))
            case .system, .user:
                return .init(role: message.role.rawValue, content: SecretRedactor.redact(message.text))
            }
        }
    }

    public func assess(_ request: GenerationRequest, localModel: String) async -> CloudAssessment? {
        state = .reduce(state, .localModelSeen(localModel))
        if state.fallback.isMultiTier {
            return await assessFallbackTiers(request, localModel: localModel)
        }
        guard cloudClient != nil, let cloudModel = fallbackCloudModel, Self.isFallbackEligible(request) else { return nil }
        let context = RoutingContext(request)
        if let costTracker, await costTracker.isExhausted(scopes: context.budgetScopes) { return nil }
        let completionTokens = request.clientTokenLimit ?? 1_024
        let choice = state.cost?.stickyTier(request, sessionId: context.sessionId, localModel: localModel, at: Date())
        let gap = choice?.capabilityGap ?? 0
        return CloudAssessment(
            capabilityGap: gap,
            estimatedCost: estimateCost(model: cloudModel, promptTokens: Self.estimatedPromptTokens(request), completionTokens: completionTokens),
            remainingBudget: await costTracker?.remaining(scopes: context.budgetScopes),
            latencySeconds: Double(completionTokens) / Self.assumedCloudTokensPerSecond
        )
    }

    static func estimatedPromptTokens(_ request: GenerationRequest) -> Int {
        let text = (request.messages?.isEmpty == false)
            ? ChatMessageInput.plainText(request.messages ?? [])
            : request.prompt
        return text.utf8.count / 4
    }

    public func generate(_ request: GenerationRequest) async throws -> GenerationResponse {
        let context = RoutingContext(request)
        if state.cost != nil {
            state = .reduce(state, .tierChosen(.strong, sessionId: context.sessionId, request: request))
        }
        if state.fallback.isMultiTier {
            return try await generateFromFallbackTiers(request)
        }
        return try await route(request: request, preferredModel: fallbackCloudModel, context: context)
    }

    public func generateStream(_ request: GenerationRequest) async throws -> AsyncThrowingStream<StreamChunk, Error> {
        let context = RoutingContext(request)
        if state.cost != nil {
            state = .reduce(state, .tierChosen(.strong, sessionId: context.sessionId, request: request))
        }
        if state.fallback.isMultiTier {
            return try await generateStreamFromFallbackTiers(request)
        }
        return try await routeStream(request: request, preferredModel: fallbackCloudModel, context: context)
    }
}
