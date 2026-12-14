import Foundation
import Hummingbird
import ServiceLifecycle
import Logging
import BasaltCore
import BasaltHarness

package struct RESTServer: Sendable {

    let orchestrator: any ModelOrchestrating
    let config: ServerConfig
    let embeddings: (any EmbeddingEngine)?
    private(set) var decisions: (any DecisionEngine)?
    private(set) var pipeline = PipelineStages()
    private(set) var pipelines: PipelineRegistry?
    private(set) var compose: ComposeControl?
    private(set) var speechSynthesizer: (any SpeechSynthesizer)?
    private(set) var duplexSpeechProvider: (any DuplexSpeechProvider)?
    private(set) var imageSynthesizer: (any ImageSynthesizer)?
    private(set) var musicSynthesizer: (any MusicSynthesizer)?
    private(set) var imageStoreDirectory: URL?
    private(set) var videoSynthesizer: (any VideoSynthesizer)?
    private(set) var videoStoreDirectory: URL?
    private(set) var modelHub = ModelHubOperations.live()
    var containerOps = ContainerOperations.live()
    private(set) var hitlApprovals = HITLApprovalActor()
    private(set) var hitlClock: @Sendable () -> Double = { Date().timeIntervalSince1970 }
    private(set) var researchTools = false
    private(set) var toolFilter = MCPToolFilter.standard
    private(set) var graphServices: GraphServices?
    private(set) var onReady: (@Sendable (Int) -> Void)?

    let shutdownDeadline: Duration
    let handleSignals: Bool
    let rateClock: @Sendable () -> Double

    package init(
        orchestrator: any ModelOrchestrating,
        config: ServerConfig,
        embeddings: (any EmbeddingEngine)? = nil,
        shutdownDeadline: Duration = .seconds(5),
        handleSignals: Bool = true,
        rateClock: @escaping @Sendable () -> Double = { ProcessInfo.processInfo.systemUptime }
    ) {
        self.orchestrator = orchestrator
        self.config = config
        self.embeddings = embeddings
        self.decisions = nil
        self.shutdownDeadline = shutdownDeadline
        self.handleSignals = handleSignals
        self.rateClock = rateClock
    }

    package func withDecisions(_ engine: (any DecisionEngine)?) -> RESTServer {
        var server = self
        server.decisions = GatedDecisionEngine.serving(engine, gate: orchestrator.gate)
        return server
    }

    package func withReadyHandler(_ handler: (@Sendable (Int) -> Void)?) -> RESTServer {
        var server = self
        server.onReady = handler
        return server
    }

    package static func readyLine(port: Int, pid: Int32 = ProcessInfo.processInfo.processIdentifier) -> String {
        let fields: [String: Any] = ["port": port, "pid": Int(pid), "version": HealthResponse.version]
        let json = (try? JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys])).map { String(decoding: $0, as: UTF8.self) } ?? "{}"
        return "basalt-ready \(json)"
    }

    package func withPipeline(_ stages: PipelineStages) -> RESTServer {
        var server = self
        server.pipeline = stages
        return server
    }

    package func withPipelines(_ registry: PipelineRegistry?, compose: ComposeControl?) -> RESTServer {
        var server = self
        (server.pipelines, server.compose) = (registry, compose)
        return server
    }

    package func withHITLApprovals(
        _ actor: HITLApprovalActor,
        clock: @escaping @Sendable () -> Double = { Date().timeIntervalSince1970 }
    ) -> RESTServer {
        var server = self
        server.hitlApprovals = actor
        server.hitlClock = clock
        return server
    }

    package func run() async throws {
        let router = makeRouter()

        var logger = Logger(label: "Basalt")
        logger.logLevel = .warning

        let app = Application(
            router: router,
            server: BasaltHTTPServer.http1(),
            configuration: ApplicationConfiguration(address: .hostname(config.host, port: config.restPort)),
            onServerRunning: { [onReady] channel in
                if let port = channel.localAddress?.port { onReady?(port) }
            },
            logger: logger
        )

        logStartup()
        let drain = GenerationDrainService(orchestrator: orchestrator, deadline: shutdownDeadline)
        let group = ServiceGroup(configuration: ServiceGroupConfiguration(
            services: [
                ServiceGroupConfiguration.ServiceConfiguration(service: app),
                ServiceGroupConfiguration.ServiceConfiguration(service: drain, successTerminationBehavior: .gracefullyShutdownGroup),
            ],
            gracefulShutdownSignals: handleSignals ? [.sigterm, .sigint] : [],
            logger: logger
        ))
        try await group.run()
    }

    private var hasAuth: Bool {
        !(config.apiKey ?? "").isEmpty || !config.virtualKeys.isEmpty
    }

    private func logStartup() {
        log("Listening on http://\(config.host):\(config.restPort)")
        if hasAuth {
            log("API key protection: ENABLED (bearer token required)")
            if (config.apiKey ?? "").isEmpty, !config.virtualKeys.isEmpty {
                log("Admin routes require --api-key (virtual keys alone cannot access control endpoints)")
            }
        } else {
            log("API key protection: DISABLED (loopback open access)")
        }
        if let limit = config.rateLimitPerMinute {
            let burstStr = config.rateBurst.map { ", burst \($0)" } ?? ""
            log("Rate limit: \(limit) requests/minute\(burstStr) (429 beyond it)")
        } else {
            log("Rate limit: DISABLED")
        }
        log("Browser origins: loopback on port \(config.restPort)" + config.allowedOrigins.map { ", \($0)" }.joined())
        log("Swagger: http://\(config.host):\(config.restPort)/swagger")
    }

    private func log(_ message: String) {
        fputs("[REST] \(message)\n", stderr)
    }
}

extension RESTServer {
    func makeRouter() -> Router<BasicRequestContext> {
        let defaultId = config.modelId ?? config.modelPath.split(separator: "/").last.map { String($0) } ?? "basalt"
        let router = Router(context: BasicRequestContext.self)
        addMiddleware(to: router)
        let orchestrator = orchestrator
        let registry = pipelines ?? PipelineRegistry([ComposeSpec.defaultPipeline: PipelineSystem(decisions: decisions, stages: pipeline)])
        let readModel = ReadModelSource(
            orchestrator: orchestrator,
            defaultModelId: defaultId,
            pipelines: registry,
            compose: compose,
            harnessLibrary: graphServices?.harnessLibrary
        )
        router.get("/metrics") { _, _ in await Self.metricsResponse(orchestrator) }
        addNativeRoutes(to: router.group("/api/v1"), GenerateController(orchestrator: orchestrator, modelId: defaultId, readModel: readModel), readModel: readModel)
        addModelRoutes(
            to: router.group("/v1"),
            ModelsController(orchestrator: orchestrator, defaultModelId: defaultId, embeddingModels: embeddings?.models ?? []),
            readModel: readModel)
        addGenerationRoutes(to: router.group("/v1"), defaultId: defaultId, registry: registry, readModel: readModel)
        addDocumentationRoutes(to: router)
        return router
    }

    private func addMiddleware(to router: Router<BasicRequestContext>) {
        router.add(middleware: LogRequestsMiddleware(.info))
        router.add(middleware: RequestGuardMiddleware(bindHost: config.host, bindPort: config.restPort, allowedOrigins: config.allowedOrigins))
        let hasAuth = self.hasAuth
        if hasAuth {
            router.add(middleware: APIKeyAuthenticator(apiKey: config.apiKey ?? "", virtualKeys: config.virtualKeys))
        }
        if let limit = config.rateLimitPerMinute {
            router.add(middleware: RateLimitMiddleware(
                requestsPerMinute: limit,
                burst: config.rateBurst,
                authenticated: hasAuth,
                clock: rateClock))
        }
        router.add(middleware: JSONNestingLimitMiddleware(zeroCopyBody: config.experimentalZeroCopyBody))
        router.add(middleware: RetryAfterMiddleware())
    }

    private func addNativeRoutes(to v1: RouterGroup<BasicRequestContext>, _ controller: GenerateController, readModel: ReadModelSource) {
        let orchestrator = orchestrator
        v1.get("/health") { try await controller.health(request: $0, context: $1) }
        v1.get("/stats") { try await controller.stats(request: $0, context: $1) }
        v1.get("/metrics") { _, _ in await Self.metricsResponse(orchestrator) }
        v1.post("/generate", use: controller.generate)
        v1.post("/generate/stream", use: controller.generateStream)
        addNativeSubcontrollers(to: v1, readModel: readModel)
    }

    private func addModelRoutes(to oai: RouterGroup<BasicRequestContext>, _ controller: ModelsController, readModel: ReadModelSource) {
        oai.get("/models") { try await controller.listModels(request: $0, context: $1) }
        oai.get("/models/current") { try await controller.currentModel(request: $0, context: $1) }
        oai.get("/models/preview") { try await controller.previewModel(request: $0, context: $1) }
        oai.post("/models/load", use: controller.loadModel)
        addModelSubcontrollers(to: oai, readModel: readModel)
    }

    private func addGenerationRoutes(to oai: RouterGroup<BasicRequestContext>, defaultId: String, registry: PipelineRegistry, readModel: ReadModelSource) {
        let openAI = OpenAIController(orchestrator: orchestrator, modelId: defaultId, zeroCopyBody: config.experimentalZeroCopyBody, harnessRouting: config.harnessRouting)
        let embedding = EmbeddingsController(engine: embeddings, gate: orchestrator.gate)
        oai.post("/chat/completions", use: openAI.chatCompletions)
        oai.post("/responses", use: openAI.responses)
        oai.post("/generate", use: openAI.generateRaw)
        oai.post("/score", use: openAI.score)
        XrayTokensController(orchestrator: orchestrator).add(to: oai)
        oai.post("/messages", use: AnthropicController(orchestrator: orchestrator, modelId: defaultId, zeroCopyBody: config.experimentalZeroCopyBody, harnessRouting: config.harnessRouting).messages)
        oai.post("/embeddings", use: embedding.embeddings)
        oai.post("/rerank", use: embedding.rerank)
        oai.post("/systemone", use: SystemOneController(engine: { await registry.system(ComposeSpec.defaultPipeline)?.decisions }, log: orchestrator.sessionLog, telemetry: orchestrator.telemetry).decide)
        oai.post("/audio/transcriptions", use: TranscriptionsController(orchestrator: orchestrator).transcriptions)
        AudioSpeechController(synthesizer: speechSynthesizer, pipelines: registry).add(to: oai)
        AudioDuplexController(provider: duplexSpeechProvider, pipelines: registry).add(to: oai)
        AudioMusicController(synthesizer: musicSynthesizer, pipelines: registry).add(to: oai)
        ImagesController(synthesizer: imageSynthesizer, pipelines: registry, storeDirectory: imageStoreDirectory).add(to: oai)
        VideoGenerationController(synthesizer: videoSynthesizer, pipelines: registry, storeDirectory: videoStoreDirectory).add(to: oai)
        oai.post("/ocr", use: OCRController(orchestrator: orchestrator).ocr)
        let graphServices = resolvedGraphServices(defaultId: defaultId, registry: registry)
        let pipelineController = PipelineController(registry: registry, chat: orchestrator, graphServices: graphServices)
        oai.post("/pipeline", use: pipelineController.pipeline)
        oai.post("/pipelines/{name}", use: pipelineController.pipeline)
        oai.post("/graph", use: pipelineController.pipeline)
        oai.post("/graphs/{name}", use: pipelineController.pipeline)
        if let compose { ComposeController(control: compose, readModel: readModel).add(to: oai) }
        ComposeGenerateController(orchestrator: orchestrator, defaultModelId: defaultId, compose: compose, toolNames: MCPToolCatalog.toolNames(researchTools: researchTools, filter: toolFilter)).add(to: oai)
        ComposeSearchController(orchestrator: orchestrator, registry: registry, services: graphServices).add(to: oai)
        GraphQLController(executor: GraphQLExecutor(readModel: readModel, orchestrator: orchestrator, pipelines: registry, compose: compose, graphServices: graphServices)).add(to: oai)
        HealthRoutes(orchestrator: orchestrator, compose: compose).add(to: oai)
    }
}

extension RESTServer {
    package init(
        orchestrator: any ModelOrchestrating,
        config: ServerConfig,
        speechSynthesizer: (any SpeechSynthesizer)?
    ) {
        self = RESTServer(orchestrator: orchestrator, config: config).withSpeechSynthesizer(speechSynthesizer)
    }

    package init(
        orchestrator: any ModelOrchestrating,
        config: ServerConfig,
        imageSynthesizer: (any ImageSynthesizer)?,
        imageStoreDirectory: URL? = nil
    ) {
        self = RESTServer(orchestrator: orchestrator, config: config)
            .withImageSynthesizer(imageSynthesizer, storeDirectory: imageStoreDirectory)
    }

    package func withSpeechSynthesizer(_ synthesizer: (any SpeechSynthesizer)?) -> RESTServer {
        var server = self
        server.speechSynthesizer = synthesizer
        return server
    }

    package func withMusicSynthesizer(_ synthesizer: (any MusicSynthesizer)?) -> RESTServer {
        var server = self
        server.musicSynthesizer = synthesizer
        return server
    }

    package func withImageSynthesizer(_ synthesizer: (any ImageSynthesizer)?, storeDirectory: URL? = nil) -> RESTServer {
        var server = self
        server.imageSynthesizer = synthesizer
        if let storeDirectory { server.imageStoreDirectory = storeDirectory }
        return server
    }

    package func withImageStoreDirectory(_ directory: URL?) -> RESTServer {
        var server = self
        server.imageStoreDirectory = directory
        return server
    }

    package func withVideoSynthesizer(_ synthesizer: (any VideoSynthesizer)?, storeDirectory: URL? = nil) -> RESTServer {
        var server = self
        server.videoSynthesizer = synthesizer
        if let storeDirectory { server.videoStoreDirectory = storeDirectory }
        return server
    }

    private func addDocumentationRoutes(to router: Router<BasicRequestContext>) {
        let restPort = config.restPort
        router.get("/swagger") { _, _ in Self.response(Self.swaggerHTML, contentType: "text/html") }
        router.get("/api/v1/openapi.json") { _, _ in Self.response(Self.openAPISpec, contentType: "application/json") }
        router.get("/") { _, _ in
            Self.response("Basalt \(HealthResponse.version) — http://localhost:\(restPort)/swagger", contentType: "text/plain")
        }
    }

    private static func response(_ text: String, contentType: String) -> Response {
        var b = ByteBuffer()
        b.writeString(text)
        return Response(status: .ok, headers: [.contentType: contentType], body: ResponseBody(byteBuffer: b))
    }

    package func withModelHub(_ operations: ModelHubOperations) -> RESTServer {
        var server = self
        server.modelHub = operations
        return server
    }

    package func withResearchTools(_ enabled: Bool, filter: MCPToolFilter = .standard) -> RESTServer {
        var server = self
        server.researchTools = enabled
        server.toolFilter = filter
        return server
    }

    package func withGraphServices(_ services: GraphServices) -> RESTServer {
        var server = self
        server.graphServices = services
        return server
    }

    private func resolvedGraphServices(defaultId: String, registry: PipelineRegistry) -> GraphServices {
        if let graphServices { return graphServices }
        let library = HarnessExperienceLibrary(rootDirectory: HarnessExperienceLibrary.defaultRoot)
        let mcp = MCPServer(orchestrator: orchestrator, modelId: defaultId, library: library)
            .withDecisions(decisions)
            .withPipeline(pipeline)
            .withPipelines(registry)
            .withCompose(compose)
            .withResearchTools(researchTools)
            .withToolFilter(toolFilter)
            .withHITLApprovals(hitlApprovals)
            .withEmbeddings(embeddings)
        var services = GraphServices(
            toolExecutor: { name, args throws(BasaltError) in try await mcp.invokeInProcess(name, arguments: args) },
            semanticCache: SemanticCacheActor(embedder: embeddings),
            harnessLibrary: library,
            hitlApprovals: hitlApprovals
        )
        services.now = hitlClock
        return services
    }

    static func metricsResponse(_ orchestrator: any ModelOrchestrating) async -> Response {
        let text = TelemetryExport.openMetrics(await orchestrator.telemetrySnapshot())
        return Response(status: .ok, headers: [.contentType: TelemetryExport.contentType], body: ResponseBody(byteBuffer: ByteBuffer(string: text)))
    }

    static let swaggerHTML = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="utf-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1" />
      <title>Basalt API</title>
      <link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5.11.0/swagger-ui.css" integrity="sha384-+yyzNgM3K92sROwsXxYCxaiLWxWJ0G+v/9A+qIZ2rgefKgkdcmJI+L601cqPD/Ut" crossorigin="anonymous" />
    </head>
    <body>
    <div id="swagger-ui"></div>
    <script src="https://unpkg.com/swagger-ui-dist@5.11.0/swagger-ui-bundle.js" integrity="sha384-qn5tagrAjZi8cSmvZ+k3zk4+eDEEUcP9myuR2J6V+/H6rne++v6ChO7EeHAEzqxQ" crossorigin="anonymous"></script>
    <script>
      window.onload = () => {
        window.ui = SwaggerUIBundle({ url: '/api/v1/openapi.json', dom_id: '#swagger-ui' });
      };
    </script>
    </body>
    </html>
    """
}

extension RESTServer {
    static let openAPISpec = #"""
    {
      "openapi": "3.0.0",
      "info": { "title": "Basalt REST API", "version": "1.0.0",
                "description": "Local LLM inference — open on loopback; an API key (Bearer or x-api-key) is required when bound off loopback" },
      "paths": {
        "/metrics":                { "get":  { "summary": "OpenMetrics text for Prometheus (unprefixed alias of /api/v1/metrics)" } },
        "/api/v1/health":          { "get":  { "summary": "Health check" } },
        "/api/v1/metrics":         { "get":  { "summary": "OpenMetrics text for Prometheus: counters, gauges, trailing-window quantiles of TTFT and tok/s, prompt-cache hit ratio, draft acceptance, per-model decision counts, cost and confidence deciles" } },
        "/api/v1/generate":        { "post": { "summary": "Raw text generation" } },
        "/api/v1/generate/stream": { "post": { "summary": "SSE streaming generation" } },
        "/v1/models":              { "get":  { "summary": "List cached models (OpenAI format)" } },
        "/api/v1/stats":           { "get":  { "summary": "Telemetry of the serving process (same snapshot as serve --stats and MCP status)" } },
        "/v1/telemetry/frontier":  { "get":  { "summary": "Frontier serving SLO, MoE expert routing, recurrent state health, and reasoning monitor telemetry" } },
        "/v1/models/current":      { "get":  { "summary": "Currently loaded model + status" } },
        "/v1/models/preview":      { "get":  { "summary": "Memory a model would need, without loading it (?model_id=&context=), or the compute plan of a pipeline preset (?pipeline_preset=document-qa|voice-agent|support-triage&pipeline_memory=auto|resident|sequential)" } },
        "/v1/models/load":         { "post": { "summary": "Hot-swap model at runtime" } },
        "/v1/models/compose":      { "post": { "summary": "Compose cached LoRA/DoRA adapters (block-stack, task-arithmetic, ties, dare-linear, dare-ties, cat, moe)" } },
        "/v1/models/rubric/validate": { "post": { "summary": "Validate a declarative weighted Auto-Rubric JSON schema" } },
        "/v1/models/rubric/score":    { "post": { "summary": "Score a response against a declarative weighted rubric" } },
        "/v1/models/rubric/generate": { "post": { "summary": "Synthesize or recalibrate a weighted rubric from preference pairs or failure traces" } },
        "/v1/models/download":     { "post": { "summary": "Download a Hugging Face model into the server's cache, streaming SSE progress events" } },
        "/v1/models/{id}":         { "delete": { "summary": "Remove an unloaded cached Hugging Face model from the server's cache" } },
        "/v1/chat/completions":    { "post": { "summary": "OpenAI-compatible chat completions" } },
        "/v1/responses":           { "post": { "summary": "OpenAI Responses API (Codex/Cursor)" } },
        "/v1/messages":            { "post": { "summary": "Anthropic-compatible messages API" } },
        "/v1/score":               { "post": { "summary": "Top-k logprobs of supplied completion token ids after chat messages, in one forward pass (teacher for on-policy distill)" } },
        "/v1/xray/inspect":        { "get":  { "summary": "Model layer anatomy, tensor shapes, and architectural inspection (admin-only)" } },
        "/v1/xray/depth":          { "post": { "summary": "Per-layer residual, logit-lens, and entropy depth diagnostics (admin-only, --research-tools)" } },
        "/v1/xray/outliers":       { "post": { "summary": "Per-layer activation outlier and kurtosis profile (admin-only, --research-tools)" } },
        "/v1/xray/causal":         { "post": { "summary": "Activation patching causal sweep between clean and corrupted prompts (admin-only, --research-tools)" } },
        "/v1/xray/reward-sarm":    { "post": { "summary": "SARM sparse reward-model feature attribution (admin-only, --research-tools)" } },
        "/v1/xray/reward-sarm/steer": { "post": { "summary": "SARM sparse reward-model feature steering intervention (admin-only, --research-tools)" } },
        "/v1/xray/concept-controller": { "post": { "summary": "CB-AE generative concept bottleneck controller over GeodesicSteer or rank-1 overlay (admin-only, --research-tools)" } },
        "/v1/xray/reward-shap":    { "post": { "summary": "Reward-model Shapley feature attribution across response spans (admin-only, --research-tools)" } },
        "/v1/xray/interactions":   { "post": { "summary": "PolySHAP / ProxySHAP / OddSHAP higher-order feature interaction explanations (admin-only, --research-tools)" } },
        "/v1/xray/indices-1196":   { "post": { "summary": "Classical SHAP, TreeSHAP, higher-order interaction indices, and nonparametric screening (admin-only, --research-tools)" } },
        "/v1/xray/amortized":      { "post": { "summary": "FastSHAP, KernelSHAP-IQ, InstaSHAP + GAM check, TN-SHAP, and Metagame attributions (admin-only, --research-tools)" } },
        "/v1/xray/fanova":         { "post": { "summary": "Generalized fANOVA, pureGAM/PatternGAM suppressor correction, and Rashomon sets (admin-only, --research-tools)" } },
        "/v1/explain/verify":      { "post": { "summary": "Formal computational explainability verification: CSR, MSR, CXp, MCR, and CC (admin-only, --research-tools)" } },
        "/v1/explain/causal-shap": { "post": { "summary": "Pearl do-operator structural causal attribution and exact do-Shapley (admin-only, --research-tools)" } },
        "/v1/compose/explain-graph": { "post": { "summary": "GNAN distance-decomposed graph attribution and GraphSHAP-IQ interactions (admin-only, --research-tools)" } },
        "/v1/xray/vision-concepts": { "post": { "summary": "Vision concept/prototype and Sum-of-Parts attribution on SigLIP-2 (admin-only, --research-tools)" } },
        "/v1/explain/survival":    { "post": { "summary": "Time-series NATM/GATSM/OrdShap and survival CoxNAM/SurvNAM/SurvFD/SurvSHAP-IQ explanations (admin-only, --research-tools)" } },
        "/v1/additive/fit":        { "post": { "summary": "Fit interpretable additive models (Spline, COSSO, SpAM, HDAM, EBM, GA2M, OAK, Additive GP, SKIM-FA, gamboostLSS, NAM-LSS, LA-NAM) (admin-only, --research-tools)" } },
        "/v1/additive/predict":    { "post": { "summary": "Predict with a fitted #1203 additive model (admin-only, --research-tools)" } },
        "/v1/additive/inspect":    { "post": { "summary": "Inspect feature curves, interactions, and diagnostics of a fitted #1203 additive model (admin-only, --research-tools)" } },
        "/v1/xray/faithfulness":   { "post": { "summary": "Faithfulness insertion/deletion evaluation for token and feature attributions (admin-only, --research-tools)" } },
        "/v1/xray/tokens":         { "post": { "summary": "Per-token output probabilities, entropy, top-2 margin, hallucination risk, and per-layer head/MoE-expert/logit-lens attribution" } },
        "/v1/xray/circuit":        { "post": { "summary": "Exact (Causal) Probabilistic Circuit inference: eval, marginal, conditional, MPE, and Pearl do-interventions (admin-only, --research-tools)" } },
        "/v1/xray/kl-decompose":   { "post": { "summary": "Additive EBM KL-divergence mode decomposition (orders 0..3) and live-model concept co-occurrence distillation (admin-only, --research-tools)" } },
        "/v1/xray/vlm-attribution": { "post": { "summary": "FIxLIP 2nd-order Banzhaf and ProxySHAP cross-modal attribution on SigLIP-2 and VLMs (requires serve --research-tools)" } },
        "/v1/verify":               { "post": { "summary": "Zero-trust checkpoint invariant gate: FP64 BPB_canon, causality, packed-doc isolation, and tokenizer bijection (admin-only, --research-tools)" } },
        "/v1/training/data-valuation": { "post": { "summary": "1-run Data Shapley / Beta Shapley / Data Banzhaf / LOO sample valuation and LOCO / SAGE / SPVIM global feature importance (admin-only, --research-tools)" } },
        "/v1/embeddings":          { "post": { "summary": "OpenAI-compatible embeddings (serve --embedding-model)" } },
        "/v1/health/live":         { "get":  { "summary": "Liveness: 200 while the process serves HTTP" } },
        "/v1/health/ready":        { "get":  { "summary": "Readiness: 200 once the chat model and every resident compose model can serve, 503 with the models still waiting" } },
        "/v1/systemone":           { "post": { "summary": "Single-pass typed decisions: noul, choice, score (serve --decision-model; with cloud:<model> OpenRouter answers first and questions below --decision-escalate-below go to --decision-escalate, listed per stage in usage.stages)" } },
        "/v1/rerank":              { "post": { "summary": "Cohere/Jina-compatible rerank (serve --rerank-model)" } },
        "/v1/audio/transcriptions": { "post": { "summary": "OpenAI-compatible speech to text (multipart: file, model, language, response_format, temperature)" } },
        "/v1/audio/speech":        { "post": { "summary": "OpenAI-compatible text to speech (JSON: model, input, voice, response_format wav|pcm|pcm_24k, speed, stream_format audio|sse, language, instruct, exaggeration, prefer_ane)" } },
        "/v1/audio/voices":        { "get":  { "summary": "List available speech synthesis voices across configured TTS backends" } },
        "/v1/audio/duplex":        { "post": { "summary": "Full-duplex 80 ms frame speech-to-speech session (JSON: audio base64 wav|pcm|pcm_24k, stream_format sse|audio|json)" } },
        "/v1/audio/duplex/models": { "get":  { "summary": "List configured full-duplex speech models" } },
        "/v1/images/generations":  { "post": { "summary": "OpenAI-compatible image generation (JSON + SSE stream: true with partial_image and completed events)" } },
        "/v1/images/edits":        { "post": { "summary": "OpenAI-compatible multi-reference image & audio editing (JSON or multipart/form-data)" } },
        "/v1/images/content/{id}": { "get":  { "summary": "Fetch persisted generated image artifact by SHA-256 asset id" } },
        "/v1/images/models":       { "get":  { "summary": "List configured image synthesis model descriptors" } },
        "/v1/videos/generations":  { "post": { "summary": "Phased UMA audio-visual video generation (JSON + SSE stream: true with progress and completed events)" } },
        "/v1/videos/content/{id}": { "get":  { "summary": "Fetch persisted generated .mp4/.mov video artifact by SHA-256 asset id" } },
        "/v1/videos/models":       { "get":  { "summary": "List configured video synthesis model descriptors" } },
        "/v1/ocr":                 { "post": { "summary": "Document OCR with GLM-OCR, MinerU2.5, PaddleOCR-VL or DeepSeek-OCR (JSON: file as base64 PDF or image, pages such as 1-3, task document|text|table|formula|chart, format markdown|json, model, resolution tiny|small|base|large|gundam for DeepSeek-OCR)" } },
        "/v1/pipeline":            { "post": { "summary": "Perceive (OCR of pdf/image attachments with serve --pipeline-ocr-model or Apple Vision, transcription of audio with serve --pipeline-audio-model, the chat model's audio encoder or SpeechAnalyzer (with --experimental-speech-analyzer)) → decide (System One on typed questions) → answer (the chat model, only for abstained questions and a task); returns perceived text, answers, the System 2 reply and a route receipt (swap_ms when serve --pipeline-memory loads models per stage; --pipeline-preset fills the models)" } },
        "/v1/pipelines/{name}":    { "post": { "summary": "The same request as /v1/pipeline, for a named pipeline of the compose file served with basalt compose up" } },
        "/v1/compose":             { "get":  { "summary": "Status of the compose system: pipelines, and per model whether it is loaded, the last use and idle unload of an on-demand model, and cloud spend today (basalt compose ps)" } },
        "/v1/compose/apply":       { "post": { "summary": "Apply a changed compose file to the running system ({\"yaml\": ...}): loads added models, reloads changed ones, unloads removed ones and swaps the pipelines; refuses changes that need a restart (basalt compose up on a running system)" } },
        "/v1/compose/plan":        { "post": { "summary": "Dry-run compute plan for a compose YAML ({\"yaml\", \"budget_gb\"?, \"assume_size_gb\"?}): checks local sizes without downloading or loading models" } },
        "/v1/graphql":             { "post": { "summary": "GraphQL API over unified BasaltReadModel (telemetry, model facts, compose models/graphs/runs/searches, and compose/pipeline mutations; admin-only)" } },
        "/v1/graphql/schema":      { "get":  { "summary": "GraphQL SDL schema text (admin-only)" } }
      }
    }
    """#

    package func withDuplexSpeech(_ provider: (any DuplexSpeechProvider)?) -> RESTServer {
        var server = self
        server.duplexSpeechProvider = provider
        return server
    }
}
