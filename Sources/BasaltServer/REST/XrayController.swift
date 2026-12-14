import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

public struct FrontierTelemetryResponse: Sendable, Codable {
    public var loaded: Bool
    public var modelId: String
    public var servingSLO: ServingSLOSnapshot?
    public var experts: ExpertTelemetry?
    public var stateHealth: RecurrentStateHealthSnapshot?
    public var reasoning: ReasoningTelemetrySnapshot?
    public var reasoningMonitor: ReasoningMonitorTelemetry?

    public init(
        loaded: Bool,
        modelId: String,
        servingSLO: ServingSLOSnapshot? = nil,
        experts: ExpertTelemetry? = nil,
        stateHealth: RecurrentStateHealthSnapshot? = nil,
        reasoning: ReasoningTelemetrySnapshot? = nil
    ) {
        self.loaded = loaded
        self.modelId = modelId
        self.servingSLO = servingSLO
        self.experts = experts
        self.stateHealth = stateHealth
        self.reasoning = reasoning
    }

    public func withReasoningMonitor(_ monitor: ReasoningMonitorTelemetry?) -> FrontierTelemetryResponse {
        var copy = self
        copy.reasoningMonitor = monitor
        return copy
    }
}

struct XrayController: Sendable {
    static let interactionsBodyLimit = ExplainabilityLimits.interactionsBodyLimit
    let orchestrator: any ModelOrchestrating
    var researchTools: Bool = false
    var toolFilter: MCPToolFilter = .standard
    var readModel: ReadModelSource? = nil
    var allowedHeadRoots: [URL] = SARMHeadPathPolicy.defaultAllowedRoots()
    var rewardHeadRoots: [URL]? = nil
    var embeddings: (any EmbeddingEngine)? = nil

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.get("/xray/inspect", use: inspect)
        group.post("/xray/depth", use: depth)
        group.post("/xray/outliers", use: outliers)
        group.post("/xray/causal", use: causal)
        addSARMRoutes(to: group)
        addConceptCtrlRoutes(to: group)
        addVerifyRoutes(to: group)
        group.post("/xray/reward-shap", use: rewardSHAP)
        group.post("/xray/circuit", use: circuit)
        group.post("/xray/kl-decompose", use: klDecompose)
        group.post("/xray/interactions", use: interactions)
        group.post("/xray/indices-1196", use: indices1196)
        group.post("/xray/amortized", use: amortizedSHAP)
        group.post("/xray/fanova", use: fanova)
        addExplain1199Routes(to: group)
        group.post("/compose/explain-graph", use: explainGraph1200)
        addVisionConcepts1201Routes(to: group)
        group.post("/explain/survival", use: explainSurvival1202)
        group.post("/xray/faithfulness", use: faithfulness)
        group.post("/xray/vlm-attribution", use: vlmAttribution)
        group.get("/telemetry/frontier", use: frontierTelemetry)
    }

    @Sendable
    func inspect(request: Request, context: BasicRequestContext) async throws -> Response {
        do {
            let anatomy = try await orchestrator.research { model throws(BasaltError) in
                try await model.anatomy()
            }
            return Self.jsonResponse(try JSONEncoder().encode(anatomy))
        } catch {
            return ProviderErrorResponse.response(for: error, path: "/v1/xray/inspect")
        }
    }

    @Sendable
    func depth(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("depth_diagnostics", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "depth_diagnostics")
        }
        return try await postJSON(request, path: "/v1/xray/depth") { (dto: DepthDiagnosticsRequest) in
            try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runDepthDiagnostics(dto)
            }
        }
    }

    @Sendable
    func outliers(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("outlier_profile", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "outlier_profile")
        }
        return try await postJSON(request, path: "/v1/xray/outliers") { (dto: OutlierProfileRequest) in
            try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runOutlierProfile(dto)
            }
        }
    }

    @Sendable
    func causal(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("causal_sweep", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "causal_sweep")
        }
        return try await postJSON(request, path: "/v1/xray/causal") { (dto: CausalSweepRequest) in
            try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runCausalSweep(dto)
            }
        }
    }

    @Sendable
    func interactions(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("explain_interactions", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "explain_interactions")
        }
        return try await postJSON(request, path: "/v1/xray/interactions", bodyLimit: Self.interactionsBodyLimit) { (dto: InteractionExplainRequest) in
            try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).explainInteractions(dto)
            }
        }
    }

    @Sendable
    func frontierTelemetry(request: Request, context: BasicRequestContext) async throws -> Response {
        let source = readModel ?? ReadModelSource(orchestrator: orchestrator)
        let snapshot = await source.snapshot()
        let payload = FrontierTelemetryResponse(
            loaded: snapshot.model.loaded,
            modelId: snapshot.model.id,
            servingSLO: snapshot.telemetry.servingSLO,
            experts: snapshot.telemetry.experts,
            stateHealth: snapshot.telemetry.stateHealth,
            reasoning: snapshot.telemetry.reasoning
        ).withReasoningMonitor(snapshot.telemetry.reasoningMonitor)
        return Self.jsonResponse(try JSONEncoder().encode(payload))
    }

    func postJSON<Req: Decodable & Sendable, Res: Encodable & Sendable>(
        _ request: Request,
        path: String,
        bodyLimit: Int = ChatPipeline.textBodyLimit,
        run: (Req) async throws -> Res
    ) async throws -> Response {
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: bodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(
                status: .contentTooLarge,
                message: "Request body exceeds \(bodyLimit) byte limit.",
                path: path
            )
        }
        let data = Data(buffer.readableBytesView)
        let dto: Req
        do {
            dto = try JSONDecoder().decode(Req.self, from: data)
        } catch {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "Invalid \(path) body: \(error.localizedDescription)",
                error: error,
                shape: .openAI
            )
        }
        do {
            let result = try await run(dto)
            return Self.jsonResponse(try JSONEncoder().encode(result))
        } catch {
            return ProviderErrorResponse.response(for: error, path: path)
        }
    }

    static func researchDisabledResponse(tool: String) -> Response {
        ProviderErrorResponse.response(
            status: .forbidden,
            message: "\(tool) is disabled; start the server with serve --research-tools (or --mcp-enable \(tool))",
            shape: .openAI
        )
    }

    static func jsonResponse(_ data: Data) -> Response {
        var headers = HTTPFields()
        headers[.contentType] = "application/json; charset=utf-8"
        return Response(status: .ok, headers: headers, body: .init(byteBuffer: ByteBuffer(data: data)))
    }
}
