import Foundation
import Hummingbird
import BasaltCore

public struct JSONNestingLimitMiddleware<Context: RequestContext>: RouterMiddleware {
    public static var depthLimit: Int { 128 }
    static var bodyLimit: Int { ChatPipeline.bodyLimit }

    let zeroCopyBody: Bool

    public init(zeroCopyBody: Bool = false) {
        self.zeroCopyBody = zeroCopyBody
    }

    public func handle(
        _ request: Request,
        context: Context,
        next: (Request, Context) async throws -> Response
    ) async throws -> Response {
        let normalized = APIKeyAuthenticator<Context>.normalizedPath(request.uri.path)
        guard request.method == .post || request.method == .put,
              normalized != TranscriptionsController.path,
              !RequestGuardMiddleware.has(.multipartForm, request) else {
            return try await next(request, context)
        }
        var request = request
        let buffer: ByteBuffer
        do {
            buffer = try await request.collectBody(upTo: Self.bodyLimit(for: normalized))
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(status: .contentTooLarge, message: "Request body too large.", path: request.uri.path)
        }
        let bytes = buffer.readableBytesSpan
        guard !JSONNesting.containsZero(bytes) else { return Self.badRequest("the request body is not UTF-8 JSON", path: request.uri.path) }
        guard JSONNesting.depth(of: bytes) <= Self.depthLimit else {
            return Self.badRequest("the request body nests deeper than \(Self.depthLimit) JSON levels", path: request.uri.path)
        }
        return try await next(request, context)
    }

    private static var mediaBodyPaths: Set<String> {
        ["/v1/chat/completions", "/api/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/ocr", "/v1/embeddings", "/api/v1/embeddings"]
    }

    private static var smallControlPaths: Set<String> {
        ["/v1/models/download", "/v1/models/publish"]
    }

    private static var containerTransferPaths: Set<String> {
        ["/v1/containers/pull", "/v1/containers/push", "/api/v1/containers/pull", "/api/v1/containers/push"]
    }

    private static var audioSynthesisPaths: Set<String> {
        ["/v1/audio/speech", "/v1/audio/music"]
    }

    private static var audioDuplexPaths: Set<String> {
        ["/v1/audio/duplex"]
    }

    private static var oneMBPaths: Set<String> {
        ["/api/v1/generate", "/api/v1/generate/stream", "/v1/models/load"]
    }

    private static var convertPaths: Set<String> {
        ["/v1/models/convert", "/api/v1/models/convert"]
    }

    private static var composeAdapterPaths: Set<String> {
        ["/v1/models/compose", "/api/v1/models/compose"]
    }

    private static var composeControlPaths: Set<String> {
        [
            "/v1/compose/apply", "/v1/compose/diff", "/v1/compose/plan", "/v1/compose/generate", "/v1/compose/search",
            "/api/v1/compose/apply", "/api/v1/compose/diff", "/api/v1/compose/plan", "/api/v1/compose/generate", "/api/v1/compose/search",
        ]
    }

    private static var graphQLPaths: Set<String> {
        ["/v1/graphql", "/api/v1/graphql"]
    }

    private static var rewardSHAPPaths: Set<String> {
        ["/v1/xray/reward-shap", "/api/v1/xray/reward-shap"]
    }

    private static var xrayCircuitPaths: Set<String> {
        ["/v1/xray/circuit", "/v1/xray/kl-decompose", "/api/v1/xray/circuit", "/api/v1/xray/kl-decompose"]
    }

    private static var xrayInteractionsPaths: Set<String> {
        [
            "/v1/xray/interactions", "/api/v1/xray/interactions",
            "/v1/xray/indices-1196", "/api/v1/xray/indices-1196",
            "/v1/xray/amortized", "/api/v1/xray/amortized",
        ]
    }

    private static var xrayWave14Paths: [(Set<String>, Int)] {
        [
            (["/v1/xray/fanova", "/api/v1/xray/fanova"], XrayController.fanovaBodyLimit),
            (["/v1/explain/verify", "/api/v1/explain/verify", "/v1/explain/causal-shap", "/api/v1/explain/causal-shap"], XrayController.explain1199BodyLimit),
            (["/v1/compose/explain-graph", "/api/v1/compose/explain-graph"], XrayController.graphExplain1200BodyLimit),
            (["/v1/xray/vision-concepts", "/api/v1/xray/vision-concepts", "/v1/explain/vision-concepts", "/api/v1/explain/vision-concepts"], XrayController.vlmBodyLimit),
            (["/v1/explain/survival", "/api/v1/explain/survival"], XrayController.survivalBodyLimit1202),
            (["/v1/additive/fit", "/api/v1/additive/fit", "/v1/additive/predict", "/api/v1/additive/predict", "/v1/additive/inspect", "/api/v1/additive/inspect"], AdditiveController1203.bodyLimit),
            (["/v1/additive/neural", "/api/v1/additive/neural"], AdditiveNeuralController1204.bodyLimit),
        ]
    }

    private static var faithfulnessPaths: Set<String> {
        ["/v1/xray/faithfulness", "/api/v1/xray/faithfulness"]
    }

    private static var vlmAttributionPaths: Set<String> {
        ["/v1/xray/vlm-attribution", "/api/v1/xray/vlm-attribution"]
    }

    private static var verifyPaths: Set<String> {
        ["/v1/verify", "/api/v1/verify"]
    }

    private static var dataValuationPaths: Set<String> {
        ["/v1/training/data-valuation", "/api/v1/training/data-valuation"]
    }

    private static func isRubricPath(_ normalized: String) -> Bool {
        normalized.hasPrefix("/v1/models/rubric") || normalized.hasPrefix("/api/v1/models/rubric")
    }

    private static func isPipelinePath(_ normalized: String) -> Bool {
        normalized == "/v1/pipeline"
            || normalized.hasPrefix("/v1/pipelines/")
            || normalized == "/v1/graph"
            || normalized.hasPrefix("/v1/graphs/")
            || normalized == "/v1/systemone"
    }

    private static var exactBodyLimitGroups: [(Set<String>, Int)] {
        [
            (mediaBodyPaths, Self.bodyLimit),
            (smallControlPaths, ModelsHubController.bodyLimit),
            (containerTransferPaths, ContainersController.bodyLimit),
            (audioSynthesisPaths, AudioSpeechController.bodyLimit),
            (audioDuplexPaths, AudioDuplexController.bodyLimit),
            (convertPaths, ModelsConvertController.bodyLimit),
            (composeAdapterPaths, ModelsComposeController.bodyLimit),
            (composeControlPaths, ComposeController.bodyLimit),
            (graphQLPaths, GraphQLController.bodyLimit),
            (rewardSHAPPaths, XrayController.rewardSHAPBodyLimit),
            (xrayCircuitPaths, XrayController.circuitBodyLimit),
            (xrayInteractionsPaths, XrayController.interactionsBodyLimit),
            (faithfulnessPaths, XrayController.faithfulnessBodyLimit),
            (vlmAttributionPaths, XrayController.vlmBodyLimit),
            (verifyPaths, XrayController.verifyBodyLimit),
            (dataValuationPaths, TrainingValuationController.bodyLimit),
            (oneMBPaths, 1024 * 1024),
        ] + xrayWave14Paths
    }

    private static func prefixBodyLimit(for normalized: String) -> Int? {
        if normalized.hasPrefix("/v1/images/") { return ImagesController.bodyLimit }
        if normalized.hasPrefix("/v1/videos/") { return VideoGenerationController.bodyLimit }
        if isPipelinePath(normalized) { return PipelineController.bodyLimit }
        if normalized.hasPrefix("/v1/mcp/approvals") { return ModelsHubController.bodyLimit }
        if isRubricPath(normalized) { return ModelsRubricController.bodyLimit }
        return nil
    }

    static func bodyLimit(for path: String) -> Int {
        let normalized = APIKeyAuthenticator<Context>.normalizedPath(path)
        if let match = exactBodyLimitGroups.first(where: { $0.0.contains(normalized) }) { return match.1 }
        if let limit = prefixBodyLimit(for: normalized) { return limit }
        return 4 * 1024 * 1024
    }

    static func badRequest(_ message: String, path: String = "/v1/chat/completions") -> Response {
        ProviderErrorResponse.response(status: .badRequest, message: message, path: path)
    }
}
