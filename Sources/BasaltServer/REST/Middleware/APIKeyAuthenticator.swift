import Foundation
import Hummingbird
import HTTPTypes
import CryptoKit
import BasaltCore

public struct APIKeyAuthenticator<Context: RequestContext>: RouterMiddleware {
    public let apiKey: String
    public let virtualKeys: [VirtualKey]
    static var budgetKeyHeader: HTTPField.Name { HTTPField.Name("x-basalt-budget-key")! }
    static var rateKeyHeader: HTTPField.Name { HTTPField.Name("x-basalt-rate-key")! }
    private let virtualKeyDigests: [(digest: SHA256.Digest, id: String)]

    static var publicPaths: Set<String> {
        ["/api/v1/health", "/v1/health/live", "/v1/health/ready", "/swagger", "/api/v1/openapi.json", "/"]
    }
    private let apiKeyDigest: SHA256.Digest

    public init(apiKey: String, virtualKeys: [VirtualKey] = []) {
        self.apiKey = apiKey
        self.virtualKeys = virtualKeys
        self.apiKeyDigest = SHA256.hash(data: Data(apiKey.utf8))
        self.virtualKeyDigests = virtualKeys.map { (SHA256.hash(data: Data($0.key.utf8)), $0.id) }
    }

    static func normalizedPath(_ path: String) -> String {
        let joined = path.split(separator: "/").joined(separator: "/")
        return joined.isEmpty ? "/" : "/\(joined)"
    }

    private static var adminExactPaths: Set<String> {
        [
            "/v1/models/load", "/v1/models/download", "/v1/models/publish",
            "/v1/models/compose", "/api/v1/models/compose",
            "/v1/containers/pull", "/v1/containers/push",
            "/api/v1/containers/pull", "/api/v1/containers/push",
            "/v1/compose", "/v1/compose/plan", "/api/v1/compose", "/api/v1/compose/plan", "/v1/mcp/approvals",
            "/v1/graphql", "/v1/graphql/schema", "/api/v1/graphql", "/api/v1/graphql/schema",
            "/v1/xray/inspect", "/v1/xray/depth", "/v1/xray/outliers", "/v1/xray/causal", "/v1/xray/tokens",
            "/v1/xray/reward-sarm", "/v1/xray/reward-sarm/steer", "/v1/xray/concept-controller", "/v1/xray/reward-shap",
            "/v1/xray/circuit", "/v1/xray/kl-decompose", "/v1/xray/interactions",
            "/v1/xray/faithfulness", "/v1/xray/vlm-attribution",
            "/v1/xray/indices-1196", "/v1/xray/amortized", "/v1/xray/fanova", "/v1/xray/vision-concepts",
            "/v1/explain/verify", "/v1/explain/causal-shap", "/v1/explain/vision-concepts", "/v1/explain/survival",
            "/v1/compose/explain-graph",
            "/v1/verify", "/v1/training/data-valuation",
            "/v1/additive/fit", "/v1/additive/predict", "/v1/additive/inspect", "/v1/additive/neural",
            "/api/v1/xray/inspect", "/api/v1/xray/depth", "/api/v1/xray/outliers", "/api/v1/xray/causal", "/api/v1/xray/tokens",
            "/api/v1/xray/reward-sarm", "/api/v1/xray/reward-sarm/steer", "/api/v1/xray/concept-controller", "/api/v1/xray/reward-shap",
            "/api/v1/xray/circuit", "/api/v1/xray/kl-decompose", "/api/v1/xray/interactions",
            "/api/v1/xray/faithfulness", "/api/v1/xray/vlm-attribution",
            "/api/v1/xray/indices-1196", "/api/v1/xray/amortized", "/api/v1/xray/fanova", "/api/v1/xray/vision-concepts",
            "/api/v1/explain/verify", "/api/v1/explain/causal-shap", "/api/v1/explain/vision-concepts", "/api/v1/explain/survival",
            "/api/v1/compose/explain-graph",
            "/api/v1/verify", "/api/v1/training/data-valuation",
            "/api/v1/additive/fit", "/api/v1/additive/predict", "/api/v1/additive/inspect", "/api/v1/additive/neural",
        ]
    }

    private static var adminPrefixes: [String] {
        [
            "/v1/models/convert", "/api/v1/models/convert",
            "/v1/models/rubric", "/api/v1/models/rubric",
            "/v1/compose/", "/api/v1/compose/", "/v1/mcp/approvals/",
            "/v1/xray/", "/api/v1/xray/",
            "/v1/additive/", "/api/v1/additive/",
        ]
    }

    static func isAdminRequest(_ request: Request) -> Bool {
        let path = normalizedPath(request.uri.path)
        if request.method == .delete && (
            path == "/v1/models" || path.hasPrefix("/v1/models/")
                || path == "/v1/containers" || path.hasPrefix("/v1/containers/")
                || path == "/api/v1/containers" || path.hasPrefix("/api/v1/containers/")
        ) {
            return true
        }
        if adminExactPaths.contains(path) { return true }
        return adminPrefixes.contains { path.hasPrefix($0) }
    }

    static func request(_ request: Request, budgetKey: String?, rateKey: String? = nil) -> Request {
        guard budgetKey != nil || rateKey != nil || request.headers[budgetKeyHeader] != nil || request.headers[rateKeyHeader] != nil else {
            return request
        }
        var head = request.head
        head.headerFields[budgetKeyHeader] = budgetKey
        head.headerFields[rateKeyHeader] = rateKey
        return Request(head: head, body: request.body)
    }

    func virtualKeyId(for candidate: String) -> String? {
        let digest = SHA256.hash(data: Data(candidate.utf8))
        return virtualKeyDigests.reduce(nil) { found, entry in
            let equal = zip(digest, entry.digest).reduce(UInt8(0)) { $0 | ($1.0 ^ $1.1) } == 0
            return found ?? (equal ? entry.id : nil)
        }
    }

    /// Compares SHA-256 digests with a full XOR fold, so the time spent does not depend
    /// on how many leading bytes of the candidate match the key.
    func matches(_ candidate: String) -> Bool {
        let digest = SHA256.hash(data: Data(candidate.utf8))
        return zip(digest, apiKeyDigest).reduce(UInt8(0)) { $0 | ($1.0 ^ $1.1) } == 0
    }

    public func handle(
        _ request: Request,
        context: Context,
        next: (Request, Context) async throws -> Response
    ) async throws -> Response {
        let request = Self.request(request, budgetKey: nil)
        if Self.publicPaths.contains(Self.normalizedPath(request.uri.path)) {
            return try await next(request, context)
        }

        var candidates: [String] = []
        if let authHeader = request.headers[.authorization] {
            let parts = authHeader.split(separator: " ", maxSplits: 1)
            if parts.count == 2 && parts[0].lowercased() == "bearer" {
                candidates.append(String(parts[1]))
            }
        }
        if let headerName = HTTPField.Name("x-api-key"), let customKey = request.headers[values: headerName].first {
            candidates.append(customKey)
        }
        for candidate in candidates where !candidate.isEmpty {
            if !apiKey.isEmpty, matches(candidate) {
                return try await next(Self.request(request, budgetKey: nil, rateKey: "master"), context)
            }
            if let id = virtualKeyId(for: candidate) {
                if Self.isAdminRequest(request) {
                    return ProviderErrorResponse.response(
                        status: .forbidden,
                        message: "Forbidden: virtual keys cannot access admin or control routes.",
                        path: request.uri.path
                    )
                }
                return try await next(Self.request(request, budgetKey: id, rateKey: "vk:\(id)"), context)
            }
        }

        return ProviderErrorResponse.response(
            status: .unauthorized,
            message: "Unauthorized: missing or invalid API key.",
            path: request.uri.path
        )
    }
}
