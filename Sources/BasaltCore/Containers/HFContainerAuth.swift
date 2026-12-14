import Foundation

public enum ContainerRegistryError: Error, Sendable, LocalizedError, Equatable {
    case insecureChallengeRealm(String)
    case unauthorized(ref: String, status: Int)
    case notFound(String)
    case httpError(status: Int, detail: String)
    case invalidResponse(String)
    case digestMismatch(expected: String, actual: String)
    case verificationRequired(String)

    public var errorDescription: String? {
        switch self {
        case .insecureChallengeRealm(let realm):
            "Refusing non-HTTPS container auth realm '\(realm)'."
        case .unauthorized(let ref, let status):
            "Container registry returned HTTP \(status) for '\(ref)'. Run `basalt containers login` or set HF_TOKEN."
        case .notFound(let ref):
            "Container reference or resource not found: '\(ref)'."
        case .httpError(let status, let detail):
            "Container registry HTTP \(status): \(detail)"
        case .invalidResponse(let reason):
            "Invalid container registry response: \(reason)"
        case .digestMismatch(let expected, let actual):
            "Container digest mismatch: expected \(expected), got \(actual)."
        case .verificationRequired(let detail):
            "Verification required: \(detail)"
        }
    }
}

public struct WWWAuthenticateChallenge: Sendable, Equatable {
    public var scheme: String
    public var parameters: [String: String]

    public var realm: String? { parameters["realm"] }
    public var service: String? { parameters["service"] }
    public var scope: String? { parameters["scope"] }

    public static func parse(_ header: String) -> WWWAuthenticateChallenge? {
        let trimmed = header.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        guard let spaceIdx = trimmed.firstIndex(where: \.isWhitespace) else {
            return WWWAuthenticateChallenge(scheme: trimmed, parameters: [:])
        }
        let scheme = String(trimmed[..<spaceIdx])
        let rest = String(trimmed[trimmed.index(after: spaceIdx)...])
        return WWWAuthenticateChallenge(scheme: scheme, parameters: parseParameters(rest))
    }

    private static func parseParameters(_ input: String) -> [String: String] {
        var params: [String: String] = [:]
        var index = input.startIndex
        while index < input.endIndex {
            while index < input.endIndex && (input[index].isWhitespace || input[index] == ",") {
                index = input.index(after: index)
            }
            guard let eqIdx = input[index...].firstIndex(of: "=") else { break }
            let key = input[index..<eqIdx].trimmingCharacters(in: .whitespaces).lowercased()
            var valStart = input.index(after: eqIdx)
            while valStart < input.endIndex && input[valStart].isWhitespace {
                valStart = input.index(after: valStart)
            }
            let (value, next) = readValue(in: input, from: valStart)
            if !key.isEmpty { params[key] = value }
            index = next
        }
        return params
    }

    private static func readValue(in input: String, from start: String.Index) -> (String, String.Index) {
        guard start < input.endIndex else { return ("", start) }
        if input[start] == "\"" {
            var cursor = input.index(after: start)
            var out = ""
            while cursor < input.endIndex {
                let ch = input[cursor]
                if ch == "\\", input.index(after: cursor) < input.endIndex {
                    cursor = input.index(after: cursor)
                    out.append(input[cursor])
                } else if ch == "\"" {
                    return (out, input.index(after: cursor))
                } else {
                    out.append(ch)
                }
                cursor = input.index(after: cursor)
            }
            return (out, cursor)
        }
        let end = input[start...].firstIndex(of: ",") ?? input.endIndex
        return (input[start..<end].trimmingCharacters(in: .whitespaces), end)
    }
}

public actor HFContainerAuth {
    private struct CachedToken: Sendable {
        var token: String
        var expiresAt: ContinuousClock.Instant
    }

    private struct TokenPayload: Decodable {
        var token: String?
        var accessToken: String?
        var expiresIn: Int?

        enum CodingKeys: String, CodingKey {
            case token
            case accessToken = "access_token"
            case expiresIn = "expires_in"
        }
    }

    private let explicitToken: String?
    private let session: URLSession
    private var cache: [String: CachedToken] = [:]

    public init(explicitToken: String? = nil, session: URLSession? = nil) {
        self.explicitToken = explicitToken
        if let session {
            self.session = session
        } else {
            let config = URLSessionConfiguration.ephemeral
            config.httpShouldSetCookies = false
            self.session = URLSession(configuration: config, delegate: HubAuthRedirects(), delegateQueue: nil)
        }
    }

    public func resolvedToken() -> String? {
        HuggingFaceHub.resolvedToken(explicit: explicitToken)
    }

    public func invalidateCachedTokens() {
        cache.removeAll()
    }

    public func tokenForChallenge(
        _ challenge: WWWAuthenticateChallenge,
        repository: String,
        actions: String
    ) async throws -> String? {
        guard challenge.scheme.caseInsensitiveCompare("Bearer") == .orderedSame,
              let realmString = challenge.realm,
              let realmURL = URL(string: realmString),
              Self.isAllowedAuthURL(realmURL) else {
            throw ContainerRegistryError.insecureChallengeRealm(challenge.realm ?? "")
        }
        let scope = challenge.scope ?? "repository:\(repository):\(actions)"
        let key = "\(realmString)|\(challenge.service ?? "")|\(scope)"
        if let cached = cache[key], ContinuousClock.now < cached.expiresAt {
            return cached.token
        }
        var components = URLComponents(url: realmURL, resolvingAgainstBaseURL: false)
        var items = components?.queryItems ?? []
        if let service = challenge.service, !items.contains(where: { $0.name == "service" }) {
            items.append(URLQueryItem(name: "service", value: service))
        }
        if !scope.isEmpty, !items.contains(where: { $0.name == "scope" }) {
            items.append(URLQueryItem(name: "scope", value: scope))
        }
        components?.queryItems = items
        guard let tokenURL = components?.url, Self.isAllowedAuthURL(tokenURL) else {
            throw ContainerRegistryError.insecureChallengeRealm(realmString)
        }
        var request = URLRequest(url: tokenURL)
        request.httpMethod = "GET"
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if let hfToken = resolvedToken() {
            let basic = Data("hf:\(hfToken)".utf8).base64EncodedString()
            request.setValue("Basic \(basic)", forHTTPHeaderField: "Authorization")
        }
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw ContainerRegistryError.invalidResponse("Non-HTTP token endpoint response")
        }
        guard (200..<300).contains(http.statusCode) else {
            throw ContainerRegistryError.unauthorized(ref: repository, status: http.statusCode)
        }
        let decoded = try JSONDecoder().decode(TokenPayload.self, from: data)
        guard let issued = decoded.token ?? decoded.accessToken, !issued.isEmpty else {
            return nil
        }
        let ttl = max(30, min(decoded.expiresIn ?? 300, 3600) - 15)
        cache[key] = CachedToken(token: issued, expiresAt: ContinuousClock.now + .seconds(ttl))
        return issued
    }

    public static func isAllowedAuthURL(_ url: URL) -> Bool {
        guard let scheme = url.scheme?.lowercased(), let host = url.host?.lowercased() else {
            return false
        }
        if scheme == "https" { return true }
        if scheme == "http" {
            return host == "127.0.0.1" || host == "localhost" || host == "::1"
        }
        return false
    }

    public static func redactedHeaders(_ headers: [String: String]) -> [String: String] {
        var result = headers
        let sensitive = ["authorization", "cookie", "set-cookie", "x-api-key", "proxy-authorization"]
        for key in headers.keys where sensitive.contains(key.lowercased()) {
            result[key] = "[REDACTED]"
        }
        return result
    }
}
