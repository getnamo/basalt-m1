import Foundation

public struct ContainerTransferOptions: Sendable, Equatable {
    public var preserveDigests: Bool
    public var requireVerified: Bool
    public var xetMode: ContainerXetMode
    public var platform: OCIPlatform
    public var chunkSizeBytes: Int
    public var hubRoot: URL

    public init(
        preserveDigests: Bool = false,
        requireVerified: Bool = false,
        xetMode: ContainerXetMode = .auto,
        platform: OCIPlatform = .currentHost,
        hubRoot: URL = ModelCache.root
    ) {
        self.preserveDigests = preserveDigests
        self.requireVerified = requireVerified
        self.xetMode = xetMode
        self.platform = platform
        self.chunkSizeBytes = 4 * 1024 * 1024
        self.hubRoot = hubRoot
    }
}

public enum ContainerXetMode: String, Sendable, Codable, CaseIterable {
    case auto
    case off
}

public enum ContainerTransferPath: String, Sendable, Codable {
    case ociV2 = "oci-v2"
    case xetCAS = "xet-cas"
}

public struct BlobDownloadReceipt: Sendable, Equatable {
    public var digest: String
    public var sizeBytes: Int64
    public var transferPath: ContainerTransferPath
    public var destination: URL
}

public actor HFContainerRegistryClient {
    let hubBaseURL: URL
    let registryBaseURLOverride: URL?
    let auth: HFContainerAuth
    let session: URLSession
    private let ownsSession: Bool

    public init(
        token: String? = nil,
        hubBaseURL: URL = URL(string: "https://huggingface.co")!,
        registryBaseURLOverride: URL? = nil,
        session: URLSession? = nil
    ) {
        self.hubBaseURL = hubBaseURL
        self.registryBaseURLOverride = registryBaseURLOverride
        if let session {
            self.session = session
            self.ownsSession = false
        } else {
            let config = URLSessionConfiguration.ephemeral
            config.httpShouldSetCookies = false
            self.session = URLSession(configuration: config, delegate: HubAuthRedirects(), delegateQueue: nil)
            self.ownsSession = true
        }
        self.auth = HFContainerAuth(explicitToken: token, session: self.session)
    }

    deinit {
        if ownsSession {
            session.finishTasksAndInvalidate()
        }
    }

    public func currentToken() async -> String? {
        await auth.resolvedToken()
    }

    func registryBaseURL(for ref: ContainerImageRef) throws -> URL {
        if let registryBaseURLOverride {
            return registryBaseURLOverride
        }
        guard let url = ref.registryBaseURL() else {
            throw ContainerReferenceError.invalidRegistry(ref.registry)
        }
        return url
    }

    public func listContainers(org: String? = nil) async throws -> [HFContainerRepoInfo] {
        var components = URLComponents(url: hubBaseURL.appending(path: "api/containers"), resolvingAgainstBaseURL: false)
        if let org, !org.isEmpty {
            components?.queryItems = [URLQueryItem(name: "namespace", value: org)]
        }
        guard let url = components?.url else {
            throw ContainerRegistryError.invalidResponse("Malformed Hub containers URL")
        }
        let (data, response) = try await performHubRequest(url: url, method: "GET")
        guard (200..<300).contains(response.statusCode) else {
            throw ContainerRegistryError.httpError(status: response.statusCode, detail: "GET \(url.path)")
        }
        return try JSONDecoder().decode([HFContainerRepoInfo].self, from: data)
    }

    public func repoInfo(for ref: ContainerImageRef) async throws -> HFContainerRepoInfo {
        guard let (namespace, name) = ref.hubNamespaceAndName else {
            throw ContainerReferenceError.missingHuggingFaceNamespace(ref.repository)
        }
        let url = hubBaseURL.appending(path: "api/containers/\(namespace)/\(name)")
        let (data, response) = try await performHubRequest(url: url, method: "GET")
        if response.statusCode == 404 {
            throw ContainerRegistryError.notFound(ref.canonical)
        }
        guard (200..<300).contains(response.statusCode) else {
            throw ContainerRegistryError.httpError(status: response.statusCode, detail: "GET \(url.path)")
        }
        return try JSONDecoder().decode(HFContainerRepoInfo.self, from: data)
    }

    public func createContainer(for ref: ContainerImageRef, private isPrivate: Bool) async throws -> HFContainerRepoInfo {
        guard let (namespace, name) = ref.hubNamespaceAndName else {
            throw ContainerReferenceError.missingHuggingFaceNamespace(ref.repository)
        }
        let url = hubBaseURL.appending(path: "api/containers/\(namespace)/\(name)")
        let body = try JSONEncoder().encode(["private": isPrivate])
        let (data, response) = try await performHubRequest(url: url, method: "POST", body: body)
        if response.statusCode == 401 || response.statusCode == 403 {
            throw ContainerRegistryError.unauthorized(ref: ref.canonical, status: response.statusCode)
        }
        if response.statusCode == 409 {
            return try await repoInfo(for: ref)
        }
        guard (200..<300).contains(response.statusCode) else {
            throw ContainerRegistryError.httpError(status: response.statusCode, detail: "POST \(url.path)")
        }
        return try JSONDecoder().decode(HFContainerRepoInfo.self, from: data)
    }

    public func deleteContainer(for ref: ContainerImageRef) async throws {
        guard let (namespace, name) = ref.hubNamespaceAndName else {
            throw ContainerReferenceError.missingHuggingFaceNamespace(ref.repository)
        }
        let url = hubBaseURL.appending(path: "api/containers/\(namespace)/\(name)")
        let (_, response) = try await performHubRequest(url: url, method: "DELETE")
        if response.statusCode == 404 {
            throw ContainerRegistryError.notFound(ref.canonical)
        }
        if response.statusCode == 401 || response.statusCode == 403 {
            throw ContainerRegistryError.unauthorized(ref: ref.canonical, status: response.statusCode)
        }
        guard (200..<300).contains(response.statusCode) else {
            throw ContainerRegistryError.httpError(status: response.statusCode, detail: "DELETE \(url.path)")
        }
    }

    func performHubRequest(url: URL, method: String, body: Data? = nil) async throws -> (Data, HTTPURLResponse) {
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if let body {
            request.httpBody = body
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        if let token = await auth.resolvedToken(), HFContainerAuth.isAllowedAuthURL(url) {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        return try await executeWithRetry(request)
    }

    func performOCIRequest(
        _ initialRequest: URLRequest,
        ref: ContainerImageRef,
        actions: String,
        bearerToken: String? = nil
    ) async throws -> (Data, HTTPURLResponse, String?) {
        var request = initialRequest
        if let bearerToken, let url = request.url, HFContainerAuth.isAllowedAuthURL(url) {
            request.setValue("Bearer \(bearerToken)", forHTTPHeaderField: "Authorization")
        }
        var (data, response) = try await executeWithRetry(request)
        var usedToken = bearerToken
        if response.statusCode == 401,
           let challengeHeader = response.value(forHTTPHeaderField: "WWW-Authenticate"),
           let challenge = WWWAuthenticateChallenge.parse(challengeHeader) {
            if let exchanged = try await auth.tokenForChallenge(challenge, repository: ref.repository, actions: actions) {
                usedToken = exchanged
                var retryReq = initialRequest
                if let url = retryReq.url, HFContainerAuth.isAllowedAuthURL(url) {
                    retryReq.setValue("Bearer \(exchanged)", forHTTPHeaderField: "Authorization")
                }
                (data, response) = try await executeWithRetry(retryReq)
            }
        }
        if response.statusCode == 401 || response.statusCode == 403 {
            throw ContainerRegistryError.unauthorized(ref: ref.canonical, status: response.statusCode)
        }
        return (data, response, usedToken)
    }

    func executeWithRetry(_ request: URLRequest) async throws -> (Data, HTTPURLResponse) {
        var attempt = 0
        while true {
            do {
                let (data, response) = try await session.data(for: request)
                guard let http = response as? HTTPURLResponse else {
                    throw ContainerRegistryError.invalidResponse("Expected HTTPURLResponse")
                }
                if isTransientStatus(http.statusCode), let delay = HubRetry.delay(afterFailedAttempt: attempt) {
                    attempt += 1
                    try await Task.sleep(for: delay)
                    continue
                }
                return (data, http)
            } catch {
                if attempt < 2, !(error is CancellationError), !(error is ContainerRegistryError) {
                    attempt += 1
                    try await Task.sleep(for: .milliseconds(250 * attempt))
                    continue
                }
                throw error
            }
        }
    }

    private func isTransientStatus(_ status: Int) -> Bool {
        status == 429 || (500...504).contains(status)
    }
}
