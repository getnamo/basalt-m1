import Foundation
import Testing
@testable import BasaltCore

@Suite("HuggingFaceHub token resolution, headers, and redirect auth safety (#931)")
struct HuggingFaceHubTokenAndRedirectTests {
    @Test("Token resolution follows explicit > HF_TOKEN > HUGGING_FACE_HUB_TOKEN > HF_TOKEN_PATH > HF_HOME/token > ~/.cache/huggingface/token > ~/.huggingface/token")
    func tokenResolutionPrecedence() throws {
        let root = try Self.makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        let customPath = root.appendingPathComponent("custom/my-token")
        let hfHome = root.appendingPathComponent("hf-home")
        let hfHomeToken = hfHome.appendingPathComponent("token")
        let cacheToken = root.appendingPathComponent(".cache/huggingface/token")
        let legacyToken = root.appendingPathComponent(".huggingface/token")

        try Self.write("  hf_legacy\n", to: legacyToken)
        #expect(HuggingFaceHub.resolvedToken(explicit: nil, environment: [:], homeDirectory: root) == "hf_legacy")

        try Self.write("hf_cache_file\r\n", to: cacheToken)
        #expect(HuggingFaceHub.resolvedToken(explicit: nil, environment: [:], homeDirectory: root) == "hf_cache_file")

        try Self.write("  hf_home_token \n", to: hfHomeToken)
        #expect(HuggingFaceHub.resolvedToken(explicit: nil, environment: ["HF_HOME": "~/hf-home"], homeDirectory: root) == "hf_home_token")

        try Self.write("hf_token_path\n", to: customPath)
        let pathEnv = ["HF_TOKEN_PATH": customPath.path, "HF_HOME": hfHome.path]
        #expect(HuggingFaceHub.resolvedToken(explicit: nil, environment: pathEnv, homeDirectory: root) == "hf_token_path")

        let legacyEnv = pathEnv.merging(["HUGGING_FACE_HUB_TOKEN": " hf_hub_env "]) { _, new in new }
        #expect(HuggingFaceHub.resolvedToken(explicit: nil, environment: legacyEnv, homeDirectory: root) == "hf_hub_env")

        let primaryEnv = legacyEnv.merging(["HF_TOKEN": "\thf_primary_env\n"]) { _, new in new }
        #expect(HuggingFaceHub.resolvedToken(explicit: nil, environment: primaryEnv, homeDirectory: root) == "hf_primary_env")

        #expect(HuggingFaceHub.resolvedToken(explicit: " hf_explicit ", environment: primaryEnv, homeDirectory: root) == "hf_explicit")
        #expect(HuggingFaceHub.resolvedToken(explicit: "   \n", environment: primaryEnv, homeDirectory: root) == "hf_primary_env")
    }

    @Test("Blank, empty, and multi-line token values are ignored and never leak")
    func blankAndMalformedTokensIgnored() throws {
        let root = try Self.makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        try Self.write("   \n\t ", to: root.appendingPathComponent(".cache/huggingface/token"))
        #expect(HuggingFaceHub.resolvedToken(explicit: nil, environment: ["HF_TOKEN": "  "], homeDirectory: root) == nil)
        #expect(HuggingFaceHub.resolvedToken(explicit: "hf_bad\nInjected: yes", environment: [:], homeDirectory: root) == nil)
    }

    @Test("Metadata, tree, fetch, and download requests attach Authorization from temp token file and honor explicit override")
    func outgoingRequestsCarryBearerToken() async throws {
        let root = try Self.makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let home = root.appendingPathComponent("home")
        let cache = root.appendingPathComponent("cache")
        try Self.write("hf_from_temp_file\n", to: home.appendingPathComponent(".cache/huggingface/token"))

        let repoId = "goodmai/private-model"
        let configBody = Data(#"{"model_type":"qwen3"}"#.utf8)
        let detailsBody = Data(#"{"id":"goodmai/private-model","siblings":[{"rfilename":"config.json","size":\#(configBody.count)}]}"#.utf8)
        let treeBody = Data(#"[{"type":"file","path":"config.json","oid":"9e26dfeeb6e641a33dae4961196235bdb965b21b"}]"#.utf8)

        let host = StubURLProtocol.host { request, _ in
            let path = request.url?.path ?? ""
            if path == "/api/models/\(repoId)" {
                return (200, ["Content-Type": "application/json"], detailsBody)
            }
            if path == "/api/models/\(repoId)/tree/main" {
                return (200, ["Content-Type": "application/json"], treeBody)
            }
            if path == "/\(repoId)/resolve/main/config.json" {
                let body = request.httpMethod == "HEAD" ? Data() : configBody
                return (200, ["Content-Length": "\(configBody.count)"], body)
            }
            return (404, [:], Data())
        }

        let hub = HuggingFaceHub(
            configuration: StubURLProtocol.configuration,
            endpoint: "https://\(host)",
            environment: [:],
            homeDirectory: home
        )

        _ = try await hub.modelDetails(repoId: repoId)
        _ = try await hub.treeDigests(repoId: repoId, revision: "main")
        _ = try await hub.fetch(repoId: repoId, path: "config.json")
        let snapshot = try await hub.download(repoId: repoId, cacheRoot: cache) { _, _, _ in }

        #expect(FileManager.default.fileExists(atPath: snapshot.appendingPathComponent("config.json").path))
        let captured = StubURLProtocol.requests(for: host).map(\.0)
        #expect(captured.count >= 5)
        for req in captured {
            #expect(req.value(forHTTPHeaderField: "Authorization") == "Bearer hf_from_temp_file")
        }

        _ = try await hub.modelDetails(repoId: repoId, token: "hf_explicit_override")
        let lastAuth = StubURLProtocol.requests(for: host).last?.0.value(forHTTPHeaderField: "Authorization")
        #expect(lastAuth == "Bearer hf_explicit_override")
    }

    @Test("Same-origin redirects keep Authorization while cross-host and scheme-downgrade redirects strip it")
    func redirectAuthorizationHandling() async throws {
        let originalURL = try #require(URL(string: "https://huggingface.co/goodmai/private/resolve/main/model.safetensors"))
        let sameOriginURL = try #require(URL(string: "https://huggingface.co/goodmai/renamed/resolve/main/model.safetensors"))
        let cdnURL = try #require(URL(string: "https://cdn-lfs-us-1.hf.co/repos/blob?X-Amz-Signature=abc"))
        let httpURL = try #require(URL(string: "http://huggingface.co/goodmai/private/resolve/main/model.safetensors"))

        let original = HubRequest.file(originalURL, token: "hf_secret")
        let sameNext = URLRequest(url: sameOriginURL)
        let cdnNext = HubRequest.file(cdnURL, token: "hf_secret")
        let httpNext = HubRequest.file(httpURL, token: "hf_secret")

        #expect(HubRequest.redirected(sameNext, from: original).value(forHTTPHeaderField: "Authorization") == "Bearer hf_secret")
        #expect(HubRequest.redirected(cdnNext, from: original).value(forHTTPHeaderField: "Authorization") == nil)
        #expect(HubRequest.redirected(httpNext, from: original).value(forHTTPHeaderField: "Authorization") == nil)

        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        let task = session.dataTask(with: original)
        let redirect = try #require(HTTPURLResponse(url: originalURL, statusCode: 302, httpVersion: nil, headerFields: nil))

        let authDelegate = HubAuthRedirects()
        let sameRedirected = await authDelegate.urlSession(session, task: task, willPerformHTTPRedirection: redirect, newRequest: sameNext)
        let cdnRedirected = await authDelegate.urlSession(session, task: task, willPerformHTTPRedirection: redirect, newRequest: cdnNext)
        #expect(sameRedirected?.value(forHTTPHeaderField: "Authorization") == "Bearer hf_secret")
        #expect(cdnRedirected?.value(forHTTPHeaderField: "Authorization") == nil)

        let headDelegate = HubHeadRedirects()
        let headCdn = await headDelegate.urlSession(session, task: task, willPerformHTTPRedirection: redirect, newRequest: cdnNext)
        #expect(headCdn?.value(forHTTPHeaderField: "Authorization") == nil)
    }

    static func makeTempDirectory() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-hf-auth-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func write(_ text: String, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(text.utf8).write(to: url)
    }
}

@Suite("HuggingFaceHub private/gated HTTP errors and empty-download guards (#931)")
struct HuggingFaceHubAuthFailureTests {
    @Test("HTTP 401 on repo listing throws unauthorized naming the repo and creates no snapshot directory")
    func download401ThrowsUnauthorized() async throws {
        let root = try HuggingFaceHubTokenAndRedirectTests.makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let repoId = "goodmai/Slonik-27B-PV-MACaQ-4bit-Affine-MLX"
        let cache = root.appendingPathComponent("cache")
        let host = StubURLProtocol.host { _, _ in (401, [:], Data(#"{"error":"Invalid username or password."}"#.utf8)) }
        let hub = HuggingFaceHub(
            configuration: StubURLProtocol.configuration,
            endpoint: "https://\(host)",
            environment: [:],
            homeDirectory: root
        )

        let error = await #expect(throws: HFError.self) {
            _ = try await hub.download(repoId: repoId, cacheRoot: cache) { _, _, _ in }
        }
        guard case .unauthorized(repoId: let failedRepo, statusCode: let code)? = error else {
            Issue.record("Expected unauthorized, got \(String(describing: error))")
            return
        }
        #expect(failedRepo == repoId && code == 401)
        let message = error?.errorDescription ?? ""
        #expect(message.contains(repoId) && message.contains("HF_TOKEN") && message.contains("hf auth login"))
        #expect(!FileManager.default.fileExists(atPath: ModelCache.cacheDir(for: repoId, root: cache).path))
    }

    @Test("HTTP 403 on gated repo metadata or file HEAD throws unauthorized immediately without retrying")
    func download403GatedRepoThrowsUnauthorized() async throws {
        let root = try HuggingFaceHubTokenAndRedirectTests.makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let repoId = "meta-llama/gated-model"

        let metaHost = StubURLProtocol.host { _, _ in (403, [:], Data(#"{"error":"Gated repo"}"#.utf8)) }
        let metaHub = HuggingFaceHub(
            configuration: StubURLProtocol.configuration,
            endpoint: "https://\(metaHost)",
            environment: [:],
            homeDirectory: root
        )
        let metaError = await #expect(throws: HFError.self) {
            _ = try await metaHub.download(repoId: repoId, cacheRoot: root.appendingPathComponent("cache-meta")) { _, _, _ in }
        }
        guard case .unauthorized(repoId: let metaRepo, statusCode: let metaCode)? = metaError else {
            Issue.record("Expected unauthorized, got \(String(describing: metaError))")
            return
        }
        #expect(metaRepo == repoId && metaCode == 403)
        #expect(metaError?.errorDescription?.contains(repoId) == true)

        let detailsBody = Data(#"{"id":"meta-llama/gated-model","siblings":[{"rfilename":"config.json","size":12}]}"#.utf8)
        let fileHost = StubURLProtocol.host { request, _ in
            request.url?.path == "/api/models/\(repoId)"
                ? (200, ["Content-Type": "application/json"], detailsBody)
                : (403, [:], Data())
        }
        let fileHub = HuggingFaceHub(
            configuration: StubURLProtocol.configuration,
            endpoint: "https://\(fileHost)",
            environment: [:],
            homeDirectory: root
        )
        let fileError = await #expect(throws: HFError.self) {
            _ = try await fileHub.download(repoId: repoId, cacheRoot: root.appendingPathComponent("cache-file")) { _, _, _ in }
        }
        guard case .unauthorized(repoId: let fileRepo, statusCode: let fileCode)? = fileError else {
            Issue.record("Expected unauthorized on gated file HEAD, got \(String(describing: fileError))")
            return
        }
        #expect(fileRepo == repoId && fileCode == 403)
        let fileMethods = StubURLProtocol.requests(for: fileHost)
            .filter { $0.0.url?.path.contains("/resolve/") == true }
            .map { $0.0.httpMethod ?? "" }
        #expect(fileMethods == ["HEAD"])
    }

    @Test("HTTP 200 with zero downloadable files throws emptyDownload and leaves no snapshot directory")
    func downloadEmptyRepoThrows() async throws {
        let root = try HuggingFaceHubTokenAndRedirectTests.makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let repoId = "goodmai/empty-repo"
        let cache = root.appendingPathComponent("cache")
        let host = StubURLProtocol.host { _, _ in
            (200, ["Content-Type": "application/json"], Data(#"{"id":"goodmai/empty-repo","siblings":[{"rfilename":"only.gguf","size":10}]}"#.utf8))
        }
        let hub = HuggingFaceHub(
            configuration: StubURLProtocol.configuration,
            endpoint: "https://\(host)",
            environment: [:],
            homeDirectory: root
        )

        let error = await #expect(throws: HFError.self) {
            _ = try await hub.download(repoId: repoId, cacheRoot: cache) { _, _, _ in }
        }
        guard case .emptyDownload(let id)? = error else {
            Issue.record("Expected emptyDownload, got \(String(describing: error))")
            return
        }
        #expect(id == repoId)
        #expect(!FileManager.default.fileExists(atPath: ModelCache.cacheDir(for: repoId, root: cache).path))
    }

    @Test("HTTP 404 on repo metadata throws modelNotFound naming the repo")
    func download404ThrowsModelNotFound() async throws {
        let root = try HuggingFaceHubTokenAndRedirectTests.makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let repoId = "goodmai/missing-repo"
        let host = StubURLProtocol.host { _, _ in (404, [:], Data()) }
        let hub = HuggingFaceHub(
            configuration: StubURLProtocol.configuration,
            endpoint: "https://\(host)",
            environment: [:],
            homeDirectory: root
        )

        let error = await #expect(throws: HFError.self) {
            _ = try await hub.download(repoId: repoId, cacheRoot: root.appendingPathComponent("cache")) { _, _, _ in }
        }
        guard case .modelNotFound(let id)? = error else {
            Issue.record("Expected modelNotFound, got \(String(describing: error))")
            return
        }
        #expect(id == repoId)
    }
}

@Suite("HuggingFaceHub native snapshot auth and snapshot validation (#931)")
struct HuggingFaceHubNativeAuthTests {
    @Test("Native snapshot download sends bearer token and maps 401/403 tree errors to unauthorized")
    func nativeSnapshotMapsTreeAuthErrors() async throws {
        let root = try HuggingFaceHubTokenAndRedirectTests.makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let home = root.appendingPathComponent("home")
        try HuggingFaceHubTokenAndRedirectTests.write("hf_native_tok\n", to: home.appendingPathComponent(".cache/huggingface/token"))

        let repoId = "goodmai/private-native"
        let detailsBody = Data(#"{"id":"goodmai/private-native","siblings":[{"rfilename":"config.json","size":16}]}"#.utf8)

        for status in [401, 403] {
            let host = StubURLProtocol.host { request, _ in
                request.url?.path == "/api/models/\(repoId)"
                    ? (200, ["Content-Type": "application/json"], detailsBody)
                    : (status, ["Content-Type": "application/json"], Data(#"{"error":"Access denied"}"#.utf8))
            }
            let hub = HuggingFaceHub(
                configuration: StubURLProtocol.configuration,
                endpoint: "https://\(host)",
                environment: [:],
                homeDirectory: home
            )
            let error = await #expect(throws: HFError.self) {
                _ = try await hub.downloadSnapshotNative(
                    repoId: repoId,
                    cacheRoot: root.appendingPathComponent("cache-\(status)")
                ) { _, _, _ in }
            }
            guard case .unauthorized(repoId: let failedRepo, statusCode: let code)? = error else {
                Issue.record("Expected unauthorized(\(status)), got \(String(describing: error))")
                return
            }
            #expect(failedRepo == repoId && code == status)
            let treeAuth = StubURLProtocol.requests(for: host)
                .first { $0.0.url?.path.contains("/tree/") == true }?.0
                .value(forHTTPHeaderField: "Authorization")
            #expect(treeAuth == "Bearer hf_native_tok")
        }
    }

    @Test("Native snapshot download rejects 200 empty tree instead of returning a non-existent snapshot path")
    func nativeSnapshotRejectsEmptyTree() async throws {
        let root = try HuggingFaceHubTokenAndRedirectTests.makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let repoId = "goodmai/empty-native"
        let detailsBody = Data(#"{"id":"goodmai/empty-native","siblings":[{"rfilename":"config.json","size":16}]}"#.utf8)
        let host = StubURLProtocol.host { request, _ in
            request.url?.path == "/api/models/\(repoId)"
                ? (200, ["Content-Type": "application/json"], detailsBody)
                : (200, ["Content-Type": "application/json"], Data("[]".utf8))
        }
        let hub = HuggingFaceHub(
            configuration: StubURLProtocol.configuration,
            endpoint: "https://\(host)",
            environment: [:],
            homeDirectory: root
        )
        let error = await #expect(throws: HFError.self) {
            _ = try await hub.downloadSnapshotNative(
                repoId: repoId,
                cacheRoot: root.appendingPathComponent("cache-empty")
            ) { _, _, _ in }
        }
        guard case .emptyDownload(let emptyRepo)? = error else {
            Issue.record("Expected emptyDownload on empty tree, got \(String(describing: error))")
            return
        }
        #expect(emptyRepo == repoId)
    }

    @Test("HubResponse classifies 401/403/404 cleanly and validates non-empty snapshots including symlinked blobs")
    func responseClassificationAndSnapshotValidation() throws {
        let root = try HuggingFaceHubTokenAndRedirectTests.makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        #expect(HubResponse.apiFailure(status: 200, resource: "o/r") == nil)
        guard case .unauthorized(repoId: "o/r", statusCode: 401)? = HubResponse.apiFailure(status: 401, resource: "o/r") else {
            Issue.record("Expected 401 unauthorized")
            return
        }
        guard case .unauthorized(repoId: "o/r", statusCode: 403)? = HubResponse.apiFailure(status: 403, resource: "o/r") else {
            Issue.record("Expected 403 unauthorized")
            return
        }
        guard case .modelNotFound("o/r")? = HubResponse.apiFailure(status: 404, resource: "o/r") else {
            Issue.record("Expected 404 modelNotFound")
            return
        }
        guard case .unauthorized(repoId: "o/r", statusCode: 401)? = HubResponse.fetchFailure(status: 401, ranged: false, resource: "o/r") else {
            Issue.record("Expected fetchFailure 401 unauthorized")
            return
        }

        let missing = root.appendingPathComponent("does-not-exist")
        #expect(throws: HFError.self) { try HubResponse.validateSnapshot(at: missing, repoId: "o/r") }

        let emptyDir = root.appendingPathComponent("empty")
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        #expect(throws: HFError.self) { try HubResponse.validateSnapshot(at: emptyDir, repoId: "o/r") }

        let zeroDir = root.appendingPathComponent("zero")
        try FileManager.default.createDirectory(at: zeroDir, withIntermediateDirectories: true)
        try Data().write(to: zeroDir.appendingPathComponent("config.json"))
        #expect(throws: HFError.self) { try HubResponse.validateSnapshot(at: zeroDir, repoId: "o/r") }

        let blob = root.appendingPathComponent("blob")
        try Data("{\"model_type\":\"qwen3\"}".utf8).write(to: blob)
        let linkedDir = root.appendingPathComponent("linked")
        try FileManager.default.createDirectory(at: linkedDir, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: linkedDir.appendingPathComponent("config.json"), withDestinationURL: blob)
        try HubResponse.validateSnapshot(at: linkedDir, repoId: "o/r")
    }

    @Test("Native snapshot download maps post-metadata HTTP 404 to downloadFailed instead of modelNotFound")
    func nativeSnapshotMapsPostMetadata404ToDownloadFailed() async throws {
        let root = try HuggingFaceHubTokenAndRedirectTests.makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let repoId = "LiquidAI/LFM3-Omni-2B-MLX-4bit"
        let detailsBody = Data(#"{"id":"LiquidAI/LFM3-Omni-2B-MLX-4bit","siblings":[{"rfilename":"config.json","size":16}]}"#.utf8)
        let host = StubURLProtocol.host { request, _ in
            request.url?.path == "/api/models/\(repoId)"
                ? (200, ["Content-Type": "application/json"], detailsBody)
                : (404, ["Content-Type": "application/json"], Data(#"{"error":"Not Found"}"#.utf8))
        }
        let hub = HuggingFaceHub(
            configuration: StubURLProtocol.configuration,
            endpoint: "https://\(host)",
            environment: [:],
            homeDirectory: root
        )
        let error = await #expect(throws: HFError.self) {
            _ = try await hub.downloadSnapshotNative(
                repoId: repoId,
                cacheRoot: root.appendingPathComponent("cache-404")
            ) { _, _, _ in }
        }
        let hfError = try #require(error)
        guard case .downloadFailed(let detail) = hfError else {
            Issue.record("Expected downloadFailed on post-metadata 404, got \(hfError)")
            return
        }
        #expect(detail.contains(repoId))
        #expect(HuggingFaceHub.shouldFallbackFromNativeDownload(hfError))
    }

    @Test("shouldFallbackFromNativeDownload falls back only on transient or transfer errors")
    func nativeFallbackClassification() {
        let fallbackErrors: [any Error] = [
            HFError.downloadFailed("o/r: HTTP 404"),
            HFError.apiError(code: 503),
            HFError.digestMismatch(file: "config.json", expected: "aaa", actual: "bbb"),
            URLError(.timedOut),
        ]
        for error in fallbackErrors {
            #expect(HuggingFaceHub.shouldFallbackFromNativeDownload(error))
        }

        let terminalErrors: [any Error] = [
            CancellationError(),
            URLError(.cancelled),
            HFError.unauthorized(repoId: "o/r", statusCode: 401),
            HFError.unauthorized(repoId: "o/r", statusCode: 403),
            HFError.modelNotFound("o/r"),
            HFError.emptyDownload("o/r"),
            HFError.invalidRepoId("bad/id/extra"),
            HFError.invalidURL,
            HFError.digestMissing("config.json"),
            HFError.unverifiedSnapshot(path: "/tmp/model", files: ["config.json"]),
        ]
        for error in terminalErrors {
            #expect(!HuggingFaceHub.shouldFallbackFromNativeDownload(error))
        }
    }
}
