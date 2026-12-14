import Foundation

package enum HFError: Error, LocalizedError {
    case invalidURL
    case invalidRepoId(String)
    case apiError(code: Int)
    case unauthorized(repoId: String, statusCode: Int)
    case modelNotFound(String)
    case emptyDownload(String)
    case downloadFailed(String)
    case digestMismatch(file: String, expected: String, actual: String)
    case digestMissing(String)
    case unverifiedSnapshot(path: String, files: [String])

    package var isRetryable: Bool {
        switch self {
        case .digestMissing, .unauthorized, .modelNotFound, .invalidURL, .invalidRepoId, .emptyDownload, .unverifiedSnapshot:
            false
        case .apiError, .downloadFailed, .digestMismatch:
            true
        }
    }

    package var errorDescription: String? {
        switch self {
        case .invalidURL:
            return "Invalid HuggingFace URL."
        case .invalidRepoId(let id):
            return "Not a HuggingFace repo id: \(id) (expected owner/name with letters, digits, '-', '_' or '.')"
        case .apiError(let code):
            return "HuggingFace API error: HTTP \(code)"
        case .unauthorized(let repoId, let statusCode):
            if repoId.lowercased().contains("medgemma"),
               let diagnostic = HAIDEFGatedAccessDiagnostic.build(
                   repoId: repoId,
                   statusCode: statusCode,
                   hasToken: statusCode == 403
               ) {
                return diagnostic.formattedMessage
            }
            if statusCode == 403 {
                return "Access denied (HTTP 403) for \(repoId): repository is private or gated. Accept its license on Hugging Face and authenticate with --token, HF_TOKEN, or `hf auth login`."
            }
            return "Unauthorized (HTTP \(statusCode)) for \(repoId): repository is private or requires authentication. Pass --token, set HF_TOKEN, or run `hf auth login`."
        case .modelNotFound(let id):
            return "Model not found: \(id)"
        case .emptyDownload(let id):
            return "Download of \(id) produced no files. Check that the repository exists, is not empty, and that your Hugging Face token has access."
        case .downloadFailed(let file):
            return "Download failed: \(file)"
        case .digestMismatch(let file, let expected, let actual):
            return "Download of \(file) does not match its digest: expected \(expected), got \(actual)"
        case .digestMissing(let file):
            return "The server sent no digest for \(file), and --require-verified refuses a file it cannot verify"
        case .unverifiedSnapshot(let path, let files):
            return "Refusing to load \(path): not verified: \(files.joined(separator: ", ")). Run `basalt models inspect \(path) --verify` to see each file's verdict, or re-download with `basalt models download <repo> --require-verified`"
        }
    }
}

package final class HubAuthRedirects: NSObject, URLSessionTaskDelegate, Sendable {
    package override init() {}

    package func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest
    ) async -> URLRequest? {
        HubRequest.redirected(request, from: task.originalRequest)
    }
}

extension HuggingFaceHub {
    package static func resolvedToken(
        explicit: String? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> String? {
        let directCandidates = [
            explicit,
            environment["HF_TOKEN"],
            environment["HUGGING_FACE_HUB_TOKEN"],
        ]
        for candidate in directCandidates {
            if let token = normalizedToken(candidate) {
                return token
            }
        }
        for url in tokenFileCandidates(environment: environment, homeDirectory: homeDirectory) {
            if let raw = try? String(contentsOf: url, encoding: .utf8),
               let token = normalizedToken(raw) {
                return token
            }
        }
        return nil
    }

    nonisolated func resolveToken(explicit: String? = nil) -> String? {
        Self.resolvedToken(
            explicit: explicit,
            environment: tokenEnvironment ?? ProcessInfo.processInfo.environment,
            homeDirectory: homeDirectory ?? FileManager.default.homeDirectoryForCurrentUser
        )
    }

    private static func normalizedToken(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains(where: \.isNewline) else { return nil }
        return trimmed
    }

    private static func tokenFileCandidates(environment: [String: String], homeDirectory: URL) -> [URL] {
        var urls: [URL] = []
        if let tokenPath = normalizedPath(environment["HF_TOKEN_PATH"]) {
            urls.append(expandedPath(tokenPath, homeDirectory: homeDirectory))
        }
        if let hfHome = normalizedPath(environment["HF_HOME"]) {
            urls.append(expandedPath(hfHome, homeDirectory: homeDirectory).appendingPathComponent("token"))
        }
        urls.append(homeDirectory.appendingPathComponent(".cache/huggingface/token"))
        urls.append(homeDirectory.appendingPathComponent(".huggingface/token"))
        return urls
    }

    private static func normalizedPath(_ raw: String?) -> String? {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty else {
            return nil
        }
        return trimmed
    }

    private static func expandedPath(_ raw: String, homeDirectory: URL) -> URL {
        if raw == "~" { return homeDirectory }
        if raw.hasPrefix("~/") {
            return homeDirectory.appendingPathComponent(String(raw.dropFirst(2)))
        }
        return URL(fileURLWithPath: raw)
    }
}
