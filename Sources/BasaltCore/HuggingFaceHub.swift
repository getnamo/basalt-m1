import CryptoKit
import Foundation

// MARK: — HuggingFace Hub API Client
//
// Docs: https://huggingface.co/docs/hub/api
// Lists mlx-community/gemma-4-* models and downloads safetensors to
// the standard HF cache: ~/.cache/huggingface/hub/models--{org}--{name}/

// MARK: — API Models

package struct HFModelInfo: Codable, Sendable {
    package let id: String
    package let downloads: Int?
    package let likes: Int?
    package let tags: [String]?

    package var org: String  { id.components(separatedBy: "/").first ?? id }
    package var name: String { id.components(separatedBy: "/").last  ?? id }

    // Extracts "4bit" / "8bit" / "nvfp4" / "dq" / "fp8" / "bf16" from the model name
    package var quantization: String {
        let lower = name.lowercased()
        let parts = lower.components(separatedBy: CharacterSet(charactersIn: "-_."))
        
        if parts.contains("nvfp4") || lower.contains("nvfp4") { return "nvfp4" }
        if parts.contains("dq") || lower.contains("-dq") || lower.contains("_dq") { return "dq" }
        if parts.contains("fp8") || lower.contains("fp8") { return "fp8" }
        if parts.contains("bf16") || lower.contains("bf16") { return "bf16" }
        if parts.contains("fp16") || lower.contains("fp16") { return "fp16" }
        if lower.contains("oq4e") { return "oq4e" }
        if lower.contains("oq6e") { return "oq6e" }
        if lower.contains("oq8e") { return "oq8e" }
        
        if let bitTag = parts.last(where: { $0.hasSuffix("bit") }) {
            return bitTag
        }
        if let qTag = parts.first(where: { $0.hasPrefix("q") && $0.count <= 6 && $0 != "qwen" && $0 != "qwen2" && $0 != "qwen3" }) {
            return qTag
        }
        return "unknown"
    }

    // Approximate parameter count from name: e2b→2B, 31b→31B, 27b→27B, 35b→35B
    package var parameterSize: String {
        let lower = name.lowercased()
        let parts = lower.components(separatedBy: CharacterSet(charactersIn: "-_."))
        if let sizeTag = parts.first(where: {
            $0.count <= 6 && $0.hasSuffix("b") && $0 != "it" && $0 != "hub" && $0 != "web" && $0 != "bit" && !$0.hasSuffix("bit")
        }) {
            let digits = sizeTag.filter { $0.isNumber || $0 == "." }
            if !digits.isEmpty { return "\(digits)B" }
        }
        return "?"
    }

    package var formattedDownloads: String {
        guard let d = downloads else { return "—" }
        return d >= 1_000 ? String(format: "%.0fk", Double(d) / 1_000) : "\(d)"
    }
}

package struct HFModelDetails: Codable, Sendable {
    package let id: String
    package let siblings: [HFSibling]?
    package let downloads: Int?
    package let likes: Int?
}

package struct HFSibling: Codable, Sendable {
    package let rfilename: String
    // Present in some responses
    package let size: Int?

    enum CodingKeys: String, CodingKey {
        case rfilename, size
    }
}

// MARK: — Cache

public struct ModelCache: Sendable {
    public static let root: URL = {
        let home = FileManager.default.homeDirectoryForCurrentUser
        return home.appendingPathComponent(".cache/huggingface/hub")
    }()

    /// Resolves the snapshot directory for a repo ID.
    /// Supports both:
    ///  - Standard HF hub layout: refs/main → snapshots/{hash}
    ///  - Gem downloader layout: snapshots/main (direct)
    public static func cacheDir(for repoId: String, root: URL = ModelCache.root) -> URL {
        let sanitized = repoId.replacingOccurrences(of: "/", with: "--")
        let modelRoot = root.appendingPathComponent("models--\(sanitized)")

        // Prefer standard HF hub layout: read refs/main → snapshot hash
        let refsMain = modelRoot.appendingPathComponent("refs/main")
        if let hash = try? String(contentsOf: refsMain, encoding: .utf8)
                            .trimmingCharacters(in: .whitespacesAndNewlines),
           !hash.isEmpty {
            return modelRoot.appendingPathComponent("snapshots/\(hash)")
        }

        // Fallback: Gem downloader writes directly to snapshots/main
        return modelRoot.appendingPathComponent("snapshots/main")
    }

    package static func claudeLocalId(from hfId: String) -> String {
        "claude-local/" + hfId.replacingOccurrences(of: "/", with: "--")
    }

    private static func replaceFirstSeparator(_ raw: String) -> String {
        guard let range = raw.range(of: "--") else { return raw }
        return raw.replacingCharacters(in: range, with: "/")
    }

    package static func hfRepoId(from modelId: String) -> String {
        if modelId.hasPrefix("claude-local/") {
            let body = String(modelId.dropFirst("claude-local/".count))
            return replaceFirstSeparator(body)
        }
        return modelId
    }

    public static func canonicalRepoId(from raw: String) -> String {
        let cleaned = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if cleaned.hasPrefix("claude-local/") {
            return hfRepoId(from: cleaned)
        }
        if cleaned.contains("models--") {
            let parts = cleaned.components(separatedBy: "models--")
            if let last = parts.last?.components(separatedBy: "/").first {
                return replaceFirstSeparator(last)
            }
        }
        if cleaned.hasPrefix("/") || cleaned.hasPrefix("./") {
            let url = URL(fileURLWithPath: cleaned)
            let lastComponent = url.lastPathComponent
            if lastComponent.contains("--") {
                let stripped = lastComponent.hasPrefix("models--")
                    ? String(lastComponent.dropFirst("models--".count))
                    : lastComponent
                return replaceFirstSeparator(stripped)
            }
            return lastComponent
        }
        return cleaned
    }

    public static func isDownloaded(repoId: String) -> Bool {
        let dir = cacheDir(for: repoId)
        let marker = dir.appendingPathComponent("config.json")
        return FileManager.default.fileExists(atPath: marker.path)
    }

    /// True when the directory holds a config.json that actually parses.
    ///
    /// Existence alone is not enough: an interrupted download leaves a truncated
    /// or duplicated config that only fails much later, deep inside model loading.
    public static func hasUsableConfig(at dir: URL) -> Bool {
        config(at: dir) != nil
    }

    public static func config(at dir: URL) -> [String: Any]? {
        json("config.json", at: dir)
    }

    public static func generationConfig(at dir: URL) -> [String: Any]? {
        json("generation_config.json", at: dir)
    }

    private static func json(_ name: String, at dir: URL) -> [String: Any]? {
        guard let data = try? Data(contentsOf: dir.appendingPathComponent(name)) else { return nil }
        return (try? JSONSerialization.jsonObject(with: data, options: .json5Allowed)) as? [String: Any]
    }

    package static let quantFolders = ["4bit", "8bit", "6bit", "2bit", "bf16", "fp16"]

    /// Resolves a repo ID (plus optional quantization subfolder) to a loadable
    /// directory, or nil when nothing usable is cached.
    ///
    /// Shared by `serve` and the benchmark so they cannot disagree about which
    /// weights are being run — the benchmark previously returned the snapshot
    /// root, which for a repo shipping only per-quant subfolders contains no
    /// config.json at all, making those models unbenchmarkable.
    ///
    /// An explicit `quant` is never silently substituted: reporting numbers for
    /// 8-bit when 4-bit was requested would be worse than reporting nothing.
    public static func resolve(repoId: String, quant: String? = nil, root: URL = ModelCache.root) -> URL? {
        if repoId.hasPrefix("/") || repoId.hasPrefix(".") {
            return URL(fileURLWithPath: repoId)
        }
        guard repoId.contains("/") else { return nil }
        if ContainerImageRef.isHuggingFaceReference(repoId) {
            let containerRoot = containerCacheRoot(hubRoot: root)
            return resolveContainerSnapshot(repoId: repoId, root: containerRoot)
        }

        let snapshot = cacheDir(for: repoId, root: root)
        if let quant {
            let target = snapshot.appendingPathComponent(quant)
            return hasUsableConfig(at: target) ? target : nil
        }
        if hasUsableConfig(at: snapshot) { return importedPack(for: repoId, source: snapshot, root: root) ?? snapshot }

        for folder in quantFolders {
            let target = snapshot.appendingPathComponent(folder)
            if hasUsableConfig(at: target) { return target }
        }
        return nil
    }
}

enum HubEvent {
    case fetched(bytes: Int)
    case transferStarted(URL, generation: Int, Task<Void, any Error>)
    case transferFinished(URL, generation: Int)
}

struct HubState: Sendable {
    struct Transfer: Sendable {
        let generation: Int
        let task: Task<Void, any Error>
    }

    var bytesFetched = 0
    var generation = 0
    var transfers: [URL: Transfer] = [:]

    func checkInvariants(after previous: HubState) -> [String] {
        (bytesFetched < previous.bytesFetched ? ["bytesFetched went back from \(previous.bytesFetched) to \(bytesFetched)"] : [])
            + (generation < previous.generation ? ["the generation went back from \(previous.generation) to \(generation)"] : [])
    }

    static func reduce(_ state: HubState, _ event: HubEvent) -> HubState {
        var next = state
        switch event {
        case .fetched(let bytes):
            next.bytesFetched += bytes
        case .transferStarted(let destination, let generation, let task):
            guard state.transfers[destination] == nil, generation > state.generation else { return state }
            next.generation = generation
            next.transfers[destination] = Transfer(generation: generation, task: task)
        case .transferFinished(let destination, let generation):
            guard state.transfers[destination]?.generation == generation else { return state }
            next.transfers[destination] = nil
        }
        return next
    }
}

package actor HuggingFaceHub {
    package typealias Progress = @Sendable (String, Int64, Int64) -> Void

    let session: URLSession
    let baseURL: String
    let apiURL: String
    private let requireVerified: Bool
    let usesCustomProtocols: Bool
    let tokenEnvironment: [String: String]?
    let homeDirectory: URL?
    var state = HubState()
    package var bytesFetched: Int { state.bytesFetched }

    private static let defaultProtocolClassIDs: Set<ObjectIdentifier> = Set(
        (URLSessionConfiguration.default.protocolClasses ?? []).map { ObjectIdentifier($0) }
    )

    package init(
        configuration: URLSessionConfiguration = .default,
        endpoint: String = "https://huggingface.co",
        requireVerified: Bool = false,
        environment: [String: String]? = nil,
        homeDirectory: URL? = nil
    ) {
        self.requireVerified = requireVerified
        self.tokenEnvironment = environment
        self.homeDirectory = homeDirectory
        let configuredIDs = Set((configuration.protocolClasses ?? []).map { ObjectIdentifier($0) })
        self.usesCustomProtocols = !configuredIDs.isSubset(of: Self.defaultProtocolClassIDs)
        baseURL = endpoint
        apiURL = endpoint + "/api"
        let config = configuration
        config.timeoutIntervalForRequest  = 30
        config.timeoutIntervalForResource = 24 * 3600
        session = URLSession(configuration: config)
    }
}

extension HuggingFaceHub {
    package func listModels(
        author: String = "mlx-community",
        search: String = "",
        quant: String? = nil,
        limit: Int = 20
    ) async throws -> [HFModelInfo] {
        guard var components = URLComponents(string: "\(apiURL)/models") else {
            throw HFError.invalidURL
        }
        components.queryItems = [
            .init(name: "author",    value: author),
            .init(name: "search",    value: search),
            .init(name: "sort",      value: "downloads"),
            .init(name: "direction", value: "-1"),
            .init(name: "limit",     value: "\(limit)"),
            .init(name: "library",   value: "mlx"),
        ]
        guard let url = components.url else {
            throw HFError.invalidURL
        }

        let request = HubRequest.file(url, token: resolveToken())
        let (data, response) = try await session.data(for: request, delegate: HubAuthRedirects())
        if let failure = HubResponse.apiFailure(status: (response as? HTTPURLResponse)?.statusCode, resource: author) {
            throw failure
        }
        var models = try JSONDecoder().decode([HFModelInfo].self, from: data)
        if let quant {
            models = models.filter { $0.quantization.lowercased() == quant.lowercased() }
        }
        return models
    }

    package func remoteWeightBytes(repoId: String, token: String? = nil) async throws -> Int64? {
        guard Self.isRepoId(repoId), let url = URL(string: "\(apiURL)/models/\(repoId)?blobs=true") else { throw HFError.invalidRepoId(repoId) }
        let request = HubRequest.file(url, token: resolveToken(explicit: token))
        let (data, response) = try await session.data(for: request, delegate: HubAuthRedirects())
        state = HubState.reduce(state, .fetched(bytes: data.count))
        if let failure = HubResponse.apiFailure(status: (response as? HTTPURLResponse)?.statusCode, resource: repoId) { throw failure }
        return Self.weightBytes(try JSONDecoder().decode(HFModelDetails.self, from: data))
    }

    package static func weightBytes(_ details: HFModelDetails) -> Int64? {
        let total = (details.siblings ?? []).filter { ["safetensors", "aimodel", "mlirb"].contains(($0.rfilename as NSString).pathExtension) }.reduce(Int64(0)) { $0 + Int64($1.size ?? 0) }
        return total > 0 ? total : nil
    }

    package func modelDetails(repoId: String, token: String? = nil) async throws -> HFModelDetails {
        guard Self.isRepoId(repoId), let url = URL(string: "\(apiURL)/models/\(repoId)") else {
            throw HFError.invalidRepoId(repoId)
        }
        let req = HubRequest.file(url, token: resolveToken(explicit: token))
        let (data, response) = try await session.data(for: req, delegate: HubAuthRedirects())
        state = HubState.reduce(state, .fetched(bytes: data.count))
        if let failure = HubResponse.apiFailure(status: (response as? HTTPURLResponse)?.statusCode, resource: repoId) {
            throw failure
        }
        return try JSONDecoder().decode(HFModelDetails.self, from: data)
    }

    package func treeDigests(repoId: String, revision: String, token: String? = nil) async throws -> [String: HubDigest] {
        guard Self.isRepoId(repoId), let encoded = revision.addingPercentEncoding(withAllowedCharacters: .alphanumerics),
              let url = URL(string: "\(apiURL)/models/\(repoId)/tree/\(encoded)?recursive=true") else {
            throw HFError.invalidRepoId(repoId)
        }
        let req = HubRequest.file(url, token: resolveToken(explicit: token))
        let (data, response) = try await session.data(for: req, delegate: HubAuthRedirects())
        state = HubState.reduce(state, .fetched(bytes: data.count))
        if let failure = HubResponse.apiFailure(status: (response as? HTTPURLResponse)?.statusCode, resource: repoId) { throw failure }
        let entries = try JSONDecoder().decode([HubTreeEntry].self, from: data)
        return Dictionary(entries.compactMap { entry in entry.digest.map { (entry.path, $0) } }, uniquingKeysWith: { first, _ in first })
    }

    package func fetch(repoId: String, path: String, range: ClosedRange<Int>? = nil, token: String? = nil) async throws -> (data: Data, fileSize: Int64) {
        guard Self.isRepoId(repoId), Self.isRelativePath(path),
              let url = HubRequest.resolveURL(endpoint: baseURL, repoId: repoId, path: path) else {
            throw HFError.invalidRepoId("\(repoId)/\(path)")
        }
        let request = HubRequest.file(url, token: resolveToken(explicit: token), range: range.map(HubRequest.rangeHeader))
        let (bytes, response) = try await session.bytes(for: request, delegate: HubAuthRedirects())
        let http = response as? HTTPURLResponse
        if let failure = HubResponse.fetchFailure(status: http?.statusCode, ranged: range != nil, resource: "\(repoId)/\(path)") {
            bytes.task.cancel()
            throw failure
        }
        var data = Data()
        for try await byte in bytes.prefix(range?.count ?? .max) { data.append(byte) }
        state = HubState.reduce(state, .fetched(bytes: data.count))
        let total = HubResponse.totalSize(contentRange: http?.value(forHTTPHeaderField: "Content-Range"))
        return (data, range == nil ? Int64(data.count) : total ?? -1)
    }

    package func safetensorsHeader(repoId: String, path: String) async throws -> Result<ModelInspector.SafetensorsHeader, ModelInspector.ShardProblem> {
        let (prefix, fileSize) = try await fetch(repoId: repoId, path: path, range: 0 ... 7)
        guard let length = ModelInspector.safetensorsHeaderLength(prefix, fileSize: fileSize) else {
            return .failure(.malformedHeader)
        }
        let (header, _) = try await fetch(repoId: repoId, path: path, range: 8 ... 7 + length)
        guard header.count == length else { return .failure(.malformedHeader) }
        return ModelInspector.parseSafetensorsHeader(header, fileSize: fileSize)
    }
}

extension HuggingFaceHub {
    static let copyChunkBytes = 4 * 1024 * 1024

    package func download(
        repoId: String,
        subfolder: String? = nil,
        token: String? = nil,
        cacheRoot: URL = ModelCache.root,
        onFile: @escaping Progress
    ) async throws -> URL {
        let resolvedToken = resolveToken(explicit: token)
        if !usesCustomProtocols, !requireVerified, baseURL == "https://huggingface.co" {
            let nativeDir: URL?
            do {
                nativeDir = try await downloadSnapshotNative(
                    repoId: repoId, subfolder: subfolder, token: resolvedToken, cacheRoot: cacheRoot, onFile: onFile
                )
            } catch where Self.shouldFallbackFromNativeDownload(error) {
                HubSidecar.logger.warn("Native snapshot download failed for \(repoId) (\(error.localizedDescription)); falling back to URLSession downloader")
                nativeDir = nil
            }
            if let nativeDir { return try await addingCompanionFiles(to: nativeDir) }
        }
        return try await downloadViaURLSession(
            repoId: repoId, subfolder: subfolder, token: resolvedToken, cacheRoot: cacheRoot, onFile: onFile
        )
    }

    private func downloadViaURLSession(
        repoId: String, subfolder: String?, token: String?, cacheRoot: URL, onFile: @escaping Progress
    ) async throws -> URL {
        let details = try await modelDetails(repoId: repoId, token: token)
        let targetName = subfolder.map { "\(repoId)/\($0)" } ?? repoId
        let siblings = details.siblings ?? []
        let filesToDownload = HubRequest.downloadable(siblings.map(\.rfilename), subfolder: subfolder)
        guard !filesToDownload.isEmpty else {
            throw HFError.emptyDownload(targetName)
        }

        let destDir = ModelCache.cacheDir(for: repoId, root: cacheRoot)
        try FileManager.default.createDirectory(at: destDir, withIntermediateDirectories: true)

        let sizeByName = Dictionary(
            siblings.compactMap { sib in sib.size.map { (sib.rfilename, Int64($0)) } },
            uniquingKeysWith: { first, _ in first }
        )
        for filename in filesToDownload {
            if let known = sizeByName[filename], known > 0 {
                onFile(filename, 0, known)
            }
        }

        try await withThrowingTaskGroup(of: Void.self) { group in
            var active = 0
            for filename in filesToDownload {
                while active >= 4 {
                    if try await group.next() != nil { active -= 1 }
                }
                group.addTask {
                    guard let url = HubRequest.resolveURL(endpoint: self.baseURL, repoId: repoId, path: filename) else {
                        throw HFError.downloadFailed(filename)
                    }
                    let file = HubFile(name: filename, url: url, destination: destDir.appendingPathComponent(filename), repoId: repoId)
                    try await self.transfer(file, token: token, onProgress: onFile)
                }
                active += 1
            }
            for try await _ in group {}
        }
        let targetDir = subfolder.map { destDir.appendingPathComponent($0) } ?? destDir
        try HubResponse.validateSnapshot(at: targetDir, repoId: targetName)
        return try await addingCompanionFiles(to: targetDir)
    }

    private func transfer(_ file: HubFile, token: String?, onProgress: @escaping Progress) async throws {
        let joined = state.transfers[file.destination] != nil
        let task = transferTask(file, token: token, onProgress: onProgress)
        try await withTaskCancellationHandler { try await task.value } onCancel: { if !joined { task.cancel() } }
        if joined {
            let size = try Self.fileSize(at: file.destination)
            onProgress(file.name, size, size)
        }
    }

    func transferTask(_ file: HubFile, token: String?, onProgress: @escaping Progress) -> Task<Void, any Error> {
        if let running = state.transfers[file.destination] { return running.task }
        let generation = state.generation + 1
        let task = Task {
            defer { state = HubState.reduce(state, .transferFinished(file.destination, generation: generation)) }
            try await downloadWithRetry(file, token: token, onProgress: onProgress)
        }
        state = HubState.reduce(state, .transferStarted(file.destination, generation: generation, task))
        return task
    }
}

extension HuggingFaceHub {
    private func downloadWithRetry(_ file: HubFile, token: String?, onProgress: @escaping Progress) async throws {
        var attempt = 1
        while true {
            do {
                return try await downloadFileWithResume(file, token: token, onProgress: onProgress)
            } catch let error as HFError where !error.isRetryable {
                throw error
            } catch {
                guard let delay = HubRetry.delay(afterFailedAttempt: attempt) else { throw error }
                try await Task.sleep(for: delay)
                attempt += 1
            }
        }
    }

    func downloadFileWithResume(_ file: HubFile, token: String?, onProgress: @escaping Progress) async throws {
        let fileManager = FileManager.default
        let authToken = resolveToken(explicit: token)
        let resource = file.repoId ?? file.name
        let head = HubRequest.file(file.url, token: authToken, method: "HEAD")
        let (_, headResponse) = try await session.data(for: head, delegate: HubHeadRedirects())
        if let failure = HubResponse.headFailure(headResponse, resource: resource) { throw failure }
        let remoteSize = HubResponse.remoteSize(headResponse)
        let digest = HubDigest(headResponse)
        if digest == nil, requireVerified { throw HFError.digestMissing(file.name) }
        try fileManager.createDirectory(at: file.destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        let existingSize = try Self.fileSize(at: file.destination)
        var plan = HubTransferPlan(existingSize: existingSize, remoteSize: remoteSize)
        if plan == .skip, let digest, try !digest.verifyExisting(file) { plan = .startNew }
        if case .resume = plan, (try? file.destination.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == true { plan = .startNew }

        switch plan {
        case .skip:
            if digest == nil { HubSidecar.logger.warn("unverified \(file.name): the server sent no digest") }
            onProgress(file.name, remoteSize, remoteSize)
            return
        case .startNew where fileManager.fileExists(atPath: file.destination.path):
            try fileManager.removeItem(at: file.destination)
        case .startNew, .resume:
            break
        }

        var hasher = try digest?.streamingHasher(prefix: plan.offset > 0 ? file.destination : nil)
        let request = HubRequest.file(file.url, token: authToken, range: plan.rangeHeader)
        let (tempURL, response) = try await session.download(for: request, delegate: HubAuthRedirects())
        defer { try? fileManager.removeItem(at: tempURL) }
        let http = response as? HTTPURLResponse
        if let failure = HubResponse.transferFailure(status: http?.statusCode, expected: plan.expectedStatus, resource: resource, file: file.name) {
            try? fileManager.removeItem(at: file.destination)
            throw failure
        }
        try saveChunkedTempFile(
            from: tempURL,
            to: file,
            plan: plan,
            contentLength: http?.expectedContentLength ?? -1,
            hasher: &hasher,
            onProgress: onProgress
        )
        try HubDigest.verifyDownload(file, digest: digest, streamed: hasher, remoteSize: remoteSize)
    }

    private func saveChunkedTempFile(
        from tempURL: URL,
        to file: HubFile,
        plan: HubTransferPlan,
        contentLength: Int64,
        hasher: inout SHA256?,
        onProgress: @escaping Progress
    ) throws {
        if plan.offset == 0 {
            FileManager.default.createFile(atPath: file.destination.path, contents: nil)
        }
        let reader = try FileHandle(forReadingFrom: tempURL)
        defer { try? reader.close() }
        let writer = try FileHandle(forWritingTo: file.destination)
        if plan.offset > 0 { try writer.seekToEnd() }
        defer { try? writer.close() }

        let totalSize = plan.totalSize(contentLength: contentLength)
        var downloaded = plan.offset
        while let chunk = try reader.read(upToCount: Self.copyChunkBytes), !chunk.isEmpty {
            try writer.write(contentsOf: chunk)
            hasher?.update(data: chunk)
            downloaded += Int64(chunk.count)
            onProgress(file.name, downloaded, totalSize)
        }
        if downloaded == plan.offset { onProgress(file.name, downloaded, totalSize) }
    }

    private static func fileSize(at url: URL) throws -> Int64 {
        guard FileManager.default.fileExists(atPath: url.path) else { return 0 }
        return try FileManager.default.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)[.size] as? Int64 ?? 0
    }

    package static func isRepoId(_ id: String) -> Bool {
        let parts = id.split(separator: "/", omittingEmptySubsequences: false)
        return (1 ... 2).contains(parts.count) && parts.allSatisfy { part in
            !part.isEmpty && part.first != "." && part.count <= 96
                && part.unicodeScalars.allSatisfy { CharacterSet.alphanumerics.contains($0) && $0.isASCII || "-_.".unicodeScalars.contains($0) }
        }
    }

    package static func isRelativePath(_ path: String) -> Bool {
        let parts = path.split(separator: "/", omittingEmptySubsequences: false)
        return !path.contains("\\") && !path.contains("\0") && parts.allSatisfy { !$0.isEmpty && $0 != "." && $0 != ".." }
    }
}
