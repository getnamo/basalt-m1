import Foundation

public enum ContainerReferenceError: Error, Sendable, LocalizedError, Equatable {
    case emptyReference
    case invalidRegistry(String)
    case nonLowercaseRepository(String)
    case invalidRepositoryPath(String)
    case invalidTag(String)
    case invalidDigest(String)
    case missingHuggingFaceNamespace(String)

    public var errorDescription: String? {
        switch self {
        case .emptyReference:
            "Container reference cannot be empty."
        case .invalidRegistry(let registry):
            "Invalid container registry host '\(registry)'."
        case .nonLowercaseRepository(let repo):
            "Container repository '\(repo)' must be lowercase."
        case .invalidRepositoryPath(let repo):
            "Invalid container repository path '\(repo)'."
        case .invalidTag(let tag):
            "Invalid container tag '\(tag)'."
        case .invalidDigest(let digest):
            "Invalid container digest '\(digest)' (expected sha256:<64 hex> or sha512:<128 hex>)."
        case .missingHuggingFaceNamespace(let repo):
            "Hugging Face container reference '\(repo)' must use <org>/<repo>."
        }
    }
}

public struct ContainerImageRef: Sendable, Hashable, Codable, CustomStringConvertible {
    public static let defaultHuggingFaceRegistry = "cr.hf.co"
    public static let huggingFaceHubHost = "huggingface.co"

    public let registry: String
    public let repository: String
    public let tag: String?
    public let digest: String?

    public init(registry: String, repository: String, tag: String? = "latest", digest: String? = nil) throws(ContainerReferenceError) {
        let normalizedRegistry = registry.lowercased()
        guard Self.isValidRegistryHost(normalizedRegistry) else {
            throw .invalidRegistry(registry)
        }
        try Self.validateRepository(repository, registry: normalizedRegistry)
        if let tag {
            guard Self.isValidTag(tag) else { throw .invalidTag(tag) }
        }
        if let digest {
            guard Self.isValidDigest(digest) else { throw .invalidDigest(digest) }
        }
        self.registry = normalizedRegistry
        self.repository = repository
        self.tag = digest == nil ? (tag ?? "latest") : tag
        self.digest = digest
    }

    public var reference: String { digest ?? tag ?? "latest" }
    public var isHuggingFace: Bool { registry == Self.defaultHuggingFaceRegistry }
    public var isPinnedDigest: Bool { digest != nil }

    public var canonical: String {
        var base = "\(registry)/\(repository)"
        if let tag { base += ":\(tag)" }
        if let digest { base += "@\(digest)" }
        return base
    }

    public var description: String { canonical }

    public var hubNamespaceAndName: (namespace: String, name: String)? {
        let parts = repository.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        guard parts.count == 2, parts.allSatisfy({ !$0.isEmpty }) else { return nil }
        return (parts[0], parts[1])
    }

    public var cacheKey: String {
        let refPart = (digest ?? tag ?? "latest").replacingOccurrences(of: ":", with: "_")
        let repoPart = repository.replacingOccurrences(of: "/", with: "__")
        let hostPart = registry.replacingOccurrences(of: ":", with: "_")
        return "\(hostPart)--\(repoPart)--\(refPart)"
    }

    public func registryBaseURL(preferredScheme: String? = nil) -> URL? {
        let scheme = preferredScheme ?? (Self.isLoopbackRegistry(registry) ? "http" : "https")
        return URL(string: "\(scheme)://\(registry)")
    }

    public static func isHuggingFaceReference(_ raw: String) -> Bool {
        let trimmed = stripKnownScheme(raw.trimmingCharacters(in: .whitespacesAndNewlines))
        return trimmed.lowercased().hasPrefix("\(defaultHuggingFaceRegistry)/")
    }

    public static func parse(_ raw: String, defaultRegistry: String = defaultHuggingFaceRegistry) throws(ContainerReferenceError) -> ContainerImageRef {
        let trimmed = stripKnownScheme(raw.trimmingCharacters(in: .whitespacesAndNewlines))
        guard !trimmed.isEmpty,
              !trimmed.contains(where: { $0.isWhitespace || $0 == "\\" || $0 == "?" || $0 == "#" || $0 == "%" }) else {
            throw trimmed.isEmpty ? .emptyReference : .invalidRepositoryPath(raw)
        }
        let (pathPart, tagPart, digestPart) = try splitNameTagDigest(trimmed)
        let (registry, repository) = try splitRegistryAndRepo(pathPart, defaultRegistry: defaultRegistry)
        return try ContainerImageRef(registry: registry, repository: repository, tag: tagPart, digest: digestPart)
    }

    private static func stripKnownScheme(_ raw: String) -> String {
        if raw.hasPrefix("oci://") { return String(raw.dropFirst(6)) }
        if raw.hasPrefix("https://") { return String(raw.dropFirst(8)) }
        if raw.hasPrefix("http://") { return String(raw.dropFirst(7)) }
        return raw
    }

    private static func splitNameTagDigest(_ input: String) throws(ContainerReferenceError) -> (String, String?, String?) {
        var rest = input
        var digest: String?
        if let atIdx = rest.firstIndex(of: "@") {
            digest = String(rest[rest.index(after: atIdx)...])
            rest = String(rest[..<atIdx])
            guard !digest!.isEmpty, !digest!.contains("@") else {
                throw .invalidDigest(digest ?? "")
            }
        }
        let lastSlash = rest.lastIndex(of: "/")
        let colonAfterSlash = rest.lastIndex(of: ":").flatMap { idx in
            (lastSlash == nil || idx > lastSlash!) ? idx : nil
        }
        var tag: String?
        if let colonIdx = colonAfterSlash {
            tag = String(rest[rest.index(after: colonIdx)...])
            rest = String(rest[..<colonIdx])
            if tag!.isEmpty { throw .invalidTag("") }
        }
        return (rest, tag, digest)
    }

    private static func splitRegistryAndRepo(_ path: String, defaultRegistry: String) throws(ContainerReferenceError) -> (String, String) {
        guard !path.hasPrefix("/"), !path.hasSuffix("/"), !path.contains("//") else {
            throw .invalidRepositoryPath(path)
        }
        let segments = path.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        guard segments.count >= 2 else {
            throw .invalidRepositoryPath(path)
        }
        let first = segments[0]
        let looksLikeHost = first.contains(".") || first.contains(":") || first.lowercased() == "localhost"
        if looksLikeHost {
            let repo = segments.dropFirst().joined(separator: "/")
            return (first, repo)
        }
        return (defaultRegistry, path)
    }

    public static func validateRepository(_ repository: String, registry: String) throws(ContainerReferenceError) {
        guard !repository.isEmpty,
              !repository.hasPrefix("/"),
              !repository.hasSuffix("/"),
              !repository.contains("//") else {
            throw .invalidRepositoryPath(repository)
        }
        if repository.contains(where: { $0.isUppercase }) {
            throw .nonLowercaseRepository(repository)
        }
        let segments = repository.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        if registry == defaultHuggingFaceRegistry, segments.count != 2 {
            throw .missingHuggingFaceNamespace(repository)
        }
        for segment in segments {
            guard segment != ".", segment != "..", isValidRepoSegment(segment) else {
                throw .invalidRepositoryPath(repository)
            }
        }
    }

    static func isLoopbackRegistry(_ registry: String) -> Bool {
        let host = hostWithoutPort(registry).lowercased()
        return host == "localhost" || host == "127.0.0.1" || host == "::1" || host == "[::1]"
    }

    private static func hostWithoutPort(_ registry: String) -> String {
        if registry.hasPrefix("["), let end = registry.firstIndex(of: "]") {
            return String(registry[...end])
        }
        if let colon = registry.lastIndex(of: ":"), !registry[..<colon].contains(":") {
            return String(registry[..<colon])
        }
        return registry
    }

    private static func isValidRegistryHost(_ registry: String) -> Bool {
        guard !registry.isEmpty, !registry.contains(".."), !registry.contains("/") else { return false }
        let host = hostWithoutPort(registry)
        guard !host.isEmpty else { return false }
        if host.count < registry.count {
            let portStr = String(registry.dropFirst(host.count + 1))
            guard let port = Int(portStr), (1...65535).contains(port) else { return false }
        }
        if host.hasPrefix("[") && host.hasSuffix("]") { return true }
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: ".-"))
        return host.unicodeScalars.allSatisfy(allowed.contains)
    }

    private static func isValidRepoSegment(_ segment: String) -> Bool {
        let pattern = #"^[a-z0-9]+(?:(?:[._]|__|[-]+)[a-z0-9]+)*$"#
        return segment.range(of: pattern, options: .regularExpression) != nil
    }

    private static func isValidTag(_ tag: String) -> Bool {
        guard tag.count <= 128 else { return false }
        let pattern = #"^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$"#
        return tag.range(of: pattern, options: .regularExpression) != nil
    }

    public static func isValidDigest(_ digest: String) -> Bool {
        let parts = digest.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false).map(String.init)
        guard parts.count == 2 else { return false }
        let expectedLen: Int
        switch parts[0] {
        case "sha256": expectedLen = 64
        case "sha512": expectedLen = 128
        default: return false
        }
        return parts[1].count == expectedLen && parts[1].unicodeScalars.allSatisfy {
            ("0"..."9").contains($0) || ("a"..."f").contains($0)
        }
    }
}
