import Darwin
import Foundation

public enum VerifyPathPolicy: Sendable {
    public static func defaultAllowedRoots(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> [URL] {
        var roots: [URL] = [
            FileManager.default.homeDirectoryForCurrentUser.appending(path: ".cache/huggingface/hub"),
            FileManager.default.homeDirectoryForCurrentUser.appending(path: ".basalt"),
        ]
        if let env = environment["BASALT_VERIFY_ALLOWED_ROOTS"], !env.isEmpty {
            for part in env.split(separator: ":") {
                let trimmed = String(part).trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    let expanded = (trimmed as NSString).expandingTildeInPath
                    roots.append(URL(fileURLWithPath: expanded))
                }
            }
        }
        return roots
    }

    public static func cliAllowedRoots(
        modelPath: String,
        corpusPath: String?,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> [URL] {
        var roots = defaultAllowedRoots(environment: environment)
        let modelURL = URL(fileURLWithPath: (modelPath as NSString).expandingTildeInPath).standardizedFileURL
        roots.append(modelURL.deletingLastPathComponent())
        if let corpusPath {
            let corpusURL = URL(fileURLWithPath: (corpusPath as NSString).expandingTildeInPath).standardizedFileURL
            roots.append(corpusURL.deletingLastPathComponent())
        }
        return roots
    }

    public static func isContained(_ canonicalPath: String, under canonicalRoots: [String]) -> Bool {
        guard !canonicalRoots.isEmpty else { return false }
        return canonicalRoots.contains { root in
            let prefix = root.hasSuffix("/") ? root : root + "/"
            return canonicalPath == root || canonicalPath.hasPrefix(prefix)
        }
    }

    public static func validateRegularFilePath(
        _ rawPath: String,
        allowedRoots: [URL],
        maxBytes: Int = VerifyLimits.maxCorpusBytes
    ) throws(BasaltError) -> String {
        let opened = try openVerified(rawPath, allowedRoots: allowedRoots, expectedMode: S_IFREG, maxBytes: maxBytes)
        _ = Darwin.close(opened.fd)
        return opened.canonicalPath
    }

    public static func readRegularFile(
        _ rawPath: String,
        allowedRoots: [URL],
        maxBytes: Int = VerifyLimits.maxCorpusBytes
    ) throws(BasaltError) -> Data {
        let opened = try openVerified(rawPath, allowedRoots: allowedRoots, expectedMode: S_IFREG, maxBytes: maxBytes)
        defer { _ = Darwin.close(opened.fd) }
        return try readBounded(fd: opened.fd, sizeHint: opened.size, maxBytes: maxBytes)
    }

    public static func resolveCheckpointInput(_ rawPath: String) -> String {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard isSafeHFRepoId(trimmed) else { return rawPath }
        let expanded = (trimmed as NSString).expandingTildeInPath
        if FileManager.default.fileExists(atPath: expanded) { return rawPath }
        return ModelCache.resolve(repoId: trimmed)?.path ?? rawPath
    }

    public static func validateCheckpointDirectory(
        _ rawPath: String,
        allowedRoots: [URL]
    ) throws(BasaltError) -> String {
        let resolved = resolveCheckpointInput(rawPath)
        let opened = try openVerified(resolved, allowedRoots: allowedRoots, expectedMode: S_IFDIR, maxBytes: Int.max)
        _ = Darwin.close(opened.fd)
        return opened.canonicalPath
    }

    fileprivate struct OpenedEntry {
        let fd: Int32
        let canonicalPath: String
        let size: Int
    }
}

private extension VerifyPathPolicy {
    private static func openVerified(
        _ rawPath: String,
        allowedRoots: [URL],
        expectedMode: mode_t,
        maxBytes: Int
    ) throws(BasaltError) -> OpenedEntry {
        let expanded = try sanitizeRawPath(rawPath, allowedRoots: allowedRoots)
        let canonicalRoots = allowedRoots.map { $0.resolvingSymlinksInPath().standardizedFileURL.path }
        let canonicalTarget = URL(fileURLWithPath: expanded).resolvingSymlinksInPath().standardizedFileURL.path
        guard isContained(canonicalTarget, under: canonicalRoots) else {
            throw .invalidRequestStructure(details: "verify: path outside allowed roots")
        }
        var lst = stat()
        if Darwin.lstat(expanded, &lst) == 0, (lst.st_mode & S_IFMT) == S_IFLNK {
            throw .invalidRequestStructure(details: "verify: symbolic links are not permitted")
        }
        guard let relative = matchRelativeComponents(expanded: expanded, allowedRoots: allowedRoots, canonicalTarget: canonicalTarget) else {
            throw .invalidRequestStructure(details: "verify: path escapes allowed root boundary")
        }
        let fd = try openNoFollowWalk(rootPath: relative.rootCanonical, components: relative.components)
        do throws(BasaltError) {
            var st = stat()
            guard Darwin.fstat(fd, &st) == 0 else {
                throw .invalidRequestStructure(details: "verify: cannot stat path")
            }
            guard (st.st_mode & S_IFMT) == expectedMode else {
                let kind = expectedMode == S_IFREG ? "regular file" : "directory"
                throw .invalidRequestStructure(details: "verify: path must be a \(kind)")
            }
            if expectedMode == S_IFREG {
                guard st.st_size >= 0, st.st_size <= Int64(maxBytes) else {
                    throw .invalidRequestStructure(details: "verify: file exceeds \(maxBytes) byte cap")
                }
            }
            return OpenedEntry(fd: fd, canonicalPath: canonicalTarget, size: Int(max(0, st.st_size)))
        } catch {
            _ = Darwin.close(fd)
            throw error
        }
    }

    static func sanitizeRawPath(_ rawPath: String, allowedRoots: [URL]) throws(BasaltError) -> String {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw .invalidRequestStructure(details: "verify: path cannot be empty")
        }
        guard !allowedRoots.isEmpty else {
            throw .invalidRequestStructure(details: "verify: allowedRoots is empty (fail-closed)")
        }
        let expanded = (trimmed as NSString).expandingTildeInPath
        guard !expanded.isEmpty, !expanded.contains("\0") else {
            throw .invalidRequestStructure(details: "verify: path cannot be empty")
        }
        return URL(fileURLWithPath: expanded).standardizedFileURL.path
    }

    static func matchRelativeComponents(
        expanded: String,
        allowedRoots: [URL],
        canonicalTarget _: String
    ) -> (rootCanonical: String, components: [String])? {
        for root in allowedRoots {
            let rootStd = root.standardizedFileURL.path
            let rootCan = root.resolvingSymlinksInPath().standardizedFileURL.path
            for candidateRoot in [rootStd, rootCan] {
                let prefix = candidateRoot.hasSuffix("/") ? candidateRoot : candidateRoot + "/"
                if expanded == candidateRoot {
                    return (rootCan, [])
                }
                if expanded.hasPrefix(prefix) {
                    let tail = String(expanded.dropFirst(prefix.count))
                    let parts = tail.split(separator: "/").map(String.init)
                    if parts.contains("..") { return nil }
                    return (rootCan, parts)
                }
            }
        }
        return matchCanonicalRootPrefix(expanded: expanded, allowedRoots: allowedRoots)
    }

    static func matchCanonicalRootPrefix(
        expanded: String,
        allowedRoots: [URL]
    ) -> (rootCanonical: String, components: [String])? {
        let canonicalRoots = Set(allowedRoots.map { $0.resolvingSymlinksInPath().standardizedFileURL.path })
        let parts = expanded.split(separator: "/").map(String.init)
        guard !parts.contains("..") else { return nil }
        for prefixCount in 0 ... parts.count {
            let prefixPath = prefixCount == 0 ? "/" : "/" + parts.prefix(prefixCount).joined(separator: "/")
            let prefixCan = URL(fileURLWithPath: prefixPath).resolvingSymlinksInPath().standardizedFileURL.path
            if canonicalRoots.contains(prefixCan) {
                return (prefixCan, Array(parts.dropFirst(prefixCount)))
            }
        }
        return nil
    }

    static func isSafeHFRepoId(_ raw: String) -> Bool {
        guard !raw.isEmpty, !raw.contains("\0"),
              !raw.hasPrefix("/"), !raw.hasPrefix("."), !raw.hasPrefix("~"), !raw.contains("..") else {
            return false
        }
        let parts = raw.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2 || parts.count == 3 else { return false }
        return parts.allSatisfy { !$0.isEmpty && $0 != "." && $0 != ".." }
    }
}

private extension VerifyPathPolicy {
    static func openNoFollowWalk(rootPath: String, components: [String]) throws(BasaltError) -> Int32 {
        var currentFD = Darwin.open(rootPath, O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        if currentFD < 0 {
            throw .invalidRequestStructure(details: "verify: cannot open allowed root: \(String(cString: strerror(errno)))")
        }
        if components.isEmpty {
            return currentFD
        }
        for (index, component) in components.enumerated() {
            let isLast = index == components.count - 1
            let flags = isLast ? (O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC) : (O_RDONLY | O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC)
            let nextFD = Darwin.openat(currentFD, component, flags)
            _ = Darwin.close(currentFD)
            if nextFD < 0 {
                let code = errno
                let detail = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
                throw .invalidRequestStructure(details: "verify: cannot open path: \(detail)")
            }
            currentFD = nextFD
        }
        return currentFD
    }

    static func readBounded(fd: Int32, sizeHint: Int, maxBytes: Int) throws(BasaltError) -> Data {
        var out = Data()
        out.reserveCapacity(min(sizeHint, maxBytes))
        var buffer = [UInt8](repeating: 0, count: 65_536)
        while true {
            let remaining = maxBytes - out.count
            let toRead = min(buffer.count, remaining + 1)
            let count = buffer.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.read(fd, base, toRead)
            }
            if count > 0 {
                guard out.count + count <= maxBytes else {
                    throw .invalidRequestStructure(details: "verify: file exceeds \(maxBytes) byte cap")
                }
                out.append(buffer, count: count)
            } else if count == 0 {
                break
            } else if errno == EINTR || errno == EAGAIN {
                continue
            } else {
                throw .invalidRequestStructure(details: "verify: read failed: \(String(cString: strerror(errno)))")
            }
        }
        return out
    }
}
