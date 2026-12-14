import Foundation
import BasaltCore

extension HarnessExperienceLibrary {
    public var stagedURL: URL { rootDirectory.appendingPathComponent("staged.json") }

    @discardableResult
    public func promote(id: String) async throws -> HarnessKnowledgeEntry {
        try await transitionStatus(.promoted, for: id)
    }

    @discardableResult
    public func demote(id: String) async throws -> HarnessKnowledgeEntry {
        try await transitionStatus(.staged, for: id)
    }

    @discardableResult
    public func discard(id: String) async throws -> HarnessKnowledgeEntry {
        try await onWriterQueue { try withLock {
            var state = try loadCombinedEntries(quarantineCorrupt: false)
            let all = state.promoted + state.staged
            let index = try Self.entryIndex(for: id, in: all)
            let target = all[index]
            guard target.status == .staged else {
                throw HarnessLibraryError.invalidArgument("entry '\(id)' is promoted; demote before discarding")
            }
            let dirs = try validatedEntryDirectories(domain: target.domain, slug: target.slug)
            try assertNoSymlinkInsideRoot(dirs.taskDir)
            state.staged.removeAll { $0.domain == target.domain && $0.slug == target.slug }
            try writeOwnerOnlyAtomic(try Self.encoder.encode(state.staged), to: stagedURL)
            if state.hadLegacyStagedInEntries {
                try writeOwnerOnlyAtomic(try Self.encoder.encode(state.promoted), to: entriesURL)
            }
            if FileManager.default.fileExists(atPath: dirs.taskDir.path) {
                try? FileManager.default.removeItem(at: dirs.taskDir)
            }
            return target
        } }
    }

    static func entryIndex(for rawId: String, in entries: [HarnessKnowledgeEntry]) throws -> Int {
        let id = rawId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !id.isEmpty else { throw HarnessLibraryError.invalidArgument("entry id must not be empty") }
        let matches = id.contains("/")
            ? entries.indices.filter { "\(entries[$0].domain)/\(entries[$0].slug)" == id }
            : entries.indices.filter { entries[$0].slug == id }
        if matches.isEmpty { throw HarnessLibraryError.notFound("entry '\(id)' not found") }
        if matches.count > 1 { throw HarnessLibraryError.invalidArgument("ambiguous entry id '\(id)'; qualify as <domain>/<slug>") }
        return matches[0]
    }

    private func transitionStatus(_ status: HarnessKnowledgeStatus, for id: String) async throws -> HarnessKnowledgeEntry {
        try await onWriterQueue { try withLock {
            var state = try loadCombinedEntries(quarantineCorrupt: false)
            let all = state.promoted + state.staged
            let index = try Self.entryIndex(for: id, in: all)
            var updated = all[index]
            let alreadySettled = updated.status == status && !state.hadLegacyStagedInEntries
            if alreadySettled { return updated }
            updated.status = status
            state.promoted.removeAll { $0.domain == updated.domain && $0.slug == updated.slug }
            state.staged.removeAll { $0.domain == updated.domain && $0.slug == updated.slug }
            if status == .promoted {
                state.promoted.append(updated)
            } else {
                state.staged.append(updated)
            }
            try persistTransition(promoted: state.promoted, staged: state.staged, updated: updated)
            return updated
        } }
    }

    private func persistTransition(
        promoted: [HarnessKnowledgeEntry], staged: [HarnessKnowledgeEntry], updated: HarnessKnowledgeEntry
    ) throws {
        let encodedPromoted = try Self.encoder.encode(promoted)
        let encodedStaged = try Self.encoder.encode(staged)
        guard encodedPromoted.count + encodedStaged.count <= limits.maxLibraryBytes else {
            throw HarnessLibraryError.full("library would exceed \(limits.maxLibraryBytes) bytes")
        }
        let dirs = try validatedEntryDirectories(domain: updated.domain, slug: updated.slug)
        try writeOwnerOnlyAtomic(encodedPromoted, to: entriesURL)
        try writeOwnerOnlyAtomic(encodedStaged, to: stagedURL)
        if FileManager.default.fileExists(atPath: dirs.taskDir.path) {
            try writeOwnerOnlyAtomic(
                Data(Self.renderExperience(updated).utf8),
                to: dirs.taskDir.appendingPathComponent("EXPERIENCE.md")
            )
        }
        let domainIndex = Self.renderIndex(domain: updated.domain, entries: promoted.filter { $0.domain == updated.domain })
        if FileManager.default.fileExists(atPath: dirs.domainDir.path) {
            do {
                try writeOwnerOnlyAtomic(Data(domainIndex.utf8), to: dirs.domainDir.appendingPathComponent("INDEX.md"))
            } catch {
                logger.warn("INDEX.md for \(updated.domain) not updated: \(error.localizedDescription)")
            }
        }
    }
}

extension HarnessExperienceLibrary {
    struct LibraryState: Sendable {
        var promoted: [HarnessKnowledgeEntry]
        var staged: [HarnessKnowledgeEntry]
        var hadLegacyStagedInEntries: Bool
    }

    func loadCombinedEntries(quarantineCorrupt: Bool) throws -> LibraryState {
        let liveRaw = try loadEntriesFile(at: entriesURL, quarantineCorrupt: quarantineCorrupt)
        let stagedRaw = try loadEntriesFile(at: stagedURL, quarantineCorrupt: quarantineCorrupt)
        var promoted: [HarnessKnowledgeEntry] = []
        var staged: [HarnessKnowledgeEntry] = []
        var seen: Set<String> = []
        var hadLegacyStaged = false
        for entry in liveRaw {
            let key = "\(entry.domain)/\(entry.slug)"
            guard seen.insert(key).inserted else { continue }
            if entry.status == .promoted {
                promoted.append(entry)
            } else {
                hadLegacyStaged = true
                staged.append(entry)
            }
        }
        for entry in stagedRaw {
            let key = "\(entry.domain)/\(entry.slug)"
            guard seen.insert(key).inserted else { continue }
            var stagedEntry = entry
            stagedEntry.status = .staged
            staged.append(stagedEntry)
        }
        return LibraryState(promoted: promoted, staged: staged, hadLegacyStagedInEntries: hadLegacyStaged)
    }

    func loadEntriesFile(at url: URL, quarantineCorrupt: Bool) throws -> [HarnessKnowledgeEntry] {
        try assertNoSymlinkInsideRoot(url)
        guard let data = try Self.readRegularFileNoFollow(at: url) else { return [] }
        if let entries = try? JSONDecoder().decode([HarnessKnowledgeEntry].self, from: data) {
            return entries
        }
        guard quarantineCorrupt else {
            throw HarnessLibraryError.io("\(url.path) is not a valid entry list; the next write moves it aside")
        }
        let quarantineName = "\(url.lastPathComponent).corrupt-\(Int(Date().timeIntervalSince1970))-\(UUID().uuidString.prefix(8))"
        let quarantine = rootDirectory.appendingPathComponent(quarantineName)
        do {
            try FileManager.default.moveItem(at: url, to: quarantine)
        } catch {
            throw HarnessLibraryError.io("\(url.path) is corrupt and cannot be moved aside: \(error.localizedDescription)")
        }
        logger.warn("\(url.path) is not a valid entry list; moved to \(quarantine.lastPathComponent), starting clean")
        return []
    }
}

extension HarnessExperienceLibrary {
    static func isSafePathSegment(_ component: String) -> Bool {
        !component.isEmpty
            && component != "."
            && component != ".."
            && !component.contains("/")
            && !component.contains("\\")
            && !component.contains("\0")
    }

    func validatedEntryDirectories(domain: String, slug: String) throws -> (domainDir: URL, taskDir: URL) {
        guard Self.isSafePathSegment(domain), Self.isSafePathSegment(slug) else {
            throw HarnessLibraryError.io("refusing unsafe entry path '\(domain)/\(slug)'")
        }
        let domainDir = rootDirectory.appendingPathComponent(domain, isDirectory: true)
        let taskDir = domainDir.appendingPathComponent("harnesses/\(slug)", isDirectory: true)
        try assertNoSymlinkInsideRoot(taskDir)
        return (domainDir, taskDir)
    }

    static func readRegularFileNoFollow(at url: URL) throws -> Data? {
        let fd = Darwin.open(url.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        if fd < 0 {
            let code = errno
            if code == ENOENT { return nil }
            if code == ELOOP {
                throw HarnessLibraryError.io("refusing symlink inside library at \(url.path)")
            }
            throw HarnessLibraryError.io("cannot open \(url.path): errno \(code)")
        }
        defer { _ = Darwin.close(fd) }
        var info = stat()
        guard Darwin.fstat(fd, &info) == 0 else {
            throw HarnessLibraryError.io("cannot stat \(url.path): errno \(errno)")
        }
        guard (info.st_mode & S_IFMT) == S_IFREG else {
            throw HarnessLibraryError.io("refusing non-regular file at \(url.path)")
        }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 16_384)
        while true {
            let count = buffer.withUnsafeMutableBytes { raw in
                Darwin.read(fd, raw.baseAddress, raw.count)
            }
            if count > 0 {
                data.append(contentsOf: buffer.prefix(count))
            } else if count == 0 {
                return data
            } else if errno == EINTR {
                continue
            } else {
                throw HarnessLibraryError.io("cannot read \(url.path): errno \(errno)")
            }
        }
    }
}

extension HarnessExperienceLibrary {
    static func isSymlink(atPath path: String) -> Bool {
        var info = stat()
        guard Darwin.lstat(path, &info) == 0 else { return false }
        return (info.st_mode & S_IFMT) == S_IFLNK
    }

    func assertNoSymlinkInsideRoot(_ target: URL) throws {
        let rootPath = rootDirectory.standardizedFileURL.path
        let targetPath = target.standardizedFileURL.path
        let rootPrefix = rootPath == "/" ? "/" : rootPath + "/"
        guard targetPath == rootPath || targetPath.hasPrefix(rootPrefix) else {
            throw HarnessLibraryError.io("path \(target.path) escapes library root")
        }
        if targetPath != rootPath {
            let relative = String(targetPath.dropFirst(rootPrefix.count))
            var cursor = rootDirectory.standardizedFileURL
            for component in relative.split(separator: "/") {
                cursor.appendPathComponent(String(component))
                if Self.isSymlink(atPath: cursor.path) {
                    throw HarnessLibraryError.io("refusing symlink inside library at \(cursor.path)")
                }
            }
        }
        let canonicalRoot = rootDirectory.resolvingSymlinksInPath().standardizedFileURL.path
        let canonicalTarget = target.resolvingSymlinksInPath().standardizedFileURL.path
        let canonicalPrefix = canonicalRoot == "/" ? "/" : canonicalRoot + "/"
        guard canonicalTarget == canonicalRoot || canonicalTarget.hasPrefix(canonicalPrefix) else {
            throw HarnessLibraryError.io("resolved path \(canonicalTarget) escapes library root")
        }
    }

    func ensureOwnerOnlyDirectory(_ directory: URL) throws {
        try assertNoSymlinkInsideRoot(directory)
        do {
            try FileManager.default.createDirectory(
                at: directory,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: directory.path)
        } catch {
            throw HarnessLibraryError.io("cannot create \(directory.path): \(error.localizedDescription)")
        }
    }

    func writeOwnerOnlyAtomic(_ data: Data, to url: URL) throws {
        let dir = url.deletingLastPathComponent()
        try ensureOwnerOnlyDirectory(dir)
        try assertNoSymlinkInsideRoot(url)
        let tempURL = dir.appendingPathComponent(".\(url.lastPathComponent).\(UUID().uuidString).tmp")
        let fd = Darwin.open(tempURL.path, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard fd >= 0 else {
            throw HarnessLibraryError.io("cannot create \(url.path): errno \(errno)")
        }
        if let message = Self.writeAndRename(data, fd: fd, tempPath: tempURL.path, targetPath: url.path) {
            throw HarnessLibraryError.io(message)
        }
    }

    private static func writeAndRename(_ data: Data, fd: Int32, tempPath: String, targetPath: String) -> String? {
        func fail(_ message: String) -> String {
            _ = Darwin.unlink(tempPath)
            return message
        }
        var writeErr: Int32?
        data.withUnsafeBytes { rawBuffer in
            guard let base = rawBuffer.baseAddress else { return }
            var total = 0
            while total < rawBuffer.count {
                let wrote = Darwin.write(fd, base.advanced(by: total), rawBuffer.count - total)
                if wrote < 0 {
                    if errno == EINTR { continue }
                    writeErr = errno
                    return
                }
                total += wrote
            }
        }
        let chmodErr: Int32? = Darwin.fchmod(fd, 0o600) == 0 ? nil : errno
        let syncErr: Int32? = Darwin.fsync(fd) == 0 ? nil : errno
        let closeErr: Int32? = Darwin.close(fd) == 0 ? nil : errno
        if let code = writeErr { return fail("cannot write \(targetPath): errno \(code)") }
        if let code = chmodErr ?? syncErr ?? closeErr { return fail("cannot finalize \(targetPath): errno \(code)") }
        guard Darwin.rename(tempPath, targetPath) == 0 else { return fail("cannot move \(targetPath): errno \(errno)") }
        return nil
    }
}
