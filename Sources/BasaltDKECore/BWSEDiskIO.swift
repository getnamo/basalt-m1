import Darwin
import Foundation

public enum BWSEDiskError: LocalizedError, Equatable, Sendable {
    case openFailed(path: String, errno: Int32)
    case writeFailed(path: String, errno: Int32)
    case syncFailed(path: String, errno: Int32)
    case renameFailed(path: String, errno: Int32)
    case cloneFailed(source: String, destination: String, errno: Int32)

    public var errorDescription: String? {
        switch self {
        case .openFailed(let path, let code):
            "Failed to open '\(path)': errno \(code)."
        case .writeFailed(let path, let code):
            "Failed to write '\(path)': errno \(code)."
        case .syncFailed(let path, let code):
            "Failed F_FULLFSYNC on '\(path)': errno \(code)."
        case .renameFailed(let path, let code):
            "Failed atomic rename to '\(path)': errno \(code)."
        case .cloneFailed(let source, let destination, let code):
            "Failed APFS clonefile '\(source)' -> '\(destination)': errno \(code)."
        }
    }
}

public enum BWSEDiskIO {
    public static func writeAtomicCoW(
        _ data: Data,
        to destination: URL,
        preservingCoWFrom existing: URL? = nil,
        pageSize: Int = 16_384
    ) throws {
        let directory = destination.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let temporary = directory.appending(component: ".\(destination.lastPathComponent).tmp-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: temporary) }

        let cloned = try stageCoWIfEligible(
            data: data,
            source: existing,
            temporary: temporary,
            pageSize: max(1, pageSize))
        if !cloned {
            try writeFreshFile(data, to: temporary)
        }
        try fullSyncFile(at: temporary)
        guard Darwin.rename(temporary.path, destination.path) == 0 else {
            throw BWSEDiskError.renameFailed(path: destination.path, errno: Darwin.errno)
        }
        try? syncDirectory(directory)
    }

    @discardableResult
    public static func cloneCoW(from source: URL, to destination: URL) throws -> Bool {
        let resolvedSource = source.resolvingSymlinksInPath()
        let directory = destination.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let temporary = directory.appending(component: ".\(destination.lastPathComponent).tmp-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: temporary) }

        var usedClonefile = false
        if Darwin.clonefile(resolvedSource.path, temporary.path, 0) == 0 {
            usedClonefile = true
        } else {
            let code = Darwin.errno
            guard code == ENOTSUP || code == EXDEV || code == EINVAL || code == EEXIST else {
                throw BWSEDiskError.cloneFailed(source: resolvedSource.path, destination: destination.path, errno: code)
            }
            if code == EEXIST {
                try? FileManager.default.removeItem(at: temporary)
            }
            let raw = try Data(contentsOf: resolvedSource, options: .mappedIfSafe)
            try writeFreshFile(raw, to: temporary)
        }

        try fullSyncFile(at: temporary)
        guard Darwin.rename(temporary.path, destination.path) == 0 else {
            throw BWSEDiskError.renameFailed(path: destination.path, errno: Darwin.errno)
        }
        try? syncDirectory(directory)
        return usedClonefile
    }

    private static func stageCoWIfEligible(
        data: Data,
        source: URL?,
        temporary: URL,
        pageSize: Int
    ) throws -> Bool {
        guard let source else {
            return false
        }
        let resolvedSource = source.resolvingSymlinksInPath()
        guard FileManager.default.fileExists(atPath: resolvedSource.path) else {
            return false
        }
        let attrs = try? FileManager.default.attributesOfItem(atPath: resolvedSource.path)
        guard let existingSize = (attrs?[.size] as? NSNumber)?.intValue,
              existingSize == data.count,
              Darwin.clonefile(resolvedSource.path, temporary.path, 0) == 0 else {
            return false
        }
        let existing = try Data(contentsOf: temporary, options: .mappedIfSafe)
        guard existing.count == data.count else {
            try? FileManager.default.removeItem(at: temporary)
            return false
        }
        guard Darwin.chmod(temporary.path, 0o600) == 0 else {
            try? FileManager.default.removeItem(at: temporary)
            return false
        }
        let fd = Darwin.open(temporary.path, O_RDWR | O_CLOEXEC)
        guard fd >= 0 else {
            try? FileManager.default.removeItem(at: temporary)
            return false
        }
        defer { _ = Darwin.close(fd) }
        try writeChangedPages(data, comparingAgainst: existing, into: fd, path: temporary.path, pageSize: pageSize)
        return true
    }

    private static func writeChangedPages(
        _ target: Data,
        comparingAgainst existing: Data,
        into fd: Int32,
        path: String,
        pageSize: Int
    ) throws {
        var offset = 0
        while offset < target.count {
            let end = min(target.count, offset + pageSize)
            let targetRange = (target.startIndex + offset) ..< (target.startIndex + end)
            let existingRange = (existing.startIndex + offset) ..< (existing.startIndex + end)
            if target[targetRange] != existing[existingRange] {
                try writeRange(target, range: offset ..< end, into: fd, path: path)
            }
            offset = end
        }
    }

    private static func writeFreshFile(_ data: Data, to url: URL) throws {
        let fd = Darwin.open(url.path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0o600)
        guard fd >= 0 else {
            throw BWSEDiskError.openFailed(path: url.path, errno: Darwin.errno)
        }
        defer { _ = Darwin.close(fd) }
        if !data.isEmpty {
            try writeRange(data, range: 0 ..< data.count, into: fd, path: url.path)
        }
    }

    private static func writeRange(_ data: Data, range: Range<Int>, into fd: Int32, path: String) throws {
        var writtenTotal = 0
        let expected = range.count
        try data.withUnsafeBytes { rawBuffer in
            guard let base = rawBuffer.baseAddress?.advanced(by: range.lowerBound) else { return }
            while writtenTotal < expected {
                let remaining = expected - writtenTotal
                let step = Darwin.pwrite(fd, base.advanced(by: writtenTotal), remaining, off_t(range.lowerBound + writtenTotal))
                if step < 0 {
                    if Darwin.errno == EINTR { continue }
                    throw BWSEDiskError.writeFailed(path: path, errno: Darwin.errno)
                }
                if step == 0 {
                    throw BWSEDiskError.writeFailed(path: path, errno: EIO)
                }
                writtenTotal += step
            }
        }
    }

    public static func fullSyncFile(at url: URL) throws {
        let fd = Darwin.open(url.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else {
            throw BWSEDiskError.openFailed(path: url.path, errno: Darwin.errno)
        }
        defer { _ = Darwin.close(fd) }
        try fullSyncDescriptor(fd, path: url.path)
    }

    private static func fullSyncDescriptor(_ fd: Int32, path: String) throws {
        if Darwin.fcntl(fd, F_FULLFSYNC) == 0 {
            return
        }
        let code = Darwin.errno
        if code == ENOTSUP || code == EINVAL {
            guard Darwin.fsync(fd) == 0 else {
                throw BWSEDiskError.syncFailed(path: path, errno: Darwin.errno)
            }
            return
        }
        throw BWSEDiskError.syncFailed(path: path, errno: code)
    }

    private static func syncDirectory(_ directory: URL) throws {
        let fd = Darwin.open(directory.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else { return }
        defer { _ = Darwin.close(fd) }
        _ = Darwin.fcntl(fd, F_FULLFSYNC)
    }
}
