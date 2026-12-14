import Darwin
import Foundation

package enum DataValuationFileReader {
    package static let defaultMaxBytes = 32 * 1024 * 1024

    package static func configuredRoots(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> [URL] {
        (environment["BASALT_VALUATION_ROOTS"] ?? "")
            .split(separator: ":")
            .compactMap { entry in
                let trimmed = entry.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { return nil }
                let expanded = (trimmed as NSString).expandingTildeInPath
                return URL(fileURLWithPath: expanded, isDirectory: true)
            }
    }

    package static func isContained(_ path: String, in canonicalRoots: [String]) -> Bool {
        canonicalRoots.contains { rootPath in
            let prefix = rootPath.hasSuffix("/") ? rootPath : rootPath + "/"
            return path == rootPath || path.hasPrefix(prefix)
        }
    }

    package static func readRegularFile(
        at rawPath: String,
        allowedRoots: [URL]? = nil,
        maxBytes: Int = defaultMaxBytes,
        prefix: String = "data_valuation"
    ) throws(BasaltError) -> (path: String, data: Data) {
        let expanded = (rawPath as NSString).expandingTildeInPath
        guard !expanded.isEmpty, !expanded.contains("\0") else {
            throw .invalidRequestStructure(details: "\(prefix): path cannot be empty")
        }
        let standardized = URL(fileURLWithPath: expanded).standardizedFileURL.path
        if let allowedRoots {
            guard !allowedRoots.isEmpty else {
                throw .invalidRequestStructure(details: "\(prefix): path denied because no allowed roots are configured")
            }
            let resolved = URL(fileURLWithPath: expanded).resolvingSymlinksInPath().standardizedFileURL.path
            let canonicalRoots = allowedRoots.map { $0.resolvingSymlinksInPath().standardizedFileURL.path }
            guard isContained(resolved, in: canonicalRoots) else {
                throw .invalidRequestStructure(details: "\(prefix): path must reside inside an allowed root")
            }
        }
        let fd = Darwin.open(standardized, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        if fd < 0 {
            let code = errno
            let reason = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw .invalidRequestStructure(details: "\(prefix): cannot open '\(standardized)': \(reason)")
        }
        return try readValidatedDescriptor(
            fd: fd,
            standardized: standardized,
            allowedRoots: allowedRoots,
            maxBytes: maxBytes,
            prefix: prefix
        )
    }

    private static func readValidatedDescriptor(
        fd: Int32,
        standardized: String,
        allowedRoots: [URL]?,
        maxBytes: Int,
        prefix: String
    ) throws(BasaltError) -> (path: String, data: Data) {
        var st = stat()
        let statOK = Darwin.fstat(fd, &st) == 0
        var pathBuf = [UInt8](repeating: 0, count: Int(MAXPATHLEN))
        let gotPath = Darwin.fcntl(fd, F_GETPATH, &pathBuf) != -1
        guard statOK, gotPath, (st.st_mode & S_IFMT) == S_IFREG else {
            _ = Darwin.close(fd)
            throw .invalidRequestStructure(details: "\(prefix): '\(standardized)' must be a regular file")
        }
        let openedPath = URL(fileURLWithPath: String(decoding: pathBuf.prefix(while: { $0 != 0 }), as: UTF8.self)).standardizedFileURL.path
        if let allowedRoots {
            let canonicalRoots = allowedRoots.map { $0.resolvingSymlinksInPath().standardizedFileURL.path }
            guard isContained(openedPath, in: canonicalRoots) else {
                _ = Darwin.close(fd)
                throw .invalidRequestStructure(details: "\(prefix): path must reside inside an allowed root")
            }
        }
        guard st.st_size >= 0, st.st_size <= Int64(maxBytes) else {
            _ = Darwin.close(fd)
            throw .invalidRequestStructure(details: "\(prefix): file '\(openedPath)' exceeds \(maxBytes) byte limit")
        }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        do {
            let data = try handle.read(upToCount: maxBytes + 1) ?? Data()
            guard data.count <= maxBytes else {
                throw BasaltError.invalidRequestStructure(details: "\(prefix): file '\(openedPath)' exceeds \(maxBytes) byte limit")
            }
            return (openedPath, data)
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .invalidRequestStructure(details: "\(prefix): cannot read '\(openedPath)': \(error.localizedDescription)")
        }
    }
}
