import Foundation

public enum ContainerArchiveError: Error, Sendable, LocalizedError, Equatable {
    case invalidArchive(String)
    case compressionFailed(String)
    case tarSlip(path: String)
    case symlinkEscape(path: String, target: String)
    case unsupportedEntryType(path: String, typeFlag: UInt8)
    case digestMismatch(expected: String, actual: String)
    case unverifiedLayer(String)

    public var errorDescription: String? {
        switch self {
        case .invalidArchive(let reason):
            "Invalid OCI tar archive: \(reason)"
        case .compressionFailed(let reason):
            "Archive compression error: \(reason)"
        case .tarSlip(let path):
            "Refusing tar entry with unsafe path '\(path)'."
        case .symlinkEscape(let path, let target):
            "Refusing symlink '\(path)' -> '\(target)' escaping destination root."
        case .unsupportedEntryType(let path, let typeFlag):
            "Unsupported archive entry type \(typeFlag) at '\(path)'."
        case .digestMismatch(let expected, let actual):
            "Digest verification failed: expected \(expected), got \(actual)."
        case .unverifiedLayer(let path):
            "Unverified container layer or missing digest for '\(path)'."
        }
    }
}

public struct TarMember: Sendable, Equatable {
    public var relativePath: String
    public var mode: UInt32
    public var data: Data
    public var isDirectory: Bool

    public init(relativePath: String, mode: UInt32 = 0o644, data: Data = Data(), isDirectory: Bool = false) {
        self.relativePath = relativePath
        self.mode = isDirectory ? 0o755 : mode
        self.data = data
        self.isDirectory = isDirectory
    }
}

public struct PackedArchiveResult: Sendable, Equatable {
    public var tarData: Data
    public var wireData: Data
    public var diffId: String
    public var blobDigest: String
    public var compressed: Bool

    public var wireSize: Int64 { Int64(wireData.count) }
}

public enum ContainerPathValidator {
    public static func validateRelativePath(_ rawPath: String) throws(ContainerArchiveError) -> [String] {
        guard !rawPath.isEmpty,
              !rawPath.contains("\0"),
              !rawPath.contains("\\"),
              !rawPath.hasPrefix("/") else {
            throw .tarSlip(path: rawPath)
        }
        var clean: [String] = []
        for component in rawPath.split(separator: "/", omittingEmptySubsequences: false).map(String.init) {
            if component.isEmpty || component == "." { continue }
            if component == ".." { throw .tarSlip(path: rawPath) }
            clean.append(component)
        }
        guard !clean.isEmpty else { throw .tarSlip(path: rawPath) }
        return clean
    }

    public static func resolveDestination(root: URL, components: [String], originalPath: String) throws(ContainerArchiveError) -> URL {
        let rootURL = root.standardizedFileURL
        let rootPrefix = rootURL.path.hasSuffix("/") ? rootURL.path : rootURL.path + "/"
        var current = rootURL
        for (idx, component) in components.enumerated() {
            current = current.appendingPathComponent(component)
            if idx < components.count - 1, isSymbolicLink(at: current) {
                throw .symlinkEscape(path: originalPath, target: current.path)
            }
        }
        let resolved = current.standardizedFileURL.path
        guard resolved == rootURL.path || resolved.hasPrefix(rootPrefix) else {
            throw .tarSlip(path: originalPath)
        }
        return current
    }

    public static func validateLinkTarget(
        linkPath: String,
        target: String,
        root: URL,
        parentComponents: [String],
        isHardlink: Bool
    ) throws(ContainerArchiveError) -> URL {
        guard !target.isEmpty, !target.contains("\0"), !target.contains("\\"), !target.hasPrefix("/") else {
            throw .symlinkEscape(path: linkPath, target: target)
        }
        var stack = isHardlink ? [] : parentComponents
        for component in target.split(separator: "/", omittingEmptySubsequences: false).map(String.init) {
            if component.isEmpty || component == "." { continue }
            if component == ".." {
                if stack.isEmpty { throw .symlinkEscape(path: linkPath, target: target) }
                stack.removeLast()
            } else {
                stack.append(component)
            }
        }
        return try resolveDestination(root: root, components: stack, originalPath: linkPath)
    }

    private static func isSymbolicLink(at url: URL) -> Bool {
        let values = try? url.resourceValues(forKeys: [.isSymbolicLinkKey])
        return values?.isSymbolicLink == true
    }
}

public enum ContainerArchive {
    public static func packDirectory(
        at directory: URL,
        paths: [String]? = nil,
        compress: Bool = false
    ) throws -> PackedArchiveResult {
        let fm = FileManager.default
        let root = directory.standardizedFileURL
        let rootPrefix = root.path.hasSuffix("/") ? root.path : root.path + "/"
        let relativePaths: [String]
        if let paths {
            relativePaths = paths.sorted()
        } else {
            let items = try fm.subpathsOfDirectory(atPath: root.path).sorted()
            relativePaths = items.filter { rel in
                var isDir: ObjCBool = false
                let full = root.appendingPathComponent(rel).path
                guard fm.fileExists(atPath: full, isDirectory: &isDir), !isDir.boolValue else { return false }
                let vals = try? URL(fileURLWithPath: full).resourceValues(forKeys: [.isSymbolicLinkKey])
                return vals?.isSymbolicLink != true && !rel.hasPrefix(".DS_Store")
            }
        }
        var members: [TarMember] = []
        for rel in relativePaths {
            let comps = try ContainerPathValidator.validateRelativePath(rel)
            let fileURL = try ContainerPathValidator.resolveDestination(root: root, components: comps, originalPath: rel)
            guard fileURL.standardizedFileURL.path.hasPrefix(rootPrefix) else {
                throw ContainerArchiveError.tarSlip(path: rel)
            }
            let vals = try? fileURL.resourceValues(forKeys: [.isDirectoryKey])
            if vals?.isDirectory == true {
                members.append(TarMember(relativePath: comps.joined(separator: "/"), isDirectory: true))
            } else {
                members.append(TarMember(relativePath: comps.joined(separator: "/"), mode: 0o644, data: try Data(contentsOf: fileURL)))
            }
        }
        return try pack(members: members, compress: compress)
    }

    public static func pack(members: [TarMember], compress: Bool = false) throws(ContainerArchiveError) -> PackedArchiveResult {
        var tar = Data()
        for member in members.sorted(by: { $0.relativePath < $1.relativePath }) {
            let normalized = try ContainerPathValidator.validateRelativePath(member.relativePath).joined(separator: "/")
            let entryName = member.isDirectory ? "\(normalized)/" : normalized
            let payload = member.isDirectory ? Data() : member.data
            try TarBlockCodec.appendEntry(name: entryName, mode: member.mode, data: payload, isDir: member.isDirectory, to: &tar)
        }
        tar.append(Data(repeating: 0, count: TarBlockCodec.blockSize * 2))
        let diffId = ContainerArchiveCompression.sha256Digest(of: tar)
        let wireData = compress ? try ContainerArchiveCompression.gzip(tar) : tar
        let blobDigest = compress ? ContainerArchiveCompression.sha256Digest(of: wireData) : diffId
        return PackedArchiveResult(tarData: tar, wireData: wireData, diffId: diffId, blobDigest: blobDigest, compressed: compress)
    }

    public static func unpack(_ rawOrGzipData: Data, to destinationRoot: URL, expectedDiffId: String? = nil) throws {
        let tarData = ContainerArchiveCompression.isGzip(rawOrGzipData)
            ? try ContainerArchiveCompression.gunzip(rawOrGzipData)
            : rawOrGzipData
        if let expectedDiffId {
            let actual = ContainerArchiveCompression.sha256Digest(of: tarData)
            guard actual == expectedDiffId else {
                throw ContainerArchiveError.digestMismatch(expected: expectedDiffId, actual: actual)
            }
        }
        let blockSize = TarBlockCodec.blockSize
        try FileManager.default.createDirectory(at: destinationRoot, withIntermediateDirectories: true)
        var offset = 0
        var paxOverrides: [String: String] = [:]
        while offset + blockSize <= tarData.count {
            let header = tarData[offset ..< (offset + blockSize)]
            offset += blockSize
            if header.allSatisfy({ $0 == 0 }) { break }
            let parsed = try TarBlockCodec.parseHeader(header, pax: paxOverrides)
            let dataBlocksSize = ((parsed.size + blockSize - 1) / blockSize) * blockSize
            guard offset + dataBlocksSize <= tarData.count else {
                throw ContainerArchiveError.invalidArchive("Truncated entry '\(parsed.name)'")
            }
            let payload = tarData[offset ..< (offset + parsed.size)]
            offset += dataBlocksSize
            if parsed.typeFlag == 0x78 || parsed.typeFlag == 0x67 {
                paxOverrides.merge(TarBlockCodec.parsePAX(payload)) { _, new in new }
                continue
            }
            paxOverrides.removeAll()
            try materialize(entry: parsed, payload: Data(payload), into: destinationRoot)
        }
    }

    private static func materialize(entry: TarBlockCodec.ParsedHeader, payload: Data, into root: URL) throws {
        let fm = FileManager.default
        if entry.typeFlag == 0x35 && (entry.name == "./" || entry.name == ".") { return }
        let components = try ContainerPathValidator.validateRelativePath(entry.name)
        let targetURL = try ContainerPathValidator.resolveDestination(root: root, components: components, originalPath: entry.name)
        switch entry.typeFlag {
        case 0x35:
            try fm.createDirectory(at: targetURL, withIntermediateDirectories: true)
        case 0x00, 0x30:
            try fm.createDirectory(at: targetURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try payload.write(to: targetURL, options: .atomic)
        case 0x32:
            _ = try ContainerPathValidator.validateLinkTarget(
                linkPath: entry.name, target: entry.linkName, root: root,
                parentComponents: Array(components.dropLast()), isHardlink: false
            )
            try fm.createDirectory(at: targetURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            if fm.fileExists(atPath: targetURL.path) { try fm.removeItem(at: targetURL) }
            try fm.createSymbolicLink(atPath: targetURL.path, withDestinationPath: entry.linkName)
        case 0x31:
            let linkSource = try ContainerPathValidator.validateLinkTarget(
                linkPath: entry.name, target: entry.linkName, root: root,
                parentComponents: [], isHardlink: true
            )
            try fm.createDirectory(at: targetURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            if fm.fileExists(atPath: targetURL.path) { try fm.removeItem(at: targetURL) }
            try fm.linkItem(at: linkSource, to: targetURL)
        default:
            throw ContainerArchiveError.unsupportedEntryType(path: entry.name, typeFlag: entry.typeFlag)
        }
    }
}
