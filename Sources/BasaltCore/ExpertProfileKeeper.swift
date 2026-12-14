import Foundation

public enum ExpertProfileFile {
    public static let maxFileBytes: Int64 = 64 << 20

    public enum Outcome: Sendable, Equatable {
        case missing
        case refused(String)
        case loaded(ExpertRoutingProfile)
    }

    public static func load(_ url: URL, key: ExpertProfileKey) -> Outcome {
        let files = FileManager.default
        guard (try? files.attributesOfItem(atPath: url.path)) != nil else { return .missing }
        let resolved = url.resolvingSymlinksInPath()
        guard let attributes = try? files.attributesOfItem(atPath: resolved.path) else {
            return .refused("the symlink target does not exist or is not readable")
        }
        guard (attributes[.type] as? FileAttributeType) == .typeRegular else {
            return .refused("the path is not a regular file")
        }
        let size = (attributes[.size] as? NSNumber)?.int64Value ?? 0
        guard size >= 0, size <= maxFileBytes else {
            return .refused("the profile file exceeds the maximum allowed size")
        }
        guard let data = try? Data(contentsOf: resolved) else {
            return .refused("the file is not readable")
        }
        let profile: ExpertRoutingProfile
        do {
            profile = try ExpertRoutingProfile.decodeJSON(data)
        } catch {
            return .refused("\(error)")
        }
        guard profile.key == key else {
            return .refused("it was saved for \(profile.key?.description ?? "a profile without a revision and quantization key"), the loaded model is \(key)")
        }
        return .loaded(profile)
    }

    public static func save(_ profile: ExpertRoutingProfile, to url: URL) throws(BasaltError) {
        let data = try profile.encodeJSON()
        do {
            let files = FileManager.default
            let directory = url.deletingLastPathComponent()
            if !files.fileExists(atPath: directory.path) {
                try files.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
                try files.setAttributes([.posixPermissions: 0o700], ofItemAtPath: directory.path)
            }
            try writeOwnerOnly(data, to: url)
        } catch {
            throw .inferenceError("expert profile \(url.path) could not be written: \(error.localizedDescription)")
        }
    }

    private static func writeOwnerOnly(_ data: Data, to url: URL) throws {
        let temporary = url.deletingLastPathComponent().appending(component: ".\(url.lastPathComponent).\(UUID().uuidString).tmp")
        func fail(_ code: Int32) -> POSIXError {
            unlink(temporary.path)
            return POSIXError(POSIXErrorCode(rawValue: code) ?? .EIO)
        }
        let fd = open(temporary.path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        if fchmod(fd, 0o600) != 0 {
            let code = errno
            close(fd)
            throw fail(code)
        }
        if let writeError = writeAll(data, to: fd) {
            close(fd)
            throw fail(writeError)
        }
        guard fsync(fd) == 0 else {
            let code = errno
            close(fd)
            throw fail(code)
        }
        guard close(fd) == 0 else { throw fail(errno) }
        guard rename(temporary.path, url.path) == 0 else { throw fail(errno) }
    }

    private static func writeAll(_ data: Data, to fd: Int32) -> Int32? {
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return nil }
            var offset = 0
            while offset < raw.count {
                let written = Darwin.write(fd, base.advanced(by: offset), raw.count - offset)
                if written < 0 {
                    if errno == EINTR { continue }
                    return errno
                }
                guard written > 0 else { return EIO }
                offset += written
            }
            return nil
        }
    }
}

public actor ExpertProfileKeeper {
    public typealias Snapshot = @Sendable () async -> ExpertRoutingProfile?

    public nonisolated let url: URL
    private let interval: Duration
    private let snapshot: Snapshot
    private let sleep: @Sendable (Duration) async throws -> Void
    private var timer: Task<Void, Never>?
    private var drain: Task<Bool, Never>?
    private var finished = false
    public private(set) var saves = 0
    public var hasSaved: Bool { saves > 0 }
    private let logger = BasaltLogger(module: "ExpertProfile")

    public init(
        url: URL, interval: Duration,
        sleep: @escaping @Sendable (Duration) async throws -> Void = { try await ContinuousClock().sleep(for: $0) },
        snapshot: @escaping Snapshot
    ) {
        (self.url, self.interval, self.sleep, self.snapshot) = (url, interval, sleep, snapshot)
    }

    public func start() {
        guard timer == nil, !finished else { return }
        timer = Task { [weak self, interval, sleep] in
            while (try? await sleep(interval)) != nil {
                guard let self else { return }
                await self.save()
            }
        }
    }

    @discardableResult
    public func save() async -> Bool {
        guard let profile = await snapshot() else { return false }
        do {
            try ExpertProfileFile.save(profile, to: url)
            saves += 1
            return true
        } catch {
            logger.warn("\(error)")
            return false
        }
    }

    @discardableResult
    public func finish() async -> Bool {
        if let drain { return await drain.value }
        finished = true
        let running = timer
        timer = nil
        let task = Task<Bool, Never> {
            await withTaskCancellationShield {
                running?.cancel()
                await running?.value
                return await self.save()
            }
        }
        drain = task
        return await task.value
    }
}
