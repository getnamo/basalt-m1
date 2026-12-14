import BasaltCore
import CryptoKit
import Darwin
import Foundation

public enum LockVerificationMode: String, Sendable, Codable, Equatable, CaseIterable {
    case headerAndManifest = "header-and-manifest"
    case fullPayload = "full-payload"
}

public struct ObservedStartupPlan: Sendable, Codable, Equatable {
    public var manifestSHA256: String
    public var availableUMABytes: Int64
    public var activeKernels: [String]
    public var perLayerBitwidth: [String: Double]
    public var tieredKVTier: Int

    public init(
        manifestSHA256: String,
        availableUMABytes: Int64,
        activeKernels: [String],
        perLayerBitwidth: [String: Double],
        tieredKVTier: Int
    ) {
        self.manifestSHA256 = manifestSHA256
        self.availableUMABytes = availableUMABytes
        self.activeKernels = activeKernels
        self.perLayerBitwidth = perLayerBitwidth
        self.tieredKVTier = tieredKVTier
    }
}

public struct RuntimeLockManifestInput: Sendable, Codable, Equatable {
    public var modelID: String
    public var configSHA256: String?
    public var profileSHA256: String?
    public var requiredKernels: [String]
    public var perLayerMinBitwidth: [String: Double]
    public var maxTieredKVTier: Int

    public init(
        modelID: String,
        configSHA256: String?,
        profileSHA256: String?,
        requiredKernels: [String],
        perLayerMinBitwidth: [String: Double],
        maxTieredKVTier: Int
    ) {
        self.modelID = modelID
        self.configSHA256 = configSHA256
        self.profileSHA256 = profileSHA256
        self.requiredKernels = requiredKernels.sorted()
        self.perLayerMinBitwidth = perLayerMinBitwidth
        self.maxTieredKVTier = maxTieredKVTier
    }
}

public enum LockfileVerifier: Sendable {
    public static let maxSafetensorsHeaderBytes = 100_000_000
    public static let maxIndexBytes = 33_554_432
    public static let maxConfigBytes = 16_777_216
    public static let streamingChunkBytes = 1_048_576

    public static func generate(
        directory: URL,
        modelID: String? = nil,
        expectation: LockedPlanExpectation,
        policy: LockfileMismatchPolicy = .strictFail,
        createdAt: Date = Date()
    ) throws(LockViolationError) -> BasaltLockfile {
        try BasaltLockfileIO.validateDirectoryNoSymlink(directory)
        let shardNames = try discoverShardNames(in: directory)
        var lockedShards: [LockedShardDigest] = []
        lockedShards.reserveCapacity(shardNames.count)
        for name in shardNames {
            let shardURL = directory.appending(component: name)
            let digest = try computeShardDigest(at: shardURL, under: directory, shardID: name, includePayload: true)
            guard let payload = digest.payloadSHA256 else {
                throw LockViolationError(.corruptLockfile(path: shardURL.path, reason: "missing payload digest"))
            }
            lockedShards.append(LockedShardDigest(
                shardID: digest.shardID,
                headerSHA256: digest.headerSHA256,
                payloadSHA256: payload,
                byteSize: digest.byteSize
            ))
        }
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        let lockfile = BasaltLockfile(
            modelID: modelID ?? inferModelID(directory: directory),
            policy: policy,
            shards: lockedShards,
            expectation: expectation,
            createdAtISO8601: formatter.string(from: createdAt)
        )
        try lockfile.validate()
        return lockfile
    }

    @discardableResult
    public static func verifyStartup(
        directory: URL,
        lockfileURL: URL,
        observedPlan: ObservedStartupPlan,
        mode: LockVerificationMode = .headerAndManifest
    ) throws(LockViolationError) -> BasaltLockfile {
        let lockfile = try BasaltLockfileIO.read(at: lockfileURL)
        try BasaltLockfileIO.validateDirectoryNoSymlink(directory)
        let shardNames = try discoverShardNames(in: directory)
        let includePayload = (mode == .fullPayload)
        var observedShards: [ObservedShardDigest] = []
        observedShards.reserveCapacity(shardNames.count)
        for name in shardNames {
            let shardURL = directory.appending(component: name)
            let digest = try computeShardDigest(
                at: shardURL,
                under: directory,
                shardID: name,
                includePayload: includePayload
            )
            observedShards.append(digest)
        }
        let observed = ObservedRuntimePlan(
            manifestSHA256: observedPlan.manifestSHA256,
            availableUMABytes: observedPlan.availableUMABytes,
            activeKernels: observedPlan.activeKernels,
            perLayerBitwidth: observedPlan.perLayerBitwidth,
            tieredKVTier: observedPlan.tieredKVTier,
            shards: observedShards
        )
        try BasaltLockfileValidator.validate(lockfile: lockfile, observed: observed)
        return lockfile
    }

    @discardableResult
    public static func resolveLockfileHook(
        modelDirectory: URL,
        lockfilePath: String? = nil,
        observed: ObservedStartupPlan,
        mode: LockVerificationMode = .headerAndManifest
    ) throws(BasaltError) -> BasaltLockfile? {
        do {
            let targetURL: URL
            if let lockfilePath {
                guard !lockfilePath.isEmpty, !lockfilePath.contains("\0"),
                      !lockfilePath.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
                    throw LockViolationError(.unsafeLockfilePath(path: lockfilePath, reason: "unsafe lockfile path"))
                }
                let expanded = (lockfilePath as NSString).expandingTildeInPath
                targetURL = URL(fileURLWithPath: expanded)
            } else {
                let candidate = modelDirectory.appending(component: BasaltLockfile.defaultFileName)
                var st = stat()
                if Darwin.lstat(candidate.path, &st) != 0 && errno == ENOENT {
                    return nil
                }
                targetURL = candidate
            }
            return try verifyStartup(directory: modelDirectory, lockfileURL: targetURL, observedPlan: observed, mode: mode)
        } catch let error as LockViolationError {
            throw error.asBasaltError
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .weightsCorrupted(path: modelDirectory.path, reason: error.localizedDescription)
        }
    }

    public static func computeManifestSHA256(
        directory: URL,
        modelID: String,
        profileData: Data? = nil,
        requiredKernels: [String],
        perLayerMinBitwidth: [String: Double],
        maxTieredKVTier: Int
    ) throws(LockViolationError) -> String {
        try BasaltLockfileIO.validateDirectoryNoSymlink(directory)
        let configURL = directory.appending(component: "config.json")
        var st = stat()
        let configSHA256: String?
        if Darwin.lstat(configURL.path, &st) == 0 || errno != ENOENT {
            let configData = try BasaltLockfileIO.readRegularFileData(at: configURL, under: directory, maxBytes: maxConfigBytes)
            configSHA256 = CanonicalManifestDigest.sha256Hex(of: configData)
        } else {
            configSHA256 = nil
        }
        let profileSHA256 = profileData.map { CanonicalManifestDigest.sha256Hex(of: $0) }
        let input = RuntimeLockManifestInput(
            modelID: modelID,
            configSHA256: configSHA256,
            profileSHA256: profileSHA256,
            requiredKernels: requiredKernels,
            perLayerMinBitwidth: perLayerMinBitwidth,
            maxTieredKVTier: maxTieredKVTier
        )
        do {
            return try CanonicalManifestDigest.sha256Hex(of: input)
        } catch {
            throw LockViolationError(.corruptLockfile(path: directory.path, reason: error.localizedDescription))
        }
    }

    public static func activeKernels(from configuration: EngineConfiguration) -> [String] {
        var kernels = ["attention:\(configuration.attentionBackend.rawValue)"]
        if configuration.smallMKernel { kernels.append("small_m") }
        if configuration.q3Kernel { kernels.append("q3") }
        if configuration.learnedLevelsKernel { kernels.append("learned_levels") }
        if configuration.vectorCodebookKernel { kernels.append("vector_codebook") }
        if configuration.pagedKV { kernels.append("paged_kv") }
        if configuration.kvSharedRow { kernels.append("kv_shared_row") }
        if configuration.kvUnrotatedKey { kernels.append("kv_unrotated_key") }
        return kernels.sorted()
    }

    public static func tieredKVTier(from configuration: EngineConfiguration) -> Int {
        if configuration.pleOnDisk { return 2 }
        if configuration.kvPrecision != nil || configuration.kvZones != nil || configuration.pagedKV { return 1 }
        return 0
    }

    public static func inferPerLayerMinBitwidth(in directory: URL) throws(LockViolationError) -> [String: Double] {
        let configURL = directory.appending(component: "config.json")
        var st = stat()
        if Darwin.lstat(configURL.path, &st) != 0 && errno == ENOENT {
            return [:]
        }
        let data = try BasaltLockfileIO.readRegularFileData(at: configURL, under: directory, maxBytes: maxConfigBytes)
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw LockViolationError(.corruptLockfile(path: configURL.path, reason: "malformed config.json"))
        }
        if let q = (json["quantization"] as? [String: Any]) ?? (json["quantization_config"] as? [String: Any]),
           let bits = (q["bits"] as? Int) ?? (q["weight_bits"] as? Int), bits > 0 {
            return ["default": Double(bits)]
        }
        if let qtip = json["qtip_quantization"] as? [String: Any], let bpw = qtip["bpw"] as? Double, bpw > 0 {
            return ["default": bpw]
        }
        return ["default": 16.0]
    }

    public static func inferModelID(directory: URL) -> String {
        let name = directory.standardizedFileURL.lastPathComponent
        return name.isEmpty ? "unknown-model" : name
    }
}

extension LockfileVerifier {
    private static func discoverShardNames(in directory: URL) throws(LockViolationError) -> [String] {
        let indexURL = directory.appending(component: "model.safetensors.index.json")
        var st = stat()
        if Darwin.lstat(indexURL.path, &st) == 0 || errno != ENOENT {
            let indexData = try BasaltLockfileIO.readRegularFileData(at: indexURL, under: directory, maxBytes: maxIndexBytes)
            guard let json = try? JSONSerialization.jsonObject(with: indexData) as? [String: Any],
                  let weightMap = json["weight_map"] as? [String: String], !weightMap.isEmpty else {
                throw LockViolationError(.corruptLockfile(path: indexURL.path, reason: "malformed model.safetensors.index.json"))
            }
            let names = Set(weightMap.values).sorted()
            for name in names {
                guard ModelFitAnalyzer.isSafeShardName(name), !name.contains("\\"), !name.contains("\0") else {
                    throw LockViolationError(.unsafeLockfilePath(path: name, reason: "unsafe shard filename in index"))
                }
            }
            return names
        }
        let entries: [URL]
        do {
            entries = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        } catch {
            throw LockViolationError(.corruptLockfile(path: directory.path, reason: error.localizedDescription))
        }
        let names = entries.filter { $0.pathExtension == "safetensors" }.map(\.lastPathComponent).sorted()
        let primary = names.filter { !ModelFitAnalyzer.isSidecarSafetensorsName($0) }
        let selected = primary.isEmpty ? names : primary
        guard !selected.isEmpty else {
            throw LockViolationError(.corruptLockfile(path: directory.path, reason: "no .safetensors shards found"))
        }
        return selected
    }

    private static func computeShardDigest(
        at shardURL: URL,
        under directory: URL,
        shardID: String,
        includePayload: Bool
    ) throws(LockViolationError) -> ObservedShardDigest {
        let opened = try BasaltLockfileIO.openRegularFile(at: shardURL, under: directory)
        defer { _ = Darwin.close(opened.fd) }
        guard opened.fileSize >= 8 else {
            throw LockViolationError(.corruptLockfile(path: shardURL.path, reason: "safetensors shard smaller than 8 bytes"))
        }
        let prefix = try readExact(fd: opened.fd, count: 8, path: shardURL.path)
        var headerLenU64: UInt64 = 0
        for idx in 0..<8 {
            headerLenU64 |= UInt64(prefix[prefix.startIndex + idx]) << (idx * 8)
        }
        guard headerLenU64 > 0,
              headerLenU64 <= UInt64(maxSafetensorsHeaderBytes),
              headerLenU64 <= UInt64(opened.fileSize - 8) else {
            throw LockViolationError(.corruptLockfile(path: shardURL.path, reason: "invalid safetensors header length"))
        }
        let headerBody = try readExact(fd: opened.fd, count: Int(headerLenU64), path: shardURL.path)
        var headerHasher = SHA256()
        headerHasher.update(data: prefix)
        headerHasher.update(data: headerBody)
        let headerSHA256 = hexDigest(headerHasher.finalize())

        let payloadSHA256: String?
        if includePayload {
            let remaining = opened.fileSize - 8 - Int64(headerLenU64)
            payloadSHA256 = try streamPayloadSHA256(fd: opened.fd, byteCount: remaining, path: shardURL.path)
        } else {
            payloadSHA256 = nil
        }

        return ObservedShardDigest(
            shardID: shardID,
            headerSHA256: headerSHA256,
            payloadSHA256: payloadSHA256,
            byteSize: opened.fileSize
        )
    }

    private static func readExact(fd: Int32, count: Int, path: String) throws(LockViolationError) -> Data {
        guard count > 0 else { return Data() }
        var buffer = [UInt8](repeating: 0, count: count)
        var offset = 0
        while offset < count {
            var readErr: Int32?
            let readCount = buffer.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return 0 }
                let n = Darwin.read(fd, base.advanced(by: offset), count - offset)
                if n < 0 { readErr = errno }
                return n
            }
            if let readErr {
                if readErr == EINTR { continue }
                throw LockViolationError(.corruptLockfile(path: path, reason: "read failed: \(String(cString: strerror(readErr)))"))
            }
            if readCount == 0 {
                throw LockViolationError(.corruptLockfile(path: path, reason: "unexpected EOF reading shard header"))
            }
            offset += readCount
        }
        return Data(buffer)
    }

    private static func streamPayloadSHA256(fd: Int32, byteCount: Int64, path: String) throws(LockViolationError) -> String {
        var hasher = SHA256()
        var remaining = byteCount
        var buffer = [UInt8](repeating: 0, count: streamingChunkBytes)
        while remaining > 0 {
            let chunk = Int(min(remaining, Int64(streamingChunkBytes)))
            var readErr: Int32?
            let readCount = buffer.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return 0 }
                let n = Darwin.read(fd, base, chunk)
                if n < 0 { readErr = errno }
                return n
            }
            if let readErr {
                if readErr == EINTR { continue }
                throw LockViolationError(.corruptLockfile(path: path, reason: "payload read failed: \(String(cString: strerror(readErr)))"))
            }
            if readCount == 0 {
                throw LockViolationError(.corruptLockfile(path: path, reason: "unexpected EOF reading shard payload"))
            }
            buffer.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    hasher.update(bufferPointer: UnsafeRawBufferPointer(start: base, count: readCount))
                }
            }
            remaining -= Int64(readCount)
        }
        return hexDigest(hasher.finalize())
    }

    private static func hexDigest(_ digest: SHA256.Digest) -> String {
        let alphabet: [UInt8] = Array("0123456789abcdef".utf8)
        var chars: [UInt8] = []
        chars.reserveCapacity(64)
        for byte in digest {
            chars.append(alphabet[Int(byte >> 4)])
            chars.append(alphabet[Int(byte & 0x0f)])
        }
        return String(decoding: chars, as: UTF8.self)
    }
}
