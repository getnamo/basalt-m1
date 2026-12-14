import BasaltCore
import Darwin
import Foundation
import MLX

public struct LazyTensorSlice: Sendable, Equatable {
    public let name: String
    public let shape: [Int]
    public let dtype: DType
    public let data: Data

    public init(name: String, shape: [Int], dtype: DType, data: Data) {
        self.name = name
        self.shape = shape
        self.dtype = dtype
        self.data = data
    }
}

public struct LazyWeightStoreStats: Sendable, Equatable {
    public let shardCount: Int
    public let registeredTensorCount: Int
    public let materializedTensorCount: Int
    public let mappedShardCount: Int
    public let bytesMaterialized: Int64

    public init(
        shardCount: Int,
        registeredTensorCount: Int,
        materializedTensorCount: Int,
        mappedShardCount: Int,
        bytesMaterialized: Int64
    ) {
        self.shardCount = shardCount
        self.registeredTensorCount = registeredTensorCount
        self.materializedTensorCount = materializedTensorCount
        self.mappedShardCount = mappedShardCount
        self.bytesMaterialized = bytesMaterialized
    }
}

struct SafetensorsShardHandle: ~Copyable {
    let shardID: String
    let filePath: String
    let rootPath: String
    let fileSize: Int64
    private var descriptor: Int32 = -1
    private var baseAddress: UnsafeRawPointer?
    private var mappedByteCount: Int = 0

    init(shardID: String, filePath: String, rootPath: String, fileSize: Int64) {
        self.shardID = shardID
        self.filePath = filePath
        self.rootPath = rootPath
        self.fileSize = fileSize
    }

    var isMapped: Bool { baseAddress != nil }

    mutating func readSlice(offset: Int64, length: Int64) throws(BasaltError) -> Data {
        if baseAddress == nil {
            try mapReadOnlyPrivate()
        }
        guard offset >= 0, length >= 0 else {
            throw .weightsCorrupted(path: filePath, reason: "negative tensor byte slice")
        }
        let (end, overflow) = offset.addingReportingOverflow(length)
        guard !overflow, end <= Int64(mappedByteCount) else {
            throw .weightsCorrupted(path: filePath, reason: "tensor slice [\(offset)..<\(offset)+\(length)] exceeds shard size \(mappedByteCount)")
        }
        guard length > 0 else { return Data() }
        guard let baseAddress, let start = Int(exactly: offset), let count = Int(exactly: length) else {
            throw .weightsCorrupted(path: filePath, reason: "mapped region unavailable or slice exceeds Int range")
        }
        let span = RawSpan(_unsafeStart: baseAddress.advanced(by: start), byteCount: count)
        return span.withUnsafeBytes { buf in
            guard let ptr = buf.baseAddress else { return Data() }
            return Data(bytes: ptr, count: buf.count)
        }
    }

    private mutating func mapReadOnlyPrivate() throws(BasaltError) {
        let opened = try LazyWeightPathGuard.openRegularFileNoFollow(
            at: URL(fileURLWithPath: filePath),
            under: URL(fileURLWithPath: rootPath)
        )
        guard opened.fileSize == fileSize else {
            _ = Darwin.close(opened.fd)
            throw .weightsCorrupted(path: filePath, reason: "shard file size changed on disk")
        }
        guard let mapBytes = Int(exactly: opened.fileSize), mapBytes >= 8 else {
            _ = Darwin.close(opened.fd)
            throw .weightsCorrupted(path: filePath, reason: "safetensors shard smaller than 8 bytes or exceeds addressable size")
        }
        let mapped = Darwin.mmap(nil, mapBytes, PROT_READ, MAP_PRIVATE, opened.fd, 0)
        guard mapped != MAP_FAILED, let mapped else {
            let err = errno
            _ = Darwin.close(opened.fd)
            throw .weightsCorrupted(path: filePath, reason: "mmap failed: errno \(err)")
        }
        self.descriptor = opened.fd
        self.baseAddress = UnsafeRawPointer(mapped)
        self.mappedByteCount = mapBytes
    }

    consuming func close() {
        if let baseAddress {
            _ = Darwin.munmap(UnsafeMutableRawPointer(mutating: baseAddress), mappedByteCount)
            self.baseAddress = nil
            self.mappedByteCount = 0
        }
        if descriptor >= 0 {
            _ = Darwin.close(descriptor)
            descriptor = -1
        }
    }

    deinit {
        if let baseAddress {
            _ = Darwin.munmap(UnsafeMutableRawPointer(mutating: baseAddress), mappedByteCount)
        }
        if descriptor >= 0 {
            _ = Darwin.close(descriptor)
        }
    }
}

private struct ShardHandleTable: ~Copyable {
    private var storage = UniqueArray<SafetensorsShardHandle>()

    var count: Int { storage.count }

    var mappedCount: Int {
        var mapped = 0
        for idx in 0 ..< storage.count where storage[idx].isMapped {
            mapped += 1
        }
        return mapped
    }

    func isMapped(at index: Int) -> Bool {
        index >= 0 && index < storage.count && storage[index].isMapped
    }

    mutating func reserveCapacity(_ capacity: Int) {
        storage.reserveCapacity(capacity)
    }

    mutating func append(_ handle: consuming SafetensorsShardHandle) {
        storage.append(consume handle)
    }

    mutating func readSlice(at index: Int, offset: Int64, length: Int64) throws(BasaltError) -> Data {
        try storage[index].readSlice(offset: offset, length: length)
    }

    mutating func closeAll() {
        while !storage.isEmpty {
            storage.removeLast().close()
        }
    }
}

public actor LazyWeightStore {
    public static let maxSingleTensorBytes: Int64 = 512 * 1024 * 1024

    public let rootDirectory: URL
    public let topology: CheckpointTopology
    public let maxTensorBytes: Int64

    private let descriptorsByName: [String: TensorDescriptor]
    private let normalizedToRawName: [String: String]
    private let shardIndexByID: [String: Int]
    private var shards: ShardHandleTable
    private var materializedCache: [String: MaterializedTensorSnapshot] = [:]
    private var bytesMaterialized: Int64 = 0
    private var isClosed = false

    public init(
        directory: URL,
        topology: CheckpointTopology? = nil,
        maxTensorBytes: Int64 = LazyWeightStore.maxSingleTensorBytes
    ) throws(BasaltError) {
        guard maxTensorBytes > 0 else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "maxTensorBytes must be positive")
        }
        let validatedDir = try LazyWeightPathGuard.validateDirectory(directory)
        let scanned: CheckpointTopology
        if let topology {
            scanned = topology
        } else {
            scanned = try TensorTopologyScanner().scan(directory: validatedDir)
        }
        var builtShards = ShardHandleTable()
        let built = try Self.buildStoreState(
            directory: validatedDir,
            topology: scanned,
            maxTensorBytes: maxTensorBytes,
            into: &builtShards
        )
        self.rootDirectory = validatedDir
        self.topology = scanned
        self.maxTensorBytes = maxTensorBytes
        self.descriptorsByName = built.descriptorsByName
        self.normalizedToRawName = built.normalizedToRawName
        self.shardIndexByID = built.shardIndexByID
        self.shards = consume builtShards
    }

    public func registeredNames() -> [String] {
        descriptorsByName.keys.sorted()
    }

    public func materializedNames() -> Set<String> {
        Set(materializedCache.keys)
    }

    public func isMaterialized(_ name: String) -> Bool {
        if materializedCache[name] != nil { return true }
        if let raw = normalizedToRawName[name] { return materializedCache[raw] != nil }
        return false
    }

    public func isMapped(shardID: String) -> Bool {
        guard let idx = shardIndexByID[shardID] else { return false }
        return shards.isMapped(at: idx)
    }

    public func stats() -> LazyWeightStoreStats {
        LazyWeightStoreStats(
            shardCount: shards.count,
            registeredTensorCount: descriptorsByName.count,
            materializedTensorCount: materializedCache.count,
            mappedShardCount: shards.mappedCount,
            bytesMaterialized: bytesMaterialized
        )
    }

    public func close() {
        withTaskCancellationShield {
            isClosed = true
            shards.closeAll()
            materializedCache.removeAll(keepingCapacity: false)
            bytesMaterialized = 0
        }
    }
}

extension LazyWeightStore {
    public func loadSlice(_ name: String) throws(BasaltError) -> LazyTensorSlice {
        guard !isClosed else { throw .modelNotLoaded }
        let descriptor = try resolveDescriptor(name)
        let dtype = try Self.validatedDType(descriptor, maxTensorBytes: maxTensorBytes, path: rootDirectory.path)
        let data = try readDescriptorBytes(descriptor, offset: descriptor.byteOffset, length: descriptor.byteLength)
        return LazyTensorSlice(name: descriptor.name, shape: descriptor.shape, dtype: dtype, data: data)
    }

    public func loadTensor(_ name: String) throws(BasaltError) -> MaterializedTensorSnapshot {
        guard !isClosed else { throw .modelNotLoaded }
        let descriptor = try resolveDescriptor(name)
        if let cached = materializedCache[descriptor.name] { return cached }
        let dtype = try Self.validatedDType(descriptor, maxTensorBytes: maxTensorBytes, path: rootDirectory.path)
        let data = try readDescriptorBytes(descriptor, offset: descriptor.byteOffset, length: descriptor.byteLength)
        let array = Self.makeMLXArray(data: data, shape: descriptor.shape, dtype: dtype)
        let snapshot = MaterializedTensorSnapshot(freezing: array)
        materializedCache[descriptor.name] = snapshot
        bytesMaterialized += descriptor.byteLength
        return snapshot
    }

    public func loadExpertSlice(_ name: String, expertIndex: Int) throws(BasaltError) -> MaterializedTensorSnapshot {
        guard !isClosed else { throw .modelNotLoaded }
        let descriptor = try resolveDescriptor(name)
        let cacheKey = "\(descriptor.name)#expert.\(expertIndex)"
        if let cached = materializedCache[cacheKey] { return cached }
        let dtype = try Self.validatedDType(descriptor, maxTensorBytes: maxTensorBytes, path: rootDirectory.path)
        guard descriptor.shape.count >= 2 else {
            throw .weightsCorrupted(path: rootDirectory.path, reason: "expert tensor '\(descriptor.name)' must be >= 2D")
        }
        let numExperts = descriptor.shape[0]
        guard expertIndex >= 0, expertIndex < numExperts else {
            throw .invalidRequestStructure(details: "expertIndex \(expertIndex) out of bounds 0..<\(numExperts) for '\(descriptor.name)'")
        }
        let sliceBytes = descriptor.byteLength / Int64(numExperts)
        guard sliceBytes * Int64(numExperts) == descriptor.byteLength else {
            throw .weightsCorrupted(path: rootDirectory.path, reason: "unaligned expert slice bytes for '\(descriptor.name)'")
        }
        let (sliceOffset, ov) = descriptor.byteOffset.addingReportingOverflow(Int64(expertIndex) * sliceBytes)
        guard !ov else {
            throw .weightsCorrupted(path: rootDirectory.path, reason: "expert slice offset overflow for '\(descriptor.name)'")
        }
        let data = try readDescriptorBytes(descriptor, offset: sliceOffset, length: sliceBytes)
        let sliceShape = [1] + Array(descriptor.shape.dropFirst())
        let snapshot = MaterializedTensorSnapshot(freezing: Self.makeMLXArray(data: data, shape: sliceShape, dtype: dtype))
        materializedCache[cacheKey] = snapshot
        bytesMaterialized += sliceBytes
        return snapshot
    }

    public func loadTensors(_ names: [String]) throws(BasaltError) -> [String: MaterializedTensorSnapshot] {
        var result: [String: MaterializedTensorSnapshot] = [:]
        result.reserveCapacity(names.count)
        for name in names {
            let desc = try resolveDescriptor(name)
            result[desc.name] = try loadTensor(desc.name)
        }
        return result
    }

    public func loadNonColdTensors(
        plan: DynamicGraphPlan,
        options: DynamicKernelBindingOptions
    ) throws(BasaltError) -> [String: MaterializedTensorSnapshot] {
        var loaded: [String: MaterializedTensorSnapshot] = [:]
        for name in descriptorsByName.keys.sorted() {
            guard let desc = descriptorsByName[name] else { continue }
            if Self.isInactiveTowerTensor(desc.normalizedPath, inactiveTowers: plan.inactiveTowers) {
                continue
            }
            if Self.isColdExpertTensor(
                desc.normalizedPath,
                warmExpertsByLayer: options.warmExpertIndicesByLayer,
                lazyMoE: options.lazyMoEExperts
            ) {
                continue
            }
            loaded[desc.name] = try loadTensor(desc.name)
        }
        return loaded
    }

    private func resolveDescriptor(_ name: String) throws(BasaltError) -> TensorDescriptor {
        if let desc = descriptorsByName[name] { return desc }
        if let raw = normalizedToRawName[name], let desc = descriptorsByName[raw] { return desc }
        let norm = TensorTopologyScanner.normalizePath(name)
        if let raw = normalizedToRawName[norm], let desc = descriptorsByName[raw] { return desc }
        throw .weightsCorrupted(path: rootDirectory.path, reason: "tensor '\(name)' not present in checkpoint")
    }

    private func readDescriptorBytes(_ desc: TensorDescriptor, offset: Int64, length: Int64) throws(BasaltError) -> Data {
        guard let shardIdx = shardIndexByID[desc.shardID], shardIdx >= 0, shardIdx < shards.count else {
            throw .weightsCorrupted(path: rootDirectory.path, reason: "missing shard '\(desc.shardID)' for '\(desc.name)'")
        }
        return try shards.readSlice(at: shardIdx, offset: offset, length: length)
    }
}

extension LazyWeightStore {
    public static func isInactiveTowerTensor(_ normalizedPath: String, inactiveTowers: [MultimodalTowerSpec]) -> Bool {
        guard !inactiveTowers.isEmpty else { return false }
        let parts = normalizedPath.split(separator: ".").map { $0.lowercased() }
        for tower in inactiveTowers {
            let prefix = tower.prefix.lowercased()
            if !prefix.isEmpty && (normalizedPath.lowercased().hasPrefix(prefix + ".") || parts.contains(prefix)) {
                return true
            }
            if modalityTokens(for: tower.modality).contains(where: { parts.contains($0) }) {
                return true
            }
        }
        return false
    }

    public static func isColdExpertTensor(
        _ normalizedPath: String,
        warmExpertsByLayer: [Int: Set<Int>],
        lazyMoE: Bool
    ) -> Bool {
        guard lazyMoE else { return false }
        let parts = normalizedPath.split(separator: ".").map { $0.lowercased() }
        let layerIndex = extractLayerIndex(from: parts)
        if let expPos = parts.firstIndex(of: "experts"), expPos + 1 < parts.count, let expertIdx = Int(parts[expPos + 1]) {
            guard let layerIndex else { return true }
            return !(warmExpertsByLayer[layerIndex]?.contains(expertIdx) ?? false)
        }
        if parts.contains("switch_mlp") || parts.contains("switch_glu") {
            return true
        }
        if parts.contains("experts"), parts.last == "gate_up_proj" || parts.last == "down_proj" {
            return true
        }
        return false
    }

    private static func modalityTokens(for modality: TowerModality) -> Set<String> {
        switch modality {
        case .vision:
            ["vision", "vision_tower", "vision_model", "visual", "vision_encoder", "mm_projector", "multi_modal_projector", "merger", "connector"]
        case .audio:
            ["audio", "audio_tower", "audio_model", "audio_encoder", "audio_projector", "speech", "mel_proj", "mel_in", "istft_head"]
        case .videoDiT:
            ["patch_in", "cond_in", "proj_out", "video_in", "video_out", "temporal_mix", "time_proj"]
        case .duplexSpeech:
            ["mimi", "depformer", "text_emb", "text_linear"]
        case .speculativeDraftHead:
            ["mtp", "draft", "draft_head", "spec_head", "eagle", "fc_fuse"]
        }
    }

    private static func extractLayerIndex(from parts: [String]) -> Int? {
        for idx in 0 ..< max(0, parts.count - 1) {
            if ["layers", "layer", "h", "blocks"].contains(parts[idx]), let parsed = Int(parts[idx + 1]) {
                return parsed
            }
        }
        return nil
    }
}

extension LazyWeightStore {
    private struct BuiltState {
        let descriptorsByName: [String: TensorDescriptor]
        let normalizedToRawName: [String: String]
        let shardIndexByID: [String: Int]
    }

    private static func buildStoreState(
        directory: URL,
        topology: CheckpointTopology,
        maxTensorBytes: Int64,
        into shards: inout ShardHandleTable
    ) throws(BasaltError) -> BuiltState {
        shards.reserveCapacity(topology.shardNames.count)
        var shardIndexByID: [String: Int] = [:]
        var shardSizeByID: [String: Int64] = [:]
        for shardName in topology.shardNames {
            try LazyWeightPathGuard.validateSafeChildName(shardName, directoryPath: directory.path)
            let shardURL = directory.appending(component: shardName)
            let opened = try LazyWeightPathGuard.openRegularFileNoFollow(at: shardURL, under: directory)
            _ = Darwin.close(opened.fd)
            shardIndexByID[shardName] = shards.count
            shardSizeByID[shardName] = opened.fileSize
            shards.append(SafetensorsShardHandle(
                shardID: shardName,
                filePath: shardURL.standardizedFileURL.path,
                rootPath: directory.standardizedFileURL.path,
                fileSize: opened.fileSize
            ))
        }
        var byName: [String: TensorDescriptor] = [:]
        var normMap: [String: String] = [:]
        for desc in topology.allTensors {
            guard let fileSize = shardSizeByID[desc.shardID] else {
                throw .weightsCorrupted(path: directory.path, reason: "descriptor '\(desc.name)' references unknown shard '\(desc.shardID)'")
            }
            _ = try validatedDType(desc, maxTensorBytes: maxTensorBytes, path: directory.path)
            let (end, ov) = desc.byteOffset.addingReportingOverflow(desc.byteLength)
            guard desc.byteOffset >= 8, desc.byteLength >= 0, !ov, end <= fileSize else {
                throw .weightsCorrupted(path: directory.path, reason: "out-of-bounds tensor '\(desc.name)' in shard '\(desc.shardID)'")
            }
            byName[desc.name] = desc
            if normMap[desc.normalizedPath] == nil {
                normMap[desc.normalizedPath] = desc.name
            }
        }
        return BuiltState(descriptorsByName: byName, normalizedToRawName: normMap, shardIndexByID: shardIndexByID)
    }

    private static func validatedDType(
        _ descriptor: TensorDescriptor,
        maxTensorBytes: Int64,
        path: String
    ) throws(BasaltError) -> DType {
        guard descriptor.byteLength >= 0, descriptor.byteLength <= maxTensorBytes else {
            throw .weightsCorrupted(path: path, reason: "tensor '\(descriptor.name)' exceeds maxTensorBytes (\(maxTensorBytes))")
        }
        let dtype = try parseSafetensorsDType(descriptor.dtype, name: descriptor.name, path: path)
        var elemCount: Int64 = 1
        for dim in descriptor.shape {
            guard dim >= 0 else {
                throw .weightsCorrupted(path: path, reason: "negative shape dimension in '\(descriptor.name)'")
            }
            let (next, ov) = elemCount.multipliedReportingOverflow(by: Int64(dim))
            guard !ov else {
                throw .weightsCorrupted(path: path, reason: "shape overflow in '\(descriptor.name)'")
            }
            elemCount = next
        }
        let (expectedBytes, ovBytes) = elemCount.multipliedReportingOverflow(by: Int64(dtype.size))
        guard !ovBytes, expectedBytes == descriptor.byteLength else {
            throw .weightsCorrupted(path: path, reason: "byteLength \(descriptor.byteLength) mismatch for '\(descriptor.name)'")
        }
        return dtype
    }

    private static func parseSafetensorsDType(_ raw: String, name: String, path: String) throws(BasaltError) -> DType {
        switch raw.uppercased() {
        case "BOOL": .bool
        case "I8": .int8
        case "U8", "F8_E4M3", "F8_E5M2": .uint8
        case "I16": .int16
        case "U16": .uint16
        case "I32": .int32
        case "U32": .uint32
        case "I64": .int64
        case "U64": .uint64
        case "F16": .float16
        case "BF16": .bfloat16
        case "F32": .float32
        case "F64": .float64
        default:
            throw .weightsCorrupted(path: path, reason: "unsupported dtype '\(raw)' on '\(name)'")
        }
    }

    private static func makeMLXArray(data: Data, shape: [Int], dtype: DType) -> MLXArray {
        guard !data.isEmpty else {
            return MLXArray.zeros(shape, dtype: dtype, stream: .cpu)
        }
        return Device.withDefaultDevice(.cpu) {
            MLXArray(data, shape, dtype: dtype)
        }
    }
}

private enum LazyWeightPathGuard {
    static func validateDirectory(_ directory: URL) throws(BasaltError) -> URL {
        let rawPath = directory.path
        guard !rawPath.isEmpty, !rawPath.contains("\0"),
              !rawPath.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "invalid checkpoint directory path")
        }
        var st = Darwin.stat()
        guard Darwin.lstat(rawPath, &st) == 0 else { throw .modelNotFound(identifier: rawPath) }
        guard (st.st_mode & S_IFMT) != S_IFLNK, (st.st_mode & S_IFMT) == S_IFDIR else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "checkpoint directory must be a non-symlink directory")
        }
        return directory.standardizedFileURL
    }

    static func validateSafeChildName(_ name: String, directoryPath: String) throws(BasaltError) {
        guard !name.isEmpty, !name.contains("\0"), !name.contains("/"), !name.contains("\\"),
              !name.hasPrefix("~"), name != ".", name != ".." else {
            throw .modelConfigurationInvalid(path: directoryPath, reason: "unsafe shard filename '\(name)'")
        }
    }

    static func openRegularFileNoFollow(at fileURL: URL, under rootDirectory: URL) throws(BasaltError) -> (fd: Int32, fileSize: Int64) {
        let rawPath = fileURL.path
        guard !rawPath.isEmpty, !rawPath.contains("\0"),
              !rawPath.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "path traversal '..' is not permitted")
        }
        try verifyContainedNoSymlink(fileURL: fileURL, under: rootDirectory)
        let fd = Darwin.open(rawPath, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
        if fd < 0 {
            let reason = errno == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(errno))
            throw .weightsCorrupted(path: rawPath, reason: reason)
        }
        var st = Darwin.stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            _ = Darwin.close(fd)
            throw .weightsCorrupted(path: rawPath, reason: "shard must be a regular file")
        }
        return (fd, Int64(st.st_size))
    }

    private static func verifyContainedNoSymlink(fileURL: URL, under root: URL) throws(BasaltError) {
        let rootStd = root.standardizedFileURL
        let fileStd = fileURL.standardizedFileURL
        let prefix = rootStd.path.hasSuffix("/") ? rootStd.path : rootStd.path + "/"
        guard fileStd.path.hasPrefix(prefix) else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "file escapes checkpoint directory")
        }
        let relative = String(fileStd.path.dropFirst(prefix.count))
        var cursor = rootStd
        for component in relative.split(separator: "/") {
            cursor = cursor.appending(component: String(component))
            var st = Darwin.stat()
            guard Darwin.lstat(cursor.path, &st) == 0 else {
                throw .weightsCorrupted(path: cursor.path, reason: String(cString: strerror(errno)))
            }
            guard (st.st_mode & S_IFMT) != S_IFLNK else {
                throw .weightsCorrupted(path: cursor.path, reason: "symbolic links are not permitted")
            }
        }
    }
}
