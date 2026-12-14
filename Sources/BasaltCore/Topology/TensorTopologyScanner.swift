import Darwin
import Foundation

public struct TensorTopologyScanner: Sendable {
    public static let maxHeaderBytes = 100_000_000
    public static let maxIndexBytes = 33_554_432
    public static let maxConfigBytes = 16_777_216
    public static let maxYAMLBytes = 4_194_304

    public init() {}

    public func scan(directory: URL, yamlOverrides: String? = nil) throws(BasaltError) -> CheckpointTopology {
        var overrides: [String: TopologyConfigValue] = [:]
        if let yamlOverrides {
            overrides = try Self.parseYAMLOverrides(yamlOverrides)
        }
        return try scanWithOverrides(directory: directory, overrides: overrides)
    }

    public func scan(directory: URL, yamlOverrideURL: URL) throws(BasaltError) -> CheckpointTopology {
        let data = try TopologyFileGuard.readStandaloneFileNoFollow(at: yamlOverrideURL, maxBytes: Self.maxYAMLBytes)
        let overrides = try Self.parseYAMLOverrides(String(decoding: data, as: UTF8.self), path: yamlOverrideURL.path)
        return try scanWithOverrides(directory: directory, overrides: overrides)
    }

    public func scanShard(
        at shardURL: URL,
        shardID: String? = nil
    ) throws(BasaltError) -> (tensors: [TensorDescriptor], metadata: [String: String], fileSize: Int64) {
        guard let opened = try TopologyFileGuard.openRegularFileNoFollow(at: shardURL, under: nil, allowMissing: false) else {
            throw .weightsCorrupted(path: shardURL.path, reason: "safetensors shard not found")
        }
        defer { _ = Darwin.close(opened.fd) }
        let header = try SafetensorsHeaderReader.readHeader(
            fd: opened.fd, fileSize: opened.fileSize, shardID: shardID ?? shardURL.lastPathComponent, path: shardURL.path
        )
        return (header.tensors, header.metadata, opened.fileSize)
    }

    public func loadConfigSnapshot(in directory: URL, yamlOverrides: String? = nil) throws(BasaltError) -> ConfigSnapshot? {
        let dirURL = try TopologyFileGuard.validateDirectory(directory)
        var overrides: [String: TopologyConfigValue] = [:]
        if let yamlOverrides {
            overrides = try Self.parseYAMLOverrides(yamlOverrides)
        }
        return try loadConfig(in: dirURL, overrides: overrides)
    }

    public func loadConfigSnapshot(in directory: URL, yamlOverrideURL: URL) throws(BasaltError) -> ConfigSnapshot? {
        let dirURL = try TopologyFileGuard.validateDirectory(directory)
        let data = try TopologyFileGuard.readStandaloneFileNoFollow(at: yamlOverrideURL, maxBytes: Self.maxYAMLBytes)
        let overrides = try Self.parseYAMLOverrides(String(decoding: data, as: UTF8.self), path: yamlOverrideURL.path)
        return try loadConfig(in: dirURL, overrides: overrides)
    }

    public static func normalizePath(_ rawName: String) -> String {
        var current = rawName
        let prefixes = ["model.", "language_model.", "transformer.", "backbone.", "diffusion_model."]
        var stripped = true
        while stripped {
            stripped = false
            for prefix in prefixes where current.hasPrefix(prefix) {
                current = String(current.dropFirst(prefix.count))
                stripped = true
                break
            }
        }
        return current
    }

    public static func detectQuantization(tensors: [TensorDescriptor], config: ConfigSnapshot?) -> QuantizationMetadataHint {
        TopologyClassifier.detectQuantization(tensors: tensors, config: config)
    }

    public static func parseYAMLOverrides(_ yaml: String, path: String = "overrides.yaml") throws(BasaltError) -> [String: TopologyConfigValue] {
        try TopologyYAMLParser.parse(yaml, path: path)
    }
}

extension TensorTopologyScanner {
    private func scanWithOverrides(directory: URL, overrides: [String: TopologyConfigValue]) throws(BasaltError) -> CheckpointTopology {
        let dirURL = try TopologyFileGuard.validateDirectory(directory)
        let config = try loadConfig(in: dirURL, overrides: overrides)
        let mediaDir = ArchitectureIntrospector.resolveMediaDiTShardDirectory(dirURL: dirURL, config: config)
        let candidateDir = mediaDir == dirURL
            ? ArchitectureIntrospector.resolveMagentaShardDirectory(dirURL: dirURL, config: config)
            : mediaDir
        let shardDir = try TopologyFileGuard.validateDirectory(candidateDir)
        let discovery = try discoverShards(in: shardDir)
        var allDescriptors: [TensorDescriptor] = []
        var mergedMetadata: [String: String] = [:]
        var seenTensorShard: [String: String] = [:]
        var totalBytes: Int64 = 0

        for shardName in discovery.shardNames {
            try TopologyFileGuard.validateSafeChildName(shardName, directoryPath: shardDir.path)
            let shardURL = shardDir.appending(component: shardName)
            guard let opened = try TopologyFileGuard.openRegularFileNoFollow(at: shardURL, under: shardDir, allowMissing: false) else {
                throw .weightsCorrupted(path: shardURL.path, reason: "referenced safetensors shard is missing")
            }
            defer { _ = Darwin.close(opened.fd) }
            totalBytes += opened.fileSize
            let header = try SafetensorsHeaderReader.readHeader(
                fd: opened.fd, fileSize: opened.fileSize, shardID: shardName, path: shardURL.path
            )
            for (k, v) in header.metadata where mergedMetadata[k] == nil { mergedMetadata[k] = v }
            for descriptor in header.tensors {
                if let prior = seenTensorShard[descriptor.name] {
                    throw .weightsCorrupted(path: shardURL.path, reason: "duplicate tensor '\(descriptor.name)' across shards '\(prior)' and '\(shardName)'")
                }
                seenTensorShard[descriptor.name] = shardName
                allDescriptors.append(descriptor)
            }
        }

        if let expectedMap = discovery.weightMap {
            for (tensorName, expectedShard) in expectedMap where seenTensorShard[tensorName] != expectedShard {
                throw .modelConfigurationInvalid(
                    path: dirURL.path,
                    reason: "index maps '\(tensorName)' to '\(expectedShard)', but shard header does not contain it"
                )
            }
        }

        return TopologyClassifier.buildTopology(
            sourcePath: dirURL.path, shardNames: discovery.shardNames, totalFileBytes: totalBytes,
            tensors: allDescriptors, metadata: mergedMetadata, config: config
        )
    }

    private func loadConfig(in dirURL: URL, overrides: [String: TopologyConfigValue]) throws(BasaltError) -> ConfigSnapshot? {
        for relPath in ["config.json", "transformer/config.json"] {
            let configURL = relPath == "config.json" ? dirURL.appending(component: "config.json") : dirURL.appending(path: relPath)
            guard let data = try TopologyFileGuard.readChildFileNoFollow(
                at: configURL, under: dirURL, maxBytes: Self.maxConfigBytes, allowMissing: true
            ) else { continue }
            guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw .modelConfigurationInvalid(path: configURL.path, reason: "malformed config.json")
            }
            guard case .object(let fields) = try TopologyConfigValue.fromJSONObject(json, path: configURL.path) else {
                throw .modelConfigurationInvalid(path: configURL.path, reason: "config.json root must be an object")
            }
            return ConfigSnapshot(rawFields: fields).merging(overrides: overrides)
        }
        return try loadYAMLConfigFallback(in: dirURL, overrides: overrides)
    }

    private func discoverShards(in dirURL: URL) throws(BasaltError) -> (shardNames: [String], weightMap: [String: String]?) {
        for indexName in ["model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json"] {
            let indexURL = dirURL.appending(component: indexName)
            guard let indexData = try TopologyFileGuard.readChildFileNoFollow(at: indexURL, under: dirURL, maxBytes: Self.maxIndexBytes, allowMissing: true) else { continue }
            guard let json = try? JSONSerialization.jsonObject(with: indexData) as? [String: Any],
                  let weightMap = json["weight_map"] as? [String: String], !weightMap.isEmpty else {
                throw .modelConfigurationInvalid(path: indexURL.path, reason: "malformed \(indexName)")
            }
            for shardName in weightMap.values { try TopologyFileGuard.validateSafeChildName(shardName, directoryPath: dirURL.path) }
            return (Set(weightMap.values).sorted(), weightMap)
        }

        let entries: [URL]
        do {
            entries = try FileManager.default.contentsOfDirectory(at: dirURL, includingPropertiesForKeys: nil)
        } catch {
            throw .modelConfigurationInvalid(path: dirURL.path, reason: "cannot enumerate checkpoint directory")
        }
        let shardFiles = entries.filter { $0.pathExtension == "safetensors" }.map(\.lastPathComponent).sorted()
        let primary = shardFiles.filter { !ModelFitAnalyzer.isSidecarSafetensorsName($0) }
        let selected = primary.isEmpty ? shardFiles : primary
        guard !selected.isEmpty else { throw .modelConfigurationInvalid(path: dirURL.path, reason: "no .safetensors shards found") }
        return (selected, nil)
    }
}

enum TopologyFileGuard {
    static func validateDirectory(_ directory: URL) throws(BasaltError) -> URL {
        let rawPath = directory.path
        guard !rawPath.isEmpty, !rawPath.contains("\0") else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "checkpoint directory path is empty")
        }
        guard !rawPath.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "path traversal '..' is not permitted")
        }
        var st = stat()
        guard Darwin.lstat(rawPath, &st) == 0 else { throw .modelNotFound(identifier: rawPath) }
        guard (st.st_mode & S_IFMT) != S_IFLNK else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "symbolic links are not permitted for checkpoint directories")
        }
        guard (st.st_mode & S_IFMT) == S_IFDIR else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "checkpoint path is not a directory")
        }
        return directory.standardizedFileURL
    }

    static func validateSafeChildName(_ name: String, directoryPath: String) throws(BasaltError) {
        guard !name.isEmpty, !name.contains("\0"), !name.contains("/"), !name.contains("\\"),
              !name.hasPrefix("~"), name != ".", name != ".." else {
            throw .modelConfigurationInvalid(path: directoryPath, reason: "unsafe shard filename '\(name)'")
        }
    }

    static func openRegularFileNoFollow(
        at fileURL: URL, under rootDirectory: URL?, allowMissing: Bool
    ) throws(BasaltError) -> (fd: Int32, fileSize: Int64)? {
        let rawPath = fileURL.path
        guard !rawPath.isEmpty, !rawPath.contains("\0"),
              !rawPath.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "path traversal '..' is not permitted")
        }
        if let rootDirectory {
            try verifyContainedNoSymlink(fileURL: fileURL, under: rootDirectory, allowMissing: allowMissing)
        }
        let fd = Darwin.open(rawPath, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
        if fd < 0 {
            let code = errno
            if allowMissing && code == ENOENT { return nil }
            let reason = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw .weightsCorrupted(path: rawPath, reason: reason)
        }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            _ = Darwin.close(fd)
            throw .weightsCorrupted(path: rawPath, reason: "target must be a regular file")
        }
        return (fd, Int64(st.st_size))
    }

    private static func verifyContainedNoSymlink(fileURL: URL, under root: URL, allowMissing: Bool) throws(BasaltError) {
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
            var st = stat()
            if Darwin.lstat(cursor.path, &st) != 0 {
                if allowMissing && errno == ENOENT { return }
                throw .weightsCorrupted(path: cursor.path, reason: String(cString: strerror(errno)))
            }
            guard (st.st_mode & S_IFMT) != S_IFLNK else {
                throw .weightsCorrupted(path: cursor.path, reason: "symbolic links are not permitted")
            }
        }
    }

    static func readChildFileNoFollow(at fileURL: URL, under rootDirectory: URL, maxBytes: Int, allowMissing: Bool) throws(BasaltError) -> Data? {
        guard let opened = try openRegularFileNoFollow(at: fileURL, under: rootDirectory, allowMissing: allowMissing) else { return nil }
        return try readOpenedFile(fd: opened.fd, fileSize: opened.fileSize, maxBytes: maxBytes, path: fileURL.path)
    }

    static func readStandaloneFileNoFollow(at fileURL: URL, maxBytes: Int) throws(BasaltError) -> Data {
        guard let opened = try openRegularFileNoFollow(at: fileURL, under: nil, allowMissing: false) else {
            throw .modelNotFound(identifier: fileURL.path)
        }
        return try readOpenedFile(fd: opened.fd, fileSize: opened.fileSize, maxBytes: maxBytes, path: fileURL.path)
    }

    private static func readOpenedFile(fd: Int32, fileSize: Int64, maxBytes: Int, path: String) throws(BasaltError) -> Data {
        defer { _ = Darwin.close(fd) }
        guard fileSize >= 0, fileSize <= Int64(maxBytes) else {
            throw .modelConfigurationInvalid(path: path, reason: "file exceeds \(maxBytes) byte limit")
        }
        do {
            return try FileHandle(fileDescriptor: fd, closeOnDealloc: false).read(upToCount: maxBytes + 1) ?? Data()
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "cannot read file: \(error.localizedDescription)")
        }
    }
}

private enum SafetensorsHeaderReader {
    static let maxJSONDepth = 32

    static func readHeader(
        fd: Int32, fileSize: Int64, shardID: String, path: String
    ) throws(BasaltError) -> (tensors: [TensorDescriptor], metadata: [String: String]) {
        guard fileSize >= 8 else { throw .weightsCorrupted(path: path, reason: "safetensors file smaller than 8 bytes") }
        let mapLength = Int(min(fileSize, Int64(8 + TensorTopologyScanner.maxHeaderBytes)))
        let mapped = Darwin.mmap(nil, mapLength, PROT_READ, MAP_PRIVATE, fd, 0)
        guard mapped != MAP_FAILED, let base = mapped else {
            throw .weightsCorrupted(path: path, reason: "mmap failed: errno \(errno)")
        }
        defer { _ = Darwin.munmap(base, mapLength) }

        let raw = RawSpan(_unsafeStart: UnsafeRawPointer(base), byteCount: mapLength)
        let headerLenU64 = UInt64(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: 0, as: UInt64.self))
        guard headerLenU64 > 0, headerLenU64 <= UInt64(TensorTopologyScanner.maxHeaderBytes), headerLenU64 <= UInt64(fileSize - 8) else {
            throw .weightsCorrupted(path: path, reason: "invalid or out-of-bounds safetensors header length")
        }
        let headerLen = Int(headerLenU64)
        let root = try parseHeaderJSON(span: raw.extracting(8 ..< (8 + headerLen)), path: path)
        let payloadStart = Int64(8 + headerLen)
        return try parseEntries(root: root, payloadStart: payloadStart, payloadBytes: fileSize - payloadStart, shardID: shardID, path: path)
    }

    private static func parseHeaderJSON(span: RawSpan, path: String) throws(BasaltError) -> [String: Any] {
        guard span.withUnsafeBytes({ validateJSONNesting($0) }) else {
            throw .weightsCorrupted(path: path, reason: "corrupt or excessively nested safetensors JSON header")
        }
        let parsed: Any? = span.withUnsafeBytes { buf in
            guard let ptr = buf.baseAddress else { return nil }
            return try? JSONSerialization.jsonObject(with: Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: ptr), count: buf.count, deallocator: .none))
        }
        guard let root = parsed as? [String: Any] else {
            throw .weightsCorrupted(path: path, reason: "malformed safetensors JSON header")
        }
        return root
    }

    private static func validateJSONNesting(_ bytes: UnsafeRawBufferPointer) -> Bool {
        var (depth, inString, escaped) = (0, false, false)
        for byte in bytes {
            if inString {
                if escaped { escaped = false }
                else if byte == 0x5C { escaped = true }
                else if byte == 0x22 { inString = false }
            } else if byte == 0x22 {
                inString = true
            } else if byte == 0x7B || byte == 0x5B {
                depth += 1
                if depth > maxJSONDepth { return false }
            } else if byte == 0x7D || byte == 0x5D {
                depth -= 1
                if depth < 0 { return false }
            }
        }
        return !inString && depth == 0
    }

    private static func parseEntries(
        root: [String: Any], payloadStart: Int64, payloadBytes: Int64, shardID: String, path: String
    ) throws(BasaltError) -> (tensors: [TensorDescriptor], metadata: [String: String]) {
        var metadata: [String: String] = [:]
        if let rawMeta = root["__metadata__"], !(rawMeta is NSNull) {
            guard let typedMeta = rawMeta as? [String: String] else {
                throw .weightsCorrupted(path: path, reason: "malformed __metadata__ in safetensors header")
            }
            metadata = typedMeta
        }
        var descriptors: [TensorDescriptor] = []
        var spans: [(name: String, begin: Int64, end: Int64)] = []
        descriptors.reserveCapacity(root.count)
        spans.reserveCapacity(root.count)

        for (name, value) in root where name != "__metadata__" {
            guard !name.isEmpty, let entry = value as? [String: Any],
                  let dtype = entry["dtype"] as? String, !dtype.isEmpty,
                  let rawShape = entry["shape"] as? [Any],
                  let rawOffsets = entry["data_offsets"] as? [Any], rawOffsets.count == 2 else {
                throw .weightsCorrupted(path: path, reason: "malformed tensor entry '\(name)' in safetensors header")
            }
            let shape = try parseShape(rawShape, name: name, path: path)
            guard let begin = exactNonNegativeInt64(rawOffsets[0]), let end = exactNonNegativeInt64(rawOffsets[1]),
                  begin <= end, end <= payloadBytes else {
                throw .weightsCorrupted(path: path, reason: "out-of-bounds data_offsets for tensor '\(name)'")
            }
            let (absOffset, overflow) = payloadStart.addingReportingOverflow(begin)
            guard !overflow else { throw .weightsCorrupted(path: path, reason: "byte offset overflow for tensor '\(name)'") }
            spans.append((name: name, begin: begin, end: end))
            descriptors.append(TensorDescriptor(
                name: name, shape: shape, dtype: dtype,
                byteOffset: absOffset, byteLength: end - begin, shardID: shardID
            ))
        }
        guard !descriptors.isEmpty else { throw .weightsCorrupted(path: path, reason: "safetensors header contains no tensors") }
        var cursor: Int64 = 0
        for span in spans.sorted(by: { ($0.begin, $0.end) < ($1.begin, $1.end) }) {
            guard span.begin >= cursor else { throw .weightsCorrupted(path: path, reason: "overlapping data_offsets at tensor '\(span.name)'") }
            cursor = span.end
        }
        return (descriptors, metadata)
    }

    private static func parseShape(_ rawShape: [Any], name: String, path: String) throws(BasaltError) -> [Int] {
        var shape: [Int] = []
        shape.reserveCapacity(rawShape.count)
        for item in rawShape {
            guard let dim = exactNonNegativeInt64(item), dim <= Int64(Int.max) else {
                throw .weightsCorrupted(path: path, reason: "invalid shape dimension for tensor '\(name)'")
            }
            shape.append(Int(dim))
        }
        return shape
    }

    private static func exactNonNegativeInt64(_ raw: Any) -> Int64? {
        guard let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID(), let val = raw as? Int64, val >= 0 else { return nil }
        return val
    }
}

private enum TopologyClassifier {
    enum Partition {
        case layer(Int)
        case embeddingOrHead
        case multimodalTower
        case auxiliaryBuffer
    }

    private static let multimodalTokens: Set<String> = [
        "vision", "vision_tower", "vision_model", "visual", "vision_encoder",
        "audio", "audio_tower", "audio_model", "audio_encoder", "speech",
        "mm_projector", "multi_modal_projector", "projector", "merger", "connector",
        "image_newline", "view_separator", "view_seperator",
    ]
    private static let auxiliaryTokens: Set<String> = [
        "inv_freq", "cos_cached", "sin_cached", "causal_mask", "running_mean",
        "running_var", "num_batches_tracked", "rotary_emb", "freqs_cis", "mtp", "draft",
    ]
    private static let layerContainers: Set<String> = [
        "layers", "layer", "h", "blocks", "block", "transformer_blocks", "decoder_layers", "encoder_layers",
    ]
    private static let embeddingHeadTokens: Set<String> = [
        "embed_tokens", "tok_embeddings", "word_embeddings", "wte", "wpe",
        "position_embeddings", "shared", "lm_head", "output", "classifier", "score",
    ]

    static func buildTopology(
        sourcePath: String, shardNames: [String], totalFileBytes: Int64,
        tensors: [TensorDescriptor], metadata: [String: String], config: ConfigSnapshot?
    ) -> CheckpointTopology {
        var layers: [Int: [TensorDescriptor]] = [:]
        var (embeddings, multimodal, auxiliary) = ([TensorDescriptor](), [TensorDescriptor](), [TensorDescriptor]())
        for tensor in tensors {
            switch classify(tensor.normalizedPath) {
            case .layer(let idx): layers[idx, default: []].append(tensor)
            case .embeddingOrHead: embeddings.append(tensor)
            case .multimodalTower: multimodal.append(tensor)
            case .auxiliaryBuffer: auxiliary.append(tensor)
            }
        }
        let sortOrder: (TensorDescriptor, TensorDescriptor) -> Bool = {
            $0.normalizedPath == $1.normalizedPath ? $0.name < $1.name : $0.normalizedPath < $1.normalizedPath
        }
        for key in layers.keys { layers[key]?.sort(by: sortOrder) }
        return CheckpointTopology(
            summary: CheckpointTopology.SourceSummary(
                sourcePath: sourcePath, shardNames: shardNames, totalFileBytes: totalFileBytes,
                tensorCount: tensors.count, metadata: metadata
            ),
            partitions: CheckpointTopology.Partitions(
                layers: layers, embeddingsAndHeads: embeddings.sorted(by: sortOrder),
                multimodalTowers: multimodal.sorted(by: sortOrder), auxiliaryBuffers: auxiliary.sorted(by: sortOrder)
            ),
            quantization: detectQuantization(tensors: tensors, config: config),
            config: config
        )
    }

    static func classify(_ normalizedPath: String) -> Partition {
        let parts = normalizedPath.split(separator: ".").map { $0.lowercased() }
        if parts.contains(where: { multimodalTokens.contains($0) }) { return .multimodalTower }
        if parts.contains(where: { auxiliaryTokens.contains($0) }) { return .auxiliaryBuffer }
        for idx in parts.indices where idx + 1 < parts.count && layerContainers.contains(parts[idx]) {
            if let layerIdx = Int(parts[idx + 1]), layerIdx >= 0 { return .layer(layerIdx) }
        }
        if parts.contains(where: { embeddingHeadTokens.contains($0) }) { return .embeddingOrHead }
        return .auxiliaryBuffer
    }
}

extension TopologyClassifier {
    private static let quantSuffixes = [
        ".scales", ".biases", ".qweight", ".qzeros", ".g_idx",
        ".global_scale", ".weight_scale_2", ".weight_scale_inv", ".weight_scale",
        ".pre_scale", ".row_scale", ".levels", ".macaq_hadamard",
        ".p1", ".p2", ".clip_bounds", ".perm", ".givens_pairs", ".givens_angles", ".diag_scale",
        ".tlut", ".row_scales",
    ]

    static func detectQuantization(tensors: [TensorDescriptor], config: ConfigSnapshot?) -> QuantizationMetadataHint {
        var baseSuffixes: [String: Set<String>] = [:]
        var baseScaleDTypes: [String: String] = [:]
        var scaleDTypes: Set<String> = []
        var foundSuffixes: Set<String> = []
        var (hasScales, hasBiases, hasQWeight) = (false, false, false)

        for tensor in tensors {
            guard let (base, suffix) = splitQuantSuffix(tensor.normalizedPath) else { continue }
            foundSuffixes.insert(suffix)
            baseSuffixes[base, default: []].insert(suffix)
            if suffix == ".scales" {
                hasScales = true
                scaleDTypes.insert(tensor.dtype)
                baseScaleDTypes[base] = tensor.dtype
            } else if suffix == ".biases" { hasBiases = true }
            else if suffix == ".qweight" { hasQWeight = true }
        }

        let cfg = configQuantInfo(config)
        let summary = summarizeSchemes(
            baseSuffixes: baseSuffixes, baseScaleDTypes: baseScaleDTypes, configMethod: cfg.method,
            baseFlags: (hasScales, hasBiases, hasQWeight)
        )
        return QuantizationMetadataHint(
            primaryScheme: selectPrimaryScheme(schemes: summary.schemes, configMethod: cfg.method),
            detectedSchemes: summary.schemes.sorted { $0.rawValue < $1.rawValue },
            quantizedBaseCount: baseSuffixes.count,
            flags: summary.flags,
            details: QuantizationMetadataHint.Details(
                detectedSuffixes: foundSuffixes.sorted(), scaleDTypes: scaleDTypes.sorted(),
                configMethod: cfg.method, bits: cfg.bits, groupSize: cfg.groupSize
            )
        )
    }

    private static func splitQuantSuffix(_ path: String) -> (base: String, suffix: String)? {
        for suffix in quantSuffixes where path.hasSuffix(suffix) {
            return (String(path.dropLast(suffix.count)), suffix)
        }
        if path.hasSuffix("_proj_scale") {
            return (String(path.dropLast("_scale".count)), ".scales")
        }
        return nil
    }

    private static func summarizeSchemes(
        baseSuffixes: [String: Set<String>],
        baseScaleDTypes: [String: String],
        configMethod: String?,
        baseFlags: (scales: Bool, biases: Bool, qweight: Bool)
    ) -> (schemes: Set<QuantizationSchemeKind>, flags: QuantizationMetadataHint.Flags) {
        var schemes: Set<QuantizationSchemeKind> = []
        var (hasMXFP4, hasNVFP4, hasMACaQ, hasFlatQuant, hasLIRQuant) = (false, false, false, false, false)
        for (base, suffixes) in baseSuffixes {
            let hit = classifyBase(suffixes: suffixes, scaleDType: baseScaleDTypes[base], configMethod: configMethod)
            schemes.formUnion(hit.schemes)
            hasMXFP4 = hasMXFP4 || hit.mxfp4
            hasNVFP4 = hasNVFP4 || hit.nvfp4
            hasMACaQ = hasMACaQ || hit.macaq
            hasFlatQuant = hasFlatQuant || hit.flatquant
            hasLIRQuant = hasLIRQuant || hit.lirquant
        }
        let flags = QuantizationMetadataHint.Flags(
            base: QuantizationMetadataHint.Flags(
                hasScales: baseFlags.scales, hasBiases: baseFlags.biases, hasQWeight: baseFlags.qweight,
                hasMXFP4Scales: hasMXFP4, hasNVFP4Scales: hasNVFP4
            ),
            macaq: hasMACaQ, flatquant: hasFlatQuant, lirquant: hasLIRQuant
        )
        return (schemes, flags)
    }

    private static func classifyBase(
        suffixes: Set<String>, scaleDType: String?, configMethod: String?
    ) -> (schemes: [QuantizationSchemeKind], mxfp4: Bool, nvfp4: Bool, macaq: Bool, flatquant: Bool, lirquant: Bool) {
        var out: [QuantizationSchemeKind] = []
        let lir = !suffixes.isDisjoint(with: [".perm", ".givens_pairs", ".givens_angles", ".diag_scale"])
        let flat = !suffixes.isDisjoint(with: [".p1", ".p2", ".clip_bounds"])
        let mac = !suffixes.isDisjoint(with: [".pre_scale", ".row_scale", ".levels", ".macaq_hadamard"])
        if lir { out.append(.lirquant) }
        if flat { out.append(.flatquant) }
        if mac { out.append(.macaq) }
        if !suffixes.isDisjoint(with: [".tlut", ".row_scales"]) { out.append(.qtip) }
        if suffixes.contains(".qweight") { out.append(.qweight) }
        var (mxfp4, nvfp4) = (false, false)
        if suffixes.contains(".global_scale") || suffixes.contains(".weight_scale_2") {
            nvfp4 = true
            out.append(.nvfp4)
        } else if suffixes.contains(".weight_scale_inv") {
            out.append(.fp8)
        } else if suffixes.contains(".scales") && !suffixes.contains(".biases") {
            if configMethod == "nvfp4" { nvfp4 = true; out.append(.nvfp4) }
            else if configMethod == "nf4" { out.append(.nf4) }
            else if scaleDType == "U8" { mxfp4 = true; out.append(.mxfp4) }
            else { out.append(.nf4) }
        } else if suffixes.contains(".scales") {
            out.append(.affine)
        }
        return (out, mxfp4, nvfp4, mac, flat, lir)
    }

    private static func selectPrimaryScheme(schemes: Set<QuantizationSchemeKind>, configMethod: String?) -> QuantizationSchemeKind {
        let priority: [QuantizationSchemeKind] = [.lirquant, .flatquant, .macaq, .qtip, .nvfp4, .mxfp4, .qweight, .nf4, .fp8, .affine]
        for kind in priority where schemes.contains(kind) { return kind }
        if let method = configMethod?.lowercased(), !method.isEmpty {
            let table: [(String, QuantizationSchemeKind)] = [
                ("lirquant", .lirquant), ("flatquant", .flatquant), ("macaq", .macaq), ("qtip", .qtip),
                ("nvfp4", .nvfp4), ("mxfp4", .mxfp4), ("nf4", .nf4), ("fp8", .fp8),
            ]
            for (needle, kind) in table where method.contains(needle) { return kind }
            return .affine
        }
        return schemes.isEmpty ? .none : .unknown
    }

    private static func configQuantInfo(_ config: ConfigSnapshot?) -> (method: String?, bits: Int?, groupSize: Int?) {
        guard let fields = config?.rawFields else { return (nil, nil, nil) }
        let keys = ["lirquant_quantization", "flatquant_quantization", "macaq_quantization", "qtip_quantization", "quantization", "quantization_config"]
        for key in keys {
            guard let block = fields[key]?.objectValue else { continue }
            let method = block["mode"]?.stringValue ?? block["quant_method"]?.stringValue ?? key.replacingOccurrences(of: "_quantization", with: "")
            return (method, block["bits"]?.intValue, block["group_size"]?.intValue)
        }
        return (nil, nil, nil)
    }
}
