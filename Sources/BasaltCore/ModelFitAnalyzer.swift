import Foundation

public struct ModelFitAnalyzer: Sendable {

    public struct QuantizationFitOption: Codable, Sendable {
        public let bits: Int
        public let name: String
        public let footprintMB: Int
        public let estimatedTPS: Int
        public let score: FourDimensionalScore
        public let fitsBudget: Bool
        public let isOptimal: Bool
    }

    private static let gridBits = [8, 6, 4, 3, 2]
    private static let frameworkOverhead = 0.15

    public static func evaluateQuantizations(
        model: ModelDefinition,
        resources: SystemProfiler.SystemResources,
        tpsMin: Double = 10.0,
        lMin: Int = 4096,
        benchmarkProfile: HardwareBenchmarkProfile? = nil
    ) -> (optimal: QuantizationFitOption, options: [QuantizationFitOption]) {
        let modelBudgetMB = Double(resources.availableRAM) / 1_048_576.0 * 0.85
        let profile = benchmarkProfile ?? HardwareBenchmarkProfileStore.loadSync()
        let kvCacheMB = Double(model.kvGeometry.bytes(tokens: TokenCount(lMin)).rawValue) / 1_048_576

        let evaluated = gridBits.map { bits in
            let footprintMB = Int(weightMB(parametersBillions: model.totalParameters, bits: bits) + kvCacheMB)
            let speed = FitScorer.decodeSpeed(
                model: model, bits: Double(bits), contextTokens: lMin, resources: resources, profile: profile
            )
            let tps = max(1, Int(speed.tps.rounded()))
            let score = FourDimensionalScore(
                quality: min(1.0, max(0.0, model.quality * qualityMultiplier(bits: bits))),
                speed: min(1.0, Double(tps) / 100.0),
                fit: fitScore(ramRatio: Double(footprintMB) / modelBudgetMB),
                context: min(1.0, Double(model.contextWindow) / 65536.0)
            )
            let fits = Double(footprintMB) <= modelBudgetMB && Double(tps) >= tpsMin
            return (bits: bits, footprintMB: footprintMB, tps: tps, score: score, fits: fits)
        }

        let chosen = evaluated.filter { $0.fits }.max { $0.score.quality < $1.score.quality }
        let options = evaluated.map { candidate in
            QuantizationFitOption(
                bits: candidate.bits,
                name: "\(candidate.bits)-bit",
                footprintMB: candidate.footprintMB,
                estimatedTPS: candidate.tps,
                score: candidate.score,
                fitsBudget: candidate.fits,
                isOptimal: candidate.bits == chosen?.bits
            )
        }
        return (optimal: options.first { $0.isOptimal } ?? options[options.count - 1], options: options)
    }

    static func weightMB(parametersBillions: Double, bits: Int) -> Double {
        let weightGB = parametersBillions * (Double(bits) / 8.0) * (1.0 + frameworkOverhead)
        return weightGB * 1e9 / 1_048_576
    }

    static func qualityMultiplier(bits: Int) -> Double {
        switch bits {
        case 8: 1.00
        case 6: 0.98
        case 4: 0.93
        case 3: 0.84
        default: 0.68
        }
    }

    static func fitScore(ramRatio: Double) -> Double {
        if ramRatio <= 0.7 {
            1.0
        } else if ramRatio <= 1.0 {
            1.0 - (ramRatio - 0.7) * 1.66
        } else {
            max(0.0, 0.5 - (ramRatio - 1.0) * 0.5)
        }
    }
}

extension ModelFitAnalyzer {
    public struct StackedExpertsSummary: Sendable, Equatable {
        public let totalShardBytes: ByteCount
        public let expertBytes: ByteCount
        public let ssdResidentBytes: ByteCount
        public let sharedExpertBytes: ByteCount

        public init(
            totalShardBytes: ByteCount,
            expertBytes: ByteCount,
            ssdResidentBytes: ByteCount = .zero,
            sharedExpertBytes: ByteCount = .zero
        ) {
            self.totalShardBytes = totalShardBytes
            self.expertBytes = expertBytes
            self.ssdResidentBytes = ssdResidentBytes
            self.sharedExpertBytes = sharedExpertBytes
        }

        public var workingSetShardBytes: ByteCount { max(.zero, totalShardBytes - ssdResidentBytes) }
        public var residentWeights: ByteCount { max(.zero, totalShardBytes - expertBytes - ssdResidentBytes) }
    }

    public static func hasStackedExperts(in directory: URL) -> Bool {
        stackedExperts(in: directory) != nil
    }

    public static func stackedExperts(in directory: URL) -> StackedExpertsSummary? {
        guard let config = ModelCache.config(at: directory),
              let modelType = config["model_type"] as? String, !modelType.isEmpty,
              config["qtip"] == nil,
              config["flatquant_quantization"] == nil,
              config["lirquant_quantization"] == nil else {
            return nil
        }
        let shards = safetensorsShards(in: directory)
        guard !shards.isEmpty else { return nil }
        var totalShardBytes: Int64 = 0
        var expertBytes: Int64 = 0
        var ssdResidentBytes: Int64 = 0
        var sharedExpertBytes: Int64 = 0
        var weightCount = 0
        for url in shards {
            guard let parsed = inspectShardPartition(at: url) else { return nil }
            totalShardBytes += parsed.fileSize
            expertBytes += parsed.expertBytes
            ssdResidentBytes += parsed.ssdResidentBytes
            sharedExpertBytes += parsed.sharedExpertBytes
            weightCount += parsed.weightCount
        }
        return weightCount > 0 ? StackedExpertsSummary(
            totalShardBytes: ByteCount(totalShardBytes),
            expertBytes: ByteCount(expertBytes),
            ssdResidentBytes: ByteCount(ssdResidentBytes),
            sharedExpertBytes: ByteCount(sharedExpertBytes)
        ) : nil
    }

    public static func classifyDirectory(
        _ directory: URL, workingSetBudget: ByteCount, kvBytes: ByteCount = .zero, streaming: ExpertStreaming = ExpertStreaming(),
        host: ExpertArenaHost = .current(), perLayerTableOnDisk: Bool = false
    ) -> (fitLevel: FitLevel, streaming: ExpertStreamingFootprint?) {
        if let edge0 = edge0PackSummary(in: directory) {
            return classifyEdge0(edge0, directory: directory, workingSetBudget: workingSetBudget, kvBytes: kvBytes, streaming: streaming, host: host)
        }
        let shards = safetensorsShards(in: directory)
        let rawWeights = ByteCount(shards.reduce(Int64(0)) { $0 + resolvedFileSize(of: $1) })
        let weights = max(.zero, rawWeights - ssdResidentBytes(in: directory, perLayerTableOnDisk: perLayerTableOnDisk))
        guard rawWeights > .zero else { return (.tooTight, nil) }
        let level = MemoryEvaluator.fitLevel(required: weights + kvBytes, budget: workingSetBudget)
        guard level == .tooTight || residentContext(directory, weights: weights, budget: workingSetBudget) < residentContextFloor else {
            return (level, nil)
        }
        let scopedHost = ExpertArenaHost(
            totalRAMBytes: max(host.totalRAMBytes, workingSetBudget),
            availableMemoryBytes: min(host.availableMemoryBytes, workingSetBudget),
            metalWorkingSetBytes: host.metalWorkingSetBytes > .zero ? min(host.metalWorkingSetBytes, workingSetBudget) : workingSetBudget
        )
        guard let summary = stackedExperts(in: directory),
              let footprint = ExpertStreamingFootprint(
                  residentWeights: summary.residentWeights, expertBytes: summary.expertBytes, kv: kvBytes, host: scopedHost, streaming: streaming),
              footprint.required <= workingSetBudget else {
            return (level, nil)
        }
        return (.moeTieredStreaming, footprint)
    }

    public static let residentContextFloor = 8_192

    public static func estimatedKVBytes(
        directory: URL,
        contextLength: Int = residentContextFloor,
        kvPrecision: KVPrecision? = nil,
        kvZones: KVZones? = nil
    ) -> ByteCount {
        guard let geometry = KVCacheGeometry.load(modelDirectory: directory) else { return .zero }
        return geometry.bytes(tokens: TokenCount(max(0, contextLength)), kvPrecision: kvPrecision, zones: kvZones)
    }

    static func residentContext(_ directory: URL, weights: ByteCount, budget: ByteCount) -> Int {
        guard let geometry = KVCacheGeometry.load(modelDirectory: directory) else { return .max }
        return MemoryEvaluator.contextBudget(budget: budget, weights: weights, kv: geometry, kvPrecision: nil, kvZones: nil)
    }

    public static func autoExpertStreaming(
        directory: URL, workingSetBudget: ByteCount, kvBytes: ByteCount = .zero, explicit: ExpertStreaming? = nil,
        disabled: Bool = false, environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> ExpertStreaming? {
        if let explicit { return disabled ? nil : explicit }
        guard !disabled, !ExpertStreaming.isDisabledByEnvironment(environment) else { return nil }
        return classifyDirectory(directory, workingSetBudget: workingSetBudget, kvBytes: kvBytes).fitLevel == .moeTieredStreaming
            ? ExpertStreaming() : nil
    }

    private static func resolvedFileSize(of url: URL) -> Int64 {
        (try? FileManager.default.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)[.size] as? Int64) ?? 0
    }

    static func isBareStackedExpertKey(_ key: String) -> Bool {
        key.hasSuffix(".experts.gate_up_proj")
            || key.hasSuffix(".experts.down_proj")
            || key.hasSuffix(".feed_forward.up_proj")
            || key.hasSuffix(".feed_forward.down_proj")
    }

    static func isStackedExpertKey(_ key: String) -> Bool {
        key.contains(".switch_mlp.") || key.contains(".switch_glu.")
            || key.contains(".experts.gate_proj.") || key.contains(".experts.up_proj.") || key.contains(".experts.down_proj.")
            || key.contains(".experts.gate_up_proj.") || key.contains(".experts.w13.") || key.contains(".experts.w2.")
            || key.hasSuffix(".feed_forward.up_proj_scale") || key.hasSuffix(".feed_forward.down_proj_scale")
            || key.contains(".feed_forward.up_proj.") || key.contains(".feed_forward.down_proj.")
            || isBareStackedExpertKey(key)
    }

    static func stackedTensorBytes(
        key: String, value: Any, headerLength: Int, fileSize: Int64
    ) -> (bytes: Int64, isWeight: Bool)? {
        let payloadLimit = fileSize - 8 - Int64(headerLength)
        guard let parsed = stackedTensorSpanAndShape(value: value, payloadLimit: payloadLimit) else { return nil }
        if key.hasSuffix(".weight") || isBareStackedExpertKey(key) {
            guard parsed.shape.count == 3, parsed.shape[0] > 1, parsed.spanBytes % parsed.shape[0] == 0 else { return nil }
            return (Int64(parsed.spanBytes), true)
        }
        return auxiliaryStackedBytes(key: key, shape: parsed.shape, spanBytes: parsed.spanBytes)
    }
}

extension ModelFitAnalyzer {
    public static func photonKVFootprint(
        directory: URL,
        contextLength: Int = residentContextFloor
    ) -> PHOTONKVFootprintEstimate? {
        let configURL = directory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configURL),
              let config = try? JSONDecoder().decode(PHOTONConfiguration.self, from: data).validated() else {
            return nil
        }
        return PHOTONChunkScheduleCore.kvFootprint(config, tokens: TokenCount(max(0, contextLength)))
    }

    public static func estimatedPHOTONKVBytes(
        directory: URL,
        contextLength: Int = residentContextFloor,
        mode: PHOTONDecodingMode? = nil
    ) -> ByteCount? {
        let configURL = directory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configURL),
              let config = try? JSONDecoder().decode(PHOTONConfiguration.self, from: data).validated() else {
            return nil
        }
        let estimate = PHOTONChunkScheduleCore.kvFootprint(config, tokens: TokenCount(max(0, contextLength)))
        return ByteCount(estimate.activeBytes(for: mode ?? config.decodingMode))
    }

    private static func stackedTensorSpanAndShape(
        value: Any, payloadLimit: Int64
    ) -> (spanBytes: Int, shape: [Int])? {
        guard let entry = value as? [String: Any], let shape = entry["shape"] as? [Int],
              let offsets = entry["data_offsets"] as? [Int], offsets.count == 2,
              0 <= offsets[0], offsets[0] < offsets[1], Int64(offsets[1]) <= payloadLimit else {
            return nil
        }
        return (offsets[1] - offsets[0], shape)
    }

    private static func auxiliaryStackedBytes(
        key: String, shape: [Int], spanBytes: Int
    ) -> (bytes: Int64, isWeight: Bool)? {
        if [".scales", ".biases", ".bias", ".global_scale", "_proj_scale"].contains(where: key.hasSuffix) {
            guard !shape.isEmpty, shape[0] > 1, spanBytes % shape[0] == 0 else { return nil }
            return (Int64(spanBytes), false)
        }
        let expectedRank = key.hasSuffix(".codebook") ? 3 : ([".pre_scale", ".levels"].contains(where: key.hasSuffix) ? 2 : 0)
        guard expectedRank > 0, shape.count == expectedRank, shape[0] > 1, spanBytes % shape[0] == 0 else {
            return (0, false)
        }
        return (Int64(spanBytes), false)
    }
}

extension ModelFitAnalyzer {
    public static func safetensorsShards(in directory: URL) -> [URL] {
        let index = directory.appending(component: "model.safetensors.index.json")
        if let data = try? Data(contentsOf: index),
           let map = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["weight_map"] as? [String: String] {
            let names = Set(map.values).sorted()
            let urls = names.map { directory.appending(component: $0) }
            if !names.isEmpty, names.allSatisfy(isSafeShardName), urls.allSatisfy({ FileManager.default.fileExists(atPath: $0.path) }) { return urls }
        }
        let entries = ((try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        let primary = entries.filter { !isSidecarSafetensorsName($0.lastPathComponent) }
        return primary.isEmpty ? entries : primary
    }

    public static func isSafeShardName(_ name: String) -> Bool {
        !name.isEmpty && !name.contains("/") && name != "." && name != ".."
    }

    public static func isSidecarSafetensorsName(_ name: String) -> Bool {
        name == "mtp.safetensors" || name == "model-mtp.safetensors"
            || name == "mtp-4bit.safetensors" || name == "mtp-8bit.safetensors"
    }

    static func isUnfusedExpertKey(_ key: String) -> Bool {
        let parts = key.split(separator: ".", omittingEmptySubsequences: false)
        let count = parts.count
        guard count >= 5, parts[count - 4] == "experts", let index = Int(parts[count - 3]), index >= 0 else {
            return false
        }
        let proj = parts[count - 2]
        let suffix = parts[count - 1]
        let validProj = proj == "gate_proj" || proj == "up_proj" || proj == "down_proj"
            || proj == "w1" || proj == "w2" || proj == "w3"
        let validSuffix = suffix == "weight" || suffix == "scales" || suffix == "biases"
            || suffix == "bias" || suffix == "global_scale"
        return validProj && validSuffix
    }

    static func unfusedTensorBytes(
        key: String, value: Any, headerLength: Int, fileSize: Int64
    ) -> (bytes: Int64, isWeight: Bool)? {
        let payloadLimit = fileSize - 8 - Int64(headerLength)
        guard let entry = value as? [String: Any], let shape = entry["shape"] as? [Int],
              let offsets = entry["data_offsets"] as? [Int], offsets.count == 2,
              0 <= offsets[0], offsets[0] < offsets[1], Int64(offsets[1]) <= payloadLimit else {
            return nil
        }
        let spanBytes = Int64(offsets[1] - offsets[0])
        if key.hasSuffix(".weight") {
            guard shape.count == 2 else { return nil }
            return (spanBytes, true)
        }
        if key.hasSuffix(".global_scale") {
            guard shape.count <= 1 else { return nil }
            return (spanBytes, false)
        }
        if key.hasSuffix(".scales") || key.hasSuffix(".biases") || key.hasSuffix(".bias") {
            guard !shape.isEmpty else { return nil }
            return (spanBytes, false)
        }
        return (0, false)
    }
}
