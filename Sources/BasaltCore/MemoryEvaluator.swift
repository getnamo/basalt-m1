import Foundation

public struct MemoryAssessment: Sendable, Codable, Equatable {
    public let modelId: String
    public let modelName: String
    public let requiredRAMBytes: Int64
    public let availableRAMBytes: Int64
    public let totalPhysicalRAMBytes: Int64
    public var fitsInMemory: Bool
    public let fitLevel: FitLevel
    public var maxContextBudgetTokens = 0
    public var maxPromptBudgetTokens = 0
    public var warning: String?
    public var recommendation: String?
    public var memoryBudgetBytes: Int64 = 0
    public var expertStreaming: ExpertStreamingFootprint?

    public var requiredRAMFormatted: String {
        formatRAMBytes(requiredRAMBytes)
    }

    public var availableRAMFormatted: String {
        formatRAMBytes(availableRAMBytes)
    }

    public var totalRAMFormatted: String {
        formatRAMBytes(totalPhysicalRAMBytes)
    }

    public init(
        modelId: String, modelName: String, requiredRAMBytes: Int64, availableRAMBytes: Int64, totalPhysicalRAMBytes: Int64,
        fitLevel: FitLevel
    ) {
        self.modelId = modelId
        self.modelName = modelName
        self.requiredRAMBytes = requiredRAMBytes
        self.availableRAMBytes = availableRAMBytes
        self.totalPhysicalRAMBytes = totalPhysicalRAMBytes
        self.fitsInMemory = fitLevel.fitsResident
        self.fitLevel = fitLevel
    }

    public var contextBudgetLine: String {
        guard maxPromptBudgetTokens < maxContextBudgetTokens else { return "\(maxContextBudgetTokens) tokens" }
        return "\(maxContextBudgetTokens) tokens, the prompt at most \(maxPromptBudgetTokens) (prefilled in fp16, quantized after)"
    }

    public var memoryBudgetFormatted: String {
        formatRAMBytes(memoryBudgetBytes)
    }
}

public func formatRAMBytes(_ bytes: Int64) -> String {
    switch bytes {
    case 0..<1_048_576:    return String(format: "%.1f KB", Double(bytes) / 1_024)
    case 0..<1_073_741_824: return String(format: "%.1f MB", Double(bytes) / 1_048_576)
    default:               return String(format: "%.2f GB", Double(bytes) / 1_073_741_824)
    }
}

public actor MemoryEvaluator {
    private let profiler: SystemProfiler
    private let expertStreaming: ExpertStreaming?
    private let disableExpertStreaming: Bool
    private let perLayerTableOnDisk: Bool

    public init(
        profiler: SystemProfiler = SystemProfiler(),
        expertStreaming: ExpertStreaming? = nil,
        disableExpertStreaming: Bool = false,
        perLayerTableOnDisk: Bool = false
    ) {
        self.profiler = profiler
        self.expertStreaming = expertStreaming
        self.disableExpertStreaming = disableExpertStreaming
        self.perLayerTableOnDisk = perLayerTableOnDisk
    }

    public func evaluate(
        modelId: String, contextLength: Int = 4096, kvPrecision: KVPrecision? = nil, kvZones: KVZones? = nil
    ) async -> MemoryAssessment {
        let resources = await profiler.detectResources()
        if let def = ModelDatabase.allModels.first(where: {
            $0.id.lowercased() == modelId.lowercased() ||
            $0.name.lowercased() == modelId.lowercased()
        }) {
            return evaluate(definition: def, resources: resources, contextLength: contextLength, kvPrecision: kvPrecision, kvZones: kvZones)
        }
        let directURL = URL(fileURLWithPath: modelId)
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: directURL.path, isDirectory: &isDir), isDir.boolValue {
            return evaluate(
                directory: directURL, modelId: modelId, resources: resources,
                contextLength: contextLength, kvPrecision: kvPrecision, kvZones: kvZones)
        }
        let localDir = ModelCache.resolve(repoId: modelId) ?? ModelCache.cacheDir(for: modelId)
        if FileManager.default.fileExists(atPath: localDir.path) {
            return evaluate(
                directory: localDir, modelId: modelId, resources: resources,
                contextLength: contextLength, kvPrecision: kvPrecision, kvZones: kvZones)
        }
        if let ergoDef = ModelFitAnalyzer.ergoDefinition(for: modelId) {
            return evaluate(definition: ergoDef, resources: resources, contextLength: contextLength, kvPrecision: kvPrecision, kvZones: kvZones)
        }
        return evaluateHeuristic(modelId: modelId, resources: resources, contextLength: contextLength, kvPrecision: kvPrecision, kvZones: kvZones)
    }

    public func evaluate(
        definition def: ModelDefinition,
        resources: SystemProfiler.SystemResources,
        contextLength: Int = 4096,
        kvPrecision: KVPrecision? = nil,
        kvZones: KVZones? = nil
    ) -> MemoryAssessment {
        let kv = def.kvGeometry
        let weights = ByteCount(def.ramMB * 1024 * 1024)
        let kvBytes = kv.bytes(tokens: TokenCount(contextLength), kvPrecision: kvPrecision, zones: kvZones)
        let oversized = def.quantization.lowercased().contains("bfloat16") || def.quantization.lowercased().contains("fp16") || def.ramMB > 30000
        var footprint = Footprint(required: weights + kvBytes, weights: weights, kv: kv, kvPrecision: kvPrecision, kvZones: kvZones)
        footprint.streaming = streaming(weights: weights, totalParameters: def.totalParameters, activeParameters: def.activeParameters, kv: kvBytes)
        footprint.admitsStreaming = expertStreaming != nil
        return Self.assessment(
            id: def.id, name: def.name,
            footprint: footprint,
            resources: resources,
            subject: "Model",
            recommendation: oversized ? "Use an MLX 4-bit or Dynamic Quant (DQ) quantized version (e.g. AutisticAF/Huihui-Qwen3.8-27B-abliterated-mlx-4Bit or Ex0bit/MYTHOS-26B-A4B-PRISM-PRO-DQ-MLX)." : nil)
    }

    public static func memoryBudget(_ resources: SystemProfiler.SystemResources) -> ByteCount {
        ByteCount(resources.gpuMemory > 0 ? min(resources.gpuMemory, resources.totalRAM) : resources.totalRAM / 4 * 3)
    }

    public static func fitLevel(required: ByteCount, budget: ByteCount) -> FitLevel {
        let share = budget > .zero ? Double(required.rawValue) / Double(budget.rawValue) : .infinity
        switch share {
        case ...0.60: return .perfect
        case ...0.90: return .good
        case ...1.00: return .marginal
        default:      return .tooTight
        }
    }

    public static func contextBudget(
        budget: ByteCount, weights: ByteCount, kv: KVCacheGeometry, kvPrecision: KVPrecision?, kvZones: KVZones?
    ) -> Int {
        let room = kvRoom(budget: budget, weights: weights)
        return min(TokenBudgetCalculator.upperCapTokens, max(0, kv.maxTokens(fitting: room, kvPrecision: kvPrecision, zones: kvZones).rawValue))
    }

    public static func promptBudget(
        budget: ByteCount, weights: ByteCount, kv: KVCacheGeometry, kvPrecision: KVPrecision?, kvZones: KVZones?
    ) -> Int {
        let room = kvRoom(budget: budget, weights: weights)
        return min(TokenBudgetCalculator.upperCapTokens, kv.maxPromptTokens(fitting: room, kvPrecision: kvPrecision, zones: kvZones).rawValue)
    }

    static func kvRoom(budget: ByteCount, weights: ByteCount) -> ByteCount {
        max(.zero, budget - weights) / 2
    }

    struct Footprint: Sendable {
        let required: ByteCount
        let weights: ByteCount
        let kv: KVCacheGeometry
        let kvPrecision: KVPrecision?
        let kvZones: KVZones?
        var streaming: ExpertStreamingFootprint?
        var admitsStreaming = false
    }

    private func streaming(weights: ByteCount, totalParameters: Double, activeParameters: Double, kv: ByteCount) -> ExpertStreamingFootprint? {
        ExpertStreamingFootprint(
            weights: weights, totalParameters: totalParameters, activeParameters: activeParameters, kv: kv,
            streaming: expertStreaming ?? ExpertStreaming())
    }

    static func assessment(
        id: String, name: String, footprint: Footprint, resources: SystemProfiler.SystemResources, subject: String, recommendation: String?
    ) -> MemoryAssessment {
        let budget = memoryBudget(resources)
        let required = footprint.required
        let streaming = footprint.streaming.flatMap { $0.required <= budget ? $0 : nil }
        let level = fitLevel(required: required, budget: budget)
        let shortContext = footprint.admitsStreaming && contextBudget(
            budget: budget, weights: footprint.weights, kv: footprint.kv, kvPrecision: nil, kvZones: nil) < ModelFitAnalyzer.residentContextFloor
        let tier = (level == .tooTight || shortContext) && streaming != nil ? FitLevel.moeTieredStreaming : level
        let admitted = tier == .moeTieredStreaming && footprint.admitsStreaming ? streaming : nil
        let fits = tier.fitsResident || admitted != nil
        var result = MemoryAssessment(
            modelId: id, modelName: name, requiredRAMBytes: required.rawValue, availableRAMBytes: resources.availableRAM,
            totalPhysicalRAMBytes: resources.totalRAM, fitLevel: tier)
        result.fitsInMemory = fits
        result.expertStreaming = tier == .moeTieredStreaming ? streaming : nil
        let weights = admitted.map { $0.residentWeights + $0.expertCache } ?? footprint.weights
        result.maxContextBudgetTokens = contextBudget(
            budget: budget, weights: weights, kv: footprint.kv, kvPrecision: footprint.kvPrecision, kvZones: footprint.kvZones)
        result.maxPromptBudgetTokens = promptBudget(
            budget: budget, weights: weights, kv: footprint.kv, kvPrecision: footprint.kvPrecision, kvZones: footprint.kvZones)
        result.warning = warning(subject: subject, required: admitted?.required ?? required, budget: budget, resources: resources, fits: fits)
        result.recommendation = fits ? nil : recommendation
        result.memoryBudgetBytes = budget.rawValue
        return result
    }

    static func warning(
        subject: String, required: ByteCount, budget: ByteCount, resources: SystemProfiler.SystemResources, fits: Bool
    ) -> String? {
        if !fits {
            return "\(subject) requires ~\(formatRAMBytes(required.rawValue)), more than the \(formatRAMBytes(budget.rawValue)) Metal can use on this Mac (\(formatRAMBytes(resources.totalRAM)) physical)."
        }
        if required > ByteCount(resources.availableRAM) {
            return "Only \(formatRAMBytes(resources.availableRAM)) is free right now; loading the model makes macOS compress or swap other apps' memory."
        }
        return nil
    }

    private func evaluateHeuristic(
        modelId: String,
        resources: SystemProfiler.SystemResources,
        contextLength: Int,
        kvPrecision: KVPrecision?,
        kvZones: KVZones?
    ) -> MemoryAssessment {
        let info = HFModelInfo(id: modelId, downloads: nil, likes: nil, tags: nil)
        var estimatedMB: Int64 = 4000
        let params = Double(info.parameterSize.replacingOccurrences(of: "B", with: ""))
        if let params {
            if info.quantization.contains("4bit") || info.quantization == "nvfp4" || info.quantization == "dq" {
                estimatedMB = Int64(params * 550)
            } else if info.quantization.contains("8bit") {
                estimatedMB = Int64(params * 1000)
            } else {
                estimatedMB = Int64(params * 2000)
            }
        }

        let total = params ?? ModelDefinition.inferTotalParameters(id: modelId, name: "", ramMB: estimatedMB)
        let kv = KVCacheGeometry(parameterProxy: total)
        let weights = ByteCount(estimatedMB * 1024 * 1024)
        let kvBytes = kv.bytes(tokens: TokenCount(contextLength), kvPrecision: kvPrecision, zones: kvZones)
        let quantized = info.quantization.contains("4bit") || info.quantization.contains("dq") || info.quantization.contains("nvfp4")
        var footprint = Footprint(required: weights + kvBytes, weights: weights, kv: kv, kvPrecision: kvPrecision, kvZones: kvZones)
        footprint.streaming = streaming(
            weights: weights, totalParameters: total,
            activeParameters: ModelDefinition.inferActiveParameters(id: modelId, name: "", total: total), kv: kvBytes)
        footprint.admitsStreaming = expertStreaming != nil
        return Self.assessment(
            id: modelId, name: info.name,
            footprint: footprint,
            resources: resources, subject: "Model (estimated)",
            recommendation: quantized ? nil : "Consider choosing a 4-bit quantized MLX model variant.")
    }
}

extension MemoryEvaluator {
    public func evaluate(
        directory: URL,
        modelId: String? = nil,
        resources: SystemProfiler.SystemResources,
        contextLength: Int = 4096,
        kvPrecision: KVPrecision? = nil,
        kvZones: KVZones? = nil
    ) -> MemoryAssessment {
        let id = modelId ?? directory.lastPathComponent
        let localSize = OrchestratorPolicy.resolvedDirectorySize(at: directory)
        let edge0 = ModelFitAnalyzer.edge0PackSummary(in: directory)
        let ssdResident = edge0?.ssdResidentPLEBytes
            ?? ModelFitAnalyzer.ssdResidentBytes(in: directory, perLayerTableOnDisk: perLayerTableOnDisk)
        let workingSize = max(Int64(0), localSize - ssdResident.rawValue)
        let modelMB = Int(workingSize / (1024 * 1024))
        let total = ModelDefinition.inferTotalParameters(id: id, name: "", ramMB: Int64(modelMB))
        let kv = KVCacheGeometry.load(modelDirectory: directory) ?? KVCacheGeometry.forModel(id, parameters: total)
        let loaded = ByteCount(Int64(Double(workingSize) * 1.15))
        let kvBytes = kv.bytes(tokens: TokenCount(contextLength), kvPrecision: kvPrecision, zones: kvZones)
        var footprint = Footprint(required: loaded + kvBytes, weights: ByteCount(workingSize), kv: kv, kvPrecision: kvPrecision, kvZones: kvZones)
        let selectedStreaming = expertStreaming ?? ExpertStreaming()
        if let edge0 {
            footprint.streaming = ExpertStreamingFootprint(
                residentWeights: edge0.residentWeights, expertBytes: edge0.expertBytes, kv: kvBytes,
                host: ExpertArenaHost(resources: resources), streaming: selectedStreaming)
            footprint.admitsStreaming = expertStreaming != nil || (!disableExpertStreaming && !ExpertStreaming.isDisabledByEnvironment())
        } else if let stacked = ModelFitAnalyzer.stackedExperts(in: directory) {
            footprint.streaming = ExpertStreamingFootprint(
                residentWeights: stacked.residentWeights, expertBytes: stacked.expertBytes, kv: kvBytes,
                host: ExpertArenaHost(resources: resources), streaming: selectedStreaming)
            footprint.admitsStreaming = expertStreaming != nil || (!disableExpertStreaming && !ExpertStreaming.isDisabledByEnvironment())
        } else {
            footprint.streaming = streaming(
                weights: loaded, totalParameters: total,
                activeParameters: ModelDefinition.inferActiveParameters(id: id, name: "", total: total), kv: kvBytes)
            footprint.admitsStreaming = expertStreaming != nil
        }
        let recommendation = Self.pleDiskRecommendation(
            directory: directory,
            perLayerTableOnDisk: perLayerTableOnDisk,
            isEdge0: edge0 != nil,
            workingSize: workingSize,
            kvBytes: kvBytes,
            resources: resources
        )
        return Self.assessment(
            id: id, name: id.components(separatedBy: "/").last ?? id,
            footprint: footprint,
            resources: resources,
            subject: "Model files (\(formatRAMBytes(localSize)))", recommendation: recommendation)
    }

    private static func pleDiskRecommendation(
        directory: URL,
        perLayerTableOnDisk: Bool,
        isEdge0: Bool,
        workingSize: Int64,
        kvBytes: ByteCount,
        resources: SystemProfiler.SystemResources
    ) -> String? {
        guard !perLayerTableOnDisk, !isEdge0,
              ModelFitAnalyzer.supportsDiskPerLayerTable(in: directory) else { return nil }
        let pleBytes = ModelFitAnalyzer.perLayerTableBytes(in: directory)
        guard pleBytes > .zero else { return nil }
        let budget = Self.memoryBudget(resources)
        let diskWorking = max(Int64(0), workingSize - pleBytes.rawValue)
        let diskRequired = ByteCount(Int64(Double(diskWorking) * 1.15)) + kvBytes
        guard Self.fitLevel(required: diskRequired, budget: budget).fitsResident else { return nil }
        return "Pass --experimental-ple-on-disk to keep embed_tokens_per_layer (\(formatRAMBytes(pleBytes.rawValue))) on disk and fit within \(formatRAMBytes(budget.rawValue))."
    }
}
