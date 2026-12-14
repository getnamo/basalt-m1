import Foundation

public struct Edge0TierRecommendation: Sendable, Equatable, Codable {
    public let tier: ComposeMemoryTier
    public let variant: Edge0ModelVariant
    public let latentDenseFormat: Int
    public let mode: ExpertArenaPlan.Mode
    public let mtpEnabled: Bool
    public let ngramResident: Bool
    public let recommendedPromptChunkTokens: Int
    public let estimatedSkeletonGB: Double
    public let estimatedLatentDenseGB: Double
    public let estimatedExpertsGB: Double
    public let estimatedKVGB: Double
    public let estimatedScratchGB: Double
    public let fixedResidentGB: Double
    public let plannedArenaGB: Double
    public let workingSetCapGB: Double
    public let fitsTargetSpeed: Bool
}

public struct Edge0PackSummary: Sendable, Equatable {
    public let manifest: Edge0PackManifest
    public let skeletonBytes: ByteCount
    public let latentDenseBytes: ByteCount
    public let expertBytes: ByteCount
    public let ssdResidentPLEBytes: ByteCount

    public var residentWeights: ByteCount {
        skeletonBytes + latentDenseBytes
    }
}

extension ModelFitAnalyzer {
    public static func edge0PackSummary(in directory: URL) -> Edge0PackSummary? {
        let modelURL = directory.appending(component: "model.json")
        guard FileManager.default.fileExists(atPath: modelURL.path),
              let manifest = try? Edge0PackManifest.load(directory: directory, validateOptionalSizes: false)
        else {
            return nil
        }
        let expertBytes = ByteCount(manifest.expectedExpertsBytes ?? fileByteSize(directory.appending(component: "experts.bin")))
        let denseName = manifest.latentDenseFormat == 4 ? "latent_dense_q4.bin" : "latent_dense_q8.bin"
        let latentDenseFileBytes = fileByteSize(directory.appending(component: denseName))
        let latentDenseBytes = ByteCount(
            latentDenseFileBytes > 0 ? latentDenseFileBytes : (manifest.expectedLatentDenseBytes ?? 0)
        )
        let skeletonBytes = ByteCount(
            fileByteSize(directory.appending(component: "model-skeleton.gguf"))
                + fileByteSize(directory.appending(component: "dense.bin"))
                + fileByteSize(directory.appending(component: "labels.bin"))
                + directoryByteSize(directory.appending(component: "scales"))
        )
        let pleBytes = ByteCount(fileByteSize(directory.appending(component: "ple-fp8.gguf")))
        return Edge0PackSummary(
            manifest: manifest,
            skeletonBytes: skeletonBytes,
            latentDenseBytes: latentDenseBytes,
            expertBytes: expertBytes,
            ssdResidentPLEBytes: pleBytes
        )
    }

    private static func fileByteSize(_ url: URL) -> Int64 {
        (try? FileManager.default.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)[.size] as? Int64) ?? 0
    }

    private static func directoryByteSize(_ url: URL) -> Int64 {
        let items = (try? FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: nil)) ?? []
        return items.reduce(Int64(0)) { $0 + fileByteSize($1) }
    }

    static func classifyEdge0(
        _ summary: Edge0PackSummary,
        directory: URL,
        workingSetBudget: ByteCount,
        kvBytes: ByteCount,
        streaming: ExpertStreaming,
        host: ExpertArenaHost
    ) -> (fitLevel: FitLevel, streaming: ExpertStreamingFootprint?) {
        let weights = summary.residentWeights + summary.expertBytes
        guard weights > .zero else { return (.tooTight, nil) }
        let level = MemoryEvaluator.fitLevel(required: weights + kvBytes, budget: workingSetBudget)
        guard level == .tooTight || residentContext(directory, weights: weights, budget: workingSetBudget) < residentContextFloor else {
            return (level, nil)
        }
        let scopedHost = ExpertArenaHost(
            totalRAMBytes: max(host.totalRAMBytes, workingSetBudget),
            availableMemoryBytes: min(host.availableMemoryBytes, workingSetBudget),
            metalWorkingSetBytes: host.metalWorkingSetBytes > .zero ? min(host.metalWorkingSetBytes, workingSetBudget) : workingSetBudget
        )
        guard let footprint = ExpertStreamingFootprint(
            residentWeights: summary.residentWeights,
            expertBytes: summary.expertBytes,
            kv: kvBytes,
            host: scopedHost,
            streaming: streaming
        ), footprint.required <= workingSetBudget else {
            return (level, nil)
        }
        return (.moeTieredStreaming, footprint)
    }
}

extension MemoryEvaluator {
    public static func edge0Recommendation(
        for tier: ComposeMemoryTier,
        variant: Edge0ModelVariant? = nil
    ) -> Edge0TierRecommendation {
        let resolvedVariant = variant ?? defaultEdge0Variant(for: tier)
        let spec = edge0TierSpec(for: tier, variant: resolvedVariant)
        let gib = Double(ExpertArenaPlanner.gib)
        let totalBytes = ByteCount(Int64(tier.nominalGB) * ExpertArenaPlanner.gib)
        let workingSetBytes = ByteCount(Int64((tier.workingSetGB * gib).rounded()))
        let host = ExpertArenaHost(
            totalRAMBytes: totalBytes,
            availableMemoryBytes: totalBytes,
            metalWorkingSetBytes: workingSetBytes
        )
        let workload = ExpertArenaWorkload(
            denseWeightsBytes: ByteCount(Int64(((spec.skeletonGB + spec.latentDenseGB) * gib).rounded())),
            kvCacheBytes: ByteCount(Int64((spec.kvGB * gib).rounded())),
            scratchOverheadBytes: ByteCount(Int64((spec.scratchGB * gib).rounded())),
            expertBytesTotal: ByteCount(Int64((spec.expertsGB * gib).rounded())),
            ngramRowCacheBytes: ModelFitAnalyzer.defaultNGramRowCacheBytes
        )
        let plan = ExpertArenaPlanner.plan(ExpertArenaInput(host: host, workload: workload))
        let fixedResidentGB = spec.skeletonGB + spec.latentDenseGB + spec.kvGB + spec.scratchGB
            + Double(ModelFitAnalyzer.defaultNGramRowCacheBytes.rawValue) / gib
        let meetsSpeedBar = !(tier == .gb16 || (tier == .gb24 && resolvedVariant == .edge0_145B))
        return Edge0TierRecommendation(
            tier: tier,
            variant: resolvedVariant,
            latentDenseFormat: spec.latentDenseFormat,
            mode: plan.mode,
            mtpEnabled: plan.mode == .resident,
            ngramResident: false,
            recommendedPromptChunkTokens: plan.recommendedPromptChunkTokens,
            estimatedSkeletonGB: spec.skeletonGB,
            estimatedLatentDenseGB: spec.latentDenseGB,
            estimatedExpertsGB: spec.expertsGB,
            estimatedKVGB: spec.kvGB,
            estimatedScratchGB: spec.scratchGB,
            fixedResidentGB: fixedResidentGB,
            plannedArenaGB: Double(plan.arenaBytes.rawValue) / gib,
            workingSetCapGB: Double(plan.workingSetCapBytes.rawValue) / gib,
            fitsTargetSpeed: meetsSpeedBar
        )
    }

    public static func edge0Recommendation(
        for resources: SystemProfiler.SystemResources,
        variant: Edge0ModelVariant? = nil
    ) -> Edge0TierRecommendation {
        edge0Recommendation(for: ComposeMemoryTier.detect(ramGB: resources.totalRAMGB), variant: variant)
    }

    private struct Edge0TierSpec {
        let latentDenseFormat: Int
        let skeletonGB: Double
        let latentDenseGB: Double
        let expertsGB: Double
        let kvGB: Double
        let scratchGB: Double
    }

    private static func defaultEdge0Variant(for tier: ComposeMemoryTier) -> Edge0ModelVariant {
        switch tier {
        case .gb16, .gb24, .gb64: .edge0_120B
        case .gb36, .gb48, .gb96, .gb128, .gb192, .gb256: .edge0_145B
        }
    }

    private static let edge0KVGB: [ComposeMemoryTier: Double] = [
        .gb16: 0.4, .gb24: 0.8, .gb36: 1.0, .gb48: 1.0, .gb64: 1.4,
        .gb96: 2.0, .gb128: 2.0, .gb192: 2.0, .gb256: 2.0,
    ]

    private static func edge0TierSpec(for tier: ComposeMemoryTier, variant: Edge0ModelVariant) -> Edge0TierSpec {
        let is120B = variant == .edge0_120B
        let denseFormat = (!is120B && tier.nominalGB >= 48) ? 8 : 4
        let latentDenseGB = is120B
            ? (denseFormat == 4 ? 1.32 : 2.49)
            : (denseFormat == 4 ? 1.85 : 3.49)
        let expertsGB = is120B ? 26.66 : 37.32
        let kvGB = edge0KVGB[tier] ?? 2.0
        let scratchGB = tier.nominalGB <= 48 ? 1.5 : 2.0
        return Edge0TierSpec(
            latentDenseFormat: denseFormat,
            skeletonGB: 4.5,
            latentDenseGB: latentDenseGB,
            expertsGB: expertsGB,
            kvGB: kvGB,
            scratchGB: scratchGB
        )
    }
}
