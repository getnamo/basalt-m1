import Foundation

public struct ErgoTierRecommendation: Sendable, Equatable, Codable {
    public let tier: ComposeMemoryTier
    public let recommendedRepo: String
    public let mode: ExpertArenaPlan.Mode
    public let fitsHost: Bool
    public let requiresExpertStreaming: Bool
    public let recommendedPromptChunkTokens: Int
    public let estimatedResidentGB: Double
    public let estimatedExpertsGB: Double
    public let estimatedKVGB: Double
    public let estimatedScratchGB: Double
    public let plannedArenaGB: Double
    public let workingSetCapGB: Double
    public let note: String
}

extension ModelFitAnalyzer {
    public static func ergoDefinition(for modelId: String) -> ModelDefinition? {
        let lower = modelId.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let spec: (id: String, name: String, ramMB: Int64, quant: String, quality: Double)? = switch lower {
        case "amazon-fmr/ergo":
            ("Amazon-FMR/Ergo", "Amazon Ergo 1.1T-A55B (MXFP4)", 597_000, "mxfp4", 0.98)
        case "amazon-fmr/ergo-mxfp8":
            ("Amazon-FMR/Ergo-mxfp8", "Amazon Ergo 1.1T-A55B (MXFP8)", 1_116_000, "mxfp8", 0.99)
        case "amazon-fmr/ergo-bf16":
            ("Amazon-FMR/Ergo-bf16", "Amazon Ergo 1.1T-A55B (BF16)", 2_117_000, "bfloat16", 0.99)
        default:
            nil
        }
        guard let spec else { return nil }
        return ModelDefinition(
            id: spec.id,
            name: spec.name,
            family: .deepseek,
            task: .code,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: spec.ramMB,
                contextWindow: 1_048_576,
                quantization: spec.quant,
                quality: spec.quality,
                totalParameters: 1106.0,
                activeParameters: 55.0
            )
        )
    }
}

extension MemoryEvaluator {
    public static func ergoRecommendation(for tier: ComposeMemoryTier) -> ErgoTierRecommendation {
        let gib = Double(ExpertArenaPlanner.gib)
        let config = ErgoConfiguration()
        let footprint = config.footprint(contextTokens: 8192)
        let residentGB = Double(footprint.residentBytes.rawValue) / gib
        let expertsGB = Double(footprint.expertBytes.rawValue) / gib
        let kvGB = Double(footprint.kvBytes.rawValue) / gib
        let scratchGB = tier.nominalGB >= 96 ? 2.5 : 1.5
        let totalBytes = ByteCount(Int64(tier.nominalGB) * ExpertArenaPlanner.gib)
        let workingSetBytes = ByteCount(Int64((tier.workingSetGB * gib).rounded()))
        let host = ExpertArenaHost(
            totalRAMBytes: totalBytes,
            availableMemoryBytes: totalBytes,
            metalWorkingSetBytes: workingSetBytes
        )
        let workload = ExpertArenaWorkload(
            denseWeightsBytes: footprint.residentBytes,
            kvCacheBytes: footprint.kvBytes,
            scratchOverheadBytes: ByteCount(Int64((scratchGB * gib).rounded())),
            expertBytesTotal: footprint.expertBytes,
            ngramRowCacheBytes: .zero
        )
        let plan = ExpertArenaPlanner.plan(ExpertArenaInput(host: host, workload: workload))
        let fits = plan.workingSetCapBytes >= (footprint.residentBytes + footprint.kvBytes + ByteCount(Int64((scratchGB * gib).rounded())))
        let note = fits
            ? "Stream 256 MXFP4 routed experts from NVMe (--expert-streaming); resident weights ~\(Int(residentGB.rounded())) GiB fit within \(Int(tier.workingSetGB.rounded())) GiB working set."
            : "Amazon-FMR/Ergo MXFP4 resident weights (~\(Int(residentGB.rounded())) GiB) exceed \(tier.rawValue) UMA working set (~\(Int(tier.workingSetGB.rounded())) GiB); requires >= 96 GB UMA with --expert-streaming."
        return ErgoTierRecommendation(
            tier: tier,
            recommendedRepo: "Amazon-FMR/Ergo",
            mode: plan.mode,
            fitsHost: fits,
            requiresExpertStreaming: true,
            recommendedPromptChunkTokens: plan.recommendedPromptChunkTokens,
            estimatedResidentGB: residentGB,
            estimatedExpertsGB: expertsGB,
            estimatedKVGB: kvGB,
            estimatedScratchGB: scratchGB,
            plannedArenaGB: Double(plan.arenaBytes.rawValue) / gib,
            workingSetCapGB: Double(plan.workingSetCapBytes.rawValue) / gib,
            note: note
        )
    }

    public static func ergoRecommendation(for resources: SystemProfiler.SystemResources) -> ErgoTierRecommendation {
        ergoRecommendation(for: ComposeMemoryTier.detect(ramGB: resources.totalRAMGB))
    }
}
