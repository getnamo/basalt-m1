import Foundation

public struct Qwen4DenseTierRecommendation: Sendable, Equatable, Codable {
    public let tier: ComposeMemoryTier
    public let primaryPack: String
    public let alternativePack: String
    public let mode: ExpertArenaPlan.Mode
    public let mtpEnabled: Bool
    public let ngramResident: Bool
    public let recommendedPromptChunkTokens: Int
    public let estimatedWeightsGB: Double
    public let estimatedExpertsGB: Double
    public let estimatedKVGB: Double
    public let estimatedScratchGB: Double
    public let plannedArenaGB: Double
    public let workingSetCapGB: Double
}

extension MemoryEvaluator {
    public static func qwen4Recommendation(for tier: ComposeMemoryTier) -> Qwen4DenseTierRecommendation {
        let spec = qwen4DenseTierSpec(for: tier)
        let gib = Double(ExpertArenaPlanner.gib)
        let totalBytes = ByteCount(Int64(tier.nominalGB) * ExpertArenaPlanner.gib)
        let workingSetBytes = ByteCount(Int64((tier.workingSetGB * gib).rounded()))
        let host = ExpertArenaHost(
            totalRAMBytes: totalBytes,
            availableMemoryBytes: totalBytes,
            metalWorkingSetBytes: workingSetBytes
        )
        let workload = ExpertArenaWorkload(
            denseWeightsBytes: ByteCount(Int64((spec.weightsGB * gib).rounded())),
            kvCacheBytes: ByteCount(Int64((spec.kvGB * gib).rounded())),
            scratchOverheadBytes: ByteCount(Int64((spec.scratchGB * gib).rounded())),
            expertBytesTotal: .zero,
            ngramRowCacheBytes: .zero
        )
        let plan = ExpertArenaPlanner.plan(ExpertArenaInput(host: host, workload: workload))
        return Qwen4DenseTierRecommendation(
            tier: tier,
            primaryPack: spec.primary,
            alternativePack: spec.alternative,
            mode: plan.mode,
            mtpEnabled: plan.mode == .resident,
            ngramResident: false,
            recommendedPromptChunkTokens: plan.recommendedPromptChunkTokens,
            estimatedWeightsGB: spec.weightsGB,
            estimatedExpertsGB: 0,
            estimatedKVGB: spec.kvGB,
            estimatedScratchGB: spec.scratchGB,
            plannedArenaGB: Double(plan.arenaBytes.rawValue) / gib,
            workingSetCapGB: Double(plan.workingSetCapBytes.rawValue) / gib
        )
    }

    public static func qwen4Recommendation(for resources: SystemProfiler.SystemResources) -> Qwen4DenseTierRecommendation {
        qwen4Recommendation(for: ComposeMemoryTier.detect(ramGB: resources.totalRAMGB))
    }

    private struct Qwen4DenseSpec {
        let primary: String
        let alternative: String
        let weightsGB: Double
        let kvGB: Double
        let scratchGB: Double
    }

    private static func qwen4DenseTierSpec(for tier: ComposeMemoryTier) -> Qwen4DenseSpec {
        switch tier {
        case .gb16:
            Qwen4DenseSpec(primary: "Qwen/Qwen4-27B-PV-MACaQ-3bit", alternative: "Qwen/Qwen4-27B-3bit", weightsGB: 10.8, kvGB: 0.4, scratchGB: 1.2)
        case .gb24:
            Qwen4DenseSpec(primary: "Qwen/Qwen4-27B-PV-MACaQ-3bit", alternative: "Qwen/Qwen4-27B-4bit", weightsGB: 11.5, kvGB: 0.8, scratchGB: 1.4)
        case .gb36:
            Qwen4DenseSpec(primary: "Qwen/Qwen4-27B-4bit", alternative: "Qwen/Qwen4-27B-5bit", weightsGB: 15.6, kvGB: 1.2, scratchGB: 1.6)
        case .gb48:
            Qwen4DenseSpec(primary: "Qwen/Qwen4-27B-6bit", alternative: "Qwen/Qwen4-27B-4bit", weightsGB: 22.0, kvGB: 1.6, scratchGB: 1.8)
        case .gb64, .gb96:
            Qwen4DenseSpec(primary: "Qwen/Qwen4-27B-8bit", alternative: "Qwen/Qwen4-27B-6bit", weightsGB: 29.0, kvGB: 2.0, scratchGB: 2.0)
        case .gb128, .gb192, .gb256:
            Qwen4DenseSpec(primary: "Qwen/Qwen4-27B-bf16", alternative: "Qwen/Qwen4-27B-8bit", weightsGB: 54.0, kvGB: 3.2, scratchGB: 2.4)
        }
    }
}
