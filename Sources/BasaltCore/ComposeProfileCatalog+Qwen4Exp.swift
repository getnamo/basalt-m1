import Foundation

extension ComposeProfileCatalog {
    private struct Qwen4ExpTierSpec {
        let id: String
        let tier: ComposeMemoryTier
        let source: String
        let estimatedPeakGB: Double
        let expertCacheGB: Double?
        let badges: [String]
    }

    private static let streamingQwen4ExpSpecs: [Qwen4ExpTierSpec] = [
        Qwen4ExpTierSpec(
            id: "24gb-qwen4-exp-q2_0", tier: .gb24, source: "ISTA-DASLab/Qwen3.8-Flash-Next-Q2_0-GGUF",
            estimatedPeakGB: 13.7, expertCacheGB: 8.1,
            badges: ["qwen4_exp", "Q2_0", "SSD Stream"]
        ),
        Qwen4ExpTierSpec(
            id: "36gb-qwen4-exp-q2_0", tier: .gb36, source: "ISTA-DASLab/Qwen3.8-Flash-Next-Q2_0-GGUF",
            estimatedPeakGB: 20.5, expertCacheGB: 13.8,
            badges: ["qwen4_exp", "Q2_0", "SSD Stream"]
        ),
        Qwen4ExpTierSpec(
            id: "48gb-qwen4-exp-q2_0", tier: .gb48, source: "ISTA-DASLab/Qwen3.8-Flash-Next-Q2_0-GGUF",
            estimatedPeakGB: 34.4, expertCacheGB: 26.5,
            badges: ["qwen4_exp", "Q2_0", "SSD Stream"]
        ),
        Qwen4ExpTierSpec(
            id: "64gb-qwen4-exp-q2_0", tier: .gb64, source: "ISTA-DASLab/Qwen3.8-Flash-Next-Q2_0-GGUF",
            estimatedPeakGB: 41.5, expertCacheGB: nil,
            badges: ["qwen4_exp", "Q2_0", "Resident", "MTP"]
        ),
    ]

    private static let residentQwen4ExpSpecs: [Qwen4ExpTierSpec] = [
        Qwen4ExpTierSpec(
            id: "96gb-qwen4-exp-iq3_s", tier: .gb96, source: "ISTA-DASLab/Qwen3.8-Flash-Next-IQ3_S-GGUF",
            estimatedPeakGB: 61.2, expertCacheGB: nil,
            badges: ["qwen4_exp", "IQ3_S", "Resident", "MTP"]
        ),
        Qwen4ExpTierSpec(
            id: "128gb-qwen4-exp-4bit", tier: .gb128, source: "mlx-community/Qwen3.8-Flash-Next-4bit-mtp",
            estimatedPeakGB: 76.4, expertCacheGB: nil,
            badges: ["qwen4_exp", "4-bit", "Resident", "MTP"]
        ),
        Qwen4ExpTierSpec(
            id: "192gb-qwen4-exp-6bit", tier: .gb192, source: "mlx-community/Qwen3.8-Flash-Next-6bit-mtp",
            estimatedPeakGB: 106.6, expertCacheGB: nil,
            badges: ["qwen4_exp", "6-bit", "Resident", "MTP"]
        ),
        Qwen4ExpTierSpec(
            id: "256gb-qwen4-exp-8bit", tier: .gb256, source: "ISTA-DASLab/Qwen3.8-Flash-Next-Q8_0-GGUF",
            estimatedPeakGB: 137.7, expertCacheGB: nil,
            badges: ["qwen4_exp", "Q8_0", "Resident", "MTP"]
        ),
    ]

    public static let qwen4ExpProfiles: [V22ComposeSpecialist] =
        (streamingQwen4ExpSpecs + residentQwen4ExpSpecs).map(makeQwen4ExpProfile)

    private static func makeQwen4ExpProfile(_ spec: Qwen4ExpTierSpec) -> V22ComposeSpecialist {
        let streamingBlock: String
        if let cacheGB = spec.expertCacheGB {
            streamingBlock = """
                experimental:
                  expert_streaming: true
                  expert_cache_gb: \(String(format: "%.1f", cacheGB))
                  ple_on_disk: true
                """
        } else {
            streamingBlock = """
                experimental:
                  ple_on_disk: true
                """
        }
        return V22ComposeSpecialist(
            id: spec.id,
            tier: spec.tier,
            archetype: .moeFrontier,
            primaryModel: spec.source,
            estimatedPeakGB: spec.estimatedPeakGB,
            badges: spec.badges,
            yaml: """
                version: "2.2"
                name: \(spec.id)
                memory: auto
                \(streamingBlock)
                models:
                  chat:
                    source: \(spec.source)
                pipeline:
                  answer: chat
                """
        )
    }
}
