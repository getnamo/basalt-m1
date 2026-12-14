import Foundation

extension ComposeProfileCatalog {
    static let hyMT3CompactPack = "Xylolabs/Hy-MT3-1.8B-MLX-8bit"
    static let hyMT37BPack = "Xylolabs/Hy-MT3-7B-MLX-4bit"
    static let hyMT330BPack = "Xylolabs/Hy-MT3-30B-A3B-MLX-4bit"

    private struct HyMT3Spec: Sendable {
        let id: String
        let tier: ComposeMemoryTier
        let archetype: ComposeProfileArchetype
        let model: String
        let expertCacheGB: Double?
        let peakGB: Double
        let badges: [String]
    }

    static let hyMT3Specialists: [V22ComposeSpecialist] = [
        hyMT3(HyMT3Spec(
            id: "16gb-translate-hymt3-1.8b",
            tier: .gb16,
            archetype: .dailyChat,
            model: hyMT3CompactPack,
            expertCacheGB: nil,
            peakGB: 2.2,
            badges: ["Hy-MT3 1.8B", "102 Languages", "Resident"]
        )),
        hyMT3(HyMT3Spec(
            id: "24gb-translate-hymt3-7b",
            tier: .gb24,
            archetype: .dailyChat,
            model: hyMT37BPack,
            expertCacheGB: nil,
            peakGB: 4.8,
            badges: ["Hy-MT3 7B", "102 Languages", "Resident"]
        )),
        hyMT3(HyMT3Spec(
            id: "24gb-translate-hymt3-30b",
            tier: .gb24,
            archetype: .moeFrontier,
            model: hyMT330BPack,
            expertCacheGB: 10.5,
            peakGB: 15.8,
            badges: ["Hy-MT3 30B MoE", "SSD Stream", "102 Languages"]
        )),
        hyMT3(HyMT3Spec(
            id: "36gb-translate-hymt3-30b",
            tier: .gb36,
            archetype: .moeFrontier,
            model: hyMT330BPack,
            expertCacheGB: nil,
            peakGB: 18.8,
            badges: ["Hy-MT3 30B MoE", "Resident", "102 Languages"]
        )),
    ]

    private static func hyMT3(_ spec: HyMT3Spec) -> V22ComposeSpecialist {
        let experimentalBlock = spec.expertCacheGB.map {
            "experimental:\n  expert_streaming: true\n  expert_cache_gb: \($0)\n"
        } ?? ""
        return V22ComposeSpecialist(
            id: spec.id,
            tier: spec.tier,
            archetype: spec.archetype,
            primaryModel: spec.model,
            estimatedPeakGB: spec.peakGB,
            badges: spec.badges,
            yaml: """
                version: "2.2"
                name: \(spec.id)
                memory: auto
                \(experimentalBlock)models:
                  translator:
                    source: \(spec.model)
                pipeline:
                  perceive:
                    documents: [apple-vision]
                  answer: translator
                """
        )
    }
}
