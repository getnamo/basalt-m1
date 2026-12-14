import Foundation

extension ComposeProfileCatalog {
    static let drTuluSpecialists: [V22ComposeSpecialist] = [
        drTuluProfile(id: "16gb-deep-research-dr-tulu2", tier: .gb16, peakGB: 10.6),
        drTuluProfile(id: "24gb-deep-research-dr-tulu2", tier: .gb24, peakGB: 11.4),
    ]

    private static func drTuluProfile(id: String, tier: ComposeMemoryTier, peakGB: Double) -> V22ComposeSpecialist {
        V22ComposeSpecialist(
            id: id,
            tier: tier,
            archetype: .ragKnowledge,
            primaryModel: DRTuluProfile.modelId,
            estimatedPeakGB: peakGB,
            badges: ["DR-Tulu2 4B", "150-Step Tools", "128K Research"],
            yaml: """
                version: "2.2"
                name: \(id)
                memory: auto
                experimental:
                  adaptive_thinking_budget: true
                mcp:
                  enabled: true
                  rest: true
                models:
                  researcher:
                    source: \(DRTuluProfile.modelId)
                pipeline:
                  answer: researcher
                """
        )
    }
}
