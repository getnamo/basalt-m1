import Foundation

extension ModelDatabase {
    static let drTuluModels: [ModelDefinition] = [
        ModelDefinition(
            id: DRTuluProfile.modelId,
            name: "DR-Tulu2 4B (Deep Research, BF16)",
            family: .qwen,
            task: .chat,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: 9100,
                contextWindow: DRTuluProfile.defaultContextWindow,
                quantization: "bfloat16",
                quality: 0.90,
                totalParameters: 4.0,
                activeParameters: 4.0
            )
        ),
    ]
}
