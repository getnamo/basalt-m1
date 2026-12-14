import Foundation

extension ModelDatabase {
    static let sageA15Models: [ModelDefinition] = [
        ModelDefinition(
            id: "Duckets/Sage-A1.5-MLX-4bit",
            name: "Sage A1.5 35B A3B MoE (MLX 4-bit)",
            family: .qwen,
            task: .code,
            modality: .multimodal,
            spec: ModelDefinition.Spec(
                ramMB: 20400,
                contextWindow: 262144,
                quantization: "4-bit",
                quality: 0.96,
                totalParameters: 35.0,
                activeParameters: 3.0
            )
        ),
        ModelDefinition(
            id: "Yanun/Sage-A1.5-oQ4e-mtp",
            name: "Sage A1.5 35B A3B MoE (oQ4e MTP)",
            family: .qwen,
            task: .code,
            modality: .multimodal,
            spec: ModelDefinition.Spec(
                ramMB: 21600,
                contextWindow: 262144,
                quantization: "oQ4e",
                quality: 0.96,
                totalParameters: 35.0,
                activeParameters: 3.0
            )
        ),
    ]
}
