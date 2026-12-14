import Foundation

public enum ModelFamily: String, Codable, Sendable {
    case qwen, gemma, llama, mistral, deepseek, muse, inkling
}

public enum ModelTask: String, Codable, Sendable {
    case chat, code, vision, audio, embedding, rerank
}

public enum Modality: String, Codable, Sendable {
    case text, image, audio, multimodal
}

public struct ModelDefinition: Codable, Sendable {
    public let id: String
    public let name: String
    public let family: ModelFamily
    public let task: ModelTask
    public let modality: Modality
    public let ramMB: Int64
    public let contextWindow: Int
    public let quantization: String
    public let quality: Double
    public let totalParameters: Double    // Billions of parameters, e.g. 26.0 for 26B
    public let activeParameters: Double   // Billions of active parameters, e.g. 4.0 for A4B, or 27.0 for dense

    public var isMoE: Bool {
        activeParameters < totalParameters
    }

    public struct Spec: Sendable {
        let ramMB: Int64
        let contextWindow: Int
        let quantization: String
        let quality: Double
        let totalParameters: Double?
        let activeParameters: Double?

        public init(
            ramMB: Int64, contextWindow: Int, quantization: String, quality: Double,
            totalParameters: Double? = nil, activeParameters: Double? = nil
        ) {
            self.ramMB = ramMB
            self.contextWindow = contextWindow
            self.quantization = quantization
            self.quality = quality
            self.totalParameters = totalParameters
            self.activeParameters = activeParameters
        }
    }

    public init(id: String, name: String, family: ModelFamily, task: ModelTask, modality: Modality, spec: Spec) {
        self.id = id
        self.name = name
        self.family = family
        self.task = task
        self.modality = modality
        self.ramMB = spec.ramMB
        self.contextWindow = spec.contextWindow
        self.quantization = spec.quantization
        self.quality = spec.quality

        let total = spec.totalParameters ?? Self.inferTotalParameters(id: id, name: name, ramMB: spec.ramMB)
        self.totalParameters = total
        self.activeParameters = spec.activeParameters ?? Self.inferActiveParameters(id: id, name: name, total: total)
    }

    /// Parameter count (billions) read from the size token of an id like "Qwen3-30B-A3B-4bit":
    /// a number followed by "b" that is not the start of "bit" and not preceded by "a" (that is
    /// the active count). Falls back to a size estimate from the 4-bit footprint.
    static func inferTotalParameters(id: String, name: String, ramMB: Int64) -> Double {
        let combined = (id + " " + name).lowercased()
        if let r = combined.range(of: #"(?<![a-z\d.])\d+(\.\d+)?(?=b(?!it)(?![a-z]))"#, options: .regularExpression),
           let value = Double(combined[r]) {
            return value
        }
        return max(1.0, Double(ramMB) / 600.0)
    }

    /// Active parameters of an MoE id ("…-A3B" → 3); the total for a dense model.
    static func inferActiveParameters(id: String, name: String, total: Double) -> Double {
        let combined = (id + " " + name).lowercased()
        if let r = combined.range(of: #"(?<=[-_ ]a)\d+(\.\d+)?(?=b(?![a-z]))"#, options: .regularExpression),
           let value = Double(combined[r]) {
            return value
        }
        return total
    }
}

public struct ModelDatabase: Sendable {
    /// Models embedded at compile time for Zero-I/O lookup
    public static let allModels: [ModelDefinition] = [
        ModelDefinition(
            id: "mlx-community/Qwen3.5-4B-4bit",
            name: "Qwen 3.5 4B (4-bit)",
            family: .qwen,
            task: .chat,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: 2300, contextWindow: 32768, quantization: "4-bit", quality: 0.85,
                totalParameters: 4.0, activeParameters: 4.0)
        ),
        ModelDefinition(
            id: "mlx-community/Qwen2.5-Coder-7B",
            name: "Qwen2.5-Coder-7B",
            family: .qwen,
            task: .code,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: 4100, contextWindow: 128000, quantization: "4-bit", quality: 0.89,
                totalParameters: 7.0, activeParameters: 7.0)
        ),
        ModelDefinition(
            id: "mlx-community/Qwen3.6-27B-4bit",
            name: "Qwen 3.6 27B (4-bit)",
            family: .qwen,
            task: .chat,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: 14500, contextWindow: 32768, quantization: "4-bit", quality: 0.92,
                totalParameters: 27.0, activeParameters: 27.0)
        ),
        ModelDefinition(
            id: "mlx-community/gemma-2-2b-it",
            name: "Gemma 4 E2B IT",
            family: .gemma,
            task: .chat,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: 2700, contextWindow: 8192, quantization: "4-bit", quality: 0.83,
                totalParameters: 2.0, activeParameters: 2.0)
        ),
        ModelDefinition(
            id: "mlx-community/Llama-3.2-3B-Instruct-4bit",
            name: "Llama 3.2 3B",
            family: .llama,
            task: .chat,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: 2100, contextWindow: 128000, quantization: "4-bit", quality: 0.81,
                totalParameters: 3.0, activeParameters: 3.0)
        ),
        // Huihui AI Models
        ModelDefinition(
            id: "huihui-ai/Huihui-Qwen3.8-27B-abliterated",
            name: "Huihui Qwen 3.8 27B Abliterated (Base FP16)",
            family: .qwen,
            task: .chat,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: 54000, contextWindow: 262144, quantization: "bfloat16", quality: 0.95,
                totalParameters: 27.0, activeParameters: 27.0)
        ),
        ModelDefinition(
            id: "AutisticAF/Huihui-Qwen3.8-27B-abliterated-mlx-4Bit",
            name: "Huihui Qwen 3.8 27B Abliterated (MLX 4-bit)",
            family: .qwen,
            task: .chat,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: 15200, contextWindow: 262144, quantization: "4-bit", quality: 0.94,
                totalParameters: 27.0, activeParameters: 27.0)
        ),
        // Ex0bit Models
        ModelDefinition(
            id: "Ex0bit/MYTHOS-26B-A4B-PRISM-PRO-DQ-MLX",
            name: "MYTHOS 26B A4B PRISM PRO DQ (MLX)",
            family: .gemma,
            task: .chat,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: 14500, contextWindow: 262144, quantization: "Dynamic Quant (DQ)", quality: 0.93,
                totalParameters: 26.0, activeParameters: 4.0)
        ),
        ModelDefinition(
            id: "Ex0bit/Qwen3.6-35B-A3B-PRISM-MLX-NVFP4",
            name: "Qwen 3.6 35B A3B PRISM (MLX NVFP4)",
            family: .qwen,
            task: .chat,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: 20500, contextWindow: 131072, quantization: "NVFP4", quality: 0.94,
                totalParameters: 35.0, activeParameters: 3.0)
        ),
        ModelDefinition(
            id: "Ex0bit/MiniMax-SLURPY-DQ-MLX",
            name: "MiniMax SLURPY DQ MLX",
            family: .qwen,
            task: .chat,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: 72000, contextWindow: 131072, quantization: "Dynamic Quant (DQ)", quality: 0.92,
                totalParameters: 72.0, activeParameters: 12.0)
        ),
        // Ornith 1.5 — qwen3_5 / qwen3_5_moe architecture
        ModelDefinition(
            id: "ornith-ai/Ornith-1.5-9B-MLX-4bit",
            name: "Ornith 1.5 9B (MLX 4-bit)",
            family: .qwen,
            task: .code,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: 5800, contextWindow: 262144, quantization: "4-bit", quality: 0.91,
                totalParameters: 9.0, activeParameters: 9.0)
        ),
        ModelDefinition(
            id: "ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit",
            name: "Ornith 1.5 35B A3B MoE (MLX 4-bit)",
            family: .qwen,
            task: .code,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: 21000, contextWindow: 262144, quantization: "4-bit", quality: 0.95,
                totalParameters: 35.0, activeParameters: 3.0)
        ),
        ModelDefinition(
            id: "Ex0bit/Elbaz-Olmo-3-7B-Instruct-abliterated",
            name: "Elbaz OLMo 3 7B Instruct Abliterated",
            family: .llama,
            task: .chat,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: 4500, contextWindow: 65536, quantization: "4-bit", quality: 0.88,
                totalParameters: 7.0, activeParameters: 7.0)
        ),
        ModelDefinition(
            id: "mlx-community/Muse-Glimmer-30B-4bit",
            name: "Meta Muse Glimmer 30B (MLX 4-bit)",
            family: .muse,
            task: .code,
            modality: .multimodal,
            spec: ModelDefinition.Spec(
                ramMB: 18500, contextWindow: 131072, quantization: "4-bit", quality: 0.95,
                totalParameters: 30.0, activeParameters: 30.0)
        ),
        ModelDefinition(
            id: "Jundot/Muse-Glimmer-30B-oQ4e",
            name: "Meta Muse Glimmer 30B (MLX oQ4e)",
            family: .muse,
            task: .code,
            modality: .multimodal,
            spec: ModelDefinition.Spec(
                ramMB: 20200, contextWindow: 131072, quantization: "oQ4e", quality: 0.96,
                totalParameters: 30.0, activeParameters: 30.0)
        ),
        ModelDefinition(
            id: "mlx-community/Inkling-2-Mini-oQ2.5e-mtp",
            name: "Inkling 2 Mini (oQ2.5e, DSpark MTP)",
            family: .inkling,
            task: .code,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: 11010, contextWindow: 262144, quantization: "oQ2.5e", quality: 0.89,
                totalParameters: 26.0, activeParameters: 5.4)
        ),
        ModelDefinition(
            id: "mlx-community/Inkling-2-Mini-oQ3e-mtp",
            name: "Inkling 2 Mini (oQ3e, DSpark MTP)",
            family: .inkling,
            task: .code,
            modality: .text,
            spec: ModelDefinition.Spec(
                ramMB: 13040, contextWindow: 262144, quantization: "oQ3e", quality: 0.91,
                totalParameters: 26.0, activeParameters: 5.4)
        ),
        ModelDefinition(
            id: "meta-models/Muse-Glimmer-30B",
            name: "Meta Muse Glimmer 30B (Base BF16)",
            family: .muse,
            task: .code,
            modality: .multimodal,
            spec: ModelDefinition.Spec(
                ramMB: 59500, contextWindow: 131072, quantization: "bfloat16", quality: 0.97,
                totalParameters: 30.0, activeParameters: 30.0)
        )
    ] + translateGemmaModels + sageA15Models + drTuluModels + MedGemma2Profile.allCanonicalProfiles.map(\.asModelDefinition)

    public static func find(id: String) -> ModelDefinition? {
        allModels.first { $0.id == id }
    }

    public static func models(for family: ModelFamily) -> [ModelDefinition] {
        allModels.filter { $0.family == family }
    }

    public static func models(for task: ModelTask) -> [ModelDefinition] {
        allModels.filter { $0.task == task }
    }
}
