import Testing
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltCloud
@testable import BasaltServer
@testable import BasaltUI
@testable import BasaltCLI

@Suite("Huihui and Ex0bit Model Tests")
struct HuihuiAndEx0bitModelTests {

    // MARK: - HFModelInfo Parsing Tests

    @Test("HFModelInfo parses Huihui and Ex0bit quantization formats")
    func testQuantizationParsing() {
        let huihui = HFModelInfo(id: "huihui-ai/Huihui-Qwen3.8-27B-abliterated", downloads: 5000, likes: 200, tags: ["safetensors"])
        #expect(huihui.parameterSize == "27B")
        #expect(huihui.org == "huihui-ai")
        #expect(huihui.name == "Huihui-Qwen3.8-27B-abliterated")

        let huihui4bit = HFModelInfo(id: "AutisticAF/Huihui-Qwen3.8-27B-abliterated-mlx-4Bit", downloads: 1000, likes: 50, tags: ["mlx"])
        #expect(huihui4bit.quantization == "4bit")
        #expect(huihui4bit.parameterSize == "27B")

        let mythos = HFModelInfo(id: "Ex0bit/MYTHOS-26B-A4B-PRISM-PRO-DQ-MLX", downloads: 637, likes: 30, tags: ["mlx"])
        #expect(mythos.quantization == "dq")
        #expect(mythos.parameterSize == "26B")

        let qwenMoENvfp4 = HFModelInfo(id: "Ex0bit/Qwen3.6-35B-A3B-PRISM-MLX-NVFP4", downloads: 224, likes: 20, tags: ["mlx"])
        #expect(qwenMoENvfp4.quantization == "nvfp4")
        #expect(qwenMoENvfp4.parameterSize == "35B")

        let olmo = HFModelInfo(id: "Ex0bit/Elbaz-Olmo-3-7B-Instruct-abliterated", downloads: 937, likes: 45, tags: ["transformers"])
        #expect(olmo.parameterSize == "7B")
    }

    // MARK: - ModelDatabase Tests

    @Test("ModelDatabase contains Huihui and Ex0bit model definitions")
    func testModelDatabaseEntries() {
        let all = ModelDatabase.allModels
        
        let huihuiBase = all.first(where: { $0.id == "huihui-ai/Huihui-Qwen3.8-27B-abliterated" })
        #expect(huihuiBase != nil)
        #expect(huihuiBase?.family == .qwen)
        #expect(huihuiBase?.contextWindow == 262144)

        let huihui4Bit = all.first(where: { $0.id == "AutisticAF/Huihui-Qwen3.8-27B-abliterated-mlx-4Bit" })
        #expect(huihui4Bit != nil)
        #expect(huihui4Bit?.quantization == "4-bit")

        let mythos = all.first(where: { $0.id == "Ex0bit/MYTHOS-26B-A4B-PRISM-PRO-DQ-MLX" })
        #expect(mythos != nil)
        #expect(mythos?.family == .gemma)

        let qwen35B = all.first(where: { $0.id == "Ex0bit/Qwen3.6-35B-A3B-PRISM-MLX-NVFP4" })
        #expect(qwen35B != nil)
        #expect(qwen35B?.quantization == "NVFP4")
    }

    @Test("MLXInferenceEngine registers type aliases in LLMTypeRegistry and VLMTypeRegistry")
    func testTypeAliasesRegistration() async throws {
        await MLXInferenceEngine.registerAliases()

        let registry = LLMTypeRegistry.shared
        let vlmRegistry = VLMTypeRegistry.shared
        for type in ["qwen3_8", "qwen3.8", "qwen3_8_text", "qwen3.8_text", "qwen3_8_moe", "qwen3_8_moe_text", "qwen3_6", "qwen3.6", "qwen3_6_text", "qwen3_6_moe", "minimax_m2", "minimax-m2", "qwen3_5", "gemma4", "olmo3"] {
            #expect(await registry.contains(type))
        }
        for vlmType in ["qwen3_8", "qwen3.8", "qwen3_8_moe", "qwen3_6", "qwen3.6", "qwen3_6_moe"] {
            #expect(await vlmRegistry.contains(vlmType))
        }
        let textConfig = Data(TinyModel.Family.qwen35.config.utf8)
        let qwen38Text = try await registry.createModel(configuration: textConfig, modelType: "qwen3_8_text")
        #expect(qwen38Text is Qwen35TextModel)
        let qwen38WrapperConfig = Data("""
            {"model_type":"qwen3_8","text_config":\(TinyModel.Family.qwen35.config),
             "vision_config":{"model_type":"qwen3_5","depth":1,"hidden_size":16,"intermediate_size":32,
              "out_hidden_size":64,"num_heads":2,"patch_size":2,"spatial_merge_size":2,
              "temporal_patch_size":2,"num_position_embeddings":16}}
            """.utf8)
        let qwen38VLM = try await vlmRegistry.createModel(configuration: qwen38WrapperConfig, modelType: "qwen3_8")
        #expect(qwen38VLM is MLXVLM.Qwen35)
        #expect(Qwen35MoEUnfusedLoader.isQwen35MoEConfig(["model_type": "qwen3_8_text", "num_experts": 8]))
        #expect(Qwen35MoEUnfusedLoader.isQwen35MoEConfig(["model_type": "qwen3_8_moe_text"]))
    }
}
