import Foundation
import MLXLLM
import MLXLMCommon

extension TinyModel.Family {
    static let hunyuanV1DenseConfig = """
        {"model_type": "hunyuan_v1_dense", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4,
         "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
         "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "attention_bias": false, "use_qk_norm": true,
         "rope_scaling": {"alpha": 1000.0, "factor": 1.0, "type": "dynamic"},
         "tie_word_embeddings": true, "max_position_embeddings": 256}
        """

    func extraAttentionModel(_ config: Data, decoder: JSONDecoder) throws -> any LanguageModel {
        if self == .hunyuanV1Dense {
            return HunyuanModel(try decoder.decode(HunyuanConfiguration.self, from: config))
        }
        return Qwen3MoEModel(try decoder.decode(Qwen3MoEConfiguration.self, from: config))
    }
}
