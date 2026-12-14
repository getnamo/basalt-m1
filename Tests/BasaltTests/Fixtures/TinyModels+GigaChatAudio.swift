import Foundation
import MLXLLM
import MLXLMCommon
@testable import BasaltInference

extension TinyModel.Family {
    static let gigachatAudioTokenId = 250

    static let gigachatAudioConfig = """
        {"model_type": "gigachat_audio", "audio_token_id": \(gigachatAudioTokenId),
         "encoder_config": {"attn_chunk_size": 8, "conv_kernel_size": 5, "conv_norm_type": "layer_norm", "d_model": 32,
          "feat_in": 16, "feat_out": -1, "ff_expansion_factor": 2, "model_type": "conformer", "n_heads": 4, "n_layers": 2,
          "self_attention_model": "chunk_rotary", "subsampling": "striding_conv1d", "subsampling_conv_channels": 24,
          "subsampling_factor": 4, "xscaling": false},
         "projector_config": {"model_type": "linear_projector", "encoder_out_size": 128, "hidden_size": 64},
         "subsampler_config": {"model_type": "stacking_subsampler", "subsampling_factor": 4},
         "feature_extractor": {"feature_extractor_type": "torchaudio", "sample_rate": 16000, "features": 16},
         "use_inter_timings": true,
         "boundary_timings": {"inter_timings": ["60s"], "add_durations": true, "framerate_ms": 160}}
        """

    static func gigachatAudioConfiguration() throws -> GigaChatAudioConfiguration {
        try JSONDecoder.json5().decode(GigaChatAudioConfiguration.self, from: Data(gigachatAudioConfig.utf8)).validated()
    }

    func gigachatAudioModel(_ config: Data) throws -> any LanguageModel {
        GigaChatAudioModel(
            try JSONDecoder.json5().decode(DeepseekV3Configuration.self, from: config),
            audio: try Self.gigachatAudioConfiguration())
    }
}
