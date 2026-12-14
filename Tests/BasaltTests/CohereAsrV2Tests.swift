import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private struct CohereTestTokenizer: MLXLMCommon.Tokenizer {
    var specials: [String: Int] = [
        "<unk>": 0, "<pad>": 2, "<|endoftext|>": 3, "<|startoftranscript|>": 4,
        "<|pnc|>": 5, "<|startofcontext|>": 7, "<|unklang|>": 21, "<|en|>": 62,
        "<|ja|>": 98, "<|verbatim|>": 221, "<|clean|>": 222, "▁": 13_764,
    ]

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.unicodeScalars.map { Int($0.value % 200) + 10 }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { "w\($0)" }.joined(separator: " ")
    }

    func convertTokenToId(_ token: String) -> Int? { specials[token] }
    func convertIdToToken(_ id: Int) -> String? { specials.first { $0.value == id }?.key ?? "w\(id)" }
    var bosToken: String? { "<|startoftranscript|>" }
    var eosToken: String? { "<|endoftext|>" }
    var unknownToken: String? { "<unk>" }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?, additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        throw MLXLMCommon.TokenizerError.missingChatTemplate
    }
}

private enum CohereFixtureJSON {
    static let official2B = """
        {
          "architectures": ["CohereAsrV2ForConditionalGeneration"],
          "model_type": "cohere_asr_v2",
          "dtype": "bfloat16",
          "encoder_config": {
            "model_type": "cohere_asr_v2_encoder",
            "hidden_size": 1280, "num_hidden_layers": 48, "num_attention_heads": 8,
            "intermediate_size": 3840, "hidden_act": "silu", "attention_bias": false, "mlp_bias": true,
            "rms_norm_eps": 2.44140625e-10, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "convolution_bias": true, "conv_kernel_size": 9, "subsampling_factor": 8,
            "subsampling_conv_channels": 256, "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2,
            "num_mel_bins": 128, "attention_output_bias": true, "feed_forward_residual_scale": 0.5,
            "qk_norm": true, "subsampling_act": "silu"
          },
          "decoder_config": {
            "model_type": "cohere_asr_v2_decoder",
            "vocab_size": 16384, "hidden_size": 1024, "num_hidden_layers": 8, "num_attention_heads": 8,
            "num_key_value_heads": 4, "head_dim": 128, "intermediate_size": 3072, "hidden_act": "silu",
            "rms_norm_eps": 2.44140625e-10, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "attention_bias": false, "mlp_bias": false, "max_position_embeddings": 4096,
            "pad_token_id": 2, "bos_token_id": 4, "eos_token_id": 3, "encoder_hidden_size": 1280
          },
          "vocab_size": 16384, "tie_word_embeddings": true, "is_encoder_decoder": true,
          "pad_token_id": 2, "bos_token_id": 4, "eos_token_id": 3, "decoder_start_token_id": 13764,
          "alignment_head_config": {
            "model_type": "cohere_asr_v2_alignment_head", "word_timestamp_layer": 8, "vocab_size": 14965,
            "word_boundary_layer": 24, "hidden_size": 256, "kernel_size": 5, "word_boundary_dilations": [1, 2, 4, 8]
          }
        }
        """

    static let officialNano = """
        {
          "architectures": ["CohereAsrV2ForConditionalGeneration"],
          "model_type": "cohere_asr_v2",
          "dtype": "bfloat16",
          "encoder_config": {
            "model_type": "cohere_asr_v2_encoder",
            "hidden_size": 768, "num_hidden_layers": 24, "num_attention_heads": 8,
            "intermediate_size": 2304, "hidden_act": "silu", "attention_bias": false, "mlp_bias": true,
            "rms_norm_eps": 2.44140625e-10, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "convolution_bias": true, "conv_kernel_size": 9, "subsampling_factor": 8,
            "subsampling_conv_channels": 256, "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2,
            "num_mel_bins": 128, "attention_output_bias": true, "feed_forward_residual_scale": 0.5,
            "qk_norm": true, "subsampling_act": "silu"
          },
          "decoder_config": {
            "model_type": "cohere_asr_v2_decoder",
            "vocab_size": 16384, "hidden_size": 1024, "num_hidden_layers": 4, "num_attention_heads": 8,
            "num_key_value_heads": 4, "head_dim": 128, "intermediate_size": 3072, "hidden_act": "silu",
            "rms_norm_eps": 2.44140625e-10, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "attention_bias": false, "mlp_bias": false, "max_position_embeddings": 4096,
            "pad_token_id": 2, "bos_token_id": 4, "eos_token_id": 3, "encoder_hidden_size": 768
          },
          "vocab_size": 16384, "tie_word_embeddings": true, "is_encoder_decoder": true,
          "pad_token_id": 2, "bos_token_id": 4, "eos_token_id": 3, "decoder_start_token_id": 13764,
          "alignment_head_config": {
            "model_type": "cohere_asr_v2_alignment_head", "word_timestamp_layer": 8, "vocab_size": 14965,
            "word_boundary_layer": 18, "hidden_size": 256, "kernel_size": 5, "word_boundary_dilations": [1, 2, 4, 8]
          }
        }
        """

    static let mlx8Bit = """
        {
          "alignment_head_config": {
            "model_type": "cohere_asr_v2_alignment_head", "word_timestamp_layer": 8, "vocab_size": 14965,
            "word_boundary_layer": 24, "hidden_size": 256, "kernel_size": 5, "word_boundary_dilations": [1, 2, 4, 8]
          },
          "architectures": ["CohereAsrV2ForConditionalGeneration"],
          "bos_token_id": 4,
          "decoder_config": {
            "model_type": "cohere_asr_v2_decoder", "vocab_size": 16384, "hidden_size": 1024, "num_hidden_layers": 8,
            "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 128, "intermediate_size": 3072,
            "hidden_act": "silu", "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "attention_bias": false, "mlp_bias": false, "max_position_embeddings": 4096,
            "pad_token_id": 2, "bos_token_id": 4, "eos_token_id": 3, "encoder_hidden_size": 1280
          },
          "decoder_start_token_id": 13764, "dtype": "bfloat16",
          "encoder_config": {
            "model_type": "cohere_asr_v2_encoder", "hidden_size": 1280, "num_hidden_layers": 48,
            "num_attention_heads": 8, "intermediate_size": 3840, "hidden_act": "silu",
            "attention_bias": false, "mlp_bias": true, "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "convolution_bias": true, "conv_kernel_size": 9, "subsampling_factor": 8,
            "subsampling_conv_channels": 256, "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2,
            "num_mel_bins": 128, "attention_output_bias": true, "feed_forward_residual_scale": 0.5,
            "qk_norm": true, "subsampling_act": "silu"
          },
          "eos_token_id": 3, "is_encoder_decoder": true, "model_type": "cohere_asr_v2", "pad_token_id": 2,
          "quantization": {"group_size": 64, "bits": 8, "mode": "affine"},
          "quantization_config": {"group_size": 64, "bits": 8, "mode": "affine"},
          "tie_word_embeddings": true, "vocab_size": 16384
        }
        """
}

private struct CohereTensorSpec {
    let name: String
    let shape: [Int]
    let dtype: String

    init(_ name: String, _ shape: [Int], dtype: String = "BF16") {
        (self.name, self.shape, self.dtype) = (name, shape, dtype)
    }
}

private enum CohereLayoutConverter {
    private static func buildTopology(_ id: String, specs: [CohereTensorSpec]) -> CheckpointTopology {
        var offset: Int64 = 128
        var descriptors: [TensorDescriptor] = []
        for item in specs {
            let bytes = Int64(max(4, item.shape.reduce(1, *) * 2))
            descriptors.append(TensorDescriptor(
                name: item.name, shape: item.shape, dtype: item.dtype,
                byteOffset: offset, byteLength: bytes, shardID: "model.safetensors"
            ))
            offset += bytes
        }
        let quant = TensorTopologyScanner.detectQuantization(tensors: descriptors, config: nil)
        let summary = CheckpointTopology.SourceSummary(
            sourcePath: "/synthetic/\(id)", shardNames: ["model.safetensors"],
            totalFileBytes: offset, tensorCount: descriptors.count, metadata: ["format": "mlx"]
        )
        let partitions = CheckpointTopology.Partitions(
            layers: [:], embeddingsAndHeads: [], multimodalTowers: descriptors, auxiliaryBuffers: []
        )
        return CheckpointTopology(summary: summary, partitions: partitions, quantization: quant, config: nil)
    }
    static func toPyTorchLayout(_ mlxWeights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [
            "preprocessor.featurizer.fb": MLXArray.zeros([1, 16, 257], dtype: .float32),
            "preprocessor.featurizer.window": MLXArray.zeros([400], dtype: .float32),
            "aux_ctc.heads.8.net.1.weight": MLXArray.zeros([32, 64, 1], dtype: .float32),
            "aux_ctc.heads.8.net.1.bias": MLXArray.zeros([32], dtype: .float32),
            "aux_ctc.boundary_head.sub": MLXArray.zeros([8, 16], dtype: .float32),
        ]
        for (rawKey, rawValue) in mlxWeights {
            var key = rawKey
            var value = rawValue
            if key.hasPrefix("model.encoder.") {
                key = String(key.dropFirst("model.".count))
                    .replacingOccurrences(of: "encoder.subsampler.layers.", with: "encoder.pre_encode.conv.")
                    .replacingOccurrences(of: "encoder.subsampler.linear.", with: "encoder.pre_encode.out.")
                    .replacingOccurrences(of: "encoder.out_norm.", with: "encoder.final_norm.")
                    .replacingOccurrences(of: ".self_attn.q_proj.", with: ".self_attn.linear_q.")
                    .replacingOccurrences(of: ".self_attn.k_proj.", with: ".self_attn.linear_k.")
                    .replacingOccurrences(of: ".self_attn.v_proj.", with: ".self_attn.linear_v.")
                    .replacingOccurrences(of: ".self_attn.o_proj.", with: ".self_attn.linear_out.")
                    .replacingOccurrences(of: ".conv.norm.", with: ".conv.batch_norm.")
                if value.ndim == 4 { value = value.transposed(0, 3, 1, 2) }
                else if value.ndim == 3 { value = value.transposed(0, 2, 1) }
            } else if key.hasPrefix("model.decoder.") {
                key = key
                    .replacingOccurrences(of: "model.decoder.", with: "transf_decoder._decoder.")
                    .replacingOccurrences(of: ".embed_tokens.", with: ".embedding.token_embedding.")
                    .replacingOccurrences(of: ".proj.", with: ".encoder_bridge.")
                    .replacingOccurrences(of: ".norm.", with: ".final_norm.")
                    .replacingOccurrences(of: ".input_layernorm.", with: ".self_norm.")
                    .replacingOccurrences(of: ".self_attn.", with: ".self_attention.")
                    .replacingOccurrences(of: ".post_attention_layernorm.", with: ".cross_norm.")
                    .replacingOccurrences(of: ".encoder_attn.", with: ".cross_attention.")
                    .replacingOccurrences(of: ".final_layernorm.", with: ".ffn_norm.")
                    .replacingOccurrences(of: ".mlp.", with: ".ffn.")
            }
            out[key] = value
        }
        out["encoder.layers.0.conv.batch_norm.num_batches_tracked"] = MLXArray(Int64(10))
        return out
    }

    static func hfTopology() -> CheckpointTopology {
        var specs: [CohereTensorSpec] = [
            CohereTensorSpec("preprocessor.featurizer.fb", [1, 128, 257], dtype: "BF16"),
            CohereTensorSpec("preprocessor.featurizer.window", [400], dtype: "BF16"),
            CohereTensorSpec("encoder.pre_encode.conv.0.weight", [256, 1, 3, 3], dtype: "BF16"),
            CohereTensorSpec("encoder.pre_encode.conv.0.bias", [256], dtype: "BF16"),
            CohereTensorSpec("encoder.pre_encode.out.weight", [1280, 4096], dtype: "BF16"),
            CohereTensorSpec("encoder.pre_encode.out.bias", [1280], dtype: "BF16"),
            CohereTensorSpec("encoder.final_norm.weight", [1280], dtype: "BF16"),
            CohereTensorSpec("aux_ctc.heads.8.net.1.weight", [14965, 1280, 1], dtype: "BF16"),
            CohereTensorSpec("aux_ctc.boundary_head.blocks.0.conv.weight", [256, 256, 5], dtype: "BF16"),
            CohereTensorSpec("aux_ctc.boundary_head.blocks.0.pw.weight", [256, 256, 1], dtype: "BF16"),
            CohereTensorSpec("aux_ctc.boundary_head.enc_proj.weight", [256, 1280], dtype: "BF16"),
            CohereTensorSpec("aux_ctc.boundary_head.mel_proj.weight", [256, 128, 5], dtype: "BF16"),
            CohereTensorSpec("aux_ctc.boundary_head.out.weight", [2, 256, 1], dtype: "BF16"),
            CohereTensorSpec("aux_ctc.boundary_head.sub", [8, 256], dtype: "BF16"),
            CohereTensorSpec("transf_decoder._decoder.embedding.token_embedding.weight", [16384, 1024], dtype: "BF16"),
            CohereTensorSpec("transf_decoder._decoder.encoder_bridge.weight", [1024, 1280], dtype: "BF16"),
            CohereTensorSpec("transf_decoder._decoder.final_norm.weight", [1024], dtype: "BF16"),
        ]
        for i in 0 ..< 2 {
            specs += [
                CohereTensorSpec("encoder.layers.\(i).self_attn.linear_q.weight", [1280, 1280], dtype: "BF16"),
                CohereTensorSpec("encoder.layers.\(i).self_attn.linear_k.weight", [1280, 1280], dtype: "BF16"),
                CohereTensorSpec("encoder.layers.\(i).self_attn.linear_v.weight", [1280, 1280], dtype: "BF16"),
                CohereTensorSpec("encoder.layers.\(i).self_attn.linear_out.weight", [1280, 1280], dtype: "BF16"),
                CohereTensorSpec("encoder.layers.\(i).self_attn.q_norm.weight", [160], dtype: "BF16"),
                CohereTensorSpec("encoder.layers.\(i).self_attn.k_norm.weight", [160], dtype: "BF16"),
                CohereTensorSpec("encoder.layers.\(i).conv.pointwise_conv1.weight", [2560, 1280, 1], dtype: "BF16"),
                CohereTensorSpec("encoder.layers.\(i).conv.depthwise_conv.weight", [1280, 1, 9], dtype: "BF16"),
                CohereTensorSpec("encoder.layers.\(i).conv.batch_norm.weight", [1280], dtype: "BF16"),
                CohereTensorSpec("encoder.layers.\(i).conv.pointwise_conv2.weight", [1280, 1280, 1], dtype: "BF16"),
                CohereTensorSpec("encoder.layers.\(i).feed_forward1.gate_proj.weight", [3840, 1280], dtype: "BF16"),
                CohereTensorSpec("encoder.layers.\(i).feed_forward1.up_proj.weight", [3840, 1280], dtype: "BF16"),
                CohereTensorSpec("encoder.layers.\(i).feed_forward1.down_proj.weight", [1280, 3840], dtype: "BF16"),
                CohereTensorSpec("transf_decoder._decoder.layers.\(i).self_attention.q_proj.weight", [1024, 1024], dtype: "BF16"),
                CohereTensorSpec("transf_decoder._decoder.layers.\(i).cross_attention.q_proj.weight", [1024, 1024], dtype: "BF16"),
                CohereTensorSpec("transf_decoder._decoder.layers.\(i).ffn.gate_proj.weight", [3072, 1024], dtype: "BF16"),
                CohereTensorSpec("transf_decoder._decoder.layers.\(i).self_norm.weight", [1024], dtype: "BF16"),
                CohereTensorSpec("transf_decoder._decoder.layers.\(i).cross_norm.weight", [1024], dtype: "BF16"),
                CohereTensorSpec("transf_decoder._decoder.layers.\(i).ffn_norm.weight", [1024], dtype: "BF16"),
            ]
        }
        return buildTopology("cohere-asr-v2-hf", specs: specs)
    }

    static func mlx8BitTopology() -> CheckpointTopology {
        var specs: [CohereTensorSpec] = [
            CohereTensorSpec("model.encoder.subsampler.layers.0.weight", [256, 3, 3, 1], dtype: "BF16"),
            CohereTensorSpec("model.encoder.subsampler.linear.weight", [1280, 1024], dtype: "U32"),
            CohereTensorSpec("model.encoder.subsampler.linear.scales", [1280, 64], dtype: "BF16"),
            CohereTensorSpec("model.encoder.subsampler.linear.biases", [1280, 64], dtype: "BF16"),
            CohereTensorSpec("model.encoder.out_norm.weight", [1280], dtype: "BF16"),
            CohereTensorSpec("model.decoder.embed_tokens.weight", [16384, 256], dtype: "U32"),
            CohereTensorSpec("model.decoder.embed_tokens.scales", [16384, 16], dtype: "BF16"),
            CohereTensorSpec("model.decoder.embed_tokens.biases", [16384, 16], dtype: "BF16"),
            CohereTensorSpec("model.decoder.proj.weight", [1024, 320], dtype: "U32"),
            CohereTensorSpec("model.decoder.proj.scales", [1024, 20], dtype: "BF16"),
            CohereTensorSpec("model.decoder.proj.biases", [1024, 20], dtype: "BF16"),
            CohereTensorSpec("model.decoder.norm.weight", [1024], dtype: "BF16"),
            CohereTensorSpec("word_timestamp_head.8.weight", [14965, 1, 1280], dtype: "F32"),
            CohereTensorSpec("word_boundary_head.blocks.0.conv.weight", [256, 5, 256], dtype: "F32"),
            CohereTensorSpec("word_boundary_head.blocks.0.pointwise_conv.weight", [256, 1, 256], dtype: "F32"),
            CohereTensorSpec("word_boundary_head.encoder_projection.weight", [256, 1280], dtype: "F32"),
            CohereTensorSpec("word_boundary_head.mel_projection.weight", [256, 5, 128], dtype: "F32"),
            CohereTensorSpec("word_boundary_head.classifier.weight", [2, 1, 256], dtype: "F32"),
            CohereTensorSpec("word_boundary_head.subframe_embeddings", [8, 256], dtype: "F32"),
        ]
        for i in 0 ..< 2 {
            specs += [
                CohereTensorSpec("model.encoder.layers.\(i).self_attn.q_proj.weight", [1280, 320], dtype: "U32"),
                CohereTensorSpec("model.encoder.layers.\(i).self_attn.q_norm.weight", [160], dtype: "BF16"),
                CohereTensorSpec("model.encoder.layers.\(i).conv.depthwise_conv.weight", [1280, 9, 1], dtype: "BF16"),
                CohereTensorSpec("model.encoder.layers.\(i).feed_forward1.gate_proj.weight", [3840, 320], dtype: "U32"),
                CohereTensorSpec("model.decoder.layers.\(i).self_attn.q_proj.weight", [1024, 256], dtype: "U32"),
                CohereTensorSpec("model.decoder.layers.\(i).encoder_attn.q_proj.weight", [1024, 256], dtype: "U32"),
                CohereTensorSpec("model.decoder.layers.\(i).mlp.gate_proj.weight", [3072, 256], dtype: "U32"),
                CohereTensorSpec("model.decoder.layers.\(i).input_layernorm.weight", [1024], dtype: "BF16"),
                CohereTensorSpec("model.decoder.layers.\(i).post_attention_layernorm.weight", [1024], dtype: "BF16"),
                CohereTensorSpec("model.decoder.layers.\(i).final_layernorm.weight", [1024], dtype: "BF16"),
            ]
        }
        return buildTopology("cohere-asr-v2-mlx-8bit", specs: specs)
    }
}

@Suite("Cohere Transcribe 2.0 (cohere_asr_v2) config, audio, model, quantization, and registries (#1253)", .serialized)
struct CohereAsrV2Tests {
    @Test("Decodes official CohereLabs 2.0, nano, and mlx-community 8-bit config.json payloads")
    func decodesOfficialConfigs() throws {
        let decoder = JSONDecoder.json5()
        let full = try decoder.decode(CohereAsrV2Configuration.self, from: Data(CohereFixtureJSON.official2B.utf8))
        #expect(full.modelType == "cohere_asr_v2")
        #expect(full.encoder.hiddenSize == 1280 && full.encoder.numHiddenLayers == 48 && full.encoder.headDim == 160)
        #expect(full.decoder.hiddenSize == 1024 && full.decoder.numHiddenLayers == 8 && full.decoder.numKeyValueHeads == 4)
        #expect(full.decoderStartTokenId == 13_764 && full.eosTokenId == 3 && full.tieWordEmbeddings)
        #expect(full.alignmentHead?.wordBoundaryLayer == 24)

        let nano = try decoder.decode(CohereAsrV2Configuration.self, from: Data(CohereFixtureJSON.officialNano.utf8))
        #expect(nano.encoder.hiddenSize == 768 && nano.encoder.numHiddenLayers == 24 && nano.encoder.headDim == 96)
        #expect(nano.decoder.numHiddenLayers == 4 && nano.decoder.encoderHiddenSize == 768)
        #expect(nano.alignmentHead?.wordBoundaryLayer == 18)

        let quantized = try decoder.decode(CohereAsrV2Configuration.self, from: Data(CohereFixtureJSON.mlx8Bit.utf8))
        #expect(quantized.encoder.hiddenSize == 1280 && quantized.decoder.vocabSize == 16_384)

        let base = try decoder.decode(BaseConfiguration.self, from: Data(CohereFixtureJSON.mlx8Bit.utf8))
        let qSpec = try #require(base.perLayerQuantization?.quantization(layer: "model.encoder.layers.0.self_attn.q_proj"))
        #expect(qSpec.asTuple == (64, 8, .affine))
    }

    @Test("Rejects invalid encoder or decoder geometry during config decoding")
    func rejectsInvalidConfig() {
        let badKernel = TinyModel.Family.cohereAsrV2.config.replacingOccurrences(of: "\"conv_kernel_size\":5", with: "\"conv_kernel_size\":4")
        let badSubsampling = TinyModel.Family.cohereAsrV2.config.replacingOccurrences(of: "\"subsampling_factor\":8", with: "\"subsampling_factor\":6")
        let badGQA = TinyModel.Family.cohereAsrV2.config.replacingOccurrences(of: "\"num_key_value_heads\":2", with: "\"num_key_value_heads\":3")
        for invalid in [badKernel, badSubsampling, badGQA] {
            #expect(throws: DecodingError.self) {
                _ = try JSONDecoder.json5().decode(CohereAsrV2Configuration.self, from: Data(invalid.utf8))
            }
        }
    }

    @Test("Audio frontend produces normalized log-mel shapes deterministically and chunks long clips at quiet boundaries")
    func audioFrontendAndChunking() {
        let filters = WhisperAudio.melFilters(count: 128, fftSize: CohereAsrV2Audio.nFFT)
        let window = ParakeetAudio.window(length: CohereAsrV2Audio.winLength, fftSize: CohereAsrV2Audio.nFFT)
        let samples = (0 ..< 3_200).map { Float(sin(Double($0) * 0.05)) * 0.25 }
        let melA = CohereAsrV2Audio.logMel(samples[...], filters: filters, window: window)
        let melB = CohereAsrV2Audio.logMel(samples[...], filters: filters, window: window)
        eval(melA, melB)
        #expect(melA.shape == [20, 128])
        #expect(MLX.abs(melA - melB).max().item(Float.self) == 0)
        #expect(MLX.abs(melA.mean(axis: 0)).max().item(Float.self) < 1e-4)
        #expect(isNaN(melA).sum().item(Int.self) == 0)

        var longSamples = [Float](repeating: 0.4, count: 40 * CohereAsrV2Audio.sampleRate)
        let quietStart = 32 * CohereAsrV2Audio.sampleRate
        for i in quietStart ..< (quietStart + 3_200) { longSamples[i] = 0 }
        let ranges = CohereAsrV2Audio.chunkRanges(for: longSamples)
        #expect(ranges.count == 2)
        #expect((quietStart ..< (quietStart + 3_200)).contains(ranges[0].upperBound))
        #expect(ranges[1].lowerBound == ranges[0].upperBound && ranges[1].upperBound == longSamples.count)
    }

    @Test("Prompt tokens resolve Cohere special tokens and fall back to unklang for unknown languages")
    func specialTokenPromptResolution() throws {
        let config = try JSONDecoder.json5().decode(CohereAsrV2Configuration.self, from: Data(CohereFixtureJSON.official2B.utf8))
        let special = CohereAsrV2SpecialTokens(configuration: config)
        let tokenizer = CohereTestTokenizer()
        #expect(special.prompt(language: "en-US", tokenizer: tokenizer) == [13_764, 7, 4, 5, 221, 62])
        #expect(special.prompt(language: "auto", transcriptMode: "clean", tokenizer: tokenizer) == [13_764, 7, 4, 5, 222, 21])
        #expect(special.prompt(language: "xx", tokenizer: tokenizer) == [13_764, 7, 4, 5, 221, 21])
        #expect(special.endOfText(in: tokenizer) == 3)
    }

    @Test("TinyModel cohereAsrV2 is deterministic and PyTorch HF sanitize matches MLX layout exactly")
    func forwardDeterminismAndHFSanitizeParity() throws {
        let mlxModel = try #require(try TinyModel.make(.cohereAsrV2) as? CohereAsrV2Model)
        let mlxWeights = Dictionary(uniqueKeysWithValues: mlxModel.parameters().flattened())
        let ptWeights = CohereLayoutConverter.toPyTorchLayout(mlxWeights)

        let ptModel = try CohereAsrV2Model(configurationData: Data(TinyModel.Family.cohereAsrV2.config.utf8))
        let sanitized = ptModel.sanitize(weights: ptWeights)
        try ptModel.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(ptModel)

        let audio = (0 ..< 1_600).map { Float(sin(Double($0) * 0.08)) * 0.2 }
        let tokenizer = CohereTestTokenizer()
        let mlxText = try mlxModel.transcribe(audio: audio, tokenizer: tokenizer, temperature: 0, language: "en")
        let ptText = try ptModel.transcribe(audio: audio, tokenizer: tokenizer, temperature: 0, language: "en")
        #expect(!mlxText.isEmpty)
        #expect(mlxText == ptText)

        #expect(mlxModel.loraLayers.count == 2)
        let probeTokens = MLXArray([Int32(1), 7, 4, 5]).reshaped(1, 4)
        let uncachedLogits = mlxModel(probeTokens, cache: nil)
        let cachedLogits = mlxModel(probeTokens, cache: mlxModel.newCache(parameters: nil))
        #expect(uncachedLogits.shape == [1, 4, 256])
        #expect(MLX.abs(uncachedLogits - cachedLogits).max().item(Float.self) < 1e-5)

        let filters = WhisperAudio.melFilters(count: 16, fftSize: CohereAsrV2Audio.nFFT)
        let window = ParakeetAudio.window(length: CohereAsrV2Audio.winLength, fftSize: CohereAsrV2Audio.nFFT)
        let crossA = mlxModel.encode(audio[...], filters: filters, window: window)
        let crossB = ptModel.encode(audio[...], filters: filters, window: window)
        #expect(crossA.count == 2 && crossB.count == 2)
        for (a, b) in zip(crossA, crossB) {
            #expect(MLX.abs(a.keys - b.keys).max().item(Float.self) == 0)
            #expect(MLX.abs(a.values - b.values).max().item(Float.self) == 0)
        }
    }

    @Test("Affine 8-bit quantized checkpoints load cleanly and transcribe deterministically")
    func affine8BitQuantizedLoading() throws {
        let baseModel = try #require(try TinyModel.make(.cohereAsrV2) as? CohereAsrV2Model)
        quantize(model: baseModel, groupSize: 64, bits: 8, mode: .affine) { _, module in
            module is Linear || module is Embedding
        }
        eval(baseModel)
        var qWeights = Dictionary(uniqueKeysWithValues: baseModel.parameters().flattened())
        qWeights["word_boundary_head.classifier.weight"] = MLXArray.zeros([2, 1, 64], dtype: .float32)
        qWeights["word_timestamp_head.8.weight"] = MLXArray.zeros([32, 1, 64], dtype: .float32)

        let reloaded = try CohereAsrV2Model(configurationData: Data(TinyModel.Family.cohereAsrV2.config.utf8))
        let sanitized = reloaded.sanitize(weights: qWeights)
        let quant = BaseConfiguration.PerLayerQuantization(
            quantization: BaseConfiguration.Quantization(groupSize: 64, bits: 8, mode: .affine),
            perLayerQuantization: [:]
        )
        ModelDeepCheck.quantizeLikeLoader(reloaded, weights: sanitized, quantization: quant)
        try reloaded.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(reloaded)

        let hasQuantLinear = reloaded.leafModules().flattened().contains { $0.1 is QuantizedLinear }
        let hasQuantEmbed = reloaded.leafModules().flattened().contains { $0.1 is QuantizedEmbedding }
        #expect(hasQuantLinear && hasQuantEmbed)

        let audio = (0 ..< 1_600).map { Float(cos(Double($0) * 0.06)) * 0.2 }
        let tokenizer = CohereTestTokenizer()
        let expected = try baseModel.transcribe(audio: audio, tokenizer: tokenizer, temperature: 0, language: "ja")
        let actual = try reloaded.transcribe(audio: audio, tokenizer: tokenizer, temperature: 0, language: "ja")
        #expect(actual == expected)
    }

    @Test("cohere_asr_v2 is registered across LLMTypeRegistry, SpeechRecognitionModel, ModelCapabilities, HFCoverage, and ArchitectureIntrospector")
    func registriesCapabilitiesAndIntrospector() async throws {
        await MLXInferenceEngine.registerAliases()
        #expect(await LLMTypeRegistry.shared.contains(CohereAsrV2Model.modelType))
        #expect(MLXInferenceEngine.transcribesAudio(modelType: CohereAsrV2Model.modelType))
        #expect(MLXInferenceEngine.speechModelType(config: ["model_type": "cohere_asr_v2"]) == "cohere_asr_v2")

        let caps = try #require(ModelCapabilities.of(modelType: CohereAsrV2Model.modelType))
        #expect(caps.verified.isEmpty)
        #expect(throws: BasaltError.self) {
            try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: CohereAsrV2Model.modelType, path: "cohere")
        }

        #expect(HFSupportedModalities.classify(pipelineTag: nil, modelType: "cohere_asr_v2") == .automaticSpeechRecognition)
        let entry = HFRepoSnapshotEntry(
            id: "CohereLabs/cohere-transcribe-2.0",
            downloads: 50_000,
            metadata: HFRepoMetadata(pipelineTag: "automatic-speech-recognition", modelType: "cohere_asr_v2", tags: ["safetensors"]),
            readiness: .blocked(reason: "pending")
        )
        #expect(HFReadinessClassifier.classify(entry: entry, loadableModelTypes: ["cohere_asr_v2"]) == .go)
        let untypedEntry = HFRepoSnapshotEntry(
            id: "CohereLabs/cohere-transcribe-2.0-nano",
            downloads: 10_000,
            metadata: HFRepoMetadata(pipelineTag: "automatic-speech-recognition", modelType: nil, tags: ["safetensors"]),
            readiness: .blocked(reason: "pending")
        )
        #expect(HFReadinessClassifier.isSupportedFamily(entry: untypedEntry))
        #expect(HFReadinessClassifier.classify(entry: untypedEntry) == .go)

        let introspector = ArchitectureIntrospector()
        for topology in [CohereLayoutConverter.hfTopology(), CohereLayoutConverter.mlx8BitTopology()] {
            let spec = try introspector.validateFailClosed(topology)
            #expect(spec.unmappedTensors.isEmpty)
            #expect(spec.confidence == 1.0)
            #expect(spec.multimodalTowers.contains { $0.modality == .audio })
        }
    }

    @Test("MLXInferenceEngine routes audio transcription through CohereAsrV2Model and matches direct call")
    func engineRoutesTranscription() async throws {
        let model = try #require(try TinyModel.make(.cohereAsrV2) as? CohereAsrV2Model)
        let samples = (0 ..< 2_000).map { Float(sin(Double($0) * 0.05)) * 0.2 }
        let tokenizer = CohereTestTokenizer()
        let direct = try model.transcribe(audio: samples, tokenizer: tokenizer, temperature: 0, language: "en")
        #expect(!direct.isEmpty)

        let container = ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-cohere-asr-v2"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: tokenizer))
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 0))
        await engine.attach(container)
        #expect(await engine.transcribesAudio)
        let result = try await engine.transcribe(TranscriptionRequest(audio: AudioClip(samples: samples), language: "en", temperature: 0))
        #expect(result.text == direct)
        #expect(result.language == "en")
    }
}
