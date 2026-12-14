import Foundation
import BasaltCore

struct GigaChatAudioConfiguration: Codable, Sendable, Equatable {
    struct Conformer: Codable, Sendable, Equatable {
        let featuresIn: Int
        let layers: Int
        let modelSize: Int
        let heads: Int
        let feedForwardExpansion: Int
        let convKernelSize: Int
        let convNormType: String
        let subsamplingFactor: Int
        let subsamplingChannels: Int
        let subsamplingKernelSize: Int?
        let chunkSize: Int
        let rotaryBase: Int?

        enum CodingKeys: String, CodingKey {
            case featuresIn = "feat_in"
            case layers = "n_layers"
            case modelSize = "d_model"
            case heads = "n_heads"
            case feedForwardExpansion = "ff_expansion_factor"
            case convKernelSize = "conv_kernel_size"
            case convNormType = "conv_norm_type"
            case subsamplingFactor = "subsampling_factor"
            case subsamplingChannels = "subsampling_conv_channels"
            case subsamplingKernelSize = "subs_kernel_size"
            case chunkSize = "attn_chunk_size"
            case rotaryBase = "pos_emb_max_len"
        }

        var convChannels: Int { subsamplingChannels > 0 ? subsamplingChannels : modelSize }
        var subsamplingKernel: Int { subsamplingKernelSize ?? 5 }
        var subsamplingStages: Int { subsamplingFactor.trailingZeroBitCount }
        var base: Float { Float(rotaryBase ?? 5_000) }
        var headSize: Int { modelSize / max(heads, 1) }

        func outputFrames(melFrames: Int) -> Int {
            let shrink = subsamplingKernel - 2 * ((subsamplingKernel - 1) / 2)
            return (0 ..< subsamplingStages).reduce(melFrames) { length, _ in (length - shrink) / 2 + 1 }
        }
    }

    struct Projector: Codable, Sendable, Equatable {
        let encoderOutSize: Int
        let hiddenSize: Int

        enum CodingKeys: String, CodingKey {
            case encoderOutSize = "encoder_out_size"
            case hiddenSize = "hidden_size"
        }
    }

    struct Subsampler: Codable, Sendable, Equatable {
        let factor: Int

        enum CodingKeys: String, CodingKey {
            case factor = "subsampling_factor"
        }
    }

    struct FeatureExtractor: Codable, Sendable, Equatable {
        let sampleRate: Int
        let features: Int

        enum CodingKeys: String, CodingKey {
            case sampleRate = "sample_rate"
            case features
        }
    }

    struct Timings: Codable, Sendable, Equatable {
        let interTimings: [String]
        let addDurations: Bool
        let framerateMs: Int

        enum CodingKeys: String, CodingKey {
            case interTimings = "inter_timings"
            case addDurations = "add_durations"
            case framerateMs = "framerate_ms"
        }
    }

    let encoder: Conformer
    let projector: Projector
    let subsampler: Subsampler
    let audioTokenId: Int
    let featureExtractor: FeatureExtractor
    let useInterTimings: Bool
    let boundaryTimings: Timings

    enum CodingKeys: String, CodingKey {
        case encoder = "encoder_config"
        case projector = "projector_config"
        case subsampler = "subsampler_config"
        case audioTokenId = "audio_token_id"
        case featureExtractor = "feature_extractor"
        case useInterTimings = "use_inter_timings"
        case boundaryTimings = "boundary_timings"
    }

    var markSeconds: [Int] {
        boundaryTimings.interTimings.compactMap(Self.seconds)
    }

    func embeddingCount(samples: Int) -> Int {
        let frames = GigaAMFeatureExtractor(self).frames(samples: samples)
        let encoded = encoder.outputFrames(melFrames: frames)
        return (encoded + subsampler.factor - 1) / subsampler.factor
    }

    func timingMarks(embeddings: Int) -> [(position: Int, seconds: Int)] {
        guard useInterTimings else { return [] }
        let framerate = boundaryTimings.framerateMs
        let total = framerate * embeddings / 1_000
        let seconds = Set(markSeconds.flatMap { stride(from: 0, to: total, by: $0) }).sorted()
        return seconds.map { (position: $0 * 1_000 / framerate, seconds: $0) }.filter { $0.position < embeddings }
    }

    static func seconds(_ spec: String) -> Int? {
        let units = ["s": 1, "m": 60, "h": 3_600]
        guard let unit = spec.last.flatMap({ units[String($0)] }), let count = Int(spec.dropLast()), count > 0 else { return nil }
        return count * unit
    }

    func validated() throws(BasaltError) -> GigaChatAudioConfiguration {
        if let problem = problems.first {
            throw .invalidRequestStructure(details: "GigaChat audio config: \(problem)")
        }
        return self
    }

    private var problems: [String] {
        let checks: [(Bool, String)] = [
            (encoder.layers > 0 && encoder.featuresIn > 0 && encoder.feedForwardExpansion > 0, "n_layers, feat_in and ff_expansion_factor must be positive"),
            (encoder.heads > 0 && encoder.modelSize % encoder.heads == 0 && encoder.headSize.isMultiple(of: 2), "d_model must split into n_heads heads of even size"),
            (encoder.convKernelSize > 0 && encoder.convKernelSize % 2 == 1, "conv_kernel_size must be odd"),
            (encoder.subsamplingKernel > 0 && encoder.subsamplingKernel % 2 == 1, "subs_kernel_size must be odd"),
            (encoder.convNormType == "layer_norm", "conv_norm_type '\(encoder.convNormType)' is not supported; only layer_norm"),
            (encoder.subsamplingFactor >= 2 && encoder.subsamplingFactor.nonzeroBitCount == 1, "subsampling_factor must be a power of two"),
            (encoder.chunkSize > 0, "attn_chunk_size must be positive"),
            (subsampler.factor > 0 && subsampler.factor * encoder.modelSize == projector.encoderOutSize, "stacking factor × d_model must equal encoder_out_size"),
            (projector.hiddenSize > 0, "projector hidden_size must be positive"),
            (featureExtractor.sampleRate == Int(AudioClip.sampleRate) && featureExtractor.features == encoder.featuresIn, "the feature extractor must give feat_in mels at \(Int(AudioClip.sampleRate)) Hz"),
            (boundaryTimings.framerateMs > 0 && markSeconds.count == boundaryTimings.interTimings.count, "inter_timings must be like 60s, 5m or 1h and framerate_ms positive"),
        ]
        return checks.compactMap { $0.0 ? nil : $0.1 }
    }
}
