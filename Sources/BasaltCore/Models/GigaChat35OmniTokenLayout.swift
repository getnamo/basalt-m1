import Foundation

public enum GigaChat35OmniVideoBudgetMode: String, Codable, Sendable, Equatable {
    case reduced
    case uniformPerFrame
}

public struct GigaChat35OmniSplicePlan: Sendable, Equatable {
    public let expandedTokens: [Int]
    public let imagePositions: [Int]
    public let videoPositions: [Int]
    public let audioPositions: [Int]
    public let videoAudioPositions: [Int]

    public init(
        expandedTokens: [Int],
        imagePositions: [Int],
        videoPositions: [Int],
        audioPositions: [Int],
        videoAudioPositions: [Int]
    ) {
        self.expandedTokens = expandedTokens
        self.imagePositions = imagePositions
        self.videoPositions = videoPositions
        self.audioPositions = audioPositions
        self.videoAudioPositions = videoAudioPositions
    }
}

public struct GigaChat35OmniTokenLayout: Sendable, Equatable {
    public let configuration: GigaChat35OmniConfiguration

    public init(configuration: GigaChat35OmniConfiguration) {
        self.configuration = configuration
    }

    public func audioSubsampledFrameCount(melFrames: Int) throws(BasaltError) -> Int {
        guard melFrames > 0 else {
            throw .invalidRequestStructure(details: "gigachat3_5_omni audio mel_frames must be positive, got \(melFrames)")
        }
        let audio = configuration.audioConfig
        var length = melFrames
        let pad = audio.subsamplingPadding
        let kernel = audio.convKernelSize
        for _ in 0 ..< audio.subsamplingStages {
            length = (length + 2 * pad - kernel) / 2 + 1
            guard length > 0 else {
                throw .invalidRequestStructure(details: "gigachat3_5_omni audio mel_frames (\(melFrames)) is too short for subsampling")
            }
        }
        return length
    }

    public func audioTokenCount(melFrames: Int, ceilStacking: Bool = true) throws(BasaltError) -> Int {
        let frames = try audioSubsampledFrameCount(melFrames: melFrames)
        let stack = configuration.audioStackFactor
        guard stack > 0 else {
            throw .modelConfigurationInvalid(path: "config.json", reason: "audio_stack_factor must be positive")
        }
        if ceilStacking {
            return (frames + stack - 1) / stack
        }
        guard frames >= stack else {
            throw .invalidRequestStructure(details: "gigachat3_5_omni audio subsampled frames (\(frames)) smaller than audio_stack_factor (\(stack))")
        }
        return frames / stack
    }

    public func visionGridDimensions(
        imageHeight: Int? = nil,
        imageWidth: Int? = nil
    ) throws(BasaltError) -> (height: Int, width: Int) {
        let vision = configuration.visionConfig
        let h = imageHeight ?? vision.imageSize
        let w = imageWidth ?? vision.imageSize
        guard h > 0, w > 0 else {
            throw .invalidRequestStructure(details: "gigachat3_5_omni image dimensions (\(h)x\(w)) must be positive")
        }
        guard h.isMultiple(of: vision.patchSize), w.isMultiple(of: vision.patchSize) else {
            throw .invalidRequestStructure(details: "gigachat3_5_omni image dimensions (\(h)x\(w)) must be divisible by patch_size (\(vision.patchSize))")
        }
        let gridH = h / vision.patchSize
        let gridW = w / vision.patchSize
        guard let factor = vision.pixelUnshuffleFactor,
              gridH.isMultiple(of: factor),
              gridW.isMultiple(of: factor)
        else {
            throw .invalidRequestStructure(details: "gigachat3_5_omni vision patch grid (\(gridH)x\(gridW)) is not divisible by pixel-unshuffle factor")
        }
        return (gridH / factor, gridW / factor)
    }

    public func visionTokenCount(
        cropCount: Int = 1,
        imageHeight: Int? = nil,
        imageWidth: Int? = nil
    ) throws(BasaltError) -> Int {
        guard cropCount > 0 else {
            throw .invalidRequestStructure(details: "gigachat3_5_omni crop_count must be positive, got \(cropCount)")
        }
        let grid = try visionGridDimensions(imageHeight: imageHeight, imageWidth: imageWidth)
        return cropCount * grid.height * grid.width
    }

    public func videoTokenCount(
        frameCount: Int,
        imageHeight: Int? = nil,
        imageWidth: Int? = nil,
        mode: GigaChat35OmniVideoBudgetMode = .reduced
    ) throws(BasaltError) -> Int {
        guard frameCount > 0 else {
            throw .invalidRequestStructure(details: "gigachat3_5_omni video frame_count must be positive, got \(frameCount)")
        }
        switch mode {
        case .uniformPerFrame:
            return frameCount * configuration.videoTokensPerFrame
        case .reduced:
            let perFrame = try visionTokenCount(cropCount: 1, imageHeight: imageHeight, imageWidth: imageWidth)
            let budget = perFrame + configuration.videoTokensPerFrame * max(0, frameCount - 1)
            return min(perFrame * frameCount, budget)
        }
    }

    public func videoPlaceholderCounts(
        frameCount: Int,
        imageHeight: Int? = nil,
        imageWidth: Int? = nil,
        mode: GigaChat35OmniVideoBudgetMode = .reduced
    ) throws(BasaltError) -> [Int] {
        let total = try videoTokenCount(
            frameCount: frameCount,
            imageHeight: imageHeight,
            imageWidth: imageWidth,
            mode: mode
        )
        let base = total / frameCount
        var counts = Array(repeating: base, count: frameCount)
        counts[frameCount - 1] += total - base * frameCount
        return counts
    }

    public func expandPlaceholders(
        tokens: [Int],
        imageTokenCounts: [Int] = [],
        videoTokenCounts: [Int] = [],
        audioTokenCounts: [Int] = [],
        videoAudioTokenCounts: [Int] = []
    ) throws(BasaltError) -> [Int] {
        var expanded: [Int] = []
        expanded.reserveCapacity(tokens.count)
        var cursors = PlaceholderCursors()
        for token in tokens {
            if token == configuration.imageTokenId {
                try appendPlaceholder(token, counts: imageTokenCounts, cursor: &cursors.image, name: "image", to: &expanded)
            } else if token == configuration.videoTokenId {
                try appendPlaceholder(token, counts: videoTokenCounts, cursor: &cursors.video, name: "video", to: &expanded)
            } else if token == configuration.audioTokenId {
                try appendPlaceholder(token, counts: audioTokenCounts, cursor: &cursors.audio, name: "audio", to: &expanded)
            } else if token == configuration.videoAudioTokenId {
                try appendPlaceholder(token, counts: videoAudioTokenCounts, cursor: &cursors.videoAudio, name: "video_audio", to: &expanded)
            } else {
                expanded.append(token)
            }
        }
        guard cursors.image == imageTokenCounts.count,
              cursors.video == videoTokenCounts.count,
              cursors.audio == audioTokenCounts.count,
              cursors.videoAudio == videoAudioTokenCounts.count
        else {
            throw .invalidRequestStructure(details: "gigachat3_5_omni multimodal token count list exceeds placeholder occurrences")
        }
        return expanded
    }

    public func planSplice(
        tokens: [Int],
        imageTokenCount: Int = 0,
        videoTokenCount: Int = 0,
        audioTokenCount: Int = 0,
        videoAudioTokenCount: Int = 0
    ) throws(BasaltError) -> GigaChat35OmniSplicePlan {
        let positions = collectPositions(in: tokens)
        guard positions.image.count == imageTokenCount else {
            throw .invalidRequestStructure(details: "gigachat3_5_omni image placeholders (\(positions.image.count)) != vision tokens (\(imageTokenCount))")
        }
        guard positions.video.count == videoTokenCount else {
            throw .invalidRequestStructure(details: "gigachat3_5_omni video placeholders (\(positions.video.count)) != video tokens (\(videoTokenCount))")
        }
        guard positions.audio.count == audioTokenCount else {
            throw .invalidRequestStructure(details: "gigachat3_5_omni audio placeholders (\(positions.audio.count)) != audio tokens (\(audioTokenCount))")
        }
        guard positions.videoAudio.count == videoAudioTokenCount else {
            throw .invalidRequestStructure(details: "gigachat3_5_omni video_audio placeholders (\(positions.videoAudio.count)) != audio tokens (\(videoAudioTokenCount))")
        }
        return GigaChat35OmniSplicePlan(
            expandedTokens: tokens,
            imagePositions: positions.image,
            videoPositions: positions.video,
            audioPositions: positions.audio,
            videoAudioPositions: positions.videoAudio
        )
    }
}

private struct PlaceholderCursors {
    var image = 0
    var video = 0
    var audio = 0
    var videoAudio = 0
}

extension GigaChat35OmniTokenLayout {
    private func appendPlaceholder(
        _ token: Int,
        counts: [Int],
        cursor: inout Int,
        name: String,
        to out: inout [Int]
    ) throws(BasaltError) {
        guard cursor < counts.count else {
            throw .invalidRequestStructure(details: "gigachat3_5_omni missing \(name) token count at placeholder \(cursor)")
        }
        let repeatCount = counts[cursor]
        cursor += 1
        guard repeatCount > 0 else {
            throw .invalidRequestStructure(details: "gigachat3_5_omni \(name) token count must be positive, got \(repeatCount)")
        }
        for _ in 0 ..< repeatCount {
            out.append(token)
        }
    }

    private func collectPositions(in tokens: [Int]) -> (
        image: [Int],
        video: [Int],
        audio: [Int],
        videoAudio: [Int]
    ) {
        var image: [Int] = []
        var video: [Int] = []
        var audio: [Int] = []
        var videoAudio: [Int] = []
        for (idx, token) in tokens.enumerated() {
            if token == configuration.imageTokenId { image.append(idx) }
            else if token == configuration.videoTokenId { video.append(idx) }
            else if token == configuration.audioTokenId { audio.append(idx) }
            else if token == configuration.videoAudioTokenId { videoAudio.append(idx) }
        }
        return (image, video, audio, videoAudio)
    }
}

package enum GigaChat35OmniKeyMap {
    private static let ignoredSubstrings = [
        "rotary_emb.inv_freq",
        "num_batches_tracked",
    ]
    private static let ignoredPrefixes = [
        "mtp.", "mtp_", "dflash.", "draft_model.",
        "language_model.mtp.", "language_model.mtp_",
    ]

    package static func isIgnoredRawKey(_ key: String) -> Bool {
        if ignoredSubstrings.contains(where: { key.contains($0) }) { return true }
        return ignoredPrefixes.contains(where: { key.hasPrefix($0) || key.contains(".\($0)") })
    }

    package static func canonicalize(_ rawKey: String, config: GigaChat35OmniConfiguration) -> String? {
        guard !isIgnoredRawKey(rawKey) else { return nil }
        if rawKey.hasPrefix("vision_tower.") || rawKey.hasPrefix("vision_model.") || rawKey.hasPrefix("vision_projector.") || rawKey.hasPrefix("mlp1.") {
            return canonicalizeVisionKey(rawKey)
        }
        if rawKey.hasPrefix("audio_tower.") || rawKey.hasPrefix("audio_encoder.") || rawKey.hasPrefix("audio_projector.") {
            return canonicalizeAudioKey(rawKey)
        }
        let textKey = canonicalizeTextKey(rawKey, textConfig: config.textConfig)
        guard !shouldDropTextKey(textKey, config: config) else { return nil }
        return textKey
    }

    private static func canonicalizeVisionKey(_ rawKey: String) -> String {
        var key = rawKey
            .replacingOccurrences(of: "vision_model.", with: "vision_tower.")
            .replacingOccurrences(of: "vision_projector.0.", with: "vision_tower.projector.norm.")
            .replacingOccurrences(of: "vision_projector.1.", with: "vision_tower.projector.fc1.")
            .replacingOccurrences(of: "vision_projector.3.", with: "vision_tower.projector.fc2.")
            .replacingOccurrences(of: "mlp1.0.", with: "vision_tower.projector.norm.")
            .replacingOccurrences(of: "mlp1.1.", with: "vision_tower.projector.fc1.")
            .replacingOccurrences(of: "mlp1.3.", with: "vision_tower.projector.fc2.")
        key = key.replacingOccurrences(of: "vision_tower.vision_tower.", with: "vision_tower.")
        return key
    }

    private static func canonicalizeAudioKey(_ rawKey: String) -> String {
        if rawKey.hasPrefix("audio_projector.") {
            return "audio_tower.projector." + rawKey.dropFirst("audio_projector.".count)
        }
        var key = rawKey
            .replacingOccurrences(of: "audio_encoder.", with: "audio_tower.")
            .replacingOccurrences(of: ".conv.batch_norm.", with: ".conv.norm.")
        let prefix = "audio_tower.pre_encode.conv."
        guard key.hasPrefix(prefix) else { return key }
        let rest = key.dropFirst(prefix.count)
        let parts = rest.split(separator: ".", maxSplits: 1)
        if parts.count == 2, let idx = Int(parts[0]), idx.isMultiple(of: 2) {
            key = "audio_tower.pre_encode.conv_layers.\(idx / 2).\(parts[1])"
        }
        return key
    }

    private static func canonicalizeTextKey(_ rawKey: String, textConfig: GigaChat35TextConfiguration) -> String {
        var key = rawKey
        if !(key.hasPrefix("language_model.model.") || key.hasPrefix("language_model.lm_head.")) {
            if key.hasPrefix("language_model.") {
                key = "language_model.model." + key.dropFirst("language_model.".count)
            } else if key.hasPrefix("model.") || key.hasPrefix("lm_head.") {
                key = "language_model." + key
            } else {
                key = "language_model.model." + key
            }
        }
        key = key.replacingOccurrences(of: "language_model.model.word_embeddings.", with: "language_model.model.embed_tokens.")
            .replacingOccurrences(of: ".mlp.shared_expert.", with: ".mlp.shared_experts.")
            .replacingOccurrences(of: ".mlp.gate.expert_bias", with: ".mlp.gate.e_score_correction_bias")
            .replacingOccurrences(of: ".mlp.expert_bias", with: ".mlp.gate.e_score_correction_bias")
            .replacingOccurrences(of: ".gate_up_lowrank.", with: ".gate_up_projection.")
            .replacingOccurrences(of: ".gate_down_lowrank.", with: ".gate_down_projection.")
        return routeAttentionPrefix(key, textConfig: textConfig)
    }

    private static func routeAttentionPrefix(_ key: String, textConfig: GigaChat35TextConfiguration) -> String {
        let parts = key.split(separator: ".", maxSplits: 5)
        guard parts.count >= 5, parts[0] == "language_model", parts[1] == "model", parts[2] == "layers",
              let layerIdx = Int(parts[3]) else {
            return key
        }
        var out = key
        if textConfig.layerKind(at: layerIdx) == .linearAttention {
            out = out.replacingOccurrences(of: ".self_attn.", with: ".linear_attn.")
                .replacingOccurrences(of: ".attention.", with: ".linear_attn.")
        } else {
            out = out.replacingOccurrences(of: ".attention.", with: ".self_attn.")
                .replacingOccurrences(of: ".self_attn.dense.", with: ".self_attn.o_proj.")
                .replacingOccurrences(of: ".self_attn.attn_gate.", with: ".self_attn.gate_proj.")
                .replacingOccurrences(of: ".self_attn.g_proj.", with: ".self_attn.gate_proj.")
        }
        return out
    }

    private static func shouldDropTextKey(_ key: String, config: GigaChat35OmniConfiguration) -> Bool {
        if config.tieWordEmbeddings && key.hasPrefix("language_model.lm_head.") { return true }
        if !config.textConfig.usesExpertBias && key.hasSuffix(".mlp.gate.e_score_correction_bias") { return true }
        let parts = key.split(separator: ".", maxSplits: 4)
        if parts.count >= 4, parts[0] == "language_model", parts[1] == "model", parts[2] == "layers",
           let layerIdx = Int(parts[3]), layerIdx >= config.textConfig.numHiddenLayers {
            return true
        }
        return false
    }
}
