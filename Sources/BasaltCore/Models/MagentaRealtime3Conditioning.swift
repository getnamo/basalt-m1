import Foundation

public enum MagentaRealtime3Role: String, CaseIterable, Sendable, Codable {
    case bass = "bass"
    case drums = "drums"
    case other = "other"
    case bassDrums = "bass+drums"
    case bassOther = "bass+other"
    case drumsOther = "drums+other"
    case bassDrumsOther = "bass+drums+other"

    public var rawCode: Int32 {
        switch self {
        case .bass: 0
        case .drums: 1
        case .other: 2
        case .bassDrums: 3
        case .bassOther: 4
        case .drumsOther: 5
        case .bassDrumsOther: 6
        }
    }
}

public struct MagentaRealtime3GuidanceConfig: Sendable, Equatable, Codable {
    public var styleGuidance: Float
    public var audioGuidance: Float
    public var roleGuidance: Float

    public static let recommended = MagentaRealtime3GuidanceConfig(
        styleGuidance: 1.4,
        audioGuidance: 0.6,
        roleGuidance: 3.6
    )

    public init(styleGuidance: Float = 1.4, audioGuidance: Float = 0.6, roleGuidance: Float = 3.6) {
        self.styleGuidance = styleGuidance
        self.audioGuidance = audioGuidance
        self.roleGuidance = roleGuidance
    }

    public func discretizedStyleToken(config: MagentaRealtime3Configuration) -> Int32 {
        Self.discretize(value: styleGuidance, minValue: -1.0, step: 0.2, codebookSize: config.cfgStyleCodebookSize, offset: config.numExtraTokens)
    }

    public func discretizedAudioToken(config: MagentaRealtime3Configuration) -> Int32 {
        Self.discretize(value: audioGuidance, minValue: 0.0, step: 0.1, codebookSize: config.cfgAudioCodebookSize, offset: config.numExtraTokens)
    }

    public func discretizedRoleToken(config: MagentaRealtime3Configuration) -> Int32 {
        Self.discretize(value: roleGuidance, minValue: -1.0, step: 0.2, codebookSize: config.cfgRoleCodebookSize, offset: config.numExtraTokens)
    }

    private static func discretize(value: Float, minValue: Float, step: Float, codebookSize: Int, offset: Int) -> Int32 {
        let clampedIndex = max(0, min(codebookSize - 1, Int(((value - minValue) / step).rounded())))
        return Int32(offset + clampedIndex)
    }
}

public struct MagentaRealtime3ConditioningFrame: Sendable, Equatable {
    public let styleTokens: [Int32]
    public let inputAudioTokens: [Int32]
    public let role: MagentaRealtime3Role?
    public let guidance: MagentaRealtime3GuidanceConfig

    public init(
        styleTokens: [Int32] = [],
        inputAudioTokens: [Int32] = [],
        role: MagentaRealtime3Role? = .other,
        guidance: MagentaRealtime3GuidanceConfig = .recommended
    ) {
        self.styleTokens = styleTokens
        self.inputAudioTokens = inputAudioTokens
        self.role = role
        self.guidance = guidance
    }

    public func encodedChannels(config: MagentaRealtime3Configuration) -> [Int32] {
        var out: [Int32] = []
        out.reserveCapacity(config.totalInputChannels)
        let maskToken = Int32(config.numExtraTokens)
        appendPadded(
            tokens: styleTokens,
            count: config.styleNumLevels,
            codebookSize: config.styleCodebookSize,
            offset: config.styleTokenOffset,
            maskToken: maskToken,
            into: &out
        )
        appendPadded(
            tokens: inputAudioTokens,
            count: config.inputAudioNumLevels,
            codebookSize: config.inputAudioCodebookSize,
            offset: config.inputAudioTokenOffset,
            maskToken: maskToken,
            into: &out
        )
        if let role {
            let clamped = max(0, min(Int32(config.roleCodebookSize - 1), role.rawCode))
            out.append(Int32(config.roleTokenOffset) + clamped)
        } else {
            out.append(maskToken)
        }
        out.append(guidance.discretizedStyleToken(config: config))
        out.append(guidance.discretizedAudioToken(config: config))
        out.append(guidance.discretizedRoleToken(config: config))
        return out
    }

    private func appendPadded(
        tokens: [Int32],
        count: Int,
        codebookSize: Int,
        offset: Int,
        maskToken: Int32,
        into out: inout [Int32]
    ) {
        for idx in 0 ..< count {
            if idx < tokens.count, tokens[idx] >= 0 {
                let clamped = min(Int32(codebookSize - 1), tokens[idx])
                out.append(Int32(offset) + clamped)
            } else {
                out.append(maskToken)
            }
        }
    }
}

public struct MagentaRealtime3AudioChunker: Sendable, Equatable {
    public let targetSampleRate: Int
    public let channels: Int
    public let frameSamples: Int
    private var pendingStereo: [Float] = []

    public init(config: MagentaRealtime3AudioConfig = MagentaRealtime3AudioConfig()) {
        self.targetSampleRate = min(
            max(AudioChunk.validSampleRateRange.lowerBound, config.sampleRate),
            AudioChunk.validSampleRateRange.upperBound
        )
        self.channels = config.channels == 1 ? 1 : 2
        self.frameSamples = max(1, config.frameSamples)
    }

    public mutating func push(samples: [Float], sourceRate: Int, interleavedChannels: Int = 1) throws(BasaltError) -> [[Float]] {
        guard !samples.isEmpty else { return [] }
        guard AudioChunk.validSampleRateRange.contains(sourceRate) else {
            throw .invalidRequestStructure(details: "audio sample rate \(sourceRate) outside valid range \(AudioChunk.validSampleRateRange)")
        }
        let ch = interleavedChannels == 2 ? 2 : 1
        let frameCount = samples.count / ch
        guard frameCount > 0, let projected = AudioChunk.projectedSampleCount(
            inputSamples: frameCount, sourceRate: sourceRate, targetRate: targetSampleRate
        ), projected <= AudioChunk.maxResampledSamples,
        (pendingStereo.count / channels) + projected <= AudioChunk.maxResampledSamples else {
            throw .invalidRequestStructure(details: "audio chunk exceeds maximum buffered sample limit")
        }
        let resampled = resampleInterleaved(samples: samples, sourceChannels: ch, frameCount: frameCount, sourceRate: sourceRate)
        pendingStereo.append(contentsOf: resampled)
        return drainCompleteFrames()
    }

    public mutating func flush() -> [Float]? {
        guard !pendingStereo.isEmpty else { return nil }
        let targetCount = frameSamples * channels
        let pad = max(0, targetCount - pendingStereo.count)
        let out = pendingStereo + Array(repeating: Float(0), count: pad)
        pendingStereo.removeAll(keepingCapacity: false)
        return out
    }

    private func resampleInterleaved(samples: [Float], sourceChannels: Int, frameCount: Int, sourceRate: Int) -> [Float] {
        var perChannel: [[Float]] = Array(repeating: [], count: sourceChannels)
        for c in 0 ..< sourceChannels {
            perChannel[c].reserveCapacity(frameCount)
        }
        for i in 0 ..< frameCount {
            for c in 0 ..< sourceChannels {
                let v = samples[i * sourceChannels + c]
                perChannel[c].append(v.isFinite ? max(-1, min(1, v)) : 0)
            }
        }
        let resampledChannels = perChannel.map { channel -> [Float] in
            sourceRate == targetSampleRate ? channel : AudioChunk(samples: channel, sampleRate: sourceRate).resampled(to: targetSampleRate).samples
        }
        let outFrames = resampledChannels[0].count
        var packed: [Float] = []
        packed.reserveCapacity(outFrames * channels)
        for i in 0 ..< outFrames {
            if channels == 1 {
                packed.append(resampledChannels[0][i])
            } else {
                let left = resampledChannels[0][i]
                let right = sourceChannels == 2 ? resampledChannels[1][i] : left
                packed.append(left)
                packed.append(right)
            }
        }
        return packed
    }

    private mutating func drainCompleteFrames() -> [[Float]] {
        let stride = frameSamples * channels
        var frames: [[Float]] = []
        var offset = 0
        while offset + stride <= pendingStereo.count {
            frames.append(Array(pendingStereo[offset ..< (offset + stride)]))
            offset += stride
        }
        if offset > 0 {
            pendingStereo.removeFirst(offset)
        }
        return frames
    }
}
