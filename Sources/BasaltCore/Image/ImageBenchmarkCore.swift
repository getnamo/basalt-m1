import Foundation

public struct ImageFixedPrompt: Sendable, Codable, Equatable {
    public let id: String
    public let prompt: String
    public let negativePrompt: String?
    public let width: Int
    public let height: Int
    public let steps: Int
    public let guidanceScale: Double
    public let seed: UInt64

    public var dimensions: ImageDimensions {
        ImageDimensions(width: width, height: height)
    }

    public init(
        id: String,
        prompt: String,
        dimensions: ImageDimensions = ImageDimensions(),
        steps: Int = 8,
        guidanceScale: Double = 2.0,
        seed: UInt64 = 42
    ) {
        self.id = id
        self.prompt = prompt
        self.negativePrompt = nil
        self.width = dimensions.width
        self.height = dimensions.height
        self.steps = steps
        self.guidanceScale = guidanceScale
        self.seed = seed
    }

    private struct SamplingSpec {
        let steps: Int
        let guidance: Double
        let seed: UInt64
    }

    public func withNegativePrompt(_ value: String?) -> ImageFixedPrompt {
        ImageFixedPrompt(
            id: id,
            prompt: prompt,
            negativePrompt: value,
            dimensions: dimensions,
            sampling: SamplingSpec(steps: steps, guidance: guidanceScale, seed: seed)
        )
    }

    public func withSeed(_ value: UInt64) -> ImageFixedPrompt {
        ImageFixedPrompt(
            id: id,
            prompt: prompt,
            negativePrompt: negativePrompt,
            dimensions: dimensions,
            sampling: SamplingSpec(steps: steps, guidance: guidanceScale, seed: value)
        )
    }

    private init(
        id: String,
        prompt: String,
        negativePrompt: String?,
        dimensions: ImageDimensions,
        sampling: SamplingSpec
    ) {
        self.id = id
        self.prompt = prompt
        self.negativePrompt = negativePrompt
        self.width = dimensions.width
        self.height = dimensions.height
        self.steps = sampling.steps
        self.guidanceScale = sampling.guidance
        self.seed = sampling.seed
    }

    public func withDimensions(width: Int, height: Int, steps: Int? = nil) -> ImageFixedPrompt {
        ImageFixedPrompt(
            id: id,
            prompt: prompt,
            negativePrompt: negativePrompt,
            dimensions: ImageDimensions(width: width, height: height),
            sampling: SamplingSpec(steps: steps ?? self.steps, guidance: guidanceScale, seed: seed)
        )
    }
}

public struct ImageFixedPromptSuite: Sendable, Codable, Equatable {
    public let suiteID: String
    public let modelFamily: String
    public let prompts: [ImageFixedPrompt]

    public init(suiteID: String, modelFamily: String, prompts: [ImageFixedPrompt]) {
        self.suiteID = suiteID
        self.modelFamily = modelFamily
        self.prompts = prompts
    }

    public static let zImageTurbo1024 = ImageFixedPromptSuite(
        suiteID: "z-image-turbo-1024-v1",
        modelFamily: "s3_dit",
        prompts: [
            ImageFixedPrompt(
                id: "z-basalt-aurora",
                prompt: "volcanic basalt ocean stacks under emerald aurora borealis at twilight",
                dimensions: ImageDimensions(width: 1_024, height: 1_024),
                steps: 8,
                guidanceScale: 2.0,
                seed: 42
            ),
            ImageFixedPrompt(
                id: "z-glacier-cathedral",
                prompt: "sunlit alpine glacier cathedral carved from translucent blue ice",
                dimensions: ImageDimensions(width: 1_024, height: 1_024),
                steps: 8,
                guidanceScale: 2.0,
                seed: 43
            ),
            ImageFixedPrompt(
                id: "z-crimson-lantern",
                prompt: "crimson paper lantern glowing in a misty bamboo forest at sunrise",
                dimensions: ImageDimensions(width: 1_024, height: 1_024),
                steps: 8,
                guidanceScale: 2.0,
                seed: 44
            ),
            ImageFixedPrompt(
                id: "z-marble-statue",
                prompt: "classical marble statue standing in a sunlit desert courtyard",
                dimensions: ImageDimensions(width: 1_024, height: 1_024),
                steps: 8,
                guidanceScale: 2.0,
                seed: 45
            ),
        ]
    )

    public static let flux1024 = ImageFixedPromptSuite(
        suiteID: "flux-1024-v1",
        modelFamily: "flux_klein",
        prompts: [
            ImageFixedPrompt(
                id: "flux-basalt-aurora",
                prompt: "volcanic basalt ocean stacks under emerald aurora borealis at twilight",
                dimensions: ImageDimensions(width: 1_024, height: 1_024),
                steps: 4,
                guidanceScale: 3.5,
                seed: 101
            ),
            ImageFixedPrompt(
                id: "flux-glacier-cathedral",
                prompt: "sunlit alpine glacier cathedral carved from translucent blue ice",
                dimensions: ImageDimensions(width: 1_024, height: 1_024),
                steps: 4,
                guidanceScale: 3.5,
                seed: 102
            ),
            ImageFixedPrompt(
                id: "flux-crimson-lantern",
                prompt: "crimson paper lantern glowing in a misty bamboo forest at sunrise",
                dimensions: ImageDimensions(width: 1_024, height: 1_024),
                steps: 4,
                guidanceScale: 3.5,
                seed: 103
            ),
            ImageFixedPrompt(
                id: "flux-marble-statue",
                prompt: "classical marble statue standing in a sunlit desert courtyard",
                dimensions: ImageDimensions(width: 1_024, height: 1_024),
                steps: 4,
                guidanceScale: 3.5,
                seed: 104
            ),
        ]
    )

    public static func canonical(for family: ImageArchitectureFamily) -> ImageFixedPromptSuite {
        switch family {
        case .fluxKlein, .flux3Klein, .fiboPerceiver:
            return flux1024
        default:
            return zImageTurbo1024
        }
    }

    public func scaled(width: Int, height: Int, steps: Int? = nil) -> ImageFixedPromptSuite {
        ImageFixedPromptSuite(
            suiteID: "\(suiteID)-\(width)x\(height)",
            modelFamily: modelFamily,
            prompts: prompts.map { $0.withDimensions(width: width, height: height, steps: steps) }
        )
    }
}

public struct CLIPAlignmentScore: Sendable, Codable, Equatable {
    public let promptID: String
    public let cosineSimilarity: Double
    public let textNorm: Double
    public let imageNorm: Double
    public let vectorDimension: Int
    public let passed: Bool

    public init(
        promptID: String,
        cosineSimilarity: Double,
        textNorm: Double,
        imageNorm: Double,
        vectorDimension: Int,
        passed: Bool
    ) {
        self.promptID = promptID
        self.cosineSimilarity = cosineSimilarity
        self.textNorm = textNorm
        self.imageNorm = imageNorm
        self.vectorDimension = vectorDimension
        self.passed = passed
    }
}

public struct ImageGateThresholds: Sendable, Codable, Equatable {
    public let minMeanCLIPScore: Double
    public let minPerPromptCLIPScore: Double
    public let maxSecondsPerImage: Double
    public let maxPeakMemoryMB: Double
    public let requireZeroRandomParameters: Bool
    public let requireTrajectoryDeterminism: Bool

    public init(
        minMeanCLIPScore: Double = 0.20,
        minPerPromptCLIPScore: Double = 0.10,
        maxSecondsPerImage: Double = 120.0,
        maxPeakMemoryMB: Double = 32_768.0,
        requireZeroRandomParameters: Bool = true,
        requireTrajectoryDeterminism: Bool = true
    ) {
        self.minMeanCLIPScore = minMeanCLIPScore
        self.minPerPromptCLIPScore = minPerPromptCLIPScore
        self.maxSecondsPerImage = maxSecondsPerImage
        self.maxPeakMemoryMB = maxPeakMemoryMB
        self.requireZeroRandomParameters = requireZeroRandomParameters
        self.requireTrajectoryDeterminism = requireTrajectoryDeterminism
    }
}

public struct Image1024BenchmarkResult: Sendable, Codable, Equatable {
    public struct PerformanceMetrics: Sendable, Codable, Equatable {
        public let width: Int
        public let height: Int
        public let steps: Int
        public let secondsPerImage: Double
        public let peakMemoryMB: Double

        public init(width: Int, height: Int, steps: Int, secondsPerImage: Double, peakMemoryMB: Double) {
            self.width = width
            self.height = height
            self.steps = steps
            self.secondsPerImage = secondsPerImage
            self.peakMemoryMB = peakMemoryMB
        }
    }

    public struct LoadAuditSummary: Sendable, Codable, Equatable {
        public let zeroRandomParameters: Bool
        public let loadedParameterCount: Int
        public let modelParameterCount: Int
        public let trajectoryDeterministic: Bool

        public init(
            zeroRandomParameters: Bool,
            loadedParameterCount: Int,
            modelParameterCount: Int,
            trajectoryDeterministic: Bool
        ) {
            self.zeroRandomParameters = zeroRandomParameters
            self.loadedParameterCount = loadedParameterCount
            self.modelParameterCount = modelParameterCount
            self.trajectoryDeterministic = trajectoryDeterministic
        }
    }

    public struct GateVerdict: Sendable, Codable, Equatable {
        public let passed: Bool
        public let failureReasons: [String]

        public init(passed: Bool, failureReasons: [String]) {
            self.passed = passed
            self.failureReasons = failureReasons
        }
    }

    public let modelIdentifier: String
    public let architectureFamily: String
    public let width: Int
    public let height: Int
    public let steps: Int
    public let secondsPerImage: Double
    public let peakMemoryMB: Double
    public let zeroRandomParameters: Bool
    public let loadedParameterCount: Int
    public let modelParameterCount: Int
    public let trajectoryDeterministic: Bool
    public let clipScore: Double
    public let promptScores: [CLIPAlignmentScore]
    public let gatePassed: Bool
    public let failureReasons: [String]

    public init(
        modelIdentifier: String,
        architectureFamily: String,
        performance: PerformanceMetrics,
        audit: LoadAuditSummary,
        promptScores: [CLIPAlignmentScore],
        thresholds: ImageGateThresholds
    ) {
        let verdict = ImageBenchmarkEvaluator.evaluateGate(
            performance: performance,
            audit: audit,
            promptScores: promptScores,
            thresholds: thresholds
        )
        self.modelIdentifier = modelIdentifier
        self.architectureFamily = architectureFamily
        self.width = performance.width
        self.height = performance.height
        self.steps = performance.steps
        self.secondsPerImage = performance.secondsPerImage
        self.peakMemoryMB = performance.peakMemoryMB
        self.zeroRandomParameters = audit.zeroRandomParameters
        self.loadedParameterCount = audit.loadedParameterCount
        self.modelParameterCount = audit.modelParameterCount
        self.trajectoryDeterministic = audit.trajectoryDeterministic
        self.clipScore = ImageBenchmarkEvaluator.meanCLIPScore(promptScores)
        self.promptScores = promptScores
        self.gatePassed = verdict.passed
        self.failureReasons = verdict.failureReasons
    }
}

public enum ImageBenchmarkEvaluator: Sendable {
    public static func l2Normalize(_ vector: [Float]) -> (normalized: [Double], norm: Double) {
        guard !vector.isEmpty else { return ([], 0.0) }
        var sumSq = 0.0
        var doubles: [Double] = []
        doubles.reserveCapacity(vector.count)
        for value in vector {
            let d = Double(value)
            guard d.isFinite else { return ([], 0.0) }
            sumSq += d * d
            doubles.append(d)
        }
        let norm = sumSq.squareRoot()
        guard norm > 1e-12 else { return ([], 0.0) }
        return (doubles.map { $0 / norm }, norm)
    }

    public static func cosineSimilarity(
        textFeatures: [Float],
        imageFeatures: [Float]
    ) -> (cosine: Double, textNorm: Double, imageNorm: Double) {
        guard !textFeatures.isEmpty, textFeatures.count == imageFeatures.count else {
            return (0.0, 0.0, 0.0)
        }
        let (normText, tNorm) = l2Normalize(textFeatures)
        let (normImage, iNorm) = l2Normalize(imageFeatures)
        guard !normText.isEmpty, normText.count == normImage.count else {
            return (0.0, tNorm, iNorm)
        }
        var dot = 0.0
        for idx in normText.indices {
            dot += normText[idx] * normImage[idx]
        }
        let clamped = min(1.0, max(-1.0, dot))
        return (clamped, tNorm, iNorm)
    }

    public static func scoreAlignment(
        promptID: String,
        textFeatures: [Float],
        imageFeatures: [Float],
        minThreshold: Double = 0.10
    ) -> CLIPAlignmentScore {
        let sim = cosineSimilarity(textFeatures: textFeatures, imageFeatures: imageFeatures)
        let validDim = textFeatures.count == imageFeatures.count ? textFeatures.count : 0
        let validNorms = validDim > 0 && sim.textNorm > 1e-12 && sim.imageNorm > 1e-12
        let passed = validNorms && sim.cosine.isFinite && sim.cosine >= minThreshold
        return CLIPAlignmentScore(
            promptID: promptID,
            cosineSimilarity: sim.cosine,
            textNorm: sim.textNorm,
            imageNorm: sim.imageNorm,
            vectorDimension: validDim,
            passed: passed
        )
    }

    public static func meanCLIPScore(_ scores: [CLIPAlignmentScore]) -> Double {
        guard !scores.isEmpty else { return 0.0 }
        let total = scores.reduce(0.0) { $0 + ($1.cosineSimilarity.isFinite ? $1.cosineSimilarity : 0.0) }
        return total / Double(scores.count)
    }

    public static func evaluateGate(
        performance: Image1024BenchmarkResult.PerformanceMetrics,
        audit: Image1024BenchmarkResult.LoadAuditSummary,
        promptScores: [CLIPAlignmentScore],
        thresholds: ImageGateThresholds
    ) -> Image1024BenchmarkResult.GateVerdict {
        var reasons: [String] = []
        if thresholds.requireZeroRandomParameters {
            let fullMatch = audit.zeroRandomParameters
                && audit.modelParameterCount > 0
                && audit.loadedParameterCount == audit.modelParameterCount
            if !fullMatch {
                reasons.append("non-zero random parameters (\(audit.loadedParameterCount)/\(audit.modelParameterCount))")
            }
        }
        if thresholds.requireTrajectoryDeterminism && !audit.trajectoryDeterministic {
            reasons.append("rectified-flow trajectory failed determinism check")
        }
        appendScoreAndPerfFailures(
            performance: performance,
            promptScores: promptScores,
            thresholds: thresholds,
            into: &reasons
        )
        return Image1024BenchmarkResult.GateVerdict(passed: reasons.isEmpty, failureReasons: reasons)
    }

    private static func appendScoreAndPerfFailures(
        performance: Image1024BenchmarkResult.PerformanceMetrics,
        promptScores: [CLIPAlignmentScore],
        thresholds: ImageGateThresholds,
        into reasons: inout [String]
    ) {
        if promptScores.isEmpty {
            reasons.append("no CLIP alignment scores evaluated")
        } else {
            let meanScore = meanCLIPScore(promptScores)
            if !meanScore.isFinite || meanScore < thresholds.minMeanCLIPScore {
                reasons.append(String(format: "mean CLIP score %.4f < %.4f", locale: Locale(identifier: "en_US_POSIX"), meanScore, thresholds.minMeanCLIPScore))
            }
            for score in promptScores where !score.passed || score.cosineSimilarity < thresholds.minPerPromptCLIPScore {
                reasons.append(String(format: "prompt '%@' CLIP score %.4f < %.4f", locale: Locale(identifier: "en_US_POSIX"), score.promptID, score.cosineSimilarity, thresholds.minPerPromptCLIPScore))
            }
        }
        if !performance.secondsPerImage.isFinite || performance.secondsPerImage <= 0 || performance.secondsPerImage > thresholds.maxSecondsPerImage {
            reasons.append(String(format: "seconds/image %.2f > %.2f", locale: Locale(identifier: "en_US_POSIX"), performance.secondsPerImage, thresholds.maxSecondsPerImage))
        }
        if !performance.peakMemoryMB.isFinite || performance.peakMemoryMB < 0 || performance.peakMemoryMB > thresholds.maxPeakMemoryMB {
            reasons.append(String(format: "peak memory %.1f MB > %.1f MB", locale: Locale(identifier: "en_US_POSIX"), performance.peakMemoryMB, thresholds.maxPeakMemoryMB))
        }
    }

    public static func projectImagePixelsToFeatureSpace(
        pixels: [Float],
        width: Int,
        height: Int,
        channels: Int,
        targetDim: Int
    ) -> [Float] {
        let dim = max(1, targetDim)
        guard width > 0, height > 0, channels >= 3, pixels.count >= width * height * channels else {
            return []
        }
        var projected = [Double](repeating: 0.0, count: dim)
        let totalPixels = width * height
        let strideStep = max(1, totalPixels / 512)
        var sampleIdx = 0
        var idx = 0
        while idx < totalPixels {
            let base = idx * channels
            let r = Double(pixels[base])
            let g = Double(pixels[base + 1])
            let b = Double(pixels[base + 2])
            if r.isFinite && g.isFinite && b.isFinite {
                let luma = (0.299 * r + 0.587 * g + 0.114 * b) - 0.5
                let rg = r - g
                let yb = 0.5 * (r + g) - b
                projected[(sampleIdx * 3) % dim] += luma
                projected[(sampleIdx * 3 + 1) % dim] += rg
                projected[(sampleIdx * 3 + 2) % dim] += yb
                sampleIdx += 1
            }
            idx += strideStep
        }
        var floatOut = projected.map { Float($0) }
        let (normalized, _) = l2Normalize(floatOut)
        if normalized.isEmpty {
            floatOut[0] = 1.0
            return floatOut
        }
        return normalized.map { Float($0) }
    }
}

public enum ImageBenchmarkReportRenderer: Sendable {
    private static let posix = Locale(identifier: "en_US_POSIX")

    public static func renderJSON(_ results: [Image1024BenchmarkResult]) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(results)
        return String(decoding: data, as: UTF8.self)
    }

    public static func renderJSON(_ result: Image1024BenchmarkResult) throws -> String {
        try renderJSON([result])
    }

    public static func renderMarkdown(_ result: Image1024BenchmarkResult) -> String {
        renderMarkdown([result])
    }

    public static func renderMarkdown(_ results: [Image1024BenchmarkResult]) -> String {
        var lines: [String] = [
            "### Image Generation 1024² & CLIP-Score Gate Report (#824)",
            "",
            "| Model | Family | Resolution | Steps | Sec/Image | Peak MB | Zero-Random Params | Deterministic | CLIP Score | Gate |",
            "|---|---|---|---:|---:|---:|---|---|---:|---|",
        ]
        for row in results {
            let zeroTag = row.zeroRandomParameters ? "\(row.loadedParameterCount)/\(row.modelParameterCount)" : "FAIL (\(row.loadedParameterCount)/\(row.modelParameterCount))"
            let detTag = row.trajectoryDeterministic ? "PASS" : "FAIL"
            let gateTag = row.gatePassed ? "PASS" : "FAIL"
            let line = String(
                format: "| `%@` | `%@` | %dx%d | %d | %.3f | %.1f | %@ | %@ | %.4f | %@ |",
                locale: posix,
                row.modelIdentifier,
                row.architectureFamily,
                row.width,
                row.height,
                row.steps,
                row.secondsPerImage,
                row.peakMemoryMB,
                zeroTag,
                detTag,
                row.clipScore,
                gateTag
            )
            lines.append(line)
        }
        appendDetails(for: results, into: &lines)
        return lines.joined(separator: "\n") + "\n"
    }

    private static func appendDetails(for results: [Image1024BenchmarkResult], into lines: inout [String]) {
        for row in results {
            lines.append("")
            lines.append("#### `\(row.modelIdentifier)`")
            if !row.promptScores.isEmpty {
                lines.append("| Prompt ID | CLIP Cosine | Text Norm | Image Norm | Dim | Status |")
                lines.append("|---|---:|---:|---:|---:|---|")
                for score in row.promptScores {
                    lines.append(String(
                        format: "| `%@` | %.4f | %.4f | %.4f | %d | %@ |",
                        locale: posix,
                        score.promptID,
                        score.cosineSimilarity,
                        score.textNorm,
                        score.imageNorm,
                        score.vectorDimension,
                        score.passed ? "PASS" : "FAIL"
                    ))
                }
            }
            if !row.failureReasons.isEmpty {
                lines.append("- Failure reasons: \(row.failureReasons.joined(separator: "; "))")
            }
        }
    }
}
