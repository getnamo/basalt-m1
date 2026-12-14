import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

enum QualityReferenceOutputFormat: String, Sendable, CaseIterable, ExpressibleByArgument {
    case binary
    case json

    var coreFormat: QuantQualityReferenceFormat {
        switch self {
        case .binary: .binary
        case .json: .json
        }
    }
}

enum QualityOutputFormat: String, Sendable, CaseIterable, ExpressibleByArgument {
    case markdown
    case json
    case table
}

struct QualityCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "quality",
        abstract: "Capture BF16 top-k log-prob references and score quantized packs by KLD, top-1 agreement, and PPL ratio (#958)",
        subcommands: [
            QualityReferenceCommand.self,
            QualityScoreCommand.self,
        ]
    )
}

struct QualityReferenceCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "reference",
        abstract: "Capture top-k log-probabilities per position from a reference model into a compact .bqrf or .json file"
    )

    @Argument(help: "Reference model repo id from the local cache or local model directory")
    var model: String

    @Option(name: .long, help: "Output reference artifact path (.bqrf binary by default, or .json)")
    var output: String

    @Option(name: .long, help: "Versioned prompt set JSON path (defaults to benchmarks/quality/prompts.v1.json)")
    var prompts: String?

    @Option(name: .customLong("top-k"), help: "Number of top log-probabilities stored per position (1...256, default 32)")
    var topK: Int = 32

    @Option(name: .customLong("max-tokens"), help: "Greedy continuation tokens captured per prompt (1...1024, default 32)")
    var maxTokens: Int = 32

    @Option(name: .long, help: "Capture only the first N prompts")
    var limit: Int?

    @Option(name: .long, help: "Explicit revision string stored in the reference header")
    var revision: String?

    @Flag(name: .customLong("no-bos"), help: "Disable explicit BOS prepending during prompt tokenization")
    var noBOS: Bool = false

    @Option(name: .customLong("chunk-size"), help: "Teacher-forced chunk size in tokens (1...4096, default 256)")
    var chunkSize: Int = 256

    @Option(name: .long, help: "Explicit output format (binary or json; defaults from file extension)")
    var format: QualityReferenceOutputFormat?

    func validate() throws {
        guard !output.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("--output must not be empty")
        }
        if let prompts, prompts.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw ValidationError("--prompts must not be empty")
        }
        guard (1 ... 256).contains(topK) else {
            throw ValidationError("--top-k must be in 1...256")
        }
        guard (1 ... 1024).contains(maxTokens) else {
            throw ValidationError("--max-tokens must be in 1...1024")
        }
        guard (1 ... 4096).contains(chunkSize) else {
            throw ValidationError("--chunk-size must be in 1...4096")
        }
        if let limit, limit < 1 {
            throw ValidationError("--limit must be at least 1")
        }
    }

    mutating func run() async throws {
        let modelPath = try QualityCommandHelpers.resolveModelPath(model)
        let promptURL = try resolvePromptSetURL()
        let promptSet = try QuantQualityPromptSet.load(from: promptURL)
        let modelDir = URL(fileURLWithPath: modelPath)
        let tokenizerSHA = QualityReference.tokenizerSha(modelDirectory: modelDir) ?? "unknown"
        let resolvedRevision = revision ?? QualityCommandHelpers.inferRevision(modelPath: modelPath)
        var config = QuantQualityCaptureConfig(
            modelID: model,
            revision: resolvedRevision,
            tokenizerSHA256: tokenizerSHA,
            topK: topK,
            continuationTokens: maxTokens,
            prependBOS: !noBOS
        )
        config.chunkSize = chunkSize
        config.limit = limit
        var engineConfig = EngineConfiguration.standard
        engineConfig.promptCacheBytes = 0
        let engine = MLXInferenceEngine(engineConfig)
        try await engine.load(modelPath: modelPath)
        let artifact = try await engine.captureQualityReference(promptSet: promptSet, config: config)
        let outputURL = URL(fileURLWithPath: (output as NSString).expandingTildeInPath)
        try QuantQualityReferenceCodec.save(artifact, to: outputURL, format: format?.coreFormat)
        let totalPositions = artifact.samples.reduce(0) { $0 + $1.continuationTokens.count }
        print(
            "captured reference: \(artifact.header.modelID)@\(artifact.header.revision) | "
                + "prompts=\(artifact.samples.count) positions=\(totalPositions) top_k=\(artifact.header.topK) "
                + "prompt_set_sha256=\(artifact.header.promptSetSHA256.prefix(12)) -> \(outputURL.path)"
        )
    }

    private func resolvePromptSetURL() throws -> URL {
        if let prompts {
            return URL(fileURLWithPath: (prompts as NSString).expandingTildeInPath)
        }
        guard let url = QuantQualityPromptSet.defaultURL() else {
            throw ValidationError("Default prompt set benchmarks/quality/prompts.v1.json not found; pass --prompts <path>")
        }
        return url
    }
}

struct QualityScoreCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "score",
        abstract: "Score a quantized model pack against a stored BF16 reference with serving KV format flags"
    )

    @Argument(help: "Quantized model pack repo id from the local cache or local model directory")
    var pack: String

    @Option(name: .long, help: "Stored reference file (.bqrf, .json, .jsonl, or .jsonl.gz)")
    var reference: String

    @Option(name: .customLong("kv-bits"), help: "Serving KV cache precision: uniform width (2, 3, 4, 5, 6, 8) or turbo3, turbo4, turbo8v4")
    var kvBits: KVBitsSetting?

    @Option(name: .customLong("kv-scheme"), help: "Explicit KV quantization scheme (affine, turbo3, turbo4, turbo8v4)")
    var kvScheme: String?

    @Option(name: .customLong("quantized-kv-start"), help: "Token offset where KV quantization begins (default \(KVCacheGeometry.defaultQuantizedKVStart))")
    var quantizedKVStart: Int = KVCacheGeometry.defaultQuantizedKVStart

    @Option(name: .long, help: "Score only the first N prompts from the reference")
    var limit: Int?

    @Option(name: .customLong("chunk-size"), help: "Teacher-forced chunk size in tokens (1...4096, default 256)")
    var chunkSize: Int = 256

    @Option(name: .long, help: "Output format printed to stdout (markdown, json, or table)")
    var format: QualityOutputFormat = .markdown

    @Option(name: .long, help: "Optional path to write the full JSON report (0600 permissions)")
    var json: String?

    @Flag(name: .customLong("allow-tokenizer-mismatch"), help: "Score even if the pack tokenizer differs from the reference")
    var allowTokenizerMismatch: Bool = false

    static let supportedKVSchemes: Set<String> = ["affine", "turbo3", "turbo4", "turbo8v4"]

    func resolvedKVOptions() throws -> QuantQualityScoreKVOptions {
        guard quantizedKVStart >= 0 else {
            throw ValidationError("--quantized-kv-start must be non-negative")
        }
        var precision: KVPrecision? = nil
        if let kvBits {
            guard let fixed = kvBits.fixedPrecision, fixed.isUniformAffine || fixed.turbo else {
                throw ValidationError("--kv-bits for quality score takes a uniform width or turbo3, turbo4, turbo8v4")
            }
            precision = fixed
        }
        let normalizedScheme = kvScheme?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if let scheme = normalizedScheme {
            guard Self.supportedKVSchemes.contains(scheme) else {
                throw ValidationError("--kv-scheme must be one of: affine, turbo3, turbo4, turbo8v4")
            }
            try validateSchemeCompatibility(scheme: scheme, precision: &precision)
        }
        return QuantQualityScoreKVOptions(
            precision: precision,
            schemeOverride: normalizedScheme,
            quantizedKVStart: quantizedKVStart
        )
    }

    private func validateSchemeCompatibility(scheme: String, precision: inout KVPrecision?) throws {
        if scheme == "affine" {
            guard let current = precision, current.isUniformAffine else {
                throw ValidationError("--kv-scheme affine requires a uniform --kv-bits width (for example --kv-bits 4)")
            }
            return
        }
        guard let schemePrecision = KVPrecision(argument: scheme) else {
            throw ValidationError("unsupported --kv-scheme '\(scheme)'")
        }
        if let current = precision, current != schemePrecision {
            throw ValidationError("--kv-bits \(current) conflicts with --kv-scheme \(scheme)")
        }
        precision = schemePrecision
    }

    func validate() throws {
        guard !reference.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("--reference must not be empty")
        }
        if let json, json.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw ValidationError("--json must not be empty")
        }
        if let limit, limit < 1 {
            throw ValidationError("--limit must be at least 1")
        }
        guard (1 ... 4096).contains(chunkSize) else {
            throw ValidationError("--chunk-size must be in 1...4096")
        }
        _ = try resolvedKVOptions()
    }

    mutating func run() async throws {
        let kvOptions = try resolvedKVOptions()
        let modelPath = try QualityCommandHelpers.resolveModelPath(pack)
        let refURL = URL(fileURLWithPath: (reference as NSString).expandingTildeInPath)
        let artifact = try QuantQualityReferenceCodec.load(from: refURL)
        var engineConfig = EngineConfiguration.standard
        engineConfig.promptCacheBytes = 0
        engineConfig.kvPrecision = kvOptions.precision
        engineConfig.quantizedKVStart = kvOptions.quantizedKVStart
        let engine = MLXInferenceEngine(engineConfig)
        try await engine.load(modelPath: modelPath)
        let scoreConfig = QuantQualityScoreConfig(
            packID: pack,
            modelDirectory: URL(fileURLWithPath: modelPath),
            kv: kvOptions,
            chunkSize: chunkSize,
            limit: limit,
            allowTokenizerMismatch: allowTokenizerMismatch
        )
        let report = try await engine.scoreQualityReference(artifact, config: scoreConfig)
        switch format {
        case .markdown:
            print(report.markdownTable())
        case .table:
            print(report.alignedTable())
        case .json:
            print(String(decoding: try report.jsonData(), as: UTF8.self))
        }
        if let jsonPath = json {
            let jsonURL = URL(fileURLWithPath: (jsonPath as NSString).expandingTildeInPath)
            try QuantQualityReferenceIO.writeOwnerOnly(try report.jsonData(), to: jsonURL)
        }
    }
}

enum QualityCommandHelpers {
    static func resolveModelPath(_ identifier: String) throws -> String {
        let expanded = (identifier as NSString).expandingTildeInPath
        if FileManager.default.fileExists(atPath: expanded) {
            return expanded
        }
        if let cached = ModelCache.resolve(repoId: identifier)?.path {
            return cached
        }
        throw ValidationError("Model '\(identifier)' is not in the local cache; run `basalt models download \(identifier)` first")
    }

    static func inferRevision(modelPath: String) -> String {
        let url = URL(fileURLWithPath: modelPath).standardizedFileURL
        let parent = url.deletingLastPathComponent().lastPathComponent
        if parent == "snapshots", !url.lastPathComponent.isEmpty {
            return url.lastPathComponent
        }
        return "local"
    }
}
