import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct QualitySubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "quality",
        abstract: "Score a pack against a stored BF16 reference: mean and p99 KL divergence, top-1 agreement and PPL ratio, teacher-forced through the engine (#958)"
    )

    @Argument(help: "Model repo id from the local cache, or a local model directory")
    var model: String

    @Option(name: .long, help: "Reference file, .jsonl or .jsonl.gz, one prompt per line with the reference model's top-k log-probs per continuation token; a <name>.meta.json beside it is read and its reference_sha256 checked")
    var reference: String

    @Option(name: .long, help: "Score only the first N prompts")
    var limit: Int?

    @Option(name: .long, help: "Also write the report as JSON to this path")
    var json: String?

    @Option(name: .customLong("kv-bits"), help: "Quantize the KV cache as serve does once a sequence passes \(KVCacheGeometry.defaultQuantizedKVStart) tokens: a uniform width (4, 8, …) or turbo3, turbo4, turbo8v4 (default: full precision)")
    var kvBits: KVBitsSetting?

    @Flag(name: .customLong("allow-tokenizer-mismatch"), help: "Score even when the pack's tokenizer file differs from the reference's and the reference prompt tokens do not round-trip through it")
    var allowTokenizerMismatch = false

    @Flag(name: .customLong("patch-kv"), help: "Enable analytical PatchKV compensation when scoring quantized KV caches")
    var patchKV = false

    @Option(name: .customLong("patch-kv-lambda"), help: "Ridge lambda for PatchKV in (0, 100]")
    var patchKVLambda: Float = PatchKVConfig.defaultRidgeLambda

    @Option(name: .customLong("patch-kv-rank"), help: "Low-rank cap (1...512) for analytical PatchKV patches")
    var patchKVRank: Int?

    @Option(name: .long, help: "Optional adapter directory to load and activate during quality scoring")
    var adapter: String?

    @Option(name: .long, help: "Optional declarative rubric JSON file for offline compliance reporting alongside KL/PPL (#1177)")
    var rubric: String?

    @Flag(name: .customLong("allow-code-sandbox"), help: "Allow executing pinned container sandboxes for .code rubric criteria")
    var allowCodeSandbox = false

    @Option(name: .customLong("sandbox-image"), help: "Default pinned @sha256: container image for .code rubric criteria")
    var sandboxImage: String?

    static func precision(_ setting: KVBitsSetting) -> KVPrecision? {
        setting.fixedPrecision.flatMap { $0.isUniformAffine || $0.turbo ? $0 : nil }
    }

    func validate() throws {
        if let limit, limit < 1 { throw ValidationError("--limit takes a positive number of prompts") }
        if let kvBits, Self.precision(kvBits) == nil {
            throw ValidationError("--kv-bits for quality takes a uniform width or turbo3, turbo4, turbo8v4; auto, zoned, KVarN and GaugeRoPE caches are not scored")
        }
        if patchKV {
            do {
                try PatchKVConfig(ridgeLambda: patchKVLambda, patchRank: patchKVRank).validate(prefix: "quality")
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        }
        try validateRubricFlags()
    }

    private func validateRubricFlags() throws {
        if let sandboxImage {
            do {
                _ = try CodeSandboxRLVRVerifier.validateImage(sandboxImage)
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        }
        guard let rubric else { return }
        let def: RubricDefinition
        do {
            def = try RubricDefinition.load(from: rubric, prefix: "quality")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        guard def.containsCodeCriterion else { return }
        guard allowCodeSandbox else {
            throw ValidationError("--rubric contains a code criterion; pass --allow-code-sandbox to enable container execution")
        }
        for criterion in def.criteria {
            guard case .code(let image, _, _) = criterion.spec else { continue }
            guard image != nil || sandboxImage != nil else {
                throw ValidationError("--rubric code criterion '\(criterion.id)' requires a pinned image or --sandbox-image")
            }
        }
    }

    mutating func run() async throws {
        let expanded = (model as NSString).expandingTildeInPath
        guard let modelPath = FileManager.default.fileExists(atPath: expanded) ? expanded : ModelCache.resolve(repoId: model)?.path else {
            throw ValidationError("Model '\(model)' is not in the local cache; run `basalt models download \(model)` first")
        }
        let url = URL(fileURLWithPath: (reference as NSString).expandingTildeInPath)
        let rows = try QualityReference.rows(at: url, limit: limit)
        let meta = try QualityReference.meta(beside: url)
        let precision = kvBits.flatMap(Self.precision)
        var configuration = EngineConfiguration.standard
        configuration.promptCacheBytes = 0
        configuration.kvPrecision = precision
        if patchKV {
            configuration.peftKVCoDesign = PEFTKVCoDesignConfig(
                patchKV: PatchKVConfig(ridgeLambda: patchKVLambda, patchRank: patchKVRank))
        }
        let engine = MLXInferenceEngine(configuration)
        try await engine.load(modelPath: modelPath)
        if let adapter {
            let expandedAdapter = (adapter as NSString).expandingTildeInPath
            let adapterURL = URL(fileURLWithPath: expandedAdapter)
            try await engine.loadAdapters(["quality": adapterURL])
            try await engine.useAdapter("quality")
        }
        let check = try await tokenizerCheck(rows, modelPath: modelPath, engine: engine)
        print("reference: \(rows[0].model)@\(rows[0].revision), \(rows.count) prompts; tokenizer: \(check); KV: \(precision?.description ?? "full precision")")
        let started = Date()
        var scorer = QualityScorer()
        for (index, row) in rows.enumerated() {
            try scorer.add(row, try await engine.qualityPositions(row))
            print("[\(index + 1)/\(rows.count)] \(row.id): \(row.continuationTokens.count) positions")
        }
        var report = QualityReport(
            pack: model, reference: rows[0], meta: meta, kvBits: precision?.description, tokenizerCheck: check, scorer: scorer)
        if let rubric {
            let rubricDef = try RubricDefinition.load(from: rubric, prefix: "quality")
            report.rubricCompliance = try await engine.evaluateRubric(
                rubricDef,
                rows: rows,
                allowCodeSandbox: allowCodeSandbox,
                sandboxImage: sandboxImage
            )
        }
        report.seconds = Date().timeIntervalSince(started)
        print(report.table)
        if let compliance = report.rubricCompliance {
            print("\n" + compliance.table)
        }
        if let json { try Self.write(report, to: json) }
    }

    func tokenizerCheck(_ rows: [QualityReferenceRow], modelPath: String, engine: MLXInferenceEngine) async throws -> String {
        let expected = rows[0].tokenizerSha
        if QualityReference.tokenizerSha(modelDirectory: URL(fileURLWithPath: modelPath)) == expected { return "sha256 match" }
        let sample = Array(rows.prefix(3).map(\.promptTokens))
        if try await engine.tokenizerRoundTrips(sample) { return "tokenizer file differs; prompt tokens of \(sample.count) prompts round-trip" }
        guard allowTokenizerMismatch else {
            throw ValidationError("The pack's tokenizer differs from the reference's (sha256 \(expected)) and the reference prompt tokens do not round-trip through it; --allow-tokenizer-mismatch scores anyway")
        }
        return "mismatch allowed"
    }

    static func write(_ report: QualityReport, to path: String) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        try encoder.encode(report).write(to: URL(fileURLWithPath: (path as NSString).expandingTildeInPath), options: .atomic)
    }
}
