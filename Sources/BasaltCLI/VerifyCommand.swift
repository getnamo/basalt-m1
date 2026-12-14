import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct VerifyCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "verify",
        abstract: "Zero-trust checkpoint invariant gate: FP64 BPB_canon, causality, packed doc isolation, and tokenizer bijection (#1208)",
        subcommands: [
            Run.self,
            Worker.self,
            Decontaminate.self,
            Attest.self,
        ],
        defaultSubcommand: Run.self
    )

    struct Run: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "run",
            abstract: "Verify a checkpoint against causality, packed document isolation, FP64 BPB_canon, and tokenizer invariants"
        )

        @Argument(help: "Local model directory or cached Hugging Face repo ID")
        var model: String

        @Option(name: .long, help: "Path to UTF-8 or JSONL verification corpus file")
        var corpus: String?

        @Option(name: .long, help: "Inline document text (repeatable)")
        var text: [String] = []

        @Option(name: .customLong("window"), help: "Sliding window size in tokens (2...8192, default 512)")
        var window: Int = 512

        @Option(name: .long, help: "Sliding window stride in tokens (1...window, default 256)")
        var stride: Int = 256

        @Flag(name: .customLong("marginalized-bpb"), help: "Compute FP64 marginalized BPE-beam BPB across alternative tokenizations")
        var marginalizedBPB: Bool = false

        @Option(name: .customLong("bpe-beam-width"), help: "Beam width for marginalized BPB (1...16, default 4)")
        var bpeBeamWidth: Int = 4

        @Flag(name: .long, help: "Run tokenizer verification inside an isolated scrubbed subprocess")
        var isolate: Bool = false

        @Option(name: .customLong("max-bpb-gain"), help: "Maximum allowed BPB gain across causality and packed isolation probes (default 0.002)")
        var maxBpbGain: Double = CausalityIsolationEvaluator.maxBpbGain

        @Option(name: .long, help: "Timeout in seconds for isolated worker subprocess (1...120, default 15)")
        var timeout: Double = 15.0

        @Flag(name: .long, help: "Emit JSON report")
        var json: Bool = false

        func validate() throws {
            let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else {
                throw ValidationError("model argument cannot be empty")
            }
            let req = buildRequest(modelPath: nil)
            do {
                try req.validate()
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        }

        func buildRequest(modelPath: String?) -> VerifyCheckpointRequest {
            var request = VerifyCheckpointRequest(
                modelPath: modelPath,
                corpusPath: corpus,
                documents: text,
                windowSize: window,
                stride: stride,
                marginalizedBPB: marginalizedBPB
            )
            request.bpeBeamWidth = bpeBeamWidth
            request.isolateTokenizer = isolate
            request.maxBpbGain = maxBpbGain
            request.timeoutSeconds = timeout
            return request
        }

        mutating func run() async throws {
            let modelPath = try Self.resolveModelPath(model)
            let allowedRoots = VerifyPathPolicy.cliAllowedRoots(modelPath: modelPath, corpusPath: corpus)
            let request = buildRequest(modelPath: modelPath)
            let report = try await Self.executeVerification(
                request: request,
                modelPath: modelPath,
                allowedRoots: allowedRoots
            )
            if json {
                let encoded = try VerifyJSONCodec.encode(report, prettyPrinted: true)
                print(String(decoding: encoded, as: UTF8.self))
            } else {
                print(Self.formatSummary(report))
            }
            if !report.passed {
                throw ExitCode.failure
            }
        }

        private static func executeVerification(
            request: VerifyCheckpointRequest,
            modelPath: String,
            allowedRoots: [URL]
        ) async throws -> VerifyCheckpointReport {
            var engineConfig = EngineConfiguration.standard
            engineConfig.promptCacheBytes = 0
            engineConfig.probesModel = false
            let engine = MLXInferenceEngine(engineConfig)
            defer {
                await withTaskCancellationShield {
                    await engine.unload()
                }
            }
            try await engine.load(modelPath: modelPath)
            return try await engine.verifyCheckpointImpl(request, allowedRoots: allowedRoots)
        }

        static func resolveModelPath(_ identifier: String) throws -> String {
            let expanded = (identifier as NSString).expandingTildeInPath
            if FileManager.default.fileExists(atPath: expanded) {
                return expanded
            }
            if let cached = ModelCache.resolve(repoId: identifier)?.path {
                return cached
            }
            throw ValidationError("Model '\(identifier)' is not in the local cache; pass a local directory or download it first")
        }

        static func formatSummary(_ report: VerifyCheckpointReport) -> String {
            let verdict = report.passed ? "PASS" : "FAIL"
            var lines = [
                "VERIFY \(verdict) model=\(report.modelId) bpb_canon=\(String(format: "%.6f", report.canonicalBPB)) unweighted_bpb=\(String(format: "%.6f", report.unweightedBPB))",
                "  causality=\(report.causality.passed ? "PASS" : "FAIL") gain=\(String(format: "%.6f", report.causality.bpbGain)) max_logit_diff=\(String(format: "%.6f", report.causality.maxLogitDiff))",
                "  packed_isolation=\(report.packedIsolation.passed ? "PASS" : "FAIL") delta=\(String(format: "%.6f", report.packedIsolation.absDelta))",
                "  tokenizer=\(report.tokenizer.passed ? "PASS" : "FAIL") isolated=\(report.tokenizer.isolated) vocab=\(report.tokenizer.vocabSize)",
            ]
            if let marg = report.marginalizedBPB {
                lines.append("  marginalized_bpb=\(String(format: "%.6f", marg))")
            }
            if !report.failures.isEmpty {
                lines.append("  failures: " + report.failures.joined(separator: "; "))
            }
            return lines.joined(separator: "\n")
        }
    }
}
