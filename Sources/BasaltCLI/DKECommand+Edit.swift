import ArgumentParser
import BasaltCore
import BasaltDKECore
import BasaltInference
import Foundation

extension DKECommand {
    public struct Edit: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "edit",
            abstract: "Compile and append a single fact edit or tombstone rule into a CoW .bwse overlay"
        )

        @Option(name: .long, help: "Local model directory or cached Hugging Face repo ID")
        public var model: String

        @Option(name: .long, help: "Path to .dke-calib artifact")
        public var calib: String

        @Option(name: .long, help: "Output/existing .bwse overlay file")
        public var overlay: String

        @Option(name: .long, help: "Subject trigger alias (repeatable)")
        public var subject: [String] = []

        @Option(name: .long, help: "Calibration prompt for residual key extraction (repeatable)")
        public var prompt: [String] = []

        @Option(name: .long, help: "Replacement target text")
        public var target: String = ""

        @Option(name: .long, help: "Target boundary policy: auto-space | exact | leading-space")
        public var boundary: String = "auto-space"

        @Option(name: .customLong("hard-negative"), help: "Same-subject negative prompt for margin calibration (repeatable)")
        public var hardNegative: [String] = []

        @Option(name: .long, help: "Overlay precedence tier: base | tenant | session")
        public var precedence: String = "base"

        @Flag(name: .long, help: "Emit a tombstone rule that suppresses prior rule(s)")
        public var tombstone: Bool = false

        @Option(name: .long, help: "Optional UUID of prior rule superseded by this edit")
        public var replaces: String?

        @Option(name: .long, help: "Optional explicit rule UUID")
        public var id: String?

        @Flag(name: .long, help: "Emit JSON summary")
        public var json: Bool = false

        public init() {}

        public mutating func validate() throws {
            guard !model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--model must not be empty")
            }
            guard !calib.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--calib must not be empty")
            }
            guard !overlay.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--overlay must not be empty")
            }
            if !tombstone {
                guard !subject.isEmpty else { throw ValidationError("at least one --subject alias is required") }
                guard !prompt.isEmpty else { throw ValidationError("at least one --prompt is required") }
                guard !target.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                    throw ValidationError("--target must not be empty unless --tombstone is set")
                }
            } else if replaces == nil && id == nil {
                throw ValidationError("--tombstone requires --replaces <uuid> or --id <uuid>")
            }
            _ = try Self.parseBoundary(boundary)
            _ = try Self.parsePrecedence(precedence)
            if let replaces, UUID(uuidString: replaces) == nil {
                throw ValidationError("--replaces must be a valid UUID")
            }
            if let id, UUID(uuidString: id) == nil {
                throw ValidationError("--id must be a valid UUID")
            }
        }

        public mutating func run() async throws {
            let modelPath = try XrayCommand.resolveModelPath(model)
            let calibURL = URL(fileURLWithPath: (calib as NSString).expandingTildeInPath)
            let overlayURL = URL(fileURLWithPath: (overlay as NSString).expandingTildeInPath)
            let parsedPrecedence = try Self.parsePrecedence(precedence)
            let rule = FactEditRule(
                metadata: FactRuleMetadata(
                    id: id.flatMap(UUID.init(uuidString:)) ?? UUID(),
                    replacesRuleID: replaces.flatMap(UUID.init(uuidString:)),
                    tombstone: tombstone),
                subjectAliases: subject.isEmpty ? ["_tombstone"] : subject,
                calibrationPrompts: prompt.isEmpty ? ["_tombstone"] : prompt,
                hardNegativePrompts: hardNegative,
                target: FactRuleTarget(
                    text: tombstone ? "" : target,
                    boundaryPolicy: try Self.parseBoundary(boundary),
                    mode: tombstone ? .suppress : .override))

            let engine = MLXInferenceEngine(.standard)
            defer {
                await withTaskCancellationShield { await engine.unload() }
            }
            try await engine.load(modelPath: modelPath)
            let (artifact, latencyMs) = try await engine.applyDKEEdit(
                rule: rule,
                overlayURL: overlayURL,
                calibrationURL: calibURL,
                defaultPrecedence: parsedPrecedence)
            if json {
                let summary = EditOutput(
                    overlayPath: overlayURL.path,
                    overlayFP: artifact.overlayFP,
                    ruleID: rule.id.uuidString,
                    ruleCount: artifact.rules.count,
                    tombstone: rule.tombstone,
                    latencyMs: latencyMs)
                print(try DKECommand.encodePrettyJSON(summary))
            } else {
                print("bwse: \(overlayURL.path) fp=\(artifact.overlayFP.prefix(12)) rules=\(artifact.rules.count) compile_ms=\(String(format: "%.2f", latencyMs))")
            }
        }

        private static func parseBoundary(_ raw: String) throws -> TargetBoundaryPolicy {
            switch raw {
            case "auto-space", "autoSpace", "auto_space": return .autoSpace
            case "exact": return .exact
            case "leading-space", "leadingSpace", "leading_space": return .leadingSpace
            default: throw ValidationError("--boundary must be auto-space, exact, or leading-space")
            }
        }

        private static func parsePrecedence(_ raw: String) throws -> OverlayPrecedence {
            switch raw {
            case "base": return .base
            case "tenant": return .tenant
            case "session": return .session
            default: throw ValidationError("--precedence must be base, tenant, or session")
            }
        }
    }
}

extension DKECommand {
    public struct Recompile: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "recompile",
            abstract: "Recompile a portable .bwse rule overlay against a target model quantization and calibration"
        )

        @Option(name: .long, help: "Local model directory or cached Hugging Face repo ID")
        public var model: String

        @Option(name: .long, help: "Target .dke-calib artifact")
        public var calib: String

        @Option(name: .customLong("in"), help: "Input .bwse overlay file")
        public var input: String

        @Option(name: .long, help: "Output .bwse overlay file (defaults to --in)")
        public var out: String?

        @Flag(name: .long, help: "Recompute keys/thresholds even if cache key matches")
        public var force: Bool = false

        @Flag(name: .long, help: "Emit JSON compilation report")
        public var json: Bool = false

        public init() {}

        public mutating func validate() throws {
            guard !model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--model must not be empty")
            }
            guard !calib.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--calib must not be empty")
            }
            guard !input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--in must not be empty")
            }
        }

        public mutating func run() async throws {
            let modelPath = try XrayCommand.resolveModelPath(model)
            let calibURL = URL(fileURLWithPath: (calib as NSString).expandingTildeInPath)
            let inURL = URL(fileURLWithPath: (input as NSString).expandingTildeInPath)
            let outURL = URL(fileURLWithPath: ((out ?? input) as NSString).expandingTildeInPath)
            let engine = MLXInferenceEngine(.standard)
            defer {
                await withTaskCancellationShield { await engine.unload() }
            }
            try await engine.load(modelPath: modelPath)
            let report = try await engine.recompileDKEOverlay(
                from: inURL,
                to: outURL,
                calibrationURL: calibURL,
                forceRecompile: force)
            if json {
                print(try DKECommand.encodePrettyJSON(report))
            } else {
                print("bwse-recompile: \(outURL.path) cache_hit=\(report.cacheHit) rules=\(report.ruleCount) active=\(report.activeRuleCount) elapsed_s=\(String(format: "%.3f", report.elapsedSeconds))")
            }
        }
    }
}

extension DKECommand {
    public struct Bench: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "bench",
            abstract: "Run WikiBigEdit / Same-Subject Locality benchmark against Baseline, ConditionalEdit, and ModelSurgery"
        )

        @Option(name: .long, help: "Local model directory or cached Hugging Face repo ID")
        public var model: String

        @Option(name: .long, help: "Path to .dke-calib artifact")
        public var calib: String

        @Option(name: .long, help: "Optional benchmark suite JSON or WikiBigEdit JSON/JSONL file")
        public var suite: String?

        @Option(name: .long, help: "Synthetic smoke fact count when --suite is omitted (default: 2)")
        public var count: Int = 2

        @Option(name: .customLong("max-tokens"), help: "Override generated tokens per prompt")
        public var maxTokens: Int?

        @Flag(name: .customLong("strict-gate"), help: "Exit with failure if any Gate C threshold fails")
        public var strictGate: Bool = false

        @Flag(name: .long, help: "Emit full JSON comparison report")
        public var json: Bool = false

        public init() {}

        public mutating func validate() throws {
            guard !model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--model must not be empty")
            }
            guard !calib.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--calib must not be empty")
            }
            guard count >= 1 else {
                throw ValidationError("--count must be at least 1")
            }
        }

        public mutating func run() async throws {
            let modelPath = try XrayCommand.resolveModelPath(model)
            let calibURL = URL(fileURLWithPath: (calib as NSString).expandingTildeInPath)
            var loadedSuite: DKELocalitySuite
            if let suitePath = suite {
                let url = URL(fileURLWithPath: (suitePath as NSString).expandingTildeInPath)
                loadedSuite = try DKELocalitySuite.load(from: url)
            } else {
                loadedSuite = DKELocalitySuite.defaultSmokeSuite(editCount: count)
            }
            if let maxTokens {
                loadedSuite.maxGenerateTokens = max(1, maxTokens)
            }
            let engine = MLXInferenceEngine(.standard)
            defer {
                await withTaskCancellationShield { await engine.unload() }
            }
            try await engine.load(modelPath: modelPath)
            let report = try await engine.runDKELocalityBench(calibrationURL: calibURL, suite: loadedSuite)
            if json {
                print(try DKECommand.encodePrettyJSON(report))
            } else {
                print(Self.formatSummary(report))
            }
            if strictGate && !report.gateFailures.isEmpty {
                throw ExitCode.failure
            }
        }

        private static func formatSummary(_ report: DKEComparisonBenchReport) -> String {
            var rows = [
                "dke-bench: model_fp=\(report.modelFingerprint) disjoint_heldout=\(report.heldOutSHA256VerifiedDisjoint)",
                formatRow(report.baseline),
                formatRow(report.dke),
            ]
            if let cond = report.conditionalEdit { rows.append(formatRow(cond)) }
            if let surg = report.modelSurgery { rows.append(formatRow(surg)) }
            if !report.gateFailures.isEmpty {
                rows.append("gate_failures: \(report.gateFailures.joined(separator: "; "))")
            }
            return rows.joined(separator: "\n")
        }

        private static func formatRow(_ m: DKEMethodMetrics) -> String {
            String(
                format: "%@: T1=%.3f para=%.3f unrel=%.3f same_subj=%.3f ppl_delta=%.4f loop=%.3f tok/s=%.1f pass=%@",
                m.method.rawValue,
                m.t1Accuracy,
                m.paraphraseAccuracy,
                m.unrelatedRetention,
                m.sameSubjectNegativeRetention,
                m.heldOutPerplexityDeltaRatio,
                m.loopingRate,
                m.throughputTokPerSec,
                m.passedGateC ? "PASS" : "FAIL")
        }
    }

    private struct EditOutput: Codable {
        let overlayPath: String
        let overlayFP: String
        let ruleID: String
        let ruleCount: Int
        let tombstone: Bool
        let latencyMs: Double
    }

    static func encodePrettyJSON<T: Encodable>(_ value: T) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(value)
        return String(decoding: data, as: UTF8.self)
    }
}
