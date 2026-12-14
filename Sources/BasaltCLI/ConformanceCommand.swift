import ArgumentParser
import BasaltCore
import BasaltInference
import Darwin
import Foundation

public enum ConformanceCLIOutputFormat: String, Sendable, CaseIterable, ExpressibleByArgument {
    case json
    case markdown
    case both

    public var coreFormat: ConformanceOutputFormat {
        switch self {
        case .json: .json
        case .markdown: .markdown
        case .both: .both
        }
    }
}

public struct ConformanceCommand: AsyncParsableCommand {
    public init() {}

    public static let configuration = CommandConfiguration(
        commandName: "conformance",
        abstract: "Automated Day-0 CI and public conformance suite (#1227)",
        subcommands: [Run.self],
        defaultSubcommand: Run.self
    )

    public struct Run: AsyncParsableCommand {
        public init() {}

        public static let configuration = CommandConfiguration(
            commandName: "run",
            abstract: "Verify a .bslt artifact against alignment, signature, lockfile, #1208 invariants, accuracy, and KV stability"
        )

        @Argument(help: "Path to RFC-001 .bslt artifact or directory containing model.bslt")
        public var artifact: String

        @Option(name: .long, help: "Optional reference model directory or cached Hugging Face repo ID")
        public var reference: String?

        @Option(name: .long, help: "Optional path to basalt.lock.json")
        public var lock: String?

        @Option(name: .customLong("out-dir"), help: "Directory to write conformance-scorecard.json and conformance-scorecard.md")
        public var outDir: String?

        @Option(name: .long, help: "Output format: json, markdown, or both (default: both)")
        public var format: ConformanceCLIOutputFormat = .both

        @Flag(name: .customLong("require-signature"), help: "Require an Ed25519 signature trailer on the .bslt artifact")
        public var requireSignature: Bool = false

        @Option(name: .customLong("min-sqnr"), help: "Minimum allowed SQNR in dB (default: 20.0)")
        public var minSqnr: Double = 20.0

        @Option(name: .customLong("max-kl"), help: "Maximum allowed KL divergence (default: 0.15)")
        public var maxKl: Double = 0.15

        @Option(name: .customLong("max-logit-delta"), help: "Maximum allowed |delta| in logits (default: 2.5)")
        public var maxLogitDelta: Double = 2.5

        public mutating func validate() throws {
            try Self.validatePathArg(artifact, flag: "<artifact.bslt>")
            if let lock { try Self.validatePathArg(lock, flag: "--lock") }
            if let outDir { try Self.validatePathArg(outDir, flag: "--out-dir") }
            if let reference {
                let trimmed = reference.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty, !trimmed.contains("\0") else {
                    throw ValidationError("--reference must be non-empty")
                }
            }
            guard minSqnr.isFinite else { throw ValidationError("--min-sqnr must be finite") }
            guard maxKl.isFinite, maxKl >= 0 else { throw ValidationError("--max-kl must be finite and >= 0") }
            guard maxLogitDelta.isFinite, maxLogitDelta >= 0 else { throw ValidationError("--max-logit-delta must be finite and >= 0") }
        }

        public mutating func run() async throws {
            let options = buildOptions()
            let report = await ConformanceRunner.run(options: options)
            if let outDir {
                try Self.writeScorecards(report: report, outDir: outDir, format: format.coreFormat)
            }
            print(try Self.formatOutput(report: report, format: format.coreFormat))
            if !report.passed {
                throw ExitCode(report.exitCode.rawValue)
            }
        }

        public func buildOptions() -> ConformanceRunOptions {
            let artifactURL = Self.resolveArtifactURL(artifact)
            let lockURL = lock.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
            let thresholds = ConformanceThresholds(
                minSqnrDb: minSqnr,
                maxKlDivergence: maxKl,
                maxAbsLogitDelta: maxLogitDelta,
                requireSignature: requireSignature
            )
            return ConformanceRunOptions(
                artifactURL: artifactURL,
                referenceModel: reference,
                lockfileURL: lockURL,
                thresholds: thresholds
            )
        }

        static func resolveArtifactURL(_ raw: String) -> URL {
            let expanded = (raw as NSString).expandingTildeInPath
            let url = URL(fileURLWithPath: expanded)
            var isDir: ObjCBool = false
            if FileManager.default.fileExists(atPath: expanded, isDirectory: &isDir), isDir.boolValue {
                return url.appending(component: "model.bslt")
            }
            return url
        }

        static func formatOutput(report: ConformanceReport, format: ConformanceOutputFormat) throws -> String {
            switch format {
            case .json:
                return try report.canonicalJSONString()
            case .markdown:
                return report.renderMarkdown()
            case .both:
                return report.renderMarkdown() + "\n" + (try report.canonicalJSONString())
            }
        }

        static func writeScorecards(report: ConformanceReport, outDir: String, format: ConformanceOutputFormat) throws {
            let expanded = (outDir as NSString).expandingTildeInPath
            let dirURL = URL(fileURLWithPath: expanded)
            try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
            var st = Darwin.stat()
            guard Darwin.lstat(dirURL.path, &st) == 0, (st.st_mode & S_IFMT) == S_IFDIR else {
                throw ValidationError("--out-dir '\(outDir)' must be a regular directory, not a symlink")
            }
            if format == .json || format == .both {
                let jsonURL = dirURL.appending(component: "conformance-scorecard.json")
                try writeRegularAtomic(data: try report.canonicalJSONData(), to: jsonURL)
            }
            if format == .markdown || format == .both {
                let mdURL = dirURL.appending(component: "conformance-scorecard.md")
                try writeRegularAtomic(data: Data(report.renderMarkdown().utf8), to: mdURL)
            }
        }

        private static func writeRegularAtomic(data: Data, to url: URL) throws {
            var st = Darwin.stat()
            if Darwin.lstat(url.path, &st) == 0, (st.st_mode & S_IFMT) == S_IFLNK {
                throw ValidationError("Refusing to write to symlink '\(url.path)'")
            }
            try data.write(to: url, options: .atomic)
        }

        private static func validatePathArg(_ raw: String, flag: String) throws {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, !trimmed.contains("\0") else {
                throw ValidationError("\(flag) must be a non-empty path")
            }
            if trimmed.split(separator: "/", omittingEmptySubsequences: false).contains("..") {
                throw ValidationError("\(flag) cannot contain '..' path traversal")
            }
        }
    }
}
