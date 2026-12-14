import ArgumentParser
import BasaltCore
import Foundation

struct AuditVocabSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "audit-vocab",
        abstract: "Audit embedding and output-head rows for dead or weak vocabulary tokens without loading the model"
    )

    @Argument(help: "Local model directory path or cached Hugging Face repo ID")
    var model: String

    @Flag(name: .long, help: "Output report in machine-readable JSON format")
    var json: Bool = false

    @Flag(name: .long, help: "Scan the full vocabulary instead of only added_tokens from tokenizer.json")
    var all: Bool = false

    @Option(name: .customLong("norm-ratio"), help: "Dead threshold as a fraction of mean text row norm (default: 0.15)")
    var normRatio: Double = VocabAuditOptions.defaultNormRatio

    @Option(name: .customLong("dead-cos"), help: "Cosine similarity threshold above which rows are classified dead (default: 0.995)")
    var deadCos: Double = VocabAuditOptions.defaultDeadCos

    @Option(name: .customLong("weak-cos"), help: "Cosine similarity threshold above which non-dead rows are classified weak (default: 0.95)")
    var weakCos: Double = VocabAuditOptions.defaultWeakCos

    func validate() throws {
        do {
            try makeOptions().validate()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    mutating func run() async throws {
        let directory = try Self.resolveModelDirectory(model)
        let report: VocabAuditReport
        do {
            report = try VocabAuditCore.audit(directory: directory, options: makeOptions())
        } catch {
            printError(error.localizedDescription)
            throw ExitCode.failure
        }
        if json {
            try printJSON(report)
        } else {
            print(Self.formatReport(report, scanAll: all))
        }
    }

    func makeOptions() -> VocabAuditOptions {
        VocabAuditOptions(scanAll: all, normRatio: normRatio, deadCos: deadCos, weakCos: weakCos)
    }

    static func resolveModelDirectory(_ raw: String, root: URL = ModelCache.root) throws -> URL {
        let expanded = (raw as NSString).expandingTildeInPath
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: expanded, isDirectory: &isDir), isDir.boolValue {
            return URL(fileURLWithPath: expanded)
        }
        if let resolved = ModelCache.resolve(repoId: raw, root: root),
           FileManager.default.fileExists(atPath: resolved.path, isDirectory: &isDir),
           isDir.boolValue {
            return resolved
        }
        throw ValidationError("Could not find model directory or cached checkpoint for '\(raw)'.")
    }

    static func formatReport(_ report: VocabAuditReport, scanAll: Bool) -> String {
        var lines: [String] = []
        lines.append("")
        lines.append("Vocabulary Audit: \(bold(report.modelDir))")
        lines.append("  Shape:      \(report.vocabSize) x \(report.hiddenSize) (\(report.tied ? "tied" : "untied"))")
        lines.append("  DTypes:     embed=\(cyan(report.embedDType)) head=\(report.headDType.map(cyan) ?? dim("tied"))")
        lines.append("  Text norm:  mean=\(String(format: "%.4f", report.textNormMean))")
        lines.append("")
        lines.append(formatSummary("embed", report.embedSummary))
        if let head = report.headSummary {
            lines.append(formatSummary("head", head))
        }
        if report.embedSummary.scanned == 0 && !scanAll {
            lines.append("")
            lines.append(dim("  No added_tokens found in tokenizer.json; pass --all to scan the full vocabulary."))
            return lines.joined(separator: "\n")
        }
        if !report.findings.isEmpty {
            lines.append("")
            lines.append(contentsOf: formatFindings(report.findings))
        }
        return lines.joined(separator: "\n")
    }

    private static func formatSummary(_ label: String, _ summary: VocabTableSummary) -> String {
        let deadText = summary.dead > 0 ? red("\(summary.dead) dead") : green("0 dead")
        let weakText = summary.weak > 0 ? yellow("\(summary.weak) weak") : green("0 weak")
        let liveText = green("\(summary.live) live")
        let norms = String(format: "mu=%.4f med=%.4f", summary.textNormMean, summary.textNormMedian)
        return "  \(padded(label, 6)) \(summary.tensorName) [\(summary.dtype)]  scanned=\(summary.scanned) excluded=\(summary.excluded)  \(liveText)  \(weakText)  \(deadText)  (\(norms))"
    }

    private static func formatFindings(_ findings: [VocabRowFinding]) -> [String] {
        let displayLimit = 40
        var lines = [
            "  \(padded("TABLE", 6))  \(padded("ID", 8))  \(padded("STATUS", 6))  \(padded("REASON", 15))  \(padded("NORM", 8))  \(padded("COS", 7))  TOKEN",
            "  " + String(repeating: "-", count: 72),
        ]
        for item in findings.prefix(displayLimit) {
            let status = item.status == .dead ? red(padded("dead", 6)) : yellow(padded("weak", 6))
            let tokenText = item.token ?? dim("<id:\(item.tokenId)>")
            let normText = String(format: "%.4f", item.norm)
            let cosText = String(format: "%.4f", item.maxCos)
            lines.append("  \(padded(item.table.rawValue, 6))  \(padded("\(item.tokenId)", 8))  \(status)  \(padded(item.reason.rawValue, 15))  \(padded(normText, 8))  \(padded(cosText, 7))  \(tokenText)")
        }
        if findings.count > displayLimit {
            lines.append(dim("  ... \(findings.count - displayLimit) more finding(s); pass --json for full output."))
        }
        return lines
    }
}
