import ArgumentParser
import BasaltCore
import Foundation

struct ModelsRubricCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "rubric",
        abstract: "Synthesize, recalibrate, validate, and score Auto-Rubric weighted criteria (#1177)",
        subcommands: [
            RubricGenerateSubcommand.self,
            RubricValidateSubcommand.self,
            RubricScoreSubcommand.self,
        ]
    )
}

struct RubricGenerateSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "generate",
        abstract: "Synthesize or recalibrate a declarative rubric JSON from preference pairs or failure traces"
    )

    @Option(name: .long, help: "Preference pairs JSONL (prompt, chosen, rejected)")
    var pairs: String?

    @Option(name: .long, help: "Optional evaluation failure traces JSONL (prompt, response, expectedAnswer, failureReason)")
    var failures: String?

    @Option(name: .long, help: "Existing rubric JSON to recalibrate when --recalibrate is set")
    var rubric: String?

    @Option(name: .long, help: "Output rubric JSON path")
    var out: String

    @Option(name: .long, help: "Rubric name (default auto-rubric)")
    var name: String = "auto-rubric"

    @Flag(name: .long, help: "Recalibrate criterion weights via ridge logistic margin optimization against --pairs")
    var recalibrate = false

    @Option(name: .long, help: "L2 ridge regularization strength for --recalibrate (default 0.05)")
    var regularization: Double = 0.05

    @Flag(name: .customLong("include-judge"), help: "Include a calibrated llm_judge criterion alongside deterministic criteria")
    var includeJudge = false

    @Flag(name: .long, help: "Print full JSON calibration report")
    var json = false

    func validate() throws {
        guard !out.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("--out must not be empty")
        }
        guard pairs != nil || failures != nil else {
            throw ValidationError("Provide --pairs <jsonl> and/or --failures <jsonl>")
        }
        if recalibrate, pairs == nil {
            throw ValidationError("--recalibrate requires --pairs <jsonl>")
        }
        guard regularization.isFinite, regularization >= 0 else {
            throw ValidationError("--regularization must be finite and >= 0")
        }
    }

    mutating func run() async throws {
        let loadedPairs = try pairs.map { try PreferencePairsLoader.load(from: $0) } ?? []
        let loadedFailures = try failures.map { try AutoRubricCore.loadFailureTraces(from: $0) } ?? []
        let existing: RubricDefinition = if let rubricPath = rubric {
            try RubricDefinition.load(from: rubricPath, prefix: "rubric")
        } else {
            try AutoRubricCore.synthesize(
                pairs: loadedPairs,
                failures: loadedFailures,
                name: name,
                includeJudgeFallback: includeJudge
            )
        }
        let report = try AutoRubricCore.generateReport(
            pairs: loadedPairs,
            failures: loadedFailures,
            existingRubric: existing,
            recalibrate: recalibrate,
            calibration: RubricCalibrationOptions(regularization: regularization),
            name: name
        )
        try report.rubric.save(to: out)
        if json {
            try printJSON(report)
            return
        }
        print("rubric saved: \(out) (\(report.rubric.criteria.count) criteria, pairs=\(report.pairCount), accuracy=\(String(format: "%.3f", report.accuracyBefore))->\(String(format: "%.3f", report.accuracyAfter)), margin=\(String(format: "%.4f", report.meanMarginBefore))->\(String(format: "%.4f", report.meanMarginAfter)))")
    }
}

struct RubricValidateSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "validate",
        abstract: "Validate a declarative rubric JSON schema and criterion parameters"
    )

    @Argument(help: "Path to rubric JSON file")
    var path: String

    @Flag(name: .long, help: "Print normalized rubric JSON")
    var json = false

    mutating func run() async throws {
        let rubric = try RubricDefinition.load(from: path, prefix: "rubric")
        if json {
            try printJSON(rubric)
            return
        }
        print("valid rubric '\(rubric.name)': \(rubric.criteria.count) criteria, totalWeight=\(String(format: "%.3f", rubric.totalWeight))")
    }
}

struct RubricScoreInputRow: Codable, Sendable {
    let prompt: String
    let response: String
    let answer: String?
    let metadata: [String: String]?
}

struct RubricScoreReportSummary: Codable, Sendable {
    let rubricName: String
    let count: Int
    let passRate: Double
    let meanScalar: Double
    let meanNormalized: Double
}

struct RubricScoreSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "score",
        abstract: "Score a JSONL file of (prompt, response) entries offline against a rubric JSON"
    )

    @Option(name: .long, help: "Rubric JSON path")
    var rubric: String

    @Option(name: .long, help: "Input JSONL file with {prompt, response, answer?, metadata?}")
    var input: String

    @Flag(name: .long, help: "Print JSON summary")
    var json = false

    mutating func run() async throws {
        let def = try RubricDefinition.load(from: rubric, prefix: "rubric")
        let url = URL(fileURLWithPath: (input as NSString).expandingTildeInPath)
        let text = try String(contentsOf: url, encoding: .utf8)
        let decoder = JSONDecoder()
        var rows: [RubricScoreInputRow] = []
        for (idx, line) in text.split(whereSeparator: \.isNewline).enumerated() {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            guard let row = try? decoder.decode(RubricScoreInputRow.self, from: Data(trimmed.utf8)) else {
                throw ValidationError("line \(idx + 1) of \(url.lastPathComponent) is not valid {prompt, response} JSON")
            }
            rows.append(row)
        }
        guard !rows.isEmpty else { throw ValidationError("input file \(url.path) has no rows") }
        let evaluator = RubricEvaluator(rubric: def)
        var results: [RubricEvaluationResult] = []
        results.reserveCapacity(rows.count)
        for row in rows {
            let task = RLVRTask(prompt: row.prompt, answer: row.answer ?? "", metadata: row.metadata ?? [:])
            results.append(await evaluator.evaluate(task: task, response: row.response))
        }
        let n = Double(results.count)
        let summary = RubricScoreReportSummary(
            rubricName: def.name,
            count: results.count,
            passRate: Double(results.filter(\.rlvrScore.passed).count) / n,
            meanScalar: results.reduce(0.0) { $0 + Double($1.rlvrScore.scalar) } / n,
            meanNormalized: results.reduce(0.0) { $0 + $1.normalizedScore } / n
        )
        if json {
            try printJSON(summary)
            return
        }
        print("rubric '\(summary.rubricName)': count=\(summary.count), passRate=\(String(format: "%.2f%%", summary.passRate * 100)), meanScalar=\(String(format: "%.4f", summary.meanScalar)), meanNormalized=\(String(format: "%.4f", summary.meanNormalized))")
    }
}
