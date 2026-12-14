import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct XraySurvivalCommand1202: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "survival",
        abstract: "Run SurvNAM, CoxNAM, NATM, GATSM, OrdShap, SurvFD, or SurvSHAP-IQ explanations"
    )

    @Option(name: .long, help: "Path to a CSV or JSON survival/time-series dataset")
    var data: String

    @Option(name: .long, help: "Method: survnam, coxnam, natm, gatsm, ordshap, survfd, or survshap-iq")
    var method: String = SurvivalExplainMethod1202.survnam.rawValue

    @Option(name: .customLong("target-index"), help: "Target record index to explain locally")
    var targetIndex: Int = 0

    @Option(name: .long, help: "Maximum interaction order (1..3) for survshap-iq")
    var order: Int = 2

    @Option(name: .long, help: "Coalition or permutation evaluation budget")
    var budget: Int = 128

    @Option(name: .long, help: "Deterministic PRNG seed")
    var seed: UInt64 = 42

    @Option(name: .long, help: "Training epochs for neural additive models")
    var epochs: Int = 80

    @Option(name: .long, help: "Learning rate for neural additive models")
    var lr: Double = 0.05

    @Flag(name: .long, help: "Emit JSON instead of a human-readable summary")
    var json: Bool = false

    func buildRequest() throws -> SurvivalExplainRequest1202 {
        guard let parsedMethod = SurvivalExplainMethod1202(flexibleRawValue: method) else {
            throw ValidationError("Invalid --method '\(method)'")
        }
        let raw = try RubricFileReader.readRegularFile(
            at: data,
            prefix: "xray survival",
            maxBytes: SurvivalExplainLimits1202.maxFileBytes
        )
        let ext = URL(fileURLWithPath: data).pathExtension
        var request = try SurvivalDataParser1202.parse(
            data: raw,
            methodOverride: parsedMethod,
            fileExtension: ext.isEmpty ? nil : ext
        )
        request.targetIndex = targetIndex
        request.order = order
        request.budget = budget
        request.seed = seed
        request.trainConfig.epochs = epochs
        request.trainConfig.learningRate = lr
        request.trainConfig.seed = seed
        try request.validate()
        return request
    }

    mutating func run() async throws {
        let request = try buildRequest()
        let report = try SurvivalAdditive1202Engine.run(request)
        let output = json ? try XrayFormatter.json(report) : XraySurvivalFormatter1202.format(report)
        print(output)
    }
}

enum XraySurvivalFormatter1202 {
    static func format(_ report: SurvivalExplainReport1202) -> String {
        var lines: [String] = []
        lines.append("Survival & Temporal Explanation (method=\(report.method.rawValue), records=\(report.recordCount), features=\(report.featureCount))")
        if let cIndex = report.cIndex {
            lines.append(String(format: "  c_index=%.4f  predicted_score=%.4f", cIndex, report.predictedScore))
        } else {
            lines.append(String(format: "  predicted_score=%.4f", report.predictedScore))
        }
        appendShapes(report.additiveShapes, to: &lines)
        appendOrdShap(report, to: &lines)
        appendSurvFD(report.survFD, to: &lines)
        return lines.joined(separator: "\n")
    }

    private static func appendShapes(_ shapes: [AdditiveShapeSummary1202], to lines: inout [String]) {
        guard !shapes.isEmpty else { return }
        lines.append("  feature |    contrib |   mean_abs | gate")
        for item in shapes {
            let gateStr = item.gateWeight.map { String(format: "%.3f", $0) } ?? "-"
            lines.append(String(
                format: "  %@ | %10.4f | %10.4f | %@",
                item.featureLabel, item.contribution, item.meanAbsContribution, gateStr
            ))
        }
    }

    private static func appendOrdShap(_ report: SurvivalExplainReport1202, to lines: inout [String]) {
        guard !report.ordShap.isEmpty else { return }
        let eff = report.ordShapEfficiencyError.map { String(format: "%.2e", $0) } ?? "-"
        let sens = report.ordShapLagSensitivity.map { String(format: "%.4f", $0) } ?? "-"
        lines.append("  ordshap: efficiency_err=\(eff) lag_sensitivity=\(sens)")
        for entry in report.ordShap {
            lines.append(String(
                format: "    %@ | vi=%.4f pi=%.4f slope=%.4f",
                entry.label, entry.valueImportance, entry.positionImportance, entry.positionSlope
            ))
        }
    }

    private static func appendSurvFD(_ components: [SurvFDComponent1202], to lines: inout [String]) {
        guard !components.isEmpty else { return }
        lines.append("  survfd: subset | e_const | e_dyn | e_total | dyn_share")
        for item in components.prefix(16) {
            lines.append(String(
                format: "    %@ | %.4f | %.4f | %.4f | %.2f%%",
                item.label, item.timeInvariantEnergy, item.timeVaryingEnergy,
                item.totalEnergy, item.timeVaryingShare * 100.0
            ))
        }
    }
}
