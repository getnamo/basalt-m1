import ArgumentParser
import BasaltCore
import Foundation

struct XrayFANOVACommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "fanova",
        abstract: "Generalized fANOVA (Sobol-Hoeffding, c-fANOVA, Stone-Hooker, Amari-ANOVA, DIP), suppressor correction (pureGAM/PatternGAM), and Rashomon sets"
    )

    @Option(name: .long, help: "Path to a JSON FANOVADispatchRequest file")
    var input: String?

    @Option(name: .long, help: "Inline JSON FANOVADispatchRequest payload")
    var request: String?

    @Option(name: .long, help: "Method: sobol_hoeffding, c_fanova, stone_hooker, amari_anova, dip, pure_gam, pattern_gam, or rashomon")
    var method: String?

    @Option(name: .customLong("max-order"), help: "Maximum interaction order (1..3)")
    var maxOrder: Int?

    @Option(name: .customLong("max-iterations"), help: "Maximum purification or IPF iterations")
    var maxIterations: Int?

    @Option(name: .long, help: "Convergence tolerance")
    var tolerance: Double?

    @Option(name: .long, help: "Ridge regularization strength")
    var ridge: Double?

    @Option(name: .customLong("suppressor-threshold"), help: "Unique R2 threshold for pureGAM suppressor removal")
    var suppressorThreshold: Double?

    @Option(name: .customLong("cluster-threshold"), help: "Correlation threshold for PatternGAM clusters")
    var clusterThreshold: Double?

    @Option(name: .customLong("rashomon-epsilon"), help: "Rashomon loss tolerance epsilon")
    var rashomonEpsilon: Double?

    @Option(name: .long, help: "Number of diverse Rashomon representatives")
    var representatives: Int?

    @Option(name: .long, help: "Deterministic PRNG seed")
    var seed: UInt64?

    @Flag(name: .long, help: "Emit JSON instead of a human-readable summary")
    var json: Bool = false

    func buildRequest() throws -> FANOVADispatchRequest {
        let data = try loadPayloadData()
        do {
            try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "fanova")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        var decoded: FANOVADispatchRequest
        do {
            decoded = try JSONDecoder().decode(FANOVADispatchRequest.self, from: data)
        } catch {
            throw ValidationError("Invalid fANOVA JSON payload: \(error.localizedDescription)")
        }
        try applyOverrides(&decoded)
        do {
            try decoded.validate()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        return decoded
    }

    mutating func run() async throws {
        let req = try buildRequest()
        let report = try GeneralizedFANOVA1198Core.analyze(req)
        let output = json ? try XrayFormatter.json(report) : XrayFANOVAFormatter1198.format(report)
        print(output)
    }

    private func loadPayloadData() throws -> Data {
        guard input == nil || request == nil else {
            throw ValidationError("Pass either --input or --request, not both")
        }
        if let input {
            return try RubricFileReader.readRegularFile(
                at: input, prefix: "xray fanova", maxBytes: FANOVALimits1198.maxPayloadBytes
            )
        }
        if let request {
            let data = Data(request.utf8)
            guard data.count <= FANOVALimits1198.maxPayloadBytes else {
                throw ValidationError("Inline --request exceeds \(FANOVALimits1198.maxPayloadBytes) byte limit")
            }
            return data
        }
        throw ValidationError("Provide --input <file> or --request <json>")
    }

    private func applyOverrides(_ req: inout FANOVADispatchRequest) throws {
        if let method {
            guard let parsed = FANOVAMethod(cliOrAPI: method) else {
                let allowed = FANOVAMethod.allCases.map(\.rawValue).joined(separator: ", ")
                throw ValidationError("Invalid --method '\(method)' (expected one of: \(allowed))")
            }
            req.method = parsed
        }
        if let maxOrder { req.maxOrder = maxOrder }
        if let maxIterations { req.maxIterations = maxIterations }
        if let tolerance { req.tolerance = tolerance }
        if let ridge { req.ridge = ridge }
        if let suppressorThreshold { req.suppressorThreshold = suppressorThreshold }
        if let clusterThreshold { req.clusterCorrelationThreshold = clusterThreshold }
        if let rashomonEpsilon { req.rashomonEpsilon = rashomonEpsilon }
        if let representatives { req.representativeCount = representatives }
        if let seed { req.seed = seed }
    }
}

enum XrayFANOVAFormatter1198 {
    static func format(_ report: FANOVAReport) -> String {
        var lines: [String] = []
        lines.append(String(
            format: "Generalized fANOVA [%@] totalVar=%.6f explained=%.6f residual=%.2e orthoViol=%.2e presErr=%.2e",
            report.method.rawValue, report.totalVariance, report.explainedVariance,
            report.varianceSumResidual, report.maxOrthogonalityViolation, report.predictionPreservationError
        ))
        if !report.sobolIndices.isEmpty {
            lines.append("  feature | first_order | total_order | interaction")
            for idx in report.sobolIndices {
                lines.append(String(format: "  %-7@ | %11.5f | %11.5f | %11.5f", idx.variableID, idx.firstOrder, idx.totalOrder, idx.interactionShare))
            }
        }
        if let sup = report.suppressor {
            lines.append("  suppressors=\(sup.suppressorIndices) naiveMSE=\(String(format: "%.5f", sup.naiveMSE)) purifiedMSE=\(String(format: "%.5f", sup.purifiedMSE))")
        }
        if let rash = report.rashomon {
            lines.append(String(
                format: "  rashomon reps=%d epsAbs=%.5f identifiability=%.2f diversity=%.4f",
                rash.representatives.count, rash.ellipsoid.epsilonAbsolute, rash.identifiabilityRatio, rash.diversityScore
            ))
        }
        return lines.joined(separator: "\n")
    }
}
