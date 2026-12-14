import ArgumentParser
import BasaltCore
import Foundation

struct XrayCausalCommand1199: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "causal-explain",
        abstract: "Formal computational explainability (CSR/MSR/MCR/CC) and exact SCM do-Shapley",
        subcommands: [Verify.self, CausalSHAP.self],
        defaultSubcommand: Verify.self
    )

    struct Verify: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "verify",
            abstract: "Compute exact CSR, MSR, MCR, CXp, CC, or full hitting-set enumeration"
        )

        @Option(name: .long, help: "Path to ExplainVerifyRequest1199 JSON file")
        var spec: String?

        @Option(name: .long, help: "Path to RubricDefinition JSON file (converted to additive linear model)")
        var rubric: String?

        @Option(name: .long, help: "Query: csr, msr, mcr, cxp, cc, or enumerate_all")
        var query: String = ExplainabilityQuery1199.msr.rawValue

        @Option(name: .long, help: "Comma-separated feature values overriding instance")
        var instance: String?

        @Option(name: .long, help: "Comma-separated fixed feature indices for csr/cc")
        var fixed: String?

        @Option(name: .customLong("max-explanations"), help: "Maximum AXp+CXp explanations for enumerate_all")
        var maxExplanations: Int = 64

        @Flag(name: .long, help: "Emit JSON output")
        var json: Bool = false

        func buildRequest() throws -> ExplainVerifyRequest1199 {
            guard let parsedQuery = ExplainabilityQuery1199(rawValue: query) else {
                throw ValidationError("Invalid --query '\(query)'; expected csr, msr, mcr, cxp, cc, or enumerate_all")
            }
            if spec != nil && rubric != nil { throw ValidationError("Specify either --spec or --rubric, not both") }
            var req: ExplainVerifyRequest1199
            if let specPath = spec {
                let data = try RubricFileReader.readRegularFile(at: specPath, prefix: "explain_verify", maxBytes: CircuitValidationLimits.maxPayloadBytes)
                try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "explain_verify")
                req = try JSONDecoder().decode(ExplainVerifyRequest1199.self, from: data)
                req.query = parsedQuery
            } else if let rubricPath = rubric {
                let data = try RubricFileReader.readRegularFile(at: rubricPath, prefix: "explain_verify", maxBytes: CircuitValidationLimits.maxPayloadBytes)
                try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "explain_verify")
                let rubricDef = try RubricDefinition.decodeAndValidate(from: data, prefix: "explain_verify")
                let (predictor, domains) = try ComputationalExplainability1199.fromRubric(rubricDef)
                let vals = try XrayCausalFormatter1199.parseDoubles(instance) ?? Array(repeating: 1.0, count: domains.count)
                req = ExplainVerifyRequest1199(predictor: predictor, domains: domains, instance: vals, query: parsedQuery)
            } else {
                throw ValidationError("Pass either --spec <json> or --rubric <json>")
            }
            if let vals = try XrayCausalFormatter1199.parseDoubles(instance) { req.instance = vals }
            if let fixedList = try XrayCausalFormatter1199.parseInts(fixed) { req.fixedFeatures = fixedList }
            req.maxExplanations = maxExplanations
            try ComputationalExplainability1199.validate(req)
            return req
        }

        mutating func run() async throws {
            let req = try buildRequest()
            let report = try ComputationalExplainability1199.evaluate(req)
            print(json ? try XrayFormatter.json(report) : XrayCausalFormatter1199.formatVerify(report))
        }
    }

    struct CausalSHAP: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "causal-shap",
            abstract: "Compute exact Pearl do-Shapley over a DirectedAcyclicSCM via irreducible sets"
        )

        @Option(name: .long, help: "Path to CausalDoShapleyRequest1199 or DirectedAcyclicSCM JSON file")
        var scm: String

        @Option(name: .long, help: "Comma-separated intervention values for SCM features")
        var instance: String?

        @Flag(name: .customLong("compare-observational"), help: "Also compute observational conditional SHAP for comparison")
        var compareObservational: Bool = false

        @Option(name: .customLong("max-irreducible"), help: "Maximum irreducible coalitions to enumerate")
        var maxIrreducible: Int = 65_536

        @Flag(name: .long, help: "Emit JSON output")
        var json: Bool = false

        func buildRequest() throws -> CausalDoShapleyRequest1199 {
            let data = try RubricFileReader.readRegularFile(at: scm, prefix: "causal_shap", maxBytes: CircuitValidationLimits.maxPayloadBytes)
            try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "causal_shap")
            let decoder = JSONDecoder()
            var req: CausalDoShapleyRequest1199
            if let full = try? decoder.decode(CausalDoShapleyRequest1199.self, from: data) {
                req = full
            } else {
                let dag = try decoder.decode(DirectedAcyclicSCM.self, from: data)
                guard let vals = try XrayCausalFormatter1199.parseDoubles(instance) else {
                    throw ValidationError("--instance is required when --scm contains a DirectedAcyclicSCM without instance")
                }
                req = CausalDoShapleyRequest1199(scm: dag, instance: vals)
            }
            if let vals = try XrayCausalFormatter1199.parseDoubles(instance) { req.instance = vals }
            if compareObservational { req.includeObservationalComparison = true }
            req.maxIrreducibleSets = maxIrreducible
            try req.scm.validate()
            return req
        }

        mutating func run() async throws {
            let req = try buildRequest()
            let report = try CausalDoShapley1199.evaluate(req)
            print(json ? try XrayFormatter.json(report) : XrayCausalFormatter1199.formatCausalSHAP(report))
        }
    }
}

enum XrayCausalFormatter1199 {
    static func parseDoubles(_ raw: String?) throws -> [Double]? {
        guard let raw, !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
        var out: [Double] = []
        for token in raw.split(separator: ",") {
            let trimmed = token.trimmingCharacters(in: .whitespaces)
            guard let val = Double(trimmed), val.isFinite else { throw ValidationError("Invalid finite float '\(trimmed)'") }
            out.append(val)
        }
        return out
    }

    static func parseInts(_ raw: String?) throws -> [Int]? {
        guard let raw, !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
        var out: [Int] = []
        for token in raw.split(separator: ",") {
            let trimmed = token.trimmingCharacters(in: .whitespaces)
            guard let val = Int(trimmed), val >= 0 else { throw ValidationError("Invalid non-negative index '\(trimmed)'") }
            out.append(val)
        }
        return out
    }

    static func formatVerify(_ r: ExplainVerifyReport1199) -> String {
        var lines = ["Explain Verify (\(r.query.rawValue)) verdict=\(r.predictedVerdict) score=\(String(format: "%.6f", r.instanceScore)) solver=\(r.solverComplexityClass)"]
        if let csr = r.csr { lines.append("  csr: fixed=\(csr.fixedFeatures) sufficient=\(csr.isSufficient) worst=\(String(format: "%.6f", csr.worstCaseAdversarialScore))") }
        if let msr = r.msr { lines.append("  msr: \(msr)") }
        if let mcr = r.mcr { lines.append("  mcr: \(mcr)") }
        if let cc = r.cc { lines.append("  cc : \(Int(cc.matchingCompletions))/\(Int(cc.totalCompletions)) (\(String(format: "%.4f", cc.completionFraction))) [\(cc.solverMode)]") }
        if let axps = r.allAXps, let cxps = r.allCXps {
            lines.append("  axps(\(axps.count))=\(axps) cxps(\(cxps.count))=\(cxps) duality=\(r.hittingSetDualityVerified ?? false)")
        }
        return lines.joined(separator: "\n")
    }

    static func formatCausalSHAP(_ r: CausalDoShapleyReport1199) -> String {
        var lines = [
            "Causal do-Shapley (baseline=\(String(format: "%.6f", r.baselineExpectation)), intervened=\(String(format: "%.6f", r.intervenedExpectation)), err=\(String(format: "%.2e", r.efficiencyError)))",
            "  irreducible_sets=\(r.irreducibleSetCount)/\(Int(r.totalCoalitionCount))"
        ]
        for (idx, id) in r.featureIDs.enumerated() {
            let obs = r.observationalShapleyValues.map { String(format: " obs=%.6f", $0[idx]) } ?? ""
            lines.append("  \(id): do_phi=\(String(format: "%.6f", r.doShapleyValues[idx]))\(obs)")
        }
        return lines.joined(separator: "\n")
    }
}
