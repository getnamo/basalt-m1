import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct ModelsCircuitSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "circuit",
        abstract: "Exact (Causal) Probabilistic Circuit inference and Additive EBM KL mode decomposition (#1181)",
        subcommands: [
            CircuitEvalSubcommand.self,
            CircuitMarginalSubcommand.self,
            CircuitInterveneSubcommand.self,
            CircuitKLDecompSubcommand.self,
        ]
    )
}

enum CircuitCLIHelper {
    static func loadCircuit(from path: String) throws(BasaltError) -> ValidatedProbabilisticCircuit {
        let data = try RubricFileReader.readRegularFile(
            at: path,
            prefix: "circuit",
            maxBytes: CircuitValidationLimits.maxPayloadBytes
        )
        return try ProbabilisticCircuitSpec.decodeAndValidate(from: data)
    }

    static func parseAssignmentMap(
        _ raw: String?,
        label: String
    ) throws(BasaltError) -> [CircuitVariableID: CircuitValue] {
        guard let raw else { return [:] }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [:] }
        let data: Data
        if trimmed.hasPrefix("@") {
            let filePath = String(trimmed.dropFirst())
            data = try RubricFileReader.readRegularFile(
                at: filePath,
                prefix: label,
                maxBytes: CircuitValidationLimits.maxPayloadBytes
            )
        } else {
            data = Data(trimmed.utf8)
        }
        try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: label)
        do {
            return try JSONDecoder().decode([CircuitVariableID: CircuitValue].self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "\(label): invalid assignment map JSON: \(error.localizedDescription)")
        }
    }

    static func encodeJSON<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan"
        )
        return try encoder.encode(value)
    }

    static func printJSON<T: Encodable>(_ value: T) throws {
        print(String(decoding: try encodeJSON(value), as: UTF8.self))
    }
}

struct CircuitEvalSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "eval",
        abstract: "Evaluate exact log-likelihood or MPE over a Probabilistic Circuit JSON file"
    )

    @Option(name: .long, help: "Path to ProbabilisticCircuitSpec JSON file")
    var circuit: String

    @Option(name: .long, help: "Evidence JSON map (inline JSON or @path)")
    var evidence: String?

    @Flag(name: .long, help: "Compute Most Probable Explanation (MPE) instead of log-likelihood")
    var mpe = false

    @Flag(name: .long, help: "Evaluate via batched MLX float32 stock-op circuit engine")
    var mlx = false

    @Flag(name: .long, help: "Emit JSON output")
    var json = false

    func validate() throws {
        guard !circuit.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("--circuit path must not be empty")
        }
        if mpe && mlx {
            throw ValidationError("--mpe cannot be combined with --mlx")
        }
    }

    mutating func run() async throws {
        let validated = try CircuitCLIHelper.loadCircuit(from: circuit)
        let ev = try CircuitCLIHelper.parseAssignmentMap(evidence, label: "evidence")
        if mlx {
            let batch = try ProbabilisticCircuitEngine.evaluateBatch(validated, evidenceBatch: [ev])
            if json {
                try CircuitCLIHelper.printJSON(batch)
                return
            }
            print("circuit eval (mlx): logZ=\(batch.logPartitionFunction) logP=\(batch.logMarginals[0])")
            return
        }
        let logZ = ProbabilisticCircuitEvaluator.logPartitionFunction(validated)
        if mpe {
            let result = try ProbabilisticCircuitEvaluator.mpe(validated, evidence: ev)
            var response = CircuitInferResponse(
                operation: .mpe, logPartitionFunction: logZ, logProbability: result.logProbability,
                unnormalizedLogProbability: result.unnormalizedLogProbability, mpeAssignment: result.assignment
            )
            response.nodeCount = validated.nodes.count
            response.edgeCount = validated.edgeCount
            response.maxDepth = validated.maxDepth
            if json {
                try CircuitCLIHelper.printJSON(response)
                return
            }
            print("circuit mpe: logP=\(result.logProbability) assignment=\(result.assignment)")
            return
        }
        let logUnnorm = try ProbabilisticCircuitEvaluator.logUnnormalized(validated, evidence: ev)
        let logProb = logUnnorm == -.infinity ? -.infinity : (logUnnorm - logZ)
        var response = CircuitInferResponse(
            operation: .eval, logPartitionFunction: logZ, logProbability: logProb, unnormalizedLogProbability: logUnnorm
        )
        response.nodeCount = validated.nodes.count
        response.edgeCount = validated.edgeCount
        response.maxDepth = validated.maxDepth
        if json {
            try CircuitCLIHelper.printJSON(response)
            return
        }
        print("circuit eval: logZ=\(logZ) logP=\(logProb) prob=\(response.probability)")
    }
}

struct CircuitMarginalSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "marginal",
        abstract: "Compute exact marginal or conditional probability on a Probabilistic Circuit"
    )

    @Option(name: .long, help: "Path to ProbabilisticCircuitSpec JSON file")
    var circuit: String

    @Option(name: .long, help: "Optional query JSON map (inline JSON or @path) for P(query | evidence)")
    var query: String?

    @Option(name: .long, help: "Evidence JSON map (inline JSON or @path)")
    var evidence: String?

    @Flag(name: .long, help: "Emit JSON output")
    var json = false

    func validate() throws {
        guard !circuit.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("--circuit path must not be empty")
        }
    }

    mutating func run() async throws {
        let validated = try CircuitCLIHelper.loadCircuit(from: circuit)
        let ev = try CircuitCLIHelper.parseAssignmentMap(evidence, label: "evidence")
        let q = try CircuitCLIHelper.parseAssignmentMap(query, label: "query")
        let logZ = ProbabilisticCircuitEvaluator.logPartitionFunction(validated)
        let op: CircuitInferOperation = q.isEmpty ? .marginal : .conditional
        let logProb = q.isEmpty
            ? try ProbabilisticCircuitEvaluator.logMarginal(validated, evidence: ev)
            : try ProbabilisticCircuitEvaluator.logConditional(validated, query: q, evidence: ev)
        var response = CircuitInferResponse(operation: op, logPartitionFunction: logZ, logProbability: logProb)
        response.nodeCount = validated.nodes.count
        response.edgeCount = validated.edgeCount
        response.maxDepth = validated.maxDepth
        if json {
            try CircuitCLIHelper.printJSON(response)
            return
        }
        print("circuit \(op.rawValue): logP=\(logProb) prob=\(response.probability)")
    }
}

struct CircuitInterveneSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "intervene",
        abstract: "Compute Pearl truncated-factorization interventional query P(query | evidence, do(interventions))"
    )

    @Option(name: .long, help: "Path to Causal Probabilistic Circuit JSON file")
    var circuit: String

    @Option(name: .customLong("do"), help: "Intervention JSON map do(X = x) (inline JSON or @path)")
    var interventions: String

    @Option(name: .long, help: "Query JSON map (inline JSON or @path)")
    var query: String?

    @Option(name: .long, help: "Optional conditioning evidence JSON map (inline JSON or @path)")
    var evidence: String?

    @Flag(name: .long, help: "Emit JSON output")
    var json = false

    func validate() throws {
        guard !circuit.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("--circuit path must not be empty")
        }
        guard !interventions.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("--do intervention JSON must not be empty")
        }
    }

    mutating func run() async throws {
        let validated = try CircuitCLIHelper.loadCircuit(from: circuit)
        let doMap = try CircuitCLIHelper.parseAssignmentMap(interventions, label: "interventions")
        let q = try CircuitCLIHelper.parseAssignmentMap(query, label: "query")
        let ev = try CircuitCLIHelper.parseAssignmentMap(evidence, label: "evidence")
        let logZ = ProbabilisticCircuitEvaluator.logPartitionFunction(validated)
        let logProb = try ProbabilisticCircuitEvaluator.logInterventional(
            validated, query: q, evidence: ev, interventions: doMap
        )
        var response = CircuitInferResponse(operation: .intervene, logPartitionFunction: logZ, logProbability: logProb)
        response.nodeCount = validated.nodes.count
        response.edgeCount = validated.edgeCount
        response.maxDepth = validated.maxDepth
        if json {
            try CircuitCLIHelper.printJSON(response)
            return
        }
        print("circuit intervene: logP=\(logProb) prob=\(response.probability)")
    }
}

struct CircuitKLDecompSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "kl-decomp",
        abstract: "Run exact Additive EBM KL-divergence mode decomposition (orders 0..k) and next-mode interaction selection"
    )

    @Option(name: .long, help: "Path to AdditiveKLDecompositionRequest JSON file")
    var input: String

    @Option(name: .customLong("max-order"), help: "Optional maximum interaction order override (1..3)")
    var maxOrder: Int?

    @Flag(name: .long, help: "Emit JSON output")
    var json = false

    func validate() throws {
        guard !input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("--input path must not be empty")
        }
        if let maxOrder, !(1...AdditiveKLLimits.maxKLOrder).contains(maxOrder) {
            throw ValidationError("--max-order must be in 1...\(AdditiveKLLimits.maxKLOrder)")
        }
    }

    mutating func run() async throws {
        let data = try RubricFileReader.readRegularFile(
            at: input,
            prefix: "kl_decompose",
            maxBytes: CircuitValidationLimits.maxPayloadBytes
        )
        try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "kl_decompose")
        var request = try JSONDecoder().decode(AdditiveKLDecompositionRequest.self, from: data)
        if let maxOrder { request.maxOrder = maxOrder }
        let report = try AdditiveEnergyKLCore.decompose(request)
        if json {
            try CircuitCLIHelper.printJSON(report)
            return
        }
        print("kl-decomp: vars=\(report.variableIDs.count) states=\(report.stateCount) totalKL=\(report.totalKLFromUniform) residualKL=\(report.residualKL) telescopingResidual=\(report.telescopingResidual)")
    }
}
