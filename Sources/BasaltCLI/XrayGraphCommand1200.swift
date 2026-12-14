import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct XrayGraphCommand1200: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "explain-graph",
        abstract: "Explain graph models and Compose v3 DAGs using GNAN exact decomposition and GraphSHAP-IQ"
    )

    @Argument(help: "Path to a JSON GraphExplainRequest or GraphTopologyInput file")
    var graphPath: String

    @Option(name: .long, help: "Explanation method: gnan or graph_shap_iq")
    var method: String = GraphExplainMethod.graphShapIQ.rawValue

    @Option(name: .long, help: "Graph kernel: shortest_path, ppr, or diffusion")
    var kernel: String = GraphDistanceKernelKind.ppr.rawValue

    @Option(name: .long, help: "Interaction index: shapley, sii, k_sii, faith_shap, or banzhaf")
    var index: String = InteractionIndexKind.faithSHAP.rawValue

    @Option(name: .long, help: "Maximum interaction order (1..3)")
    var order: Int = 2

    @Option(name: .long, help: "Message-passing hop depth (1..6)")
    var hops: Int = 2

    @Option(name: .customLong("banzhaf-p"), help: "Inclusion probability p in (0, 1) for banzhaf index")
    var banzhafP: Double = 0.5

    @Option(name: .customLong("top-k"), help: "Number of ranked interactions to display")
    var topK: Int = 16

    @Option(name: .long, help: "Deterministic PRNG seed")
    var seed: UInt64 = 42

    @Flag(name: .customLong("mlx"), help: "Execute GNAN and MPNN coalition sweeps on MLX tensors")
    var useMLX: Bool = false

    @Flag(name: .long, help: "Emit JSON instead of a human-readable summary")
    var json: Bool = false

    mutating func run() async throws {
        let request = try buildRequest()
        let report = useMLX ? try GraphAdditive1200Engine.explain(request) : try GraphExplain1200Core.explain(request)
        let output = json ? try XrayFormatter.json(report) : GraphExplain1200Formatter.format(report)
        print(output)
    }
}

extension XrayGraphCommand1200 {
    func buildRequest() throws -> GraphExplainRequest {
        guard let parsedMethod = GraphExplainMethod(rawValue: method) else {
            throw ValidationError("Invalid --method '\(method)'; expected gnan or graph_shap_iq")
        }
        guard let parsedKernel = GraphDistanceKernelKind(rawValue: kernel) else {
            throw ValidationError("Invalid --kernel '\(kernel)'; expected shortest_path, ppr, or diffusion")
        }
        guard let parsedIndex = InteractionIndexKind(rawValue: index) else {
            throw ValidationError("Invalid --index '\(index)'; expected shapley, sii, k_sii, faith_shap, or banzhaf")
        }
        let data = try RubricFileReader.readRegularFile(
            at: graphPath, prefix: "explain-graph", maxBytes: Graph1200Limits.maxBodyBytes
        )
        var request = try decodeRequestOrTopology(from: data, method: parsedMethod)
        request.method = parsedMethod
        request.kernel.kind = parsedKernel
        request.index = parsedIndex
        request.order = order
        request.hops = hops
        request.banzhafP = banzhafP
        request.topK = topK
        request.seed = seed
        do {
            try request.validate()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        return request
    }

    private func decodeRequestOrTopology(from data: Data, method: GraphExplainMethod) throws -> GraphExplainRequest {
        let decoder = JSONDecoder()
        if let direct = try? decoder.decode(GraphExplainRequest.self, from: data) {
            return direct
        }
        do {
            let topology = try decoder.decode(GraphTopologyInput.self, from: data)
            return GraphExplainRequest(topology: topology, method: method)
        } catch {
            throw ValidationError("Invalid graph JSON at '\(graphPath)': \(error.localizedDescription)")
        }
    }
}

enum GraphExplain1200Formatter {
    static func format(_ report: GraphExplainReport) -> String {
        var lines: [String] = []
        lines.append(String(
            format: "Graph Explainability (%@ / %@, nodes=%d, evals=%d/%d, max_field=%d)",
            report.method.rawValue, report.kernelKind.rawValue, report.nodeCount,
            report.evaluationsUsed, report.naiveEvaluations, report.maxReceptiveFieldSize
        ))
        lines.append(String(
            format: "  gnan_pred=%.6f  bias=%.6f  additivity_err=%.2e",
            report.gnan.graphPrediction, report.gnan.graphBias, report.gnan.additivityError
        ))
        for (idx, label) in report.nodeLabels.enumerated() where idx < report.gnan.nodeAttributions.count {
            lines.append(String(
                format: "  node[%d] %@: pred=%.6f  attr=%.6f",
                idx, label, report.gnan.nodePredictions[idx], report.gnan.nodeAttributions[idx]
            ))
        }
        if let interactions = report.interactions {
            lines.append("  top_interactions (\(interactions.index.rawValue), eff_err=\(String(format: "%.2e", interactions.efficiencyError))):")
            for entry in interactions.topInteractions {
                let ids = entry.subset.indices.map(String.init).joined(separator: ",")
                lines.append(String(format: "    [%@] (%@) = %+.6f", ids, entry.label ?? "-", entry.value))
            }
        }
        return lines.joined(separator: "\n")
    }
}
