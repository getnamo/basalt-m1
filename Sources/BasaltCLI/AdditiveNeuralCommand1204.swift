import ArgumentParser
import BasaltAdditiveMLX
import BasaltCore
import Foundation

extension AdditiveCommand1203 {
    public struct Neural: AsyncParsableCommand {
        public init() {}
        public static let configuration = CommandConfiguration(
            commandName: "neural",
            abstract: "Run MLX neural/higher-order/purified/regional/GAMformer additive models (#1204)"
        )

        @Option(name: .long, help: "Path to JSON NeuralGAMRequest payload")
        var input: String?

        @Option(name: .long, help: "Inline JSON NeuralGAMRequest payload")
        var request: String?

        @Option(name: .long, help: "Method override: nam, gami_net, node_ga2m, nbm, honam, scalpol_am, sian, g_slamin, ahofm, opt_feature, salsa, nit, orsf, anova_tpnn, ram, calm, conditional_gam_tree, flag_gam, gamformer")
        var method: String?

        @Option(name: .long, help: "Training epochs override")
        var epochs: Int?

        @Option(name: .long, help: "Learning rate override")
        var lr: Double?

        @Option(name: .long, help: "Deterministic PRNG seed override")
        var seed: UInt64?

        @Option(name: .long, help: "Optional regular file path to write JSON output (no symlinks)")
        var output: String?

        @Flag(name: .long, help: "Emit JSON instead of a human-readable summary")
        var json: Bool = false

        func buildRequest() throws -> NeuralGAMRequest {
            let data = try AdditiveCLIHelper1203.loadPayloadData(input: input, request: request)
            var decoded: NeuralGAMRequest
            do {
                decoded = try NeuralGAMRequest.decodeAndValidate(from: data)
            } catch {
                throw ValidationError(error.localizedDescription)
            }
            if let method {
                guard let parsed = NeuralGAMMethod(flexibleRawValue: method) else {
                    let allowed = NeuralGAMMethod.allCases.map(\.rawValue).joined(separator: ", ")
                    throw ValidationError("Invalid --method '\(method)' (expected: \(allowed))")
                }
                decoded.method = parsed
            }
            if let epochs { decoded.config.epochs = epochs }
            if let lr { decoded.config.learningRate = lr }
            if let seed { decoded.config.seed = seed }
            do {
                try decoded.validate()
            } catch {
                throw ValidationError(error.localizedDescription)
            }
            return decoded
        }

        public mutating func run() async throws {
            let req = try buildRequest()
            let report = try AdditiveMLXRunner.run(req)
            let encoder = AdditiveNeuralCLIFormatter1204.encoder(pretty: true)
            let encoded = try encoder.encode(report)
            if let output {
                try AdditiveCLIHelper1203.writeRegularFile(encoded, to: output)
            }
            if json {
                print(String(decoding: encoded, as: UTF8.self))
            } else {
                print(AdditiveNeuralCLIFormatter1204.format(report))
            }
        }
    }
}

enum AdditiveNeuralCLIFormatter1204 {
    static func encoder(pretty: Bool = false) -> JSONEncoder {
        let enc = JSONEncoder()
        enc.outputFormatting = pretty ? [.prettyPrinted, .sortedKeys] : [.sortedKeys]
        return enc
    }

    static func format(_ report: NeuralGAMReport) -> String {
        var lines: [String] = []
        let mse = String(format: "%.6f", report.trainMSE)
        let r2 = String(format: "%.4f", report.rSquared)
        lines.append("NeuralAdditive [\(report.method.rawValue)] samples=\(report.sampleCount) query=\(report.queryCount) features=\(report.featureCount) trainMSE=\(mse) r2=\(r2)")
        for shape in report.shapeFunctions.prefix(24) {
            let share = String(format: "%5.1f%%", shape.varianceShare * 100.0)
            let effect = String(format: "%.4f", shape.meanAbsEffect)
            lines.append("  \(shape.featureName) | meanAbs=\(effect) | share=\(share) | active=\(shape.active ? "yes" : "no")")
        }
        for pair in report.interactions {
            lines.append("  interaction [\(pair.featureNames.joined(separator: ", "))] strength=\(String(format: "%.4f", pair.strength))")
        }
        return lines.joined(separator: "\n")
    }
}
