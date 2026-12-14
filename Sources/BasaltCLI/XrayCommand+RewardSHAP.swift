import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

extension XrayCommand {
    struct RewardSHAP: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "reward-shap",
            abstract: "Compute coalitional Shapley and 2nd-order Faith-SHAP reward attributions over dialogue turns, sentences, or spans"
        )

        @Argument(help: "Local model directory or cached Hugging Face repo ID")
        var model: String

        @Option(name: .long, help: "Prompt or dialogue context to analyze")
        var prompt: String

        @Option(name: .long, help: "Assistant response to attribute")
        var response: String

        @Option(name: .long, help: "Reward source: reward_head, sarm_head, or implicit_dpo")
        var source: String = RewardSHAPSource.implicitDPO.rawValue

        @Option(name: .customLong("head-path"), help: "Path to saved reward head or SARM head (required for reward_head/sarm_head)")
        var headPath: String?

        @Option(name: .long, help: "Segmentation granularity: turn, sentence, or span")
        var granularity: String = RewardSHAPGranularity.sentence.rawValue

        @Option(name: .long, help: "Shapley estimator: exact, paired_kernel, odd_shap, or faith_shap")
        var estimator: String = RewardSHAPEstimator.pairedKernel.rawValue

        @Option(name: .long, help: "Baseline token replacement: pad, mask, or neutral")
        var baseline: String = RewardSHAPBaseline.neutral.rawValue

        @Option(name: .long, help: "Number of coalition samples (4...256; even for paired_kernel/odd_shap)")
        var samples: Int = 64

        @Option(name: .long, help: "Deterministic PRNG seed")
        var seed: UInt64 = 42

        @Option(name: .customLong("max-seq-len"), help: "Maximum sequence length cap (16...4096)")
        var maxSeqLen: Int = 1024

        @Option(name: .customLong("batch-size"), help: "Coalition evaluation batch size (1...16)")
        var batchSize: Int = 4

        @Option(name: .customLong("dpo-beta"), help: "Inverse temperature beta for implicit_dpo reward")
        var dpoBeta: Double = 0.1

        @Option(name: .customLong("top-k"), help: "Top segments, interactions, and concepts to report (1...128)")
        var topK: Int = 10

        @Option(name: .long, parsing: .upToNextOption, help: "Explicit text spans (only valid with --granularity span)")
        var span: [String] = []

        @Flag(name: .long, help: "Emit JSON instead of a human-readable table")
        var json: Bool = false

        func buildRequest() throws -> RewardSHAPRequest {
            guard let parsedSource = RewardSHAPSource(rawValue: source) else {
                let allowed = RewardSHAPSource.allCases.map(\.rawValue).joined(separator: ", ")
                throw ValidationError("Invalid --source '\(source)' (expected one of: \(allowed))")
            }
            guard let parsedGranularity = RewardSHAPGranularity(rawValue: granularity) else {
                let allowed = RewardSHAPGranularity.allCases.map(\.rawValue).joined(separator: ", ")
                throw ValidationError("Invalid --granularity '\(granularity)' (expected one of: \(allowed))")
            }
            guard let parsedEstimator = RewardSHAPEstimator(rawValue: estimator) else {
                let allowed = RewardSHAPEstimator.allCases.map(\.rawValue).joined(separator: ", ")
                throw ValidationError("Invalid --estimator '\(estimator)' (expected one of: \(allowed))")
            }
            guard let parsedBaseline = RewardSHAPBaseline(rawValue: baseline) else {
                let allowed = RewardSHAPBaseline.allCases.map(\.rawValue).joined(separator: ", ")
                throw ValidationError("Invalid --baseline '\(baseline)' (expected one of: \(allowed))")
            }
            var request = RewardSHAPRequest(
                prompt: prompt,
                response: response,
                source: parsedSource,
                headPath: headPath,
                granularity: parsedGranularity,
                estimator: parsedEstimator
            )
            request.baseline = parsedBaseline
            request.samples = samples
            request.seed = seed
            request.maxSeqLen = maxSeqLen
            request.batchSize = batchSize
            request.dpoBeta = dpoBeta
            request.topK = topK
            if !span.isEmpty { request.spans = span }
            do {
                try request.validate()
            } catch {
                throw ValidationError(error.localizedDescription)
            }
            return request
        }

        func validate() throws {
            do {
                _ = try buildRequest()
            } catch let error as ValidationError {
                throw error
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        }

        mutating func run() async throws {
            let request = try buildRequest()
            let output: String = try await XrayCommand.withLoadedEngine(model: model) { engine in
                let report = try await engine.runRewardSHAP(request)
                return json ? try XrayFormatter.json(report) : XrayFormatter.formatRewardSHAP(report)
            }
            print(output)
        }
    }
}
