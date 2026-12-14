import ArgumentParser
import BasaltAdditive
import BasaltCore
import Darwin
import Foundation

public struct AdditiveCommand1203: AsyncParsableCommand {
    public init() {}

    public static let configuration = CommandConfiguration(
        commandName: "additive",
        abstract: "Fit, predict, and inspect interpretable additive models (Spline, COSSO, SpAM, HDAM, EBM, GA2M, OAK, Additive GP, SKIM-FA, gamboostLSS, NAM-LSS, LA-NAM)",
        subcommands: [
            Fit.self,
            Predict.self,
            Inspect.self,
            Neural.self,
        ],
        defaultSubcommand: Fit.self
    )

    public struct Fit: AsyncParsableCommand {
        public init() {}
        public static let configuration = CommandConfiguration(commandName: "fit", abstract: "Fit an additive model on tabular data")

        @Option(name: .long, help: "Path to JSON AdditiveFitRequest1203 / AdditiveDispatchRequest1203 file")
        var input: String?

        @Option(name: .long, help: "Inline JSON request payload")
        var request: String?

        @Option(name: .long, help: "Method: spline, cosso, spam, hdam, ebm, ga2m, oak, additive_gp, skim_fa, gamboostlss, nam_lss, la_nam")
        var method: String?

        @Option(name: .long, help: "Smoothing or ridge penalty override")
        var lambda: Double?

        @Option(name: .customLong("sparsity-lambda"), help: "Sparsity threshold for SpAM, COSSO, HDAM, and SKIM-FA")
        var sparsityLambda: Double?

        @Option(name: .customLong("boosting-rounds"), help: "Boosting rounds for EBM, GA2M, and gamboostLSS")
        var boostingRounds: Int?

        @Option(name: .customLong("max-interactions"), help: "Maximum pairwise interactions for GA2M, OAK, and SKIM-FA")
        var maxInteractions: Int?

        @Option(name: .long, help: "Maximum histogram bins for EBM and GA2M")
        var bins: Int?

        @Option(name: .long, help: "Deterministic PRNG seed")
        var seed: UInt64?

        @Option(name: .long, help: "Optional regular file path to write JSON output (no symlinks)")
        var output: String?

        @Flag(name: .long, help: "Emit JSON instead of a human-readable summary")
        var json: Bool = false

        func buildRequest() throws -> AdditiveDispatchRequest1203 {
            let data = try AdditiveCLIHelper1203.loadPayloadData(input: input, request: request)
            let base = try AdditiveCLIHelper1203.decodeDispatchRequest(from: data)
            let resolvedMethod: AdditiveMethod1203
            if let method {
                guard let parsed = AdditiveMethod1203(cliOrAPI: method) else {
                    let allowed = AdditiveMethod1203.allCases.map(\.rawValue).joined(separator: ", ")
                    throw ValidationError("Invalid --method '\(method)' (expected: \(allowed))")
                }
                resolvedMethod = parsed
            } else {
                resolvedMethod = base.method
            }
            let cfg = base.config
                .withSpline(lambda: lambda, sparsityLambda: sparsityLambda)
                .withBoosting(maxBins: bins, boostingRounds: boostingRounds, maxInteractions: maxInteractions, seed: seed)
            return AdditiveDispatchRequest1203(
                action: .fit,
                method: resolvedMethod,
                dataset: base.dataset,
                config: cfg,
                fittedModel: nil,
                querySamples: base.querySamples
            )
        }

        public mutating func run() async throws {
            let req = try buildRequest()
            let report = try Additive1203Runner.run(req)
            let rendered = try AdditiveCLIHelper1203.render(report: report, json: json)
            if let output {
                let encoded = try Additive1203Runner.defaultEncoder(pretty: true).encode(report)
                try AdditiveCLIHelper1203.writeRegularFile(encoded, to: output)
            }
            print(rendered)
        }
    }

    public struct Predict: AsyncParsableCommand {
        public init() {}
        public static let configuration = CommandConfiguration(commandName: "predict", abstract: "Predict using a fitted additive model JSON")

        @Option(name: .long, help: "Path to JSON AdditiveDispatchRequest1203 payload")
        var input: String?

        @Option(name: .long, help: "Inline JSON AdditiveDispatchRequest1203 payload")
        var request: String?

        @Option(name: .long, help: "Path to JSON fitted model or fit report")
        var model: String?

        @Option(name: .long, help: "Path to JSON query sample matrix [[Double]]")
        var samples: String?

        @Option(name: .customLong("z-score"), help: "Gaussian interval multiplier z-score")
        var zScore: Double?

        @Flag(name: .long, help: "Emit JSON instead of a human-readable summary")
        var json: Bool = false

        func buildRequest() throws -> AdditiveDispatchRequest1203 {
            if input != nil || request != nil {
                guard model == nil, samples == nil else {
                    throw ValidationError("Pass either --input/--request or --model + --samples, not both")
                }
                let data = try AdditiveCLIHelper1203.loadPayloadData(input: input, request: request)
                let base = try AdditiveCLIHelper1203.decodeDispatchRequest(from: data)
                let cfg = base.config.withDistributional(zScore: zScore)
                return AdditiveDispatchRequest1203(action: .predict, method: base.method, dataset: nil, config: cfg, fittedModel: base.fittedModel, querySamples: base.querySamples)
            }
            guard let model, let samples else {
                throw ValidationError("Provide --input/--request or both --model and --samples")
            }
            let fitted = try AdditiveCLIHelper1203.loadModel(at: model)
            let queryMatrix = try AdditiveCLIHelper1203.loadQuerySamples(at: samples)
            let cfg = AdditiveConfig1203().withDistributional(zScore: zScore)
            return AdditiveDispatchRequest1203(action: .predict, method: fitted.method, dataset: nil, config: cfg, fittedModel: fitted, querySamples: queryMatrix)
        }

        public mutating func run() async throws {
            let req = try buildRequest()
            let report = try Additive1203Runner.run(req)
            print(try AdditiveCLIHelper1203.render(report: report, json: json))
        }
    }

    public struct Inspect: AsyncParsableCommand {
        public init() {}
        public static let configuration = CommandConfiguration(commandName: "inspect", abstract: "Inspect shape curves, interactions, and diagnostics of a fitted additive model")

        @Option(name: .long, help: "Path to JSON AdditiveDispatchRequest1203 payload")
        var input: String?

        @Option(name: .long, help: "Inline JSON AdditiveDispatchRequest1203 payload")
        var request: String?

        @Option(name: .long, help: "Path to JSON fitted model or fit report")
        var model: String?

        @Flag(name: .long, help: "Emit JSON instead of a human-readable summary")
        var json: Bool = false

        func buildRequest() throws -> AdditiveDispatchRequest1203 {
            if input != nil || request != nil {
                guard model == nil else { throw ValidationError("Pass either --input/--request or --model, not both") }
                let data = try AdditiveCLIHelper1203.loadPayloadData(input: input, request: request)
                let base = try AdditiveCLIHelper1203.decodeDispatchRequest(from: data)
                return AdditiveDispatchRequest1203(action: .inspect, method: base.method, dataset: nil, config: base.config, fittedModel: base.fittedModel, querySamples: nil)
            }
            guard let model else { throw ValidationError("Provide --input, --request, or --model") }
            let fitted = try AdditiveCLIHelper1203.loadModel(at: model)
            return AdditiveDispatchRequest1203(action: .inspect, method: fitted.method, dataset: nil, config: AdditiveConfig1203(), fittedModel: fitted, querySamples: nil)
        }

        public mutating func run() async throws {
            let req = try buildRequest()
            let report = try Additive1203Runner.run(req)
            print(try AdditiveCLIHelper1203.render(report: report, json: json))
        }
    }
}

enum AdditiveCLIHelper1203 {
    static func loadPayloadData(input: String?, request: String?) throws -> Data {
        guard input == nil || request == nil else {
            throw ValidationError("Pass either --input or --request, not both")
        }
        if let input {
            return try RubricFileReader.readRegularFile(at: input, prefix: "additive", maxBytes: AdditiveLimits1203.maxPayloadBytes)
        }
        if let request {
            let data = Data(request.utf8)
            guard data.count <= AdditiveLimits1203.maxPayloadBytes else {
                throw ValidationError("Inline --request exceeds \(AdditiveLimits1203.maxPayloadBytes) byte limit")
            }
            return data
        }
        throw ValidationError("Provide --input <file> or --request <json>")
    }

    static func decodeDispatchRequest(from data: Data) throws -> AdditiveDispatchRequest1203 {
        do {
            try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "additive")
            return try JSONDecoder().decode(AdditiveDispatchRequest1203.self, from: data)
        } catch {
            throw ValidationError("Invalid additive JSON payload: \(error.localizedDescription)")
        }
    }

    static func loadModel(at path: String) throws -> AdditiveFittedModel1203 {
        let data = try RubricFileReader.readRegularFile(at: path, prefix: "additive", maxBytes: AdditiveLimits1203.maxPayloadBytes)
        do {
            try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "additive")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        if let report = try? JSONDecoder().decode(AdditiveReport1203.self, from: data), let model = report.fittedModel {
            return model
        }
        do {
            return try JSONDecoder().decode(AdditiveFittedModel1203.self, from: data)
        } catch {
            throw ValidationError("Invalid additive model JSON: \(error.localizedDescription)")
        }
    }

    static func loadQuerySamples(at path: String) throws -> [[Double]] {
        let data = try RubricFileReader.readRegularFile(at: path, prefix: "additive", maxBytes: AdditiveLimits1203.maxPayloadBytes)
        do {
            try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "additive")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        if let matrix = try? JSONDecoder().decode([[Double]].self, from: data) { return matrix }
        struct QueryWrapper: Decodable { let querySamples: [[Double]] }
        do {
            return try JSONDecoder().decode(QueryWrapper.self, from: data).querySamples
        } catch {
            throw ValidationError("Invalid query samples JSON: \(error.localizedDescription)")
        }
    }

    static func writeRegularFile(_ data: Data, to path: String) throws {
        let expanded = (path as NSString).expandingTildeInPath
        guard !expanded.isEmpty, !expanded.contains("\0") else {
            throw ValidationError("additive: invalid output path")
        }
        var st = stat()
        if Darwin.lstat(expanded, &st) == 0, (st.st_mode & S_IFMT) == S_IFLNK {
            throw ValidationError("additive: output path cannot be a symbolic link")
        }
        let fd = Darwin.open(expanded, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard fd >= 0 else {
            throw ValidationError("additive: cannot open output path \(expanded): \(String(cString: strerror(errno)))")
        }
        defer { _ = Darwin.close(fd) }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: false)
        try handle.write(contentsOf: data)
    }

    static func render(report: AdditiveReport1203, json: Bool) throws -> String {
        if json {
            let data = try Additive1203Runner.defaultEncoder(pretty: true).encode(report)
            return String(decoding: data, as: UTF8.self)
        }
        return AdditiveCLIFormatter1203.format(report)
    }
}

enum AdditiveCLIFormatter1203 {
    static func format(_ report: AdditiveReport1203) -> String {
        var lines: [String] = []
        let mse = String(format: "%.6f", report.diagnostics.trainMSE)
        let r2 = String(format: "%.4f", report.diagnostics.trainR2)
        lines.append("Additive [\(report.action.rawValue)/\(report.method.rawValue)] samples=\(report.sampleCount) features=\(report.featureCount) active=\(report.diagnostics.activeFeatureCount) trainMSE=\(mse) trainR2=\(r2)")
        if !report.featureSummaries.isEmpty {
            lines.append("  feature | importance | share  | active")
            for item in report.featureSummaries.prefix(24) {
                let imp = String(format: "%10.4f", item.importance)
                let share = String(format: "%5.1f%%", item.varianceShare * 100.0)
                let name = item.featureName.padding(toLength: 7, withPad: " ", startingAt: 0)
                lines.append("  \(name) | \(imp) | \(share) | \(item.selected ? "yes" : "no")")
            }
        }
        if !report.interactions.isEmpty {
            lines.append("  interactions (rank | pair | score | share):")
            for pair in report.interactions {
                let score = String(format: "%.5f", pair.score)
                let share = String(format: "%.2f%%", pair.varianceShare * 100.0)
                lines.append("    #\(pair.rank) (\(pair.featureNames[0]), \(pair.featureNames[1])) score=\(score) share=\(share)")
            }
        }
        if !report.predictions.isEmpty {
            lines.append("  predictions count=\(report.predictions.count) firstMean=\(String(format: "%.5f", report.predictions[0].mean))")
        }
        return lines.joined(separator: "\n")
    }
}
