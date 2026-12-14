import ArgumentParser
import BasaltCore
import BasaltDKECore
import BasaltInference
import Foundation

public struct DKECommand: AsyncParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "dke",
        abstract: "Calibrate, edit, recompile, and benchmark Dynamic Key-Indexed Episodic Memory (DKE) artifacts",
        subcommands: [Calibrate.self, Edit.self, Recompile.self, Bench.self],
        defaultSubcommand: Calibrate.self
    )

    public init() {}

    public struct Calibrate: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "calibrate",
            abstract: "Compute ZCA whitening parameters and stratified background bank (.dke-calib)"
        )

        @Option(name: .long, help: "Local model directory or cached Hugging Face repo ID")
        public var model: String

        @Option(name: .customLong("calib-data"), help: "Calibration corpus (.txt, .jsonl, or HF dataset spec)")
        public var calibData: String

        @Option(name: .long, help: "Output .dke-calib file path")
        public var out: String

        @Option(name: .long, help: "Residual block index l* (default: floor(0.65 * L))")
        public var layer: Int?

        @Option(name: .customLong("projected-dim"), help: "Whitened subspace dimension d_p (default: 256)")
        public var projectedDim: Int = 256

        @Option(name: .customLong("min-tokens"), help: "Minimum calibration tokens required (default: max(8*d, 32768))")
        public var minTokens: Int?

        @Option(name: .customLong("max-tokens"), help: "Optional maximum tokens to consume from the calibration corpus")
        public var maxTokens: Int?

        @Option(name: .customLong("neg-bank-size"), help: "Stratified background negative bank capacity (default: 65536)")
        public var negBankSize: Int = 65_536

        @Option(name: .customLong("batch-tokens"), help: "Tokens per calibration forward batch (default: 512)")
        public var batchTokens: Int = 512

        @Option(name: .long, help: "Deterministic SplitMix64 sampling seed")
        public var seed: UInt64 = 0x444B_4530

        @Flag(name: .long, help: "Emit JSON summary report")
        public var json: Bool = false

        public init() {}

        public mutating func validate() throws {
            guard !model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--model must not be empty")
            }
            guard !calibData.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--calib-data must not be empty")
            }
            guard !out.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--out must not be empty")
            }
            if let maxTokens, maxTokens <= 0 {
                throw ValidationError("--max-tokens must be positive")
            }
            do {
                try makeConfig().validate()
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        }

        public func makeConfig() -> WhiteningCalibrationConfig {
            WhiteningCalibrationConfig(
                layer: layer,
                projectedDim: projectedDim,
                minTokens: minTokens,
                negBankSize: negBankSize,
                batchTokens: batchTokens,
                seed: seed
            )
        }

        public mutating func run() async throws {
            let modelPath = try XrayCommand.resolveModelPath(model)
            let documents = try await Self.loadCorpusDocuments(calibData: calibData)
            let config = makeConfig()
            let outputURL = URL(fileURLWithPath: (out as NSString).expandingTildeInPath)

            let engine = MLXInferenceEngine(.standard)
            defer {
                await withTaskCancellationShield {
                    await engine.unload()
                }
            }
            try await engine.load(modelPath: modelPath)
            let (artifact, report) = try await engine.calibrateDKE(
                documents: documents,
                maxTokens: maxTokens,
                config: config)
            try withTaskCancellationShield {
                try DKECalibFormat.write(artifact, to: outputURL)
            }
            print(try Self.formatOutput(report: report, outputPath: outputURL.path, json: json))
        }
    }
}

extension DKECommand.Calibrate {
    static func loadCorpusDocuments(calibData: String) async throws -> [String] {
        let expanded = (calibData as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded)
        if FileManager.default.fileExists(atPath: expanded) {
            let text = try String(contentsOf: url, encoding: .utf8)
            if url.pathExtension.lowercased() == "jsonl" {
                return extractJSONLTexts(text)
            }
            return [text]
        }
        let spec = CorpusSourceSpec(source: calibData, maxRows: 5_000)
        let fetched = try await HFDatasetStreamer.load(spec)
        return extractJSONLTexts(fetched.jsonl)
    }

    static func extractJSONLTexts(_ jsonl: String) -> [String] {
        guard let rows = try? NemotronRowMapper.parseJSONLines(jsonl) else {
            return jsonl.isEmpty ? [] : [jsonl]
        }
        return rows.compactMap(extractRowText)
    }

    private static func extractRowText(_ row: [String: Any]) -> String? {
        for key in ["text", "content", "document", "body", "prompt"] {
            if let value = row[key] as? String, !value.isEmpty {
                return value
            }
        }
        if let example = NemotronRowMapper.normalizeRow(row) {
            let context = example.contextMessages.compactMap { $0["content"] }.joined(separator: "\n")
            return context.isEmpty ? example.answer : "\(context)\n\(example.answer)"
        }
        return nil
    }

    private static func formatOutput(report: WhiteningCalibrationReport, outputPath: String, json: Bool) throws -> String {
        if json {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(report)
            return String(decoding: data, as: UTF8.self)
        }
        return [
            "dke-calib: \(outputPath)",
            "layer: \(report.layer)",
            "dimensions: d=\(report.hiddenDim), d_p=\(report.projectedDim)",
            "tokens_processed: \(report.tokensProcessed)",
            "neg_bank_size: \(report.negBankSize)",
            "eigenvalues: median=\(String(format: "%.6g", report.medianEigenvalue)) min=\(String(format: "%.6g", report.minEigenvalue)) max=\(String(format: "%.6g", report.maxEigenvalue)) floored=\(report.flooredEigenvalueCount)",
            "model_fp: \(report.metadata.modelFP)",
            "tok_sha256: \(report.metadata.tokSHA256)",
            "quant_profile: \(report.metadata.quantProfile)",
        ].joined(separator: "\n")
    }
}
