import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct EvalJepaSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "eval-jepa",
        abstract: "Measure before/after LeJEPA training paired with e-means clustering on an embedding model"
    )

    @Argument(help: "Embedding model repo id from local cache or local model directory")
    var model: String

    @Option(name: .long, help: "Training iterations (default: 24)")
    var iterations: Int = 24

    @Option(name: .long, help: "LoRA rank (default: 8)")
    var rank: Int = 8

    @Option(name: .long, help: "Adapt top N transformer layers (default: 4)")
    var loraTopLayers: Int = 4

    @Option(name: .long, help: "Scenes per training batch (default: 16)")
    var batchSize: Int = 16

    @Option(name: .long, help: "Maximum tokens per view (default: 64)")
    var maxSeqLen: Int = 64

    @Option(name: .long, help: "Peak learning rate (default: 1e-4)")
    var learningRate: Float = 1e-4

    @Option(name: .long, help: "Weight of served SIGReg term (default: 0.05)")
    var servedSigreg: Float = 0.05

    @Option(name: .long, help: "Comma-separated e-means cluster counts K (default: 8,16)")
    var lists: String = "8,16"

    @Option(name: .long, help: "Optional BEIR directory (default: built-in deterministic corpus)")
    var beir: String?

    @Option(name: .long, help: "Optional output directory to persist the trained adapter")
    var outputAdapter: String?

    @Flag(name: .long, help: "Emit JSON instead of Markdown summary")
    var json: Bool = false

    func validate() throws {
        _ = try parseLists()
        var req = LeJEPATrainRequest(datasetPath: "-", iterations: iterations)
        req.rank = rank
        req.loraTopLayers = loraTopLayers
        req.batchSize = batchSize
        req.maxSeqLen = maxSeqLen
        req.learningRate = learningRate
        req.servedSigReg = servedSigreg
        do {
            try MLXInferenceEngine.validate(req)
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    func parseLists() throws -> [Int] {
        let tokens = lists.split(separator: ",", omittingEmptySubsequences: false)
        var parsed: [Int] = []
        parsed.reserveCapacity(tokens.count)
        for token in tokens {
            let trimmed = token.trimmingCharacters(in: .whitespaces)
            guard let value = Int(trimmed), value >= 1 else {
                throw ValidationError("--lists must contain only positive comma-separated integers (invalid token: '\(trimmed)')")
            }
            parsed.append(value)
        }
        guard !parsed.isEmpty else {
            throw ValidationError("--lists must contain at least one positive integer")
        }
        return parsed
    }

    func makeEvalRequest() -> LeJEPAEvalRequest {
        var req = LeJEPAEvalRequest()
        req.iterations = iterations
        req.rank = rank
        req.loraTopLayers = loraTopLayers
        req.batchSize = batchSize
        req.maxSeqLen = maxSeqLen
        req.learningRate = learningRate
        req.servedSigReg = servedSigreg
        req.listCounts = (try? parseLists()) ?? []
        req.beirDirectory = beir
        req.outputAdapterDirectory = outputAdapter
        return req
    }

    mutating func run() async throws {
        let modelPath = try PlatonicCLIHelper.resolveModelPath(model)
        let report = try await LeJEPAEvalHarness.evaluate(
            modelDirectory: URL(fileURLWithPath: modelPath),
            modelName: model,
            request: makeEvalRequest())
        if json {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(report)
            print(String(decoding: data, as: UTF8.self))
        } else {
            print(report.markdownSummary())
            if let baseCache = report.base.semanticCache, let tunedCache = report.tuned.semanticCache {
                print("\nSemanticCache coarse (nprobe=\(baseCache.nprobe)) vs brute-force:")
                print(String(format: "  base:  agreement=%.3f hits=%d/%d brute=%.2fms coarse=%.2fms",
                             baseCache.hitAgreement, baseCache.coarseHits, baseCache.bruteForceHits,
                             baseCache.bruteForceMS, baseCache.coarseMS))
                print(String(format: "  tuned: agreement=%.3f hits=%d/%d brute=%.2fms coarse=%.2fms",
                             tunedCache.hitAgreement, tunedCache.coarseHits, tunedCache.bruteForceHits,
                             tunedCache.bruteForceMS, tunedCache.coarseMS))
            }
        }
    }
}
