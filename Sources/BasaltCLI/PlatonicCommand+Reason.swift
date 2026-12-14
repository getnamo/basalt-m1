import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation
import MLX

struct PlatonicReasonSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "reason",
        abstract: "Reason or caption from frozen modality anchor embeddings without paired multimodal training"
    )

    @Option(name: .long, help: "Fitted bridge directory containing bridge.safetensors and bridge_metadata.json")
    var bridge: String

    @Option(name: .long, help: "Input modality anchor embedding file (.safetensors, .npy, or .jsonl)")
    var anchor: String

    @Option(name: .long, help: "Optional tensor key inside .safetensors anchor file")
    var anchorKey: String?

    @Option(name: .long, help: "Question or caption prompt")
    var prompt: String

    @Option(name: .long, help: "Reasoning mode: in-context or latent-decoder (default: in-context)")
    var mode: PlatonicReasonMode = .inContext

    @Option(name: .long, help: "Exemplar text bank (.txt or .jsonl) for in-context mode")
    var bank: String?

    @Option(name: .long, help: "Optional precomputed bank embeddings (.safetensors, .npy, or .jsonl)")
    var bankEmbeddings: String?

    @Option(name: .long, help: "Trained text-only latent decoder directory for latent-decoder mode")
    var decoder: String?

    @Option(name: .long, help: "Optional model id/path for LLM generation (omit for retrieval-only in-context mode)")
    var model: String?

    @Option(name: .long, help: "Top-k retrieved exemplars in in-context mode (default: 5)")
    var topK: Int = 5

    @Option(name: .customLong("emeans-clusters"), help: "Optional EMeans coarse IVF cluster count for scalable retrieval")
    var eMeansClusters: Int?

    @Option(name: .long, help: "Coarse IVF lists probed per query (default: 4)")
    var nprobe: Int = 4

    @Option(name: .long, help: "Maximum generated tokens (default: 128)")
    var maxTokens: Int = 128

    @Option(name: .long, help: "Generation sampling temperature (default: 0.0)")
    var temperature: Double = 0.0

    @Flag(name: .long, help: "Print machine-readable JSON response")
    var json: Bool = false

    func validate() throws {
        try PlatonicPromptBuilder.validate(makeRequest())
    }

    func makeRequest() -> PlatonicReasonRequest {
        var request = PlatonicReasonRequest(bridgePath: bridge, anchorPath: anchor, prompt: prompt, mode: mode)
        request.anchorKey = anchorKey
        request.bankPath = bank
        request.bankEmbeddingsPath = bankEmbeddings
        request.decoderPath = decoder
        request.topK = topK
        request.eMeansClusters = eMeansClusters
        request.nprobe = nprobe
        request.maxTokens = maxTokens
        request.temperature = temperature
        return request
    }

    mutating func run() async throws {
        let request = makeRequest()
        if let model {
            let modelPath = try PlatonicCLIHelper.resolveModelPath(model)
            let engine = MLXInferenceEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            let response = try await engine.platonicReason(request)
            try printResult(response)
            return
        }
        guard request.mode == .inContext, let bankPath = request.bankPath, let embPath = request.bankEmbeddingsPath else {
            throw ValidationError("Pass --model to generate with an LLM, or provide both --bank and --bank-embeddings for offline in-context retrieval")
        }
        let loadedBridge = try PlatonicBridge.load(from: URL(fileURLWithPath: (bridge as NSString).expandingTildeInPath))
        let anchorMatrix = try PlatonicBridge.loadMatrix(from: URL(fileURLWithPath: (anchor as NSString).expandingTildeInPath), tensorKey: anchorKey, allow1D: true)
        let loadedBank = try PlatonicReasoner.loadTextBank(
            textsURL: URL(fileURLWithPath: (bankPath as NSString).expandingTildeInPath),
            embeddingsURL: URL(fileURLWithPath: (embPath as NSString).expandingTildeInPath),
            eMeansClusters: eMeansClusters
        )
        let queries = try loadedBridge.mapAnchorToText(anchorMatrix, normalize: true)
        let retrieval = try loadedBank.retrieve(queryVectors: queries, topK: topK, nprobe: nprobe)
        let grounded = retrieval.first.map { PlatonicPromptBuilder.buildGroundedPrompt(question: prompt, retrieval: $0) } ?? ""
        let response = PlatonicReasonResponse(
            mode: .inContext,
            answer: grounded,
            retrieval: retrieval,
            bridgeCosine: loadedBridge.metadata.meanCosine,
            bridgeLOORecallAt1: loadedBridge.metadata.leaveOneOutRecallAt1
        )
        try printResult(response)
    }

    private func printResult(_ response: PlatonicReasonResponse) throws {
        if json {
            try printJSON(response)
            return
        }
        print("mode: \(response.mode.rawValue) (bridge cosine=\(String(format: "%.4f", Double(response.bridgeCosine))), LOO R@1=\(String(format: "%.4f", Double(response.bridgeLOORecallAt1))))")
        if let first = response.retrieval.first {
            print("margin: \(String(format: "%.4f", Double(first.confidenceMargin))) coarse=\(first.usedCoarseIndex)")
            for (idx, match) in first.matches.enumerated() {
                print("  [\(idx + 1)] score=\(String(format: "%.4f", Double(match.score))) p=\(String(format: "%.3f", Double(match.probability))) \(match.text)")
            }
        }
        print("\n\(response.answer)")
    }
}

struct PlatonicTrainDecoderSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "train-decoder",
        abstract: "Train a text-only latent prefix decoder (z_jepa -> caption/reasoning) without paired multimodal data"
    )

    @Argument(help: "Model repo id from the local cache, or a local model directory")
    var model: String

    @Option(name: .long, help: "Unpaired text corpus JSONL (strings or {\"text\", \"prompt\"?, \"completion\"?})")
    var texts: String

    @Option(name: .long, help: "Optional precomputed z_jepa embeddings (.safetensors, .npy, or .jsonl)")
    var embeddings: String?

    @Option(name: .long, help: "Optional JEPA LoRA adapter directory used to embed --texts when --embeddings is omitted")
    var jepaAdapter: String?

    @Option(name: .long, help: "Output directory for 0700 latent decoder weights and config")
    var out: String

    @Option(name: .long, help: "Number of continuous latent prefix tokens (default: 4)")
    var prefixLength: Int = 4

    @Option(name: .long, help: "Optional hidden dimension for 2-layer MLP latent projector")
    var hiddenDim: Int?

    @Option(name: .long, help: "Training iterations (default: 50)")
    var iterations: Int = 50

    @Option(name: .long, help: "Batch size (default: 4)")
    var batchSize: Int = 4

    @Option(name: .long, help: "Learning rate (default: 1e-3)")
    var learningRate: Float = 1e-3

    @Option(name: .long, help: "Maximum sequence length (default: 128)")
    var maxSeqLen: Int = 128

    @Option(name: .long, help: "Optional calibrated Gaussian noise sigma injected during latent decoder training")
    var noiseSigma: Float?

    @Flag(name: .long, help: "Print machine-readable JSON report")
    var json: Bool = false

    func validate() throws {
        try PlatonicPromptBuilder.validate(makeRequest())
    }

    func makeRequest() -> PlatonicLatentDecoderTrainRequest {
        var request = PlatonicLatentDecoderTrainRequest(textsPath: texts, output: out)
        request.embeddingsPath = embeddings
        request.jepaAdapterPath = jepaAdapter
        request.prefixLength = prefixLength
        request.projectorHiddenDim = hiddenDim
        request.iterations = iterations
        request.batchSize = batchSize
        request.learningRate = learningRate
        request.maxSeqLen = maxSeqLen
        request.noiseSigma = noiseSigma
        return request
    }

    mutating func run() async throws {
        let modelPath = try PlatonicCLIHelper.resolveModelPath(model)
        let engine = MLXInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        defer { await orchestrator.shutdown() }
        try await orchestrator.loadModel(path: modelPath)
        let report = try await engine.trainPlatonicLatentDecoder(makeRequest())
        if json {
            try printJSON(report)
            return
        }
        print("decoder: \(report.outputDirectory) (prefix=\(report.prefixLength), latentDim=\(report.latentDim), samples=\(report.sampleCount))")
        print("loss: \(report.losses.first ?? .nan) -> \(report.losses.last ?? .nan)")
    }
}

enum PlatonicCLIHelper {
    static func resolveModelPath(_ model: String) throws -> String {
        let expanded = (model as NSString).expandingTildeInPath
        if FileManager.default.fileExists(atPath: expanded) { return expanded }
        if let resolved = ModelCache.resolve(repoId: model)?.path { return resolved }
        throw ValidationError("Model '\(model)' is not in the local cache; run `basalt models download \(model)` first")
    }

    static func printSearchReport(_ report: PlatonicViewSearchReport) {
        print("winner: \(report.winningRecipeId) strategies=\(report.winningStrategyIds.joined(separator: ",")) scenes=\(report.sceneCount) views_per_scene=\(report.viewsPerScene)")
        if let out = report.outputPath { print("output: \(out)") }
        for item in report.candidates {
            let probe = item.probeRecallAt1.map { String(format: " probe_r1=%.3f", $0) } ?? ""
            print(String(
                format: "  %-16s score=%7.4f inv=%.4f sigreg=%.4f epps=%.4f rank=%.2f collapsed=%@%@",
                item.recipeId, item.compositeScore, item.invarianceLoss, item.sigRegLoss,
                item.eppsPulley, item.effectiveRank, item.collapsed ? "yes" : "no", probe
            ))
        }
    }

    static func printBridgeMetadata(_ metadata: PlatonicBridgeMetadata, outputPath: String) {
        print("bridge: [\(metadata.anchorDim), \(metadata.textDim)] (\(metadata.pairCount) pairs, method=\(metadata.method.rawValue)) -> \(outputPath)")
        print(String(format: "mean_cosine: %.4f  LOO_cosine: %.4f", Double(metadata.meanCosine), Double(metadata.leaveOneOutMeanCosine)))
        print(String(format: "R@1: %.4f  R@5: %.4f  R@10: %.4f  LOO_R@1: %.4f  rev_R@1: %.4f",
                     Double(metadata.recallAt1), Double(metadata.recallAt5), Double(metadata.recallAt10),
                     Double(metadata.leaveOneOutRecallAt1), Double(metadata.reverseRecallAt1)))
        print(String(format: "cond: %.3f  rank: %d  effective_rank: %.2f",
                     metadata.conditionNumber, metadata.numericalRank, metadata.effectiveRank))
    }
}
