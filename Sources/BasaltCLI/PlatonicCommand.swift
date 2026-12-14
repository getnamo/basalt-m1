import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation
import MLX

extension PlatonicBridgeMethod: ExpressibleByArgument {}
extension PlatonicReasonMode: ExpressibleByArgument {}

struct PlatonicCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "platonic",
        abstract: "Platonic Reasoning: PVS over unpaired text, few-pair linear/Procrustes bridges, and open-world reasoning",
        subcommands: [
            PlatonicGenerateViewsSubcommand.self,
            PlatonicFitBridgeSubcommand.self,
            PlatonicReasonSubcommand.self,
            PlatonicTrainDecoderSubcommand.self,
        ],
        aliases: ["pvs"]
    )
}

struct PlatonicGenerateViewsSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "generate-views",
        abstract: "Run Platonic View Search (PVS) over unpaired domain text and emit GoodViewDataset JSONL"
    )

    @Argument(help: "Model repo id from the local cache, or a local model directory")
    var model: String

    @Option(name: .long, help: "Unpaired domain text corpus (.txt or .jsonl)")
    var corpus: String

    @Option(name: .long, help: "Output GoodViewDataset JSONL path")
    var output: String

    @Option(name: .long, help: "Comma-separated view strategies (structural,causal,counterfactual,multi-scale)")
    var strategies: String?

    @Option(name: .long, help: "Validation scenes scored per candidate strategy (default: 16)")
    var validationScenes: Int = 16

    @Option(name: .long, help: "Maximum corpus passages exported (default: 256)")
    var maxCorpusScenes: Int = 256

    @Option(name: .long, help: "Maximum tokens per view (default: 64)")
    var maxSeqLen: Int = 64

    @Option(name: .long, help: "Maximum generated tokens per view (default: 96)")
    var maxViewTokens: Int = 96

    @Option(name: .long, help: "View generation temperature (default: 0.3)")
    var temperature: Double = 0.3

    @Option(name: .long, help: "Optional probe anchor matrix (.safetensors/.npy/.jsonl)")
    var probeAnchors: String?

    @Option(name: .long, help: "Optional paired probe texts (.txt/.jsonl)")
    var probeTexts: String?

    @Option(name: .long, help: "Deterministic SplitMix64 seed")
    var seed: UInt64 = 42

    @Flag(name: .long, help: "Print machine-readable JSON summary")
    var json: Bool = false

    func validate() throws {
        if let strategies {
            _ = try PlatonicViewStrategy.parseList(strategies, temperature: temperature, maxTokens: maxViewTokens)
        }
        try PlatonicViewSearchCore.validate(makeRequest())
    }

    func makeRequest() throws -> PlatonicViewSearchRequest {
        var request = PlatonicViewSearchRequest(corpusPath: corpus, outputPath: output)
        if let strategies {
            request.strategies = try PlatonicViewStrategy.parseList(strategies, temperature: temperature, maxTokens: maxViewTokens)
        } else {
            request.strategies = PlatonicViewStrategyKind.allCases.map {
                .preset($0, temperature: temperature, maxTokens: maxViewTokens)
            }
        }
        request.validationScenes = validationScenes
        request.maxCorpusScenes = maxCorpusScenes
        request.maxSeqLen = maxSeqLen
        request.seed = seed
        request.probeAnchorsPath = probeAnchors
        request.probeTextsPath = probeTexts
        return request
    }

    mutating func run() async throws {
        let modelPath = try PlatonicCLIHelper.resolveModelPath(model)
        let request = try makeRequest()
        let engine = MLXInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        defer { await orchestrator.shutdown() }
        try await orchestrator.loadModel(path: modelPath)
        let report = try await engine.searchPlatonicViews(request)
        if json {
            try printJSON(report)
            return
        }
        PlatonicCLIHelper.printSearchReport(report)
    }
}

struct PlatonicFitBridgeSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "fit-bridge",
        abstract: "Fit a closed-form Ridge + Procrustes cross-modal bridge on few pairs and save 0700 artifacts"
    )

    @Option(name: .long, help: "Anchor embeddings (.safetensors, .npy, or .jsonl)")
    var anchors: String

    @Option(name: .long, help: "Optional tensor key inside .safetensors anchor file")
    var anchorKey: String?

    @Option(name: .long, help: "Paired text embeddings (.safetensors, .npy, .jsonl) or raw text .jsonl/.txt when --model is set")
    var texts: String

    @Option(name: .long, help: "Optional tensor key inside .safetensors text embeddings file")
    var textKey: String?

    @Option(name: .long, help: "Output directory for 0700 bridge.safetensors and bridge_metadata.json")
    var out: String

    @Option(name: .long, help: "Optional model id/path to embed raw texts when --texts holds strings")
    var model: String?

    @Option(name: .long, help: "Optional JEPA LoRA adapter directory when embedding --texts with --model")
    var adapter: String?

    @Option(name: .long, help: "Solver method: ridge, ridge-procrustes, or procrustes (default: ridge-procrustes)")
    var method: PlatonicBridgeMethod = .ridgeProcrustes

    @Option(name: .long, help: "Ridge regularization lambda >= 0 (default: 1e-3)")
    var lambda: Double = 1e-3

    @Flag(name: .long, help: "L2-normalize centered rows before fitting")
    var normalizeRows: Bool = false

    @Flag(name: .long, help: "Print machine-readable JSON summary")
    var json: Bool = false

    func validate() throws {
        try PlatonicBridgeConfig(method: method, regularization: lambda, normalizeRows: normalizeRows).validate()
        if adapter != nil, model == nil {
            throw ValidationError("--adapter requires --model to embed raw texts")
        }
        if textKey != nil, model != nil {
            throw ValidationError("--text-key cannot be combined with --model (raw text corpus has no tensor keys)")
        }
    }

    mutating func run() async throws {
        let anchorsURL = URL(fileURLWithPath: (anchors as NSString).expandingTildeInPath)
        let anchorMatrix = try PlatonicBridge.loadMatrix(from: anchorsURL, tensorKey: anchorKey)
        let textMatrix = try await loadOrEmbedTexts()
        let config = PlatonicBridgeConfig(method: method, regularization: lambda, normalizeRows: normalizeRows)
        let bridge = try PlatonicBridge.fit(anchors: anchorMatrix, texts: textMatrix, config: config)
        let outURL = URL(fileURLWithPath: (out as NSString).expandingTildeInPath)
        try bridge.save(to: outURL)
        if json {
            try printJSON(bridge.metadata)
            return
        }
        PlatonicCLIHelper.printBridgeMetadata(bridge.metadata, outputPath: outURL.path)
    }

    private func loadOrEmbedTexts() async throws -> MLXArray {
        let rawURL = URL(fileURLWithPath: (texts as NSString).expandingTildeInPath)
        let textsURL = rawURL.resolvingSymlinksInPath()
        guard let model else {
            return try PlatonicBridge.loadMatrix(from: rawURL, tensorKey: textKey)
        }
        let ext = rawURL.pathExtension.isEmpty ? textsURL.pathExtension : rawURL.pathExtension
        let raw = try String(contentsOf: textsURL, encoding: .utf8)
        let strings = try PlatonicViewSearchCore.parseCorpus(raw, pathExtension: ext)
        let modelPath = try PlatonicCLIHelper.resolveModelPath(model)
        let engine = MLXInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        defer { await orchestrator.shutdown() }
        try await orchestrator.loadModel(path: modelPath)
        let vectors = try await engine.embedPlatonicTexts(strings, adapterPath: adapter)
        let width = vectors.first?.count ?? 0
        return MLXArray(vectors.flatMap { $0 }, [vectors.count, width])
    }
}
