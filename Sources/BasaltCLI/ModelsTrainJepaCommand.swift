import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct TrainJepaSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "train-jepa",
        abstract: "Train a JEPA LoRA adapter and projector on a multi-view dataset"
    )

    @Argument(help: "Model repo id from the local cache, or a local model directory")
    var model: String

    @Option(name: .long, help: "JSONL file: one scene per line, a string array or {\"views\": [...]} with at least two views")
    var dataset: String?

    @Option(name: .long, help: "BEIR directory (corpus.jsonl, queries.jsonl, qrels/train.tsv): train on one [query, passage] scene per positive train qrel instead of --dataset")
    var viewsFromQrels: String?

    @Option(name: .long, help: "Unpaired text corpus (.txt or .jsonl): run Platonic View Search (PVS) to generate GoodViewDataset JSONL before training")
    var pvs: String?

    @Option(name: .customLong("pvs-strategies"), help: "Comma-separated PVS strategies (structural,causal,counterfactual,multi-scale)")
    var pvsStrategies: String?

    @Option(name: .customLong("pvs-views-out"), help: "Optional path to save PVS-generated GoodViewDataset JSONL")
    var pvsViewsOut: String?

    @Option(name: .customLong("pvs-validation-scenes"), help: "Validation passages scored per PVS candidate strategy (default: 16)")
    var pvsValidationScenes: Int = 16

    @Option(name: .customLong("pvs-max-scenes"), help: "Maximum passages exported by PVS (default: 256)")
    var pvsMaxScenes: Int = 256

    @Option(name: .customLong("pvs-probe-anchors"), help: "Optional probe anchor matrix (.safetensors/.npy/.jsonl) for PVS alignment scoring")
    var pvsProbeAnchors: String?

    @Option(name: .customLong("pvs-probe-texts"), help: "Optional paired probe texts (.txt/.jsonl) for PVS alignment scoring")
    var pvsProbeTexts: String?

    @Option(name: .long, help: "New output directory for adapters.safetensors and jepa_projector.safetensors (default: ~/.basalt/adapters)")
    var output: String?

    @Option(name: .long, help: "Training iterations")
    var iterations: Int = 100

    @Option(name: .long, help: "LoRA rank")
    var rank: Int = 16

    @Option(name: .long, help: "Maximum tokens per view")
    var maxSeqLen: Int = 64

    @Option(name: .long, help: "Scenes per batch, eight views each")
    var batchSize: Int = 256

    @Option(name: .long, help: "LoRA on the top N transformer layers only (default: every layer)")
    var loraTopLayers: Int?

    @Option(name: .long, help: "Weight of SIGReg on the served embedding (mean-pooled, L2-normalized, centred and scaled per batch); 0 leaves it off")
    var servedSigreg: Float = 0

    @OptionGroup
    var optimizerOptions: OptimizerTrainingOptions

    var optimizer: TrainingOptimizerKind { optimizerOptions.optimizer }

    func validate() throws {
        let sourceCount = [dataset, viewsFromQrels, pvs].compactMap { $0 }.count
        guard sourceCount == 1 else {
            throw ValidationError("Pass exactly one of --dataset, --views-from-qrels, and --pvs")
        }
        try validatePVSOptions()
        do {
            try MLXInferenceEngine.validate(try makeRequest(datasetPath: dataset ?? viewsFromQrels ?? pvs ?? "-"))
        } catch let error as ValidationError {
            throw error
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    private func validatePVSOptions() throws {
        if pvs == nil, (pvsStrategies != nil || pvsViewsOut != nil || pvsProbeAnchors != nil || pvsProbeTexts != nil) {
            throw ValidationError("--pvs-strategies, --pvs-views-out, --pvs-probe-anchors and --pvs-probe-texts require --pvs")
        }
        if let pvsStrategies {
            _ = try PlatonicViewStrategy.parseList(pvsStrategies)
        }
        guard (pvsProbeAnchors != nil) == (pvsProbeTexts != nil) else {
            throw ValidationError("Pass both --pvs-probe-anchors and --pvs-probe-texts together")
        }
        if let pvsCorpus = pvs {
            var preview = PlatonicViewSearchRequest(corpusPath: pvsCorpus, outputPath: pvsViewsOut)
            if let pvsStrategies { preview.strategies = try PlatonicViewStrategy.parseList(pvsStrategies) }
            preview.validationScenes = pvsValidationScenes
            preview.maxCorpusScenes = pvsMaxScenes
            preview.maxSeqLen = maxSeqLen
            preview.probeAnchorsPath = pvsProbeAnchors
            preview.probeTextsPath = pvsProbeTexts
            try PlatonicViewSearchCore.validate(preview)
        }
    }

    static func writeViews(beir directory: String) throws -> String {
        let root = URL(fileURLWithPath: (directory as NSString).expandingTildeInPath)
        func read(_ path: String) throws -> String { try String(contentsOf: root.appending(path: path), encoding: .utf8) }
        let pairs = BEIRData.viewPairs(
            queries: BEIRData.texts(jsonl: try read("queries.jsonl")), corpus: BEIRData.texts(jsonl: try read("corpus.jsonl")),
            qrels: BEIRData.qrels(tsv: try read("qrels/train.tsv")))
        guard !pairs.isEmpty else { throw ValidationError("\(directory)/qrels/train.tsv names no query and passage found in queries.jsonl and corpus.jsonl") }
        let url = FileManager.default.temporaryDirectory.appending(path: "basalt-jepa-views-\(UUID().uuidString).jsonl")
        try BEIRData.jsonLines(pairs).write(to: url, atomically: true, encoding: .utf8)
        print("views: \(pairs.count) query-passage scenes from \(directory) in \(url.path)")
        return url.path
    }

    mutating func run() async throws {
        let modelPath = try PlatonicCLIHelper.resolveModelPath(model)
        let modelURL = URL(fileURLWithPath: modelPath)
        let views = try viewsFromQrels.map(Self.writeViews)
        let pvsTemp = pvs != nil && pvsViewsOut == nil
            ? FileManager.default.temporaryDirectory.appending(path: "basalt-pvs-views-\(UUID().uuidString).jsonl").path
            : nil
        defer {
            if let views { try? FileManager.default.removeItem(atPath: views) }
            if let pvsTemp { try? FileManager.default.removeItem(atPath: pvsTemp) }
        }
        let report: LeJEPATrainReport
        if MLXInferenceEngine.isEmbedderOnlyModel(at: modelURL) {
            guard pvs == nil else {
                throw ValidationError("--pvs requires a generative model; pass --dataset or --views-from-qrels for BERT/encoder embedding models")
            }
            let request = try makeRequest(datasetPath: views ?? dataset ?? "")
            report = try await MLXInferenceEngine.trainEmbedderJEPA(request, modelDirectory: modelURL)
        } else {
            let engine = MLXInferenceEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            let pvsDataset = try await runPVSIfRequested(engine: engine, tempPath: pvsTemp)
            let request = try makeRequest(datasetPath: pvsDataset ?? views ?? dataset ?? "")
            report = try await engine.trainJEPA(request)
        }
        Self.printReport(report)
    }

    private func makeRequest(datasetPath: String) throws -> LeJEPATrainRequest {
        var request = LeJEPATrainRequest(datasetPath: datasetPath, iterations: iterations)
        (request.output, request.rank, request.batchSize, request.maxSeqLen, request.optimizer) = (output, rank, batchSize, maxSeqLen, optimizer)
        (request.loraTopLayers, request.servedSigReg) = (loraTopLayers, servedSigreg)
        request.optimizerOptions = try optimizerOptions.resolve(weightDecay: request.weightDecay)
        return request
    }

    private static func printReport(_ report: LeJEPATrainReport) {
        print("adapter: \(report.adapterDirectory ?? "-")")
        print("projector: \(report.projectorPath ?? "-")")
        print("loss: \(report.losses.first ?? .nan) -> \(report.losses.last ?? .nan)")
        if let served = report.servedSigRegLosses { print("served SIGReg: \(served.first ?? .nan) -> \(served.last ?? .nan)") }
        print("embedding rank: \(report.embeddingRankBefore.map(String.init) ?? "-") -> \(report.embeddingRankAfter.map(String.init) ?? "-")")
        if let before = report.servedEffectiveRankBefore, let after = report.servedEffectiveRankAfter {
            print("served effective rank: \(String(format: "%.2f", before)) -> \(String(format: "%.2f", after))")
        }
        if let before = report.servedEppsPulleyBefore, let after = report.servedEppsPulleyAfter {
            print("served Epps-Pulley: \(String(format: "%.4f", before)) -> \(String(format: "%.4f", after))")
        }
        if let triggered = report.rankCollapseGuardTriggered {
            print("rank-collapse guard: \(triggered ? "triggered" : "ok")")
        }
    }

    private func runPVSIfRequested(engine: MLXInferenceEngine, tempPath: String?) async throws -> String? {
        guard let pvsCorpus = pvs else { return nil }
        let outPath = pvsViewsOut ?? tempPath
        var request = PlatonicViewSearchRequest(corpusPath: pvsCorpus, outputPath: outPath)
        if let pvsStrategies {
            request.strategies = try PlatonicViewStrategy.parseList(pvsStrategies)
        }
        request.validationScenes = pvsValidationScenes
        request.maxCorpusScenes = pvsMaxScenes
        request.maxSeqLen = maxSeqLen
        request.probeAnchorsPath = pvsProbeAnchors
        request.probeTextsPath = pvsProbeTexts
        let report = try await engine.searchPlatonicViews(request)
        PlatonicCLIHelper.printSearchReport(report)
        return outPath
    }
}
