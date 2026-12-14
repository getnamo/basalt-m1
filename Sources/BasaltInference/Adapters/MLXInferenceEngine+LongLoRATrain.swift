import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public struct LongLoRACorpusRequest: Sendable {
    public var corpus: CorpusSourceSpec
    public var rank: Int = 16
    public var longLoRA: LongLoRAConfig
    public var learningRate: Float = 1e-4
    public var iterations: Int = 100
    public var batchSize: Int = 2
    public var maxSeqLen: Int = 2048
    public var optimizerOptions: TrainingOptimizerOptions = TrainingOptimizerOptions()
    public var useDoRA: Bool = false
    public var checkpointEvery: Int = 50
    public var resume: Bool = false
    public var output: String?

    var fineTuneType: LoRAConfiguration.FineTuneType { useDoRA ? .dora : .lora }

    public init(corpus: CorpusSourceSpec, longLoRA: LongLoRAConfig = LongLoRAConfig()) {
        self.corpus = corpus
        self.longLoRA = longLoRA
    }
}

public struct LongLoRACorpusReport: Sendable, Equatable {
    public let losses: [Float]
    public let keptRows: Int
    public let normParamsUnfrozen: Int
    public let embeddingParamsUnfrozen: Int
    public let loraParams: Int
    public let adapterDirectory: String
}

extension MLXInferenceEngine {
    public func trainLongLoRA(_ request: LongLoRACorpusRequest) async throws(BasaltError) -> LongLoRACorpusReport {
        guard let container else { throw .modelNotLoaded }
        try request.corpus.validate(prefix: "longlora")
        try request.longLoRA.validate(prefix: "longlora")
        guard Self.trainingRanks.contains(request.rank) else {
            throw .invalidRequestStructure(details: "longlora: rank must be in \(Self.trainingRanks)")
        }
        guard Self.trainingIterations.contains(request.iterations) else {
            throw .invalidRequestStructure(details: "longlora: iterations must be in \(Self.trainingIterations)")
        }
        guard (1 ... 64).contains(request.batchSize) else {
            throw .invalidRequestStructure(details: "longlora: batchSize must be in 1...64")
        }
        guard request.learningRate.isFinite, request.learningRate > 0, request.learningRate <= 1 else {
            throw .invalidRequestStructure(details: "longlora: learningRate must be in (0, 1]")
        }
        try request.optimizerOptions.validateAdapterCompatible(prefix: "longlora")
        let hints = modelFacts.coDesignHints
        try await Self.labRun(container, "longlora support check") { context in
            guard CoDesignModelGraph(context.model, hints: hints) != nil else {
                throw BasaltError.invalidRequestStructure(details: "longlora: --longlora-group-size requires dense attention layers and refuses this model architecture")
            }
        }
        let fetched = try await HFDatasetStreamer.load(
            request.corpus,
            transport: URLSessionCorpusTransport(),
            home: FileManager.default.homeDirectoryForCurrentUser,
            environment: ProcessInfo.processInfo.environment
        )
        let parsed = try NemotronRowMapper.parseJSONLines(fetched.jsonl)
        let split = try NemotronRowMapper.prepare(rows: parsed, spec: request.corpus, heldOutFraction: 0.1)
        let directory = try resolveLongLoRAOutput(request.output, resume: request.resume)
        let checkpointDir = (request.checkpointEvery > 0 || request.resume) ? directory.appending(component: "checkpoint") : nil
        let markers = profile.thinkingMarkers
        return try await Self.labRun(container, "longlora train") { [request, split, markers, directory, hints, checkpointDir] context in
            let sequences = try Self.prepareLongLoRASequences(
                rows: split.train, maxSeqLen: request.maxSeqLen,
                includeReasoning: request.corpus.includeReasoning, markers: markers, context: context)
            let config = try Self.attachLoRA(to: context.model, rank: request.rank, fineTuneType: request.fineTuneType)
            defer { Self.detachLoRA(from: context.model) }
            let schedule = LongLoRATrainSchedule(
                learningRate: request.learningRate, steps: request.iterations, batchSize: request.batchSize,
                optimizerOptions: request.optimizerOptions, checkpointEvery: request.checkpointEvery, resume: request.resume)
            let outcome = try LongLoRATrainer.train(
                model: context.model, sequences: sequences, config: request.longLoRA,
                schedule: schedule, hints: hints, checkpointDirectory: checkpointDir)
            try Self.saveLongLoRAAdapter(config, model: context.model, to: directory)
            return LongLoRACorpusReport(
                losses: outcome.losses,
                keptRows: sequences.count,
                normParamsUnfrozen: outcome.normParamsUnfrozen,
                embeddingParamsUnfrozen: outcome.embeddingParamsUnfrozen,
                loraParams: outcome.loraParams,
                adapterDirectory: directory.path
            )
        }
    }

    private func resolveLongLoRAOutput(_ output: String?, resume: Bool) throws(BasaltError) -> URL {
        guard resume else { return try adapterDirectory(output) }
        guard let output else {
            throw .invalidRequestStructure(details: "longlora: --resume requires --output pointing to the interrupted adapter directory")
        }
        let directory = URL(fileURLWithPath: (output as NSString).expandingTildeInPath)
        try refuseInsideModel(directory)
        return directory
    }

    private static func prepareLongLoRASequences(
        rows: [CorpusExample],
        maxSeqLen: Int,
        includeReasoning: Bool,
        markers: ThinkingMarkers,
        context: ModelContext
    ) throws -> [MLXArray] {
        var encoded: [MLXArray] = []
        for example in rows {
            let formatted = NemotronRowMapper.formatTarget(
                reasoning: example.reasoning, answer: example.answer, includeReasoning: includeReasoning, markers: markers)
            let thinking = opensThinking(formatted)
            let prompt = try labPrompt(messages: example.contextMessages, context.tokenizer, thinking: thinking)
            let eos = context.tokenizer.eosTokenId.map { [$0] } ?? []
            let tokens = prompt + context.tokenizer.encode(text: formatted, addSpecialTokens: false) + eos
            if tokens.count >= 2, tokens.count <= maxSeqLen {
                encoded.append(MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count))
            }
        }
        guard !encoded.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "longlora: no training sequences fit maxSeqLen \(maxSeqLen)")
        }
        return encoded
    }

    package static func saveLongLoRAAdapter(_ configuration: LoRAConfiguration, model: Module, to directory: URL) throws {
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            try JSONEncoder().encode(configuration).write(to: directory.appending(component: "adapter_config.json"))
            let allTrainable = model.trainableParameters().flattened()
            let isLoRAParam: (String) -> Bool = {
                $0.hasSuffix(".lora_a") || $0.hasSuffix(".lora_b") || $0.hasSuffix(".m")
            }
            let loraOnly = Dictionary(uniqueKeysWithValues: allTrainable.filter { isLoRAParam($0.0) })
            try MLX.save(arrays: loraOnly, url: directory.appending(component: "adapters.safetensors"))
            let extra = Dictionary(uniqueKeysWithValues: allTrainable.filter { !isLoRAParam($0.0) })
            if !extra.isEmpty {
                try MLX.save(arrays: extra, url: directory.appending(component: LongLoRAAdapterContainer.extraWeightsFile))
            }
        }
    }
}
