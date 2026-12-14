import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltInference
import Foundation

struct KVCoDesignServeOptions: ParsableArguments {
    @Flag(
        name: .customLong("shared-a-kv"),
        help: "Share frozen-A LoRA prefill KV states across multiple adapters with distinct B heads"
    )
    var sharedALoRAKV = false

    @Flag(
        name: .customLong("shared-a-kv-approx"),
        help: "Allow Shared-A prefix KV reuse even when Q/O/MLP projections differ across adapters (approximate)"
    )
    var sharedALoRAApprox = false

    @Flag(
        name: .customLong("patch-kv"),
        help: "Enable analytical PatchKV weight-space compensation on KV compression or adapter prefill deltas"
    )
    var patchKV = false

    @Option(
        name: .customLong("patch-kv-lambda"),
        help: "Ridge regularization lambda for analytical PatchKV patching in (0, 100] (default 1e-3)"
    )
    var patchKVLambda: Float = PatchKVConfig.defaultRidgeLambda

    @Option(
        name: .customLong("patch-kv-rank"),
        help: "Optional low-rank SVD cap (1...512) for analytical PatchKV weight patches"
    )
    var patchKVRank: Int?

    func validate() throws {
        do {
            _ = try resolveConfig()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    func resolveConfig() throws(BasaltError) -> PEFTKVCoDesignConfig {
        let patchConfig = patchKV ? PatchKVConfig(ridgeLambda: patchKVLambda, patchRank: patchKVRank) : nil
        let config = PEFTKVCoDesignConfig(sharedALoRAKV: sharedALoRAKV, sharedALoRAApprox: sharedALoRAApprox, patchKV: patchConfig)
        try config.validate(prefix: "serve")
        return config
    }

    func configure(_ configuration: inout EngineConfiguration) {
        let patchConfig = patchKV ? PatchKVConfig(ridgeLambda: patchKVLambda, patchRank: patchKVRank) : nil
        configuration.peftKVCoDesign = PEFTKVCoDesignConfig(sharedALoRAKV: sharedALoRAKV, sharedALoRAApprox: sharedALoRAApprox, patchKV: patchConfig)
    }
}

struct LongLoRACoDesignOptions: ParsableArguments {
    @Option(
        name: .customLong("longlora-group-size"),
        help: "Enable LongLoRA shifted sparse attention (S2-Attn) with this even token group size (2...131072)"
    )
    var longLoRAGroupSize: Int?

    @Flag(
        name: .customLong("longlora-unfreeze-norms"),
        inversion: .prefixedNo,
        help: "Unfreeze normalization layers during LongLoRA training (default true when --longlora-group-size is set)"
    )
    var longLoRAUnfreezeNorms = true

    @Flag(
        name: .customLong("longlora-unfreeze-embeddings"),
        help: "Also unfreeze embedding weights during LongLoRA training"
    )
    var longLoRAUnfreezeEmbeddings = false

    func validate() throws {
        do {
            _ = try resolveConfig()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    func resolveConfig() throws(BasaltError) -> LongLoRAConfig? {
        guard let longLoRAGroupSize else { return nil }
        let config = LongLoRAConfig(
            groupSize: longLoRAGroupSize,
            unfreezeNorms: longLoRAUnfreezeNorms,
            unfreezeEmbeddings: longLoRAUnfreezeEmbeddings
        )
        try config.validate(prefix: "train")
        return config
    }
}

extension TrainSubcommand {
    func runLongLoRACorpus(modelPath: String, dataset: String, longLoRA: LongLoRAConfig, method: AdapterMethod?) async throws {
        let useDoRA: Bool
        switch method {
        case nil, .lora: useDoRA = false
        case .dora: useDoRA = true
        default:
            throw ValidationError("--longlora-group-size supports --adapter-method lora or dora")
        }
        let effectiveLR = try QuantizedLRPolicy.effectiveLearningRate(baseLR: learningRate, weightBits: quantizedBaseBits)
        var corpus = CorpusSourceSpec(source: dataset, subset: subset, split: split, maxRows: maxRows, includeReasoning: includeReasoning)
        corpus.minPassRate = minPassRate
        corpus.seed = seed
        var request = LongLoRACorpusRequest(corpus: corpus, longLoRA: longLoRA)
        request.rank = rank
        request.learningRate = effectiveLR
        request.iterations = iterations
        request.batchSize = batchSize
        request.maxSeqLen = maxSeqLen
        request.optimizerOptions = optimizerOptions.buildOptions()
        request.useDoRA = useDoRA
        request.checkpointEvery = checkpointEvery
        request.resume = resume
        request.output = output
        let report = try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, request] in
            let engine = MLXInferenceEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            return try await engine.trainLongLoRA(request)
        }
        print("longlora: rows=\(report.keptRows) norms=\(report.normParamsUnfrozen) embeds=\(report.embeddingParamsUnfrozen) lora=\(report.loraParams)")
        print("adapter: \(report.adapterDirectory)")
    }
}
