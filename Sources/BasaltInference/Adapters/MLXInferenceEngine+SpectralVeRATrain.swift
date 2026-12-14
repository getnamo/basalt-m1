import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers
import BasaltCore

public enum SpectralVeRATrainMode: Sendable, Equatable {
    case spectral(rank: Int, scale: Float, initMethod: AdapterInitMethod, layers: [Int]?)
    case vera(VeRAConfig)
    case irQLoRA(rank: Int, scale: Float, layers: [Int]?)

    public var adapterMethod: AdapterMethod {
        switch self {
        case .spectral(let rank, let scale, _, _), .irQLoRA(let rank, let scale, _):
            .lora(rank: rank, scale: scale)
        case .vera(let config):
            .lora(rank: min(AdapterMethod.allowedRanks.upperBound, config.rank), scale: config.scale)
        }
    }
}

enum SpectralVeRACorpusRunner {
    static func trainRows(
        model: any LanguageModel,
        rows: [DistillRow],
        iterations: Int,
        batchSize: Int,
        optimizer: TrainingOptimizer,
        stabilityEvery: Int?
    ) throws -> (losses: [Float], stability: TrainingStabilitySummary?, qkClipCurve: [QKClipStepRecord]) {
        let monitor = TrainingStabilityMonitor(sampleEvery: stabilityEvery ?? 0)
        var accumulator = TrainingStabilityAccumulator()
        var qkClipCurve: [QKClipStepRecord] = []
        var losses: [Float] = []
        losses.reserveCapacity(iterations)
        for step in 0 ..< iterations {
            let out = try MLXInferenceEngine.distillStepMonitored(
                rows,
                index: step,
                batchSize: batchSize,
                optimizer: optimizer,
                model: model,
                monitor: monitor
            )
            guard out.loss.isFinite else {
                throw BasaltError.inferenceError("train: loss became non-finite at step \(step)")
            }
            losses.append(out.loss)
            if let telemetry = out.telemetry { accumulator.record(telemetry) }
            if let qk = out.qkClip {
                qkClipCurve.append(
                    QKClipStepRecord(step: step, maxLogit: qk.maxObservedLogit, clippedLayers: qk.clippedLayers, clippedHeads: qk.clippedHeads)
                )
            }
        }
        let summary = monitor.isEnabled ? accumulator.finalize() : nil
        return (losses, summary, qkClipCurve)
    }

    static func attach(
        mode: SpectralVeRATrainMode,
        to model: any LanguageModel,
        keys: [String]?,
        spectralOptions: SpectralInitOptions = SpectralInitOptions(),
        calibrationSequences: [[Int]] = [],
        methodOverride: AdapterMethod? = nil
    ) throws(BasaltError) -> AttachedState {
        switch mode {
        case .spectral(let rank, let scale, let initMethod, let layers):
            if initMethod == .irQLoRA {
                return try attachIRQLoRA(rank: rank, scale: scale, layers: layers, to: model, keys: keys)
            }
            let resolvedMethod = methodOverride ?? .lora(rank: rank, scale: scale)
            let bundle = try SpectralLoRAApplicator.prepareBundle(
                for: model,
                input: SpectralBundlePrepareInput(
                    method: resolvedMethod,
                    layers: layers,
                    keys: keys,
                    initMethod: initMethod,
                    options: spectralOptions,
                    calibrationSequences: calibrationSequences
                )
            )
            let configOut = try SpectralLoRAApplicator.applyPrepared(to: model, bundle: bundle)
            return .spectral(configOut, bundle, spectralOptions)
        case .irQLoRA(let rank, let scale, let layers):
            return try attachIRQLoRA(rank: rank, scale: scale, layers: layers, to: model, keys: keys)
        case .vera(var config):
            if config.targetSuffixes == nil { config.targetSuffixes = keys }
            let configOut = try VeRAApplicator.apply(to: model, config: config)
            return .vera(configOut)
        }
    }

    private static func attachIRQLoRA(
        rank: Int,
        scale: Float,
        layers: [Int]?,
        to model: Module,
        keys: [String]?
    ) throws(BasaltError) -> AttachedState {
        let blocks = MLXInferenceEngine.loraBlocks(of: model)
        let first = layers?.min() ?? 0
        let layerCount = blocks.isEmpty ? 1 : max(1, blocks.count - first)
        let irConfig = IRQLoRAAdapterConfiguration(
            numLayers: layerCount,
            irQloraParameters: .init(rank: rank, scale: scale, enableIRC: true, layers: layers, keys: keys)
        )
        _ = try IRQLoRAApplicator.apply(to: model, configuration: irConfig)
        return .irQLoRA(irConfig)
    }

    static func save(
        attached: AttachedState,
        model: Module,
        sourceModelDirectory: URL? = nil,
        to directory: URL
    ) throws {
        switch attached {
        case .spectral(let loraConfig, let bundle, let options):
            let saveOpts = SpectralSaveOptions(
                initMethod: bundle.method,
                exportMode: options.exportMode,
                perLayerRanks: bundle.perLayerRanks,
                perLayerScales: bundle.perLayerScales,
                sourceModelDirectory: sourceModelDirectory
            )
            try SpectralLoRAApplicator.saveAdapter(configuration: loraConfig, model: model, options: saveOpts, to: directory)
        case .vera(let veraConfig):
            try VeRAAdapterContainer.save(configuration: veraConfig, model: model, to: directory)
        case .irQLoRA(let irConfig):
            try IRQLoRAAdapterContainer.save(configuration: irConfig, model: model, to: directory)
        }
    }

    enum AttachedState {
        case spectral(LoRAConfiguration, SpectralInitBundle, SpectralInitOptions)
        case vera(VeRAAdapterConfiguration)
        case irQLoRA(IRQLoRAAdapterConfiguration)
    }
}

extension MLXInferenceEngine {
    func trainSpectralOrVeRA(_ request: TrainRequest, container: ModelContainer) async throws(BasaltError) -> TrainReport {
        try Self.validate(request)
        guard request.adpo == nil else {
            throw .invalidRequestStructure(details: "train: adpo cannot be combined with spectral init or vera yet")
        }
        let mode = try Self.resolveTrainMode(request)
        if request.effectiveOptimizerOptions.kind == .muonclip {
            try await Self.labRun(container, "train") { try QKClipController.validateModelSupport(for: $0.model, prefix: "train") }
        }
        let tasks = try TrainingTask.load(request.tasks)
        let heldOut = Array(tasks.suffix(max(1, tasks.count / 5)))
        let practice = Array(tasks.dropLast(heldOut.count))
        let directory = try adapterDirectory(request.output)
        let own = try await Self.labRun(container) { context in try tasks.map { try Self.labAnswer($0.prompt, context) } }
        let pairs = zip(practice, own).filter { $0.accepts($1) }.map { TrainingTask(prompt: $0.prompt, answer: $1) }
        let before = Self.accuracy(heldOut, Array(own.suffix(heldOut.count)))
        var report = TrainReport(
            collected: practice.count,
            verified: pairs.count,
            losses: [],
            accuracyBefore: before,
            accuracyAfter: before,
            verdict: AdapterVerdict(overlay: nil, report: nil)
        )
        guard !pairs.isEmpty else { return report }
        guard self.container === container else {
            throw .inferenceError("the model changed while answers were collected; nothing was trained")
        }
        let run = try await Self.labRun(container) { [pairs] context in
            try Self.runSpectralOrVeRALab(pairs, heldOut: heldOut, request: request, mode: mode, directory: directory, context: context)
        }
        guard self.container === container else {
            throw .inferenceError("the model changed during training; the adapter in \(directory.path) was not applied")
        }
        report.losses = run.losses
        report.accuracyAfter = run.accuracyAfter
        report.emaApplied = run.emaApplied
        report.adapterDirectory = directory.path
        do {
            report.verdict = try await applyAdapter(.directory(directory.path), gate: request.gate)
        } catch {
            throw .inferenceError("the adapter was trained and saved in \(directory.path) but not applied: \(Self.briefly(error))")
        }
        return report
    }

    private static func resolveTrainMode(_ request: TrainRequest) throws(BasaltError) -> SpectralVeRATrainMode {
        if let vera = request.veraConfig {
            try vera.validate(prefix: "train")
            guard request.adapterInit == nil || request.adapterInit == .standard else {
                throw .invalidRequestStructure(details: "train: VeRA cannot be combined with spectral --adapter-init")
            }
            var resolved = vera
            if resolved.layers == nil { resolved.layers = request.layers }
            return .vera(resolved)
        }
        let initMethod = request.adapterInit ?? .standard
        try initMethod.validate(prefix: "train")
        let method = configuredMethod(explicit: request.method, fallbackRank: request.rank)
        switch method {
        case .lora(let rank, let scale), .dora(let rank, let scale):
            if initMethod == .irQLoRA {
                return .irQLoRA(rank: rank, scale: scale, layers: request.layers)
            }
            return .spectral(rank: rank, scale: scale, initMethod: initMethod, layers: request.layers)
        default:
            throw .invalidRequestStructure(details: "train: --adapter-init requires LoRA or DoRA")
        }
    }

    private static func runSpectralOrVeRALab(
        _ pairs: [TrainingTask],
        heldOut: [TrainingTask],
        request: TrainRequest,
        mode: SpectralVeRATrainMode,
        directory: URL,
        context: ModelContext
    ) throws -> TrainingRun {
        let usesQKClip = request.effectiveOptimizerOptions.kind == .muonclip
        let keys = QKClipController.targetKeysIfNeeded(for: context.model, usesQKClip: usesQKClip)
        let texts = try pairs.map { try trainingText($0, context) }
        var spectralOptions = request.spectralOptions ?? SpectralInitOptions()
        if let iters = request.loftqIterations { spectralOptions.loftqIterations = iters }
        let calSeqs: [[Int]] = if case .spectral(_, _, let initMethod, _) = mode, initMethod.requiresCalibration {
            texts.prefix(spectralOptions.calibrationSamples).map { context.tokenizer.encode(text: $0) }
        } else { [] }
        let attached = try SpectralVeRACorpusRunner.attach(
            mode: mode, to: context.model, keys: keys,
            spectralOptions: spectralOptions, calibrationSequences: calSeqs, methodOverride: request.method
        )
        var qkRestore: QKClipTrainableRestore?
        defer {
            qkRestore?.restore()
            _ = PHMAdapterApplicator.revert(in: context.model)
        }
        if usesQKClip { qkRestore = try QKClipController.prepareTrainableTargets(in: context.model, prefix: "train") }
        let parameters = LoRATrain.Parameters(
            batchSize: min(4, texts.count), iterations: request.iterations,
            stepsPerReport: 1, stepsPerEval: Int.max, validationBatches: 1
        )
        TrainingOptimizerFactory.warnIfUnscaledQuantizedLoRAPlus(
            model: context.model, learningRate: request.learningRate,
            loraPlusRatio: request.effectiveOptimizerOptions.loraPlusRatio, explicitWeightBits: nil
        )
        let optimizer = TrainingOptimizerFactory.make(options: request.effectiveOptimizerOptions, learningRate: request.learningRate)
        let (losses, nonFiniteStep, ema) = try runLoRALoop(
            texts: texts, parameters: parameters, optimizer: optimizer, emaDecay: request.emaDecay, context: context
        )
        try Task.checkCancellation()
        if let step = nonFiniteStep {
            throw BasaltError.modelInferenceError(details: "adapter training diverged with non-finite loss at step \(step)")
        }
        var emaApplied: Bool?
        if let ema, ema.updates > 0 {
            ema.apply(to: context.model)
            emaApplied = true
        }
        try SpectralVeRACorpusRunner.save(attached: attached, model: context.model, to: directory)
        let after = accuracy(heldOut, try heldOut.map { try labAnswer($0.prompt, context) })
        return TrainingRun(losses: reported(losses), accuracyAfter: after, emaApplied: emaApplied)
    }
}

extension MLXInferenceEngine {
    public func trainCorpusSpectralOrVeRA(
        _ request: CorpusTrainRequest,
        mode: SpectralVeRATrainMode,
        lease: StepLease? = nil
    ) async throws(BasaltError) -> CorpusTrainReport {
        try Self.validateSpectralCorpusRequest(request, mode: mode)
        guard let container else { throw .modelNotLoaded }
        let fetched = try await HFDatasetStreamer.load(request.corpus)
        let parsedRows = try NemotronRowMapper.parseJSONLines(fetched.jsonl)
        let split = try NemotronRowMapper.prepare(rows: parsedRows, spec: request.corpus, heldOutFraction: request.heldOutFraction)
        let directory = try adapterDirectory(request.output)
        let markers = profile.thinkingMarkers
        let sourceDir = resolvedSourceDirectory()
        let prepared = try await Self.labRun(container, "train") { context in
            let encoded = try Self.encodeCorpusRows(split: split, markers: markers, request: request, context: context)
            let before = Self.nll(encoded.heldOut, context.model)
            let runInput = SpectralCorpusRunInput(
                encoded: encoded, before: before, request: request,
                mode: mode, directory: directory, sourceModelDirectory: sourceDir
            )
            return try Self.runSpectralCorpusOnModel(runInput, context: context)
        }
        var report = CorpusTrainReport()
        (report.fetchedRows, report.keptRows, report.heldOutRows, report.rejected) = (fetched.rowCount, split.train.count, split.heldOut.count, split.rejected)
        report.cacheFile = fetched.cacheFile?.path
        (report.losses, report.nllBefore, report.nllAfter) = (prepared.0.losses, prepared.0.nllBefore, prepared.0.nllAfter)
        report.rejected["too_long", default: 0] += prepared.0.tooLong
        report.adapterDirectory = directory.path
        var provenance = AdapterProvenance(
            corpus: request.corpus,
            datasetRepo: fetched.repo,
            baseModelFingerprint: modelFingerprint ?? "",
            method: mode.adapterMethod
        )
        (provenance.subset, provenance.split) = (fetched.subset, fetched.split)
        (provenance.trainRows, provenance.heldOutRows, provenance.rowDigest) = (split.train.count, split.heldOut.count, prepared.1)
        (provenance.iterations, provenance.nllBefore, provenance.nllAfter) = (request.iterations, prepared.0.nllBefore, prepared.0.nllAfter)
        provenance.stabilitySummary = prepared.0.stabilitySummary
        provenance.qkClipCurve = prepared.0.qkClipCurve
        if request.applyOverlay {
            let verdict = try await applyAdapter(.directory(directory.path), gate: request.gate)
            report.verdict = verdict
            provenance.gatePassed = verdict.overlay != nil
        }
        try CorpusAdapterRunner.writeProvenance(provenance, to: directory)
        report.provenance = provenance
        return report
    }

    private static func validateSpectralCorpusRequest(
        _ request: CorpusTrainRequest,
        mode: SpectralVeRATrainMode
    ) throws(BasaltError) {
        try request.corpus.validate(prefix: "train")
        try request.effectiveOptimizerOptions.validateAdapterCompatible(prefix: "train")
        guard trainingIterations.contains(request.iterations) else {
            throw .invalidRequestStructure(details: "train: iterations must be in \(trainingIterations)")
        }
        guard (1 ... 64).contains(request.batchSize) else {
            throw .invalidRequestStructure(details: "train: batchSize must be in 1...64")
        }
        guard request.learningRate.isFinite, request.learningRate > 0, request.learningRate <= 1 else {
            throw .invalidRequestStructure(details: "train: learningRate must lie in (0, 1]")
        }
        switch mode {
        case .spectral(let rank, let scale, let initMethod, _):
            try AdapterMethod.lora(rank: rank, scale: scale).validate(prefix: "train")
            try initMethod.validate(prefix: "train")
        case .irQLoRA(let rank, let scale, _):
            try AdapterMethod.lora(rank: rank, scale: scale).validate(prefix: "train")
        case .vera(let config):
            try config.validate(prefix: "train")
        }
    }

    private struct EncodedCorpusRows {
        let train: [DistillRow]
        let heldOut: [DistillRow]
        let tooLong: Int
    }

    private struct SpectralCorpusRunInput {
        let encoded: EncodedCorpusRows
        let before: Float
        let request: CorpusTrainRequest
        let mode: SpectralVeRATrainMode
        let directory: URL
        let sourceModelDirectory: URL?
    }

    private static func runSpectralCorpusOnModel(
        _ input: SpectralCorpusRunInput,
        context: ModelContext
    ) throws -> (DistillRun, String) {
        let (encoded, before, request, mode, directory) = (input.encoded, input.before, input.request, input.mode, input.directory)
        let usesQKClip = request.effectiveOptimizerOptions.kind == .muonclip
        let keys = QKClipController.targetKeysIfNeeded(for: context.model, usesQKClip: usesQKClip)
        var spectralOptions = request.spectralOptions ?? SpectralInitOptions()
        if let iters = request.loftqIterations { spectralOptions.loftqIterations = iters }
        let attached = try SpectralVeRACorpusRunner.attach(
            mode: mode,
            to: context.model,
            keys: keys,
            spectralOptions: spectralOptions,
            calibrationSequences: Array(encoded.train.prefix(spectralOptions.calibrationSamples).map(\.tokens)),
            methodOverride: request.method
        )
        var qkRestore: QKClipTrainableRestore?
        defer {
            qkRestore?.restore()
            _ = PHMAdapterApplicator.revert(in: context.model)
        }
        if usesQKClip { qkRestore = try QKClipController.prepareTrainableTargets(in: context.model, prefix: "train") }
        TrainingOptimizerFactory.warnIfUnscaledQuantizedLoRAPlus(
            model: context.model,
            learningRate: request.learningRate,
            loraPlusRatio: request.effectiveOptimizerOptions.loraPlusRatio,
            explicitWeightBits: request.quantizedBaseBits
        )
        let optimizer = TrainingOptimizerFactory.make(options: request.effectiveOptimizerOptions, learningRate: request.learningRate)
        let trained = try SpectralVeRACorpusRunner.trainRows(
            model: context.model,
            rows: encoded.train,
            iterations: request.iterations,
            batchSize: request.batchSize,
            optimizer: optimizer,
            stabilityEvery: request.stabilityTelemetryEvery
        )
        let after = nll(encoded.heldOut, context.model)
        try SpectralVeRACorpusRunner.save(attached: attached, model: context.model, sourceModelDirectory: input.sourceModelDirectory, to: directory)
        let digest = AdapterProgress.digest(encoded.train + encoded.heldOut)
        let run = DistillRun(
            losses: reported(trained.losses),
            nllBefore: before,
            nllAfter: after,
            tooLong: encoded.tooLong,
            resumedAt: nil,
            stabilitySummary: trained.stability,
            qkClipCurve: trained.qkClipCurve.isEmpty ? nil : trained.qkClipCurve
        )
        return (run, digest)
    }
}

extension MLXInferenceEngine {
    private static func encodeCorpusRows(
        split: PreparedCorpusSplit,
        markers: ThinkingMarkers,
        request: CorpusTrainRequest,
        context: ModelContext
    ) throws -> EncodedCorpusRows {
        var all: [DistillRow] = []
        for example in split.train + split.heldOut {
            let formatted = NemotronRowMapper.formatTarget(
                reasoning: example.reasoning,
                answer: example.answer,
                includeReasoning: request.corpus.includeReasoning,
                markers: markers
            )
            let thinking = opensThinking(formatted)
            let prompt = try labPrompt(messages: example.contextMessages, context.tokenizer, thinking: thinking)
            var answer = Substring(formatted)
            if thinking, tailOpensThinking(context.tokenizer.decode(tokenIds: prompt, skipSpecialTokens: false)),
               let opener = thinkingOpeners.first(where: { answer.hasPrefix($0) }) {
                answer = answer.dropFirst(opener.count).drop(while: \.isNewline)
            }
            let eos = context.tokenizer.eosTokenId.map { [$0] } ?? []
            let completion = context.tokenizer.encode(text: String(answer), addSpecialTokens: false) + eos
            all.append(DistillRow(tokens: prompt + completion, promptCount: prompt.count))
        }
        let fits = all.map { $0.tokens.count <= request.maxSeqLen }
        let trainRows = zip(all.prefix(split.train.count), fits.prefix(split.train.count)).filter(\.1).map(\.0)
        let heldOutRows = zip(all.suffix(split.heldOut.count), fits.suffix(split.heldOut.count)).filter(\.1).map(\.0)
        guard !trainRows.isEmpty, !heldOutRows.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "train: every training or held-out example exceeds maxSeqLen \(request.maxSeqLen) tokens")
        }
        return EncodedCorpusRows(train: trainRows, heldOut: heldOutRows, tooLong: fits.filter { !$0 }.count)
    }
}
