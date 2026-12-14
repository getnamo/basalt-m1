import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltInference
import Foundation

extension AdapterInitMethod: ExpressibleByArgument {}
extension SpectralExportMode: ExpressibleByArgument {}

struct SpectralVeRATrainingOptions: ParsableArguments {
    @Option(name: .customLong("adapter-init"), help: "LoRA/DoRA initialization: standard, pissa, olora, loftq, qpissa, ir-qlora, eva, corda-ipm, corda-kpm, or loram")
    var adapterInit: AdapterInitMethod = .standard

    @Option(name: .customLong("loftq-iters"), help: "Alternating SVD+quantization iterations for --adapter-init loftq (1...20, default 5)")
    var loftqIterations: Int = 5

    @Option(name: .customLong("initial-adapter"), help: "Initialize training from an existing residual or spectral adapter directory (SFT, DPO, or GRPO)")
    var initialAdapter: String?

    @Flag(name: .customLong("assume-residual-base"), help: "Allow loading HF PEFT loftq/pissa/olora --initial-adapter without checking quant_aligned_init")
    var assumeResidualBase = false

    @Option(name: .customLong("svd-niter"), help: "Randomized SVD power iterations for PiSSA (0...16, default 4)")
    var svdNiter: Int = 4

    @Option(name: .customLong("eva-samples"), help: "Calibration sequence count for EVA or CorDA (1...512, default 16)")
    var evaSamples: Int = 16

    @Flag(name: .customLong("eva-redistribute-ranks"), help: "Redistribute LoRA ranks across layers from activation explained variance (EVA)")
    var evaRedistributeRanks = false

    @Option(name: .customLong("corda-protected-prompts"), help: "JSONL prompts file preserving knowledge under --adapter-init corda-kpm")
    var cordaProtectedPrompts: String?

    @Flag(name: .customLong("loram-energy-select"), help: "Select DST-II frequency columns by base weight projection energy (--adapter-init loram)")
    var loramEnergySelect = false

    @Option(name: .customLong("spectral-export"), help: "Export mode for spectral init adapters: compensated, svd-compressed, or residual-base")
    var spectralExport: SpectralExportMode = .compensated

    @Option(name: .customLong("vera-rank"), help: "VeRA shared random projection rank r (requires --adapter-method vera or implies vera)")
    var veraRank: Int?

    @Option(name: .customLong("vera-d-initial"), help: "VeRA initial scaling vector d value (default 0.1)")
    var veraDInitial: Float = 0.1

    @Option(name: .customLong("vera-seed"), help: "Deterministic seed for shared frozen VeRA random projections")
    var veraSeed: UInt64 = 42

    var requestsVeRA: Bool {
        veraRank != nil || veraDInitial != 0.1 || veraSeed != 42
    }

    var hasCustomInitOrVeRA: Bool {
        requestsVeRA || adapterInit != .standard || initialAdapter != nil
    }

    func isVeRAMethod(_ adapter: AdapterTrainingOptions) -> Bool {
        adapter.adapterMethod == "vera" || (adapter.adapterMethod == nil && requestsVeRA)
    }

    func validate(
        adapter: AdapterTrainingOptions,
        fallbackRank: Int,
        isPreferenceOrRL: Bool,
        basisOptions: AlternativeBasisTrainingOptions? = nil
    ) throws {
        if !(1 ... 20).contains(loftqIterations) {
            throw ValidationError("--loftq-iters must lie in 1...20")
        }
        if isVeRAMethod(adapter) {
            if initialAdapter != nil {
                throw ValidationError("--initial-adapter cannot be combined with --adapter-method vera")
            }
            try validateVeRA(adapter: adapter, fallbackRank: fallbackRank, basisOptions: basisOptions)
            return
        }
        if requestsVeRA {
            throw ValidationError("--vera-* options require --adapter-method vera")
        }
        if adapterInit != .standard, initialAdapter != nil {
            throw ValidationError("--initial-adapter cannot be combined with --adapter-init \(adapterInit.rawValue)")
        }
        try validateSpectralInit(adapter: adapter, isPreferenceOrRL: isPreferenceOrRL)
    }

    private func validateVeRA(
        adapter: AdapterTrainingOptions,
        fallbackRank: Int,
        basisOptions: AlternativeBasisTrainingOptions? = nil
    ) throws {
        if let method = adapter.adapterMethod, method != "vera" {
            throw ValidationError("--vera-* options require --adapter-method vera")
        }
        try rejectPHMAndOFT(adapter: adapter, prefix: "--adapter-method vera")
        if adapterInit != .standard {
            throw ValidationError("--adapter-method vera cannot be combined with --adapter-init \(adapterInit.rawValue)")
        }
        if adapter.hasImpliedLoRA {
            throw ValidationError("--lora-alpha and --rslora cannot be combined with --adapter-method vera")
        }
        let config = try resolvedVeRAConfig(fallbackRank: fallbackRank, basisOptions: basisOptions)
        do {
            try config.validate(prefix: "vera")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    private func validateSpectralInit(adapter: AdapterTrainingOptions, isPreferenceOrRL: Bool) throws {
        let prefix = "--adapter-init \(adapterInit.rawValue)"
        if adapterInit != .standard {
            if let method = adapter.adapterMethod, method != "lora" && method != "dora" {
                throw ValidationError("\(prefix) requires lora or dora adapter method")
            }
            try rejectPHMAndOFT(adapter: adapter, prefix: prefix)
            if isPreferenceOrRL {
                throw ValidationError("\(prefix) requires SFT (--dataset) or distill training")
            }
        }
        if evaRedistributeRanks && adapterInit != .eva {
            throw ValidationError("--eva-redistribute-ranks requires --adapter-init eva")
        }
        if cordaProtectedPrompts != nil && adapterInit != .cordaKPM {
            throw ValidationError("--corda-protected-prompts requires --adapter-init corda-kpm")
        }
        if loramEnergySelect && adapterInit != .loram {
            throw ValidationError("--loram-energy-select requires --adapter-init loram")
        }
        if spectralExport != .compensated && adapterInit == .standard {
            throw ValidationError("--spectral-export requires a non-standard --adapter-init")
        }
        let options = resolvedSpectralOptions()
        do {
            try options.validate(prefix: "spectral")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    private func rejectPHMAndOFT(adapter: AdapterTrainingOptions, prefix: String) throws {
        let hasOFT = adapter.oftBlockShared || adapter.oftBlockSize != 16
            || adapter.oftParameterization != OrthogonalParameterization.cayley.rawValue
        if hasOFT {
            throw ValidationError("\(prefix) cannot be combined with OFT options")
        }
        if adapter.phmIndependentBasis || adapter.phmDim != 8 {
            throw ValidationError("\(prefix) cannot be combined with PHM options")
        }
        if adapter.hasImpliedQALoRA {
            throw ValidationError("\(prefix) cannot be combined with QA-LoRA options")
        }
    }

    func resolvedSpectralOptions(seed: UInt64 = 42) -> SpectralInitOptions {
        var opts = SpectralInitOptions(
            svdNiter: svdNiter,
            calibrationSamples: evaSamples,
            evaRedistributeRanks: evaRedistributeRanks,
            cordaProtectedPromptsPath: cordaProtectedPrompts,
            loramEnergySelect: loramEnergySelect,
            exportMode: spectralExport
        )
        opts.seed = seed
        opts.loftqIterations = loftqIterations
        return opts
    }

    func resolvedVeRAConfig(
        fallbackRank: Int,
        basisOptions: AlternativeBasisTrainingOptions? = nil
    ) throws -> VeRAConfig {
        let _ = fallbackRank
        let basisSeed = basisOptions?.basisSeed ?? 42
        if veraSeed != 42, basisSeed != 42, veraSeed != basisSeed {
            throw ValidationError("--vera-seed and --basis-seed cannot specify different seeds")
        }
        return VeRAConfig(
            rank: veraRank ?? 256,
            dInitial: veraDInitial,
            scale: basisOptions?.basisScale ?? 1.0,
            seed: veraSeed != 42 ? veraSeed : basisSeed
        )
    }

    func resolveCustomMode(adapter: AdapterTrainingOptions, fallbackRank: Int) throws -> SpectralVeRATrainMode? {
        if adapterInit != .standard {
            let scale = try adapter.resolvedLoRAScale(rank: fallbackRank)
            if adapterInit == .irQLoRA {
                return .irQLoRA(rank: fallbackRank, scale: scale, layers: nil)
            }
            return .spectral(rank: fallbackRank, scale: scale, initMethod: adapterInit, layers: nil)
        }
        return nil
    }
}

extension TrainSubcommand {
    func runSpectralOrVeRACorpus(modelPath: String, dataset: String, mode: SpectralVeRATrainMode) async throws {
        let effectiveLR = try QuantizedLRPolicy.effectiveLearningRate(baseLR: learningRate, weightBits: quantizedBaseBits)
        var request = buildCorpusRequest(
            dataset: dataset,
            method: mode.adapterMethod,
            effectiveLR: effectiveLR,
            outputPath: output,
            applyOverlay: checkGate
        )
        request.loftqIterations = spectral.loftqIterations
        request.spectralOptions = spectral.resolvedSpectralOptions()
        switch mode {
        case .spectral(_, _, let initMethod, _):
            request.adapterInit = initMethod
        case .irQLoRA:
            request.adapterInit = .irQLoRA
        case .vera(let config):
            request.veraConfig = config
        }
        let report = try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, request, mode] in
            let engine = MLXInferenceEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            return try await engine.trainCorpusSpectralOrVeRA(request, mode: mode, lease: nil)
        }
        print("corpus: \(report.fetchedRows) fetched, \(report.keptRows) train, \(report.heldOutRows) held-out")
        print("held-out NLL: \(report.nllBefore.map { String(format: "%.3f", $0) } ?? "-") -> \(report.nllAfter.map { String(format: "%.3f", $0) } ?? "-")")
        if let stability = report.provenance?.stabilitySummary { print(stability.formattedSummaryLine()) }
        print("adapter: \(report.adapterDirectory ?? "-")")
    }
}
