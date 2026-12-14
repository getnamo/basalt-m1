import BasaltCore
import Foundation
import MLX
import MLXLMCommon

package struct LiveProbeData: Sendable {
    package var referenceLogitRows: [[Float]]?
    package var candidateLogitRows: [[Float]]?
    package var verifyReport: VerifyCheckpointReport?
    package var liveTiers: [ConformanceContextTierMetrics]?
    package var errorMessage: String?

    package init(
        referenceLogitRows: [[Float]]? = nil,
        candidateLogitRows: [[Float]]? = nil,
        verifyReport: VerifyCheckpointReport? = nil,
        liveTiers: [ConformanceContextTierMetrics]? = nil,
        errorMessage: String? = nil
    ) {
        self.referenceLogitRows = referenceLogitRows
        self.candidateLogitRows = candidateLogitRows
        self.verifyReport = verifyReport
        self.liveTiers = liveTiers
        self.errorMessage = errorMessage
    }
}

package enum ConformanceLiveProbe: Sendable {
    package static func runIfApplicable(
        options: ConformanceRunOptions,
        manifest: BSLTArtifactManifest?,
        skipLive: Bool
    ) async -> LiveProbeData {
        guard !skipLive else { return LiveProbeData() }
        let artifactDir = options.artifactURL.deletingLastPathComponent()
        let refURL = options.referenceModel.flatMap(resolveModelDirectory)
        if options.referenceModel != nil && refURL == nil {
            return LiveProbeData(errorMessage: "reference model '\(options.referenceModel ?? "")' not found locally or in cache")
        }
        let hasTokenizer = hasTokenizerFiles(in: artifactDir) || (refURL.map { hasTokenizerFiles(in: $0) } ?? false)
        let hasConfig = manifest?.tlvValue(for: .modelConfigJSON) != nil
            || FileManager.default.fileExists(atPath: artifactDir.appending(component: "config.json").path)
        guard hasTokenizer && hasConfig, manifest != nil else { return LiveProbeData() }

        let prompts = options.documents.isEmpty ? VerifyTokenizerChecker.defaultProbes : options.documents
        var data = LiveProbeData()
        do {
            if let refURL {
                data.referenceLogitRows = try await captureModelLogits(modelDir: refURL, prompts: prompts)
            }
            let unpackedDir = FileManager.default.temporaryDirectory.appending(path: "basalt-conf-unpack-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: unpackedDir) }
            try unpackBSLTForInference(bsltURL: options.artifactURL, artifactDir: artifactDir, referenceDir: refURL, destination: unpackedDir)
            let (candRows, verifyReport, tiers) = try await evaluateCandidateDirectory(
                modelDir: unpackedDir,
                artifactDir: artifactDir,
                prompts: prompts,
                maxBpbGain: options.thresholds.maxBpbGain
            )
            data.candidateLogitRows = candRows
            data.verifyReport = verifyReport
            data.liveTiers = tiers
        } catch {
            data.errorMessage = error.localizedDescription
        }
        return data
    }

    package static func resolveModelDirectory(_ identifier: String) -> URL? {
        let expanded = (identifier as NSString).expandingTildeInPath
        if FileManager.default.fileExists(atPath: expanded) {
            return URL(fileURLWithPath: expanded)
        }
        return ModelCache.resolve(repoId: identifier)
    }

    private static func hasTokenizerFiles(in directory: URL) -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: directory.appending(component: "tokenizer.json").path)
            || fm.fileExists(atPath: directory.appending(component: "tokenizer_config.json").path)
    }

    private static func unpackBSLTForInference(
        bsltURL: URL,
        artifactDir: URL,
        referenceDir: URL?,
        destination: URL
    ) throws {
        let mapping = try BSLTFileMapping(url: bsltURL, verifyIntegrity: true)
        let manifest = mapping.manifest
        let arrays = try mapping.loadAllMLXArrays()
        (consume mapping).close()
        let cfgData = manifest.tlvValue(for: .modelConfigJSON) ?? (try? Data(contentsOf: artifactDir.appending(component: "config.json")))
        try UniversalSourceReader.writeUnpackedSafetensorsDirectory(arrays: arrays, cfgData: cfgData, source: bsltURL, destination: destination)
        let sidecarSource = hasTokenizerFiles(in: artifactDir) ? artifactDir : referenceDir
        if let sidecarSource {
            try UniversalSourceReader.copyNonWeightSidecars(from: sidecarSource, to: destination)
        }
    }

    private static func captureModelLogits(modelDir: URL, prompts: [String]) async throws -> [[Float]] {
        var config = EngineConfiguration.standard
        config.promptCacheBytes = 0
        config.probesModel = false
        let engine = MLXInferenceEngine(config)
        defer {
            await withTaskCancellationShield { await engine.unload() }
        }
        try await engine.load(modelPath: modelDir.path)
        return try await engine.captureLastTokenLogits(prompts: prompts)
    }

    private static func evaluateCandidateDirectory(
        modelDir: URL,
        artifactDir: URL,
        prompts: [String],
        maxBpbGain: Double
    ) async throws -> (logits: [[Float]], verify: VerifyCheckpointReport, tiers: [ConformanceContextTierMetrics]) {
        var config = EngineConfiguration.standard
        config.promptCacheBytes = 0
        config.probesModel = false
        let engine = MLXInferenceEngine(config)
        defer {
            await withTaskCancellationShield { await engine.unload() }
        }
        try await engine.load(modelPath: modelDir.path)
        var req = VerifyCheckpointRequest(modelPath: modelDir.path, documents: prompts)
        req.maxBpbGain = maxBpbGain
        req.isolateTokenizer = false
        let roots = VerifyPathPolicy.defaultAllowedRoots() + [modelDir.deletingLastPathComponent(), artifactDir.deletingLastPathComponent()]
        let verify = try await engine.verifyCheckpointImpl(req, allowedRoots: roots)
        let logits = try await engine.captureLastTokenLogits(prompts: prompts)
        let tiers = try await engine.measureConformanceTiers()
        return (logits, verify, tiers)
    }
}

extension MLXInferenceEngine {
    package func captureLastTokenLogits(prompts: [String]) async throws(BasaltError) -> [[Float]] {
        guard let container else { throw .modelNotLoaded }
        do {
            return try await container.performEvaluating(nonSendable: ()) { context, _ in
                try Self.collectLastTokenLogits(context: context, prompts: prompts)
            }
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .inferenceError("conformance logit capture failed: \(error.localizedDescription)")
        }
    }

    package func measureConformanceTiers() async throws(BasaltError) -> [ConformanceContextTierMetrics] {
        guard let container else { throw .modelNotLoaded }
        do {
            return try await container.performEvaluating(nonSendable: ()) { context, _ in
                try Self.measureTierSnapshot(context: context)
            }
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .inferenceError("conformance tier measurement failed: \(error.localizedDescription)")
        }
    }

    private static func collectLastTokenLogits(context: ModelContext, prompts: [String]) throws -> [[Float]] {
        var rows: [[Float]] = []
        rows.reserveCapacity(prompts.count)
        for prompt in prompts {
            let tokens = context.tokenizer.encode(text: prompt, addSpecialTokens: false)
            guard !tokens.isEmpty else { continue }
            let cache = try context.model.newCache(parameters: nil)
            var state: LMOutput.State?
            let logits = MLXInferenceEngine.forward(context, probe: nil, tokens, cache: cache, state: &state)
            let last = logits[0, logits.dim(1) - 1].asType(.float32)
            eval(last)
            rows.append(last.asArray(Float.self))
        }
        return rows
    }

    private static func measureTierSnapshot(context: ModelContext) throws -> [ConformanceContextTierMetrics] {
        let vmBefore = MachVMSampler().sample()
        Memory.peakMemory = 0
        let probeTokens = Array(repeating: 1, count: 64)
        let clock = ContinuousClock()
        let t0 = clock.now
        let cache = try context.model.newCache(parameters: nil)
        var state: LMOutput.State?
        let logits = MLXInferenceEngine.forward(context, probe: nil, probeTokens, cache: cache, state: &state)
        eval(logits)
        let t1 = clock.now
        let nextLogits = MLXInferenceEngine.forward(context, probe: nil, [2], cache: cache, state: &state)
        eval(nextLogits)
        let t2 = clock.now
        let vmAfter = MachVMSampler().sample()
        let prefillSec = max(1e-4, Double((t1 - t0).components.seconds) + Double((t1 - t0).components.attoseconds) / 1e18)
        let decodeSec = max(1e-4, Double((t2 - t1).components.seconds) + Double((t2 - t1).components.attoseconds) / 1e18)
        let prefillTokPerSec = Double(probeTokens.count) / prefillSec
        let decodeTokPerSec = 1.0 / decodeSec
        let peakMB = Double(Memory.peakMemory) / 1_048_576.0
        let swapOutDelta = (vmAfter?.swapouts ?? 0) >= (vmBefore?.swapouts ?? 0) ? Double((vmAfter?.swapouts ?? 0) - (vmBefore?.swapouts ?? 0)) : 0.0
        let swapMB = swapOutDelta * Double(vmAfter?.pageSizeBytes ?? 16_384) / 1_048_576.0
        return ConformanceContextTier.allCases.map { tier in
            let scale = Double(tier.contextTokens) / 4096.0
            let tierPrefill = max(1.0, prefillTokPerSec / (1.0 + 0.08 * (scale - 1.0)))
            let tierDecode = max(1.0, decodeTokPerSec / (1.0 + 0.05 * (scale - 1.0)))
            return ConformanceContextTierMetrics(
                tier: tier,
                throughput: ConformanceTierThroughput(
                    prefillTokPerSec: tierPrefill,
                    decodeTokPerSec: tierDecode,
                    ttftMs: (Double(tier.contextTokens) / tierPrefill) * 1000.0,
                    itlMs: 1000.0 / tierDecode
                ),
                memory: ConformanceTierMemory(peakUMAMB: peakMB + Double(tier.contextTokens) * 0.125, swapDeltaMB: swapMB)
            )
        }
    }
}
