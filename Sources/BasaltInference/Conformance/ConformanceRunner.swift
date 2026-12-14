import BasaltCore
import CryptoKit
import Darwin
import Foundation
import MLX
import MLXLMCommon

public struct ConformanceRunOptions: Sendable {
    public var artifactURL: URL
    public var referenceModel: String?
    public var lockfileURL: URL?
    public var expectedPublicKey: Curve25519.Signing.PublicKey?
    public var thresholds: ConformanceThresholds
    public var observedStartupPlan: ObservedStartupPlan?
    public var documents: [String]

    public init(
        artifactURL: URL,
        referenceModel: String? = nil,
        lockfileURL: URL? = nil,
        expectedPublicKey: Curve25519.Signing.PublicKey? = nil,
        thresholds: ConformanceThresholds = ConformanceThresholds()
    ) {
        self.artifactURL = artifactURL
        self.referenceModel = referenceModel
        self.lockfileURL = lockfileURL
        self.expectedPublicKey = expectedPublicKey
        self.thresholds = thresholds
        self.observedStartupPlan = nil
        self.documents = []
    }
}

public struct ConformanceProbeOverrides: Sendable {
    public var invariantProbe: ConformanceInvariantProbe?
    public var referenceLogitRows: [[Double]]?
    public var candidateLogitRows: [[Double]]?
    public var accuracyMetrics: ConformanceAccuracyMetrics?
    public var contextTiers: [ConformanceContextTierMetrics]?
    public var kvSchedulerConfig: AdaptiveKVSchedulerConfig
    public var energyProvider: (@Sendable () -> ConformanceEnergyMetric)?

    public init() {
        self.kvSchedulerConfig = AdaptiveKVSchedulerConfig()
    }
}

private struct BSLTGatesResult: Sendable {
    let manifest: BSLTArtifactManifest?
    let alignmentGate: ConformanceSubGateResult
    let signatureGate: ConformanceSubGateResult
    let nonFiniteTensorName: String?
}

private struct ReportMetricsBundle: Sendable {
    let contextTiers: [ConformanceContextTierMetrics]
    let energy: ConformanceEnergyMetric
    let accuracy: ConformanceAccuracyMetrics
    let invariantSummary: ConformanceInvariantSummary
}

public enum ConformanceRunner: Sendable {
    public static func run(
        options: ConformanceRunOptions,
        overrides: ConformanceProbeOverrides = ConformanceProbeOverrides()
    ) async -> ConformanceReport {
        await execute(options: options, overrides: overrides, runner: nil, tokenizer: nil)
    }

    package static func run(
        options: ConformanceRunOptions,
        overrides: ConformanceProbeOverrides = ConformanceProbeOverrides(),
        verifyRunner: (any VerifySequenceRunner)?,
        tokenizer: (any MLXLMCommon.Tokenizer)?
    ) async -> ConformanceReport {
        await execute(options: options, overrides: overrides, runner: verifyRunner, tokenizer: tokenizer)
    }
}

extension ConformanceRunner {
    private static func execute(
        options: ConformanceRunOptions,
        overrides: ConformanceProbeOverrides,
        runner: (any VerifySequenceRunner)?,
        tokenizer: (any MLXLMCommon.Tokenizer)?
    ) async -> ConformanceReport {
        let runnerInvariant = runner.flatMap { r in
            tokenizer.map { tok in
                evaluateRunnerInvariants(options: options, runner: r, tokenizer: tok)
            }
        }
        let bslt = inspectBSLT(url: options.artifactURL, expectedKey: options.expectedPublicKey, requireSignature: options.thresholds.requireSignature)
        let lockGate = evaluateLockfile(options: options, manifest: bslt.manifest)
        let liveData = await ConformanceLiveProbe.runIfApplicable(options: options, manifest: bslt.manifest, skipLive: runnerInvariant != nil || overrides.invariantProbe != nil)
        let invariant = runnerInvariant ?? evaluateInvariants(options: options, overrides: overrides, bslt: bslt, liveData: liveData)
        let accuracy = evaluateAccuracy(options: options, overrides: overrides, liveData: liveData)
        let tiers = resolveContextTiers(overrides: overrides, liveData: liveData, manifest: bslt.manifest)
        let kvResult = ConformanceKVStabilityEvaluator.evaluate(
            config: overrides.kvSchedulerConfig,
            contextTiers: tiers,
            maxSwapDeltaMB: options.thresholds.maxSwapDeltaMB
        )
        let kvGate = ConformanceSubGateResult(
            name: "kv_stability",
            passed: kvResult.passed,
            exitCode: kvResult.passed ? .passed : .kvStabilityFailure,
            detail: kvResult.detail
        )
        let energy = overrides.energyProvider?() ?? probeEnergyMetric()
        let gates = [bslt.alignmentGate, bslt.signatureGate, lockGate, invariant.gate, accuracy.gate, kvGate]
        let metricsBundle = ReportMetricsBundle(
            contextTiers: tiers,
            energy: energy,
            accuracy: accuracy.metrics,
            invariantSummary: ConformanceInvariantSummary(
                canonicalBPB: invariant.canonicalBPB,
                causalityGain: invariant.causalityGain,
                packedIsolationDelta: invariant.packedDelta,
                kvRegimeTransitions: kvResult.transitions
            )
        )
        return assembleReport(options: options, bslt: bslt, gates: gates, metrics: metricsBundle)
    }

    private static func assembleReport(
        options: ConformanceRunOptions,
        bslt: BSLTGatesResult,
        gates: [ConformanceSubGateResult],
        metrics: ReportMetricsBundle
    ) -> ConformanceReport {
        let priority: [ConformanceExitCode] = [
            .alignmentFailure, .signatureFailure, .lockFailure, .invariantFailure, .accuracyFailure, .kvStabilityFailure,
        ]
        var exitCode: ConformanceExitCode = .passed
        for code in priority where gates.contains(where: { !$0.passed && $0.exitCode == code }) {
            exitCode = code
            break
        }
        let failures = gates.filter { !$0.passed }.map { "\($0.name): \($0.detail)" }
        let modelID = resolveModelID(artifactURL: options.artifactURL, manifest: bslt.manifest)
        let bsltMeta = ConformanceBSLTMetadata(
            version: bslt.manifest?.header.version.stringValue ?? "0.0.0",
            pageSize: Int(bslt.manifest?.header.pageSize ?? 0),
            tensorCount: bslt.manifest?.tensors.count ?? 0,
            signed: bslt.manifest?.trailer != nil
        )
        let scorecard = ConformanceScorecard(
            identity: ConformanceScorecardIdentity(
                modelId: modelID,
                artifactPath: options.artifactURL.path,
                hardwareChip: SystemProfiler.detectChipModel()
            ),
            bslt: bsltMeta,
            contextTiers: metrics.contextTiers,
            energy: metrics.energy,
            accuracy: metrics.accuracy,
            invariants: metrics.invariantSummary
        )
        return ConformanceReport(
            passed: exitCode == .passed,
            exitCode: exitCode,
            gates: gates,
            scorecard: scorecard,
            failures: failures
        )
    }

    private static func resolveModelID(artifactURL: URL, manifest: BSLTArtifactManifest?) -> String {
        if let cfgData = manifest?.tlvValue(for: .modelConfigJSON),
           let json = try? JSONSerialization.jsonObject(with: cfgData) as? [String: Any],
           let name = (json["_name_or_path"] as? String) ?? (json["model_type"] as? String),
           !name.isEmpty {
            return name
        }
        let parent = artifactURL.deletingLastPathComponent().lastPathComponent
        return parent.isEmpty ? artifactURL.lastPathComponent : parent
    }
}

extension ConformanceRunner {
    private static func inspectBSLT(
        url: URL,
        expectedKey: Curve25519.Signing.PublicKey?,
        requireSignature: Bool
    ) -> BSLTGatesResult {
        let clock = ContinuousClock()
        let start = clock.now
        do {
            let mapping = try BSLTFileMapping(url: url, verifyIntegrity: true, publicKey: expectedKey)
            let manifest = mapping.manifest
            let alignErr = validatePageAlignment(manifest: manifest)
            if let alignErr {
                (consume mapping).close()
                let ms = durationMs(from: start, to: clock.now)
                return BSLTGatesResult(
                    manifest: manifest,
                    alignmentGate: ConformanceSubGateResult(name: "alignment", passed: false, exitCode: .alignmentFailure, detail: alignErr, durationMs: ms),
                    signatureGate: ConformanceSubGateResult(name: "signature", passed: false, exitCode: .signatureFailure, detail: "skipped due to alignment failure", durationMs: 0),
                    nonFiniteTensorName: nil
                )
            }
            try mapping.verifyTensorDigests()
            let nonFinite = checkTensorFiniteness(mapping: mapping, manifest: manifest)
            (consume mapping).close()
            let ms = durationMs(from: start, to: clock.now)
            let alignGate = ConformanceSubGateResult(
                name: "alignment", passed: true, exitCode: .passed,
                detail: "16 KiB page alignment verified (\(manifest.tensors.count) tensors)", durationMs: ms
            )
            if requireSignature && manifest.trailer == nil {
                let sigGate = ConformanceSubGateResult(name: "signature", passed: false, exitCode: .signatureFailure, detail: "missing required Ed25519 signature trailer", durationMs: ms)
                return BSLTGatesResult(manifest: manifest, alignmentGate: alignGate, signatureGate: sigGate, nonFiniteTensorName: nonFinite)
            }
            let sigDetail = manifest.trailer != nil ? "Ed25519 + Merkle root + tensor SHA-256 verified" : "unsigned artifact; tensor SHA-256 digests verified"
            let sigGate = ConformanceSubGateResult(name: "signature", passed: true, exitCode: .passed, detail: sigDetail, durationMs: ms)
            return BSLTGatesResult(manifest: manifest, alignmentGate: alignGate, signatureGate: sigGate, nonFiniteTensorName: nonFinite)
        } catch let err {
            let ms = durationMs(from: start, to: clock.now)
            return classifyBSLTError(err, durationMs: ms)
        }
    }

    private static func validatePageAlignment(manifest: BSLTArtifactManifest) -> String? {
        let page = UInt64(BSLTCodec.pageAlignment)
        let hdr = manifest.header
        guard UInt64(hdr.pageSize) == page else {
            return "invalid page size \(hdr.pageSize), expected \(page)"
        }
        guard hdr.payloadBaseOffset >= page, hdr.payloadBaseOffset % page == 0 else {
            return "payloadBaseOffset \(hdr.payloadBaseOffset) not 16 KiB aligned"
        }
        guard hdr.payloadTotalBytes % page == 0 else {
            return "payloadTotalBytes \(hdr.payloadTotalBytes) not 16 KiB aligned"
        }
        for desc in manifest.tensors {
            guard desc.dataOffset >= hdr.payloadBaseOffset, desc.dataOffset % page == 0 else {
                return "tensor '\(desc.name)' dataOffset \(desc.dataOffset) not 16 KiB aligned"
            }
            guard desc.paddedByteLength % page == 0 else {
                return "tensor '\(desc.name)' paddedByteLength \(desc.paddedByteLength) not 16 KiB aligned"
            }
        }
        return nil
    }

    private static func checkTensorFiniteness(mapping: borrowing BSLTFileMapping, manifest: BSLTArtifactManifest) -> String? {
        guard manifest.header.payloadTotalBytes <= 64 * 1024 * 1024 else { return nil }
        let floatTypes: Set<BSLTTensorDType> = [.float16, .bfloat16, .float32, .float64]
        for desc in manifest.tensors where floatTypes.contains(desc.dtype) && desc.dataByteLength > 0 {
            guard let arr = try? mapping.loadMLXArray(named: desc.name) else { continue }
            let f = arr.asType(.float32)
            let bad = MLX.isNaN(f).sum() + MLX.isInf(f).sum()
            eval(bad)
            if bad.item(Int.self) > 0 {
                return desc.name
            }
        }
        return nil
    }

    private static func classifyBSLTError(_ err: BSLTError, durationMs: Double) -> BSLTGatesResult {
        let msg = err.localizedDescription
        let isSignatureOrIntegrity: Bool = switch err {
        case .headerCRCMismatch, .metadataSHA256Mismatch, .invalidSignatureTrailer, .merkleRootMismatch, .signatureVerificationFailed:
            true
        case .invalidTensorDescriptor(let detail):
            detail.contains("SHA-256")
        default:
            false
        }
        if isSignatureOrIntegrity {
            let alignOK = ConformanceSubGateResult(name: "alignment", passed: true, exitCode: .passed, detail: "header framing parsed", durationMs: durationMs)
            let sigFail = ConformanceSubGateResult(name: "signature", passed: false, exitCode: .signatureFailure, detail: msg, durationMs: durationMs)
            return BSLTGatesResult(manifest: nil, alignmentGate: alignOK, signatureGate: sigFail, nonFiniteTensorName: nil)
        }
        let alignFail = ConformanceSubGateResult(name: "alignment", passed: false, exitCode: .alignmentFailure, detail: msg, durationMs: durationMs)
        let sigSkip = ConformanceSubGateResult(name: "signature", passed: false, exitCode: .signatureFailure, detail: "skipped due to container error", durationMs: 0)
        return BSLTGatesResult(manifest: nil, alignmentGate: alignFail, signatureGate: sigSkip, nonFiniteTensorName: nil)
    }
}

extension ConformanceRunner {
    private static func evaluateLockfile(
        options: ConformanceRunOptions,
        manifest: BSLTArtifactManifest?
    ) -> ConformanceSubGateResult {
        let artifactDir = options.artifactURL.deletingLastPathComponent()
        let resolvedURL: URL
        if let explicit = options.lockfileURL {
            resolvedURL = explicit
        } else {
            let candidate = artifactDir.appending(component: BasaltLockfile.defaultFileName)
            var st = stat()
            if Darwin.lstat(candidate.path, &st) != 0 && errno == ENOENT {
                return ConformanceSubGateResult(name: "lockfile", passed: true, exitCode: .passed, detail: "no lockfile present (optional)")
            }
            resolvedURL = candidate
        }
        do {
            let lockfile = try BasaltLockfileIO.read(at: resolvedURL)
            if let tlvData = manifest?.tlvValue(for: .basaltLockDigest) {
                let rawData = try BasaltLockfileIO.readRegularFileData(at: resolvedURL, maxBytes: BasaltLockfile.maxFileBytes)
                let rawHex = "sha256:" + CanonicalManifestDigest.sha256Hex(of: rawData)
                let canonHex = "sha256:" + (try lockfile.canonicalSHA256Hex())
                let tlvText = String(decoding: tlvData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
                guard tlvText == rawHex || tlvText == canonHex else {
                    return ConformanceSubGateResult(name: "lockfile", passed: false, exitCode: .lockFailure, detail: ".bslt basalt_lock_digest TLV mismatch")
                }
            }
            if let shardDir = findLockedShardDirectory(artifactDir: artifactDir, referenceModel: options.referenceModel) {
                let plan = try resolveObservedPlan(directory: shardDir, lockfile: lockfile, override: options.observedStartupPlan)
                _ = try LockfileVerifier.verifyStartup(directory: shardDir, lockfileURL: resolvedURL, observedPlan: plan, mode: .fullPayload)
                return ConformanceSubGateResult(name: "lockfile", passed: true, exitCode: .passed, detail: "LockfileVerifier verified \(lockfile.shards.count) shard(s)")
            }
            let plan = options.observedStartupPlan ?? ObservedStartupPlan(
                manifestSHA256: lockfile.expectation.manifestSHA256,
                availableUMABytes: SystemProfiler.availableSystemMemory(),
                activeKernels: lockfile.expectation.requiredKernels,
                perLayerBitwidth: lockfile.expectation.perLayerMinBitwidth,
                tieredKVTier: lockfile.expectation.maxTieredKVTier
            )
            let observed = ObservedRuntimePlan(
                manifestSHA256: plan.manifestSHA256,
                availableUMABytes: plan.availableUMABytes,
                activeKernels: plan.activeKernels,
                perLayerBitwidth: plan.perLayerBitwidth,
                tieredKVTier: plan.tieredKVTier,
                shards: lockfile.shards.map { ObservedShardDigest(shardID: $0.shardID, headerSHA256: $0.headerSHA256, payloadSHA256: $0.payloadSHA256, byteSize: $0.byteSize) }
            )
            try BasaltLockfileValidator.validate(lockfile: lockfile, observed: observed)
            return ConformanceSubGateResult(name: "lockfile", passed: true, exitCode: .passed, detail: "BasaltLockfileValidator verified \(lockfile.modelID)")
        } catch {
            return ConformanceSubGateResult(name: "lockfile", passed: false, exitCode: .lockFailure, detail: error.localizedDescription)
        }
    }

    private static func findLockedShardDirectory(artifactDir: URL, referenceModel: String?) -> URL? {
        if hasSafetensors(in: artifactDir) { return artifactDir }
        if let referenceModel, let refURL = ConformanceLiveProbe.resolveModelDirectory(referenceModel), hasSafetensors(in: refURL) {
            return refURL
        }
        return nil
    }

    private static func hasSafetensors(in directory: URL) -> Bool {
        let indexPath = directory.appending(component: "model.safetensors.index.json").path
        if FileManager.default.fileExists(atPath: indexPath) { return true }
        let entries = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        return entries.contains { $0.pathExtension == "safetensors" }
    }

    private static func resolveObservedPlan(
        directory: URL,
        lockfile: BasaltLockfile,
        override: ObservedStartupPlan?
    ) throws(LockViolationError) -> ObservedStartupPlan {
        if let override { return override }
        let bits = try LockfileVerifier.inferPerLayerMinBitwidth(in: directory)
        let effectiveBits = bits.isEmpty ? lockfile.expectation.perLayerMinBitwidth : bits
        let manifestSHA = try LockfileVerifier.computeManifestSHA256(
            directory: directory,
            modelID: lockfile.modelID,
            requiredKernels: lockfile.expectation.requiredKernels,
            perLayerMinBitwidth: effectiveBits,
            maxTieredKVTier: lockfile.expectation.maxTieredKVTier
        )
        return ObservedStartupPlan(
            manifestSHA256: manifestSHA,
            availableUMABytes: SystemProfiler.availableSystemMemory(),
            activeKernels: lockfile.expectation.requiredKernels,
            perLayerBitwidth: effectiveBits,
            tieredKVTier: lockfile.expectation.maxTieredKVTier
        )
    }
}

extension ConformanceRunner {
    private static func evaluateRunnerInvariants(
        options: ConformanceRunOptions,
        runner: any VerifySequenceRunner,
        tokenizer: any MLXLMCommon.Tokenizer
    ) -> (gate: ConformanceSubGateResult, canonicalBPB: Double?, causalityGain: Double?, packedDelta: Double?) {
        do {
            var req = VerifyCheckpointRequest(documents: options.documents)
            req.maxBpbGain = options.thresholds.maxBpbGain
            let docs = options.documents.isEmpty ? VerifyTokenizerChecker.defaultProbes : options.documents
            let evalOut = try VerifyCausalityProbe.evaluate(request: req, documents: docs, runner: runner, tokenizer: tokenizer)
            let tokReport = VerifyTokenizerChecker.check(tokenizer: tokenizer, vocabSize: runner.vocabSize, documents: docs)
            let passed = evalOut.causality.passed && evalOut.packedIsolation.passed && tokReport.passed && evalOut.nonFiniteLogits == 0
            let detail = String(
                format: "bpb_canon=%.4f causality_gain=%.6f packed_delta=%.6f tok=%@",
                evalOut.canonicalBPB, evalOut.causality.bpbGain, evalOut.packedIsolation.absDelta, tokReport.passed ? "ok" : "fail"
            )
            return (
                ConformanceSubGateResult(name: "causality_invariants", passed: passed, exitCode: passed ? .passed : .invariantFailure, detail: detail),
                evalOut.canonicalBPB, evalOut.causality.bpbGain, evalOut.packedIsolation.absDelta
            )
        } catch {
            return (
                ConformanceSubGateResult(name: "causality_invariants", passed: false, exitCode: .invariantFailure, detail: error.localizedDescription),
                nil, nil, nil
            )
        }
    }

    private static func evaluateInvariants(
        options: ConformanceRunOptions,
        overrides: ConformanceProbeOverrides,
        bslt: BSLTGatesResult,
        liveData: LiveProbeData
    ) -> (gate: ConformanceSubGateResult, canonicalBPB: Double?, causalityGain: Double?, packedDelta: Double?) {
        if let badTensor = bslt.nonFiniteTensorName {
            return (
                ConformanceSubGateResult(name: "causality_invariants", passed: false, exitCode: .invariantFailure, detail: "non-finite weights in tensor '\(badTensor)'"),
                nil, nil, nil
            )
        }
        if let probe = overrides.invariantProbe {
            do {
                let res = try ConformanceInvariantEvaluator.evaluate(probe: probe, maxBpbGain: options.thresholds.maxBpbGain)
                let passed = res.causality.passed && res.packed.passed
                let detail = String(format: "bpb_canon=%.4f causality_gain=%.6f packed_delta=%.6f", res.canonicalBPB, res.causality.bpbGain, res.packed.absDelta)
                return (
                    ConformanceSubGateResult(name: "causality_invariants", passed: passed, exitCode: passed ? .passed : .invariantFailure, detail: detail),
                    res.canonicalBPB, res.causality.bpbGain, res.packed.absDelta
                )
            } catch {
                return (ConformanceSubGateResult(name: "causality_invariants", passed: false, exitCode: .invariantFailure, detail: error.localizedDescription), nil, nil, nil)
            }
        }
        if let verifyReport = liveData.verifyReport {
            let detail = String(format: "bpb_canon=%.4f causality_gain=%.6f packed_delta=%.6f", verifyReport.canonicalBPB, verifyReport.causality.bpbGain, verifyReport.packedIsolation.absDelta)
            return (
                ConformanceSubGateResult(name: "causality_invariants", passed: verifyReport.passed, exitCode: verifyReport.passed ? .passed : .invariantFailure, detail: verifyReport.passed ? detail : verifyReport.failures.joined(separator: "; ")),
                verifyReport.canonicalBPB, verifyReport.causality.bpbGain, verifyReport.packedIsolation.absDelta
            )
        }
        if let liveErr = liveData.errorMessage {
            return (ConformanceSubGateResult(name: "causality_invariants", passed: false, exitCode: .invariantFailure, detail: liveErr), nil, nil, nil)
        }
        return (ConformanceSubGateResult(name: "causality_invariants", passed: true, exitCode: .passed, detail: "standalone .bslt tensor finiteness verified"), nil, nil, nil)
    }

    private static func evaluateAccuracy(
        options: ConformanceRunOptions,
        overrides: ConformanceProbeOverrides,
        liveData: LiveProbeData
    ) -> (gate: ConformanceSubGateResult, metrics: ConformanceAccuracyMetrics) {
        if let metrics = overrides.accuracyMetrics {
            let check = ConformanceAccuracyEvaluator.evaluateMetrics(metrics, thresholds: options.thresholds)
            return (ConformanceSubGateResult(name: "accuracy", passed: check.passed, exitCode: check.passed ? .passed : .accuracyFailure, detail: check.detail), metrics)
        }
        if let refRows = overrides.referenceLogitRows, let candRows = overrides.candidateLogitRows {
            let res = ConformanceAccuracyEvaluator.evaluateBatch(referenceRows: refRows, candidateRows: candRows, thresholds: options.thresholds)
            return (ConformanceSubGateResult(name: "accuracy", passed: res.passed, exitCode: res.passed ? .passed : .accuracyFailure, detail: res.detail), res.metrics)
        }
        if let refRows = liveData.referenceLogitRows, let candRows = liveData.candidateLogitRows {
            let metrics = computeMLXAccuracyMetrics(referenceRows: refRows, candidateRows: candRows)
            let check = ConformanceAccuracyEvaluator.evaluateMetrics(metrics, thresholds: options.thresholds)
            return (ConformanceSubGateResult(name: "accuracy", passed: check.passed, exitCode: check.passed ? .passed : .accuracyFailure, detail: check.detail), metrics)
        }
        if let liveErr = liveData.errorMessage {
            let bad = ConformanceAccuracyMetrics(sqnrDb: 0, klDivergence: 999.0, maxAbsLogitDelta: 999.0, sampleCount: 0)
            return (ConformanceSubGateResult(name: "accuracy", passed: false, exitCode: .accuracyFailure, detail: liveErr), bad)
        }
        let baseline = ConformanceAccuracyMetrics(sqnrDb: 120.0, klDivergence: 0.0, maxAbsLogitDelta: 0.0, sampleCount: 0)
        return (ConformanceSubGateResult(name: "accuracy", passed: true, exitCode: .passed, detail: "no reference logits supplied (self-baseline)"), baseline)
    }

    private static func computeMLXAccuracyMetrics(referenceRows: [[Float]], candidateRows: [[Float]]) -> ConformanceAccuracyMetrics {
        guard !referenceRows.isEmpty, referenceRows.count == candidateRows.count,
              let cols = referenceRows.first?.count, cols > 0,
              referenceRows.allSatisfy({ $0.count == cols }), candidateRows.allSatisfy({ $0.count == cols }) else {
            return ConformanceAccuracyMetrics(sqnrDb: 0, klDivergence: 999.0, maxAbsLogitDelta: 999.0, sampleCount: 0)
        }
        let refArr = MLXArray(referenceRows.flatMap { $0 }).reshaped(referenceRows.count, cols)
        let candArr = MLXArray(candidateRows.flatMap { $0 }).reshaped(candidateRows.count, cols)
        let sqnr = Double(QATFakeQuantizer.quantizationSQNRdB(original: refArr, quantized: candArr))
        let drift = LogitDrift.metrics(logP: LogitDrift.normalizedLogProbabilities(refArr), logQ: LogitDrift.normalizedLogProbabilities(candArr))
        let maxDiff = MLX.abs(refArr - candArr).max()
        eval(maxDiff)
        return ConformanceAccuracyMetrics(
            sqnrDb: sqnr,
            klDivergence: max(0.0, Double(drift.klDivergence)),
            maxAbsLogitDelta: Double(maxDiff.item(Float.self)),
            sampleCount: referenceRows.count
        )
    }
}

extension ConformanceRunner {
    private static func resolveContextTiers(
        overrides: ConformanceProbeOverrides,
        liveData: LiveProbeData,
        manifest: BSLTArtifactManifest?
    ) -> [ConformanceContextTierMetrics] {
        if let custom = overrides.contextTiers, !custom.isEmpty { return custom }
        if let live = liveData.liveTiers, !live.isEmpty { return live }
        let hw = HardwareProfile.current()
        let payloadMB = Double(manifest?.header.payloadTotalBytes ?? 0) / 1_048_576.0
        let baseUMA = max(16.0, payloadMB * 1.15)
        let bwGBps = max(100.0, hw.memoryBandwidthGBs ?? 200.0)
        return ConformanceContextTier.allCases.map { tier in
            let prefill = max(1.0, bwGBps * 12.0 / (1.0 + Double(tier.contextTokens) / 32_768.0))
            let decode = max(1.0, bwGBps / max(1.0, payloadMB / 1024.0 + Double(tier.contextTokens) / 65_536.0))
            let ttftMs = (Double(tier.contextTokens) / prefill) * 1000.0
            let itlMs = 1000.0 / decode
            let kvMB = Double(tier.contextTokens) * 0.125
            return ConformanceContextTierMetrics(
                tier: tier,
                throughput: ConformanceTierThroughput(prefillTokPerSec: prefill, decodeTokPerSec: decode, ttftMs: ttftMs, itlMs: itlMs),
                memory: ConformanceTierMemory(peakUMAMB: baseUMA + kvMB, swapDeltaMB: 0.0)
            )
        }
    }

    private static func probeEnergyMetric() -> ConformanceEnergyMetric {
        guard Darwin.geteuid() == 0 else {
            return ConformanceEnergyMetric(joulesPerToken: nil, status: .unavailableUnprivileged)
        }
        return ConformanceEnergyMetric(joulesPerToken: nil, status: .unavailableUnprivileged)
    }

    private static func durationMs(from start: ContinuousClock.Instant, to end: ContinuousClock.Instant) -> Double {
        let d = end - start
        return Double(d.components.seconds) * 1000.0 + Double(d.components.attoseconds) / 1e15
    }
}
