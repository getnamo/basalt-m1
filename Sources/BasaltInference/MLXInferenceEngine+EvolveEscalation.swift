import BasaltCore
import Foundation

public struct EvolveL2EscalationResult: Sendable {
    public var overlay: OverlayInfo?
    public var manifest: OverlayManifest?
    public var contrast: ContrastReport
    public var verdict: AdapterVerdict?
    public var selectedScale: Float?
    public var provenance: EvolveEscalationProvenance

    public init(
        overlay: OverlayInfo?,
        manifest: OverlayManifest?,
        contrast: ContrastReport,
        verdict: AdapterVerdict?,
        selectedScale: Float?,
        provenance: EvolveEscalationProvenance
    ) {
        self.overlay = overlay
        self.manifest = manifest
        self.contrast = contrast
        self.verdict = verdict
        self.selectedScale = selectedScale
        self.provenance = provenance
    }
}

public struct EvolveL3EscalationResult: Sendable, Equatable {
    public var pairsPath: String
    public var adapterDirectory: String
    public var report: OfflineDPOReport
    public var provenance: EvolveEscalationProvenance

    public init(
        pairsPath: String,
        adapterDirectory: String,
        report: OfflineDPOReport,
        provenance: EvolveEscalationProvenance
    ) {
        self.pairsPath = pairsPath
        self.adapterDirectory = adapterDirectory
        self.report = report
        self.provenance = provenance
    }
}

extension MLXInferenceEngine {
    public func escalateL2Steering(
        pairs: [EvolveExtractedPair],
        config: EvolveL2PlanConfig,
        exportPath: URL? = nil,
        holdoutVerifier: (@Sendable () async throws -> Bool)? = nil
    ) async throws(BasaltError) -> EvolveL2EscalationResult {
        guard container != nil else { throw .modelNotLoaded }
        guard launches.isEmpty, leases.isEmpty else { throw .serverBusy(retryAfterSeconds: 1) }
        let digest = EvolveCampaignPairExtractor.sha256Hex(try EvolveCampaignPairExtractor.encodePairsJSONL(pairs))
        let contrastReq = try EvolveEscalationPlanner.contrastRequest(from: pairs, config: config)
        let epoch = modelEpoch
        let contrastReport = try await contrast(contrastReq)
        try ensureStillIdleAndSameEpoch(epoch, stage: "L2 contrast")
        var provenance = makeProvenance(
            level: .l2Steering,
            pairs: pairs,
            digest: digest,
            artifactPath: exportPath?.path ?? "",
            gatePassed: false
        )
        guard let scale = EvolveEscalationPlanner.selectBestScale(
            from: contrastReport,
            maxKL: config.maxKL,
            maxAntiSteeringRate: config.maxAntiSteeringRate
        ) else {
            return EvolveL2EscalationResult(
                overlay: nil, manifest: nil, contrast: contrastReport,
                verdict: nil, selectedScale: nil, provenance: provenance
            )
        }
        let commit = EvolveEscalationPlanner.steeringCommit(
            report: contrastReport,
            positivePrompts: contrastReq.positive,
            negativePrompts: contrastReq.negative,
            scale: scale,
            config: config
        )
        let verdict = try await commitSteering(commit)
        guard let overlay = verdict.overlay else {
            try ensureStillIdleAndSameEpoch(epoch, stage: "L2 steering commit")
            provenance.rollbackPerformed = true
            return EvolveL2EscalationResult(
                overlay: nil, manifest: nil, contrast: contrastReport,
                verdict: verdict, selectedScale: scale, provenance: provenance
            )
        }
        try await ensureOverlayStateClean(overlay.id, epoch: epoch, stage: "L2 steering commit")
        return try await finalizeL2Overlay(
            overlay: overlay,
            contrastReport: contrastReport,
            verdict: verdict,
            scale: scale,
            context: L2FinalizeContext(
                epoch: epoch, exportPath: exportPath, provenance: provenance, holdoutVerifier: holdoutVerifier
            )
        )
    }

    public func escalateL3DPO(
        pairs: [EvolveExtractedPair],
        config: EvolveL3PlanConfig,
        workspaceDirectory: URL
    ) async throws(BasaltError) -> EvolveL3EscalationResult {
        guard let container else { throw .modelNotLoaded }
        guard launches.isEmpty, leases.isEmpty else { throw .serverBusy(retryAfterSeconds: 1) }
        guard !modelModified else {
            throw .invalidRequestStructure(details: "evolve L3 dpo: undo active overlays before DPO training")
        }
        try config.validate()
        let pairsURL = workspaceDirectory.appending(component: "pairs.jsonl")
        let adapterURL = workspaceDirectory.appending(component: "adapter")
        let provenanceURL = workspaceDirectory.appending(component: "provenance.json")
        let digest = try EvolveCampaignPairExtractor.writePairsJSONL(pairs, to: pairsURL)
        let dpoConfig = try EvolveEscalationPlanner.offlineDPOConfig(
            pairsPath: pairsURL.path,
            outputDirectory: adapterURL.path,
            config: config
        )
        let epoch = modelEpoch
        let fingerprint = try await pristineParameterFingerprint(in: container, epoch: epoch)
        try ensureStillIdleAndSameEpoch(epoch, stage: "L3 fingerprint")
        let report = try await trainOfflineDPO(dpoConfig)
        do throws(BasaltError) {
            try ensureStillIdleAndSameEpoch(epoch, stage: "L3 DPO training")
            try ensureNotCancelled(stage: "L3 DPO training")
        } catch {
            try? FileManager.default.removeItem(at: adapterURL)
            throw error
        }
        let passed = report.gatePassed ?? true
        var provenance = makeProvenance(
            level: .l3DPOAdapter,
            pairs: pairs,
            digest: digest,
            artifactPath: passed ? adapterURL.path : "",
            gatePassed: passed
        )
        provenance.modelFingerprint = fingerprint
        if !passed {
            try? FileManager.default.removeItem(at: adapterURL)
            provenance.rollbackPerformed = true
        }
        try provenance.writeOwnerOnly(to: provenanceURL)
        return EvolveL3EscalationResult(
            pairsPath: pairsURL.path,
            adapterDirectory: adapterURL.path,
            report: report,
            provenance: provenance
        )
    }
}

extension MLXInferenceEngine {
    private struct L2FinalizeContext: Sendable {
        let epoch: ModelEpoch
        let exportPath: URL?
        let provenance: EvolveEscalationProvenance
        let holdoutVerifier: (@Sendable () async throws -> Bool)?
    }

    private func finalizeL2Overlay(
        overlay: OverlayInfo,
        contrastReport: ContrastReport,
        verdict: AdapterVerdict,
        scale: Float,
        context: L2FinalizeContext
    ) async throws(BasaltError) -> EvolveL2EscalationResult {
        var provenance = context.provenance
        if let verifier = context.holdoutVerifier {
            let passed: Bool
            do {
                passed = try await verifier()
            } catch {
                await rollbackOverlayShielded(overlay.id)
                throw .inferenceError("evolve L2 holdout verifier failed: \(error.localizedDescription)")
            }
            guard passed else {
                await rollbackOverlayShielded(overlay.id)
                provenance.rollbackPerformed = true
                return EvolveL2EscalationResult(
                    overlay: nil, manifest: nil, contrast: contrastReport,
                    verdict: AdapterVerdict(overlay: nil, report: verdict.report),
                    selectedScale: scale, provenance: provenance
                )
            }
        }
        guard modelEpoch == context.epoch, launches.isEmpty, leases.isEmpty, !Task.isCancelled else {
            await rollbackOverlayShielded(overlay.id)
            throw .inferenceError("the model state changed while finalizing L2 steering; overlay rolled back")
        }
        let manifest: OverlayManifest
        do throws(BasaltError) {
            manifest = try await exportOverlay(overlay.id)
            try ensureStillIdleAndSameEpoch(context.epoch, stage: "L2 overlay export")
            try ensureNotCancelled(stage: "L2 overlay export")
            if let exportPath = context.exportPath {
                let json = try manifest.toJSON()
                try QuantQualityReferenceIO.writeOwnerOnly(Data(json.utf8), to: exportPath)
            }
        } catch {
            await rollbackOverlayShielded(overlay.id)
            throw error
        }
        provenance.modelFingerprint = manifest.fingerprint
        provenance.gatePassed = true
        return EvolveL2EscalationResult(
            overlay: overlay, manifest: manifest, contrast: contrastReport,
            verdict: verdict, selectedScale: scale, provenance: provenance
        )
    }

    private func ensureOverlayStateClean(
        _ id: OverlayID, epoch: ModelEpoch, stage: String
    ) async throws(BasaltError) {
        do throws(BasaltError) {
            try ensureStillIdleAndSameEpoch(epoch, stage: stage)
            try ensureNotCancelled(stage: stage)
        } catch {
            await rollbackOverlayShielded(id)
            throw error
        }
    }

    private func rollbackOverlayShielded(_ id: OverlayID) async {
        await withTaskCancellationShield {
            _ = try? await undo(id)
        }
    }

    private func ensureNotCancelled(stage: String) throws(BasaltError) {
        if Task.isCancelled {
            throw .inferenceError("evolve escalation cancelled during \(stage)")
        }
    }

    private func ensureStillIdleAndSameEpoch(_ epoch: ModelEpoch, stage: String) throws(BasaltError) {
        guard container != nil, modelEpoch == epoch else {
            throw .inferenceError("evolve escalation: the model changed during \(stage); retry")
        }
        guard launches.isEmpty, leases.isEmpty else {
            throw .serverBusy(retryAfterSeconds: 1)
        }
    }

    private func makeProvenance(
        level: EvolveEscalationProvenance.Level,
        pairs: [EvolveExtractedPair],
        digest: String,
        artifactPath: String,
        gatePassed: Bool
    ) -> EvolveEscalationProvenance {
        EvolveEscalationProvenance(
            level: level,
            pairCount: pairs.count,
            pairsDigestSHA256: digest,
            sourceCaseIDs: Array(Set(pairs.map(\.caseID))).sorted(),
            artifactPath: artifactPath,
            gatePassed: gatePassed
        )
    }
}
