import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension MLXInferenceEngine {
    func runFullRankCorpusTraining(
        _ request: CorpusTrainRequest,
        fetched: FetchedCorpus,
        split: PreparedCorpusSplit,
        directory: URL,
        steps: AdapterSteps
    ) async throws(BasaltError) -> CorpusTrainReport {
        var report = CorpusTrainReport()
        (report.fetchedRows, report.keptRows, report.heldOutRows, report.rejected) = (
            fetched.rowCount, split.train.count, split.heldOut.count, split.rejected
        )
        report.cacheFile = fetched.cacheFile?.path
        let markers = profile.thinkingMarkers
        let run = try await reserving(directory, resume: request.resume) { () async throws(BasaltError) in
            try await FullRankTrainer.trainCorpus(
                split: split, markers: markers, request: request, directory: directory, steps: steps
            )
        }
        (report.losses, report.nllBefore, report.nllAfter, report.resumedAt) = (
            run.losses, run.nllBefore, run.nllAfter, run.resumedAt
        )
        report.rejected["too_long", default: 0] += run.tooLong
        report.adapterDirectory = directory.path
        let galore = request.effectiveOptimizerOptions.effectiveGaLoreConfig
        var provenance = AdapterProvenance(
            corpus: request.corpus, datasetRepo: fetched.repo, baseModelFingerprint: steps.fingerprint,
            method: .lora(rank: galore.rank, scale: galore.scale)
        )
        (provenance.subset, provenance.split) = (fetched.subset, fetched.split)
        (provenance.trainRows, provenance.heldOutRows, provenance.rowDigest) = (split.train.count, split.heldOut.count, run.digest)
        (provenance.iterations, provenance.nllBefore, provenance.nllAfter) = (request.iterations, run.nllBefore, run.nllAfter)
        (provenance.stabilitySummary, provenance.qkClipCurve) = (run.stabilitySummary, run.qkClipCurve)
        (provenance.fullRank, provenance.fullRankTrainableParams) = (true, run.trainableParams)
        if request.applyOverlay {
            let verdict = try await applyDistilled(directory, gate: request.gate, steps: steps)
            report.verdict = verdict
            provenance.gatePassed = verdict.overlay != nil
        }
        try CorpusAdapterRunner.writeProvenance(provenance, to: directory)
        report.provenance = provenance
        return report
    }
}

extension FullRankTrainer {
    static func validateCorpusExclusions(_ request: CorpusTrainRequest) throws(BasaltError) {
        func refused(_ reason: String) -> BasaltError { .invalidRequestStructure(details: "train: \(reason)") }
        if let method = request.method {
            throw refused("--full-rank cannot be combined with adapter method \(method)")
        }
        if request.adaLoRATargetRank != nil || request.adaLoRASchedule != nil {
            throw refused("--full-rank cannot be combined with AdaLoRA options")
        }
        if request.veraConfig != nil {
            throw refused("--full-rank cannot be combined with VeRA options")
        }
        if let adapterInit = request.adapterInit, adapterInit != .standard {
            throw refused("--full-rank cannot be combined with adapter init \(adapterInit.rawValue)")
        }
        if request.quantizedBaseBits != nil {
            throw refused("--full-rank refuses quantized bases (quantizedBaseBits)")
        }
        if request.effectiveOptimizerOptions.loraPlusRatio != LoRAPlusMath.defaultRatio {
            throw refused("--full-rank cannot be combined with loraPlusRatio")
        }
        if request.qat != nil {
            throw refused("--full-rank cannot be combined with QAT options")
        }
        if request.spectralOptions != nil || request.loftqIterations != nil
            || request.initialAdapterPath != nil || request.assumeResidualBase == true {
            throw refused("--full-rank cannot be combined with spectral, LoftQ, or residual-base options")
        }
    }
}
