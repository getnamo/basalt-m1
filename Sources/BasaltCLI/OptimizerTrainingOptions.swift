import ArgumentParser
import BasaltCore

struct OptimizerTrainingOptions: ParsableArguments {
    @Option(name: .long, help: "Optimizer for training: adamw, muon, muonclip, soap, galore or qgalore")
    var optimizer: TrainingOptimizerKind = .adamw

    @Option(name: .customLong("qk-clip-tau"), help: "MuonClip max pre-softmax attention logit threshold tau (> 0, default 100.0)")
    var qkClipTau: Float?

    @Option(name: .customLong("qk-clip-alpha"), help: "MuonClip Q/K split exponent alpha in [0, 1] (default 0.5)")
    var qkClipAlpha: Float?

    @Option(name: .customLong("soap-precond-freq"), help: "SOAP eigenbasis refresh interval in steps (1...10000, default 10)")
    var soapPrecondFreq: Int?

    @Option(name: .customLong("soap-max-precond-dim"), help: "SOAP max matrix axis dimension to precondition before AdamW fallback (1...4096, default 1024)")
    var soapMaxPrecondDim: Int?

    @Option(name: .customLong("soap-shampoo-beta"), help: "SOAP preconditioner EMA decay in [0, 1) (default 0.95)")
    var soapShampooBeta: Float?

    @Option(name: .customLong("lora-plus-ratio"), help: "LoRA+ asymmetric learning-rate multiplier lambda for B/output vectors (eta_B = lambda * eta_A, in (0, 256])")
    var loraPlusRatio: Float?

    @Option(name: .customLong("galore-rank"), help: "GaLore SVD gradient subspace rank r (1...2048, default 128)")
    var galoreRank: Int?

    @Option(name: .customLong("galore-update-proj-gap"), help: "GaLore SVD projector refresh interval T in steps (1...10000, default 200)")
    var galoreUpdateProjGap: Int?

    @Option(name: .customLong("galore-scale"), help: "GaLore subspace back-projection scaling alpha (> 0, default 0.25)")
    var galoreScale: Float?

    @Option(name: .customLong("galore-state-bits"), help: "GaLore optimizer moment bit-width (8 or 32; default 32 for galore, 8 for qgalore)")
    var galoreStateBits: Int?

    @Option(name: .customLong("galore-projector-bits"), help: "GaLore projector P bit-width (4, 16 or 32; default 32 for galore, 4 for qgalore)")
    var galoreProjectorBits: Int?

    @Option(name: .customLong("galore-min-matrix-dim"), help: "GaLore min matrix dimension threshold to apply projection vs AdamW fallback (>= 1, default 1)")
    var galoreMinMatrixDim: Int?

    @Flag(name: .customLong("galore-adaptive-rank"), help: "Adapt GaLore subspace rank dynamically at SVD refresh using 99% singular energy")
    var galoreAdaptiveRank = false

    @Option(name: .customLong("galore-min-rank"), help: "Minimum rank floor when --galore-adaptive-rank is enabled (1...galoreRank)")
    var galoreMinRank: Int?

    var hasGaLoreOverrides: Bool {
        galoreRank != nil
            || galoreUpdateProjGap != nil
            || galoreScale != nil
            || galoreStateBits != nil
            || galoreProjectorBits != nil
            || galoreMinMatrixDim != nil
            || galoreAdaptiveRank
            || galoreMinRank != nil
    }

    func buildOptions(weightDecay: Float = TrainingOptimizerOptions.defaultWeightDecay) -> TrainingOptimizerOptions {
        var options = TrainingOptimizerOptions(kind: optimizer, weightDecay: weightDecay)
        if let qkClipTau { options.qkClipTau = qkClipTau }
        if let qkClipAlpha { options.qkClipAlpha = qkClipAlpha }
        if let soapPrecondFreq { options.soapPrecondFreq = soapPrecondFreq }
        if let soapMaxPrecondDim { options.soapMaxPrecondDim = soapMaxPrecondDim }
        if let soapShampooBeta { options.soapShampooBeta = soapShampooBeta }
        if let loraPlusRatio { options.loraPlusRatio = loraPlusRatio }
        applyGaLoreOptions(to: &options)
        return options
    }

    private func applyGaLoreOptions(to options: inout TrainingOptimizerOptions) {
        guard optimizer.isGaLore || hasGaLoreOverrides else { return }
        var galore = GaLoreConfig.default(for: optimizer)
        if let galoreRank { galore.rank = galoreRank }
        if let galoreUpdateProjGap { galore.updateProjGap = galoreUpdateProjGap }
        if let galoreScale { galore.scale = galoreScale }
        if let galoreStateBits { galore.stateBits = galoreStateBits }
        if let galoreProjectorBits { galore.projectorBits = galoreProjectorBits }
        if let galoreMinMatrixDim { galore.minMatrixDim = galoreMinMatrixDim }
        if galoreAdaptiveRank { galore.adaptiveRank = true }
        if let galoreMinRank { galore.minRank = galoreMinRank }
        options.galore = galore
    }

    func resolve(weightDecay: Float = TrainingOptimizerOptions.defaultWeightDecay) throws -> TrainingOptimizerOptions {
        if optimizer != .muonclip && (qkClipTau != nil || qkClipAlpha != nil) {
            throw ValidationError("--qk-clip-tau and --qk-clip-alpha require --optimizer muonclip")
        }
        if optimizer != .soap && (soapPrecondFreq != nil || soapMaxPrecondDim != nil || soapShampooBeta != nil) {
            throw ValidationError("--soap-* options require --optimizer soap")
        }
        if !optimizer.isGaLore && hasGaLoreOverrides {
            throw ValidationError("--galore-* options require --optimizer galore or qgalore")
        }
        let options = buildOptions(weightDecay: weightDecay)
        do {
            try options.validateAdapterCompatible(prefix: "optimizer")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        return options
    }

    func validate() throws {
        _ = try resolve()
    }
}
