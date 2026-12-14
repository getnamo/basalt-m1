import ArgumentParser
import BasaltCore

extension OfflinePreferenceAlgorithm: ExpressibleByArgument {}

struct PreferenceTrainingOptions: ParsableArguments {
    @Option(name: .customLong("preference-loss"), help: "Offline preference alignment loss: dpo, orpo, simpo, or kto")
    var preferenceLoss: OfflinePreferenceAlgorithm?

    @Flag(name: .customLong("orpo"), help: "Train with reference-free Odds Ratio Preference Optimization (ORPO) (#1075)")
    var orpo = false

    @Flag(name: .customLong("simpo"), help: "Train with reference-free length-normalized Simple Preference Optimization (SimPO) (#1075)")
    var simpo = false

    @Flag(name: .customLong("kto"), help: "Train with Kahneman-Tversky Optimization (KTO) on unpaired binary feedback or pairs (#1075)")
    var kto = false

    @Option(name: .customLong("kto-data"), help: "Unpaired binary feedback JSONL for KTO (prompt/completion/label) (#1075)")
    var ktoData: String?

    @Option(name: .customLong("simpo-gamma"), help: "SimPO target reward margin gamma >= 0 (default 0.5)")
    var simpoGamma: Float = 0.5

    @Option(name: .customLong("orpo-lambda"), help: "ORPO odds-ratio loss weight lambda > 0 (defaults to --dpo-beta)")
    var orpoLambda: Float?

    @Option(name: .customLong("kto-desirable-weight"), help: "KTO loss weight lambda_D for desirable examples (> 0, default 1.0)")
    var ktoDesirableWeight: Float = 1.0

    @Option(name: .customLong("kto-undesirable-weight"), help: "KTO loss weight lambda_U for undesirable examples (> 0, default 1.0)")
    var ktoUndesirableWeight: Float = 1.0

    @Option(name: .customLong("kto-z0-ema-decay"), help: "Optional EMA decay in (0, 1) for KTO z0 KL baseline (#1135)")
    var ktoZ0EMADecay: Float?

    @Option(name: .customLong("dpo-rubric"), help: "Optional declarative rubric JSON file for preference filtering and margin reporting (#1177)")
    var dpoRubric: String?

    @Option(name: .customLong("min-rubric-margin"), help: "Minimum rubric score margin >= 0 required to keep preference examples with --dpo-rubric")
    var minRubricMargin: Float?

    var hasCustomSelection: Bool { orpo || simpo || kto || preferenceLoss != nil }

    func resolvedAlgorithm() throws -> OfflinePreferenceAlgorithm {
        let flags: [(Bool, OfflinePreferenceAlgorithm)] = [(orpo, .orpo), (simpo, .simpo), (kto, .kto)]
        let selected = flags.filter(\.0).map(\.1)
        if selected.count > 1 {
            throw ValidationError("Choose at most one of --orpo, --simpo, or --kto")
        }
        if let flag = selected.first {
            if let preferenceLoss, preferenceLoss != flag {
                throw ValidationError("--preference-loss \(preferenceLoss.rawValue) disagrees with --\(flag.rawValue)")
            }
            return flag
        }
        if let preferenceLoss { return preferenceLoss }
        return ktoData != nil ? .kto : .dpo
    }

    func validate(dpoPairs: String?) throws {
        let algorithm = try resolvedAlgorithm()
        try validateSources(dpoPairs: dpoPairs, algorithm: algorithm)
        try validateRubricOptions(dpoPairs: dpoPairs)
        try validateHyperparameters()
    }

    private func validateSources(dpoPairs: String?, algorithm: OfflinePreferenceAlgorithm) throws {
        if ktoData != nil && dpoPairs != nil {
            throw ValidationError("Provide either --dpo-pairs or --kto-data, not both")
        }
        if ktoData != nil && algorithm != .kto {
            throw ValidationError("--kto-data requires KTO (--kto or --preference-loss kto)")
        }
        if ktoZ0EMADecay != nil && algorithm != .kto {
            throw ValidationError("--kto-z0-ema-decay requires KTO (--kto, --kto-data, or --preference-loss kto)")
        }
        if dpoPairs == nil && ktoData == nil && hasCustomSelection {
            throw ValidationError("ORPO/SimPO require --dpo-pairs; KTO requires --kto-data or --dpo-pairs")
        }
    }

    private func validateRubricOptions(dpoPairs: String?) throws {
        if minRubricMargin != nil && dpoRubric == nil {
            throw ValidationError("--min-rubric-margin requires --dpo-rubric")
        }
        if let dpoRubric {
            guard dpoPairs != nil || ktoData != nil else {
                throw ValidationError("--dpo-rubric requires --dpo-pairs or --kto-data")
            }
            do {
                _ = try RubricDefinition.load(from: dpoRubric, prefix: "dpo")
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        }
    }

    private func validateHyperparameters() throws {
        guard simpoGamma.isFinite && simpoGamma >= 0 && simpoGamma <= 100 else {
            throw ValidationError("--simpo-gamma must be finite and in [0, 100]")
        }
        if let orpoLambda { try requirePositive(orpoLambda, flag: "--orpo-lambda") }
        try requirePositive(ktoDesirableWeight, flag: "--kto-desirable-weight")
        try requirePositive(ktoUndesirableWeight, flag: "--kto-undesirable-weight")
        if let ktoZ0EMADecay {
            guard ktoZ0EMADecay.isFinite && ktoZ0EMADecay > 0 && ktoZ0EMADecay < 1 else {
                throw ValidationError("--kto-z0-ema-decay must be finite and in (0, 1)")
            }
        }
        if let minRubricMargin {
            guard minRubricMargin.isFinite && minRubricMargin >= 0 && minRubricMargin <= 1000 else {
                throw ValidationError("--min-rubric-margin must be finite and in [0, 1000]")
            }
        }
    }

    private func requirePositive(_ value: Float, flag: String) throws {
        guard value.isFinite && value > 0 && value <= 100 else {
            throw ValidationError("\(flag) must be finite and in (0, 100]")
        }
    }

    func resolvedBeta(defaultBeta: Float, algorithm: OfflinePreferenceAlgorithm) -> Float {
        switch algorithm {
        case .orpo: orpoLambda ?? defaultBeta
        case .simpo: defaultBeta == 0.1 ? 2.0 : defaultBeta
        case .dpo, .kto: defaultBeta
        }
    }
}
