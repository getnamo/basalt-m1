import ArgumentParser
import BasaltCore
import Foundation

struct SurgeryConvertOptions: ParsableArguments {
    @Option(name: .long, help: "Apply model architecture surgery (#649): tucker3d-gaugerope")
    var surgery: String?

    @Option(name: .customLong("latent-heads"), help: "With tucker3d-gaugerope: latent KV head count r_H (default 2; 1 = iso-latent 3D-MLA)")
    var latentHeads: Int?

    @Option(name: .customLong("rope-rank"), help: "With tucker3d-gaugerope: kept RoPE channel dims r_r (even integer >= 2)")
    var ropeRank: Int?

    @Option(name: .customLong("val-rank"), help: "With tucker3d-gaugerope: latent value channel rank r_{c,v}")
    var valRank: Int?

    @Option(name: .customLong("nope-rank"), help: "With tucker3d-gaugerope: latent K-nope channel rank r_nope")
    var nopeRank: Int?

    @Option(name: .customLong("input-rank"), help: "With tucker3d-gaugerope: mode-3 input projection rank r_in")
    var inputRank: Int?

    var hasSurgeryFlag: Bool { surgery != nil }
    var hasRankFlag: Bool {
        latentHeads != nil || ropeRank != nil || valRank != nil || nopeRank != nil || inputRank != nil
    }

    func resolvedTarget(toTarget: QuantizationTarget?) -> QuantizationTarget? {
        if let toTarget { return toTarget }
        guard hasSurgeryFlag else { return nil }
        return .tucker3dGaugeRoPE(latentHeads: latentHeads ?? 2, ropeRank: ropeRank, valueRank: valRank)
    }

    func validate(toTarget: QuantizationTarget?, hasLegacyConflicts: Bool) throws {
        try validateSurgeryFlag(toTarget: toTarget, hasLegacyConflicts: hasLegacyConflicts)
        let targetIsTucker: Bool = if case .tucker3dGaugeRoPE = toTarget { true } else { false }
        if hasRankFlag && !hasSurgeryFlag && !targetIsTucker {
            throw ValidationError("--latent-heads, --rope-rank, --val-rank, --nope-rank, and --input-rank require --surgery \(Tucker3DGaugeConfig.cliSurgeryName) or --to \(Tucker3DGaugeConfig.cliSurgeryName)")
        }
        if hasSurgeryFlag || targetIsTucker {
            try validateRankConfiguration(toTarget: toTarget)
        }
    }

    private func validateSurgeryFlag(toTarget: QuantizationTarget?, hasLegacyConflicts: Bool) throws {
        guard let surgery else { return }
        guard surgery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == Tucker3DGaugeConfig.cliSurgeryName else {
            throw ValidationError("--surgery supports '\(Tucker3DGaugeConfig.cliSurgeryName)', got '\(surgery)'")
        }
        if hasLegacyConflicts {
            throw ValidationError("--surgery \(Tucker3DGaugeConfig.cliSurgeryName) cannot combine with legacy --quantize/--dequantize/--experimental-* flags")
        }
        if let toTarget {
            if case .tucker3dGaugeRoPE = toTarget { return }
            throw ValidationError("--surgery \(Tucker3DGaugeConfig.cliSurgeryName) cannot combine with --to \(toTarget.specString)")
        }
    }

    private func validateRankConfiguration(toTarget: QuantizationTarget?) throws {
        let baseHeads = if case .tucker3dGaugeRoPE(let rH, _, _) = toTarget { rH } else { 2 }
        let baseRope = if case .tucker3dGaugeRoPE(_, let rr, _) = toTarget { rr } else { Int?.none }
        let baseVal = if case .tucker3dGaugeRoPE(_, _, let rv) = toTarget { rv } else { Int?.none }
        let cfg = Tucker3DGaugeConfig(
            latentHeads: latentHeads ?? baseHeads,
            ropeRank: ropeRank ?? baseRope,
            nopeRank: nopeRank,
            valueRank: valRank ?? baseVal,
            inputRank: inputRank)
        do {
            try cfg.validate()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    func apply(to request: inout ModelConversionRequest) {
        request.surgery = surgery?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        request.surgeryLatentHeads = latentHeads
        request.surgeryRopeRank = ropeRank
        request.surgeryValueRank = valRank
        request.surgeryNopeRank = nopeRank
        request.surgeryInputRank = inputRank
    }
}
