import ArgumentParser
import BasaltCore

struct AlternativeBasisTrainingOptions: ParsableArguments {
    static let supportedMethodNames: [String] = [
        "fourierft", "hira", "rora", "lrlora", "red", "bitfit", "diff-pruning", "fishmask", "shira", "waveft"
    ]

    @Option(name: .customLong("fourierft-n"), help: "FourierFT spectral mode count n (default 1000)")
    var fourierftN: Int = 1000

    @Option(name: .customLong("basis-seed"), help: "Deterministic seed for FourierFT / SHiRA / WaveFT basis indices (default 42)")
    var basisSeed: UInt64 = 42

    @Option(name: .customLong("adapter-scale"), help: "Scaling factor alpha for alternative adapter bases")
    var basisScale: Float?

    @Option(name: .customLong("rora-rank-power"), help: "RoRA rank scaling exponent p (alpha / r^p, default 0.5)")
    var roraRankPower: Float = 0.5

    @Flag(name: .customLong("rora-gamma"), inversion: .prefixedNo, help: "RoRA learnable per-layer residual scale gamma (default true)")
    var roraGamma = true

    @Option(name: .customLong("lrlora-knots"), help: "LR-LoRA learnable sinc knot count K (default 4)")
    var lrLoRAKnots: Int = 4

    @Option(name: .customLong("bitfit-mode"), help: "BitFit bias mode: inject-missing or existing-only")
    var bitfitMode: String = "inject-missing"

    @Option(name: .customLong("sparse-count"), help: "Exact sparse nonzero count per matrix for SHiRA, WaveFT or FishMask")
    var sparseCount: Int?

    @Option(name: .customLong("sparse-ratio"), help: "Sparsity ratio in (0, 1] for SHiRA, WaveFT or FishMask")
    var sparseRatio: Double?

    @Option(name: .customLong("shira-mask"), help: "SHiRA mask selection: random or magnitude-top-k")
    var shiraMask: String = "random"

    @Option(name: .customLong("waveft-wavelet"), help: "WaveFT 2D wavelet family: haar or db2")
    var waveftWavelet: String = "haar"

    @Option(name: .customLong("fishmask-samples"), help: "Calibration sequence batches for FishMask Fisher estimation (default 8)")
    var fishmaskSamples: Int = 8

    @Option(name: .customLong("l0-weight"), help: "Diff Pruning Hard-Concrete L0 regularization weight (default 1e-3)")
    var l0Weight: Float = 1e-3

    @Flag(name: .customLong("diff-pruning-allow-all-layers"), help: "Override >3B memory guard when training Diff Pruning across all layers")
    var diffPruningAllowAllLayers = false

    @Flag(name: .customLong("hira-allow-all-layers"), help: "Override >3B memory guard when training Quantized HiRA across all layers")
    var hiraAllowAllLayers = false

    var hasImpliedBasisFlags: Bool {
        fourierftN != 1000
            || basisSeed != 42
            || basisScale != nil
            || roraRankPower != 0.5
            || !roraGamma
            || lrLoRAKnots != 4
            || bitfitMode != "inject-missing"
            || sparseCount != nil
            || sparseRatio != nil
            || shiraMask != "random"
            || waveftWavelet != "haar"
            || fishmaskSamples != 8
            || l0Weight != 1e-3
            || diffPruningAllowAllLayers
            || hiraAllowAllLayers
    }

    func validate(adapterMethod: String?) throws {
        guard hasImpliedBasisFlags else { return }
        guard let adapterMethod else {
            throw ValidationError("alternative basis options (--fourierft-n, --basis-seed, --adapter-scale, --waveft-wavelet, etc.) require an explicit --adapter-method")
        }
        let sparseMethods = ["shira", "waveft", "fishmask", "diff-pruning"]
        let seededMethods = ["vera", "fourierft"] + sparseMethods
        let scaledMethods = ["vera", "fourierft", "hira", "rora", "lrlora", "red"] + sparseMethods
        let rules: [(Bool, [String], String)] = [
            (fourierftN != 1000, ["fourierft"], "--fourierft-n applies to --adapter-method fourierft only"),
            (roraRankPower != 0.5 || !roraGamma, ["rora"], "--rora-rank-power and --no-rora-gamma apply to --adapter-method rora only"),
            (lrLoRAKnots != 4, ["lrlora"], "--lrlora-knots applies to --adapter-method lrlora only"),
            (bitfitMode != "inject-missing", ["bitfit"], "--bitfit-mode applies to --adapter-method bitfit only"),
            (hiraAllowAllLayers, ["hira"], "--hira-allow-all-layers applies to --adapter-method hira only"),
            (basisSeed != 42, seededMethods, "--basis-seed applies to vera, fourierft, or sparse/wavelet methods only"),
            (basisScale != nil, scaledMethods, "--adapter-scale applies to vera, fourierft, hira, rora, lrlora, red, or sparse/wavelet methods only"),
            (sparseCount != nil || sparseRatio != nil, sparseMethods, "--sparse-count and --sparse-ratio apply to shira, waveft, fishmask, or diff-pruning only"),
            (shiraMask != "random", ["shira"], "--shira-mask applies to --adapter-method shira only"),
            (waveftWavelet != "haar", ["waveft"], "--waveft-wavelet applies to --adapter-method waveft only"),
            (fishmaskSamples != 8, ["fishmask"], "--fishmask-samples applies to --adapter-method fishmask only"),
            (l0Weight != 1e-3 || diffPruningAllowAllLayers, ["diff-pruning"], "--l0-weight and --diff-pruning-allow-all-layers apply to --adapter-method diff-pruning only"),
        ]
        for (active, allowed, message) in rules where active && !allowed.contains(adapterMethod) {
            throw ValidationError(message)
        }
    }

    func buildMethod(raw: String, fallbackRank: Int) throws -> AdapterMethod? {
        switch raw {
        case "fourierft":
            return .fourierFT(FourierFTConfig(n: fourierftN, scale: basisScale ?? 20.0, seed: basisSeed))
        case "hira":
            return .hira(HiRAConfig(rank: fallbackRank, scale: basisScale ?? 20.0, allowAllLayers: hiraAllowAllLayers))
        case "rora":
            return .rora(RoRAConfig(rank: fallbackRank, scale: basisScale ?? 20.0, rankScalePower: roraRankPower, learnableResidualScale: roraGamma))
        case "lrlora":
            return .lrLoRA(LRLoRAConfig(rank: fallbackRank, scale: basisScale ?? 20.0, numKnots: lrLoRAKnots))
        case "red":
            return .red(REDConfig(scale: basisScale ?? 1.0))
        case "bitfit":
            return .bitFit(BitFitConfig(mode: try parseBitFitMode(bitfitMode)))
        case "shira", "waveft", "fishmask", "diff-pruning":
            return try buildSparseMethod(raw: raw)
        default:
            return nil
        }
    }

    private func buildSparseMethod(raw: String) throws -> AdapterMethod {
        let kind: SparseBasisKind = switch raw {
        case "shira": .shira
        case "waveft": .waveft
        case "fishmask": .fishmask
        default: .diffPruning
        }
        let tuning = SparseTuning(
            maskStrategy: try parseSHiRAMask(shiraMask),
            wavelet: try parseWavelet(waveftWavelet),
            calibrationSamples: fishmaskSamples,
            l0Weight: l0Weight,
            allowAllLayers: diffPruningAllowAllLayers
        )
        return .sparse(SparseWeightConfig(
            kind: kind,
            sparsityCount: sparseCount,
            sparsityRatio: sparseRatio,
            scale: basisScale ?? 1.0,
            seed: basisSeed,
            tuning: tuning
        ))
    }

    private func parseBitFitMode(_ raw: String) throws -> BitFitMode {
        switch raw {
        case "inject-missing": .injectMissing
        case "existing-only": .existingOnly
        default: throw ValidationError("--bitfit-mode must be inject-missing or existing-only")
        }
    }

    private func parseSHiRAMask(_ raw: String) throws -> SHiRAMaskStrategy {
        switch raw {
        case "random": .random
        case "magnitude-top-k": .magnitudeTopK
        default: throw ValidationError("--shira-mask must be random or magnitude-top-k")
        }
    }

    private func parseWavelet(_ raw: String) throws -> WaveletFamily {
        switch raw {
        case "haar": .haar
        case "db2": .db2
        default: throw ValidationError("--waveft-wavelet must be haar or db2")
        }
    }
}
