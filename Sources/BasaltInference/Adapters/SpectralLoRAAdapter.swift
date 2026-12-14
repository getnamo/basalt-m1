import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

enum SpectralPreparedResidual {
    case dense(MLXArray)
    case quantized(weight: MLXArray, scales: MLXArray, biases: MLXArray?)
    case custom(QuantizedTensorPack)
}

struct SpectralPreparedFactors {
    let a: MLXArray
    let b: MLXArray
    let residual: MLXArray?
    let preparedResidual: SpectralPreparedResidual?
    let magnitude: MLXArray?

    init(
        a: MLXArray,
        b: MLXArray,
        residual: MLXArray? = nil,
        preparedResidual: SpectralPreparedResidual? = nil,
        magnitude: MLXArray? = nil
    ) {
        self.a = a
        self.b = b
        self.residual = residual
        self.preparedResidual = preparedResidual
        self.magnitude = magnitude
    }
}

struct SpectralInitBundle {
    let method: AdapterInitMethod
    let rank: Int
    let scale: Float
    let isDoRA: Bool
    let numLayers: Int
    let targetKeys: [String]
    var initialA: [String: MLXArray]
    var initialB: [String: MLXArray]
    var perLayerRanks: [String: Int]
    var perLayerScales: [String: Float]
    var preparedResiduals: [String: SpectralPreparedResidual] = [:]
    var initialMagnitudes: [String: MLXArray] = [:]

    var configuration: LoRAConfiguration {
        LoRAConfiguration(
            numLayers: numLayers,
            fineTuneType: isDoRA ? .dora : .lora,
            loraParameters: .init(rank: rank, scale: scale, keys: targetKeys)
        )
    }

    var isHeterogeneous: Bool {
        Set(perLayerRanks.values).count > 1 || Set(perLayerScales.values).count > 1
    }
}

struct SpectralBundlePrepareInput {
    let method: AdapterMethod
    let layers: [Int]?
    let keys: [String]?
    let initMethod: AdapterInitMethod
    let options: SpectralInitOptions
    let calibrationSequences: [[Int]]
}

public enum SpectralLoRAApplicator {
    @discardableResult
    public static func apply(
        to model: Module,
        rank: Int,
        scale: Float = 10.0,
        initMethod: AdapterInitMethod,
        layers: [Int]? = nil,
        targetSuffixes: [String]? = nil
    ) throws(BasaltError) -> (configuration: LoRAConfiguration, adaptedPaths: [String]) {
        let spec = AdapterSpec(method: .lora(rank: rank, scale: scale), layers: layers, targetSuffixes: targetSuffixes)
        return try apply(to: model, spec: spec, initMethod: initMethod, loftqIterations: 5)
    }

    @discardableResult
    public static func apply(
        to model: Module,
        spec: AdapterSpec,
        initMethod: AdapterInitMethod,
        loftqIterations: Int = 5
    ) throws(BasaltError) -> (configuration: LoRAConfiguration, adaptedPaths: [String]) {
        guard case .lora(let rank, let scale) = spec.method else {
            throw .invalidRequestStructure(details: "spectral_lora: expected LoRA adapter method")
        }
        try initMethod.validate(prefix: "spectral_lora")
        try AdapterMethod.lora(rank: rank, scale: scale).validate(prefix: "spectral_lora")
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw .invalidRequestStructure(details: "spectral_lora: an adapter is already applied; revert it before applying another")
        }
        let blocks = MLXInferenceEngine.loraBlocks(of: model)
        let targets = try PHMAdapterApplicator.resolveTargets(
            in: model,
            spec: spec,
            targetSuffixes: spec.targetSuffixes,
            includeExtendedQuantized: true,
            allowGlobalScale: true
        )
        model.freeze()
        var replacements: [(String, Module)] = []
        replacements.reserveCapacity(targets.count)
        for target in targets {
            let wrapped = try SpectralLoRALinear.wrappedModule(
                linear: target.linear,
                rank: rank,
                scale: scale,
                initMethod: initMethod,
                loftqIterations: loftqIterations
            )
            replacements.append((target.fullPath, wrapped))
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: replacements)
        MLXInferenceEngine.settle(model)
        let chosenFirst = spec.layers?.min() ?? 0
        let layerCount = blocks.isEmpty ? 1 : max(1, blocks.count - chosenFirst)
        let keys = Array(Set(targets.map(\.relativeKey))).sorted()
        let config = LoRAConfiguration(
            numLayers: layerCount,
            fineTuneType: .lora,
            loraParameters: .init(rank: rank, scale: scale, keys: keys)
        )
        return (config, replacements.map(\.0))
    }

    static func prepareBundle(
        for model: any LanguageModel,
        input: SpectralBundlePrepareInput
    ) throws(BasaltError) -> SpectralInitBundle {
        try input.initMethod.validate(prefix: "spectral_lora")
        try input.options.validate(prefix: "spectral_lora")
        let (rank, scale, isDoRA) = try resolvedLoRAParams(input.method)
        let blocks = MLXInferenceEngine.loraBlocks(of: model)
        let spec = AdapterSpec(method: input.method, layers: input.layers, targetSuffixes: input.keys)
        let targets = try PHMAdapterApplicator.resolveTargets(
            in: model,
            spec: spec,
            targetSuffixes: input.keys,
            includeExtendedQuantized: true,
            allowGlobalScale: true
        )
        let params = PreparedFactorParams(rank: rank, scale: scale, initMethod: input.initMethod, options: input.options)
        let prepared: PreparedFactorMaps = switch input.initMethod {
        case .eva:
            try buildStreamingEVAFactors(
                model: model, targets: targets, sequences: input.calibrationSequences, params: params
            )
        case .cordaIPM, .cordaKPM:
            try buildStreamingCorDAFactors(
                model: model, targets: targets, sequences: input.calibrationSequences, params: params
            )
        default:
            try buildPreparedFactors(targets: targets, stats: [:], params: params)
        }
        let chosenFirst = input.layers?.min() ?? 0
        let layerCount = blocks.isEmpty ? 1 : max(1, blocks.count - chosenFirst)
        return SpectralInitBundle(
            method: input.initMethod,
            rank: rank,
            scale: scale,
            isDoRA: isDoRA,
            numLayers: layerCount,
            targetKeys: Array(Set(targets.map(\.relativeKey))).sorted(),
            initialA: prepared.a,
            initialB: prepared.b,
            perLayerRanks: prepared.ranks,
            perLayerScales: prepared.scales,
            preparedResiduals: prepared.residuals,
            initialMagnitudes: isDoRA ? buildInitialMagnitudes(targets: targets) : [:]
        )
    }

    @discardableResult
    static func applyPrepared(
        to model: Module,
        bundle: inout SpectralInitBundle
    ) throws(BasaltError) -> LoRAConfiguration {
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw .invalidRequestStructure(details: "spectral_lora: an adapter is already applied; revert it before applying another")
        }
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        model.freeze()
        var replacements: [(String, Module)] = []
        replacements.reserveCapacity(bundle.initialA.count)
        for path in bundle.initialA.keys.sorted() {
            guard let linear = modules[path] as? Linear,
                  let a0 = bundle.initialA[path],
                  let b0 = bundle.initialB[path] else { continue }
            let layerScale = bundle.perLayerScales[path] ?? bundle.scale
            let factors = SpectralPreparedFactors(
                a: a0,
                b: b0,
                preparedResidual: bundle.preparedResiduals[path],
                magnitude: bundle.initialMagnitudes[path]
            )
            let wrapped: Module = if bundle.isDoRA {
                try SpectralDoRALinear.wrappedPrepared(linear: linear, scale: layerScale, initMethod: bundle.method, factors: factors)
            } else {
                try SpectralLoRALinear.wrappedPrepared(linear: linear, scale: layerScale, initMethod: bundle.method, factors: factors)
            }
            cachePreparedOutputs(for: wrapped, path: path, into: &bundle)
            replacements.append((path, wrapped))
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: replacements)
        MLXInferenceEngine.settle(model)
        return bundle.configuration
    }

    @discardableResult
    static func applyPrepared(
        to model: Module,
        bundle: SpectralInitBundle
    ) throws(BasaltError) -> LoRAConfiguration {
        var copy = bundle
        return try applyPrepared(to: model, bundle: &copy)
    }
}

extension SpectralLoRAApplicator {
    private static func resolvedLoRAParams(_ method: AdapterMethod) throws(BasaltError) -> (rank: Int, scale: Float, isDoRA: Bool) {
        switch method {
        case .lora(let rank, let scale):
            return (rank, scale, false)
        case .dora(let rank, let scale):
            return (rank, scale, true)
        default:
            throw .invalidRequestStructure(details: "spectral_lora: --adapter-init requires lora or dora adapter method")
        }
    }

    private struct PreparedFactorParams {
        let rank: Int
        let scale: Float
        let initMethod: AdapterInitMethod
        let options: SpectralInitOptions
    }

    private struct PreparedFactorMaps {
        var a: [String: MLXArray] = [:]
        var b: [String: MLXArray] = [:]
        var ranks: [String: Int] = [:]
        var scales: [String: Float] = [:]
        var residuals: [String: SpectralPreparedResidual] = [:]
    }

    private static func appendDecomposed(
        target: PHMAdapterApplicator.TargetProjection,
        decomp: SpectralDecomposition,
        params: PreparedFactorParams,
        into out: inout PreparedFactorMaps
    ) {
        out.a[target.fullPath] = decomp.a
        out.b[target.fullPath] = decomp.b
        out.ranks[target.fullPath] = params.rank
        out.scales[target.fullPath] = params.scale
        if params.initMethod.modifiesBaseWeight {
            out.residuals[target.fullPath] = makePreparedResidual(for: target.linear, denseResidual: decomp.residual)
        }
    }

    private static func buildPreparedFactors(
        targets: [PHMAdapterApplicator.TargetProjection],
        stats: [String: ActivationStats],
        params: PreparedFactorParams
    ) throws(BasaltError) -> PreparedFactorMaps {
        if params.initMethod == .eva {
            return try buildEVAFactors(targets: targets, stats: stats, params: params)
        }
        var out = PreparedFactorMaps()
        for (index, target) in targets.enumerated() {
            let dense = SpectralLoRAMath.baseDenseWeight(of: target.linear)
            if params.initMethod == .loftq || params.initMethod == .qpissa || params.initMethod == .irQLoRA,
               let meta = QuantAlignedTargetFormat.from(linear: target.linear) {
                let spec = SpectralDecomposeSpec(
                    format: meta.format,
                    directGlobalScale: meta.directGlobalScale,
                    rank: params.rank,
                    scale: params.scale,
                    initMethod: params.initMethod,
                    loftqIterations: params.options.loftqIterations,
                    computeDType: PEFTLoRAReader.computeType(of: target.linear)
                )
                let (pack, a, b) = try QuantizedSpectralLoRALinear.decomposeForFormat(dense: dense, spec: spec)
                out.a[target.fullPath] = a
                out.b[target.fullPath] = b
                out.ranks[target.fullPath] = params.rank
                out.scales[target.fullPath] = params.scale
                out.residuals[target.fullPath] = .custom(pack)
                if index % 8 == 7 { Memory.clearCache() }
                continue
            }
            let decomp: SpectralDecomposition
            if params.initMethod == .cordaIPM || params.initMethod == .cordaKPM {
                guard let layerStats = stats[target.fullPath] else {
                    throw .invalidRequestStructure(details: "corda: missing activation statistics for \(target.fullPath)")
                }
                decomp = try SpectralInitMath.decomposeCorDA(
                    weight: dense, stats: layerStats, rank: params.rank, scale: params.scale,
                    mode: params.initMethod, options: params.options
                )
            } else {
                decomp = try SpectralInitMath.decompose(
                    weight: dense, rank: params.rank, scale: params.scale,
                    method: params.initMethod, options: params.options
                )
            }
            appendDecomposed(target: target, decomp: decomp, params: params, into: &out)
            if index % 8 == 7 { Memory.clearCache() }
        }
        Memory.clearCache()
        return out
    }
}

extension SpectralLoRAApplicator {
    private static func buildEVAFactors(
        targets: [PHMAdapterApplicator.TargetProjection],
        stats: [String: ActivationStats],
        params: PreparedFactorParams
    ) throws(BasaltError) -> PreparedFactorMaps {
        let maxCandidateRank = evaCandidateRank(params: params)
        var spectra: [String: EVASpectrum] = [:]
        for target in targets {
            guard let layerStats = stats[target.fullPath] else {
                throw .invalidRequestStructure(details: "eva: missing activation statistics for \(target.fullPath)")
            }
            spectra[target.fullPath] = SpectralInitMath.evaSpectrum(stats: layerStats, maxRank: maxCandidateRank, seed: params.options.seed)
        }
        return try decomposeEVAFromSpectra(targets: targets, spectra: spectra, maxCandidateRank: maxCandidateRank, params: params)
    }

    private static func evaCandidateRank(
        params: PreparedFactorParams
    ) -> Int {
        params.options.evaRedistributeRanks
            ? min(AdapterMethod.allowedRanks.upperBound, max(params.rank * 2, params.rank))
            : params.rank
    }

    private static func decomposeEVAFromSpectra(
        targets: [PHMAdapterApplicator.TargetProjection],
        spectra: [String: EVASpectrum],
        maxCandidateRank: Int,
        params: PreparedFactorParams
    ) throws(BasaltError) -> PreparedFactorMaps {
        var rankInputs: [(path: String, outputs: Int, inputs: Int, explainedVariances: [Float])] = []
        for target in targets {
            guard let spec = spectra[target.fullPath] else {
                throw .invalidRequestStructure(details: "eva: missing activation statistics for \(target.fullPath)")
            }
            let (outDims, inDims) = target.linear.shape
            rankInputs.append((target.fullPath, outDims, inDims, spec.explainedVariances))
        }
        let allocated: [String: Int] = params.options.evaRedistributeRanks
            ? SpectralInitMath.allocateEVARanks(spectra: rankInputs, baseRank: params.rank, maxRank: maxCandidateRank)
            : Dictionary(uniqueKeysWithValues: targets.map { ($0.fullPath, params.rank) })
        var out = PreparedFactorMaps()
        out.ranks = allocated
        for target in targets {
            let (outDims, inDims) = target.linear.shape
            let layerRank = allocated[target.fullPath] ?? params.rank
            let decomp = SpectralInitMath.decomposeEVA(outDims: outDims, inDims: inDims, rank: layerRank, spectrum: spectra[target.fullPath]!)
            out.a[target.fullPath] = decomp.a
            out.b[target.fullPath] = decomp.b
            out.scales[target.fullPath] = params.scale
        }
        return out
    }

    private static func makePreparedResidual(for linear: Linear, denseResidual: MLXArray) -> SpectralPreparedResidual {
        let computeDType = PEFTLoRAReader.computeType(of: linear)
        if let meta = QuantAlignedTargetFormat.from(linear: linear), SpectralLoRALinear.usesCustomBaseWrapper(linear) {
            let pack = QuantAlignedQuantizer.quantize(
                denseResidual, format: meta.format, dtype: computeDType, directGlobalScale: meta.directGlobalScale
            )
            return .custom(pack)
        }
        if let q = linear as? QuantizedLinear {
            let qRes = MLX.quantized(
                denseResidual.asType(computeDType), groupSize: q.groupSize,
                bits: q.bits, mode: q.mode, globalScale: q.globalScale
            )
            eval(qRes.wq, qRes.scales)
            return .quantized(weight: qRes.wq, scales: qRes.scales, biases: qRes.biases)
        }
        let resTyped = denseResidual.asType(linear.weight.dtype)
        eval(resTyped)
        return .dense(resTyped)
    }
}

extension SpectralLoRAApplicator {

    private static func buildInitialMagnitudes(targets: [PHMAdapterApplicator.TargetProjection]) -> [String: MLXArray] {
        var magnitudes: [String: MLXArray] = [:]
        magnitudes.reserveCapacity(targets.count)
        for (index, target) in targets.enumerated() {
            let computeDType = PEFTLoRAReader.computeType(of: target.linear)
            let dense = SpectralLoRAMath.baseDenseWeight(of: target.linear)
            let mag = MLX.maximum(MLXLinalg.norm(dense, axis: 1), MLXArray(Float(1e-8))).asType(computeDType)
            eval(mag)
            magnitudes[target.fullPath] = mag
            if index % 16 == 15 { Memory.clearCache() }
        }
        Memory.clearCache()
        return magnitudes
    }

    private static func buildStreamingEVAFactors(
        model: any LanguageModel,
        targets: [PHMAdapterApplicator.TargetProjection],
        sequences: [[Int]],
        params: PreparedFactorParams
    ) throws(BasaltError) -> PreparedFactorMaps {
        let maxCandidateRank = evaCandidateRank(params: params)
        let targetsByPath = Dictionary(uniqueKeysWithValues: targets.map { ($0.fullPath, $0) })
        var spectra: [String: EVASpectrum] = [:]
        try ActivationCalibrationCollector.collectWaves(
            model: model, targetPaths: targets.map(\.fullPath), sequences: sequences
        ) { waveStats in
            for (path, layerStats) in waveStats where targetsByPath[path] != nil {
                spectra[path] = SpectralInitMath.evaSpectrum(stats: layerStats, maxRank: maxCandidateRank, seed: params.options.seed)
            }
        }
        return try decomposeEVAFromSpectra(targets: targets, spectra: spectra, maxCandidateRank: maxCandidateRank, params: params)
    }

    private static func buildStreamingCorDAFactors(
        model: any LanguageModel,
        targets: [PHMAdapterApplicator.TargetProjection],
        sequences: [[Int]],
        params: PreparedFactorParams
    ) throws(BasaltError) -> PreparedFactorMaps {
        let targetsByPath = Dictionary(uniqueKeysWithValues: targets.map { ($0.fullPath, $0) })
        var out = PreparedFactorMaps()
        try ActivationCalibrationCollector.collectWaves(
            model: model, targetPaths: targets.map(\.fullPath), sequences: sequences
        ) { waveStats throws(BasaltError) in
            for (index, target) in targets.enumerated() {
                guard let layerStats = waveStats[target.fullPath] else { continue }
                let dense = SpectralLoRAMath.baseDenseWeight(of: target.linear)
                let decomp = try SpectralInitMath.decomposeCorDA(
                    weight: dense, stats: layerStats, rank: params.rank, scale: params.scale,
                    mode: params.initMethod, options: params.options
                )
                appendDecomposed(target: target, decomp: decomp, params: params, into: &out)
                if index % 8 == 7 { Memory.clearCache() }
            }
        }
        for target in targets where targetsByPath[target.fullPath] != nil && out.a[target.fullPath] == nil {
            throw .invalidRequestStructure(details: "corda: missing activation statistics for \(target.fullPath)")
        }
        Memory.clearCache()
        return out
    }

    private static func cachePreparedOutputs(for wrapped: Module, path: String, into bundle: inout SpectralInitBundle) {
        if bundle.method.modifiesBaseWeight, bundle.preparedResiduals[path] == nil {
            if let q = wrapped as? QuantizedLinear {
                bundle.preparedResiduals[path] = .quantized(weight: q.weight, scales: q.scales, biases: q.biases)
            } else if let linear = wrapped as? Linear {
                bundle.preparedResiduals[path] = .dense(linear.weight)
            }
        }
        if bundle.isDoRA, bundle.initialMagnitudes[path] == nil,
           let spectral = wrapped as? SpectralLoRAAdapterLayer, let mag = spectral.doraMagnitude {
            bundle.initialMagnitudes[path] = mag
        }
    }
}
