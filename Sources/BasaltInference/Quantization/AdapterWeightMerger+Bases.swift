import BasaltCore
import Foundation
import MLX
import MLXLMCommon

enum BasisWeightOp {
    case fourierFT(coeffs: MLXArray, config: FourierFTConfig, layerSeed: UInt64)
    case hira(loraA: MLXArray, loraB: MLXArray, scale: Float)
    case rora(loraA: MLXArray, loraB: MLXArray, gamma: MLXArray?, effectiveScale: Float)
    case lrLoRA(loraA: MLXArray, loraB: MLXArray, knotWeights: MLXArray, knotCenters: MLXArray, knotScales: MLXArray, scale: Float)
    case red(lScale: MLXArray)
    case sparseCOO(rows: MLXArray, cols: MLXArray, values: MLXArray, scale: Float)
    case waveFT(coeffs: MLXArray, config: SparseWeightConfig, layerSeed: UInt64)
    case vera(lambdaD: MLXArray, lambdaB: MLXArray, sharedA: MLXArray, sharedB: MLXArray, scale: Float)
    case phm(phmA: MLXArray, phmS: MLXArray, phmT: MLXArray, scale: Float)
    case oft(oftR: MLXArray, blockSize: Int, parameterization: OrthogonalParameterization)

    func apply(to weight: MLXArray, layer: String) throws(WeightConverter.Failure) -> MLXArray {
        guard weight.ndim == 2 else {
            throw .malformed("adapter \(layer): expected 2D weight matrix, got \(weight.shape)")
        }
        let base32 = weight.asType(.float32)
        let result32: MLXArray
        switch self {
        case .vera, .phm, .oft:
            result32 = try applyStructured(base32: base32, layer: layer)
        default:
            result32 = try applyFactorOrSparse(base32: base32, layer: layer)
        }
        eval(result32)
        return result32.asType(weight.dtype)
    }

    private func applyFactorOrSparse(base32: MLXArray, layer: String) throws(WeightConverter.Failure) -> MLXArray {
        let outDim = base32.dim(0)
        let inDim = base32.dim(1)
        switch self {
        case .fourierFT(let coeffs, let config, let layerSeed):
            let (plan, _) = FourierFTMath.buildScatterPlan(rows: outDim, cols: inDim, count: coeffs.size, seed: layerSeed)
            return base32 + FourierFTMath.materializeDelta(coeffs: coeffs, plan: plan, scale: config.scale)
        case .hira(let loraA, let loraB, let scale):
            try BasisWeightMergerHelpers.checkShapes(a: loraA, b: loraB, outDim: outDim, inDim: inDim, layer: layer)
            return base32 + HiRAMath.materializeDelta(baseWeight: base32, loraA: loraA, loraB: loraB, scale: scale)
        case .rora(let loraA, let loraB, let gamma, let effectiveScale):
            try BasisWeightMergerHelpers.checkShapes(a: loraA, b: loraB, outDim: outDim, inDim: inDim, layer: layer)
            return base32 + RoRAMath.materializeDelta(loraA: loraA, loraB: loraB, gamma: gamma, effectiveScale: effectiveScale)
        case .lrLoRA(let loraA, let loraB, let kw, let kc, let ks, let scale):
            try BasisWeightMergerHelpers.checkShapes(a: loraA, b: loraB, outDim: outDim, inDim: inDim, layer: layer)
            return base32 + LRLoRAMath.materializeDelta(loraA: loraA, loraB: loraB, knotWeights: kw, knotCenters: kc, knotScales: ks, scale: scale)
        case .red(let lScale):
            guard lScale.ndim == 1, lScale.dim(0) == outDim else {
                throw .malformed("RED adapter \(layer): l_scale shape \(lScale.shape) does not match outDim \(outDim)")
            }
            return base32 + REDMath.materializeWeightDelta(baseWeight: base32, lScale: lScale)
        case .sparseCOO(let rows, let cols, let values, let scale):
            guard rows.shape == cols.shape, rows.shape == values.shape else {
                throw .malformed("sparse adapter \(layer): mismatched COO tensor shapes")
            }
            return base32 + SparseCOOStore.materializeDelta(rows: rows, cols: cols, values: values, outDim: outDim, inDim: inDim, scale: scale)
        case .waveFT(let coeffs, let config, let layerSeed):
            let plan = WaveFTMath.buildPlan(outDim: outDim, inDim: inDim, count: coeffs.size, seed: layerSeed, family: config.wavelet)
            return base32 + WaveFTMath.materializeDelta(waveCoeffs: coeffs, plan: plan, scale: config.scale)
        default:
            return base32
        }
    }

    private func applyStructured(base32: MLXArray, layer: String) throws(WeightConverter.Failure) -> MLXArray {
        let outDim = base32.dim(0)
        let inDim = base32.dim(1)
        switch self {
        case .vera(let lambdaD, let lambdaB, let sharedA, let sharedB, let scale):
            guard lambdaD.ndim == 1,
                  lambdaB.ndim == 1,
                  sharedA.ndim == 2,
                  sharedB.ndim == 2,
                  lambdaD.dim(0) > 0,
                  lambdaD.dim(0) <= sharedA.dim(1),
                  lambdaD.dim(0) <= sharedB.dim(0),
                  lambdaB.dim(0) == outDim,
                  inDim <= sharedA.dim(0),
                  outDim <= sharedB.dim(1) else {
                throw .malformed("VeRA adapter \(layer): incompatible scaling shape for [\(outDim), \(inDim)]")
            }
            let sliced = VeRAMath.sliceBasis(sharedA: sharedA, sharedB: sharedB, inputDims: inDim, outputDims: outDim, rank: lambdaD.dim(0))
            return base32 + VeRAMath.materializeDelta(a: sliced.a, b: sliced.b, lambdaD: lambdaD, lambdaB: lambdaB, scale: scale)
        case .phm(let phmA, let phmS, let phmT, let scale):
            let n = phmA.dim(0)
            guard phmA.ndim == 3, phmS.ndim == 3, phmT.ndim == 3, n > 0, outDim.isMultiple(of: n), inDim.isMultiple(of: n),
                  phmS.dim(1) == outDim / n, phmT.dim(1) == inDim / n else {
                throw .malformed("PHM adapter \(layer): incompatible factor shapes for [\(outDim), \(inDim)]")
            }
            return base32 + MLXArray(scale) * PHMContraction.materializeDelta(basis: phmA, factorS: phmS, factorT: phmT)
        case .oft(let oftR, let blockSize, let parameterization):
            guard blockSize >= 2, inDim.isMultiple(of: blockSize), oftR.ndim == 2 else {
                throw .malformed("OFT adapter \(layer): block_size \(blockSize) incompatible with inDim \(inDim)")
            }
            let basis = OFTSkewBasis(blockSize: blockSize)
            let blocks = OFTMath.orthogonalBlocks(params: oftR, basis: basis, parameterization: parameterization)
            return OFTMath.rotateWeight(base32, blocks: blocks)
        default:
            return base32
        }
    }
}

enum BiasMergeOp {
    case bitfit(deltaBias: MLXArray)
    case red(lScale: MLXArray, lBias: MLXArray)

    func merged(existing: MLXArray?, fallbackDType: DType, layer: String) throws(WeightConverter.Failure) -> MLXArray? {
        if let existing, existing.ndim != 1 {
            throw .malformed("adapter \(layer): expected 1D bias vector, got \(existing.shape)")
        }
        switch self {
        case .bitfit(let deltaBias):
            guard deltaBias.ndim == 1, existing == nil || deltaBias.dim(0) == existing?.dim(0) else {
                throw .malformed("BitFit adapter \(layer): delta_bias shape \(deltaBias.shape) does not match \(existing?.shape ?? [])")
            }
            return BitFitMath.mergedBias(originalBias: existing, deltaBias: deltaBias, fallbackDType: fallbackDType)
        case .red(let lScale, let lBias):
            guard lScale.ndim == 1, lBias.ndim == 1, lScale.dim(0) == lBias.dim(0),
                  existing == nil || lBias.dim(0) == existing?.dim(0) else {
                throw .malformed("RED adapter \(layer): incompatible bias shapes \(lScale.shape), \(lBias.shape)")
            }
            return REDMath.mergedBias(baseBias: existing, lScale: lScale, lBias: lBias, targetDType: existing?.dtype ?? fallbackDType)
        }
    }
}

struct BasisMergePayload {
    let weightOps: [String: BasisWeightOp]
    let biasOps: [String: BiasMergeOp]
}

enum BasisWeightMergerHelpers: Sendable {
    static let basisFineTuneTypes: Set<String> = [
        "vera", "phm", "oft",
        "fourierft", "hira", "rora", "lrlora", "red", "bitfit",
        "shira", "waveft", "fishmask", "diff_pruning",
    ]

    static func checkShapes(a: MLXArray, b: MLXArray, outDim: Int, inDim: Int, layer: String) throws(WeightConverter.Failure) {
        guard a.ndim == 2, b.ndim == 2, a.dim(0) == inDim, b.dim(1) == outDim, a.dim(1) == b.dim(0) else {
            throw .malformed("adapter \(layer): incompatible factor shapes \(a.shape), \(b.shape) for [\(outDim), \(inDim)]")
        }
    }

    static func tensor(_ arrays: [String: MLXArray], layer: String, key: String) throws(WeightConverter.Failure) -> MLXArray {
        guard let arr = arrays["\(layer).\(key)"] else {
            throw .malformed("adapter \(layer) is missing required tensor .\(key)")
        }
        return arr
    }

    struct AdaptedBaseMapping {
        let adapter: String
        let source: String
    }

    static func adaptedBases(in arrays: [String: MLXArray], keys: [String: URL]) throws(WeightConverter.Failure) -> [AdaptedBaseMapping] {
        var seen: [String: String] = [:]
        for tensorKey in arrays.keys {
            guard let dot = tensorKey.lastIndex(of: ".") else {
                throw .malformed("adapter tensor key '\(tensorKey)' has invalid format")
            }
            let base = String(tensorKey[..<dot])
            guard let sourceBase = LoRAUpdate.matchedWeightBase(base, in: keys) else {
                throw .malformed("\(tensorKey) belongs to no linear weight in the source model")
            }
            seen[base] = sourceBase
        }
        guard !seen.isEmpty else {
            throw .malformed("adapter contains no weights matching source model layers")
        }
        return seen.keys.sorted().compactMap { key in
            seen[key].map { AdaptedBaseMapping(adapter: key, source: $0) }
        }
    }

    static func loadBasisMerge(
        fineTuneType: String,
        configData: Data,
        directory: URL,
        keys: [String: URL],
        quantization: BaseConfiguration.PerLayerQuantization?
    ) throws(WeightConverter.Failure) -> BasisMergePayload {
        let arrays: [String: MLXArray]
        do {
            arrays = try MLX.loadArrays(url: directory.appending(component: "adapters.safetensors"))
        } catch {
            throw .malformed("adapters.safetensors is unreadable: \(error.localizedDescription)")
        }
        let bases = try adaptedBases(in: arrays, keys: keys)
        switch fineTuneType {
        case "vera":
            return try loadVeRA(configData: configData, arrays: arrays, bases: bases, keys: keys, quantization: quantization)
        case "phm":
            return try loadPHM(configData: configData, arrays: arrays, bases: bases)
        case "oft":
            return try loadOFT(configData: configData, arrays: arrays, bases: bases)
        default:
            return try loadGenericBasis(configData: configData, arrays: arrays, bases: bases)
        }
    }
}

extension BasisWeightMergerHelpers {
    private static func loadVeRA(
        configData: Data,
        arrays: [String: MLXArray],
        bases: [AdaptedBaseMapping],
        keys: [String: URL],
        quantization: BaseConfiguration.PerLayerQuantization?
    ) throws(WeightConverter.Failure) -> BasisMergePayload {
        let cfg: VeRAConfig
        if let vera = try? JSONDecoder().decode(VeRAAdapterConfiguration.self, from: configData) {
            let p = vera.veraParameters
            cfg = VeRAConfig(rank: p.rank, dInitial: p.dInitial, scale: p.scale, seed: p.seed)
        } else if let gen = try? JSONDecoder().decode(GenericBasisAdapterConfiguration.self, from: configData),
                  case .vera(let vCfg) = gen.basisParameters.method {
            cfg = vCfg
        } else {
            throw .malformed("adapter_config.json is not a valid VeRA configuration")
        }
        let (maxIn, maxOut) = inferMaxDimensions(bases: bases.map(\.source), keys: keys, quantization: quantization)
        let basis = VeRAMath.makeSharedBasis(maxIn: maxIn, maxOut: maxOut, config: cfg)
        var ops: [String: BasisWeightOp] = [:]
        for entry in bases {
            let ld = try tensor(arrays, layer: entry.adapter, key: "vera_lambda_d")
            let lb = try tensor(arrays, layer: entry.adapter, key: "vera_lambda_b")
            ops[entry.source] = .vera(lambdaD: ld, lambdaB: lb, sharedA: basis.sharedA, sharedB: basis.sharedB, scale: cfg.scale)
        }
        return BasisMergePayload(weightOps: ops, biasOps: [:])
    }

    private static func inferMaxDimensions(
        bases: [String],
        keys: [String: URL],
        quantization: BaseConfiguration.PerLayerQuantization?
    ) -> (maxIn: Int, maxOut: Int) {
        var infos: [String: ModelInspector.Tensor] = [:]
        var visited: Set<URL> = []
        for base in bases {
            for suffix in [".weight", ".scales"] {
                guard let rawURL = keys["\(base)\(suffix)"] else { continue }
                let resolvedURL = rawURL.resolvingSymlinksInPath()
                guard visited.insert(resolvedURL).inserted else { continue }
                let size = (try? FileManager.default.attributesOfItem(atPath: resolvedURL.path)[.size] as? Int64) ?? 0
                if case .success(let hdr) = ModelInspector.readSafetensors(at: resolvedURL, fileSize: size) {
                    for (k, info) in hdr.tensors { infos[k] = info }
                }
            }
        }
        var maxOut = 1
        var maxIn = 1
        for base in bases {
            if let q = quantization?.resolvedQuantization(layer: base), let sc = infos["\(base).scales"]?.shape, sc.count == 2 {
                maxOut = max(maxOut, sc[0])
                maxIn = max(maxIn, sc[1] * q.groupSize)
            } else if let wInfo = infos["\(base).weight"], wInfo.shape.count == 2 {
                let w = wInfo.shape
                maxOut = max(maxOut, w[0])
                let packedStride = wInfo.dtype == "U32" ? 8 : 1
                maxIn = max(maxIn, infos["\(base).scales"] != nil ? w[1] * packedStride : w[1])
            }
        }
        return (maxIn, maxOut)
    }

    private static func loadPHM(
        configData: Data,
        arrays: [String: MLXArray],
        bases: [AdaptedBaseMapping]
    ) throws(WeightConverter.Failure) -> BasisMergePayload {
        let cfg: PHMAdapterConfiguration
        do {
            cfg = try JSONDecoder().decode(PHMAdapterConfiguration.self, from: configData)
        } catch {
            throw .malformed("adapter_config.json is not a PHM config: \(error.localizedDescription)")
        }
        let sharedBasis = bases.compactMap { arrays["\($0.adapter).phm_a"] }.first
        var ops: [String: BasisWeightOp] = [:]
        for entry in bases {
            guard let phmA = arrays["\(entry.adapter).phm_a"] ?? sharedBasis else {
                throw .malformed("PHM adapter \(entry.adapter) is missing .phm_a basis")
            }
            let phmS = try tensor(arrays, layer: entry.adapter, key: "phm_s")
            let phmT = try tensor(arrays, layer: entry.adapter, key: "phm_t")
            ops[entry.source] = .phm(phmA: phmA, phmS: phmS, phmT: phmT, scale: cfg.phmParameters.scale)
        }
        return BasisMergePayload(weightOps: ops, biasOps: [:])
    }

    private static func loadOFT(
        configData: Data,
        arrays: [String: MLXArray],
        bases: [AdaptedBaseMapping]
    ) throws(WeightConverter.Failure) -> BasisMergePayload {
        let cfg: OFTAdapterConfiguration
        do {
            cfg = try JSONDecoder().decode(OFTAdapterConfiguration.self, from: configData)
        } catch {
            throw .malformed("adapter_config.json is not an OFT config: \(error.localizedDescription)")
        }
        var ops: [String: BasisWeightOp] = [:]
        for entry in bases {
            let oftR = try tensor(arrays, layer: entry.adapter, key: "oft_r")
            ops[entry.source] = .oft(oftR: oftR, blockSize: cfg.oftParameters.blockSize, parameterization: cfg.oftParameters.parameterization)
        }
        return BasisMergePayload(weightOps: ops, biasOps: [:])
    }
}

extension BasisWeightMergerHelpers {
    private static func loadGenericBasis(
        configData: Data,
        arrays: [String: MLXArray],
        bases: [AdaptedBaseMapping]
    ) throws(WeightConverter.Failure) -> BasisMergePayload {
        let cfg: GenericBasisAdapterConfiguration
        do {
            cfg = try JSONDecoder().decode(GenericBasisAdapterConfiguration.self, from: configData)
        } catch {
            throw .malformed("adapter_config.json is not a generic basis config: \(error.localizedDescription)")
        }
        var weightOps: [String: BasisWeightOp] = [:]
        var biasOps: [String: BiasMergeOp] = [:]
        for entry in bases {
            try collectLayerOp(method: cfg.basisParameters.method, arrays: arrays, entry: entry, weightOps: &weightOps, biasOps: &biasOps)
        }
        return BasisMergePayload(weightOps: weightOps, biasOps: biasOps)
    }

    private static func collectLayerOp(
        method: AdapterMethod,
        arrays: [String: MLXArray],
        entry: AdaptedBaseMapping,
        weightOps: inout [String: BasisWeightOp],
        biasOps: inout [String: BiasMergeOp]
    ) throws(WeightConverter.Failure) {
        let base = entry.adapter
        let dst = entry.source
        switch method {
        case .fourierFT(let c):
            let seed = BasisLayerSupport.layerSeed(baseSeed: c.seed, path: base)
            weightOps[dst] = .fourierFT(coeffs: try tensor(arrays, layer: base, key: "fourier_coeffs"), config: c, layerSeed: seed)
        case .hira(let c):
            weightOps[dst] = .hira(loraA: try tensor(arrays, layer: base, key: "lora_a"), loraB: try tensor(arrays, layer: base, key: "lora_b"), scale: c.scale)
        case .rora(let c):
            weightOps[dst] = .rora(loraA: try tensor(arrays, layer: base, key: "lora_a"), loraB: try tensor(arrays, layer: base, key: "lora_b"), gamma: arrays["\(base).rora_gamma"], effectiveScale: c.effectiveScale)
        case .lrLoRA(let c):
            weightOps[dst] = .lrLoRA(
                loraA: try tensor(arrays, layer: base, key: "lora_a"),
                loraB: try tensor(arrays, layer: base, key: "lora_b"),
                knotWeights: try tensor(arrays, layer: base, key: "knot_weights"),
                knotCenters: try tensor(arrays, layer: base, key: "knot_centers"),
                knotScales: try tensor(arrays, layer: base, key: "knot_scales"),
                scale: c.scale
            )
        case .red:
            let lScale = try tensor(arrays, layer: base, key: "l_scale")
            let lBias = try tensor(arrays, layer: base, key: "l_bias")
            weightOps[dst] = .red(lScale: lScale)
            biasOps[dst] = .red(lScale: lScale, lBias: lBias)
        case .bitFit:
            biasOps[dst] = .bitfit(deltaBias: try tensor(arrays, layer: base, key: "delta_bias"))
        case .sparse(let c) where c.kind == .waveft:
            let seed = BasisLayerSupport.layerSeed(baseSeed: c.seed, path: base)
            weightOps[dst] = .waveFT(coeffs: try tensor(arrays, layer: base, key: "wave_coeffs"), config: c, layerSeed: seed)
        case .sparse(let c):
            weightOps[dst] = .sparseCOO(
                rows: try tensor(arrays, layer: base, key: "sparse_rows"),
                cols: try tensor(arrays, layer: base, key: "sparse_cols"),
                values: try tensor(arrays, layer: base, key: "sparse_values"),
                scale: c.scale
            )
        default:
            throw .malformed("unsupported adapter method '\(method.fineTuneType)' in WeightConverter")
        }
    }
}
