import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import BasaltCore

public struct ConceptBottleneckMetrics: Sendable, Equatable, Codable {
    public var reconstructionMSE: Double
    public var meanL0: Double
    public var decoderOrthogonality: Double
    public var latentDecorrelation: Double

    public init(
        reconstructionMSE: Double,
        meanL0: Double,
        decoderOrthogonality: Double,
        latentDecorrelation: Double
    ) {
        self.reconstructionMSE = reconstructionMSE
        self.meanL0 = meanL0
        self.decoderOrthogonality = decoderOrthogonality
        self.latentDecorrelation = latentDecorrelation
    }
}

public final class ConceptBottleneckAE: Module {
    @ModuleInfo(key: "sae") public var sae: SparseAutoencoderModule

    public let config: ConceptBottleneckConfig
    public var inputDim: Int { config.inputDim }
    public var saeDim: Int { config.saeDim }

    public init(config: ConceptBottleneckConfig) throws(BasaltError) {
        try config.validate(prefix: "cbae")
        self.config = config
        _sae.wrappedValue = SparseAutoencoderModule(
            inputDim: config.inputDim,
            saeDim: config.saeDim,
            sparsityMode: config.sparsityMode
        )
        super.init()
        train(false)
        eval(self)
    }
}

extension ConceptBottleneckAE {
    public func encode(_ x: MLXArray) -> MLXArray {
        sae.encode(x)
    }

    public func decode(_ z: MLXArray) -> MLXArray {
        sae.decode(z)
    }

    public func callAsFunction(_ x: MLXArray) -> (latents: MLXArray, reconstruction: MLXArray) {
        sae(x)
    }

    public func decoderOrthogonalityLoss() -> MLXArray {
        guard saeDim > 1 else { return MLXArray(Float(0)) }
        let w = sae.decoder.weight.asType(.float32)
        let denom = maximum(sqrt(sum(w * w, axis: 0, keepDims: true)), MLXArray(Float(1e-12)))
        let unit = w / denom
        let gram = matmul(unit.T, unit)
        let offDiag = gram - MLXArray.eye(saeDim, dtype: .float32)
        return sum(square(offDiag)) / MLXArray(Float(saeDim * (saeDim - 1)))
    }

    public func latentDecorrelationLoss(_ z: MLXArray) -> MLXArray {
        let z32 = z.asType(.float32)
        let batch = z32.dim(0)
        guard batch >= 2, saeDim > 1 else { return MLXArray(Float(0)) }
        let centered = z32 - mean(z32, axis: 0, keepDims: true)
        let cov = matmul(centered.T, centered) / MLXArray(Float(batch - 1))
        let offDiagMask = MLXArray(Float(1)) - MLXArray.eye(saeDim, dtype: .float32)
        let offDiag = cov * offDiagMask
        return sum(square(offDiag)) / MLXArray(Float(saeDim * (saeDim - 1)))
    }

    public func lossBreakdown(for x: MLXArray) -> (
        total: MLXArray,
        recon: MLXArray,
        sparsity: MLXArray,
        ortho: MLXArray,
        decorr: MLXArray
    ) {
        let x32 = x.asType(.float32)
        let (z, xHat) = sae(x32)
        let recon = mean(square(xHat - x32))
        let sparsity = mean(abs(z))
        let ortho = decoderOrthogonalityLoss()
        let decorr = latentDecorrelationLoss(z)
        let total = MLXArray(config.reconWeight) * recon
            + MLXArray(config.l1Weight) * sparsity
            + MLXArray(config.orthoWeight) * ortho
            + MLXArray(config.decorrWeight) * decorr
        return (total, recon, sparsity, ortho, decorr)
    }
}

extension ConceptBottleneckAE {
    public func evaluateMetrics(on x: MLXArray) throws(BasaltError) -> ConceptBottleneckMetrics {
        guard x.ndim == 2, x.dim(0) >= 1, x.dim(1) == inputDim else {
            throw .invalidRequestStructure(details: "cbae: expected hidden tensor shape [N, \(inputDim)]")
        }
        let (_, recon, _, ortho, decorr) = lossBreakdown(for: x)
        let z = encode(x)
        let l0 = mean(sum((abs(z) .> Float(0)).asType(.float32), axis: -1))
        eval(recon, l0, ortho, decorr)
        let mseVal = Double(recon.item(Float.self))
        let l0Val = Double(l0.item(Float.self))
        let orthoVal = Double(ortho.item(Float.self))
        let decorrVal = Double(decorr.item(Float.self))
        guard mseVal.isFinite, l0Val.isFinite, orthoVal.isFinite, decorrVal.isFinite else {
            throw .inferenceError("cbae: non-finite evaluation metrics")
        }
        return ConceptBottleneckMetrics(
            reconstructionMSE: mseVal,
            meanL0: l0Val,
            decoderOrthogonality: orthoVal,
            latentDecorrelation: decorrVal
        )
    }

    public static func trainOnHidden(
        _ hidden: MLXArray,
        config: ConceptBottleneckConfig,
        iterations: Int = 24,
        learningRate: Float = 1e-2,
        maxGradNorm: Float = 1.0,
        seed: UInt64 = 42
    ) throws(BasaltError) -> (ae: ConceptBottleneckAE, losses: [Float], metrics: ConceptBottleneckMetrics) {
        try config.validate(prefix: "cbae")
        guard hidden.ndim == 2, hidden.dim(0) >= 1, hidden.dim(1) == config.inputDim else {
            throw .invalidRequestStructure(details: "cbae: expected hidden shape [N, \(config.inputDim)]")
        }
        try ConfigBounds.requireInt(iterations, in: 1 ... 10_000, name: "iterations", prefix: "cbae")
        try ConfigBounds.requirePositive(learningRate, max: 1, name: "learningRate", prefix: "cbae")
        try ConfigBounds.requirePositive(maxGradNorm, max: 1_000, name: "maxGradNorm", prefix: "cbae")
        let ae: ConceptBottleneckAE
        do {
            ae = try withRandomState(MLXRandom.RandomState(seed: seed)) {
                try ConceptBottleneckAE(config: config)
            }
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("cbae: \(error.localizedDescription)")
        }
        let wasTraining = ae.training
        ae.train(true)
        defer {
            ae.sae.unfreeze()
            ae.train(wasTraining)
        }
        let losses = try runOptimizationLoop(
            ae: ae,
            hidden: hidden.asType(.float32),
            iterations: iterations,
            learningRate: learningRate,
            maxGradNorm: maxGradNorm
        )
        ae.train(false)
        let metrics = try ae.evaluateMetrics(on: hidden)
        return (ae, losses, metrics)
    }

    private static func runOptimizationLoop(
        ae: ConceptBottleneckAE,
        hidden: MLXArray,
        iterations: Int,
        learningRate: Float,
        maxGradNorm: Float
    ) throws(BasaltError) -> [Float] {
        let optimizer = AdamW(learningRate: learningRate, weightDecay: 0.0)
        let stepFn = valueAndGrad(model: ae.sae) { saeModule, arrays in
            let x = arrays[0]
            let (z, xHat) = saeModule(x)
            let recon = mean(square(xHat - x))
            let sparsity = mean(abs(z))
            let ortho = Self.orthoLoss(for: saeModule.decoder.weight, saeDim: saeModule.saeDim)
            let decorr = Self.decorrLoss(for: z, saeDim: saeModule.saeDim)
            return [
                MLXArray(ae.config.reconWeight) * recon
                    + MLXArray(ae.config.l1Weight) * sparsity
                    + MLXArray(ae.config.orthoWeight) * ortho
                    + MLXArray(ae.config.decorrWeight) * decorr
            ]
        }
        var losses: [Float] = []
        losses.reserveCapacity(iterations)
        for step in 0 ..< iterations {
            let (values, grads) = stepFn(ae.sae, [hidden])
            let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: maxGradNorm)
            optimizer.update(model: ae.sae, gradients: clipped)
            ae.sae.projectDecoderColumnsToUnitNorm()
            eval(ae.sae, optimizer, values)
            let loss = values[0].item(Float.self)
            guard loss.isFinite else {
                throw .inferenceError("cbae: training loss became non-finite at step \(step)")
            }
            losses.append(loss)
        }
        return losses
    }

    private static func orthoLoss(for decoderWeight: MLXArray, saeDim: Int) -> MLXArray {
        guard saeDim > 1 else { return MLXArray(Float(0)) }
        let w = decoderWeight.asType(.float32)
        let denom = maximum(sqrt(sum(w * w, axis: 0, keepDims: true)), MLXArray(Float(1e-12)))
        let unit = w / denom
        let gram = matmul(unit.T, unit)
        let offDiag = gram - MLXArray.eye(saeDim, dtype: .float32)
        return sum(square(offDiag)) / MLXArray(Float(saeDim * (saeDim - 1)))
    }

    private static func decorrLoss(for z: MLXArray, saeDim: Int) -> MLXArray {
        let z32 = z.asType(.float32)
        let batch = z32.dim(0)
        guard batch >= 2, saeDim > 1 else { return MLXArray(Float(0)) }
        let centered = z32 - mean(z32, axis: 0, keepDims: true)
        let cov = matmul(centered.T, centered) / MLXArray(Float(batch - 1))
        let offDiagMask = MLXArray(Float(1)) - MLXArray.eye(saeDim, dtype: .float32)
        let offDiag = cov * offDiagMask
        return sum(square(offDiag)) / MLXArray(Float(saeDim * (saeDim - 1)))
    }
}

extension ConceptBottleneckAE {
    public static func seed(
        from head: SARMRewardHead,
        dictionary: ConceptDictionary? = nil,
        layerIndex: Int = 0,
        orthoWeight: Float = 0.05,
        decorrWeight: Float = 0.01
    ) throws(BasaltError) -> ConceptBottleneckAE {
        try head.config.validate(prefix: "cbae")
        let resolvedDict: ConceptDictionary
        if let dictionary {
            resolvedDict = dictionary
        } else {
            resolvedDict = try defaultDictionary(from: head)
        }
        var cfg = ConceptBottleneckConfig(
            inputDim: head.config.inputDim,
            saeDim: head.config.saeDim,
            sparsityMode: head.config.sparsityMode,
            layerIndex: layerIndex,
            dictionary: resolvedDict
        )
        cfg.reconWeight = head.config.reconWeight
        cfg.l1Weight = head.config.l1Weight
        cfg.orthoWeight = orthoWeight
        cfg.decorrWeight = decorrWeight
        let ae = try ConceptBottleneckAE(config: cfg)
        do {
            try ae.sae.update(parameters: head.sae.parameters(), verify: .all)
        } catch {
            throw .invalidRequestStructure(details: "cbae: failed to seed SAE parameters from SARM head: \(error.localizedDescription)")
        }
        ae.sae.projectDecoderColumnsToUnitNorm()
        ae.invalidateCompiledTraces()
        ae.train(false)
        eval(ae)
        try RewardHeadLoader.verifyFiniteParameters(of: ae, prefix: "cbae")
        return ae
    }

    private static func defaultDictionary(from head: SARMRewardHead) throws(BasaltError) -> ConceptDictionary {
        let w = head.rewardProj.weight.reshaped([head.saeDim]).asType(.float32)
        eval(w)
        let weights = w.asArray(Float.self)
        let limit = min(head.saeDim, ConceptDictionary.maxConcepts)
        let ranked = (0 ..< head.saeDim).sorted { lhs, rhs in
            let la = Swift.abs(weights[lhs])
            let ra = Swift.abs(weights[rhs])
            if la != ra { return la > ra }
            return lhs < rhs
        }.prefix(limit)
        let entries = ranked.map { idx in
            let weight = weights[idx]
            let polarity: Float = weight < 0 ? -1.0 : 1.0
            let mag = weight.isFinite && Swift.abs(weight) > 0 ? min(ConceptEntry.maxAbsWeight, Swift.abs(weight)) : 1.0
            return ConceptEntry(
                conceptId: "sarm_feature_\(idx)",
                label: "SARM Feature \(idx)",
                featureIndex: idx,
                polarity: polarity,
                weight: mag
            )
        }
        return ConceptDictionary(entries: entries)
    }
}

extension ConceptBottleneckAE {
    public func steeringVector(for deltas: [String: Float]) throws(BasaltError) -> (
        vector: [Float],
        unit: [Float],
        norm: Float,
        orthogonality: Double,
        resolved: [ConceptDelta]
    ) {
        guard !deltas.isEmpty else {
            throw .invalidRequestStructure(details: "cbae: at least one concept delta is required")
        }
        let map = try config.dictionary.indexMap(prefix: "cbae")
        var directions: [[Float]] = []
        var scales: [Float] = []
        var resolved: [ConceptDelta] = []
        directions.reserveCapacity(deltas.count)
        scales.reserveCapacity(deltas.count)
        resolved.reserveCapacity(deltas.count)
        for conceptId in deltas.keys.sorted() {
            guard let delta = deltas[conceptId] else { continue }
            guard let entry = map[conceptId] else {
                throw .invalidRequestStructure(details: "cbae: unknown conceptId '\(conceptId)'")
            }
            let dir = try sae.decoderDirection(forFeature: entry.featureIndex)
            directions.append(dir)
            scales.append(delta * entry.polarity * entry.weight)
            resolved.append(ConceptDelta(conceptId: conceptId, delta: delta))
        }
        let mixed = try ConceptMixMath.mix(directions: directions, deltas: scales.span)
        let orthogonality = try ConceptMixMath.meanOffDiagonalCosine(directions)
        return (mixed.vector, mixed.unit, mixed.norm, orthogonality, resolved)
    }

    public func conceptLogitContributions(
        hidden: MLXArray,
        readout: (MLXArray) -> MLXArray,
        topK: Int = 8
    ) throws(BasaltError) -> [ConceptLogitImpact] {
        guard topK >= 0 else {
            throw .invalidRequestStructure(details: "cbae: topK must be non-negative")
        }
        let h = try normalizedHiddenInput(hidden)
        let z = sae.encode(h).reshaped([saeDim])
        eval(z)
        let acts = z.asArray(Float.self)
        var impacts: [ConceptLogitImpact] = []
        for entry in config.dictionary.entries {
            let act = acts[entry.featureIndex]
            guard act.isFinite else {
                throw .inferenceError("cbae: non-finite concept activation at feature \(entry.featureIndex)")
            }
            guard act != 0 else { continue }
            let dir = try sae.decoderDirection(forFeature: entry.featureIndex)
            let scaled = MLXArray(dir).reshaped([1, inputDim]) * MLXArray(act * entry.polarity)
            let logits = readout(scaled).asType(.float32).squeezed(axis: 0)
            let normArr = sqrt(sum(square(logits)))
            let topIdx = argMax(logits, axis: -1)
            eval(normArr, topIdx, logits)
            let normVal = Double(normArr.item(Float.self))
            let topId = topIdx.item(Int.self)
            let topLogit = logits[topId].item(Float.self)
            guard normVal.isFinite, topLogit.isFinite else {
                throw .inferenceError("cbae: non-finite logit impact for concept '\(entry.conceptId)'")
            }
            var impact = ConceptLogitImpact(
                conceptId: entry.conceptId,
                label: entry.label,
                featureIndex: entry.featureIndex,
                activation: act,
                contributionNorm: normVal
            )
            impact.topTokenId = topId
            impact.topTokenLogit = topLogit
            impacts.append(impact)
        }
        impacts.sort(by: Self.rankImpact)
        return Array(impacts.prefix(topK))
    }

    private func normalizedHiddenInput(_ hidden: MLXArray) throws(BasaltError) -> MLXArray {
        if hidden.ndim == 1, hidden.dim(0) == inputDim {
            return hidden.reshaped([1, inputDim])
        }
        if hidden.ndim == 2, hidden.dim(0) == 1, hidden.dim(1) == inputDim {
            return hidden
        }
        throw .invalidRequestStructure(details: "cbae: expected hidden shape [\(inputDim)] or [1, \(inputDim)]")
    }

    private static func rankImpact(_ lhs: ConceptLogitImpact, _ rhs: ConceptLogitImpact) -> Bool {
        if lhs.contributionNorm != rhs.contributionNorm {
            return lhs.contributionNorm > rhs.contributionNorm
        }
        return lhs.conceptId < rhs.conceptId
    }
}

extension ConceptBottleneckAE {
    public func save(to directory: URL, prefix: String = "cbae") throws {
        try config.validate(prefix: "cbae")
        let configData = try ConceptMixMath.encodeJSON(config)
        try RewardHeadLoader.saveArtifacts(
            to: directory,
            names: Self.artifactNames(prefix: prefix),
            configData: configData,
            module: self,
            prefix: "cbae"
        )
    }

    public static func load(
        from path: String,
        prefix: String = "cbae",
        expectedInputDim: Int? = nil
    ) throws -> ConceptBottleneckAE {
        let expanded = (path as NSString).expandingTildeInPath
        try RewardHeadLoader.verifyNotSymlink(at: expanded, prefix: "cbae")
        let url = URL(fileURLWithPath: expanded)
        let isFile = url.pathExtension == "safetensors"
        try verifyOpenableTarget(at: expanded, expectRegularFile: isFile)
        let (configName, weightsName) = artifactNames(prefix: prefix)
        let dirURL = isFile ? url.deletingLastPathComponent() : url
        let weightsURL = isFile ? url : dirURL.appending(component: weightsName)
        let configURL = dirURL.appending(component: configName)
        let configData = try RewardHeadLoader.readRegularFile(at: configURL.path, prefix: "cbae")
        let config = try ConceptMixMath.decodeStrictJSON(ConceptBottleneckConfig.self, from: configData, prefix: "cbae")
        try config.validate(prefix: "cbae")
        if let expectedInputDim, config.inputDim != expectedInputDim {
            throw BasaltError.invalidRequestStructure(
                details: "cbae: bottleneck inputDim \(config.inputDim) does not match model hiddenDim \(expectedInputDim)"
            )
        }
        let estimatedBytes = Int64(config.inputDim) * Int64(config.saeDim) * 8
        guard estimatedBytes > 0, estimatedBytes <= RewardHeadLoader.maxWeightsBytes else {
            throw BasaltError.invalidRequestStructure(details: "cbae: weight dimensions exceed maximum byte bound")
        }
        try RewardHeadLoader.verifyRegularFile(
            at: weightsURL.path,
            maxBytes: RewardHeadLoader.maxWeightsBytes,
            prefix: "cbae"
        )
        let arrays = try loadValidatedArrays(from: weightsURL, config: config)
        let ae = try ConceptBottleneckAE(config: config)
        do {
            try ae.update(parameters: ModuleParameters.unflattened(arrays), verify: .all)
            ae.invalidateCompiledTraces()
            ae.train(false)
            eval(ae)
        } catch {
            throw BasaltError.invalidRequestStructure(
                details: "cbae: cannot apply weights at \(weightsURL.path): \(error.localizedDescription)"
            )
        }
        try RewardHeadLoader.verifyFiniteParameters(of: ae, prefix: "cbae")
        return ae
    }

    private static func verifyOpenableTarget(at path: String, expectRegularFile: Bool) throws(BasaltError) {
        let fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        if fd < 0 {
            let code = errno
            let reason = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw .invalidRequestStructure(details: "cbae: cannot open path \(path): \(reason)")
        }
        var st = stat()
        let ok = Darwin.fstat(fd, &st) == 0
        _ = Darwin.close(fd)
        guard ok else {
            throw .invalidRequestStructure(details: "cbae: cannot stat path \(path)")
        }
        let expectedMode = expectRegularFile ? S_IFREG : S_IFDIR
        guard (st.st_mode & S_IFMT) == expectedMode else {
            throw .invalidRequestStructure(details: "cbae: unexpected file type at \(path)")
        }
    }

    private static func loadValidatedArrays(
        from weightsURL: URL,
        config: ConceptBottleneckConfig
    ) throws -> [String: MLXArray] {
        let arrays: [String: MLXArray]
        do {
            arrays = try MLX.loadArrays(url: weightsURL)
        } catch {
            throw BasaltError.invalidRequestStructure(
                details: "cbae: cannot load weights at \(weightsURL.path): \(error.localizedDescription)"
            )
        }
        guard arrays["sae.encoder.weight"]?.shape == [config.saeDim, config.inputDim],
              arrays["sae.decoder.weight"]?.shape == [config.inputDim, config.saeDim],
              arrays["sae.pre_bias"]?.shape == [config.inputDim] else {
            throw BasaltError.invalidRequestStructure(
                details: "cbae: safetensors shapes do not match config inputDim=\(config.inputDim) saeDim=\(config.saeDim)"
            )
        }
        return arrays
    }

    private static func artifactNames(prefix: String) -> (config: String, weights: String) {
        ("\(prefix)_config.json", "\(prefix).safetensors")
    }
}
