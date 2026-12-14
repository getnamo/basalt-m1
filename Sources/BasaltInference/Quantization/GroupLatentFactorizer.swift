import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum GroupLatentGroupingStrategy: String, Sendable, Equatable, CaseIterable {
    case contiguous
    case cosineKMeans
}

package struct GroupLatentConfig: Sendable, Equatable {
    package var groups: Int
    package var latentRatio: Float
    package var latentRank: Int?
    package var grouping: GroupLatentGroupingStrategy
    package var subspaceRank: Int
    package var seed: UInt64
    package var kMeansIterations: Int = 16
    package var kMeansRestarts: Int = 4
    package var compressOutput: Bool = true
    package var coreQuantization: GroupLatentCoreQuantization? = nil
    package var basisDType: DType = .float32
    package var whiteningDamping: Float = 1e-4

    package init(
        groups: Int = 8,
        latentRatio: Float = 0.5,
        latentRank: Int? = nil,
        grouping: GroupLatentGroupingStrategy = .cosineKMeans,
        subspaceRank: Int = 16,
        seed: UInt64 = 6440
    ) {
        (self.groups, self.latentRatio, self.latentRank) = (groups, latentRatio, latentRank)
        (self.grouping, self.subspaceRank, self.seed) = (grouping, subspaceRank, seed)
    }

    package func resolvedLatentRank(hiddenSize: Int) -> Int {
        let target = latentRank ?? Int((Float(hiddenSize) * latentRatio).rounded())
        let raw = min(max(1, target), hiddenSize)
        guard let coreQuantization else { return raw }
        return GroupLatentByteBudget.alignedLatentRank(
            rawRank: raw,
            hiddenSize: hiddenSize,
            alignment: coreQuantization.groupSize)
    }
}

package struct GroupLatentMetrics: Sendable, Equatable {
    package let numExperts: Int
    package let groups: Int
    package let hiddenSize: Int
    package let intermediateSize: Int
    package let latentRank: Int
    package let compressOutput: Bool
    package let inputEnergyRetained: Float
    package let outputEnergyRetained: Float
    package let relativeFrobeniusError: Float
    package let originalParameters: Int
    package let factorizedParameters: Int
    package let originalBytes: Int64
    package let factorizedBytes: Int64

    package var parameterCompressionRatio: Float {
        factorizedParameters > 0 ? Float(originalParameters) / Float(factorizedParameters) : 1
    }

    package var retainedParameterFraction: Float {
        originalParameters > 0 ? Float(factorizedParameters) / Float(originalParameters) : 1
    }

    package var byteCompressionRatio: Double {
        factorizedBytes > 0 ? Double(originalBytes) / Double(factorizedBytes) : 1.0
    }

    package var effectiveBPW: Double {
        originalParameters > 0 ? Double(factorizedBytes * 8) / Double(originalParameters) : 0.0
    }
}

package struct GroupLatentReconstructed {
    package let gate: MLXArray
    package let up: MLXArray
    package let down: MLXArray
}

package struct GroupLatentLayerCalibration {
    package let inputHessian: MLXArray?
    package let expertWeights: [Float]?
    package let outputHessians: [MLXArray?]?

    package init(
        inputHessian: MLXArray? = nil,
        expertWeights: [Float]? = nil,
        outputHessians: [MLXArray?]? = nil
    ) {
        self.inputHessian = inputHessian
        self.expertWeights = expertWeights
        self.outputHessians = outputHessians
    }
}

package enum GroupLatentFactorizer {
    struct ExpertWeights {
        let gate: MLXArray
        let up: MLXArray
        let down: MLXArray
    }

    struct LayerGeometry {
        let numExperts: Int
        let intermediateSize: Int
        let hiddenSize: Int
        let gateBias: MLXArray?
        let upBias: MLXArray?
        let downBias: MLXArray?
        let originalBytes: Int64
    }

    struct GroupBases {
        let inputBases: [MLXArray]
        let inputProjectors: [MLXArray]
        let outputBases: [MLXArray]
        let inputEnergyRetained: Float
        let outputEnergyRetained: Float
    }

    struct ProjectionOutcome {
        let gate: MLXArray
        let up: MLXArray
        let down: MLXArray
        let quantizedCores: GroupLatentQuantizedCores?
        let relativeError: Float
    }

    package static func normalizedWhiteningPair(
        hessian: MLXArray,
        damping: Float = 1e-4
    ) -> (s: MLXArray, sInv: MLXArray) {
        let d = hessian.dim(0)
        let hf = hessian.asType(.float32)
        let sym = (hf + hf.T) * Float(0.5)
        let (eigVals, eigVecs) = MLXLinalg.eigh(sym, stream: .cpu)
        eval(eigVals, eigVecs)
        let vals = eigVals.asArray(Float.self).map { $0.isFinite ? max(Double($0), 0.0) : 0.0 }
        let meanVal = vals.reduce(0.0, +) / Double(max(1, vals.count))
        guard meanVal.isFinite, meanVal > 1e-12 else {
            let ident = MLXArray.eye(d, dtype: .float32)
            eval(ident)
            return (ident, ident)
        }
        let normVals = vals.map { $0 / meanVal }
        let maxNorm = max(normVals.max() ?? 1.0, 1e-12)
        let floorVal = max(Double(max(damping, 0)) * maxNorm, 1e-18)
        let sqrtVals = MLXArray(normVals.map { Float(max($0, floorVal).squareRoot()) })
        let invSqrtVals = MLXArray(normVals.map { Float(1.0 / max($0, floorVal).squareRoot()) })
        let s = eigVecs * sqrtVals.reshaped(1, -1)
        let sInv = invSqrtVals.reshaped(-1, 1) * eigVecs.T
        eval(s, sInv)
        return (s, sInv)
    }

    package static func factorize(
        gate: MLXArray, up: MLXArray, down: MLXArray,
        config: GroupLatentConfig = GroupLatentConfig(),
        expertWeights: [Float]? = nil
    ) -> GroupLatentLayer {
        factorize(
            gate: gate, up: up, down: down, config: config,
            calibration: GroupLatentLayerCalibration(expertWeights: expertWeights))
    }

    package static func factorize(
        gate: MLXArray, up: MLXArray, down: MLXArray,
        config: GroupLatentConfig = GroupLatentConfig(),
        calibration: GroupLatentLayerCalibration
    ) -> GroupLatentLayer {
        precondition(gate.ndim == 3 && up.ndim == 3 && down.ndim == 3)
        let (numExperts, intermediate, hidden) = (gate.dim(0), gate.dim(1), gate.dim(2))
        precondition(up.shape == [numExperts, intermediate, hidden])
        precondition(down.shape == [numExperts, hidden, intermediate])
        let origBytes = Int64(gate.nbytes + up.nbytes + down.nbytes)
        let geometry = LayerGeometry(
            numExperts: numExperts, intermediateSize: intermediate, hiddenSize: hidden,
            gateBias: nil, upBias: nil, downBias: nil, originalBytes: origBytes)
        return factorizeExperts(geometry: geometry, config: config, calibration: calibration) { expert in
            ExpertWeights(
                gate: gate[expert].asType(.float32),
                up: up[expert].asType(.float32),
                down: down[expert].asType(.float32))
        }
    }

    package static func factorize(
        switchGLU: SwitchGLU,
        config: GroupLatentConfig = GroupLatentConfig(),
        expertWeights: [Float]? = nil
    ) -> GroupLatentLayer? {
        factorize(
            switchGLU: switchGLU, config: config,
            calibration: GroupLatentLayerCalibration(expertWeights: expertWeights))
    }

    package static func factorize(
        switchGLU: SwitchGLU,
        config: GroupLatentConfig = GroupLatentConfig(),
        calibration: GroupLatentLayerCalibration
    ) -> GroupLatentLayer? {
        guard let readers = extractReaders(from: switchGLU) else { return nil }
        let origBytes = readers.gate.exactByteSize + readers.up.exactByteSize + readers.down.exactByteSize
        let geometry = LayerGeometry(
            numExperts: readers.gate.numExperts,
            intermediateSize: readers.gate.outputDims,
            hiddenSize: readers.gate.inputDims,
            gateBias: readers.gate.bias?.asType(config.basisDType),
            upBias: readers.up.bias?.asType(config.basisDType),
            downBias: readers.down.bias?.asType(config.basisDType),
            originalBytes: origBytes)
        return factorizeExperts(geometry: geometry, config: config, calibration: calibration) { expert in
            ExpertWeights(
                gate: readers.gate.expert(expert),
                up: readers.up.expert(expert),
                down: readers.down.expert(expert))
        }
    }

    package static func switchGLUModules(in root: Module) -> [(path: String, module: SwitchGLU)] {
        root.namedModules().compactMap { path, mod in
            guard !path.contains("vision"), !path.contains("audio"),
                  let glu = mod as? SwitchGLU, !(mod is GroupLatentSwitchGLU) else { return nil }
            return (path, glu)
        }
    }

    package static func switchGLUPaths(in root: Module) -> [String] {
        root.namedModules().compactMap { path, mod in
            guard !path.contains("vision"), !path.contains("audio"),
                  mod is SwitchGLU, !(mod is GroupLatentSwitchGLU) else { return nil }
            return path
        }
    }

    package static func resolveSwitchGLU(at path: String, in root: Module) -> SwitchGLU? {
        for (modPath, mod) in root.namedModules() where modPath == path {
            guard let glu = mod as? SwitchGLU, !(mod is GroupLatentSwitchGLU) else { return nil }
            return glu
        }
        return nil
    }

    package static func factorizeAndSwap(
        path: String,
        in root: Module,
        config: GroupLatentConfig,
        calibration: GroupLatentLayerCalibration
    ) throws -> GroupLatentMetrics? {
        let replacement: GroupLatentSwitchGLU
        let metrics: GroupLatentMetrics
        do {
            guard let glu = resolveSwitchGLU(at: path, in: root),
                  let layer = factorize(switchGLU: glu, config: config, calibration: calibration) else {
                return nil
            }
            let activation = extractActivation(from: glu)
            replacement = GroupLatentSwitchGLU(factorized: layer, activation: activation)
            metrics = layer.metrics
        }
        try PVTuner.swapModule(path, with: replacement, in: root)
        return metrics
    }

    package static func factorizeModel(
        _ root: Module,
        config: GroupLatentConfig = GroupLatentConfig(),
        expertWeightsByPath: [String: [Float]] = [:]
    ) throws -> [String: GroupLatentMetrics] {
        let calByPath = expertWeightsByPath.mapValues { GroupLatentLayerCalibration(expertWeights: $0) }
        return try factorizeModel(root, config: config, calibrationByPath: calByPath)
    }

    package static func factorizeModel(
        _ root: Module,
        config: GroupLatentConfig = GroupLatentConfig(),
        calibrationByPath: [String: GroupLatentLayerCalibration]
    ) throws -> [String: GroupLatentMetrics] {
        var results: [String: GroupLatentMetrics] = [:]
        for path in switchGLUPaths(in: root) {
            let cal = calibrationByPath[path] ?? GroupLatentLayerCalibration()
            if let metrics = try factorizeAndSwap(path: path, in: root, config: config, calibration: cal) {
                results[path] = metrics
            }
            Memory.clearCache()
        }
        return results
    }
}

extension GroupLatentFactorizer {
    private static func sanitizeWeights(_ expertWeights: [Float]?, labels: [Int], groups: Int) -> [Float] {
        let count = labels.count
        var weights = expertWeights.map { raw -> [Float] in
            precondition(raw.count == count)
            return raw.map { $0.isFinite ? max($0, Float(0)) : 0 }
        } ?? [Float](repeating: 1, count: count)
        for group in 0 ..< groups {
            let groupSum = (0 ..< count).reduce(Float(0)) { acc, e in labels[e] == group ? acc + weights[e] : acc }
            if groupSum <= 0 {
                for e in 0 ..< count where labels[e] == group { weights[e] = 1 }
            }
        }
        return weights
    }

    private static func topEigenvectors(
        gram: MLXArray, order: MLXArray, rank: Int
    ) -> (vectors: MLXArray, keptEnergy: Double, totalEnergy: Double) {
        let sym = (gram + gram.T) * Float(0.5)
        let scale = abs(sym).max().item(Float.self)
        let normalized = (scale.isFinite && scale > 1e-12) ? (sym / scale) : sym
        let (vals, vecs) = MLXLinalg.eigh(normalized, stream: .cpu)
        eval(vals, vecs)
        let mul = (scale.isFinite && scale > 1e-12) ? Double(scale) : 1.0
        let hostVals = vals.asArray(Float.self).map { $0.isFinite ? max(Double($0), 0.0) * mul : 0.0 }
        let top = vecs.take(order, axis: 1)
        eval(top)
        return (top, hostVals.suffix(rank).reduce(0.0, +), hostVals.reduce(0.0, +))
    }

    struct BasisCalibration {
        let inPair: (s: MLXArray, sInv: MLXArray)?
        let outHessians: [MLXArray?]?
    }

    private static func computeGroupBases(
        geometry: LayerGeometry,
        config: GroupLatentConfig,
        labels: [Int],
        weights: [Float],
        calibration: BasisCalibration,
        readExpert: (Int) -> ExpertWeights
    ) -> GroupBases {
        let (d, groups) = (geometry.hiddenSize, (labels.max() ?? 0) + 1)
        let latentRank = config.resolvedLatentRank(hiddenSize: d)
        var inGrams = (0 ..< groups).map { _ in MLXArray.zeros([d, d], dtype: .float32) }
        var outGrams = config.compressOutput ? (0 ..< groups).map { _ in MLXArray.zeros([d, d], dtype: .float32) } : []
        var outFallback = config.compressOutput ? (0 ..< groups).map { _ in MLXArray.zeros([d, d], dtype: .float32) } : []
        var outHasCal = [Bool](repeating: false, count: groups)
        for e in 0 ..< geometry.numExperts {
            let (g, expert, w) = (labels[e], readExpert(e), weights[e])
            if w > 0 {
                inGrams[g] = inGrams[g] + (matmul(expert.gate.T, expert.gate) + matmul(expert.up.T, expert.up)) * w
            }
            if config.compressOutput {
                if let hOut = calibration.outHessians?[e] {
                    outGrams[g] = outGrams[g] + matmul(matmul(expert.down, hOut.asType(.float32)), expert.down.T)
                    outHasCal[g] = true
                }
                if w > 0 { outFallback[g] = outFallback[g] + matmul(expert.down, expert.down.T) * w }
                eval(inGrams[g], outGrams[g], outFallback[g])
            } else {
                eval(inGrams[g])
            }
        }
        return solveGroupBases(
            inGrams: inGrams,
            outGrams: config.compressOutput ? (0 ..< groups).map { outHasCal[$0] ? outGrams[$0] : outFallback[$0] } : [],
            latentRank: latentRank,
            inPair: calibration.inPair,
            compressOutput: config.compressOutput)
    }

    private static func solveGroupBases(
        inGrams: [MLXArray],
        outGrams: [MLXArray],
        latentRank: Int,
        inPair: (s: MLXArray, sInv: MLXArray)?,
        compressOutput: Bool
    ) -> GroupBases {
        let d = inGrams[0].dim(0)
        let order = MLXArray(((d - latentRank) ..< d).reversed().map(Int32.init))
        var (dBases, projectors, uBases) = ([MLXArray](), [MLXArray](), [MLXArray]())
        var (keptIn, totalIn, keptOut, totalOut) = (0.0, 0.0, 0.0, 0.0)
        for g in 0 ..< inGrams.count {
            let gram = inPair.map { matmul(matmul($0.s.T, inGrams[g]), $0.s) } ?? inGrams[g]
            let inSpec = topEigenvectors(gram: gram, order: order, rank: latentRank)
            if let inPair {
                dBases.append(matmul(inSpec.vectors.T, inPair.sInv))
                projectors.append(matmul(inPair.s, inSpec.vectors))
            } else {
                dBases.append(inSpec.vectors.T)
                projectors.append(inSpec.vectors)
            }
            (keptIn, totalIn) = (keptIn + inSpec.keptEnergy, totalIn + inSpec.totalEnergy)
            if compressOutput {
                let outSpec = topEigenvectors(gram: outGrams[g], order: order, rank: latentRank)
                uBases.append(outSpec.vectors)
                (keptOut, totalOut) = (keptOut + outSpec.keptEnergy, totalOut + outSpec.totalEnergy)
            }
        }
        return GroupBases(
            inputBases: dBases,
            inputProjectors: projectors,
            outputBases: uBases,
            inputEnergyRetained: totalIn > 1e-12 ? Float(keptIn / totalIn) : 1,
            outputEnergyRetained: compressOutput ? (totalOut > 1e-12 ? Float(keptOut / totalOut) : 1) : 1)
    }
}

extension GroupLatentFactorizer {
    private static func projectExperts(
        count: Int,
        labels: [Int],
        bases: GroupBases,
        config: GroupLatentConfig,
        readExpert: (Int) -> ExpertWeights
    ) -> ProjectionOutcome {
        let storedIn = bases.inputBases.map { $0.asType(config.basisDType).asType(.float32) }
        let storedOut = bases.outputBases.map { $0.asType(config.basisDType).asType(.float32) }
        var (gateList, upList, downList) = ([MLXArray](), [MLXArray](), [MLXArray]())
        var qAccum = config.coreQuantization.map { GroupLatentQuantizedCoreAccumulator(quantization: $0) }
        var (errSqSum, refSqSum) = (0.0, 0.0)
        for e in 0 ..< count {
            let g = labels[e]
            let expert = readExpert(e)
            let gComp = matmul(expert.gate, bases.inputProjectors[g])
            let uComp = matmul(expert.up, bases.inputProjectors[g])
            let dComp = config.compressOutput ? matmul(bases.outputBases[g].T, expert.down) : expert.down
            let (gEval, uEval, dEval): (MLXArray, MLXArray, MLXArray)
            if qAccum != nil {
                let packed = qAccum!.append(gate: gComp, up: uComp, down: dComp)
                (gEval, uEval, dEval) = (packed.gateDeq, packed.upDeq, packed.downDeq)
            } else {
                let (gCast, uCast, dCast) = (gComp.asType(config.basisDType), uComp.asType(config.basisDType), dComp.asType(config.basisDType))
                gateList.append(gCast)
                upList.append(uCast)
                downList.append(dCast)
                (gEval, uEval, dEval) = (gCast.asType(.float32), uCast.asType(.float32), dCast.asType(.float32))
            }
            let gErr = expert.gate - matmul(gEval, storedIn[g])
            let uErr = expert.up - matmul(uEval, storedIn[g])
            let dErr = expert.down - (config.compressOutput ? matmul(storedOut[g], dEval) : dEval)
            let eSq = (gErr * gErr).sum() + (uErr * uErr).sum() + (dErr * dErr).sum()
            let rSq = (expert.gate * expert.gate).sum() + (expert.up * expert.up).sum() + (expert.down * expert.down).sum()
            eval(eSq, rSq)
            errSqSum += Double(eSq.item(Float.self))
            refSqSum += Double(rSq.item(Float.self))
        }
        let relFrob = refSqSum > 1e-18 ? Float((errSqSum / refSqSum).squareRoot()) : 0
        if let built = qAccum?.finalize() {
            let empty = MLXArray.zeros([0], dtype: config.basisDType)
            return ProjectionOutcome(gate: empty, up: empty, down: empty, quantizedCores: built, relativeError: relFrob)
        }
        let (gateC, upC, downC) = (stacked(gateList, axis: 0), stacked(upList, axis: 0), stacked(downList, axis: 0))
        eval(gateC, upC, downC)
        return ProjectionOutcome(gate: gateC, up: upC, down: downC, quantizedCores: nil, relativeError: relFrob)
    }

    fileprivate static func factorizeExperts(
        geometry: LayerGeometry,
        config: GroupLatentConfig,
        calibration: GroupLatentLayerCalibration,
        readExpert: (Int) -> ExpertWeights
    ) -> GroupLatentLayer {
        let groups = min(max(1, config.groups), geometry.numExperts)
        let latentRank = config.resolvedLatentRank(hiddenSize: geometry.hiddenSize)
        let inPair = calibration.inputHessian.map { normalizedWhiteningPair(hessian: $0, damping: config.whiteningDamping) }
        let outWhiteners: [MLXArray?]? = config.compressOutput
            ? calibration.outputHessians?.map { $0.map { normalizedWhiteningPair(hessian: $0, damping: config.whiteningDamping).s } }
            : nil
        let labels = partitionExperts(
            geometry: geometry, groups: groups, config: config,
            inWhitening: inPair?.s, outWhiteners: outWhiteners, readExpert: readExpert)
        let weights = sanitizeWeights(calibration.expertWeights, labels: labels, groups: groups)
        let bases = computeGroupBases(
            geometry: geometry, config: config, labels: labels, weights: weights,
            calibration: BasisCalibration(inPair: inPair, outHessians: calibration.outputHessians),
            readExpert: readExpert)
        let projected = projectExperts(count: geometry.numExperts, labels: labels, bases: bases, config: config, readExpert: readExpert)
        let inputBases = stacked(bases.inputBases, axis: 0).asType(config.basisDType)
        let outputBases = config.compressOutput
            ? stacked(bases.outputBases, axis: 0).asType(config.basisDType)
            : MLXArray.zeros([0, geometry.hiddenSize, 0], dtype: config.basisDType)
        let groupIndices = MLXArray(labels.map(Int32.init))
        let evalTargets = [inputBases, outputBases, groupIndices]
            + [geometry.gateBias, geometry.upBias, geometry.downBias].compactMap { $0 }
        eval(evalTargets)
        let origParams = 3 * geometry.numExperts * geometry.intermediateSize * geometry.hiddenSize
        let factParams = config.compressOutput
            ? (3 * geometry.numExperts * geometry.intermediateSize * latentRank + 2 * groups * latentRank * geometry.hiddenSize)
            : (geometry.numExperts * geometry.intermediateSize * (2 * latentRank + geometry.hiddenSize) + groups * latentRank * geometry.hiddenSize)
        let coreBytes = projected.quantizedCores?.nbytes
            ?? Int64(projected.gate.nbytes + projected.up.nbytes + projected.down.nbytes)
        let biasBytes = Int64((geometry.gateBias?.nbytes ?? 0) + (geometry.upBias?.nbytes ?? 0) + (geometry.downBias?.nbytes ?? 0))
        let basisBytes = Int64(inputBases.nbytes) + (config.compressOutput ? Int64(outputBases.nbytes) : 0)
        let metrics = GroupLatentMetrics(
            numExperts: geometry.numExperts, groups: groups,
            hiddenSize: geometry.hiddenSize, intermediateSize: geometry.intermediateSize,
            latentRank: latentRank, compressOutput: config.compressOutput,
            inputEnergyRetained: bases.inputEnergyRetained,
            outputEnergyRetained: bases.outputEnergyRetained,
            relativeFrobeniusError: projected.relativeError,
            originalParameters: origParams, factorizedParameters: factParams,
            originalBytes: geometry.originalBytes,
            factorizedBytes: coreBytes + basisBytes + biasBytes + Int64(groupIndices.nbytes))
        return GroupLatentLayer(
            inputBases: inputBases, outputBases: outputBases,
            gateCompressed: projected.gate, upCompressed: projected.up, downCompressed: projected.down,
            quantizedCores: projected.quantizedCores,
            gateBias: geometry.gateBias, upBias: geometry.upBias, downBias: geometry.downBias,
            expertGroups: labels, compressOutput: config.compressOutput,
            metrics: metrics, expertGroupIndices: groupIndices)
    }
}
