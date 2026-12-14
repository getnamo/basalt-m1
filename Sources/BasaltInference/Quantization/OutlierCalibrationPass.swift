import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct CalibratedLayerTensorInput {
    public var layerIndex: Int
    public var layerName: String
    public var weight: MLXArray
    public var activations: [MLXArray]
    public var isMoE: Bool

    public init(
        layerIndex: Int,
        layerName: String,
        weight: MLXArray,
        activations: [MLXArray] = [],
        isMoE: Bool = false
    ) {
        self.layerIndex = layerIndex
        self.layerName = layerName
        self.weight = weight
        self.activations = activations
        self.isMoE = isMoE
    }
}

final class OutlierActivationBox {
    let inFeatures: Int
    let maxSampleRows: Int
    var tokenCount: Int = 0
    var channelSumSq: MLXArray
    var samples: [MLXArray] = []
    var sampledRows: Int = 0
    var nonFiniteDetected: Bool = false

    init(inFeatures: Int, maxSampleRows: Int = 512) {
        self.inFeatures = max(1, inFeatures)
        self.maxSampleRows = max(1, maxSampleRows)
        self.channelSumSq = MLXArray.zeros([self.inFeatures], dtype: .float32)
        eval(self.channelSumSq)
    }

    func record(_ x: MLXArray) {
        let rows = inFeatures > 0 ? x.size / inFeatures : 0
        guard rows > 0, x.size == rows * inFeatures else { return }
        let xf = x.dtype == .float64
            ? Device.withDefaultDevice(.cpu) { x.reshaped(rows, inFeatures).asType(.float32) }
            : x.reshaped(rows, inFeatures).asType(.float32)
        let finiteCheck = isFinite(xf).all()
        eval(finiteCheck)
        guard finiteCheck.item(Bool.self) else {
            nonFiniteDetected = true
            return
        }
        channelSumSq = channelSumSq + sum(square(xf), axis: 0)
        tokenCount += rows
        if sampledRows < maxSampleRows {
            let take = min(rows, maxSampleRows - sampledRows)
            samples.append(xf[0 ..< take])
            sampledRows += take
        }
        eval(channelSumSq)
    }
}

final class OutlierLinearTap: Linear {
    let wrapped: Module
    let box: OutlierActivationBox

    init(wrapping module: Module, box: OutlierActivationBox) {
        self.wrapped = module
        self.box = box
        super.init(weight: MLXArray.zeros([1, 1], dtype: .float16), bias: nil)
        freeze()
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        box.record(x)
        if let nf4 = wrapped as? NF4Linear { return nf4(x) }
        if let ql = wrapped as? QuantizedLinear { return ql(x) }
        if let lin = wrapped as? Linear { return lin(x) }
        preconditionFailure("Unsupported OutlierLinearTap target: \(type(of: wrapped))")
    }
}

final class OutlierSwitchTap: SwitchLinear {
    let wrapped: Module
    let box: OutlierActivationBox

    init(wrapping module: Module, box: OutlierActivationBox) {
        self.wrapped = module
        self.box = box
        let stubWeight = MLXArray.zeros([1, 1, 1], dtype: .float16)
        super.init(inputDims: 1, outputDims: 1, numExperts: 1, weight: stubWeight, bias: nil)
        freeze()
    }

    override func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        box.record(x)
        if let nf4 = wrapped as? NF4SwitchLinear { return nf4(x, indices, sortedIndices: sortedIndices) }
        if let msw = wrapped as? MACaQSwitchLinear { return msw(x, indices, sortedIndices: sortedIndices) }
        if let qsw = wrapped as? QuantizedSwitchLinear { return qsw(x, indices, sortedIndices: sortedIndices) }
        if let sw = wrapped as? SwitchLinear { return sw(x, indices, sortedIndices: sortedIndices) }
        preconditionFailure("Unsupported OutlierSwitchTap target: \(type(of: wrapped))")
    }
}

public enum OutlierCalibrationPass: Sendable {
    private struct TensorStats {
        let kurtosis: Double
        let peakToMedian: Double
        let channelMeanSq: MLXArray
    }

    private struct ModuleEntry {
        let path: String
        let layerIndex: Int
        let module: Module
        let weight: MLXArray
        let isMoE: Bool
        let inFeatures: Int
    }

    public static func measureLayer(
        layerIndex: Int,
        layerName: String,
        weight: MLXArray,
        activations: [MLXArray] = [],
        isMoE: Bool = false
    ) throws(BasaltError) -> LayerOutlierStatistics {
        guard !layerName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "outlier calibration: layerName must not be empty")
        }
        guard layerIndex >= 0 else {
            throw .invalidRequestStructure(details: "outlier calibration: layerIndex must be non-negative")
        }
        let wf = try ensureFiniteFloat32(weight, label: "weight '\(layerName)'")
        let (wMatrix, inFeatures, paramCount) = try normalizedWeightMatrix(wf, layerName: layerName)
        var wStats = matrixStats(wMatrix)
        if wf.ndim == 3 {
            let (expK, expR) = moeExpertPeakMetrics(wf)
            wStats = TensorStats(
                kurtosis: max(wStats.kurtosis, expK),
                peakToMedian: max(wStats.peakToMedian, expR),
                channelMeanSq: wStats.channelMeanSq
            )
        }
        let actStats = try measureActivations(activations, inFeatures: inFeatures, layerName: layerName)
        let kurtosis = max(wStats.kurtosis, actStats?.kurtosis ?? 0.0)
        let ratio = max(wStats.peakToMedian, actStats?.peakToMedian ?? 0.0)
        let sensArray = if let actMeanSq = actStats?.channelMeanSq {
            mean(actMeanSq * wStats.channelMeanSq)
        } else {
            mean(wStats.channelMeanSq)
        }
        eval(sensArray)
        let sensitivity = Double(sensArray.item(Float.self))
        guard kurtosis.isFinite, ratio.isFinite, sensitivity.isFinite else {
            throw .invalidRequestStructure(details: "outlier calibration: non-finite summary produced for '\(layerName)'")
        }
        return LayerOutlierStatistics(
            layerIndex: layerIndex,
            layerName: layerName,
            parameterCount: paramCount,
            channelKurtosis: kurtosis,
            peakToMedianRatio: ratio,
            sensitivity: max(0.0, sensitivity)
        ).withGeometry(isMoE: isMoE || wf.ndim == 3, inFeatures: inFeatures)
    }

    public static func calibrateAndPlan(
        inputs: [CalibratedLayerTensorInput],
        config: QuantizationPolicyConfig = .init(),
        weightBudgetBytes: Int64
    ) throws(BasaltError) -> QuantizationPolicyTrace {
        var stats: [LayerOutlierStatistics] = []
        stats.reserveCapacity(inputs.count)
        for item in inputs {
            let measured = try measureLayer(
                layerIndex: item.layerIndex,
                layerName: item.layerName,
                weight: item.weight,
                activations: item.activations,
                isMoE: item.isMoE
            )
            stats.append(measured)
        }
        return try QuantizationPolicyEngine.plan(layers: stats, config: config, weightBudgetBytes: weightBudgetBytes)
    }

    public static func measureModel(
        _ model: any LanguageModel,
        calibrationBatches: [[Int32]] = [],
        maxSampleRows: Int = 512
    ) throws(BasaltError) -> [LayerOutlierStatistics] {
        let root = model as Module
        let entries = collectModuleEntries(in: root)
        guard !entries.isEmpty else {
            throw .invalidRequestStructure(details: "outlier calibration: model exposes no linear, switch, embedding, or norm layers")
        }
        let captured = try captureModelActivations(
            model: model,
            root: root,
            entries: entries,
            batches: calibrationBatches,
            maxSampleRows: maxSampleRows
        )
        var results: [LayerOutlierStatistics] = []
        results.reserveCapacity(entries.count)
        for entry in entries {
            let acts = captured[entry.path] ?? []
            let measured = try measureLayer(
                layerIndex: entry.layerIndex,
                layerName: entry.path,
                weight: entry.weight,
                activations: acts,
                isMoE: entry.isMoE
            )
            results.append(measured)
        }
        return results
    }

    public static func calibrateAndPlan(
        model: any LanguageModel,
        calibrationBatches: [[Int32]] = [],
        config: QuantizationPolicyConfig = .init(),
        weightBudgetBytes: Int64
    ) throws(BasaltError) -> QuantizationPolicyTrace {
        let stats = try measureModel(model, calibrationBatches: calibrationBatches)
        return try QuantizationPolicyEngine.plan(layers: stats, config: config, weightBudgetBytes: weightBudgetBytes)
    }

    public static func calibrateAndPlan(
        model: any LanguageModel,
        calibrationBatches: [[Int32]] = [],
        config: QuantizationPolicyConfig = .init(),
        capacityPlan: UMACapacityPlan
    ) throws(BasaltError) -> QuantizationPolicyTrace {
        let stats = try measureModel(model, calibrationBatches: calibrationBatches)
        return try QuantizationPolicyEngine.plan(layers: stats, config: config, capacityPlan: capacityPlan)
    }
}

extension OutlierCalibrationPass {
    private static func ensureFiniteFloat32(_ tensor: MLXArray, label: String) throws(BasaltError) -> MLXArray {
        guard tensor.size > 0 else {
            throw .invalidRequestStructure(details: "outlier calibration: \(label) must not be empty")
        }
        let f32 = tensor.dtype == .float64
            ? Device.withDefaultDevice(.cpu) { tensor.asType(.float32) }
            : tensor.asType(.float32)
        let finiteCheck = isFinite(f32).all()
        eval(finiteCheck)
        guard finiteCheck.item(Bool.self) else {
            throw .invalidRequestStructure(details: "outlier calibration: \(label) contains NaN or Inf")
        }
        return f32
    }

    private static func normalizedWeightMatrix(
        _ weight: MLXArray,
        layerName: String
    ) throws(BasaltError) -> (matrix: MLXArray, inFeatures: Int, paramCount: Int64) {
        let params = Int64(weight.size)
        switch weight.ndim {
        case 1:
            return (weight.reshaped(1, weight.dim(0)), weight.dim(0), params)
        case 2:
            return (weight, weight.dim(1), params)
        case 3:
            let rows = weight.dim(0) * weight.dim(1)
            return (weight.reshaped(rows, weight.dim(2)), weight.dim(2), params)
        default:
            throw .invalidRequestStructure(
                details: "outlier calibration: unsupported weight rank \(weight.ndim) for '\(layerName)'"
            )
        }
    }

    private static func measureActivations(
        _ batches: [MLXArray],
        inFeatures: Int,
        layerName: String
    ) throws(BasaltError) -> TensorStats? {
        let nonEmpty = batches.filter { $0.size > 0 }
        guard !nonEmpty.isEmpty else { return nil }
        var sumSq = MLXArray.zeros([inFeatures], dtype: .float32)
        var totalRows = 0
        var sampleChunks: [MLXArray] = []
        var sampledRows = 0
        let sampleCap = 2048
        for (idx, batch) in nonEmpty.enumerated() {
            let bf = try ensureFiniteFloat32(batch, label: "activation[\(idx)] for '\(layerName)'")
            guard inFeatures > 0, bf.size.isMultiple(of: inFeatures) else {
                throw .invalidRequestStructure(
                    details: "outlier calibration: activation shape \(bf.shape) incompatible with inFeatures=\(inFeatures) for '\(layerName)'"
                )
            }
            let rows = bf.size / inFeatures
            let flat = bf.reshaped(rows, inFeatures)
            sumSq = sumSq + sum(square(flat), axis: 0)
            totalRows += rows
            if sampledRows < sampleCap {
                let take = min(rows, sampleCap - sampledRows)
                sampleChunks.append(flat[0 ..< take])
                sampledRows += take
            }
        }
        guard totalRows > 0 else { return nil }
        let meanSq = sumSq / Float(totalRows)
        let sampleMatrix = sampleChunks.count == 1 ? sampleChunks[0] : concatenated(sampleChunks, axis: 0)
        let sampleStats = matrixStats(sampleMatrix)
        return TensorStats(
            kurtosis: sampleStats.kurtosis,
            peakToMedian: sampleStats.peakToMedian,
            channelMeanSq: meanSq
        )
    }
}

extension OutlierCalibrationPass {
    private static func matrixStats(_ matrix: MLXArray) -> TensorStats {
        let flat = matrix.reshaped(-1)
        let elemMean = mean(flat)
        let elemCentered = flat - elemMean
        let elemM2 = mean(square(elemCentered))
        let elemM4 = mean(square(square(elemCentered)))
        let channelMeanSq = mean(square(matrix), axis: 0)
        let channelRms = sqrt(maximum(channelMeanSq, MLXArray(Float(1e-12))))
        let chCentered = channelRms - mean(channelRms)
        let chM2 = mean(square(chCentered))
        let chM4 = mean(square(square(chCentered)))
        let absPeak = abs(flat).max()
        let rms = sqrt(mean(square(flat)))
        let chPeak = channelRms.max()
        let limit = 8192
        let sampleAbs: MLXArray
        if flat.size <= limit {
            sampleAbs = abs(flat)
        } else {
            let step = max(1, flat.size / limit)
            let idx = MLXArray((0 ..< limit).map { Int32($0 * step) })
            sampleAbs = abs(flat).take(idx, axis: 0)
        }
        eval(elemM2, elemM4, chM2, chM4, absPeak, rms, chPeak, channelMeanSq, sampleAbs, channelRms)
        let elemK = kurtosisValue(m2: Double(elemM2.item(Float.self)), m4: Double(elemM4.item(Float.self)))
        let chK = kurtosisValue(m2: Double(chM2.item(Float.self)), m4: Double(chM4.item(Float.self)))
        let elemMed = medianValue(sampleAbs.asArray(Float.self))
        let chMed = medianValue(channelRms.asArray(Float.self))
        let peakVal = Double(absPeak.item(Float.self))
        let rmsVal = Double(rms.item(Float.self))
        let elemRatio = elemMed > 1e-12 ? peakVal / elemMed : (rmsVal > 1e-12 ? peakVal / rmsVal : 1.0)
        let chRatio = chMed > 1e-12 ? Double(chPeak.item(Float.self)) / chMed : 1.0
        return TensorStats(
            kurtosis: max(elemK, chK),
            peakToMedian: max(elemRatio, chRatio),
            channelMeanSq: channelMeanSq
        )
    }

    private static func moeExpertPeakMetrics(_ weight3D: MLXArray) -> (kurtosis: Double, peakToMedian: Double) {
        let experts = weight3D.dim(0)
        let cols = weight3D.dim(1) * weight3D.dim(2)
        guard experts > 0, cols > 0 else { return (3.0, 1.0) }
        let flat = weight3D.reshaped(experts, cols)
        let centered = flat - mean(flat, axis: 1, keepDims: true)
        let m2 = mean(square(centered), axis: 1)
        let m4 = mean(square(square(centered)), axis: 1)
        let peaks = abs(flat).max(axis: 1)
        let rms = sqrt(mean(square(flat), axis: 1))
        eval(m2, m4, peaks, rms)
        let m2Host = m2.asArray(Float.self)
        let m4Host = m4.asArray(Float.self)
        let peakHost = peaks.asArray(Float.self)
        let rmsHost = rms.asArray(Float.self)
        var maxK = 3.0
        var maxR = 1.0
        for e in 0 ..< experts {
            let k = kurtosisValue(m2: Double(m2Host[e]), m4: Double(m4Host[e]))
            if k > maxK { maxK = k }
            let r = rmsHost[e] > 1e-12 ? Double(peakHost[e]) / Double(rmsHost[e]) : 1.0
            if r > maxR { maxR = r }
        }
        return (maxK, maxR)
    }

    private static func kurtosisValue(m2: Double, m4: Double) -> Double {
        guard m2.isFinite, m4.isFinite, m2 > 1e-12 else { return 3.0 }
        let val = m4 / (m2 * m2)
        return val.isFinite ? val : 3.0
    }

    private static func medianValue(_ values: [Float]) -> Double {
        guard !values.isEmpty else { return 0.0 }
        let sorted = values.sorted()
        let mid = sorted.count / 2
        if sorted.count.isMultiple(of: 2) {
            return (Double(sorted[mid - 1]) + Double(sorted[mid])) * 0.5
        }
        return Double(sorted[mid])
    }
}

extension OutlierCalibrationPass {
    private static func collectModuleEntries(in root: Module) -> [ModuleEntry] {
        let modules = root.namedModules()
        let maxBlock = modules.compactMap { PVTuner.textBlockIndex($0.0) }.max() ?? 0
        var entries: [ModuleEntry] = []
        for (path, mod) in modules where !path.isEmpty {
            guard let weight = extractWeight(path: path, module: mod) else { continue }
            let idx = resolveLayerIndex(path: path, maxBlock: maxBlock)
            let isMoE = mod is SwitchLinear || mod is QuantizedSwitchLinear
            let inF = weight.ndim > 0 ? weight.dim(-1) : 1
            entries.append(ModuleEntry(
                path: path,
                layerIndex: idx,
                module: mod,
                weight: weight,
                isMoE: isMoE,
                inFeatures: inF
            ))
        }
        return entries
    }

    private static func resolveLayerIndex(path: String, maxBlock: Int) -> Int {
        if let blockIdx = PVTuner.textBlockIndex(path) { return blockIdx }
        let lower = path.lowercased()
        if lower.contains("embed") { return 0 }
        return maxBlock + 1
    }

    private static func extractWeight(path: String, module: Module) -> MLXArray? {
        var handled: Set<String> = []
        if let decoded = UniversalSourceReader.decodeModule(path: path, module: module, dtype: .float32, handledKeys: &handled),
           let w = decoded["\(path).weight"] {
            return w
        }
        if let sw = module as? SwitchLinear,
           let w = Dictionary(uniqueKeysWithValues: sw.parameters().flattened())["weight"] {
            return w
        }
        if let lin = module as? Linear {
            return lin.weight
        }
        if let emb = module as? Embedding {
            return emb.weight
        }
        let lowerLeaf = path.split(separator: ".").last.map { String($0).lowercased() } ?? ""
        if lowerLeaf.contains("norm"),
           let w = Dictionary(uniqueKeysWithValues: module.parameters().flattened())["weight"],
           w.ndim == 1 {
            return w
        }
        return nil
    }

    private static func captureModelActivations(
        model: any LanguageModel,
        root: Module,
        entries: [ModuleEntry],
        batches: [[Int32]],
        maxSampleRows: Int
    ) throws(BasaltError) -> [String: [MLXArray]] {
        let nonEmptyBatches = batches.filter { !$0.isEmpty }
        guard !nonEmptyBatches.isEmpty else { return [:] }
        var boxes: [String: OutlierActivationBox] = [:]
        var swapped: [(String, Module)] = []
        defer {
            for (path, orig) in swapped { try? PVTuner.swapModule(path, with: orig, in: root) }
        }
        for entry in entries {
            guard entry.inFeatures > 0 else { continue }
            if entry.module is Linear || entry.module is QuantizedLinear {
                let box = OutlierActivationBox(inFeatures: entry.inFeatures, maxSampleRows: maxSampleRows)
                if (try? PVTuner.swapModule(entry.path, with: OutlierLinearTap(wrapping: entry.module, box: box), in: root)) != nil {
                    boxes[entry.path] = box
                    swapped.append((entry.path, entry.module))
                }
            } else if entry.module is SwitchLinear || entry.module is QuantizedSwitchLinear {
                let box = OutlierActivationBox(inFeatures: entry.inFeatures, maxSampleRows: maxSampleRows)
                if (try? PVTuner.swapModule(entry.path, with: OutlierSwitchTap(wrapping: entry.module, box: box), in: root)) != nil {
                    boxes[entry.path] = box
                    swapped.append((entry.path, entry.module))
                }
            }
        }
        for tokens in nonEmptyBatches {
            let out = model(LMInput.Text(tokens: MLXArray(tokens)[.newAxis]), cache: nil, state: nil)
            eval(out.logits)
        }
        var captured: [String: [MLXArray]] = [:]
        for (path, box) in boxes {
            if box.nonFiniteDetected {
                throw .invalidRequestStructure(details: "outlier calibration: non-finite activation captured at '\(path)'")
            }
            if !box.samples.isEmpty {
                captured[path] = box.samples
            }
        }
        return captured
    }
}
