import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

public struct SparseCOOTensor {
    public let rows: MLXArray
    public let cols: MLXArray
    public let values: MLXArray

    public init(rows: MLXArray, cols: MLXArray, values: MLXArray) {
        self.rows = rows
        self.cols = cols
        self.values = values
    }
}

public protocol SparseCOOExportable: ParameterEfficientLayer {
    func exportSparseCOO() -> SparseCOOTensor
}

public enum SparseCOOStore: Sendable {
    static func materializeDelta(
        rows: MLXArray,
        cols: MLXArray,
        values: MLXArray,
        outDim: Int,
        inDim: Int,
        scale: Float
    ) -> MLXArray {
        guard rows.size > 0, cols.size == rows.size, values.size == rows.size else {
            return MLXArray.zeros([outDim, inDim], dtype: .float32)
        }
        let flatIdx = rows.asType(.int32) * Int32(inDim) + cols.asType(.int32)
        let scaled = values.asType(.float32) * scale
        return MLXArray.zeros([outDim * inDim], dtype: .float32)
            .at[flatIdx].add(scaled)
            .reshaped([outDim, inDim])
    }

    static func topKFlatIndices(scores: MLXArray, count: Int) -> [Int32] {
        let total = scores.size
        let k = min(max(0, count), total)
        guard k > 0 else { return [] }
        if k == total {
            return Array(0 ..< total).map(Int32.init)
        }
        let flat = scores.asType(.float32).reshaped([-1])
        let partitioned = MLX.argPartition(-flat, kth: k - 1)[0 ..< k]
        eval(partitioned)
        return partitioned.asArray(Int32.self)
    }

    static func splitFlatIndices(_ flatIndices: [Int], inDim: Int) -> (rows: MLXArray, cols: MLXArray) {
        guard !flatIndices.isEmpty else {
            return (MLXArray([Int32]()), MLXArray([Int32]()))
        }
        var rows: [Int32] = []
        var cols: [Int32] = []
        rows.reserveCapacity(flatIndices.count)
        cols.reserveCapacity(flatIndices.count)
        for idx in flatIndices {
            rows.append(Int32(idx / inDim))
            cols.append(Int32(idx % inDim))
        }
        return (MLXArray(rows), MLXArray(cols))
    }
}

public enum SHiRAMath: Sendable {
    public static let trainableKeys: Set<String> = ["sparse_values"]

    static func buildMask(
        for linear: Linear,
        config: SparseWeightConfig,
        layerSeed: UInt64
    ) -> (rows: MLXArray, cols: MLXArray) {
        let (outDim, inDim) = linear.shape
        let count = config.resolvedEntryCount(inputDim: inDim, outputDim: outDim)
        guard count > 0 else {
            return (MLXArray([Int32]()), MLXArray([Int32]()))
        }
        switch config.maskStrategy {
        case .random:
            let sampled = BasisLayerSupport.sampleUniqueIndices(count: count, total: outDim * inDim, seed: layerSeed)
            return SparseCOOStore.splitFlatIndices(sampled, inDim: inDim)
        case .magnitudeTopK:
            let base = SpectralLoRAMath.baseDenseWeight(of: linear)
            let top = SparseCOOStore.topKFlatIndices(scores: abs(base), count: count)
            return SparseCOOStore.splitFlatIndices(top.map(Int.init), inDim: inDim)
        }
    }

    static func wrappedModule(
        linear: Linear,
        rows: MLXArray,
        cols: MLXArray,
        scale: Float
    ) throws(BasaltError) -> any SparseCOOExportable {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedSHiRALinear(linear: quantized, rows: rows, cols: cols, scale: scale)
        }
        if linear is any Quantized {
            throw .invalidRequestStructure(details: "shira: unsupported quantized linear layer \(type(of: linear))")
        }
        return try SHiRALinear(linear: linear, rows: rows, cols: cols, scale: scale)
    }
}

public final class SHiRALinear: Linear, SparseCOOExportable {
    public let adapterScale: Float
    public var loraEnabled: Bool = true
    public let rowIdx: MLXArray
    public let colIdx: MLXArray
    @ParameterInfo(key: "sparse_values") public var sparseValues: MLXArray

    public init(linear: Linear, rows: MLXArray, cols: MLXArray, scale: Float = 1.0) throws(BasaltError) {
        guard rows.size == cols.size, scale.isFinite, scale > 0 else {
            throw .invalidRequestStructure(details: "shira: mismatched sparse coordinates or invalid scale")
        }
        self.rowIdx = rows.asType(.int32)
        self.colIdx = cols.asType(.int32)
        self.adapterScale = scale
        self._sparseValues.wrappedValue = MLXArray.zeros([rows.size], dtype: .float32)
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: SHiRAMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        let (outDim, inDim) = shape
        return SparseCOOStore.materializeDelta(
            rows: rowIdx,
            cols: colIdx,
            values: sparseValues,
            outDim: outDim,
            inDim: inDim,
            scale: adapterScale
        )
    }

    public func exportSparseCOO() -> SparseCOOTensor {
        SparseCOOTensor(rows: rowIdx, cols: colIdx, values: sparseValues.asType(.float32))
    }

    public func fused() -> Module {
        BasisLayerSupport.fusedDenseLinear(linear: self, deltaWeight: materializeDeltaWeight())
    }

    public func reverted() -> Module {
        Linear(weight: weight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = x.asType(weight.dtype)
        let y = super.callAsFunction(baseInput)
        guard loraEnabled, rowIdx.size > 0 else { return y }
        let delta = matmul(baseInput.asType(.float32), materializeDeltaWeight().T)
        return y + delta.asType(y.dtype)
    }
}

public final class QuantizedSHiRALinear: QuantizedLinear, SparseCOOExportable {
    public let adapterScale: Float
    public var loraEnabled: Bool = true
    public let rowIdx: MLXArray
    public let colIdx: MLXArray
    @ParameterInfo(key: "sparse_values") public var sparseValues: MLXArray
    private let baseExtras: QuantizedAdapterExtras

    public init(linear: QuantizedLinear, rows: MLXArray, cols: MLXArray, scale: Float = 1.0) throws(BasaltError) {
        guard rows.size == cols.size, scale.isFinite, scale > 0 else {
            throw .invalidRequestStructure(details: "shira: mismatched sparse coordinates or invalid scale")
        }
        self.rowIdx = rows.asType(.int32)
        self.colIdx = cols.asType(.int32)
        self.adapterScale = scale
        self.baseExtras = QuantizedAdapterExtras(bias: linear.bias, globalScale: linear.globalScale)
        self._sparseValues.wrappedValue = MLXArray.zeros([rows.size], dtype: .float32)
        super.init(weight: linear.weight, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: SHiRAMath.trainableKeys, explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        let (outDim, inDim) = shape
        return SparseCOOStore.materializeDelta(
            rows: rowIdx,
            cols: colIdx,
            values: sparseValues,
            outDim: outDim,
            inDim: inDim,
            scale: adapterScale
        )
    }

    public func exportSparseCOO() -> SparseCOOTensor {
        SparseCOOTensor(rows: rowIdx, cols: colIdx, values: sparseValues.asType(.float32))
    }

    public func fused() -> Module {
        BasisLayerSupport.fusedQuantizedLinear(self, extras: baseExtras, deltaWeight: materializeDeltaWeight())
    }

    public func reverted() -> Module {
        baseExtras.revertedLinear(layer: self)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = BasisLayerSupport.quantizedForwardInput(x, scales: scales)
        let y = baseExtras.apply(to: super.callAsFunction(baseInput))
        guard loraEnabled, rowIdx.size > 0 else { return y }
        let delta = matmul(baseInput.asType(.float32), materializeDeltaWeight().T)
        return y + delta.asType(y.dtype)
    }
}

private final class FishProbeLinear: Linear {
    @ParameterInfo(key: "fish_delta") var delta: MLXArray

    init(linear: Linear) {
        let (outDim, inDim) = linear.shape
        self._delta.wrappedValue = MLXArray.zeros([outDim, inDim], dtype: .float32)
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: ["fish_delta"], explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = x.asType(weight.dtype)
        let y = super.callAsFunction(baseInput)
        let d = matmul(baseInput.asType(.float32), delta.T)
        return y + d.asType(y.dtype)
    }
}

private final class QuantizedFishProbeLinear: QuantizedLinear {
    @ParameterInfo(key: "fish_delta") var delta: MLXArray
    private let baseExtras: QuantizedAdapterExtras

    init(linear: QuantizedLinear) {
        let (outDim, inDim) = linear.shape
        self.baseExtras = QuantizedAdapterExtras(bias: linear.bias, globalScale: linear.globalScale)
        self._delta.wrappedValue = MLXArray.zeros([outDim, inDim], dtype: .float32)
        super.init(weight: linear.weight, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)
        train(linear.training)
        freeze()
    }

    override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let filtered = BasisLayerSupport.nonTrainableLocalKeys(in: self, trainableKeys: ["fish_delta"], explicitKeys: keys)
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = BasisLayerSupport.quantizedForwardInput(x, scales: scales)
        let y = baseExtras.apply(to: super.callAsFunction(baseInput))
        let d = matmul(baseInput.asType(.float32), delta.T)
        return y + d.asType(y.dtype)
    }
}

public enum FishMaskCalibrator: Sendable {
    private static let maxChunkElements = 64_000_000

    private struct Candidate: Comparable {
        let score: Float
        let targetIndex: Int
        let flatIndex: Int32

        static func < (lhs: Candidate, rhs: Candidate) -> Bool {
            lhs.score < rhs.score
        }
    }

    static func defaultCalibrationBatches(samples: Int) -> [MLXArray] {
        let count = max(1, min(samples, 32))
        return (0 ..< count).map { idx in
            let start = Int32(1 + (idx * 7) % 100)
            let tokens = (0 ..< 16).map { start + Int32($0) }
            return MLXArray(tokens).reshaped([1, 16])
        }
    }

    static func selectAndBuildReplacements(
        in model: Module,
        targets: [PHMAdapterApplicator.TargetProjection],
        config: SparseWeightConfig,
        calibrationBatches: [MLXArray]
    ) throws(BasaltError) -> [(String, Module)] {
        let batches = (calibrationBatches.isEmpty ? defaultCalibrationBatches(samples: config.calibrationSamples) : Array(calibrationBatches.prefix(config.calibrationSamples)))
            .filter { $0.ndim == 2 && $0.dim(1) >= 2 }
        guard !batches.isEmpty else {
            throw .invalidRequestStructure(details: "fishmask: calibration requires sequence batches with at least 2 tokens")
        }
        let kTotal = targets.reduce(0) { sum, target in
            let (outDim, inDim) = target.linear.shape
            return sum + config.resolvedEntryCount(inputDim: inDim, outputDim: outDim)
        }
        let chunks = partitionChunks(targets)
        var candidates: [Candidate] = []
        candidates.reserveCapacity(kTotal)
        for chunk in chunks {
            let chunkTop = try scoreChunk(
                in: model,
                targets: targets,
                indices: chunk,
                batches: batches,
                kLimit: kTotal
            )
            candidates.append(contentsOf: chunkTop)
        }
        let selected = globalTopK(candidates, count: kTotal, targetCount: targets.count)
        return try buildMaskedModules(targets: targets, selectedByTarget: selected, scale: config.scale)
    }

    private static func partitionChunks(_ targets: [PHMAdapterApplicator.TargetProjection]) -> [[Int]] {
        var chunks: [[Int]] = []
        var current: [Int] = []
        var currentElems = 0
        for (idx, target) in targets.enumerated() {
            let (outDim, inDim) = target.linear.shape
            let elems = outDim * inDim
            if !current.isEmpty, currentElems + elems > maxChunkElements {
                chunks.append(current)
                current = []
                currentElems = 0
            }
            current.append(idx)
            currentElems += elems
        }
        if !current.isEmpty { chunks.append(current) }
        return chunks
    }

    private static func scoreChunk(
        in model: Module,
        targets: [PHMAdapterApplicator.TargetProjection],
        indices: [Int],
        batches: [MLXArray],
        kLimit: Int
    ) throws(BasaltError) -> [Candidate] {
        guard let languageModel = model as? any LanguageModel else {
            return try scoreLinearChunk(targets: targets, indices: indices, batches: batches, kLimit: kLimit)
        }
        model.freeze()
        var swaps: [(String, Module)] = []
        var restores: [(String, Module)] = []
        for idx in indices {
            let t = targets[idx]
            let probe: Module = (t.linear as? QuantizedLinear).map(QuantizedFishProbeLinear.init(linear:)) ?? FishProbeLinear(linear: t.linear)
            swaps.append((t.fullPath, probe))
            restores.append((t.fullPath, t.linear))
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: swaps)
        defer {
            PHMAdapterApplicator.updateLeafModules(in: model, updates: restores)
            model.unfreeze()
            MLXInferenceEngine.settle(model)
        }
        var accum: [String: MLXArray] = [:]
        for idx in indices {
            let (outDim, inDim) = targets[idx].linear.shape
            accum[targets[idx].fullPath] = MLXArray.zeros([outDim, inDim], dtype: .float32)
        }
        let step = valueAndGrad(model: model) { m, arrays in
            let logits = (m as? any LanguageModel).map { $0(arrays[0], cache: nil).asType(.float32) }
                ?? MLXArray.zeros([1], dtype: .float32)
            return [crossEntropy(logits: logits, targets: arrays[1], reduction: .mean)]
        }
        MLXInferenceEngine.withTrainingMode(model) {
            for batch in batches {
                let seq = batch.dim(1)
                let (_, grads) = step(languageModel as Module, [batch[0..., ..<(seq - 1)], batch[0..., 1..<seq]])
                let flat = grads.flattened()
                for idx in indices {
                    let path = targets[idx].fullPath
                    if let (_, g) = flat.first(where: { $0.0 == "\(path).fish_delta" }) {
                        accum[path] = (accum[path] ?? MLXArray(Float(0))) + g * g
                    }
                }
                eval(Array(accum.values))
            }
        }
        return extractTopCandidates(accum: accum, targets: targets, indices: indices, batchCount: batches.count, kLimit: kLimit)
    }

    private static func scoreLinearChunk(
        targets: [PHMAdapterApplicator.TargetProjection],
        indices: [Int],
        batches: [MLXArray],
        kLimit: Int
    ) throws(BasaltError) -> [Candidate] {
        var out: [Candidate] = []
        for idx in indices {
            let (outDim, inDim) = targets[idx].linear.shape
            let base = abs(SpectralLoRAMath.baseDenseWeight(of: targets[idx].linear))
            let top = SparseCOOStore.topKFlatIndices(scores: base, count: min(kLimit, outDim * inDim))
            let vals = base.reshaped([-1])[MLXArray(top)]
            eval(vals)
            let scores = vals.asArray(Float.self)
            for (pos, flatIdx) in top.enumerated() {
                out.append(Candidate(score: scores[pos], targetIndex: idx, flatIndex: flatIdx))
            }
            let _ = batches
        }
        return out
    }

    private static func extractTopCandidates(
        accum: [String: MLXArray],
        targets: [PHMAdapterApplicator.TargetProjection],
        indices: [Int],
        batchCount: Int,
        kLimit: Int
    ) -> [Candidate] {
        var all: [Candidate] = []
        let invN = Float(1.0) / Float(max(1, batchCount))
        for idx in indices {
            let path = targets[idx].fullPath
            guard let sumSq = accum[path] else { continue }
            let meanSq = (sumSq * invN).reshaped([-1])
            let keep = min(kLimit, meanSq.size)
            let topIdx = SparseCOOStore.topKFlatIndices(scores: meanSq, count: keep)
            guard !topIdx.isEmpty else { continue }
            let topScoresArr = meanSq[MLXArray(topIdx)]
            eval(topScoresArr)
            let scores = topScoresArr.asArray(Float.self)
            for (pos, flatIdx) in topIdx.enumerated() {
                all.append(Candidate(score: scores[pos], targetIndex: idx, flatIndex: flatIdx))
            }
        }
        Memory.clearCache()
        return all
    }
}

extension FishMaskCalibrator {
    private static func globalTopK(_ candidates: [Candidate], count: Int, targetCount: Int) -> [[Int]] {
        let sorted = candidates.sorted { lhs, rhs in
            lhs.score == rhs.score ? (lhs.targetIndex, lhs.flatIndex) < (rhs.targetIndex, rhs.flatIndex) : lhs.score > rhs.score
        }
        var perTarget = Array(repeating: [Int](), count: targetCount)
        for cand in sorted.prefix(count) {
            perTarget[cand.targetIndex].append(Int(cand.flatIndex))
        }
        return perTarget.map { $0.sorted() }
    }

    private static func buildMaskedModules(
        targets: [PHMAdapterApplicator.TargetProjection],
        selectedByTarget: [[Int]],
        scale: Float
    ) throws(BasaltError) -> [(String, Module)] {
        var replacements: [(String, Module)] = []
        replacements.reserveCapacity(targets.count)
        for (idx, target) in targets.enumerated() {
            let inDim = target.linear.shape.1
            let coords = SparseCOOStore.splitFlatIndices(selectedByTarget[idx], inDim: inDim)
            let wrapped = try SHiRAMath.wrappedModule(
                linear: target.linear,
                rows: coords.rows,
                cols: coords.cols,
                scale: scale
            )
            replacements.append((target.fullPath, wrapped))
        }
        return replacements
    }
}
