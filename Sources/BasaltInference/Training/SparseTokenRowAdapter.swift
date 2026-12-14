import Foundation
import MLX
import MLXNN
import BasaltCore

public struct SparseTokenRowPlan: Sendable, Equatable {
    public let vocabSize: Int
    public let hiddenSize: Int
    public let activeTokenIds: [Int]
    public let inverseLUT: [Int32]

    public var activeCount: Int { activeTokenIds.count }

    public func trainableElementCount(tied: Bool) -> Int {
        activeTokenIds.count * hiddenSize * (tied ? 1 : 2)
    }

    public init(vocabSize: Int, hiddenSize: Int, tokenIds: [Int]) throws(BasaltError) {
        guard vocabSize > 0, hiddenSize > 0 else {
            throw .invalidRequestStructure(details: "sparse token-row plan requires positive vocabSize and hiddenSize")
        }
        guard !tokenIds.isEmpty else {
            throw .invalidRequestStructure(details: "sparse token-row plan requires at least one active token id")
        }
        var unique: Set<Int> = []
        unique.reserveCapacity(tokenIds.count)
        for id in tokenIds {
            guard id >= 0, id < vocabSize else {
                throw .invalidRequestStructure(details: "active token id \(id) out of bounds 0..<\(vocabSize)")
            }
            unique.insert(id)
        }
        let sorted = unique.sorted()
        var lut = [Int32](repeating: 0, count: vocabSize)
        for (slot, id) in sorted.enumerated() {
            lut[id] = Int32(slot + 1)
        }
        self.vocabSize = vocabSize
        self.hiddenSize = hiddenSize
        self.activeTokenIds = sorted
        self.inverseLUT = lut
    }
}

struct SparseTokenRowLookup {
    let plan: SparseTokenRowPlan
    let inverseLUT: MLXArray
    let activeIndices: MLXArray

    init(plan: SparseTokenRowPlan) {
        self.plan = plan
        self.inverseLUT = MLXArray(plan.inverseLUT)
        self.activeIndices = MLXArray(plan.activeTokenIds.map(Int32.init))
    }
}

enum SparseTokenRowOps {
    static func applyEmbeddingDelta(
        base: MLXArray,
        tokenIds: MLXArray,
        delta: MLXArray,
        lookup: SparseTokenRowLookup
    ) -> MLXArray {
        let zeroRow = MLXArray.zeros([1, lookup.plan.hiddenSize], dtype: .float32)
        let table = concatenated([zeroRow, delta], axis: 0)
        let mapped = lookup.inverseLUT[tokenIds]
        return base + table[mapped].asType(base.dtype)
    }

    static func scatterAddLogits(
        base: MLXArray,
        hidden: MLXArray,
        delta: MLXArray,
        lookup: SparseTokenRowLookup
    ) -> MLXArray {
        let origShape = base.shape
        let vocabSize = base.dim(-1)
        let rows = vocabSize > 0 ? base.size / vocabSize : 0
        guard rows > 0 else { return base }
        let hiddenFlat = hidden.reshaped([rows, lookup.plan.hiddenSize]).asType(.float32)
        let deltaFlat = matmul(hiddenFlat, delta.transposed()).asType(base.dtype)
        let baseT = base.reshaped([rows, vocabSize]).transposed()
        let updatedT = baseT.at[lookup.activeIndices].add(deltaFlat.transposed())
        return updatedT.transposed().reshaped(origShape)
    }

    static func clipRows(_ matrix: MLXArray, maxNorm: Float) -> MLXArray {
        guard matrix.ndim == 2, maxNorm > 0 else { return matrix }
        let rowNorm = ((matrix * matrix).sum(axis: -1, keepDims: true) + MLXArray(Float(1e-12))).sqrt()
        let scale = MLX.minimum(MLXArray(Float(1)), MLXArray(maxNorm) / rowNorm)
        return matrix * scale
    }

    static func extractRows(_ delta: MLXArray) -> [[Float]] {
        let f32 = delta.asType(.float32)
        eval(f32)
        let rows = f32.dim(0)
        let cols = f32.dim(1)
        let flat = f32.asArray(Float.self)
        var result: [[Float]] = []
        result.reserveCapacity(rows)
        for row in 0 ..< rows {
            let start = row * cols
            result.append(Array(flat[start ..< (start + cols)]))
        }
        return result
    }
}

public protocol SparseTokenRowLayer: Module {
    var sparsePlan: SparseTokenRowPlan { get }
    var sparseDelta: MLXArray { get }
    func revertedModule() -> Module
}

public final class SparseTokenRowEmbedding: Embedding, SparseTokenRowLayer {
    private let lookup: SparseTokenRowLookup
    @ParameterInfo(key: "delta_embed") public var deltaEmbed: MLXArray

    public var sparsePlan: SparseTokenRowPlan { lookup.plan }
    public var sparseDelta: MLXArray { deltaEmbed }

    public init(base: Embedding, plan: SparseTokenRowPlan) {
        self.lookup = SparseTokenRowLookup(plan: plan)
        self._deltaEmbed.wrappedValue = MLXArray.zeros([plan.activeCount, plan.hiddenSize], dtype: .float32)
        super.init(weight: base.weight)
        train(base.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { $0 != "delta_embed" }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        SparseTokenRowOps.applyEmbeddingDelta(
            base: super.callAsFunction(x), tokenIds: x, delta: deltaEmbed, lookup: lookup
        )
    }

    public override func asLinear(_ x: MLXArray) -> MLXArray {
        SparseTokenRowOps.scatterAddLogits(
            base: super.asLinear(x), hidden: x, delta: deltaEmbed, lookup: lookup
        )
    }

    public func revertedModule() -> Module {
        Embedding(weight: weight)
    }
}

public final class QuantizedSparseTokenRowEmbedding: QuantizedEmbedding, SparseTokenRowLayer {
    private let lookup: SparseTokenRowLookup
    @ParameterInfo(key: "delta_embed") public var deltaEmbed: MLXArray

    public var sparsePlan: SparseTokenRowPlan { lookup.plan }
    public var sparseDelta: MLXArray { deltaEmbed }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { $0 != "delta_embed" }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        SparseTokenRowOps.applyEmbeddingDelta(
            base: super.callAsFunction(x), tokenIds: x, delta: deltaEmbed, lookup: lookup
        )
    }

    public override func asLinear(_ x: MLXArray) -> MLXArray {
        SparseTokenRowOps.scatterAddLogits(
            base: super.asLinear(x), hidden: x, delta: deltaEmbed, lookup: lookup
        )
    }

    public func revertedModule() -> Module {
        QuantizedEmbedding(
            weight: weight, scales: scales, biases: biases,
            groupSize: groupSize, bits: bits, mode: mode,
            globalScale: globalScale
        )
    }

    public init(base: QuantizedEmbedding, plan: SparseTokenRowPlan) {
        self.lookup = SparseTokenRowLookup(plan: plan)
        self._deltaEmbed.wrappedValue = MLXArray.zeros([plan.activeCount, plan.hiddenSize], dtype: .float32)
        super.init(
            weight: base.weight, scales: base.scales, biases: base.biases,
            groupSize: base.groupSize, bits: base.bits, mode: base.mode,
            globalScale: base.globalScale
        )
        train(base.training)
        freeze()
    }
}

public final class SparseTokenRowLinear: Linear, SparseTokenRowLayer {
    private let lookup: SparseTokenRowLookup
    @ParameterInfo(key: "delta_head") public var deltaHead: MLXArray

    public var sparsePlan: SparseTokenRowPlan { lookup.plan }
    public var sparseDelta: MLXArray { deltaHead }

    public init(base: Linear, plan: SparseTokenRowPlan) {
        self.lookup = SparseTokenRowLookup(plan: plan)
        self._deltaHead.wrappedValue = MLXArray.zeros([plan.activeCount, plan.hiddenSize], dtype: .float32)
        super.init(weight: base.weight, bias: base.bias)
        train(base.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { $0 != "delta_head" }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        SparseTokenRowOps.scatterAddLogits(
            base: super.callAsFunction(x), hidden: x, delta: deltaHead, lookup: lookup
        )
    }

    public func revertedModule() -> Module {
        Linear(weight: weight, bias: bias)
    }
}

public final class QuantizedSparseTokenRowLinear: QuantizedLinear, SparseTokenRowLayer {
    private let lookup: SparseTokenRowLookup
    @ParameterInfo(key: "delta_head") public var deltaHead: MLXArray

    public var sparsePlan: SparseTokenRowPlan { lookup.plan }
    public var sparseDelta: MLXArray { deltaHead }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { $0 != "delta_head" }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        SparseTokenRowOps.scatterAddLogits(
            base: super.callAsFunction(x), hidden: x, delta: deltaHead, lookup: lookup
        )
    }

    public func revertedModule() -> Module {
        QuantizedLinear(
            weight: weight, bias: bias, scales: scales, biases: biases,
            groupSize: groupSize, bits: bits, mode: mode,
            globalScale: globalScale
        )
    }

    public init(base: QuantizedLinear, plan: SparseTokenRowPlan) {
        self.lookup = SparseTokenRowLookup(plan: plan)
        self._deltaHead.wrappedValue = MLXArray.zeros([plan.activeCount, plan.hiddenSize], dtype: .float32)
        super.init(
            weight: base.weight, bias: base.bias, scales: base.scales,
            biases: base.biases, groupSize: base.groupSize, bits: base.bits,
            mode: base.mode, globalScale: base.globalScale
        )
        train(base.training)
        freeze()
    }
}

public final class SparseTokenRowHeadDeltaModule: Module {
    private let lookup: SparseTokenRowLookup
    @ParameterInfo(key: "delta_head") public var deltaHead: MLXArray

    public var plan: SparseTokenRowPlan { lookup.plan }

    public init(plan: SparseTokenRowPlan) {
        self.lookup = SparseTokenRowLookup(plan: plan)
        self._deltaHead.wrappedValue = MLXArray.zeros([plan.activeCount, plan.hiddenSize], dtype: .float32)
        super.init()
    }

    public func callAsFunction(baseLogits: MLXArray, hidden: MLXArray) -> MLXArray {
        SparseTokenRowOps.scatterAddLogits(
            base: baseLogits, hidden: hidden, delta: deltaHead, lookup: lookup
        )
    }
}
