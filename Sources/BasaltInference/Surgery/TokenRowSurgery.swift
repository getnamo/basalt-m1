import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

public struct TokenRowAnchorWeight: Sendable, Equatable {
    public let tokenId: Int
    public let weight: Double

    public init(tokenId: Int, weight: Double = 1.0) {
        self.tokenId = tokenId
        self.weight = weight
    }
}

public struct TokenRowAnchorSpec: Sendable, Equatable {
    public let tokenId: Int
    public let anchors: [TokenRowAnchorWeight]

    public init(tokenId: Int, anchors: [TokenRowAnchorWeight]) {
        self.tokenId = tokenId
        self.anchors = anchors
    }
}

public struct TokenRowInitSummary: Sendable, Equatable {
    public let table: VocabAuditTable
    public let tokenId: Int
    public let normBefore: Double
    public let normAfter: Double
    public let effectiveEpsilon: Double
}

public enum TokenRowSurgery {
    public static func dequantizedRows(of embedding: Embedding) -> MLXArray {
        if let quantized = embedding as? QuantizedEmbedding {
            let spec = BaseConfiguration.Quantization(
                groupSize: quantized.groupSize,
                bits: quantized.bits,
                mode: quantized.mode
            )
            return UniversalSourceReader.dequantizeWithGlobalScale(
                quantized.weight,
                scales: quantized.scales,
                biases: quantized.biases,
                globalScale: quantized.globalScale,
                quantization: spec,
                dtype: .float32
            )
        }
        return embedding.weight.asType(.float32)
    }

    public static func dequantizedRows(of linear: Linear) -> MLXArray {
        if let quantized = linear as? QuantizedLinear {
            let spec = BaseConfiguration.Quantization(
                groupSize: quantized.groupSize,
                bits: quantized.bits,
                mode: quantized.mode
            )
            return UniversalSourceReader.dequantizeWithGlobalScale(
                quantized.weight,
                scales: quantized.scales,
                biases: quantized.biases,
                globalScale: quantized.globalScale,
                quantization: spec,
                dtype: .float32
            )
        }
        return linear.weight.asType(.float32)
    }

    public static func auditModel(
        _ model: Module,
        addedTokens: [Int: String] = [:],
        excludedIDs: Set<Int> = [],
        options: VocabAuditOptions = VocabAuditOptions()
    ) throws(BasaltError) -> VocabAuditReport {
        try options.validate()
        let named = model.namedModules()
        guard let embedMatch = locateAuditableEmbedding(in: named) else {
            throw .modelConfigurationInvalid(path: "model", reason: "no supported Embedding module found for token-row audit")
        }
        let embedMatrix = extractMatrixInput(
            table: .embed,
            path: embedMatch.path,
            module: embedMatch.embedding,
            baseRows: effectiveEmbeddingRows(embedMatch.embedding),
            dtype: dtypeLabel(for: embedMatch.embedding)
        )
        let headMatch = locateAuditableHead(in: named, excluding: embedMatch.path)
        let headMatrix: VocabMatrixTableInput? = headMatch.map { match in
            extractMatrixInput(
                table: .head,
                path: match.path,
                module: match.linear,
                baseRows: effectiveLinearRows(match.linear),
                dtype: dtypeLabel(for: match.linear)
            )
        }
        return try VocabAuditCore.auditMatrices(
            modelLabel: String(describing: type(of: model)),
            embed: embedMatrix,
            head: headMatrix,
            addedTokens: addedTokens,
            excludedIDs: excludedIDs,
            options: options
        )
    }

    public static func initializeFromAnchors(
        in model: Module,
        attachment: SparseTokenRowAttachment,
        specs: [TokenRowAnchorSpec],
        options: VocabHealOptions = VocabHealOptions()
    ) throws(BasaltError) -> [TokenRowInitSummary] {
        try options.validate()
        try SparseTokenRowAdapter.validateAttachment(attachment, in: model)
        let specMap = try validatedSpecs(specs, plan: attachment.plan)
        let named = model.namedModules()
        var summaries: [TokenRowInitSummary] = []

        if let embedPath = attachment.embedPath {
            guard let module = named.first(where: { $0.0 == embedPath })?.1,
                  let embedding = module as? Embedding,
                  let layer = module as? any SparseTokenRowLayer else {
                throw .invalidRequestStructure(details: "sparse embedding layer not found at '\(embedPath)'")
            }
            let baseRows = dequantizedRows(of: embedding)
            summaries += try applyAnchorInit(
                table: .embed, layer: layer, paramKey: "delta_embed",
                baseRows: baseRows, specMap: specMap, options: options
            )
        }
        if let headPath = attachment.headPath {
            guard let module = named.first(where: { $0.0 == headPath })?.1,
                  let linear = module as? Linear,
                  let layer = module as? any SparseTokenRowLayer else {
                throw .invalidRequestStructure(details: "sparse head layer not found at '\(headPath)'")
            }
            let baseRows = dequantizedRows(of: linear)
            summaries += try applyAnchorInit(
                table: .head, layer: layer, paramKey: "delta_head",
                baseRows: baseRows, specMap: specMap, options: options
            )
        }
        MLXInferenceEngine.settle(model)
        return summaries
    }
}

extension TokenRowSurgery {
    private static func effectiveEmbeddingRows(_ embedding: Embedding) -> MLXArray {
        let base = dequantizedRows(of: embedding)
        guard let layer = embedding as? any SparseTokenRowLayer else { return base }
        return addSparseDelta(base: base, layer: layer)
    }

    private static func effectiveLinearRows(_ linear: Linear) -> MLXArray {
        let base = dequantizedRows(of: linear)
        guard let layer = linear as? any SparseTokenRowLayer else { return base }
        return addSparseDelta(base: base, layer: layer)
    }

    private static func addSparseDelta(base: MLXArray, layer: any SparseTokenRowLayer) -> MLXArray {
        let indices = MLXArray(layer.sparsePlan.activeTokenIds.map(Int32.init))
        return base.at[indices].add(layer.sparseDelta.asType(.float32))
    }

    private static func extractMatrixInput(
        table: VocabAuditTable,
        path: String,
        module: Module,
        baseRows: MLXArray,
        dtype: String
    ) -> VocabMatrixTableInput {
        let f32 = baseRows.asType(.float32)
        eval(f32)
        let rows = f32.dim(0)
        let cols = f32.dim(1)
        let flat = f32.asArray(Float.self)
        return VocabMatrixTableInput(
            table: table,
            tensorName: "\(path).weight",
            dtype: dtype,
            rows: rows,
            cols: cols,
            values: flat
        )
    }

    private static func dtypeLabel(for embedding: Embedding) -> String {
        if let q = embedding as? QuantizedEmbedding { return "Q\(q.bits)" }
        return "\(embedding.weight.dtype)".uppercased()
    }

    private static func dtypeLabel(for linear: Linear) -> String {
        if let q = linear as? QuantizedLinear { return "Q\(q.bits)" }
        return "\(linear.weight.dtype)".uppercased()
    }

    private static func locateAuditableEmbedding(in named: [(String, Module)]) -> (path: String, embedding: Embedding)? {
        if let raw = SparseTokenRowAdapter.locateEmbedding(in: named) { return raw }
        return named.first(where: { !$0.0.isEmpty && $0.1 is Embedding && $0.1 is any SparseTokenRowLayer })
            .flatMap { path, module in (module as? Embedding).map { (path, $0) } }
    }

    private static func locateAuditableHead(in named: [(String, Module)], excluding embedPath: String) -> (path: String, linear: Linear)? {
        if let raw = SparseTokenRowAdapter.locateHead(in: named, excluding: embedPath) { return raw }
        return named.first(where: { !$0.0.isEmpty && $0.0 != embedPath && $0.1 is Linear && $0.1 is any SparseTokenRowLayer })
            .flatMap { path, module in (module as? Linear).map { (path, $0) } }
    }
}

extension TokenRowSurgery {
    private static func validatedSpecs(
        _ specs: [TokenRowAnchorSpec],
        plan: SparseTokenRowPlan
    ) throws(BasaltError) -> [Int: TokenRowAnchorSpec] {
        guard !specs.isEmpty else {
            throw .invalidRequestStructure(details: "anchor initialization requires at least one target spec")
        }
        let activeSet = Set(plan.activeTokenIds)
        var byID: [Int: TokenRowAnchorSpec] = [:]
        for spec in specs {
            guard activeSet.contains(spec.tokenId) else {
                throw .invalidRequestStructure(details: "anchor target \(spec.tokenId) is not in active sparse token set")
            }
            guard byID[spec.tokenId] == nil else {
                throw .invalidRequestStructure(details: "duplicate anchor target \(spec.tokenId)")
            }
            guard !spec.anchors.isEmpty else {
                throw .invalidRequestStructure(details: "anchor target \(spec.tokenId) must specify at least one anchor")
            }
            for anchor in spec.anchors {
                guard anchor.tokenId >= 0, anchor.tokenId < plan.vocabSize else {
                    throw .invalidRequestStructure(details: "anchor token id \(anchor.tokenId) out of bounds 0..<\(plan.vocabSize)")
                }
                guard anchor.weight.isFinite, anchor.weight > 0 else {
                    throw .invalidRequestStructure(details: "anchor weight for target \(spec.tokenId) must be positive and finite")
                }
            }
            byID[spec.tokenId] = spec
        }
        return byID
    }

    private static func applyAnchorInit(
        table: VocabAuditTable,
        layer: any SparseTokenRowLayer,
        paramKey: String,
        baseRows: MLXArray,
        specMap: [Int: TokenRowAnchorSpec],
        options: VocabHealOptions
    ) throws(BasaltError) -> [TokenRowInitSummary] {
        let f32 = baseRows.asType(.float32)
        eval(f32)
        let rows = f32.dim(0)
        let cols = f32.dim(1)
        let flat = f32.asArray(Float.self)
        let targetIDs = Set(specMap.keys)
        let mu = try TokenRowAnchorMath.liveMeanNorm(flat: flat, rows: rows, cols: cols, excluding: targetIDs)

        let existingDelta = SparseTokenRowOps.extractRows(layer.sparseDelta)
        let salt: UInt64 = table == .embed ? 0 : 0x5EED_4EAD_0000_0981
        var updatedDelta = existingDelta
        var healedUnits: [[Double]] = []
        var healedBasis: [[Double]] = []
        var summaries: [TokenRowInitSummary] = []

        for (slot, tokenId) in layer.sparsePlan.activeTokenIds.enumerated() {
            guard let spec = specMap[tokenId] else { continue }
            let baseSlice = TokenRowAnchorMath.rowSlice(flat: flat, row: tokenId, cols: cols)
            let eHat = try TokenRowAnchorMath.anchorCentroid(spec: spec, flat: flat, cols: cols)
            let seed = options.seed ^ salt ^ (UInt64(tokenId) &* 0x9E37_79B9_7F4A_7C15) ^ UInt64(slot &+ 1)
            let q = TokenRowAnchorMath.orthogonalPerturbation(cols: cols, eHat: eHat, basis: healedBasis, seed: seed)
            let eps = TokenRowAnchorMath.effectiveEpsilon(base: options.epsilon, eHat: eHat, healedUnits: healedUnits)
            let alpha = (1.0 - eps * eps).squareRoot()

            var unit = [Double](repeating: 0, count: cols)
            var deltaRow = [Float](repeating: 0, count: cols)
            var targetRow = [Float](repeating: 0, count: cols)
            for col in 0 ..< cols {
                let u = alpha * eHat[col] + eps * q[col]
                unit[col] = u
                let targetVal = Float(mu * u)
                targetRow[col] = targetVal
                deltaRow[col] = targetVal - baseSlice[col]
            }
            updatedDelta[slot] = deltaRow
            healedUnits.append(unit)
            TokenRowAnchorMath.appendBasis(unit, basis: &healedBasis)
            summaries.append(TokenRowInitSummary(
                table: table,
                tokenId: tokenId,
                normBefore: TokenRowAnchorMath.l2NormFloat(baseSlice),
                normAfter: TokenRowAnchorMath.l2NormFloat(targetRow),
                effectiveEpsilon: eps
            ))
        }

        let flatDelta = updatedDelta.flatMap { $0 }
        let deltaTensor = MLXArray(flatDelta).reshaped([layer.sparsePlan.activeCount, cols]).asType(.float32)
        eval(deltaTensor)
        layer.update(parameters: ModuleParameters.unflattened([(paramKey, deltaTensor)]))
        eval(layer.sparseDelta)
        return summaries
    }
}

private enum TokenRowAnchorMath {
    static func liveMeanNorm(
        flat: [Float],
        rows: Int,
        cols: Int,
        excluding: Set<Int>
    ) throws(BasaltError) -> Double {
        var sum = 0.0
        var count = 0
        for row in 0 ..< rows where !excluding.contains(row) {
            let norm = l2NormFloat(rowSlice(flat: flat, row: row, cols: cols))
            if norm.isFinite && norm > 0 {
                sum += norm
                count += 1
            }
        }
        guard count > 0, sum > 0 else {
            throw .modelConfigurationInvalid(path: "model", reason: "live text row norm mean is zero or non-finite")
        }
        return sum / Double(count)
    }

    static func rowSlice(flat: [Float], row: Int, cols: Int) -> [Float] {
        let start = row * cols
        return Array(flat[start ..< (start + cols)])
    }

    static func anchorCentroid(
        spec: TokenRowAnchorSpec,
        flat: [Float],
        cols: Int
    ) throws(BasaltError) -> [Double] {
        var sum = [Double](repeating: 0, count: cols)
        for anchor in spec.anchors {
            let start = anchor.tokenId * cols
            for col in 0 ..< cols { sum[col] += anchor.weight * Double(flat[start + col]) }
        }
        let norm = l2NormDouble(sum)
        guard norm > 0, norm.isFinite else {
            throw .modelConfigurationInvalid(
                path: "#\(spec.tokenId)",
                reason: "anchor centroid for token #\(spec.tokenId) has zero or non-finite norm"
            )
        }
        let inv = 1.0 / norm
        for col in 0 ..< cols { sum[col] *= inv }
        return sum
    }

    static func orthogonalPerturbation(
        cols: Int,
        eHat: [Double],
        basis: [[Double]],
        seed: UInt64
    ) -> [Double] {
        for attempt in 0 ..< 4 {
            let sampleArr = MLXRandom.normal([cols], key: MLXRandom.key(seed &+ UInt64(attempt))).asType(.float32)
            eval(sampleArr)
            var v = sampleArr.asArray(Float.self).map(Double.init)
            let activeBasis = attempt < 2 ? basis : []
            for _ in 0 ..< 2 {
                subtractProjection(&v, onto: eHat)
                for b in activeBasis { subtractProjection(&v, onto: b) }
            }
            let norm = l2NormDouble(v)
            if norm > 1e-6 {
                let inv = 1.0 / norm
                for col in 0 ..< cols { v[col] *= inv }
                return v
            }
        }
        return fallbackUnit(cols: cols, eHat: eHat)
    }

    static func fallbackUnit(cols: Int, eHat: [Double]) -> [Double] {
        var bestAxis = 0
        var minAbs = Double.greatestFiniteMagnitude
        for col in 0 ..< cols where abs(eHat[col]) < minAbs {
            minAbs = abs(eHat[col])
            bestAxis = col
        }
        var v = [Double](repeating: 0, count: cols)
        v[bestAxis] = 1.0
        subtractProjection(&v, onto: eHat)
        let norm = l2NormDouble(v)
        if norm > 0 {
            let inv = 1.0 / norm
            for col in 0 ..< cols { v[col] *= inv }
        }
        return v
    }

    static func effectiveEpsilon(base: Double, eHat: [Double], healedUnits: [[Double]]) -> Double {
        var maxCos = 0.0
        for unit in healedUnits {
            let c = dotDouble(eHat, unit)
            if c > maxCos { maxCos = c }
        }
        let cap = VocabHealOptions.defaultMaxPairwiseCos
        guard maxCos > 0, (1.0 - base * base).squareRoot() * maxCos > cap else { return base }
        let ratio = min(1.0, max(0.0, cap / maxCos))
        let needed = (1.0 - ratio * ratio).squareRoot()
        return max(base, min(0.99, needed))
    }

    static func appendBasis(_ vector: [Double], basis: inout [[Double]]) {
        var v = vector
        for _ in 0 ..< 2 {
            for b in basis { subtractProjection(&v, onto: b) }
        }
        let norm = l2NormDouble(v)
        guard norm > 1e-9 else { return }
        let inv = 1.0 / norm
        for col in 0 ..< v.count { v[col] *= inv }
        basis.append(v)
    }

    static func subtractProjection(_ v: inout [Double], onto unit: [Double]) {
        let proj = dotDouble(v, unit)
        for col in 0 ..< v.count { v[col] -= proj * unit[col] }
    }

    static func dotDouble(_ a: [Double], _ b: [Double]) -> Double {
        var acc = 0.0
        for col in 0 ..< a.count { acc += a[col] * b[col] }
        return acc
    }

    static func l2NormDouble(_ v: [Double]) -> Double {
        var acc = 0.0
        for x in v { acc += x * x }
        return acc.squareRoot()
    }

    static func l2NormFloat(_ v: [Float]) -> Double {
        var acc = 0.0
        for x in v {
            let d = Double(x)
            acc += d * d
        }
        return acc.squareRoot()
    }
}
