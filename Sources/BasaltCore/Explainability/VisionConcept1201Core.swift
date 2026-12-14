import Foundation

public enum VisionConceptHeadKind: String, Sendable, Codable, Equatable, CaseIterable {
    case cbm, protopnet, pipnet, craft, qpm, chiqpm, sop
}

public enum VisionConceptLimits {
    public static let gridAxisRange = 1 ... 14
    public static let maxGridCells = 64
    public static let prototypeRange = 1 ... 128
    public static let groupRange = 1 ... 32
    public static let nmfIterRange = 1 ... 256
    public static let curveStepsRange = 0 ... 32
    public static let maxConcepts = 128
    public static let maxClasses = 64
}

public struct VisionConceptRequest: Sendable, Codable, Equatable {
    public var image: ImageInput
    public var head: VisionConceptHeadKind
    public var concepts: [String]
    public var classLabels: [String]
    public var interventions: [Int: Double]
    public var gridRows: Int = 4, gridCols: Int = 4
    public var numPrototypes: Int = 8, numGroups: Int = 4
    public var sparsityK: Int = 4, nmfIterations: Int = 32
    public var curveSteps: Int = 8, seed: UInt64 = 0

    public init(image: ImageInput, head: VisionConceptHeadKind = .sop, concepts: [String] = [], classLabels: [String] = [], interventions: [Int: Double] = [:]) {
        self.image = image
        self.head = head
        self.concepts = concepts
        self.classLabels = classLabels
        self.interventions = interventions
    }

    public func validate() throws(BasaltError) {
        guard !image.data.isEmpty, image.data.count <= ImageInput.maxBytes else {
            throw .invalidRequestStructure(details: "vision_concepts: image data must be 1...\(ImageInput.maxBytes) bytes")
        }
        guard VisionConceptLimits.gridAxisRange.contains(gridRows),
              VisionConceptLimits.gridAxisRange.contains(gridCols),
              gridRows * gridCols <= VisionConceptLimits.maxGridCells else {
            throw .invalidRequestStructure(details: "vision_concepts: grid must have axes in 1...14 and <= \(VisionConceptLimits.maxGridCells) cells")
        }
        guard VisionConceptLimits.prototypeRange.contains(numPrototypes),
              VisionConceptLimits.groupRange.contains(numGroups),
              VisionConceptLimits.nmfIterRange.contains(nmfIterations),
              VisionConceptLimits.curveStepsRange.contains(curveSteps) else {
            throw .invalidRequestStructure(details: "vision_concepts: prototype, group, iteration, or curve step count out of bounds")
        }
        guard sparsityK >= 1, sparsityK <= numPrototypes else {
            throw .invalidRequestStructure(details: "vision_concepts: sparsityK (\(sparsityK)) must be in 1...\(numPrototypes)")
        }
        guard concepts.count <= VisionConceptLimits.maxConcepts, classLabels.count <= VisionConceptLimits.maxClasses else {
            throw .invalidRequestStructure(details: "vision_concepts: concepts or classLabels exceeds limit")
        }
        for (idx, value) in interventions where idx < 0 || !value.isFinite {
            throw .invalidRequestStructure(details: "vision_concepts: invalid intervention entry \(idx)=\(value)")
        }
    }
}

public struct VisionConceptContribution: Sendable, Codable, Equatable {
    public let index: Int, label: String
    public let score: Double, weight: Double, contribution: Double
    public let dominantPatchIndex: Int?

    public init(index: Int, label: String, score: Double, weight: Double, contribution: Double, dominantPatchIndex: Int? = nil) {
        self.index = index; self.label = label; self.score = score
        self.weight = weight; self.contribution = contribution; self.dominantPatchIndex = dominantPatchIndex
    }
}

public struct VisionConceptReport: Sendable, Codable, Equatable {
    public var modelId: String, head: VisionConceptHeadKind
    public var gridRows: Int, gridCols: Int
    public var logits: [Double]
    public var predictedClass: Int
    public var predictedLabel: String?
    public var bias: Double = 0.0
    public var conceptScores: [Double] = []
    public var patchHeatmap: [[Double]] = []
    public var topContributions: [VisionConceptContribution] = []
    public var additivityError: Double = 0.0
    public var reconstructionErrors: [Double]?
    public var orthogonalityError: Double?
    public var interventionDelta: [Double]?
    public var deletionCurve: [CrossModalCurvePoint] = []
    public var deletionAUC: Double?

    public init(modelId: String, head: VisionConceptHeadKind, gridRows: Int, gridCols: Int, logits: [Double], predictedClass: Int) {
        self.modelId = modelId; self.head = head; self.gridRows = gridRows
        self.gridCols = gridCols; self.logits = logits; self.predictedClass = predictedClass
    }
}

public protocol VisionConceptAttributing: Sendable {
    func explainVisionConcepts(
        _ request: VisionConceptRequest,
        yieldingTo gate: GenerationGate?
    ) async throws(BasaltError) -> VisionConceptReport
}

public enum VisionConceptLinearMath {
    public static func dot(_ a: [Double], _ b: [Double]) -> Double {
        var acc = 0.0
        for i in 0 ..< min(a.count, b.count) { acc += a[i] * b[i] }
        return acc
    }

    public static func squaredL2(_ a: [Double], _ b: [Double]) -> Double {
        var acc = 0.0
        for i in 0 ..< min(a.count, b.count) {
            let d = a[i] - b[i]
            acc += d * d
        }
        return acc
    }

    public static func softmax(_ values: [Double], temperature: Double = 1.0) -> [Double] {
        guard !values.isEmpty else { return [] }
        let maxVal = values.max() ?? 0.0
        var exps = values.map { exp(($0 - maxVal) * temperature) }
        let sum = exps.reduce(0.0, +)
        if sum > 0 { for i in exps.indices { exps[i] /= sum } }
        return exps
    }

    public static func topK(_ values: [Double], k: Int) -> [Double] {
        guard k < values.count, k > 0 else { return values }
        let keep = Set(values.indices.sorted { abs(values[$0]) > abs(values[$1]) }.prefix(k))
        return values.indices.map { keep.contains($0) ? values[$0] : 0.0 }
    }

    public static func validateMatrix(_ rows: [[Double]], cols: Int, name: String) throws(BasaltError) {
        guard !rows.isEmpty, cols > 0 else {
            throw .invalidRequestStructure(details: "vision_concepts: \(name) must be non-empty")
        }
        for row in rows where row.count != cols || !row.allSatisfy(\.isFinite) {
            throw .invalidRequestStructure(details: "vision_concepts: \(name) row width mismatch or non-finite value")
        }
    }

    public static func validatePatchHead(patches: [[Double]], prototypes: [[Double]], classWeights: [[Double]]) throws(BasaltError) {
        guard let dim = patches.first?.count else {
            throw .invalidRequestStructure(details: "vision_concepts: patches must be non-empty")
        }
        try validateMatrix(patches, cols: dim, name: "patches")
        try validateMatrix(prototypes, cols: dim, name: "prototypes")
        try validateMatrix(classWeights, cols: prototypes.count, name: "classWeights")
    }

    public static func linearLogits(features: [Double], weights: [[Double]], bias: [Double]) -> (logits: [Double], additivityError: Double) {
        var logits: [Double] = []
        logits.reserveCapacity(weights.count)
        var maxErr = 0.0
        for k in weights.indices {
            let b = k < bias.count ? bias[k] : 0.0
            let sum = dot(weights[k], features) + b
            logits.append(sum)
            var check = b
            for j in features.indices { check += weights[k][j] * features[j] }
            maxErr = max(maxErr, abs(sum - check))
        }
        return (logits, maxErr)
    }

    public static func patchAttribution(
        patchCount: Int,
        scores: [Double],
        bestPatchIndices: [Int],
        classWeights: [Double]
    ) -> [Double] {
        var out = [Double](repeating: 0.0, count: patchCount)
        for m in scores.indices where bestPatchIndices[m] < patchCount {
            out[bestPatchIndices[m]] += classWeights[m] * scores[m]
        }
        return out
    }
}

public struct ConceptBottleneckPredictor: Sendable, Equatable {
    public struct Prediction: Sendable, Equatable {
        public let concepts: [Double]
        public let logits: [Double]
        public let additivityError: Double
    }

    public let conceptWeights: [[Double]]
    public let conceptBias: [Double]
    public let classWeights: [[Double]]
    public let classBias: [Double]
    public let rectified: Bool

    public init(conceptWeights: [[Double]], conceptBias: [Double] = [], classWeights: [[Double]], classBias: [Double] = [], rectified: Bool = false) {
        self.conceptWeights = conceptWeights
        self.conceptBias = conceptBias
        self.classWeights = classWeights
        self.classBias = classBias
        self.rectified = rectified
    }

    public func predict(features: [Double], interventions: [Int: Double] = [:]) throws(BasaltError) -> Prediction {
        try VisionConceptLinearMath.validateMatrix(conceptWeights, cols: features.count, name: "conceptWeights")
        try VisionConceptLinearMath.validateMatrix(classWeights, cols: conceptWeights.count, name: "classWeights")
        var concepts = conceptWeights.indices.map { j in
            let raw = VisionConceptLinearMath.dot(conceptWeights[j], features) + (j < conceptBias.count ? conceptBias[j] : 0.0)
            return rectified ? max(0.0, raw) : raw
        }
        for (idx, val) in interventions {
            guard idx >= 0, idx < concepts.count, val.isFinite else {
                throw .invalidRequestStructure(details: "vision_concepts: invalid CBM intervention index \(idx)")
            }
            concepts[idx] = val
        }
        let res = VisionConceptLinearMath.linearLogits(features: concepts, weights: classWeights, bias: classBias)
        return Prediction(concepts: concepts, logits: res.logits, additivityError: res.additivityError)
    }

    public func interventionDelta(
        features: [Double],
        interventions: [Int: Double]
    ) throws(BasaltError) -> (baseline: Prediction, intervened: Prediction, deltaLogits: [Double]) {
        let base = try predict(features: features)
        let after = try predict(features: features, interventions: interventions)
        return (base, after, zip(after.logits, base.logits).map(-))
    }
}

public struct ProtoPNetScorer: Sendable, Equatable {
    public struct Output: Sendable, Equatable {
        public let prototypeScores: [Double], bestPatchIndices: [Int], patchScores: [Double], logits: [Double]
        public let additivityError: Double
    }

    public let prototypes: [[Double]]
    public let classWeights: [[Double]]
    public let classBias: [Double]
    public let epsilon: Double

    public init(prototypes: [[Double]], classWeights: [[Double]], classBias: [Double] = [], epsilon: Double = 1e-6) {
        self.prototypes = prototypes
        self.classWeights = classWeights
        self.classBias = classBias
        self.epsilon = epsilon
    }

    public func score(patches: [[Double]]) throws(BasaltError) -> Output {
        try VisionConceptLinearMath.validatePatchHead(patches: patches, prototypes: prototypes, classWeights: classWeights)
        guard epsilon > 0, epsilon < 1.0 else {
            throw .invalidRequestStructure(details: "vision_concepts: ProtoPNet epsilon must be in (0, 1)")
        }
        var scores = [Double](repeating: 0.0, count: prototypes.count)
        var bestIdx = [Int](repeating: 0, count: prototypes.count)
        for m in prototypes.indices {
            var bestScore = -Double.infinity
            for n in patches.indices {
                let d2 = VisionConceptLinearMath.squaredL2(patches[n], prototypes[m])
                let s = log((d2 + 1.0) / (d2 + epsilon))
                if s > bestScore { bestScore = s; bestIdx[m] = n }
            }
            scores[m] = max(0.0, bestScore)
        }
        let res = VisionConceptLinearMath.linearLogits(features: scores, weights: classWeights, bias: classBias)
        let topClass = res.logits.indices.max { res.logits[$0] < res.logits[$1] } ?? 0
        let patchAttr = VisionConceptLinearMath.patchAttribution(
            patchCount: patches.count, scores: scores, bestPatchIndices: bestIdx, classWeights: classWeights[topClass]
        )
        return Output(prototypeScores: scores, bestPatchIndices: bestIdx, patchScores: patchAttr, logits: res.logits, additivityError: res.additivityError)
    }
}

public struct PIPNetScorer: Sendable, Equatable {
    public struct Output: Sendable, Equatable {
        public let prototypePresence: [Double], bestPatchIndices: [Int], patchScores: [Double], logits: [Double]
        public let additivityError: Double
    }

    public let prototypes: [[Double]]
    public let classWeights: [[Double]]
    public let classBias: [Double]
    public let temperature: Double

    public init(prototypes: [[Double]], classWeights: [[Double]], classBias: [Double] = [], temperature: Double = 1.0) {
        self.prototypes = prototypes
        self.classWeights = classWeights.map { row in row.map { max(0.0, $0) } }
        self.classBias = classBias.map { max(0.0, $0) }
        self.temperature = temperature
    }

    public func score(patches: [[Double]]) throws(BasaltError) -> Output {
        try VisionConceptLinearMath.validatePatchHead(patches: patches, prototypes: prototypes, classWeights: classWeights)
        var presence = [Double](repeating: 0.0, count: prototypes.count)
        var bestIdx = [Int](repeating: 0, count: prototypes.count)
        for n in patches.indices {
            let probs = VisionConceptLinearMath.softmax(prototypes.map { VisionConceptLinearMath.dot(patches[n], $0) }, temperature: temperature)
            for m in prototypes.indices where probs[m] > presence[m] {
                presence[m] = probs[m]
                bestIdx[m] = n
            }
        }
        let res = VisionConceptLinearMath.linearLogits(features: presence, weights: classWeights, bias: classBias)
        let topClass = res.logits.indices.max { res.logits[$0] < res.logits[$1] } ?? 0
        let patchAttr = VisionConceptLinearMath.patchAttribution(
            patchCount: patches.count, scores: presence, bestPatchIndices: bestIdx, classWeights: classWeights[topClass]
        )
        return Output(prototypePresence: presence, bestPatchIndices: bestIdx, patchScores: patchAttr, logits: res.logits, additivityError: res.additivityError)
    }
}

public struct CRAFTNMFDecomposition: Sendable, Equatable {
    public struct Factorized: Sendable, Equatable {
        public let patchConcepts: [[Double]]
        public let conceptBasis: [[Double]]
        public let reconstructionErrors: [Double]
    }

    public let iterations: Int
    public let epsilon: Double
    public let seed: UInt64

    public init(iterations: Int = 32, epsilon: Double = 1e-12, seed: UInt64 = 0) {
        self.iterations = iterations
        self.epsilon = epsilon
        self.seed = seed
    }

    public func factorize(activations raw: [[Double]], rank: Int) throws(BasaltError) -> Factorized {
        guard let cols = raw.first?.count, rank > 0 else {
            throw .invalidRequestStructure(details: "vision_concepts: CRAFT activations and rank must be positive")
        }
        try VisionConceptLinearMath.validateMatrix(raw, cols: cols, name: "activations")
        let a = raw.map { row in row.map { max(0.0, $0) } }
        var rng = SplitMix64Generator(seed: seed)
        var w = (0 ..< a.count).map { _ in (0 ..< rank).map { _ in 0.1 + 0.9 * rng.nextUnitDouble() } }
        var h = (0 ..< rank).map { _ in (0 ..< cols).map { _ in 0.1 + 0.9 * rng.nextUnitDouble() } }
        var errors: [Double] = [Self.frobeniusError(a: a, w: w, h: h)]
        for _ in 0 ..< iterations {
            h = updateH(a: a, w: w, h: h)
            w = updateW(a: a, w: w, h: h)
            errors.append(Self.frobeniusError(a: a, w: w, h: h))
        }
        return Factorized(patchConcepts: w, conceptBasis: h, reconstructionErrors: errors)
    }

    public func project(activations raw: [[Double]], basis h: [[Double]]) throws(BasaltError) -> [[Double]] {
        guard let cols = raw.first?.count, !h.isEmpty else {
            throw .invalidRequestStructure(details: "vision_concepts: CRAFT projection requires non-empty inputs")
        }
        try VisionConceptLinearMath.validateMatrix(raw, cols: cols, name: "activations")
        try VisionConceptLinearMath.validateMatrix(h, cols: cols, name: "conceptBasis")
        let a = raw.map { row in row.map { max(0.0, $0) } }
        var w = (0 ..< a.count).map { _ in [Double](repeating: 1.0 / Double(h.count), count: h.count) }
        for _ in 0 ..< iterations { w = updateW(a: a, w: w, h: h) }
        return w
    }

    private func updateH(a: [[Double]], w: [[Double]], h: [[Double]]) -> [[Double]] {
        let rank = h.count, cols = h[0].count, rows = a.count
        let wtA = (0 ..< rank).map { r in (0 ..< cols).map { c in (0 ..< rows).reduce(0.0) { $0 + w[$1][r] * a[$1][c] } } }
        let wtW = (0 ..< rank).map { i in (0 ..< rank).map { j in (0 ..< rows).reduce(0.0) { $0 + w[$1][i] * w[$1][j] } } }
        return (0 ..< rank).map { r in
            (0 ..< cols).map { c in
                let denom = (0 ..< rank).reduce(0.0) { $0 + wtW[r][$1] * h[$1][c] } + epsilon
                return max(0.0, h[r][c] * (wtA[r][c] / denom))
            }
        }
    }

    private func updateW(a: [[Double]], w: [[Double]], h: [[Double]]) -> [[Double]] {
        let rank = h.count, rows = a.count
        let aHt = (0 ..< rows).map { i in (0 ..< rank).map { r in VisionConceptLinearMath.dot(a[i], h[r]) } }
        let hHt = (0 ..< rank).map { i in (0 ..< rank).map { j in VisionConceptLinearMath.dot(h[i], h[j]) } }
        return (0 ..< rows).map { i in
            (0 ..< rank).map { r in
                let denom = (0 ..< rank).reduce(0.0) { $0 + w[i][$1] * hHt[$1][r] } + epsilon
                return max(0.0, w[i][r] * (aHt[i][r] / denom))
            }
        }
    }

    private static func frobeniusError(a: [[Double]], w: [[Double]], h: [[Double]]) -> Double {
        var sq = 0.0
        for i in a.indices {
            for c in a[i].indices {
                let pred = h.indices.reduce(0.0) { $0 + w[i][$1] * h[$1][c] }
                let diff = a[i][c] - pred
                sq += diff * diff
            }
        }
        return sqrt(sq)
    }
}

public struct QPMScorer: Sendable, Equatable {
    public struct Hierarchy: Sendable, Equatable {
        public let groups: [[Int]]
        public let weights: [[Double]]

        public init(groups: [[Int]] = [], weights: [[Double]] = []) {
            self.groups = groups
            self.weights = weights
        }
    }

    public struct Output: Sendable, Equatable {
        public let conceptActivations: [Double], quadraticScores: [Double], groupScores: [Double]
        public let logits: [Double], patchScores: [Double]
        public let orthogonalityError: Double, additivityError: Double
    }

    public let basis: [[Double]]
    public let linearWeights: [[Double]]
    public let quadraticWeights: [[Double]]
    public let classBias: [Double]
    public let hierarchy: Hierarchy
    public let sparsityK: Int

    public init(
        basis: [[Double]], linearWeights: [[Double]], quadraticWeights: [[Double]],
        classBias: [Double] = [], hierarchy: Hierarchy = Hierarchy(), sparsityK: Int = 4
    ) {
        self.basis = basis
        self.linearWeights = linearWeights
        self.quadraticWeights = quadraticWeights
        self.classBias = classBias
        self.hierarchy = hierarchy
        self.sparsityK = sparsityK
    }

    public static func orthonormalize(_ vectors: [[Double]], eps: Double = 1e-12) throws(BasaltError) -> [[Double]] {
        guard let dim = vectors.first?.count else {
            throw .invalidRequestStructure(details: "vision_concepts: QPM basis cannot be empty")
        }
        try VisionConceptLinearMath.validateMatrix(vectors, cols: dim, name: "QPM basis")
        guard vectors.count <= dim else {
            throw .invalidRequestStructure(details: "vision_concepts: QPM basis count (\(vectors.count)) exceeds dimension (\(dim))")
        }
        var basis: [[Double]] = []
        basis.reserveCapacity(vectors.count)
        for v in vectors {
            var u = v
            for q in basis {
                let proj = VisionConceptLinearMath.dot(u, q)
                for d in 0 ..< dim { u[d] -= proj * q[d] }
            }
            let norm = sqrt(VisionConceptLinearMath.dot(u, u))
            guard norm > eps else {
                throw .invalidRequestStructure(details: "vision_concepts: QPM basis vectors are linearly dependent")
            }
            basis.append(u.map { $0 / norm })
        }
        return basis
    }

    public static func orthogonalityError(_ basis: [[Double]]) -> Double {
        var maxErr = 0.0
        for i in basis.indices {
            for j in basis.indices {
                maxErr = max(maxErr, abs(VisionConceptLinearMath.dot(basis[i], basis[j]) - (i == j ? 1.0 : 0.0)))
            }
        }
        return maxErr
    }

    public func score(patches: [[Double]]) throws(BasaltError) -> Output {
        try VisionConceptLinearMath.validatePatchHead(patches: patches, prototypes: basis, classWeights: linearWeights)
        try VisionConceptLinearMath.validateMatrix(quadraticWeights, cols: basis.count, name: "quadraticWeights")
        let pooled = (0 ..< patches[0].count).map { d in patches.reduce(0.0) { $0 + $1[d] } / Double(patches.count) }
        let z = VisionConceptLinearMath.topK(basis.map { max(0.0, VisionConceptLinearMath.dot($0, pooled)) }, k: sparsityK)
        let q = z.map { $0 * $0 }
        let gScores = hierarchy.groups.map { members in
            let s = members.reduce(0.0) { $0 + ($1 < z.count ? z[$1] : 0.0) }
            return s * s
        }
        let combined = computeLogits(z: z, q: q, gScores: gScores)
        let topClass = combined.logits.indices.max { combined.logits[$0] < combined.logits[$1] } ?? 0
        let patchAttr = patches.map { patch in
            basis.indices.reduce(0.0) { acc, m in
                let act = max(0.0, VisionConceptLinearMath.dot(basis[m], patch))
                return acc + (linearWeights[topClass][m] + quadraticWeights[topClass][m] * z[m]) * (z[m] > 0 ? act : 0.0)
            }
        }
        return Output(
            conceptActivations: z, quadraticScores: q, groupScores: gScores, logits: combined.logits,
            patchScores: patchAttr, orthogonalityError: Self.orthogonalityError(basis), additivityError: combined.err
        )
    }

    private func computeLogits(z: [Double], q: [Double], gScores: [Double]) -> (logits: [Double], err: Double) {
        var logits = [Double](repeating: 0.0, count: linearWeights.count)
        var maxErr = 0.0
        for k in linearWeights.indices {
            let b = k < classBias.count ? classBias[k] : 0.0
            let gw = hierarchy.weights
            let total = VisionConceptLinearMath.dot(linearWeights[k], z)
                + VisionConceptLinearMath.dot(quadraticWeights[k], q)
                + (k < gw.count ? VisionConceptLinearMath.dot(gw[k], gScores) : 0.0)
                + b
            var check = b
            for m in z.indices { check += linearWeights[k][m] * z[m] + quadraticWeights[k][m] * (z[m] * z[m]) }
            if k < gw.count { for g in gScores.indices { check += gw[k][g] * gScores[g] } }
            logits[k] = total
            maxErr = max(maxErr, abs(total - check))
        }
        return (logits, maxErr)
    }
}

public struct SumOfPartsAggregator: Sendable, Equatable {
    public struct Output: Sendable, Equatable {
        public let groupLatents: [[Double]], groupLogits: [[Double]], logits: [Double], patchScores: [Double]
        public let additivityError: Double
    }

    public let groupMasks: [[Double]]
    public let groupWeights: [Double]
    public let classWeights: [[Double]]
    public let classBias: [Double]

    public init(groupMasks: [[Double]], groupWeights: [Double], classWeights: [[Double]], classBias: [Double] = []) {
        self.groupMasks = groupMasks
        self.groupWeights = groupWeights
        self.classWeights = classWeights
        self.classBias = classBias
    }

    public func aggregate(patches: [[Double]]) throws(BasaltError) -> Output {
        guard let dim = patches.first?.count else {
            throw .invalidRequestStructure(details: "vision_concepts: patches must be non-empty")
        }
        try VisionConceptLinearMath.validateMatrix(patches, cols: dim, name: "patches")
        try VisionConceptLinearMath.validateMatrix(classWeights, cols: dim, name: "classWeights")
        try VisionConceptLinearMath.validateMatrix(groupMasks, cols: patches.count, name: "groupMasks")
        guard groupWeights.count == groupMasks.count, groupWeights.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "vision_concepts: groupWeights count must match groupMasks")
        }
        let normMasks = groupMasks.map { mask -> [Double] in
            let clamped = mask.map { max(0.0, $0) }
            let sum = clamped.reduce(0.0, +)
            return sum > 0 ? clamped.map { $0 / sum } : [Double](repeating: 1.0 / Double(patches.count), count: patches.count)
        }
        let latents = normMasks.map { w in (0 ..< dim).map { d in patches.indices.reduce(0.0) { $0 + w[$1] * patches[$1][d] } } }
        let gLogits = classWeights.map { cw in latents.map { VisionConceptLinearMath.dot(cw, $0) } }
        var logits = [Double](repeating: 0.0, count: classWeights.count)
        var maxErr = 0.0
        for k in classWeights.indices {
            let b = k < classBias.count ? classBias[k] : 0.0
            let sum = VisionConceptLinearMath.dot(groupWeights, gLogits[k]) + b
            logits[k] = sum
            maxErr = max(maxErr, abs(sum - (zip(groupWeights, gLogits[k]).reduce(0.0) { $0 + $1.0 * $1.1 } + b)))
        }
        let topClass = logits.indices.max { logits[$0] < logits[$1] } ?? 0
        let patchAttr = patches.indices.map { n in
            normMasks.indices.reduce(0.0) { $0 + groupWeights[$1] * gLogits[topClass][$1] * normMasks[$1][n] }
        }
        return Output(groupLatents: latents, groupLogits: gLogits, logits: logits, patchScores: patchAttr, additivityError: maxErr)
    }

    public static func deletionCurve(
        patchScores: [Double],
        steps: Int,
        evaluateMask: ([Bool]) throws(BasaltError) -> Double
    ) throws(BasaltError) -> (curve: [CrossModalCurvePoint], auc: Double?) {
        guard steps > 0, !patchScores.isEmpty else { return ([], nil) }
        let ordered = patchScores.indices.sorted { patchScores[$0] != patchScores[$1] ? patchScores[$0] > patchScores[$1] : $0 < $1 }
        let effectiveSteps = min(steps, patchScores.count)
        var curve: [CrossModalCurvePoint] = []
        curve.reserveCapacity(effectiveSteps + 1)
        for step in 0 ... effectiveSteps {
            let fraction = Double(step) / Double(effectiveSteps)
            let k = min(patchScores.count, max(0, Int((Double(patchScores.count) * fraction).rounded())))
            var mask = [Bool](repeating: true, count: patchScores.count)
            for i in 0 ..< k { mask[ordered[i]] = false }
            let score = try evaluateMask(mask)
            guard score.isFinite else { throw .nonFiniteLogits }
            curve.append(CrossModalCurvePoint(fraction: fraction, maskedPatches: k, score: score))
        }
        return (curve, try CrossModalBanzhafSolver.trapezoidalAUC(curve))
    }
}
