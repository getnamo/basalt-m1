import BasaltCore
import BasaltDKECore
import Foundation
import MLX
import MLXLMCommon

public struct SelfRewriteSubspaceProtection: Sendable, Equatable {
    public let defaultNullspace: CognitiveNullspace?
    public let perModuleNullspaces: [String: CognitiveNullspace]
    public let minRetainedEnergyRatio: Float

    public init(
        defaultNullspace: CognitiveNullspace? = nil,
        perModuleNullspaces: [String: CognitiveNullspace] = [:],
        minRetainedEnergyRatio: Float = 1e-6
    ) {
        self.defaultNullspace = defaultNullspace
        self.perModuleNullspaces = perModuleNullspaces
        self.minRetainedEnergyRatio = max(1e-12, minRetainedEnergyRatio)
    }

    public func nullspace(for modulePath: String, expectedDimension: Int) throws -> CognitiveNullspace? {
        if let specific = perModuleNullspaces[modulePath] {
            guard specific.dimension == expectedDimension else {
                throw EditValidationError.shapeMismatch(
                    target: modulePath,
                    expected: "[\(specific.dimension)]",
                    actual: "[\(expectedDimension)]"
                )
            }
            return specific
        }
        if let fallback = defaultNullspace, fallback.dimension == expectedDimension {
            return fallback
        }
        return nil
    }

    public static func fromAnchors(
        _ anchors: [[Float]],
        maxRank: Int? = nil,
        tolerance: Float = 1e-5,
        modulePaths: [String] = [],
        minRetainedEnergyRatio: Float = 1e-6
    ) throws(BasaltError) -> SelfRewriteSubspaceProtection {
        let nullspace = try CognitiveNullspace.from(anchors: anchors, maxRank: maxRank, tolerance: tolerance)
        if modulePaths.isEmpty {
            return SelfRewriteSubspaceProtection(
                defaultNullspace: nullspace,
                minRetainedEnergyRatio: minRetainedEnergyRatio
            )
        }
        let perModule = Dictionary(uniqueKeysWithValues: modulePaths.map { ($0, nullspace) })
        return SelfRewriteSubspaceProtection(
            perModuleNullspaces: perModule,
            minRetainedEnergyRatio: minRetainedEnergyRatio
        )
    }

    public static func fromDKECalib(
        _ artifact: DKECalibArtifact,
        maxRank: Int? = nil,
        modulePaths: [String] = [],
        minRetainedEnergyRatio: Float = 1e-6
    ) throws(BasaltError) -> SelfRewriteSubspaceProtection {
        if let maxRank, maxRank <= 0 {
            throw .invalidRequestStructure(details: "DKE subspace maxRank must be positive")
        }
        let cap = min(maxRank ?? artifact.projectedDim, artifact.projectedDim, artifact.hiddenDim)
        guard cap > 0 else {
            throw .invalidRequestStructure(details: "DKE calibration artifact has empty projection rank")
        }
        let dim = artifact.hiddenDim
        var unitRows: [[Float]] = []
        unitRows.reserveCapacity(cap)
        for row in 0 ..< cap {
            let slice = Array(artifact.wWhit[(row * dim) ..< ((row + 1) * dim)])
            var sumSq = 0.0
            for value in slice {
                let d = Double(value)
                sumSq += d * d
            }
            guard sumSq.isFinite, sumSq > 1e-24 else { continue }
            let invNorm = Float(1.0 / sumSq.squareRoot())
            unitRows.append(slice.map { $0 * invNorm })
        }
        guard !unitRows.isEmpty else {
            throw .invalidRequestStructure(details: "DKE calibration wWhit rows have zero norm")
        }
        let nullspace = try CognitiveNullspace(dimension: dim, basis: unitRows)
        if modulePaths.isEmpty {
            return SelfRewriteSubspaceProtection(
                defaultNullspace: nullspace,
                minRetainedEnergyRatio: minRetainedEnergyRatio
            )
        }
        let perModule = Dictionary(uniqueKeysWithValues: modulePaths.map { ($0, nullspace) })
        return SelfRewriteSubspaceProtection(
            perModuleNullspaces: perModule,
            minRetainedEnergyRatio: minRetainedEnergyRatio
        )
    }

    public static func fromDKECalibURL(
        _ url: URL,
        maxRank: Int? = nil,
        modulePaths: [String] = [],
        minRetainedEnergyRatio: Float = 1e-6
    ) throws -> SelfRewriteSubspaceProtection {
        let data = try Data(contentsOf: url)
        let artifact = try DKECalibFormat.decode(from: data)
        return try fromDKECalib(
            artifact,
            maxRank: maxRank,
            modulePaths: modulePaths,
            minRetainedEnergyRatio: minRetainedEnergyRatio
        )
    }
}

public enum SelfRewriteSubspaceBridge {
    public static func orthogonalizedUnitVector(
        _ vector: [Float],
        against nullspace: CognitiveNullspace,
        minRetainedEnergyRatio: Float = 1e-6,
        target: String = "rank1_damp"
    ) throws -> [Float] {
        guard vector.count == nullspace.dimension else {
            throw EditValidationError.shapeMismatch(
                target: target,
                expected: "[\(nullspace.dimension)]",
                actual: "[\(vector.count)]"
            )
        }
        let normalized = try normalizeFinite(vector, target: target)
        let projected = try nullspace.project(normalized)
        var retainedSq = 0.0
        for value in projected {
            let d = Double(value)
            retainedSq += d * d
        }
        let minRatio = Double(max(1e-12, minRetainedEnergyRatio))
        guard retainedSq.isFinite, retainedSq > minRatio else {
            throw WeightCopyError.invalidOperation(
                "rank1_damp vector for '\(target)' collapses into protected subspace (retainedEnergy=\(retainedSq) <= \(minRatio))"
            )
        }
        let invNorm = Float(1.0 / retainedSq.squareRoot())
        return projected.map { $0 * invNorm }
    }

    static func prepareRank1DampUnitVector(
        flatU: MLXArray,
        outputs: Int,
        modulePath: String,
        context: EditOpExecutor.ExecutionContext
    ) throws -> MLXArray {
        let f32 = flatU.asType(.float32)
        eval(f32)
        let values = f32.asArray(Float.self)
        guard let protection = context.subspaceProtection,
              let nullspace = try protection.nullspace(for: modulePath, expectedDimension: outputs)
        else {
            let unit = try normalizeFinite(values, target: modulePath)
            return MLXArray(unit, [outputs]).asType(flatU.dtype)
        }
        let orthogonalUnit = try orthogonalizedUnitVector(
            values,
            against: nullspace,
            minRetainedEnergyRatio: protection.minRetainedEnergyRatio,
            target: modulePath
        )
        return MLXArray(orthogonalUnit, [outputs]).asType(flatU.dtype)
    }

    public static func protectOperands(
        tensors: [String: MLXArray],
        for program: EditProgram,
        using protection: SelfRewriteSubspaceProtection?
    ) throws -> [String: MLXArray] {
        guard let protection else { return tensors }
        var resolvedPerKey: [String: CognitiveNullspace] = [:]
        var ambiguousKeys: Set<String> = []
        for op in program.ops {
            guard case .rank1Damp(let modulePath, let vectorKey, _) = op,
                  let tensor = tensors[vectorKey]
            else {
                continue
            }
            let dim = tensor.size
            if let nullspace = try protection.nullspace(for: modulePath, expectedDimension: dim) {
                if let existing = resolvedPerKey[vectorKey], existing != nullspace {
                    ambiguousKeys.insert(vectorKey)
                } else {
                    resolvedPerKey[vectorKey] = nullspace
                }
            }
        }
        var updated = tensors
        for (key, nullspace) in resolvedPerKey where !ambiguousKeys.contains(key) {
            guard let original = tensors[key] else { continue }
            let f32 = original.flattened().asType(.float32)
            eval(f32)
            let unit = try orthogonalizedUnitVector(
                f32.asArray(Float.self),
                against: nullspace,
                minRetainedEnergyRatio: protection.minRetainedEnergyRatio,
                target: key
            )
            updated[key] = MLXArray(unit, original.shape).asType(original.dtype)
        }
        return updated
    }

    private static func normalizeFinite(_ vector: [Float], target: String) throws -> [Float] {
        var normSq = 0.0
        for value in vector {
            guard value.isFinite else {
                throw EditValidationError.nonFiniteValue(target: target, detail: "rank1Damp vector contains non-finite element")
            }
            let d = Double(value)
            normSq += d * d
        }
        let norm = normSq.squareRoot()
        guard norm.isFinite, norm > 0 else {
            throw EditValidationError.nonFiniteValue(target: target, detail: "rank1Damp u has norm \(norm)")
        }
        let invNorm = Float(1.0 / norm)
        return vector.map { $0 * invNorm }
    }
}

public struct SelfRewriteLocalityCheckResult: Sendable, Codable, Equatable {
    public let name: String
    public let passed: Bool
    public let value: Float
    public let limit: Float
    public let satisfaction: Double?
    public let detail: String

    public init(
        name: String,
        passed: Bool,
        value: Float,
        limit: Float,
        satisfaction: Double? = nil,
        detail: String = ""
    ) {
        self.name = name
        self.passed = passed
        self.value = value
        self.limit = limit
        self.satisfaction = satisfaction
        self.detail = detail
    }

    public var gateCheck: GateCheck {
        GateCheck(name: name, passed: passed, value: value, limit: limit, satisfaction: satisfaction)
    }
}

public protocol SelfRewriteLocalityGate: Sendable {
    func evaluateLocality(
        baseline: any LanguageModel,
        edited: any LanguageModel,
        encode: @Sendable (String) -> [Int]
    ) throws -> SelfRewriteLocalityCheckResult
}

public struct ClosureSelfRewriteLocalityGate: SelfRewriteLocalityGate {
    public typealias Evaluator = @Sendable (
        any LanguageModel,
        any LanguageModel,
        @Sendable (String) -> [Int]
    ) throws -> SelfRewriteLocalityCheckResult

    private let evaluator: Evaluator

    public init(_ evaluator: @escaping Evaluator) {
        self.evaluator = evaluator
    }

    public func evaluateLocality(
        baseline: any LanguageModel,
        edited: any LanguageModel,
        encode: @Sendable (String) -> [Int]
    ) throws -> SelfRewriteLocalityCheckResult {
        try evaluator(baseline, edited, encode)
    }
}

public struct FactEditLocalityGate: SelfRewriteLocalityGate {
    public let rules: [FactEditRule]
    public let calibArtifact: DKECalibArtifact
    public let scoreShiftLimit: Float
    public let maxFalseTriggerRate: Float
    public let minPositiveRetentionRate: Float
    public let checkName: String

    public init(
        rules: [FactEditRule],
        calibArtifact: DKECalibArtifact,
        scoreShiftLimit: Float = 0.25,
        maxFalseTriggerRate: Float = 0.0,
        minPositiveRetentionRate: Float = 1.0,
        checkName: String = "dke_locality"
    ) {
        self.rules = rules
        self.calibArtifact = calibArtifact
        self.scoreShiftLimit = max(1e-5, scoreShiftLimit)
        self.maxFalseTriggerRate = max(0, maxFalseTriggerRate)
        self.minPositiveRetentionRate = min(1, max(0, minPositiveRetentionRate))
        self.checkName = checkName
    }

    public func evaluateLocality(
        baseline: any LanguageModel,
        edited: any LanguageModel,
        encode: @Sendable (String) -> [Int]
    ) throws -> SelfRewriteLocalityCheckResult {
        let activeRules = rules.filter { !$0.tombstone }
        guard !activeRules.isEmpty else {
            return SelfRewriteLocalityCheckResult(
                name: checkName,
                passed: true,
                value: 0,
                limit: scoreShiftLimit,
                satisfaction: 1.0,
                detail: "no active fact rules"
            )
        }
        let transform = WhiteningCalibrator.transform(for: calibArtifact)
        var maxDrift: Float = 0
        var totalPos = 0
        var retainedPos = 0
        var totalNeg = 0
        var driftedNeg = 0

        for rule in activeRules {
            let stats = try evaluateRule(rule, baseline: baseline, edited: edited, transform: transform, encode: encode)
            maxDrift = max(maxDrift, stats.maxDrift)
            totalPos += stats.totalPos
            retainedPos += stats.retainedPos
            totalNeg += stats.totalNeg
            driftedNeg += stats.driftedNeg
        }

        let retentionRate = totalPos > 0 ? Float(retainedPos) / Float(totalPos) : 1.0
        let falseTriggerRate = totalNeg > 0 ? Float(driftedNeg) / Float(totalNeg) : 0.0
        let passed = maxDrift <= scoreShiftLimit
            && retentionRate >= minPositiveRetentionRate
            && falseTriggerRate <= maxFalseTriggerRate
        let satisfaction = passed
            ? max(0.0, 1.0 - Double(maxDrift / scoreShiftLimit) * 0.5)
            : max(0.0, min(0.49, 0.5 * Double(scoreShiftLimit / max(maxDrift, 1e-6))))
        let detail = String(
            format: "maxDrift=%.5f limit=%.5f retention=%.2f falseTrigger=%.2f",
            maxDrift,
            scoreShiftLimit,
            retentionRate,
            falseTriggerRate
        )
        return SelfRewriteLocalityCheckResult(
            name: checkName,
            passed: passed,
            value: maxDrift,
            limit: scoreShiftLimit,
            satisfaction: satisfaction,
            detail: detail
        )
    }

    private func evaluateRule(
        _ rule: FactEditRule,
        baseline: any LanguageModel,
        edited: any LanguageModel,
        transform: WhiteningTransform,
        encode: @Sendable (String) -> [Int]
    ) throws -> (maxDrift: Float, totalPos: Int, retainedPos: Int, totalNeg: Int, driftedNeg: Int) {
        let basePos = try rule.calibrationPrompts.compactMap {
            try whitenedLastResidual(prompt: $0, model: baseline, transform: transform, encode: encode)
        }
        let editPos = try rule.calibrationPrompts.compactMap {
            try whitenedLastResidual(prompt: $0, model: edited, transform: transform, encode: encode)
        }
        let key = centroidDirection(of: basePos, dim: calibArtifact.projectedDim)
        var maxDrift: Float = 0
        var retained = 0
        for (baseVec, editVec) in zip(basePos, editPos) {
            let bScore = dotProduct(key, baseVec)
            let eScore = dotProduct(key, editVec)
            maxDrift = max(maxDrift, abs(eScore - bScore))
            if eScore >= bScore - scoreShiftLimit {
                retained += 1
            }
        }
        let baseNeg = try rule.hardNegativePrompts.compactMap {
            try whitenedLastResidual(prompt: $0, model: baseline, transform: transform, encode: encode)
        }
        let editNeg = try rule.hardNegativePrompts.compactMap {
            try whitenedLastResidual(prompt: $0, model: edited, transform: transform, encode: encode)
        }
        var driftedNeg = 0
        for (baseVec, editVec) in zip(baseNeg, editNeg) {
            let bScore = dotProduct(key, baseVec)
            let eScore = dotProduct(key, editVec)
            let drift = abs(eScore - bScore)
            maxDrift = max(maxDrift, drift)
            if drift > scoreShiftLimit {
                driftedNeg += 1
            }
        }
        return (maxDrift, min(basePos.count, editPos.count), retained, min(baseNeg.count, editNeg.count), driftedNeg)
    }

    private func whitenedLastResidual(
        prompt: String,
        model: any LanguageModel,
        transform: WhiteningTransform,
        encode: @Sendable (String) -> [Int]
    ) throws -> [Float]? {
        let tokens = encode(prompt).map(Int32.init)
        guard !tokens.isEmpty else { return nil }
        let captured = Gemma4SessionInspector.captureHiddenSequences(
            model: model,
            tokens: tokens,
            layers: [calibArtifact.layer]
        )
        guard let seq = captured[calibArtifact.layer], seq.dim(0) > 0 else {
            throw WeightCopyError.invalidOperation("FactEditLocalityGate failed capturing layer \(calibArtifact.layer)")
        }
        let lastRow = seq[seq.dim(0) - 1].asType(.float32)
        eval(lastRow)
        let vector = lastRow.asArray(Float.self)
        guard vector.count == calibArtifact.hiddenDim else {
            throw EditValidationError.shapeMismatch(
                target: "layer_\(calibArtifact.layer)",
                expected: "[\(calibArtifact.hiddenDim)]",
                actual: "[\(vector.count)]"
            )
        }
        return transform.projectAndNormalize(vector)
    }

    private func centroidDirection(of vectors: [[Float]], dim: Int) -> [Float] {
        guard !vectors.isEmpty, dim > 0 else {
            var unit = [Float](repeating: 0, count: max(1, dim))
            unit[0] = 1
            return unit
        }
        var sum = [Double](repeating: 0, count: dim)
        for vec in vectors where vec.count == dim {
            for i in 0 ..< dim {
                sum[i] += Double(vec[i])
            }
        }
        let normSq = sum.reduce(0.0) { $0 + $1 * $1 }
        guard normSq > 1e-24 else {
            return vectors[0]
        }
        let inv = Float(1.0 / normSq.squareRoot())
        return sum.map { Float($0) * inv }
    }

    private func dotProduct(_ a: [Float], _ b: [Float]) -> Float {
        var acc = 0.0
        for (x, y) in zip(a, b) {
            acc += Double(x) * Double(y)
        }
        return Float(acc)
    }
}
