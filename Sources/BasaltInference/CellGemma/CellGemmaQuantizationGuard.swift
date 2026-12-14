import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct CellGemmaQuantizationPolicy: Sendable, Codable, Equatable {
    public static let defaultPolicy = CellGemmaQuantizationPolicy()

    public var targetSpec: String = CellGemmaProfile.recommendedTargetSpec
    public var bodyBits: Int = 4
    public var groupSize: Int = 64
    public var protectedBits: Int = 8
    public var minTargetBytes: Int64 = 3_500_000_000
    public var maxTargetBytes: Int64 = 4_500_000_000
    public var targetBudgetBytes: Int64 = 4_000_000_000
    public var geneRowSensitivityBoost: Double = 4.0
    public var minProtectedRowCosine: Double = 0.995
    public var maxAllowedGeneKL: Float = 0.05
    public var minTopKGeneRankOverlap: Double = 0.90
    public var minSpearmanRankCorrelation: Double = 0.95

    public init() {}

    public func validate() throws(BasaltError) {
        guard [2, 3, 4].contains(bodyBits), [4, 5, 6, 8].contains(protectedBits), protectedBits >= bodyBits else {
            throw .invalidRequestStructure(details: "CellGemma policy requires protectedBits (\(protectedBits)) >= bodyBits (\(bodyBits))")
        }
        guard [32, 64, 128].contains(groupSize) else {
            throw .invalidRequestStructure(details: "CellGemma policy groupSize must be 32, 64, or 128, got \(groupSize)")
        }
        guard minTargetBytes > 0, minTargetBytes <= targetBudgetBytes, targetBudgetBytes <= maxTargetBytes else {
            throw .invalidRequestStructure(details: "CellGemma policy byte budget window \(minTargetBytes)...\(maxTargetBytes) is invalid")
        }
        guard geneRowSensitivityBoost.isFinite, geneRowSensitivityBoost >= 1.0 else {
            throw .invalidRequestStructure(details: "CellGemma policy geneRowSensitivityBoost must be finite and >= 1.0")
        }
        guard minProtectedRowCosine.isFinite, (0.0 ... 1.0).contains(minProtectedRowCosine),
              maxAllowedGeneKL.isFinite, maxAllowedGeneKL >= 0,
              minTopKGeneRankOverlap.isFinite, (0.0 ... 1.0).contains(minTopKGeneRankOverlap),
              minSpearmanRankCorrelation.isFinite, (-1.0 ... 1.0).contains(minSpearmanRankCorrelation) else {
            throw .invalidRequestStructure(details: "CellGemma policy verification thresholds are out of range")
        }
    }

    package func macaqTargetMode() throws(BasaltError) -> MACaQTargetMode { try validate(); return .affine(bits: bodyBits, groupSize: groupSize) }
    package func macaqConfig(hadamardBlock: Int? = nil) -> MACaQConfig {
        var cfg = MACaQConfig(); cfg.hadamardBlock = hadamardBlock ?? groupSize; return cfg
    }
    package func pvTuneConfig(preset: PVTunePreset = .balanced) -> PVTuneConfig { PVTuneConfig(preset: preset) }
    package func mixedBits(budgetBytes: Int? = nil) -> MixedBits {
        MixedBits(low: bodyBits, high: protectedBits, groupSize: groupSize, budgetBytes: budgetBytes ?? Int(clamping: targetBudgetBytes))
    }
}

public enum CellGemmaLayerRole: String, Sendable, Codable, Equatable {
    case embedTokens = "embed_tokens"
    case lmHead = "lm_head"
    case perLayerEmbedding = "embed_tokens_per_layer"
    case transformerBody = "transformer_body"
    case normOrRouter = "norm_or_router"
}

public struct CellGemmaLayerCandidate: Sendable, Codable, Equatable {
    public let path: String
    public let elements: Int
    public let scaleBytes: Int
    public let sensitivityScore: Double
    public let role: CellGemmaLayerRole

    public init(
        path: String, elements: Int, scaleBytes: Int = 2, sensitivityScore: Double, role: CellGemmaLayerRole? = nil
    ) {
        self.path = path
        self.elements = elements
        self.scaleBytes = scaleBytes
        self.sensitivityScore = sensitivityScore
        self.role = role ?? CellGemmaQuantizationGuard.classifyLayer(path)
    }
}

public struct CellGemmaAllocationPlan: Sendable, Codable, Equatable {
    public let bitWidthByLayer: [String: Int]
    public let protectedHighLayers: [String]
    public let bodyLayers: [String]
    public let totalEstimatedBytes: Int64
    public let protectedBytes: Int64
    public let withinTargetRange: Bool
    public let pvTunablePaths: [String]
    public let pvFrozenPaths: [String]
}

public struct CellGemmaProtectionSummary: Sendable, Codable, Equatable {
    public let protectedEmbeddingPaths: [String]
    public let protectedHeadPaths: [String]
    public let skippedSmallLayers: [String]
    public let effectiveBitsByPath: [String: Int]
    public let minGeneRowCosine: Double
    public let meanGeneRowCosine: Double
    public let maxSensitivityWeight: Double
}

public struct GeneLogitPreservationReport: Sendable, Codable, Equatable {
    public let meanKL: Float
    public let maxKL: Float
    public let topKGeneRecall: Double
    public let top1ExactMatchRate: Double
    public let spearmanRankCorrelation: Double
    public let minGeneEmbeddingCosine: Double
    public let evaluatedPositions: Int
    public let evaluatedGeneTokenCount: Int
    public let passed: Bool
    public let failureReasons: [String]

    public func assertPreserved() throws(BasaltError) {
        guard passed else {
            throw .modelProbeFailed(path: CellGemmaProfile.modelId, check: "gene_rank_preservation", reason: failureReasons.joined(separator: "; "))
        }
    }
}

public enum CellGemmaQuantizationGuard {
    public static func classifyLayer(_ path: String) -> CellGemmaLayerRole {
        let segments = path.split(separator: ".")
        guard let leaf = segments.last else { return .transformerBody }
        if leaf == "embed_tokens_per_layer" || segments.contains("embed_tokens_per_layer") { return .perLayerEmbedding }
        if ["embed_tokens", "tok_embeddings", "word_embeddings"].contains(leaf) { return .embedTokens }
        if ["lm_head", "output_head", "unembed"].contains(leaf) { return .lmHead }
        if leaf.contains("norm") || leaf == "router" || leaf == "gate" { return .normOrRouter }
        return .transformerBody
    }

    public static func isProtectedEmbeddingOrHead(_ path: String) -> Bool {
        switch classifyLayer(path) {
        case .embedTokens, .lmHead, .perLayerEmbedding: true
        case .transformerBody, .normOrRouter: false
        }
    }

    public static func layerByteCost(elements: Int, scaleBytes: Int, bits: Int, groupSize: Int) -> Int64 {
        let safeElements = Int64(max(0, elements))
        let groups = Int64(max(1, groupSize))
        return (safeElements * Int64(bits)) / 8 + 2 * (safeElements / groups) * Int64(max(1, scaleBytes))
    }

    public static func planAllocation(
        candidates: [CellGemmaLayerCandidate], fixedBytes: Int64 = 0,
        policy: CellGemmaQuantizationPolicy = .defaultPolicy, enforceTargetWindow: Bool = true
    ) throws(BasaltError) -> CellGemmaAllocationPlan {
        try policy.validate()
        var state = buildInitialPlanState(candidates: candidates, fixedBytes: fixedBytes, policy: policy)
        try validateProtectedBudget(totalBytes: state.totalBytes, protectedBytes: state.protectedBytes, policy: policy, enforceTargetWindow: enforceTargetWindow)
        upgradeBodyCandidates(candidates: candidates, state: &state, policy: policy)
        let inWindow = state.totalBytes >= policy.minTargetBytes && state.totalBytes <= policy.maxTargetBytes
        return CellGemmaAllocationPlan(
            bitWidthByLayer: state.bitsByLayer, protectedHighLayers: state.protectedLayers.sorted(),
            bodyLayers: state.bodyLayers.sorted(), totalEstimatedBytes: state.totalBytes,
            protectedBytes: state.protectedBytes, withinTargetRange: inWindow,
            pvTunablePaths: state.pvTunable.sorted(), pvFrozenPaths: state.pvFrozen.sorted()
        )
    }

    package static func mixedBits(from plan: CellGemmaAllocationPlan, policy: CellGemmaQuantizationPolicy = .defaultPolicy) -> MixedBits {
        var mixed = policy.mixedBits(budgetBytes: Int(clamping: max(plan.totalEstimatedBytes, policy.targetBudgetBytes)))
        mixed.highLayers = Set(plan.protectedHighLayers)
        return mixed
    }

    public static func auditTokenizer(
        at directory: URL, profile: CellGemmaProfile = CellGemmaProfile(),
        probeGenes: [String] = CellGemmaProfile.canonicalGeneSymbols, options: GeneVocabularyAuditOptions = GeneVocabularyAuditOptions()
    ) async throws -> GeneVocabularyAudit {
        let tokenizer = try await DefaultTokenizerLoader().load(from: directory)
        return try auditTokenizer(tokenizer, directory: directory, profile: profile, probeGenes: probeGenes, options: options)
    }

    public static func auditTokenizer(
        _ tokenizer: any MLXLMCommon.Tokenizer, directory: URL, profile: CellGemmaProfile = CellGemmaProfile(),
        probeGenes: [String] = CellGemmaProfile.canonicalGeneSymbols, options: GeneVocabularyAuditOptions = GeneVocabularyAuditOptions()
    ) throws(BasaltError) -> GeneVocabularyAudit {
        let roundTrip = GeneTokenizerRoundTrip(
            encode: { tokenizer.encode(text: $0, addSpecialTokens: false) },
            decode: { tokenizer.decode(tokenIds: $0, skipSpecialTokens: false) }
        )
        return try profile.auditVocabulary(at: directory, probeGenes: probeGenes, options: options, roundTrip: roundTrip)
    }
}

extension CellGemmaQuantizationGuard {
    private struct AllocationState {
        var bitsByLayer: [String: Int] = [:]
        var protectedLayers: [String] = []
        var bodyLayers: [String] = []
        var pvTunable: [String] = []
        var pvFrozen: [String] = []
        var totalBytes: Int64
        var protectedBytes: Int64 = 0
    }

    private static func buildInitialPlanState(
        candidates: [CellGemmaLayerCandidate], fixedBytes: Int64, policy: CellGemmaQuantizationPolicy
    ) -> AllocationState {
        var state = AllocationState(totalBytes: max(Int64(0), fixedBytes))
        for candidate in candidates {
            let protected = isProtectedRole(candidate.role)
            let bits = protected ? policy.protectedBits : policy.bodyBits
            let cost = layerByteCost(
                elements: candidate.elements, scaleBytes: candidate.scaleBytes, bits: bits, groupSize: policy.groupSize
            )
            state.bitsByLayer[candidate.path] = bits
            state.totalBytes += cost
            if protected {
                state.protectedLayers.append(candidate.path)
                state.pvFrozen.append(candidate.path)
                state.protectedBytes += cost
            } else {
                state.bodyLayers.append(candidate.path)
                if PVTuner.textBlockIndex(candidate.path) != nil { state.pvTunable.append(candidate.path) }
                else { state.pvFrozen.append(candidate.path) }
            }
        }
        return state
    }

    private static func isProtectedRole(_ role: CellGemmaLayerRole) -> Bool {
        switch role {
        case .embedTokens, .lmHead, .perLayerEmbedding: true
        case .transformerBody, .normOrRouter: false
        }
    }

    private static func validateProtectedBudget(
        totalBytes: Int64, protectedBytes: Int64, policy: CellGemmaQuantizationPolicy, enforceTargetWindow: Bool
    ) throws(BasaltError) {
        guard totalBytes <= policy.targetBudgetBytes else {
            throw .outOfMemory(
                requestedMB: Int(totalBytes / 1_000_000),
                availableMB: Int(policy.targetBudgetBytes / 1_000_000)
            )
        }
        if enforceTargetWindow && totalBytes > policy.maxTargetBytes {
            throw .modelConfigurationInvalid(
                path: CellGemmaProfile.modelId,
                reason: "protected 8-bit embedding/head (\(protectedBytes) B) + 4-bit body (\(totalBytes) B) exceeds \(policy.maxTargetBytes) B target window"
            )
        }
    }

    private static func upgradeBodyCandidates(
        candidates: [CellGemmaLayerCandidate], state: inout AllocationState, policy: CellGemmaQuantizationPolicy
    ) {
        let rankedBody = candidates
            .filter { $0.role == .transformerBody && $0.sensitivityScore.isFinite }
            .sorted { $0.sensitivityScore != $1.sensitivityScore ? $0.sensitivityScore > $1.sensitivityScore : $0.path < $1.path }
        let ceiling = min(policy.targetBudgetBytes, policy.maxTargetBytes)
        for item in rankedBody {
            let lowCost = layerByteCost(elements: item.elements, scaleBytes: item.scaleBytes, bits: policy.bodyBits, groupSize: policy.groupSize)
            let highCost = layerByteCost(elements: item.elements, scaleBytes: item.scaleBytes, bits: policy.protectedBits, groupSize: policy.groupSize)
            let delta = highCost - lowCost
            guard delta >= 0, state.totalBytes + delta <= ceiling else { continue }
            state.bitsByLayer[item.path] = policy.protectedBits
            state.protectedLayers.append(item.path)
            state.totalBytes += delta
        }
    }
}

extension CellGemmaQuantizationGuard {
    private struct ProtectionAccumulator {
        var updates: [(String, Module)] = []
        var embPaths: [String] = []
        var headPaths: [String] = []
        var skipped: [String] = []
        var bitsByPath: [String: Int] = [:]
        var (minCos, cosSum, cosCount, maxSens) = (1.0, 0.0, 0, 1.0)

        mutating func record(path: String, isEmbedding: Bool, outcome: RowProtectOutcome) {
            bitsByPath[path] = outcome.bits
            guard let replacement = outcome.replacement else { skipped.append(path); return }
            updates.append((path, replacement))
            if isEmbedding { embPaths.append(path) } else { headPaths.append(path) }
            minCos = min(minCos, outcome.minCos)
            cosSum += outcome.meanCos
            cosCount += 1
            maxSens = max(maxSens, outcome.maxSensitivity)
        }
    }

    private struct RowProtectOutcome {
        let replacement: Module?
        let bits: Int
        let minCos, meanCos, maxSensitivity: Double
    }

    public static func computeRowSensitivities(
        weight: MLXArray, geneTokenIDs: Set<Int>, policy: CellGemmaQuantizationPolicy = .defaultPolicy
    ) -> [Double] {
        let f32 = weight.asType(.float32)
        let sqNorms = (f32 * f32).sum(axis: -1)
        eval(sqNorms)
        let values = sqNorms.asArray(Float.self)
        let meanSq = values.isEmpty ? 1.0 : max(1e-8, values.reduce(0.0) { $0 + Double($1) } / Double(values.count))
        return values.enumerated().map { row, sq in
            let normRatio = max(1e-4, Double(sq) / meanSq)
            let boost = geneTokenIDs.contains(row) ? policy.geneRowSensitivityBoost : 1.0
            return boost * max(1.0, 1.0 / normRatio.squareRoot())
        }
    }

    public static func protectEmbeddingsAndHead(
        in model: Module,
        geneTokenIDs: Set<Int>,
        policy: CellGemmaQuantizationPolicy = .defaultPolicy,
        groupSizeOverride: Int? = nil
    ) throws(BasaltError) -> CellGemmaProtectionSummary {
        try policy.validate()
        let effGroup = groupSizeOverride ?? policy.groupSize
        var acc = ProtectionAccumulator()
        for (path, module) in model.namedModules() where !path.isEmpty && isProtectedEmbeddingOrHead(path) {
            if let emb = module as? Embedding {
                let outcome = try protectEmbeddingLayer(path: path, embedding: emb, geneTokenIDs: geneTokenIDs, policy: policy, groupSize: effGroup)
                acc.record(path: path, isEmbedding: true, outcome: outcome)
            } else if let lin = module as? Linear {
                let outcome = try protectLinearHeadLayer(path: path, linear: lin, geneTokenIDs: geneTokenIDs, policy: policy, groupSize: effGroup)
                acc.record(path: path, isEmbedding: false, outcome: outcome)
            }
        }
        if !acc.updates.isEmpty {
            try FlintModel.applyLeafModuleUpdatesChecked(acc.updates, in: model)
            for (_, mod) in acc.updates { mod.freeze() }
            model.invalidateCompiledTraces()
            MLXInferenceEngine.settle(model)
        }
        return CellGemmaProtectionSummary(
            protectedEmbeddingPaths: acc.embPaths,
            protectedHeadPaths: acc.headPaths,
            skippedSmallLayers: acc.skipped,
            effectiveBitsByPath: acc.bitsByPath,
            minGeneRowCosine: acc.minCos,
            meanGeneRowCosine: acc.cosCount > 0 ? (acc.cosSum / Double(acc.cosCount)) : 1.0,
            maxSensitivityWeight: acc.maxSens
        )
    }

    public static func verifyProtectedModules(in model: Module, policy: CellGemmaQuantizationPolicy = .defaultPolicy) throws(BasaltError) {
        try policy.validate()
        for (path, module) in model.namedModules() where !path.isEmpty && isProtectedEmbeddingOrHead(path) {
            if let qEmb = module as? QuantizedEmbedding, qEmb.bits < policy.protectedBits {
                throw .modelConfigurationInvalid(path: path, reason: "protected embedding '\(path)' was quantized to \(qEmb.bits)-bit, below required \(policy.protectedBits)-bit")
            }
            if let qLin = module as? QuantizedLinear, qLin.bits < policy.protectedBits {
                throw .modelConfigurationInvalid(path: path, reason: "protected head '\(path)' was quantized to \(qLin.bits)-bit, below required \(policy.protectedBits)-bit")
            }
        }
    }

    public static func verifyGeneRankPreservation(
        reference: any LanguageModel, quantized: any LanguageModel, tokenBatches: [[Int32]],
        geneTokenIDs: [Int], topK: Int = 8, policy: CellGemmaQuantizationPolicy = .defaultPolicy
    ) throws(BasaltError) -> GeneLogitPreservationReport {
        try policy.validate()
        guard !tokenBatches.isEmpty, !geneTokenIDs.isEmpty else {
            throw .invalidRequestStructure(details: "verifyGeneRankPreservation requires non-empty batches and geneTokenIDs")
        }
        try verifyProtectedModules(in: quantized as Module, policy: policy)
        let metrics = try CellGemmaRankMath.evaluateBatches(reference: reference, quantized: quantized, tokenBatches: tokenBatches, geneTokenIDs: geneTokenIDs, topK: topK)
        let minEmbCos = minEmbeddingCosine(reference: reference as Module, quantized: quantized as Module, geneTokenIDs: geneTokenIDs)
        let failures = collectPreservationFailures(metrics: metrics, minEmbCos: minEmbCos, topK: topK, policy: policy)
        return GeneLogitPreservationReport(
            meanKL: metrics.meanKL, maxKL: metrics.maxKL, topKGeneRecall: metrics.topKRecall,
            top1ExactMatchRate: metrics.top1Rate, spearmanRankCorrelation: metrics.spearman,
            minGeneEmbeddingCosine: minEmbCos, evaluatedPositions: metrics.positions,
            evaluatedGeneTokenCount: geneTokenIDs.count, passed: failures.isEmpty, failureReasons: failures
        )
    }
}

extension CellGemmaQuantizationGuard {
    private static func collectPreservationFailures(
        metrics: CellGemmaRankMath.BatchEvalMetrics, minEmbCos: Double, topK: Int, policy: CellGemmaQuantizationPolicy
    ) -> [String] {
        var failures: [String] = []
        if !metrics.meanKL.isFinite || metrics.meanKL > policy.maxAllowedGeneKL {
            failures.append("meanKL \(metrics.meanKL) exceeds \(policy.maxAllowedGeneKL)")
        }
        if metrics.topKRecall < policy.minTopKGeneRankOverlap {
            failures.append("top-\(topK) gene recall \(metrics.topKRecall) below \(policy.minTopKGeneRankOverlap)")
        }
        if metrics.spearman < policy.minSpearmanRankCorrelation {
            failures.append("gene Spearman rank correlation \(metrics.spearman) below \(policy.minSpearmanRankCorrelation)")
        }
        if minEmbCos < policy.minProtectedRowCosine {
            failures.append("min gene embedding row cosine \(minEmbCos) below \(policy.minProtectedRowCosine)")
        }
        return failures
    }

    private static func protectEmbeddingLayer(
        path: String, embedding: Embedding, geneTokenIDs: Set<Int>, policy: CellGemmaQuantizationPolicy, groupSize: Int
    ) throws(BasaltError) -> RowProtectOutcome {
        if let existing = embedding as? QuantizedEmbedding {
            guard existing.bits >= policy.protectedBits else {
                throw .modelConfigurationInvalid(path: path, reason: "existing embedding at '\(path)' is \(existing.bits)-bit, below required \(policy.protectedBits)-bit")
            }
            return RowProtectOutcome(replacement: nil, bits: existing.bits, minCos: 1.0, meanCos: 1.0, maxSensitivity: 1.0)
        }
        let cols = embedding.weight.dim(-1)
        guard cols >= groupSize, cols.isMultiple(of: groupSize) else {
            return RowProtectOutcome(replacement: nil, bits: 16, minCos: 1.0, meanCos: 1.0, maxSensitivity: 1.0)
        }
        let qEmb = QuantizedEmbedding(weight: embedding.weight, groupSize: groupSize, bits: policy.protectedBits, mode: .affine)
        return try quantizedRowOutcome(
            RowCheckInput(path: path, check: "gene_embedding_cosine", original: embedding.weight, reconstructed: TokenRowSurgery.dequantizedRows(of: qEmb), replacement: qEmb),
            geneTokenIDs: geneTokenIDs, policy: policy
        )
    }

    private static func protectLinearHeadLayer(
        path: String, linear: Linear, geneTokenIDs: Set<Int>, policy: CellGemmaQuantizationPolicy, groupSize: Int
    ) throws(BasaltError) -> RowProtectOutcome {
        if let existing = linear as? QuantizedLinear {
            guard existing.bits >= policy.protectedBits else {
                throw .modelConfigurationInvalid(path: path, reason: "existing head at '\(path)' is \(existing.bits)-bit, below required \(policy.protectedBits)-bit")
            }
            return RowProtectOutcome(replacement: nil, bits: existing.bits, minCos: 1.0, meanCos: 1.0, maxSensitivity: 1.0)
        }
        let cols = linear.weight.dim(-1)
        guard cols >= groupSize, cols.isMultiple(of: groupSize) else {
            return RowProtectOutcome(replacement: nil, bits: 16, minCos: 1.0, meanCos: 1.0, maxSensitivity: 1.0)
        }
        let qLin = QuantizedLinear(weight: linear.weight, bias: linear.bias, groupSize: groupSize, bits: policy.protectedBits, mode: .affine)
        return try quantizedRowOutcome(
            RowCheckInput(path: path, check: "gene_head_cosine", original: linear.weight, reconstructed: TokenRowSurgery.dequantizedRows(of: qLin), replacement: qLin),
            geneTokenIDs: geneTokenIDs, policy: policy
        )
    }

    private struct RowCheckInput {
        let path: String
        let check: String
        let original: MLXArray
        let reconstructed: MLXArray
        let replacement: Module
    }

    private static func quantizedRowOutcome(
        _ input: RowCheckInput, geneTokenIDs: Set<Int>, policy: CellGemmaQuantizationPolicy
    ) throws(BasaltError) -> RowProtectOutcome {
        let sensitivities = computeRowSensitivities(weight: input.original, geneTokenIDs: geneTokenIDs, policy: policy)
        let cos = CellGemmaRankMath.rowCosineStats(reference: input.original, quantized: input.reconstructed, tokenIDs: Array(geneTokenIDs))
        guard cos.minCos >= policy.minProtectedRowCosine else {
            throw .modelProbeFailed(path: input.path, check: input.check, reason: "minimum gene-row cosine \(cos.minCos) fell below \(policy.minProtectedRowCosine)")
        }
        return RowProtectOutcome(replacement: input.replacement, bits: policy.protectedBits, minCos: cos.minCos, meanCos: cos.meanCos, maxSensitivity: sensitivities.max() ?? 1.0)
    }

    private static func minEmbeddingCosine(reference: Module, quantized: Module, geneTokenIDs: [Int]) -> Double {
        let refEmb = reference.namedModules().first { classifyLayer($0.0) == .embedTokens && $0.1 is Embedding }?.1 as? Embedding
        let qEmb = quantized.namedModules().first { classifyLayer($0.0) == .embedTokens && $0.1 is Embedding }?.1 as? Embedding
        guard let refEmb, let qEmb else { return 1.0 }
        return CellGemmaRankMath.rowCosineStats(
            reference: TokenRowSurgery.dequantizedRows(of: refEmb),
            quantized: TokenRowSurgery.dequantizedRows(of: qEmb),
            tokenIDs: geneTokenIDs
        ).minCos
    }
}

private enum CellGemmaRankMath {
    struct BatchEvalMetrics {
        let meanKL: Float
        let maxKL: Float
        let topKRecall: Double
        let top1Rate: Double
        let spearman: Double
        let positions: Int
    }

    private struct EvalAccumulator {
        var klValues: [Float] = []
        var recalls: [Double] = []
        var top1Hits: [Double] = []
        var spearmans: [Double] = []

        mutating func recordSlices(refArr: [Float], qArr: [Float], geneCount: Int, positions: Int, topK: Int) {
            for pos in 0 ..< positions {
                let rSlice = Array(refArr[(pos * geneCount) ..< ((pos + 1) * geneCount)])
                let qSlice = Array(qArr[(pos * geneCount) ..< ((pos + 1) * geneCount)])
                recalls.append(topKOverlap(ref: rSlice, cand: qSlice, k: topK))
                top1Hits.append(top1Match(ref: rSlice, cand: qSlice))
                spearmans.append(spearmanCorrelation(rSlice, qSlice))
            }
        }
    }

    static func evaluateBatches(
        reference: any LanguageModel, quantized: any LanguageModel, tokenBatches: [[Int32]], geneTokenIDs: [Int], topK: Int
    ) throws(BasaltError) -> BatchEvalMetrics {
        (reference as Module).train(false)
        (quantized as Module).train(false)
        let geneIndices = MLXArray(geneTokenIDs.map(Int32.init))
        let effectiveK = max(1, min(topK, geneTokenIDs.count))
        var acc = EvalAccumulator()
        for tokens in tokenBatches where !tokens.isEmpty {
            let input = MLXArray(tokens)[.newAxis]
            let refLogits = reference(LMInput.Text(tokens: input), cache: nil, state: nil).logits[0].asType(.float32)
            let qLogits = quantized(LMInput.Text(tokens: input), cache: nil, state: nil).logits[0].asType(.float32)
            let refLP = refLogits - logSumExp(refLogits, axis: -1, keepDims: true)
            let qLP = qLogits - logSumExp(qLogits, axis: -1, keepDims: true)
            let klPerPos = (exp(refLP) * (refLP - qLP)).sum(axis: -1)
            let refGene = refLP.take(geneIndices, axis: -1)
            let qGene = qLP.take(geneIndices, axis: -1)
            eval(klPerPos, refGene, qGene)
            let kls = klPerPos.asArray(Float.self)
            guard kls.allSatisfy(\.isFinite) else { throw .nonFiniteLogits }
            acc.klValues.append(contentsOf: kls)
            acc.recordSlices(refArr: refGene.asArray(Float.self), qArr: qGene.asArray(Float.self), geneCount: geneTokenIDs.count, positions: tokens.count, topK: effectiveK)
        }
        let n = max(1, acc.klValues.count)
        return BatchEvalMetrics(
            meanKL: acc.klValues.reduce(0, +) / Float(n), maxKL: acc.klValues.max() ?? 0,
            topKRecall: acc.recalls.reduce(0, +) / Double(max(1, acc.recalls.count)),
            top1Rate: acc.top1Hits.reduce(0, +) / Double(max(1, acc.top1Hits.count)),
            spearman: acc.spearmans.reduce(0, +) / Double(max(1, acc.spearmans.count)),
            positions: acc.klValues.count
        )
    }

    static func rowCosineStats(reference: MLXArray, quantized: MLXArray, tokenIDs: [Int]) -> (minCos: Double, meanCos: Double) {
        let validIDs = tokenIDs.filter { $0 >= 0 && $0 < reference.dim(0) }
        guard !validIDs.isEmpty else { return (1.0, 1.0) }
        let idx = MLXArray(validIDs.map(Int32.init))
        let r = reference.take(idx, axis: 0).asType(.float32)
        let q = quantized.take(idx, axis: 0).asType(.float32)
        let dot = (r * q).sum(axis: -1)
        let rNorm = ((r * r).sum(axis: -1) + Float(1e-12)).sqrt()
        let qNorm = ((q * q).sum(axis: -1) + Float(1e-12)).sqrt()
        let cos = dot / (rNorm * qNorm)
        eval(cos)
        let vals = cos.asArray(Float.self).map(Double.init)
        return (vals.min() ?? 1.0, vals.reduce(0, +) / Double(vals.count))
    }

    private static func topKOverlap(ref: [Float], cand: [Float], k: Int) -> Double {
        let refTop = Set(ref.enumerated().sorted { $0.element > $1.element }.prefix(k).map(\.offset))
        let candTop = Set(cand.enumerated().sorted { $0.element > $1.element }.prefix(k).map(\.offset))
        return Double(refTop.intersection(candTop).count) / Double(k)
    }

    private static func top1Match(ref: [Float], cand: [Float]) -> Double {
        guard let rMax = ref.enumerated().max(by: { $0.element < $1.element })?.offset,
              let cMax = cand.enumerated().max(by: { $0.element < $1.element })?.offset else { return 0 }
        return rMax == cMax ? 1.0 : 0.0
    }

    private static func spearmanCorrelation(_ a: [Float], _ b: [Float]) -> Double {
        let n = a.count
        guard n >= 2, b.count == n else { return 1.0 }
        let (ra, rb) = (averageRanks(a), averageRanks(b))
        let (meanA, meanB) = (ra.reduce(0, +) / Double(n), rb.reduce(0, +) / Double(n))
        var (num, denA, denB) = (0.0, 0.0, 0.0)
        for i in 0 ..< n {
            let (da, db) = (ra[i] - meanA, rb[i] - meanB)
            num += da * db
            denA += da * da
            denB += db * db
        }
        let denom = (denA * denB).squareRoot()
        return denom > 1e-12 ? (num / denom) : 1.0
    }

    private static func averageRanks(_ values: [Float]) -> [Double] {
        let sorted = values.enumerated().sorted { $0.element < $1.element }
        var ranks = [Double](repeating: 0, count: values.count)
        var i = 0
        while i < sorted.count {
            var j = i + 1
            while j < sorted.count && sorted[j].element == sorted[i].element { j += 1 }
            let avg = Double(i + j - 1) * 0.5
            for k in i ..< j { ranks[sorted[k].offset] = avg }
            i = j
        }
        return ranks
    }
}
