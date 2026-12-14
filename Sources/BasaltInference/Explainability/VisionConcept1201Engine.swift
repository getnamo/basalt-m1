import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXEmbedders
import BasaltCore

extension EmbeddingService: VisionConceptAttributing {
    public func explainVisionConcepts(
        _ request: VisionConceptRequest,
        yieldingTo gate: GenerationGate? = nil
    ) async throws(BasaltError) -> VisionConceptReport {
        guard let backend else {
            throw .invalidRequestStructure(details: "vision_concepts: no embedding model is loaded; start serve with --embedding-model")
        }
        guard case .vision(let vision) = backend else {
            throw .invalidRequestStructure(details: "vision_concepts requires a SigLIP-2 model")
        }
        return try await vision.explainVisionConcepts(request, yieldingTo: gate)
    }
}

extension BesideDecodeEmbeddingEngine: VisionConceptAttributing {
    public func explainVisionConcepts(
        _ request: VisionConceptRequest,
        yieldingTo _: GenerationGate? = nil
    ) async throws(BasaltError) -> VisionConceptReport {
        guard let attributing = inner as? any VisionConceptAttributing else {
            throw .invalidRequestStructure(details: "the loaded embedding backend does not support vision_concepts")
        }
        return try await attributing.explainVisionConcepts(request, yieldingTo: nil)
    }
}

extension VisionEmbeddingContainer: VisionConceptAttributing {
    public func explainVisionConcepts(
        _ request: VisionConceptRequest,
        yieldingTo gate: GenerationGate?
    ) async throws(BasaltError) -> VisionConceptReport {
        try request.validate()
        do { try Task.checkCancellation() } catch { throw BasaltError.cancelled }
        if let gate { _ = await gate.idle(within: EmbeddingService.generationWait) }
        let prepared = try VisionImagePreprocessor.preprocess(request.image, config: preprocessor)
        switch model {
        case .siglip2(let net, let textRuntime, let tokenizer):
            let textFeatures = try VisionConcept1201Runner.encodeTextFeatures(
                request: request, model: net, runtime: textRuntime, tokenizer: tokenizer
            )
            return try VisionConcept1201Runner.run(
                modelId: modelId, visionModel: net.visionModel, prepared: prepared,
                request: request, textFeatures: textFeatures
            )
        case .siglip2Vision(let net):
            return try VisionConcept1201Runner.run(
                modelId: modelId, visionModel: net.visionModel, prepared: prepared,
                request: request, textFeatures: nil
            )
        case .dinov3:
            throw .invalidRequestStructure(details: "vision_concepts requires a SigLIP-2 model, got DINOv3 '\(modelId)'")
        }
    }
}

struct VisionConceptTextFeatures: Sendable {
    let conceptVectors: [[Double]]
    let classVectors: [[Double]]
}

private struct VisionConceptPatchContext {
    let visionModel: SigLIP2VisionTransformer
    let originalTokens: MLXArray
    let baselineTokens: MLXArray
    let cellOfPatch: [Int]
    let gridRows: Int
    let gridCols: Int
    let cellPatches: [[Double]]
}

private struct VisionConceptHeadResult {
    let logits: [Double]
    let conceptScores: [Double]
    let patchScores: [Double]
    let weightsForTopClass: [Double]
    let dominantPatches: [Int?]
    let additivityError: Double
    var reconstructionErrors: [Double]?
    var orthogonalityError: Double?
    var interventionDelta: [Double]?
}

enum VisionConcept1201Runner {
    static func run(
        modelId: String,
        visionModel: SigLIP2VisionTransformer,
        prepared: PreparedVisionImage,
        request: VisionConceptRequest,
        textFeatures: VisionConceptTextFeatures?
    ) throws(BasaltError) -> VisionConceptReport {
        try request.validate()
        let ctx = try extractPatchContext(visionModel: visionModel, prepared: prepared, request: request)
        let dim = ctx.cellPatches[0].count
        let basisCount = min(max(1, request.numPrototypes), dim)
        let concepts = resolveVectors(
            explicit: textFeatures?.conceptVectors ?? [], count: basisCount,
            patches: ctx.cellPatches, dim: dim, seed: request.seed
        )
        let classCount = max(2, request.classLabels.count)
        let classTargets = resolveVectors(
            explicit: textFeatures?.classVectors ?? [], count: classCount,
            patches: ctx.cellPatches, dim: dim, seed: request.seed &+ 997
        )
        let res = try VisionConcept1201HeadEval.evaluate(
            request: request, patches: ctx.cellPatches, concepts: concepts, classTargets: classTargets
        )
        return try VisionConcept1201ReportBuilder.build(
            modelId: modelId, request: request, ctx: ctx, res: res, classTargets: classTargets
        )
    }

    static func encodeTextFeatures(
        request: VisionConceptRequest,
        model: SigLIP2Model,
        runtime: SigLIPTextRuntimeConfig,
        tokenizer: (any MLXLMCommon.Tokenizer)?
    ) throws(BasaltError) -> VisionConceptTextFeatures? {
        guard let tokenizer, !request.concepts.isEmpty || !request.classLabels.isEmpty else { return nil }
        let conceptVecs = try encodeTexts(request.concepts, model: model, runtime: runtime, tokenizer: tokenizer)
        let classVecs = try encodeTexts(request.classLabels, model: model, runtime: runtime, tokenizer: tokenizer)
        return VisionConceptTextFeatures(conceptVectors: conceptVecs, classVectors: classVecs)
    }

    private static func encodeTexts(
        _ texts: [String],
        model: SigLIP2Model,
        runtime: SigLIPTextRuntimeConfig,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws(BasaltError) -> [[Double]] {
        guard !texts.isEmpty else { return [] }
        let maxLen = runtime.maxPositionEmbeddings
        let padId = runtime.padTokenId
        var flatIds: [Int32] = []
        var flatMask: [Int32] = []
        for text in texts {
            var ids = tokenizer.encode(text: text, addSpecialTokens: true)
            if ids.count > maxLen { ids = Array(ids.prefix(maxLen)) }
            let active = ids.count
            flatIds.append(contentsOf: ids.map(Int32.init))
            flatIds.append(contentsOf: repeatElement(Int32(padId), count: maxLen - active))
            flatMask.append(contentsOf: repeatElement(Int32(1), count: active))
            flatMask.append(contentsOf: repeatElement(Int32(0), count: maxLen - active))
        }
        let idsArr = MLXArray(flatIds, [texts.count, maxLen])
        let maskArr = runtime.useAttentionMask ? MLXArray(flatMask, [texts.count, maxLen]) : nil
        let pooled = model.encodeText(inputIds: idsArr, attentionMask: maskArr).asType(.float32).MLXEmbedders::l2Normalized()
        eval(pooled)
        let width = pooled.dim(1)
        let raw = pooled.asArray(Float.self)
        guard raw.allSatisfy(\.isFinite) else { throw .nonFiniteLogits }
        return (0 ..< texts.count).map { row in
            (0 ..< width).map { Double(raw[row * width + $0]) }
        }
    }

    private static func extractPatchContext(
        visionModel: SigLIP2VisionTransformer,
        prepared: PreparedVisionImage,
        request: VisionConceptRequest
    ) throws(BasaltError) -> VisionConceptPatchContext {
        let rows = max(1, min(request.gridRows, prepared.gridHeight))
        let cols = max(1, min(request.gridCols, prepared.gridWidth))
        let baseline = PreparedVisionImage(
            pixelValuesHWC: zeros(like: prepared.pixelValuesHWC),
            gridHeight: prepared.gridHeight, gridWidth: prepared.gridWidth
        )
        let orig = visionModel.embeddings.encodeSingle(prepared)
        let base = visionModel.embeddings.encodeSingle(baseline)
        let enc = visionModel.encoder(orig.expandedDimensions(axis: 0), mask: .none)
        let normed = visionModel.postLayerNorm(enc).squeezed(axis: 0).asType(.float32).MLXEmbedders::l2Normalized()
        eval(orig, base, normed)
        let patchCount = normed.dim(0)
        let dim = normed.dim(1)
        let flat = normed.asArray(Float.self)
        guard flat.allSatisfy(\.isFinite), patchCount > 0, dim > 0 else { throw .nonFiniteLogits }
        var cellOfPatch: [Int] = []
        cellOfPatch.reserveCapacity(patchCount)
        var sums = [[Double]](repeating: [Double](repeating: 0.0, count: dim), count: rows * cols)
        var counts = [Int](repeating: 0, count: rows * cols)
        for py in 0 ..< prepared.gridHeight {
            let cr = min(rows - 1, (py * rows) / prepared.gridHeight)
            for px in 0 ..< prepared.gridWidth {
                let cc = min(cols - 1, (px * cols) / prepared.gridWidth)
                let cell = cr * cols + cc
                let p = py * prepared.gridWidth + px
                cellOfPatch.append(cell)
                counts[cell] += 1
                for d in 0 ..< dim { sums[cell][d] += Double(flat[p * dim + d]) }
            }
        }
        let cells = sums.indices.map { c in
            let inv = counts[c] > 0 ? 1.0 / Double(counts[c]) : 1.0
            return sums[c].map { $0 * inv }
        }
        return VisionConceptPatchContext(
            visionModel: visionModel, originalTokens: orig, baselineTokens: base,
            cellOfPatch: cellOfPatch, gridRows: rows, gridCols: cols, cellPatches: cells
        )
    }

    private static func resolveVectors(
        explicit: [[Double]], count: Int, patches: [[Double]], dim: Int, seed: UInt64
    ) -> [[Double]] {
        var rng = SplitMix64Generator(seed: seed)
        var out: [[Double]] = []
        out.reserveCapacity(count)
        for i in 0 ..< count {
            let vec: [Double]
            if i < explicit.count, explicit[i].count == dim {
                vec = explicit[i]
            } else if i < patches.count {
                let jitter = (0 ..< dim).map { patches[i][$0] + 0.05 * (rng.nextUnitDouble() - 0.5) }
                let norm = sqrt(max(1e-12, VisionConceptLinearMath.dot(jitter, jitter)))
                vec = jitter.map { $0 / norm }
            } else {
                let raw = (0 ..< dim).map { _ in rng.nextUnitDouble() - 0.5 }
                let norm = sqrt(max(1e-12, VisionConceptLinearMath.dot(raw, raw)))
                vec = raw.map { $0 / norm }
            }
            out.append(vec)
        }
        return out
    }

}

private enum VisionConcept1201ReportBuilder {
    static func build(
        modelId: String,
        request: VisionConceptRequest,
        ctx: VisionConceptPatchContext,
        res: VisionConceptHeadResult,
        classTargets: [[Double]]
    ) throws(BasaltError) -> VisionConceptReport {
        let topClass = res.logits.indices.max { res.logits[$0] < res.logits[$1] } ?? 0
        var report = VisionConceptReport(
            modelId: modelId, head: request.head, gridRows: ctx.gridRows, gridCols: ctx.gridCols,
            logits: res.logits, predictedClass: topClass
        )
        if topClass < request.classLabels.count { report.predictedLabel = request.classLabels[topClass] }
        report.conceptScores = res.conceptScores
        report.patchHeatmap = CrossModalBanzhafSolver.normalizedHeatmap(
            imageScores: res.patchScores, gridRows: ctx.gridRows, gridCols: ctx.gridCols
        )
        report.topContributions = rankedContributions(request: request, res: res)
        report.additivityError = res.additivityError
        report.reconstructionErrors = res.reconstructionErrors
        report.orthogonalityError = res.orthogonalityError
        report.interventionDelta = res.interventionDelta
        let targetVec = classTargets[topClass]
        let (curve, auc) = try SumOfPartsAggregator.deletionCurve(patchScores: res.patchScores, steps: request.curveSteps) { (mask: [Bool]) throws(BasaltError) -> Double in
            try evaluateMaskedImage(ctx: ctx, cellMask: mask, targetVector: targetVec)
        }
        report.deletionCurve = curve
        report.deletionAUC = auc
        return report
    }

    private static func rankedContributions(request: VisionConceptRequest, res: VisionConceptHeadResult) -> [VisionConceptContribution] {
        var items: [VisionConceptContribution] = []
        for idx in res.conceptScores.indices {
            let label = idx < request.concepts.count ? request.concepts[idx] : "concept_\(idx)"
            let w = idx < res.weightsForTopClass.count ? res.weightsForTopClass[idx] : 0.0
            let score = res.conceptScores[idx]
            let dom = idx < res.dominantPatches.count ? res.dominantPatches[idx] : nil
            items.append(VisionConceptContribution(
                index: idx, label: label, score: score, weight: w, contribution: w * score, dominantPatchIndex: dom
            ))
        }
        items.sort { abs($0.contribution) > abs($1.contribution) }
        return Array(items.prefix(16))
    }

    private static func evaluateMaskedImage(
        ctx: VisionConceptPatchContext,
        cellMask: [Bool],
        targetVector: [Double]
    ) throws(BasaltError) -> Double {
        let flags = ctx.cellOfPatch.map { $0 < cellMask.count ? cellMask[$0] : true }
        let blended = MLX.where(
            MLXArray(flags, [1, flags.count, 1]),
            ctx.originalTokens.expandedDimensions(axis: 0),
            ctx.baselineTokens.expandedDimensions(axis: 0)
        )
        let enc = ctx.visionModel.encoder(blended, mask: .none)
        let normed = ctx.visionModel.postLayerNorm(enc)
        let pooled = ctx.visionModel.head(normed, mask: .none).asType(.float32).MLXEmbedders::l2Normalized()
        eval(pooled)
        let vec = pooled.asArray(Float.self).map(Double.init)
        guard vec.allSatisfy(\.isFinite) else { throw .nonFiniteLogits }
        return VisionConceptLinearMath.dot(vec, targetVector)
    }
}

private enum VisionConcept1201HeadEval {
    static func evaluate(
        request: VisionConceptRequest,
        patches: [[Double]],
        concepts: [[Double]],
        classTargets: [[Double]]
    ) throws(BasaltError) -> VisionConceptHeadResult {
        let projClassWeights = classTargets.map { target in
            concepts.map { VisionConceptLinearMath.dot(target, $0) }
        }
        switch request.head {
        case .cbm:
            return try runCBM(request: request, patches: patches, concepts: concepts, classWeights: projClassWeights)
        case .protopnet:
            let out = try ProtoPNetScorer(prototypes: concepts, classWeights: projClassWeights).score(patches: patches)
            let top = out.logits.indices.max { out.logits[$0] < out.logits[$1] } ?? 0
            return VisionConceptHeadResult(
                logits: out.logits, conceptScores: out.prototypeScores, patchScores: out.patchScores,
                weightsForTopClass: projClassWeights[top], dominantPatches: out.bestPatchIndices.map(Optional.some),
                additivityError: out.additivityError
            )
        case .pipnet:
            let posWeights = projClassWeights.map { row in row.map { abs($0) } }
            let out = try PIPNetScorer(prototypes: concepts, classWeights: posWeights).score(patches: patches)
            let top = out.logits.indices.max { out.logits[$0] < out.logits[$1] } ?? 0
            return VisionConceptHeadResult(
                logits: out.logits, conceptScores: out.prototypePresence, patchScores: out.patchScores,
                weightsForTopClass: posWeights[top], dominantPatches: out.bestPatchIndices.map(Optional.some),
                additivityError: out.additivityError
            )
        case .craft:
            return try runCRAFT(request: request, patches: patches, classTargets: classTargets)
        case .qpm, .chiqpm:
            return try runQPM(request: request, patches: patches, concepts: concepts, classWeights: projClassWeights)
        case .sop:
            return try runSOP(request: request, patches: patches, classTargets: classTargets)
        }
    }

    private static func runCBM(
        request: VisionConceptRequest, patches: [[Double]], concepts: [[Double]], classWeights: [[Double]]
    ) throws(BasaltError) -> VisionConceptHeadResult {
        let dim = patches[0].count
        let pooled = (0 ..< dim).map { d in patches.reduce(0.0) { $0 + $1[d] } / Double(patches.count) }
        let predictor = ConceptBottleneckPredictor(conceptWeights: concepts, classWeights: classWeights)
        let base = try predictor.predict(features: pooled)
        let after = request.interventions.isEmpty ? base : try predictor.predict(features: pooled, interventions: request.interventions)
        let delta = request.interventions.isEmpty ? nil : zip(after.logits, base.logits).map(-)
        let top = after.logits.indices.max { after.logits[$0] < after.logits[$1] } ?? 0
        let patchScores = patches.map { patch in
            concepts.indices.reduce(0.0) { $0 + classWeights[top][$1] * VisionConceptLinearMath.dot(concepts[$1], patch) }
        }
        return VisionConceptHeadResult(
            logits: after.logits, conceptScores: after.concepts, patchScores: patchScores,
            weightsForTopClass: classWeights[top], dominantPatches: Array(repeating: nil, count: concepts.count),
            additivityError: after.additivityError, interventionDelta: delta
        )
    }

    private static func runCRAFT(
        request: VisionConceptRequest, patches: [[Double]], classTargets: [[Double]]
    ) throws(BasaltError) -> VisionConceptHeadResult {
        let nmf = CRAFTNMFDecomposition(iterations: request.nmfIterations, seed: request.seed)
        let rank = min(request.numPrototypes, patches[0].count)
        let fact = try nmf.factorize(activations: patches, rank: rank)
        let conceptScores = (0 ..< rank).map { r in
            fact.patchConcepts.reduce(0.0) { $0 + $1[r] } / Double(patches.count)
        }
        let w = classTargets.map { target in
            fact.conceptBasis.map { VisionConceptLinearMath.dot(target, $0) }
        }
        let res = VisionConceptLinearMath.linearLogits(features: conceptScores, weights: w, bias: [])
        let top = res.logits.indices.max { res.logits[$0] < res.logits[$1] } ?? 0
        let patchScores = fact.patchConcepts.map { row in
            VisionConceptLinearMath.dot(w[top], row)
        }
        let dom = (0 ..< rank).map { r in
            fact.patchConcepts.indices.max { fact.patchConcepts[$0][r] < fact.patchConcepts[$1][r] }
        }
        return VisionConceptHeadResult(
            logits: res.logits, conceptScores: conceptScores, patchScores: patchScores,
            weightsForTopClass: w[top], dominantPatches: dom,
            additivityError: res.additivityError, reconstructionErrors: fact.reconstructionErrors
        )
    }

    private static func runQPM(
        request: VisionConceptRequest, patches: [[Double]], concepts: [[Double]], classWeights: [[Double]]
    ) throws(BasaltError) -> VisionConceptHeadResult {
        let basis = try QPMScorer.orthonormalize(concepts)
        let k = min(request.sparsityK, basis.count)
        let isHier = request.head == .chiqpm
        let groupCount = isHier ? min(request.numGroups, basis.count) : 0
        let groups: [[Int]] = (0 ..< groupCount).map { g in
            basis.indices.filter { $0 % groupCount == g }
        }
        let groupWeights = isHier ? classWeights.map { row in
            (0 ..< groupCount).map { g in groups[g].reduce(0.0) { $0 + row[$1] } / Double(max(1, groups[g].count)) }
        } : []
        let quadWeights = classWeights.map { row in row.map { $0 * 0.5 } }
        let scorer = QPMScorer(
            basis: basis, linearWeights: classWeights, quadraticWeights: quadWeights,
            hierarchy: QPMScorer.Hierarchy(groups: groups, weights: groupWeights), sparsityK: k
        )
        let out = try scorer.score(patches: patches)
        let top = out.logits.indices.max { out.logits[$0] < out.logits[$1] } ?? 0
        return VisionConceptHeadResult(
            logits: out.logits, conceptScores: out.conceptActivations, patchScores: out.patchScores,
            weightsForTopClass: classWeights[top], dominantPatches: Array(repeating: nil, count: basis.count),
            additivityError: out.additivityError, orthogonalityError: out.orthogonalityError
        )
    }

    private static func runSOP(
        request: VisionConceptRequest, patches: [[Double]], classTargets: [[Double]]
    ) throws(BasaltError) -> VisionConceptHeadResult {
        let gCount = min(request.numGroups, patches.count)
        let masks = (0 ..< gCount).map { g in
            patches.indices.map { idx in idx % gCount == g ? 1.0 : 0.0 }
        }
        let groupWeights = [Double](repeating: 1.0 / Double(gCount), count: gCount)
        let agg = SumOfPartsAggregator(groupMasks: masks, groupWeights: groupWeights, classWeights: classTargets)
        let out = try agg.aggregate(patches: patches)
        let top = out.logits.indices.max { out.logits[$0] < out.logits[$1] } ?? 0
        return VisionConceptHeadResult(
            logits: out.logits, conceptScores: out.groupLogits[top], patchScores: out.patchScores,
            weightsForTopClass: groupWeights, dominantPatches: Array(repeating: nil, count: gCount),
            additivityError: out.additivityError
        )
    }
}
