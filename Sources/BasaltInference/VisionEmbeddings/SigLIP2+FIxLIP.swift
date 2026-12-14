import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXEmbedders
import BasaltCore

extension EmbeddingService: CrossModalAttributing {
    public func attributeCrossModal(
        _ request: CrossModalAttributionRequest,
        yieldingTo gate: GenerationGate? = nil
    ) async throws(BasaltError) -> CrossModalAttributionReport {
        guard let backend else {
            throw .invalidRequestStructure(details: "no embedding model is loaded; start serve with --embedding-model")
        }
        guard case .vision(let vision) = backend else {
            throw .invalidRequestStructure(details: "cross-modal attribution requires a SigLIP-2 dual-encoder model")
        }
        return try await vision.attributeCrossModal(request, yieldingTo: gate)
    }
}

extension BesideDecodeEmbeddingEngine: CrossModalAttributing {
    public func attributeCrossModal(
        _ request: CrossModalAttributionRequest,
        yieldingTo _: GenerationGate? = nil
    ) async throws(BasaltError) -> CrossModalAttributionReport {
        guard let attributing = inner as? any CrossModalAttributing else {
            throw .invalidRequestStructure(details: "the loaded embedding backend does not support cross-modal attribution")
        }
        return try await attributing.attributeCrossModal(request, yieldingTo: nil)
    }
}

struct SigLIP2PreparedPatchCache {
    let originalTokens: MLXArray
    let baselineTokens: MLXArray
    let cellOfPatch: [Int]
    let gridRows: Int
    let gridCols: Int
    let nativePatchCount: Int
}

struct SigLIP2SpanTokenTemplate {
    let leadingBOS: Int?
    let trailingEOS: Int?
    let spanTokens: [[Int]]
    let padTokenId: Int
    let maxLength: Int
    let useAttentionMask: Bool

    func encoded(mask: UInt64) -> (ids: [Int32], attentionMask: [Int32]?) {
        var ids: [Int32] = []
        var attn: [Int32] = []
        ids.reserveCapacity(maxLength)
        attn.reserveCapacity(maxLength)
        if let bos = leadingBOS {
            ids.append(Int32(bos))
            attn.append(1)
        }
        for (index, tokens) in spanTokens.enumerated() {
            let active = (mask & (UInt64(1) << index)) != 0
            for token in tokens {
                ids.append(Int32(active ? token : padTokenId))
                attn.append(active ? 1 : 0)
            }
        }
        var hasActiveOrEOS = attn.contains(1)
        if let eos = trailingEOS {
            ids.append(Int32(eos))
            attn.append(1)
            hasActiveOrEOS = true
        }
        while ids.count < maxLength {
            ids.append(Int32(padTokenId))
            attn.append(0)
        }
        if !hasActiveOrEOS, !attn.isEmpty {
            attn[attn.count - 1] = 1
        }
        return (ids, useAttentionMask ? attn : nil)
    }
}

private struct SigLIP2ObjectiveScorer {
    let objective: CrossModalScoreObjective
    let logitScale: Double
    let logitBias: Double

    func score(image: [Float], text: [Float]) throws(BasaltError) -> Double {
        guard !image.isEmpty, image.count == text.count else {
            throw .invalidRequestStructure(details: "vlm_attribution: mismatched embedding dimensions")
        }
        let cos = Double(EmbeddingMath.cosineSimilarity(image, text))
        let value: Double
        switch objective {
        case .cosine:
            value = cos
        case .calibratedLogit:
            value = cos * exp(logitScale) + logitBias
        case .calibratedProbability:
            let logit = cos * exp(logitScale) + logitBias
            value = 1.0 / (1.0 + exp(-logit))
        case .vlmLogitMargin:
            throw .invalidRequestStructure(details: "vlm_attribution: vlm_logit_margin is not supported on SigLIP-2")
        }
        guard value.isFinite else { throw .nonFiniteLogits }
        return value
    }

    func scoreCoalitions(
        _ coalitions: [CrossModalCoalition],
        imageVectors: [UInt64: [Float]],
        textVectors: [UInt64: [Float]]
    ) throws(BasaltError) -> [Double] {
        var out: [Double] = []
        out.reserveCapacity(coalitions.count)
        for coalition in coalitions {
            guard let iv = imageVectors[coalition.imageMask], let tv = textVectors[coalition.textMask] else {
                throw .inferenceError("vlm_attribution: missing cached coalition embedding")
            }
            out.append(try score(image: iv, text: tv))
        }
        return out
    }
}

private struct SigLIP2CurveEvalContext {
    let scorer: SigLIP2ObjectiveScorer
    let net: SigLIP2Model
    let cache: SigLIP2PreparedPatchCache
}

private struct SigLIP2CurveResult {
    let deletion: [CrossModalCurvePoint]
    let insertion: [CrossModalCurvePoint]
    let deletionAUC: Double?
    let insertionAUC: Double?
}

private struct SigLIP2ReportSummary {
    let modelId: String
    let request: CrossModalAttributionRequest
    let objective: CrossModalScoreObjective
    let spans: [CrossModalTextSpan]
    let gridRows: Int
    let gridCols: Int
    let coalitionCount: Int
    let uniqueImages: Int
    let uniqueTexts: Int
    let emptyScore: Double
    let fullScore: Double
}

private enum SigLIP2FIxLIPBuilder {
    static func buildPatchCache(
        net: SigLIP2Model,
        prepared: PreparedVisionImage,
        requestedRows: Int,
        requestedCols: Int
    ) -> SigLIP2PreparedPatchCache {
        let rows = max(1, min(requestedRows, prepared.gridHeight))
        let cols = max(1, min(requestedCols, prepared.gridWidth))
        let baseline = PreparedVisionImage(
            pixelValuesHWC: zeros(like: prepared.pixelValuesHWC),
            gridHeight: prepared.gridHeight,
            gridWidth: prepared.gridWidth
        )
        let originalTokens = net.visionModel.embeddings.encodeSingle(prepared)
        let baselineTokens = net.visionModel.embeddings.encodeSingle(baseline)
        eval(originalTokens, baselineTokens)
        var cellOfPatch: [Int] = []
        cellOfPatch.reserveCapacity(prepared.gridHeight * prepared.gridWidth)
        for py in 0 ..< prepared.gridHeight {
            let cellRow = min(rows - 1, (py * rows) / prepared.gridHeight)
            for px in 0 ..< prepared.gridWidth {
                let cellCol = min(cols - 1, (px * cols) / prepared.gridWidth)
                cellOfPatch.append(cellRow * cols + cellCol)
            }
        }
        return SigLIP2PreparedPatchCache(
            originalTokens: originalTokens,
            baselineTokens: baselineTokens,
            cellOfPatch: cellOfPatch,
            gridRows: rows,
            gridCols: cols,
            nativePatchCount: prepared.gridHeight * prepared.gridWidth
        )
    }

    static func buildSpanTemplate(
        text: String,
        spans: [CrossModalTextSpan],
        tokenizer: any MLXLMCommon.Tokenizer,
        runtime: SigLIPTextRuntimeConfig
    ) throws(BasaltError) -> SigLIP2SpanTokenTemplate {
        let withSpecial = tokenizer.encode(text: text, addSpecialTokens: true)
        let withoutSpecial = tokenizer.encode(text: text, addSpecialTokens: false)
        var leadingBOS: Int?
        var trailingEOS: Int?
        if withSpecial.count > withoutSpecial.count {
            if let first = withSpecial.first, first != withoutSpecial.first { leadingBOS = first }
            if let last = withSpecial.last, last != withoutSpecial.last { trailingEOS = last }
        }
        var spanTokens: [[Int]] = []
        spanTokens.reserveCapacity(spans.count)
        var total = (leadingBOS == nil ? 0 : 1) + (trailingEOS == nil ? 0 : 1)
        for span in spans {
            let encoded = tokenizer.encode(text: span.text, addSpecialTokens: false)
            let tokens = encoded.isEmpty ? [runtime.padTokenId] : encoded
            total += tokens.count
            spanTokens.append(tokens)
        }
        guard total <= runtime.maxPositionEmbeddings else {
            throw .contextLengthExceeded(maxTokens: runtime.maxPositionEmbeddings, requested: total)
        }
        return SigLIP2SpanTokenTemplate(
            leadingBOS: leadingBOS,
            trailingEOS: trailingEOS,
            spanTokens: spanTokens,
            padTokenId: runtime.padTokenId,
            maxLength: runtime.maxPositionEmbeddings,
            useAttentionMask: runtime.useAttentionMask
        )
    }

    static func encodeCachedImageMasks(
        _ masks: [UInt64],
        net: SigLIP2Model,
        cache: SigLIP2PreparedPatchCache
    ) throws(BasaltError) -> [[Float]] {
        let batchCount = masks.count
        let patchCount = cache.nativePatchCount
        var flags: [Bool] = []
        flags.reserveCapacity(batchCount * patchCount)
        for mask in masks {
            for cell in cache.cellOfPatch {
                flags.append((mask & (UInt64(1) << cell)) != 0)
            }
        }
        let maskArray = MLXArray(flags, [batchCount, patchCount, 1])
        let blended = MLX.where(
            maskArray,
            cache.originalTokens.expandedDimensions(axis: 0),
            cache.baselineTokens.expandedDimensions(axis: 0)
        )
        let encoded = net.visionModel.encoder(blended, mask: .none)
        let normed = net.visionModel.postLayerNorm(encoded)
        let pooled = net.visionModel.head(normed, mask: .none)
        return try extractFiniteNormalizedRows(pooled, count: batchCount)
    }

    static func encodeMaskedTexts(
        _ masks: [UInt64],
        net: SigLIP2Model,
        template: SigLIP2SpanTokenTemplate
    ) throws(BasaltError) -> [[Float]] {
        var flatIds: [Int32] = []
        flatIds.reserveCapacity(masks.count * template.maxLength)
        var flatAttn: [Int32] = []
        if template.useAttentionMask { flatAttn.reserveCapacity(masks.count * template.maxLength) }
        for mask in masks {
            let encoded = template.encoded(mask: mask)
            flatIds.append(contentsOf: encoded.ids)
            if let attn = encoded.attentionMask { flatAttn.append(contentsOf: attn) }
        }
        let ids = MLXArray(flatIds, [masks.count, template.maxLength])
        let attnMask = template.useAttentionMask ? MLXArray(flatAttn, [masks.count, template.maxLength]) : nil
        let pooled = net.encodeText(inputIds: ids, attentionMask: attnMask)
        return try extractFiniteNormalizedRows(pooled, count: masks.count)
    }

    static func extractFiniteNormalizedRows(_ pooled: MLXArray, count: Int) throws(BasaltError) -> [[Float]] {
        let normalized = pooled.asType(.float32).MLXEmbedders::l2Normalized()
        eval(normalized)
        let width = normalized.dim(1)
        let flat = normalized.asArray(Float.self)
        guard flat.allSatisfy(\.isFinite) else { throw .nonFiniteLogits }
        return (0 ..< count).map { row in
            Array(flat[row * width ..< (row + 1) * width])
        }
    }

    static func encodePixelMaskedReference(
        _ masks: [UInt64],
        net: SigLIP2Model,
        prepared: PreparedVisionImage,
        grid: (rows: Int, cols: Int, patchSize: Int)
    ) throws(BasaltError) -> [[Float]] {
        let h = prepared.pixelValuesHWC.dim(0)
        let w = prepared.pixelValuesHWC.dim(1)
        let rows = max(1, min(grid.rows, prepared.gridHeight))
        let cols = max(1, min(grid.cols, prepared.gridWidth))
        let zeroPixels = zeros(like: prepared.pixelValuesHWC)
        var out: [[Float]] = []
        out.reserveCapacity(masks.count)
        for mask in masks {
            var keep: [Bool] = []
            keep.reserveCapacity(h * w)
            for y in 0 ..< h {
                let py = min(prepared.gridHeight - 1, y / grid.patchSize)
                let cellRow = min(rows - 1, (py * rows) / prepared.gridHeight)
                for x in 0 ..< w {
                    let px = min(prepared.gridWidth - 1, x / grid.patchSize)
                    let cellCol = min(cols - 1, (px * cols) / prepared.gridWidth)
                    keep.append((mask & (UInt64(1) << (cellRow * cols + cellCol))) != 0)
                }
            }
            let masked = MLX.where(MLXArray(keep, [h, w, 1]), prepared.pixelValuesHWC, zeroPixels)
            let item = PreparedVisionImage(
                pixelValuesHWC: masked, gridHeight: prepared.gridHeight, gridWidth: prepared.gridWidth)
            let row = try extractFiniteNormalizedRows(net.encodeImages([item]), count: 1)[0]
            out.append(row)
        }
        return out
    }

    static func readCalibration(net: SigLIP2Model) -> (scale: Double, bias: Double) {
        let scaleArr = net.logitScale.asType(.float32)
        let biasArr = net.logitBias.asType(.float32)
        eval(scaleArr, biasArr)
        return (Double(scaleArr.asArray(Float.self).first ?? 0), Double(biasArr.asArray(Float.self).first ?? 0))
    }

    static func buildReport(
        summary: SigLIP2ReportSummary,
        estimate: CrossModalProxyEstimate,
        curves: SigLIP2CurveResult
    ) -> CrossModalAttributionReport {
        var report = CrossModalAttributionReport(
            backend: .siglip2, modelId: summary.modelId, method: summary.request.method,
            objective: summary.objective, gridRows: summary.gridRows, gridCols: summary.gridCols)
        report.exact = summary.request.exact
        report.maskProb = summary.request.maskProb
        report.coalitionCount = summary.coalitionCount
        report.uniqueImageEvaluations = summary.uniqueImages
        report.uniqueTextEvaluations = summary.uniqueTexts
        report.emptyScore = summary.emptyScore
        report.fullScore = summary.fullScore
        report.textSpans = summary.spans
        report.imagePatchScores = estimate.imageScores
        report.textSpanScores = estimate.textScores
        report.crossModalMatrix = estimate.crossModalMatrix
        report.topInteractions = CrossModalBanzhafSolver.rankedInteractions(
            matrix: estimate.crossModalMatrix, spans: summary.spans,
            gridCols: summary.gridCols, limit: summary.request.topInteractions)
        report.heatmap = CrossModalBanzhafSolver.normalizedHeatmap(
            imageScores: estimate.imageScores, gridRows: summary.gridRows, gridCols: summary.gridCols)
        report.deletionCurve = curves.deletion
        report.insertionCurve = curves.insertion
        report.deletionAUC = curves.deletionAUC
        report.insertionAUC = curves.insertionAUC
        report.surrogateR2 = estimate.surrogateR2
        return report
    }
}

extension VisionEmbeddingContainer {
    package func encodeCachedAndPixelMaskedForTest(
        image: ImageInput,
        masks: [UInt64],
        gridRows: Int,
        gridCols: Int
    ) throws(BasaltError) -> (cached: [[Float]], pixelMasked: [[Float]]) {
        guard case .siglip2(let net, _, _) = model else {
            throw .invalidRequestStructure(details: "expected siglip2 model")
        }
        let prepared = try VisionImagePreprocessor.preprocess(image, config: preprocessor)
        let cache = SigLIP2FIxLIPBuilder.buildPatchCache(
            net: net, prepared: prepared, requestedRows: gridRows, requestedCols: gridCols)
        let cached = try SigLIP2FIxLIPBuilder.encodeCachedImageMasks(masks, net: net, cache: cache)
        let pixelMasked = try SigLIP2FIxLIPBuilder.encodePixelMaskedReference(
            masks, net: net, prepared: prepared, grid: (gridRows, gridCols, preprocessor.patchSize))
        return (cached, pixelMasked)
    }

    package static func encodeCachedImageMasksForTest(
        _ masks: [UInt64],
        net: SigLIP2Model,
        prepared: PreparedVisionImage,
        gridRows: Int,
        gridCols: Int
    ) throws(BasaltError) -> [[Float]] {
        let cache = SigLIP2FIxLIPBuilder.buildPatchCache(
            net: net, prepared: prepared, requestedRows: gridRows, requestedCols: gridCols)
        return try SigLIP2FIxLIPBuilder.encodeCachedImageMasks(masks, net: net, cache: cache)
    }

    func attributeCrossModal(
        _ request: CrossModalAttributionRequest,
        yieldingTo gate: GenerationGate?
    ) async throws(BasaltError) -> CrossModalAttributionReport {
        guard case .siglip2(let net, let textRuntime, let tokenizer) = model else {
            throw .invalidRequestStructure(details: "cross-modal attribution requires a SigLIP-2 dual-encoder model; '\(modelId)' is vision-only")
        }
        guard let tokenizer else {
            throw .invalidRequestStructure(details: "'\(modelId)' was loaded without tokenizer files; include tokenizer.json for cross-modal attribution")
        }
        try request.validate(for: .siglip2)
        let spans = try request.resolvedSpans()
        let prepared = try VisionImagePreprocessor.preprocess(request.image, config: preprocessor)
        let patchCache = SigLIP2FIxLIPBuilder.buildPatchCache(
            net: net, prepared: prepared, requestedRows: request.gridRows, requestedCols: request.gridCols)
        let template = try SigLIP2FIxLIPBuilder.buildSpanTemplate(
            text: request.text, spans: spans, tokenizer: tokenizer, runtime: textRuntime)
        let nImg = patchCache.gridRows * patchCache.gridCols
        let nTxt = spans.count
        let objective = request.resolvedObjective(for: .siglip2)
        let coalitions = request.exact
            ? CrossModalCoalitionSampler.exactCoalitions(imageCount: nImg, textCount: nTxt)
            : CrossModalCoalitionSampler.sampleCoalitions(
                imageCount: nImg, textCount: nTxt, budget: request.budget, maskProb: request.maskProb, seed: request.seed)
        let fullImg = CrossModalCoalitionSampler.fullMask(count: nImg)
        let fullTxt = CrossModalCoalitionSampler.fullMask(count: nTxt)
        let dedup = CrossModalCoalitionSampler.deduplicate(
            coalitions: coalitions, extraImageMasks: [0, fullImg], extraTextMasks: [0, fullTxt])
        var imageVectors = try await evaluateImageMasks(dedup.uniqueImageMasks, net: net, cache: patchCache, yieldingTo: gate)
        let textVectors = try await evaluateTextMasks(dedup.uniqueTextMasks, net: net, template: template, yieldingTo: gate)
        let cal = SigLIP2FIxLIPBuilder.readCalibration(net: net)
        let scorer = SigLIP2ObjectiveScorer(objective: objective, logitScale: cal.scale, logitBias: cal.bias)
        let values = try scorer.scoreCoalitions(coalitions, imageVectors: imageVectors, textVectors: textVectors)
        let emptyScore = try scorer.score(image: imageVectors[0] ?? [], text: textVectors[0] ?? [])
        let fullScore = try scorer.score(image: imageVectors[fullImg] ?? [], text: textVectors[fullTxt] ?? [])
        let dataset = CrossModalCoalitionDataset(
            imagePlayerCount: nImg, textPlayerCount: nTxt, maskProb: request.maskProb,
            coalitions: coalitions, values: values, anchors: CrossModalAnchors(empty: emptyScore, full: fullScore))
        let estimate = try CrossModalBanzhafSolver.solve(
            dataset: dataset, method: request.method, exact: request.exact,
            surrogate: CrossModalProxySHAPSurrogate(applyMSRResidual: request.applyMSRResidual))
        let evalContext = SigLIP2CurveEvalContext(scorer: scorer, net: net, cache: patchCache)
        let curves = try await computeCurves(
            imageScores: estimate.imageScores, curveSteps: request.curveSteps, fullTextVector: textVectors[fullTxt] ?? [],
            evalContext: evalContext, imageVectors: &imageVectors, yieldingTo: gate)
        let summary = SigLIP2ReportSummary(
            modelId: modelId, request: request, objective: objective, spans: spans,
            gridRows: patchCache.gridRows, gridCols: patchCache.gridCols,
            coalitionCount: coalitions.count, uniqueImages: imageVectors.count, uniqueTexts: textVectors.count,
            emptyScore: emptyScore, fullScore: fullScore)
        return SigLIP2FIxLIPBuilder.buildReport(summary: summary, estimate: estimate, curves: curves)
    }
}

private extension VisionEmbeddingContainer {
    func evaluateImageMasks(
        _ masks: [UInt64],
        net: SigLIP2Model,
        cache: SigLIP2PreparedPatchCache,
        yieldingTo gate: GenerationGate?
    ) async throws(BasaltError) -> [UInt64: [Float]] {
        let batchLimit = preprocessor.isNaFlex ? 8 : 16
        var vectors: [UInt64: [Float]] = [:]
        vectors.reserveCapacity(masks.count)
        var offset = 0
        var batchIndex = 0
        while offset < masks.count {
            do { try Task.checkCancellation() } catch { throw BasaltError.cancelled }
            var take = min(batchLimit, masks.count - offset)
            if let gate, await !gate.idle(within: EmbeddingService.generationWait), take > 1 { take = 1 }
            let slice = Array(masks[offset ..< (offset + take)])
            let rows = try SigLIP2FIxLIPBuilder.encodeCachedImageMasks(slice, net: net, cache: cache)
            for (i, mask) in slice.enumerated() { vectors[mask] = rows[i] }
            offset += take
            batchIndex += 1
            if batchIndex % 8 == 0 { Memory.clearCache() }
        }
        return vectors
    }

    func evaluateTextMasks(
        _ masks: [UInt64],
        net: SigLIP2Model,
        template: SigLIP2SpanTokenTemplate,
        yieldingTo gate: GenerationGate?
    ) async throws(BasaltError) -> [UInt64: [Float]] {
        let batchLimit = 32
        var vectors: [UInt64: [Float]] = [:]
        vectors.reserveCapacity(masks.count)
        var offset = 0
        var batchIndex = 0
        while offset < masks.count {
            do { try Task.checkCancellation() } catch { throw BasaltError.cancelled }
            var take = min(batchLimit, masks.count - offset)
            if let gate, await !gate.idle(within: EmbeddingService.generationWait), take > 1 { take = 1 }
            let slice = Array(masks[offset ..< (offset + take)])
            let rows = try SigLIP2FIxLIPBuilder.encodeMaskedTexts(slice, net: net, template: template)
            for (i, mask) in slice.enumerated() { vectors[mask] = rows[i] }
            offset += take
            batchIndex += 1
            if batchIndex % 8 == 0 { Memory.clearCache() }
        }
        return vectors
    }

    func computeCurves(
        imageScores: [Double],
        curveSteps: Int,
        fullTextVector: [Float],
        evalContext: SigLIP2CurveEvalContext,
        imageVectors: inout [UInt64: [Float]],
        yieldingTo gate: GenerationGate?
    ) async throws(BasaltError) -> SigLIP2CurveResult {
        let schedule = CrossModalBanzhafSolver.curveSchedule(imageScores: imageScores, curveSteps: curveSteps)
        let missing = Array(Set((schedule.deletion + schedule.insertion).map(\.mask).filter { imageVectors[$0] == nil }))
        if !missing.isEmpty {
            let extra = try await evaluateImageMasks(missing, net: evalContext.net, cache: evalContext.cache, yieldingTo: gate)
            for (k, v) in extra { imageVectors[k] = v }
        }
        var deletion: [CrossModalCurvePoint] = []
        for entry in schedule.deletion {
            let s = try evalContext.scorer.score(image: imageVectors[entry.mask] ?? [], text: fullTextVector)
            deletion.append(CrossModalCurvePoint(fraction: entry.fraction, maskedPatches: entry.masked, score: s))
        }
        var insertion: [CrossModalCurvePoint] = []
        for entry in schedule.insertion {
            let s = try evalContext.scorer.score(image: imageVectors[entry.mask] ?? [], text: fullTextVector)
            insertion.append(CrossModalCurvePoint(fraction: entry.fraction, maskedPatches: entry.masked, score: s))
        }
        return SigLIP2CurveResult(
            deletion: deletion,
            insertion: insertion,
            deletionAUC: try CrossModalBanzhafSolver.trapezoidalAUC(deletion),
            insertionAUC: try CrossModalBanzhafSolver.trapezoidalAUC(insertion)
        )
    }
}
