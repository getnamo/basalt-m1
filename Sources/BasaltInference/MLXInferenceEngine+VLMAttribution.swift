import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import MLX
import MLXLMCommon
import MLXVLM
import BasaltCore

extension MLXInferenceEngine {
    public func runVLMAttribution(
        _ request: CrossModalAttributionRequest
    ) async throws(BasaltError) -> CrossModalAttributionReport {
        guard let container else {
            throw .inferenceHardwareFailure(reason: "MLX engine not initialized — call load() first")
        }
        try request.validate(for: .vlm)
        let spans = try request.resolvedSpans()
        let decoded = try VLMAttributionHelpers.prepareDecodedImage(request.image)
        let epoch = modelEpoch
        let meta = try await resolveVLMMetadata(request: request, container: container)
        guard modelEpoch == epoch else {
            throw .inferenceError("the model changed while VLM attribution was prepared; retry")
        }
        let rows = max(1, min(request.gridRows, decoded.height))
        let cols = max(1, min(request.gridCols, decoded.width))
        let nImg = rows * cols
        let nTxt = spans.count
        let coalitions = request.exact
            ? CrossModalCoalitionSampler.exactCoalitions(imageCount: nImg, textCount: nTxt)
            : CrossModalCoalitionSampler.sampleCoalitions(
                imageCount: nImg, textCount: nTxt, budget: request.budget, maskProb: request.maskProb, seed: request.seed)
        let fullImg = CrossModalCoalitionSampler.fullMask(count: nImg)
        let fullTxt = CrossModalCoalitionSampler.fullMask(count: nTxt)
        let emptyCoalition = CrossModalCoalition(imageMask: 0, textMask: 0)
        let fullCoalition = CrossModalCoalition(imageMask: fullImg, textMask: fullTxt)
        let uniqueCoalitions = VLMAttributionHelpers.deduplicatedCoalitions(coalitions + [emptyCoalition, fullCoalition])
        var cache = VLMAttributionScoreCache()
        let evalContext = VLMEvalContext(
            container: container, epoch: epoch, decoded: decoded, spans: spans,
            gridRows: rows, gridCols: cols, targetID: meta.targetID, foilID: meta.foilID)
        try await evaluateVLMCoalitions(uniqueCoalitions, context: evalContext, cache: &cache)
        let values = try coalitions.map { coalition throws(BasaltError) in
            guard let score = cache.scores[coalition] else { throw .inferenceError("vlm_attribution: missing coalition score") }
            return score
        }
        guard let emptyScore = cache.scores[emptyCoalition], let fullScore = cache.scores[fullCoalition] else {
            throw .inferenceError("vlm_attribution: missing anchor coalition scores")
        }
        let dataset = CrossModalCoalitionDataset(
            imagePlayerCount: nImg, textPlayerCount: nTxt, maskProb: request.maskProb,
            coalitions: coalitions, values: values, anchors: CrossModalAnchors(empty: emptyScore, full: fullScore))
        let estimate = try CrossModalBanzhafSolver.solve(
            dataset: dataset, method: request.method, exact: request.exact,
            surrogate: CrossModalProxySHAPSurrogate(applyMSRResidual: request.applyMSRResidual))
        let curves = try await evaluateVLMCurves(
            imageScores: estimate.imageScores, curveSteps: request.curveSteps, fullTextMask: fullTxt,
            context: evalContext, cache: &cache)
        guard modelEpoch == epoch else {
            throw .inferenceError("the model changed while VLM attribution ran; retry")
        }
        let summary = VLMReportSummary(
            modelId: meta.modelId, request: request, spans: spans,
            gridRows: rows, gridCols: cols, coalitionCount: coalitions.count,
            uniqueImages: cache.uniqueImageMasks.count, uniqueTexts: cache.uniqueTextMasks.count,
            emptyScore: emptyScore, fullScore: fullScore,
            targetTokenID: meta.targetID, foilTokenID: meta.foilID)
        return VLMAttributionHelpers.buildReport(summary: summary, estimate: estimate, curves: curves)
    }
}

private struct VLMEvalContext {
    let container: ModelContainer
    let epoch: ModelEpoch
    let decoded: DecodedImageBuffer
    let spans: [CrossModalTextSpan]
    let gridRows: Int
    let gridCols: Int
    let targetID: Int
    let foilID: Int
}

private struct VLMAttributionScoreCache {
    var scores: [CrossModalCoalition: Double] = [:]
    var uniqueImageMasks: Set<UInt64> = []
    var uniqueTextMasks: Set<UInt64> = []
    var evalCount: Int = 0
}

private struct VLMCurveBundle {
    let deletion: [CrossModalCurvePoint]
    let insertion: [CrossModalCurvePoint]
    let deletionAUC: Double?
    let insertionAUC: Double?
}

private struct VLMReportSummary {
    let modelId: String
    let request: CrossModalAttributionRequest
    let spans: [CrossModalTextSpan]
    let gridRows: Int
    let gridCols: Int
    let coalitionCount: Int
    let uniqueImages: Int
    let uniqueTexts: Int
    let emptyScore: Double
    let fullScore: Double
    let targetTokenID: Int
    let foilTokenID: Int
}

private extension MLXInferenceEngine {
    func resolveVLMMetadata(
        request: CrossModalAttributionRequest,
        container: ModelContainer
    ) async throws(BasaltError) -> (modelId: String, targetID: Int, foilID: Int) {
        let modelName = modelFacts.description.isEmpty ? modelDescription : modelFacts.description
        return try await Self.labRun(container, "VLM attribution") { context in
            guard context.model is any VLMModel else {
                throw BasaltError.invalidRequestStructure(
                    details: "vlm_attribution: the loaded model '\(context.configuration.name)' is not a vision-language model")
            }
            let targetID = try Self.resolveTokenID(
                id: request.targetTokenID, text: request.targetToken, label: "target", tokenizer: context.tokenizer)
            let foilID = try Self.resolveTokenID(
                id: request.foilTokenID, text: request.foilToken, label: "foil", tokenizer: context.tokenizer)
            guard targetID != foilID else {
                throw BasaltError.invalidRequestStructure(
                    details: "vlm_attribution: target and foil resolved to the same token ID \(targetID)")
            }
            let resolvedId = modelName.isEmpty ? context.configuration.name : modelName
            return (resolvedId, targetID, foilID)
        }
    }

    func evaluateVLMCoalitions(
        _ coalitions: [CrossModalCoalition],
        context: VLMEvalContext,
        cache: inout VLMAttributionScoreCache
    ) async throws(BasaltError) {
        let ordered = coalitions
            .filter { cache.scores[$0] == nil }
            .sorted { ($0.imageMask, $0.textMask) < ($1.imageMask, $1.textMask) }
        var currentImage: (mask: UInt64, image: CIImage)?
        for coalition in ordered where cache.scores[coalition] == nil {
            do { try Task.checkCancellation() } catch { throw BasaltError.cancelled }
            guard modelEpoch == context.epoch else {
                throw .inferenceError("the model changed while VLM attribution ran; retry")
            }
            let ciImage: CIImage
            if let existing = currentImage, existing.mask == coalition.imageMask {
                ciImage = existing.image
            } else {
                let built = try VLMAttributionHelpers.maskedCIImage(
                    decoded: context.decoded, mask: coalition.imageMask,
                    gridRows: context.gridRows, gridCols: context.gridCols)
                currentImage = (coalition.imageMask, built)
                ciImage = built
            }
            let prompt = VLMAttributionHelpers.maskedPrompt(spans: context.spans, mask: coalition.textMask)
            let userInput = UserInput(chat: [.user(prompt, images: [.ciImage(ciImage)])])
            let lmInput: LMInput
            do {
                lmInput = try await context.container.prepare(input: userInput)
            } catch {
                throw Self.labFailure(error, "VLM attribution")
            }
            guard modelEpoch == context.epoch else {
                throw .inferenceError("the model changed while VLM attribution ran; retry")
            }
            let targetID = context.targetID
            let foilID = context.foilID
            let margin: Double
            do {
                margin = try await context.container.performEvaluating(nonSendable: lmInput) { modelContext, input in
                    try withError {
                        try VLMAttributionHelpers.forwardLogitMargin(
                            model: modelContext.model, input: input, targetID: targetID, foilID: foilID)
                    }
                }
            } catch {
                throw Self.labFailure(error, "VLM attribution")
            }
            cache.scores[coalition] = margin
            cache.uniqueImageMasks.insert(coalition.imageMask)
            cache.uniqueTextMasks.insert(coalition.textMask)
            cache.evalCount += 1
            if cache.evalCount % 8 == 0 { Memory.clearCache() }
        }
    }

    func evaluateVLMCurves(
        imageScores: [Double],
        curveSteps: Int,
        fullTextMask: UInt64,
        context: VLMEvalContext,
        cache: inout VLMAttributionScoreCache
    ) async throws(BasaltError) -> VLMCurveBundle {
        let schedule = CrossModalBanzhafSolver.curveSchedule(imageScores: imageScores, curveSteps: curveSteps)
        let needed = VLMAttributionHelpers.deduplicatedCoalitions(
            (schedule.deletion + schedule.insertion).map { CrossModalCoalition(imageMask: $0.mask, textMask: fullTextMask) }
        )
        try await evaluateVLMCoalitions(needed, context: context, cache: &cache)
        var deletion: [CrossModalCurvePoint] = []
        for entry in schedule.deletion {
            let key = CrossModalCoalition(imageMask: entry.mask, textMask: fullTextMask)
            guard let score = cache.scores[key] else { throw .inferenceError("vlm_attribution: missing deletion curve score") }
            deletion.append(CrossModalCurvePoint(fraction: entry.fraction, maskedPatches: entry.masked, score: score))
        }
        var insertion: [CrossModalCurvePoint] = []
        for entry in schedule.insertion {
            let key = CrossModalCoalition(imageMask: entry.mask, textMask: fullTextMask)
            guard let score = cache.scores[key] else { throw .inferenceError("vlm_attribution: missing insertion curve score") }
            insertion.append(CrossModalCurvePoint(fraction: entry.fraction, maskedPatches: entry.masked, score: score))
        }
        return VLMCurveBundle(
            deletion: deletion,
            insertion: insertion,
            deletionAUC: try CrossModalBanzhafSolver.trapezoidalAUC(deletion),
            insertionAUC: try CrossModalBanzhafSolver.trapezoidalAUC(insertion)
        )
    }
}

package enum VLMAttributionHelpers {
    static func validateDecoded(_ decoded: DecodedImageBuffer) throws(BasaltError) {
        let maxDim = CrossModalAttributionLimits.maxImageDimension
        guard decoded.width >= 1, decoded.height >= 1, decoded.width <= maxDim, decoded.height <= maxDim else {
            throw .invalidRequestStructure(
                details: "vlm_attribution: image dimensions \(decoded.width)x\(decoded.height) exceed 1...\(maxDim)")
        }
        let product = decoded.width.multipliedReportingOverflow(by: decoded.height)
        guard !product.overflow, product.partialValue <= CrossModalAttributionLimits.maxImagePixels else {
            throw .invalidRequestStructure(details: "vlm_attribution: image exceeds 50 MP pixel limit")
        }
    }

    static func deduplicatedCoalitions(_ list: [CrossModalCoalition]) -> [CrossModalCoalition] {
        var seen: Set<CrossModalCoalition> = []
        var unique: [CrossModalCoalition] = []
        unique.reserveCapacity(list.count)
        for item in list where seen.insert(item).inserted {
            unique.append(item)
        }
        return unique
    }

    static func maskedPrompt(spans: [CrossModalTextSpan], mask: UInt64) -> String {
        let active = spans.enumerated().compactMap { index, span in
            (mask & (UInt64(1) << index)) != 0 ? span.text : nil
        }
        return active.isEmpty ? " " : active.joined(separator: " ")
    }

    static func maskedCIImage(
        decoded: DecodedImageBuffer,
        mask: UInt64,
        gridRows: Int,
        gridCols: Int
    ) throws(BasaltError) -> CIImage {
        let width = decoded.width
        let height = decoded.height
        let channels = decoded.channels
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0 ..< height {
            let cellRow = min(gridRows - 1, (y * gridRows) / height)
            for x in 0 ..< width {
                let cellCol = min(gridCols - 1, (x * gridCols) / width)
                let cell = cellRow * gridCols + cellCol
                let active = (mask & (UInt64(1) << cell)) != 0
                let dst = (y * width + x) * 4
                if active {
                    let src = (y * width + x) * channels
                    bytes[dst] = toByte(decoded.pixels[src])
                    bytes[dst + 1] = toByte(decoded.pixels[src + 1])
                    bytes[dst + 2] = toByte(decoded.pixels[src + 2])
                } else {
                    bytes[dst] = 128
                    bytes[dst + 1] = 128
                    bytes[dst + 2] = 128
                }
            }
        }
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
        guard let provider = CGDataProvider(data: Data(bytes) as CFData),
              let cgImage = CGImage(
                  width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                  bytesPerRow: width * 4, space: colorSpace, bitmapInfo: bitmapInfo,
                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
              ) else {
            throw .inferenceError("vlm_attribution: failed to construct masked CGImage")
        }
        return CIImage(cgImage: cgImage)
    }

    private static func toByte(_ value: Float) -> UInt8 {
        let clamped = max(0.0, min(1.0, value.isFinite ? value : 0.5))
        return UInt8((clamped * 255.0).rounded())
    }

    static func forwardLogitMargin(
        model: any LanguageModel,
        input: LMInput,
        targetID: Int,
        foilID: Int
    ) throws(BasaltError) -> Double {
        let cache: [KVCache]
        do {
            cache = try model.newCache(parameters: nil)
        } catch {
            throw .modelInferenceError(details: MLXInferenceEngine.briefly(error))
        }
        var state: LMOutput.State? = nil
        let prepared: PrepareResult
        do {
            prepared = try model.prepare(input, cache: cache, state: state, prefill: PrefillParameters())
        } catch {
            throw .modelInferenceError(details: MLXInferenceEngine.briefly(error))
        }
        let output: LMOutput
        switch prepared {
        case .logits(let out):
            state = out.state
            output = out
        case .tokens(let remaining):
            let out = model(remaining, cache: cache, state: state)
            state = out.state
            output = out
        }
        _ = state
        let logits = output.logits
        guard logits.dim(0) > 0, (logits.ndim == 2 || (logits.ndim == 3 && logits.dim(1) > 0)) else {
            throw .inferenceError("vlm_attribution: model returned empty or invalid logits shape \(logits.shape)")
        }
        let last = (logits.ndim == 3 ? logits[0, logits.dim(1) - 1] : logits[0]).asType(.float32)
        guard last.ndim == 1 else {
            throw .inferenceError("vlm_attribution: expected 1D final-token logits, got shape \(last.shape)")
        }
        let vocab = last.dim(0)
        guard (0 ..< vocab).contains(targetID), (0 ..< vocab).contains(foilID) else {
            throw .invalidRequestStructure(details: "vlm_attribution: token ID is outside vocabulary size \(vocab)")
        }
        let tArr = last[targetID]
        let fArr = last[foilID]
        eval(tArr, fArr)
        let margin = Double(tArr.item(Float.self)) - Double(fArr.item(Float.self))
        guard margin.isFinite else { throw .nonFiniteLogits }
        return margin
    }

    fileprivate static func buildReport(
        summary: VLMReportSummary,
        estimate: CrossModalProxyEstimate,
        curves: VLMCurveBundle
    ) -> CrossModalAttributionReport {
        var report = CrossModalAttributionReport(
            backend: .vlm, modelId: summary.modelId, method: summary.request.method,
            objective: .vlmLogitMargin, gridRows: summary.gridRows, gridCols: summary.gridCols)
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
        report.targetTokenID = summary.targetTokenID
        report.foilTokenID = summary.foilTokenID
        return report
    }
}

package extension VLMAttributionHelpers {
    static func prepareDecodedImage(_ image: ImageInput) throws(BasaltError) -> DecodedImageBuffer {
        let orientation = try inspectImageHeader(image.data)
        let rawDecoded = try ImagePNGCodec.decodePixels(image.data)
        try validateDecoded(rawDecoded)
        return orientDecoded(rawDecoded, orientation: orientation)
    }

    static func inspectImageHeader(_ data: Data) throws(BasaltError) -> UInt32 {
        guard !data.isEmpty,
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any] else {
            return 1
        }
        let maxDim = CrossModalAttributionLimits.maxImageDimension
        if let width = props[kCGImagePropertyPixelWidth] as? Int,
           let height = props[kCGImagePropertyPixelHeight] as? Int {
            guard width >= 1, height >= 1, width <= maxDim, height <= maxDim else {
                throw .invalidRequestStructure(
                    details: "vlm_attribution: image dimensions \(width)x\(height) exceed 1...\(maxDim)")
            }
            let product = width.multipliedReportingOverflow(by: height)
            guard !product.overflow, product.partialValue <= CrossModalAttributionLimits.maxImagePixels else {
                throw .invalidRequestStructure(details: "vlm_attribution: image exceeds 50 MP pixel limit")
            }
        }
        if let raw = props[kCGImagePropertyOrientation] as? UInt32, (1 ... 8).contains(raw) {
            return raw
        }
        if let raw = props[kCGImagePropertyOrientation] as? Int, (1 ... 8).contains(raw) {
            return UInt32(raw)
        }
        return 1
    }

    static func orientDecoded(_ decoded: DecodedImageBuffer, orientation: UInt32) -> DecodedImageBuffer {
        guard (2 ... 8).contains(orientation), decoded.width > 0, decoded.height > 0 else {
            return decoded
        }
        let w = decoded.width
        let h = decoded.height
        let c = decoded.channels
        let outW = (5 ... 8).contains(orientation) ? h : w
        let outH = (5 ... 8).contains(orientation) ? w : h
        var out = [Float](repeating: 0, count: outW * outH * c)
        for ny in 0 ..< outH {
            for nx in 0 ..< outW {
                let (ox, oy) = sourceCoord(nx: nx, ny: ny, width: w, height: h, orientation: orientation)
                let src = (oy * w + ox) * c
                let dst = (ny * outW + nx) * c
                for ch in 0 ..< c {
                    out[dst + ch] = decoded.pixels[src + ch]
                }
            }
        }
        return DecodedImageBuffer(
            width: outW, height: outH, channels: c, pixels: out, hasTransparency: decoded.hasTransparency)
    }

    private static func sourceCoord(nx: Int, ny: Int, width w: Int, height h: Int, orientation: UInt32) -> (Int, Int) {
        switch orientation {
        case 2: (w - 1 - nx, ny)
        case 3: (w - 1 - nx, h - 1 - ny)
        case 4: (nx, h - 1 - ny)
        case 5: (ny, nx)
        case 6: (ny, h - 1 - nx)
        case 7: (w - 1 - ny, h - 1 - nx)
        case 8: (w - 1 - ny, nx)
        default: (nx, ny)
        }
    }
}
