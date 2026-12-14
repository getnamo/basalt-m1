import Foundation

public enum CrossModalAttributionLimits {
    public static let maxImageBytes = ImageInput.maxBytes
    public static let minImageDimension = 1
    public static let maxImageDimension = 16_384
    public static let maxImagePixels = ImageInput.maxPixels
    public static let gridAxisRange = 1 ... 14
    public static let maxGridCellsSigLIP = 64
    public static let maxGridCellsVLM = 16
    public static let textSpanRange = 1 ... 32
    public static let maxPlayersSigLIP = 64
    public static let maxPlayersVLM = 24
    public static let maxExactPlayers = 12
    public static let budgetRangeSigLIP = 16 ... 4_096
    public static let budgetRangeVLM = 16 ... 256
    public static let maskProbRange = 0.05 ... 0.95
    public static let curveStepsRange = 0 ... 32
    public static let topInteractionsRange = 1 ... 128

    public static func maxGridCells(for backend: CrossModalAttributionBackend) -> Int {
        switch backend {
        case .siglip2: maxGridCellsSigLIP
        case .vlm: maxGridCellsVLM
        }
    }

    public static func maxPlayers(for backend: CrossModalAttributionBackend) -> Int {
        switch backend {
        case .siglip2: maxPlayersSigLIP
        case .vlm: maxPlayersVLM
        }
    }

    public static func budgetRange(for backend: CrossModalAttributionBackend) -> ClosedRange<Int> {
        switch backend {
        case .siglip2: budgetRangeSigLIP
        case .vlm: budgetRangeVLM
        }
    }
}

public enum CrossModalAttributionBackend: String, Sendable, Codable, Equatable, CaseIterable {
    case siglip2
    case vlm
}

public enum CrossModalAttributionMethod: String, Sendable, Codable, Equatable, CaseIterable {
    case fixlip
    case proxyshap
}

public enum CrossModalScoreObjective: String, Sendable, Codable, Equatable, CaseIterable {
    case cosine
    case calibratedLogit = "calibrated_logit"
    case calibratedProbability = "calibrated_probability"
    case vlmLogitMargin = "vlm_logit_margin"

    public static func defaultObjective(for backend: CrossModalAttributionBackend) -> CrossModalScoreObjective {
        switch backend {
        case .siglip2: .calibratedLogit
        case .vlm: .vlmLogitMargin
        }
    }

    public func isCompatible(with backend: CrossModalAttributionBackend) -> Bool {
        switch (backend, self) {
        case (.siglip2, .cosine), (.siglip2, .calibratedLogit), (.siglip2, .calibratedProbability):
            true
        case (.vlm, .vlmLogitMargin):
            true
        case (.siglip2, .vlmLogitMargin), (.vlm, .cosine), (.vlm, .calibratedLogit), (.vlm, .calibratedProbability):
            false
        }
    }
}

public struct CrossModalTextSpan: Sendable, Codable, Equatable {
    public let index: Int
    public let text: String
    public let utf8Start: Int
    public let utf8End: Int

    public init(index: Int, text: String, utf8Start: Int, utf8End: Int) {
        self.index = index
        self.text = text
        self.utf8Start = utf8Start
        self.utf8End = utf8End
    }
}

public enum CrossModalTextSpanSplitter {
    public static func split(_ text: String) -> [CrossModalTextSpan] {
        var spans: [CrossModalTextSpan] = []
        var cursor = text.startIndex
        while cursor < text.endIndex {
            while cursor < text.endIndex, text[cursor].isWhitespace {
                cursor = text.index(after: cursor)
            }
            guard cursor < text.endIndex else { break }
            let start = cursor
            while cursor < text.endIndex, !text[cursor].isWhitespace {
                cursor = text.index(after: cursor)
            }
            let utf8Start = text.utf8.distance(from: text.startIndex, to: start)
            let utf8End = text.utf8.distance(from: text.startIndex, to: cursor)
            spans.append(CrossModalTextSpan(
                index: spans.count,
                text: String(text[start ..< cursor]),
                utf8Start: utf8Start,
                utf8End: utf8End
            ))
        }
        return spans
    }

    public static func spans(from explicit: [String]) -> [CrossModalTextSpan] {
        var spans: [CrossModalTextSpan] = []
        spans.reserveCapacity(explicit.count)
        var offset = 0
        for raw in explicit {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            let byteLen = trimmed.utf8.count
            spans.append(CrossModalTextSpan(
                index: spans.count,
                text: trimmed,
                utf8Start: offset,
                utf8End: offset + byteLen
            ))
            offset += byteLen + 1
        }
        return spans
    }
}

public struct CrossModalPairInteraction: Sendable, Codable, Equatable {
    public let patchIndex: Int
    public let patchRow: Int
    public let patchCol: Int
    public let textSpanIndex: Int
    public let textSpan: String
    public let score: Double

    public init(
        patchIndex: Int,
        patchRow: Int,
        patchCol: Int,
        textSpanIndex: Int,
        textSpan: String,
        score: Double
    ) {
        self.patchIndex = patchIndex
        self.patchRow = patchRow
        self.patchCol = patchCol
        self.textSpanIndex = textSpanIndex
        self.textSpan = textSpan
        self.score = score
    }
}

public struct CrossModalCurvePoint: Sendable, Codable, Equatable {
    public let fraction: Double
    public let maskedPatches: Int
    public let score: Double

    public init(fraction: Double, maskedPatches: Int, score: Double) {
        self.fraction = fraction
        self.maskedPatches = maskedPatches
        self.score = score
    }
}

public struct CrossModalAttributionRequest: Sendable, Codable, Equatable {
    public var image: ImageInput
    public var text: String
    public var textSpans: [String]? = nil
    public var gridRows: Int = 4
    public var gridCols: Int = 4
    public var method: CrossModalAttributionMethod = .fixlip
    public var objective: CrossModalScoreObjective? = nil
    public var exact: Bool = false
    public var budget: Int = 256
    public var maskProb: Double = 0.5
    public var seed: UInt64 = 0
    public var curveSteps: Int = 8
    public var topInteractions: Int = 16
    public var targetToken: String? = nil
    public var foilToken: String? = nil
    public var targetTokenID: Int? = nil
    public var foilTokenID: Int? = nil
    public var applyMSRResidual: Bool = true

    public init(
        image: ImageInput,
        text: String,
        gridRows: Int = 4,
        gridCols: Int = 4,
        method: CrossModalAttributionMethod = .fixlip,
        budget: Int = 256
    ) {
        self.image = image
        self.text = text
        self.gridRows = gridRows
        self.gridCols = gridCols
        self.method = method
        self.budget = budget
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        image = try c.decode(ImageInput.self, forKey: .image)
        text = try c.decode(String.self, forKey: .text)
        textSpans = try c.decodeIfPresent([String].self, forKey: .textSpans)
        gridRows = try c.decodeIfPresent(Int.self, forKey: .gridRows) ?? 4
        gridCols = try c.decodeIfPresent(Int.self, forKey: .gridCols) ?? 4
        method = try c.decodeIfPresent(CrossModalAttributionMethod.self, forKey: .method) ?? .fixlip
        objective = try c.decodeIfPresent(CrossModalScoreObjective.self, forKey: .objective)
        exact = try c.decodeIfPresent(Bool.self, forKey: .exact) ?? false
        budget = try c.decodeIfPresent(Int.self, forKey: .budget) ?? 256
        maskProb = try c.decodeIfPresent(Double.self, forKey: .maskProb) ?? 0.5
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 0
        curveSteps = try c.decodeIfPresent(Int.self, forKey: .curveSteps) ?? 8
        topInteractions = try c.decodeIfPresent(Int.self, forKey: .topInteractions) ?? 16
        targetToken = try c.decodeIfPresent(String.self, forKey: .targetToken)
        foilToken = try c.decodeIfPresent(String.self, forKey: .foilToken)
        targetTokenID = try c.decodeIfPresent(Int.self, forKey: .targetTokenID)
        foilTokenID = try c.decodeIfPresent(Int.self, forKey: .foilTokenID)
        applyMSRResidual = try c.decodeIfPresent(Bool.self, forKey: .applyMSRResidual) ?? true
    }
}

public extension CrossModalAttributionRequest {
    func resolvedObjective(for backend: CrossModalAttributionBackend) -> CrossModalScoreObjective {
        objective ?? CrossModalScoreObjective.defaultObjective(for: backend)
    }

    func resolvedSpans() throws(BasaltError) -> [CrossModalTextSpan] {
        let spans: [CrossModalTextSpan]
        if let explicit = textSpans {
            guard !explicit.isEmpty else {
                throw .invalidRequestStructure(details: "vlm_attribution: textSpans must not be empty when specified")
            }
            for span in explicit {
                guard !span.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                    throw .invalidRequestStructure(details: "vlm_attribution: every explicit textSpan must be non-empty")
                }
            }
            spans = CrossModalTextSpanSplitter.spans(from: explicit)
        } else {
            spans = CrossModalTextSpanSplitter.split(text)
        }
        guard CrossModalAttributionLimits.textSpanRange.contains(spans.count) else {
            throw .invalidRequestStructure(
                details: "vlm_attribution: text span count \(spans.count) must be in \(CrossModalAttributionLimits.textSpanRange.lowerBound)...\(CrossModalAttributionLimits.textSpanRange.upperBound)"
            )
        }
        return spans
    }

    func validate(for backend: CrossModalAttributionBackend) throws(BasaltError) {
        try validateMediaAndSpans(for: backend)
        try validateSamplingAndCurves(for: backend)
        try validateObjectiveAndTokens(for: backend)
    }

    private func validateMediaAndSpans(for backend: CrossModalAttributionBackend) throws(BasaltError) {
        guard !image.data.isEmpty else {
            throw .invalidRequestStructure(details: "vlm_attribution: image data must not be empty")
        }
        guard image.data.count <= CrossModalAttributionLimits.maxImageBytes else {
            throw .invalidRequestStructure(details: "vlm_attribution: image exceeds the 20 MiB limit")
        }
        try ImageInput.checkPixels(image.data)
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "vlm_attribution: text must not be empty")
        }
        let spans = try resolvedSpans()
        guard CrossModalAttributionLimits.gridAxisRange.contains(gridRows),
              CrossModalAttributionLimits.gridAxisRange.contains(gridCols) else {
            throw .invalidRequestStructure(details: "vlm_attribution: gridRows (\(gridRows)) and gridCols (\(gridCols)) must be in 1...14")
        }
        let gridCells = gridRows * gridCols
        let maxCells = CrossModalAttributionLimits.maxGridCells(for: backend)
        guard gridCells <= maxCells else {
            throw .invalidRequestStructure(details: "vlm_attribution: grid cell count \(gridCells) exceeds the \(backend.rawValue) cap of \(maxCells)")
        }
        let totalPlayers = gridCells + spans.count
        let maxPlayers = CrossModalAttributionLimits.maxPlayers(for: backend)
        guard totalPlayers <= maxPlayers else {
            throw .invalidRequestStructure(details: "vlm_attribution: total players \(totalPlayers) exceeds the \(backend.rawValue) cap of \(maxPlayers)")
        }
        if exact, totalPlayers > CrossModalAttributionLimits.maxExactPlayers {
            throw .invalidRequestStructure(details: "vlm_attribution: --exact requires total players <= \(CrossModalAttributionLimits.maxExactPlayers), got \(totalPlayers)")
        }
    }

    private func validateSamplingAndCurves(for backend: CrossModalAttributionBackend) throws(BasaltError) {
        if exact, method == .proxyshap {
            throw .invalidRequestStructure(details: "vlm_attribution: --exact conflicts with method 'proxyshap'; use method 'fixlip' for exact 2nd-order Banzhaf")
        }
        let range = CrossModalAttributionLimits.budgetRange(for: backend)
        if !exact {
            guard range.contains(budget) else {
                throw .invalidRequestStructure(details: "vlm_attribution: budget \(budget) must be in \(range.lowerBound)...\(range.upperBound) for \(backend.rawValue)")
            }
        } else if budget <= 0 {
            throw .invalidRequestStructure(details: "vlm_attribution: budget must be positive, got \(budget)")
        }
        guard maskProb.isFinite, CrossModalAttributionLimits.maskProbRange.contains(maskProb) else {
            throw .invalidRequestStructure(details: "vlm_attribution: maskProb must be finite and in 0.05...0.95")
        }
        guard CrossModalAttributionLimits.curveStepsRange.contains(curveSteps) else {
            throw .invalidRequestStructure(details: "vlm_attribution: curveSteps \(curveSteps) must be in 0...32")
        }
        guard CrossModalAttributionLimits.topInteractionsRange.contains(topInteractions) else {
            throw .invalidRequestStructure(details: "vlm_attribution: topInteractions \(topInteractions) must be in 1...128")
        }
    }

    private func validateObjectiveAndTokens(for backend: CrossModalAttributionBackend) throws(BasaltError) {
        let activeObjective = resolvedObjective(for: backend)
        guard activeObjective.isCompatible(with: backend) else {
            throw .invalidRequestStructure(details: "vlm_attribution: objective '\(activeObjective.rawValue)' is incompatible with backend '\(backend.rawValue)'")
        }
        switch backend {
        case .siglip2:
            if targetToken != nil || foilToken != nil || targetTokenID != nil || foilTokenID != nil {
                throw .invalidRequestStructure(details: "vlm_attribution: target/foil token parameters apply only to VLM backends, not SigLIP-2")
            }
        case .vlm:
            try validateTokenPair(token: targetToken, tokenID: targetTokenID, label: "target")
            try validateTokenPair(token: foilToken, tokenID: foilTokenID, label: "foil")
            if let tID = targetTokenID, let fID = foilTokenID, tID == fID {
                throw .invalidRequestStructure(details: "vlm_attribution: targetTokenID and foilTokenID must be distinct (\(tID))")
            }
        }
    }

    private func validateTokenPair(token: String?, tokenID: Int?, label: String) throws(BasaltError) {
        if token != nil && tokenID != nil {
            throw .invalidRequestStructure(details: "vlm_attribution: pass either \(label)Token or \(label)TokenID, not both")
        }
        if let tokenID {
            guard tokenID >= 0 else {
                throw .invalidRequestStructure(details: "vlm_attribution: \(label)TokenID must be non-negative, got \(tokenID)")
            }
            return
        }
        guard let token, !token.isEmpty else {
            throw .invalidRequestStructure(details: "vlm_attribution: VLM attribution requires \(label)Token or \(label)TokenID")
        }
    }
}

public struct CrossModalAttributionReport: Sendable, Codable, Equatable {
    public var backend: CrossModalAttributionBackend
    public var modelId: String
    public var method: CrossModalAttributionMethod
    public var objective: CrossModalScoreObjective
    public var exact: Bool = false
    public var gridRows: Int
    public var gridCols: Int
    public var maskProb: Double = 0.5
    public var coalitionCount: Int = 0
    public var uniqueImageEvaluations: Int = 0
    public var uniqueTextEvaluations: Int = 0
    public var emptyScore: Double = 0
    public var fullScore: Double = 0
    public var textSpans: [CrossModalTextSpan] = []
    public var imagePatchScores: [Double] = []
    public var textSpanScores: [Double] = []
    public var crossModalMatrix: [[Double]] = []
    public var topInteractions: [CrossModalPairInteraction] = []
    public var heatmap: [[Double]] = []
    public var deletionCurve: [CrossModalCurvePoint] = []
    public var insertionCurve: [CrossModalCurvePoint] = []
    public var deletionAUC: Double? = nil
    public var insertionAUC: Double? = nil
    public var surrogateR2: Double? = nil
    public var targetTokenID: Int? = nil
    public var foilTokenID: Int? = nil

    public init(
        backend: CrossModalAttributionBackend,
        modelId: String,
        method: CrossModalAttributionMethod,
        objective: CrossModalScoreObjective,
        gridRows: Int,
        gridCols: Int
    ) {
        self.backend = backend
        self.modelId = modelId
        self.method = method
        self.objective = objective
        self.gridRows = gridRows
        self.gridCols = gridCols
    }
}

public protocol CrossModalAttributing: Sendable {
    func attributeCrossModal(
        _ request: CrossModalAttributionRequest,
        yieldingTo gate: GenerationGate?
    ) async throws(BasaltError) -> CrossModalAttributionReport
}

public struct SplitMix64Generator: Sendable {
    private var state: UInt64

    public init(seed: UInt64) {
        self.state = seed
    }

    public mutating func nextUInt64() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    public mutating func nextUnitDouble() -> Double {
        Double(nextUInt64() >> 11) * (1.0 / 9_007_199_254_740_992.0)
    }
}

public struct DeduplicatedCoalitionMasks: Sendable, Equatable {
    public let uniqueImageMasks: [UInt64]
    public let uniqueTextMasks: [UInt64]
    public let imageIndexByMask: [UInt64: Int]
    public let textIndexByMask: [UInt64: Int]
}

public enum CrossModalCoalitionSampler {
    public static func fullMask(count: Int) -> UInt64 {
        guard count > 0 else { return 0 }
        return count >= 64 ? UInt64.max : ((UInt64(1) << count) - 1)
    }

    public static func exactCoalitions(imageCount: Int, textCount: Int) -> [CrossModalCoalition] {
        let d = imageCount + textCount
        let total = 1 << d
        let imgBitMask = fullMask(count: imageCount)
        var result: [CrossModalCoalition] = []
        result.reserveCapacity(total)
        for bits in 0 ..< total {
            let raw = UInt64(bits)
            result.append(CrossModalCoalition(imageMask: raw & imgBitMask, textMask: raw >> imageCount))
        }
        return result
    }

    public static func sampleCoalitions(
        imageCount: Int,
        textCount: Int,
        budget: Int,
        maskProb: Double,
        seed: UInt64
    ) -> [CrossModalCoalition] {
        var rng = SplitMix64Generator(seed: seed)
        var result: [CrossModalCoalition] = []
        result.reserveCapacity(budget)
        for _ in 0 ..< budget {
            var imgMask: UInt64 = 0
            for i in 0 ..< imageCount where rng.nextUnitDouble() < maskProb {
                imgMask |= UInt64(1) << i
            }
            var txtMask: UInt64 = 0
            for j in 0 ..< textCount where rng.nextUnitDouble() < maskProb {
                txtMask |= UInt64(1) << j
            }
            result.append(CrossModalCoalition(imageMask: imgMask, textMask: txtMask))
        }
        return result
    }

    public static func deduplicate(
        coalitions: [CrossModalCoalition],
        extraImageMasks: [UInt64] = [],
        extraTextMasks: [UInt64] = []
    ) -> DeduplicatedCoalitionMasks {
        var uniqueImages: [UInt64] = []
        var imageMap: [UInt64: Int] = [:]
        var uniqueTexts: [UInt64] = []
        var textMap: [UInt64: Int] = [:]
        func addImage(_ mask: UInt64) {
            if imageMap[mask] == nil {
                imageMap[mask] = uniqueImages.count
                uniqueImages.append(mask)
            }
        }
        func addText(_ mask: UInt64) {
            if textMap[mask] == nil {
                textMap[mask] = uniqueTexts.count
                uniqueTexts.append(mask)
            }
        }
        for m in extraImageMasks { addImage(m) }
        for m in extraTextMasks { addText(m) }
        for c in coalitions {
            addImage(c.imageMask)
            addText(c.textMask)
        }
        return DeduplicatedCoalitionMasks(
            uniqueImageMasks: uniqueImages,
            uniqueTextMasks: uniqueTexts,
            imageIndexByMask: imageMap,
            textIndexByMask: textMap
        )
    }
}
