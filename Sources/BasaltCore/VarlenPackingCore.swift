import Foundation

public struct VarlenDocument: Sendable, Codable, Equatable {
    public var tokens: [Int32]
    public var targets: [Int32]?
    public var lossMask: [Float]?
    public var promptCount: Int

    public init(
        tokens: [Int32],
        targets: [Int32]? = nil,
        lossMask: [Float]? = nil,
        promptCount: Int = 0
    ) {
        self.tokens = tokens
        self.targets = targets
        self.lossMask = lossMask
        self.promptCount = promptCount
    }

    public init(tokens: [Int], promptCount: Int = 0) throws(BasaltError) {
        var converted: [Int32] = []
        converted.reserveCapacity(tokens.count)
        for token in tokens {
            guard let id = Int32(exactly: token) else {
                throw .invalidRequestStructure(details: "varlen: token id \(token) overflows Int32")
            }
            converted.append(id)
        }
        self.init(tokens: converted, targets: nil, lossMask: nil, promptCount: promptCount)
    }
}

public struct VarlenPackingOptions: Sendable, Codable, Equatable {
    public var shiftForCausalLM: Bool
    public var maxPackedTokens: Int?
    public var minPackedLength: Int
    public var padTokenId: Int32
    public var ignoreIndex: Int32

    public init(
        shiftForCausalLM: Bool = true,
        maxPackedTokens: Int? = nil,
        minPackedLength: Int = 0,
        padTokenId: Int32 = 0,
        ignoreIndex: Int32 = VarlenPackingCore.ignoreIndex
    ) {
        self.shiftForCausalLM = shiftForCausalLM
        self.maxPackedTokens = maxPackedTokens
        self.minPackedLength = minPackedLength
        self.padTokenId = padTokenId
        self.ignoreIndex = ignoreIndex
    }
}

public struct VarlenBlockMaskSpec: Sendable, Equatable {
    public let sequenceLength: Int
    public let activeTokenCount: Int
    public let cuSeqlens: [Int32]
    public let positionIds: [Int32]
    public let docIds: [Int32]
    public let maxSeqlen: Int

    public init(
        sequenceLength: Int,
        activeTokenCount: Int,
        cuSeqlens: [Int32],
        positionIds: [Int32],
        docIds: [Int32],
        maxSeqlen: Int
    ) {
        self.sequenceLength = sequenceLength
        self.activeTokenCount = activeTokenCount
        self.cuSeqlens = cuSeqlens
        self.positionIds = positionIds
        self.docIds = docIds
        self.maxSeqlen = maxSeqlen
    }

    public func isAllowed(queryIndex q: Int, keyIndex k: Int, slidingWindow: Int? = nil) -> Bool {
        guard q >= 0, q < sequenceLength, k >= 0, k < sequenceLength else { return false }
        let qDoc = docIds[q]
        if qDoc < 0 { return k == q }
        guard docIds[k] == qDoc, k <= q else { return false }
        if let slidingWindow, slidingWindow > 0 {
            return Int(positionIds[q] - positionIds[k]) < slidingWindow
        }
        return true
    }

    public func booleanCausalMask(slidingWindow: Int? = nil) -> [Bool] {
        var mask = [Bool](repeating: false, count: sequenceLength * sequenceLength)
        for q in 0 ..< sequenceLength {
            let rowBase = q * sequenceLength
            for k in 0 ... q {
                mask[rowBase + k] = isAllowed(queryIndex: q, keyIndex: k, slidingWindow: slidingWindow)
            }
        }
        return mask
    }

    public func additiveCausalMask(
        negativeInfinity: Float = -Float.greatestFiniteMagnitude,
        slidingWindow: Int? = nil
    ) -> [Float] {
        var mask = [Float](repeating: negativeInfinity, count: sequenceLength * sequenceLength)
        for q in 0 ..< sequenceLength {
            let rowBase = q * sequenceLength
            for k in 0 ... q where isAllowed(queryIndex: q, keyIndex: k, slidingWindow: slidingWindow) {
                mask[rowBase + k] = 0
            }
        }
        return mask
    }
}

public struct VarlenStateResetSpec: Sendable, Equatable {
    public let cuSeqlens: [Int32]
    public let resetPositions: [Int32]
    public let documentRanges: [Range<Int>]

    public var documentCount: Int { documentRanges.count }

    public init(cuSeqlens: [Int32]) {
        self.cuSeqlens = cuSeqlens
        let count = max(0, cuSeqlens.count - 1)
        self.resetPositions = Array(cuSeqlens.prefix(count))
        var ranges: [Range<Int>] = []
        ranges.reserveCapacity(count)
        for idx in 0 ..< count {
            let start = Int(cuSeqlens[idx])
            let end = Int(cuSeqlens[idx + 1])
            ranges.append(start ..< end)
        }
        self.documentRanges = ranges
    }
}

public struct PackedVarlenBatch: Sendable, Codable, Equatable {
    public let tokens: [Int32]
    public let targets: [Int32]
    public let lossMask: [Float]
    public let cuSeqlens: [Int32]
    public let positionIds: [Int32]
    public let docIds: [Int32]
    public let activeTokenCount: Int
    public let maxSeqlen: Int
    public var ignoreIndex: Int32 = VarlenPackingCore.ignoreIndex

    public var documentCount: Int { max(0, cuSeqlens.count - 1) }

    public var blockMaskSpec: VarlenBlockMaskSpec {
        VarlenBlockMaskSpec(
            sequenceLength: tokens.count,
            activeTokenCount: activeTokenCount,
            cuSeqlens: cuSeqlens,
            positionIds: positionIds,
            docIds: docIds,
            maxSeqlen: maxSeqlen
        )
    }

    public var stateResetSpec: VarlenStateResetSpec {
        VarlenStateResetSpec(cuSeqlens: cuSeqlens)
    }

    public func validate(prefix: String = "varlen", ignoreIndex: Int32? = nil) throws(BasaltError) {
        let total = tokens.count
        guard total > 0, targets.count == total, lossMask.count == total,
              positionIds.count == total, docIds.count == total else {
            throw .invalidRequestStructure(details: "\(prefix): packed arrays must be non-empty and equal length")
        }
        guard activeTokenCount > 0, activeTokenCount <= total else {
            throw .invalidRequestStructure(details: "\(prefix): activeTokenCount \(activeTokenCount) out of range 1...\(total)")
        }
        guard cuSeqlens.count >= 2, cuSeqlens.first == 0, cuSeqlens.last == Int32(activeTokenCount) else {
            throw .invalidRequestStructure(details: "\(prefix): cuSeqlens must start at 0 and end at activeTokenCount")
        }
        try validateDocumentSpans(prefix: prefix)
        try validatePaddingAndLossMask(prefix: prefix, ignoreIndex: ignoreIndex ?? self.ignoreIndex)
    }
}

extension PackedVarlenBatch {
    enum CodingKeys: String, CodingKey {
        case tokens, targets, lossMask, cuSeqlens, positionIds, docIds, activeTokenCount, maxSeqlen, ignoreIndex
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        tokens = try c.decode([Int32].self, forKey: .tokens)
        targets = try c.decode([Int32].self, forKey: .targets)
        lossMask = try c.decode([Float].self, forKey: .lossMask)
        cuSeqlens = try c.decode([Int32].self, forKey: .cuSeqlens)
        positionIds = try c.decode([Int32].self, forKey: .positionIds)
        docIds = try c.decode([Int32].self, forKey: .docIds)
        activeTokenCount = try c.decode(Int.self, forKey: .activeTokenCount)
        maxSeqlen = try c.decode(Int.self, forKey: .maxSeqlen)
        ignoreIndex = try c.decodeIfPresent(Int32.self, forKey: .ignoreIndex) ?? VarlenPackingCore.ignoreIndex
    }

    private func validateDocumentSpans(prefix: String) throws(BasaltError) {
        var computedMax = 0
        for docIdx in 0 ..< documentCount {
            let start = Int(cuSeqlens[docIdx])
            let end = Int(cuSeqlens[docIdx + 1])
            guard end > start else {
                throw .invalidRequestStructure(details: "\(prefix): cuSeqlens must be strictly increasing at doc \(docIdx)")
            }
            computedMax = max(computedMax, end - start)
            for pos in start ..< end {
                guard docIds[pos] == Int32(docIdx), positionIds[pos] == Int32(pos - start) else {
                    throw .invalidRequestStructure(details: "\(prefix): invalid docId or positionId at index \(pos)")
                }
            }
        }
        guard computedMax == maxSeqlen else {
            throw .invalidRequestStructure(details: "\(prefix): maxSeqlen \(maxSeqlen) disagrees with spans \(computedMax)")
        }
    }

    private func validatePaddingAndLossMask(prefix: String, ignoreIndex: Int32) throws(BasaltError) {
        for idx in 0 ..< tokens.count {
            let w = lossMask[idx]
            guard w.isFinite, w >= 0 else {
                throw .invalidRequestStructure(details: "\(prefix): lossMask[\(idx)] must be finite and non-negative")
            }
            if idx >= activeTokenCount {
                guard docIds[idx] == -1, positionIds[idx] == 0,
                      targets[idx] == ignoreIndex, w == 0 else {
                    throw .invalidRequestStructure(details: "\(prefix): padded slot \(idx) must have docId=-1, target=\(ignoreIndex), lossMask=0")
                }
            } else if targets[idx] == ignoreIndex, w != 0 {
                throw .invalidRequestStructure(details: "\(prefix): ignored target at \(idx) must have zero lossMask")
            }
        }
    }
}

public enum VarlenPackingCore {
    public static let ignoreIndex: Int32 = -100

    private struct PreparedDoc {
        let tokens: [Int32]
        let targets: [Int32]
        let lossMask: [Float]
    }

    private struct Accumulator {
        var tokens: [Int32] = []
        var targets: [Int32] = []
        var lossMask: [Float] = []
        var cuSeqlens: [Int32] = [0]
        var positionIds: [Int32] = []
        var docIds: [Int32] = []
        var maxSeqlen = 0

        mutating func append(_ doc: PreparedDoc, docIndex: Int, maxPacked: Int?, prefix: String) throws(BasaltError) {
            let len = doc.tokens.count
            let nextTotal = tokens.count + len
            guard nextTotal <= Int(Int32.max) else {
                throw .invalidRequestStructure(details: "\(prefix): packed sequence exceeds Int32.max")
            }
            if let maxPacked, nextTotal > maxPacked {
                throw .invalidRequestStructure(details: "\(prefix): packed tokens \(nextTotal) exceed maxPackedTokens \(maxPacked)")
            }
            tokens.append(contentsOf: doc.tokens)
            targets.append(contentsOf: doc.targets)
            lossMask.append(contentsOf: doc.lossMask)
            cuSeqlens.append(Int32(nextTotal))
            docIds.append(contentsOf: repeatElement(Int32(docIndex), count: len))
            for pos in 0 ..< len { positionIds.append(Int32(pos)) }
            maxSeqlen = max(maxSeqlen, len)
        }

        mutating func padIfNeeded(options: VarlenPackingOptions) {
            let padCount = max(0, options.minPackedLength - tokens.count)
            guard padCount > 0 else { return }
            tokens.append(contentsOf: repeatElement(options.padTokenId, count: padCount))
            targets.append(contentsOf: repeatElement(options.ignoreIndex, count: padCount))
            lossMask.append(contentsOf: repeatElement(Float(0), count: padCount))
            positionIds.append(contentsOf: repeatElement(Int32(0), count: padCount))
            docIds.append(contentsOf: repeatElement(Int32(-1), count: padCount))
        }
    }

    public static func pack(
        _ documents: [VarlenDocument],
        options: VarlenPackingOptions = VarlenPackingOptions(),
        prefix: String = "varlen"
    ) throws(BasaltError) -> PackedVarlenBatch {
        guard !documents.isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): cannot pack empty document list")
        }
        try validateOptions(options, prefix: prefix)
        var acc = Accumulator()
        for (docIdx, doc) in documents.enumerated() {
            let prepared = try prepareDocument(doc, docIndex: docIdx, options: options, prefix: prefix)
            try acc.append(prepared, docIndex: docIdx, maxPacked: options.maxPackedTokens, prefix: prefix)
        }
        let activeCount = acc.tokens.count
        acc.padIfNeeded(options: options)
        let batch = PackedVarlenBatch(
            tokens: acc.tokens,
            targets: acc.targets,
            lossMask: acc.lossMask,
            cuSeqlens: acc.cuSeqlens,
            positionIds: acc.positionIds,
            docIds: acc.docIds,
            activeTokenCount: activeCount,
            maxSeqlen: acc.maxSeqlen,
            ignoreIndex: options.ignoreIndex
        )
        try batch.validate(prefix: prefix, ignoreIndex: options.ignoreIndex)
        return batch
    }

    public static func packBins(
        _ documents: [VarlenDocument],
        maxTokensPerBin: Int,
        options: VarlenPackingOptions = VarlenPackingOptions(),
        prefix: String = "varlen"
    ) throws(BasaltError) -> [PackedVarlenBatch] {
        guard !documents.isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): cannot pack empty document list")
        }
        guard maxTokensPerBin >= 1 else {
            throw .invalidRequestStructure(details: "\(prefix): maxTokensPerBin must be >= 1")
        }
        try validateOptions(options, prefix: prefix)
        var bins: [[VarlenDocument]] = []
        var currentBin: [VarlenDocument] = []
        var currentLen = 0
        for (idx, doc) in documents.enumerated() {
            let docLen = try prepareDocument(doc, docIndex: idx, options: options, prefix: prefix).tokens.count
            guard docLen <= maxTokensPerBin else {
                throw .invalidRequestStructure(details: "\(prefix): document \(idx) length \(docLen) exceeds maxTokensPerBin \(maxTokensPerBin)")
            }
            if !currentBin.isEmpty && currentLen + docLen > maxTokensPerBin {
                bins.append(currentBin)
                currentBin = [doc]
                currentLen = docLen
            } else {
                currentBin.append(doc)
                currentLen += docLen
            }
        }
        if !currentBin.isEmpty { bins.append(currentBin) }
        var packedBins: [PackedVarlenBatch] = []
        packedBins.reserveCapacity(bins.count)
        for bin in bins {
            packedBins.append(try pack(bin, options: options, prefix: prefix))
        }
        return packedBins
    }

    private static func validateOptions(_ options: VarlenPackingOptions, prefix: String) throws(BasaltError) {
        guard options.minPackedLength >= 0 else {
            throw .invalidRequestStructure(details: "\(prefix): minPackedLength must be non-negative")
        }
        guard options.padTokenId >= 0 else {
            throw .invalidRequestStructure(details: "\(prefix): padTokenId must be non-negative")
        }
        if let maxPacked = options.maxPackedTokens, maxPacked < 1 {
            throw .invalidRequestStructure(details: "\(prefix): maxPackedTokens must be >= 1")
        }
    }

    private static func prepareDocument(
        _ doc: VarlenDocument,
        docIndex: Int,
        options: VarlenPackingOptions,
        prefix: String
    ) throws(BasaltError) -> PreparedDoc {
        guard !doc.tokens.isEmpty else {
            throw .invalidRequestStructure(details: "\(prefix): document \(docIndex) tokens cannot be empty")
        }
        guard doc.promptCount >= 0, doc.promptCount <= doc.tokens.count else {
            throw .invalidRequestStructure(details: "\(prefix): document \(docIndex) promptCount \(doc.promptCount) out of bounds")
        }
        guard doc.tokens.allSatisfy({ $0 >= 0 }) else {
            throw .invalidRequestStructure(details: "\(prefix): document \(docIndex) contains negative token id")
        }
        let shouldShift = (doc.targets == nil) && options.shiftForCausalLM
        let (inTokens, rawTargets) = try resolveInputsAndTargets(doc, docIndex: docIndex, shouldShift: shouldShift, options: options, prefix: prefix)
        let rawMask = try resolveLossMask(doc, targets: rawTargets, docIndex: docIndex, shouldShift: shouldShift, options: options, prefix: prefix)
        var finalTargets = rawTargets
        var finalMask = rawMask
        for i in 0 ..< finalTargets.count {
            if finalTargets[i] == options.ignoreIndex || finalMask[i] == 0 {
                finalTargets[i] = options.ignoreIndex
                finalMask[i] = 0
            }
        }
        return PreparedDoc(tokens: inTokens, targets: finalTargets, lossMask: finalMask)
    }

    private static func resolveInputsAndTargets(
        _ doc: VarlenDocument,
        docIndex: Int,
        shouldShift: Bool,
        options: VarlenPackingOptions,
        prefix: String
    ) throws(BasaltError) -> ([Int32], [Int32]) {
        if shouldShift {
            guard doc.tokens.count >= 2 else {
                throw .invalidRequestStructure(details: "\(prefix): document \(docIndex) needs >= 2 tokens for causal shift")
            }
            let len = doc.tokens.count - 1
            return (Array(doc.tokens.prefix(len)), Array(doc.tokens.dropFirst()))
        }
        let inTokens = doc.tokens
        let rawTargets = doc.targets ?? (Array(doc.tokens.dropFirst()) + [options.ignoreIndex])
        guard rawTargets.count == inTokens.count else {
            throw .invalidRequestStructure(details: "\(prefix): document \(docIndex) targets length mismatch")
        }
        guard rawTargets.allSatisfy({ $0 >= 0 || $0 == options.ignoreIndex }) else {
            throw .invalidRequestStructure(details: "\(prefix): document \(docIndex) targets contain invalid negative id")
        }
        return (inTokens, rawTargets)
    }

    private static func resolveLossMask(
        _ doc: VarlenDocument,
        targets: [Int32],
        docIndex: Int,
        shouldShift: Bool,
        options: VarlenPackingOptions,
        prefix: String
    ) throws(BasaltError) -> [Float] {
        let len = targets.count
        if let explicit = doc.lossMask {
            guard explicit.count == len else {
                throw .invalidRequestStructure(details: "\(prefix): document \(docIndex) lossMask length mismatch")
            }
            guard explicit.allSatisfy({ $0.isFinite && $0 >= 0 }) else {
                throw .invalidRequestStructure(details: "\(prefix): document \(docIndex) lossMask must be finite and non-negative")
            }
            return explicit
        }
        return (0 ..< len).map { pos in
            if shouldShift {
                return (pos + 1 >= doc.promptCount && targets[pos] != options.ignoreIndex) ? 1.0 : 0.0
            }
            return (pos >= doc.promptCount && targets[pos] != options.ignoreIndex) ? 1.0 : 0.0
        }
    }
}
