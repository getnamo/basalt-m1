import BasaltCore
import BasaltDKECore
import Foundation
import MLXGuidedGeneration
import MLXLMCommon

public struct WSCFusionConfig: Sendable, Equatable {
    public static let defaultLambdaMax: Float = 0.30
    public static let maxLambdaMax: Float = 0.95
    public static let defaultH0: Float = 2.0
    public static let defaultTauH: Float = 0.5
    public static let defaultN0: Float = 100
    public static let defaultTimeoutMs: Double = 1.5

    public var bwstPath: String?
    public var lambdaMax: Float
    public var h0: Float
    public var tauH: Float
    public var n0: Float
    public var timeoutMs: Double
    public var inThinking: Bool

    public init(
        bwstPath: String? = nil,
        lambdaMax: Float = defaultLambdaMax,
        h0: Float = defaultH0,
        tauH: Float = defaultTauH,
        n0: Float = defaultN0,
        inThinking: Bool = false
    ) {
        self.bwstPath = bwstPath
        self.lambdaMax = lambdaMax
        self.h0 = h0
        self.tauH = tauH
        self.n0 = n0
        self.timeoutMs = Self.defaultTimeoutMs
        self.inThinking = inThinking
    }

    public func validate() throws(BasaltError) {
        if let bwstPath, bwstPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw .invalidRequestStructure(details: "--wsc requires a non-empty .bwst file path")
        }
        guard lambdaMax.isFinite, lambdaMax >= 0, lambdaMax <= Self.maxLambdaMax else {
            throw .invalidRequestStructure(details: "--wsc-lambda-max must be in [0, \(Self.maxLambdaMax)], got \(lambdaMax)")
        }
        guard h0.isFinite else {
            throw .invalidRequestStructure(details: "--wsc-h0 must be finite, got \(h0)")
        }
        guard tauH.isFinite, tauH > 0 else {
            throw .invalidRequestStructure(details: "--wsc-tau-h must be positive and finite, got \(tauH)")
        }
        guard n0.isFinite, n0 >= 0 else {
            throw .invalidRequestStructure(details: "--wsc-n0 must be non-negative and finite, got \(n0)")
        }
        guard timeoutMs.isFinite, timeoutMs > 0 else {
            throw .invalidRequestStructure(details: "--wsc-timeout-ms must be positive and finite, got \(timeoutMs)")
        }
    }

    public func kappa(contextCount: UInt32) -> Float {
        guard contextCount > 0 else { return 0 }
        let nc = Float(contextCount)
        let denom = nc + n0
        return denom > 0 ? min(1, max(0, nc / denom)) : 0
    }
}

public struct WSCReasoningSpec: Sendable {
    public let openerTokenIDs: Set<Int32>
    public let closerTokenIDs: Set<Int32>
    public let openerSequences: [[UInt32]]
    public let closerSequences: [[UInt32]]
    public let thinkingMarkers: ThinkingMarkers
    public let vocabTable: VocabRawBytesTable?

    public static let empty = WSCReasoningSpec()

    public init(
        openerTokenIDs: Set<Int32> = [],
        closerTokenIDs: Set<Int32> = [],
        openerSequences: [[UInt32]] = [],
        closerSequences: [[UInt32]] = [],
        thinkingMarkers: ThinkingMarkers = .dkeDefault,
        vocabTable: VocabRawBytesTable? = nil
    ) {
        self.openerTokenIDs = openerTokenIDs
        self.closerTokenIDs = closerTokenIDs
        self.openerSequences = openerSequences
        self.closerSequences = closerSequences
        self.thinkingMarkers = thinkingMarkers
        self.vocabTable = vocabTable
    }

    public static func from(
        tokenizer: any MLXLMCommon.Tokenizer,
        reasoningConfig: ReasoningConfig? = nil,
        profileMarkers: ThinkingMarkers = .none,
        includeVocabTable: Bool = true
    ) -> WSCReasoningSpec {
        let openStrings = mergedStrings(ThinkingMarkers.dkeDefault.open, reasoningConfig?.startDelimiter, profileMarkers.open)
        let closeStrings = mergedStrings(ThinkingMarkers.dkeDefault.close, reasoningConfig?.endDelimiter, profileMarkers.close)
        let openers = collectMarkers(openStrings, tokenizer: tokenizer)
        let closers = collectMarkers(closeStrings, tokenizer: tokenizer)
        let hasDedicatedSpecials = !openers.ids.isEmpty && !closers.ids.isEmpty
        let finiteVocab = tokenizer.convertIdToToken(400_000) == nil
        let vocab: VocabRawBytesTable? = if includeVocabTable && !hasDedicatedSpecials && finiteVocab {
            VocabRawBytesTable(tokenStrings: TokenizerVocabExtractor.extractForGrammar(from: tokenizer).vocab)
        } else {
            nil
        }
        return WSCReasoningSpec(
            openerTokenIDs: openers.ids,
            closerTokenIDs: closers.ids,
            openerSequences: hasDedicatedSpecials ? [] : openers.sequences,
            closerSequences: hasDedicatedSpecials ? [] : closers.sequences,
            thinkingMarkers: ThinkingMarkers(open: openStrings, close: closeStrings),
            vocabTable: vocab)
    }

    private static func mergedStrings(_ base: [String], _ extra: String?, _ profile: [String]) -> [String] {
        var seen: Set<String> = []
        var result: [String] = []
        for candidate in base + (extra.map { [$0] } ?? []) + profile where !candidate.isEmpty {
            if seen.insert(candidate).inserted { result.append(candidate) }
        }
        return result
    }

    private static func collectMarkers(
        _ markers: [String],
        tokenizer: any MLXLMCommon.Tokenizer
    ) -> (ids: Set<Int32>, sequences: [[UInt32]]) {
        var singleIDs: Set<Int32> = []
        var sequences: [[UInt32]] = []
        for marker in markers {
            if let direct = tokenizer.convertTokenToId(marker), direct >= 0, direct <= Int(Int32.max) {
                singleIDs.insert(Int32(direct))
            }
            let encoded = tokenizer.encode(text: marker, addSpecialTokens: false)
            if encoded.count == 1, encoded[0] >= 0, encoded[0] <= Int(Int32.max) {
                singleIDs.insert(Int32(encoded[0]))
            } else if encoded.count > 1, encoded.allSatisfy({ $0 >= 0 }) {
                let seq = encoded.map { UInt32(truncatingIfNeeded: $0) }
                if !sequences.contains(seq) { sequences.append(seq) }
            }
        }
        return (singleIDs, sequences)
    }
}

public struct WSCThinkingTracker: Sendable {
    public let inThinking: Bool
    private let spec: WSCReasoningSpec
    private var streamTracker: ReasoningStreamTracker
    private var recentTokens: [UInt32] = []
    private let maxRecentTokens: Int
    public private(set) var isInsideThinking = false

    public init(inThinking: Bool, spec: WSCReasoningSpec) {
        self.inThinking = inThinking
        self.spec = spec
        let dkeConfig = DKEInterventionConfig(
            answerOnly: !inThinking,
            thinkingMarkers: spec.thinkingMarkers,
            openerTokenIDs: spec.openerTokenIDs,
            closerTokenIDs: spec.closerTokenIDs)
        self.streamTracker = ReasoningStreamTracker(config: dkeConfig)
        let maxSeq = (spec.openerSequences + spec.closerSequences).map(\.count).max() ?? 0
        self.maxRecentTokens = max(16, maxSeq)
    }

    public mutating func reset() {
        isInsideThinking = false
        recentTokens.removeAll(keepingCapacity: true)
        streamTracker.reset()
    }

    public mutating func observe(tokenID: UInt32) {
        guard !inThinking else { return }
        recentTokens.append(tokenID)
        if recentTokens.count > maxRecentTokens {
            recentTokens.removeFirst(recentTokens.count - maxRecentTokens)
        }
        let id32 = Int32(bitPattern: tokenID)
        if !isInsideThinking {
            if spec.openerTokenIDs.contains(id32) || Self.endsWithAny(recentTokens, sequences: spec.openerSequences) {
                setInsideThinking(true)
                return
            }
        } else if spec.closerTokenIDs.contains(id32) || Self.endsWithAny(recentTokens, sequences: spec.closerSequences) {
            setInsideThinking(false)
            return
        }
        guard let vocab = spec.vocabTable else { return }
        streamTracker.observe(tokenID: id32, vocab: vocab)
        isInsideThinking = streamTracker.isInsideReasoning
    }

    public mutating func ingest(tokens: Span<UInt32>) {
        guard !inThinking else { return }
        for index in 0 ..< tokens.count {
            observe(tokenID: tokens[index])
        }
    }

    private mutating func setInsideThinking(_ inside: Bool) {
        isInsideThinking = inside
        recentTokens.removeAll(keepingCapacity: true)
        if !inside { streamTracker.reset() }
    }

    private static func endsWithAny(_ buffer: [UInt32], sequences: [[UInt32]]) -> Bool {
        for seq in sequences where !seq.isEmpty && buffer.count >= seq.count {
            if buffer.suffix(seq.count).elementsEqual(seq) { return true }
        }
        return false
    }
}
