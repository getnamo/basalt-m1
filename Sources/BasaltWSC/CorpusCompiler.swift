import Foundation

public struct CorpusPruningPolicy: Sendable, Equatable {
    public let topK: Int
    public let minCount: UInt32
    public let variableLengthPayload: Bool

    public init(topK: Int = 8, minCount: UInt32 = 3, variableLengthPayload: Bool = true) {
        self.topK = topK
        self.minCount = minCount
        self.variableLengthPayload = variableLengthPayload
    }
}

public enum CorpusMemoryBudget: Sendable, Equatable {
    case megabytes(Int)
    case bytes(Int)

    public var resolvedBytes: Int {
        switch self {
        case .megabytes(let mb): max(1, mb) * 1_048_576
        case .bytes(let b): b
        }
    }
}

public struct CorpusCompileConfiguration: Sendable, Equatable {
    public let minOrder: Int
    public let maxOrder: Int
    public let pruning: CorpusPruningPolicy
    public let memoryBudgetBytes: Int
    public let tokenizerSHA256: [UInt8]
    public let vocabSize: UInt32

    public var topK: Int { pruning.topK }
    public var minCount: UInt32 { pruning.minCount }
    public var variableLengthPayload: Bool { pruning.variableLengthPayload }

    public init(
        tokenizerSHA256: [UInt8],
        vocabSize: UInt32,
        orderRange: ClosedRange<Int> = 2...8,
        pruning: CorpusPruningPolicy = CorpusPruningPolicy(),
        memoryBudget: CorpusMemoryBudget = .megabytes(2048)
    ) throws(BWSTError) {
        guard orderRange.lowerBound >= 2, orderRange.upperBound <= 8 else {
            throw .invalidConfiguration("n-gram order range [\(orderRange.lowerBound), \(orderRange.upperBound)] must be within 2...8")
        }
        guard BWSTFormat.validTopKValues.contains(pruning.topK) else {
            throw .invalidConfiguration("--top-k must be one of 8, 16, 32 (got \(pruning.topK))")
        }
        guard pruning.minCount >= 1 else {
            throw .invalidConfiguration("--min-count must be >= 1")
        }
        guard tokenizerSHA256.count == 32 else {
            throw .invalidConfiguration("tokenizerSHA256 must be 32 bytes")
        }
        guard vocabSize > 0, vocabSize <= BWSTFormat.maxVocabTokenID + 1 else {
            throw .invalidConfiguration("vocabSize \(vocabSize) must be in 1...\(BWSTFormat.maxVocabTokenID + 1)")
        }
        let budget = memoryBudget.resolvedBytes
        guard budget >= 16_384 else {
            throw .invalidConfiguration("memoryBudgetBytes must be >= 16384")
        }
        self.minOrder = orderRange.lowerBound
        self.maxOrder = orderRange.upperBound
        self.pruning = pruning
        self.memoryBudgetBytes = budget
        self.tokenizerSHA256 = tokenizerSHA256
        self.vocabSize = vocabSize
    }
}

public struct CorpusCompileStats: Sendable, Equatable {
    public let totalTokens: UInt64
    public let contextCount: UInt64
    public let continuationCount: UInt64
    public let mphfByteCount: Int
    public let rawTableByteCount: UInt64

    public init(
        totalTokens: UInt64,
        contextCount: UInt64,
        continuationCount: UInt64,
        mphfByteCount: Int,
        rawTableByteCount: UInt64
    ) {
        self.totalTokens = totalTokens
        self.contextCount = contextCount
        self.continuationCount = continuationCount
        self.mphfByteCount = mphfByteCount
        self.rawTableByteCount = rawTableByteCount
    }
}

public struct CorpusCompileReport: Sendable, Equatable {
    public let header: BWSTHeader
    public let stats: CorpusCompileStats
    public let discountsByOrder: [Int: MKNDiscounts]

    public var totalTokens: UInt64 { stats.totalTokens }
    public var contextCount: UInt64 { stats.contextCount }
    public var continuationCount: UInt64 { stats.continuationCount }
    public var mphfByteCount: Int { stats.mphfByteCount }
    public var rawTableByteCount: UInt64 { stats.rawTableByteCount }
    public var outputByteCount: UInt64 { header.totalFileSize }

    public var mphfBitsPerKey: Double {
        guard stats.contextCount > 0 else { return 0 }
        return Double(stats.mphfByteCount * 8) / Double(stats.contextCount)
    }

    public var compressionRatio: Double {
        guard header.totalFileSize > 0 else { return 1.0 }
        return Double(stats.rawTableByteCount) / Double(header.totalFileSize)
    }

    public init(header: BWSTHeader, stats: CorpusCompileStats, discountsByOrder: [Int: MKNDiscounts]) {
        self.header = header
        self.stats = stats
        self.discountsByOrder = discountsByOrder
    }
}

public struct TokenCorpusStream: ~Copyable {
    public let config: CorpusCompileConfiguration
    private let tempDirectory: URL
    private var spillers: UniqueArray<ExternalRunSpiller<SuffixCountNGramCodec>> = UniqueArray()
    private var tail: InlineArray<8, UInt32> = InlineArray(repeating: 0)
    private var tailLength: Int = 0
    public private(set) var totalTokens: UInt64 = 0

    public init(config: CorpusCompileConfiguration, tempDirectory: URL) {
        self.config = config
        self.tempDirectory = tempDirectory
        let orderCount = max(1, config.maxOrder - 1)
        let perOrderBudget = max(16_384, (config.memoryBudgetBytes / 2) / orderCount)
        for k in 2 ... config.maxOrder {
            spillers.append(
                ExternalRunSpiller(
                    codec: SuffixCountNGramCodec(order: k, sortLeftLast: true),
                    tempDirectory: tempDirectory,
                    prefix: "p1_o\(k)",
                    budgetBytes: perOrderBudget
                )
            )
        }
    }

    public mutating func appendDocument(_ tokens: Span<UInt32>) throws(BWSTError) {
        try appendStreamChunk(tokens)
        endStreamDocument()
    }

    public mutating func appendStreamChunk(_ tokens: Span<UInt32>) throws(BWSTError) {
        let count = tokens.count
        guard count > 0 else { return }
        for i in 0 ..< count {
            let tok = tokens[i]
            guard tok < config.vocabSize else { throw .tokenOutOfRange(tok) }
            try pushSingleToken(tok)
        }
    }

    public mutating func endStreamDocument() {
        tailLength = 0
    }

    public mutating func finishPass1Runs() throws(BWSTError) -> [[URL]] {
        var runsByOrder: [[URL]] = []
        for idx in 0 ..< (config.maxOrder - 1) {
            runsByOrder.append(try spillers[idx].finish())
        }
        return runsByOrder
    }

    private mutating func pushSingleToken(_ token: UInt32) throws(BWSTError) {
        totalTokens &+= 1
        let maxN = config.maxOrder
        if tailLength < maxN {
            tail[tailLength] = token
            tailLength += 1
        } else {
            for j in 0 ..< (maxN - 1) { tail[j] = tail[j + 1] }
            tail[maxN - 1] = token
        }
        guard tailLength >= 2 else { return }
        for k in 2 ... tailLength {
            var window = InlineArray<8, UInt32>(repeating: 0)
            let start = tailLength - k
            for j in 0 ..< k { window[j] = tail[start + j] }
            try spillers[k - 2].append(RawNGramCountItem(ngram: FixedNGram(count: k, tokens: window), rawCount: 1))
        }
    }
}

public enum CorpusCompiler {
    public static func compile(
        documents: [[UInt32]],
        configuration: CorpusCompileConfiguration,
        to outputURL: URL
    ) throws(BWSTError) -> CorpusCompileReport {
        try compile(to: outputURL, configuration: configuration) { stream throws(BWSTError) in
            for doc in documents {
                try stream.appendDocument(doc.span)
            }
        }
    }

    public static func compile(
        to outputURL: URL,
        configuration: CorpusCompileConfiguration,
        ingest: (inout TokenCorpusStream) throws(BWSTError) -> Void
    ) throws(BWSTError) -> CorpusCompileReport {
        let tempDir = FileManager.default.temporaryDirectory
            .appending(path: "basalt-wsc-compile-\(UUID().uuidString)")
        do {
            try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        } catch {
            throw .ioFailure("cannot create temp directory \(tempDir.path): \(error.localizedDescription)")
        }
        defer { try? FileManager.default.removeItem(at: tempDir) }
        var stream = TokenCorpusStream(config: configuration, tempDirectory: tempDir)
        try ingest(&stream)
        let totalTokens = stream.totalTokens
        let pass1Runs = try stream.finishPass1Runs()
        let pass2 = try runPass2(pass1RunsByOrder: pass1Runs, config: configuration, tempDir: tempDir)
        let discounts = computeAllDiscounts(histograms: pass2.histograms, maxOrder: configuration.maxOrder)
        try writeUnigramProbabilities(
            contURL: pass2.unigramContURL,
            totalContinuations: pass2.totalUnigramContinuations,
            to: pass2.probFile(order: 1, in: tempDir)
        )
        let kept = try runPass3(
            forwardCounts: pass2.forwardCountURLs,
            discounts: discounts,
            unigramProbURL: pass2.probFile(order: 1, in: tempDir),
            config: configuration,
            tempDir: tempDir
        )
        return try finalizeBWST(
            kept: kept, totalTokens: totalTokens, discounts: discounts,
            config: configuration, tempDir: tempDir, outputURL: outputURL
        )
    }
}

extension CorpusCompiler {
    struct CompilerWorkspace: Sendable {
        let config: CorpusCompileConfiguration
        let tempDir: URL

        var halfBudgetBytes: Int { max(16_384, config.memoryBudgetBytes / 2) }
    }

    struct Pass2State {
        var forwardCountURLs: [Int: URL] = [:]
        var histograms: [Int: MKNCountHistogram] = [:]
        var unigramContURL: URL?
        var totalUnigramContinuations: UInt64 = 0

        func probFile(order: Int, in tempDir: URL) -> URL {
            tempDir.appending(path: "p3_prob_o\(order).bin")
        }
    }

    struct Pass3Result {
        let keptRuns: [URL]
        let continuationCount: UInt64
        let rawTableByteCount: UInt64
    }

    private struct SuffixMergeAccumulator {
        let order: Int
        var lowerHistogram: MKNCountHistogram
        var activeNGram: FixedNGram?
        var activeRawSum: UInt64 = 0
        var groupNGram: FixedNGram?
        var distinctLeftCount: UInt64 = 0
        var totalContinuations: UInt64 = 0

        mutating func push(
            _ next: RawNGramCountItem,
            fwdSpiller: inout ExternalRunSpiller<SuffixCountNGramCodec>,
            contWriter: inout BinaryFileWriter
        ) throws(BWSTError) {
            if let cur = activeNGram {
                if cur == next.ngram {
                    activeRawSum &+= next.rawCount
                    return
                }
                try emitItem(cur, rawSum: activeRawSum, fwdSpiller: &fwdSpiller, contWriter: &contWriter)
            }
            activeNGram = next.ngram
            activeRawSum = next.rawCount
        }

        mutating func finish(
            fwdSpiller: inout ExternalRunSpiller<SuffixCountNGramCodec>,
            contWriter: inout BinaryFileWriter
        ) throws(BWSTError) {
            if let cur = activeNGram {
                try emitItem(cur, rawSum: activeRawSum, fwdSpiller: &fwdSpiller, contWriter: &contWriter)
            }
            if let grp = groupNGram {
                try writeContinuation(grp, count: distinctLeftCount, to: &contWriter)
            }
        }

        private mutating func emitItem(
            _ item: FixedNGram,
            rawSum: UInt64,
            fwdSpiller: inout ExternalRunSpiller<SuffixCountNGramCodec>,
            contWriter: inout BinaryFileWriter
        ) throws(BWSTError) {
            try fwdSpiller.append(RawNGramCountItem(ngram: item, rawCount: rawSum))
            if let grp = groupNGram {
                if FixedNGram.equalSlice(grp, lhsRange: 1 ..< order, item, rhsRange: 1 ..< order) {
                    distinctLeftCount &+= 1
                    return
                }
                try writeContinuation(grp, count: distinctLeftCount, to: &contWriter)
            }
            groupNGram = item
            distinctLeftCount = 1
        }

        private mutating func writeContinuation(
            _ suffix: FixedNGram,
            count: UInt64,
            to writer: inout BinaryFileWriter
        ) throws(BWSTError) {
            for i in 1 ... (order - 1) {
                try writer.appendLE(suffix[i])
            }
            try writer.appendLE(count)
            lowerHistogram.record(count: count)
            totalContinuations &+= count
        }
    }

    private static func runPass2(
        pass1RunsByOrder: [[URL]],
        config: CorpusCompileConfiguration,
        tempDir: URL
    ) throws(BWSTError) -> Pass2State {
        let workspace = CompilerWorkspace(config: config, tempDir: tempDir)
        var state = Pass2State()
        for k in 1 ... config.maxOrder { state.histograms[k] = MKNCountHistogram() }
        var contURLs: [Int: URL] = [:]
        for k in stride(from: config.maxOrder, through: 2, by: -1) {
            let contLowerURL = tempDir.appending(path: "p2_cont_o\(k - 1).bin")
            var fwdSpiller = ExternalRunSpiller(
                codec: SuffixCountNGramCodec(order: k, sortLeftLast: false),
                tempDirectory: tempDir,
                prefix: "p2_fwd_o\(k)",
                budgetBytes: workspace.halfBudgetBytes
            )
            var accum = SuffixMergeAccumulator(order: k, lowerHistogram: state.histograms[k - 1]!)
            try runSuffixMerge(runs: pass1RunsByOrder[k - 2], fwdSpiller: &fwdSpiller, contURL: contLowerURL, accum: &accum, workspace: workspace)
            state.histograms[k - 1] = accum.lowerHistogram
            for url in pass1RunsByOrder[k - 2] { try? FileManager.default.removeItem(at: url) }
            if k == 2 {
                state.unigramContURL = contLowerURL
                state.totalUnigramContinuations = accum.totalContinuations
            } else {
                contURLs[k - 1] = contLowerURL
            }
            let fwdRuns = try fwdSpiller.finish()
            let fwdOutURL = tempDir.appending(path: "p2_counts_o\(k).bin")
            var orderHist = state.histograms[k]!
            try buildForwardCountFile(order: k, fwdRuns: fwdRuns, contURL: contURLs[k], outURL: fwdOutURL, maxHistogram: &orderHist, workspace: workspace)
            state.histograms[k] = orderHist
            for url in fwdRuns { try? FileManager.default.removeItem(at: url) }
            if let usedCont = contURLs.removeValue(forKey: k) { try? FileManager.default.removeItem(at: usedCont) }
            state.forwardCountURLs[k] = fwdOutURL
        }
        return state
    }

    private static func runSuffixMerge(
        runs: [URL],
        fwdSpiller: inout ExternalRunSpiller<SuffixCountNGramCodec>,
        contURL: URL,
        accum: inout SuffixMergeAccumulator,
        workspace: CompilerWorkspace
    ) throws(BWSTError) {
        var merger = try ExternalKWayMerger(
            codec: SuffixCountNGramCodec(order: accum.order, sortLeftLast: true),
            runURLs: runs,
            tempDirectory: workspace.tempDir,
            wavePrefix: "p2_m1_o\(accum.order)",
            mergeBudgetBytes: workspace.halfBudgetBytes
        )
        var contWriter = try BinaryFileWriter(creating: contURL.path)
        while let next = try merger.next() {
            try accum.push(next, fwdSpiller: &fwdSpiller, contWriter: &contWriter)
        }
        try accum.finish(fwdSpiller: &fwdSpiller, contWriter: &contWriter)
        try contWriter.syncAndClose(fullFsync: false)
        merger.closeAndCleanupTempWaves()
    }
}
