import Foundation

extension CorpusCompiler {
    struct TopContinuationCandidate {
        let tokenID: UInt32
        let probability: Double
    }

    struct Pass3Accumulator {
        let workspace: CompilerWorkspace
        var continuationCount: UInt64 = 0
        var rawTableByteCount: UInt64 = 0
    }

    static func buildForwardCountFile(
        order: Int,
        fwdRuns: [URL],
        contURL: URL?,
        outURL: URL,
        maxHistogram: inout MKNCountHistogram,
        workspace: CompilerWorkspace
    ) throws(BWSTError) {
        var merger = try ExternalKWayMerger(
            codec: SuffixCountNGramCodec(order: order, sortLeftLast: false),
            runURLs: fwdRuns,
            tempDirectory: workspace.tempDir,
            wavePrefix: "p2_mf_o\(order)",
            mergeBudgetBytes: workspace.halfBudgetBytes
        )
        var writer = try BinaryFileWriter(creating: outURL.path)
        let contCodec = SuffixCountNGramCodec(order: order, sortLeftLast: false)
        var contScratch: [UInt8] = []
        var contReader = try contURL.map { url throws(BWSTError) -> BinaryFileReader in
            try BinaryFileReader(opening: url.path)
        }
        var currentCont = try contReader != nil
            ? contCodec.read(from: &contReader!, scratch: &contScratch)
            : nil
        while let fwd = try merger.next() {
            let adjusted: UInt64
            if order == workspace.config.maxOrder {
                adjusted = fwd.rawCount
                if adjusted > 0 { maxHistogram.record(count: adjusted) }
            } else {
                while let cont = currentCont, FixedNGram.lessForward(cont.ngram, fwd.ngram) {
                    currentCont = try contCodec.read(from: &contReader!, scratch: &contScratch)
                }
                if let cont = currentCont, cont.ngram == fwd.ngram {
                    adjusted = cont.rawCount
                    currentCont = try contCodec.read(from: &contReader!, scratch: &contScratch)
                } else {
                    adjusted = 0
                }
            }
            try ForwardCountPairCodec(order: order).write(
                ForwardCountPairItem(ngram: fwd.ngram, rawCount: fwd.rawCount, adjustedCount: adjusted),
                to: &writer
            )
        }
        if let reader = contReader.take() { reader.close() }
        try writer.syncAndClose(fullFsync: false)
        merger.closeAndCleanupTempWaves()
    }

    static func computeAllDiscounts(
        histograms: [Int: MKNCountHistogram],
        maxOrder: Int
    ) -> [Int: MKNDiscounts] {
        var result: [Int: MKNDiscounts] = [:]
        for order in 1 ... maxOrder {
            result[order] = MKNDiscounts.compute(order: order, histogram: histograms[order] ?? MKNCountHistogram())
        }
        return result
    }

    static func writeUnigramProbabilities(
        contURL: URL?,
        totalContinuations: UInt64,
        to outURL: URL
    ) throws(BWSTError) {
        var writer = try BinaryFileWriter(creating: outURL.path)
        if let contURL {
            var reader = try BinaryFileReader(opening: contURL.path)
            let codec = SuffixCountNGramCodec(order: 1, sortLeftLast: false)
            var scratch: [UInt8] = []
            while let item = try codec.read(from: &reader, scratch: &scratch) {
                let p = totalContinuations > 0 ? Double(item.rawCount) / Double(totalContinuations) : 0.0
                try ContextProbCodec(order: 1).write(
                    ContextProbItem(ngram: item.ngram, rawCount: item.rawCount, contextRawCount: 0, probability: p),
                    to: &writer
                )
            }
            reader.close()
            try? FileManager.default.removeItem(at: contURL)
        }
        try writer.syncAndClose(fullFsync: false)
    }

    static func runPass3(
        forwardCounts: [Int: URL],
        discounts: [Int: MKNDiscounts],
        unigramProbURL: URL,
        config: CorpusCompileConfiguration,
        tempDir: URL
    ) throws(BWSTError) -> Pass3Result {
        let workspace = CompilerWorkspace(config: config, tempDir: tempDir)
        var keptSpiller = ExternalRunSpiller(
            codec: KeyedContextCodec(),
            tempDirectory: tempDir,
            prefix: "p3_kept",
            budgetBytes: workspace.halfBudgetBytes
        )
        var accum = Pass3Accumulator(workspace: workspace)
        var prevProbURL = unigramProbURL
        for k in 2 ... config.maxOrder {
            guard let fwdURL = forwardCounts[k], let orderDiscounts = discounts[k] else { continue }
            let backoffRuns = try emitBackoffJoinRuns(
                order: k, fwdURL: fwdURL, discounts: orderDiscounts, workspace: workspace
            )
            try? FileManager.default.removeItem(at: fwdURL)
            let ctxProbRuns = try joinWithLowerOrderAndScore(
                order: k, backoffRuns: backoffRuns, lowerProbURL: prevProbURL,
                discounts: orderDiscounts, workspace: workspace
            )
            for url in backoffRuns { try? FileManager.default.removeItem(at: url) }
            try? FileManager.default.removeItem(at: prevProbURL)
            let nextProbURL = tempDir.appending(path: "p3_prob_o\(k).bin")
            try collectTopContinuations(
                order: k,
                ctxProbRuns: ctxProbRuns,
                nextProbURL: k < config.maxOrder ? nextProbURL : nil,
                keptSpiller: &keptSpiller,
                accum: &accum
            )
            for url in ctxProbRuns { try? FileManager.default.removeItem(at: url) }
            prevProbURL = nextProbURL
        }
        try? FileManager.default.removeItem(at: prevProbURL)
        return Pass3Result(
            keptRuns: try keptSpiller.finish(),
            continuationCount: accum.continuationCount,
            rawTableByteCount: accum.rawTableByteCount
        )
    }
}

extension CorpusCompiler {
    private struct BackoffGroupSummary {
        let count: Int
        let denominator: UInt64
        let rawCount: UInt64
        let backoffWeight: Double
    }

    private static func emitBackoffJoinRuns(
        order: Int,
        fwdURL: URL,
        discounts: MKNDiscounts,
        workspace: CompilerWorkspace
    ) throws(BWSTError) -> [URL] {
        var ahead = try BinaryFileReader(opening: fwdURL.path)
        var behind = try BinaryFileReader(opening: fwdURL.path)
        let codec = ForwardCountPairCodec(order: order)
        var scratchA: [UInt8] = []
        var scratchB: [UInt8] = []
        var spiller = ExternalRunSpiller(
            codec: BackoffJoinCodec(order: order),
            tempDirectory: workspace.tempDir,
            prefix: "p3_bo_o\(order)",
            budgetBytes: workspace.halfBudgetBytes
        )
        let ctxRange = 0 ..< (order - 1)
        var currentContext: FixedNGram?
        var groupItems = 0
        var groupRawCount: UInt64 = 0
        var stats = MKNContextStats()
        while let item = try codec.read(from: &ahead, scratch: &scratchA) {
            if let ctx = currentContext, !FixedNGram.equalSlice(ctx, lhsRange: ctxRange, item.ngram, rhsRange: ctxRange) {
                let summary = BackoffGroupSummary(
                    count: groupItems, denominator: stats.denominator,
                    rawCount: groupRawCount, backoffWeight: stats.backoffWeight(discounts: discounts)
                )
                try flushBackoffGroup(summary: summary, codec: codec, behind: &behind, scratch: &scratchB, spiller: &spiller)
                groupItems = 0
                groupRawCount = 0
                stats = MKNContextStats()
            }
            currentContext = item.ngram
            groupItems += 1
            groupRawCount &+= item.rawCount
            stats.add(adjustedCount: item.adjustedCount)
        }
        if currentContext != nil {
            let summary = BackoffGroupSummary(
                count: groupItems, denominator: stats.denominator,
                rawCount: groupRawCount, backoffWeight: stats.backoffWeight(discounts: discounts)
            )
            try flushBackoffGroup(summary: summary, codec: codec, behind: &behind, scratch: &scratchB, spiller: &spiller)
        }
        ahead.close()
        behind.close()
        return try spiller.finish()
    }

    private static func flushBackoffGroup(
        summary: BackoffGroupSummary,
        codec: ForwardCountPairCodec,
        behind: inout BinaryFileReader,
        scratch: inout [UInt8],
        spiller: inout ExternalRunSpiller<BackoffJoinCodec>
    ) throws(BWSTError) {
        for _ in 0 ..< summary.count {
            guard let entry = try codec.read(from: &behind, scratch: &scratch) else {
                throw .ioFailure("two-cursor reader desynchronized during Pass 3 backoff flush")
            }
            try spiller.append(
                BackoffJoinItem(
                    ngram: entry.ngram,
                    rawCount: entry.rawCount,
                    adjustedCount: entry.adjustedCount,
                    denom: summary.denominator,
                    contextRawCount: summary.rawCount,
                    backoffWeight: summary.backoffWeight
                )
            )
        }
    }

    private static func joinWithLowerOrderAndScore(
        order: Int,
        backoffRuns: [URL],
        lowerProbURL: URL,
        discounts: MKNDiscounts,
        workspace: CompilerWorkspace
    ) throws(BWSTError) -> [URL] {
        var merger = try ExternalKWayMerger(
            codec: BackoffJoinCodec(order: order),
            runURLs: backoffRuns,
            tempDirectory: workspace.tempDir,
            wavePrefix: "p3_mbo_o\(order)",
            mergeBudgetBytes: workspace.halfBudgetBytes
        )
        var lowerReader = try BinaryFileReader(opening: lowerProbURL.path)
        let lowerCodec = ContextProbCodec(order: order - 1)
        var lowerScratch: [UInt8] = []
        var currentLower = try lowerCodec.read(from: &lowerReader, scratch: &lowerScratch)
        var outSpiller = ExternalRunSpiller(
            codec: ContextProbCodec(order: order),
            tempDirectory: workspace.tempDir,
            prefix: "p3_cp_o\(order)",
            budgetBytes: workspace.halfBudgetBytes
        )
        while let item = try merger.next() {
            while let lower = currentLower, FixedNGram.lessSlice(lower.ngram, lhsRange: 0 ..< (order - 1), item.ngram, rhsRange: 1 ..< order) {
                currentLower = try lowerCodec.read(from: &lowerReader, scratch: &lowerScratch)
            }
            let lowerProb = (currentLower.map {
                FixedNGram.equalSlice($0.ngram, lhsRange: 0 ..< (order - 1), item.ngram, rhsRange: 1 ..< order) ? $0.probability : 0.0
            }) ?? 0.0
            let prob = ModifiedKneserNey.interpolatedProbability(
                adjustedCount: item.adjustedCount,
                denominator: item.denom,
                backoffWeight: item.backoffWeight,
                discounts: discounts,
                lowerOrderProbability: lowerProb
            )
            try outSpiller.append(
                ContextProbItem(ngram: item.ngram, rawCount: item.rawCount, contextRawCount: item.contextRawCount, probability: prob)
            )
        }
        lowerReader.close()
        merger.closeAndCleanupTempWaves()
        return try outSpiller.finish()
    }
}

extension CorpusCompiler {
    private static func collectTopContinuations(
        order: Int,
        ctxProbRuns: [URL],
        nextProbURL: URL?,
        keptSpiller: inout ExternalRunSpiller<KeyedContextCodec>,
        accum: inout Pass3Accumulator
    ) throws(BWSTError) {
        let workspace = accum.workspace
        var merger = try ExternalKWayMerger(
            codec: ContextProbCodec(order: order),
            runURLs: ctxProbRuns,
            tempDirectory: workspace.tempDir,
            wavePrefix: "p3_mcp_o\(order)",
            mergeBudgetBytes: workspace.halfBudgetBytes
        )
        var nextWriter = try nextProbURL.map { url throws(BWSTError) -> BinaryFileWriter in
            try BinaryFileWriter(creating: url.path)
        }
        let nextCodec = ContextProbCodec(order: order)
        let emitRecords = order >= workspace.config.minOrder
        let ctxRange = 0 ..< (order - 1)
        var currentContext: FixedNGram?
        var contextRawCount: UInt64 = 0
        var topCandidates: [TopContinuationCandidate] = []
        topCandidates.reserveCapacity(workspace.config.topK + 1)
        while let item = try merger.next() {
            if nextWriter != nil { try nextCodec.write(item, to: &nextWriter!) }
            guard emitRecords else { continue }
            if let ctx = currentContext, !FixedNGram.equalSlice(ctx, lhsRange: ctxRange, item.ngram, rhsRange: ctxRange) {
                try flushTopContext(order: order, context: ctx, contextRawCount: contextRawCount, candidates: topCandidates, keptSpiller: &keptSpiller, accum: &accum)
                topCandidates.removeAll(keepingCapacity: true)
            }
            if currentContext == nil || !FixedNGram.equalSlice(currentContext!, lhsRange: ctxRange, item.ngram, rhsRange: ctxRange) {
                currentContext = item.ngram
                contextRawCount = item.contextRawCount
            }
            if item.rawCount >= UInt64(workspace.config.minCount) {
                insertTopCandidate(
                    TopContinuationCandidate(tokenID: item.ngram[order - 1], probability: item.probability),
                    into: &topCandidates,
                    limit: workspace.config.topK
                )
            }
        }
        if emitRecords, let ctx = currentContext {
            try flushTopContext(order: order, context: ctx, contextRawCount: contextRawCount, candidates: topCandidates, keptSpiller: &keptSpiller, accum: &accum)
        }
        if let writer = nextWriter.take() { try writer.syncAndClose(fullFsync: false) }
        merger.closeAndCleanupTempWaves()
    }

    private static func insertTopCandidate(
        _ candidate: TopContinuationCandidate,
        into list: inout [TopContinuationCandidate],
        limit: Int
    ) {
        let insertIndex = list.firstIndex { existing in
            candidate.probability != existing.probability
                ? candidate.probability > existing.probability
                : candidate.tokenID < existing.tokenID
        } ?? list.endIndex
        guard insertIndex < limit else { return }
        list.insert(candidate, at: insertIndex)
        if list.count > limit { list.removeLast() }
    }

    private static func flushTopContext(
        order: Int,
        context: FixedNGram,
        contextRawCount: UInt64,
        candidates: [TopContinuationCandidate],
        keptSpiller: inout ExternalRunSpiller<KeyedContextCodec>,
        accum: inout Pass3Accumulator
    ) throws(BWSTError) {
        guard !candidates.isEmpty else { return }
        let ctxTokens = context.sliceCopy(0 ..< (order - 1))
        let keyHash = BWSTHash.contextKey(ctxTokens)
        let fp32 = BWSTHash.fingerprint32(ctxTokens)
        var entries = InlineArray<32, PackedContinuation>(repeating: PackedContinuation(rawValue: 0))
        var massSum = 0.0
        for i in 0 ..< candidates.count {
            let cand = candidates[i]
            massSum += cand.probability
            let logProb = Float(log(max(1e-30, cand.probability)))
            entries[i] = try PackedContinuation(tokenID: cand.tokenID, logProb: logProb)
        }
        let recHeader = BWSTRecordHeader(
            fp32: fp32,
            contextCount: UInt32(clamping: contextRawCount),
            topKMass: Float16(min(1.0, max(0.0, massSum))),
            count: UInt8(candidates.count),
            flags: 0
        )
        let record = CompiledContextRecord(keyHash: keyHash, header: recHeader, entries: entries)
        try keptSpiller.append(KeyedContextItem(context: FixedNGram(count: order - 1, tokens: context.tokens), record: record))
        accum.continuationCount &+= UInt64(candidates.count)
        let rawRowBytes = UInt64((accum.workspace.config.maxOrder - 1) * 4 + 24 + accum.workspace.config.topK * 12)
        accum.rawTableByteCount &+= rawRowBytes
    }
}

extension CorpusCompiler {
    static func finalizeBWST(
        kept: Pass3Result,
        totalTokens: UInt64,
        discounts: [Int: MKNDiscounts],
        config: CorpusCompileConfiguration,
        tempDir: URL,
        outputURL: URL
    ) throws(BWSTError) -> CorpusCompileReport {
        let workspace = CompilerWorkspace(config: config, tempDir: tempDir)
        let (keys, uniqueURL) = try deduplicateKeptContexts(runs: kept.keptRuns, workspace: workspace)
        for url in kept.keptRuns { try? FileManager.default.removeItem(at: url) }
        let mphf = try SwiftMPHF.build(keys: keys)
        let slottedRuns = try spillSlottedRecords(uniqueURL: uniqueURL, mphf: mphf, workspace: workspace)
        try? FileManager.default.removeItem(at: uniqueURL)
        var slottedMerger = try ExternalKWayMerger(
            codec: SlottedRecordCodec(),
            runURLs: slottedRuns,
            tempDirectory: tempDir,
            wavePrefix: "p3_mslots",
            mergeBudgetBytes: workspace.halfBudgetBytes
        )
        let writeResult = try BWSTWriter.write(
            to: outputURL,
            metadata: BWSTWriteMetadata(
                corpus: BWSTCorpusSpec(
                    tokenizerSHA256: config.tokenizerSHA256,
                    minOrder: UInt8(config.minOrder),
                    maxOrder: UInt8(config.maxOrder),
                    topK: UInt8(config.topK),
                    minCount: config.minCount,
                    vocabSize: config.vocabSize
                ),
                variableLengthPayload: config.variableLengthPayload
            ),
            mphf: mphf,
            slottedMerger: &slottedMerger
        )
        slottedMerger.closeAndCleanupTempWaves()
        for url in slottedRuns { try? FileManager.default.removeItem(at: url) }
        let stats = CorpusCompileStats(
            totalTokens: totalTokens,
            contextCount: UInt64(keys.count),
            continuationCount: kept.continuationCount,
            mphfByteCount: writeResult.mphfByteCount,
            rawTableByteCount: kept.rawTableByteCount
        )
        return CorpusCompileReport(header: writeResult.header, stats: stats, discountsByOrder: discounts)
    }

    private static func deduplicateKeptContexts(
        runs: [URL],
        workspace: CompilerWorkspace
    ) throws(BWSTError) -> (keys: [UInt64], uniqueURL: URL) {
        var merger = try ExternalKWayMerger(
            codec: KeyedContextCodec(),
            runURLs: runs,
            tempDirectory: workspace.tempDir,
            wavePrefix: "p3_dedup",
            mergeBudgetBytes: workspace.halfBudgetBytes
        )
        let uniqueURL = workspace.tempDir.appending(path: "p3_unique_kept.bin")
        var uniqueWriter = try BinaryFileWriter(creating: uniqueURL.path)
        var keys: [UInt64] = []
        var lastKey: UInt64?
        while let item = try merger.next() {
            if let prev = lastKey, prev == item.record.keyHash { continue }
            lastKey = item.record.keyHash
            keys.append(item.record.keyHash)
            try item.record.writeBinary(to: &uniqueWriter)
        }
        try uniqueWriter.syncAndClose(fullFsync: false)
        merger.closeAndCleanupTempWaves()
        return (keys, uniqueURL)
    }

    private static func spillSlottedRecords(
        uniqueURL: URL,
        mphf: SwiftMPHF,
        workspace: CompilerWorkspace
    ) throws(BWSTError) -> [URL] {
        var spiller = ExternalRunSpiller(
            codec: SlottedRecordCodec(),
            tempDirectory: workspace.tempDir,
            prefix: "p3_slots",
            budgetBytes: workspace.halfBudgetBytes
        )
        var reader = try BinaryFileReader(opening: uniqueURL.path)
        var scratch: [UInt8] = []
        while let rec = try CompiledContextRecord.readBinary(from: &reader, scratch: &scratch) {
            guard let slot = mphf.index(for: rec.keyHash) else {
                throw .invalidConfiguration("SwiftMPHF missing compiled key hash")
            }
            try spiller.append(SlottedContextRecord(slot: UInt64(slot), record: rec))
        }
        reader.close()
        return try spiller.finish()
    }
}
