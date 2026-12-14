import Foundation
import Testing
import MLX
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

@Suite("Phase plan and statistics for chunked KV compressors: chunk boundaries, needle placement and the phase-sensitive verdict (#1001)")
struct KVPhaseSensitivityCoreTests {
    static let folds = 4
    static let bins = 16

    static func samples(_ value: (_ bin: Int, _ fold: Int) -> Double) -> [KVPhaseSample] {
        var samples: [KVPhaseSample] = []
        for fold in 0 ..< folds {
            for bin in 0 ..< bins { samples.append(KVPhaseSample(bin: bin, fold: fold, value: value(bin, fold))) }
        }
        return samples
    }

    static func relativeGap(_ got: Double, _ expected: Double) -> Double {
        abs(got - expected) / abs(expected)
    }

    static let pieces = KVPhasePieces(
        head: [1], before: Array(100 ..< 400), after: Array(500 ..< 800), needle: [9000, 9001, 9002, 7, 7, 9003],
        digitOffset: 3, question: [9100, 9101], answer: [7, 7])

    @Test("A block grid keeps only whole blocks aligned to token 0 between the protected prefix and the recent window")
    func gridKeepsWholeAlignedBlocks() {
        let chunks = KVPhaseChunks.grid(size: 64, from: 128, to: 1744)
        #expect(chunks.ranges.count == 25)
        #expect(chunks.ranges.first == (128 ..< 192))
        #expect(chunks.ranges.last == (1664 ..< 1728))
        #expect(KVPhaseChunks.grid(size: 64, from: 100, to: 300).ranges == [128 ..< 192, 192 ..< 256])
        #expect(KVPhaseChunks.grid(size: 64, from: 128, to: 100).ranges.isEmpty)
        #expect(KVPhaseChunks.grid(size: 0, from: 0, to: 100).ranges.isEmpty)
    }

    @Test("The zoned migration rule moves the whole overflow once it reaches the migration step, so the chunk is the prefill forward during prefill and the 256-token step during decode")
    func migrationRuleFollowsTheUpdateSizes() {
        #expect(KVZones(sinkTokens: 4, windowTokens: 8, migrationStep: 4).migratedTotals(updates: [3, 12, 1]) == [0, 0, 4])
        #expect(KVZones.standard.migratedTotals(updates: [500, 500, 500, 499, 1]) == [0, 0, 412, 911, 911])
        #expect(KVZones.standard.migratedTotals(updates: [512, 512, 512, 512]) == [0, 0, 448, 960])
        #expect(KVZones.standard.migratedTotals(updates: [1343, 1]) == [0, 256])
        let chunks = KVPhaseChunks.migrated(origin: KVZones.standard.sinkTokens, totals: [0, 0, 412, 911, 911])
        #expect(chunks.ranges == [64 ..< 476, 476 ..< 975])
    }

    @Test("Every phase bin of a chunk maps to a token that reads back as the same bin, for chunk sizes that are not multiples of the bin count",
          arguments: [16, 64, 256, 412, 499, 500, 512])
    func placementRoundTrips(size: Int) throws {
        let chunks = KVPhaseChunks(ranges: [1000 ..< (1000 + size)])
        var tokens: [Int] = []
        for bin in 0 ..< Self.bins {
            let placed = try #require(chunks.placement(depth: 0.5, length: 2000 + size, bin: bin, of: Self.bins))
            #expect(placed.chunkStart == 1000 && placed.chunkSize == size && placed.bin == bin)
            #expect(chunks.placement(of: placed.token, bins: Self.bins) == placed)
            tokens.append(placed.token)
        }
        #expect(tokens == tokens.sorted() && Set(tokens).count == Self.bins)
        #expect(tokens.first == 1000)
    }

    @Test("A depth outside every chunk takes the nearest chunk, a chunk narrower than the bin count is skipped, and a token outside every chunk has no phase")
    func placementPicksTheNearestUsableChunk() throws {
        let chunks = KVPhaseChunks(ranges: [64 ..< 476, 476 ..< 975])
        let late = try #require(chunks.placement(depth: 0.75, length: 2000, bin: 0, of: 4))
        #expect(late.chunkStart == 476 && late.token == 476)
        let early = try #require(chunks.placement(depth: 0.1, length: 2000, bin: 3, of: 4))
        #expect(early.chunkStart == 64 && early.chunkSize == 412 && early.token == 64 + 309)
        #expect(chunks.placement(of: 1500, bins: 4) == nil)
        #expect(chunks.placement(depth: 0.5, length: 2000, bin: 4, of: 4) == nil)
        let narrow = KVPhaseChunks(ranges: [0 ..< 8, 100 ..< 164])
        #expect(narrow.placement(depth: 0, length: 2000, bin: 0, of: 16)?.chunkStart == 100)
        #expect(KVPhaseChunks(ranges: []).placement(depth: 0.5, length: 2000, bin: 0, of: 4) == nil)
    }

    @Test("The prompt keeps its length and the needle's neighbours while the first digit moves to the requested token, and the offset found in the finished prompt is the requested one",
          arguments: [100, 150, 153, 300])
    func promptPlacesTheFirstDigit(token: Int) throws {
        let prompt = try #require(Self.pieces.prompt(firstDigitAt: token, length: 400))
        #expect(prompt.count == 400)
        #expect(Self.pieces.firstDigit(in: prompt) == token)
        let start = token - Self.pieces.digitOffset
        #expect(prompt[start - 1] == 399 && prompt[start + Self.pieces.needle.count] == 500)
        #expect(prompt.first == 1 && Array(prompt.suffix(2)) == [9100, 9101])
    }

    @Test("A needle that would start before the prompt or run past its end is refused, and the digit offset is where a needle and its decoy first differ")
    func promptRefusesWhatDoesNotFit() {
        #expect(Self.pieces.prompt(firstDigitAt: 2, length: 400) == nil)
        #expect(Self.pieces.prompt(firstDigitAt: 399, length: 400) == nil)
        #expect(Self.pieces.prompt(firstDigitAt: 350, length: 800) == nil)
        #expect(Self.pieces.firstDigit(in: [1, 2, 3]) == nil)
        #expect(KVPhasePieces.digitOffset([9000, 9001, 9002, 7, 7, 9003], [9000, 9001, 9002, 8, 7, 9003]) == 3)
        #expect(KVPhasePieces.digitOffset([5, 6], [5, 6]) == 2)
        #expect(KVPhasePieces.head(withSpecials: [2, 5, 6], plain: [5, 6]) == [2])
        #expect(KVPhasePieces.head(withSpecials: [5, 6], plain: [5, 6]).isEmpty)
        #expect(KVPhasePieces.head(withSpecials: [2, 5, 7], plain: [5, 6]).isEmpty)
    }

    @Test("The design asks for every phase bin at every depth and key, and gives each depth and key its own fold")
    func designCoversEveryCell() {
        let design = KVPhaseDesign(length: 2000, bins: 4, depths: [0.1, 0.4], keys: 2)
        let specs = design.specs(KVPhaseChunks(ranges: [64 ..< 476, 476 ..< 975]))
        #expect(specs.count == 16)
        #expect(Set(specs.map(\.fold)) == [0, 1, 2, 3])
        #expect(Set(specs.map(\.key)) == [48_291, 73_516])
        #expect(Set(specs.filter { $0.depth == 0.1 }.map(\.requested.chunkStart)) == [64])
        #expect(Set(specs.filter { $0.depth == 0.4 }.map(\.requested.chunkStart)) == [476])
        #expect(design.specs(KVPhaseChunks(ranges: [])).isEmpty)
        #expect(KVPhaseText.decoy(for: 48_291) == 58_291 && KVPhaseText.decoy(for: 94_605) == 84_605)
    }

    @Test("The paired 95% interval over four held-out differences uses Student's t with three degrees of freedom")
    func pairedIntervalUsesStudentT() throws {
        let interval = try #require(KVPhaseStatistics.pairedInterval([2.4, 2.51, 2.62, 2.73]))
        #expect(Self.relativeGap(interval.mean, 2.565) < 1e-9)
        #expect(Self.relativeGap(interval.low, 2.339063) < 1e-4)
        #expect(Self.relativeGap(interval.high, 2.790937) < 1e-4)
        #expect(KVPhaseStatistics.pairedInterval([1]) == nil)
    }

    @Test("A dip of 2.4 nats at the same phase bin in every fold, over a flat fp16 control, is phase-sensitive")
    func repeatedDipIsPhaseSensitive() throws {
        let dip = Self.samples { bin, fold in bin == 15 ? -2.4 - 0.1 * Double(fold) : 0.01 * Double(fold) }
        let flat = Self.samples { _, fold in 0.01 * Double(fold) }
        let verdict = KVPhaseStatistics.verdict(dip, control: flat, bins: Self.bins, threshold: KVPhaseStatistics.natsThreshold)
        let heldOut = try #require(verdict.heldOutSwing), low = try #require(verdict.low), high = try #require(verdict.high)
        #expect(Self.relativeGap(verdict.swing, 2.565) < 1e-9)
        #expect(Self.relativeGap(heldOut, 2.565) < 1e-9)
        #expect(low > 2.3 && high < 2.8)
        #expect(verdict.controlSwing < 1e-12 && verdict.ratio == nil)
        #expect(verdict.binMeans.count == Self.bins && verdict.binMeans.allSatisfy { $0 != nil })
        #expect(verdict.isPhaseSensitive)
    }

    @Test("The same dip is not phase-sensitive when the fp16 control swings by more than a third of it")
    func dipUnderThreeTimesTheControlIsNotSensitive() throws {
        let dip = Self.samples { bin, fold in bin == 15 ? -2.4 - 0.1 * Double(fold) : 0.01 * Double(fold) }
        let control = Self.samples { bin, _ in bin == 15 ? -1 : 0 }
        let verdict = KVPhaseStatistics.verdict(dip, control: control, bins: Self.bins, threshold: KVPhaseStatistics.natsThreshold)
        let ratio = try #require(verdict.ratio)
        #expect(Self.relativeGap(ratio, 2.565) < 1e-9)
        #expect(!verdict.isPhaseSensitive)
    }

    @Test("Dips that land on a different phase bin in every fold swing the bin means by 0.6 nats but vanish on held-out folds, so the mode is flat")
    func scatteredDipsAreFlat() {
        let scattered = Self.samples { bin, fold in bin == 3 * fold + 1 ? -2.4 : 0 }
        let flat = Self.samples { _, _ in 0 }
        let verdict = KVPhaseStatistics.verdict(scattered, control: flat, bins: Self.bins, threshold: KVPhaseStatistics.natsThreshold)
        #expect(Self.relativeGap(verdict.swing, 0.6) < 1e-9)
        #expect(verdict.heldOutSwing == 0 && verdict.low == 0 && verdict.high == 0)
        #expect(!verdict.isPhaseSensitive)
    }

    @Test("A phase bin the greedy answer always misses is a 100-point accuracy swing; one fold alone gives no interval and no verdict")
    func accuracySwingAndSingleFold() {
        let hits = Self.samples { bin, _ in bin == 15 ? 0 : 100 }
        let always = Self.samples { _, _ in 100 }
        let verdict = KVPhaseStatistics.verdict(hits, control: always, bins: Self.bins, threshold: KVPhaseStatistics.accuracyThreshold)
        #expect(verdict.swing == 100 && verdict.low == 100 && verdict.isPhaseSensitive)
        let single = KVPhaseStatistics.verdict(
            hits.filter { $0.fold == 0 }, control: always, bins: Self.bins, threshold: KVPhaseStatistics.accuracyThreshold)
        #expect(single.swing == 100 && single.heldOutSwing == nil && !single.isPhaseSensitive)
    }

    static func cell(bin: Int, fold: Int, delta: Double, correct: Bool, placed: Bool = true) -> KVPhaseCell {
        let placement = KVPhasePlacement(chunkStart: 128, chunkSize: 64, bin: bin, token: 128 + bin * 4)
        return KVPhaseCell(
            mode: "quest16", depth: 0.25, key: 48_291, fold: fold, promptTokens: 2000, requested: placement,
            achieved: placed ? placement : nil, firstDigit: placement.token, referenceLogProbability: -0.05,
            logProbability: -0.05 + delta, answerKL: -delta, referenceCorrect: true, correct: correct, engaged: 6,
            tokenLogProbabilities: [-0.05 + delta])
    }

    @Test("A summary over cells reads the phase bin each cell achieved, scores the mode by its log-probability change against fp16, drops cells that landed outside every chunk, and treats fp16 itself as a control")
    func summaryFromCells() {
        var cells: [KVPhaseCell] = []
        for fold in 0 ..< Self.folds {
            for bin in 0 ..< Self.bins {
                cells.append(Self.cell(bin: bin, fold: fold, delta: bin == 15 ? -2.4 - 0.1 * Double(fold) : 0, correct: bin != 15))
            }
        }
        cells.append(Self.cell(bin: 3, fold: 0, delta: -50, correct: false, placed: false))
        let summary = KVPhaseSummary(cells, bins: Self.bins, isReference: false)
        #expect(summary.placedCells == Self.folds * Self.bins)
        #expect(summary.logProbability.isPhaseSensitive && summary.accuracy.isPhaseSensitive && summary.isPhaseSensitive)
        #expect(Self.relativeGap(summary.logProbability.swing, 2.55) < 1e-9)
        #expect(summary.accuracy.swing == 100 && summary.accuracy.controlSwing == 0)
        #expect(Self.relativeGap(summary.meanAnswerKL, 2.55 / 16) < 1e-9)
        let control = KVPhaseSummary(cells, bins: Self.bins, isReference: true)
        #expect(!control.logProbability.isPhaseSensitive && control.logProbability.swing < 1e-12)
        #expect(cells[0].line.contains("mode=quest16") && cells[0].line.contains("chunk=128+64 offset=0 bin=0"))
        #expect(summary.logProbability.line.contains("sensitive=true"))
    }
}

@Suite("Phase-sensitivity harness on tiny models: the needle's first digit lands on the requested phase of the chunks the cache really formed, and every cell is scored against fp16 on the same prompt (#1001)")
struct KVPhaseHarnessTests {
    static let design = KVPhaseDesign(length: 2000, bins: 4, depths: [0.1, 0.4], keys: 2)

    static func layout(_ mode: KVPhaseMode, family: TinyModel.Family = .qwen3HeadDim32) async throws -> KVPhaseLayout {
        let design = Self.design
        return try await TinyModel.container(family).perform { (context: ModelContext) -> KVPhaseLayout in
            try KVPhaseHarness.layout(mode, design: design, corpus: nil, context: context)
        }
    }

    @Test("On a tiny Qwen3 every cell of the sweep is produced with its first digit on the requested token and phase bin of the cache's own chunks, the compressor is engaged, and the statistics run",
          arguments: [KVPhaseMode.fp16, .zonedK8V4, .quest16, .moba])
    func sweepHitsEveryRequestedPhase(mode: KVPhaseMode) async throws {
        let design = Self.design
        let container = try TinyModel.container(.qwen3HeadDim32)
        let layout = try await container.perform { (context: ModelContext) -> KVPhaseLayout in
            try KVPhaseHarness.layout(mode, design: design, corpus: nil, context: context)
        }
        let specs = design.specs(layout.chunks)
        #expect(specs.count == design.bins * design.depths.count * design.keys)
        var cells: [KVPhaseCell] = []
        for spec in specs {
            cells.append(try await container.perform { (context: ModelContext) -> KVPhaseCell in
                try KVPhaseHarness.cell(spec, mode: mode, design: design, corpus: nil, context: context)
            })
        }
        for (cell, spec) in zip(cells, specs) {
            #expect(cell.firstDigit == spec.requested.token)
            #expect(cell.achieved == spec.requested)
            #expect(cell.promptTokens == design.length)
            #expect(cell.logProbability.isFinite && cell.referenceLogProbability.isFinite)
            #expect(cell.tokenLogProbabilities.count == KVPhaseText.answer(key: spec.key).unicodeScalars.count)
            #expect(mode == .fp16 ? cell.engaged == 0 && cell.delta == 0 : cell.engaged > 0)
        }
        let summary = KVPhaseSummary(cells, bins: design.bins, isReference: mode == .fp16)
        #expect(summary.placedCells == specs.count)
        #expect(summary.logProbability.binMeans.allSatisfy { $0 != nil })
        #expect(summary.logProbability.swing.isFinite && summary.logProbability.controlSwing.isFinite)
        #expect(summary.logProbability.heldOutSwing?.isFinite == true)
    }

    @Test("The chunks read from a zoned or evicting cache after each forward are the ones KVZones gives for the prefill forwards that really ran: 500-token chunks after the sinks at 2000 tokens, not a fixed 512",
          arguments: [KVPhaseMode.zonedK8V4, .zonedK8V4Evict50, .evict50])
    func migratingCachesReportTheirOwnBoundaries(mode: KVPhaseMode) async throws {
        let layout = try await Self.layout(mode)
        #expect(Array(layout.updates.prefix(4)) == [500, 500, 500, 499])
        #expect(layout.updates.dropFirst(4).allSatisfy { $0 == 1 })
        #expect(layout.migrations == KVZones.standard.migratedTotals(updates: layout.updates))
        #expect(layout.chunks == KVPhaseChunks.migrated(origin: KVZones.standard.sinkTokens, totals: layout.migrations))
        #expect(layout.chunks.ranges == [64 ..< 476, 476 ..< 975])
    }

    @Test("Quest and MoBA report 64-token blocks aligned to token 0: Quest between its 128 sink tokens and its recent window, MoBA between the first and the last full block; fp16 gets the same grid as a nominal one",
          arguments: [KVPhaseMode.quest16, .moba, .fp16])
    func blockCachesReportTheTokenZeroGrid(mode: KVPhaseMode) async throws {
        let layout = try await Self.layout(mode)
        let stored = layout.updates.reduce(0, +)
        let block = QuestKVCache.blockTokens
        #expect(layout.migrations.isEmpty)
        #expect(layout.chunks.ranges.allSatisfy { $0.count == block && $0.lowerBound.isMultiple(of: block) })
        let first = try #require(layout.chunks.ranges.first), last = try #require(layout.chunks.ranges.last)
        switch mode {
        case .quest16:
            #expect(first.lowerBound == QuestKVCache.sinkTokens)
            #expect(last.upperBound == (stored - QuestKVCache.windowTokens) / block * block)
        case .moba:
            #expect(first.lowerBound == SageMXKVCache.blockTokens)
            #expect(last.upperBound == (stored / block - 1) * block)
        default:
            #expect(first.lowerBound == 0)
            #expect(last.upperBound == stored / block * block)
        }
    }

    @Test("A mode the model would bypass or cannot rank is a refusal: KV-shared Gemma 4 refuses Quest, KVarN, MoBA, NSA, zoned and eviction; non-KV-shared Gemma 4 accepts Quest/KVarN/MoBA/NSA/zoned and refuses eviction; varied-k_norm Qwen3 accepts zoned eviction; update-reading models without uniform k_norm accept fp16 eviction")
    func refusalsFollowHowTheModelReadsItsCache() throws {
        let gemmaShared = try TinyModel.make(.gemma4)
        let gemmaGlobal = try TinyModel.make(.gemma4KEqV)
        let qwen = try ZonedKVCacheEngineTests.qwen3(hiddenSize: 128, variedKeyNorm: true)
        let updateReader = SelfAttendingModel()
        for mode in [KVPhaseMode.quest16, .kvarn, .moba, .nsa, .zonedK8V4] {
            #expect(try mode.refusal(gemmaShared) != nil, "\(mode) on KV-shared Gemma 4")
            #expect(try mode.refusal(gemmaGlobal) == nil, "\(mode) on non-KV-shared Gemma 4")
            #expect(try mode.refusal(qwen) == nil, "\(mode) on Qwen3")
        }
        #expect(try KVPhaseMode.zonedK8V4Evict50.refusal(gemmaShared) != nil)
        #expect(try KVPhaseMode.zonedK8V4Evict50.refusal(gemmaGlobal) != nil)
        #expect(try KVPhaseMode.zonedK8V4Evict50.refusal(qwen) == nil)
        #expect(try KVPhaseMode.evict50.refusal(gemmaShared) != nil)
        #expect(try KVPhaseMode.evict50.refusal(gemmaGlobal) != nil)
        #expect(try KVPhaseMode.evict50.refusal(qwen) != nil)
        #expect(try KVPhaseMode.evict50.refusal(updateReader) == nil)
        for mode in [KVPhaseMode.fp16, .uniformQ4] {
            #expect(try mode.refusal(gemmaShared) == nil && mode.refusal(gemmaGlobal) == nil && mode.refusal(qwen) == nil)
        }
        #expect(Set(KVPhaseMode.allCases.map(\.rawValue)).isSuperset(of: ["fp16", "uniform-q4", "quest16", "kvarn", "moba", "nsa", "zoned-k8v4", "zoned-k8v4-evict50"]))
    }
}
