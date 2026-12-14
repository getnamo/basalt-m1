import Foundation
import BasaltCore

struct KVPhasePlacement: Sendable, Equatable, Codable {
    let chunkStart: Int
    let chunkSize: Int
    let bin: Int
    let token: Int

    var offset: Int { token - chunkStart }
}

struct KVPhaseChunks: Sendable, Equatable {
    let ranges: [Range<Int>]

    static func grid(size: Int, from start: Int, to end: Int) -> KVPhaseChunks {
        guard size > 0, start >= 0, end > start else { return KVPhaseChunks(ranges: []) }
        let first = (start + size - 1) / size
        let last = end / size
        guard first < last else { return KVPhaseChunks(ranges: []) }
        return KVPhaseChunks(ranges: (first ..< last).map { ($0 * size) ..< (($0 + 1) * size) })
    }

    static func migrated(origin: Int, totals: [Int]) -> KVPhaseChunks {
        var ranges: [Range<Int>] = []
        var previous = 0
        for total in totals where total > previous {
            ranges.append((origin + previous) ..< (origin + total))
            previous = total
        }
        return KVPhaseChunks(ranges: ranges)
    }

    static func distance(_ chunk: Range<Int>, to token: Int) -> Int {
        chunk.contains(token) ? 0 : min(abs(chunk.lowerBound - token), abs(chunk.upperBound - 1 - token))
    }

    func placement(of token: Int, bins: Int) -> KVPhasePlacement? {
        guard bins > 0, let chunk = ranges.first(where: { $0.contains(token) }), chunk.count >= bins else { return nil }
        return KVPhasePlacement(
            chunkStart: chunk.lowerBound, chunkSize: chunk.count,
            bin: (token - chunk.lowerBound) * bins / chunk.count, token: token)
    }

    func placement(depth: Double, length: Int, bin: Int, of bins: Int) -> KVPhasePlacement? {
        guard bins > 0, (0 ..< bins).contains(bin) else { return nil }
        let wanted = Int(Double(length) * depth)
        let wide = ranges.filter { $0.count >= bins }
        guard let chunk = wide.min(by: { Self.distance($0, to: wanted) < Self.distance($1, to: wanted) }) else { return nil }
        return KVPhasePlacement(
            chunkStart: chunk.lowerBound, chunkSize: chunk.count, bin: bin,
            token: chunk.lowerBound + (bin * chunk.count + bins - 1) / bins)
    }
}

extension KVZones {
    func migratedTotals(updates: [Int]) -> [Int] {
        var stored = 0
        var migrated = 0
        var totals: [Int] = []
        for size in updates {
            stored += size
            let exact = stored - migrated
            let overflow = exact - min(sinkTokens, exact) - windowTokens
            if overflow >= migrationStep { migrated += overflow }
            totals.append(migrated)
        }
        return totals
    }
}

enum KVPhaseText {
    static let question = "\nWhat is the pass key? The pass key is"
    static let keys = [48_291, 73_516, 29_754, 61_038, 85_163, 37_429, 52_870, 94_605]

    static func needle(key: Int) -> String { "\nThe pass key is \(key). Remember it.\n" }
    static func answer(key: Int) -> String { " \(key)" }
    static func decoy(for key: Int) -> Int { key + (key >= 90_000 ? -10_000 : 10_000) }
}

struct KVPhasePieces: Sendable, Equatable {
    let head: [Int]
    let before: [Int]
    let after: [Int]
    let needle: [Int]
    let digitOffset: Int
    let question: [Int]
    let answer: [Int]

    static func head(withSpecials: [Int], plain: [Int]) -> [Int] {
        guard withSpecials.count > plain.count, Array(withSpecials.suffix(plain.count)) == plain else { return [] }
        return Array(withSpecials.dropLast(plain.count))
    }

    static func digitOffset(_ needle: [Int], _ decoy: [Int]) -> Int {
        var shared = 0
        while shared < min(needle.count, decoy.count), needle[shared] == decoy[shared] { shared += 1 }
        return shared
    }

    func prompt(firstDigitAt token: Int, length: Int) -> [Int]? {
        let start = token - digitOffset
        let left = start - head.count
        let right = length - start - needle.count - question.count
        guard left >= 0, right >= 0, left <= before.count, right <= after.count else { return nil }
        var tokens = head
        tokens += before.suffix(left)
        tokens += needle
        tokens += after.prefix(right)
        tokens += question
        return tokens
    }

    func firstDigit(in prompt: [Int]) -> Int? {
        guard !needle.isEmpty, prompt.count >= needle.count else { return nil }
        let start = (0 ... (prompt.count - needle.count)).first { prompt[$0 ..< ($0 + needle.count)].elementsEqual(needle) }
        return start.map { $0 + digitOffset }
    }
}

struct KVPhaseCellSpec: Sendable, Equatable {
    let depth: Double
    let key: Int
    let fold: Int
    let requested: KVPhasePlacement
}

struct KVPhaseDesign: Sendable, Equatable {
    var length = 16_000
    var bins = 16
    var depths = [0.25, 0.75]
    var keys = 2

    var pickedKeys: [Int] { Array(KVPhaseText.keys.prefix(max(1, keys))) }

    func specs(_ chunks: KVPhaseChunks) -> [KVPhaseCellSpec] {
        let picked = pickedKeys
        var specs: [KVPhaseCellSpec] = []
        for (depthIndex, depth) in depths.enumerated() {
            for (keyIndex, key) in picked.enumerated() {
                for bin in 0 ..< max(0, bins) {
                    guard let placement = chunks.placement(depth: depth, length: length, bin: bin, of: bins) else { continue }
                    specs.append(KVPhaseCellSpec(depth: depth, key: key, fold: depthIndex * picked.count + keyIndex, requested: placement))
                }
            }
        }
        return specs
    }
}

struct KVPhaseCell: Sendable, Equatable, Codable {
    let mode: String
    let depth: Double
    let key: Int
    let fold: Int
    let promptTokens: Int
    let requested: KVPhasePlacement
    let achieved: KVPhasePlacement?
    let firstDigit: Int
    let referenceLogProbability: Double
    let logProbability: Double
    let answerKL: Double
    let referenceCorrect: Bool
    let correct: Bool
    let engaged: Int
    let tokenLogProbabilities: [Double]

    var delta: Double { logProbability - referenceLogProbability }

    var line: String {
        let landed = achieved.map { "chunk=\($0.chunkStart)+\($0.chunkSize) offset=\($0.offset) bin=\($0.bin)" } ?? "outside every chunk"
        return String(
            format: "mode=%@ depth=%.2f key=%d fold=%d prompt=%d requested=%d firstDigit=%d %@ logp=%.4f fp16=%.4f delta=%.4f kl=%.4f correct=%@ fp16Correct=%@ engaged=%d",
            mode, depth, key, fold, promptTokens, requested.token, firstDigit, landed, logProbability, referenceLogProbability,
            delta, answerKL, String(correct), String(referenceCorrect), engaged)
    }
}

struct KVPhaseSample: Sendable, Equatable {
    let bin: Int
    let fold: Int
    let value: Double
}

struct KVPhaseVerdict: Sendable, Equatable, Codable {
    let binMeans: [Double?]
    let swing: Double
    let heldOutSwing: Double?
    let low: Double?
    let high: Double?
    let controlSwing: Double
    let ratio: Double?
    let threshold: Double
    let isPhaseSensitive: Bool

    var line: String {
        let number = { (value: Double?) in value.map { String(format: "%.4f", $0) } ?? "n/a" }
        return "swing=\(number(swing)) heldOut=\(number(heldOutSwing)) ci95=[\(number(low)),\(number(high))] fp16Swing=\(number(controlSwing)) ratio=\(number(ratio)) threshold=\(threshold) sensitive=\(isPhaseSensitive)"
    }
}

enum KVPhaseStatistics {
    static let natsThreshold = 0.5
    static let accuracyThreshold = 10.0
    static let controlMultiple = 3.0
    static let studentT975 = [
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
    ]

    static func binMeans(_ samples: [KVPhaseSample], bins: Int) -> [Double?] {
        var sums = [Double](repeating: 0, count: max(0, bins))
        var counts = [Int](repeating: 0, count: max(0, bins))
        for sample in samples where sums.indices.contains(sample.bin) && sample.value.isFinite {
            sums[sample.bin] += sample.value
            counts[sample.bin] += 1
        }
        var means: [Double?] = []
        for bin in sums.indices {
            means.append(counts[bin] > 0 ? sums[bin] / Double(counts[bin]) : nil)
        }
        return means
    }

    static func swing(_ means: [Double?]) -> Double {
        let present = means.compactMap { $0 }
        guard let high = present.max(), let low = present.min() else { return 0 }
        return high - low
    }

    static func heldOutDifferences(_ samples: [KVPhaseSample], bins: Int) -> [Double] {
        var differences: [Double] = []
        for fold in Set(samples.map(\.fold)).sorted() {
            let train = binMeans(samples.filter { $0.fold != fold }, bins: bins)
            let test = binMeans(samples.filter { $0.fold == fold }, bins: bins)
            var paired: [(train: Double, test: Double)] = []
            for bin in train.indices {
                if let trained = train[bin], let held = test[bin] { paired.append((train: trained, test: held)) }
            }
            guard let top = paired.max(by: { $0.train < $1.train }), let bottom = paired.min(by: { $0.train < $1.train }) else { continue }
            differences.append(top.test - bottom.test)
        }
        return differences
    }

    static func pairedInterval(_ differences: [Double]) -> (mean: Double, low: Double, high: Double)? {
        guard differences.count > 1 else { return nil }
        let count = Double(differences.count)
        let mean = differences.reduce(0, +) / count
        let variance = differences.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / (count - 1)
        let quantile = studentT975[min(differences.count - 1, studentT975.count) - 1]
        let half = quantile * (variance / count).squareRoot()
        return (mean, mean - half, mean + half)
    }

    static func verdict(_ samples: [KVPhaseSample], control: [KVPhaseSample], bins: Int, threshold: Double) -> KVPhaseVerdict {
        let means = binMeans(samples, bins: bins)
        let observed = swing(means)
        let controlSwing = swing(binMeans(control, bins: bins))
        let interval = pairedInterval(heldOutDifferences(samples, bins: bins))
        let low = interval?.low ?? -Double.infinity
        let sensitive = observed >= threshold && low > 0 && observed >= controlMultiple * controlSwing
        return KVPhaseVerdict(
            binMeans: means, swing: observed, heldOutSwing: interval?.mean, low: interval?.low, high: interval?.high,
            controlSwing: controlSwing, ratio: controlSwing > 0 ? observed / controlSwing : nil, threshold: threshold,
            isPhaseSensitive: sensitive)
    }
}

struct KVPhaseSummary: Sendable, Equatable, Codable {
    let logProbability: KVPhaseVerdict
    let accuracy: KVPhaseVerdict
    let meanAnswerKL: Double
    let placedCells: Int

    var isPhaseSensitive: Bool { logProbability.isPhaseSensitive || accuracy.isPhaseSensitive }

    init(_ cells: [KVPhaseCell], bins: Int, isReference: Bool) {
        let placed = cells.filter { $0.achieved != nil }
        let reference = Self.samples(placed, { $0.referenceLogProbability })
        let deltas = Self.samples(placed, { $0.delta })
        let hits = Self.samples(placed, { $0.correct ? 100.0 : 0.0 })
        let referenceHits = Self.samples(placed, { $0.referenceCorrect ? 100.0 : 0.0 })
        logProbability = KVPhaseStatistics.verdict(
            isReference ? reference : deltas, control: reference, bins: bins, threshold: KVPhaseStatistics.natsThreshold)
        accuracy = KVPhaseStatistics.verdict(hits, control: referenceHits, bins: bins, threshold: KVPhaseStatistics.accuracyThreshold)
        let divergences = placed.map(\.answerKL).filter(\.isFinite)
        meanAnswerKL = divergences.isEmpty ? 0 : divergences.reduce(0, +) / Double(divergences.count)
        placedCells = placed.count
    }

    static func samples(_ cells: [KVPhaseCell], _ value: (KVPhaseCell) -> Double) -> [KVPhaseSample] {
        var samples: [KVPhaseSample] = []
        for cell in cells {
            if let achieved = cell.achieved { samples.append(KVPhaseSample(bin: achieved.bin, fold: cell.fold, value: value(cell))) }
        }
        return samples
    }
}

struct KVPhaseLayout: Sendable, Equatable {
    let chunks: KVPhaseChunks
    let updates: [Int]
    let migrations: [Int]

    var line: String {
        let sizes = Set(chunks.ranges.map(\.count)).sorted()
        let forwards = Set(updates.filter { $0 > 1 }).sorted()
        let span = chunks.ranges.first.flatMap { first in chunks.ranges.last.map { "\(first.lowerBound)..<\($0.upperBound)" } } ?? "none"
        return "chunks=\(chunks.ranges.count) span=\(span) chunkSizes=\(sizes) prefillForwards=\(forwards) migrated=\(migrations.last ?? 0)"
    }
}

struct KVPhaseReport: Encodable {
    let model: String
    let commit: String
    let mode: String
    let contextTokens: Int
    let bins: Int
    let depths: [Double]
    let keys: [Int]
    let refusal: String?
    let chunks: [[Int]]
    let prefillForwards: [Int]
    let peakMemoryBytes: Int
    let cells: [KVPhaseCell]
    let summary: KVPhaseSummary?
}

struct KVPhaseFailure: Error, CustomStringConvertible {
    let description: String
}
