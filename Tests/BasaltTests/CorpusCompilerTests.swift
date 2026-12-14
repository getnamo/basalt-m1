import ArgumentParser
@testable import BasaltCLI
import BasaltWSC
import CryptoKit
import Foundation
import Testing

@Suite("CorpusCompiler external MKN and BWST format (#1034)")
struct CorpusCompilerTests {
    private static let sampleSHA256: [UInt8] = Array(SHA256.hash(data: Data("basalt-wsc-test-tokenizer".utf8)))

    @Test("Quantization covers [-15.9375, 0.0] within half a step and maps 255 to 0.0")
    func quantizationRoundTripAndEndpoints() throws {
        #expect(PackedContinuation.quantizeLogProb(0.0) == 255)
        #expect(PackedContinuation.quantizeLogProb(1.25) == 255)
        #expect(PackedContinuation.quantizeLogProb(-15.9375) == 0)
        #expect(PackedContinuation.quantizeLogProb(-50.0) == 0)
        #expect(PackedContinuation.quantizeLogProb(-.infinity) == 0)
        #expect(PackedContinuation.quantizeLogProb(.nan) == 0)

        let zeroPacked = try PackedContinuation(tokenID: 42, quantizedLogProb: 255)
        #expect(zeroPacked.logProb == 0.0)
        let minPacked = try PackedContinuation(tokenID: 42, quantizedLogProb: 0)
        #expect(abs(minPacked.logProb - (-15.9375)) < 1e-6)

        var previousQ: UInt8 = 0
        var probe: Float = -15.9375
        while probe <= 0.0 {
            let q = PackedContinuation.quantizeLogProb(probe)
            #expect(q >= previousQ)
            previousQ = q
            let packed = try PackedContinuation(tokenID: 123_456, logProb: probe)
            #expect(packed.tokenID == 123_456)
            #expect(abs(packed.logProb - probe) <= 0.03125 + 1e-5)
            probe += 0.005
        }
    }

    @Test("External 3-pass compile produces byte-identical 16 KiB-aligned outputs under tiny RAM budget")
    func deterministicOutputWithExternalSpill() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "bwst-det-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        var docs: [[UInt32]] = []
        for rep in 0 ..< 160 {
            let tail = UInt32(10 + (rep % 12))
            docs.append([1, 2, 3, 4, 5, 6, tail, 7, 8, 9, 1, 2, 3, tail])
        }
        let config = try CorpusCompileConfiguration(
            tokenizerSHA256: Self.sampleSHA256,
            vocabSize: 32,
            orderRange: 2 ... 6,
            pruning: CorpusPruningPolicy(topK: 8, minCount: 2, variableLengthPayload: true),
            memoryBudget: .bytes(16_384)
        )
        let urlA = dir.appending(path: "outA.bwst")
        let urlB = dir.appending(path: "outB.bwst")
        let reportA = try CorpusCompiler.compile(documents: docs, configuration: config, to: urlA)
        let reportB = try CorpusCompiler.compile(documents: docs, configuration: config, to: urlB)

        let dataA = try Data(contentsOf: urlA)
        let dataB = try Data(contentsOf: urlB)
        #expect(dataA == dataB)
        #expect(reportA == reportB)
        #expect(dataA.count % 16_384 == 0)
        let expectedMagic = Array("BWST\0\0\0\u{01}".utf8)
        #expect(expectedMagic == BWSTFormat.magic)
        #expect(Array(dataA.prefix(8)) == expectedMagic)
        #expect(reportA.header.mphfOffset % 16_384 == 0)
        #expect(reportA.header.recordsOffset % 16_384 == 0)
        #expect(reportA.contextCount > 0)

        let verified = try BWSTVerifier.verify(url: urlA, expectedTokenizerSHA256: Self.sampleSHA256)
        #expect(verified.header == reportA.header)
    }

    @Test("VocabSize > 65535 uses full uint24 range and rejects overflow cleanly")
    func largeVocabAndCorruptionValidation() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "bwst-vocab-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let highA: UInt32 = 151_935
        let highB: UInt32 = 1_234_567
        let highC: UInt32 = 16_777_215
        let docs = Array(repeating: [highA, highB, highC, highA, highB], count: 4)
        let config = try CorpusCompileConfiguration(
            tokenizerSHA256: Self.sampleSHA256,
            vocabSize: 16_777_216,
            orderRange: 2 ... 4,
            pruning: CorpusPruningPolicy(topK: 8, minCount: 2, variableLengthPayload: true)
        )
        let outURL = dir.appending(path: "large_vocab.bwst")
        let report = try CorpusCompiler.compile(documents: docs, configuration: config, to: outURL)
        let verified = try BWSTVerifier.verify(url: outURL, expectedTokenizerSHA256: Self.sampleSHA256)
        let entry = try #require(try BWSTVerifier.lookup(context: [highA, highB], in: outURL, header: verified.header, mphf: verified.mphf))
        #expect(entry.header.contextCount >= 4)
        let ids = (0 ..< Int(entry.header.count)).map { entry.entries[$0].tokenID }
        #expect(ids.contains(highC))
        #expect(report.header.vocabSize == 16_777_216)

        #expect(throws: BWSTError.tokenOutOfRange(16_777_216)) {
            _ = try PackedContinuation(tokenID: 16_777_216, logProb: -1.0)
        }
        try verifyTamperedRejections(validURL: outURL, expectedSHA: Self.sampleSHA256, tempDir: dir)
    }

    @Test("Modified Kneser-Ney matches tiny corpus reference with ∑P = 1 ± 1e-6 and clamped D_k")
    func exactMKNReferenceAndNormalization() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "bwst-mkn-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let stream: [UInt32] = [0, 1, 2, 0, 1, 3, 0, 1, 2, 0, 1, 4, 0, 2, 1, 2, 3, 4, 0, 1, 2]
        let reference = TinyCorpusMKNReference(tokens: stream, vocabSize: 5, maxOrder: 3)
        let config = try CorpusCompileConfiguration(
            tokenizerSHA256: Self.sampleSHA256,
            vocabSize: 5,
            orderRange: 2 ... 3,
            pruning: CorpusPruningPolicy(topK: 8, minCount: 1, variableLengthPayload: true)
        )
        let outURL = dir.appending(path: "mkn.bwst")
        let report = try CorpusCompiler.compile(documents: [stream], configuration: config, to: outURL)
        let verified = try BWSTVerifier.verify(url: outURL, expectedTokenizerSHA256: Self.sampleSHA256)

        for order in 1 ... 3 {
            let compiledD = try #require(report.discountsByOrder[order])
            let refD = try #require(reference.discounts[order])
            #expect(compiledD == refD)
            #expect(compiledD.d1 >= 0.0 && compiledD.d1 <= 1.0)
            #expect(compiledD.d2 >= 0.0 && compiledD.d2 <= 2.0)
            #expect(compiledD.d3Plus >= 0.0 && compiledD.d3Plus <= 3.0)
        }

        for context in [[UInt32(0)], [1], [2], [0, 1], [1, 2]] {
            let sum = (0 ..< UInt32(5)).reduce(0.0) { $0 + reference.probability(of: $1, given: context) }
            #expect(abs(sum - 1.0) <= 1e-6)
            let entry = try #require(try BWSTVerifier.lookup(context: context, in: outURL, header: verified.header, mphf: verified.mphf))
            #expect(entry.header.contextCount == UInt32(reference.rawContextCount(context)))
            var seenMass = 0.0
            for idx in 0 ..< Int(entry.header.count) {
                let item = entry.entries[idx]
                let refProb = reference.probability(of: item.tokenID, given: context)
                seenMass += refProb
                let expectedLogP = Float(log(max(1e-30, refProb)))
                #expect(abs(item.logProb - expectedLogP) <= 0.03125 + 1e-4)
            }
            #expect(abs(Double(entry.header.topKMass) - seenMass) <= 1e-2)
        }

        let degenerateDiscounts = MKNDiscounts.compute(order: 2, histogram: MKNCountHistogram(n1: 4, n2: 0, n3: 0, n4: 0))
        #expect(degenerateDiscounts.d1 >= 0.0 && degenerateDiscounts.d1 <= 1.0)
        #expect(degenerateDiscounts.d2 == 0.0 && degenerateDiscounts.d3Plus == 0.0)
    }
}

extension CorpusCompilerTests {
    @Test("SwiftMPHF is deterministic bijection < 4.5 bits/key and 32-bit fp guards unseen probes")
    func mphfBijectionAndFingerprintFalsePositiveRate() throws {
        var keys: [UInt64] = []
        keys.reserveCapacity(20_000)
        for i: UInt32 in 0 ..< 20_000 {
            let pair: [UInt32] = [i, i ^ 0x5555]
            keys.append(BWSTHash.contextKey(pair))
        }
        let mphf = try SwiftMPHF.build(keys: keys)
        #expect(mphf.bitsPerKey < 4.5)
        var slots = Set<Int>()
        for key in keys {
            let idx = try #require(mphf.index(for: key))
            #expect(idx >= 0 && idx < 20_000)
            #expect(slots.insert(idx).inserted)
        }
        let encoded = mphf.encode()
        let decoded = try SwiftMPHF.decode(from: RawSpan(elements: encoded.span))
        #expect(decoded == mphf)

        let dir = FileManager.default.temporaryDirectory.appending(path: "bwst-fpr-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let docs = Array(repeating: [UInt32(10), 11, 12, 13, 14, 15, 16], count: 4)
        let config = try CorpusCompileConfiguration(
            tokenizerSHA256: Self.sampleSHA256,
            vocabSize: 500_000,
            orderRange: 2 ... 4,
            pruning: CorpusPruningPolicy(topK: 8, minCount: 2, variableLengthPayload: true)
        )
        let outURL = dir.appending(path: "fpr.bwst")
        _ = try CorpusCompiler.compile(documents: docs, configuration: config, to: outURL)
        let verified = try BWSTVerifier.verify(url: outURL, expectedTokenizerSHA256: Self.sampleSHA256)

        var falsePositives = 0
        for probe in 100_000 ..< 200_000 {
            let ctx = [UInt32(probe), UInt32(probe + 1)]
            if try BWSTVerifier.lookup(context: ctx, in: outURL, header: verified.header, mphf: verified.mphf) != nil {
                falsePositives += 1
            }
        }
        #expect(falsePositives <= 1)
    }

    @Test("Compression exceeds 3.0x on multi-order table and basalt wsc compile CLI runs cleanly")
    func compressionRatioAndCLIExecution() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "bwst-cli-\(UUID().uuidString)")
        let modelDir = dir.appending(path: "model")
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let tokJSON = Data("{\"model\":{\"vocab\":{\"a\":0,\"b\":1}}}".utf8)
        let cfgJSON = Data("{\"vocab_size\":65536}".utf8)
        try tokJSON.write(to: modelDir.appending(path: "tokenizer.json"))
        try cfgJSON.write(to: modelDir.appending(path: "config.json"))
        let expectedSHA = Array(SHA256.hash(data: tokJSON))

        var tokenBytes: [UInt8] = []
        tokenBytes.reserveCapacity(120_000)
        for rep in 0 ..< 4 {
            let _ = rep
            for ctxBase: UInt32 in 0 ..< 1_500 {
                let t0 = (ctxBase * 7 + 1) % 60_000
                let t1 = (ctxBase * 13 + 3) % 60_000
                for nextOffset: UInt32 in 0 ..< 4 {
                    BWSTByteCodec.appendLE(t0, to: &tokenBytes)
                    BWSTByteCodec.appendLE(t1, to: &tokenBytes)
                    BWSTByteCodec.appendLE((t1 + nextOffset + 1) % 60_000, to: &tokenBytes)
                }
            }
        }
        let corpusFile = dir.appending(path: "tokens.u32")
        try Data(tokenBytes).write(to: corpusFile)
        let outFile = dir.appending(path: "domain.bwst")

        let cmd = try BasaltCLI.parseAsRoot([
            "wsc", "compile",
            "--corpus", corpusFile.path,
            "--model", modelDir.path,
            "--out", outFile.path,
            "--top-k", "8",
            "--min-count", "3",
            "--memory-budget-mb", "32",
            "--min-n", "2",
            "--max-n", "8",
        ])
        var compileCmd = try #require(cmd as? WSCCommand.Compile)
        try await compileCmd.run()

        let verified = try BWSTVerifier.verify(url: outFile, expectedTokenizerSHA256: expectedSHA)
        #expect(verified.header.contextCount >= 3_000)
        #expect(verified.mphf.bitsPerKey < 4.5)
        let rawRowBytes: Double = 148.0
        let rawBaseline = Double(verified.header.contextCount) * rawRowBytes
        let ratio = rawBaseline / Double(verified.header.totalFileSize)
        print("WSC-01 measured: contexts=\(verified.header.contextCount) mphfBitsPerKey=\(String(format: "%.3f", verified.mphf.bitsPerKey)) compression=\(String(format: "%.2fx", ratio))")
        #expect(ratio >= 3.0)
    }
}

extension CorpusCompilerTests {
    @Test("xxHash64 canonical vectors, fixed-length BWST, empty corpus, and CLI validation errors")
    func xxHash64FixedLengthEmptyAndValidation() async throws {
        let emptyBytes: [UInt8] = []
        #expect(BWSTHash.xxHash64(RawSpan(elements: emptyBytes.span), seed: 0) == 0xEF46_DB37_51D8_E999)
        let abcBytes = Array("abc".utf8)
        #expect(BWSTHash.xxHash64(RawSpan(elements: abcBytes.span), seed: 0) == 0x44BC_2CF5_AD77_0999)

        let sixteenTokens: [UInt32] = (0 ..< 16).map { UInt32($0 * 3 + 1) }
        var leBytes: [UInt8] = []
        for t in sixteenTokens { BWSTByteCodec.appendLE(t, to: &leBytes) }
        #expect(
            BWSTHash.hashTokens(sixteenTokens.span, seed: BWSTHash.contextKeySeed)
                == BWSTHash.xxHash64(RawSpan(elements: leBytes.span), seed: BWSTHash.contextKeySeed)
        )

        let dir = FileManager.default.temporaryDirectory.appending(path: "bwst-edge-\(UUID().uuidString)")
        let modelDir = dir.appending(path: "model")
        let corpusDir = dir.appending(path: "docs")
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: corpusDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let emptyConfig = try CorpusCompileConfiguration(tokenizerSHA256: Self.sampleSHA256, vocabSize: 16, orderRange: 2 ... 4)
        let emptyURL = dir.appending(path: "empty.bwst")
        let emptyReport = try CorpusCompiler.compile(documents: [], configuration: emptyConfig, to: emptyURL)
        #expect(emptyReport.contextCount == 0)
        #expect(emptyReport.outputByteCount == 32_768)
        _ = try BWSTVerifier.verify(url: emptyURL, expectedTokenizerSHA256: Self.sampleSHA256)

        try Data("{}".utf8).write(to: modelDir.appending(path: "tokenizer.json"))
        var binBytes: [UInt8] = []
        for _ in 0 ..< 4 {
            for t: UInt32 in [10, 20, 30, 40] { BWSTByteCodec.appendLE(t, to: &binBytes) }
        }
        try Data(binBytes).write(to: corpusDir.appending(path: "chunk.tokens"))
        let fixedOut = dir.appending(path: "fixed.bwst")

        let cmd = try BasaltCLI.parseAsRoot([
            "wsc", "compile",
            "--corpus", corpusDir.path,
            "--model", modelDir.path,
            "--out", fixedOut.path,
            "--top-k", "16",
            "--min-count", "2",
            "--min-n", "2",
            "--max-n", "4",
            "--fixed-length",
            "--json",
        ])
        var compileCmd = try #require(cmd as? WSCCommand.Compile)
        try await compileCmd.run()

        let verified = try BWSTVerifier.verify(url: fixedOut)
        #expect(!verified.header.isVariableLength)
        #expect(try BWSTVerifier.lookup(context: [10, 20], in: fixedOut, header: verified.header, mphf: verified.mphf) != nil)

        #expect(throws: Error.self) {
            _ = try BasaltCLI.parseAsRoot(["wsc", "compile", "--corpus", corpusDir.path, "--model", modelDir.path, "--out", fixedOut.path, "--top-k", "7"])
        }
    }

    private func verifyTamperedRejections(validURL: URL, expectedSHA: [UInt8], tempDir: URL) throws {
        let wrongSHA = [UInt8](repeating: 0xAA, count: 32)
        #expect(throws: BWSTError.self) {
            _ = try BWSTVerifier.verify(url: validURL, expectedTokenizerSHA256: wrongSHA)
        }
        let original = try Data(contentsOf: validURL)

        var badMagic = original
        badMagic[0] ^= 0xFF
        let magicURL = tempDir.appending(path: "bad_magic.bwst")
        try badMagic.write(to: magicURL)
        #expect(throws: BWSTError.badMagic) {
            _ = try BWSTVerifier.verify(url: magicURL, expectedTokenizerSHA256: expectedSHA)
        }

        var badPayload = original
        let midOffset = 16_384 + 8
        badPayload[midOffset] ^= 0x5A
        let payloadURL = tempDir.appending(path: "bad_payload.bwst")
        try badPayload.write(to: payloadURL)
        #expect(throws: BWSTError.self) {
            _ = try BWSTVerifier.verify(url: payloadURL, expectedTokenizerSHA256: expectedSHA)
        }

        let truncatedURL = tempDir.appending(path: "truncated.bwst")
        try original.prefix(original.count - 512).write(to: truncatedURL)
        #expect(throws: BWSTError.self) {
            _ = try BWSTVerifier.verify(url: truncatedURL, expectedTokenizerSHA256: expectedSHA)
        }
    }
}

private struct TinyCorpusMKNReference {
    let vocabSize: Int
    let maxOrder: Int
    var rawCounts: [Int: [[UInt32]: UInt64]] = [:]
    var adjustedCounts: [Int: [[UInt32]: UInt64]] = [:]
    var discounts: [Int: MKNDiscounts] = [:]

    init(tokens: [UInt32], vocabSize: Int, maxOrder: Int) {
        self.vocabSize = vocabSize
        self.maxOrder = maxOrder
        for k in 1 ... maxOrder {
            rawCounts[k] = [:]
            adjustedCounts[k] = [:]
        }
        for k in 1 ... maxOrder {
            for i in 0 ... (tokens.count - k) {
                let ng = Array(tokens[i ..< (i + k)])
                rawCounts[k]![ng, default: 0] += 1
            }
        }
        adjustedCounts[maxOrder] = rawCounts[maxOrder]
        for k in 1 ..< maxOrder {
            var leftSets: [[UInt32]: Set<UInt32>] = [:]
            for ng in rawCounts[k + 1]!.keys {
                let suffix = Array(ng.dropFirst())
                leftSets[suffix, default: []].insert(ng[0])
            }
            for (suffix, preds) in leftSets {
                adjustedCounts[k]![suffix] = UInt64(preds.count)
            }
        }
        for k in 1 ... maxOrder {
            var hist = MKNCountHistogram()
            for c in adjustedCounts[k]!.values where c > 0 { hist.record(count: c) }
            discounts[k] = MKNDiscounts.compute(order: k, histogram: hist)
        }
    }

    func rawContextCount(_ context: [UInt32]) -> UInt64 {
        let k = context.count + 1
        var total: UInt64 = 0
        for w in 0 ..< UInt32(vocabSize) {
            total += rawCounts[k]?[context + [w]] ?? 0
        }
        return total
    }

    func probability(of word: UInt32, given context: [UInt32]) -> Double {
        if context.isEmpty {
            let total = adjustedCounts[1]!.values.reduce(0, +)
            let count = adjustedCounts[1]![[word]] ?? 0
            return total > 0 ? Double(count) / Double(total) : 0.0
        }
        let k = context.count + 1
        let d = discounts[k]!
        var stats = MKNContextStats()
        for w in 0 ..< UInt32(vocabSize) {
            stats.add(adjustedCount: adjustedCounts[k]![context + [w]] ?? 0)
        }
        let count = adjustedCounts[k]![context + [word]] ?? 0
        let backoff = stats.backoffWeight(discounts: d)
        let lower = probability(of: word, given: Array(context.dropFirst()))
        return ModifiedKneserNey.interpolatedProbability(
            adjustedCount: count,
            denominator: stats.denominator,
            backoffWeight: backoff,
            discounts: d,
            lowerOrderProbability: lower
        )
    }
}
