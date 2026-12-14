import BasaltCore
@testable import BasaltWSC
import CryptoKit
import Darwin
import Foundation
import Synchronization
import Testing

private actor AsyncReadGate {
    private var enteredCountValue = 0
    private var released = false
    private var entryWaiters: [(target: Int, cont: CheckedContinuation<Void, Never>)] = []
    private var releaseWaiters: [CheckedContinuation<Void, Never>] = []

    var enteredCount: Int { enteredCountValue }

    func hold() async {
        enteredCountValue += 1
        var remaining: [(target: Int, cont: CheckedContinuation<Void, Never>)] = []
        for waiter in entryWaiters {
            if enteredCountValue >= waiter.target {
                waiter.cont.resume()
            } else {
                remaining.append(waiter)
            }
        }
        entryWaiters = remaining
        guard !released else { return }
        await withCheckedContinuation { releaseWaiters.append($0) }
    }

    func waitForEntry(count: Int = 1) async {
        guard enteredCountValue < count else { return }
        await withCheckedContinuation { entryWaiters.append((count, $0)) }
    }

    func release() {
        released = true
        let waiters = releaseWaiters
        releaseWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
    }
}

@Suite("BWSTArchive zero-copy mmap reader and WSCTieredCache Tier-1/Tier-2 async cache (#1035)")
struct BWSTArchiveTests {
    static let sampleSHA256: [UInt8] = Array(SHA256.hash(data: Data("basalt-wsc-archive-test".utf8)))

    static func buildSampleArchive(
        in dir: URL,
        name: String = "sample.bwst",
        variableLength: Bool = true
    ) throws -> (url: URL, header: BWSTHeader, mphf: SwiftMPHF) {
        var docs: [[UInt32]] = []
        for rep in 0 ..< 12 {
            let suffix = UInt32(20 + (rep % 3))
            docs.append([1, 2, 3, 4, 5, 6, suffix, 7, 8, 9, 10, 11])
            docs.append([100, 101, 102, 103, 104, 105, suffix])
        }
        let config = try CorpusCompileConfiguration(
            tokenizerSHA256: sampleSHA256,
            vocabSize: 512,
            orderRange: 2 ... 6,
            pruning: CorpusPruningPolicy(topK: 8, minCount: 2, variableLengthPayload: variableLength),
            memoryBudget: .bytes(16_384)
        )
        let url = dir.appending(path: name)
        _ = try CorpusCompiler.compile(documents: docs, configuration: config, to: url)
        let verified = try BWSTVerifier.verify(url: url, expectedTokenizerSHA256: sampleSHA256)
        return (url, verified.header, verified.mphf)
    }

    static func makeTempDir(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func resignHeaderCRC(_ data: inout Data) {
        let prefixSpan = RawSpan(elements: Array(data.prefix(160)).span)
        let crc = BWSTChecksum.crc32c(prefixSpan)
        var le = crc.littleEndian
        withUnsafeBytes(of: &le) { raw in
            for i in 0 ..< 4 { data[160 + i] = raw[i] }
        }
    }

    @Test("0444 read-only variable and fixed archives open via mmap and match BWSTVerifier across orders 2...6",
          arguments: [true, false])
    func readOnlyArchiveAndTieredQuery(variableLength: Bool) async throws {
        let dir = try Self.makeTempDir("bwst-0444")
        defer { try? FileManager.default.removeItem(at: dir) }
        let built = try Self.buildSampleArchive(in: dir, name: variableLength ? "var.bwst" : "fix.bwst", variableLength: variableLength)
        #expect(chmod(built.url.path, 0o444) == 0)
        defer { _ = chmod(built.url.path, 0o644) }

        let archive = try BWSTArchive.open(url: built.url, expectedTokenizerSHA256: Self.sampleSHA256)
        #expect(archive.minOrder == 2 && archive.maxOrder == 6)

        let contexts: [[UInt32]] = [[1], [1, 2], [1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 4, 5], [999, 998]]
        for ctx in contexts {
            let expected = try BWSTVerifier.lookup(context: ctx, in: built.url, header: built.header, mphf: built.mphf)
            let actual = try await archive.lookup(contextTokens: ctx)
            #expect(actual == expected)
        }
        #expect(try await archive.lookup(contextTokens: []) == nil)
        #expect(try await archive.lookup(contextTokens: [1, 2, 3, 4, 5, 6, 7]) == nil)

        let cache = try WSCTieredCache(archive: archive)
        await cache.warmTier1(contexts: [[1], [1, 2], [1, 2, 3]])
        let t1Hit = cache.tryLookupSync(contextTokens: [1, 2, 3])
        let t1Expected = try BWSTVerifier.lookup(context: [1, 2, 3], in: built.url, header: built.header, mphf: built.mphf)
        #expect(t1Hit == t1Expected && t1Hit != nil)

        cache.prefetch(contextTokens: [1, 2, 3, 4, 5], epoch: 1)
        await cache.drainInFlight()
        let t2Hit = cache.tryLookupSync(contextTokens: [1, 2, 3, 4, 5])
        let t2Expected = try BWSTVerifier.lookup(context: [1, 2, 3, 4, 5], in: built.url, header: built.header, mphf: built.mphf)
        #expect(t2Hit == t2Expected && t2Hit != nil)
        #expect(cache.stats.tier1Hits == 1 && cache.stats.tier2Hits == 1 && cache.stats.misses == 0)

        await cache.close()
        #expect(cache.isClosed)
        #expect(await archive.isClosed)
        #expect(cache.tryLookupSync(contextTokens: [1, 2, 3]) == nil)
    }

    @Test("Tokenizer SHA-256 mismatch and truncated/corrupt/overflow files fail cleanly with BWSTError")
    func validationRejectsCorruptAndTruncatedFiles() async throws {
        let dir = try Self.makeTempDir("bwst-corrupt")
        defer { try? FileManager.default.removeItem(at: dir) }
        let built = try Self.buildSampleArchive(in: dir)

        let wrongSHA = [UInt8](repeating: 0x5A, count: 32)
        #expect(throws: BWSTError.self) {
            _ = try BWSTArchive.open(url: built.url, expectedTokenizerSHA256: wrongSHA)
        }

        let missingURL = dir.appending(path: "missing.bwst")
        #expect(throws: BWSTError.self) {
            _ = try BWSTArchive.open(url: missingURL)
        }

        let original = try Data(contentsOf: built.url)
        try writeAndExpectBWSTError(Data(original.prefix(512)), to: dir.appending(path: "trunc_hdr.bwst"))
        try writeAndExpectBWSTError(Data(original.prefix(original.count - 512)), to: dir.appending(path: "trunc_body.bwst"))

        var badMagic = original
        badMagic[0] ^= 0xFF
        try writeAndExpectBWSTError(badMagic, to: dir.appending(path: "bad_magic.bwst"))

        var badVersion = original
        badVersion[8] = 99
        Self.resignHeaderCRC(&badVersion)
        try writeAndExpectBWSTError(badVersion, to: dir.appending(path: "bad_version.bwst"))

        var badHeaderCRC = original
        badHeaderCRC[160] ^= 0x01
        try writeAndExpectBWSTError(badHeaderCRC, to: dir.appending(path: "bad_hcrc.bwst"))

        var badMPHF = original
        badMPHF[Int(built.header.mphfOffset) + 8] ^= 0xAA
        try writeAndExpectBWSTError(badMPHF, to: dir.appending(path: "bad_mphf.bwst"))

        var badRecords = original
        badRecords[Int(built.header.recordsOffset)] ^= 0x55
        try writeAndExpectBWSTError(badRecords, to: dir.appending(path: "bad_records.bwst"))

        var misaligned = original
        var misVal = UInt64(16_388).littleEndian
        withUnsafeBytes(of: &misVal) { raw in
            for i in 0 ..< 8 { misaligned[80 + i] = raw[i] }
        }
        Self.resignHeaderCRC(&misaligned)
        try writeAndExpectBWSTError(misaligned, to: dir.appending(path: "misaligned.bwst"))

        var overflow = original
        var hugeOffset = UInt64(0xFFFF_FFFF_FFFF_C000).littleEndian
        var hugeSize = UInt64(16_384).littleEndian
        withUnsafeBytes(of: &hugeOffset) { raw in
            for i in 0 ..< 8 { overflow[80 + i] = raw[i] }
        }
        withUnsafeBytes(of: &hugeSize) { raw in
            for i in 0 ..< 8 { overflow[88 + i] = raw[i] }
        }
        Self.resignHeaderCRC(&overflow)
        try writeAndExpectBWSTError(overflow, to: dir.appending(path: "overflow.bwst"))

        var badHeaderAndIndex = original
        badHeaderAndIndex[Int(built.header.recordsOffset)] = 0xFF
        badHeaderAndIndex[Int(built.header.recordsOffset) + 7] = 0x7F
        let indexCorruptURL = dir.appending(path: "bad_var_index.bwst")
        try badHeaderAndIndex.write(to: indexCorruptURL)
        let fastArchive = try BWSTArchive.open(url: indexCorruptURL, expectedTokenizerSHA256: Self.sampleSHA256, validation: .headerAndIndex)
        await #expect(throws: BWSTError.self) {
            _ = try await fastArchive.lookup(contextTokens: [1, 2])
        }
        await fastArchive.close()
    }

    private func writeAndExpectBWSTError(_ data: Data, to url: URL) throws {
        try data.write(to: url)
        #expect(throws: BWSTError.self) {
            _ = try BWSTArchive.open(url: url, expectedTokenizerSHA256: Self.sampleSHA256)
        }
    }

    @Test("Tier-2 lookup times out deterministically with injected Clock, drops late results, and succeeds before deadline")
    func injectedClockTimeoutAndLateDrop() async throws {
        let dir = try Self.makeTempDir("bwst-clock")
        defer { try? FileManager.default.removeItem(at: dir) }
        let built = try Self.buildSampleArchive(in: dir)
        let expected = try #require(try BWSTVerifier.lookup(context: [1, 2, 3, 4, 5], in: built.url, header: built.header, mphf: built.mphf))

        let timeoutArchive = try BWSTArchive.open(url: built.url, expectedTokenizerSHA256: Self.sampleSHA256)
        let slowGate = AsyncReadGate()
        let clock = SteppingClock()
        let config = WSCTieredCacheConfiguration(tier1MaxEntries: 16, tier1MaxOrder: 4, wscTimeoutMs: 1.5)
        let cache = try WSCTieredCache(archive: timeoutArchive, configuration: config, clock: clock) { _ in
            await slowGate.hold()
            return expected
        }
        let timedOutTask = Task {
            await cache.lookup(contextTokens: [1, 2, 3, 4, 5], epoch: 1)
        }
        await slowGate.waitForEntry(count: 1)
        clock.advance(by: .milliseconds(2))
        let timedOutResult = await timedOutTask.value
        #expect(timedOutResult == nil)
        #expect(cache.tryLookupSync(contextTokens: [1, 2, 3, 4, 5]) == nil)

        await slowGate.release()
        await cache.drainInFlight()
        #expect(cache.tryLookupSync(contextTokens: [1, 2, 3, 4, 5]) == nil)
        #expect(cache.stats.lateDrops == 1)

        let fastGate = AsyncReadGate()
        let fastClock = SteppingClock()
        let fastArchive = try BWSTArchive.open(url: built.url, expectedTokenizerSHA256: Self.sampleSHA256)
        let fastCache = try WSCTieredCache(archive: fastArchive, configuration: config, clock: fastClock) { _ in
            await fastGate.hold()
            return expected
        }
        let fastTask = Task {
            await fastCache.lookup(contextTokens: [1, 2, 3, 4, 5], epoch: 1)
        }
        await fastGate.waitForEntry(count: 1)
        await fastGate.release()
        let fastResult = await fastTask.value
        #expect(fastResult == expected)
        #expect(fastCache.tryLookupSync(contextTokens: [1, 2, 3, 4, 5]) == expected)
        #expect(fastCache.stats.lateDrops == 0)

        await cache.close()
        await fastCache.close()
    }
}

@Suite("BWSTArchive LRU, TSan concurrency & edge cases (#1035)")
struct BWSTArchiveTestsExtended {
    @Test("Tier-1 LRU eviction, same-epoch batched Tier-2 sharing, and stale epoch drops")
    func tier1LRUAndBatchEpochs() async throws {
        let dir = try BWSTArchiveTests.makeTempDir("bwst-lru")
        defer { try? FileManager.default.removeItem(at: dir) }
        let built = try BWSTArchiveTests.buildSampleArchive(in: dir)
        let archive = try BWSTArchive.open(url: built.url, expectedTokenizerSHA256: BWSTArchiveTests.sampleSHA256)
        let config = WSCTieredCacheConfiguration(tier1MaxEntries: 2, tier1MaxOrder: 4, wscTimeoutMs: 5.0)
        let cache = try WSCTieredCache(archive: archive, configuration: config)

        let ctxA: [UInt32] = [1]
        let ctxB: [UInt32] = [1, 2]
        let ctxC: [UInt32] = [1, 2, 3]
        await cache.warmTier1(contexts: [ctxA, ctxB])
        #expect(cache.tryLookupSync(contextTokens: ctxA) != nil)
        await cache.warmTier1(contexts: [ctxC])
        #expect(cache.stats.evictions == 1)
        #expect(cache.stats.cachedTier1Entries == 2)
        #expect(cache.tryLookupSync(contextTokens: ctxB) == nil)
        #expect(cache.tryLookupSync(contextTokens: ctxA) != nil)
        #expect(cache.tryLookupSync(contextTokens: ctxC) != nil)

        let batchA: [UInt32] = [1, 2, 3, 4]
        let batchB: [UInt32] = [1, 2, 3, 4, 5]
        cache.prefetch(contextTokens: batchA, epoch: 10)
        cache.prefetch(contextTokens: batchB, epoch: 10)
        await cache.drainInFlight()
        #expect(cache.tryLookupSync(contextTokens: batchA) != nil)
        #expect(cache.tryLookupSync(contextTokens: batchB) != nil)

        cache.prefetch(contextTokens: [100, 101, 102, 103], epoch: 11)
        await cache.drainInFlight()
        #expect(cache.tryLookupSync(contextTokens: batchA) == nil)
        #expect(cache.tryLookupSync(contextTokens: [100, 101, 102, 103]) != nil)

        cache.prefetch(contextTokens: batchA, epoch: 10)
        #expect(cache.stats.staleEpochDrops >= 1)
        await cache.close()
    }

    @Test("Concurrent lookups, epoch churn, and shielded consuming close pass cleanly under TSan")
    func concurrentStressAndShieldedClose() async throws {
        let dir = try BWSTArchiveTests.makeTempDir("bwst-tsan")
        defer { try? FileManager.default.removeItem(at: dir) }
        let built = try BWSTArchiveTests.buildSampleArchive(in: dir)
        let archive = try BWSTArchive.open(url: built.url, expectedTokenizerSHA256: BWSTArchiveTests.sampleSHA256)
        let cache = try WSCTieredCache(archive: archive)
        let contexts: [[UInt32]] = [[1], [1, 2], [1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 4, 5], [100, 101, 102, 103]]

        await withTaskGroup(of: Void.self) { group in
            for worker in 0 ..< 12 {
                group.addTask {
                    for step in 0 ..< 40 {
                        let ctx = contexts[(worker + step) % contexts.count]
                        let epoch = UInt64(step + 1)
                        cache.prefetch(contextTokens: ctx, epoch: epoch)
                        _ = cache.tryLookupSync(contextTokens: ctx)
                        if step % 5 == 0 {
                            _ = await cache.lookup(contextTokens: ctx, epoch: epoch)
                        }
                        if step % 7 == 0 {
                            _ = try? await archive.lookup(contextTokens: ctx)
                        }
                        if step == 25, worker == 0 {
                            let closeTask = Task { await cache.close() }
                            closeTask.cancel()
                            await closeTask.value
                        }
                    }
                }
            }
        }
        await cache.close()
        #expect(cache.isClosed)
        #expect(await archive.isClosed)
        #expect(cache.tryLookupSync(contextTokens: [1, 2, 3, 4, 5]) == nil)
        await #expect(throws: BWSTError.self) {
            _ = try await archive.lookup(contextTokens: [1, 2])
        }
    }

    @Test("Payload SHA-256 mismatch, Tier-1 prefetch, cancelEpoch, zero-capacity bounds, and concurrent close")
    func payloadSHAEdgeCasesAndCancelEpoch() async throws {
        let dir = try BWSTArchiveTests.makeTempDir("bwst-edges")
        defer { try? FileManager.default.removeItem(at: dir) }
        let built = try BWSTArchiveTests.buildSampleArchive(in: dir)

        var badPayloadSHA = try Data(contentsOf: built.url)
        badPayloadSHA[128] ^= 0xFF
        BWSTArchiveTests.resignHeaderCRC(&badPayloadSHA)
        let badSHAURL = dir.appending(path: "bad_payload_sha.bwst")
        try badPayloadSHA.write(to: badSHAURL)
        #expect(throws: BWSTError.corruptChecksum(section: "payloadSHA256")) {
            _ = try BWSTArchive.open(url: badSHAURL, expectedTokenizerSHA256: BWSTArchiveTests.sampleSHA256)
        }

        var badTopK = try Data(contentsOf: built.url)
        badTopK[50] = 0
        BWSTArchiveTests.resignHeaderCRC(&badTopK)
        let badTopKURL = dir.appending(path: "bad_topk.bwst")
        try badTopK.write(to: badTopKURL)
        #expect(throws: BWSTError.self) {
            _ = try BWSTArchive.open(url: badTopKURL, expectedTokenizerSHA256: BWSTArchiveTests.sampleSHA256)
        }

        let archive = try BWSTArchive.open(url: built.url, expectedTokenizerSHA256: BWSTArchiveTests.sampleSHA256)
        let zeroConfig = WSCTieredCacheConfiguration(tier1MaxEntries: 0, tier1MaxOrder: 4, wscTimeoutMs: 0.0, tier2MaxReadyEntries: 0)
        let zeroCache = try WSCTieredCache(archive: archive, configuration: zeroConfig)
        #expect(await zeroCache.lookup(contextTokens: [1, 2]) != nil)
        #expect(zeroCache.stats.cachedTier1Entries == 0)
        #expect(zeroCache.tryLookupSync(contextTokens: [1, 2]) == nil)
        #expect(await zeroCache.lookup(contextTokens: [1, 2, 3, 4]) == nil)
        #expect(zeroCache.tryLookupSync(contextTokens: []) == nil)
        #expect(zeroCache.tryLookupSync(contextTokens: [1, 2, 3, 4, 5, 6, 7]) == nil)
        await zeroCache.close(closingArchive: false)

        let gate = AsyncReadGate()
        let cache = try WSCTieredCache(archive: archive, clock: SteppingClock()) { _ in
            await gate.hold()
            return nil
        }
        cache.prefetch(contextTokens: [1, 2], epoch: 1)
        await cache.drainInFlight()
        #expect(cache.tryLookupSync(contextTokens: [1, 2]) != nil)
        #expect(cache.stats.hitRate == 1.0)

        cache.prefetch(contextTokens: [1, 2, 3, 4], epoch: 2)
        await gate.waitForEntry(count: 1)
        cache.cancelEpoch()
        await gate.release()
        await cache.drainInFlight()
        #expect(cache.stats.cancelledDrops == 1)

        async let closeA: Void = cache.close()
        async let closeB: Void = cache.close()
        _ = await (closeA, closeB)
        #expect(cache.isClosed)
    }

    @Test("BWSTVerifier.verify resolves symlinked archives and WSCTieredCache longest-span lookup matches tryLookupSync")
    func symlinkedArchiveVerifyAndSpanLongestLookup() async throws {
        let dir = try BWSTArchiveTests.makeTempDir("bwst-symlink")
        defer { try? FileManager.default.removeItem(at: dir) }
        let blobURL = dir.appending(path: "blob_a1b2c3d4")
        let docs: [[UInt32]] = (0 ..< 8).map { _ in [1, 2, 3, 4, 5, 6] }
        let cfg = try CorpusCompileConfiguration(
            tokenizerSHA256: BWSTArchiveTests.sampleSHA256,
            vocabSize: 64,
            orderRange: 2 ... 5,
            pruning: CorpusPruningPolicy(topK: 8, minCount: 2, variableLengthPayload: true),
            memoryBudget: .bytes(32_768)
        )
        _ = try CorpusCompiler.compile(documents: docs, configuration: cfg, to: blobURL)
        let symlinkURL = dir.appending(path: "domain.bwst")
        try FileManager.default.createSymbolicLink(at: symlinkURL, withDestinationURL: blobURL)

        let verified = try BWSTVerifier.verify(url: symlinkURL, expectedTokenizerSHA256: BWSTArchiveTests.sampleSHA256)
        #expect(verified.header.contextCount > 0)

        let archive = try BWSTArchive.open(url: symlinkURL, expectedTokenizerSHA256: BWSTArchiveTests.sampleSHA256)
        let cache = try WSCTieredCache(archive: archive, configuration: WSCTieredCacheConfiguration(tier1MaxOrder: 3))
        await cache.warmTier1(contexts: [[2, 3], [3]])
        let history: [UInt32] = [1, 2, 3]
        let spanHit = cache.tryLookupLongestSync(history: history.span)
        let directHit = cache.tryLookupSync(contextTokens: [2, 3])
        #expect(spanHit != nil)
        #expect(spanHit == directHit)
        await cache.close()

        let emptyURL = dir.appending(path: "empty.bwst")
        _ = try CorpusCompiler.compile(documents: [], configuration: cfg, to: emptyURL)
        let emptyArchive = try BWSTArchive.open(url: emptyURL, expectedTokenizerSHA256: BWSTArchiveTests.sampleSHA256)
        let emptyCache = try WSCTieredCache(archive: emptyArchive)
        emptyCache.prefetch(contextTokens: [1, 2, 3, 4], epoch: 1)
        emptyCache.prefetchTier1(contextTokens: [1, 2])
        #expect(emptyCache.tryLookupLongestSync(history: history.span) == nil)
        await emptyCache.close()
    }
}
