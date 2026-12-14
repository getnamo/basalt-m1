@testable import BasaltCore
@testable import BasaltInference
import Darwin
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite("ExpertStreaming Coalesced Reader, Zero-Copy Sorted & Overflow Fast Path", .serialized)
struct ExpertStreamingPrefillFastPathTests {
    @Test("ExpertReader.read coalesces contiguous, small-gap, and scattered reads with exact byte fidelity")
    func coalescedReaderByteFidelity() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "expert-reader-coalesce-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let totalBytes = 96_000
        let payload = Data((0 ..< totalBytes).map { UInt8(($0 * 17 + 31) & 0xFF) })
        let fileURL = dir.appending(path: "shard.bin")
        try payload.write(to: fileURL)

        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }
        let fd = handle.fileDescriptor

        let singleBuf = UnsafeMutableRawPointer.allocate(byteCount: 4096, alignment: 16_384)
        defer { singleBuf.deallocate() }
        ExpertReader.read([ExpertReader.Request(descriptor: fd, offset: 123, destination: singleBuf, count: 4096)])
        #expect(Data(bytes: singleBuf, count: 4096) == payload.subdata(in: 123 ..< 4219))

        let contiguousBuf = UnsafeMutableRawPointer.allocate(byteCount: 8192, alignment: 16_384)
        defer { contiguousBuf.deallocate() }
        ExpertReader.read([
            ExpertReader.Request(descriptor: fd, offset: 4096, destination: contiguousBuf + 4096, count: 4096),
            ExpertReader.Request(descriptor: fd, offset: 0, destination: contiguousBuf, count: 4096),
        ])
        #expect(Data(bytes: contiguousBuf, count: 8192) == payload.subdata(in: 0 ..< 8192))

        let outA = UnsafeMutableRawPointer.allocate(byteCount: 1200, alignment: 16)
        let outB = UnsafeMutableRawPointer.allocate(byteCount: 1500, alignment: 16)
        let outC = UnsafeMutableRawPointer.allocate(byteCount: 2000, alignment: 16)
        defer {
            outA.deallocate()
            outB.deallocate()
            outC.deallocate()
        }
        ExpertReader.read([
            ExpertReader.Request(descriptor: fd, offset: 60_000, destination: outC, count: 2000),
            ExpertReader.Request(descriptor: fd, offset: 1000, destination: outA, count: 1200),
            ExpertReader.Request(descriptor: fd, offset: 10_000, destination: outB, count: 1500),
        ])
        #expect(Data(bytes: outA, count: 1200) == payload.subdata(in: 1000 ..< 2200))
        #expect(Data(bytes: outB, count: 1500) == payload.subdata(in: 10_000 ..< 11_500))
        #expect(Data(bytes: outC, count: 2000) == payload.subdata(in: 60_000 ..< 62_000))
    }

    @Test("ExpertSlotTable.fillEmpty populates free slots without evicting resident experts")
    func fillEmptyPreservesResidents() {
        var table = ExpertSlotTable(slots: 4)
        _ = table.place([7, 2])
        let loads = table.fillEmpty([2, 9, 5, 7, 1, 3])
        #expect(loads.map(\.expert) == [9, 5])
        #expect(loads.map(\.slot) == [2, 3])
        #expect(table.slot(of: 7) == 0 && table.slot(of: 2) == 1)
        #expect(table.slot(of: 9) == 2 && table.slot(of: 5) == 3)
    }

    @Test("Qwen4 MACaQ long prefill matches resident logits across both overflow slots and sorted slot permutation")
    func qwen4MACaQOverflowAndSortedPrefillParity() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "qwen4moe-prefill-fast-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let residentModel = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        try Qwen4MoeWave12Fixtures.writeMACaQQwen4MoeFixture(from: residentModel, to: root)

        let macaqDisk = try #require(await MACaQNativeLoader.loadContainer(
            from: root, tokenizerLoader: DefaultTokenizerLoader(), pleOnDisk: true
        ))
        let streamedTight = try #require(await ExpertStreamingLoader.loadContainer(
            from: root, streaming: ExpertStreaming(cacheBytes: ByteCount(1)), kvBytes: .zero, tokenizerLoader: DefaultTokenizerLoader()
        ))

        let seqLen = 36
        let promptIDs: [Int32] = (0 ..< seqLen).map { Int32(($0 * 13 + 5) % 256) }

        let refValues = await macaqDisk.perform { context -> [Float] in
            let input = MLXArray(promptIDs).reshaped(1, seqLen)
            let out = (context.model as! Qwen4ExpModel)(input, cache: nil).asType(.float32)
            eval(out)
            return out.asArray(Float.self)
        }

        await streamedTight.perform { context in
            guard let store = ExpertStreamingLoader.store(in: context.model) else { return }
            let capForTwoExperts = store.layouts.reduce(ByteCount.zero) { $0 + $1.expertBytes } * 2
            try? store.configureSlots(capacity: capForTwoExperts)
            store.resetStats()
        }

        let streamWarmup = await streamedTight.perform { context -> [Float] in
            let qwen = context.model as! Qwen4ExpModel
            let input = MLXArray(promptIDs).reshaped(1, seqLen)
            let out = qwen(input, cache: nil).asType(.float32)
            eval(out)
            return out.asArray(Float.self)
        }

        _ = await streamedTight.perform { context -> Float in
            let qwen = context.model as! Qwen4ExpModel
            let stepOne = qwen(MLXArray([Int32(7)]).reshaped(1, 1), cache: nil).asType(.float32)
            eval(stepOne)
            return stepOne.max().item(Float.self)
        }

        let streamResult = await streamedTight.perform { context -> (logits: [Float], stats: ExpertCacheStats) in
            let qwen = context.model as! Qwen4ExpModel
            let store = ExpertStreamingLoader.store(in: qwen)!
            store.resetStats()
            let input = MLXArray(promptIDs).reshaped(1, seqLen)
            let out = qwen(input, cache: nil).asType(.float32)
            eval(out)
            return (out.asArray(Float.self), store.stats)
        }

        let diff1 = zip(refValues, streamWarmup).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        let diff2 = zip(refValues, streamResult.logits).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        #expect(diff1 < 1e-4)
        #expect(diff2 < 1e-4)
        #expect(streamResult.stats.hits > 0 && streamResult.stats.misses > 0)
    }

    @Test("ExpertStreaming long sorted prefill matches full resident MoE logits with zero GPU weight copy")
    func standardMoESortedAndOverflowPrefillParity() async throws {
        let dir = try ExpertStreamingParityTests.source("qwen3_next")
        defer { ExpertStreamingParityTests.removeGenerated(dir) }

        let resident = try await loadModelContainer(from: dir, using: ByteTokenizerLoader())
        let streamed = try #require(await ExpertStreamingLoader.loadContainer(
            from: dir, streaming: ExpertStreaming(cacheBytes: ByteCount(1 << 28)), kvBytes: .zero, tokenizerLoader: ByteTokenizerLoader()
        ))

        let promptIDs: [Int32] = (0 ..< 40).map { Int32(($0 * 7 + 3) % 64) }

        let ref = await resident.perform { context -> [Float] in
            let input = MLXArray(promptIDs).reshaped(1, promptIDs.count)
            let out = context.model(input, cache: nil).asType(.float32)
            eval(out)
            return out.asArray(Float.self)
        }
        let first = await streamed.perform { context -> (logits: [Float], bytesRead: ByteCount) in
            let store = ExpertStreamingLoader.store(in: context.model)!
            store.resetStats()
            let input = MLXArray(promptIDs).reshaped(1, promptIDs.count)
            let out = context.model(input, cache: nil).asType(.float32)
            eval(out)
            return (out.asArray(Float.self), store.stats.bytesRead)
        }
        let second = await streamed.perform { context -> (logits: [Float], stats: ExpertCacheStats) in
            let store = ExpertStreamingLoader.store(in: context.model)!
            store.resetStats()
            let input = MLXArray(promptIDs).reshaped(1, promptIDs.count)
            let out = context.model(input, cache: nil).asType(.float32)
            eval(out)
            return (out.asArray(Float.self), store.stats)
        }

        let diff1 = zip(ref, first.logits).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        let diff2 = zip(ref, second.logits).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        #expect(diff1 < 1e-4)
        #expect(diff2 < 1e-4)
        #expect(second.stats.bytesRead <= first.bytesRead)
    }
}
