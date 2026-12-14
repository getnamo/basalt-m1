@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import Testing

@Suite("Qwen4 cache redistribution", .serialized)
struct Qwen4ArenaTests {
    @Test("Reallocation bounds total rows while preserving top-eight capacity")
    func allocation() {
        let small = Qwen4Arena.widths(available: 4_000_000_000, promote: false)
        let base = Qwen4Arena.widths(available: 8_000_000_000, promote: false)
        let full = Qwen4Arena.widths(available: 11_000_000_000, promote: true)
        let large = Qwen4Arena.widths(available: 11_000_000_000, promote: true, six: true)
        let weighted = Qwen4Arena.widths(available: 11_000_000_000, promote: true, weighted: true)
        #expect(weighted.reduce(0, +) == 5097)
        #expect(weighted.min() == 64)
        #expect(weighted.indices.filter { weighted[$0] == 256 } == [0, 2, 14, 18])
        #expect(Qwen4Arena.widths(available: 8_000_000_000, promote: false, weighted: true) == base)
        #expect(full.reduce(0, +) == 5097)
        #expect(full.indices.filter { full[$0] == 256 } == [0, 2, 14, 18])
        #expect(base.reduce(0, +) == 4680)
        #expect(large.reduce(0, +) == 4930)
        #expect(small.reduce(0, +) * 1376256 <= 4_000_000_000 - 1073741824)
        #expect(base.indices.filter { base[$0] == 256 } == [0, 2, 14, 18])
        #expect(large.indices.filter { large[$0] == 256 } == [0, 1, 2, 14, 18, 26])
        for widths in [small, base, large, Qwen4Arena.widths(available: 0, promote: false)] {
            #expect(widths.count == 40)
            #expect(widths.allSatisfy { (8 ... 256).contains($0) })
        }
    }

    @Test("Single-query sparse masks preserve sorted group choices and the partial tail")
    func mask() throws {
        for length in [2052, 2053, 2054, 2055, 4096, 8191, 8192, 8291, 16384] {
            let groups = length / 4
            let scores = MLXArray((0 ..< groups).map { Float(($0 * 83) % 251) }, [1, 1, groups])
            let valid = MLXArray.ones([1, 1, groups], dtype: .bool)
            let masked = MLX.where(valid, scores, MLXArray(-Float.infinity))
            let top = argSort(-masked, axis: -1)[0..., 0..., ..<512]
            let selected = putAlong(
                MLXArray.zeros([1, 1, groups], dtype: .bool), top,
                values: takeAlong(valid, top, axis: -1), axis: -1)
            let expected = repeated(selected, count: 4, axis: -1).asArray(Bool.self)
                + Array(repeating: true, count: length % 4)
            let result = Qwen4DecodeMask.mask(scores: scores, length: length)
            try #require(result.shape == [1, 1, 1, length])
            #expect(result.asArray(Bool.self) == expected)
        }
    }

    @Test("A narrow physical cache serves logical hits and overflow without rewriting in-flight rows")
    func physicalRows() throws {
        let file = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let data = (0 ..< 72).map { UInt32(400 + $0) }
        try data.withUnsafeBytes { try Data($0).write(to: file) }
        defer { try? FileManager.default.removeItem(at: file) }
        func tensor(_ index: Int) -> ExpertTensor {
            ExpertTensor(file: 0, offset: Int64(index * 96), expertBytes: 16, shape: [4], dtype: .uint32)
        }
        let layout = ExpertLayout(path: "layers.0.mlp.switch_mlp.up_proj", numExperts: 6,
                                  weight: tensor(0), scales: tensor(1), biases: tensor(2))
        let store = try ExpertStore(files: [file], layouts: [layout], capacity: ByteCount(96))
        store.macaqShared[0] = MACaQSharedArrays(preScale: MLXArray.ones([6, 4]), levels: nil, codebook: nil)
        let arena = Qwen4Arena(store: store, projections: [0], count: 2)
        store.groups[0].arena = arena
        store.modules[0].table = ExpertSlotTable(slots: 4)
        _ = store.prewarmSequential()
        store.resetStats()
        let ids = [0, 5, 1, 4]
        let slots = try #require(store.slots(module: 0, ids))
        let staged = try #require(store.slotArrays(module: 0, needed: ids))
        let gathered = staged.taking(slots)
        let fields = [gathered.weight, try #require(gathered.scales), try #require(gathered.biases)]
        for (field, array) in fields.enumerated() {
            let expected = ids.flatMap { id -> ArraySlice<UInt32> in
                let offset = field * 24 + id * 4
                return data[offset ..< offset + 4]
            }
            #expect(array.asArray(UInt32.self) == expected)
        }
        #expect(store.stats.bytesRead.rawValue == 96)
        #expect(arena.table.expertIn == [0, 1])
        ExpertReader.read(arena.warm(store, ranked: [5, 4]))
        store.resetStats()
        let hits = store.read(module: 0, [4, 5])
        #expect(hits.weight.asArray(UInt32.self) == Array(data[16 ..< 24]))
        #expect(store.stats.bytesRead == .zero)
    }
}
