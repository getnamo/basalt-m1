@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import Testing

@Suite("Qwen4 fully cached layers", .serialized)
struct Qwen4RouteBankTests {
    @Test("Only bounded plans with a following streamed layer are accepted")
    func layerSelection() {
        #expect(Qwen4RouteBank.parse("0") == [0])
        #expect(Qwen4RouteBank.parse("2,0,38") == [0, 2, 38])
        for invalid in ["", "0,1,2,3,4,5", "0,0", "-1", "39", "1,", "0,x", "1,,5"] {
            #expect(Qwen4RouteBank.parse(invalid).isEmpty)
        }
    }

    @Test("Logical replacement and overflow leave every physical row in expert ID order")
    func prefill() throws {
        let file = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let rows = (0 ..< 48).map { UInt32(100 + $0) }
        try rows.withUnsafeBytes { try Data($0).write(to: file) }
        defer { try? FileManager.default.removeItem(at: file) }
        let layouts = ["up_proj", "gate_proj", "down_proj"].enumerated().map { i, name in
            ExpertLayout(
                path: "layers.0.mlp.switch_mlp." + name, numExperts: 4,
                weight: ExpertTensor(file: 0, offset: Int64(i * 64), expertBytes: 16, shape: [4], dtype: .uint32))
        }
        let store = try ExpertStore(files: [file], layouts: layouts, capacity: ByteCount(96))
        try store.installBank([0, 1, 2])
        #expect(store.slotBytes.rawValue == 192)
        #expect(store.stats.bytesRead.rawValue == 192)
        store.resetStats()
        #expect(store.prewarmSequential() == 0)
        for ids in [[3, 1], [2, 0], [3, 2], [0, 1]] {
            for module in 0 ..< 3 {
                let slots = try #require(store.slots(module: module, ids))
                let projected = try #require(store.slotArrays(module: module))
                let base = store.modules[module].arrays
                let physical = try #require(base)
                let expected = ids.flatMap { id -> ArraySlice<UInt32> in
                    let offset = module * 16 + id * 4
                    return rows[offset ..< offset + 4]
                }
                #expect(projected.taking(slots).weight.asArray(UInt32.self) == expected)
                #expect(store.read(module: module, ids).weight.asArray(UInt32.self) == expected)
                #expect(physical.weight.asArray(UInt32.self) == Array(rows[(module * 16) ..< (module * 16 + 16)]))
                #expect(store.modules[module].table.capacity == 2)
            }
        }
        #expect(store.stats.bytesRead == .zero)
    }
}
