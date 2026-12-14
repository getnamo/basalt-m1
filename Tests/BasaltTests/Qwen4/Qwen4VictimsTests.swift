@testable import BasaltCore
@testable import BasaltInference
import Foundation
import Testing

@Suite("Qwen4 eviction and reload")
struct Qwen4VictimsTests {
    @Test("The secondary cache releases its entries before prefill and restores all packed ranges")
    func reload() throws {
        let cache = Qwen4Victims(capacity: 2, bytes: 48)
        var table = ExpertSlotTable(slots: 1)
        let pointer = UnsafeMutableRawPointer.allocate(byteCount: 64, alignment: 16)
        defer { pointer.deallocate() }
        pointer.initializeMemory(as: UInt8.self, repeating: 255, count: 64)
        let reads = [(0, 32), (40, 8), (56, 8)].map { offset, count in
            ExpertReader.Request(descriptor: -1, offset: Int64(offset), destination: pointer + offset, count: count)
        }
        for (index, expert) in [4, 7, 2, 4, 7, 9, 8, 4, 8, 4].enumerated() {
            if index == 9 { cache.discard() }
            cache.prior = table.expertIn
            let candidate = table.place([expert])
            let placement = try #require(candidate)
            let load = try #require(placement.loads.first)
            let hit = cache.exchange(load, requests: reads)
            #expect(hit == [3, 4, 8].contains(index))
            for (i, read) in reads.enumerated() {
                let value = UInt8(3 * expert + i)
                let bytes = UnsafeMutableRawBufferPointer(start: read.destination, count: read.count)
                if !hit { bytes.initializeMemory(as: UInt8.self, repeating: value) }
                #expect(bytes.allSatisfy { $0 == value })
            }
            #expect(pointer.load(fromByteOffset: 33, as: UInt8.self) == 255)
            #expect(pointer.load(fromByteOffset: 50, as: UInt8.self) == 255)
        }
        #expect(cache.restored == 3)
    }

    @Test("Reject plans outside the per-layer and aggregate limits")
    func parse() {
        let good = Array(repeating: "6", count: 40).joined(separator: ",")
        #expect(Qwen4Victims.parse(good) == Array(repeating: 6, count: 40))
        #expect(Qwen4Victims.parse(good + ",") == nil)
        let tail = Array(repeating: "0", count: 39).joined(separator: ",")
        for bad in ["", "-1", "65", "2.3", "abc"] {
            #expect(Qwen4Victims.parse(bad + "," + tail) == nil)
        }
        #expect(Qwen4Victims.parse("7" + good.dropFirst()) == nil)
    }
}
