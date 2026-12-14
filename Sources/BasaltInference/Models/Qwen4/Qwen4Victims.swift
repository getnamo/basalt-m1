import BasaltCore
import Foundation

final class Qwen4Victims {
    private struct Entry {
        let expert: Int
        var payload: Data
    }

    private static let plan = ProcessInfo.processInfo.environment["BASALT_QWEN4_VICTIMS"].flatMap(parse)
    private let capacity: Int
    private let bytes: Int
    private var queue: [Entry] = []
    var prior: [Int?] = []
    private(set) var restored = 0

    init(capacity: Int, bytes: Int) {
        self.capacity = capacity
        self.bytes = bytes
    }

    static func parse(_ raw: String) -> [Int]? {
        let fields = raw.split(separator: ",", omittingEmptySubsequences: false)
        guard fields.count == 40 else { return nil }
        let values = fields.compactMap { Int($0) }
        guard values.count == 40, values.allSatisfy({ (0 ... 64).contains($0) }), values.reduce(0, +) <= 240 else { return nil }
        return values
    }

    static func make(store: ExpertStore, state: LayerState) -> [Int: Qwen4Victims] {
        guard let plan, store.groups.count == 40, state.group == state.layer, plan.indices.contains(state.layer),
              plan[state.layer] > 0, state.modules.count == 3, store.packSource == nil,
              state.modules.allSatisfy({
                  store.layouts[$0].expertBytes.rawValue == 458752 && store.layouts[$0].numExperts == 256
                      && store.modules[$0].table.capacity == 117
              }) else { return [:] }
        return Dictionary(uniqueKeysWithValues: state.modules.map {
            ($0, Qwen4Victims(capacity: plan[state.layer], bytes: 458752))
        })
    }

    func discard() {
        queue.removeAll()
        prior = []
    }

    func exchange(_ load: ExpertSlotTable.Load, requests: [ExpertReader.Request]) -> Bool {
        guard capacity > 0, requests.reduce(0, { $0 + $1.count }) == bytes else { return false }
        let hit = queue.firstIndex { $0.expert == load.expert }.map { queue.remove(at: $0) }
        if let old = prior[load.slot] {
            var payload = buffer()
            payload.withUnsafeMutableBytes { dst in
                var pos = 0
                for request in requests {
                    (dst.baseAddress! + pos).copyMemory(from: request.destination, byteCount: request.count)
                    pos += request.count
                }
            }
            queue.append(Entry(expert: old, payload: payload))
        }
        guard let hit else { return false }
        hit.payload.withUnsafeBytes { src in
            var pos = 0
            for request in requests {
                request.destination.copyMemory(from: src.baseAddress! + pos, byteCount: request.count)
                pos += request.count
            }
        }
        restored += 1
        return true
    }

    private func buffer() -> Data {
        if queue.count == capacity { return queue.removeFirst().payload }
        return Data(count: bytes)
    }
}
