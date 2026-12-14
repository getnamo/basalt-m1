import BasaltCore
import Foundation
import MLX

final class Qwen4Demand {
    static let enabled = ProcessInfo.processInfo.environment["BASALT_QWEN4_SSD"] == "1"
    var up: MLXArray?
    var rotation: MLXArray?
    private var upReads: ExpertReader.InFlight?
    private var remainingReads: ExpertReader.InFlight?
    private(set) var splitSteps = 0

    private let victims: [Int: Qwen4Victims]
    var restores: Int { victims.values.reduce(0) { $0 + $1.restored } }

    init(store: ExpertStore, state: LayerState) {
        victims = Qwen4Victims.make(store: store, state: state)
    }

    func discard() {
        for cache in victims.values { cache.discard() }
    }

    func snapshot(store: ExpertStore) {
        for (module, cache) in victims { cache.prior = store.modules[module].table.expertIn }
    }

    private func requests(store: ExpertStore, module: Int, loads: [ExpertSlotTable.Load]) -> [ExpertReader.Request] {
        guard let cache = victims[module] else { return store.requests(module: module, loads, physical: true) }
        var pending = [ExpertReader.Request]()
        for load in loads {
            let reads = store.requests(module: module, [load])
            if cache.exchange(load, requests: reads) {
                store.stats.bytesRead = store.stats.bytesRead - store.layouts[module].expertBytes
            } else {
                pending.append(contentsOf: reads)
            }
        }
        return pending
    }

    func start(store: ExpertStore, state: LayerState, batches: [(module: Int, loads: [ExpertSlotTable.Load])]) {
        precondition(upReads == nil && remainingReads == nil)
        var late = [ExpertReader.Request]()
        for batch in batches where !batch.loads.isEmpty {
            let reads = requests(store: store, module: batch.module, loads: batch.loads)
            if batch.module != state.entry {
                late.append(contentsOf: reads)
            } else if !reads.isEmpty {
                upReads = ExpertReader.InFlight(reads)
            }
        }
        if !late.isEmpty { remainingReads = ExpertReader.InFlight(late) }
        if let rotation { asyncEval(rotation) }
    }

    func finish() {
        upReads.take()?.finish()
        if remainingReads != nil, let up {
            asyncEval(up)
            splitSteps += 1
        }
        remainingReads.take()?.finish()
        up = nil
        rotation = nil
    }
}
