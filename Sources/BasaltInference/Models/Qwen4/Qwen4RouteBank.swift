import BasaltCore
import Foundation
import MLX
import MLXLMCommon

struct Qwen4RouteBank {
    static let layers = parse(ProcessInfo.processInfo.environment["BASALT_QWEN4_FULL_LAYERS"] ?? "")
    let parameters: [MLXArray]
    let projections: [Int]

    static func parse(_ raw: String) -> Set<Int> {
        let fields = raw.split(separator: ",", omittingEmptySubsequences: false)
        let selected = Set(fields.compactMap { Int($0) })
        guard (1 ... 5).contains(fields.count), fields.count == selected.count,
              selected.allSatisfy({ (0 ..< 39).contains($0) }) else { return [] }
        return selected
    }

    static func fits(_ store: ExpertStore) -> Bool {
        guard let budget = store.budgetPlan, budget.fitsBudget, !budget.usedExplicitOverride,
              !budget.lowMemoryGuardApplied, let available = budget.observedAvailableMemoryBytes else { return false }
        let extra = ByteCount(Int64(layers.count * (256 - 117) * 3 * 458752))
        let required = budget.projectedFootprintBytes + extra + (store.layouts.map(\.totalBytes).max() ?? .zero) * 3
        return required <= min(available, budget.metalWorkingSetBytes)
    }

    init(_ arena: Qwen4Arena) {
        parameters = arena.parameters
        projections = arena.projections
    }

    init?(_ store: ExpertStore, state: LayerState, k: Int) throws {
        guard Self.layers.contains(state.layer), k == 8, state.layer == state.group,
              Qwen4DecodeMetal.enabled, Qwen4Dispatch.enabled, Qwen4Resident.enabled, Qwen4Demand.enabled,
              ProcessInfo.processInfo.environment["BASALT_QWEN4_VICTIMS"] == nil,
              store.groups.count == 40, store.placement == nil, store.wiredBytes == .zero, Self.fits(store),
              state.modules.allSatisfy({
                  store.modules[$0].table.capacity == 117 && store.modules[$0].table.residents.isEmpty
                      && store.layouts[$0].expertBytes.rawValue == 458752
              }), let plan = Qwen4Resident(store: store, state: state) else { return nil }
        projections = plan.projections
        try store.installBank(projections)
        var values = [MLXArray]()
        for (j, module) in projections.enumerated() {
            let full = store.modules[module].arrays!
            values += [plan.parameters[j * 4], full.weight, full.scales!, full.biases!]
        }
        parameters = values
    }

    static let project: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile { a in
        let x = a[0].reshaped(1, 1, 1, 1, 2048)
        let ids = a[1].asType(.uint32)
        func multiply(_ input: MLXArray, _ p: Int) -> MLXArray {
            let rotated = Qwen4DecodeMetal.rotate(input, ids: ids, pre: a[p])!
            return MLX.gatherQuantizedMM(
                rotated, a[p + 1], scales: a[p + 2], biases: a[p + 3], rhsIndices: ids,
                transpose: true, groupSize: 64, bits: 3, mode: .affine, sortedIndices: false)
        }
        let up = multiply(x, 2)
        let gate = multiply(x, 6)
        return [multiply(compiledSiluProduct(gate, up), 10).reshaped(1, 1, 8, 2048)]
    }
}

extension ExpertStore {
    func installBank(_ projections: [Int]) throws {
        var prepared = UniqueArray<ModuleSlots>()
        for module in projections.reversed() {
            prepared.append(try ModuleSlots(layout: layouts[module], slots: layouts[module].numExperts))
        }
        for module in projections {
            let logical = modules[module].table
            modules[module] = prepared.removeLast()
            let loads = modules[module].table.fillEmpty(Array(0 ..< layouts[module].numExperts))
            precondition(loads.count == layouts[module].numExperts && loads.allSatisfy { $0.slot == $0.expert })
            ExpertReader.read(requests(module: module, loads))
            modules[module].table = logical
            modules[module].indexedByExpert = true
        }
    }
}

final class Qwen4Readback {
    private var pending: [(Qwen4DecodeRoute, MLXArray)] = []
    private var packet: MLXArray?
    private var current: MLXArray?

    func append(_ route: Qwen4DecodeRoute, indices: MLXArray) {
        pending.append((route, indices))
    }

    func submit(_ indices: MLXArray) -> MLXArray {
        guard !pending.isEmpty else { return indices }
        guard indices.shape == [1, 1, 8], indices.dtype == .int32 else {
            flush()
            return indices
        }
        let batch = concatenated(pending.map { $0.1 } + [indices], axis: -1)
        packet = batch
        current = indices
        return batch
    }

    func consume(_ indices: MLXArray) -> [Int]? {
        guard let packet, current === indices else { return nil }
        let ids = packet.asArray(Int32.self).map(Int.init)
        for (i, entry) in pending.enumerated() {
            entry.0.recordBank(Array(ids[(8 * i) ..< (8 * i + 8)]), combined: true)
        }
        pending.removeAll(keepingCapacity: true)
        self.packet = nil
        current = nil
        return Array(ids.suffix(8))
    }

    func flush() {
        for (route, indices) in pending {
            route.recordBank(indices.asArray(Int32.self).map(Int.init), combined: false)
        }
        pending.removeAll(keepingCapacity: true)
        packet = nil
        current = nil
    }
}
