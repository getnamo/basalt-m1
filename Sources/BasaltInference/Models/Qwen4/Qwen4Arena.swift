import BasaltCore
import Foundation
import MLX

final class Qwen4Arena {
    static let mode = ProcessInfo.processInfo.environment["BASALT_QWEN4_FULL_LAYERS"]
    static let weighted = ProcessInfo.processInfo.environment["BASALT_QWEN4_WEIGHTED"] == "1"
    static let adaptive = mode == "auto" || mode == "balanced" || mode == "six"
    static let requested = adaptive || !Qwen4RouteBank.layers.isEmpty
    let projections: [Int]
    let parameters: [MLXArray]
    private(set) var table: ExpertSlotTable

    static func allocation(_ store: ExpertStore) -> [Int]? {
        guard adaptive, let budget = store.budgetPlan, budget.fitsBudget, !budget.usedExplicitOverride,
              !budget.lowMemoryGuardApplied, let available = budget.observedAvailableMemoryBytes else { return nil }
        let prior = budget.projectedFootprintBytes + ByteCount(573898752 + 352321536)
        let headroom = min(available, budget.metalWorkingSetBytes)
        let promote = mode != "balanced" && headroom >= prior + ByteCount(268435456)
        return widths(available: headroom.rawValue, promote: promote, six: mode == "six", weighted: weighted)
    }

    static func widths(available: Int64, promote: Bool, six: Bool = false, weighted: Bool = false) -> [Int] {
        if promote && !six && weighted {
            return [
                256, 150, 256, 114, 137, 131, 99, 102, 118, 106,
                82, 97, 125, 137, 256, 70, 83, 102, 256, 64,
                64, 116, 140, 127, 65, 110, 154, 97, 114, 127,
                120, 85, 97, 112, 110, 125, 135, 131, 158, 169,
            ]
        }
        if promote && !six {
            return [
                256, 132, 256, 113, 125, 122, 105, 107, 115, 109,
                96, 104, 119, 125, 256, 90, 97, 107, 256, 87,
                87, 115, 128, 121, 88, 112, 135, 105, 114, 121,
                117, 99, 105, 113, 112, 120, 125, 123, 137, 143,
            ]
        }
        var sizes = [
            256, 130, 256, 102, 120, 115, 90, 93, 105, 96,
            76, 88, 111, 120, 256, 67, 78, 93, 256, 64,
            64, 103, 123, 112, 64, 99, 134, 89, 102, 113,
            107, 80, 89, 101, 99, 111, 119, 116, 137, 146,
        ]
        if promote {
            sizes[1] = 256
            sizes[26] = 256
            sizes[21] += 1
            sizes[23] += 1
            return sizes
        }
        let slots = Int(max(0, available - 1073741824) / 1376256)
        guard slots < 4680 else { return sizes }
        let flexible = max(0, slots - 4 * 256 - 36 * 8)
        return sizes.map { $0 == 256 ? 256 : 8 + ($0 - 8) * flexible / (4680 - 4 * 256 - 36 * 8) }
    }

    init(store: ExpertStore, projections: [Int], count: Int) {
        self.projections = projections
        table = ExpertSlotTable(slots: count)
        var values = [MLXArray]()
        for module in projections {
            let arrays = store.modules[module].arrays!
            values += [store.macaqShared[module]!.preScale!, arrays.weight, arrays.scales!, arrays.biases!]
        }
        parameters = values
    }

    func warm(_ store: ExpertStore, ranked: [Int]?) -> [ExpertReader.Request] {
        let loads = ranked.map { table.warm($0).loads } ?? table.fillEmpty(Array(0 ..< table.capacity))
        return projections.flatMap { store.requests(module: $0, loads, physical: true) }
    }

    func prefill(_ store: ExpertStore, state: LayerState, ids: [Int]) {
        let current = ids.sorted {
            let a = state.prefillCounts[$0, default: 0]
            let b = state.prefillCounts[$1, default: 0]
            return a == b ? $0 < $1 : a > b
        }
        ExpertReader.read(warm(store, ranked: current))
    }

    func place(_ ids: [Int], store: ExpertStore, state: LayerState, demand: Qwen4Demand) {
        let loads = table.place(ids)!.loads
        if !loads.isEmpty {
            demand.start(store: store, state: state, batches: projections.map { ($0, loads) })
        }
    }

    func gather(_ store: ExpertStore, module: Int, ids: [Int?]) -> ExpertArrays {
        let source = store.modules[module].arrays!
        var missing = [Int]()
        var positions = [Int]()
        positions.reserveCapacity(ids.count)
        for id in ids {
            guard let id else {
                positions.append(0)
                continue
            }
            if let slot = table.slot(of: id) {
                positions.append(slot)
            } else {
                positions.append(table.capacity + missing.count)
                missing.append(id)
            }
        }
        if missing.isEmpty { return source.taking(positions) }
        let extra = store.read(module: module, missing, physical: true)
        if missing.count == ids.count { return extra }
        let indices = MLXArray(positions.map(Int32.init))
        func join(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
            concatenated([a, b], axis: 0).take(indices, axis: 0)
        }
        return ExpertArrays(
            weight: join(source.weight, extra.weight), scales: join(source.scales!, extra.scales!),
            biases: join(source.biases!, extra.biases!), bias: nil, globalScale: nil)
    }
}

extension ExpertStore {
    func configureQwen4Arena() {
        guard let sizes = Qwen4Arena.allocation(self), groups.count == 40, layouts.count == 120,
              Qwen4DecodeMetal.enabled, Qwen4Dispatch.enabled,
              Qwen4Resident.enabled, Qwen4Demand.enabled, wiredBytes == .zero, placement == nil,
              ProcessInfo.processInfo.environment["BASALT_QWEN4_VICTIMS"] == nil else { return }
        var plans = [[Int]]()
        for (i, state) in groups.enumerated() {
            guard state.layer == i, state.group == i, state.decodeRoute?.supportsArena == true,
                  state.arena == nil, state.modules.allSatisfy({
                      modules[$0].table.capacity == 117 && modules[$0].table.residents.isEmpty
                          && layouts[$0].expertBytes.rawValue == 458752 && !modules[$0].indexedByExpert
                  }), let plan = Qwen4Resident(store: self, state: state) else { return }
            plans.append(plan.projections)
        }
        for i in sizes.indices.sorted(by: { sizes[$0] < sizes[$1] }) {
            do {
                try resizeQwen4Layer(groups[i], projections: plans[i], count: sizes[i])
            } catch { return }
        }
    }

    private func resizeQwen4Layer(_ state: LayerState, projections: [Int], count: Int) throws {
        var prepared = UniqueArray<ModuleSlots>()
        for module in projections.reversed() {
            prepared.append(try ModuleSlots(layout: layouts[module], slots: count))
        }
        for module in projections {
            modules[module] = prepared.removeLast()
            modules[module].table = ExpertSlotTable(slots: 117)
        }
        let arena = Qwen4Arena(store: self, projections: projections, count: count)
        if count == 256 {
            ExpertReader.read(arena.warm(self, ranked: nil))
            for module in projections { modules[module].indexedByExpert = true }
            state.decodeRoute?.bank = Qwen4RouteBank(arena)
        } else {
            state.arena = arena
        }
    }
}
