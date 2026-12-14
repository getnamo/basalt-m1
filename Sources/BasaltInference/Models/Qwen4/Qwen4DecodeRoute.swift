import Foundation
import MLX

package final class Qwen4DecodeRoute {
    static let requested = ProcessInfo.processInfo.environment["BASALT_QWEN4_ROUTE"] == "1"
    private let store: ExpertStore
    private let state: LayerState
    let demand: Qwen4Demand?
    private let k: Int
    private let buffer: SlotBuffer
    private let views: [MLXArray]
    private var independent = [MLXArray]()
    private var awaitingRepair = false
    private(set) var residentSteps = 0
    private(set) var mixedSteps = 0
    private var input: MLXArray?
    private(set) var indices: MLXArray?
    private var expertIDs: MLXArray?
    private var output: MLXArray?
    private(set) var completedSteps = 0
    var supportsArena: Bool { k == 8 && demand != nil }
    var bank: Qwen4RouteBank?
    var readback: Qwen4Readback?
    private(set) var combinedSteps = 0
    private(set) var hostReads = 0
    var inLoop = false
    var pending: Bool { output != nil }

    init?(_ store: ExpertStore, state: LayerState, k: Int) throws {
        guard k > 0, k < 64, state.modules.count == 3,
              state.modules.allSatisfy({ store.layouts[$0].macaq != nil && store.layouts[$0].globalScales == nil }),
              store.layouts[state.entry].path.hasSuffix(".up_proj") else { return nil }
        self.store = store
        self.state = state
        self.k = k
        demand = Qwen4Demand.enabled ? Qwen4Demand(store: store, state: state) : nil
        let tensor = ExpertTensor(file: 0, offset: 0, expertBytes: k * 4, shape: [1, k], dtype: .uint32)
        let backing = try SlotBuffer(slots: 4, tensor: tensor)
        _ = backing.destination(slot: 0).initializeMemory(as: UInt32.self, repeating: 0, count: 4 * k)
        let array = backing.array
        let slices = state.modules.indices.map { array[$0 ..< ($0 + 1)] }
        eval(slices)
        for (i, slice) in slices.enumerated() {
            let ptr = backing.destination(slot: i)
            ptr.storeBytes(of: UInt32(i + 1), as: UInt32.self)
            guard slice.asArray(UInt32.self).first == UInt32(i + 1) else { return nil }
            ptr.storeBytes(of: UInt32(0), as: UInt32.self)
        }
        buffer = backing
        views = slices
        bank = try? Qwen4RouteBank(store, state: state, k: k)
    }

    func projectBank(_ x: MLXArray, indices: MLXArray) -> MLXArray? {
        guard let bank, let readback, store.modules[state.entry].indexedByExpert,
              store.placement == nil, state.inFlight == nil, state.packFlight == nil,
              x.dtype == .bfloat16, x.shape == [1, 1, 2048], indices.dtype == .int32,
              indices.shape == [1, 1, 8], Device.defaultDevice() == .gpu else { return nil }
        let result = Qwen4RouteBank.project([x, indices] + bank.parameters)[0]
        readback.append(self, indices: indices)
        if store.hasPrefill {
            asyncEval(result)
            store.warmFromPrefill()
        }
        return result
    }

    func readIDs(_ indices: MLXArray) -> [Int] {
        hostReads += 1
        return readback?.consume(indices) ?? indices.asType(.int32).asArray(Int32.self).map(Int.init)
    }

    func recordBank(_ routed: [Int], combined: Bool) {
        state.singleToken = true
        store.recordDecode(state, routed: routed)
        let ids = Array(Set(routed)).sorted()
        for module in bank!.projections { _ = store.slots(module: module, ids) }
        residentSteps += 1
        completedSteps += 1
        if combined { combinedSteps += 1 } else { hostReads += 1 }
    }

    func begin(_ x: MLXArray, indices: MLXArray) -> Bool {
        guard !store.modules[state.entry].indexedByExpert, indices.shape == [1, 1, k], store.modules[state.entry].table.capacity >= k,
              state.inFlight == nil, state.packFlight == nil, store.placement == nil else { return false }
        if state.arena != nil {
            guard !store.hasPrefill, x.dtype == .bfloat16, x.shape == [1, 1, 2048], indices.dtype == .int32,
                  Device.defaultDevice() == .gpu, store.packSource == nil, state.router == nil else { return false }
        }
        precondition(self.indices == nil && output == nil)
        self.indices = indices
        input = x
        expertIDs = indices.asType(.uint32)
        return true
    }

    func projection(module: Int, x: MLXArray) -> StreamedProjectCall {
        let index = state.modules.firstIndex(of: module)!
        return StreamedProjectCall(
            x: x, experts: store.slotArrays(module: module)!, slotIndices: views[index],
            expertIndices: expertIDs, sorted: false)
    }

    func submitted(_ ids: MLXArray) -> Bool {
        Qwen4Dispatch.enabled && indices === ids
    }

    func scheduleShared(_ work: [MLXArray]) {
        if Qwen4Dispatch.enabled {
            independent = work
        } else {
            asyncEval(work)
        }
    }

    func scheduleRotation(_ rotated: MLXArray, up: Bool) {
        if Qwen4Dispatch.enabled {
            independent.append(rotated)
        } else if up {
            asyncEval(rotated)
        } else {
            demand?.rotation = rotated
        }
    }

    func submit(_ result: MLXArray) {
        if !independent.isEmpty {
            asyncEval(independent)
            independent.removeAll(keepingCapacity: true)
        }
        output = result
        if !inLoop { finish() }
    }

    func projectResident(_ work: [MLXArray]) -> MLXArray? {
        guard let input, let indices, let demand, input.dtype == .bfloat16, input.shape == [1, 1, 2048],
              indices.dtype == .int32, k == 8, Device.defaultDevice() == .gpu,
              Qwen4DecodeMetal.enabled, Qwen4Dispatch.enabled,
              let plan = Qwen4Resident(store: store, state: state) else { return nil }
        let resident = Qwen4Resident.first([input, indices, MLXArray(plan.snapshot)] + plan.parameters)[0]
        asyncEval(work + [resident])
        output = resident
        let routed = store.computeEntryStep(state: state, x: input, indices: indices, sortedIndices: false)
        let ids = Array(Set(routed)).sorted()
        state.arena?.place(ids, store: store, state: state, demand: demand)
        demand.snapshot(store: store)
        for module in plan.projections { _ = store.slots(module: module, ids)! }
        let missing = plan.missing(ids)
        residentSteps += 1
        guard !missing.isEmpty else {
            complete()
            return resident
        }
        if missing.count < ids.count { mixedSteps += 1 }
        let slots = plan.repairMap(store, missing: missing)
        let repaired = Qwen4Resident.second([input, indices, slots] + plan.parameters + [resident])
        demand.up = repaired[1]
        awaitingRepair = true
        output = repaired[0]
        if !inLoop { finish() }
        return repaired[0]
    }

    func finish() {
        guard let output, let input, let indices else { return }
        if !awaitingRepair {
            let routed = store.computeEntryStep(state: state, x: input, indices: indices, sortedIndices: false)
            let ids = Array(Set(routed)).sorted()
            demand?.snapshot(store: store)
            writeSlots(state.entry, routed: routed, ids: ids)
            for module in state.modules where module != state.entry {
                writeSlots(module, routed: routed, ids: ids)
            }
        }
        demand?.finish()
        asyncEval(output)
        complete()
    }

    private func complete() {
        awaitingRepair = false
        self.output = nil
        self.indices = nil
        self.input = nil
        expertIDs = nil
        completedSteps += 1
    }

    private func writeSlots(_ module: Int, routed: [Int], ids: [Int]) {
        let slots = store.slots(module: module, ids)!
        let mapped = store.mapRouted(module: module, routed, ids: ids, slots: slots)
        let index = state.modules.firstIndex(of: module)!
        mapped.withUnsafeBytes { bytes in
            buffer.destination(slot: index).copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
        }
    }
}
