import BasaltCore
import Foundation
import MLX

struct ExpertStepMemo {
    let indicesID: ObjectIdentifier
    let routed: [Int]
    let ids: [Int]
}

struct SlotSortPlan {
    let mappedSlots: [UInt32]
    let hasOrigExperts: Bool
    let order: MLXArray
    let inv: MLXArray
    let sortedSlots: MLXArray
    let sortedOrig: MLXArray?
}

struct StreamedForwardInput {
    let module: Int
    let x: MLXArray
    let indices: MLXArray
    let sortedIndices: Bool
    let quantized: Bool
    let needsOriginalExpertIndices: Bool

    init(
        module: Int,
        x: MLXArray,
        indices: MLXArray,
        sortedIndices: Bool,
        quantized: Bool,
        needsOriginalExpertIndices: Bool = false
    ) {
        self.module = module
        self.x = x
        self.indices = indices
        self.sortedIndices = sortedIndices
        self.quantized = quantized
        self.needsOriginalExpertIndices = needsOriginalExpertIndices
    }
}

struct StreamedProjectCall {
    let x: MLXArray
    let experts: ExpertArrays
    let slotIndices: MLXArray
    let expertIndices: MLXArray?
    let sorted: Bool
}

private struct ExpertProjector {
    let run: (StreamedProjectCall) -> MLXArray
}

private struct SlotSortCall {
    let x: MLXArray
    let indicesShape: [Int]
    let arrays: ExpertArrays
    let mappedSlots: [UInt32]
    let origExperts: [UInt32]?
    let sorted: Bool
    let projector: ExpertProjector
}

private struct OverflowBatch {
    let input: StreamedForwardInput
    let routed: [Int]
    let ids: [Int]
}

private struct OverflowDispatchSpec {
    let input: StreamedForwardInput
    let arrays: ExpertArrays
    let routed: [Int]
    let ids: [Int]
}

private struct OverflowPartition {
    let cachedPos: [Int]
    let cachedSlots: [UInt32]
    let cachedExperts: [UInt32]
    let missingPos: [Int]
    let missingExperts: [Int]
    let missingIdSet: Set<Int>
}

extension ExpertStore {
    func stepRouted(
        module: Int,
        x: MLXArray,
        indices: MLXArray,
        sortedIndices: Bool = false
    ) -> (routed: [Int], ids: [Int]) {
        let state = groups[groupIndex(module: module)]
        let idxID = ObjectIdentifier(indices)
        if module != state.entry {
            if let memo = state.cachedStep, memo.indicesID == idxID {
                finishInFlight(state)
                if module == state.exit { state.cachedStep = nil }
                return (memo.routed, memo.ids)
            }
            finishInFlight(state)
            let routed = indices.asType(.int32).asArray(Int32.self).map(Int.init)
            let ids = Array(Set(routed)).sorted()
            return (routed, ids)
        }
        let routed = computeEntryStep(state: state, x: x, indices: indices, sortedIndices: sortedIndices)
        let ids = Array(Set(routed)).sorted()
        state.cachedStep = state.modules.count > 1 ? ExpertStepMemo(indicesID: idxID, routed: routed, ids: ids) : nil
        return (routed, ids)
    }

    func forwardStreamed(
        _ input: StreamedForwardInput,
        project: @escaping (StreamedProjectCall) -> MLXArray
    ) -> MLXArray {
        let projector = ExpertProjector(run: project)
        let layout = layouts[input.module]
        let (routed, ids) = stepRouted(
            module: input.module,
            x: input.x,
            indices: input.indices,
            sortedIndices: input.sortedIndices
        )
        let sorted = StreamedSwitchLinear.residentKernel(
            sorted: input.sortedIndices,
            assignments: input.indices.size,
            experts: layout.numExperts,
            quantized: input.quantized
        )
        let state = groups[groupIndex(module: input.module)]
        defer { if input.module == state.exit { state.cachedSort = nil } }
        let output: MLXArray
        if let slots = slots(module: input.module, ids), let arrays = slotArrays(module: input.module) {
            let mapped = mapRouted(module: input.module, routed, ids: ids, slots: slots)
            let origExperts = input.needsOriginalExpertIndices ? routed.map(UInt32.init) : nil
            output = dispatchWithOptionalSlotSort(SlotSortCall(
                x: input.x,
                indicesShape: input.indices.shape,
                arrays: arrays,
                mappedSlots: mapped,
                origExperts: origExperts,
                sorted: sorted,
                projector: projector
            ), state: state)
        } else {
            let batch = OverflowBatch(input: input, routed: routed, ids: ids)
            output = forwardOverflow(batch: batch, projector: projector)
        }
        if state.inFlight != nil || input.module == state.exit { asyncEval(output) }
        return output
    }

    func loadSlotDemand(
        state: LayerState,
        module: Int,
        entryLoads: [ExpertSlotTable.Load],
        siblingLoads: [(module: Int, loads: [ExpertSlotTable.Load])]
    ) {
        let allLoads = [(module: module, loads: entryLoads)] + siblingLoads
        guard !allLoads.allSatisfy(\.loads.isEmpty) else { return }
        if loadDemandFromPack(group: state.group, loadsByModule: allLoads) { return }
        let overlapSiblings = module == state.entry && !state.singleToken && !siblingLoads.isEmpty
        if !overlapSiblings {
            let loadRequests = allLoads.flatMap { requests(module: $0.module, $0.loads) }
            ExpertReader.read(loadRequests)
            return
        }
        let entryRequests = entryLoads.isEmpty ? [] : requests(module: module, entryLoads)
        if !entryRequests.isEmpty { ExpertReader.read(entryRequests) }
        let siblingRequests = siblingLoads.flatMap { requests(module: $0.module, $0.loads) }
        if !siblingRequests.isEmpty { state.inFlight = ExpertReader.InFlight(siblingRequests) }
    }
}

private extension ExpertStore {
    func forwardOverflow(batch: OverflowBatch, projector: ExpertProjector) -> MLXArray {
        let input = batch.input
        let cap = modules[input.module].table.capacity
        guard cap > 0, input.x.ndim == 3, input.indices.ndim == 1, input.x.dim(0) == batch.routed.count,
              !batch.routed.isEmpty, let arrays = slotArrays(module: input.module) else {
            return dispatchFullOverflowRead(batch: batch, projector: projector)
        }
        let split = partitionOverflow(module: input.module, routed: batch.routed)
        guard !split.cachedPos.isEmpty && !split.missingPos.isEmpty else {
            return dispatchFullOverflowRead(batch: batch, projector: projector)
        }
        let spec = OverflowDispatchSpec(input: input, arrays: arrays, routed: batch.routed, ids: batch.ids)
        return runSplitOverflow(spec: spec, split: split, projector: projector)
    }

    func dispatchFullOverflowRead(batch: OverflowBatch, projector: ExpertProjector) -> MLXArray {
        let input = batch.input
        let mapped = mapRouted(module: input.module, batch.routed, ids: batch.ids, slots: nil)
        let readArrays = read(module: input.module, batch.ids)
        let sorted = StreamedSwitchLinear.residentKernel(
            sorted: input.sortedIndices,
            assignments: batch.routed.count,
            experts: layouts[input.module].numExperts,
            quantized: input.quantized
        )
        let origExperts = input.needsOriginalExpertIndices ? batch.routed.map(UInt32.init) : nil
        return dispatchWithOptionalSlotSort(SlotSortCall(
            x: input.x,
            indicesShape: input.indices.shape,
            arrays: readArrays,
            mappedSlots: mapped,
            origExperts: origExperts,
            sorted: sorted,
            projector: projector
        ))
    }

    func runSplitOverflow(
        spec: OverflowDispatchSpec,
        split: OverflowPartition,
        projector: ExpertProjector
    ) -> MLXArray {
        let module = spec.input.module
        let cachedArrayIdx = MLXArray(split.cachedPos.map(Int32.init))
        let useSorted = StreamedSwitchLinear.residentKernel(
            sorted: spec.input.sortedIndices,
            assignments: spec.routed.count,
            experts: layouts[module].numExperts,
            quantized: spec.input.quantized
        )
        let outCached = dispatchWithOptionalSlotSort(SlotSortCall(
            x: spec.input.x[cachedArrayIdx],
            indicesShape: [split.cachedPos.count],
            arrays: spec.arrays,
            mappedSlots: split.cachedSlots,
            origExperts: spec.input.needsOriginalExpertIndices ? split.cachedExperts : nil,
            sorted: useSorted && split.cachedPos.count / max(1, modules[module].table.capacity) >= 2,
            projector: projector
        ))
        asyncEval(outCached)
        let missingIds = split.missingIdSet.sorted()
        var rankOf: [Int: UInt32] = Dictionary(minimumCapacity: missingIds.count)
        for (rank, id) in missingIds.enumerated() { rankOf[id] = UInt32(rank) }
        let missingMapped = split.missingExperts.map { rankOf[$0]! }
        let missingArrayIdx = MLXArray(split.missingPos.map(Int32.init))
        let missingArrays = read(module: module, missingIds)
        let outMissing = dispatchWithOptionalSlotSort(SlotSortCall(
            x: spec.input.x[missingArrayIdx],
            indicesShape: [split.missingPos.count],
            arrays: missingArrays,
            mappedSlots: missingMapped,
            origExperts: spec.input.needsOriginalExpertIndices ? split.missingExperts.map(UInt32.init) : nil,
            sorted: useSorted && split.missingPos.count / max(1, missingIds.count) >= 2,
            projector: projector
        ))
        var combInv = [Int32](repeating: 0, count: spec.routed.count)
        let cachedCount = split.cachedPos.count
        for (idx, pos) in split.cachedPos.enumerated() { combInv[pos] = Int32(idx) }
        for (idx, pos) in split.missingPos.enumerated() { combInv[pos] = Int32(cachedCount + idx) }
        return concatenated([outCached, outMissing], axis: 0)[MLXArray(combInv)]
    }
}

private extension ExpertStore {
    func dispatchWithOptionalSlotSort(_ call: SlotSortCall, state: LayerState? = nil) -> MLXArray {
        let slots = call.mappedSlots
        let orig = call.origExperts
        if !call.sorted || zip(slots, slots.dropFirst()).allSatisfy(<=) {
            return call.projector.run(StreamedProjectCall(
                x: call.x,
                experts: call.arrays,
                slotIndices: MLXArray(slots, call.indicesShape),
                expertIndices: orig.map { MLXArray($0, call.indicesShape) },
                sorted: call.sorted
            ))
        }
        guard call.x.ndim == 3, call.indicesShape.count == 1, call.x.dim(0) == slots.count else {
            return call.projector.run(StreamedProjectCall(
                x: call.x,
                experts: call.arrays,
                slotIndices: MLXArray(slots, call.indicesShape),
                expertIndices: orig.map { MLXArray($0, call.indicesShape) },
                sorted: false
            ))
        }
        let plan = resolveSlotSortPlan(slots: slots, orig: orig, state: state)
        let outSorted = call.projector.run(StreamedProjectCall(
            x: call.x[plan.order],
            experts: call.arrays,
            slotIndices: plan.sortedSlots,
            expertIndices: plan.sortedOrig,
            sorted: true
        ))
        return outSorted[plan.inv]
    }

    private func resolveSlotSortPlan(slots: [UInt32], orig: [UInt32]?, state: LayerState?) -> SlotSortPlan {
        let hasOrig = orig != nil
        if let cached = state?.cachedSort, cached.hasOrigExperts == hasOrig, cached.mappedSlots == slots {
            return cached
        }
        let count = slots.count
        var order = Array(0 ..< count)
        order.sort { slots[$0] < slots[$1] }
        var inv = [Int32](repeating: 0, count: count)
        var sortedSlots: [UInt32] = []
        sortedSlots.reserveCapacity(count)
        var sortedOrig: [UInt32]? = hasOrig ? [] : nil
        sortedOrig?.reserveCapacity(count)
        for (idx, pos) in order.enumerated() {
            inv[pos] = Int32(idx)
            sortedSlots.append(slots[pos])
            if let orig { sortedOrig?.append(orig[pos]) }
        }
        let plan = SlotSortPlan(
            mappedSlots: slots,
            hasOrigExperts: hasOrig,
            order: MLXArray(order.map(Int32.init)),
            inv: MLXArray(inv),
            sortedSlots: MLXArray(sortedSlots, [count]),
            sortedOrig: sortedOrig.map { MLXArray($0, [count]) }
        )
        state?.cachedSort = plan
        return plan
    }

    func partitionOverflow(module: Int, routed: [Int]) -> OverflowPartition {
        var cachedPos: [Int] = []
        var cachedSlots: [UInt32] = []
        var cachedExperts: [UInt32] = []
        var cachedIds: Set<Int> = []
        var missingPos: [Int] = []
        var missingExperts: [Int] = []
        var missingIds: Set<Int> = []
        cachedPos.reserveCapacity(routed.count)
        cachedSlots.reserveCapacity(routed.count)
        cachedExperts.reserveCapacity(routed.count)
        for (pos, expert) in routed.enumerated() {
            if let slot = modules[module].table.slot(of: expert) {
                cachedPos.append(pos)
                cachedSlots.append(UInt32(slot))
                cachedExperts.append(UInt32(expert))
                cachedIds.insert(expert)
            } else {
                missingPos.append(pos)
                missingExperts.append(expert)
                missingIds.insert(expert)
            }
        }
        if !cachedIds.isEmpty, let placed = modules[module].table.place(Array(cachedIds)) {
            stats.hits += cachedIds.count - placed.misses
        }
        return OverflowPartition(
            cachedPos: cachedPos,
            cachedSlots: cachedSlots,
            cachedExperts: cachedExperts,
            missingPos: missingPos,
            missingExperts: missingExperts,
            missingIdSet: missingIds
        )
    }
}
