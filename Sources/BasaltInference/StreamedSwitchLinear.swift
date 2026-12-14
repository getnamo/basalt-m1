import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

struct ExpertSlice: Sendable, Equatable {
    let file: Int
    let offset: Int64
}

struct ExpertTensor: Sendable, Equatable {
    let file: Int
    let offset: Int64
    let expertBytes: Int
    let shape: [Int]
    let dtype: DType
    var slices: [ExpertSlice]? = nil

    func location(expert: Int) -> (file: Int, offset: Int64) {
        if let slices {
            let slice = slices[expert]
            return (slice.file, slice.offset)
        }
        return (file, offset + Int64(expert * expertBytes))
    }
}

struct ExpertLayout: Sendable {
    let path: String
    let numExperts: Int
    let weight: ExpertTensor
    var scales: ExpertTensor?
    var biases: ExpertTensor?
    var bias: ExpertTensor?
    var globalScales: [Float]?
    var quantization: (groupSize: Int, bits: Int, mode: QuantizationMode)?
    var ggmlType: GGMLType? = nil
    var macaq: MACaQExpertLayout? = nil

    var expertBytes: ByteCount {
        ByteCount(slotTensors.compactMap { $0?.expertBytes }.reduce(0, +))
    }

    var totalBytes: ByteCount { expertBytes * Int64(numExperts) }

    var dimensions: (input: Int, output: Int) {
        if let ggmlType {
            let rowBytes = max(1, weight.shape.last ?? 1)
            let (be, bb) = ggmlType.block
            return ((rowBytes / max(1, bb)) * be, weight.shape.first ?? 0)
        }
        let columns = weight.shape.last ?? 0
        return (quantization.map { columns * 32 / $0.bits } ?? columns, weight.shape.first ?? 0)
    }
}

struct ExpertArrays {
    let weight: MLXArray
    let scales: MLXArray?
    let biases: MLXArray?
    let bias: MLXArray?
    let globalScale: MLXArray?
    var preScale: MLXArray? = nil
    var levels: MLXArray? = nil
    var codebook: MLXArray? = nil

    func taking(_ slots: [Int]) -> ExpertArrays {
        let p = MLXArray(slots.map(Int32.init))
        return ExpertArrays(
            weight: weight.take(p, axis: 0), scales: scales?.take(p, axis: 0), biases: biases?.take(p, axis: 0),
            bias: bias?.take(p, axis: 0), globalScale: globalScale?.take(p, axis: 0),
            preScale: preScale?.take(p, axis: 0), levels: levels?.take(p, axis: 0), codebook: codebook?.take(p, axis: 0))
    }
}

struct ModuleSlots: ~Copyable {
    var indexedByExpert = false
    var table: ExpertSlotTable
    var buffers: UniqueArray<SlotBuffer>
    let arrays: ExpertArrays?
    let expertGlobalScales: [Float]?
    var slotGlobalScales: [Float]
    private var _positions: UniqueArray<Int>

    init(layout: ExpertLayout, slots: Int) throws(BasaltError) {
        table = ExpertSlotTable(slots: slots)
        var initialPositions = UniqueArray<Int>()
        initialPositions.reserveCapacity(layout.numExperts)
        for _ in 0 ..< layout.numExperts { initialPositions.append(0) }
        _positions = initialPositions
        expertGlobalScales = layout.globalScales
        slotGlobalScales = layout.globalScales != nil && slots > 0 ? [Float](repeating: 1, count: slots) : []
        let tensors = layout.slotTensors
        var buffers = UniqueArray<SlotBuffer>()
        buffers.reserveCapacity(tensors.count)
        var made: [MLXArray?] = []
        for tensor in tensors {
            guard let tensor, slots > 0 else {
                made.append(nil)
                continue
            }
            let buffer = try SlotBuffer(slots: slots, tensor: tensor)
            made.append(buffer.array)
            buffers.append(buffer)
        }
        self.buffers = buffers
        arrays = made[0].map {
            ExpertArrays(weight: $0, scales: made[1], biases: made[2], bias: made[3], globalScale: nil, preScale: made[4], levels: made[5], codebook: made[6])
        }
    }

    var positions: UniqueArray<Int> {
        borrow { _positions }
        mutate { &_positions }
    }

    mutating func mapRouted(_ routed: [Int], ids: [Int], slots: [Int]?) -> [UInt32] {
        do {
            var span = _positions.mutableSpan
            if let slots {
                for (slot, id) in zip(slots, ids) { span[id] = slot }
            } else {
                for (rank, id) in ids.enumerated() { span[id] = rank }
            }
        }
        let span = _positions.span
        var mapped: [UInt32] = []
        mapped.reserveCapacity(routed.count)
        for id in routed { mapped.append(UInt32(span[id])) }
        return mapped
    }

    var slotBytes: Int {
        var total = 0
        for index in 0 ..< buffers.count { total += buffers[index].byteCount }
        return total
    }

    mutating func appendRequests(for loads: [ExpertSlotTable.Load], files: [FileHandle], into out: inout [ExpertReader.Request]) -> ByteCount {
        var bytes: Int64 = 0
        for load in loads {
            if let expertGlobalScales, load.slot < slotGlobalScales.count {
                slotGlobalScales[load.slot] = expertGlobalScales[load.expert]
            }
            for index in 0 ..< buffers.count {
                let tensor = buffers[index].tensor
                let loc = tensor.location(expert: load.expert)
                bytes += Int64(tensor.expertBytes)
                out.append(ExpertReader.Request(
                    descriptor: files[loc.file].fileDescriptor,
                    offset: loc.offset,
                    destination: buffers[index].destination(slot: load.slot),
                    count: tensor.expertBytes))
            }
        }
        return ByteCount(bytes)
    }
}

final class LayerState {
    let group: Int
    let layer: Int
    let parent: String
    let modules: [Int]
    var entry: Int
    let exit: Int
    var router: LayerRouter?
    var normWeight: MLXArray?
    var gate = ExpertPrefetchGate(topK: 0)
    var lastPredicted: [Int] = []
    var prefillCounts: [Int: Int] = [:]
    var singleToken = false
    var inFlight: ExpertReader.InFlight?
    var packFlight: PackPrefetchFlight?
    var cachedStep: ExpertStepMemo?
    var cachedSort: SlotSortPlan?
    var arena: Qwen4Arena?
    weak var decodeRoute: Qwen4DecodeRoute?

    init(group: Int, parent: String, modules: [Int], layouts: [ExpertLayout]) {
        self.group = group
        self.parent = parent
        self.modules = modules
        let parts = parent.split(separator: ".")
        layer = parts.dropLast(2).last.flatMap { Int($0) } ?? group
        entry = modules.first { layouts[$0].path.hasSuffix(".up_proj") || layouts[$0].path.hasSuffix(".gate_up_proj") } ?? modules[0]
        exit = modules.first { layouts[$0].path.hasSuffix(".down_proj") } ?? modules[modules.count - 1]
    }

    static func layerNumber(of parent: String) -> Int? {
        parent.split(separator: ".").dropLast(2).last.flatMap { Int($0) }
    }

    static func partition(_ layouts: [ExpertLayout]) -> (groups: [LayerState], groupOfModule: [Int]) {
        var buckets: [String: [Int]] = [:]
        for (index, layout) in layouts.enumerated() {
            let parent = layout.path.split(separator: ".").dropLast().joined(separator: ".")
            buckets[parent, default: []].append(index)
        }
        let sorted = buckets.sorted {
            (layerNumber(of: $0.key) ?? .max, $0.key) < (layerNumber(of: $1.key) ?? .max, $1.key)
        }
        var mapping = [Int](repeating: 0, count: layouts.count)
        let groups = sorted.enumerated().map { offset, entry in
            for member in entry.value { mapping[member] = offset }
            return LayerState(group: offset, parent: entry.key, modules: entry.value, layouts: layouts)
        }
        return (groups, mapping)
    }
}

final class ExpertStore {
    let layouts: [ExpertLayout]
    fileprivate let files: [FileHandle]
    var modules: UniqueArray<ModuleSlots>
    let groups: [LayerState]
    private let groupOfModule: [Int]
    private(set) var hasPrefill = false
    var warmStart = true
    var skipsNextWarmStart = false
    var nextLayerPrefetch = true
    var stats = ExpertCacheStats()
    var placement: ExpertPlacement?
    var packSource: ContiguousExpertPack?
    var wiredBytes: ByteCount = .zero
    var issuedPackRequests = 0
    var macaqShared: [Int: MACaQSharedArrays] = [:]
    private(set) var routing = ExpertRouting()
    private(set) var capacity: ByteCount
    private(set) var budgetPlan: ExpertCacheBudgetPlan?

    init(files urls: [URL], layouts: [ExpertLayout], capacity: ByteCount) throws {
        files = try urls.map { url in
            let handle = try FileHandle(forReadingFrom: url)
            _ = fcntl(handle.fileDescriptor, F_NOCACHE, 1)
            return handle
        }
        self.layouts = layouts
        self.capacity = capacity
        modules = try Self.makeModules(layouts: layouts, capacity: capacity)
        (groups, groupOfModule) = LayerState.partition(layouts)
    }

    func configureSlots(capacity newCapacity: ByteCount, budget: ExpertCacheBudgetPlan? = nil) throws(BasaltError) {
        drainAllInFlight()
        for state in groups { state.arena = nil }
        capacity = newCapacity
        budgetPlan = budget
        modules = try Self.makeModules(layouts: layouts, capacity: newCapacity)
    }

    private static func makeModules(layouts: [ExpertLayout], capacity: ByteCount) throws(BasaltError) -> UniqueArray<ModuleSlots> {
        let perExpert = layouts.reduce(ByteCount.zero) { $0 + $1.expertBytes }
        let slots = perExpert > .zero ? min(layouts.map(\.numExperts).min() ?? 0, Int(capacity.rawValue / perExpert.rawValue)) : 0
        var builtModules = UniqueArray<ModuleSlots>()
        builtModules.reserveCapacity(layouts.count)
        for layout in layouts { builtModules.append(try ModuleSlots(layout: layout, slots: slots)) }
        return builtModules
    }

    deinit { drainAllInFlight() }

    var expertBytes: ByteCount { layouts.reduce(.zero) { $0 + $1.totalBytes } }
    var slotBytes: ByteCount {
        var total: Int64 = 0
        for index in 0 ..< modules.count { total += Int64(modules[index].slotBytes) }
        return ByteCount(total)
    }
    var reserve: ByteCount { max(capacity, slotBytes) + (layouts.map(\.totalBytes).max() ?? .zero) * 3 }
    var unclaimedReserve: ByteCount { max(.zero, reserve - slotBytes) }
    var expertCountsByLayer: [Int: Int] {
        Dictionary(groups.map { ($0.layer, layouts[$0.entry].numExperts) }, uniquingKeysWith: { first, _ in first })
    }

    func attachRouters(in model: Module, overlapQwen4: Bool = Qwen4ExpSparseMoeBlock.overlapRequested, deferQwen4: Bool = Qwen4DecodeRoute.requested) {
        let moduleMap = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        let parameterMap = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        for state in groups {
            let moePath = state.parent.split(separator: ".").dropLast().joined(separator: ".")
            if moduleMap[moePath] is GroupLatentMoEMixer
                || moduleMap[state.parent] is GroupLatentExpertMixer
                || moduleMap[state.parent] is GroupLatentSwitchMLP
            {
                if let gateEntry = state.modules.first(where: {
                    layouts[$0].path == "gate_proj" || layouts[$0].path.hasSuffix(".gate_proj")
                }) {
                    state.entry = gateEntry
                }
                (state.router, state.normWeight) = (nil, nil)
                continue
            }
            if let moe = moduleMap[moePath] as? Qwen4ExpSparseMoeBlock {
                moe.configureRoute(store: self, state: state, overlap: overlapQwen4, deferred: deferQwen4)
                if moe.overlapStreaming {
                    (state.router, state.normWeight) = (nil, nil)
                    continue
                }
            }
            let resolved = LayerRouter.resolve(parent: state.parent, modules: moduleMap, parameters: parameterMap)
            (state.router, state.normWeight) = (resolved.router, resolved.normWeight)
        }
        configureQwen4Arena()
    }

    func groupIndex(module: Int) -> Int { groupOfModule[module] }

    func resetStats() {
        drainAllInFlight()
        stats = ExpertCacheStats()
    }

    func step(module: Int, x: MLXArray, indices: MLXArray, sortedIndices: Bool = false) -> [Int] {
        stepRouted(module: module, x: x, indices: indices, sortedIndices: sortedIndices).routed
    }

    func computeEntryStep(state: LayerState, x: MLXArray, indices: MLXArray, sortedIndices: Bool) -> [Int] {
        let single = !sortedIndices && indices.size > 0 && (
            indices.ndim > 1 ? indices.shape.dropLast().reduce(1, *) == 1 : x.size == x.dim(-1)
        )
        state.singleToken = single
        guard single else {
            drainAllInFlight()
            let routed = indices.asType(.int32).asArray(Int32.self).map(Int.init)
            routing.record(module: state.layer, routed)
            for expert in routed { state.prefillCounts[expert, default: 0] += 1 }
            hasPrefill = true
            return routed
        }
        let pred = predictionArray(from: state, x: x, topK: indices.dim(-1))
        if let pred { eval(indices, pred) } else if state.decodeRoute?.submitted(indices) != true { eval(indices) }
        let routed = state.decodeRoute?.readIDs(indices) ?? indices.asType(.int32).asArray(Int32.self).map(Int.init)
        let predicted = pred?.asArray(Int32.self).map(Int.init) ?? []
        if hasPrefill { warmFromPrefill() }
        recordDecode(state, routed: routed)
        if !predicted.isEmpty { startPrefetch(group: state.group + 1, predicted: predicted) }
        return routed
    }

    func recordDecode(_ state: LayerState, routed: [Int]) {
        finishInFlight(state)
        routing.record(module: state.layer, routed)
        observeDecode(group: state.group, routed: routed)
        observePrediction(on: state, actual: routed)
    }

    func finishInFlight(_ state: LayerState) {
        state.inFlight.take()?.finish()
        if let flight = state.packFlight {
            state.packFlight = nil
            stats.bytesRead += flight.finish(into: &modules, layouts: layouts)
        }
    }

    func isSingleTokenExit(module: Int) -> Bool {
        let state = groups[groupOfModule[module]]
        return module == state.exit && state.singleToken
    }

    func slots(module: Int, _ ids: [Int]) -> [Int]? {
        let state = groups[groupOfModule[module]]
        finishInFlight(state)
        guard let placement = modules[module].table.place(ids) else { return nil }
        var siblingLoads: [(module: Int, loads: [ExpertSlotTable.Load])] = []
        if module == state.entry || !placement.loads.isEmpty {
            for sibling in state.modules where sibling != module {
                if let ahead = modules[sibling].table.place(ids, prefetch: true) {
                    siblingLoads.append((sibling, ahead.loads))
                    stats.evictions += ahead.evictions
                }
            }
        }
        loadSlotDemand(
            state: state,
            module: module,
            entryLoads: placement.loads,
            siblingLoads: siblingLoads
        )
        stats.hits += ids.count - placement.misses
        stats.misses += placement.misses
        stats.evictions += placement.evictions
        stats.prefetchHits += placement.prefetchHits
        return placement.slots
    }
}

extension ExpertStore {
    func warmFromPrefill() {
        hasPrefill = false
        let skipping = skipsNextWarmStart
        skipsNextWarmStart = false
        var loadRequests: [ExpertReader.Request] = []
        for state in groups {
            defer { state.prefillCounts.removeAll(keepingCapacity: true) }
            guard warmStart, !skipping, !state.prefillCounts.isEmpty else { continue }
            let ranked = state.prefillCounts.sorted { ($0.value, -$0.key) > ($1.value, -$1.key) }.map(\.key)
            if let arena = state.arena { loadRequests += arena.warm(self, ranked: ranked) }
            for member in state.modules {
                let placement = modules[member].table.warm(ranked)
                loadRequests += requests(module: member, placement.loads)
                stats.warmed += placement.loads.count
                stats.evictions += placement.evictions
            }
        }
        ExpertReader.read(loadRequests)
    }

    func predictionArray(from state: LayerState, x: MLXArray, topK: Int) -> MLXArray? {
        guard nextLayerPrefetch, topK > 0, state.group + 1 < groups.count else { return nil }
        let next = groups[state.group + 1]
        guard next.layer == state.layer + 1, let router = next.router, modules[next.entry].table.capacity >= topK * 2 else { return nil }
        guard x.size == x.dim(-1) else { return nil }
        var hidden = x.reshaped(1, x.dim(-1))
        if !router.expectsHyperInput, let weight = state.normWeight {
            guard hidden.dim(-1) == weight.dim(0) else { return nil }
            hidden = MLX.where(MLX.abs(weight) .> 1e-6, hidden / weight.asType(hidden.dtype), hidden)
        }
        guard let scores = router.scores(hidden) else { return nil }
        let count = min(topK, scores.dim(-1))
        guard count > 0 else { return nil }
        return FusedMoERouterKernel.supports(scores, k: count) ? FusedMoERouterKernel.route(scores, k: count).indices : MLX.argSort(-scores, axis: -1)[0..., ..<count].asType(.int32)
    }

    func observePrediction(on state: LayerState, actual: [Int]) {
        guard !state.lastPredicted.isEmpty else { return }
        if state.gate.scores.isEmpty { state.gate = ExpertPrefetchGate(topK: state.lastPredicted.count) }
        state.gate.observe(predicted: state.lastPredicted, actual: Set(actual))
        state.lastPredicted.removeAll(keepingCapacity: true)
    }

    func startPrefetch(group: Int, predicted: [Int]) {
        let next = groups[group]
        finishInFlight(next)
        if next.gate.scores.isEmpty { next.gate = ExpertPrefetchGate(topK: predicted.count) }
        next.lastPredicted = predicted
        let candidates = next.gate.select(predicted)
        guard !candidates.isEmpty else { return }
        var aheadByModule: [(module: Int, loads: [ExpertSlotTable.Load])] = []
        for member in next.modules {
            guard let ahead = modules[member].table.place(candidates, prefetch: true, speculative: true) else { continue }
            aheadByModule.append((member, ahead.loads))
            stats.prefetched += ahead.loads.count
            stats.evictions += ahead.evictions
        }
        guard !aheadByModule.allSatisfy(\.loads.isEmpty) else { return }
        if startPackPrefetch(group: group, experts: candidates, aheadByModule: aheadByModule) {
            return
        }
        let loadRequests = aheadByModule.flatMap { requests(module: $0.module, $0.loads) }
        guard !loadRequests.isEmpty else { return }
        next.inFlight = ExpertReader.InFlight(loadRequests)
    }

    func drainAllInFlight() {
        for state in groups {
            finishInFlight(state)
            state.decodeRoute?.demand?.discard()
            state.cachedStep = nil
            state.lastPredicted.removeAll(keepingCapacity: true)
        }
    }

    func requests(module: Int, _ loads: [ExpertSlotTable.Load], physical: Bool = false) -> [ExpertReader.Request] {
        guard !modules[module].indexedByExpert, physical || groups[groupOfModule[module]].arena == nil else { return [] }
        var batch: [ExpertReader.Request] = []
        stats.bytesRead += modules[module].appendRequests(for: loads, files: files, into: &batch)
        return batch
    }
}

extension ExpertStore {
    func read(module: Int, _ ids: [Int], physical: Bool = false) -> ExpertArrays {
        if !physical {
            stats.misses += ids.count
            stats.evictions += ids.count
            if modules[module].indexedByExpert { return modules[module].arrays!.taking(ids) }
            if let arena = groups[groupOfModule[module]].arena { return arena.gather(self, module: module, ids: ids) }
        }
        let layout = layouts[module]
        let tensors = layout.slotTensors
        let pointers = tensors.map { tensor in
            tensor.map { UnsafeMutableRawPointer.allocate(byteCount: SlotBuffer.padded(ids.count * $0.expertBytes), alignment: SlotBuffer.page) }
        }
        let loadRequests = zip(tensors, pointers).flatMap { tensor, pointer -> [ExpertReader.Request] in
            guard let tensor, let pointer else { return [] }
            stats.bytesRead += ByteCount(Int64(ids.count * tensor.expertBytes))
            return ids.enumerated().map { index, id in
                let loc = tensor.location(expert: id)
                return ExpertReader.Request(
                    descriptor: files[loc.file].fileDescriptor, offset: loc.offset,
                    destination: pointer + index * tensor.expertBytes, count: tensor.expertBytes)
            }
        }
        ExpertReader.read(loadRequests)
        let parts = zip(tensors, pointers).map { tensor, pointer -> MLXArray? in
            guard let tensor, let pointer else { return nil }
            let flat = MLXArray(rawPointer: pointer, [SlotBuffer.padded(ids.count * tensor.expertBytes)], dtype: .uint8) { pointer.deallocate() }
            return flat[0 ..< ids.count * tensor.expertBytes].view(dtype: tensor.dtype).reshaped([ids.count] + tensor.shape)
        }
        let gs = layout.globalScales.map { table in MLXArray(ids.map { table[$0] }, [ids.count]).asType(.float32) }
        return ExpertArrays(weight: parts[0]!, scales: parts[1], biases: parts[2], bias: parts[3], globalScale: gs, preScale: parts[4], levels: parts[5], codebook: parts[6])
    }

    func readBias(module: Int) -> MLXArray? {
        let layout = layouts[module]
        guard let tensor = layout.bias, layout.numExperts > 0, tensor.expertBytes > 0 else { return nil }
        let totalBytes = layout.numExperts * tensor.expertBytes
        let padded = SlotBuffer.padded(totalBytes)
        let pointer = UnsafeMutableRawPointer.allocate(byteCount: padded, alignment: SlotBuffer.page)
        let loadRequests = (0 ..< layout.numExperts).map { id -> ExpertReader.Request in
            let loc = tensor.location(expert: id)
            return ExpertReader.Request(
                descriptor: files[loc.file].fileDescriptor,
                offset: loc.offset,
                destination: pointer + id * tensor.expertBytes,
                count: tensor.expertBytes)
        }
        stats.bytesRead += ByteCount(Int64(totalBytes))
        ExpertReader.read(loadRequests)
        let flat = MLXArray(rawPointer: pointer, [padded], dtype: .uint8) { pointer.deallocate() }
        return flat[0 ..< totalBytes].view(dtype: tensor.dtype).reshaped([layout.numExperts] + tensor.shape)
    }
}

final class StreamedSwitchLinear: SwitchLinear, UntracedModule {
    let store: ExpertStore
    let module: Int

    init(store: ExpertStore, module: Int) {
        self.store = store
        self.module = module
        let layout = store.layouts[module]
        let dimensions = layout.dimensions
        super.init(
            inputDims: dimensions.input, outputDims: dimensions.output, numExperts: layout.numExperts,
            weight: MLXArray.zeros([1], dtype: layout.weight.dtype))
        freeze()
    }

    override func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        let layout = store.layouts[module]
        if indices.size == 0 {
            return MLXArray.zeros(
                Self.emptyOutputShape(x: x, indices: indices, outputDims: layout.dimensions.output),
                dtype: x.dtype)
        }
        let input = StreamedForwardInput(
            module: module,
            x: x,
            indices: indices,
            sortedIndices: sortedIndices,
            quantized: layout.quantization != nil
        )
        return store.forwardStreamed(input) { call in
            self.project(call.x, call.experts, call.slotIndices, sorted: call.sorted)
        }
    }

    static func residentKernel(sorted: Bool, assignments: Int, experts: Int, quantized: Bool) -> Bool {
        quantized ? sorted && assignments / max(1, experts) >= 4 : sorted
    }

    static func emptyOutputShape(x: MLXArray, indices: MLXArray, outputDims: Int) -> [Int] {
        let xBatch = x.ndim >= 2 ? Array(x.shape.dropLast(2)) : []
        let idxBatch = indices.shape
        let rank = max(xBatch.count, idxBatch.count)
        var batch: [Int] = []
        batch.reserveCapacity(rank)
        for i in 0 ..< rank {
            let a = i < rank - xBatch.count ? 1 : xBatch[i - (rank - xBatch.count)]
            let b = i < rank - idxBatch.count ? 1 : idxBatch[i - (rank - idxBatch.count)]
            batch.append(a == 1 ? b : a)
        }
        let rows = x.ndim >= 2 ? x.dim(-2) : 1
        return batch + [rows, outputDims]
    }

    private func project(_ x: MLXArray, _ experts: ExpertArrays, _ indices: MLXArray, sorted: Bool) -> MLXArray {
        let layout = store.layouts[module]
        if let ggmlType = layout.ggmlType {
            return GSQRCOExpertMetal.gatherMatmul(
                x, packed: experts.weight, indices: indices, type: ggmlType,
                inputDims: layout.dimensions.input)
        }
        let quantization = experts.scales == nil ? nil : layout.quantization
        var result =
            if let quantization, let scales = experts.scales {
                MLX.gatherQuantizedMM(
                    x, experts.weight, scales: scales, biases: experts.biases, rhsIndices: indices, transpose: true,
                    groupSize: quantization.groupSize, bits: quantization.bits, mode: quantization.mode,
                    globalScale: experts.globalScale, sortedIndices: sorted)
            } else {
                MLX.gatherMM(x, experts.weight.swappedAxes(-1, -2), rhsIndices: indices, sortedIndices: sorted)
            }
        if let bias = experts.bias {
            result = result + MLX.expandedDimensions(bias[indices], axis: -2)
        }
        return result
    }
}
