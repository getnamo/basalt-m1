import BasaltCore
import Darwin
import Foundation
import MLX

struct PackFieldTarget: Sendable {
    let field: FixedRecordFieldDescriptor
    let module: Int
    let bufferIndex: Int
}

final class ContiguousExpertPack {
    let url: URL
    let handle: FileHandle
    let header: FixedRecordExpertPackHeader
    let targetsByGroup: [Int: [PackFieldTarget]]

    init?(directory: URL, groups: [LayerState], layouts: [ExpertLayout]) {
        let candidate = Self.locatePackFile(in: directory)
        guard let url = candidate,
              let size = (try? FileManager.default.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)[.size] as? Int64),
              let handle = try? FileHandle(forReadingFrom: url) else {
            return nil
        }
        _ = Darwin.fcntl(handle.fileDescriptor, F_NOCACHE, 1)
        let prefixLen = min(Int(size), 65_536)
        guard prefixLen >= FixedRecordExpertPackHeader.fixedPrefixBytes,
              let headData = try? handle.read(upToCount: prefixLen),
              let header = try? FixedRecordExpertPackHeader.decodeHeader(from: headData, fileSize: size),
              header.layerCount == groups.count else {
            try? handle.close()
            return nil
        }
        var mapped: [Int: [PackFieldTarget]] = [:]
        for (layerIdx, group) in groups.enumerated() {
            guard layouts[group.entry].numExperts == header.expertsPerLayer else {
                try? handle.close()
                return nil
            }
            let items = ExpertPackWriter.fieldMapping(for: group, layouts: layouts)
            var targets: [PackFieldTarget] = []
            for item in items {
                guard let desc = header.field(for: item.kind),
                      let bufIdx = Self.bufferIndex(for: item.kind, layout: layouts[item.module]),
                      desc.byteCount == item.tensor.expertBytes else {
                    try? handle.close()
                    return nil
                }
                targets.append(PackFieldTarget(field: desc, module: item.module, bufferIndex: bufIdx))
            }
            mapped[layerIdx] = targets
        }
        self.url = url
        self.handle = handle
        self.header = header
        self.targetsByGroup = mapped
    }

    private static func locatePackFile(in directory: URL) -> URL? {
        let preferred = directory.appending(component: ExpertPackWriter.defaultFilename)
        if FileManager.default.fileExists(atPath: preferred.path) { return preferred }
        let items = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        return items.filter { $0.pathExtension == "experts" }.sorted { $0.lastPathComponent < $1.lastPathComponent }.first
    }

    private static func bufferIndex(for kind: FixedRecordFieldDescriptor.Kind, layout: ExpertLayout) -> Int? {
        switch kind {
        case .gateWeight, .upWeight, .downWeight:
            return 0
        case .gateScales, .upScales, .downScales:
            return layout.scales != nil ? 1 : nil
        case .gateBiases, .upBiases, .downBiases:
            guard layout.biases != nil else { return nil }
            return layout.scales != nil ? 2 : 1
        }
    }
}

final class PackPrefetchFlight {
    let group: Int
    let payloadBytes: Int
    let experts: [Int]
    let slotsByModule: [Int: [Int]]
    private let buffer: UnsafeMutableRawPointer
    private var inFlight: ExpertReader.InFlight?
    private let targets: [PackFieldTarget]
    private let validRecords: [Bool]

    init(
        pack: ContiguousExpertPack,
        group: Int,
        experts: [Int],
        slotsByModule: [Int: [Int]],
        targets: [PackFieldTarget]
    ) {
        self.group = group
        self.payloadBytes = pack.header.payloadBytesPerRecord
        self.experts = experts
        self.slotsByModule = slotsByModule
        self.targets = targets
        let total = max(1, experts.count * payloadBytes)
        let aligned = SlotBuffer.padded(total)
        let ptr = UnsafeMutableRawPointer.allocate(byteCount: aligned, alignment: SlotBuffer.page)
        self.buffer = ptr
        var reqs: [ExpertReader.Request] = []
        reqs.reserveCapacity(experts.count)
        var valid = [Bool](repeating: false, count: experts.count)
        let fd = pack.handle.fileDescriptor
        for (idx, expert) in experts.enumerated() {
            let needsSlot = targets.contains { target in
                guard let slotList = slotsByModule[target.module], idx < slotList.count else { return false }
                return slotList[idx] >= 0
            }
            guard needsSlot, let range = pack.header.payloadRange(layer: group, expert: expert) else { continue }
            valid[idx] = true
            reqs.append(ExpertReader.Request(
                descriptor: fd,
                offset: range.lowerBound,
                destination: ptr + idx * payloadBytes,
                count: payloadBytes
            ))
        }
        self.validRecords = valid
        self.inFlight = reqs.isEmpty ? nil : ExpertReader.InFlight(reqs)
    }

    func finish(into modules: inout UniqueArray<ModuleSlots>, layouts: [ExpertLayout]) -> ByteCount {
        guard let active = inFlight.take() else { return .zero }
        active.finish()
        var copied: Int64 = 0
        for (idx, expert) in experts.enumerated() {
            guard validRecords[idx] else { continue }
            let recordBase = buffer + idx * payloadBytes
            for target in targets {
                guard let slotList = slotsByModule[target.module],
                      idx < slotList.count else { continue }
                let slot = slotList[idx]
                guard slot >= 0 else { continue }
                let src = UnsafeRawPointer(recordBase + target.field.byteOffset)
                modules[target.module].copyFromPack(
                    bufferIndex: target.bufferIndex,
                    slot: slot,
                    expert: expert,
                    source: src,
                    byteCount: target.field.byteCount
                )
                copied += Int64(target.field.byteCount)
            }
        }
        return ByteCount(copied)
    }

    deinit {
        inFlight.take()?.finish()
        buffer.deallocate()
    }
}

extension ModuleSlots {
    mutating func wireSlots(budgetBytes: Int) -> Int {
        var remaining = max(0, budgetBytes)
        var lockedTotal = 0
        for index in 0 ..< buffers.count {
            guard remaining > 0 else { break }
            let locked = buffers[index].lockMemory(bytes: remaining)
            lockedTotal += locked
            remaining -= locked
        }
        return lockedTotal
    }

    mutating func copyFromPack(
        bufferIndex: Int,
        slot: Int,
        expert: Int,
        source: UnsafeRawPointer,
        byteCount: Int
    ) {
        guard slot >= 0 else { return }
        if let expertGlobalScales, slot < slotGlobalScales.count {
            slotGlobalScales[slot] = expertGlobalScales[expert]
        }
        guard bufferIndex < buffers.count else { return }
        buffers[bufferIndex].destination(slot: slot).copyMemory(from: source, byteCount: byteCount)
    }
}

extension ExpertStore {
    func attachExpertPack(in directory: URL) -> Bool {
        guard let pack = ContiguousExpertPack(directory: directory, groups: groups, layouts: layouts) else {
            return false
        }
        packSource = pack
        return true
    }

    func applyWiredArenaIfEligible(host: ExpertArenaHost, wireArena: Bool) {
        guard wireArena, host.totalRAMBytes >= ExpertArenaPlanner.tier64GB,
              let perSlot = groupSlotBytes(), perSlot > .zero else {
            wiredBytes = .zero
            return
        }
        let nonArena = budgetPlan?.footprint.fixedFootprintBytes ?? .zero
        let rlimit = Self.currentMemlockLimit()
        let arena = WiredArenaPlan.Arena(
            arenaBytes: slotBytes,
            nonArenaBytes: nonArena,
            bytesPerExpertSlot: perSlot
        )
        let planHost = WiredArenaPlan.Host(arenaHost: host, rlimitMemlockBytes: rlimit)
        guard let plan = try? WiredArenaPlan.evaluateWiring(host: planHost, arena: arena),
              plan.status == .enabled || plan.status == .capped,
              plan.wiredBytes > .zero else {
            wiredBytes = .zero
            return
        }
        var remaining = Int(min(Int64(Int.max), plan.wiredBytes.rawValue))
        var totalLocked = 0
        for index in 0 ..< modules.count {
            guard remaining > 0 else { break }
            let locked = modules[index].wireSlots(budgetBytes: remaining)
            totalLocked += locked
            remaining -= locked
        }
        wiredBytes = ByteCount(Int64(totalLocked))
    }

    private func groupSlotBytes() -> ByteCount? {
        let perExpert = layouts.reduce(ByteCount.zero) { $0 + $1.expertBytes }
        return perExpert > .zero ? perExpert : nil
    }

    private static func currentMemlockLimit() -> ByteCount? {
        var lim = rlimit()
        guard Darwin.getrlimit(RLIMIT_MEMLOCK, &lim) == 0 else { return nil }
        if lim.rlim_cur == rlim_t.max { return nil }
        return ByteCount(Int64(min(lim.rlim_cur, UInt64(Int64.max))))
    }

    func loadDemandFromPack(group: Int, loadsByModule: [(module: Int, loads: [ExpertSlotTable.Load])]) -> Bool {
        guard let pack = packSource, let targets = pack.targetsByGroup[group] else { return false }
        var orderedExperts: [Int] = []
        var seen: Set<Int> = []
        var slotMap: [Int: [Int: Int]] = [:]
        for entry in loadsByModule {
            for load in entry.loads {
                if seen.insert(load.expert).inserted { orderedExperts.append(load.expert) }
                slotMap[entry.module, default: [:]][load.expert] = load.slot
            }
        }
        guard !orderedExperts.isEmpty else { return true }
        var perModuleSlots: [Int: [Int]] = [:]
        for entry in loadsByModule {
            perModuleSlots[entry.module] = orderedExperts.map { slotMap[entry.module]?[$0] ?? -1 }
        }
        let flight = PackPrefetchFlight(
            pack: pack,
            group: group,
            experts: orderedExperts,
            slotsByModule: perModuleSlots,
            targets: targets
        )
        issuedPackRequests += orderedExperts.count
        stats.bytesRead += flight.finish(into: &modules, layouts: layouts)
        return true
    }

    func startPackPrefetch(group: Int, experts: [Int], aheadByModule: [(module: Int, loads: [ExpertSlotTable.Load])]) -> Bool {
        guard let pack = packSource, let targets = pack.targetsByGroup[group] else { return false }
        var slotMap: [Int: [Int: Int]] = [:]
        var uniqueExperts: [Int] = []
        var seen: Set<Int> = []
        for entry in aheadByModule {
            for load in entry.loads {
                if seen.insert(load.expert).inserted { uniqueExperts.append(load.expert) }
                slotMap[entry.module, default: [:]][load.expert] = load.slot
            }
        }
        guard !uniqueExperts.isEmpty else { return true }
        var perModuleSlots: [Int: [Int]] = [:]
        for entry in aheadByModule {
            perModuleSlots[entry.module] = uniqueExperts.map { slotMap[entry.module]?[$0] ?? -1 }
        }
        issuedPackRequests += uniqueExperts.count
        groups[group].packFlight = PackPrefetchFlight(
            pack: pack,
            group: group,
            experts: uniqueExperts,
            slotsByModule: perModuleSlots,
            targets: targets
        )
        return true
    }
}
