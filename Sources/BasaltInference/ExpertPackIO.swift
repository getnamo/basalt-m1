import BasaltCore
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum ExpertPackWriteOutcome: Sendable, Equatable {
    case written(url: URL, bytes: Int64, layers: Int, expertsPerLayer: Int)
    case skippedHighRAM(ramBytes: ByteCount)
    case skippedInsufficientDisk(requiredBytes: Int64, availableBytes: Int64)
    case skippedNoExperts
}

public enum ExpertPackWriter {
    public static let defaultFilename = "model.experts"
    public static let defaultAlignment = 16_384
    public static let minimumFreeDiskMarginBytes: Int64 = 10_000_000_000

    public static func write(
        from directory: URL,
        to destinationURL: URL? = nil,
        totalRAMBytes: ByteCount = ExpertArenaHost.current().totalRAMBytes,
        freeDiskMarginBytes: Int64 = minimumFreeDiskMarginBytes,
        skipAt96GBPlus: Bool = true
    ) async throws -> ExpertPackWriteOutcome {
        if skipAt96GBPlus, totalRAMBytes >= ExpertArenaPlanner.tier96GB {
            return .skippedHighRAM(ramBytes: totalRAMBytes)
        }
        let configuration = try Data(contentsOf: directory.appending(component: "config.json"))
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configuration)
        var model: (any LanguageModel)?
        for family in ExpertStreamingLoader.families where await family.types.contains(base.modelType) {
            model = try? await family.types.createModel(configuration: configuration, modelType: base.modelType)
            if model != nil { break }
        }
        guard let model else {
            throw BasaltError.inferenceError("expert pack: no model factory knows model_type \(base.modelType)")
        }
        let shards = try ExpertStreamingLoader.shardURLs(in: directory).map { try SafetensorsShard(url: $0) }
        let plan = try ExpertPlan(model: model, shards: shards, quantization: base.perLayerQuantization)
        let groups = LayerState.partition(plan.layouts).groups
        guard !groups.isEmpty else { return .skippedNoExperts }
        return try writeFromPlan(
            plan: plan,
            groups: groups,
            shards: shards,
            to: destinationURL ?? directory.appending(component: defaultFilename),
            freeDiskMarginBytes: freeDiskMarginBytes
        )
    }

    static func writeFromPlan(
        plan: ExpertPlan,
        groups: [LayerState],
        shards: [SafetensorsShard],
        to outputURL: URL,
        freeDiskMarginBytes: Int64
    ) throws -> ExpertPackWriteOutcome {
        let layouts = plan.layouts
        let expertsPerLayer = layouts[groups[0].entry].numExperts
        guard expertsPerLayer > 0,
              let header = try buildHeader(groups: groups, layouts: layouts, expertsPerLayer: expertsPerLayer),
              let expectedBytes = header.expectedFileBytes else {
            return .skippedNoExperts
        }
        let parentDir = outputURL.deletingLastPathComponent()
        let available = availableCapacity(at: parentDir)
        let (required, ov) = expectedBytes.addingReportingOverflow(freeDiskMarginBytes)
        let needed = ov ? Int64.max : required
        if available < needed {
            return .skippedInsufficientDisk(requiredBytes: needed, availableBytes: available)
        }
        var fds = UniqueArray<OwnedFileDescriptor>()
        fds.reserveCapacity(shards.count)
        for shard in shards {
            fds.append(try OwnedFileDescriptor(opening: shard.url, noCache: false))
        }
        defer {
            while !fds.isEmpty {
                fds.removeLast().close()
            }
        }
        try writePackFile(
            to: outputURL,
            header: header,
            groups: groups,
            layouts: layouts,
            fds: &fds
        )
        return .written(url: outputURL, bytes: expectedBytes, layers: groups.count, expertsPerLayer: expertsPerLayer)
    }

    private static func availableCapacity(at url: URL) -> Int64 {
        (try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
            .volumeAvailableCapacityForImportantUsage ?? .max
    }

    private static func buildHeader(
        groups: [LayerState],
        layouts: [ExpertLayout],
        expertsPerLayer: Int
    ) throws -> FixedRecordExpertPackHeader? {
        let firstDescriptors = fieldMapping(for: groups[0], layouts: layouts)
        guard !firstDescriptors.isEmpty,
              uniformFieldDescriptors(firstDescriptors, across: groups, layouts: layouts, expertsPerLayer: expertsPerLayer) else {
            return nil
        }
        var offset = 0
        let fields = firstDescriptors.map { entry -> FixedRecordFieldDescriptor in
            defer { offset += entry.tensor.expertBytes }
            return FixedRecordFieldDescriptor(kind: entry.kind, byteOffset: offset, byteCount: entry.tensor.expertBytes)
        }
        guard let layout = FixedRecordExpertPackHeader.RecordLayout.aligned(fields: fields, alignment: defaultAlignment) else {
            return nil
        }
        let q = layouts[groups[0].entry].quantization
        let bits = q?.bits ?? max(1, (layouts[groups[0].entry].weight.dtype.size) * 8)
        return FixedRecordExpertPackHeader(
            geometry: .init(layerCount: groups.count, expertsPerLayer: expertsPerLayer),
            layout: layout,
            quantization: .init(bits: bits, groupSize: q?.groupSize ?? 32)
        )
    }

    private static func uniformFieldDescriptors(
        _ baseline: [(kind: FixedRecordFieldDescriptor.Kind, module: Int, tensor: ExpertTensor)],
        across groups: [LayerState],
        layouts: [ExpertLayout],
        expertsPerLayer: Int
    ) -> Bool {
        for group in groups {
            guard layouts[group.entry].numExperts == expertsPerLayer else { return false }
            let mapped = fieldMapping(for: group, layouts: layouts)
            guard mapped.map(\.kind) == baseline.map(\.kind),
                  zip(mapped, baseline).allSatisfy({ $0.0.tensor.expertBytes == $0.1.tensor.expertBytes }) else {
                return false
            }
        }
        return true
    }

    static func fieldMapping(
        for group: LayerState,
        layouts: [ExpertLayout]
    ) -> [(kind: FixedRecordFieldDescriptor.Kind, module: Int, tensor: ExpertTensor)] {
        var entries: [(kind: FixedRecordFieldDescriptor.Kind, module: Int, tensor: ExpertTensor)] = []
        let orderedSuffixes: [(String, FixedRecordFieldDescriptor.Kind, FixedRecordFieldDescriptor.Kind, FixedRecordFieldDescriptor.Kind)] = [
            (".gate_proj", .gateWeight, .gateScales, .gateBiases),
            (".gate_up_proj", .gateWeight, .gateScales, .gateBiases),
            (".up_proj", .upWeight, .upScales, .upBiases),
            (".down_proj", .downWeight, .downScales, .downBiases),
        ]
        for (suffix, wKind, sKind, bKind) in orderedSuffixes {
            guard let modIdx = group.modules.first(where: { layouts[$0].path.hasSuffix(suffix) }) else { continue }
            let lay = layouts[modIdx]
            entries.append((wKind, modIdx, lay.weight))
            if let s = lay.scales { entries.append((sKind, modIdx, s)) }
            if let b = lay.biases { entries.append((bKind, modIdx, b)) }
        }
        return entries
    }

    private static func writePackFile(
        to outputURL: URL,
        header: FixedRecordExpertPackHeader,
        groups: [LayerState],
        layouts: [ExpertLayout],
        fds: inout UniqueArray<OwnedFileDescriptor>
    ) throws {
        FileManager.default.createFile(atPath: outputURL.path, contents: nil)
        let outHandle = try FileHandle(forWritingTo: outputURL)
        defer { try? outHandle.close() }
        let headerData = header.encodeHeader()
        try outHandle.write(contentsOf: headerData)
        var recordScratch = [UInt8](repeating: 0, count: header.recordStrideBytes)
        let expertsPerLayer = header.expertsPerLayer
        for (layerIdx, group) in groups.enumerated() {
            let mapping = fieldMapping(for: group, layouts: layouts)
            for expert in 0 ..< expertsPerLayer {
                recordScratch.withUnsafeMutableBytes { buf in
                    guard let base = buf.baseAddress else { return }
                    memset(base, 0, header.recordStrideBytes)
                    for (fieldIdx, item) in mapping.enumerated() {
                        let desc = header.fields[fieldIdx]
                        let loc = item.tensor.location(expert: expert)
                        let dst = UnsafeMutableRawBufferPointer(start: base + desc.byteOffset, count: desc.byteCount)
                        let read = ExpertReader.pread(fds[loc.file].descriptor, into: dst, at: loc.offset)
                        precondition(read == desc.byteCount, "expert pack: short read \(read) of \(desc.byteCount)")
                    }
                }
                try outHandle.write(contentsOf: recordScratch)
            }
            if (layerIdx + 1).isMultiple(of: 8) {
                try? outHandle.synchronize()
            }
        }
    }
}
