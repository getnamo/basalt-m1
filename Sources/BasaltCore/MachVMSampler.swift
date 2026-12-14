import Darwin
import Foundation

public struct MachVMSnapshot: Sendable, Codable, Equatable {
    public var swapins: UInt64
    public var swapouts: UInt64
    public var compressorPageCount: UInt64
    public var pageSizeBytes: UInt64
    public var physFootprintBytes: UInt64
    public var compressedBytes: UInt64
    public var compressions: UInt64 = 0
    public var decompressions: UInt64 = 0
    public var internalBytes: UInt64 = 0

    public init(
        swapins: UInt64 = 0,
        swapouts: UInt64 = 0,
        compressorPageCount: UInt64 = 0,
        pageSizeBytes: UInt64 = 16_384,
        physFootprintBytes: UInt64 = 0,
        compressedBytes: UInt64 = 0
    ) {
        self.swapins = swapins
        self.swapouts = swapouts
        self.compressorPageCount = compressorPageCount
        self.pageSizeBytes = max(1, pageSizeBytes)
        self.physFootprintBytes = physFootprintBytes
        self.compressedBytes = compressedBytes
    }

    public func withActivity(compressions: UInt64 = 0, decompressions: UInt64 = 0, internalBytes: UInt64 = 0) -> MachVMSnapshot {
        var copy = self
        copy.compressions = compressions
        copy.decompressions = decompressions
        copy.internalBytes = internalBytes
        return copy
    }

    public var compressorBytes: UInt64 {
        let (total, overflow) = compressorPageCount.multipliedReportingOverflow(by: max(1, pageSizeBytes))
        return overflow ? UInt64.max : total
    }

    enum CodingKeys: String, CodingKey {
        case swapins, swapouts, compressions, decompressions
        case compressorPageCount = "compressor_page_count"
        case pageSizeBytes = "page_size_bytes"
        case physFootprintBytes = "phys_footprint_bytes"
        case compressedBytes = "compressed_bytes"
        case internalBytes = "internal_bytes"
    }
}

public enum MachVMSamplerError: Error, Sendable, Equatable {
    case hostStatisticsFailed(kernReturn: Int32)
    case taskInfoFailed(kernReturn: Int32)
}

public struct MachVMSampler: Sendable {
    public init() {}

    public func sample() -> MachVMSnapshot? {
        try? sampleChecked()
    }

    public func sampleResult() -> Result<MachVMSnapshot, MachVMSamplerError> {
        do {
            return .success(try sampleChecked())
        } catch {
            return .failure(error)
        }
    }

    public func sampleChecked() throws(MachVMSamplerError) -> MachVMSnapshot {
        let vmStats = try readHostVMStatistics()
        let taskVM = try readTaskVMInfo()
        let pageSize = UInt64(max(1, Int(getpagesize())))
        return MachVMSnapshot(
            swapins: vmStats.swapins,
            swapouts: vmStats.swapouts,
            compressorPageCount: UInt64(max(0, vmStats.compressor_page_count)),
            pageSizeBytes: pageSize,
            physFootprintBytes: taskVM.phys_footprint,
            compressedBytes: taskVM.compressed
        ).withActivity(
            compressions: vmStats.compressions,
            decompressions: vmStats.decompressions,
            internalBytes: taskVM.internal
        )
    }

    package static let requiredHostVMCount: mach_msg_type_number_t = {
        let wordSize = MemoryLayout<integer_t>.size
        let fieldEnd = [
            MemoryLayout<vm_statistics64>.offset(of: \.decompressions).map { $0 + MemoryLayout<UInt64>.size },
            MemoryLayout<vm_statistics64>.offset(of: \.compressions).map { $0 + MemoryLayout<UInt64>.size },
            MemoryLayout<vm_statistics64>.offset(of: \.swapins).map { $0 + MemoryLayout<UInt64>.size },
            MemoryLayout<vm_statistics64>.offset(of: \.swapouts).map { $0 + MemoryLayout<UInt64>.size },
            MemoryLayout<vm_statistics64>.offset(of: \.compressor_page_count).map { $0 + MemoryLayout<natural_t>.size },
        ].compactMap(\.self).max() ?? MemoryLayout<vm_statistics64>.size
        return mach_msg_type_number_t((fieldEnd + wordSize - 1) / wordSize)
    }()

    package static let requiredTaskVMInfoCount: mach_msg_type_number_t = {
        let wordSize = MemoryLayout<natural_t>.size
        let fieldEnd = [
            MemoryLayout<task_vm_info_data_t>.offset(of: \.`internal`).map { $0 + MemoryLayout<mach_vm_size_t>.size },
            MemoryLayout<task_vm_info_data_t>.offset(of: \.compressed).map { $0 + MemoryLayout<mach_vm_size_t>.size },
            MemoryLayout<task_vm_info_data_t>.offset(of: \.phys_footprint).map { $0 + MemoryLayout<mach_vm_size_t>.size },
        ].compactMap(\.self).max() ?? MemoryLayout<task_vm_info_data_t>.size
        return mach_msg_type_number_t((fieldEnd + wordSize - 1) / wordSize)
    }()

    private func readHostVMStatistics() throws(MachVMSamplerError) -> vm_statistics64 {
        let host = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, host) }
        return try Self.readHostVMStatistics { ptr, count in
            host_statistics64(host, HOST_VM_INFO64, ptr, &count)
        }
    }

    private func readTaskVMInfo() throws(MachVMSamplerError) -> task_vm_info_data_t {
        try Self.readTaskVMInfo { ptr, count in
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), ptr, &count)
        }
    }

    package static func readHostVMStatistics(
        using reader: (UnsafeMutablePointer<integer_t>, inout mach_msg_type_number_t) -> kern_return_t
    ) throws(MachVMSamplerError) -> vm_statistics64 {
        var stats = vm_statistics64()
        let maxCount = MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size
        var count = mach_msg_type_number_t(maxCount)
        let status = withUnsafeMutablePointer(to: &stats) {
            $0.withMemoryRebound(to: integer_t.self, capacity: maxCount) {
                reader($0, &count)
            }
        }
        guard status == KERN_SUCCESS else {
            throw .hostStatisticsFailed(kernReturn: status)
        }
        guard count >= requiredHostVMCount, count <= mach_msg_type_number_t(maxCount) else {
            throw .hostStatisticsFailed(kernReturn: KERN_FAILURE)
        }
        return stats
    }

    package static func readTaskVMInfo(
        using reader: (UnsafeMutablePointer<integer_t>, inout mach_msg_type_number_t) -> kern_return_t
    ) throws(MachVMSamplerError) -> task_vm_info_data_t {
        var info = task_vm_info_data_t()
        let maxCount = MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size
        var count = mach_msg_type_number_t(maxCount)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: maxCount) {
                reader($0, &count)
            }
        }
        guard status == KERN_SUCCESS else {
            throw .taskInfoFailed(kernReturn: status)
        }
        guard count >= requiredTaskVMInfoCount, count <= mach_msg_type_number_t(maxCount) else {
            throw .taskInfoFailed(kernReturn: KERN_FAILURE)
        }
        return info
    }
}
