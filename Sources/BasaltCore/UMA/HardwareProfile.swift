import Darwin
import Foundation
import Metal

public enum UMAPlatform: String, Sendable, Codable, Equatable, CaseIterable {
    case macOS = "macos"
    case iPadOS = "ipados"
    case iOS = "ios"

    public var defaultSafetyFactor: Double {
        switch self {
        case .macOS: 0.85
        case .iOS, .iPadOS: 0.75
        }
    }

    public static var current: UMAPlatform {
        #if os(iOS)
        return .iOS
        #else
        return .macOS
        #endif
    }
}

public struct UMAGPUInfo: Sendable, Codable, Equatable {
    public let chipModel: String
    public let gpuName: String
    public let gpuArchitecture: String?
    public let gpuCoreCount: Int?

    public init(
        chipModel: String,
        gpuName: String = "Apple GPU",
        gpuArchitecture: String? = nil,
        gpuCoreCount: Int? = nil
    ) {
        self.chipModel = chipModel
        self.gpuName = gpuName
        self.gpuArchitecture = gpuArchitecture
        self.gpuCoreCount = gpuCoreCount
    }
}

public struct UMAMemoryReading: Sendable, Codable, Equatable {
    public let physicalMemoryBytes: Int64
    public let recommendedWorkingSetBytes: Int64
    public let availableMemoryBytes: Int64
    public let vmSnapshot: MachVMSnapshot?

    public init(
        physicalMemoryBytes: Int64,
        recommendedWorkingSetBytes: Int64,
        availableMemoryBytes: Int64,
        vmSnapshot: MachVMSnapshot? = nil
    ) {
        self.physicalMemoryBytes = max(0, physicalMemoryBytes)
        self.recommendedWorkingSetBytes = max(0, recommendedWorkingSetBytes)
        self.availableMemoryBytes = max(0, availableMemoryBytes)
        self.vmSnapshot = vmSnapshot
    }
}

public struct PlatformMemorySnapshot: Sendable, Codable, Equatable {
    public let platform: UMAPlatform
    public let gpu: UMAGPUInfo
    public let memory: UMAMemoryReading

    public init(platform: UMAPlatform, gpu: UMAGPUInfo, memory: UMAMemoryReading) {
        self.platform = platform
        self.gpu = gpu
        self.memory = memory
    }
}

public protocol PlatformMemoryQuery: Sendable {
    func queryMemory() -> PlatformMemorySnapshot
}

public struct SystemPlatformMemoryQuery: PlatformMemoryQuery {
    private let vmSampler: MachVMSampler

    public init(vmSampler: MachVMSampler = MachVMSampler()) {
        self.vmSampler = vmSampler
    }

    public func queryMemory() -> PlatformMemorySnapshot {
        let physical = Int64(clamping: ProcessInfo.processInfo.physicalMemory)
        let device = MTLCreateSystemDefaultDevice()
        let workingSet = device.map { Int64(clamping: $0.recommendedMaxWorkingSetSize) } ?? 0
        let (available, vmSnapshot) = Self.sampleAvailableMemory(
            physicalMemoryBytes: physical,
            vmSampler: vmSampler
        )
        return PlatformMemorySnapshot(
            platform: UMAPlatform.current,
            gpu: UMAGPUInfo(
                chipModel: SystemProfiler.detectChipModel(),
                gpuName: device?.name ?? "Unknown",
                gpuArchitecture: device?.architecture.name,
                gpuCoreCount: AppleSiliconChip.gpuCoreCount()
            ),
            memory: UMAMemoryReading(
                physicalMemoryBytes: physical,
                recommendedWorkingSetBytes: workingSet,
                availableMemoryBytes: available,
                vmSnapshot: vmSnapshot
            )
        )
    }

    private static func sampleAvailableMemory(
        physicalMemoryBytes: Int64,
        vmSampler: MachVMSampler
    ) -> (availableBytes: Int64, vmSnapshot: MachVMSnapshot?) {
        let snapshot = vmSampler.sample()
        #if os(iOS)
        let rawAvailable = Int64(clamping: os_proc_available_memory())
        let clamped = physicalMemoryBytes > 0 ? min(physicalMemoryBytes, rawAvailable) : rawAvailable
        return (max(0, clamped), snapshot)
        #else
        let hostAvailable = ExpertArenaHost.availableMemoryIncludingPurgeable(totalRAM: physicalMemoryBytes)
        let clamped = physicalMemoryBytes > 0 ? min(physicalMemoryBytes, hostAvailable) : hostAvailable
        return (max(0, clamped), snapshot)
        #endif
    }
}

public struct HardwareProfile: Sendable, Equatable, Codable {
    public let platform: UMAPlatform
    public let gpu: UMAGPUInfo
    public let memory: UMAMemoryReading
    public let memoryBandwidthGBs: Double?
    public let safetyFactor: Double

    public init(
        platform: UMAPlatform,
        gpu: UMAGPUInfo,
        memory: UMAMemoryReading,
        safetyFactor: Double? = nil
    ) {
        self.platform = platform
        self.gpu = gpu
        self.memory = memory
        let normalizedChip = gpu.chipModel.replacingOccurrences(of: "_", with: " ")
        self.memoryBandwidthGBs = AppleSiliconChip(normalizedChip)?.memoryBandwidthGBs(gpuCores: gpu.gpuCoreCount)
        let chosenGamma = safetyFactor ?? platform.defaultSafetyFactor
        self.safetyFactor = chosenGamma.isFinite ? min(1.0, max(0.05, chosenGamma)) : platform.defaultSafetyFactor
    }

    public init(snapshot: PlatformMemorySnapshot, safetyFactor: Double? = nil) {
        self.init(
            platform: snapshot.platform,
            gpu: snapshot.gpu,
            memory: snapshot.memory,
            safetyFactor: safetyFactor
        )
    }

    public static func current(using query: some PlatformMemoryQuery = SystemPlatformMemoryQuery()) -> HardwareProfile {
        HardwareProfile(snapshot: query.queryMemory())
    }

    public var chipModel: String { gpu.chipModel }
    public var gpuName: String { gpu.gpuName }
    public var gpuArchitecture: String? { gpu.gpuArchitecture }
    public var gpuCoreCount: Int? { gpu.gpuCoreCount }
    public var physicalMemoryBytes: Int64 { memory.physicalMemoryBytes }
    public var recommendedWorkingSetBytes: Int64 { memory.recommendedWorkingSetBytes }
    public var availableMemoryBytes: Int64 { memory.availableMemoryBytes }
    public var vmSnapshot: MachVMSnapshot? { memory.vmSnapshot }

    public var chip: AppleSiliconChip? {
        AppleSiliconChip(gpu.chipModel.replacingOccurrences(of: "_", with: " "))
    }

    public var gammaBudgetBytes: Int64 {
        Int64(Double(max(0, memory.availableMemoryBytes)) * safetyFactor)
    }

    public var effectiveBudgetBytes: Int64 {
        guard memory.recommendedWorkingSetBytes > 0 else { return gammaBudgetBytes }
        return min(gammaBudgetBytes, memory.recommendedWorkingSetBytes)
    }

    public func withAvailableMemory(_ bytes: Int64) -> HardwareProfile {
        HardwareProfile(
            platform: platform,
            gpu: gpu,
            memory: UMAMemoryReading(
                physicalMemoryBytes: memory.physicalMemoryBytes,
                recommendedWorkingSetBytes: memory.recommendedWorkingSetBytes,
                availableMemoryBytes: bytes,
                vmSnapshot: memory.vmSnapshot
            ),
            safetyFactor: safetyFactor
        )
    }
}
