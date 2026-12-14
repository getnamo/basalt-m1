// MODULE: SystemProfiler
// OWNER: AI Assistant
// STATUS: IN_PROGRESS
// LAST_MODIFIED: 2025-04-28
// TODO: Add Metal GPU detection
// TODO: Add chip model detection (M1/M2/M3/M4/M5)

import Foundation
import Metal

/// System resource profiler for hardware detection and model recommendations
/// Used during onboarding to recommend optimal models based on available resources
public actor SystemProfiler {
    
    /// System resources detected from hardware
    public struct SystemResources: Codable, Sendable {
        public let totalRAM: Int64           // bytes
        public let availableRAM: Int64       // bytes  
        public let cpuCores: Int
        public let gpuName: String
        public let gpuMemory: Int64          // bytes
        public let diskSpace: Int64          // bytes available
        public let osVersion: String
        public let chipModel: String
        public var gpuArchitecture: String?
        public var gpuCores: Int?
        public var neuralAccelerators: Bool?

        /// Human-readable RAM in GB
        public var totalRAMGB: Int {
            Int(totalRAM / 1_073_741_824)
        }
        
        /// Human-readable GPU memory in GB
        public var gpuMemoryGB: Int {
            Int(gpuMemory / 1_073_741_824)
        }
        
        /// Human-readable disk space in GB
        public var diskSpaceGB: Int {
            Int(diskSpace / 1_073_741_824)
        }
    }
    
    /// Structured hardware report designed for automated agent diagnostics
    public struct HardwareDiagnosticReport: Codable, Sendable {
        public let chip: String
        public let totalRAMGB: Int
        public let availableRAMGB: Double
        public let availableRAMBytes: Int64
        public let totalRAMBytes: Int64
        public let gpu: String
        public let gpuMemoryGB: Int
        public let cpuCores: Int
        public let diskSpaceGB: Int
        public let diskSpaceBytes: Int64
        public let osVersion: String
        public let compatible: Bool
        public let gpuArchitecture: String?
        public let gpuCores: Int?
        public let neuralAccelerators: Bool?
    }
    
    /// Model recommendation based on hardware specs
    public struct ModelRecommendation: Sendable {
        public let modelId: String
        public let modelName: String
        public let estimatedRAM: Int      // MB
        public let estimatedTPS: Int      // tokens per second
        public let reason: String
    }
    
    public init() {}
    
    public func detectResources() async -> SystemResources {
        let device = MTLCreateSystemDefaultDevice()
        let architecture = device?.architecture.name
        return SystemResources(
            totalRAM: Int64(ProcessInfo.processInfo.physicalMemory),
            availableRAM: Self.availableSystemMemory(),
            cpuCores: ProcessInfo.processInfo.processorCount,
            gpuName: device?.name ?? "Unknown",
            gpuMemory: device.map { Int64($0.recommendedMaxWorkingSetSize) } ?? 0,
            diskSpace: getAvailableDiskSpace(),
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            chipModel: detectChipModel(),
            gpuArchitecture: architecture,
            gpuCores: AppleSiliconChip.gpuCoreCount(),
            neuralAccelerators: architecture.map {
                AppleSiliconChip.neuralAcceleratorsActive(architecture: $0, os: ProcessInfo.processInfo.operatingSystemVersion)
            }
        )
    }

    /// Generate a machine-readable hardware report for agents
    public func generateReport() async -> HardwareDiagnosticReport {
        let res = await detectResources()
        let availGB = Double(res.availableRAM) / 1_073_741_824.0
        // detectChipModel() yields an M-series name, "Apple Silicon…" or "Intel"; MLX needs Apple Silicon.
        let isCompatible = res.chipModel != "Intel"
        return HardwareDiagnosticReport(
            chip: res.chipModel,
            totalRAMGB: res.totalRAMGB,
            availableRAMGB: (availGB * 10).rounded() / 10,
            availableRAMBytes: res.availableRAM,
            totalRAMBytes: res.totalRAM,
            gpu: res.gpuName,
            gpuMemoryGB: res.gpuMemoryGB,
            cpuCores: res.cpuCores,
            diskSpaceGB: res.diskSpaceGB,
            diskSpaceBytes: res.diskSpace,
            osVersion: res.osVersion,
            compatible: isCompatible,
            gpuArchitecture: res.gpuArchitecture,
            gpuCores: res.gpuCores,
            neuralAccelerators: res.neuralAccelerators
        )
    }
    
    /// Recommend optimal model based on system resources
    public func recommendModel(resources: SystemResources) -> ModelRecommendation {
        let ramGB = Int(resources.totalRAM / 1_073_741_824)
        
        switch ramGB {
        case 0..<8:
            return ModelRecommendation(
                modelId: "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
                modelName: "Qwen 2.5 0.5B (4-bit)",
                estimatedRAM: 512,
                estimatedTPS: 120,
                reason: "Optimized for systems with <8GB RAM"
            )
            
        case 8..<16:
            return ModelRecommendation(
                modelId: "mlx-community/Qwen2.5-3B-Instruct-4bit",
                modelName: "Qwen 2.5 3B (4-bit)",
                estimatedRAM: 2300,
                estimatedTPS: 80,
                reason: "Good balance for 8-16GB RAM systems"
            )
            
        case 16..<32:
            return ModelRecommendation(
                modelId: "mlx-community/Qwen2.5-7B-Instruct-4bit",
                modelName: "Qwen 2.5 7B (4-bit)",
                estimatedRAM: 5800,
                estimatedTPS: 45,
                reason: "High quality for 16-32GB RAM systems"
            )
            
        case 32..<64:
            return ModelRecommendation(
                modelId: "mlx-community/Qwen2.5-14B-Instruct-4bit",
                modelName: "Qwen 2.5 14B (4-bit)",
                estimatedRAM: 9500,
                estimatedTPS: 25,
                reason: "Best quality for 32-64GB RAM systems"
            )
            
        default:
            return ModelRecommendation(
                modelId: "mlx-community/Qwen2.5-32B-Instruct-4bit",
                modelName: "Qwen 2.5 32B (4-bit)",
                estimatedRAM: 19000,
                estimatedTPS: 15,
                reason: "Maximum quality for high-end systems (64GB+ RAM)"
            )
        }
    }
    
    public func currentAvailableRAM() -> Int64 {
        Self.availableSystemMemory()
    }

    public static func availableSystemMemory() -> Int64 {
        let total = Int64(clamping: ProcessInfo.processInfo.physicalMemory)
        return ExpertArenaHost.availableMemoryIncludingPurgeable(totalRAM: total)
    }

    private func getAvailableDiskSpace() -> Int64 {
        let fileURL = URL(fileURLWithPath: NSHomeDirectory())
        
        do {
            let values = try fileURL.resourceValues(forKeys: [.volumeAvailableCapacityKey])
            return Int64(values.volumeAvailableCapacity ?? 0)
        } catch {
            return 0
        }
    }
    
    /// Detect Apple Silicon chip model (M1/M2/M3/M4/M5)
    public static func detectChipModel() -> String {
        var sysinfo = utsname()
        uname(&sysinfo)
        
        let machine = withUnsafePointer(to: &sysinfo.machine) {
            $0.withMemoryRebound(to: CChar.self, capacity: 1) {
                String(validatingCString: $0)
            }
        }
        
        guard let machineString = machine else {
            return "Unknown"
        }
        
        var size: size_t = 0
        sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)

        var cpuBrand = [CChar](repeating: 0, count: size)
        sysctlbyname("machdep.cpu.brand_string", &cpuBrand, &size, nil, 0)

        let brandString = String(validating: cpuBrand.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self) ?? "Unknown"

        if let range = brandString.range(of: #"M\d+( (Pro|Max|Ultra))?"#, options: .regularExpression),
           brandString.contains("Apple M") {
            return String(brandString[range])
        } else if machineString.contains("arm64") {
            return "Apple Silicon"
        } else {
            return "Intel"
        }
    }
    
    private func detectChipModel() -> String {
        Self.detectChipModel()
    }
}
