import ArgumentParser
import BasaltCore
import Foundation

extension BenchCommand {
    static func runUMAOracle(
        json: Bool,
        modelBytes: UInt64,
        tokens: Int,
        durationSeconds: Double
    ) async throws {
        guard durationSeconds.isFinite, durationSeconds > 0 else {
            throw ValidationError("--duration-seconds must be finite and > 0, got \(durationSeconds)")
        }
        guard tokens > 0 else {
            throw ValidationError("--tokens must be > 0, got \(tokens)")
        }
        let resources = await SystemProfiler().detectResources()
        let vmSnapshot = MachVMSampler().sample()
        let report = evaluateUMAOracle(
            chipModel: resources.chipModel,
            modelBytes: modelBytes,
            tokens: tokens,
            durationSeconds: durationSeconds,
            vmSnapshot: vmSnapshot
        )
        if json {
            print(try formatUMAOracleJSON(report))
        } else {
            print(formatUMAOracleSummary(report))
        }
    }

    static func evaluateUMAOracle(
        chipModel: String,
        modelBytes: UInt64,
        tokens: Int,
        durationSeconds: Double,
        vmSnapshot: MachVMSnapshot? = nil
    ) -> UMAOracleReport {
        var reducer = UMAOracleReducer(chipModel: chipModel)
        let (product, overflow) = modelBytes.multipliedReportingOverflow(by: UInt64(max(0, tokens)))
        let bytesMoved = overflow ? UInt64.max : product
        let estimatedFlops = 2.0 * Double(bytesMoved)
        var sample = UMAOracleSample(
            bytesMoved: bytesMoved,
            flops: estimatedFlops,
            durationSeconds: durationSeconds,
            stallSeconds: 0,
            tokens: tokens
        )
        sample = sample.withVM(vmSnapshot, at: 0)
        _ = reducer.record(sample)
        return reducer.report()
    }

    static func formatUMAOracleJSON(_ report: UMAOracleReport) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf",
            negativeInfinity: "-inf",
            nan: "nan"
        )
        let data = try encoder.encode(report)
        return String(decoding: data, as: UTF8.self)
    }

    static func formatUMAOracleSummary(_ report: UMAOracleReport) -> String {
        let mbuPct = String(format: "%.1f%%", report.mbu * 100)
        let mfuPct = String(format: "%.1f%%", report.mfu * 100)
        let bw = String(format: "%.2f / %.2f GB/s", report.achievedMemoryBandwidthGBps, report.peakMemoryBandwidthGBps)
        let tf = String(format: "%.2f / %.2f TFLOPS", report.achievedTFLOPS, report.peakBF16TFLOPS)
        let tps = String(format: "%.1f tok/s", report.tokensPerSecond)
        let fair = report.timingFair ? "fair" : "unfair"
        let remediation = report.lastRemediation?.rawValue ?? "none"
        return [
            "UMA Hardware Oracle (\(report.chipModel)):",
            "  Bandwidth:   \(bw) (MBU \(mbuPct))",
            "  Compute:     \(tf) (MFU \(mfuPct))",
            "  Throughput:  \(tps)",
            "  Swap delta:  \(report.totalSwapDeltaBytes) bytes (\(report.totalSwapDeltaPages) pages)",
            "  Timing:      \(fair) (remediation: \(remediation))",
        ].joined(separator: "\n")
    }
}
