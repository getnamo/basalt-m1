import Foundation

extension TelemetryExport {
    public static func renderUMAOracle(_ oracle: UMAOracleReport) -> String {
        var lines: [String] = []
        appendUMAOracle(oracle, into: &lines)
        return lines.isEmpty ? "" : lines.joined(separator: "\n") + "\n"
    }

    static func appendUMAOracle(_ oracle: UMAOracleReport, into lines: inout [String]) {
        appendUMAOracleMetric("uma_oracle_mbu", "gauge", "Unified memory bandwidth utilization ratio.", [
            ("", oracle.mbu),
        ], into: &lines)
        appendUMAOracleMetric("uma_oracle_mfu", "gauge", "Model FLOPs utilization ratio against peak BF16/FP16 TFLOPS.", [
            ("", oracle.mfu),
        ], into: &lines)
        appendUMAOracleMetric("uma_oracle_achieved_bandwidth_gbps", "gauge", "Achieved unified memory bandwidth in GB/s.", [
            ("", oracle.achievedMemoryBandwidthGBps),
        ], into: &lines)
        appendUMAOracleMetric("uma_oracle_peak_bandwidth_gbps", "gauge", "Published peak unified memory bandwidth in GB/s.", [
            ("", oracle.peakMemoryBandwidthGBps),
        ], into: &lines)
        appendUMAOracleMetric("uma_oracle_achieved_tflops", "gauge", "Achieved compute throughput in TFLOPS.", [
            ("", oracle.achievedTFLOPS),
        ], into: &lines)
        appendUMAOracleMetric("uma_oracle_peak_bf16_tflops", "gauge", "Published peak BF16/FP16 compute throughput in TFLOPS.", [
            ("", oracle.peakBF16TFLOPS),
        ], into: &lines)
        appendUMAOracleMetric("uma_oracle_stall_ratio", "gauge", "Fraction of step wall time spent in ZeRO-2 or DDP communication stalls.", [
            ("", oracle.stallRatio),
        ], into: &lines)
        appendUMAOracleMetric("uma_oracle_tokens_per_second", "gauge", "Token throughput observed by the UMA oracle.", [
            ("", oracle.tokensPerSecond),
        ], into: &lines)
        appendUMAOracleCounters(oracle, into: &lines)
    }

    private static func appendUMAOracleCounters(_ oracle: UMAOracleReport, into lines: inout [String]) {
        appendUMAOracleMetric("uma_oracle_swap_alerts_total", "counter", "Total ZeroSwapWatchdog alerts triggered.", [
            ("", Double(oracle.swapAlertCount)),
        ], into: &lines)
        appendUMAOracleMetric("uma_oracle_swap_delta_pages_total", "counter", "Cumulative swap pages delta observed by ZeroSwapWatchdog.", [
            ("", Double(oracle.totalSwapDeltaPages)),
        ], into: &lines)
        appendUMAOracleMetric("uma_oracle_swap_delta_bytes_total", "counter", "Cumulative swap bytes delta observed by ZeroSwapWatchdog.", [
            ("", Double(oracle.totalSwapDeltaBytes)),
        ], into: &lines)
        appendUMAOracleMetric("uma_oracle_phys_footprint_bytes", "gauge", "Latest task physical memory footprint in bytes.", [
            ("", Double(oracle.physFootprintBytes)),
        ], into: &lines)
        appendUMAOracleMetric("uma_oracle_compressed_bytes", "gauge", "Latest task compressed memory in bytes.", [
            ("", Double(oracle.compressedBytes)),
        ], into: &lines)
        appendUMAOracleMetric("uma_oracle_invalid_timing_samples_total", "counter", "Samples rejected for non-positive or non-finite timing.", [
            ("", Double(oracle.invalidTimingSamples)),
        ], into: &lines)
        appendUMAOracleMetric("uma_oracle_timing_fair", "gauge", "Whether UMA oracle timing is fair and swap-free (1 fair, 0 unfair).", [
            ("", oracle.timingFair ? 1.0 : 0.0),
        ], into: &lines)
        appendUMAOracleMetric(
            "uma_oracle_remediation",
            "gauge",
            "Active ZeroSwapWatchdog remediation recommendation (1 active, 0 otherwise).",
            ZeroSwapRemediation.allCases.map { ("remediation=\"\($0.rawValue)\"", $0 == oracle.lastRemediation ? 1.0 : 0.0) },
            into: &lines
        )
    }

    private static func appendUMAOracleMetric(
        _ name: String,
        _ type: String,
        _ help: String,
        _ samples: [(labels: String, value: Double)],
        into lines: inout [String]
    ) {
        let finite = samples.filter { $0.value.isFinite }
        guard !finite.isEmpty else { return }
        lines += ["# TYPE basalt_\(name) \(type)", "# HELP basalt_\(name) \(help)"]
        lines += finite.map {
            "basalt_\(name)\($0.labels.isEmpty ? "" : "{\($0.labels)}") \(value($0.value))"
        }
    }
}
