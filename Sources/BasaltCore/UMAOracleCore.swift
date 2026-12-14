import Foundation

extension AppleSiliconChip {
    static let publishedPeakFP16TFLOPS: [Int: [Tier: Double]] = [
        1: [.base: 5.2, .pro: 10.6, .max: 20.8, .ultra: 41.6],
        2: [.base: 7.1, .pro: 13.6, .max: 27.2, .ultra: 54.4],
        3: [.base: 8.2, .pro: 14.2, .max: 28.4, .ultra: 56.8],
        4: [.base: 9.2, .pro: 18.4, .max: 36.8, .ultra: 73.6],
        5: [.base: 11.0, .pro: 22.0, .max: 44.0, .ultra: 88.0],
        6: [.base: 13.0],
    ]

    static let nominalGPUCores: [Int: [Tier: Int]] = [
        1: [.base: 8, .pro: 16, .max: 32, .ultra: 64],
        2: [.base: 10, .pro: 19, .max: 38, .ultra: 76],
        3: [.base: 10, .pro: 18, .max: 40, .ultra: 80],
        4: [.base: 10, .pro: 20, .max: 40, .ultra: 80],
        5: [.base: 10, .pro: 20, .max: 40, .ultra: 80],
        6: [.base: 10],
    ]

    public static let fallbackPeakBF16TFLOPS: Double = 10.0

    public func peakBF16TFLOPS(gpuCores: Int? = nil, neuralAccelerators: Bool? = nil) -> Double? {
        guard let row = Self.publishedPeakFP16TFLOPS[generation],
              let base = row[tier] ?? row[.base] else { return nil }
        var scaled = base
        if let gpuCores, gpuCores > 0,
           let nominal = Self.nominalGPUCores[generation]?[tier], nominal > 0 {
            scaled = base * (Double(gpuCores) / Double(nominal))
        }
        let accelerated = neuralAccelerators ?? hasNeuralAccelerators
        if accelerated {
            scaled *= FitScorer.neuralAcceleratorPrefillFactor
        }
        return scaled.isFinite && scaled > 0 ? scaled : nil
    }

    public static func peakBF16TFLOPS(
        for chipModel: String,
        gpuCores: Int? = nil,
        neuralAccelerators: Bool? = nil
    ) -> Double {
        let normalized = chipModel.replacingOccurrences(of: "_", with: " ")
        return AppleSiliconChip(normalized)?
            .peakBF16TFLOPS(gpuCores: gpuCores, neuralAccelerators: neuralAccelerators)
            ?? fallbackPeakBF16TFLOPS
    }
}

public enum ZeroSwapRemediation: String, Sendable, Codable, Equatable, CaseIterable {
    case halveMicroBatch = "halve_micro_batch"
    case doubleGradAccum = "double_grad_accum"
    case abortUnfairTiming = "abort_unfair_timing"
}

public struct ZeroSwapVMDeltas: Sendable, Codable, Equatable {
    public var swapDeltaPages: UInt64
    public var swapDeltaBytes: UInt64
    public var compressedDeltaBytes: UInt64
    public var physFootprintBytes: UInt64
    public var compressedBytes: UInt64

    public init(
        swapDeltaPages: UInt64 = 0,
        swapDeltaBytes: UInt64 = 0,
        compressedDeltaBytes: UInt64 = 0,
        physFootprintBytes: UInt64 = 0,
        compressedBytes: UInt64 = 0
    ) {
        self.swapDeltaPages = swapDeltaPages
        self.swapDeltaBytes = swapDeltaBytes
        self.compressedDeltaBytes = compressedDeltaBytes
        self.physFootprintBytes = physFootprintBytes
        self.compressedBytes = compressedBytes
    }

    enum CodingKeys: String, CodingKey {
        case swapDeltaPages = "swap_delta_pages"
        case swapDeltaBytes = "swap_delta_bytes"
        case compressedDeltaBytes = "compressed_delta_bytes"
        case physFootprintBytes = "phys_footprint_bytes"
        case compressedBytes = "compressed_bytes"
    }
}

public struct ZeroSwapAlert: Sendable, Codable, Equatable {
    public var triggered: Bool
    public var isBaseline: Bool
    public var deltas: ZeroSwapVMDeltas
    public var dtSeconds: Double
    public var remediation: ZeroSwapRemediation?
    public var reason: String

    public init(
        triggered: Bool,
        isBaseline: Bool,
        deltas: ZeroSwapVMDeltas = ZeroSwapVMDeltas(),
        dtSeconds: Double = 0,
        remediation: ZeroSwapRemediation? = nil,
        reason: String = "ok"
    ) {
        self.triggered = triggered
        self.isBaseline = isBaseline
        self.deltas = deltas
        self.dtSeconds = dtSeconds.isFinite && dtSeconds >= 0 ? dtSeconds : 0
        self.remediation = remediation
        self.reason = reason
    }

    public var swapDeltaPages: UInt64 { deltas.swapDeltaPages }
    public var swapDeltaBytes: UInt64 { deltas.swapDeltaBytes }
    public var compressedDeltaBytes: UInt64 { deltas.compressedDeltaBytes }
    public var physFootprintBytes: UInt64 { deltas.physFootprintBytes }
    public var compressedBytes: UInt64 { deltas.compressedBytes }

    enum CodingKeys: String, CodingKey {
        case triggered, deltas, remediation, reason
        case isBaseline = "is_baseline"
        case dtSeconds = "dt_seconds"
    }
}

public struct ZeroSwapWatchdog: Sendable, Codable, Equatable {
    public let warnSwapBytes: UInt64
    public let escalateSwapBytes: UInt64
    public let abortSwapBytes: UInt64
    public let maxCompressedSurgeBytes: UInt64

    public private(set) var baseline: MachVMSnapshot?
    public private(set) var previous: MachVMSnapshot?
    public private(set) var lastTimestampSeconds: Double?
    public private(set) var sampleCount: Int = 0
    public private(set) var consecutiveSwapAlerts: Int = 0
    public private(set) var totalSwapDeltaPages: UInt64 = 0
    public private(set) var totalSwapDeltaBytes: UInt64 = 0
    public private(set) var hasAborted = false
    public private(set) var lastAlert: ZeroSwapAlert?

    public init(
        warnSwapBytes: UInt64 = 1,
        escalateSwapBytes: UInt64 = 64 * 1024 * 1024,
        abortSwapBytes: UInt64 = 256 * 1024 * 1024,
        maxCompressedSurgeBytes: UInt64 = 512 * 1024 * 1024
    ) {
        let safeWarn = max(1, warnSwapBytes)
        let safeEscalate = max(safeWarn, escalateSwapBytes)
        let safeAbort = max(safeEscalate, abortSwapBytes)
        self.warnSwapBytes = safeWarn
        self.escalateSwapBytes = safeEscalate
        self.abortSwapBytes = safeAbort
        self.maxCompressedSurgeBytes = maxCompressedSurgeBytes
    }

    public mutating func reset() {
        (baseline, previous, lastTimestampSeconds) = (nil, nil, nil)
        (sampleCount, consecutiveSwapAlerts, totalSwapDeltaPages, totalSwapDeltaBytes) = (0, 0, 0, 0)
        hasAborted = false
        lastAlert = nil
    }

    public mutating func observe(_ snapshot: MachVMSnapshot, atTimestampSeconds timestamp: Double) -> ZeroSwapAlert {
        guard timestamp.isFinite else {
            return recordFailure(snapshot: snapshot, isBaseline: baseline == nil, dt: 0, reason: "non_finite_timestamp")
        }
        guard let prev = previous, let prevTimestamp = lastTimestampSeconds else {
            (baseline, previous, lastTimestampSeconds, sampleCount) = (snapshot, snapshot, timestamp, 1)
            let deltas = ZeroSwapVMDeltas(physFootprintBytes: snapshot.physFootprintBytes, compressedBytes: snapshot.compressedBytes)
            let alert = ZeroSwapAlert(
                triggered: hasAborted,
                isBaseline: true,
                deltas: deltas,
                dtSeconds: 0,
                remediation: hasAborted ? .abortUnfairTiming : nil,
                reason: hasAborted ? "abort_latched" : "baseline"
            )
            lastAlert = alert
            return alert
        }
        let dt = timestamp - prevTimestamp
        guard dt.isFinite, dt > 0 else {
            return recordFailure(snapshot: snapshot, isBaseline: false, dt: 0, reason: "non_positive_dt")
        }
        return evaluateDelta(snapshot: snapshot, prev: prev, timestamp: timestamp, dt: dt)
    }

    private mutating func recordFailure(
        snapshot: MachVMSnapshot, isBaseline: Bool, dt: Double, reason: String
    ) -> ZeroSwapAlert {
        hasAborted = true
        consecutiveSwapAlerts += 1
        let deltas = ZeroSwapVMDeltas(physFootprintBytes: snapshot.physFootprintBytes, compressedBytes: snapshot.compressedBytes)
        let alert = ZeroSwapAlert(
            triggered: true, isBaseline: isBaseline, deltas: deltas,
            dtSeconds: dt, remediation: .abortUnfairTiming, reason: reason)
        lastAlert = alert
        return alert
    }

    private mutating func evaluateDelta(
        snapshot: MachVMSnapshot, prev: MachVMSnapshot, timestamp: Double, dt: Double
    ) -> ZeroSwapAlert {
        let outDelta = snapshot.swapouts >= prev.swapouts ? snapshot.swapouts - prev.swapouts : 0
        let inDelta = snapshot.swapins >= prev.swapins ? snapshot.swapins - prev.swapins : 0
        let swapPages = Self.saturatingAdd(outDelta, inDelta)
        let swapBytes = Self.saturatingMul(swapPages, max(1, snapshot.pageSizeBytes))
        let compressedDelta = snapshot.compressedBytes >= prev.compressedBytes ? snapshot.compressedBytes - prev.compressedBytes : 0
        (previous, lastTimestampSeconds) = (snapshot, timestamp)
        sampleCount += 1
        totalSwapDeltaPages = Self.saturatingAdd(totalSwapDeltaPages, swapPages)
        totalSwapDeltaBytes = Self.saturatingAdd(totalSwapDeltaBytes, swapBytes)
        let deltas = ZeroSwapVMDeltas(
            swapDeltaPages: swapPages, swapDeltaBytes: swapBytes, compressedDeltaBytes: compressedDelta,
            physFootprintBytes: snapshot.physFootprintBytes, compressedBytes: snapshot.compressedBytes)
        let (remediation, reason) = classifyRemediation(swapBytes: swapBytes, compressedDelta: compressedDelta)
        let alert = ZeroSwapAlert(
            triggered: remediation != nil, isBaseline: false, deltas: deltas,
            dtSeconds: dt, remediation: remediation, reason: reason)
        lastAlert = alert
        return alert
    }

    private mutating func classifyRemediation(
        swapBytes: UInt64,
        compressedDelta: UInt64
    ) -> (ZeroSwapRemediation?, String) {
        if swapBytes >= abortSwapBytes {
            hasAborted = true
            consecutiveSwapAlerts += 1
            return (.abortUnfairTiming, "swap_abort_threshold_exceeded")
        }
        if hasAborted {
            consecutiveSwapAlerts += 1
            return (.abortUnfairTiming, "abort_latched")
        }
        if swapBytes >= escalateSwapBytes || (swapBytes >= warnSwapBytes && consecutiveSwapAlerts >= 1) {
            consecutiveSwapAlerts += 1
            if consecutiveSwapAlerts >= 3 {
                hasAborted = true
                return (.abortUnfairTiming, "persistent_swap_thrashing")
            }
            return (.doubleGradAccum, "swap_escalate_threshold_exceeded")
        }
        if swapBytes >= warnSwapBytes {
            consecutiveSwapAlerts += 1
            return (.halveMicroBatch, "swap_detected")
        }
        if maxCompressedSurgeBytes > 0, compressedDelta >= maxCompressedSurgeBytes {
            consecutiveSwapAlerts += 1
            return (.halveMicroBatch, "compressor_surge_detected")
        }
        consecutiveSwapAlerts = 0
        return (nil, "ok")
    }

    private static func saturatingAdd(_ lhs: UInt64, _ rhs: UInt64) -> UInt64 {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        return overflow ? UInt64.max : sum
    }

    private static func saturatingMul(_ lhs: UInt64, _ rhs: UInt64) -> UInt64 {
        let (product, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        return overflow ? UInt64.max : product
    }
}

public struct UMAOracleSample: Sendable, Codable, Equatable {
    public var bytesMoved: UInt64
    public var flops: Double
    public var durationSeconds: Double
    public var stallSeconds: Double
    public var tokens: Int
    public var vmSnapshot: MachVMSnapshot?
    public var timestampSeconds: Double?

    public init(
        bytesMoved: UInt64 = 0,
        flops: Double = 0,
        durationSeconds: Double = 0,
        stallSeconds: Double = 0,
        tokens: Int = 0
    ) {
        self.bytesMoved = bytesMoved
        self.flops = flops
        self.durationSeconds = durationSeconds
        self.stallSeconds = stallSeconds
        self.tokens = tokens
        self.vmSnapshot = nil
        self.timestampSeconds = nil
    }

    public func withVM(_ snapshot: MachVMSnapshot?, at timestampSeconds: Double? = nil) -> UMAOracleSample {
        var copy = self
        copy.vmSnapshot = snapshot
        copy.timestampSeconds = timestampSeconds
        return copy
    }
}

public struct UMAOracleReport: Sendable, Codable, Equatable {
    public var chipModel: String = "Apple Silicon"
    public var sampleCount: Int = 0
    public var peakMemoryBandwidthGBps: Double = 0
    public var achievedMemoryBandwidthGBps: Double = 0
    public var mbu: Double = 0
    public var peakBF16TFLOPS: Double = 0
    public var achievedTFLOPS: Double = 0
    public var mfu: Double = 0
    public var stallRatio: Double = 0
    public var tokensPerSecond: Double = 0
    public var invalidTimingSamples: Int = 0
    public var timingFair: Bool = true
    public var swapAlertCount: Int = 0
    public var totalSwapDeltaPages: UInt64 = 0
    public var totalSwapDeltaBytes: UInt64 = 0
    public var physFootprintBytes: UInt64 = 0
    public var compressedBytes: UInt64 = 0
    public var lastRemediation: ZeroSwapRemediation?
    public var lastAlert: ZeroSwapAlert?

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        chipModel = try c.decodeIfPresent(String.self, forKey: .chipModel) ?? "Apple Silicon"
        sampleCount = max(0, try c.decodeIfPresent(Int.self, forKey: .sampleCount) ?? 0)
        peakMemoryBandwidthGBps = Self.decodeNonNegative(c, .peakMemoryBandwidthGBps)
        achievedMemoryBandwidthGBps = Self.decodeNonNegative(c, .achievedMemoryBandwidthGBps)
        mbu = Self.decodeNonNegative(c, .mbu)
        peakBF16TFLOPS = Self.decodeNonNegative(c, .peakBF16TFLOPS)
        achievedTFLOPS = Self.decodeNonNegative(c, .achievedTFLOPS)
        mfu = Self.decodeNonNegative(c, .mfu)
        stallRatio = min(1.0, Self.decodeNonNegative(c, .stallRatio))
        tokensPerSecond = Self.decodeNonNegative(c, .tokensPerSecond)
        invalidTimingSamples = max(0, try c.decodeIfPresent(Int.self, forKey: .invalidTimingSamples) ?? 0)
        timingFair = try c.decodeIfPresent(Bool.self, forKey: .timingFair) ?? true
        swapAlertCount = max(0, try c.decodeIfPresent(Int.self, forKey: .swapAlertCount) ?? 0)
        totalSwapDeltaPages = try c.decodeIfPresent(UInt64.self, forKey: .totalSwapDeltaPages) ?? 0
        totalSwapDeltaBytes = try c.decodeIfPresent(UInt64.self, forKey: .totalSwapDeltaBytes) ?? 0
        physFootprintBytes = try c.decodeIfPresent(UInt64.self, forKey: .physFootprintBytes) ?? 0
        compressedBytes = try c.decodeIfPresent(UInt64.self, forKey: .compressedBytes) ?? 0
        lastRemediation = try c.decodeIfPresent(ZeroSwapRemediation.self, forKey: .lastRemediation)
        lastAlert = try c.decodeIfPresent(ZeroSwapAlert.self, forKey: .lastAlert)
    }

    private static func decodeNonNegative(_ c: KeyedDecodingContainer<CodingKeys>, _ key: CodingKeys) -> Double {
        guard let value = try? c.decodeIfPresent(Double.self, forKey: key),
              value.isFinite, value >= 0 else { return 0 }
        return value
    }

    enum CodingKeys: String, CodingKey {
        case mbu, mfu
        case chipModel = "chip_model"
        case sampleCount = "sample_count"
        case peakMemoryBandwidthGBps = "peak_memory_bandwidth_gbps"
        case achievedMemoryBandwidthGBps = "achieved_memory_bandwidth_gbps"
        case peakBF16TFLOPS = "peak_bf16_tflops"
        case achievedTFLOPS = "achieved_tflops"
        case stallRatio = "stall_ratio"
        case tokensPerSecond = "tokens_per_second"
        case invalidTimingSamples = "invalid_timing_samples"
        case timingFair = "timing_fair"
        case swapAlertCount = "swap_alert_count"
        case totalSwapDeltaPages = "total_swap_delta_pages"
        case totalSwapDeltaBytes = "total_swap_delta_bytes"
        case physFootprintBytes = "phys_footprint_bytes"
        case compressedBytes = "compressed_bytes"
        case lastRemediation = "last_remediation"
        case lastAlert = "last_alert"
    }
}

public struct UMAOracleReducer: Sendable, Equatable {
    public let chipModel: String
    public let gpuCores: Int?
    public let neuralAccelerators: Bool?
    public private(set) var watchdog: ZeroSwapWatchdog

    public private(set) var sampleCount: Int = 0
    public private(set) var validSampleCount: Int = 0
    public private(set) var invalidTimingSamples: Int = 0
    public private(set) var totalBytesMoved: Double = 0
    public private(set) var totalFlops: Double = 0
    public private(set) var totalDurationSeconds: Double = 0
    public private(set) var totalStallSeconds: Double = 0
    public private(set) var totalTokens: Int = 0
    public private(set) var swapAlertCount: Int = 0
    public private(set) var lastRemediation: ZeroSwapRemediation?
    public private(set) var lastAlert: ZeroSwapAlert?

    public init(
        chipModel: String = "Apple Silicon",
        gpuCores: Int? = nil,
        neuralAccelerators: Bool? = nil,
        watchdog: ZeroSwapWatchdog = ZeroSwapWatchdog()
    ) {
        self.chipModel = chipModel
        self.gpuCores = gpuCores
        self.neuralAccelerators = neuralAccelerators
        self.watchdog = watchdog
    }

    public var isEmpty: Bool { sampleCount == 0 && watchdog.sampleCount == 0 }

    public mutating func warmUpWatchdog(_ snapshot: MachVMSnapshot, atTimestampSeconds timestamp: Double) {
        guard watchdog.baseline == nil else { return }
        let observed = watchdog.observe(snapshot, atTimestampSeconds: timestamp)
        lastAlert = observed
        if observed.triggered {
            swapAlertCount += 1
            if lastRemediation != .abortUnfairTiming {
                lastRemediation = observed.remediation
            }
        }
    }

    @discardableResult
    public mutating func record(_ sample: UMAOracleSample) -> ZeroSwapAlert? {
        sampleCount += 1
        var alert: ZeroSwapAlert?
        if let vmSnapshot = sample.vmSnapshot {
            let timestamp = resolvedTimestamp(for: sample)
            let observed = watchdog.observe(vmSnapshot, atTimestampSeconds: timestamp)
            alert = observed
            lastAlert = observed
            if observed.triggered {
                swapAlertCount += 1
                if lastRemediation != .abortUnfairTiming {
                    lastRemediation = observed.remediation
                }
            }
        }
        guard isValidSample(sample) else {
            invalidTimingSamples += 1
            lastRemediation = .abortUnfairTiming
            return alert
        }
        validSampleCount += 1
        totalDurationSeconds += sample.durationSeconds
        totalBytesMoved += Double(sample.bytesMoved)
        totalFlops += sample.flops
        totalStallSeconds += min(sample.stallSeconds, sample.durationSeconds)
        totalTokens += max(0, sample.tokens)
        return alert
    }

    public func report(
        chipModel overrideChip: String? = nil,
        gpuCores overrideCores: Int? = nil,
        neuralAccelerators overrideNeural: Bool? = nil
    ) -> UMAOracleReport {
        let resolvedChip = overrideChip ?? chipModel
        let resolvedCores = overrideCores ?? gpuCores
        let resolvedNeural = overrideNeural ?? neuralAccelerators
        let peakBW = AppleSiliconBandwidthTable.peakBandwidthGBps(for: resolvedChip, gpuCores: resolvedCores)
        let peakTFLOPS = AppleSiliconChip.peakBF16TFLOPS(
            for: resolvedChip, gpuCores: resolvedCores, neuralAccelerators: resolvedNeural)
        let achievedBW = Self.safeRate(totalBytesMoved / 1e9, over: totalDurationSeconds)
        let achievedTF = Self.safeRate(totalFlops / 1e12, over: totalDurationSeconds)
        var out = UMAOracleReport()
        out.chipModel = resolvedChip
        out.sampleCount = sampleCount
        out.peakMemoryBandwidthGBps = peakBW
        out.achievedMemoryBandwidthGBps = achievedBW
        out.mbu = AppleSiliconBandwidthTable.utilization(achievedGBps: achievedBW, peakGBps: peakBW)
        out.peakBF16TFLOPS = peakTFLOPS
        out.achievedTFLOPS = achievedTF
        out.mfu = Self.safeRate(achievedTF, over: peakTFLOPS)
        out.stallRatio = computedStallRatio()
        out.tokensPerSecond = Self.safeRate(Double(totalTokens), over: totalDurationSeconds)
        out.invalidTimingSamples = invalidTimingSamples
        out.timingFair = sampleCount == 0
            || (invalidTimingSamples == 0 && watchdog.totalSwapDeltaBytes == 0 && lastRemediation != .abortUnfairTiming)
        out.swapAlertCount = swapAlertCount
        out.totalSwapDeltaPages = watchdog.totalSwapDeltaPages
        out.totalSwapDeltaBytes = watchdog.totalSwapDeltaBytes
        out.physFootprintBytes = watchdog.previous?.physFootprintBytes ?? 0
        out.compressedBytes = watchdog.previous?.compressedBytes ?? 0
        out.lastRemediation = lastRemediation
        out.lastAlert = lastAlert
        return out
    }

    public static func evaluateSingle(
        chipModel: String, modelBytes: UInt64, tokens: Int,
        durationSeconds: Double, flops: Double = 0, stallSeconds: Double = 0
    ) -> UMAOracleReport {
        var reducer = UMAOracleReducer(chipModel: chipModel)
        let (product, overflow) = modelBytes.multipliedReportingOverflow(by: UInt64(max(0, tokens)))
        let bytesMoved = overflow ? UInt64.max : product
        _ = reducer.record(UMAOracleSample(
            bytesMoved: bytesMoved, flops: flops, durationSeconds: durationSeconds,
            stallSeconds: stallSeconds, tokens: tokens))
        return reducer.report()
    }

    private func resolvedTimestamp(for sample: UMAOracleSample) -> Double {
        if let explicit = sample.timestampSeconds {
            return explicit
        }
        guard let prev = watchdog.lastTimestampSeconds else {
            return 0
        }
        guard sample.durationSeconds.isFinite, sample.durationSeconds > 0 else {
            return .nan
        }
        return prev + sample.durationSeconds
    }

    private func isValidSample(_ sample: UMAOracleSample) -> Bool {
        sample.durationSeconds.isFinite && sample.durationSeconds > 0
            && sample.flops.isFinite && sample.flops >= 0
            && sample.stallSeconds.isFinite && sample.stallSeconds >= 0
    }

    private func computedStallRatio() -> Double {
        if invalidTimingSamples > 0 && validSampleCount == 0 {
            return 1.0
        }
        let ratio = Self.safeRate(totalStallSeconds, over: totalDurationSeconds)
        return min(1.0, max(0.0, ratio))
    }

    private static func safeRate(_ numerator: Double, over denominator: Double) -> Double {
        guard numerator.isFinite, numerator > 0, denominator.isFinite, denominator > 0 else { return 0 }
        let ratio = numerator / denominator
        return ratio.isFinite ? ratio : 0
    }
}
