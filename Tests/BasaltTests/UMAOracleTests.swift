import Darwin
import Foundation
import Synchronization
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("UMA Hardware Oracle MBU/MFU math, fail-closed guards and ZeroSwapWatchdog (#1211)")
struct UMAOracleCoreTests {
    @Test("AppleSiliconChip peak BF16/FP16 TFLOPS reuses Roofline tiers, gpuCores scaling and Neural Accelerators")
    func peakBF16TFLOPSLookup() {
        #expect(AppleSiliconChip.peakBF16TFLOPS(for: "Apple M4 Pro") == 18.4)
        #expect(AppleSiliconChip.peakBF16TFLOPS(for: "apple_m4_max", gpuCores: 32) == 36.8 * 0.8)
        let m5Base = AppleSiliconChip.peakBF16TFLOPS(for: "Apple M5")
        #expect(abs(m5Base - 11.0 * FitScorer.neuralAcceleratorPrefillFactor) < 1e-12)
        #expect(AppleSiliconChip.peakBF16TFLOPS(for: "Apple M5", neuralAccelerators: false) == 11.0)
        #expect(AppleSiliconChip.peakBF16TFLOPS(for: "Intel Core i9") == AppleSiliconChip.fallbackPeakBF16TFLOPS)
    }

    @Test("UMAOracleReducer computes exact MBU, MFU, ZeRO-2 stall ratio and tokens per second")
    func reducerExactMetrics() {
        var reducer = UMAOracleReducer(chipModel: "Apple M4 Pro")
        let s1 = UMAOracleSample(
            bytesMoved: 27_300_000_000,
            flops: 4.6e12,
            durationSeconds: 0.5,
            stallSeconds: 0.1,
            tokens: 50
        )
        let s2 = UMAOracleSample(
            bytesMoved: 54_600_000_000,
            flops: 9.2e12,
            durationSeconds: 0.5,
            stallSeconds: 0.15,
            tokens: 100
        )
        #expect(reducer.record(s1) == nil)
        #expect(reducer.record(s2) == nil)
        let report = reducer.report()
        #expect(report.sampleCount == 2)
        #expect(abs(report.peakMemoryBandwidthGBps - 273.0) < 1e-12)
        #expect(abs(report.achievedMemoryBandwidthGBps - 81.9) < 1e-12)
        #expect(abs(report.mbu - 0.3) < 1e-12)
        #expect(abs(report.peakBF16TFLOPS - 18.4) < 1e-12)
        #expect(abs(report.achievedTFLOPS - 13.8) < 1e-12)
        #expect(abs(report.mfu - 0.75) < 1e-12)
        #expect(abs(report.stallRatio - 0.25) < 1e-12)
        #expect(abs(report.tokensPerSecond - 150.0) < 1e-12)
        #expect(report.timingFair)
        #expect(report.invalidTimingSamples == 0)
    }

    @Test("Zero, negative, NaN and infinite timing or flop inputs fail closed without poisoning state")
    func failClosedGuards() {
        for badDuration in [0.0, -0.5, .nan, .infinity, -.infinity] {
            var reducer = UMAOracleReducer(chipModel: "Apple M4 Pro")
            let alert = reducer.record(UMAOracleSample(bytesMoved: 1_000_000, flops: 1e9, durationSeconds: badDuration, stallSeconds: 0, tokens: 10))
            #expect(alert == nil)
            let report = reducer.report()
            #expect(report.invalidTimingSamples == 1)
            #expect(!report.timingFair)
            #expect(report.lastRemediation == .abortUnfairTiming)
            #expect(report.mbu == 0)
            #expect(report.mfu == 0)
            #expect(report.stallRatio == 1.0)
        }
        var dirtyFlops = UMAOracleReducer(chipModel: "Apple M4 Pro")
        _ = dirtyFlops.record(UMAOracleSample(bytesMoved: 1_000_000, flops: .nan, durationSeconds: 1.0, stallSeconds: .infinity, tokens: 5))
        let dirtyReport = dirtyFlops.report()
        #expect(dirtyReport.invalidTimingSamples == 1)
        #expect(!dirtyReport.timingFair)
        #expect(dirtyReport.lastRemediation == .abortUnfairTiming)
    }

    @Test("ZeroSwapWatchdog treats first snapshot as baseline, clamps UInt64 underflow and escalates remediations")
    func watchdogBaselineAndTransitions() {
        var watchdog = ZeroSwapWatchdog(
            warnSwapBytes: 16_384,
            escalateSwapBytes: 65_536,
            abortSwapBytes: 262_144,
            maxCompressedSurgeBytes: 0
        )
        let baseSnap = MachVMSnapshot(swapins: 10, swapouts: 100, pageSizeBytes: 16_384, physFootprintBytes: 1_000_000)
        let baseAlert = watchdog.observe(baseSnap, atTimestampSeconds: 1.0)
        #expect(baseAlert.isBaseline)
        #expect(!baseAlert.triggered)
        #expect(baseAlert.swapDeltaPages == 0)
        #expect(baseAlert.swapDeltaBytes == 0)
        #expect(baseAlert.remediation == nil)

        let zeroSwap = MachVMSnapshot(swapins: 8, swapouts: 95, pageSizeBytes: 16_384, physFootprintBytes: 1_100_000)
        let quietAlert = watchdog.observe(zeroSwap, atTimestampSeconds: 2.0)
        #expect(!quietAlert.isBaseline)
        #expect(!quietAlert.triggered)
        #expect(quietAlert.swapDeltaPages == 0)
        #expect(quietAlert.swapDeltaBytes == 0)
        #expect(quietAlert.remediation == nil)

        let warnSnap = MachVMSnapshot(swapins: 8, swapouts: 96, pageSizeBytes: 16_384, physFootprintBytes: 1_200_000)
        let warnAlert = watchdog.observe(warnSnap, atTimestampSeconds: 3.0)
        #expect(warnAlert.triggered)
        #expect(warnAlert.swapDeltaPages == 1)
        #expect(warnAlert.swapDeltaBytes == 16_384)
        #expect(warnAlert.remediation == .halveMicroBatch)

        let repeatSnap = MachVMSnapshot(swapins: 8, swapouts: 97, pageSizeBytes: 16_384, physFootprintBytes: 1_300_000)
        let repeatAlert = watchdog.observe(repeatSnap, atTimestampSeconds: 4.0)
        #expect(repeatAlert.triggered)
        #expect(repeatAlert.remediation == .doubleGradAccum)

        let abortSnap = MachVMSnapshot(swapins: 8, swapouts: 120, pageSizeBytes: 16_384, physFootprintBytes: 1_400_000)
        let abortAlert = watchdog.observe(abortSnap, atTimestampSeconds: 5.0)
        #expect(abortAlert.triggered)
        #expect(abortAlert.remediation == .abortUnfairTiming)

        let badDt = watchdog.observe(abortSnap, atTimestampSeconds: 5.0)
        #expect(badDt.triggered)
        #expect(badDt.remediation == .abortUnfairTiming)
        let nanTs = watchdog.observe(abortSnap, atTimestampSeconds: .nan)
        #expect(nanTs.triggered)
        #expect(nanTs.remediation == .abortUnfairTiming)
    }
}

@Suite("UMA Hardware Oracle sampler, training hook, OpenMetrics, GraphQL, CLI and TelemetryQuery (#1211)")
struct UMAOracleIntegrationTests {
    @Test("MachVMSampler reads live host VM statistics and task footprint without failing")
    func machVMSamplerSmokeTest() throws {
        let sampler = MachVMSampler()
        let first = try sampler.sampleChecked()
        let second = try #require(sampler.sample())
        #expect(first.pageSizeBytes >= 4096)
        #expect(second.pageSizeBytes == first.pageSizeBytes)
        #expect(second.physFootprintBytes > 0)
    }

    @Test("UMAOracleTrainingHook tracks pilot steps, ZeRO-2 stall ratio and batch remediations with injected clock")
    func trainingHookPilotAndZeRO2() {
        let time = Mutex(0.0)
        let swapouts = Mutex<UInt64>(10)
        var hook = UMAOracleTrainingHook(
            modelBytes: 2_000_000_000,
            activeParameterCount: 500_000_000,
            pilotSteps: 2,
            chipModel: "Apple M4 Pro",
            sampler: {
                let currentSwap = swapouts.withLock { $0 }
                return MachVMSnapshot(swapouts: currentSwap, pageSizeBytes: 16_384, physFootprintBytes: 4_000_000)
            },
            clock: { time.withLock { $0 } }
        ).withBatchConfig(microBatchSize: 8, gradAccumSteps: 1)

        let t0 = hook.beginStep()
        time.withLock { $0 = 1.0 }
        let a1 = hook.endStep(startedAt: t0, tokens: 64)
        #expect(a1?.triggered == false)
        #expect(!hook.isPilotComplete)

        let t1 = hook.beginStep()
        time.withLock { $0 = 2.0 }
        swapouts.withLock { $0 = 12 }
        let a2 = hook.endStep(startedAt: t1, tokens: 64)
        #expect(a2?.triggered == true)
        #expect(a2?.remediation == .halveMicroBatch)
        #expect(hook.effectiveMicroBatchSize == 4)
        #expect(hook.isPilotComplete)

        time.withLock { $0 = 3.0 }
        let zAlert = hook.recordZeRO2Round(
            stepDurationSeconds: 2.0,
            maxPeerComputeMs: 1200.0,
            worldSize: 4,
            totalParamsBytes: 2_000_000_000,
            tokens: 64
        )
        #expect(zAlert?.triggered == false)
        let rep = hook.report()
        #expect(rep.sampleCount == 3)
        #expect(abs(rep.stallRatio - (0.8 / 4.0)) < 1e-9)
    }

    @Test("TelemetryExport.renderUMAOracle emits basalt_uma_oracle_* lines and skips non-finite values")
    func openMetricsExport() {
        var report = UMAOracleReducer.evaluateSingle(
            chipModel: "Apple M4 Pro",
            modelBytes: 1_000_000_000,
            tokens: 100,
            durationSeconds: 1.0,
            flops: 9.2e12,
            stallSeconds: 0.2
        )
        let rendered = TelemetryExport.renderUMAOracle(report)
        #expect(rendered.contains("# TYPE basalt_uma_oracle_mbu gauge\n"))
        #expect(rendered.contains("basalt_uma_oracle_mfu 0.5\n"))
        #expect(rendered.contains("basalt_uma_oracle_stall_ratio 0.2\n"))
        #expect(rendered.contains("basalt_uma_oracle_timing_fair 1\n"))
        #expect(rendered.contains("basalt_uma_oracle_remediation{remediation=\"halve_micro_batch\"} 0\n"))

        report.mbu = .nan
        report.mfu = .infinity
        let filtered = TelemetryExport.renderUMAOracle(report)
        #expect(!filtered.contains("basalt_uma_oracle_mbu"))
        #expect(!filtered.contains("basalt_uma_oracle_mfu"))
        #expect(filtered.contains("basalt_uma_oracle_stall_ratio 0.2\n"))
    }

    @Test("GraphQL projection and BenchCommand helper format UMAOracleReport safely")
    func graphQLAndCLIHelpers() throws {
        var report = BenchCommand.evaluateUMAOracle(
            chipModel: "Apple M4 Pro",
            modelBytes: 2_000_000_000,
            tokens: 100,
            durationSeconds: 1.0,
            vmSnapshot: MachVMSnapshot(physFootprintBytes: 512_000)
        )
        report.mfu = .nan
        let projected = GraphQLReadModelProjection.projectUMAOracle(report)
        #expect(projected["chipModel"] as? String == "Apple M4 Pro")
        #expect(projected["mfu"] as? Double == 0)
        #expect(projected["timingFair"] as? Bool == true)
        #expect(GraphQLSchemaDefinition.umaOracleSDL.contains("type UMAOracle"))

        let json = try BenchCommand.formatUMAOracleJSON(report)
        #expect(json.contains("\"chip_model\" : \"Apple M4 Pro\""))
        #expect(json.contains("\"timing_fair\" : true"))
        let summary = BenchCommand.formatUMAOracleSummary(report)
        #expect(summary.contains("UMA Hardware Oracle (Apple M4 Pro):"))
    }

    @Test("TelemetryQuery encodes and decodes the uma_oracle section and UMAOracleReport handles sparse JSON")
    func telemetryQueryUMAOracleJSONDecoding() throws {
        let oracle = UMAOracleReducer.evaluateSingle(
            chipModel: "Apple M4 Pro",
            modelBytes: 2_730_000_000,
            tokens: 50,
            durationSeconds: 1.0,
            flops: 4.6e12,
            stallSeconds: 0.1
        )
        var snapshot = ServerTelemetrySnapshot()
        snapshot.umaOracle = oracle
        #expect(TelemetryQuery.validated(["uma_oracle"]) == ["uma_oracle"])
        let query = TelemetryQuery(snapshot, sections: ["uma_oracle"])
        let data = try JSONEncoder().encode(query)
        let root = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let umaObj = try #require(root["uma_oracle"] as? [String: Any])
        let umaData = try JSONSerialization.data(withJSONObject: umaObj)
        let decoded = try JSONDecoder().decode(UMAOracleReport.self, from: umaData)
        #expect(decoded == oracle)

        let sparse = Data(#"{"chip_model":"Apple M5","mbu":-1.0,"stall_ratio":2.5,"timing_fair":false}"#.utf8)
        let parsedSparse = try JSONDecoder().decode(UMAOracleReport.self, from: sparse)
        #expect(parsedSparse.chipModel == "Apple M5")
        #expect(parsedSparse.mbu == 0)
        #expect(parsedSparse.stallRatio == 1.0)
        #expect(!parsedSparse.timingFair)
    }
}

@Suite("UMA Hardware Oracle Wave 13 regression coverage (#1211)")
struct UMAOracleWave13RegressionTests {
    @Test("ZeroSwapWatchdog and UMAOracleReducer latch abortUnfairTiming across subsequent quiet or smaller-swap samples")
    func abortUnfairTimingLatchesUntilReset() {
        var watchdog = ZeroSwapWatchdog(
            warnSwapBytes: 16_384,
            escalateSwapBytes: 65_536,
            abortSwapBytes: 262_144,
            maxCompressedSurgeBytes: 0
        )
        let base = MachVMSnapshot(swapouts: 10, pageSizeBytes: 16_384)
        _ = watchdog.observe(base, atTimestampSeconds: 1.0)
        let aborted = watchdog.observe(MachVMSnapshot(swapouts: 30, pageSizeBytes: 16_384), atTimestampSeconds: 2.0)
        #expect(aborted.remediation == .abortUnfairTiming)
        #expect(watchdog.hasAborted)

        let subsequentQuiet = watchdog.observe(MachVMSnapshot(swapouts: 30, pageSizeBytes: 16_384), atTimestampSeconds: 3.0)
        #expect(subsequentQuiet.triggered)
        #expect(subsequentQuiet.remediation == .abortUnfairTiming)

        let subsequentWarn = watchdog.observe(MachVMSnapshot(swapouts: 31, pageSizeBytes: 16_384), atTimestampSeconds: 4.0)
        #expect(subsequentWarn.triggered)
        #expect(subsequentWarn.remediation == .abortUnfairTiming)

        watchdog.reset()
        #expect(!watchdog.hasAborted)
        let postReset = watchdog.observe(base, atTimestampSeconds: 5.0)
        #expect(postReset.isBaseline)
        #expect(postReset.remediation == nil)

        var reducer = UMAOracleReducer(
            chipModel: "Apple M4 Pro",
            watchdog: ZeroSwapWatchdog(warnSwapBytes: 16_384, escalateSwapBytes: 65_536, abortSwapBytes: 262_144)
        )
        _ = reducer.record(UMAOracleSample(bytesMoved: 1_000, flops: 1e9, durationSeconds: 0.0, tokens: 10))
        #expect(reducer.lastRemediation == .abortUnfairTiming)

        _ = reducer.record(
            UMAOracleSample(bytesMoved: 1_000, flops: 1e9, durationSeconds: 1.0, tokens: 10)
                .withVM(MachVMSnapshot(swapouts: 10, pageSizeBytes: 16_384), at: 1.0)
        )
        let warnAlert = reducer.record(
            UMAOracleSample(bytesMoved: 1_000, flops: 1e9, durationSeconds: 1.0, tokens: 10)
                .withVM(MachVMSnapshot(swapouts: 11, pageSizeBytes: 16_384), at: 2.0)
        )
        #expect(warnAlert?.remediation == .halveMicroBatch)
        #expect(reducer.lastRemediation == .abortUnfairTiming)
        #expect(!reducer.report().timingFair)
    }

    @Test("Out-of-order endStep followed by beginStep preserves accumulated reducer metrics")
    func endStepBeforeBeginStepDoesNotWipeMetrics() {
        let time = Mutex(1.0)
        let snapCount = Mutex(0)
        var hook = UMAOracleTrainingHook(
            modelBytes: 1_000_000_000,
            activeParameterCount: 250_000_000,
            pilotSteps: 2,
            chipModel: "Apple M4 Pro",
            sampler: {
                let n = snapCount.withLock { $0 += 1; return $0 }
                return n == 1 ? nil : MachVMSnapshot(swapouts: 5, pageSizeBytes: 16_384, physFootprintBytes: 2_000_000)
            },
            clock: { time.withLock { $0 } }
        )

        let alert = hook.endStep(startedAt: 0.0, tokens: 32)
        #expect(alert == nil)
        #expect(hook.report().sampleCount == 1)
        #expect(hook.report().tokensPerSecond == 32.0)

        time.withLock { $0 = 2.0 }
        _ = hook.beginStep()
        let reportAfterBegin = hook.report()
        #expect(reportAfterBegin.sampleCount == 1)
        #expect(reportAfterBegin.tokensPerSecond == 32.0)
        #expect(hook.reducer.watchdog.baseline != nil)

        time.withLock { $0 = 3.0 }
        _ = hook.endStep(startedAt: 2.0, tokens: 64)
        #expect(hook.report().sampleCount == 2)

        var hookWithBaseline = UMAOracleTrainingHook(
            modelBytes: 1_000_000_000,
            activeParameterCount: 250_000_000,
            chipModel: "Apple M4 Pro",
            sampler: { MachVMSnapshot(swapouts: 7, pageSizeBytes: 16_384, physFootprintBytes: 3_000_000) },
            clock: { time.withLock { $0 } }
        )
        time.withLock { $0 = 4.0 }
        _ = hookWithBaseline.endStep(startedAt: 3.0, tokens: 16)
        let firstBaseline = hookWithBaseline.reducer.watchdog.baseline
        time.withLock { $0 = 5.0 }
        _ = hookWithBaseline.beginStep()
        #expect(hookWithBaseline.report().sampleCount == 1)
        #expect(hookWithBaseline.reducer.watchdog.baseline == firstBaseline)
    }

    @Test("MachVMSampler validates returned struct counts and throws on short counts or kernel errors")
    func machVMSamplerValidatesShortCounts() throws {
        let sampler = MachVMSampler()
        let result = sampler.sampleResult()
        let snapshot = try result.get()
        #expect(snapshot.physFootprintBytes > 0)

        #expect(throws: MachVMSamplerError.hostStatisticsFailed(kernReturn: KERN_FAILURE)) {
            _ = try MachVMSampler.readHostVMStatistics { _, count in
                count = MachVMSampler.requiredHostVMCount - 1
                return KERN_SUCCESS
            }
        }
        #expect(throws: MachVMSamplerError.hostStatisticsFailed(kernReturn: KERN_INVALID_ARGUMENT)) {
            _ = try MachVMSampler.readHostVMStatistics { _, _ in
                KERN_INVALID_ARGUMENT
            }
        }
        #expect(throws: MachVMSamplerError.taskInfoFailed(kernReturn: KERN_FAILURE)) {
            _ = try MachVMSampler.readTaskVMInfo { _, count in
                count = MachVMSampler.requiredTaskVMInfoCount - 1
                return KERN_SUCCESS
            }
        }
        #expect(throws: MachVMSamplerError.taskInfoFailed(kernReturn: KERN_INVALID_ARGUMENT)) {
            _ = try MachVMSampler.readTaskVMInfo { _, _ in
                KERN_INVALID_ARGUMENT
            }
        }
    }

    @Test("MCPWire encodes non-conforming IEEE floats and ZeRO-2 hook handles zero tokens and active latencies")
    func mcpWireNonConformingFloatsAndZeRO2Tokens() throws {
        struct FloatBox: Encodable {
            let posInf: Double
            let negInf: Double
            let nanVal: Double
        }
        let encoded = MCPWire.result(
            id: .int(1),
            FloatBox(posInf: .infinity, negInf: -.infinity, nanVal: .nan)
        )
        #expect(encoded == #"{"jsonrpc":"2.0","id":1,"result":{"nanVal":"nan","negInf":"-inf","posInf":"inf"}}"#)

        let time = Mutex(1.0)
        var hook = UMAOracleTrainingHook(
            modelBytes: 4_000_000_000,
            activeParameterCount: 1_000_000_000,
            chipModel: "Apple M4 Pro",
            sampler: { MachVMSnapshot(pageSizeBytes: 16_384, physFootprintBytes: 1_000_000) },
            clock: { time.withLock { $0 } }
        )
        _ = hook.finishZeRO2Step(startedAt: 0.0, peerLatenciesMs: [500.0], worldSize: 2, tokens: 0)
        #expect(hook.report().mfu == 0)
        #expect(hook.report().tokensPerSecond == 0)
        #expect(abs(hook.report().stallRatio - 0.5) < 1e-9)

        let rows = [
            DistillRow(tokens: [1, 2, 3], promptCount: 1),
            DistillRow(tokens: [4, 5, 6, 7], promptCount: 1),
        ]
        #expect(UMAOracleTrainingHook.batchTokens(rows: rows, stepIndex: 0, batchSize: 8, gradAccumSteps: 1) == 7)
        #expect(UMAOracleTrainingHook.batchTokens(rows: rows, stepIndex: 0, batchSize: 8, gradAccumSteps: 3) == 21)
    }
}
