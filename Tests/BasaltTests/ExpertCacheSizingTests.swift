import Foundation
import Testing
import ArgumentParser
import MLX
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltCLI
@testable import BasaltInference

@Suite("Deterministic MoE expert cache sizing: invariant to transient OS free RAM, explicit override clamping, low-memory safety guard, and telemetry (#925)")
struct ExpertCacheSizingTests {
    private static func gib(_ value: Double) -> ByteCount {
        ByteCount(Int64((value * Double(ExpertArenaPlanner.gib)).rounded()))
    }

    private static var hyMT30BWorkload: ExpertArenaWorkload {
        ExpertArenaWorkload(
            denseWeightsBytes: gib(2.34),
            kvCacheBytes: gib(0.4),
            scratchOverheadBytes: ExpertStreaming.defaultStreamingScratchBytes,
            expertBytesTotal: gib(14.9)
        )
    }

    @Test("Identical hardware and resident footprint always yield 10.5 GiB for Hy-MT3-30B across transient OS available-memory snapshots",
          arguments: [0.0, 2.0, 6.0, 9.5, 14.0, 18.0, 24.0])
    func deterministicBudgetInvariantToTransientFreeRAM(transientAvailableGB: Double) throws {
        let host = ExpertArenaHost(
            totalRAMBytes: Self.gib(24),
            availableMemoryBytes: Self.gib(transientAvailableGB),
            metalWorkingSetBytes: Self.gib(18)
        )
        let workload = Self.hyMT30BWorkload
        let plan = ExpertCacheBudget.plan(ExpertCacheBudgetInput(host: host, workload: workload))
        #expect(plan.cacheBytes == Self.gib(10.5))
        #expect(plan.mode == .streaming)
        #expect(plan.source == .deterministicArena)
        #expect(plan.workingSetCapBytes == Self.gib(14))
        #expect(plan.macOSReserveBytes == Self.gib(7))
        #expect(plan.fitsBudget && !plan.usedExplicitOverride && !plan.overrideWasClamped && !plan.lowMemoryGuardApplied)
        #expect(plan.observedAvailableMemoryBytes == Self.gib(transientAvailableGB))
        let expectedReclaim = max(.zero, plan.projectedFootprintBytes - Self.gib(transientAvailableGB))
        #expect(plan.reclamationExpectedBytes == expectedReclaim)

        let streaming = ExpertStreaming()
        #expect(streaming.resolvedCacheBytes(workload: workload, host: host) == Self.gib(10.5))
        let footprint = try #require(ExpertStreamingFootprint(
            residentWeights: workload.denseWeightsBytes,
            expertBytes: workload.expertBytesTotal,
            kv: workload.kvCacheBytes,
            host: host,
            streaming: streaming
        ))
        #expect(footprint.expertCache == Self.gib(10.5))

        let loaderInputs = ExpertStreamingLoader.CapacityInputs(
            denseWeights: workload.denseWeightsBytes,
            expertBytes: workload.expertBytesTotal,
            kvBytes: workload.kvCacheBytes,
            ssdResident: .zero,
            maxLayerExpertBytes: ByteCount(128 << 20)
        )
        let resolved = ExpertStreamingLoader.resolveBudget(inputs: loaderInputs, streaming: streaming, host: host)
        #expect(resolved.cacheBytes == Self.gib(10.5))
        let reconciled = ExpertStreamingLoader.reconcilePostLoadBudget(
            inputs: loaderInputs,
            streaming: streaming,
            postLoadHost: host,
            activeDeltaBytes: workload.denseWeightsBytes.rawValue
        )
        #expect(reconciled.cacheBytes == Self.gib(10.5))
    }

    @Test("Deterministic sizing agrees across 24, 32, 48, 64, and 128 GiB tiers regardless of cold vs pressured OS snapshots",
          arguments: [(24, 18, 34.0), (32, 24, 34.0), (48, 36, 40.0), (64, 48, 50.0), (128, 96, 98.0)])
    func hardwareTiersIgnoreTransientMemoryPressure(ramGB: Int, metalGB: Int, expertsGB: Double) {
        let cold = ExpertArenaHost(
            totalRAMBytes: Self.gib(Double(ramGB)),
            availableMemoryBytes: Self.gib(Double(ramGB)),
            metalWorkingSetBytes: Self.gib(Double(metalGB))
        )
        let pressured = ExpertArenaHost(
            totalRAMBytes: Self.gib(Double(ramGB)),
            availableMemoryBytes: Self.gib(4.0),
            metalWorkingSetBytes: Self.gib(Double(metalGB))
        )
        let workload = ExpertArenaWorkload(
            denseWeightsBytes: Self.gib(3.6),
            kvCacheBytes: Self.gib(0.8),
            scratchOverheadBytes: Self.gib(1.5),
            expertBytesTotal: Self.gib(expertsGB)
        )
        let coldPlan = ExpertCacheBudget.plan(ExpertCacheBudgetInput(host: cold, workload: workload))
        let pressuredPlan = ExpertCacheBudget.plan(ExpertCacheBudgetInput(host: pressured, workload: workload))
        #expect(coldPlan.cacheBytes == pressuredPlan.cacheBytes)
        #expect(coldPlan.mode == pressuredPlan.mode)
        #expect(coldPlan.source == pressuredPlan.source)
        #expect(coldPlan.workingSetCapBytes == pressuredPlan.workingSetCapBytes)
        #expect(coldPlan.headroomBytes == pressuredPlan.headroomBytes)
        #expect(coldPlan.reclamationExpectedBytes == .zero)
        #expect(pressuredPlan.reclamationExpectedBytes > .zero)
    }

    @Test("Explicit --expert-cache-gb override wins deterministically and clamps safely to OS reserve, Metal working set, and expert total")
    func explicitOverrideAndSafeClamping() throws {
        let host24 = ExpertArenaHost(
            totalRAMBytes: Self.gib(24),
            availableMemoryBytes: Self.gib(5),
            metalWorkingSetBytes: Self.gib(18)
        )
        let bigExperts = ExpertArenaWorkload(
            denseWeightsBytes: Self.gib(3.6),
            kvCacheBytes: Self.gib(0.5),
            scratchOverheadBytes: Self.gib(1.5),
            expertBytesTotal: Self.gib(34.0)
        )

        let parsed = try ExpertStreamingOptions.parse(["--expert-streaming", "--expert-cache-gb", "8"])
        let cliStreaming = try #require(parsed.setting)
        let cliPlan = cliStreaming.budgetPlan(workload: bigExperts, host: host24)
        #expect(cliPlan.cacheBytes == Self.gib(8.0))
        #expect(cliPlan.source == .explicitOverride && cliPlan.usedExplicitOverride && !cliPlan.overrideWasClamped)
        #expect(cliPlan.fitsBudget)

        let aggressive = ExpertCacheBudget.plan(
            ExpertCacheBudgetInput(host: host24, workload: bigExperts, explicitCacheBytes: Self.gib(12.0))
        )
        #expect(aggressive.cacheBytes == Self.gib(12.0) && !aggressive.overrideWasClamped && !aggressive.fitsBudget)

        let overRAM = ExpertCacheBudget.plan(
            ExpertCacheBudgetInput(host: host24, workload: bigExperts, explicitCacheBytes: Self.gib(40.0))
        )
        #expect(overRAM.cacheBytes == Self.gib(17.0) && overRAM.overrideWasClamped && overRAM.usedExplicitOverride)

        let overExperts = ExpertCacheBudget.plan(
            ExpertCacheBudgetInput(host: host24, workload: Self.hyMT30BWorkload, explicitCacheBytes: Self.gib(20.0))
        )
        #expect(overExperts.cacheBytes == Self.gib(14.9) && overExperts.overrideWasClamped && overExperts.mode == .resident)

        let negative = ExpertCacheBudget.plan(
            ExpertCacheBudgetInput(host: host24, workload: bigExperts, explicitCacheBytes: ByteCount(-1024))
        )
        #expect(negative.cacheBytes == .zero && negative.overrideWasClamped && negative.usedExplicitOverride)

        let tinyHost = ExpertArenaHost(totalRAMBytes: Self.gib(4), availableMemoryBytes: Self.gib(2), metalWorkingSetBytes: Self.gib(3))
        let tinyOverride = ExpertCacheBudget.plan(
            ExpertCacheBudgetInput(host: tinyHost, workload: bigExperts, explicitCacheBytes: Self.gib(2.0))
        )
        #expect(tinyOverride.cacheBytes == .zero && tinyOverride.overrideWasClamped && tinyOverride.lowMemoryGuardApplied && !tinyOverride.fitsBudget)
    }

    @Test("Low-memory safety guard blocks sub-floor or exhausted headroom while tight headroom above floor caps strictly below 25% share")
    func lowMemoryFloorAndSafetyGuards() {
        let host24 = ExpertArenaHost(totalRAMBytes: Self.gib(24), availableMemoryBytes: Self.gib(18), metalWorkingSetBytes: Self.gib(18))

        let tinyHost = ExpertArenaHost(totalRAMBytes: Self.gib(4), availableMemoryBytes: Self.gib(2), metalWorkingSetBytes: Self.gib(3))
        let tinyPlan = ExpertCacheBudget.plan(ExpertCacheBudgetInput(host: tinyHost, workload: Self.hyMT30BWorkload))
        #expect(tinyPlan.cacheBytes == .zero && tinyPlan.source == .lowMemoryGuard && tinyPlan.lowMemoryGuardApplied && !tinyPlan.fitsBudget)

        let exhausted = ExpertArenaWorkload(
            denseWeightsBytes: Self.gib(14.0),
            kvCacheBytes: .zero,
            scratchOverheadBytes: ExpertStreaming.defaultStreamingScratchBytes,
            expertBytesTotal: Self.gib(76.0)
        )
        let exhaustedPlan = ExpertCacheBudget.plan(ExpertCacheBudgetInput(host: host24, workload: exhausted))
        #expect(exhaustedPlan.cacheBytes == .zero && exhaustedPlan.source == .lowMemoryGuard && exhaustedPlan.lowMemoryGuardApplied && !exhaustedPlan.fitsBudget)

        let belowFloor = ExpertArenaWorkload(
            denseWeightsBytes: Self.gib(13.1),
            kvCacheBytes: .zero,
            scratchOverheadBytes: ExpertStreaming.defaultStreamingScratchBytes,
            expertBytesTotal: Self.gib(76.0)
        )
        let belowFloorPlan = ExpertCacheBudget.plan(ExpertCacheBudgetInput(host: host24, workload: belowFloor))
        #expect(belowFloorPlan.headroomBytes > .zero && belowFloorPlan.headroomBytes < ExpertCacheBudget.defaultMinimumFloorBytes)
        #expect(belowFloorPlan.cacheBytes == .zero && belowFloorPlan.source == .lowMemoryGuard && belowFloorPlan.lowMemoryGuardApplied && !belowFloorPlan.fitsBudget)

        let tightAboveFloor = ExpertArenaWorkload(
            denseWeightsBytes: Self.gib(12.25),
            kvCacheBytes: .zero,
            scratchOverheadBytes: ExpertStreaming.defaultStreamingScratchBytes,
            expertBytesTotal: Self.gib(76.0)
        )
        let tightPlan = ExpertCacheBudget.plan(ExpertCacheBudgetInput(host: host24, workload: tightAboveFloor))
        #expect(tightPlan.cacheBytes == Self.gib(1.0))
        #expect(tightPlan.source == .tightHeadroomFallback && tightPlan.lowMemoryGuardApplied && tightPlan.fitsBudget)
        #expect(tightPlan.projectedFootprintBytes == tightPlan.workingSetCapBytes)

        let negHost = ExpertArenaHost(totalRAMBytes: ByteCount(-1), availableMemoryBytes: ByteCount(-1), metalWorkingSetBytes: ByteCount(-1))
        let negPlan = ExpertCacheBudget.plan(ExpertCacheBudgetInput(host: negHost, workload: tightAboveFloor))
        #expect(negPlan.cacheBytes == .zero && negPlan.lowMemoryGuardApplied && !negPlan.fitsBudget)
    }
}

@Suite("Expert cache sizing telemetry breakdown and streamed #957 placement regression (#925)", .serialized)
struct ExpertCacheSizingTelemetryTests {
    private static func gib(_ value: Double) -> ByteCount {
        ByteCount(Int64((value * Double(ExpertArenaPlanner.gib)).rounded()))
    }

    @Test("Budget breakdown round-trips via Codable JSON and exports deterministic sizing gauges in OpenMetrics telemetry")
    func telemetryCodableAndOpenMetricsBreakdown() throws {
        let host = ExpertArenaHost(totalRAMBytes: Self.gib(24), availableMemoryBytes: Self.gib(9.5), metalWorkingSetBytes: Self.gib(18))
        let workload = ExpertArenaWorkload(
            denseWeightsBytes: Self.gib(2.34),
            kvCacheBytes: Self.gib(0.4),
            scratchOverheadBytes: ExpertStreaming.defaultStreamingScratchBytes,
            expertBytesTotal: Self.gib(14.9)
        )
        let plan = ExpertCacheBudget.plan(ExpertCacheBudgetInput(host: host, workload: workload))
        let encoded = try JSONEncoder().encode(plan)
        let jsonText = try #require(String(data: encoded, encoding: .utf8))
        #expect(jsonText.contains("\"cache_bytes\""))
        #expect(jsonText.contains("\"working_set_cap_bytes\""))
        #expect(jsonText.contains("\"macos_reserve_bytes\""))
        #expect(jsonText.contains("\"fixed_footprint_bytes\""))
        #expect(jsonText.contains("\"deterministic_arena\""))
        let decoded = try JSONDecoder().decode(ExpertCacheBudgetPlan.self, from: encoded)
        #expect(decoded == plan)
        #expect(plan.summary.contains("deterministic_arena"))

        var snapshot = ServerTelemetrySnapshot()
        snapshot.experts = ExpertTelemetry(
            cache: ExpertCacheStats(),
            capacityBytes: plan.cacheBytes.rawValue,
            layers: [],
            placement: ExpertPlacementStats(),
            budget: plan
        )
        let metrics = TelemetryExport.openMetrics(snapshot)
        #expect(metrics.contains("basalt_expert_cache_working_set_cap_bytes \(plan.workingSetCapBytes.rawValue)\n"))
        #expect(metrics.contains("basalt_expert_cache_fixed_footprint_bytes \(plan.fixedFootprintBytes.rawValue)\n"))
        #expect(metrics.contains("basalt_expert_cache_headroom_bytes \(plan.headroomBytes.rawValue)\n"))
        #expect(metrics.contains("basalt_expert_cache_macos_reserve_bytes \(plan.macOSReserveBytes.rawValue)\n"))
        #expect(metrics.contains("basalt_expert_cache_reclamation_expected_bytes \(plan.reclamationExpectedBytes.rawValue)\n"))
    }

    @Test("Streamed tiny MoE records deterministic budget breakdown in engine telemetry while preserving #957 placement parity")
    func streamedEngineTelemetryAndPlacementParity() async throws {
        let directory = try ExpertStreamingParityTests.source("qwen3_next")
        let profileURL = ExpertPlacementCoreTests.temporaryFile()
        defer {
            ExpertStreamingParityTests.removeGenerated(directory)
            try? FileManager.default.removeItem(at: profileURL.deletingLastPathComponent())
        }
        let resident = try await ExpertStreamingParityTests.outputs(
            try await loadModelContainer(from: directory, using: ByteTokenizerLoader())
        )
        let loaded = try #require(try await ExpertStreamingLoader.loadContainer(
            from: directory,
            streaming: ExpertStreaming(),
            tokenizerLoader: ByteTokenizerLoader()
        ))
        let engine = MLXInferenceEngine(EngineConfiguration(expertPlacement: ExpertPlacementSettings(profile: profileURL.path)))
        await engine.record(.loadStarted(path: directory.path))
        await engine.attach(loaded, facts: ModelFacts(), epoch: await engine.modelEpoch)
        await engine.startExpertPlacement(loaded, directory: directory, epoch: await engine.modelEpoch)

        let telemetry = try #require(await engine.expertTelemetry)
        let budget = try #require(telemetry.budget)
        #expect(budget.cacheBytes.rawValue == telemetry.capacityBytes)
        #expect(budget.cacheBytes > .zero && budget.source == .residentShareCap && !budget.usedExplicitOverride)
        #expect(telemetry.placement != nil)

        let streamed = try await ExpertStreamingParityTests.outputs(loaded)
        #expect(streamed.tokens == resident.tokens && streamed.logits == resident.logits)
        await engine.persistExpertProfile()
    }
}
