import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Expert arena sizing: reclaimable file-cache invariance, KV agreement, and tight-headroom cap (#925)")
struct ExpertArenaStabilizationTests {
    private func gib(_ value: Double) -> ByteCount {
        ByteCount(Int64((value * Double(ExpertArenaPlanner.gib)).rounded()))
    }

    @Test("Reclaimable memory excludes non-purgeable app, wired, and compressed pages while counting active file cache as available")
    func reclaimableMemoryInvariantToFileCache() {
        let pageSize: Int64 = 16_384
        let totalRAM = 24 * ExpertArenaPlanner.gib
        let pagesPerGiB = ExpertArenaPlanner.gib / pageSize
        let pages = ExpertArenaHost.VMPageCounts(
            internalPages: 4 * pagesPerGiB,
            purgeablePages: pagesPerGiB / 2,
            wiredPages: 2 * pagesPerGiB,
            compressedPages: pagesPerGiB / 2
        )
        let reclaimable = ExpertArenaHost.reclaimableBytes(totalRAM: totalRAM, pageSize: pageSize, pages: pages)
        #expect(reclaimable == 18 * ExpertArenaPlanner.gib)

        let hyHost = ExpertArenaHost(
            totalRAMBytes: ByteCount(totalRAM),
            availableMemoryBytes: ByteCount(reclaimable),
            metalWorkingSetBytes: gib(18)
        )
        let cache = ExpertStreamingLoader.automaticCache(denseWeights: gib(2.34), expertBytes: gib(14.9), host: hyHost)
        #expect(cache == gib(10.5))
    }

    @Test("Reclaimable memory clamps overflow, negative counts, and purgeable exceeding internal pages safely")
    func reclaimableMemoryEdgeCases() {
        let pageSize: Int64 = 16_384
        let totalRAM = 24 * ExpertArenaPlanner.gib
        let purgeExceedsInternal = ExpertArenaHost.VMPageCounts(
            internalPages: 100, purgeablePages: 500, wiredPages: 0, compressedPages: 0
        )
        #expect(ExpertArenaHost.reclaimableBytes(totalRAM: totalRAM, pageSize: pageSize, pages: purgeExceedsInternal) == totalRAM)

        let saturated = ExpertArenaHost.VMPageCounts(
            internalPages: Int64.max / 2, purgeablePages: 0, wiredPages: Int64.max / 2, compressedPages: 10
        )
        #expect(ExpertArenaHost.reclaimableBytes(totalRAM: totalRAM, pageSize: pageSize, pages: saturated) == 0)
        #expect(ExpertArenaHost.reclaimableBytes(totalRAM: 0, pageSize: pageSize, pages: purgeExceedsInternal) == 0)
        #expect(ExpertArenaHost.reclaimableBytes(totalRAM: totalRAM, pageSize: 0, pages: purgeExceedsInternal) == 0)
    }

    @Test("When stepped arena is zero under tight headroom, resolvedCacheBytes never falls back to an uncapped 25% share")
    func plannedZeroNeverFallsBackToUncappedShare() {
        let host = ExpertArenaHost(totalRAMBytes: gib(24), availableMemoryBytes: gib(18), metalWorkingSetBytes: gib(18))
        let dense = gib(12.25)
        let experts = gib(76.0)
        let resolved = ExpertStreaming().resolvedCacheBytes(denseWeights: dense, expertBytes: experts, kvBytes: .zero, host: host)
        let expectedHeadroom = gib(14.0) - dense - ExpertStreaming.defaultStreamingScratchBytes
        #expect(resolved == expectedHeadroom)
        #expect(resolved < ExpertStreaming().cache(forExperts: experts))

        let overCap = ExpertStreaming().resolvedCacheBytes(denseWeights: gib(14.0), expertBytes: experts, kvBytes: .zero, host: host)
        #expect(overCap == .zero)
    }

    @Test("Loader automaticCache and admission ExpertStreamingFootprint agree when non-zero KV bytes are estimated from config.json")
    func loaderAndAdmissionAgreeWithNonZeroKV() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "arena-kv-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let configJSON = Data(#"{"model_type":"qwen3_moe","num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,"hidden_size":4096,"head_dim":128}"#.utf8)
        try configJSON.write(to: dir.appending(component: "config.json"))

        let kvBytes = ModelFitAnalyzer.estimatedKVBytes(directory: dir)
        #expect(kvBytes > .zero)
        let kvQ4 = ModelFitAnalyzer.estimatedKVBytes(directory: dir, kvPrecision: .q4)
        #expect(kvQ4 > .zero && kvQ4 < kvBytes)

        let host = ExpertArenaHost(totalRAMBytes: gib(24), availableMemoryBytes: gib(18), metalWorkingSetBytes: gib(18))
        let loaderCache = ExpertStreamingLoader.automaticCache(
            denseWeights: gib(2.34), expertBytes: gib(30.0), kvBytes: kvBytes, host: host
        )
        let footprint = try #require(ExpertStreamingFootprint(
            residentWeights: gib(2.34), expertBytes: gib(30.0), kv: kvBytes, host: host, streaming: ExpertStreaming()
        ))
        #expect(loaderCache == footprint.expertCache)
        #expect(loaderCache + gib(2.34) + kvBytes <= gib(14.0))
    }

    @Test("Derived scratch scales proportionally for small models, matches 0.75 GiB at 24 GiB streaming, and doubles for 96 GiB+ 4096-token chunks")
    func derivedScratchAndSSDResidentClamping() {
        let host24 = ExpertArenaHost(totalRAMBytes: gib(24), availableMemoryBytes: gib(18), metalWorkingSetBytes: gib(18))
        let host96 = ExpertArenaHost(totalRAMBytes: gib(96), availableMemoryBytes: gib(80), metalWorkingSetBytes: gib(72))

        let tinyScratch = ExpertStreaming.derivedScratchBytes(denseWeights: ByteCount(32 << 20), expertBytes: ByteCount(64 << 20), host: host24)
        #expect(tinyScratch == ByteCount(24 << 20) && tinyScratch < ExpertStreaming.defaultStreamingScratchBytes)

        let hyScratch = ExpertStreaming.derivedScratchBytes(denseWeights: gib(2.34), expertBytes: gib(14.9), host: host24)
        #expect(hyScratch == ExpertStreaming.defaultStreamingScratchBytes)

        let largeChunkScratch = ExpertStreaming.derivedScratchBytes(denseWeights: gib(6.0), expertBytes: gib(40.0), host: host96)
        #expect(largeChunkScratch == ByteCount(Int64(Double(ExpertArenaPlanner.gib) * 1.5)))

        let ssdTight = ExpertStreamingLoader.CapacityInputs(
            denseWeights: gib(12.25),
            expertBytes: gib(40.0),
            kvBytes: .zero,
            ssdResident: gib(1.0),
            maxLayerExpertBytes: ByteCount(64 << 20)
        )
        let resolvedSSD = ExpertStreamingLoader.resolveCapacity(inputs: ssdTight, streaming: ExpertStreaming(), host: host24)
        let maxPossibleHeadroom = gib(14.0) - gib(12.25) - ExpertStreaming.defaultStreamingScratchBytes
        #expect(resolvedSSD > .zero && resolvedSSD <= maxPossibleHeadroom)
    }

    @Test("Post-load reconciliation recovers reclaimed file-cache headroom and shrinks when dense allocations expand")
    func postLoadReconciliationAdaptsToActualFootprint() {
        let inputs = ExpertStreamingLoader.CapacityInputs(
            denseWeights: gib(2.34),
            expertBytes: gib(14.9),
            kvBytes: gib(0.4),
            ssdResident: .zero,
            maxLayerExpertBytes: ByteCount(128 << 20)
        )
        let reclaimedHost = ExpertArenaHost(totalRAMBytes: gib(24), availableMemoryBytes: gib(15.66), metalWorkingSetBytes: gib(18))
        let reconciledNormal = ExpertStreamingLoader.reconcilePostLoadCapacity(
            inputs: inputs,
            streaming: ExpertStreaming(),
            postLoadHost: reclaimedHost,
            activeDeltaBytes: gib(2.34).rawValue
        )
        #expect(reconciledNormal == gib(10.5))

        let inflatedHost = ExpertArenaHost(totalRAMBytes: gib(24), availableMemoryBytes: gib(13.5), metalWorkingSetBytes: gib(18))
        let reconciledInflated = ExpertStreamingLoader.reconcilePostLoadCapacity(
            inputs: inputs,
            streaming: ExpertStreaming(),
            postLoadHost: inflatedHost,
            activeDeltaBytes: gib(4.5).rawValue
        )
        #expect(reconciledInflated < reconciledNormal)

        let explicitOverride = ExpertStreamingLoader.reconcilePostLoadCapacity(
            inputs: inputs,
            streaming: ExpertStreaming(cacheBytes: gib(6.0)),
            postLoadHost: inflatedHost,
            activeDeltaBytes: gib(4.5).rawValue
        )
        #expect(explicitOverride == gib(6.0))
    }

    @Test("Speculative prefetch slots are preserved ahead of cold decayed demand slots on 512-expert flat routing (#925)")
    func speculativeSlotsOutliveDecayedColdDemandSlots() throws {
        var table = ExpertSlotTable(slots: 4)
        let coldOpt = table.place([1, 2])
        let coldPlace = try #require(coldOpt)
        #expect(coldPlace.misses == 2)
        for step in 0 ..< 20 {
            let hotId = 100 + (step % 2)
            _ = table.place([hotId])
        }
        let specOpt = table.place([401], prefetch: true, speculative: true)
        let specPlace = try #require(specOpt)
        #expect(specPlace.loads.count == 1 && table.slot(of: 401) != nil)

        let missOpt = table.place([450])
        let nextMiss = try #require(missOpt)
        #expect(nextMiss.evictions == 1)
        #expect(table.slot(of: 401) != nil)
        #expect(table.slot(of: 100) != nil && table.slot(of: 101) != nil)

        let hitOpt = table.place([401])
        let specHit = try #require(hitOpt)
        #expect(specHit.misses == 0 && specHit.prefetchHits == 1)
    }
}
