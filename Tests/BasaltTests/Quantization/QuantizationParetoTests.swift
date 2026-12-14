import Foundation
import Testing
@testable import BasaltCore

@Suite("Apple Silicon Quantization Pareto Core & Zero-Swap Watchdog (#1214)")
struct QuantizationParetoTests {
    private func makeSample(
        archetype: ParetoModelArchetype,
        method: QuantizationParetoMethod,
        memory: ParetoMemoryMetrics,
        quality: ParetoQualityMetrics,
        throughput: ParetoThroughputMetrics,
        modelID: String = "mlx-community/test-model"
    ) -> QuantizationParetoSample {
        QuantizationParetoSample(
            identity: ParetoSampleIdentity(
                modelID: modelID,
                archetype: archetype,
                method: method,
                timestampISO8601: "2026-12-09T03:00:00Z"
            ),
            memory: memory,
            quality: quality,
            throughput: throughput
        )
    }

    private func baselineQuality(ppl: Double, kl: Double, sqnr: Double = 24.0) -> ParetoQualityMetrics {
        ParetoQualityMetrics(
            weightSQNRdB: sqnr,
            wikiTextPPL: ppl,
            bpb: log2(max(ppl, 1.01)),
            logitKLDivergence: kl,
            top1Agreement: 0.94,
            passkeyRetention: 0.98
        )
    }

    private func baselineMemory(bpw: Double, ram: Double = 6.0, compressions: Int = 0, swapouts: Int = 0) -> ParetoMemoryMetrics {
        ParetoMemoryMetrics(
            effectiveBPW: bpw,
            residentRAMGiB: ram,
            ssdStreamedGB: 0.0,
            peakRSSGiB: ram + 0.5,
            vmCompressions: compressions,
            vmSwapouts: swapouts
        )
    }

    private func baselinePerf(tps: Double, prefill: Double = 600.0, ttft: Double = 45.0, mbu: Double = 75.0) -> ParetoThroughputMetrics {
        ParetoThroughputMetrics(
            decodeTokPerSec: tps,
            prefillTokPerSec: prefill,
            ttftMs: ttft,
            mbuPercent: mbu
        )
    }

    @Test("Pareto frontier filters strictly dominated points across all 4 model archetypes")
    func paretoFrontierAcrossAllArchetypes() throws {
        var samples: [QuantizationParetoSample] = []
        for archetype in ParetoModelArchetype.allCases {
            let tag = archetype.rawValue
            let fastLowBit = makeSample(
                archetype: archetype,
                method: .macaqVQ,
                memory: baselineMemory(bpw: 2.35, ram: 3.1),
                quality: baselineQuality(ppl: 9.4, kl: 0.085),
                throughput: baselinePerf(tps: 92.0),
                modelID: "goodmai/\(tag)-vq"
            )
            let balancedMXFP4 = makeSample(
                archetype: archetype,
                method: .mxfp4,
                memory: baselineMemory(bpw: 4.25, ram: 5.2),
                quality: baselineQuality(ppl: 7.6, kl: 0.025),
                throughput: baselinePerf(tps: 68.0),
                modelID: "goodmai/\(tag)-mxfp4"
            )
            let referenceBF16 = makeSample(
                archetype: archetype,
                method: .bf16,
                memory: baselineMemory(bpw: 16.0, ram: 18.0),
                quality: baselineQuality(ppl: 7.2, kl: 0.0),
                throughput: baselinePerf(tps: 24.0),
                modelID: "goodmai/\(tag)-bf16"
            )
            let dominatedRTN = makeSample(
                archetype: archetype,
                method: .affineRTN,
                memory: baselineMemory(bpw: 4.50, ram: 5.8),
                quality: baselineQuality(ppl: 8.3, kl: 0.060),
                throughput: baselinePerf(tps: 55.0),
                modelID: "goodmai/\(tag)-dominated"
            )
            samples.append(contentsOf: [dominatedRTN, referenceBF16, fastLowBit, balancedMXFP4])
        }

        let byArchetype = QuantizationParetoAnalyzer.paretoFrontiersByArchetype(samples: samples)
        for archetype in ParetoModelArchetype.allCases {
            let frontier = try #require(byArchetype[archetype])
            #expect(frontier.count == 3)
            #expect(frontier.map(\.method) == [.macaqVQ, .mxfp4, .bf16])
            #expect(!frontier.contains { $0.method == .affineRTN })
            #expect(frontier.allSatisfy { $0.archetype == archetype })
        }

        let klOnly = QuantizationParetoAnalyzer.paretoFrontier(
            samples: samples,
            archetype: .dense,
            objective: .logitKLDivergence
        )
        #expect(klOnly.map(\.method) == [.macaqVQ, .mxfp4, .bf16])
    }

    @Test("Zero-Swap Watchdog rejects vmCompressions > 0 or vmSwapouts > 0 and prevents dominator contamination")
    func zeroSwapWatchdogEnforcement() throws {
        let healthy = makeSample(
            archetype: .sparseMoEPLE,
            method: .hybridMoE,
            memory: baselineMemory(bpw: 3.10, ram: 14.2, compressions: 0, swapouts: 0),
            quality: baselineQuality(ppl: 8.1, kl: 0.04),
            throughput: baselinePerf(tps: 52.0),
            modelID: "goodmai/moe-healthy"
        )
        let compressedOnly = makeSample(
            archetype: .sparseMoEPLE,
            method: .pvTuning,
            memory: baselineMemory(bpw: 2.50, ram: 12.0, compressions: 4, swapouts: 0),
            quality: baselineQuality(ppl: 7.1, kl: 0.01),
            throughput: baselinePerf(tps: 80.0),
            modelID: "goodmai/moe-compressed"
        )
        let swappedOut = makeSample(
            archetype: .sparseMoEPLE,
            method: .nf4,
            memory: baselineMemory(bpw: 4.25, ram: 18.0, compressions: 0, swapouts: 2),
            quality: baselineQuality(ppl: 7.5, kl: 0.02),
            throughput: baselinePerf(tps: 40.0),
            modelID: "goodmai/moe-swapped"
        )

        #expect(QuantizationParetoAnalyzer.passesZeroSwap(healthy))
        #expect(!QuantizationParetoAnalyzer.passesZeroSwap(compressedOnly))
        #expect(!QuantizationParetoAnalyzer.passesZeroSwap(swappedOut))

        try QuantizationParetoAnalyzer.validateSample(healthy)
        #expect(throws: BasaltError.self) {
            try QuantizationParetoAnalyzer.validateSample(compressedOnly)
        }
        #expect(throws: BasaltError.self) {
            try QuantizationParetoAnalyzer.validateSample(swappedOut)
        }

        let frontier = QuantizationParetoAnalyzer.paretoFrontier(
            samples: [compressedOnly, swappedOut, healthy],
            archetype: .sparseMoEPLE
        )
        #expect(frontier == [healthy])
    }
}

extension QuantizationParetoTests {
    @Test("Fail-closed validation rejects NaN, Inf, and out-of-bounds metrics")
    func failClosedNonFiniteAndInvalidMetrics() {
        let valid = makeSample(
            archetype: .hybridRecurrent,
            method: .macaqHadamard,
            memory: baselineMemory(bpw: 3.52),
            quality: baselineQuality(ppl: 7.9, kl: 0.03),
            throughput: baselinePerf(tps: 64.0)
        )
        let nanPPL = makeSample(
            archetype: .hybridRecurrent,
            method: .sinq,
            memory: baselineMemory(bpw: 3.50),
            quality: baselineQuality(ppl: .nan, kl: 0.03),
            throughput: baselinePerf(tps: 65.0)
        )
        let infTPS = makeSample(
            archetype: .hybridRecurrent,
            method: .flatQuant,
            memory: baselineMemory(bpw: 3.50),
            quality: baselineQuality(ppl: 7.5, kl: 0.02),
            throughput: baselinePerf(tps: .infinity)
        )
        let negInfKL = makeSample(
            archetype: .hybridRecurrent,
            method: .macaqLV,
            memory: baselineMemory(bpw: 3.50),
            quality: baselineQuality(ppl: 7.5, kl: -.infinity),
            throughput: baselinePerf(tps: 66.0)
        )
        let badBounds = makeSample(
            archetype: .hybridRecurrent,
            method: .macaqProcrustes,
            memory: baselineMemory(bpw: 0.0, compressions: -1),
            quality: baselineQuality(ppl: 7.5, kl: 0.02),
            throughput: baselinePerf(tps: 66.0, mbu: 112.0),
            modelID: "  "
        )

        for bad in [nanPPL, infTPS, negInfKL, badBounds] {
            #expect(!QuantizationParetoAnalyzer.isFiniteAndValid(bad))
            #expect(!QuantizationParetoAnalyzer.isAdmissible(bad))
            #expect(throws: BasaltError.self) {
                try QuantizationParetoAnalyzer.validateSample(bad)
            }
        }

        let frontier = QuantizationParetoAnalyzer.paretoFrontier(
            samples: [nanPPL, infTPS, negInfKL, badBounds, valid],
            archetype: .hybridRecurrent
        )
        #expect(frontier == [valid])
    }
}

extension QuantizationParetoTests {
    @Test("All 13 QuantizationParetoMethod cases, 4 archetypes, and QuantizationParetoSample round-trip cleanly via Codable")
    func codableRoundTripsAndMatrixCoverage() throws {
        #expect(QuantizationParetoMethod.allCases.count == 13)
        #expect(ParetoModelArchetype.allCases.count == 4)

        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        for method in QuantizationParetoMethod.allCases {
            let encoded = try encoder.encode(method)
            let decoded = try decoder.decode(QuantizationParetoMethod.self, from: encoded)
            #expect(decoded == method)
            #expect(!method.displayName.isEmpty)
        }

        let sample = makeSample(
            archetype: .visionMultimodal,
            method: .nvfp4,
            memory: baselineMemory(bpw: 4.50, ram: 7.2),
            quality: baselineQuality(ppl: 6.8, kl: 0.019),
            throughput: baselinePerf(tps: 58.4),
            modelID: "mlx-community/vlm,test\"quoted\""
        )
        let roundTrip = try decoder.decode(QuantizationParetoSample.self, from: encoder.encode(sample))
        #expect(roundTrip == sample)
    }

    @Test("JSONL, CSV, Markdown, Site Chart JSON, and HF Dataset Card exports are deterministic across input permutations")
    func deterministicCanonicalExports() throws {
        let s1 = makeSample(
            archetype: .dense,
            method: .macaqHadamard,
            memory: baselineMemory(bpw: 3.52, ram: 4.1),
            quality: baselineQuality(ppl: 8.2, kl: 0.045),
            throughput: baselinePerf(tps: 79.0),
            modelID: "goodmai/dense,1"
        )
        let s2 = makeSample(
            archetype: .dense,
            method: .mxfp4,
            memory: baselineMemory(bpw: 4.25, ram: 4.9),
            quality: baselineQuality(ppl: 7.4, kl: 0.021),
            throughput: baselinePerf(tps: 65.0),
            modelID: "goodmai/dense-2"
        )
        let rejected = makeSample(
            archetype: .visionMultimodal,
            method: .affineRTN,
            memory: baselineMemory(bpw: 4.25, ram: 9.0, compressions: 3, swapouts: 1),
            quality: baselineQuality(ppl: 8.9, kl: 0.070),
            throughput: baselinePerf(tps: 30.0),
            modelID: "goodmai/vlm-swap"
        )

        let orderA = [s1, s2, rejected]
        let orderB = [rejected, s2, s1]

        let jsonlA = try QuantizationParetoAnalyzer.renderJSONL(orderA)
        let jsonlB = try QuantizationParetoAnalyzer.renderJSONL(orderB)
        #expect(jsonlA == jsonlB)
        #expect(jsonlA.split(separator: "\n").count == 3)

        let csvA = QuantizationParetoAnalyzer.renderCSV(orderA)
        let csvB = QuantizationParetoAnalyzer.renderCSV(orderB)
        #expect(csvA == csvB)
        #expect(csvA.contains("\"goodmai/dense,1\""))
        #expect(csvA.contains(",false,"))

        let mdA = QuantizationParetoAnalyzer.renderMarkdownScorecard(samples: orderA, hardwareLabel: "Apple M4 Max")
        let mdB = QuantizationParetoAnalyzer.renderMarkdownScorecard(samples: orderB, hardwareLabel: "Apple M4 Max")
        #expect(mdA == mdB)
        #expect(mdA.contains("## Dense Frontier"))
        #expect(mdA.contains("## Zero-Swap Watchdog Disqualifications"))

        let siteA = try QuantizationParetoAnalyzer.renderSiteChartJSON(samples: orderA, hardwareLabel: "Apple M4 Max")
        let siteB = try QuantizationParetoAnalyzer.renderSiteChartJSON(samples: orderB, hardwareLabel: "Apple M4 Max")
        #expect(siteA == siteB)
        let decodedSite = try JSONDecoder().decode(ParetoSiteChartPayload.self, from: Data(siteA.utf8))
        #expect(decodedSite.studyID == "apple-silicon-quantization-pareto-2026")
        #expect(decodedSite.zeroSwapRequired)

        let hfA = QuantizationParetoAnalyzer.renderHFDatasetCard(samples: orderA, hardwareLabel: "Apple M4 Max")
        let hfB = QuantizationParetoAnalyzer.renderHFDatasetCard(samples: orderB, hardwareLabel: "Apple M4 Max")
        #expect(hfA == hfB)
        #expect(hfA.contains("goodmai/apple-silicon-quantization-pareto-2026"))
        #expect(hfA.contains("license: apache-2.0"))
    }
}
