import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Phase sensitivity of chunked KV compressors on a real model: answer log-probability and greedy accuracy against the needle's offset inside the compression chunk, with fp16 on the same prompt as the control (#1001)", .serialized)
struct KVPhaseSensitivityRealModelTests {
    static var env: [String: String] { ProcessInfo.processInfo.environment }

    static var modelPath: String? {
        guard env["BASALT_E2E"] == "1", let entry = env["BASALT_E2E_PHASE_MODEL"] else { return nil }
        return GoldenLogitsRealModelTests.path(entry)
    }

    static var modes: [KVPhaseMode] {
        guard let picked = env["BASALT_PHASE_MODES"] else { return KVPhaseMode.allCases }
        let names = picked.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        return KVPhaseMode.allCases.filter { names.contains($0.rawValue) }
    }

    static var design: KVPhaseDesign {
        var picked = KVPhaseDesign()
        if let length = env["BASALT_PHASE_CONTEXT"].flatMap({ Int($0) }) { picked.length = length }
        if let bins = env["BASALT_PHASE_BINS"].flatMap({ Int($0) }) { picked.bins = bins }
        if let keys = env["BASALT_PHASE_KEYS"].flatMap({ Int($0) }) { picked.keys = keys }
        if let depths = env["BASALT_PHASE_DEPTHS"] {
            picked.depths = depths.split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
        }
        return picked
    }

    static func corpus() throws -> String? {
        try env["BASALT_PHASE_CORPUS"].map { try String(contentsOfFile: $0, encoding: .utf8) }
    }

    struct Sweep: Sendable {
        let mode: KVPhaseMode
        let design: KVPhaseDesign
        let corpus: String?
        let log: ModelRunLog

        func unfit(path: String) -> String? {
            guard let geometry = KVCacheGeometry.load(modelDirectory: URL(fileURLWithPath: path)) else { return nil }
            let room = PromptCacheBudget.gpuWorkingSet().rawValue - Int64(Memory.activeMemory)
            let held = geometry.bytes(tokens: TokenCount(design.length)).rawValue
            log.record("fit", "mode=\(mode) context=\(design.length) fp16KVBytes=\(held) roomAfterWeights=\(room)")
            return held > room ? "an fp16 KV cache of \(held) B for \(design.length) tokens exceeds the \(room) B left after the weights" : nil
        }

        func layout(_ container: ModelContainer) async throws -> KVPhaseLayout {
            try await log.step("layout mode=\(mode) context=\(design.length)") {
                try await container.perform { (context: ModelContext) -> KVPhaseLayout in
                    try KVPhaseHarness.layout(mode, design: design, corpus: corpus, context: context)
                }
            }
        }

        func cells(_ specs: [KVPhaseCellSpec], container: ModelContainer) async -> (cells: [KVPhaseCell], failures: Int) {
            var cells: [KVPhaseCell] = []
            var failures = 0
            for spec in specs {
                do {
                    let cell = try await container.perform { (context: ModelContext) -> KVPhaseCell in
                        try KVPhaseHarness.cell(spec, mode: mode, design: design, corpus: corpus, context: context)
                    }
                    cells.append(cell)
                    log.record("cell", cell.line)
                } catch {
                    failures += 1
                    log.record("FAIL cell", "mode=\(mode) depth=\(spec.depth) key=\(spec.key) bin=\(spec.requested.bin) token=\(spec.requested.token): \(error)")
                }
            }
            return (cells, failures)
        }

        func write(_ layout: KVPhaseLayout?, cells: [KVPhaseCell], refusal: String?) throws -> KVPhaseSummary? {
            let summary = cells.isEmpty ? nil : KVPhaseSummary(cells, bins: design.bins, isReference: mode == .fp16)
            let logs = log.url.deletingLastPathComponent()
            let chunks = (layout?.chunks.ranges ?? []).map { [$0.lowerBound, $0.upperBound] }
            let report = KVPhaseReport(
                model: log.model, commit: ModelRunLog.output("/usr/bin/git", ["-C", logs.deletingLastPathComponent().path, "rev-parse", "HEAD"]),
                mode: mode.rawValue, contextTokens: design.length, bins: design.bins, depths: design.depths, keys: design.pickedKeys,
                refusal: refusal, chunks: chunks, prefillForwards: layout?.updates ?? [], peakMemoryBytes: Memory.peakMemory,
                cells: cells, summary: summary)
            let stamp = Date().ISO8601Format().replacingOccurrences(of: ":", with: "")
            let url = logs.appendingPathComponent("kv-phase-\(log.model.replacingOccurrences(of: "/", with: "_"))-\(mode)-\(stamp).json")
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
            try encoder.encode(report).write(to: url, options: .atomic)
            if let refusal { log.record("result", "PHASE mode=\(mode) refused: \(refusal) json=\(url.path)") }
            if let summary {
                let idle = cells.count(where: { $0.engaged == 0 })
                log.record("summary", "PHASE mode=\(mode) cells=\(cells.count) placed=\(summary.placedCells) notEngaged=\(idle) logprob[\(summary.logProbability.line)] accuracy[\(summary.accuracy.line)] meanAnswerKL=\(String(format: "%.4f", summary.meanAnswerKL)) verdict=\(summary.isPhaseSensitive ? "phase-sensitive" : "flat") peak_mb=\(Memory.peakMemory / 1_048_576) json=\(url.path)")
            }
            return summary
        }
    }

    @Test("One KV mode on the model in BASALT_E2E_PHASE_MODEL: every phase bin at each depth and key, scored against fp16 on the same prompt, with one log line per cell, a summary line with swing, held-out interval, fp16 ratio and verdict, and a JSON file under logs/; a mode the model would bypass is logged as a refusal",
          .enabled(if: modelPath != nil, "set BASALT_E2E=1 and BASALT_E2E_PHASE_MODEL=<repo id or path>"), arguments: modes)
    func sweep(mode: KVPhaseMode) async throws {
        let path = try #require(Self.modelPath)
        let log = try await ModelRunLog("kv-phase-sensitivity", modelPath: path)
        defer { log.releaseGPU() }
        let corpus = try Self.corpus()
        let runner = Sweep(mode: mode, design: Self.design, corpus: corpus, log: log)
        let engine = MLXInferenceEngine(EngineConfiguration(gpuCacheLimit: 0))
        try await log.step("load mode=\(mode)") { try await engine.load(modelPath: path) }
        let container = try #require(await engine.container)
        log.record("design", "mode=\(mode) context=\(runner.design.length) bins=\(runner.design.bins) depths=\(runner.design.depths) keys=\(runner.design.pickedKeys) filler=\(corpus == nil ? "built-in sentences" : "corpus") prompt=raw completion without a chat template, so no thinking")
        let bypassed = try await container.perform { (context: ModelContext) -> String? in try mode.refusal(context.model) }
        if let refusal = bypassed ?? runner.unfit(path: path) {
            _ = try runner.write(nil, cells: [], refusal: refusal)
            return
        }
        Memory.peakMemory = 0
        let layout = try await runner.layout(container)
        let specs = runner.design.specs(layout.chunks)
        log.record("layout", "mode=\(mode) \(layout.line) cells=\(specs.count)")
        guard !specs.isEmpty else {
            _ = try runner.write(layout, cells: [], refusal: "no chunk of at least \(runner.design.bins) tokens formed in a \(runner.design.length)-token prompt")
            return
        }
        let (cells, failures) = await runner.cells(specs, container: container)
        let summary = try runner.write(layout, cells: cells, refusal: nil)
        #expect(failures == 0, "see \(log.url.path)")
        #expect(cells.count == specs.count)
        #expect(cells.allSatisfy { abs($0.firstDigit - $0.requested.token) <= 1 })
        #expect(cells.allSatisfy { cell in cell.achieved.map { abs($0.offset - cell.requested.offset) <= 1 } == true })
        #expect(summary?.logProbability.controlSwing.isFinite == true)
    }
}
