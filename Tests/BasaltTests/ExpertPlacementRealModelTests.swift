import Foundation
import Testing
import MLX
@testable import BasaltCore
@testable import BasaltInference

@Suite("Expert placement on a real streamed MoE: no profile, a learning run, and a launch pre-warmed from its profile, over one multi-turn agent session (#957)", .serialized)
struct ExpertPlacementRealModelTests {
    static var env: [String: String] { ProcessInfo.processInfo.environment }

    static var modelPath: String? {
        guard env["BASALT_E2E"] == "1" else { return nil }
        return env["BASALT_E2E_EXPERT_PLACEMENT_MODEL_PATH"].map(GoldenLogitsRealModelTests.path)
    }

    static func number(_ key: String, _ fallback: Int) -> Int { Int(env[key] ?? "") ?? fallback }

    static let followUps = [
        "Now add a method that returns the keys from most to least recently used.",
        "Explain the time complexity of each operation in two sentences.",
        "Rename the class to BoundedCache and show only the changed lines.",
        "Add a test for the eviction order after three inserts into a cache of capacity two.",
    ]

    struct Session {
        var texts: [String] = []
        var coldTTFT = 0.0
        var coldDecode = 0.0
        var steadyDecode: [Double] = []
        var cache: ExpertCacheStats?
        var placement: ExpertPlacementStats?

        var steady: Double { steadyDecode.isEmpty ? 0 : steadyDecode.reduce(0, +) / Double(steadyDecode.count) }

        var summary: String {
            String(
                format: "cold ttft %.2f s, first-turn decode %.2f tok/s, steady decode %.2f tok/s over %d turns, %@, placement %@",
                coldTTFT, coldDecode, steady, steadyDecode.count, cache?.summary ?? "no expert cache",
                placement.map { "steps \($0.steps), swaps \($0.swaps) (\(String(format: "%.2f", $0.swapsPerStep))/step), profile loaded \($0.profileLoaded), warmed \($0.profileWarmed)" } ?? "off")
        }
    }

    static func session(_ placement: ExpertPlacementSettings?, path: String, label: String, log: ModelRunLog) async throws -> Session {
        Memory.clearCache()
        let engine = MLXInferenceEngine(EngineConfiguration(expertStreaming: Qwen3NextAgentTurnsRealModelTests.streaming, expertPlacement: placement))
        try await log.step("\(label) load") { try await engine.load(modelPath: path) }
        var messages = [GoldenPrompt.user(Qwen3NextAgentTurnsRealModelTests.longPrompt)]
        var result = Session()
        for turn in 0 ..< number("BASALT_E2E_EXPERT_PLACEMENT_TURNS", 20) {
            let request = GenerationRequest(
                prompt: "", maxTokens: number("BASALT_E2E_EXPERT_PLACEMENT_TOKENS", 100), temperature: 0, messages: messages).withCacheKey("placement")
            let response = try await log.step("\(label) turn \(turn + 1)") { try await engine.generate(request: request) }
            if turn == 0 {
                (result.coldTTFT, result.coldDecode) = (response.timeToFirstToken, response.tokensPerSecond)
            } else {
                result.steadyDecode.append(response.tokensPerSecond)
            }
            result.texts.append(response.generatedText)
            messages += [ChatMessageInput(role: .assistant, text: response.generatedText), GoldenPrompt.user(followUps[turn % followUps.count])]
        }
        let telemetry = await engine.expertTelemetry
        (result.cache, result.placement) = (telemetry?.cache, telemetry?.placement)
        await engine.unload()
        log.record(label, result.summary)
        return result
    }

    @Test("Greedy text is identical in every turn with no profile, while learning one, and pre-warmed from it; cold-start TTFT, first-turn and steady decode are logged with the 10% GO rule",
          .enabled(if: modelPath != nil, "set BASALT_E2E=1 and BASALT_E2E_EXPERT_PLACEMENT_MODEL_PATH"))
    func profileAgainstColdCache() async throws {
        let path = try #require(Self.modelPath)
        let log = try await ModelRunLog("expert-placement", modelPath: path)
        defer { log.releaseGPU() }
        let folder = FileManager.default.temporaryDirectory.appending(component: "expert-placement-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let settings = ExpertPlacementSettings(profile: folder.appending(component: "profile.json").path)
        let none = try await Self.session(nil, path: path, label: "no profile", log: log)
        let learning = try await Self.session(settings, path: path, label: "learning", log: log)
        let warmed = try await Self.session(settings, path: path, label: "profile", log: log)
        let ttftGain = none.coldTTFT / max(warmed.coldTTFT, 1e-3) - 1
        let steadyGain = warmed.steady / max(none.steady, 1e-3) - 1
        let go = ttftGain >= 0.10 || steadyGain >= 0.10
        log.record(go ? "GO" : "NO-GO", String(
            format: "cold ttft %.1f%% faster, first-turn decode %.2f against %.2f tok/s, steady decode %+.1f%% (learning run steady %.2f tok/s)",
            ttftGain * 100, warmed.coldDecode, none.coldDecode, steadyGain * 100, learning.steady))
        #expect(learning.texts == none.texts)
        #expect(warmed.texts == none.texts)
        #expect(warmed.placement?.profileLoaded == true)
    }
}
