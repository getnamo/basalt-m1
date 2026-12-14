import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltCloud
@testable import BasaltServer
@testable import BasaltUI
@testable import BasaltCLI

// Each test below pins one of the defects that made the previous adapter
// misbehave, so a regression fails here instead of six hours into a benchmark.

@Suite("Reasoning policy")
struct ReasoningPolicyTests {

    @Test("`none` disables thinking rather than being passed through as an effort level")
    func noneDisablesThinking() {
        #expect(ReasoningPolicy(rawValue: "none") == .disabled)
        #expect(ReasoningPolicy(rawValue: "off") == .disabled)
        #expect(ReasoningPolicy(rawValue: nil) == nil)
        #expect(ReasoningPolicy(rawValue: "medium") == .effort("medium"))
    }

    @Test("Qwen maps disabled onto enable_thinking, not reasoning_effort")
    func qwenDisabled() {
        let ctx = QwenProfile().templateContext(for: .disabled)
        #expect(ctx["enable_thinking"] as? Bool == false)
        #expect(ctx["reasoning_effort"] == nil)
    }

    @Test("Qwen forwards known effort levels verbatim")
    func qwenEffort() {
        let ctx = QwenProfile().templateContext(for: .effort("low"))
        #expect(ctx["reasoning_effort"] as? String == "low")
    }

    @Test("An unknown effort level falls back instead of raising in the template")
    func qwenUnknownEffort() {
        // The Jinja template calls raise_exception on anything outside the set,
        // which reaches the caller as an opaque 500.
        #expect(QwenProfile().templateContext(for: .effort("ultra")).isEmpty)
    }

    @Test("Gemma 4 thinking follows the policy through enable_thinking; the model default leaves the template alone")
    func gemmaSwitchesThinking() {
        #expect(GemmaProfile().templateContext(for: .modelDefault).isEmpty)
        #expect(GemmaProfile().templateContext(for: .disabled)["enable_thinking"] as? Bool == false)
        #expect(GemmaProfile().templateContext(for: .effort("low"))["enable_thinking"] as? Bool == true)
        #expect(GemmaProfile().defaultMinP == nil)
    }
}

@Suite("Profile selection")
struct ProfileRegistryTests {

    @Test("Qwen ids across releases and topologies all resolve to one profile")
    func qwenVariants() {
        // Qwen3.6 and 3.8 checkpoints both declare qwen3_5 upstream: the id names
        // the architecture family, not the release.
        for id in ["qwen3_5", "qwen3_5_moe", "qwen3_6", "qwen3_8", "qwen3_8_moe"] {
            #expect(ModelProfileRegistry.profile(forModelType: id).name == "qwen3.x")
        }
    }

    @Test("Gemma and unknown ids resolve correctly")
    func otherVariants() {
        #expect(ModelProfileRegistry.profile(forModelType: "gemma4").name == "gemma")
        #expect(ModelProfileRegistry.profile(forModelType: "olmo2").name == "generic")
        #expect(ModelProfileRegistry.profile(forModelType: nil).name == "generic")
    }
}

@Suite("Repetition guard")
struct RepetitionGuardTests {

    @Test("A verbatim loop is caught")
    func catchesLoop() {
        var guard_ = RepetitionGuard()
        let cycle = "    # Let's use a small step size for Integration. However, we can use the property that the sum of the series is:\n"
        var stopped = false
        for _ in 0..<40 where !stopped {
            stopped = guard_.shouldStop(after: cycle)
        }
        #expect(stopped, "459 lines of this is what Gemma4-12B actually emitted")
    }

    @Test("Ordinary prose is not flagged")
    func allowsProse() {
        var guard_ = RepetitionGuard()
        var stopped = false
        for i in 0..<80 where !stopped {
            stopped = guard_.shouldStop(after: "Line \(i): computing coefficient number \(i) using Simpson's rule over the interval.\n")
        }
        #expect(!stopped)
    }

    @Test("Short repetitive answers are left alone")
    func allowsShortRepeats() {
        var guard_ = RepetitionGuard()
        // Legitimately repetitive output below the minimum length, e.g. a grid.
        var stopped = false
        for _ in 0..<5 where !stopped {
            stopped = guard_.shouldStop(after: "0 0 0\n")
        }
        #expect(!stopped)
    }
}

@Suite("Repetition score R_t (#40)")
struct RepetitionScoreTests {

    @Test("R_t rises on a forming loop and reaches 1 where shouldStop fires")
    func risesOnLoop() {
        var guard_ = RepetitionGuard()
        let cycle = "    # Let's use a small step size for Integration. However, we can use the property that the sum of the series is:\n"
        let text = Array(String(repeating: cycle, count: 40))
        var scores: [Double] = []
        var stopped = false
        for start in stride(from: 0, to: text.count, by: 8) where !stopped {
            stopped = guard_.shouldStop(after: String(text[start..<min(start + 8, text.count)]))
            scores.append(guard_.score)
        }
        #expect(stopped)
        #expect(scores.last == 1)
        #expect(scores.contains { $0 > 0 && $0 < 1 }, "the score is continuous, not a second stop flag")
        #expect(zip(scores, scores.dropFirst()).allSatisfy { $0 <= $1 })
    }

    @Test("R_t stays 0 on ordinary prose")
    func zeroOnProse() {
        var guard_ = RepetitionGuard()
        for i in 0..<80 {
            _ = guard_.shouldStop(after: "Line \(i): computing coefficient number \(i) using Simpson's rule over the interval.\n")
            #expect(guard_.score == 0)
        }
    }

    @Test("Token R_t: a repeated cycle scores 1, distinct tokens 0, a second occurrence in between")
    func tokenScore() {
        let cycle = Array(100..<120)
        #expect(RepetitionGuard.score(tokens: Array(0..<200), probeSize: 16, threshold: 4) == 0)
        #expect(RepetitionGuard.score(tokens: Array(0..<50) + cycle + cycle, probeSize: 16, threshold: 4) == 1.0 / 3)
        #expect(RepetitionGuard.score(tokens: Array(repeating: cycle, count: 6).flatMap { $0 }, probeSize: 16, threshold: 4) == 1)
    }
}

@Suite("Ornith 1.5")
struct OrnithModelTests {
    /// Ornith ships as `qwen3_5` / `qwen3_5_moe`, so it must land on QwenProfile —
    /// its template takes the same `enable_thinking` knob and opens `<think>` itself.
    @Test("Ornith model types route to the Qwen profile")
    func testProfileRouting() {
        #expect(ModelProfileRegistry.profile(forModelType: "qwen3_5") is QwenProfile)
        #expect(ModelProfileRegistry.profile(forModelType: "qwen3_5_moe") is QwenProfile)
    }

    @Test("Catalog carries both Ornith 4-bit builds")
    func testCatalogEntries() {
        let ids = ModelDatabase.allModels.map(\.id)
        #expect(ids.contains("ornith-ai/Ornith-1.5-9B-MLX-4bit"))
        #expect(ids.contains("ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit"))
    }
}
