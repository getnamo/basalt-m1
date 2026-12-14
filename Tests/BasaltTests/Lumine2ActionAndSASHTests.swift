import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Lumine 2 profile, 5Hz/30Hz action-token parser, and MACaQ+PV-Tuning presets (#1187)")
struct Lumine2ActionAndPresetTests {
    @Test("LumineProfile resolves Lumine2 and Lumine2-EN variants, Qwen3.5 model types, thinking toggles, and JSON round-trip")
    func profileVariantsAndThinkingPolicy() throws {
        #expect(LumineProfile.supportedRepositories == ["LumineResearch/Lumine2", "LumineResearch/Lumine2-EN"])
        #expect(LumineProfile.supportedModelTypes == ["qwen3_5", "qwen3_5_text"])
        #expect(LumineVariant(identifier: "LumineResearch/Lumine2") == .lumine2)
        #expect(LumineVariant(identifier: "models--LumineResearch--Lumine2-EN") == .lumine2EN)
        #expect(LumineVariant(identifier: "mlx-community/Qwen3.5-9B-4bit") == nil)
        #expect(LumineProfile.matches(modelType: "qwen3_5", pathOrRepoID: "LumineResearch/Lumine2-EN"))
        #expect(!LumineProfile.matches(modelType: "qwen3_5", pathOrRepoID: "mlx-community/Qwen3.5-9B-4bit"))

        let thinkingOn = LumineProfile(variant: .lumine2, thinkingEnabled: true)
        #expect(thinkingOn.templateContext(for: .modelDefault).isEmpty)
        #expect(thinkingOn.templateContext(for: .disabled)["enable_thinking"] as? Bool == false)
        #expect(thinkingOn.templateContext(for: .effort("low"))["reasoning_effort"] as? String == "low")
        #expect(thinkingOn.templateContext(for: .effort("none"))["enable_thinking"] as? Bool == false)

        let thinkingOff = LumineProfile(variant: .lumine2EN, thinkingEnabled: false)
        #expect(thinkingOff.templateContext(for: .modelDefault)["enable_thinking"] as? Bool == false)
        #expect(thinkingOff.thinkingMarkers.open == ["<think>"])
        #expect(thinkingOff.thinkingMarkers.close == ["</think>"])

        let encoded = try JSONEncoder().encode(thinkingOff)
        let decoded = try JSONDecoder().decode(LumineProfile.self, from: encoded)
        #expect(decoded == thinkingOff)
    }

    @Test("LumineRecipeDescriptor provides MACaQ 4-bit + PV-Tuning plus optional Tucker3D-GaugeRoPE and zoned KV compose specs")
    func quantizationAndComposePresets() {
        let base = LumineRecipeDescriptor.recommended24GB
        #expect(base.quantizationTarget == .macaqAffine(bits: 4, groupSize: 64))
        #expect(base.convertArguments == ["--quantize", "macaq:affine:4:64", "--pv-tune", "--pv-tune-preset", "balanced"])
        #expect(base.serveArguments == ["--kv-bits", "k8v4", "--kv-zones"])
        #expect(base.estimatedPeakGB < Double(ComposeMemoryTier.gb24.workingSetGB))

        let tucker = LumineRecipeDescriptor.recommended24GBWithTucker3D
        #expect(tucker.kvStrategy.quantizationTarget == .tucker3dGaugeRoPE(latentHeads: 2, ropeRank: nil, valueRank: nil))
        #expect(tucker.serveArguments == ["--kv-bits", "tucker3d-gaugerope"])

        let zoned = LumineRecipeDescriptor.recommended24GBWithZonedKV
        #expect(zoned.kvStrategy.kvZones == KVZones(sinkTokens: 256, windowTokens: 2048, migrationStep: 256))
        #expect(zoned.serveArguments == ["--kv-bits", "k8v4", "--kv-zones"])

        let specialists = LumineProfile.composeSpecialists
        #expect(specialists.map(\.id) == ["24gb-agent-lumine2", "24gb-agent-lumine2-en"])
        for specialist in specialists {
            #expect(specialist.tier == .gb24)
            #expect(specialist.yaml.contains("source: \(specialist.primaryModel)"))
            #expect(specialist.yaml.contains("version: \"2.2\""))
            #expect(!specialist.yaml.contains("quantize:"))
            #expect(specialist.badges.contains("MACaQ+PV-Tune"))
            #expect(specialist.badges.contains("SASH KV"))
        }
    }

    @Test("Action parser decodes 5Hz frame / 30Hz sub-action sequences with named and positional arguments")
    func parsesMultiAction5Hz30HzSequence() throws {
        let stream = """
            <|action|>
            move(0.25, 0.50); click(left, 0.25, 0.50); key("w", down); scroll(0, -120); wait(); key(w, up);
            move(x=0.80, y=0.20); double_click(x=0.80, y=0.20); scroll(dy=-3, x=0.5, y=0.5); wait(duration=0.1)
            <|/action|>
            """
        let parsed = try LumineActionParser.parseTurn(stream, cadence: .standard)
        #expect(parsed.thinking == nil)
        #expect(parsed.actions.count == 10)
        #expect(parsed.frameBatches.count == 2)
        #expect(parsed.frameBatches[0].frameIndex == 0)
        #expect(parsed.frameBatches[0].actions.count == 6)
        #expect(abs(parsed.frameBatches[0].timestampSeconds - 0.0) < 1e-9)
        #expect(parsed.frameBatches[1].frameIndex == 1)
        #expect(parsed.frameBatches[1].actions.count == 4)
        #expect(abs(parsed.frameBatches[1].timestampSeconds - 0.2) < 1e-9)
        #expect(abs(parsed.actions[6].timestampSeconds - 0.2) < 1e-9)
        #expect(parsed.actions[0].action == .move(try LumineViewportPoint(x: 0.25, y: 0.50)))
        #expect(parsed.actions[1].action == .click(button: .left, at: try LumineViewportPoint(x: 0.25, y: 0.50)))
        #expect(parsed.actions[2].action == .key(code: "w", state: .down))
        #expect(parsed.actions[3].action == .scroll(dx: 0, dy: -120, at: nil))
        #expect(parsed.actions[7].action == .click(button: .doubleLeft, at: try LumineViewportPoint(x: 0.80, y: 0.20)))
    }

    @Test("Thinking extraction supports enabled, suppressed, prefill-closed, empty, and unclosed <think> turns")
    func thinkingExtractionModes() throws {
        let raw = "<think>Open inventory before clicking slot 3.</think>\nmove(0.4, 0.6); click(left)"
        let enabled = try LumineActionParser.parseTurn(raw, thinkingEnabled: true)
        #expect(enabled.thinking == "Open inventory before clicking slot 3.")
        #expect(enabled.actions.count == 2)

        let disabled = try LumineActionParser.parseTurn(raw, thinkingEnabled: false)
        #expect(disabled.thinking == nil)
        #expect(disabled.actions.count == 2)

        let prefillClosed = try LumineActionParser.parseTurn("Quick check</think>\nwait(0.05)", thinkingEnabled: true)
        #expect(prefillClosed.thinking == "Quick check")
        #expect(prefillClosed.actions == [LumineTimedAction(subActionIndex: 0, frameIndex: 0, timestampSeconds: 0, action: .wait(durationSeconds: 0.05))])

        let emptyThink = try LumineActionParser.parseTurn("<think>\n\n</think>wait()", thinkingEnabled: true)
        #expect(emptyThink.thinking == nil)
        #expect(emptyThink.actions.count == 1)

        #expect(throws: LumineActionError.unclosedThinkBlock) {
            _ = try LumineActionParser.parseTurn("<think>never closed")
        }
    }

    @Test("Coordinate validation rejects out-of-bounds under .reject, clamps under .clamp, and fails closed on non-finite or malformed tokens")
    func coordinateValidationAndMalformedRejection() throws {
        #expect(throws: LumineActionError.coordinateOutOfBounds(action: "move", axis: "x", value: 1.25)) {
            _ = try LumineActionParser.parseTurn("move(1.25, 0.5)", boundsMode: .reject)
        }
        #expect(throws: LumineActionError.coordinateOutOfBounds(action: "click", axis: "y", value: -0.1)) {
            _ = try LumineActionParser.parseTurn("click(left, 0.5, -0.1)", boundsMode: .reject)
        }

        let clamped = try LumineActionParser.parseTurn("move(-0.2, 1.4); click(right, 0.5, 0.5)", boundsMode: .clamp)
        #expect(clamped.actions[0].action == .move(try LumineViewportPoint(x: 0.0, y: 1.0)))
        #expect(clamped.actions[0].clampedCoordinates)
        #expect(!clamped.actions[1].clampedCoordinates)

        for nonFinite in ["move(nan, 0.5)", "move(0.5, inf)", "move(-inf, 0.5)"] {
            #expect(throws: LumineActionError.self) {
                _ = try LumineActionParser.parseTurn(nonFinite, boundsMode: .clamp)
            }
        }
        for malformed in ["fly(0.5)", "move(0.5)", "move(x=0.1, x=0.2)", "move(0.5, 0.5", "key(\"\")", "wait(-1)", "<|action|>move(0.5, 0.5)"] {
            #expect(throws: LumineActionError.self) {
                _ = try LumineActionParser.parseTurn(malformed)
            }
        }
        let oversizedJSON = Data(#"{"x": 1.5, "y": 0.5}"#.utf8)
        #expect(throws: LumineActionError.self) {
            _ = try JSONDecoder().decode(LumineViewportPoint.self, from: oversizedJSON)
        }
        #expect(throws: LumineActionError.invalidCadence(frameHz: 0, actionHz: 30)) {
            _ = try LumineCadence(frameHz: 0, actionHz: 30)
        }
    }
}

@Suite("Lumine 2 SASH two-timescale KV retention, 24 GB budget, and Qwen3.5 parity (#1187)")
struct Lumine2SASHRetentionTests {
    static func qwen35Geometry() throws -> KVCacheGeometry {
        let config: [String: Any] = [
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
        ]
        return try #require(KVCacheGeometry(config: config))
    }

    static func assertSpanPartition(_ plan: LumineSASHCompactionPlan, policy: LumineSASHPolicy) {
        #expect(plan.postCompactionTokens <= policy.targetResidentTokens)
        #expect(plan.postCompactionTokens + plan.evictedTokenCount == plan.preCompactionTokens)
        var covered = Array(repeating: 0, count: plan.preCompactionTokens)
        for span in plan.keptResidentSpans + plan.evictedResidentSpans {
            #expect(span.lowerBound >= 0)
            #expect(span.lowerBound < span.upperBound)
            #expect(span.upperBound <= plan.preCompactionTokens)
            for idx in span { covered[idx] += 1 }
        }
        #expect(covered.allSatisfy { $0 == 1 })
    }

    @Test("24 GB Mac budget planner computes bounded watermark, target, and byte ceiling for Qwen3.5-9B")
    func mac24GBBudgetSizing() throws {
        let geometry = try Self.qwen35Geometry()
        let weightsBytes = ByteCount(Int64(5.8 * 1_073_741_824.0))
        let policy = try LumineSASHBudget.policyForMac24GB(weightsBytes: weightsBytes, geometry: geometry, kvPrecision: .k8v4)
        #expect(policy.highWatermarkTokens <= 4096)
        #expect(policy.targetResidentTokens <= policy.highWatermarkTokens)
        #expect(policy.anchorTokenLimit < policy.targetResidentTokens)
        #expect(policy.estimatedBytes(forTokens: policy.highWatermarkTokens) <= policy.maxBudgetBytes)
        #expect(policy.maxBudgetBytes + weightsBytes <= LumineSASHBudget.mac24GBWorkingSetBytes)

        #expect(throws: BasaltError.self) {
            _ = try LumineSASHBudget.availableKVBytes(weightsBytes: ByteCount(20 * 1_073_741_824))
        }
    }

    @Test("Multi-second 5Hz/30Hz SASH rollout is deterministic, preserves anchor, and enforces exact sawtooth span partitions")
    func multiSecondRolloutSawtoothDeterminism() throws {
        let timescales = try LumineSASHTimescales(
            anchorTokenLimit: 64, keyframeStrideFrames: 5, maxKeyframeTokens: 120, recentWindowFrames: 4, maxRecentWindowTokens: 160
        )
        let policy = try LumineSASHPolicy(
            timescales: timescales, highWatermarkTokens: 480, targetResidentTokens: 344,
            maxBudgetBytes: ByteCount(16 * 1_048_576), bytesPerTokenEstimate: 16_384
        )
        func runRollout() throws -> (LumineSASHPlanner, [LumineSASHCompactionPlan]) {
            var planner = LumineSASHPlanner(policy: policy)
            try planner.appendAnchor(tokens: 64)
            var plans: [LumineSASHCompactionPlan] = []
            for frame in 0 ..< 45 {
                if let p = try planner.appendFrame(tokens: 32, timestampSeconds: Double(frame) * 0.2) {
                    Self.assertSpanPartition(p, policy: policy)
                    plans.append(p)
                }
                for sub in 0 ..< 6 {
                    let ts = Double(frame) * 0.2 + Double(sub) / 30.0
                    if let p = try planner.appendAction(tokens: 4, timestampSeconds: ts, frameIndex: frame) {
                        Self.assertSpanPartition(p, policy: policy)
                        plans.append(p)
                    }
                }
            }
            return (planner, plans)
        }
        let (firstPlanner, firstPlans) = try runRollout()
        let (secondPlanner, secondPlans) = try runRollout()
        #expect(firstPlanner == secondPlanner)
        #expect(firstPlans == secondPlans)
        #expect(firstPlans.count >= 4)
        #expect(firstPlanner.telemetry.withinBudget)
        #expect(firstPlanner.telemetry.anchorTokens == 64)
        #expect(firstPlanner.telemetry.keyframeTokens > 0)
        #expect(firstPlanner.telemetry.totalEvictedTokens > 1500)
        #expect(firstPlanner.segments.first?.residentRange == 0 ..< 64)
    }

    @Test("Negative token counts or non-finite timestamps fail closed in SASH planner")
    func sashPlannerRejectsInvalidInputs() throws {
        let timescales = try LumineSASHTimescales(anchorTokenLimit: 32, keyframeStrideFrames: 2, maxKeyframeTokens: 32, recentWindowFrames: 2, maxRecentWindowTokens: 64)
        let policy = try LumineSASHPolicy(timescales: timescales, highWatermarkTokens: 160, targetResidentTokens: 128, maxBudgetBytes: ByteCount(1_048_576), bytesPerTokenEstimate: 1024)
        var planner = LumineSASHPlanner(policy: policy)
        #expect(throws: BasaltError.self) { try planner.appendAnchor(tokens: -1) }
        #expect(throws: BasaltError.self) { try planner.appendAnchor(tokens: 33) }
        #expect(throws: BasaltError.self) { _ = try planner.appendFrame(tokens: 8, timestampSeconds: .nan) }
        #expect(throws: BasaltError.self) { _ = try planner.appendAction(tokens: 2, timestampSeconds: -0.5) }
    }

    @Test("LumineSASHKVCache preserves anchor MLX tensors across sawtooth compactions and maintains mask width")
    func mlxCacheCompactionPreservesAnchorAndBoundsLength() throws {
        let timescales = try LumineSASHTimescales(anchorTokenLimit: 4, keyframeStrideFrames: 3, maxKeyframeTokens: 4, recentWindowFrames: 2, maxRecentWindowTokens: 8)
        let policy = try LumineSASHPolicy(timescales: timescales, highWatermarkTokens: 20, targetResidentTokens: 16, maxBudgetBytes: ByteCount(1_048_576), bytesPerTokenEstimate: 1024)
        let cache = LumineSASHKVCache(policy: policy)
        let anchorK = MLXRandom.normal([1, 2, 4, 16], key: MLXRandom.key(11)).asType(.float16)
        let anchorV = MLXRandom.normal([1, 2, 4, 16], key: MLXRandom.key(12)).asType(.float16)
        _ = try cache.ingestAnchor(keys: anchorK, values: anchorV)
        for frame in 0 ..< 8 {
            let fk = MLXRandom.normal([1, 2, 3, 16], key: MLXRandom.key(UInt64(20 + frame))).asType(.float16)
            let fv = MLXRandom.normal([1, 2, 3, 16], key: MLXRandom.key(UInt64(40 + frame))).asType(.float16)
            let mask = cache.makeMask(n: 3, windowSize: nil, returnArray: true)
            let result = try cache.ingestFrame(keys: fk, values: fv, timestampSeconds: Double(frame) * 0.2)
            if case .array(let cols) = mask {
                #expect(cols.dim(-1) == result.keys.dim(2))
            }
            let ak = MLXRandom.normal([1, 2, 1, 16], key: MLXRandom.key(UInt64(60 + frame))).asType(.float16)
            let av = MLXRandom.normal([1, 2, 1, 16], key: MLXRandom.key(UInt64(80 + frame))).asType(.float16)
            _ = try cache.ingestAction(keys: ak, values: av, timestampSeconds: Double(frame) * 0.2 + 1.0 / 30.0, frameIndex: frame)
        }
        #expect(cache.evictedCount > 0)
        #expect(cache.storedCount <= policy.highWatermarkTokens)
        #expect(cache.offset == cache.storedCount + cache.evictedCount)
        let diff = abs(cache.state[0][.ellipsis, ..<4, 0...].asType(.float32) - anchorK.asType(.float32)).max().item(Float.self)
        #expect(diff == 0)

        let autoCache = LumineSASHKVCache(policy: policy)
        let prefillK = MLXRandom.normal([1, 2, 12, 16], key: MLXRandom.key(101)).asType(.float16)
        let prefillV = MLXRandom.normal([1, 2, 12, 16], key: MLXRandom.key(102)).asType(.float16)
        _ = autoCache.update(keys: prefillK, values: prefillV)
        for step in 0 ..< 16 {
            let tk = MLXRandom.normal([1, 2, 1, 16], key: MLXRandom.key(UInt64(110 + step))).asType(.float16)
            let tv = MLXRandom.normal([1, 2, 1, 16], key: MLXRandom.key(UInt64(130 + step))).asType(.float16)
            _ = autoCache.update(keys: tk, values: tv)
        }
        #expect(autoCache.evictedCount > 0)
        #expect(autoCache.storedCount <= policy.highWatermarkTokens)
        #expect(autoCache.offset == 28)
    }

    @Test("Qwen3.5 TinyModel with SASH cache matches stock decode when un-evicted and bounds KV under sawtooth eviction")
    func qwen35TinyModelParityAndBoundedDecode() throws {
        let model = try TinyModel.make(.qwen35)
        let prompt = LMInput(tokens: MLXArray((0 ..< 24).map { Int32(1 + $0 % 31) }))

        let noEvictPolicy = try LumineSASHPolicy(
            timescales: try LumineSASHTimescales(anchorTokenLimit: 8, keyframeStrideFrames: 4, maxKeyframeTokens: 32, recentWindowFrames: 8, maxRecentWindowTokens: 64),
            highWatermarkTokens: 256, targetResidentTokens: 200, maxBudgetBytes: ByteCount(4 * 1_048_576), bytesPerTokenEstimate: 1024
        )
        let stock = try greedyTokens(model, input: prompt, cache: try model.newCache(parameters: nil), maxTokens: 12)
        let unEvicted = try greedyTokens(
            model, input: prompt,
            cache: LumineSASHKVCache.replacingFullAttention(try model.newCache(parameters: nil), policy: noEvictPolicy),
            maxTokens: 12
        )
        #expect(stock.count == 12)
        #expect(unEvicted == stock)

        let tightPolicy = try LumineSASHPolicy(
            timescales: try LumineSASHTimescales(anchorTokenLimit: 6, keyframeStrideFrames: 2, maxKeyframeTokens: 6, recentWindowFrames: 3, maxRecentWindowTokens: 8),
            highWatermarkTokens: 24, targetResidentTokens: 20, maxBudgetBytes: ByteCount(1_048_576), bytesPerTokenEstimate: 1024
        )
        let sashCaches = LumineSASHKVCache.replacingFullAttention(try model.newCache(parameters: nil), policy: tightPolicy)
        let bounded = try greedyTokens(model, input: prompt, cache: sashCaches, maxTokens: 16)
        #expect(bounded.count == 16)
        let sashLayers = sashCaches.compactMap { $0 as? LumineSASHKVCache }
        #expect(!sashLayers.isEmpty)
        for layer in sashLayers {
            #expect(layer.evictedCount > 0)
            #expect(layer.storedCount <= tightPolicy.highWatermarkTokens)
            #expect(layer.offset == layer.storedCount + layer.evictedCount)
        }
    }

    func greedyTokens(_ model: any LanguageModel, input: LMInput, cache: [any KVCache], maxTokens: Int) throws -> [Int] {
        var iterator = try TokenIterator(input: input, model: model, cache: cache, parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0))
        var tokens: [Int] = []
        while let token = iterator.next() { tokens.append(token) }
        return tokens
    }
}
