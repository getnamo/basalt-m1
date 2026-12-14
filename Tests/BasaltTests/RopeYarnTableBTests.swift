import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("YaRN Table B preflight: hybrid KV memory, prefill cap projection, and effective context (#729)")
struct RopeYarnPreflightTests {
    static let giB: Int64 = 1_073_741_824

    static var qwen38Config: [String: Any] {
        [
            "model_type": "qwen3_5",
            "text_config": [
                "model_type": "qwen3_5_text",
                "num_hidden_layers": 64,
                "full_attention_interval": 4,
                "layer_types": (0 ..< 64).map { ($0 + 1) % 4 == 0 ? "full_attention" : "linear_attention" },
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "hidden_size": 5120,
                "max_position_embeddings": 262_144,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
            ] as [String: Any],
        ]
    }

    @Test("Qwen3.8-27B profile parses from config.json with 16 full-attention layers, 4 KV heads, headDim 256, 262144 native context, and 48-layer linear GDN state")
    func qwen38ProfileParsing() throws {
        let parsed = try #require(RopeYarnPreflight.ModelProfile(config: Self.qwen38Config))
        #expect(parsed == .qwen38_27B)
        #expect(parsed.totalLayers == 64)
        #expect(parsed.fullAttentionLayers == 16)
        #expect(parsed.numKVHeads == 4)
        #expect(parsed.headDim == 256)
        #expect(parsed.baseMaxPositionEmbeddings == 262_144)
        #expect(parsed.fixedStateBytes == ByteCount(153_944_064))
        #expect(parsed.quantizedGroupSize == 64)
        #expect(parsed.canQuantizeHeads)
        #expect(parsed.fullAttentionFraction == 0.25)

        let derived = try #require(RopeYarnPreflight.ModelProfile(config: [
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "hidden_size": 64,
            "max_position_embeddings": 1024,
        ]))
        #expect(derived.headDim == 16 && derived.numKVHeads == 4 && derived.fullAttentionLayers == 4)
        #expect(!derived.canQuantizeHeads)
        #expect(RopeYarnPreflight.ModelProfile(config: [:]) == nil)
    }

    @Test("Qwen3.8-27B KV footprint at 192K and 300K matches exact bytes per token across stock bf16, --kv-zones q4, k8v4, and uniform q4/q8, and matches KVCacheGeometry byte-for-byte")
    func qwen38KVBytesAt192KAnd300K() throws {
        let profile = RopeYarnPreflight.ModelProfile.qwen38_27B
        let geometry = try #require(KVCacheGeometry(config: Self.qwen38Config))
        #expect(RopeYarnPreflight.kvBytesPerToken(profile: profile, precision: nil) == 65_536)
        #expect(RopeYarnPreflight.kvBytesPerToken(profile: profile, precision: .q4) == 18_432)
        #expect(RopeYarnPreflight.kvBytesPerToken(profile: profile, precision: .q8) == 34_816)
        #expect(RopeYarnPreflight.kvBytesPerToken(profile: profile, precision: .k8v4) == 26_624)
        #expect(abs(RopeYarnPreflight.kvBytesPerToken(profile: profile, precision: .gaugeRoPE) - 15_974.4) < 1e-6)

        let depth192K = RopeYarnPreflight.tableBDepths[0]
        let depth300K = RopeYarnPreflight.tableBDepths[1]
        #expect(depth192K == TokenCount(196_608) && depth300K == TokenCount(307_200))

        let bf16_192K = RopeYarnPreflight.estimateKV(profile: profile, tokens: depth192K, kv: .stockBF16)
        let q4_192K = RopeYarnPreflight.estimateKV(profile: profile, tokens: depth192K, kv: .zonedQ4)
        #expect(bf16_192K.totalKVBytes == ByteCount(13_038_845_952))
        #expect(q4_192K.exactZoneTokens == TokenCount(1_343))
        #expect(q4_192K.quantizedMiddleTokens == TokenCount(195_265))
        #expect(q4_192K.exactBytes == ByteCount(88_014_848))
        #expect(q4_192K.quantizedBytes == ByteCount(3_599_124_480))
        #expect(q4_192K.totalKVBytes == ByteCount(3_841_083_392))
        #expect(q4_192K.compressionRatio > 3.39 && q4_192K.compressionRatio < 3.40)

        let bf16_300K = RopeYarnPreflight.estimateKV(profile: profile, tokens: depth300K, kv: .stockBF16)
        let q4_300K = RopeYarnPreflight.estimateKV(profile: profile, tokens: depth300K, kv: .zonedQ4)
        #expect(bf16_300K.totalKVBytes == ByteCount(20_286_603_264))
        #expect(q4_300K.quantizedMiddleTokens == TokenCount(305_857))
        #expect(q4_300K.quantizedBytes == ByteCount(5_637_556_224))
        #expect(q4_300K.totalKVBytes == ByteCount(5_879_515_136))
        #expect(q4_300K.compressionRatio > 3.45 && q4_300K.compressionRatio < 3.46)

        let shortWindow = RopeYarnPreflight.estimateKV(profile: profile, tokens: TokenCount(512), kv: .zonedQ4)
        #expect(shortWindow.quantizedMiddleTokens == .zero && shortWindow.totalKVBytes == shortWindow.stockBF16KVBytes)

        let zeroProfile = RopeYarnPreflight.ModelProfile(
            totalLayers: 4, fullAttentionLayers: 0, numKVHeads: 4, headDim: 64, baseMaxPositionEmbeddings: 4096)
        #expect(RopeYarnPreflight.estimateKV(profile: zeroProfile, tokens: .zero, kv: .stockBF16).compressionRatio == 1)

        let configs: [RopeYarnPreflight.KVConfiguration] = [
            .stockBF16, .zonedQ4, .zonedK8V4, .uniformQ4, .uniformQ8,
            RopeYarnPreflight.KVConfiguration(precision: .q4, zones: KVZones.standard.keepingMiddleFullPrecision()),
        ]
        for depth in [depth192K, depth300K] {
            for kv in configs {
                let est = RopeYarnPreflight.estimateKV(profile: profile, tokens: depth, kv: kv)
                let geom = geometry.bytes(tokens: depth, kvPrecision: kv.precision, zones: kv.zones)
                #expect(est.totalKVBytes == geom)
            }
        }
    }

    @Test("Working-set memory budget rejects stock bf16 at 192K and 300K on a 24 GiB budget while --kv-zones q4 fits with headroom")
    func workingSetMemoryFit() {
        let profile = RopeYarnPreflight.ModelProfile.qwen38_27B
        let budget = RopeYarnPreflight.MemoryBudget(
            workingSetBytes: ByteCount(24 * Self.giB),
            modelWeightsBytes: ByteCount(12 * Self.giB),
            activationScratchBytes: ByteCount(2 * Self.giB)
        )
        for depth in RopeYarnPreflight.tableBDepths {
            let bf16 = RopeYarnPreflight.estimateKV(profile: profile, tokens: depth, kv: .stockBF16)
            let q4 = RopeYarnPreflight.estimateKV(profile: profile, tokens: depth, kv: .zonedQ4)
            let bf16Verdict = RopeYarnPreflight.checkMemoryFit(footprint: bf16, budget: budget)
            let q4Verdict = RopeYarnPreflight.checkMemoryFit(footprint: q4, budget: budget)
            #expect(!bf16Verdict.fits)
            if case .exceedsBudget(let req, let cap, let deficit) = bf16Verdict {
                #expect(req == cap + deficit && deficit > .zero)
            } else {
                Issue.record("expected stock bf16 to exceed 24 GiB working set at \(depth)")
            }
            #expect(q4Verdict.fits)
            if case .fits(let req, let cap, let headroom) = q4Verdict {
                #expect(req + headroom == cap && headroom > ByteCount(4 * Self.giB))
            } else {
                Issue.record("expected --kv-zones q4 to fit 24 GiB working set at \(depth)")
            }
        }
    }

    @Test("Prefill projection computes linear O(L) and hybrid quadratic-attention O(L^2) bounds against the 7200s 2-hour cap")
    func prefillProjectionScalingAndCap() throws {
        let profile = RopeYarnPreflight.ModelProfile.qwen38_27B
        let fastProbe = RopeYarnPreflight.TimingProbe(promptTokens: TokenCount(32_768), prefillSeconds: 120)
        let fast192 = try RopeYarnPreflight.projectPrefill(profile: profile, probe: fastProbe, targetTokens: TokenCount(196_608))
        let fast300 = try RopeYarnPreflight.projectPrefill(profile: profile, probe: fastProbe, targetTokens: TokenCount(307_200))
        #expect(abs(fast192.linearSeconds - 720.0) < 1e-6)
        #expect(abs(fast192.quadraticAttentionSeconds - 1_620.0) < 1e-6)
        #expect(fast192.feasibility == .withinCap)
        #expect(abs(fast300.linearSeconds - 1_125.0) < 1e-6)
        #expect(abs(fast300.quadraticAttentionSeconds - 3_480.46875) < 1e-5)
        #expect(fast300.feasibility == .withinCap)

        let slowProbe = RopeYarnPreflight.TimingProbe(promptTokens: TokenCount(32_768), prefillSeconds: 300)
        let slow192 = try RopeYarnPreflight.projectPrefill(profile: profile, probe: slowProbe, targetTokens: TokenCount(196_608))
        let slow300 = try RopeYarnPreflight.projectPrefill(profile: profile, probe: slowProbe, targetTokens: TokenCount(307_200))
        #expect(slow192.feasibility == .withinCap)
        #expect(!slow300.feasibility.isWithinCap)
        if case .exceedsCap(let projected, let cap) = slow300.feasibility {
            #expect(abs(projected - 8_701.171875) < 1e-4 && cap == 7_200)
        } else {
            Issue.record("expected slow 300K prefill to exceed the 7200s cap")
        }

        let shorter = try RopeYarnPreflight.projectPrefill(profile: profile, probe: fastProbe, targetTokens: TokenCount(16_384))
        #expect(abs(shorter.linearSeconds - 60.0) < 1e-6 && shorter.conservativeSeconds == shorter.linearSeconds)

        let dense = RopeYarnPreflight.ModelProfile(
            totalLayers: 32, fullAttentionLayers: 32, numKVHeads: 8, headDim: 128, baseMaxPositionEmbeddings: 131_072)
        let denseProj = try RopeYarnPreflight.projectPrefill(profile: dense, probe: fastProbe, targetTokens: TokenCount(65_536))
        #expect(abs(denseProj.quadraticAttentionSeconds - 480.0) < 1e-6)

        let ssm = RopeYarnPreflight.ModelProfile(
            totalLayers: 32, fullAttentionLayers: 0, numKVHeads: 0, headDim: 128, baseMaxPositionEmbeddings: 131_072)
        let ssmProj = try RopeYarnPreflight.projectPrefill(profile: ssm, probe: fastProbe, targetTokens: TokenCount(65_536))
        #expect(abs(ssmProj.quadraticAttentionSeconds - ssmProj.linearSeconds) < 1e-6)

        #expect(throws: RopeYarnPreflight.PreflightError.invalidProbe(tokens: 0, seconds: 10)) {
            _ = try RopeYarnPreflight.projectPrefill(
                profile: profile,
                probe: RopeYarnPreflight.TimingProbe(promptTokens: .zero, prefillSeconds: 10),
                targetTokens: TokenCount(196_608))
        }
        #expect(throws: RopeYarnPreflight.PreflightError.invalidTargetTokens(0)) {
            _ = try RopeYarnPreflight.projectPrefill(profile: profile, probe: fastProbe, targetTokens: .zero)
        }
        #expect(throws: RopeYarnPreflight.PreflightError.invalidCapSeconds(0)) {
            _ = try RopeYarnPreflight.projectPrefill(
                profile: profile,
                probe: RopeYarnPreflight.TimingProbe(promptTokens: TokenCount(4096), prefillSeconds: 5, capSeconds: 0),
                targetTokens: TokenCount(196_608))
        }
    }
}

extension RopeYarnPreflightTests {
    @Test("Effective context capacity validates 262144 native vs 524288 yarn x2 vs 1048576 yarn x4 and flags invalid factors or overflow")
    func effectiveContextBoundaries() throws {
        let profile = RopeYarnPreflight.ModelProfile.qwen38_27B
        let native192 = try RopeYarnPreflight.validateContext(profile: profile, targetTokens: TokenCount(196_608), yarnFactor: 1.0)
        let native256 = try RopeYarnPreflight.validateContext(profile: profile, targetTokens: TokenCount(262_144), yarnFactor: 1.0)
        let native300 = try RopeYarnPreflight.validateContext(profile: profile, targetTokens: TokenCount(307_200), yarnFactor: 1.0)
        #expect(native192.isWithinEffectiveContext && !native192.exceedsNativeContext && native192.effectiveContext == TokenCount(262_144))
        #expect(native256.isWithinEffectiveContext && !native256.exceedsNativeContext)
        #expect(!native300.isWithinEffectiveContext && native300.exceedsNativeContext)

        let yarn2_300 = try RopeYarnPreflight.validateContext(profile: profile, targetTokens: TokenCount(307_200), yarnFactor: 2.0)
        let yarn2_512 = try RopeYarnPreflight.validateContext(profile: profile, targetTokens: TokenCount(524_288), yarnFactor: 2.0)
        let yarn2_over = try RopeYarnPreflight.validateContext(profile: profile, targetTokens: TokenCount(524_289), yarnFactor: 2.0)
        #expect(yarn2_300.isWithinEffectiveContext && yarn2_300.exceedsNativeContext && yarn2_300.effectiveContext == TokenCount(524_288))
        #expect(yarn2_512.isWithinEffectiveContext)
        #expect(!yarn2_over.isWithinEffectiveContext)

        let yarn4_1m = try RopeYarnPreflight.validateContext(profile: profile, targetTokens: TokenCount(1_048_576), yarnFactor: 4.0)
        let yarn4_over = try RopeYarnPreflight.validateContext(profile: profile, targetTokens: TokenCount(1_048_577), yarnFactor: 4.0)
        #expect(yarn4_1m.isWithinEffectiveContext && yarn4_1m.effectiveContext == TokenCount(1_048_576))
        #expect(!yarn4_over.isWithinEffectiveContext)

        #expect(throws: RopeYarnPreflight.PreflightError.invalidTargetTokens(-1)) {
            _ = try RopeYarnPreflight.validateContext(profile: profile, targetTokens: TokenCount(-1), yarnFactor: 2.0)
        }
        #expect(throws: RopeYarnPreflight.PreflightError.invalidYarnFactor(0.5)) {
            _ = try RopeYarnPreflight.validateContext(profile: profile, targetTokens: TokenCount(4096), yarnFactor: 0.5)
        }
        let nanErr = #expect(throws: RopeYarnPreflight.PreflightError.self) {
            _ = try RopeYarnPreflight.validateContext(profile: profile, targetTokens: TokenCount(4096), yarnFactor: .nan)
        }
        if case .invalidYarnFactor? = nanErr {} else { Issue.record("expected invalidYarnFactor for NaN") }
        let hugeErr = #expect(throws: RopeYarnPreflight.PreflightError.self) {
            _ = try RopeYarnPreflight.validateContext(profile: profile, targetTokens: TokenCount(4096), yarnFactor: 1e20)
        }
        if case .invalidYarnFactor? = hugeErr {} else { Issue.record("expected invalidYarnFactor for overflow factor") }
    }

    @Test("Full preflight report combines context, memory, and timing probe verdicts and formats diagnostic summaries")
    func combinedPreflightReport() throws {
        let profile = RopeYarnPreflight.ModelProfile.qwen38_27B
        let budget = RopeYarnPreflight.MemoryBudget(
            workingSetBytes: ByteCount(24 * Self.giB),
            modelWeightsBytes: ByteCount(12 * Self.giB),
            activationScratchBytes: ByteCount(2 * Self.giB)
        )
        let fastProbe = RopeYarnPreflight.TimingProbe(promptTokens: TokenCount(32_768), prefillSeconds: 120)
        let slowProbe = RopeYarnPreflight.TimingProbe(promptTokens: TokenCount(32_768), prefillSeconds: 300)

        let go = try RopeYarnPreflight.evaluate(
            profile: profile, targetTokens: TokenCount(307_200), yarnFactor: 2.0,
            kv: .zonedQ4, budget: budget, probe: fastProbe)
        #expect(go.canProceed)
        #expect(go.summaryLine.contains("ctx=ok") && go.summaryLine.contains("mem=fits") && go.summaryLine.contains("prefill=within-cap") && go.summaryLine.contains("proceed=true"))

        let unprobed = try RopeYarnPreflight.evaluate(
            profile: profile, targetTokens: TokenCount(307_200), yarnFactor: 2.0,
            kv: .zonedQ4, budget: budget, probe: nil)
        #expect(unprobed.canProceed && unprobed.summaryLine.contains("prefill=unprobed"))

        let capBlocked = try RopeYarnPreflight.evaluate(
            profile: profile, targetTokens: TokenCount(307_200), yarnFactor: 2.0,
            kv: .zonedQ4, budget: budget, probe: slowProbe)
        #expect(!capBlocked.canProceed && capBlocked.summaryLine.contains("prefill=exceeds-cap") && capBlocked.summaryLine.contains("proceed=false"))

        let ctxBlocked = try RopeYarnPreflight.evaluate(
            profile: profile, targetTokens: TokenCount(307_200), yarnFactor: 1.0,
            kv: .zonedQ4, budget: budget, probe: fastProbe)
        #expect(!ctxBlocked.canProceed && ctxBlocked.summaryLine.contains("ctx=exceeds"))

        let memBlocked = try RopeYarnPreflight.evaluate(
            profile: profile, targetTokens: TokenCount(307_200), yarnFactor: 2.0,
            kv: .stockBF16, budget: budget, probe: fastProbe)
        #expect(!memBlocked.canProceed && memBlocked.summaryLine.contains("mem=exceeds"))
    }
}

@Suite("Tiny Qwen3.5 YaRN x2/x4 combined with ZonedKVCache q4: YarnRoPE instantiation, chunked prefill, and deterministic generation (#729, #228)", .serialized)
struct RopeYarnZonedTinyModelTests {
    static let tinyZones = KVZones(sinkTokens: 4, windowTokens: 16, migrationStep: 8)

    struct RunResult {
        let tokens: [Int32]
        let lastLogits: MLXArray
        let allFinite: Bool
        let zonedCaches: [ZonedKVCache]
        let mambaCount: Int
        let totalCacheBytes: Int
    }

    static func buildQwen35HeadDim32(
        factor: Double
    ) throws -> (stock: MLXLLM::Qwen35Model, yarn: MLXLLM::Qwen35Model, native: Int, effective: Int) {
        let baseData = Data(TinyModel.Family.qwen35.config.utf8)
        var text = try #require(JSONSerialization.jsonObject(with: baseData) as? [String: Any])
        text["head_dim"] = 32
        text["max_position_embeddings"] = 32
        text["rope_parameters"] = [
            "type": "default",
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000.0,
        ] as [String: Any]
        let root: [String: Any] = ["model_type": "qwen3_5", "text_config": text]
        let (rewritten, native, effective) = try RopeYarnStage.rewritten(root, factor: factor)
        let decoder = JSONDecoder()
        let stockCfg = try decoder.decode(MLXLLM::Qwen35Configuration.self, from: JSONSerialization.data(withJSONObject: root))
        let yarnCfg = try decoder.decode(MLXLLM::Qwen35Configuration.self, from: JSONSerialization.data(withJSONObject: rewritten))
        let stock = withRandomState(MLXRandom.RandomState(seed: TinyModel.Family.qwen35.seed)) {
            MLXLLM::Qwen35Model(stockCfg)
        }
        let yarn = MLXLLM::Qwen35Model(yarnCfg)
        try yarn.update(parameters: stock.parameters(), verify: [])
        try stock.prepare()
        try yarn.prepare()
        eval(stock)
        eval(yarn)
        return (stock, yarn, native, effective)
    }

    static func needlePrompt(length: Int, needlePosition: Int) -> [Int32] {
        var tokens = (0 ..< length).map { Int32(16 + ($0 * 29 + 7) % 180) }
        let needle: [Int32] = [210, 221, 232, 243, 210]
        if needlePosition >= 0, needlePosition + needle.count <= length {
            for (offset, token) in needle.enumerated() {
                tokens[needlePosition + offset] = token
            }
        }
        if length >= 3 {
            tokens[length - 3] = 210
            tokens[length - 2] = 221
            tokens[length - 1] = 232
        }
        return tokens
    }

    static func runChunkedPrefillAndDecode(
        model: any LanguageModel,
        prompt: [Int32],
        caches: [any KVCache],
        prefillStep: Int,
        maxTokens: Int
    ) throws -> RunResult {
        let prepared = try model.prepare(
            LMInput(tokens: MLXArray(prompt)),
            cache: caches,
            state: nil,
            prefill: PrefillParameters(stepSize: prefillStep, chunking: .remainder)
        )
        var output: LMOutput = switch prepared {
        case .tokens(let rest):
            model(rest[text: .newAxis], cache: caches, state: nil)
        case .logits(let preparedOutput):
            preparedOutput
        }
        var generated: [Int32] = []
        var allFinite = output.logits.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
        for step in 0 ..< maxTokens {
            let lastRow = output.logits[0, -1, 0...]
            let token = argMax(lastRow, axis: -1).item(Int32.self)
            generated.append(token)
            if step + 1 < maxTokens {
                output = model(LMInput.Text(tokens: MLXArray([token]).reshaped(1, 1)), cache: caches, state: output.state)
                if !output.logits.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite) {
                    allFinite = false
                }
            }
        }
        let zonedCaches = caches.compactMap { $0 as? ZonedKVCache }
        let mambaCount = caches.filter { $0 is MambaCache }.count
        let totalBytes = caches.reduce(0) { sum, cache in sum + cache.state.reduce(0) { $0 + $1.nbytes } }
        return RunResult(
            tokens: generated,
            lastLogits: output.logits[0, -1, 0...].asType(.float32),
            allFinite: allFinite,
            zonedCaches: zonedCaches,
            mambaCount: mambaCount,
            totalCacheBytes: totalBytes
        )
    }

    @Test("RopeYarnStage x2 and x4 on tiny Qwen3.5 (headDim 32) instantiate YarnRoPE, quantize middle KV to q4 in ZonedKVCache past native context, produce finite deterministic tokens, and save cache bytes",
          arguments: [(2.0, 64, 56), (4.0, 128, 96)])
    func yarnCombinedWithZonedQ4PastNative(factor: Double, expectedEffective: Int, promptLength: Int) throws {
        let (stock, yarn, native, effective) = try Self.buildQwen35HeadDim32(factor: factor)
        #expect(native == 32 && effective == expectedEffective)

        let stockRopes = RopeYarnRealModelTests.fullAttentionRoPETypeNames(in: stock)
        let yarnRopes = RopeYarnRealModelTests.fullAttentionRoPETypeNames(in: yarn)
        #expect(stockRopes.count == 2 && stockRopes.allSatisfy { $0 == "RoPE" })
        #expect(yarnRopes.count == 2 && yarnRopes.allSatisfy { $0 == "YarnRoPE" })
        #expect(try ZonedKVCache.probe(yarn, precision: .q4).attendsThroughCache)

        let prompt = Self.needlePrompt(length: promptLength, needlePosition: promptLength / 3)
        let zonedCachesA = ZonedKVCache.replacingFullAttention(
            try yarn.newCache(parameters: nil), zones: Self.tinyZones, precision: .q4)
        let zonedCachesB = ZonedKVCache.replacingFullAttention(
            try yarn.newCache(parameters: nil), zones: Self.tinyZones, precision: .q4)
        let stockZonedCaches = ZonedKVCache.replacingFullAttention(
            try stock.newCache(parameters: nil), zones: Self.tinyZones, precision: .q4)
        let exactYarnCaches = try yarn.newCache(parameters: nil)

        let runA = try Self.runChunkedPrefillAndDecode(model: yarn, prompt: prompt, caches: zonedCachesA, prefillStep: 16, maxTokens: 8)
        let runB = try Self.runChunkedPrefillAndDecode(model: yarn, prompt: prompt, caches: zonedCachesB, prefillStep: 16, maxTokens: 8)
        let stockRun = try Self.runChunkedPrefillAndDecode(model: stock, prompt: prompt, caches: stockZonedCaches, prefillStep: 16, maxTokens: 8)
        let exactRun = try Self.runChunkedPrefillAndDecode(model: yarn, prompt: prompt, caches: exactYarnCaches, prefillStep: 16, maxTokens: 8)

        #expect(runA.allFinite && runB.allFinite && stockRun.allFinite && exactRun.allFinite)
        #expect(runA.mambaCount == 2 && runA.zonedCaches.count == 2)
        #expect(runA.zonedCaches.allSatisfy { $0.headsQuantize == true && $0.quantizedCount > 0 && !$0.materializedForCaller })
        #expect(runA.zonedCaches.allSatisfy { $0.offset == promptLength + 7 })
        #expect(runA.tokens.count == 8 && runA.tokens == runB.tokens)
        #expect(abs(runA.lastLogits - runB.lastLogits).max().item(Float.self) < 1e-5)
        #expect(abs(runA.lastLogits - stockRun.lastLogits).max().item(Float.self) > 1e-4)
        #expect(runA.totalCacheBytes < exactRun.totalCacheBytes)
    }

    @Test("TinyModel.make(.qwen35) with YaRN x2 rope_parameters and ZonedKVCache q4 keeps unquantizable headDim 16 exact with YarnRoPE and matches stock KVCacheSimple")
    func tinyModelMakeQwen35YarnWithZonedFallback() throws {
        let extra = #""max_position_embeddings": 64, "rope_parameters": {"rope_type": "yarn", "type": "yarn", "factor": 2.0, "original_max_position_embeddings": 32, "rope_theta": 10000000.0, "partial_rotary_factor": 0.5}, "#
        let model = try TinyModel.make(.qwen35, adding: extra)
        let ropeTypes = RopeYarnRealModelTests.fullAttentionRoPETypeNames(in: model)
        #expect(ropeTypes.count == 2 && ropeTypes.allSatisfy { $0 == "YarnRoPE" })

        let prompt = Self.needlePrompt(length: 48, needlePosition: 16)
        let zonedCaches = ZonedKVCache.replacingFullAttention(
            try model.newCache(parameters: nil), zones: Self.tinyZones, precision: .q4)
        let exactCaches = try model.newCache(parameters: nil)

        let zonedRun = try Self.runChunkedPrefillAndDecode(model: model, prompt: prompt, caches: zonedCaches, prefillStep: 16, maxTokens: 6)
        let exactRun = try Self.runChunkedPrefillAndDecode(model: model, prompt: prompt, caches: exactCaches, prefillStep: 16, maxTokens: 6)

        #expect(zonedRun.allFinite && exactRun.allFinite)
        #expect(zonedRun.mambaCount == 2 && zonedRun.zonedCaches.count == 2)
        #expect(zonedRun.zonedCaches.allSatisfy { $0.headsQuantize == false && $0.quantizedCount == 0 })
        #expect(zonedRun.tokens == exactRun.tokens)
        #expect(abs(zonedRun.lastLogits - exactRun.lastLogits).max().item(Float.self) < 1e-4)
    }
}

@Suite("YaRN Table B real-model harness: timing probe + 192K/300K passkey with --kv-zones q4 (#729 P2)", .serialized)
struct RopeYarnTableBRealModelTests {
    static var env: [String: String] { ProcessInfo.processInfo.environment }
    static var isEnabled: Bool { env["BASALT_YARN_TABLE_B"] == "1" }
    static var modelSpec: String { env["BASALT_YARN_TABLE_B_MODEL"] ?? "goodmai/Qwen3.8-27B-3bit-MLX-TextOnly" }
    static var factor: Double {
        env["BASALT_YARN_TABLE_B_FACTOR"].flatMap(Double.init).flatMap { $0 >= 1 ? $0 : nil } ?? 2.0
    }
    static var probeTokens: Int {
        env["BASALT_YARN_TABLE_B_PROBE_TOKENS"].flatMap(Int.init).flatMap { $0 > 0 ? $0 : nil } ?? 16_384
    }
    static var targetLengths: [Int] {
        RopeYarnRealModelTests.parseInts(env["BASALT_YARN_TABLE_B_LENGTHS"], fallback: [196_608, 307_200])
    }
    static var capSeconds: Double {
        env["BASALT_YARN_TABLE_B_CAP_SECONDS"].flatMap(Double.init).flatMap { $0 > 0 ? $0 : nil }
            ?? RopeYarnPreflight.defaultCapSeconds
    }
    static var kvPrecision: KVPrecision {
        env["BASALT_YARN_TABLE_B_KV"] == "k8v4" ? .k8v4 : .q4
    }

    static func measureTimingProbe(
        engine: MLXInferenceEngine,
        container: ModelContainer,
        fillerTokens: [Int],
        log: ModelRunLog
    ) async throws -> RopeYarnPreflight.TimingProbe {
        let target = Self.probeTokens
        let prompt = await container.perform { context in
            RopeYarnRealModelTests.passkeyPrompt(
                fillerTokens: fillerTokens, targetTokens: target, key: 428_719, depth: 0.5, tokenizer: context.tokenizer)
        }
        Memory.peakMemory = 0
        let request = RopeYarnRealModelTests.passkeyRequest(prompt: prompt, maxTokens: 16)
        let response = try await log.step("table-b-probe len=\(target)") {
            try await engine.generate(request: request)
        }
        let probeSeconds = max(response.prefillSeconds ?? response.timeToFirstToken, 1e-3)
        let actualTokens = max(response.promptTokens, 1)
        let peakGB = String(format: "%.2f", Double(response.memory.peakBytes) / 1_073_741_824.0)
        log.record(
            "yarn-table-b-probe",
            "target=\(target) actualTokens=\(actualTokens) prefill=\(String(format: "%.2f", probeSeconds))s decode=\(String(format: "%.2f", response.tokensPerSecond))tok/s peak=\(peakGB)GB ok=\(response.generatedText.contains("428719"))"
        )
        return RopeYarnPreflight.TimingProbe(
            promptTokens: TokenCount(actualTokens),
            prefillSeconds: probeSeconds,
            capSeconds: Self.capSeconds
        )
    }

    @Test("Table B timing probe gates 192K and 300K passkey with --rope-yarn 2.0 and --kv-zones q4 against the 2h cap (#729 P2)",
          .enabled(if: isEnabled, "set BASALT_YARN_TABLE_B=1 to run the Table B timing probe and 192K/300K passkey harness"))
    func tableBProbeAndPastNativePasskey() async throws {
        let path = GoldenLogitsRealModelTests.path(Self.modelSpec)
        let log = try await ModelRunLog("yarn-p2-table-b-probe", modelPath: path)
        defer { log.releaseGPU() }

        let inspection = await ModelInspector().inspect(modelIdOrPath: path)
        let resources = await SystemProfiler().detectResources()
        let configJSON = ModelCache.config(at: URL(fileURLWithPath: path))
        let profile = configJSON.flatMap(RopeYarnPreflight.ModelProfile.init(config:)) ?? .qwen38_27B
        let budget = RopeYarnPreflight.MemoryBudget(
            workingSetBytes: MemoryEvaluator.memoryBudget(resources),
            modelWeightsBytes: ByteCount(inspection.totalSizeBytes)
        )
        let kvConfig = RopeYarnPreflight.KVConfiguration(precision: Self.kvPrecision, zones: .standard)

        for length in Self.targetLengths {
            let memPreflight = try RopeYarnPreflight.evaluate(
                profile: profile, targetTokens: TokenCount(length), yarnFactor: Self.factor,
                kv: kvConfig, budget: budget, probe: nil)
            log.record("yarn-table-b-memory-preflight", memPreflight.summaryLine)
        }

        let label = Self.factor > 1
            ? "yarn-x\(ModelRoPEStatus.formatFactor(Self.factor))-kvzones-\(Self.kvPrecision)"
            : "stock-kvzones-\(Self.kvPrecision)"
        var engineConfig = EngineConfiguration(gpuCacheLimit: 0, promptCacheBytes: 0)
        engineConfig.kvPrecision = Self.kvPrecision
        engineConfig.kvZones = .standard
        engineConfig.ropeYarn = Self.factor > 1 ? Self.factor : nil
        let engine = MLXInferenceEngine(engineConfig)
        defer { await withTaskCancellationShield { await engine.unload(); Memory.clearCache() } }

        try await log.step("load \(label)") { try await engine.load(modelPath: path) }
        let ropeStatus = await engine.ropeStatus
        let container = try #require(await engine.container)
        let corpus = RopeYarnRealModelTests.loadCorpusText()
        let (ropeTypes, fillerTokens) = await container.perform { context in
            (RopeYarnRealModelTests.fullAttentionRoPETypeNames(in: context.model), context.tokenizer.encode(text: corpus))
        }
        log.record(
            "yarn-table-b-load",
            "rope=\(label) status=\(ropeStatus.ropeLabel ?? "stock") native=\(ropeStatus.nativeContext ?? 0) effective=\(ropeStatus.effectiveContext ?? 0) ropeTypes=\(Set(ropeTypes).sorted().joined(separator: ","))")
        if Self.factor > 1 {
            #expect(ropeTypes.allSatisfy { $0.contains("Yarn") || $0.contains("RotaryEmbedding") })
        }

        let probe = try await Self.measureTimingProbe(engine: engine, container: container, fillerTokens: fillerTokens, log: log)
        for length in Self.targetLengths {
            let preflight = try RopeYarnPreflight.evaluate(
                profile: profile, targetTokens: TokenCount(length), yarnFactor: Self.factor,
                kv: kvConfig, budget: budget, probe: probe)
            log.record("yarn-table-b-preflight", preflight.summaryLine)
            guard preflight.canProceed else {
                log.record("yarn-table-b-skip", "target=\(length) \(preflight.summaryLine)")
                continue
            }
            _ = try await RopeYarnRealModelTests.evaluatePasskeys(
                engine: engine, container: container, fillerTokens: fillerTokens,
                length: length, label: label, log: log)
        }
    }
}
