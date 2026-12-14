import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Prefill chunk cap where attention runs unfused, so long prompts keep their score scratch bounded (#741 P2, #997)")
struct PrefillAttentionScratchTests {
    static var gemma4: [String: Any] { ["text_config": ["num_attention_heads": 16, "head_dim": 256, "global_head_dim": 512]] }

    @Test("Gemma 4's 512 global head dim is unfused off NAX GPUs (with blocked D=512 enabled) and fused on them; a 128 head dim never is")
    func detectsUnfusedHeadDims() {
        #expect(PrefillAttentionScratch.unfused(config: Self.gemma4, nax: false) == PrefillAttentionScratch(heads: 16, blockedD512: true))
        #expect(PrefillAttentionScratch.unfused(config: Self.gemma4, nax: true) == nil)
        #expect(PrefillAttentionScratch.unfused(config: ["num_attention_heads": 32, "head_dim": 128], nax: false) == nil)
        #expect(PrefillAttentionScratch.unfused(config: ["num_attention_heads": 8, "head_dim": 112], nax: true) == PrefillAttentionScratch(heads: 8))
        #expect(PrefillAttentionScratch.unfused(config: ["head_dim": 512], nax: false) == nil)
        #expect(PrefillAttentionScratch.unfused(config: nil, nax: false) == nil)
        let oversizedWindow: [String: Any] = [
            "text_config": ["num_attention_heads": 16, "head_dim": 256, "global_head_dim": 512, "sliding_window": 4_096]
        ]
        #expect(PrefillAttentionScratch.unfused(config: oversizedWindow, nax: false) == PrefillAttentionScratch(heads: 16, blockedD512: false))
        let mixedUnfused: [String: Any] = [
            "text_config": ["num_attention_heads": 16, "head_dim": 112, "global_head_dim": 512, "sliding_window": 1_024]
        ]
        #expect(PrefillAttentionScratch.unfused(config: mixedUnfused, nax: false) == PrefillAttentionScratch(heads: 16, blockedD512: false))
        let raonMini: [String: Any] = [
            "model_type": Raon1MiniModel.modelType,
            "num_attention_heads": 40,
            "head_dim": 128,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
        ]
        #expect(PrefillAttentionScratch.unfused(config: raonMini, nax: false, raonFusedPrefill: true) == nil)
        #expect(PrefillAttentionScratch.unfused(config: raonMini, nax: false, raonFusedPrefill: false) == PrefillAttentionScratch(heads: 40))
    }

    @Test("NAX follows MLX's rule: architecture generation 17 or later, 18 or later for p parts", arguments: [
        ("applegpu_g16s", false), ("applegpu_g16p", false), ("applegpu_g17s", true), ("applegpu_g17g", true),
        ("applegpu_g17p", false), ("applegpu_g18p", true), ("unknown", false),
    ])
    func naxRule(architecture: String, expected: Bool) {
        #expect(PrefillAttentionScratch.naxAvailable(architecture: architecture) == expected)
    }

    @Test("16 heads at 37.5K keys cap the chunk at 111 rows, a short prompt keeps the default chunk, and the cap never goes under 64")
    func stepCap() throws {
        let model = try TinyModel.make(.gemma4)
        let scratch = PrefillAttentionScratch(heads: 16)
        #expect(scratch.stepCap(keys: 37_553) == 111)
        #expect(scratch.stepCap(keys: 4_096) == nil)
        #expect(scratch.stepCap(keys: 1 << 30) == PrefillAttentionScratch.minimumStep)
        let parameters = GenerateParameters()
        #expect(parameters.capped(for: model, promptTokens: 37_553, scratch: scratch).prefill.stepSize == 111)
        #expect(parameters.capped(for: model, promptTokens: 37_553).prefill.stepSize == parameters.prefill.stepSize)
    }

    @Test("Blocked D=512 prefill selects 1024-row remainder chunks only when the remainder fits the 256 MB budget and splits unsafe remainders into two phases (#997)")
    func blockedD512ChunkSelection() throws {
        let model = try TinyModel.make(.gemma4Unified)
        let scratch16 = PrefillAttentionScratch(heads: 16, blockedD512: true)
        let scratch8 = PrefillAttentionScratch(heads: 8, blockedD512: true)
        #expect(scratch16.blockedD512MaxKeys() == 32_768)
        #expect(scratch8.blockedD512MaxKeys() == 65_536)

        let base = GenerateParameters()
        let short = base.capped(for: model, promptTokens: 1_024, newTokens: 1_024, scratch: scratch16, allowBlockedD512: true)
        #expect(short.prefill.stepSize == nil)
        #expect(short.prefill.chunking == .balanced)

        for length in [1_025, 2_366, 4_127, 16_385, 31_745] {
            let blocked = base.capped(for: model, promptTokens: length, newTokens: length, scratch: scratch16, allowBlockedD512: true)
            #expect(blocked.prefill.stepSize == 1_024)
            #expect(blocked.prefill.chunking == .remainder)
            #expect(blocked.prefill.chunkLength(forChunking: length - 1) == 1_024)
            #expect(scratch16.blockedD512PrefixCount(keys: length, newTokens: length) == 0)
        }

        let over32K = base.capped(for: model, promptTokens: 37_553, newTokens: 37_553, scratch: scratch16, allowBlockedD512: true)
        #expect(over32K.prefill.stepSize == 111)
        #expect(over32K.prefill.chunking == .balanced)

        let warmSmallTail = base.capped(for: model, promptTokens: 16_322, newTokens: 256, scratch: scratch16, allowBlockedD512: true)
        #expect(warmSmallTail.prefill.stepSize == 256)
        #expect(warmSmallTail.prefill.chunking == .balanced)

        let warmSafeTail = base.capped(for: model, promptTokens: 16_322, newTokens: 12_289, scratch: scratch16, allowBlockedD512: true)
        #expect(warmSafeTail.prefill.stepSize == 1_024)
        #expect(warmSafeTail.prefill.chunking == .remainder)

        let warmUnsafeTail = base.capped(for: model, promptTokens: 16_322, newTokens: 12_226, scratch: scratch16, allowBlockedD512: true)
        #expect(warmUnsafeTail.prefill.stepSize == 256)
        #expect(warmUnsafeTail.prefill.chunking == .balanced)
        #expect(scratch16.blockedD512PrefixCount(keys: 16_322, newTokens: 12_226) == 11_264)

        let paced = base.paced(by: PrefillPacer(directive: { .paced }))
            .capped(for: model, promptTokens: 8_192, newTokens: 8_192, scratch: scratch16, allowBlockedD512: true)
        #expect(paced.prefill.stepSize == ThermalDirective.pacedStepSize)
        #expect(paced.prefill.chunking == .balanced)

        var unchunked = base
        unchunked.prefill.chunking = .unchunked
        let keptUnchunked = unchunked.capped(for: model, promptTokens: 4_096, newTokens: 4_096, scratch: scratch16, allowBlockedD512: true)
        #expect(keptUnchunked.prefill.stepSize == nil)
        #expect(keptUnchunked.prefill.chunking == .unchunked)

        let disallowed = base.capped(for: model, promptTokens: 16_322, newTokens: 16_322, scratch: scratch16, allowBlockedD512: false)
        #expect(disallowed.prefill.stepSize == 256)
        #expect(disallowed.prefill.chunking == .balanced)
    }

    @Test("allowsBlockedD512 admits only stock dense text-only launches and rejects media, probes, quantized KV, and custom caches (#997)")
    func allowsBlockedD512Matrix() {
        let baseOptions = LaunchOptions(params: GenerateParameters())
        let emptyPrompt = CachedPrompt(boundary: 0)
        #expect(PrefillAttentionScratch.allowsBlockedD512(options: baseOptions, prompt: emptyPrompt, carriesMedia: false, hasProbe: false))
        #expect(!PrefillAttentionScratch.allowsBlockedD512(options: baseOptions, prompt: emptyPrompt, carriesMedia: true, hasProbe: false))
        #expect(!PrefillAttentionScratch.allowsBlockedD512(options: baseOptions, prompt: emptyPrompt, carriesMedia: false, hasProbe: true))

        var kvQuant = baseOptions
        kvQuant.params.kvBits = 4
        #expect(!PrefillAttentionScratch.allowsBlockedD512(options: kvQuant, prompt: emptyPrompt, carriesMedia: false, hasProbe: false))

        var mtp = baseOptions
        mtp.mtp = true
        #expect(!PrefillAttentionScratch.allowsBlockedD512(options: mtp, prompt: emptyPrompt, carriesMedia: false, hasProbe: false))

        var zoned = baseOptions
        zoned.kvZones = .standard
        zoned.kvPrecision = .q8
        #expect(!PrefillAttentionScratch.allowsBlockedD512(options: zoned, prompt: emptyPrompt, carriesMedia: false, hasProbe: false))

        var blendedPrompt = emptyPrompt
        blendedPrompt.blend = (CacheBlendStore(ratio: 0.15, byteBudget: 1 << 20), "ns")
        #expect(!PrefillAttentionScratch.allowsBlockedD512(options: baseOptions, prompt: blendedPrompt, carriesMedia: false, hasProbe: false))
    }

    @Test("On tiny Gemma 4 and Gemma 4 Unified, chunked remainder prefill matches single-forward logits within 1e-3 and greedy tokens bit-for-bit",
          arguments: [TinyModel.Family.gemma4, TinyModel.Family.gemma4Unified])
    func chunkedPrefillMatchesOneForward(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let tokens = MLXArray((0 ..< 300).map { Int32(($0 * 31 + 7) % 256) })[.newAxis]
        let whole = model(tokens, cache: try model.newCache(parameters: nil))[0..., (-1)..., 0...]
        let cache = try model.newCache(parameters: nil)
        var last = whole
        for start in stride(from: 0, to: 300, by: PrefillAttentionScratch.minimumStep) {
            last = model(tokens[0..., start ..< min(start + PrefillAttentionScratch.minimumStep, 300)], cache: cache)[0..., (-1)..., 0...]
        }
        #expect(PrefillAttentionScratch.unfused(config: ["num_attention_heads": 4, "head_dim": 16, "global_head_dim": 32], nax: true) != nil)
        #expect(abs(last.asType(.float32) - whole.asType(.float32)).max().item(Float.self) < 1e-3)

        var balancedParams = GenerateParameters(maxTokens: 8, temperature: 0)
        balancedParams.prefill = PrefillParameters(stepSize: 64, chunking: .balanced)
        var remainderParams = GenerateParameters(maxTokens: 8, temperature: 0)
        remainderParams.prefill = PrefillParameters(stepSize: 64, chunking: .remainder)
        let input = LMInput(tokens: tokens[0])
        let balancedTokens = Array(try TokenIterator(input: input, model: model, cache: try model.newCache(parameters: nil), parameters: balancedParams.lastRowPrefill))
        let remainderTokens = Array(try TokenIterator(input: input, model: model, cache: try model.newCache(parameters: nil), parameters: remainderParams.lastRowPrefill))
        #expect(remainderTokens == balancedTokens)
    }
}

extension PrefillAttentionScratchTests {
    @Test("Unsafe blocked D=512 remainders like 32,768 and 16,322 never exceed the 256 MB scratch budget and split into 1024-row prefix plus capped tail (#997)")
    func blockedD512RemainderSafetyAndTwoPhasePlan() {
        let scratch = PrefillAttentionScratch(heads: 16, blockedD512: true)
        let base = PrefillParameters()

        let cases: [(keys: Int, newTokens: Int, expectedPrefix: Int, expectedStep: Int?)] = [
            (8_192, 8_192, 7_168, nil),
            (16_322, 16_322, 15_360, 256),
            (32_768, 32_768, 31_744, 128),
            (32_768, 768, 0, 128),
            (16_322, 640, 0, 256),
        ]

        for item in cases {
            let single = scratch.applying(
                to: base, keys: item.keys, newTokens: item.newTokens, allowBlockedD512: true)
            #expect(single.chunking == .balanced)
            #expect(single.stepSize == item.expectedStep)

            let singleRows = single.resolvedStepSize()
            let singleBytes = MemoryLayout<Float>.size * scratch.heads * singleRows * item.keys
            #expect(singleBytes <= PrefillAttentionScratch.budgetBytes)

            let prefix = scratch.blockedD512PrefixCount(keys: item.keys, newTokens: item.newTokens)
            #expect(prefix == item.expectedPrefix)
            #expect(prefix % PrefillAttentionScratch.blockedD512MinQuery == 0)

            let tailTokens = item.newTokens - prefix
            let tailPrefill = scratch.applying(
                to: base, keys: item.keys, newTokens: tailTokens, allowBlockedD512: false)
            let tailRows = min(tailTokens, tailPrefill.resolvedStepSize())
            let tailBytes = MemoryLayout<Float>.size * scratch.heads * tailRows * item.keys
            #expect(tailBytes <= PrefillAttentionScratch.budgetBytes)
        }
    }

    @Test("supportsBlockedD512 rejects explicit FP32, head-aware oversized sliding windows, and D=512 sliding-window layers (#997)")
    func supportsBlockedD512Guards() {
        let fp32Configs: [[String: Any]] = [
            ["text_config": ["num_attention_heads": 16, "head_dim": 256, "global_head_dim": 512, "dtype": "float32"]],
            ["text_config": ["num_attention_heads": 16, "head_dim": 256, "global_head_dim": 512, "torch_dtype": "FP32"]],
            ["dtype": "fp32", "text_config": ["num_attention_heads": 16, "head_dim": 256, "global_head_dim": 512]],
            ["torch_dtype": "FLOAT32", "text_config": ["num_attention_heads": 16, "head_dim": 256, "global_head_dim": 512]],
        ]
        for config in fp32Configs {
            #expect(PrefillAttentionScratch.unfused(config: config, nax: false) == PrefillAttentionScratch(heads: 16, blockedD512: false))
        }

        let bf16Config: [String: Any] = [
            "torch_dtype": "bfloat16",
            "text_config": ["num_attention_heads": 16, "head_dim": 256, "global_head_dim": 512, "sliding_window": 1_024],
        ]
        #expect(PrefillAttentionScratch.unfused(config: bf16Config, nax: false) == PrefillAttentionScratch(heads: 16, blockedD512: true))

        let wide32Heads: [String: Any] = [
            "text_config": ["num_attention_heads": 32, "head_dim": 256, "global_head_dim": 512, "sliding_window": 2_048],
        ]
        #expect(PrefillAttentionScratch.unfused(config: wide32Heads, nax: false) == PrefillAttentionScratch(heads: 32, blockedD512: false))

        let fit32Heads: [String: Any] = [
            "text_config": ["num_attention_heads": 32, "head_dim": 256, "global_head_dim": 512, "sliding_window": 1_024],
        ]
        #expect(PrefillAttentionScratch.unfused(config: fit32Heads, nax: false) == PrefillAttentionScratch(heads: 32, blockedD512: true))

        let d512Sliding: [String: Any] = [
            "text_config": ["num_attention_heads": 16, "head_dim": 512, "sliding_window": 1_024],
        ]
        #expect(PrefillAttentionScratch.unfused(config: d512Sliding, nax: false) == PrefillAttentionScratch(heads: 16, blockedD512: false))

        let d512FullOnly: [String: Any] = [
            "text_config": ["num_attention_heads": 16, "head_dim": 512],
        ]
        #expect(PrefillAttentionScratch.unfused(config: d512FullOnly, nax: false) == PrefillAttentionScratch(heads: 16, blockedD512: true))
    }

    @Test("Two-phase blocked D=512 prepare and hybrid prefix snapshots match balanced greedy decoding bit-for-bit (#997)",
          arguments: [TinyModel.Family.gemma4, TinyModel.Family.gemma4Unified])
    func twoPhaseBlockedD512PrepareParity(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let tokens = MLXArray((0 ..< 1_536).map { Int32(($0 * 31 + 7) % 256) })
        let input = LMInput(tokens: tokens)
        let scratch = PrefillAttentionScratch(heads: 128, blockedD512: true)
        #expect(scratch.blockedD512PrefixCount(keys: 1_536, newTokens: 1_536) == 1_024)

        var referenceParams = GenerateParameters(maxTokens: 6, temperature: 0)
        referenceParams.prefill = PrefillParameters(stepSize: 256, chunking: .balanced)
        let expected = Array(try ProbedTokenIterator(
            input: input, model: model, cache: try model.newCache(parameters: nil),
            decoding: DecodingSettings(processor: nil, parameters: referenceParams.lastRowPrefill)))

        var twoPhaseDecoding = DecodingSettings(
            processor: nil, parameters: GenerateParameters(maxTokens: 6, temperature: 0).lastRowPrefill)
        twoPhaseDecoding.prefillScratch = scratch
        let twoPhase = Array(try ProbedTokenIterator(
            input: input, model: model, cache: try model.newCache(parameters: nil),
            decoding: twoPhaseDecoding))
        #expect(twoPhase == expected)

        let promptCache = PromptCache(try model.newCache(parameters: nil))
        let plan = CachedPrompt(cuts: [1_200], boundary: 1_400, prefillScratch: scratch)
        let head = try HybridPrefixSnapshot.prefillHead(
            tokens, into: promptCache, plan: plan, model: model, prefill: GenerateParameters().prefill)
        #expect(head.start == 1_400)
        let tailInput = LMInput(tokens: tokens[head.start...])
        let hybrid = Array(try ProbedTokenIterator(
            input: tailInput, model: model, cache: promptCache.layers, state: head.state,
            decoding: twoPhaseDecoding))
        #expect(hybrid == expected)
    }
}
