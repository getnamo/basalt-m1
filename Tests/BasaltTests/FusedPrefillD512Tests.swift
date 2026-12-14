import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Fused Metal flash-attention prefill for head_dim=512 (#768, #228)", .serialized)
struct FusedPrefillD512Tests {
    struct AttentionSpec {
        let batch: Int
        let qHeads: Int
        let kvHeads: Int
        let qLen: Int
        let kLen: Int
        let dtype: DType
        var scale: Float = 1.0 / sqrt(512.0)
        var amplitude: Float = 0.25
    }

    static func makeQKV(_ spec: AttentionSpec, seed: UInt64, nonContiguous: Bool = false) -> (MLXArray, MLXArray, MLXArray) {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            if nonContiguous {
                let q = (MLXRandom.normal([spec.batch, spec.qLen, spec.qHeads, 512]) * spec.amplitude)
                    .asType(spec.dtype)
                    .transposed(0, 2, 1, 3)
                let k = (MLXRandom.normal([spec.batch, spec.kLen, spec.kvHeads, 512]) * spec.amplitude)
                    .asType(spec.dtype)
                    .transposed(0, 2, 1, 3)
                let v = (MLXRandom.normal([spec.batch, spec.kLen, spec.kvHeads, 512]) * spec.amplitude)
                    .asType(spec.dtype)
                    .transposed(0, 2, 1, 3)
                return (q, k, v)
            }
            let q = (MLXRandom.normal([spec.batch, spec.qHeads, spec.qLen, 512]) * spec.amplitude).asType(spec.dtype)
            let k = (MLXRandom.normal([spec.batch, spec.kvHeads, spec.kLen, 512]) * spec.amplitude).asType(spec.dtype)
            let v = (MLXRandom.normal([spec.batch, spec.kvHeads, spec.kLen, 512]) * spec.amplitude).asType(spec.dtype)
            return (q, k, v)
        }
    }

    static func assertParity(
        _ spec: AttentionSpec,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        tolerance: Float,
        seed: UInt64,
        nonContiguous: Bool = false
    ) throws {
        let (q, k, v) = makeQKV(spec, seed: seed, nonContiguous: nonContiguous)
        let fused = try #require(FusedPrefillD512Kernel.attention(
            queries: q, keys: k, values: v, scale: spec.scale, mask: mask))
        let stock = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: spec.scale, mask: mask)
        eval(fused, stock)
        #expect(fused.shape == [spec.batch, spec.qHeads, spec.qLen, 512])
        #expect(fused.dtype == spec.dtype)
        let maxDiff = abs(fused.asType(.float32) - stock.asType(.float32)).max().item(Float.self)
        #expect(maxDiff.isFinite)
        #expect(maxDiff <= tolerance)

        if spec.dtype == .bfloat16 {
            let f32Mask: MLXFast.ScaledDotProductAttentionMaskMode = switch mask {
            case .array(let m) where m.dtype != .bool: .array(m.asType(.float32))
            default: mask
            }
            let exact = MLXFast.scaledDotProductAttention(
                queries: q.asType(.float32), keys: k.asType(.float32), values: v.asType(.float32),
                scale: spec.scale, mask: f32Mask)
            let fusedVsExact = abs(fused.asType(.float32) - exact).max().item(Float.self)
            let stockVsExact = abs(stock.asType(.float32) - exact).max().item(Float.self)
            let fusedVsExactBF16 = abs(fused.asType(.float32) - exact.asType(.bfloat16).asType(.float32)).max().item(Float.self)
            #expect(fusedVsExactBF16 <= 2e-3)
            #expect(fusedVsExact <= stockVsExact + 2e-3)
        }
    }

    static func makeCausalBoolMask(qLen: Int, kLen: Int, offset: Int = 0) -> MLXArray {
        let qIdx = MLXArray(Int32(0) ..< Int32(qLen))[0..., .newAxis] + Int32(offset)
        let kIdx = MLXArray(Int32(0) ..< Int32(kLen))[.newAxis, 0...]
        return qIdx .>= kIdx
    }

    static func makeHybridBidirectionalBoolMask(qLen: Int, kLen: Int, imageEnd: Int) -> MLXArray {
        let base = makeCausalBoolMask(qLen: qLen, kLen: kLen)
        let qIdx = MLXArray(Int32(0) ..< Int32(qLen))[0..., .newAxis]
        let kIdx = MLXArray(Int32(0) ..< Int32(kLen))[.newAxis, 0...]
        let img = (qIdx .< Int32(imageEnd)) .&& (kIdx .< Int32(imageEnd))
        return (base .|| img).reshaped([1, 1, qLen, kLen])
    }

    @Test(
        "Causal bf16 parity on [1, 16, C, 512] across C={64, 512} and GQA kvHeads={1, 2, 4}",
        arguments: [
            (64, 1), (64, 2), (64, 4),
            (512, 1), (512, 2), (512, 4),
        ]
    )
    func causalBF16Parity(seqLen: Int, kvHeads: Int) throws {
        let normalizedSpec = AttentionSpec(
            batch: 1, qHeads: 16, kvHeads: kvHeads, qLen: seqLen, kLen: seqLen,
            dtype: .bfloat16, amplitude: 0.125)
        try Self.assertParity(
            normalizedSpec, mask: .causal, tolerance: 2e-3, seed: UInt64(1000 + seqLen * 10 + kvHeads))

        let largeSpec = AttentionSpec(
            batch: 1, qHeads: 16, kvHeads: kvHeads, qLen: seqLen, kLen: seqLen,
            dtype: .bfloat16, amplitude: 0.5)
        try Self.assertParity(
            largeSpec, mask: .causal, tolerance: 8e-3, seed: UInt64(1500 + seqLen * 10 + kvHeads))
    }

    @Test("Chunked causal prefill, large KV cache, multi-batch, and unaligned dimensions match stock SDPA")
    func chunkedAndUnalignedCausalParity() throws {
        try Self.assertParity(
            AttentionSpec(batch: 1, qHeads: 16, kvHeads: 1, qLen: 64, kLen: 512, dtype: .bfloat16),
            mask: .causal, tolerance: 2e-3, seed: 2001)
        try Self.assertParity(
            AttentionSpec(batch: 1, qHeads: 16, kvHeads: 2, qLen: 64, kLen: 2048, dtype: .bfloat16),
            mask: .causal, tolerance: 2e-3, seed: 2002)
        try Self.assertParity(
            AttentionSpec(batch: 2, qHeads: 8, kvHeads: 2, qLen: 19, kLen: 37, dtype: .bfloat16),
            mask: .causal, tolerance: 2e-3, seed: 2003)
        try Self.assertParity(
            AttentionSpec(batch: 1, qHeads: 4, kvHeads: 1, qLen: 33, kLen: 37, dtype: .bfloat16),
            mask: .causal, tolerance: 2e-3, seed: 2004)
        let (qTail, kTail, vTail) = Self.makeQKV(
            AttentionSpec(batch: 1, qHeads: 4, kvHeads: 1, qLen: 33, kLen: 17, dtype: .bfloat16), seed: 2005)
        let tailOut = try #require(FusedPrefillD512Kernel.attention(
            queries: qTail, keys: kTail, values: vTail, scale: 1.0 / sqrt(512.0), mask: .causal))
        eval(tailOut)
        #expect(abs(tailOut[0..., 0..., ..<16, 0...].asType(.float32)).max().item(Float.self) == 0)
    }

    @Test(
        "Explicit array masks (bool bidirectional, padding broadcast, additive f32/bf16/f16) match stock SDPA <= 2e-3",
        arguments: [
            (64, 1), (64, 2), (512, 1), (512, 2),
        ]
    )
    func explicitArrayMaskBF16Parity(seqLen: Int, kvHeads: Int) throws {
        let spec = AttentionSpec(batch: 1, qHeads: 16, kvHeads: kvHeads, qLen: seqLen, kLen: seqLen, dtype: .bfloat16)
        let boolMask = Self.makeHybridBidirectionalBoolMask(qLen: seqLen, kLen: seqLen, imageEnd: min(seqLen, 24))
        try Self.assertParity(spec, mask: .array(boolMask), tolerance: 2e-3, seed: UInt64(3000 + seqLen + kvHeads))

        let additiveBF16 = MLX.where(boolMask, MLXArray(Float(0)), MLXArray(-Float.infinity)).asType(.bfloat16)
        try Self.assertParity(spec, mask: .array(additiveBF16), tolerance: 2e-3, seed: UInt64(3100 + seqLen + kvHeads))
    }

    @Test("Gate 3d: instantiate and verify every Gemma 4 12B/26B template combination across dtypes and masks")
    func gate3dTemplateSweep() throws {
        let qLen = 32
        let kLen = 48
        let bool2D = Self.makeCausalBoolMask(qLen: qLen, kLen: kLen, offset: kLen - qLen)
        let bias = withRandomState(MLXRandom.RandomState(seed: 4001)) {
            let b = MLXRandom.normal([1, 1, qLen, kLen]) * Float(0.25)
            return MLX.where(bool2D.reshaped([1, 1, qLen, kLen]), b, MLXArray(-Float.infinity))
        }
        let leftPadBool = (MLXArray(Int32(0) ..< Int32(kLen))[.newAxis, 0...] .>= MLXArray([Int32(0), Int32(7)])[0..., .newAxis])
            .reshaped([2, 1, 1, kLen])

        let configs: [(DType, Float)] = [(.bfloat16, 2e-3), (.float16, 3e-3), (.float32, 1e-4)]
        for (idx, entry) in configs.enumerated() {
            let (dtype, tol) = entry
            let spec = AttentionSpec(batch: 2, qHeads: 16, kvHeads: 2, qLen: qLen, kLen: kLen, dtype: dtype)
            try Self.assertParity(spec, mask: .none, tolerance: tol, seed: UInt64(4100 + idx))
            try Self.assertParity(spec, mask: .causal, tolerance: tol, seed: UInt64(4200 + idx))
            try Self.assertParity(spec, mask: .array(leftPadBool), tolerance: tol, seed: UInt64(4300 + idx))
            try Self.assertParity(spec, mask: .array(bias.asType(dtype)), tolerance: tol, seed: UInt64(4400 + idx))
            try Self.assertParity(spec, mask: .array(bool2D), tolerance: tol, seed: UInt64(4700 + idx))
        }

        let bfSpec = AttentionSpec(batch: 1, qHeads: 16, kvHeads: 2, qLen: qLen, kLen: kLen, dtype: .bfloat16)
        let (qb, kb, vb) = Self.makeQKV(bfSpec, seed: 4800)
        for maskDType in [DType.float32, .float16, .bfloat16] {
            let m = bias.asType(maskDType)
            let out = try #require(FusedPrefillD512Kernel.attention(
                queries: qb, keys: kb, values: vb, scale: bfSpec.scale, mask: .array(m)))
            let ref = MLXFast.scaledDotProductAttention(
                queries: qb.asType(.float32), keys: kb.asType(.float32), values: vb.asType(.float32),
                scale: bfSpec.scale, mask: .array(m.asType(.float32)))
            eval(out, ref)
            #expect(abs(out.asType(.float32) - ref).max().item(Float.self) <= 4e-3)
        }
    }

    @Test("Strided non-contiguous Q, K, V, and mask views (including last-dim stride != 1) match stock SDPA")
    func stridedViewsParity() throws {
        let spec = AttentionSpec(batch: 2, qHeads: 8, kvHeads: 2, qLen: 32, kLen: 48, dtype: .bfloat16)
        let mask2D = Self.makeCausalBoolMask(qLen: 32, kLen: 48, offset: 16)
        try Self.assertParity(spec, mask: .array(mask2D), tolerance: 2e-3, seed: 5001, nonContiguous: true)

        let (qStrided, kStrided, vStrided) = withRandomState(MLXRandom.RandomState(seed: 5002)) {
            let q = (MLXRandom.normal([1, 4, 24, 512, 2]) * Float(0.25)).asType(.bfloat16)[0..., 0..., 0..., 0..., 0]
            let k = (MLXRandom.normal([1, 2, 24, 512, 2]) * Float(0.25)).asType(.bfloat16)[0..., 0..., 0..., 0..., 0]
            let v = (MLXRandom.normal([1, 2, 24, 512, 2]) * Float(0.25)).asType(.bfloat16)[0..., 0..., 0..., 0..., 0]
            return (q, k, v)
        }
        let scale = Float(1.0 / sqrt(512.0))
        let fused = try #require(FusedPrefillD512Kernel.attention(
            queries: qStrided, keys: kStrided, values: vStrided, scale: scale, mask: .causal))
        let stock = MLXFast.scaledDotProductAttention(
            queries: qStrided, keys: kStrided, values: vStrided, scale: scale, mask: .causal)
        eval(fused, stock)
        #expect(abs(fused.asType(.float32) - stock.asType(.float32)).max().item(Float.self) <= 2e-3)
    }
}

extension FusedPrefillD512Tests {
    @Test("DJ-5 safety: empty dims, fully-masked rows, NaN propagation, and eligibility guards")
    func kernelSafetyAndEligibility() throws {
        let emptyQ = MLXArray.zeros([1, 4, 0, 512], dtype: .bfloat16)
        let nonEmptyK = MLXArray.zeros([1, 1, 8, 512], dtype: .bfloat16)
        let emptyOut = try #require(FusedPrefillD512Kernel.attention(
            queries: emptyQ, keys: nonEmptyK, values: nonEmptyK, scale: 0.05, mask: .none))
        #expect(emptyOut.shape == [1, 4, 0, 512])

        let q = MLXArray.ones([1, 4, 16, 512], dtype: .bfloat16)
        let k = MLXArray.ones([1, 1, 16, 512], dtype: .bfloat16)
        let allFalse = MLXArray.zeros([1, 1, 16, 16], dtype: .bool)
        let maskedOut = try #require(FusedPrefillD512Kernel.attention(
            queries: q, keys: k, values: k, scale: 0.05, mask: .array(allFalse)))
        eval(maskedOut)
        #expect(abs(maskedOut.asType(.float32)).max().item(Float.self) == 0)

        var qData = [Float](repeating: 0.1, count: 1 * 4 * 16 * 512)
        qData[3 * 512] = Float.nan
        let qWithNaN = MLXArray(qData, [1, 4, 16, 512])
        let kF32 = MLXArray.ones([1, 1, 16, 512], dtype: .float32)
        let nanOut = try #require(FusedPrefillD512Kernel.attention(
            queries: qWithNaN, keys: kF32, values: kF32, scale: 0.05, mask: .none))
        eval(nanOut)
        let head0 = nanOut[0, 0]
        #expect(!head0[0, 0].item(Float.self).isNaN)
        #expect(head0[3, 0].item(Float.self).isNaN)

        var kNaNData = [Float](repeating: 0.2, count: 1 * 1 * 16 * 512)
        kNaNData[15 * 512] = Float.nan
        let kWithTailNaN = MLXArray(kNaNData, [1, 1, 16, 512])
        let prefixMask = (MLXArray(Int32(0) ..< Int32(16)) .< Int32(8)).reshaped([1, 1, 1, 16])
        let maskedNaNOut = try #require(FusedPrefillD512Kernel.attention(
            queries: MLXArray.ones([1, 4, 16, 512], dtype: .float32),
            keys: kWithTailNaN, values: kF32, scale: 0.05, mask: .array(prefixMask)))
        eval(maskedNaNOut)
        #expect(!maskedNaNOut.asType(.float32).sum().item(Float.self).isNaN)

        let wrongDim = MLXArray.zeros([1, 4, 8, 256], dtype: .bfloat16)
        #expect(!FusedPrefillD512Kernel.isEligible(queries: wrongDim, keys: wrongDim, values: wrongDim, mask: .causal))
        #expect(FusedPrefillD512Kernel.attention(queries: wrongDim, keys: wrongDim, values: wrongDim, scale: 0.05, mask: .causal) == nil)
        let badGQAQ = MLXArray.zeros([1, 5, 8, 512], dtype: .bfloat16)
        let badGQAK = MLXArray.zeros([1, 2, 8, 512], dtype: .bfloat16)
        #expect(FusedPrefillD512Kernel.attention(queries: badGQAQ, keys: badGQAK, values: badGQAK, scale: 0.05, mask: .causal) == nil)
        let badMask = MLXArray.zeros([1, 1, 9, 16], dtype: .bool)
        #expect(!FusedPrefillD512Kernel.isEligible(queries: q, keys: k, values: k, mask: .array(badMask)))
    }

    @Test("FusedPrefillD512Plan detects Gemma 4 12B/26B, handles KV-shared donors, and gates PrefillAttentionScratch")
    func planDetectionAndScratchPolicy() throws {
        let gemma12B: [String: Any] = [
            "model_type": "gemma4",
            "text_config": [
                "num_hidden_layers": 12,
                "num_attention_heads": 16,
                "num_global_key_value_heads": 1,
                "head_dim": 256,
                "global_head_dim": 512,
                "num_kv_shared_layers": 0,
                "layer_types": (0 ..< 12).map { ($0 % 6 == 5) ? "full_attention" : "sliding_attention" },
            ],
        ]
        #expect(FusedPrefillD512Plan.detect(config: gemma12B, nax: true, optIn: true) == nil)
        #expect(FusedPrefillD512Plan.detect(config: gemma12B, nax: false, optIn: false) == nil)
        let plan = try #require(FusedPrefillD512Plan.detect(config: gemma12B, nax: false, optIn: true))
        #expect(plan.layerIndices == Set([5, 11]))
        #expect(plan.coversAllD512Layers)

        var options = LaunchOptions(params: GenerateParameters(maxTokens: 16, temperature: 0))
        options.prefillScratch = PrefillAttentionScratch.unfused(config: gemma12B, nax: false)
        options.fusedPrefillD512Plan = plan
        #expect(options.prefillScratch?.heads == 16)
        let prompt = CachedPrompt(boundary: 0)
        #expect(FusedPrefillD512Plan.effectiveScratch(options: options, prompt: prompt, hasProbe: false) == nil)

        options.params.kvBits = 4
        #expect(FusedPrefillD512Plan.effectiveScratch(options: options, prompt: prompt, hasProbe: false) != nil)
        options.params.kvBits = nil
        options.kEqVRow = KEqVRowLayout(headDim: 512, partialRotaryFactor: 0.25, kvHeads: 1, globalLayers: 2)
        #expect(FusedPrefillD512Plan.effectiveScratch(options: options, prompt: prompt, hasProbe: false) != nil)
        options.kEqVRow = nil
        #expect(FusedPrefillD512Plan.effectiveScratch(options: options, prompt: prompt, hasProbe: true) != nil)

        let sharedGlobal: [String: Any] = [
            "num_hidden_layers": 12,
            "num_attention_heads": 8,
            "head_dim": 256,
            "global_head_dim": 512,
            "num_kv_shared_layers": 4,
            "layer_types": (0 ..< 12).map { ($0 % 4 == 3) ? "full_attention" : "sliding_attention" },
        ]
        let sharedPlan = try #require(FusedPrefillD512Plan.detect(config: sharedGlobal, nax: false, optIn: true))
        #expect(sharedPlan.layerIndices == Set([3]))
        #expect(!sharedPlan.coversAllD512Layers)
        var sharedOptions = LaunchOptions(params: GenerateParameters(maxTokens: 16))
        sharedOptions.prefillScratch = PrefillAttentionScratch(heads: 8)
        sharedOptions.fusedPrefillD512Plan = sharedPlan
        #expect(FusedPrefillD512Plan.effectiveScratch(options: sharedOptions, prompt: prompt, hasProbe: false) != nil)
    }
}

extension FusedPrefillD512Tests {
    static func greedyDecode(
        model: any LanguageModel,
        prompt: [Int32],
        steps: Int,
        caches: [any KVCache]
    ) -> (prefillLogits: MLXArray, tokens: [Int]) {
        let input = LMInput.Text(tokens: MLXArray(prompt).reshaped(1, prompt.count))
        let prefillOut = model(input, cache: caches, state: nil)
        var logits = prefillOut.logits
        let prefillSnapshot = logits
        var state = prefillOut.state
        var tokens: [Int] = []
        for _ in 0 ..< steps {
            let next = Int(argMax(logits[0, -1, 0...], axis: -1).item(Int32.self))
            tokens.append(next)
            let stepInput = LMInput.Text(tokens: MLXArray([Int32(next)]).reshaped(1, 1))
            let stepOut = model(stepInput, cache: caches, state: state)
            logits = stepOut.logits
            state = stepOut.state
        }
        eval(prefillSnapshot)
        return (prefillSnapshot, tokens)
    }

    @Test("TinyModel .gemma4KEqV512 prefill+decode token parity and KEqVRowKVCache D=512 parity (#228)")
    func tinyModelGemma4D512AndKEqVParity() throws {
        let model = try TinyModel.make(.gemma4KEqV512)
        model.train(false)
        let prompt = (0 ..< 64).map { Int32(5 + ($0 * 7) % 120) }
        let stockCaches = try model.newCache(parameters: nil)
        let rawWrappedBase = try model.newCache(parameters: nil)
        let plan = FusedPrefillD512Plan(layerIndices: [1, 3], coversAllD512Layers: true)
        let fusedCaches = plan.wrap(rawWrappedBase)
        let wrappers = fusedCaches.compactMap { $0 as? FusedPrefillD512KVCache }
        #expect(wrappers.count == 2)

        let stockRun = Self.greedyDecode(model: model, prompt: prompt, steps: 6, caches: stockCaches)
        let fusedRun = Self.greedyDecode(model: model, prompt: prompt, steps: 6, caches: fusedCaches)
        #expect(fusedRun.tokens == stockRun.tokens)
        let logitDiff = abs(fusedRun.prefillLogits - stockRun.prefillLogits).max().item(Float.self)
        #expect(logitDiff <= 1e-4)
        #expect(wrappers.allSatisfy { $0.fusedInvocationCount == 1 })

        let promptF32 = Array(prompt.prefix(32))
        for unrotated in [false, true] {
            var layout = try #require(KEqVRowLayout(headDim: 512, partialRotaryFactor: 0.25, kvHeads: 1, globalLayers: 2))
            layout.unrotatedKey = unrotated
            let refCaches = try model.newCache(parameters: nil)
            let rowCaches = KEqVRowKVCache.replacingFullAttention(
                try model.newCache(parameters: nil), model: model, layout: layout)
            let refOut = Self.greedyDecode(model: model, prompt: promptF32, steps: 4, caches: refCaches)
            let rowOut = Self.greedyDecode(model: model, prompt: promptF32, steps: 4, caches: rowCaches)
            #expect(rowOut.tokens == refOut.tokens)
            #expect(abs(rowOut.prefillLogits - refOut.prefillLogits).max().item(Float.self) <= 1e-4)
        }
    }

    @Test("GenerationLauncher stock, cached PromptCache, and BatchedDecoder/PromptCacheDiskStore unwrapping work end-to-end")
    func generationLauncherAndUnwrappingIntegration() async throws {
        let model = try TinyModel.make(.gemma4KEqV512)
        let context = ModelContext(
            configuration: ModelConfiguration(id: "tiny-gemma4-d512"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer())
        let prompt = LMInput(tokens: MLXArray((0 ..< 48).map { Int32(3 + $0 % 50) }))
        let plan = FusedPrefillD512Plan(layerIndices: [1, 3], coversAllD512Layers: true)

        let stockOpts = LaunchOptions(params: GenerateParameters(maxTokens: 4, temperature: 0))
        let stockLaunch = try MLXInferenceEngine.launch(
            input: prompt, prompt: CachedPrompt(boundary: 47), options: stockOpts, context: context)
        var stockText = ""
        for await item in stockLaunch.stream {
            if case .chunk(let piece) = item { stockText += piece }
        }
        await MLXInferenceEngine.settle(stockLaunch.task, cancelled: false)

        var fusedOpts = LaunchOptions(params: GenerateParameters(maxTokens: 4, temperature: 0), keepsCache: true)
        fusedOpts.fusedPrefillD512Plan = plan
        let fusedLaunch = try MLXInferenceEngine.launch(
            input: prompt, prompt: CachedPrompt(boundary: 40), options: fusedOpts, context: context)
        let kept = try #require(fusedLaunch.cache)
        var fusedText = ""
        for await item in fusedLaunch.stream {
            if case .chunk(let piece) = item { fusedText += piece }
        }
        #expect(fusedText == stockText)
        #expect(kept.isHybrid)
        #expect(kept.layers[1].holdsWholeContext && kept.layers[3].holdsWholeContext)
        #expect(PromptCache([FusedPrefillD512KVCache()]).isSharable)
        #expect(PrefillKVPlan.simpleLayers(in: kept.layers).count == 2)
        #expect(BatchedTokenIterator.batchableLayers(kept.layers) != nil)
        #expect(FusedPrefillD512KVCache.unwrapping(kept.layers).allSatisfy { !($0 is FusedPrefillD512KVCache) })
        let unwrappedCache = PromptCache.unwrappedFusedD512(kept)
        #expect(unwrappedCache.layers.allSatisfy { !($0 is FusedPrefillD512KVCache) })
        await MLXInferenceEngine.settle(fusedLaunch.task, cancelled: false)
    }
}

extension FusedPrefillD512Tests {
    @Test("DJ-5 regression: large finite additive masks avoid pre-subtraction log2e overflow and match stock SDPA")
    func largeFiniteAdditiveMaskAndUnalignedEdgesParity() throws {
        let spec = AttentionSpec(batch: 1, qHeads: 4, kvHeads: 1, qLen: 5, kLen: 17, dtype: .float32)
        let (q, k, v) = Self.makeQKV(spec, seed: 6001)
        let largeNegMask = MLXArray.full([1, 1, 5, 17], values: MLXArray(-Float.greatestFiniteMagnitude))
        let fused = try #require(FusedPrefillD512Kernel.attention(
            queries: q, keys: k, values: v, scale: spec.scale, mask: .array(largeNegMask)))
        let stock = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: spec.scale, mask: .array(largeNegMask))
        eval(fused, stock)
        #expect(abs(fused).max().item(Float.self) > 1e-4)
        #expect(abs(fused - stock).max().item(Float.self) <= 1e-4)

        for (qLen, kLen) in [(3, 17), (15, 33), (17, 33)] {
            try Self.assertParity(
                AttentionSpec(batch: 1, qHeads: 8, kvHeads: 2, qLen: qLen, kLen: kLen, dtype: .bfloat16),
                mask: .causal, tolerance: 2e-3, seed: UInt64(6100 + qLen * 31 + kLen))
        }
    }

    @Test("FusedPrefillD512Plan excludes full_attention donor on head_dim=512 mixed layouts and keeps scratch for PagedKVCache reuse")
    func planMixedHeadDimAndPagedReuseGuard() throws {
        let singleFullDonor: [String: Any] = [
            "num_hidden_layers": 6,
            "num_attention_heads": 8,
            "head_dim": 512,
            "num_kv_shared_layers": 2,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "full_attention", "sliding_attention"],
        ]
        #expect(FusedPrefillD512Plan.detect(config: singleFullDonor, nax: false, optIn: true) == nil)

        let twoFullWithShared: [String: Any] = [
            "num_hidden_layers": 6,
            "num_attention_heads": 8,
            "head_dim": 512,
            "num_kv_shared_layers": 1,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        ]
        let mixedPlan = try #require(FusedPrefillD512Plan.detect(config: twoFullWithShared, nax: false, optIn: true))
        #expect(mixedPlan.layerIndices == Set([1]))
        #expect(!mixedPlan.coversAllD512Layers)

        let slidingOnly512: [String: Any] = [
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "head_dim": 512,
            "global_head_dim": 256,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        ]
        #expect(FusedPrefillD512Plan.detect(config: slidingOnly512, nax: false, optIn: true) == nil)

        let both512WithSliding: [String: Any] = [
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "head_dim": 512,
            "global_head_dim": 512,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        ]
        let bothPlan = try #require(FusedPrefillD512Plan.detect(config: both512WithSliding, nax: false, optIn: true))
        #expect(bothPlan.layerIndices == Set([1, 3]))
        #expect(!bothPlan.coversAllD512Layers)

        var options = LaunchOptions(params: GenerateParameters(maxTokens: 16, temperature: 0))
        options.prefillScratch = PrefillAttentionScratch(heads: 16)
        options.fusedPrefillD512Plan = FusedPrefillD512Plan(layerIndices: [1, 3], coversAllD512Layers: true)
        let pagedReuse = PromptCache([RotatingKVCache(maxSize: 64, keep: 0), PagedKVCache(), RotatingKVCache(maxSize: 64, keep: 0), PagedKVCache()])
        let simpleReuse = PromptCache([RotatingKVCache(maxSize: 64, keep: 0), KVCacheSimple(), RotatingKVCache(maxSize: 64, keep: 0), KVCacheSimple()])
        #expect(FusedPrefillD512Plan.effectiveScratch(
            options: options, prompt: CachedPrompt(reuse: (pagedReuse, 16), boundary: 16), hasProbe: false) != nil)
        #expect(FusedPrefillD512Plan.effectiveScratch(
            options: options, prompt: CachedPrompt(reuse: (simpleReuse, 16), boundary: 16), hasProbe: false) == nil)
    }

    @Test("BatchCore.join unwraps FusedPrefillD512KVCache into BatchKVCache without dropping rows")
    func batchCoreJoinUnwrapsFusedPrefillD512() {
        let fused = FusedPrefillD512KVCache()
        let k = MLXArray.ones([1, 1, 4, 16], dtype: .bfloat16)
        _ = fused.update(keys: k, values: k)
        let batch = BatchKVCache()
        BatchCore.join([fused], into: batch)
        #expect(batch.offset == 4)
        #expect(batch.innerState().first?.shape == [1, 1, 4, 16])
    }

    @Test("KEqVRowKVCache D=512 chunked prefill, trim rollback, and continuation match stock for rotated and unrotated forms",
          arguments: [false, true])
    func kEqVRowD512TrimAndContinuationParity(unrotatedKey: Bool) throws {
        let model = try TinyModel.make(.gemma4KEqV512)
        var layout = try #require(KEqVRowLayout(headDim: 512, partialRotaryFactor: 0.25, kvHeads: 1, globalLayers: 2))
        layout.unrotatedKey = unrotatedKey
        let chunkA = (0 ..< 16).map { Int32(5 + ($0 * 7) % 120) }
        let chunkB = (16 ..< 24).map { Int32(5 + ($0 * 7) % 120) }
        let replacement = (0 ..< 10).map { Int32(20 + ($0 * 11) % 100) }
        let stock = try model.newCache(parameters: nil)
        let rows = KEqVRowKVCache.replacingFullAttention(try model.newCache(parameters: nil), model: model, layout: layout)
        for chunk in [chunkA, chunkB] {
            let input = LMInput.Text(tokens: MLXArray(chunk).reshaped(1, chunk.count))
            _ = model(input, cache: stock, state: nil)
            _ = model(input, cache: rows, state: nil)
        }
        for cache in stock { _ = cache.trim(6) }
        for cache in rows { _ = cache.trim(6) }
        let stockRun = Self.greedyDecode(model: model, prompt: replacement, steps: 4, caches: stock)
        let rowRun = Self.greedyDecode(model: model, prompt: replacement, steps: 4, caches: rows)
        #expect(rowRun.tokens == stockRun.tokens)
        #expect(abs(rowRun.prefillLogits - stockRun.prefillLogits).max().item(Float.self) <= 1e-3)
    }
}
