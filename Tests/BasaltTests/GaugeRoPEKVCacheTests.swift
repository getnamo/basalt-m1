import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("GaugeRoPE KV cache: latent codes in place of full-attention K/V, parity with the stock cache at full rank (#647, #228)", .serialized)
struct GaugeRoPEKVCacheTests {
    static let tokens = (0 ..< 96).map { ($0 * 37 + 11) % 200 }
    static let rotaryDims = 4
    static let jointDims = 2 * (16 + 16)

    static func layout(carrierRank: Int, codeRank: Int?, calibrationTokens: Int = 64) -> GaugeRoPELayout {
        GaugeRoPELayout(
            rotaryDims: rotaryDims, ropeBase: 100_000, calibrationTokens: calibrationTokens, carrierRank: carrierRank, codeRank: codeRank)
    }

    static func caches(_ model: any LanguageModel, layout: GaugeRoPELayout?) throws -> [any KVCache] {
        let stock = try model.newCache(parameters: nil)
        return layout.map { GaugeRoPEKVCache.replacingFullAttention(stock, layout: $0) } ?? stock
    }

    static func chunkedLogits(_ model: any LanguageModel, caches: [any KVCache]) -> MLXArray {
        let parts = stride(from: 0, to: tokens.count, by: 32).map { start in
            model(MLXArray(Array(tokens[start ..< (start + 32)]))[.newAxis], cache: caches).asType(.float32)
        }
        return concatenated(parts, axis: 1)
    }

    static func greedy(_ model: any LanguageModel, caches: [any KVCache]) throws -> [Int] {
        let input = LMInput(tokens: MLXArray(tokens.map(Int32.init)))
        return Array(try TokenIterator(input: input, model: model, cache: caches, parameters: GenerateParameters(maxTokens: 8, temperature: 0)))
    }

    static func relativeError(_ approx: (MLXArray, MLXArray), _ exact: (MLXArray, MLXArray)) -> Double {
        let num = MLX.sum(MLX.square(approx.0 - exact.0)) + MLX.sum(MLX.square(approx.1 - exact.1))
        let den = MLX.sum(MLX.square(exact.0)) + MLX.sum(MLX.square(exact.1))
        return Double((num / den).item(Float.self)).squareRoot()
    }

    @Test("Full carrier and code rank: chunked logits within 1e-4 of the stock cache and identical greedy tokens, with every full-attention layer encoded")
    func fullRankMatchesStock() throws {
        let model = try TinyModel.make(.qwen35)
        let full = Self.layout(carrierRank: 2, codeRank: Self.jointDims)
        let gaugeCaches = try Self.caches(model, layout: full)
        let stock = Self.chunkedLogits(model, caches: try Self.caches(model, layout: nil))
        let gauge = Self.chunkedLogits(model, caches: gaugeCaches)
        #expect(abs(gauge - stock).max().item(Float.self) < 1e-4)
        let encoded = gaugeCaches.compactMap { $0 as? GaugeRoPEKVCache }
        #expect(!encoded.isEmpty)
        #expect(encoded.allSatisfy {
            $0.codec != nil && $0.encodedTokens == Self.tokens.count && $0.offset == Self.tokens.count
                && $0.compressedAttentionSteps > 0 && !$0.materializedForCaller
        })
        #expect(try Self.greedy(model, caches: try Self.caches(model, layout: full)) == Self.greedy(model, caches: try Self.caches(model, layout: nil)))
    }

    @Test("Reduced rank: K/V reconstruction error of captured full-attention K/V is below 1 and does not grow as the code rank rises to exact")
    func reducedRankErrorIsBounded() throws {
        let model = try TinyModel.make(.qwen35)
        let stock = try Self.caches(model, layout: nil)
        eval(model(MLXArray(Self.tokens)[.newAxis], cache: stock))
        let captured = try #require(stock.first { type(of: $0) == KVCacheSimple.self })
        let (keys, values) = (captured.state[0], captured.state[1])
        let errors = [8, 24, 48, Self.jointDims].map { rank -> Double in
            let cache = GaugeRoPEKVCache(layout: Self.layout(carrierRank: 1, codeRank: rank, calibrationTokens: Self.tokens.count))
            let error = Self.relativeError(cache.update(keys: keys, values: values), (keys, values))
            #expect(cache.codec?.elementsPerToken == Self.rotaryDims + rank)
            return error
        }
        #expect(errors[0] < 1)
        #expect(zip(errors, errors.dropFirst()).allSatisfy { $1 <= $0 + 1e-5 }, "\(errors)")
        #expect(errors[errors.count - 1] < 1e-4, "\(errors)")
    }

    @Test("Reduced rank decodes: finite chunked logits and the requested number of greedy tokens")
    func reducedRankDecodeIsFinite() throws {
        let model = try TinyModel.make(.qwen35)
        let reduced = Self.layout(carrierRank: 1, codeRank: 16, calibrationTokens: 32)
        let logits = Self.chunkedLogits(model, caches: try Self.caches(model, layout: reduced))
        #expect(all(isFinite(logits)).item(Bool.self))
        #expect(try Self.greedy(model, caches: try Self.caches(model, layout: reduced)).count == 8)
    }

    @Test("Before the calibration window fills the cache holds exact K/V and returns them unchanged")
    func exactUntilCalibrated() throws {
        let keys = MLXRandom.normal([1, 2, 10, 16], key: MLXRandom.key(6476))
        let values = MLXRandom.normal([1, 2, 10, 16], key: MLXRandom.key(6477))
        let cache = GaugeRoPEKVCache(layout: Self.layout(carrierRank: 1, codeRank: 8))
        let (k, v) = cache.update(keys: keys, values: values)
        #expect(cache.codec == nil && cache.offset == 10 && cache.encodedTokens == 0)
        #expect(abs(k - keys).max().item(Float.self) == 0 && abs(v - values).max().item(Float.self) == 0)
    }

    @Test("The per-frequency carrier basis is the same whether calibrated on pre-RoPE or post-RoPE keys")
    func carrierIgnoresRoPE() {
        let keys = MLXRandom.normal([128, 4, 16], key: MLXRandom.key(6478)) * MLXArray([3.0, 1.5, 0.5, 0.1] as [Float]).reshaped([1, 4, 1])
        let projector = { (carrier: GaugeRoPECarrier) in matmul(carrier.basis, carrier.basis.transposed(0, 2, 1)) }
        let pre = GaugeRoPECarrier.calibrate(keys: keys, rotaryDims: 16, carrierHeads: 2)
        let post = GaugeRoPECarrier.calibrate(keys: GaugeRoPERotary.apply(keys, rotaryDims: 16, base: 10_000, offset: 300), rotaryDims: 16, carrierHeads: 2)
        #expect(abs(projector(pre) - projector(post)).max().item(Float.self) < 1e-3)
    }

    @Test("Default code rank fills 0.6x the k8v4 bytes of Qwen3.8 with 8-bit carrier + 4-bit joint codes, and the geometry sizes gaugerope at that budget")
    func byteBudget() throws {
        let rank = GaugeRoPECodec.defaultCodeRank(heads: 4, keyDim: 256, valueDim: 256, carrierElements: 2 * 64)
        #expect(rank == 1472)
        let k8v4PerLayer = 4 * (256 * KVCacheGeometry.bytesPerElement(kvBits: 8) + 256 * KVCacheGeometry.bytesPerElement(kvBits: 4))
        let carrierBytes = 128.0 * KVCacheGeometry.bytesPerElement(kvBits: 8, groupSize: 64)
        let jointBytes = Double(rank) * KVCacheGeometry.bytesPerElement(kvBits: 4, groupSize: 64)
        let nextJointBytes = Double(rank + 64) * KVCacheGeometry.bytesPerElement(kvBits: 4, groupSize: 64)
        #expect(carrierBytes + jointBytes <= 0.6 * k8v4PerLayer)
        #expect(carrierBytes + nextJointBytes > 0.6 * k8v4PerLayer)
        let config: [String: Any] = [
            "num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 256,
            "full_attention_interval": 4,
        ]
        let geometry = try #require(KVCacheGeometry(config: config))
        #expect(abs(geometry.bytesPerToken(.gaugeRoPE) - 0.6 * geometry.bytesPerToken(.k8v4)) < 1e-9)
        #expect(geometry.bytesPerToken(.gaugeRoPE) < geometry.bytesPerToken(nil) / 4)
    }
}

extension GaugeRoPEKVCacheTests {
    @Test("Zero-decompression query-side absorbed attention matches decoded SDPA across causal prefill, single-token decode, explicit masks, and 8-bit/4-bit quantized storage")
    func querySideAbsorbedScoringMatchesDecodedSDPA() throws {
        let (qHeads, kvHeads, headDim, rotDims, seqLen) = (8, 4, 64, 32, 96)
        let scale = 1.0 / Float(headDim).squareRoot()
        let keys = (MLXRandom.normal([1, kvHeads, seqLen, headDim], dtype: .float32, key: MLXRandom.key(6490)) + Float(0.75)).asType(.bfloat16)
        let values = (MLXRandom.normal([1, kvHeads, seqLen, headDim], dtype: .float32, key: MLXRandom.key(6491)) - Float(0.5)).asType(.bfloat16)
        let queries = MLXRandom.normal([1, qHeads, seqLen, headDim], dtype: .float32, key: MLXRandom.key(6492)).asType(.bfloat16)
        let layout = GaugeRoPELayout(rotaryDims: rotDims, ropeBase: 100_000, calibrationTokens: seqLen, carrierRank: 2, codeRank: 128)
        let codec = GaugeRoPECodec.calibrate(
            keys: GaugeRoPEKVCache.tokenMajor(keys), values: GaugeRoPEKVCache.tokenMajor(values), layout: layout)
        #expect(codec.usesQuantizedCarrier && codec.usesQuantizedJoint)
        let cache = GaugeRoPEKVCache(layout: layout, codec: codec)
        let absorbedPrefill = cache.updateAndAttend(queries: queries, keys: keys, values: values, scale: scale, mask: .causal)
        #expect(cache.compressedAttentionSteps == 1 && !cache.materializedForCaller)
        let expectedBytes = Int(codec.bytesPerToken) * seqLen
        #expect(cache.storedBytes == expectedBytes)
        let refCache = GaugeRoPEKVCache(layout: layout, codec: codec)
        let (decodedK, decodedV) = refCache.update(keys: keys, values: values)
        let stockPrefill = MLXFast.scaledDotProductAttention(
            queries: queries, keys: decodedK, values: decodedV, scale: scale, mask: .causal)
        eval(absorbedPrefill, stockPrefill)
        #expect(abs(absorbedPrefill.asType(.float32) - stockPrefill.asType(.float32)).max().item(Float.self) < 4e-2)
        let qStep = MLXRandom.normal([1, qHeads, 1, headDim], dtype: .float32, key: MLXRandom.key(6493)).asType(.bfloat16)
        let kStep = (MLXRandom.normal([1, kvHeads, 1, headDim], dtype: .float32, key: MLXRandom.key(6494)) + Float(0.75)).asType(.bfloat16)
        let vStep = (MLXRandom.normal([1, kvHeads, 1, headDim], dtype: .float32, key: MLXRandom.key(6495)) - Float(0.5)).asType(.bfloat16)
        let absorbedStep = cache.updateAndAttend(queries: qStep, keys: kStep, values: vStep, scale: scale, mask: .none)
        let (stepK, stepV) = refCache.update(keys: kStep, values: vStep)
        let stockStep = MLXFast.scaledDotProductAttention(queries: qStep, keys: stepK, values: stepV, scale: scale, mask: .none)
        eval(absorbedStep, stockStep)
        #expect(abs(absorbedStep.asType(.float32) - stockStep.asType(.float32)).max().item(Float.self) < 2e-2)
        #expect(cache.compressedAttentionSteps == 2 && !cache.materializedForCaller)
    }

    @Test("Signed DCT-IV mixing is orthonormal across arbitrary ranks and cuts 4-bit group-64 quantization error on decaying PCA spectra")
    func signedDCT4OrthonormalAndReducesQuantizationError() {
        for rank in [64, 192] {
            let q = GaugeRoPECodec.signedDCT4(rank: rank)
            let gram = matmul(q.T, q)
            let eye = MLXArray.eye(rank, dtype: .float32)
            eval(gram)
            #expect(abs(gram - eye).max().item(Float.self) < 1e-4, "rank=\(rank)")
        }
        let rank = 128
        let spectrum = MLX.exp(MLXArray(0 ..< rank).asType(.float32) * Float(-0.08))
        let raw = MLXRandom.normal([64, rank], dtype: .float32, key: MLXRandom.key(6496)) * spectrum
        let qRaw = MLX.quantized(raw, groupSize: 64, bits: 4, mode: .affine)
        let rawHat = MLX.dequantized(qRaw.wq, scales: qRaw.scales, biases: qRaw.biases, groupSize: 64, bits: 4, mode: .affine)
        let rot = GaugeRoPECodec.signedDCT4(rank: rank)
        let mixed = matmul(raw, rot)
        let qMixed = MLX.quantized(mixed, groupSize: 64, bits: 4, mode: .affine)
        let mixedHat = matmul(
            MLX.dequantized(qMixed.wq, scales: qMixed.scales, biases: qMixed.biases, groupSize: 64, bits: 4, mode: .affine), rot.T)
        let rawErr = MLX.sum(MLX.square(rawHat - raw)).item(Float.self)
        let mixedErr = MLX.sum(MLX.square(mixedHat - raw)).item(Float.self)
        #expect(mixedErr < 0.5 * rawErr, "mixedErr=\(mixedErr) rawErr=\(rawErr)")
    }

    @Test("Query-whitened K/V-balanced calibration beats unwhitened calibration when K and V scales are imbalanced")
    func queryWhitenedCalibrationImprovesAttentionAccuracy() {
        let (qHeads, kvHeads, headDim, rotDims, tokens) = (8, 4, 32, 8, 256)
        let scale = 1.0 / Float(headDim).squareRoot()
        let keysRaw = MLXRandom.normal([1, kvHeads, tokens, headDim], dtype: .float32, key: MLXRandom.key(6497)) * Float(8.0) + Float(4.0)
        let valuesRaw = MLXRandom.normal([1, kvHeads, tokens, headDim], dtype: .float32, key: MLXRandom.key(6498)) * Float(0.25) - Float(2.0)
        let queries = MLXRandom.normal([1, qHeads, tokens, headDim], dtype: .float32, key: MLXRandom.key(6499))
        let layout = GaugeRoPELayout(rotaryDims: rotDims, ropeBase: 100_000, calibrationTokens: tokens, carrierRank: 2, codeRank: 96)
        var acc = GaugeRoPEQueryAccumulator()
        acc.observe(queries: queries, kvHeads: kvHeads, rotaryDims: rotDims)
        let unwhitened = GaugeRoPECodec.calibrate(
            keys: GaugeRoPEKVCache.tokenMajor(keysRaw), values: GaugeRoPEKVCache.tokenMajor(valuesRaw), layout: layout, queryMetric: nil)
        let whitened = GaugeRoPECodec.calibrate(
            keys: GaugeRoPEKVCache.tokenMajor(keysRaw), values: GaugeRoPEKVCache.tokenMajor(valuesRaw), layout: layout, queryMetric: acc.finish())
        let exact = MLXFast.scaledDotProductAttention(queries: queries, keys: keysRaw, values: valuesRaw, scale: scale, mask: .causal)
        let outUnwhitened = GaugeRoPEKVCache(layout: layout, codec: unwhitened).updateAndAttend(
            queries: queries, keys: keysRaw, values: valuesRaw, scale: scale, mask: .causal)
        let outWhitened = GaugeRoPEKVCache(layout: layout, codec: whitened).updateAndAttend(
            queries: queries, keys: keysRaw, values: valuesRaw, scale: scale, mask: .causal)
        let errUnwhitened = GaugeRoPEArms.relativeError([outUnwhitened], [exact])
        let errWhitened = GaugeRoPEArms.relativeError([outWhitened], [exact])
        #expect(errWhitened < errUnwhitened, "whitened=\(errWhitened) unwhitened=\(errUnwhitened)")
    }

    @Test("Pre-allocated code buffer grows cleanly past step=256 and copied caches stay isolated on subsequent appends")
    func bufferGrowthAndCopyIsolation() throws {
        let (qHeads, kvHeads, headDim, rotDims) = (4, 2, 32, 8)
        let scale = 1.0 / Float(headDim).squareRoot()
        let calKeys = MLXRandom.normal([1, kvHeads, 64, headDim], dtype: .float32, key: MLXRandom.key(6500))
        let calValues = MLXRandom.normal([1, kvHeads, 64, headDim], dtype: .float32, key: MLXRandom.key(6501))
        let layout = GaugeRoPELayout(rotaryDims: rotDims, ropeBase: 100_000, calibrationTokens: 64, carrierRank: 1, codeRank: 32)
        let codec = GaugeRoPECodec.calibrate(
            keys: GaugeRoPEKVCache.tokenMajor(calKeys), values: GaugeRoPEKVCache.tokenMajor(calValues), layout: layout)
        let cache = GaugeRoPEKVCache(layout: layout, codec: codec)
        for chunk in 0 ..< 5 {
            let k = MLXRandom.normal([1, kvHeads, 60, headDim], dtype: .float32, key: MLXRandom.key(UInt64(6510 + chunk)))
            let v = MLXRandom.normal([1, kvHeads, 60, headDim], dtype: .float32, key: MLXRandom.key(UInt64(6520 + chunk)))
            let q = MLXRandom.normal([1, qHeads, 60, headDim], dtype: .float32, key: MLXRandom.key(UInt64(6530 + chunk)))
            _ = cache.updateAndAttend(queries: q, keys: k, values: v, scale: scale, mask: .causal)
        }
        #expect(cache.encodedTokens == 300 && cache.offset == 300)
        let copyA = try #require(cache.copy() as? GaugeRoPEKVCache)
        let copyB = try #require(cache.copy() as? GaugeRoPEKVCache)
        let kA = MLXRandom.normal([1, kvHeads, 1, headDim], dtype: .float32, key: MLXRandom.key(6540))
        let vA = MLXRandom.normal([1, kvHeads, 1, headDim], dtype: .float32, key: MLXRandom.key(6541))
        let qCheck = MLXRandom.normal([1, qHeads, 1, headDim], dtype: .float32, key: MLXRandom.key(6542))
        let kB = MLXRandom.normal([1, kvHeads, 1, headDim], dtype: .float32, key: MLXRandom.key(6543))
        let vB = MLXRandom.normal([1, kvHeads, 1, headDim], dtype: .float32, key: MLXRandom.key(6544))
        _ = cache.updateAndAttend(queries: qCheck, keys: kA, values: vA, scale: scale, mask: .none)
        let outA = copyA.updateAndAttend(queries: qCheck, keys: kB, values: vB, scale: scale, mask: .none)
        let outB = copyB.updateAndAttend(queries: qCheck, keys: kB, values: vB, scale: scale, mask: .none)
        eval(outA, outB)
        #expect(abs(outA - outB).max().item(Float.self) == 0)
    }
}

extension GaugeRoPEKVCacheTests {
    @Test("Zero-energy NoPE KV head clamps query whitening to the global floor so FP16 runtime projections and compressed attention stay finite (#647)")
    func zeroEnergyNopeHeadStaysFiniteInFP16() {
        let (kvHeads, headDim, rotDims, seqLen) = (2, 32, 8, 64)
        let scale = 1.0 / Float(headDim).squareRoot()
        let keys = MLXRandom.normal([1, kvHeads, seqLen, headDim], dtype: .float32, key: MLXRandom.key(6601))
        let values = MLXRandom.normal([1, kvHeads, seqLen, headDim], dtype: .float32, key: MLXRandom.key(6602))
        let qActive = MLXRandom.normal([1, 2, seqLen, headDim], dtype: .float32, key: MLXRandom.key(6603))
        let qSilentRot = MLXRandom.normal([1, 2, seqLen, rotDims], dtype: .float32, key: MLXRandom.key(6604))
        let qSilentNope = MLXArray.zeros([1, 2, seqLen, headDim - rotDims], dtype: .float32)
        let qSilent = concatenated([qSilentRot, qSilentNope], axis: -1)
        let queries = concatenated([qActive, qSilent], axis: 1)
        var acc = GaugeRoPEQueryAccumulator()
        acc.observe(queries: queries, kvHeads: kvHeads, rotaryDims: rotDims)
        let layout = GaugeRoPELayout(rotaryDims: rotDims, ropeBase: 100_000, calibrationTokens: seqLen, carrierRank: 1, codeRank: 48)
        let codec = GaugeRoPECodec.calibrate(
            keys: GaugeRoPEKVCache.tokenMajor(keys), values: GaugeRoPEKVCache.tokenMajor(values),
            layout: layout, queryMetric: acc.finish())
        let maxDec = abs(codec.decoder).max().item(Float.self)
        #expect(maxDec.isFinite && maxDec < 100.0, "maxDec=\(maxDec)")
        let proj = codec.runtimeProjections(dtype: .float16)
        eval(proj.encoder, proj.decoderK, proj.decoderV, proj.meanV, proj.carrierBasisView)
        for tensor in [proj.encoder, proj.decoderK, proj.decoderV, proj.meanV, proj.carrierBasisView] {
            #expect(all(isFinite(tensor)).item(Bool.self))
        }
        let cache = GaugeRoPEKVCache(layout: layout, codec: codec)
        let out = cache.updateAndAttend(
            queries: queries.asType(.float16), keys: keys.asType(.float16), values: values.asType(.float16),
            scale: scale, mask: .causal)
        eval(out)
        #expect(all(isFinite(out)).item(Bool.self))
        #expect(cache.compressedAttentionSteps == 1 && !cache.materializedForCaller)
    }

    @Test("FP16 large-norm queries and keys pre-scale qSlice and sum carrier + joint scores in FP32 without overflowing FP16 (#647)")
    func fp16LargeNormScoresAvoidOverflow() {
        let (kvHeads, headDim, rotDims, seqLen) = (2, 64, 32, 16)
        let scale = 1.0 / Float(headDim).squareRoot()
        let kRotTop = MLXArray.ones([1, kvHeads, 1, rotDims], dtype: .float32) * Float(100.0)
        let kRotMid = MLXArray.ones([1, kvHeads, 7, rotDims], dtype: .float32) * Float(90.0)
        let kRotBot = MLXArray.ones([1, kvHeads, 8, rotDims], dtype: .float32) * Float(100.0)
        let kRot = concatenated([kRotTop, kRotMid, kRotBot], axis: 2)
            + MLXRandom.normal([1, kvHeads, seqLen, rotDims], dtype: .float32, key: MLXRandom.key(6610)) * Float(0.25)
        let kNopeTop = MLXArray.ones([1, kvHeads, 1, headDim - rotDims], dtype: .float32) * Float(100.0)
        let kNopeMid = MLXArray.ones([1, kvHeads, 7, headDim - rotDims], dtype: .float32) * Float(90.0)
        let kNopeBot = MLXArray.ones([1, kvHeads, 8, headDim - rotDims], dtype: .float32) * Float(-100.0)
        let kNope = concatenated([kNopeTop, kNopeMid, kNopeBot], axis: 2)
            + MLXRandom.normal([1, kvHeads, seqLen, headDim - rotDims], dtype: .float32, key: MLXRandom.key(6611)) * Float(0.25)
        let keys = concatenated([kRot, kNope], axis: -1).asType(.float16)
        let values = MLXRandom.normal([1, kvHeads, seqLen, headDim], dtype: .float32, key: MLXRandom.key(6612)).asType(.float16)
        let queries = (MLXArray.ones([1, 4, seqLen, headDim], dtype: .float32) * Float(100.0)
            + MLXRandom.normal([1, 4, seqLen, headDim], dtype: .float32, key: MLXRandom.key(6613)) * Float(0.25)).asType(.float16)
        let layout = GaugeRoPELayout(
            rotaryDims: rotDims, ropeBase: 100_000, calibrationTokens: seqLen,
            carrierRank: kvHeads, codeRank: kvHeads * (headDim + headDim))
        let codec = GaugeRoPECodec.calibrate(
            keys: GaugeRoPEKVCache.tokenMajor(keys), values: GaugeRoPEKVCache.tokenMajor(values), layout: layout)
        let cache = GaugeRoPEKVCache(layout: layout, codec: codec)
        let out = cache.updateAndAttend(queries: queries, keys: keys, values: values, scale: scale, mask: .none)
        let refCache = GaugeRoPEKVCache(layout: layout, codec: codec)
        let (decodedK, decodedV) = refCache.update(keys: keys, values: values)
        let stock = MLXFast.scaledDotProductAttention(queries: queries, keys: decodedK, values: decodedV, scale: scale, mask: .none)
        eval(out, stock)
        #expect(all(isFinite(out)).item(Bool.self))
        #expect(abs(out.asType(.float32) - stock.asType(.float32)).max().item(Float.self) < 5e-2)
    }

    @Test("An all-false boolean mask row produces finite attention outputs without NaN and preserves unmasked rows (#647)")
    func allFalseBooleanMaskRowStaysFinite() {
        let (qHeads, kvHeads, headDim, rotDims, seqLen) = (4, 2, 16, 4, 8)
        let scale = 1.0 / Float(headDim).squareRoot()
        let keys = MLXRandom.normal([1, kvHeads, seqLen, headDim], dtype: .float32, key: MLXRandom.key(6620))
        let values = MLXRandom.normal([1, kvHeads, seqLen, headDim], dtype: .float32, key: MLXRandom.key(6621))
        let queries = MLXRandom.normal([1, qHeads, seqLen, headDim], dtype: .float32, key: MLXRandom.key(6622))
        let layout = GaugeRoPELayout(rotaryDims: rotDims, ropeBase: 100_000, calibrationTokens: seqLen, carrierRank: 1, codeRank: 32)
        let codec = GaugeRoPECodec.calibrate(
            keys: GaugeRoPEKVCache.tokenMajor(keys), values: GaugeRoPEKVCache.tokenMajor(values), layout: layout)
        var maskBits = [Bool](repeating: false, count: seqLen * seqLen)
        for q in 1 ..< seqLen {
            for k in 0 ... q {
                maskBits[q * seqLen + k] = true
            }
        }
        let boolMask = MLXArray(maskBits).reshaped([1, 1, seqLen, seqLen])
        let cache = GaugeRoPEKVCache(layout: layout, codec: codec)
        let out = cache.updateAndAttend(queries: queries, keys: keys, values: values, scale: scale, mask: .array(boolMask))
        let refCache = GaugeRoPEKVCache(layout: layout, codec: codec)
        let (decodedK, decodedV) = refCache.update(keys: keys, values: values)
        let stock = MLXFast.scaledDotProductAttention(
            queries: queries, keys: decodedK, values: decodedV, scale: scale, mask: .array(boolMask))
        eval(out, stock)
        #expect(all(isFinite(out)).item(Bool.self))
        let activeOut = out[0..., 0..., 1..., 0...]
        let activeStock = stock[0..., 0..., 1..., 0...]
        #expect(abs(activeOut - activeStock).max().item(Float.self) < 1e-4)
    }

    @Test("FP32 inputs with quantized carrier and joint tracks encode and attend using the quantized projection dtype without error (#647)")
    func fp32InputsWithQuantizedTracksMatchDecodedSDPA() {
        let (qHeads, kvHeads, headDim, rotDims, seqLen) = (8, 4, 64, 32, 64)
        let scale = 1.0 / Float(headDim).squareRoot()
        let keys = MLXRandom.normal([1, kvHeads, seqLen, headDim], dtype: .float32, key: MLXRandom.key(6630))
        let values = MLXRandom.normal([1, kvHeads, seqLen, headDim], dtype: .float32, key: MLXRandom.key(6631))
        let queries = MLXRandom.normal([1, qHeads, seqLen, headDim], dtype: .float32, key: MLXRandom.key(6632))
        let layout = GaugeRoPELayout(rotaryDims: rotDims, ropeBase: 100_000, calibrationTokens: seqLen, carrierRank: 2, codeRank: 128)
        let codec = GaugeRoPECodec.calibrate(
            keys: GaugeRoPEKVCache.tokenMajor(keys), values: GaugeRoPEKVCache.tokenMajor(values), layout: layout)
        #expect(codec.usesQuantizedCarrier && codec.usesQuantizedJoint)
        let cache = GaugeRoPEKVCache(layout: layout, codec: codec)
        let out = cache.updateAndAttend(queries: queries, keys: keys, values: values, scale: scale, mask: .causal)
        let refCache = GaugeRoPEKVCache(layout: layout, codec: codec)
        let (decodedK, decodedV) = refCache.update(keys: keys, values: values)
        let stock = MLXFast.scaledDotProductAttention(queries: queries, keys: decodedK, values: decodedV, scale: scale, mask: .causal)
        eval(out, stock)
        #expect(out.dtype == .float32 && all(isFinite(out)).item(Bool.self))
        #expect(abs(out - stock).max().item(Float.self) < 2e-2)
    }
}

@Suite("GaugeRoPE routing and refusals: uncached launch plan, qwen3_5 allowlist, Gemma 4 and YaRN refused (#647)")
struct GaugeRoPEWiringTests {
    static var qwen38: [String: Any] { [
        "model_type": "qwen3_5",
        "text_config": [
            "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
            "rope_parameters": ["rope_type": "default", "rope_theta": 10_000_000, "partial_rotary_factor": 0.25] as [String: Any],
        ] as [String: Any],
    ] }

    static func refusal(_ config: [String: Any], ropeYarn: Double? = nil) -> String? {
        do {
            _ = try ModelCapabilities.gaugeRoPELayout(.gaugeRoPE, config: config, ropeYarn: ropeYarn, path: "m")
            return nil
        } catch {
            guard case .modelConfigurationInvalid(_, let reason) = error else { return "\(error)" }
            return reason
        }
    }

    @Test("A Qwen3.8 config gives the rotary layout; non-GaugeRoPE precisions need no layout")
    func qwenLayout() throws {
        let layout = try #require(try ModelCapabilities.gaugeRoPELayout(.gaugeRoPE, config: Self.qwen38, ropeYarn: nil, path: "m"))
        #expect(layout.rotaryDims == 64 && layout.ropeBase == 10_000_000)
        #expect(layout.calibrationTokens == 512 && layout.carrierRank == 2 && layout.codeRank == nil)
        #expect(try ModelCapabilities.gaugeRoPELayout(.q4, config: ["model_type": "gemma4"], ropeYarn: nil, path: "m") == nil)
        #expect(try ModelCapabilities.gaugeRoPELayout(nil, config: nil, ropeYarn: nil, path: "m") == nil)
    }

    @Test("Gemma 4 is refused naming p-RoPE, other families as unverified, YaRN and non-default RoPE as not plain")
    func refusals() {
        let gemma = Self.refusal(["model_type": "gemma4"])
        #expect(gemma?.contains("'gemma4'") == true && gemma?.contains("p-RoPE") == true)
        #expect(Self.refusal(["model_type": "gemma4_text"])?.contains("p-RoPE") == true)
        #expect(Self.refusal(["model_type": "llama"])?.contains("'llama'") == true)
        #expect(Self.refusal(Self.qwen38, ropeYarn: 2)?.contains("--rope-yarn") == true)
        var yarn = Self.qwen38
        let yarnRope: [String: Any] = ["rope_type": "yarn", "rope_theta": 1e7]
        yarn["text_config"] = ["num_attention_heads": 24, "head_dim": 256, "rope_parameters": yarnRope] as [String: Any]
        #expect(Self.refusal(yarn)?.contains("not plain") == true)
    }

    @Test("serve --kv-bits gaugerope refuses a Gemma 4 load before any weight is read")
    func gemmaLoadRefused() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("gaugerope-gemma4-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(#"{"model_type": "gemma4"}"#.utf8).write(to: dir.appendingPathComponent("config.json"))
        let engine = MLXInferenceEngine(EngineConfiguration(kvPrecision: .gaugeRoPE))
        let error = await #expect(throws: BasaltError.self) { try await engine.load(modelPath: dir.path) }
        guard case .modelConfigurationInvalid(_, let reason)? = error else {
            Issue.record("expected modelConfigurationInvalid, got \(String(describing: error))")
            return
        }
        #expect(reason.contains("p-RoPE"))
        #expect(await engine.isLoaded == false)
    }

    @Test("GaugeRoPE launches uncached on its own cache plan, never as quantized KV bits or a prompt-cache namespace")
    func routing() {
        let layout = GaugeRoPELayout(rotaryDims: 64, ropeBase: 10_000_000)
        let options = LaunchOptions(params: GenerateParameters(), kvPrecision: .gaugeRoPE, gaugeRoPE: layout)
        #expect(FreshCache.plan(options: options) == .gaugeRoPE(layout))
        #expect(FreshCache.plan(options: LaunchOptions(params: GenerateParameters(), kvPrecision: .gaugeRoPE)) == .stock)
        #expect(ModelCapabilities.unrestricted.kvBits(.gaugeRoPE) == nil)
        let settings = GenerationPlan.Settings(kvPrecision: .gaugeRoPE)
        #expect(GenerationPlan.cache(precision: .gaugeRoPE, settings).kvPrecision == .gaugeRoPE)
        let plan = GenerationPlan.make(GenerationRequest(prompt: "hi"), settings, GenerationPlan.Facts())
        #expect(!plan.batchable && !plan.drafts)
        #expect(GenerationPlan.cacheNamespace(GenerationRequest(prompt: "hi"), settings, cacheEnabled: true, media: .text, sameEpoch: true) == nil)
    }
}
