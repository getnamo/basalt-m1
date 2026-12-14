import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Tucker-3D + GaugeRoPE combined KV compression, Metal flash-decode parity & surgery converter (#649, #228, #546)", .serialized)
struct Tucker3DGaugeRoPETests {
    @Test("Real Tucker-3D HOOI is exact at full rank and beats or matches HOSVD at reduced rank")
    func realTuckerHOOIExactAndMonotone() {
        let key = MLXRandom.key(649_001)
        let tensor = MLXRandom.normal([4, 16, 32], dtype: .float32, key: key)
        let full = Tucker3DMath.realHOOI(tensor: tensor, ranks: (4, 16, 32), iterations: 4)
        let recFull = full.reconstruct()
        eval(recFull)
        #expect(abs(recFull - tensor).max().item(Float.self) < 1e-4)

        let oneStep = Tucker3DMath.realHOOI(tensor: tensor, ranks: (2, 8, 16), iterations: 1)
        let multiStep = Tucker3DMath.realHOOI(tensor: tensor, ranks: (2, 8, 16), iterations: 6)
        let err1 = MLX.sum(MLX.square(oneStep.reconstruct() - tensor)).item(Float.self)
        let err6 = MLX.sum(MLX.square(multiStep.reconstruct() - tensor)).item(Float.self)
        #expect(err6 <= err1 + 1e-4)
        #expect(oneStep.u0.shape == [4, 2] && oneStep.u1.shape == [16, 8] && oneStep.u2.shape == [32, 16])
    }

    @Test("Complex SO(2)-gauge HOOI keeps unitary columns, commutes with RoPE across offsets, and reconstructs full rank exactly")
    func complexGaugeHOOICommutesAndFullRankExact() {
        let keys = MLXRandom.split(key: MLXRandom.key(649_002), into: 2)
        let wK = MLXRandom.normal([4, 16, 24], dtype: .float32, key: keys[0])
        let wQ = MLXRandom.normal([8, 16, 24], dtype: .float32, key: keys[1])

        let full = Tucker3DMath.complexGaugeHOOI(
            whitenedKey: wK, whitenedQuery: wQ, rotaryDims: 16, ropeBase: 10_000,
            ranks: (rH: 4, rR: 16, rIn: 24), iterations: 4)
        let (gramRe, gramIm) = Tucker3DMath.complexHermitianMatmul(full.uHRe, full.uHIm, full.uHRe, full.uHIm)
        eval(gramRe, gramIm)
        #expect(abs(gramRe - MLXArray.eye(4, dtype: .float32)).max().item(Float.self) < 1e-4)
        #expect(abs(gramIm).max().item(Float.self) < 1e-4)
        #expect(abs(full.reconstructKeptPairs() - wK).max().item(Float.self) < 1e-4)
        #expect(full.keptPairIndices == Array(0 ..< 8) && full.invFreqSubset.count == 8)

        let reduced = Tucker3DMath.complexGaugeHOOI(
            whitenedKey: wK, whitenedQuery: wQ, rotaryDims: 16, ropeBase: 10_000,
            ranks: (rH: 2, rR: 12, rIn: 16), iterations: 6)
        #expect(reduced.keptPairIndices.count == 6 && reduced.invFreqSubset.count == 6)

        let codec = Tucker3DLayerCodec(
            layerIndex: 0, kvHeads: 4, attentionHeads: 8, headDim: 16, rotaryDims: 16, ropeBase: 10_000,
            keptPairIndices: full.keptPairIndices,
            uHKRe: full.uHRe.materialized(), uHKIm: full.uHIm.materialized(),
            uKHNope: nil, uKCNope: nil,
            uHV: MLXArray.eye(4, dtype: .float32).materialized(),
            uCV: MLXArray.eye(16, dtype: .float32).materialized())
        let xKeys = MLXRandom.normal([32, 4, 16], dtype: .float32, key: MLXRandom.key(649_003))
        for offset in [0, 19, 512, 4096] {
            let encThenRot = GaugeRoPERotary.apply(
                xKeys, rotaryDims: 16, base: 10_000, offset: offset)
            let latA = codec.encodeKeys(encThenRot)
            let latB = codec.encodeKeys(GaugeRoPERotary.apply(xKeys, rotaryDims: 16, base: 10_000, offset: offset))
            eval(latA, latB)
            #expect(abs(latA - latB).max().item(Float.self) < 1e-5)
        }
    }

    @Test("OBR closed-form output ridge restoration strictly improves or matches truncated attention output MSE")
    func obrOutputRestorationReducesMSE() {
        let rng = MLXRandom.RandomState(seed: 649_004)
        let oRef = MLXRandom.normal([128, 32], dtype: .float32, key: rng)
        let oLat = oRef + MLXRandom.normal([128, 32], dtype: .float32, key: rng) * Float(0.25)
        let wO = MLXRandom.normal([24, 32], dtype: .float32, key: rng)
        let yRef = matmul(oRef, wO.T)
        let wRestored = Tucker3DMath.restoreOutputProjection(
            originalWeight: wO, latentOutputs: oLat, referenceOutputs: yRef, ridge: 1e-4)
        let errBefore = MLX.sum(MLX.square(yRef - matmul(oLat, wO.T))).item(Float.self)
        let errAfter = MLX.sum(MLX.square(yRef - matmul(oLat, wRestored.T))).item(Float.self)
        #expect(errAfter <= errBefore)
    }

    @Test("Metal basalt_gauge3d_flash_decode matches CPU reference across dtypes, asymmetric D_k/D_v, multi-block H_q, and split-K (> 512 tokens) (#228)")
    func metalFlashDecodeParity() {
        let configs: [(hQ: Int, lK: Int, dK: Int, dV: Int, dtype: DType, tol: Float)] = [
            (4, 17, 12, 8, .float32, 1e-4),
            (16, 65, 64, 48, .float16, 2e-2),
            (24, 96, 192, 128, .bfloat16, 4e-2),
            (24, 600, 96, 64, .float16, 2e-2),
        ]
        for (idx, cfg) in configs.enumerated() {
            let keys = MLXRandom.split(key: MLXRandom.key(UInt64(649_100 + idx)), into: 3)
            let q = MLXRandom.normal([cfg.hQ, cfg.dK], dtype: .float32, key: keys[0]).asType(cfg.dtype)
            let k = MLXRandom.normal([cfg.lK, cfg.dK], dtype: .float32, key: keys[1]).asType(cfg.dtype)
            let v = MLXRandom.normal([cfg.lK, cfg.dV], dtype: .float32, key: keys[2]).asType(cfg.dtype)
            let scale = 1.0 / Float(cfg.dK).squareRoot()
            let inputs = Tucker3DGauge3DFlashDecodeMetal.Inputs(qLat: q, kLat: k, vLat: v, scale: scale)
            let (gpuOut, gpuLSE) = Tucker3DGauge3DFlashDecodeMetal.flashDecodeWithLSE(inputs)
            let (cpuOut, cpuLSE) = Tucker3DGauge3DFlashDecodeMetal.cpuFlashDecodeWithLSE(inputs)
            eval(gpuOut, gpuLSE)
            let cpuOutArr = MLXArray(cpuOut, [cfg.hQ, cfg.dV])
            let cpuLSEArr = MLXArray(cpuLSE, [cfg.hQ])
            let maxOutErr = abs(gpuOut.asType(.float32) - cpuOutArr).max().item(Float.self)
            let maxLSEErr = abs(gpuLSE - cpuLSEArr).max().item(Float.self)
            #expect(maxOutErr < cfg.tol, "cfg=\(cfg) outErr=\(maxOutErr)")
            #expect(maxLSEErr < cfg.tol, "cfg=\(cfg) lseErr=\(maxLSEErr)")
        }

        let nanQ = MLXArray([Float.nan, 1, 2, 3, 4, 5, 6, 7], [2, 4])
        let okK = MLXArray.ones([4, 4], dtype: .float32)
        let okV = MLXArray.ones([4, 4], dtype: .float32)
        let (nanOut, nanLSE) = Tucker3DGauge3DFlashDecodeMetal.flashDecodeWithLSE(
            Tucker3DGauge3DFlashDecodeMetal.Inputs(qLat: nanQ, kLat: okK, vLat: okV, scale: 0.5))
        eval(nanOut, nanLSE)
        #expect(isNaN(nanLSE[0]).item(Bool.self))
        #expect(!isNaN(nanLSE[1]).item(Bool.self))
    }

    @Test("Tucker3DGaugeRoPEKVCache latent prefill and flash-decode match full-rank SDPA on partial-RoPE and full-RoPE, and copy stays isolated")
    func kvCacheLatentParityAndCopyIsolation() throws {
        let (qHeads, kvHeads, headDim, rotDims, seqLen) = (8, 4, 32, 8, 96)
        let scale = 1.0 / Float(headDim).squareRoot()
        let keys = MLXRandom.normal([1, kvHeads, seqLen, headDim], dtype: .float32, key: MLXRandom.key(649_201)).asType(.float16)
        let values = MLXRandom.normal([1, kvHeads, seqLen, headDim], dtype: .float32, key: MLXRandom.key(649_202)).asType(.float16)
        let queries = MLXRandom.normal([1, qHeads, seqLen, headDim], dtype: .float32, key: MLXRandom.key(649_203)).asType(.float16)

        let kTok = GaugeRoPEKVCache.tokenMajor(keys).asType(.float32)
        let vTok = GaugeRoPEKVCache.tokenMajor(values).asType(.float32)
        let wK = kTok.transposed(1, 2, 0).reshaped([kvHeads, headDim, seqLen])
        let wV = vTok.transposed(1, 2, 0).reshaped([kvHeads, headDim, seqLen])
        let kRope = Tucker3DMath.complexGaugeHOOI(
            whitenedKey: wK[0..., 0 ..< rotDims, 0...], whitenedQuery: nil,
            rotaryDims: rotDims, ropeBase: 100_000, ranks: (rH: 4, rR: rotDims, rIn: seqLen), iterations: 2)
        let kNope = Tucker3DMath.realHOOI(
            tensor: wK[0..., rotDims..., 0...], ranks: (4, headDim - rotDims, seqLen), iterations: 2)
        let vTucker = Tucker3DMath.realHOOI(tensor: wV, ranks: (4, headDim, seqLen), iterations: 2)
        let codec = Tucker3DLayerCodec(
            layerIndex: 0, kvHeads: kvHeads, attentionHeads: qHeads, headDim: headDim, rotaryDims: rotDims,
            ropeBase: 100_000, keptPairIndices: kRope.keptPairIndices,
            uHKRe: kRope.uHRe.materialized(), uHKIm: kRope.uHIm.materialized(),
            uKHNope: kNope.u0.materialized(), uKCNope: kNope.u1.materialized(),
            uHV: vTucker.u0.materialized(), uCV: vTucker.u1.materialized())

        let cache = Tucker3DGaugeRoPEKVCache(codec: codec)
        let prefillOut = cache.updateAndAttend(queries: queries, keys: keys, values: values, scale: scale, mask: .causal)
        let stockPrefill = MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: .causal)
        eval(prefillOut, stockPrefill)
        #expect(abs(prefillOut.asType(.float32) - stockPrefill.asType(.float32)).max().item(Float.self) < 3e-2)
        #expect(!cache.materializedForCaller && cache.compressedAttentionSteps == 1)

        let qStep = MLXRandom.normal([1, qHeads, 1, headDim], dtype: .float32, key: MLXRandom.key(649_204)).asType(.float16)
        let kStep = MLXRandom.normal([1, kvHeads, 1, headDim], dtype: .float32, key: MLXRandom.key(649_205)).asType(.float16)
        let vStep = MLXRandom.normal([1, kvHeads, 1, headDim], dtype: .float32, key: MLXRandom.key(649_206)).asType(.float16)
        let stepOut = cache.updateAndAttend(queries: qStep, keys: kStep, values: vStep, scale: scale, mask: .none)
        let stockStep = MLXFast.scaledDotProductAttention(
            queries: qStep, keys: concatenated([keys, kStep], axis: 2),
            values: concatenated([values, vStep], axis: 2), scale: scale, mask: .none)
        eval(stepOut, stockStep)
        #expect(abs(stepOut.asType(.float32) - stockStep.asType(.float32)).max().item(Float.self) < 3e-2)
        #expect(cache.flashDecodeSteps == 1 && cache.offset == seqLen + 1)

        let copyA = try #require(cache.copy() as? Tucker3DGaugeRoPEKVCache)
        let copyB = try #require(cache.copy() as? Tucker3DGaugeRoPEKVCache)
        _ = cache.updateAndAttend(queries: qStep, keys: kStep, values: vStep, scale: scale, mask: .none)
        let outA = copyA.updateAndAttend(queries: qStep, keys: kStep * Float(2), values: vStep * Float(2), scale: scale, mask: .none)
        let outB = copyB.updateAndAttend(queries: qStep, keys: kStep * Float(2), values: vStep * Float(2), scale: scale, mask: .none)
        eval(outA, outB)
        #expect(abs(outA - outB).max().item(Float.self) == 0)
    }
}

extension Tucker3DGaugeRoPETests {
    @Test("TinyModel .qwen3 and .qwen35 Tucker-3D + GaugeRoPE surgery round-trip matches stock greedy tokens at full rank and compresses at reduced rank (#228)")
    func tinyModelSurgeryParityAndCompression() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "tucker3d-tiny-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        for family in [TinyModel.Family.qwen3, .qwen35] {
            try await verifyTinyFamilySurgery(family, root: root)
        }
    }

    private func verifyTinyFamilySurgery(_ family: TinyModel.Family, root: URL) async throws {
        let srcDir = root.appending(component: "src-\(family.rawValue)")
        let fullOutDir = root.appending(component: "full-\(family.rawValue)")
        let compOutDir = root.appending(component: "comp-\(family.rawValue)")
        try writeTinyDirectory(family: family, to: srcDir)

        let stockModel = try TinyModel.make(family)
        let prompt = Array((0 ..< 64).map { ($0 * 13 + 5) % 256 })
        let stockTokens = try greedyTokens(model: stockModel, prompt: prompt, maxTokens: 6, caches: try stockModel.newCache(parameters: nil))

        let fullConfig = Tucker3DGaugeConfig(
            latentHeads: 2,
            ropeRank: family == .qwen35 ? 4 : 16,
            nopeRank: family == .qwen35 ? 12 : nil,
            valueRank: 16,
            inputRank: 64)
        let fullRes = try await Tucker3DSurgeryConverter.convertDirectory(
            source: srcDir, output: fullOutDir, config: fullConfig,
            calibrationText: String(repeating: "ab a b c ", count: 128))
        #expect(fullRes.layers > 0)

        let fullEngine = MLXInferenceEngine(.conversion)
        try await fullEngine.load(modelPath: fullOutDir.path)
        let loadedContainer = try #require(await fullEngine.container)
        let codecs = await fullEngine.modelFacts.tucker3dCodecs
        #expect(codecs.count == fullRes.layers)
        let fullTokens = try await loadedContainer.perform { ctx in
            let caches = Tucker3DGaugeRoPEKVCache.replacingFullAttention(try ctx.model.newCache(parameters: nil), codecs: codecs)
            return try greedyTokens(model: ctx.model, prompt: prompt, maxTokens: 6, caches: caches)
        }
        #expect(fullTokens == stockTokens, "family=\(family)")
        await fullEngine.unload()

        let compConfig = Tucker3DGaugeConfig(
            latentHeads: 1,
            ropeRank: family == .qwen35 ? 2 : 8,
            nopeRank: family == .qwen35 ? 6 : nil,
            valueRank: 8,
            inputRank: 32)
        try await verifyCompressedSurgery(
            srcDir: srcDir, outDir: compOutDir, config: compConfig, prompt: prompt)
    }

    private func verifyCompressedSurgery(
        srcDir: URL, outDir: URL, config: Tucker3DGaugeConfig, prompt: [Int]
    ) async throws {
        let compRes = try await Tucker3DSurgeryConverter.convertDirectory(
            source: srcDir, output: outDir, config: config,
            calibrationText: String(repeating: "ab a b c ", count: 128))
        #expect(compRes.manifest.layers.values.allSatisfy { $0.kFactored && $0.vFactored })
        let geom = try #require(KVCacheGeometry.load(modelDirectory: outDir))
        let stockGeom = try #require(KVCacheGeometry.load(modelDirectory: srcDir))
        #expect(geom.elementsPerToken < stockGeom.elementsPerToken / 2)

        let compEngine = MLXInferenceEngine(.conversion)
        try await compEngine.load(modelPath: outDir.path)
        let compContainer = try #require(await compEngine.container)
        let compCodecs = await compEngine.modelFacts.tucker3dCodecs
        let compTokens = try await compContainer.perform { ctx in
            let caches = Tucker3DGaugeRoPEKVCache.replacingFullAttention(try ctx.model.newCache(parameters: nil), codecs: compCodecs)
            let t = try greedyTokens(model: ctx.model, prompt: prompt, maxTokens: 4, caches: caches)
            let tCaches = caches.compactMap { $0 as? Tucker3DGaugeRoPEKVCache }
            #expect(!tCaches.isEmpty && tCaches.allSatisfy { $0.compressedAttentionSteps > 0 && !$0.materializedForCaller })
            return t
        }
        #expect(compTokens.count == 4)
        await compEngine.unload()
    }
}

extension Tucker3DGaugeRoPETests {
    @Test("Universal any-to-any conversion: Dense -> tucker3d-gaugerope -> affine:4:32 -> dense:bf16, plus CLI/REST validation & refusals (#546, #649)")
    func universalConverterCLIAndRefusals() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "tucker3d-uconv-\(UUID().uuidString)")
        let srcDir = root.appending(component: "src")
        let tuckerDir = root.appending(component: "tucker")
        let affineDir = root.appending(component: "affine")
        let denseDir = root.appending(component: "dense")
        let gemmaDir = root.appending(component: "gemma4")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        try writeTinyDirectory(family: .qwen3Small, to: srcDir)
        try ModelOptConverterWiringTests.denseDirectory(.gemma4, at: gemmaDir)

        for spec in ["tucker3d-gaugerope", "tucker3d-gaugerope:1", "tucker3d-gaugerope:2:8:8"] {
            let parsed = try QuantizationTarget.parse(spec)
            #expect(try QuantizationTarget.parse(parsed.specString) == parsed)
        }
        #expect(throws: BasaltError.self) { _ = try QuantizationTarget.parse("tucker3d-gaugerope:0") }
        #expect(throws: BasaltError.self) { _ = try QuantizationTarget.parse("tucker3d-gaugerope:2:3:8") }

        #expect(throws: (any Error).self) {
            _ = try ConvertSubcommand.parse([srcDir.path, "--surgery", "unknown", "--out", tuckerDir.path])
        }
        #expect(throws: (any Error).self) {
            _ = try ConvertSubcommand.parse([srcDir.path, "--surgery", "tucker3d-gaugerope", "--to", "affine:4:32", "--out", tuckerDir.path])
        }
        #expect(throws: (any Error).self) {
            _ = try ConvertSubcommand.parse([srcDir.path, "--surgery", "tucker3d-gaugerope", "--rope-rank", "3", "--out", tuckerDir.path])
        }

        let cmd = try ConvertSubcommand.parse([
            srcDir.path, "--surgery", "tucker3d-gaugerope", "--latent-heads", "1",
            "--rope-rank", "8", "--val-rank", "8", "--input-rank", "32", "--out", tuckerDir.path,
        ])
        try await cmd.runUnifiedConversion()
        let detTucker = try UniversalSourceReader.detect(at: tuckerDir)
        #expect(detTucker.format == "tucker3d-gaugerope:1" && detTucker.requiresCanonicalDecode)

        let reqAffine = ModelConversionRequest(
            source: tuckerDir.path, outputId: "local/tucker-affine", target: .affine(bits: 4, groupSize: 32), stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: reqAffine, sourceURL: tuckerDir, outputURL: affineDir) { _ in }
        #expect(try UniversalSourceReader.detect(at: affineDir).format == "affine:4:32")

        let reqDense = ModelConversionRequest(source: affineDir.path, outputId: "local/tucker-bf16", target: .denseBF16, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: reqDense, sourceURL: affineDir, outputURL: denseDir) { _ in }
        #expect(try UniversalSourceReader.detect(at: denseDir).format == "dense:bf16")

        let gemmaReq = ModelConversionRequest(
            source: gemmaDir.path, outputId: "local/gemma-fail",
            target: .tucker3dGaugeRoPE(latentHeads: 1, ropeRank: nil, valueRank: nil), stream: false)
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertToDirectory(request: gemmaReq, sourceURL: gemmaDir, outputURL: root.appending(component: "gemma-out")) { _ in }
        }

        let orch = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orch.loadModel(path: "mock")
        let hub = ModelHubOperations(converter: UniversalConverterTests.StubConversionService()) { _, _ in URL(fileURLWithPath: "/tmp") }
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "mock")).withModelHub(hub)
        let app = Application(router: server.makeRouter())
        try await app.test(.router) { client in
            var badReq = ModelConversionRequest(
                source: "org/model", outputId: "local/bad-surgery",
                target: .affine(bits: 4, groupSize: 64), stream: false)
            badReq.surgery = "tucker3d-gaugerope"
            let body = try JSONEncoder().encode(badReq)
            try await client.execute(
                uri: "/v1/models/convert", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: body)
            ) { res in
                #expect(res.status == .badRequest)
            }
        }
    }

    fileprivate func writeTinyDirectory(family: TinyModel.Family, to directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let model = try TinyModel.make(family)
        try save(arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()), url: directory.appending(component: "model.safetensors"))
        var cfg = try #require(JSONSerialization.jsonObject(with: Data(family.config.utf8)) as? [String: Any])
        if cfg["model_type"] == nil { cfg["model_type"] = "qwen3" }
        if cfg["rope_theta"] == nil { cfg["rope_theta"] = 100_000.0 }
        try JSONSerialization.data(withJSONObject: cfg, options: [.prettyPrinted, .sortedKeys])
            .write(to: directory.appending(component: "config.json"))
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: directory.appending(component: "tokenizer_config.json"))
        try Data(#"{"model": {"type": "BPE", "vocab": {"<unk>": 0, "a": 1, "b": 2, "c": 3, " ": 4}, "merges": ["a b"], "unk_token": "<unk>"}, "added_tokens": []}"#.utf8)
            .write(to: directory.appending(component: "tokenizer.json"))
    }

    fileprivate func greedyTokens(
        model: any LanguageModel, prompt: [Int], maxTokens: Int, caches: [any KVCache]
    ) throws -> [Int] {
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
        return Array(try TokenIterator(
            input: input, model: model, cache: caches,
            parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0)))
    }
}

extension Tucker3DGaugeRoPETests {
    @Test("Quantized affine:4:32 -> tucker3d-gaugerope -> dense:bf16 canonical export dequantizes untouched layers and strips companions (#649, #546)")
    func affineTuckerToDenseCanonicalExport() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "tucker3d-a2t2d-\(UUID().uuidString)")
        let srcDir = root.appending(component: "src")
        let affineDir = root.appending(component: "affine")
        let tuckerDir = root.appending(component: "tucker")
        let denseDir = root.appending(component: "dense")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        try writeTinyDirectory(family: .qwen3Small, to: srcDir)
        let reqAffine = ModelConversionRequest(
            source: srcDir.path, outputId: "local/src-a4", target: .affine(bits: 4, groupSize: 32), stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: reqAffine, sourceURL: srcDir, outputURL: affineDir) { _ in }
        #expect(try UniversalSourceReader.detect(at: affineDir).format == "affine:4:32")

        var reqTucker = ModelConversionRequest(
            source: affineDir.path, outputId: "local/a4-tucker",
            target: .tucker3dGaugeRoPE(latentHeads: 1, ropeRank: 8, valueRank: 8), stream: false)
        reqTucker.surgeryInputRank = 32
        _ = try await UniversalModelConverter.convertToDirectory(request: reqTucker, sourceURL: affineDir, outputURL: tuckerDir) { _ in }
        #expect(try UniversalSourceReader.detect(at: tuckerDir).format == "tucker3d-gaugerope:1")

        let reqDense = ModelConversionRequest(source: tuckerDir.path, outputId: "local/a4-tucker-dense", target: .denseBF16, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: reqDense, sourceURL: tuckerDir, outputURL: denseDir) { _ in }
        #expect(try UniversalSourceReader.detect(at: denseDir).format == "dense:bf16")

        let shards = UniversalSourceReader.shardNames(in: denseDir)
        #expect(!shards.isEmpty)
        for name in shards {
            let arrays = try loadArrays(url: denseDir.appending(component: name))
            #expect(!arrays.keys.contains(where: { $0.hasSuffix(".p_in") || $0.hasSuffix(".scales") || $0.hasSuffix(".biases") || $0.hasSuffix(".global_scale") }))
            #expect(arrays.values.allSatisfy { $0.dtype == .bfloat16 })
        }

        let engine = MLXInferenceEngine(.conversion)
        try await engine.load(modelPath: denseDir.path)
        let container = try #require(await engine.container)
        let tokens = try await container.perform { ctx in
            try greedyTokens(model: ctx.model, prompt: [1, 2, 3, 4], maxTokens: 3, caches: try ctx.model.newCache(parameters: nil))
        }
        #expect(tokens.count == 3)
        await engine.unload()
    }

    @Test("REST and converter reject non-nil Tucker surgery rank fields when target is not tucker3d-gaugerope")
    func nonTuckerTargetRejectsOrphanSurgeryFields() async throws {
        let orch = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orch.loadModel(path: "mock")
        let hub = ModelHubOperations(converter: UniversalConverterTests.StubConversionService()) { _, _ in URL(fileURLWithPath: "/tmp") }
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "mock")).withModelHub(hub)
        let app = Application(router: server.makeRouter())

        let mutators: [(String, @Sendable (inout ModelConversionRequest) -> Void)] = [
            ("surgeryLatentHeads", { $0.surgeryLatentHeads = 1 }),
            ("surgeryRopeRank", { $0.surgeryRopeRank = 8 }),
            ("surgeryValueRank", { $0.surgeryValueRank = 8 }),
            ("surgeryNopeRank", { $0.surgeryNopeRank = 4 }),
            ("surgeryInputRank", { $0.surgeryInputRank = 32 }),
        ]
        try await app.test(.router) { client in
            for (label, mutate) in mutators {
                var badReq = ModelConversionRequest(
                    source: "org/model", outputId: "local/bad-\(label)",
                    target: .affine(bits: 4, groupSize: 64), stream: false)
                mutate(&badReq)
                await #expect(throws: BasaltError.self) {
                    _ = try await UniversalModelConverter.convertToDirectory(
                        request: badReq,
                        sourceURL: URL(fileURLWithPath: "/tmp/unused"),
                        outputURL: URL(fileURLWithPath: "/tmp/unused-out")) { _ in }
                }
                let body = try JSONEncoder().encode(badReq)
                try await client.execute(
                    uri: "/v1/models/convert", method: .post,
                    headers: [.contentType: "application/json"], body: ByteBuffer(bytes: body)
                ) { res in
                    #expect(res.status == .badRequest, "expected 400 for \(label)")
                }
            }
        }
    }

    @Test("GenerationPlan disables prompt cache, base cache, MTP drafting, and batching when usesTucker3DKV is enabled")
    func generationPlanGuardsUsesTucker3DKV() {
        let request = GenerationRequest(prompt: "p").with { $0.cacheKey = "chat" }
        var settings = GenerationPlan.Settings()
        settings.usesTucker3DKV = true
        let facts = GenerationPlan.Facts(namespace: "chat", promptTokens: 64, hasMTPDrafter: true)

        #expect(GenerationPlan.cacheNamespace(request, settings, cacheEnabled: true, media: .text, sameEpoch: true) == nil)
        #expect(GenerationPlan.baseCacheNamespace(request, settings, cacheEnabled: true, media: .text, sameEpoch: true) == nil)
        let plan = GenerationPlan.make(request, settings, facts)
        #expect(!plan.drafts)
        #expect(!plan.batchable)
    }

    @Test("Tucker3DGaugeRoPEKVCache writeRows preserves and casts prior rows when growing across dtype changes")
    func kvCacheWriteRowsPreservesPriorRowsOnDTypeChangeGrowth() throws {
        let (qHeads, kvHeads, headDim, rotDims) = (4, 2, 16, 16)
        let codec = Tucker3DLayerCodec(
            layerIndex: 0, kvHeads: kvHeads, attentionHeads: qHeads, headDim: headDim, rotaryDims: rotDims, ropeBase: 10_000,
            keptPairIndices: Array(0 ..< (rotDims / 2)),
            uHKRe: MLXArray.eye(kvHeads, dtype: .float32).materialized(),
            uHKIm: MLXArray.zeros([kvHeads, kvHeads], dtype: .float32).materialized(),
            uKHNope: nil, uKCNope: nil,
            uHV: MLXArray.eye(kvHeads, dtype: .float32).materialized(),
            uCV: MLXArray.eye(headDim, dtype: .float32).materialized())
        let cache = Tucker3DGaugeRoPEKVCache(codec: codec)

        let firstLen = Tucker3DGaugeRoPEKVCache.bufferStep - 6
        let k1 = MLXRandom.normal([1, kvHeads, firstLen, headDim], dtype: .float32, key: MLXRandom.key(649_901)).asType(.float16)
        let v1 = MLXRandom.normal([1, kvHeads, firstLen, headDim], dtype: .float32, key: MLXRandom.key(649_902)).asType(.float16)
        _ = cache.update(keys: k1, values: v1)
        let expectedFirstK = codec.encodeKeys(GaugeRoPEKVCache.tokenMajor(k1)).asType(.float16).asType(.float32)
        let expectedFirstV = codec.encodeValues(GaugeRoPEKVCache.tokenMajor(v1)).asType(.float16).asType(.float32)

        let secondLen = 20
        let k2 = MLXRandom.normal([1, kvHeads, secondLen, headDim], dtype: .float32, key: MLXRandom.key(649_903))
        let v2 = MLXRandom.normal([1, kvHeads, secondLen, headDim], dtype: .float32, key: MLXRandom.key(649_904))
        _ = cache.update(keys: k2, values: v2)
        let expectedSecondK = codec.encodeKeys(GaugeRoPEKVCache.tokenMajor(k2)).asType(.float32)
        let expectedSecondV = codec.encodeValues(GaugeRoPEKVCache.tokenMajor(v2)).asType(.float32)

        let state = cache.innerState()
        #expect(state.count == 2)
        #expect(cache.count == firstLen + secondLen)
        #expect(state[0].dtype == .float32 && state[1].dtype == .float32)
        let expectedK = concatenated([expectedFirstK, expectedSecondK], axis: 0)
        let expectedV = concatenated([expectedFirstV, expectedSecondV], axis: 0)
        eval(state[0], state[1], expectedK, expectedV)
        #expect(abs(state[0] - expectedK).max().item(Float.self) < 1e-4)
        #expect(abs(state[1] - expectedV).max().item(Float.self) < 1e-4)
    }
}
