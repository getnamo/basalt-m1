import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Sparse token-row adapter and trainers (#981 P2)", .serialized)
struct SparseTokenRowTrainingTests {

    @Test("Zero-delta attach preserves exact logits and matches exact m*d (tied) and 2*m*d (untied) trainable counts across dense and quantized fixtures")
    func zeroDeltaParityAndParameterCount() throws {
        let inputs = MLXArray([Int32(1), 5, 240, 241, 12, 242]).reshaped([1, 6])
        let active = [242, 240, 241, 243, 240]

        let untied = try TinyModel.make(.qwen3)
        let stockUntied = untied(inputs, cache: nil)
        eval(stockUntied)
        let untiedAttach = try SparseTokenRowAdapter.attach(to: untied, tokenIds: active)
        #expect(!untiedAttach.tied && untiedAttach.embedPath == "model.embed_tokens" && untiedAttach.headPath == "lm_head")
        #expect(untiedAttach.plan.activeTokenIds == [240, 241, 242, 243])
        #expect(untiedAttach.plan.inverseLUT[240] == 1 && untiedAttach.plan.inverseLUT[243] == 4 && untiedAttach.plan.inverseLUT[5] == 0)
        #expect(SparseTokenRowAdapter.trainableParameterCount(in: untied) == 2 * 4 * 64)
        #expect(untiedAttach.trainableElementCount == 2 * 4 * 64)
        let adaptedUntied = untied(inputs, cache: nil)
        eval(adaptedUntied)
        #expect(SparseTokenRowTestFixture.maxAbsDiff(stockUntied, adaptedUntied) == 0)
        #expect(SparseTokenRowAdapter.revert(in: untied).count == 2)
        let revertedUntied = untied(inputs, cache: nil)
        eval(revertedUntied)
        #expect(SparseTokenRowTestFixture.maxAbsDiff(stockUntied, revertedUntied) == 0)

        let tied = try TinyModel.make(.gemma4KEqV)
        let stockTied = tied(inputs, cache: nil)
        eval(stockTied)
        let tiedAttach = try SparseTokenRowAdapter.attach(to: tied, tokenIds: [240, 241, 242])
        #expect(tiedAttach.tied && tiedAttach.embedPath == "model.embed_tokens" && tiedAttach.headPath == nil)
        #expect(SparseTokenRowAdapter.trainableParameterCount(in: tied) == 3 * 64)
        let adaptedTied = tied(inputs, cache: nil)
        eval(adaptedTied)
        #expect(SparseTokenRowTestFixture.maxAbsDiff(stockTied, adaptedTied) == 0)
        #expect(SparseTokenRowAdapter.revert(in: tied).count == 1)

        let quantized = try TinyModel.make(.qwen3)
        MLXNN.quantize(model: quantized, groupSize: 32, bits: 4, mode: .affine)
        let stockQuant = quantized(inputs, cache: nil)
        eval(stockQuant)
        let quantAttach = try SparseTokenRowAdapter.attach(to: quantized, tokenIds: [240, 241])
        #expect(!quantAttach.tied && quantAttach.trainableElementCount == 2 * 2 * 64)
        #expect(SparseTokenRowAdapter.trainableParameterCount(in: quantized) == 2 * 2 * 64)
        let adaptedQuant = quantized(inputs, cache: nil)
        eval(adaptedQuant)
        #expect(SparseTokenRowTestFixture.maxAbsDiff(stockQuant, adaptedQuant) == 0)
        #expect(SparseTokenRowAdapter.revert(in: quantized).count == 2)
    }

    @Test("Head-only cached h_L training reduces CE loss, raises stop-token margin, enforces delta norm clip, and leaves non-active logits bit-identical")
    func headOnlyCachedHiddenTraining() throws {
        let (hidden, baseHeadWeight) = withRandomState(MLXRandom.RandomState(seed: 981)) {
            (MLXRandom.normal([12, 32], dtype: .float32), MLXRandom.normal([64, 32], dtype: .float32) * Float(0.25))
        }
        let baseLogits = matmul(hidden, baseHeadWeight.transposed())
        eval(hidden, baseHeadWeight, baseLogits)

        let active = [58, 59, 60, 61]
        let targets = [58, 59, 60, 61, 60, 60, 58, 59, 60, 61, 60, 60]
        let pairs = [
            SparseMarginPair(sampleIndex: 2, preferredTokenId: 60, rejectedTokenId: 5),
            SparseMarginPair(sampleIndex: 4, preferredTokenId: 60, rejectedTokenId: 7),
            SparseMarginPair(sampleIndex: 5, preferredTokenId: 60, rejectedTokenId: 9),
        ]
        let config = SparseTokenRowTrainConfig(
            learningRate: 5e-2, weightDecay: 0, iterations: 40, maxRowGradNorm: 1.0,
            maxRowDeltaNorm: 2.0, margin: SparseMarginLossConfig(weight: 1.0, beta: 1.0)
        )
        let result = try SparseTokenRowTrainer.trainHeadOnly(
            hidden: hidden, targetTokenIds: targets, activeTokenIds: active,
            baseHeadWeight: baseHeadWeight, marginPairs: pairs, config: config
        )

        #expect(result.finalLoss < result.initialLoss * 0.7)
        let marginBefore = try #require(result.initialMeanMargin)
        let marginAfter = try #require(result.finalMeanMargin)
        #expect(marginAfter > marginBefore + 0.5)
        #expect(result.deltas.embedDeltas == nil)
        let headDeltas = try #require(result.deltas.headDeltas)
        #expect(headDeltas.count == 4)
        for row in headDeltas {
            #expect(SparseTokenRowTestFixture.l2Norm(row) <= 2.0 + 1e-4)
        }
        try SparseTokenRowTestFixture.assertOnlyActiveLogitsChanged(
            baseLogits: baseLogits, hidden: hidden, active: active, headDeltas: headDeltas
        )
    }

    @Test("Resident sparse training on TinyModel.qwen3 reduces loss while keeping untouched token embeddings and logits bit-identical")
    func residentFullForwardTraining() throws {
        let model = try TinyModel.make(.qwen3)
        let frozenProbeTokens = MLXArray([Int32(1), 2, 3, 4]).reshaped([1, 4])
        let probeHidden = withRandomState(MLXRandom.RandomState(seed: 17)) {
            MLXRandom.normal([1, 2, 64], dtype: .float32)
        }
        let baseEmbedLayer = try #require(model.namedModules().first { $0.0 == "model.embed_tokens" }?.1 as? Embedding)
        let baseHeadLayer = try #require(model.namedModules().first { $0.0 == "lm_head" }?.1 as? Linear)
        let stockEmbeds = baseEmbedLayer(frozenProbeTokens)
        let stockHeadLogits = baseHeadLayer(probeHidden)
        let stockSeqLogits = model(MLXArray([Int32(10), 248, 249]).reshaped([1, 3]), cache: nil)
        eval(stockEmbeds, stockHeadLogits, stockSeqLogits)

        let active = [248, 249, 250, 251]
        let sequences = [
            [10, 248, 249, 250, 251],
            [11, 249, 250, 251, 248],
        ]
        let config = SparseTokenRowTrainConfig(learningRate: 2e-2, iterations: 25, maxRowGradNorm: 1.0)
        let result = try SparseTokenRowTrainer.trainResident(
            model: model,
            sequences: sequences,
            activeTokenIds: active,
            config: config,
            scope: .both,
            revertAfter: false
        )

        #expect(result.trainableElements == 2 * 4 * 64)
        #expect(result.finalLoss < result.initialLoss * 0.85)
        let embedDeltas = try #require(result.deltas.embedDeltas)
        let headDeltas = try #require(result.deltas.headDeltas)
        #expect(embedDeltas.contains { SparseTokenRowTestFixture.l2Norm($0) > 1e-4 })
        #expect(headDeltas.contains { SparseTokenRowTestFixture.l2Norm($0) > 1e-4 })

        let adaptedEmbedLayer = try #require(model.namedModules().first { $0.0 == "model.embed_tokens" }?.1 as? Embedding)
        let adaptedHeadLayer = try #require(model.namedModules().first { $0.0 == "lm_head" }?.1 as? Linear)
        let afterEmbeds = adaptedEmbedLayer(frozenProbeTokens)
        let afterHeadLogits = adaptedHeadLayer(probeHidden)
        eval(afterEmbeds, afterHeadLogits)
        #expect(SparseTokenRowTestFixture.maxAbsDiff(stockEmbeds, afterEmbeds) == 0)

        let stockFlat = stockHeadLogits.asArray(Float.self)
        let afterFlat = afterHeadLogits.asArray(Float.self)
        let activeSet = Set(active)
        for pos in 0 ..< 2 {
            for vocab in 0 ..< 256 where !activeSet.contains(vocab) {
                #expect(afterFlat[pos * 256 + vocab] == stockFlat[pos * 256 + vocab])
            }
        }

        _ = SparseTokenRowAdapter.revert(in: model)
        let revertedLogits = model(MLXArray([Int32(10), 248, 249]).reshaped([1, 3]), cache: nil)
        eval(revertedLogits)
        #expect(SparseTokenRowTestFixture.maxAbsDiff(stockSeqLogits, revertedLogits) == 0)
    }
}

@Suite("Sparse token-row zero-load safetensors fuse (#981 P2)")
struct SparseTokenRowFuseTests {

    @Test("Fusing sparse FP32 deltas into untied BF16 checkpoint updates touched rows accurately and keeps untouched rows and shards byte-identical")
    func fuseBF16UntiedPack() throws {
        let srcDir = try SparseTokenRowTestFixture.makeUntiedBF16Dir()
        let outDir = try SparseTokenRowTestFixture.makeTempDir()
        defer {
            try? FileManager.default.removeItem(at: srcDir)
            try? FileManager.default.removeItem(at: outDir)
        }

        let tokenIds = [10, 12, 14]
        let embedDeltas = tokenIds.enumerated().map { idx, _ in
            (0 ..< 16).map { col in Float((idx + 1) * 3 + col) * 0.05 }
        }
        let headDeltas = tokenIds.enumerated().map { idx, _ in
            (0 ..< 16).map { col in Float((idx + 2) * 2 - col) * 0.04 }
        }
        let deltaSet = VocabSparseDeltaSet(tokenIds: tokenIds, hiddenSize: 16, embedDeltas: embedDeltas, headDeltas: headDeltas)
        let report = try VocabHealCore.fuseSparseDeltas(sourceDirectory: srcDir, outputDirectory: outDir, deltas: deltaSet)

        #expect(!report.tied && report.fusedTokenCount == 3 && report.rows.count == 6)

        var srcCache: [URL: Data] = [:]
        var outCache: [URL: Data] = [:]
        let srcLoc = try VocabHealSafetensorsIO.locate(in: srcDir)
        let outLoc = try VocabHealSafetensorsIO.locate(in: outDir)
        let outHead = try #require(outLoc.head)
        let srcHead = try #require(srcLoc.head)

        for (i, tokenId) in tokenIds.enumerated() {
            let baseE = try VocabHealSafetensorsIO.decodeRow(location: srcLoc.embed, row: tokenId, shardCache: &srcCache)
            let fusedE = try VocabHealSafetensorsIO.decodeRow(location: outLoc.embed, row: tokenId, shardCache: &outCache)
            for col in 0 ..< 16 {
                #expect(abs(fusedE[col] - (baseE[col] + embedDeltas[i][col])) < 0.03)
            }
            let baseU = try VocabHealSafetensorsIO.decodeRow(location: srcHead, row: tokenId, shardCache: &srcCache)
            let fusedU = try VocabHealSafetensorsIO.decodeRow(location: outHead, row: tokenId, shardCache: &outCache)
            for col in 0 ..< 16 {
                #expect(abs(fusedU[col] - (baseU[col] + headDeltas[i][col])) < 0.03)
            }
        }

        let untouchedShardSrc = try Data(contentsOf: srcDir.appendingPathComponent("model-00003-of-00003.safetensors"))
        let untouchedShardOut = try Data(contentsOf: outDir.appendingPathComponent("model-00003-of-00003.safetensors"))
        #expect(untouchedShardSrc == untouchedShardOut)

        let srcEmbedBytes = try Data(contentsOf: srcDir.appendingPathComponent("model-00001-of-00003.safetensors"))
        let outEmbedBytes = try Data(contentsOf: outDir.appendingPathComponent("model-00001-of-00003.safetensors"))
        let touched = Set(tokenIds)
        if case .dense(let loc) = srcLoc.embed {
            for row in 0 ..< loc.rows where !touched.contains(row) {
                let start = loc.byteOffset + row * loc.rowStride
                #expect(srcEmbedBytes[start ..< (start + loc.rowStride)] == outEmbedBytes[start ..< (start + loc.rowStride)])
            }
        }
    }

    @Test("Fusing sparse FP32 deltas into tied Q4 affine checkpoint requantizes only touched rows and leaves untouched rows byte-identical")
    func fuseQuantizedQ4AffinePack() throws {
        let srcDir = try SparseTokenRowTestFixture.makeQuantizedQ4Dir()
        let outDir = try SparseTokenRowTestFixture.makeTempDir()
        defer {
            try? FileManager.default.removeItem(at: srcDir)
            try? FileManager.default.removeItem(at: outDir)
        }

        let tokenIds = [12, 13, 14]
        let embedDeltas = tokenIds.enumerated().map { idx, _ in
            (0 ..< 32).map { col in Float(((col + idx * 5) % 9) - 4) * 0.15 }
        }
        let deltaSet = VocabSparseDeltaSet(tokenIds: tokenIds, hiddenSize: 32, embedDeltas: embedDeltas, headDeltas: nil)
        let report = try VocabHealCore.fuseSparseDeltas(sourceDirectory: srcDir, outputDirectory: outDir, deltas: deltaSet)
        #expect(report.tied && report.fusedTokenCount == 3 && report.rows.count == 3)

        var srcCache: [URL: Data] = [:]
        var outCache: [URL: Data] = [:]
        let srcLoc = try VocabHealSafetensorsIO.locate(in: srcDir).embed
        let outLoc = try VocabHealSafetensorsIO.locate(in: outDir).embed

        for (i, tokenId) in tokenIds.enumerated() {
            let base = try VocabHealSafetensorsIO.decodeRow(location: srcLoc, row: tokenId, shardCache: &srcCache)
            let fused = try VocabHealSafetensorsIO.decodeRow(location: outLoc, row: tokenId, shardCache: &outCache)
            let expected = zip(base, embedDeltas[i]).map(+)
            #expect(SparseTokenRowTestFixture.cosine(fused, expected) > 0.98)
            for col in 0 ..< 32 {
                #expect(abs(fused[col] - expected[col]) < 0.25)
            }
        }

        let srcShard = try Data(contentsOf: srcDir.appendingPathComponent("model.safetensors"))
        let outShard = try Data(contentsOf: outDir.appendingPathComponent("model.safetensors"))
        let touched = Set(tokenIds)
        if case .quantizedAffine(let qLoc) = srcLoc {
            for row in 0 ..< qLoc.rows where !touched.contains(row) {
                let wStart = qLoc.weightOffset + row * qLoc.weightRowStride
                let sStart = qLoc.scales.byteOffset + row * qLoc.scales.rowStride
                let bStart = qLoc.biases.byteOffset + row * qLoc.biases.rowStride
                #expect(srcShard[wStart ..< (wStart + qLoc.weightRowStride)] == outShard[wStart ..< (wStart + qLoc.weightRowStride)])
                #expect(srcShard[sStart ..< (sStart + qLoc.scales.rowStride)] == outShard[sStart ..< (sStart + qLoc.scales.rowStride)])
                #expect(srcShard[bStart ..< (bStart + qLoc.biases.rowStride)] == outShard[bStart ..< (bStart + qLoc.biases.rowStride)])
            }
        }
    }

    @Test("Sparse plan, delta set, and fuse reject invalid configurations and double attachment")
    func validationErrors() throws {
        #expect(throws: BasaltError.self) { _ = try SparseTokenRowPlan(vocabSize: 16, hiddenSize: 8, tokenIds: []) }
        #expect(throws: BasaltError.self) { _ = try SparseTokenRowPlan(vocabSize: 16, hiddenSize: 8, tokenIds: [16]) }
        #expect(throws: BasaltError.self) {
            try VocabSparseDeltaSet(tokenIds: [0], hiddenSize: 4, embedDeltas: [[1, .nan, 0, 0]]).validate(vocabSize: 8)
        }

        let q4Dir = try SparseTokenRowTestFixture.makeQuantizedQ4Dir()
        let outDir = try SparseTokenRowTestFixture.makeTempDir()
        defer {
            try? FileManager.default.removeItem(at: q4Dir)
            try? FileManager.default.removeItem(at: outDir)
        }
        let bothOnTied = VocabSparseDeltaSet(
            tokenIds: [1], hiddenSize: 32,
            embedDeltas: [[Float](repeating: 0.1, count: 32)],
            headDeltas: [[Float](repeating: 0.1, count: 32)]
        )
        #expect(throws: BasaltError.self) {
            _ = try VocabHealCore.fuseSparseDeltas(sourceDirectory: q4Dir, outputDirectory: outDir, deltas: bothOnTied)
        }

        let model = try TinyModel.make(.qwen3)
        _ = try SparseTokenRowAdapter.attach(to: model, tokenIds: [240])
        defer { _ = SparseTokenRowAdapter.revert(in: model) }
        #expect(throws: BasaltError.self) {
            _ = try SparseTokenRowAdapter.attach(to: model, tokenIds: [241])
        }
    }
}

private enum SparseTokenRowTestFixture {
    static func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-sparse-row-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = MLX.abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func assertOnlyActiveLogitsChanged(
        baseLogits: MLXArray,
        hidden: MLXArray,
        active: [Int],
        headDeltas: [[Float]]
    ) throws {
        let samples = baseLogits.dim(0)
        let vocab = baseLogits.dim(1)
        let hiddenDim = hidden.dim(1)
        let plan = try SparseTokenRowPlan(vocabSize: vocab, hiddenSize: hiddenDim, tokenIds: active)
        let module = SparseTokenRowHeadDeltaModule(plan: plan)
        let learned = MLXArray(headDeltas.flatMap { $0 }).reshaped([active.count, hiddenDim])
        module.update(parameters: ModuleParameters.unflattened([("delta_head", learned)]))
        let updated = module(baseLogits: baseLogits, hidden: hidden)
        eval(updated)
        let baseFlat = baseLogits.asArray(Float.self)
        let afterFlat = updated.asArray(Float.self)
        let activeSet = Set(active)
        var maxActiveDelta: Float = 0
        for sample in 0 ..< samples {
            for col in 0 ..< vocab {
                let idx = sample * vocab + col
                if activeSet.contains(col) {
                    maxActiveDelta = Swift.max(maxActiveDelta, Swift.abs(afterFlat[idx] - baseFlat[idx]))
                } else {
                    #expect(afterFlat[idx] == baseFlat[idx])
                }
            }
        }
        #expect(maxActiveDelta > 0.1)
    }

    static func l2Norm(_ values: [Float]) -> Double {
        var acc = 0.0
        for value in values {
            let d = Double(value)
            acc += d * d
        }
        return acc.squareRoot()
    }

    static func cosine(_ a: [Float], _ b: [Float]) -> Double {
        var dot = 0.0
        for i in 0 ..< a.count { dot += Double(a[i]) * Double(b[i]) }
        let denom = l2Norm(a) * l2Norm(b)
        return denom > 0 ? dot / denom : 0
    }

    static func makeUntiedBF16Dir() throws -> URL {
        let dir = try makeTempDir()
        let dim = 16
        let embedRows: [[Float]] = (0 ..< 16).map { row in
            (0 ..< dim).map { col in Float(((row * 7 + col * 3) % 11) - 5) * 0.25 }
        }
        let headRows: [[Float]] = (0 ..< 16).map { row in
            (0 ..< dim).map { col in Float(((row * 5 + col * 11) % 13) - 6) * 0.2 }
        }
        let normRow: [[Float]] = [[Float](repeating: 1.0, count: dim)]
        try writeShard(
            dir.appendingPathComponent("model-00001-of-00003.safetensors"),
            tensors: [("model.embed_tokens.weight", "BF16", embedRows)]
        )
        try writeShard(
            dir.appendingPathComponent("model-00002-of-00003.safetensors"),
            tensors: [("lm_head.weight", "BF16", headRows)]
        )
        try writeShard(
            dir.appendingPathComponent("model-00003-of-00003.safetensors"),
            tensors: [("model.norm.weight", "F32", normRow)]
        )
        try writeJSON(
            [
                "weight_map": [
                    "model.embed_tokens.weight": "model-00001-of-00003.safetensors",
                    "lm_head.weight": "model-00002-of-00003.safetensors",
                    "model.norm.weight": "model-00003-of-00003.safetensors",
                ],
            ],
            to: dir.appendingPathComponent("model.safetensors.index.json")
        )
        try writeJSON(["tie_word_embeddings": false], to: dir.appendingPathComponent("config.json"))
        return dir
    }

    static func makeQuantizedQ4Dir() throws -> URL {
        let dir = try makeTempDir()
        let rows = 16
        let cols = 32
        let groupSize = 32
        let packedCols = cols * 4 / 32
        var weightBytes = Data()
        var scalesBytes = Data()
        var biasesBytes = Data()
        for r in 0 ..< rows {
            let values: [Float] = (0 ..< cols).map { c in Float(((r * 3 + c * 5) % 15) - 7) * 0.15 }
            let lo = values.min() ?? 0
            let hi = values.max() ?? 0
            let scale = hi > lo ? (hi - lo) / 15.0 : 0
            var words = [UInt32](repeating: 0, count: packedCols)
            for c in 0 ..< cols {
                let q = scale > 0 ? UInt32(Swift.min(Float(15), Swift.max(Float(0), ((values[c] - lo) / scale).rounded()))) : 0
                words[(c * 4) >> 5] |= q << ((c * 4) & 31)
            }
            for w in words {
                var le = w.littleEndian
                withUnsafeBytes(of: &le) { weightBytes.append(contentsOf: $0) }
            }
            scalesBytes.append(VocabRowCodec.encodeDenseRow([scale], dtype: .f16))
            biasesBytes.append(VocabRowCodec.encodeDenseRow([lo], dtype: .f16))
        }
        try writeRawShard(
            dir.appendingPathComponent("model.safetensors"),
            entries: [
                ("model.embed_tokens.weight", "U32", [rows, packedCols], weightBytes),
                ("model.embed_tokens.scales", "F16", [rows, cols / groupSize], scalesBytes),
                ("model.embed_tokens.biases", "F16", [rows, cols / groupSize], biasesBytes),
            ]
        )
        try writeJSON(
            ["tie_word_embeddings": true, "quantization": ["group_size": groupSize, "bits": 4]],
            to: dir.appendingPathComponent("config.json")
        )
        return dir
    }

    private static func writeShard(_ url: URL, tensors: [(String, String, [[Float]])]) throws {
        var entries: [(String, String, [Int], Data)] = []
        for (name, dtype, rows) in tensors {
            var raw = Data()
            let parsedDType: VocabWeightDType = dtype == "BF16" ? .bf16 : (dtype == "F16" ? .f16 : .f32)
            for row in rows { raw.append(VocabRowCodec.encodeDenseRow(row, dtype: parsedDType)) }
            entries.append((name, dtype, [rows.count, rows.first?.count ?? 0], raw))
        }
        try writeRawShard(url, entries: entries)
    }

    private static func writeRawShard(_ url: URL, entries: [(String, String, [Int], Data)]) throws {
        var header: [String: Any] = [:]
        var payload = Data()
        for (name, dtype, shape, raw) in entries {
            let begin = payload.count
            payload.append(raw)
            header[name] = ["dtype": dtype, "shape": shape, "data_offsets": [begin, payload.count]]
        }
        let headerBytes = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var file = Data()
        var headerLen = UInt64(headerBytes.count).littleEndian
        withUnsafeBytes(of: &headerLen) { file.append(contentsOf: $0) }
        file.append(headerBytes)
        file.append(payload)
        try file.write(to: url)
    }

    private static func writeJSON(_ obj: Any, to url: URL) throws {
        let data = try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
        try data.write(to: url)
    }
}
