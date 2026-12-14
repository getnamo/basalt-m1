import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Real-model RQ-KV key clustering gate: fitEMeans vs fitKMeansPlusPlus (#836)", .serialized)
struct EMeansRealKeyGateTests {
    static var modelPath: String? {
        let env = ProcessInfo.processInfo.environment
        guard env["BASALT_E2E"] == "1", let path = env["BASALT_E2E_EMEANS_MODEL_PATH"], !path.isEmpty else {
            return nil
        }
        return path
    }

    static let sampleParagraph =
        "Basalt serves quantized language models on Apple Silicon using MLX and Metal. " +
        "Rotary position embeddings induce anisotropic key distributions across attention heads, " +
        "where each head concentrates mass around a handful of directional modes. " +
        "Residual quantization subtracts per-head centroids before low-bit affine packing so the " +
        "remaining dynamic range is smaller and better centered across long contexts. "

    private struct GateRow: Sendable {
        let clusters: Int
        let kmMSE: Float
        let kmMS: Double
        let kmDead: Int
        let emSlowMSE: Float
        let emSlowMS: Double
        let emSlowDead: Int
        let emLastMSE: Float
        let emLastMS: Double
        let emLastDead: Int
    }

    private struct GateReport: Sendable {
        let totalLayers: Int
        let sampledLayers: Int
        let keyShape: [Int]
        let rows: [GateRow]
    }

    @Test("Compares fitEMeans against fitKMeansPlusPlus on real prefill KV keys (MSE, wall time, dead clusters)",
          .enabled(if: modelPath != nil, "set BASALT_E2E=1 and BASALT_E2E_EMEANS_MODEL_PATH"))
    func compareRQKVCodebookTrainersOnRealKeys() async throws {
        let path = try #require(Self.modelPath)
        var configuration = EngineConfiguration()
        configuration.promptCacheBytes = 0
        configuration.reasoningEffort = .none
        let engine = MLXInferenceEngine(configuration)
        try await engine.load(modelPath: path)
        let container = try #require(await engine.container)
        let prompt = Array(repeating: Self.sampleParagraph, count: 16).joined()

        let report: GateReport = try await container.perform { context in
            let ids = Array(context.tokenizer.encode(text: prompt).prefix(1024))
            let input = MLXArray(ids.map(Int32.init))[.newAxis]
            let caches = try context.model.newCache(parameters: nil)
            let logits = context.model(input, cache: caches)
            eval([logits] + caches.flatMap { $0.innerState() })
            var extracted: [MLXArray] = []
            for cache in caches {
                let state = cache.innerState()
                guard let rawK = state.first, rawK.ndim == 4 else { continue }
                let valid = min(cache.offset, rawK.dim(2))
                guard valid >= 256 else { continue }
                let trimmed = rawK[.ellipsis, ..<valid, 0...].asType(.float32)
                eval(trimmed)
                extracted.append(trimmed)
            }
            guard !extracted.isEmpty else {
                throw BasaltError.inferenceError("No 4-D KV key caches extracted for e-means gate")
            }
            let picks = Self.sampleIndices(count: extracted.count, limit: 6).map { extracted[$0] }
            var rows: [GateRow] = []
            for clusters in [4, 8, 16] {
                let km = Self.benchmarkTrainer(layers: picks, clusters: clusters) { keys in
                    CentroidCodebook.fitKMeansPlusPlus(keys: keys, clusters: clusters, iterations: 4, seed: 0)
                }
                let emSlow = Self.benchmarkTrainer(layers: picks, clusters: clusters) { keys in
                    CentroidCodebook.fitEMeans(keys: keys, clusters: clusters, epochs: 2.5, finalizer: .slowEMA(speedMultiplier: 0.25), seed: 0)
                }
                let emLast = Self.benchmarkTrainer(layers: picks, clusters: clusters) { keys in
                    CentroidCodebook.fitEMeans(keys: keys, clusters: clusters, epochs: 2.5, finalizer: .lastEpochMean, seed: 0)
                }
                rows.append(GateRow(
                    clusters: clusters,
                    kmMSE: km.mse, kmMS: km.ms, kmDead: km.dead,
                    emSlowMSE: emSlow.mse, emSlowMS: emSlow.ms, emSlowDead: emSlow.dead,
                    emLastMSE: emLast.mse, emLastMS: emLast.ms, emLastDead: emLast.dead))
            }
            return GateReport(totalLayers: extracted.count, sampledLayers: picks.count, keyShape: picks[0].shape, rows: rows)
        }

        let modelName = URL(fileURLWithPath: path).deletingLastPathComponent().deletingLastPathComponent().lastPathComponent
        print("EMEANS_RQKV_GATE model=\(modelName) total_kv_layers=\(report.totalLayers) sampled=\(report.sampledLayers) key_shape=\(report.keyShape)")
        for row in report.rows {
            print(
                "EMEANS_RQKV_ROW K=\(row.clusters) " +
                "km_mse=\(String(format: "%.5f", row.kmMSE)) km_ms=\(String(format: "%.2f", row.kmMS)) km_dead=\(row.kmDead) " +
                "em_slow_mse=\(String(format: "%.5f", row.emSlowMSE)) em_slow_ms=\(String(format: "%.2f", row.emSlowMS)) em_slow_dead=\(row.emSlowDead) " +
                "em_last_mse=\(String(format: "%.5f", row.emLastMSE)) em_last_ms=\(String(format: "%.2f", row.emLastMS)) em_last_dead=\(row.emLastDead)"
            )
            #expect(row.emSlowMSE.isFinite && row.emLastMSE.isFinite && row.kmMSE.isFinite)
        }
    }

    private static func sampleIndices(count: Int, limit: Int) -> [Int] {
        guard count > limit else { return Array(0 ..< count) }
        return (0 ..< limit).map { i in (i * (count - 1)) / (limit - 1) }
    }

    private static func benchmarkTrainer(
        layers: [MLXArray],
        clusters: Int,
        fit: (MLXArray) -> CentroidCodebook
    ) -> (mse: Float, ms: Double, dead: Int) {
        var totalMSE: Double = 0
        var totalDead = 0
        let clock = ContinuousClock()
        let elapsed = clock.measure {
            for keys in layers {
                let book = fit(keys)
                eval(book.centroids, book.counts)
                let assign = CentroidCodebook.nearestIndices(keys: keys, centroids: book.centroids)
                let recon = book.gather(assign)
                let mse = (keys - recon).square().mean()
                let clusterIds = MLXArray((0 ..< clusters).map(Int32.init)).reshaped(1, 1, clusters, 1)
                let counts = (expandedDimensions(assign, axis: 2) .== clusterIds).asType(.int32).sum(axis: -1)
                let dead = (counts .== MLXArray(Int32(0))).sum()
                eval(mse, dead)
                totalMSE += Double(mse.item(Float.self))
                totalDead += Int(dead.item(Int32.self))
            }
        }
        let ms = Double(elapsed.components.seconds) * 1000.0 + Double(elapsed.components.attoseconds) * 1e-15
        return (Float(totalMSE / Double(layers.count)), ms / Double(layers.count), totalDead)
    }
}
