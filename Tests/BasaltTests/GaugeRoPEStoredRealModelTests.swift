import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("GaugeRoPE through the shipped cache on real weights: perplexity, KLD and KV bytes across fp16, k8v4, KVarN and GaugeRoPE (#647)", .serialized)
struct GaugeRoPEStoredRealModelTests {
    static var env: [String: String] { ProcessInfo.processInfo.environment }
    static var enabled: Bool { env["BASALT_E2E"] == "1" && env["BASALT_E2E_GAUGEROPE_STORED_PATH"] != nil && env["BASALT_E2E_KV_CORPUS"] != nil }
    static var context: Int { Int(env["BASALT_E2E_GAUGEROPE_CONTEXT"] ?? "") ?? 16384 }
    static let kldTopK = 32

    struct ReferenceChunk {
        let tokenIDs: MLXArray
        let logProbs: [[Float]]
    }

    struct RunMetrics {
        let ppl: Double
        let kld: Double
        let kvBytesPerToken: Double
        let peakGB: Double
        let referenceChunks: [ReferenceChunk]
    }

    static func kvCacheBytes(_ caches: [any KVCache]) -> Int {
        caches.reduce(0) { total, cache in
            if let gauge = cache as? GaugeRoPEKVCache {
                return total + gauge.storedBytes
            }
            return total + cache.innerState().reduce(0) { $0 + $1.nbytes }
        }
    }

    static func captureReferenceChunk(_ logp: MLXArray, topK: Int) -> ReferenceChunk {
        let k = min(topK, logp.dim(-1))
        let rows = logp.dim(0)
        let ids = argSort(-logp, axis: -1)[0..., 0 ..< k].asType(.int32)
        let values = takeAlong(logp, ids, axis: -1)
        eval(ids, values)
        let flat = values.asArray(Float.self)
        let perRow = (0 ..< rows).map { Array(flat[($0 * k) ..< (($0 + 1) * k)]) }
        return ReferenceChunk(tokenIDs: ids, logProbs: perRow)
    }

    static func chunkKLD(reference: ReferenceChunk, candidateLogP: MLXArray) -> Double {
        let k = reference.tokenIDs.dim(-1)
        let candValues = takeAlong(candidateLogP, reference.tokenIDs, axis: -1)
        eval(candValues)
        let flat = candValues.asArray(Float.self)
        var total = 0.0
        for (rowIndex, refRow) in reference.logProbs.enumerated() {
            let candRow = Array(flat[(rowIndex * k) ..< ((rowIndex + 1) * k)])
            total += QuantQualityMath.positionKLDivergence(referenceLogProbs: refRow, candidateLogProbs: candRow)
        }
        return total
    }

    static func evaluate(
        _ tokens: [Int], model: any LanguageModel, cache: [any KVCache], reference: [ReferenceChunk]?
    ) -> RunMetrics {
        var (nll, kldSum, scored, chunkIndex) = (0.0, 0.0, 0, 0)
        var captured: [ReferenceChunk] = []
        let half = tokens.count / 2
        for start in stride(from: 0, to: tokens.count - 1, by: 512) {
            let end = min(tokens.count - 1, start + 512)
            let logits = model(MLXArray(tokens[start ..< end].map(Int32.init))[.newAxis], cache: cache)
            let first = max(start, half)
            if first < end {
                let rows = logits[0, (first - start) ..< (end - start)].asType(.float32)
                let logp = rows - logSumExp(rows, axis: -1, keepDims: true)
                let targets = MLXArray(tokens[(first + 1) ... end].map(Int32.init))[0..., .newAxis]
                nll -= Double(takeAlong(logp, targets, axis: -1).sum().item(Float.self))
                if let ref = reference {
                    kldSum += chunkKLD(reference: ref[chunkIndex], candidateLogP: logp)
                } else {
                    captured.append(captureReferenceChunk(logp, topK: kldTopK))
                }
                scored += end - first
                chunkIndex += 1
            }
            eval(cache.flatMap { $0.innerState() })
        }
        let kvBytes = kvCacheBytes(cache)
        let denom = Double(max(scored, 1))
        return RunMetrics(
            ppl: exp(nll / denom),
            kld: reference == nil ? 0.0 : (kldSum / denom),
            kvBytesPerToken: Double(kvBytes) / Double(max(tokens.count - 1, 1)),
            peakGB: Double(Memory.peakMemory) / 1e9,
            referenceChunks: captured)
    }

    @Test("Second half of a long window: exact fp16, k8v4, KVarN, stored GaugeRoPE and online GaugeRoPE with PPL, KLD and measured KV bytes/tok",
          .enabled(if: enabled, "set BASALT_E2E=1, BASALT_E2E_GAUGEROPE_STORED_PATH=<dir converted with --to gaugerope> and BASALT_E2E_KV_CORPUS"))
    func storedAgainstOnline() async throws {
        let directory = URL(fileURLWithPath: try #require(Self.env["BASALT_E2E_GAUGEROPE_STORED_PATH"]))
        let text = try String(contentsOfFile: try #require(Self.env["BASALT_E2E_KV_CORPUS"]), encoding: .utf8)
        let log = try await ModelRunLog("gaugerope-stored", modelPath: directory.path)
        defer { log.releaseGPU() }
        let config = try #require(ModelCache.config(at: directory))
        let layout = try #require(GaugeRoPELayout(config: config))
        let loaded = try GaugeRoPECodecStore.load(
            from: directory, layout: layout, fingerprint: GaugeRoPECodecStore.fingerprint(modelDirectory: directory))
        let stored = try #require(loaded)
        await MLXInferenceEngine.registerAliases()
        let container = try await loadModelContainer(from: directory, using: DefaultTokenizerLoader())
        let lines = try await container.perform { context -> [String] in
            let tokens = Array(context.tokenizer.encode(text: text, addSpecialTokens: false).prefix(Self.context))
            #expect(tokens.count == Self.context)
            Memory.clearCache()
            Memory.peakMemory = 0
            let fp16 = Self.evaluate(tokens, model: context.model, cache: try context.model.newCache(parameters: nil), reference: nil)
            let arms: [(String, () throws -> [any KVCache])] = [
                ("k8v4", { ZonedKVCache.replacingFullAttention(try context.model.newCache(parameters: nil), zones: .standard, precision: .k8v4) }),
                ("kvarn", { KVarNKVCache.replacingFullAttention(try context.model.newCache(parameters: nil), useQJL: false) }),
                ("gaugerope-stored", { GaugeRoPEKVCache.replacingFullAttention(try context.model.newCache(parameters: nil), layout: layout, codecs: stored) }),
                ("gaugerope-online", { GaugeRoPEKVCache.replacingFullAttention(try context.model.newCache(parameters: nil), layout: layout, codecs: [:]) }),
            ]
            var results = [
                String(format: "arm=fp16 ppl=%.4f kld=%.6f kvBytesPerTok=%.1f context=%d peakGB=%.2f",
                       fp16.ppl, fp16.kld, fp16.kvBytesPerToken, tokens.count, fp16.peakGB),
            ]
            for (name, make) in arms {
                Memory.clearCache()
                Memory.peakMemory = 0
                let run = Self.evaluate(tokens, model: context.model, cache: try make(), reference: fp16.referenceChunks)
                results.append(String(
                    format: "arm=%@ ppl=%.4f kld=%.6f kvBytesPerTok=%.1f context=%d peakGB=%.2f",
                    name, run.ppl, run.kld, run.kvBytesPerToken, tokens.count, run.peakGB))
            }
            return results
        }
        for line in lines { log.record("result", line) }
    }
}
