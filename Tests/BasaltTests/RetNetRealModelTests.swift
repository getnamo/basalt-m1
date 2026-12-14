import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("RetNet on the real fla-hub/retnet-1.3B-100B weights: float32 chunked prefill and one-token decode equal the one-shot forward, and native bf16 prose bits per byte is finite and recorded (#816)", .serialized)
struct RetNetRealModelTests {
    static var env: [String: String] { ProcessInfo.processInfo.environment }

    static var modelPath: String? {
        guard env["BASALT_E2E"] == "1", let entry = env["BASALT_E2E_RETNET_MODEL"] else { return nil }
        return GoldenLogitsRealModelTests.path(entry)
    }

    static let prefixLength = 160
    static let prefillPieces = [70, 50]

    static func row(_ tokens: [Int]) -> MLXArray { MLXArray(tokens.map(Int32.init))[.newAxis] }

    static func relativeGap(_ got: MLXArray, _ reference: MLXArray) -> Float {
        abs(got - reference).max().item(Float.self) / max(abs(reference).max().item(Float.self), 1e-12)
    }

    static func load(_ path: String) async throws -> ModelContainer {
        await MLXInferenceEngine.registerAliases()
        return try await loadModelContainer(from: URL(fileURLWithPath: path), using: DefaultTokenizerLoader())
    }

    static func chunkedLogits(_ model: RetNetModel, _ tokens: [Int]) -> MLXArray {
        let cache = model.newCache(parameters: nil)
        var pieces: [MLXArray] = []
        var cursor = 0
        for size in prefillPieces {
            pieces.append(model(row(Array(tokens[cursor ..< cursor + size])), cache: cache)[0])
            cursor += size
        }
        for token in tokens[cursor...] {
            pieces.append(model(row([token]), cache: cache)[0])
        }
        return concatenated(pieces, axis: 0).asType(.float32)
    }

    @Test("In float32 on the real pack, chunked prefill (70 tokens across the 64-token retention chunk, then 50) and 40 one-token decode steps match the one-shot forward within 1e-3 of the largest logit, with identical argmax ids",
          .enabled(if: modelPath != nil, "set BASALT_E2E=1 and BASALT_E2E_RETNET_MODEL=<repo or path>"))
    func cacheParityOnRealWeights() async throws {
        let path = try #require(Self.modelPath)
        let log = try await ModelRunLog("retnet-cache-parity", modelPath: path)
        defer { log.releaseGPU() }
        let container = try await Self.load(path)
        let line = try await container.perform { context -> String in
            let model = try #require(context.model as? RetNetModel)
            model.update(parameters: model.parameters().mapValues { $0.dtype == .bfloat16 || $0.dtype == .float16 ? $0.asType(.float32) : $0 })
            eval(model)
            let encoded = context.tokenizer.encode(text: BailingHybridRealModelTests.text)
            try #require(encoded.count >= Self.prefixLength)
            let tokens = Array(encoded.prefix(Self.prefixLength))
            let full = model(Self.row(tokens), cache: nil)[0].asType(.float32)
            let chunked = Self.chunkedLogits(model, tokens)
            let gap = Self.relativeGap(chunked, full)
            let (fullIds, chunkIds) = (argMax(full, axis: -1).asArray(Int32.self), argMax(chunked, axis: -1).asArray(Int32.self))
            #expect(chunked.shape == full.shape)
            #expect(gap < 1e-3, "chunked and decode relative gap \(gap)")
            #expect(chunkIds == fullIds)
            return String(
                format: "tokens %d, chunked+decode relative gap %.3e, argmax equal %d/%d",
                tokens.count, gap, zip(chunkIds, fullIds).count(where: { $0 == $1 }), fullIds.count)
        }
        log.record("result", line)
    }

    @Test("In native bf16, teacher-forced bits per UTF-8 byte on the lighthouse prose are finite and below 1.5, and the number is logged",
          .enabled(if: modelPath != nil, "set BASALT_E2E=1 and BASALT_E2E_RETNET_MODEL=<repo or path>"))
    func proseBitsPerByte() async throws {
        let path = try #require(Self.modelPath)
        let log = try await ModelRunLog("retnet-prose-bpb", modelPath: path)
        defer { log.releaseGPU() }
        let container = try await Self.load(path)
        let line = try await container.perform { context -> String in
            let model = try #require(context.model as? RetNetModel)
            let tokens = context.tokenizer.encode(text: BailingHybridRealModelTests.text)
            try #require(tokens.count > 2)
            let logits = model(Self.row(tokens), cache: nil)[0, ..<(tokens.count - 1)].asType(.float32)
            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            let targets = MLXArray(tokens[1...].map(Int32.init)).reshaped(-1, 1)
            let nats = -Double(takeAlong(logProbs, targets, axis: -1).sum().item(Float.self))
            let bytes = context.tokenizer.decode(tokenIds: Array(tokens[1...]), skipSpecialTokens: true).utf8.count
            let bitsPerByte = nats / Foundation.log(2.0) / Double(max(bytes, 1))
            #expect(bitsPerByte.isFinite && bitsPerByte < 1.5, "bits per byte \(bitsPerByte)")
            return String(format: "tokens %d, scored bytes %d, nats %.2f, bits/byte %.4f, ppl %.3f",
                          tokens.count, bytes, nats, bitsPerByte, Foundation.exp(nats / Double(tokens.count - 1)))
        }
        log.record("result", line)
    }
}
