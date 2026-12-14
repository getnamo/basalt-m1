@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite("Qwen4 MACaQ ExpertStreaming + NGramRowStore disk PLE parity (#1242)", .serialized)
struct Qwen4MACaQExpertStreamingTests {
    @Test("ExpertStreamingLoader preserves NGramRowStore on MACaQ checkpoints without stub fallback")
    func e2eMACaQExpertStreamingWithDiskPLEParity() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "qwen4moe-macaq-stream-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let resident = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        try Qwen4MoeWave12Fixtures.writeMACaQQwen4MoeFixture(from: resident, to: root)

        let macaqDisk = try #require(await MACaQNativeLoader.loadContainer(
            from: root, tokenizerLoader: DefaultTokenizerLoader(), pleOnDisk: true
        ))
        let streamed = try #require(await ExpertStreamingLoader.loadContainer(
            from: root, streaming: ExpertStreaming(), kvBytes: .zero, tokenizerLoader: DefaultTokenizerLoader()
        ))

        let promptIDs: [Int32] = [4, 19, 255, 31]
        let refValues = await macaqDisk.perform { context -> [Float] in
            let out = (context.model as! Qwen4ExpModel)(MLXArray(promptIDs).reshaped(1, 4), cache: nil).asType(.float32)
            eval(out)
            return out.asArray(Float.self)
        }
        let streamValues = await streamed.perform { context -> [Float] in
            let qwen = context.model as! Qwen4ExpModel
            let ple = qwen.model.layers[1].ple as! Qwen4MoePLEBlock
            #expect(ExpertStreamingLoader.isStreamingModel(qwen))
            #expect(qwen.hasAttachedNGramRowStore)
            #expect(ple.pleEmbedding.ngramEmbedding.allSatisfy { $0.weight.shape == [1] })
            let out = qwen(MLXArray(promptIDs).reshaped(1, 4), cache: nil).asType(.float32)
            eval(out)
            return out.asArray(Float.self)
        }
        let maxDiff = zip(refValues, streamValues).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        #expect(maxDiff < 1e-4)
    }
}

extension Qwen4MACaQExpertStreamingTests {
    private struct Trace: Sendable {
        var tokens: [Int] = []
        var logits: [[Float]] = []
        var routes: [ExpertRouting] = []
    }

    @Test("Overlapping Qwen4 routing and shared work preserves every decode step and expert selection")
    func overlapParity() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "qwen4-overlap-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let model = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        try Qwen4MoeWave12Fixtures.writeMACaQQwen4MoeFixture(from: model, to: root, packExperts: true)
        for slots in [1, 2, 8] {
            let reference = try await trace(root, slots: slots, overlap: false)
            for deferred in [false, true] {
                let pipelined = try await trace(root, slots: slots, overlap: true, deferred: deferred)
                #expect(reference.tokens == pipelined.tokens)
                #expect(reference.routes == pipelined.routes)
                #expect(reference.logits == pipelined.logits)
            }
        }
    }

    private func trace(_ directory: URL, slots: Int, overlap: Bool, deferred: Bool = false) async throws -> Trace {
        let container = try #require(await ExpertStreamingLoader.loadContainer(
            from: directory, streaming: ExpertStreaming(), kvBytes: .zero, tokenizerLoader: DefaultTokenizerLoader()
        ))
        return try await container.perform { context in
            let model = try #require(context.model as? Qwen4ExpModel)
            model.train(false)
            let store = try #require(ExpertStreamingLoader.store(in: model))
            let perExpert = store.layouts.reduce(ByteCount.zero) { $0 + $1.expertBytes }
            try store.configureSlots(capacity: perExpert * Int64(slots))
            store.attachRouters(in: model, overlapQwen4: overlap, deferQwen4: deferred)
            #expect(store.groups.allSatisfy { ($0.decodeRoute != nil) == deferred })
            let moe = try #require(model.model.layers[0].mlp as? Qwen4ExpSparseMoeBlock)
            #expect(moe.overlapStreaming == overlap)
            #expect(!moe.training)
            #expect(!store.groups.isEmpty)
            #expect(store.groups.allSatisfy { ($0.router == nil) == overlap })
            let cache = try model.newCache(parameters: nil)
            var input = MLXArray([Int32(4), 19, 31]).reshaped(1, 3)
            var result = Trace()
            for _ in 0 ..< 8 {
                let logits = model(input, cache: cache)[0, -1].asType(.float32)
                let token = logits.argMax().item(Int.self)
                result.tokens.append(token)
                result.logits.append(logits.asArray(Float.self))
                result.routes.append(store.routing)
                input = MLXArray([Int32(token)]).reshaped(1, 1)
            }
            #expect(!store.routing.counts.isEmpty)
            if deferred {
                let expected = slots >= moe.topK ? 7 : 0
                #expect(store.groups.allSatisfy { $0.decodeRoute?.completedSteps == expected })
                #expect(store.groups.allSatisfy { $0.decodeRoute?.pending == false })
                #expect(store.groups.allSatisfy { $0.decodeRoute?.residentSteps == 0 })
                if Qwen4Demand.enabled {
                    let splits = store.groups.reduce(0) { $0 + ($1.decodeRoute?.demand?.splitSteps ?? 0) }
                    #expect(slots >= moe.topK || splits == 0)
                    #expect(store.groups.allSatisfy { $0.decodeRoute?.demand?.up == nil && $0.decodeRoute?.demand?.rotation == nil })
                }
            }
            return result
        }
    }
}

extension Qwen4MoeWave12Fixtures {
    static func quantizeExperts(_ tensors: inout [String: MLXArray], spec: MACaQLayerSpec) -> [String] {
        let keys = tensors.keys.filter { $0.contains(".switch_mlp.") && $0.hasSuffix(".weight") }
        return keys.map { key in
            let path = String(key.dropLast(".weight".count))
            let weight = tensors[key]!
            let rotated = MACaQMath.rotateBlocks(weight, blockSize: spec.hadamardBlock).asType(.bfloat16)
            let (codes, scales, biases) = MLX.quantized(rotated, groupSize: spec.groupSize, bits: spec.bits, mode: .affine)
            tensors[key] = codes
            tensors[path + ".scales"] = scales
            tensors[path + ".biases"] = biases
            tensors[path + ".pre_scale"] = MLXArray.ones([weight.dim(0), weight.dim(2)], dtype: .bfloat16)
            return path
        }
    }
}
