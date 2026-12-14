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
