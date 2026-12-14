import Foundation
import Testing
import MLX
import MLXNN
import MLXLMCommon
import MLXOptimizers
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltCLI

@Suite("SIGReg on the served embedding, the mean-pooled backbone output the embedder returns, and LoRA on the top layers only (#930)", .serialized)
struct LeJEPAServedSigRegTests {
    static func unit(_ rows: MLXArray) -> MLXArray {
        rows / MLX.sqrt(MLX.sum(rows * rows, axis: -1, keepDims: true))
    }

    @Test("The served SIGReg term on a tiny Qwen3 is finite and its gradient reaches the backbone's LoRA adapter, not the projector")
    func gradientReachesAdapter() throws {
        let model = try TinyModel.make(.qwen3)
        try withRandomState(MLXRandom.RandomState(seed: 5)) {
            _ = try MLXInferenceEngine.attachLoRA(to: model, rank: 4)
        }
        let head = JEPAHead(backbone: model as Module, inputDim: 64, hiddenDim: 32, outputDim: 16)
        let ids = MLXArray((0 ..< 96).map { Int32(10 + ($0 * 37) % 200) }).reshaped(8, 12)
        let loss = LeJEPALoss(sliceCount: 64)
        let step = valueAndGrad(model: head) { head, arrays in
            [loss.sigRegLoss(LeJEPALoss.servedSpace(head.encode(arrays[0])), directions: arrays[1])]
        }
        let (values, gradients) = step(head, [ids, LeJEPALoss.unitDirections(projDim: 64, sliceCount: 64, seed: 3)])
        let flat = gradients.flattened()
        #expect(values[0].item(Float.self).isFinite && values[0].item(Float.self) > 0)
        #expect(flat.allSatisfy { MLX.abs($0.1).max().item(Float.self).isFinite })
        #expect(flat.contains { $0.0.contains("lora_b") && MLX.abs($0.1).max().item(Float.self) > 0 }, "\(flat.map(\.0))")
        #expect(flat.filter { $0.0.hasPrefix("projector.") }.allSatisfy { MLX.abs($0.1).max().item(Float.self) == 0 })
    }

    @Test("Optimising only the served SIGReg term on a near rank-4 linear map raises the effective rank and lowers the Epps-Pulley statistic of its L2-normalized outputs")
    func spreadsTheServedSpace() throws {
        let x = MLXRandom.normal([256, 16], dtype: .float32, key: MLXRandom.key(11))
        let lowRank = MLX.matmul(
            MLXRandom.normal([16, 4], dtype: .float32, key: MLXRandom.key(12)), MLXRandom.normal([4, 16], dtype: .float32, key: MLXRandom.key(13)))
        let layer = Linear(weight: lowRank + MLXArray.eye(16) * Float(0.05))
        let before = try EmbeddingIsotropy.measure(Self.unit(layer(x)), sliceCount: 256)
        let loss = LeJEPALoss(sliceCount: 64)
        let step = valueAndGrad(model: layer) { layer, arrays in
            [loss.sigRegLoss(LeJEPALoss.servedSpace(layer(arrays[0])), directions: arrays[1])]
        }
        let optimizer = Adam(learningRate: 3e-2)
        var values: [Float] = []
        for index in 0 ..< 50 {
            let (value, gradients) = step(layer, [x, LeJEPALoss.unitDirections(projDim: 16, sliceCount: 64, seed: UInt64(index))])
            optimizer.update(model: layer, gradients: gradients)
            eval(layer, optimizer)
            values.append(value[0].item(Float.self))
        }
        let after = try EmbeddingIsotropy.measure(Self.unit(layer(x)), sliceCount: 256)
        #expect(values.allSatisfy { $0.isFinite }, "\(values)")
        #expect(values.suffix(5).reduce(0, +) < values.prefix(5).reduce(0, +), "\(values)")
        #expect(after.effectiveRank > before.effectiveRank + 1, "rank \(before.effectiveRank) -> \(after.effectiveRank)")
        #expect(after.eppsPulley < before.eppsPulley, "Epps-Pulley \(before.eppsPulley) -> \(after.eppsPulley)")
    }

    @Test("train_jepa with servedSigReg reports a finite served term, and loraTopLayers saves LoRA weights on the top layers only")
    func trainerWiring() async throws {
        let container = try TinyModel.container(.qwen3)
        let directory = try LeJEPATrainTests.scratch().appending(path: "adapter")
        var request = LeJEPATrainRequest(datasetPath: "-", iterations: 4)
        (request.rank, request.loraTopLayers, request.batchSize, request.maxSeqLen, request.servedSigReg) = (4, 2, 4, 16, 0.5)
        let dataset = try GoodViewDataset.parse(jsonl: LeJEPATrainTests.scenes)
        let report = try await container.performEvaluating(nonSendable: ()) { [request] context, _ in
            try withRandomState(MLXRandom.RandomState(seed: 7)) {
                try MLXInferenceEngine.trainJEPA(request, dataset: dataset, directory: directory, context: context)
            }
        }
        let served = try #require(report.servedSigRegLosses)
        #expect(!served.isEmpty && served.allSatisfy { $0.isFinite && $0 > 0 }, "\(served)")
        #expect(report.losses.allSatisfy { $0.isFinite }, "\(report.losses)")
        let keys = try LoRAContainer.from(directory: directory).parameters.flattened().map(\.0)
        #expect(!keys.isEmpty && keys.allSatisfy { $0.hasPrefix("model.layers.2.") || $0.hasPrefix("model.layers.3.") }, "\(keys)")
    }

    @Test("train-jepa takes exactly one of --dataset and --views-from-qrels, and parses --served-sigreg and --lora-top-layers")
    func commandLine() throws {
        let parsed = try TrainJepaSubcommand.parse(["org/model", "--views-from-qrels", "beir", "--served-sigreg", "0.02", "--lora-top-layers", "8"])
        #expect(parsed.viewsFromQrels == "beir" && parsed.dataset == nil && parsed.servedSigreg == 0.02 && parsed.loraTopLayers == 8)
        #expect(try TrainJepaSubcommand.parse(["org/model", "--dataset", "s.jsonl"]).servedSigreg == 0)
        #expect(throws: (any Error).self) { _ = try TrainJepaSubcommand.parse(["org/model"]) }
        #expect(throws: (any Error).self) { _ = try TrainJepaSubcommand.parse(["org/model", "--dataset", "s.jsonl", "--views-from-qrels", "beir"]) }
    }
}
