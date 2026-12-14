import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("ActiveWeightEstimator reads an input-only embedding table one row per token and a tied one in full (#936)")
struct ActiveWeightEstimatorEmbeddingTests {
    static func parameters(_ model: any LanguageModel) -> [String: MLXArray] {
        Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
    }

    static func totalBytes(_ params: [String: MLXArray]) -> Int {
        params.values.reduce(0) { $0 + $1.nbytes }
    }

    static func expectedActiveBytes(_ params: [String: MLXArray], inputOnly modules: [String]) throws -> UInt64 {
        var active = Double(totalBytes(params))
        for module in modules {
            let rows = try #require(params[module + ".weight"]).dim(0)
            let tableBytes = Double(params.filter { $0.key.hasPrefix(module + ".") }.values.reduce(0) { $0 + $1.nbytes })
            active += tableBytes / Double(rows) - tableBytes
        }
        return UInt64(active.rounded())
    }

    @Test("An untied embedding beside lm_head counts one row per token and lm_head counts in full")
    func untiedEmbedding() throws {
        let model = try TinyModel.make(.qwen3Small)
        let params = Self.parameters(model)
        #expect(params["lm_head.weight"] != nil)
        let expected = try Self.expectedActiveBytes(params, inputOnly: ["model.embed_tokens"])
        let active = ActiveWeightEstimator.activeBytes(model: model, expertsPerToken: nil)
        #expect(active == expected)
        #expect(active < UInt64(Self.totalBytes(params)))
    }

    @Test("A quantized untied embedding counts its weight, scales and biases one row per token")
    func quantizedUntiedEmbedding() throws {
        let model = try TinyModel.make(.qwen3Small)
        MLXNN.quantize(model: model, groupSize: 32, bits: 4, mode: .affine)
        eval(model)
        let params = Self.parameters(model)
        #expect(params["model.embed_tokens.scales"] != nil)
        #expect(params["model.embed_tokens.biases"] != nil)
        let expected = try Self.expectedActiveBytes(params, inputOnly: ["model.embed_tokens"])
        #expect(ActiveWeightEstimator.activeBytes(model: model, expertsPerToken: nil) == expected)
    }

    @Test("A tied Gemma 4 embedding stays whole as the output projection while its per-layer table, one row covering every layer, counts one row per token")
    func tiedEmbeddingWithPerLayerTable() throws {
        let model = try TinyModel.make(.gemma4)
        let params = Self.parameters(model)
        #expect(params["lm_head.weight"] == nil)
        let config = try #require(
            try JSONSerialization.jsonObject(with: Data(TinyModel.Family.gemma4.config.utf8)) as? [String: Any])
        let layers = try #require(config["num_hidden_layers"] as? Int)
        let widthPerLayer = try #require(config["hidden_size_per_layer_input"] as? Int)
        let vocabulary = try #require(config["vocab_size_per_layer_input"] as? Int)
        let perLayerTable = try #require(params["model.embed_tokens_per_layer.weight"])
        #expect(perLayerTable.shape == [vocabulary, layers * widthPerLayer])
        let expected = try Self.expectedActiveBytes(params, inputOnly: ["model.embed_tokens_per_layer"])
        #expect(ActiveWeightEstimator.activeBytes(model: model, expertsPerToken: nil) == expected)
    }

    @Test("An untied Gemma 4 counts both its token embedding and its per-layer table one row per token")
    func untiedEmbeddingWithPerLayerTable() throws {
        let model = try TinyModel.make(.gemma4, adding: "\"tie_word_embeddings\": false, ")
        let params = Self.parameters(model)
        #expect(params["lm_head.weight"] != nil)
        let expected = try Self.expectedActiveBytes(
            params, inputOnly: ["model.embed_tokens", "model.embed_tokens_per_layer"])
        #expect(ActiveWeightEstimator.activeBytes(model: model, expertsPerToken: nil) == expected)
    }

    final class TiedWithSecondTable: Module {
        @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
        @ModuleInfo(key: "position_table") var positionTable: Embedding
        @ModuleInfo(key: "projector") var projector: Linear

        override init() {
            _embedTokens.wrappedValue = Embedding(embeddingCount: 96, dimensions: 32)
            _positionTable.wrappedValue = Embedding(embeddingCount: 24, dimensions: 32)
            _projector.wrappedValue = Linear(32, 24, bias: false)
            super.init()
        }
    }

    @Test("A second table whose shape matches some Linear does not turn a tied token embedding into an input-only one: each table is decided on its own")
    func secondTableDoesNotUntieTheTokenEmbedding() throws {
        let model = TiedWithSecondTable()
        let params = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let total = Double(params.values.reduce(0) { $0 + $1.nbytes })
        let position = Double(try #require(params["position_table.weight"]).nbytes)
        let expected = UInt64((total - position + position / 24).rounded())
        #expect(ActiveWeightEstimator.activeBytes(model: model, expertsPerToken: nil) == expected)
    }

    @Test("A disk-backed per-layer token table (DiskEmbedding) and its placeholder are excluded from active resident bytes (#940)", arguments: [false, true])
    func diskBackedPerLayerTableExcluded(quantized: Bool) async throws {
        let directory = try DiskEmbeddingTests.checkpoint(quantized: quantized)
        defer { try? FileManager.default.removeItem(at: directory) }
        let resident = try await loadModelContainer(from: directory, using: ByteTokenizerLoader())
        let disk = try await DiskEmbeddingTests.onDisk(directory)
        let (residentActive, pleRowBytes) = try await resident.perform { (context: ModelContext) throws -> (UInt64, Double) in
            let params = Self.parameters(context.model)
            let rows = try #require(params["model.\(DiskEmbeddingLoader.tableName).weight"]).dim(0)
            let tableBytes = Double(params.filter { $0.key.hasPrefix("model.\(DiskEmbeddingLoader.tableName).") }.values.reduce(0) { $0 + $1.nbytes })
            return (ActiveWeightEstimator.activeBytes(model: context.model, expertsPerToken: nil), tableBytes / Double(rows))
        }
        let diskActive = await disk.perform { ActiveWeightEstimator.activeBytes(model: $0.model, expertsPerToken: nil) }
        #expect(diskActive == UInt64((Double(residentActive) - pleRowBytes).rounded()))
        #expect(diskActive < residentActive)
    }
}

