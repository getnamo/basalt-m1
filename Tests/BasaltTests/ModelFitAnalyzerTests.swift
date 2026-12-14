import Testing
@testable import BasaltCore

@Suite("ModelFitAnalyzer grid math")
struct ModelFitAnalyzerTests {

    @Test("Quality multiplier per grid width", arguments: [(8, 1.00), (6, 0.98), (4, 0.93), (3, 0.84), (2, 0.68)])
    func qualityMultiplier(bits: Int, expected: Double) {
        #expect(ModelFitAnalyzer.qualityMultiplier(bits: bits) == expected)
    }

    @Test("Fit score is flat to 70% of the budget, then falls, then halves past it")
    func fitScore() {
        #expect(ModelFitAnalyzer.fitScore(ramRatio: 0.5) == 1.0)
        #expect(ModelFitAnalyzer.fitScore(ramRatio: 0.7) == 1.0)
        #expect(abs(ModelFitAnalyzer.fitScore(ramRatio: 1.0) - 0.502) < 1e-12)
        #expect(ModelFitAnalyzer.fitScore(ramRatio: 1.5) == 0.25)
        #expect(ModelFitAnalyzer.fitScore(ramRatio: 3.0) == 0.0)
    }

    @Test("Weights in MiB from decimal billions with 15% overhead")
    func weightMB() {
        #expect(abs(ModelFitAnalyzer.weightMB(parametersBillions: 7.0, bits: 4) - 3838.539) < 0.001)
        #expect(ModelFitAnalyzer.weightMB(parametersBillions: 7.0, bits: 4) * 2 == ModelFitAnalyzer.weightMB(parametersBillions: 7.0, bits: 8))
    }

    @Test("Input embedding tables, per-layer ones included, stay in the resident weights: neither routed experts nor SSD-streamed rows (#936)")
    func embeddingTablesStayResident() throws {
        let embeddings: [(key: String, shape: [Int], bytes: Int)] = [
            ("language_model.model.embed_tokens.weight", [256, 8], 256 * 8 * 4),
            ("language_model.model.embed_tokens_per_layer.weight", [256, 32], 256 * 32 * 4),
            ("language_model.model.embed_tokens_per_layer.scales", [256, 4], 256 * 4 * 2),
            ("language_model.model.embed_tokens_per_layer.biases", [256, 4], 256 * 4 * 2),
        ]
        let expert = (key: "language_model.model.layers.0.mlp.switch_glu.gate_proj.weight", shape: [4, 16, 8], bytes: 4 * 16 * 8 * 4)
        var entries: [String: Any] = [:]
        var offset = 0
        for tensor in embeddings + [expert] {
            entries[tensor.key] = ["shape": tensor.shape, "data_offsets": [offset, offset + tensor.bytes]] as [String: Any]
            offset += tensor.bytes
        }
        let headerLength = 64
        let fileSize = Int64(8 + headerLength + offset)
        let counts = try #require(ModelFitAnalyzer.partitionHeaderEntries(entries, headerLength: headerLength, fileSize: fileSize))
        #expect(counts.expertBytes == Int64(expert.bytes))
        #expect(counts.ssdResidentBytes == 0)
        #expect(counts.sharedExpertBytes == 0)
        #expect(embeddings.allSatisfy { !ModelFitAnalyzer.isSSDResidentPLEKey($0.key) && !ModelFitAnalyzer.isStackedExpertKey($0.key) })

        let summary = ModelFitAnalyzer.StackedExpertsSummary(
            totalShardBytes: ByteCount(counts.fileSize),
            expertBytes: ByteCount(counts.expertBytes),
            ssdResidentBytes: ByteCount(counts.ssdResidentBytes),
            sharedExpertBytes: ByteCount(counts.sharedExpertBytes))
        let embeddingBytes = Int64(embeddings.reduce(0) { $0 + $1.bytes })
        #expect(summary.residentWeights == ByteCount(fileSize - Int64(expert.bytes)))
        #expect(summary.residentWeights.rawValue >= embeddingBytes)
    }
}
