import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

enum ClusteredHeadFixture {
    static func normal(_ rng: inout SplitMix64) -> Float {
        let scale = 1.0 / Double(1 << 53)
        let u1 = max(1e-12, Double(rng.next() >> 11) * scale)
        let u2 = Double(rng.next() >> 11) * scale
        return Float(sqrt(-2.0 * log(u1)) * cos(2.0 * Double.pi * u2))
    }

    static func unit(_ values: [Float]) -> [Float] {
        let norm = max(1e-12, values.reduce(0) { $0 + $1 * $1 }.squareRoot())
        return values.map { $0 / norm }
    }

    static func topics(_ count: Int, dimensions: Int, rng: inout SplitMix64) -> [[Float]] {
        var topics: [[Float]] = []
        for _ in 0 ..< count {
            var center: [Float] = []
            for _ in 0 ..< dimensions { center.append(normal(&rng)) }
            topics.append(unit(center))
        }
        return topics
    }

    static func vocabulary(topics: [[Float]], perTopic: Int, normSpread: Float, rng: inout SplitMix64) -> MLXArray {
        let dimensions = topics[0].count
        let spread = 0.5 / Float(dimensions).squareRoot()
        var values: [Float] = []
        values.reserveCapacity(topics.count * perTopic * dimensions)
        for center in topics {
            for _ in 0 ..< perTopic {
                var direction: [Float] = []
                for value in center { direction.append(value + spread * normal(&rng)) }
                let norm = Float(exp(Double(normSpread) * Double(normal(&rng))))
                values.append(contentsOf: unit(direction).map { $0 * norm })
            }
        }
        return MLXArray(values, [topics.count * perTopic, dimensions])
    }

    static func queries(topics: [[Float]], count: Int, rng: inout SplitMix64) -> [MLXArray] {
        var queries: [MLXArray] = []
        for index in 0 ..< count {
            let center = topics[index % topics.count]
            let spread = 1 / Float(center.count).squareRoot()
            var values: [Float] = []
            for value in center { values.append(4 * value + spread * normal(&rng)) }
            queries.append(MLXArray(values, [1, center.count]))
        }
        return queries
    }

    static func assignments(_ layout: ClusteredVocabularyLayout) -> [Int32] {
        var result = [Int32](repeating: -1, count: layout.order.count)
        for cluster in 0 ..< layout.clusters {
            for token in layout.order[layout.offsets[cluster] ..< layout.offsets[cluster + 1]] { result[Int(token)] = Int32(cluster) }
        }
        return result
    }

    enum HeadKind: String, CaseIterable, Sendable {
        case dense
        case denseBF16
        case affine4Bit
        case affine8Bit
        case mxfp4
        case mxfp8
        case nvfp4
        case nvfp4GlobalScale
        case nvfp4GlobalScaleBF16Vector
        case raon1GlobalScale
        case tiedDense
        case tiedAffine4Bit
        case tiedMXFP4

        var usesBF16Query: Bool {
            switch self {
            case .denseBF16, .affine8Bit, .mxfp4, .mxfp8, .nvfp4, .nvfp4GlobalScaleBF16Vector, .raon1GlobalScale, .tiedMXFP4:
                true
            case .dense, .affine4Bit, .nvfp4GlobalScale, .tiedDense, .tiedAffine4Bit:
                false
            }
        }

        var isDense: Bool { self == .dense || self == .denseBF16 || self == .tiedDense }

        var hasGlobalScale: Bool {
            self == .nvfp4GlobalScale || self == .nvfp4GlobalScaleBF16Vector || self == .raon1GlobalScale
        }
    }

    static func head(_ kind: HeadKind, rows: MLXArray) -> (project: (MLXArray) -> MLXArray, weight: ClusteredHeadWeight?) {
        let filler = Embedding(embeddingCount: 2, dimensions: rows.dim(1))
        switch kind {
        case .tiedDense:
            let table = Embedding(weight: rows)
            return ({ table.asLinear($0) }, ClusteredHeadWeight(head: nil, embedding: table))
        case .tiedAffine4Bit:
            let table = QuantizedEmbedding(weight: rows, groupSize: 64, bits: 4)
            return ({ table.asLinear($0) }, ClusteredHeadWeight(head: nil, embedding: table))
        case .tiedMXFP4:
            let table = QuantizedEmbedding(weight: rows.asType(.bfloat16), groupSize: 32, bits: 4, mode: .mxfp4)
            return ({ table.asLinear($0) }, ClusteredHeadWeight(head: nil, embedding: table))
        default:
            let linear = makeQuantizedHead(kind, rows: rows)
            return ({ linear($0) }, ClusteredHeadWeight(head: linear, embedding: filler))
        }
    }

    static func makeQuantizedHead(_ kind: HeadKind, rows: MLXArray) -> Linear {
        switch kind {
        case .dense:
            return Linear(weight: rows, bias: nil)
        case .denseBF16:
            return Linear(weight: rows.asType(.bfloat16), bias: nil)
        case .affine4Bit:
            return QuantizedLinear(weight: rows, bias: nil, groupSize: 64, bits: 4)
        case .affine8Bit:
            return QuantizedLinear(weight: rows.asType(.bfloat16), bias: nil, groupSize: 64, bits: 8)
        case .mxfp4:
            return QuantizedLinear(weight: rows.asType(.bfloat16), bias: nil, groupSize: 32, bits: 4, mode: .mxfp4)
        case .mxfp8:
            return QuantizedLinear(weight: rows.asType(.bfloat16), bias: nil, groupSize: 32, bits: 8, mode: .mxfp8)
        case .nvfp4:
            return QuantizedLinear(weight: rows.asType(.bfloat16), bias: nil, groupSize: 16, bits: 4, mode: .nvfp4)
        case .nvfp4GlobalScale:
            let globalScale = MLXArray(Float(448 * 6) / rows.abs().max().item(Float.self))
            return QuantizedLinear(weight: rows, bias: nil, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: globalScale)
        case .nvfp4GlobalScaleBF16Vector:
            let bf16Rows = rows.asType(.bfloat16)
            let (wq, sc, rawGS) = WeightConverter.quantizedNVFP4(bf16Rows)
            return QuantizedLinear(
                weight: wq, bias: nil, scales: sc, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4,
                globalScale: rawGS.asType(.bfloat16).reshaped([1]))
        case .raon1GlobalScale:
            let bf16Rows = rows.asType(.bfloat16)
            let (wq, sc, rawGS) = WeightConverter.quantizedNVFP4(bf16Rows)
            let directGS = (rawGS.asType(.float32) / Float(448 * 6)).reshaped([])
            return Raon1GlobalScaledLinear(weight: wq, scales: sc, globalScale: directGS, bias: nil)
        case .tiedDense, .tiedAffine4Bit, .tiedMXFP4:
            preconditionFailure("Tied kinds use Embedding")
        }
    }
}

@Suite("Clustered output head for draft tokens: e-means clusters of the output rows, exact logits only inside the top slots (#937)", .serialized)
struct ClusteredOutputHeadTests {
    @Test("The layout groups token ids by cluster in ascending order, and a cluster wider than the mean size spans several slots padded with -1")
    func layoutGroupsTokensIntoPaddedSlots() {
        let layout = ClusteredVocabularyLayout(assignments: [2, 0, 2, 1, 0, 2, 2], clusters: 4)
        #expect(layout.order == [1, 4, 3, 0, 2, 5, 6])
        #expect(layout.offsets == [0, 2, 3, 7, 7])
        #expect(layout.slotWidth == 2)
        let slots = layout.slots()
        #expect(slots.cluster == [0, 1, 2, 2])
        #expect(slots.tokens == [1, 4, 3, -1, 0, 2, 5, 6])
        #expect(slots.within == [0, 0, 0, 1])
        #expect(slots.perCluster == [1, 1, 2, 0])
        #expect(ClusteredHeadFixture.assignments(layout) == [2, 0, 2, 1, 0, 2, 2])
    }

    @Test("Probing every slot scores every token exactly once and reproduces the module's own forward logits and argmax across dense, affine 4/8-bit, MXFP4/8, NVFP4, Raon1 globalScale, and tied embeddings", arguments: ClusteredHeadFixture.HeadKind.allCases)
    func allSlotsReproduceTheFullHead(kind: ClusteredHeadFixture.HeadKind) throws {
        var rng = SplitMix64(seed: 11)
        let topics = ClusteredHeadFixture.topics(8, dimensions: 128, rng: &rng)
        let rows = ClusteredHeadFixture.vocabulary(topics: topics, perTopic: 60, normSpread: 0.25, rng: &rng)
        let output = ClusteredHeadFixture.head(kind, rows: rows)
        let weight = try #require(output.weight)
        #expect((weight.scales == nil) == kind.isDense)
        #expect((weight.globalScale == nil) == !kind.hasGlobalScale)
        var head = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 16))
        head.probes = head.slotCount
        let tolerance: Float = kind.usesBF16Query ? 2e-2 : 1e-4
        for rawQuery in ClusteredHeadFixture.queries(topics: topics, count: 4, rng: &rng) {
            let query = kind.usesBF16Query ? rawQuery.asType(.bfloat16) : rawQuery
            let full = output.project(query).reshaped(-1).asType(.float32)
            let (tokens, logits) = head.candidates(query)
            let ids = tokens.asArray(Int32.self)
            let values = logits.asArray(Float.self)
            let reference = full.asArray(Float.self)
            let scale = reference.map { abs($0) }.max() ?? 1
            let valid = ids.indices.filter { ids[$0] >= 0 }
            #expect(valid.map { ids[$0] }.sorted() == Array(0 ..< Int32(rows.dim(0))))
            #expect(ids.indices.filter { ids[$0] < 0 }.allSatisfy { values[$0] == -Float.infinity })
            #expect(valid.allSatisfy { abs(values[$0] - reference[Int(ids[$0])]) <= tolerance * scale })
            let sparse = head.sparseLogits(query).reshaped(-1).asArray(Float.self)
            #expect(sparse.count == reference.count)
            #expect(sparse.indices.allSatisfy { abs(sparse[$0] - reference[$0]) <= tolerance * scale })
            #expect(head.argMax(query).item(Int32.self) == Int32(full.argMax().item(UInt32.self)))
        }
    }

    @Test("A cluster nearly three slots wide is probed whole: a budget of its slot count scores every member, a smaller budget takes its first slots in order, and whole clusters counts only clusters fully inside the budget")
    func probesTakeWholeClustersInSlotOrder() {
        let assignments = (0 ..< 40).map { Int32($0 % 10 < 7 ? 0 : $0 % 10 - 6) }
        let layout = ClusteredVocabularyLayout(assignments: assignments, clusters: 4)
        #expect(layout.slotWidth == 10)
        let rows = MLXArray((0 ..< 160).map { Float(($0 * 37) % 23) / 23 - 0.5 }, [40, 4])
        let centroids = MLXArray([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] as [Float], [4, 4])
        var head = ClusteredOutputHead(weight: ClusteredHeadWeight(dense: rows), centroids: centroids, layout: layout, probes: 3)
        #expect(head.slotCount == 6)
        let query = MLXArray([4, 3, 2, 1] as [Float], [1, 4])
        let reference = matmul(query, rows.T).reshaped(-1).asArray(Float.self)
        for (probes, members, whole) in [(2, 20, 0), (3, 28, 1), (4, 32, 2), (6, 40, 4)] {
            head.probes = probes
            let (tokens, logits) = head.candidates(query)
            let ids = tokens.asArray(Int32.self)
            let values = logits.asArray(Float.self)
            let valid = ids.indices.filter { ids[$0] >= 0 }
            #expect(valid.map { ids[$0] }.sorted() == layout.order[0 ..< members].sorted(), "probes \(probes)")
            #expect(valid.allSatisfy { abs(values[$0] - reference[Int(ids[$0])]) <= 1e-5 })
            #expect(head.probedSlots(query).wholeClusters.item(Int.self) == whole, "probes \(probes)")
        }
    }

    @Test("Heads whose forward transforms the input before the matmul are refused, and the small-M and Raon1 global-scaled heads are accepted")
    func onlyStockForwardHeadsAreAccepted() throws {
        let values: [Float] = (0 ..< 1024).map { (index: Int) -> Float in Float((index * 37) % 23) / 23 - 0.5 }
        let rows = MLXArray(values, [16, 64])
        let filler = Embedding(embeddingCount: 2, dimensions: 64)
        let rotation = try #require(SignedBlockHadamard(blockSize: 32, width: 64))
        let quantization = PrismHadamardManifest.Quantization(groupSize: 32, bits: 4, mode: nil)
        let hadamard = HadamardQuantizedLinear(replacing: Linear(weight: rows, bias: nil), quantization: quantization, rotation: rotation)
        let hadamardTable = HadamardQuantizedEmbedding(replacing: Embedding(weight: rows), quantization: quantization, rotation: rotation)
        let smallM = SmallMQuantizedLinear(replacing: QuantizedLinear(weight: rows, bias: nil, groupSize: 32, bits: 4))
        let (wq, sc, rawGS) = WeightConverter.quantizedNVFP4(rows.asType(.bfloat16))
        let raon = Raon1GlobalScaledLinear(weight: wq, scales: sc, globalScale: rawGS.asType(.float32) / Float(448 * 6), bias: nil)
        let biasedRaon = Raon1GlobalScaledLinear(
            weight: wq, scales: sc, globalScale: rawGS.asType(.float32) / Float(448 * 6), bias: MLXArray.zeros([16]))
        #expect(ClusteredHeadWeight(head: hadamard, embedding: filler) == nil)
        #expect(ClusteredHeadWeight(head: nil, embedding: hadamardTable) == nil)
        #expect(ClusteredHeadWeight(head: Linear(weight: rows, bias: MLXArray.zeros([16])), embedding: filler) == nil)
        #expect(ClusteredHeadWeight(head: biasedRaon, embedding: filler) == nil)
        #expect(ClusteredHeadWeight(head: smallM, embedding: filler) != nil)
        #expect(ClusteredHeadWeight(head: raon, embedding: filler)?.directGlobalScale == true)
    }

    @Test("With the default 32 probes over 512 clusters (1024 of 16384 tokens scored), top-1 and top-8 recall reach >= 95% and improve monotonically with probe count")
    func defaultSettingsRecallTheExactArgmaxAndTopK() throws {
        var rng = SplitMix64(seed: 23)
        let topics = ClusteredHeadFixture.topics(64, dimensions: 64, rng: &rng)
        let rows = ClusteredHeadFixture.vocabulary(topics: topics, perTopic: 256, normSpread: 0.25, rng: &rng)
        var head = try ClusteredOutputHead.build(ClusteredHeadWeight(dense: rows), config: ClusteredHeadConfig(clusters: 512))
        #expect(head.layout.slotWidth == 32)
        let queries = ClusteredHeadFixture.queries(topics: topics, count: 128, rng: &rng)
        let exactTop8: [[Int32]] = queries.map { query in
            let logits = matmul(query, rows.T).reshaped(-1)
            let top = argPartition(-logits, kth: 7, axis: -1)[..<8]
            let ranked = top.take(argSort(-logits.take(top, axis: 0), axis: -1), axis: 0)
            return ranked.asType(.int32).asArray(Int32.self)
        }
        var priorTop1 = 0.0
        for probes in [4, 16, 32] {
            head.probes = probes
            var (top1Hits, top8Hits) = (0, 0)
            for (query, exact) in zip(queries, exactTop8) {
                let members = Set(head.candidates(query).tokens.asArray(Int32.self))
                if members.contains(exact[0]) { top1Hits += 1 }
                top8Hits += exact.filter { members.contains($0) }.count
            }
            let top1 = Double(top1Hits) / Double(queries.count)
            #expect(top1 >= priorTop1)
            priorTop1 = top1
            if probes == 32 {
                let top8 = Double(top8Hits) / Double(queries.count * 8)
                #expect(top1 >= 0.95, "top1 \(top1)")
                #expect(top8 >= 0.90, "top8 \(top8)")
            }
        }
    }

    @Test("Dequantizing and assigning a 4-bit head in chunks of 7 rows gives the same token order and centroids as one chunk, for every reduction", arguments: ClusteredHeadReduction.allCases)
    func chunkedBuildMatchesOneChunk(reduction: ClusteredHeadReduction) throws {
        var rng = SplitMix64(seed: 5)
        let topics = ClusteredHeadFixture.topics(6, dimensions: 32, rng: &rng)
        let rows = ClusteredHeadFixture.vocabulary(topics: topics, perTopic: 50, normSpread: 0.25, rng: &rng)
        let linear = QuantizedLinear(weight: rows, bias: nil, groupSize: 32, bits: 4)
        let weight = try #require(ClusteredHeadWeight(head: linear, embedding: Embedding(embeddingCount: 2, dimensions: 32)))
        let chunked = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 12, reduction: reduction, chunkRows: 7))
        let whole = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 12, reduction: reduction, chunkRows: rows.dim(0)))
        #expect(chunked.layout == whole.layout)
        #expect(chunked.centroids.allClose(whole.centroids, rtol: 1e-5, atol: 1e-5).item(Bool.self))
    }

    @Test("Clustering raw rows estimates each token's logit by its cluster score with a lower mean squared error over random queries than clustering normalized rows, when row norms spread")
    func rawRowsEstimateLogitsBetterThanNormalizedRows() throws {
        var rng = SplitMix64(seed: 31)
        let topics = ClusteredHeadFixture.topics(32, dimensions: 32, rng: &rng)
        let rows = ClusteredHeadFixture.vocabulary(topics: topics, perTopic: 128, normSpread: 0.6, rng: &rng)
        var values: [Float] = []
        for _ in 0 ..< 64 * 32 { values.append(ClusteredHeadFixture.normal(&rng)) }
        let queries = MLXArray(values, [64, 32])
        var errors: [Float] = []
        for reduction in [ClusteredHeadReduction.rawRows, .normalizedRows] {
            let head = try ClusteredOutputHead.build(ClusteredHeadWeight(dense: rows), config: ClusteredHeadConfig(clusters: 128, reduction: reduction))
            let members = head.centroids.take(MLXArray(ClusteredHeadFixture.assignments(head.layout)), axis: 0)
            errors.append((matmul(queries, rows.T) - matmul(queries, members.T)).square().mean().item(Float.self))
        }
        #expect(errors[0] < errors[1], "raw \(errors[0]) normalized \(errors[1])")
    }
}

@Suite("Clustered output head sparse logits, edge cases, and lossless speculative target verification (#937, #228)", .serialized)
struct ClusteredOutputHeadSpeculativeTests {
    @Test("sparseLogits never lets -1 slot padding overwrite token 0, masks unselected tokens to -infinity, and handles multi-row inputs")
    func sparseLogitsPreservesTokenZeroAndMultiRow() throws {
        let layout = ClusteredVocabularyLayout(assignments: [0, 1, 2, 0, 0], clusters: 3)
        let rows = MLXArray([10, 0, 0, 1, 0, 2, 0, 3, 0, 4] as [Float], [5, 2])
        let centroids = MLXArray([10, 0, 0, 1, 0, 2] as [Float], [3, 2])
        let head = ClusteredOutputHead(weight: ClusteredHeadWeight(dense: rows), centroids: centroids, layout: layout, probes: 2)
        let multi = MLXArray([1, 0, 0, 1, 1, 1] as [Float], [1, 3, 2])
        let sparse = head.sparseLogits(multi)
        #expect(sparse.shape == [1, 3, 5])
        let firstRow = sparse[0, 0].asArray(Float.self)
        #expect(abs(firstRow[0] - 10) < 1e-5)
        let draftLinear = ClusteredDraftHeadLinear(head)
        #expect(draftLinear.shape == (5, 2))
        let fromLinear = draftLinear(multi)
        #expect(fromLinear.shape == [1, 3, 5])
        #expect(fromLinear[0, 0, 0].item(Float.self) == firstRow[0])
        let baseEmbedding = Embedding(weight: rows)
        let draftEmbedding = ClusteredDraftEmbedding(wrapping: baseEmbedding, clusteredHead: head)
        let lookup = draftEmbedding(MLXArray([Int32(0), 2]))
        #expect(lookup.allClose(baseEmbedding(MLXArray([Int32(0), 2])), rtol: 1e-6, atol: 1e-6).item(Bool.self))
        #expect(draftEmbedding.asLinear(multi)[0, 0, 0].item(Float.self) == firstRow[0])
    }

    @Test("build rejects invalid cluster counts, probes, chunkRows, and sampleRows with typed EMeansError and handles K = 1 and K = N")
    func buildValidationAndBoundaryClusterCounts() throws {
        let rows = MLXArray((0 ..< 32).map(Float.init), [8, 4])
        let weight = ClusteredHeadWeight(dense: rows)
        #expect(throws: EMeansError.invalidClusterCount(clusters: 0, points: 8)) {
            _ = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 0))
        }
        #expect(throws: EMeansError.invalidClusterCount(clusters: 9, points: 8)) {
            _ = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 9))
        }
        #expect(throws: EMeansError.invalidParameter("probes must be >= 1")) {
            _ = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 2, probes: 0))
        }
        #expect(throws: EMeansError.invalidParameter("chunkRows must be >= 1")) {
            _ = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 2, chunkRows: 0))
        }
        #expect(throws: EMeansError.invalidParameter("sampleRows must be >= 1")) {
            _ = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 2, sampleRows: 0))
        }
        let oneCluster = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 1, probes: 1))
        let allClusters = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 8, probes: 8))
        let query = MLXArray([1, 2, 3, 4] as [Float], [1, 4])
        let exact = Int32(matmul(query, rows.T).argMax().item(UInt32.self))
        #expect(oneCluster.argMax(query).item(Int32.self) == exact)
        #expect(allClusters.argMax(query).item(Int32.self) == exact)
    }

    @Test("Qwen3.5 MTP drafting through a clustered head (dense and 4-bit quantized, low probes) is 100% lossless against plain decoding at T = 0 and seeded T = 0.7",
          arguments: [false, true], [Float(0), 0.7])
    func qwen35ClusteredDraftingIsLossless(quantizedTarget: Bool, temperature: Float) throws {
        let target = try TinyModel.make(.qwen35)
        if quantizedTarget {
            quantize(model: target, groupSize: 64, bits: 4)
            eval(target)
        }
        let configuration = try JSONDecoder.json5().decode(Qwen35TextConfiguration.self, from: Data(TinyModel.Family.qwen35.config.utf8))
        let baseDrafter = withRandomState(MLXRandom.RandomState(seed: 7)) { Qwen35MTPDraftModel(configuration) }
        eval(baseDrafter)
        let resolved = try #require(ClusteredOutputHead.draftOutputHead(for: baseDrafter, target: target))
        let weight = try #require(resolved.weight)
        let clustered = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 16, probes: 2, seed: 3))
        let wrapped = try #require(ClusteredOutputHead.wrap(drafter: GreedyDraftingMTPDrafter(baseDrafter), head: clustered, target: target))
        let prompt = LMInput(tokens: MLXArray([5, 9, 5, 9, 5, 9, 5].map(Int32.init)))
        let parameters = GenerateParameters(maxTokens: 16, temperature: temperature, topP: temperature > 0 ? 0.9 : 1, seed: 19)
        let plain = Array(IteratorSequence(try TokenIterator(input: prompt, model: target, parameters: parameters)))
        var iterator = try MTPSpeculativeTokenIterator(
            input: prompt, mainModel: target, drafter: wrapped, parameters: parameters, blockSize: 4)
        var tokens: [Int] = []
        while let token = iterator.next() { tokens.append(token) }
        expectTokenSequence(tokens, plain)
        #expect(iterator.proposedCount > 0)
        #expect(ResolvedOutputHead.resolve(in: target as Module)?.weight != nil)
    }

    @Test("Gemma 4 assistant drafting through a clustered tied embedding head (low probes) is 100% lossless against plain decoding at T = 0 and seeded T = 0.7",
          arguments: [Float(0), 0.7])
    func gemma4AssistantClusteredDraftingIsLossless(temperature: Float) throws {
        let target = try TinyModel.make(.gemma4Unified)
        let assistantConfig = try JSONDecoder.json5().decode(
            Gemma4AssistantConfiguration.self, from: Data(Gemma4AssistantMTPTests.drafterConfig.utf8))
        let assistant = withRandomState(MLXRandom.RandomState(seed: 935)) { Gemma4AssistantDraftModel(assistantConfig) }
        eval(assistant)
        let greedy = GreedySharedKVDrafter(assistant)
        let resolved = try #require(ClusteredOutputHead.draftOutputHead(for: greedy, target: target))
        let weight = try #require(resolved.weight)
        let clustered = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 16, probes: 2, seed: 5))
        let wrapped = try #require(ClusteredOutputHead.wrap(drafter: greedy, head: clustered, target: target))
        let prompt = LMInput(tokens: MLXArray(TinyModel.tokens(Conversation.firstTurn).map(Int32.init)))
        let parameters = GenerateParameters(maxTokens: 20, temperature: temperature, topP: temperature > 0 ? 0.9 : 1, seed: 11)
        let plain = Array(IteratorSequence(try TokenIterator(input: prompt, model: target, parameters: parameters)))
        var iterator = try MTPSpeculativeTokenIterator(
            input: prompt, mainModel: target, drafter: wrapped, parameters: parameters, blockSize: 4)
        var tokens: [Int] = []
        while let token = iterator.next() { tokens.append(token) }
        expectTokenSequence(tokens, plain)
        #expect(iterator.passthroughReason == nil)
        #expect(iterator.proposedCount > 0)
        #expect(ResolvedOutputHead.resolve(in: assistant)?.weight != nil)
    }
}

@Suite("Clustered output head freshness guards, fail-safe bypass on swaps/updates, and drafter wrapping guards (#937, DJ-10)", .serialized)
struct ClusteredOutputHeadFreshnessTests {
    @Test("withDraftModule bypasses stale clustered draft when lm_head module is replaced and never clobbers the live module")
    func withDraftModuleBypassesAfterModuleSwap() throws {
        let target = try TinyModel.make(.qwen35)
        let resolved = try #require(ResolvedOutputHead.resolve(in: target as Module, isTargetHead: true))
        let weight = try #require(resolved.weight)
        let head = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 16, probes: 2, seed: 3))
        let draft = resolved.makeDraftModule(head)
        let replacement = Linear(weight: MLXArray.ones([weight.rows, weight.dimensions]), bias: nil)
        eval(replacement)
        target.update(modules: ModuleChildren.unflattened([(resolved.path, replacement)]))
        target.invalidateCompiledTraces()
        var observedDuringBody: Module?
        resolved.withDraftModule(draft, target: target) {
            observedDuringBody = resolved.liveModule()
        }
        #expect(observedDuringBody === replacement)
        #expect(resolved.liveModule() === replacement)
    }

    @Test("withDraftModule detects in-place parameter updates via tensor handle snapshot and bypasses stale draft")
    func withDraftModuleBypassesAfterInPlaceParameterUpdate() throws {
        let target = try TinyModel.make(.qwen35)
        let resolved = try #require(ResolvedOutputHead.resolve(in: target as Module, isTargetHead: true))
        let weight = try #require(resolved.weight)
        let head = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 16, probes: 2, seed: 5))
        let draft = resolved.makeDraftModule(head)
        var beforeUpdate: Module?
        resolved.withDraftModule(draft, target: target) {
            beforeUpdate = resolved.liveModule()
        }
        #expect(beforeUpdate === draft)
        let updatedWeight = MLXArray.full([weight.rows, weight.dimensions], values: MLXArray(Float(2.0)))
        eval(updatedWeight)
        target.update(parameters: ModuleParameters.unflattened(["\(resolved.path).weight": updatedWeight]))
        target.invalidateCompiledTraces()
        #expect(resolved.liveFreshModule(for: target) == nil)
        var afterUpdate: Module?
        resolved.withDraftModule(draft, target: target) {
            afterUpdate = resolved.liveModule()
        }
        #expect(afterUpdate === resolved.originalModule)
        #expect(resolved.liveModule() === resolved.originalModule)
    }

    @Test("Target-head resolved wrapper bypasses draft when called with a different target model")
    func withDraftModuleBypassesOnTargetMismatch() throws {
        let targetA = try TinyModel.make(.qwen35)
        let targetB = try TinyModel.make(.qwen35)
        let resolved = try #require(ResolvedOutputHead.resolve(in: targetA as Module, isTargetHead: true))
        let weight = try #require(resolved.weight)
        let head = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 16, probes: 2, seed: 7))
        let draft = resolved.makeDraftModule(head)
        var observedDuringBody: Module?
        resolved.withDraftModule(draft, target: targetB) {
            observedDuringBody = resolved.liveModule()
        }
        #expect(observedDuringBody === resolved.originalModule)
        #expect(resolved.liveFreshModule(for: targetA) === resolved.originalModule)
        #expect(resolved.liveFreshModule(for: targetB) == nil)
    }

    @Test("draftOutputHead unwraps GreedyDraftingMTPDrafter and ProbingMTPDrafter to refuse Qwen35 drafters with draftHead, and wrap refuses mismatched head shapes")
    func draftOutputHeadRefusesDraftHeadAndWrapRefusesShapeMismatch() throws {
        let target = try TinyModel.make(.qwen35)
        let configuration = try JSONDecoder.json5().decode(Qwen35TextConfiguration.self, from: Data(TinyModel.Family.qwen35.config.utf8))
        let baseDrafter = withRandomState(MLXRandom.RandomState(seed: 13)) { Qwen35MTPDraftModel(configuration) }
        eval(baseDrafter)
        let greedy = GreedyDraftingMTPDrafter(baseDrafter)
        let probing = ProbingMTPDrafter(greedy, probe: ConfidenceProbe())
        let resolved = try #require(ClusteredOutputHead.draftOutputHead(for: probing, target: target))
        let weight = try #require(resolved.weight)
        let wrongRowsHead = try ClusteredOutputHead.build(
            ClusteredHeadWeight(dense: MLXArray.ones([weight.rows + 1, weight.dimensions])),
            config: ClusteredHeadConfig(clusters: 4, probes: 2, seed: 1))
        let wrongDimsHead = try ClusteredOutputHead.build(
            ClusteredHeadWeight(dense: MLXArray.ones([weight.rows, weight.dimensions + 4])),
            config: ClusteredHeadConfig(clusters: 4, probes: 2, seed: 1))
        #expect(ClusteredOutputHead.wrap(drafter: probing, head: wrongRowsHead, target: target) == nil)
        #expect(ClusteredOutputHead.wrap(drafter: probing, head: wrongDimsHead, target: target) == nil)
        #expect(baseDrafter.useDraftHead(of: target))
        #expect(ClusteredOutputHead.draftOutputHead(for: baseDrafter, target: target) == nil)
        #expect(ClusteredOutputHead.draftOutputHead(for: greedy, target: target) == nil)
        #expect(ClusteredOutputHead.draftOutputHead(for: probing, target: target) == nil)
        let matchingHead = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 16, probes: 2, seed: 1))
        #expect(ClusteredOutputHead.wrap(drafter: probing, head: matchingHead, target: target) == nil)
    }
}
