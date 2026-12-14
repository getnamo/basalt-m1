import BasaltCore
import Foundation
import MLX

public struct LeJEPAEvalRequest: Sendable, Equatable {
    public var iterations: Int = 24
    public var rank: Int = 8
    public var loraTopLayers: Int? = 4
    public var batchSize: Int = 16
    public var maxSeqLen: Int = 64
    public var learningRate: Float = 1e-4
    public var servedSigReg: Float = 0.05
    public var listCounts: [Int] = [8, 16]
    public var nprobes: [Int] = [1, 4]
    public var lloydEpochs: Int = 25
    public var beirDirectory: String? = nil
    public var outputAdapterDirectory: String? = nil
    public var seed: UInt64 = 0

    public init() {}
}

public enum LeJEPAEvalHarness {
    public static func evaluate(
        modelDirectory: URL,
        modelName: String,
        request: LeJEPAEvalRequest = .init()
    ) async throws -> LeJEPAEvalReport {
        try validateRequest(request, modelDirectory: modelDirectory)
        let corpus = try loadCorpus(beirDirectory: request.beirDirectory)
        let tempRoot = FileManager.default.temporaryDirectory
            .appending(component: "basalt-jepa-eval-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let datasetURL = tempRoot.appending(component: "views.jsonl")
        try BEIRData.jsonLines(corpus.trainingScenes).write(to: datasetURL, atomically: true, encoding: .utf8)
        let adapterDir = request.outputAdapterDirectory.map {
            URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath)
        } ?? tempRoot.appending(component: "adapter")

        let baseVectors = try await embedCorpus(corpus, modelDirectory: modelDirectory, modelName: modelName, adapterDirectory: nil)
        let baseMetrics = try evaluateVariant(
            variant: "base", corpus: corpus,
            passageVectors: baseVectors.passages, queryVectors: baseVectors.queries, request: request)

        let trainReport = try await runTraining(
            modelDirectory: modelDirectory, datasetPath: datasetURL.path,
            adapterPath: adapterDir.path, request: request)

        let tunedVectors = try await embedCorpus(corpus, modelDirectory: modelDirectory, modelName: modelName, adapterDirectory: adapterDir)
        let tunedMetrics = try evaluateVariant(
            variant: "jepa", corpus: corpus,
            passageVectors: tunedVectors.passages, queryVectors: tunedVectors.queries, request: request)

        var report = LeJEPAEvalReport(
            model: modelName,
            corpusPassages: corpus.passages.count,
            queryCount: corpus.queries.count,
            trainReport: trainReport,
            base: baseMetrics,
            tuned: tunedMetrics)
        report.meanBaseTunedCosine = meanCosine(baseVectors.passages, tunedVectors.passages)
        return report
    }
}

extension LeJEPAEvalHarness {
    static let maxBEIRTextChars = 400

    static func makeTrainRequest(
        datasetPath: String,
        adapterPath: String,
        request: LeJEPAEvalRequest
    ) -> LeJEPATrainRequest {
        var trainReq = LeJEPATrainRequest(datasetPath: datasetPath, iterations: request.iterations)
        trainReq.output = adapterPath
        trainReq.rank = request.rank
        trainReq.loraTopLayers = request.loraTopLayers
        trainReq.batchSize = request.batchSize
        trainReq.maxSeqLen = request.maxSeqLen
        trainReq.learningRate = request.learningRate
        trainReq.servedSigReg = request.servedSigReg
        return trainReq
    }

    static func validateRequest(_ request: LeJEPAEvalRequest, modelDirectory: URL) throws {
        guard !request.listCounts.isEmpty, request.listCounts.allSatisfy({ $0 >= 1 }) else {
            throw BasaltError.invalidRequestStructure(details: "eval-jepa: listCounts must contain at least one positive integer")
        }
        guard request.lloydEpochs >= 1 else {
            throw BasaltError.invalidRequestStructure(details: "eval-jepa: lloydEpochs must be >= 1")
        }
        try MLXInferenceEngine.validate(makeTrainRequest(datasetPath: "-", adapterPath: "-", request: request))
        if let output = request.outputAdapterDirectory {
            _ = try MLXInferenceEngine.resolveEmbedderAdapterDirectory(
                output: output, modelDirectory: modelDirectory.resolvingSymlinksInPath())
        }
    }

    static func loadCorpus(beirDirectory: String?) throws -> LeJEPAEvalCorpus {
        guard let beirDirectory else { return LeJEPAEvalCorpus.defaultCorpus() }
        let root = URL(fileURLWithPath: (beirDirectory as NSString).expandingTildeInPath)
        let corpusText = try String(contentsOf: root.appending(path: "corpus.jsonl"), encoding: .utf8)
        let queriesText = try String(contentsOf: root.appending(path: "queries.jsonl"), encoding: .utf8)
        let trainQrelsText = try String(contentsOf: root.appending(path: "qrels/train.tsv"), encoding: .utf8)
        let testQrelsURL = root.appending(path: "qrels/test.tsv")
        let evalQrelsText = (try? String(contentsOf: testQrelsURL, encoding: .utf8)) ?? trainQrelsText
        let corpusMap = BEIRData.texts(jsonl: corpusText)
        let queryMap = BEIRData.texts(jsonl: queriesText)
        let trainQrels = BEIRData.qrels(tsv: trainQrelsText)
        let evalQrels = BEIRData.qrels(tsv: evalQrelsText)
        let passages = corpusMap.keys.sorted().map { id in
            LeJEPAEvalPassage(id: id, topic: "beir", text: String(corpusMap[id, default: ""].prefix(maxBEIRTextChars)))
        }
        let queries = evalQrels.keys.sorted().compactMap { qid -> LeJEPAEvalQuery? in
            guard let text = queryMap[qid], !text.isEmpty else { return nil }
            let relevance = evalQrels[qid, default: [:]].filter { $0.value > 0 && corpusMap[$0.key] != nil }
            return relevance.isEmpty ? nil : LeJEPAEvalQuery(
                id: qid,
                text: String(text.prefix(maxBEIRTextChars)),
                relevance: relevance)
        }
        let scenes = BEIRData.viewPairs(queries: queryMap, corpus: corpusMap, qrels: trainQrels)
        guard !passages.isEmpty, !queries.isEmpty, !scenes.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "eval-jepa: BEIR directory \(beirDirectory) has empty corpus, queries, or train qrels")
        }
        return LeJEPAEvalCorpus(passages: passages, queries: queries, trainingScenes: scenes)
    }

    private static func runTraining(
        modelDirectory: URL,
        datasetPath: String,
        adapterPath: String,
        request: LeJEPAEvalRequest
    ) async throws -> LeJEPATrainReport {
        let trainReq = makeTrainRequest(datasetPath: datasetPath, adapterPath: adapterPath, request: request)
        if MLXInferenceEngine.isEmbedderOnlyModel(at: modelDirectory) {
            return try await MLXInferenceEngine.trainEmbedderJEPA(trainReq, modelDirectory: modelDirectory)
        }
        let engine = MLXInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        defer { await orchestrator.shutdown() }
        try await orchestrator.loadModel(path: modelDirectory.path)
        return try await engine.trainJEPA(trainReq)
    }

    private static func embedCorpus(
        _ corpus: LeJEPAEvalCorpus,
        modelDirectory: URL,
        modelName: String,
        adapterDirectory: URL?
    ) async throws -> (passages: [[Float]], queries: [[Float]]) {
        let service = try await EmbeddingService(
            embeddingModel: (id: modelName, directory: modelDirectory),
            rerankModel: nil,
            embeddingAdapter: adapterDirectory)
        let allTexts = corpus.passages.map(\.text) + corpus.queries.map(\.text)
        var vectors: [[Float]] = []
        vectors.reserveCapacity(allTexts.count)
        for start in stride(from: 0, to: allTexts.count, by: 64) {
            let end = min(allTexts.count, start + 64)
            let batch = allTexts[start ..< end].map(EmbeddingInput.text)
            vectors.append(contentsOf: try await service.embed(batch, dimensions: nil, yieldingTo: nil).vectors)
        }
        let pCount = corpus.passages.count
        return (Array(vectors.prefix(pCount)), Array(vectors.dropFirst(pCount)))
    }
}

private extension LeJEPAEvalHarness {
    static func evaluateVariant(
        variant: String,
        corpus: LeJEPAEvalCorpus,
        passageVectors: [[Float]],
        queryVectors: [[Float]],
        request: LeJEPAEvalRequest
    ) throws -> LeJEPAVariantMetrics {
        let dim = passageVectors[0].count
        let passageMatrix = MLXArray(passageVectors.flatMap { $0 }, [passageVectors.count, dim])
        let queryMatrix = MLXArray(queryVectors.flatMap { $0 }, [queryVectors.count, dim])
        eval(passageMatrix, queryMatrix)

        let isotropy = try EmbeddingIsotropy.measure(passageMatrix, sliceCount: 512, seed: 42)
        let retrieval = scoreRetrieval(corpus: corpus, passageMatrix: passageMatrix, queryMatrix: queryMatrix)
        let qRows = try evaluateQuantizers(
            passageMatrix: passageMatrix, queryVectors: queryVectors,
            listCounts: request.listCounts, nprobes: request.nprobes,
            lloydEpochs: request.lloydEpochs, seed: request.seed)
        var metrics = LeJEPAVariantMetrics(
            variant: variant,
            recallAt10: retrieval.recallAt10,
            ndcgAt10: retrieval.ndcgAt10,
            effectiveRank: isotropy.effectiveRank,
            eppsPulley: isotropy.eppsPulley,
            quantizerRows: qRows)
        if let firstK = request.listCounts.first, firstK < passageVectors.count {
            metrics.semanticCache = try evaluateSemanticCache(
                passages: corpus.passages, passageVectors: passageVectors,
                queryVectors: queryVectors, clusters: firstK, seed: request.seed)
        }
        return metrics
    }

    static func scoreRetrieval(
        corpus: LeJEPAEvalCorpus,
        passageMatrix: MLXArray,
        queryMatrix: MLXArray
    ) -> (recallAt10: Double, ndcgAt10: Double) {
        let topK = min(10, corpus.passages.count)
        let order = MLX.argSort(-MLX.matmul(queryMatrix, passageMatrix.transposed()), axis: -1)[0..., ..<topK]
        eval(order)
        let flat = order.asArray(Int32.self)
        let qrels = corpus.qrels()
        var recallSum = 0.0
        var ndcgSum = 0.0
        for (qIdx, query) in corpus.queries.enumerated() {
            let rankedIds = (0 ..< topK).map { corpus.passages[Int(flat[qIdx * topK + $0])].id }
            let rel = qrels[query.id, default: [:]]
            recallSum += RetrievalMetrics.recall(ranked: rankedIds, relevance: rel, k: topK)
            ndcgSum += RetrievalMetrics.ndcg(ranked: rankedIds, relevance: rel, k: topK)
        }
        let denom = Double(max(1, corpus.queries.count))
        return (recallSum / denom, ndcgSum / denom)
    }

    static func evaluateQuantizers(
        passageMatrix: MLXArray,
        queryVectors: [[Float]],
        listCounts: [Int],
        nprobes: [Int],
        lloydEpochs: Int,
        seed: UInt64
    ) throws -> [LeJEPAQuantizerComparisonRow] {
        let flatQueries = queryVectors.flatMap { $0 }
        var rows: [LeJEPAQuantizerComparisonRow] = []
        var exactTruth: [[Int]] = []
        for k in listCounts where k >= 1 && k <= passageMatrix.dim(0) {
            let comparison = try EMeans.compareWithLloyd(
                passageMatrix, clusters: k, eMeansEpochs: 2.5, lloydEpochs: lloydEpochs, seed: seed)
            let index = try EMeans.invertedFile(passageMatrix, config: EMeansConfig(clusters: k, epochs: 2.5, seed: seed))
            if exactTruth.isEmpty {
                exactTruth = index.exactNeighbors(queries: flatQueries, k: min(10, passageMatrix.dim(0)))
            }
            var probeRecall: [Int: Double] = [:]
            for probe in nprobes where probe <= k {
                probeRecall[probe] = index.recall(queries: flatQueries, truth: exactTruth, nprobe: probe)
            }
            rows.append(LeJEPAQuantizerComparisonRow(
                clusters: k,
                eMeans: comparison.eMeans,
                lloyd: comparison.lloyd,
                indexStats: index.statistics,
                ivfRecallByProbe: probeRecall))
        }
        return rows
    }

    static func evaluateSemanticCache(
        passages: [LeJEPAEvalPassage],
        passageVectors: [[Float]],
        queryVectors: [[Float]],
        clusters: Int,
        seed: UInt64
    ) throws -> LeJEPASemanticCacheRow {
        let nprobe = min(clusters, 4)
        var brute = SemanticCacheStore(config: SemanticCacheConfig(minSimilarity: 0.5, maxEntriesPerTenant: passages.count + 16))
        var coarse = SemanticCacheStore(config: SemanticCacheConfig(minSimilarity: 0.5, maxEntriesPerTenant: passages.count + 16, coarseIndexNprobe: nprobe))
        for (idx, passage) in passages.enumerated() {
            brute.store(key: passage.id, tenantId: "eval", embedding: passageVectors[idx], response: passage.text, now: 0)
            coarse.store(key: passage.id, tenantId: "eval", embedding: passageVectors[idx], response: passage.text, now: 0)
        }
        let snapshot = coarse.entriesSnapshot(forTenant: "eval")
        let dim = passageVectors[0].count
        let matrix = MLXArray(passageVectors.flatMap { $0 }, [passageVectors.count, dim])
        let index = try EMeans.invertedFile(matrix, config: EMeansConfig(clusters: clusters, epochs: 2.5, seed: seed))
        coarse.setCoarseIndex(index, forTenant: "eval", expectedGeneration: snapshot.generation)

        var bruteKeys: [String?] = []
        let bStart = ContinuousClock.now
        for q in queryVectors {
            bruteKeys.append(brute.lookup(tenantId: "eval", embedding: q, now: 1)?.key)
        }
        let bMS = (ContinuousClock.now - bStart) / .milliseconds(1)

        var coarseKeys: [String?] = []
        let cStart = ContinuousClock.now
        for q in queryVectors {
            coarseKeys.append(coarse.lookup(tenantId: "eval", embedding: q, now: 1)?.key)
        }
        let cMS = (ContinuousClock.now - cStart) / .milliseconds(1)

        let agreed = zip(bruteKeys, coarseKeys).count { $0 == $1 }
        return LeJEPASemanticCacheRow(
            nprobe: nprobe,
            bruteForceHits: bruteKeys.compactMap { $0 }.count,
            coarseHits: coarseKeys.compactMap { $0 }.count,
            hitAgreement: Double(agreed) / Double(max(1, queryVectors.count)),
            bruteForceMS: bMS,
            coarseMS: cMS)
    }

    static func meanCosine(_ lhs: [[Float]], _ rhs: [[Float]]) -> Double {
        let total = zip(lhs, rhs).reduce(0.0) { acc, pair in
            acc + zip(pair.0, pair.1).reduce(0.0) { $0 + Double($1.0 * $1.1) }
        }
        return total / Double(max(1, min(lhs.count, rhs.count)))
    }
}
