import Foundation

public struct LeJEPAEvalPassage: Sendable, Codable, Equatable {
    public let id: String
    public let topic: String
    public let text: String

    public init(id: String, topic: String, text: String) {
        self.id = id
        self.topic = topic
        self.text = text
    }
}

public struct LeJEPAEvalQuery: Sendable, Codable, Equatable {
    public let id: String
    public let text: String
    public let relevance: [String: Int]

    public var relevantIds: [String] {
        relevance.filter { $0.value > 0 }.keys.sorted()
    }

    public init(id: String, text: String, relevance: [String: Int]) {
        self.id = id
        self.text = text
        self.relevance = relevance
    }

    public init(id: String, text: String, relevantIds: [String]) {
        var scores: [String: Int] = [:]
        scores.reserveCapacity(relevantIds.count)
        for docId in relevantIds { scores[docId] = 1 }
        self.init(id: id, text: text, relevance: scores)
    }
}

public struct LeJEPAEvalCorpus: Sendable, Codable, Equatable {
    public let passages: [LeJEPAEvalPassage]
    public let queries: [LeJEPAEvalQuery]
    public let trainingScenes: [[String]]

    public init(passages: [LeJEPAEvalPassage], queries: [LeJEPAEvalQuery], trainingScenes: [[String]]) {
        self.passages = passages
        self.queries = queries
        self.trainingScenes = trainingScenes
    }

    public func qrels() -> [String: [String: Int]] {
        var result: [String: [String: Int]] = [:]
        result.reserveCapacity(queries.count)
        for query in queries {
            result[query.id] = query.relevance
        }
        return result
    }

    public static func defaultCorpus() -> LeJEPAEvalCorpus {
        let templates = defaultTopics()
        var passages: [LeJEPAEvalPassage] = []
        var queries: [LeJEPAEvalQuery] = []
        var scenes: [[String]] = []
        for (topicIdx, topic) in templates.enumerated() {
            var topicDocIds: [String] = []
            for (varIdx, text) in topic.passages.enumerated() {
                let docId = "t\(topicIdx)_d\(varIdx)"
                topicDocIds.append(docId)
                passages.append(LeJEPAEvalPassage(id: docId, topic: topic.name, text: text))
            }
            for (qIdx, queryText) in topic.queries.enumerated() {
                queries.append(LeJEPAEvalQuery(id: "t\(topicIdx)_q\(qIdx)", text: queryText, relevantIds: topicDocIds))
            }
            scenes.append(contentsOf: topic.scenes)
        }
        return LeJEPAEvalCorpus(passages: passages, queries: queries, trainingScenes: scenes)
    }

    private struct TopicSeed {
        let name: String
        let passages: [String]
        let queries: [String]
        let scenes: [[String]]
    }

    private static func defaultTopics() -> [TopicSeed] {
        let specs: [(String, String, String, String, String)] = [
            ("quantization", "affine group quantization", "per-group scale and zero-point packing", "4-bit weight compression reduces memory bandwidth", "dequantization restores float activations during GEMV"),
            ("kv_cache", "key-value cache compression", "residual centroid codebooks per attention head", "low-bit KV caching extends context length on Apple Silicon", "zoned caches keep sink and recent tokens in half precision"),
            ("isotropy", "embedding isotropy regularization", "Epps-Pulley characteristic function test along random slices", "SIGReg pushes learned representations toward an isotropic Gaussian", "higher effective rank prevents dimensional collapse in encoders"),
            ("clustering", "scaling-law e-means clustering", "exponential moving average mini-batch centroid updates", "dead-cluster revival splits high-usage donors along alternating hyperplanes", "inverted file indices balance posting lists for faster approximate search"),
            ("speculative", "speculative decoding verification", "draft tokens verified in one parallel target forward pass", "optimal transport acceptance preserves exact target token distribution", "multi-token prediction heads generate draft continuations without an external model"),
            ("attention", "rotary position embeddings", "complex plane rotation encodes relative token offsets", "grouped query attention shares key and value heads across query groups", "flash attention tiles softmax accumulation inside on-chip SRAM"),
            ("lora", "low-rank adapter fine-tuning", "frozen base weights augmented by low-rank A and B matrices", "adapting top transformer layers limits representation drift on small datasets", "adapter weights save separately in safetensors without mutating base shards"),
            ("retrieval", "dense semantic retrieval", "bi-encoder cosine similarity ranks candidate passages for each query", "normalized discounted cumulative gain weights top-ranked relevant documents", "recall at ten measures the fraction of relevant passages retrieved early"),
            ("metal_gpu", "Apple Silicon Metal compute", "unified memory avoids host-to-device copies between CPU and GPU", "SIMD group matrix multiply accelerates quantized matvec kernels", "command buffer batching amortizes kernel dispatch latency across layers"),
            ("optimizers", "spectral and adaptive optimizers", "AdamW decouples weight decay from second-moment gradient scaling", "Muon orthogonalizes matrix updates via Newton-Schulz iterations", "gradient norm clipping prevents exploding updates on sharp loss surfaces"),
            ("moe", "mixture of experts routing", "top-k gating selects a sparse subset of expert feed-forward networks", "load balancing auxiliary loss avoids expert collapse during training", "expert streaming keeps cold experts on disk until selected by the router"),
            ("audio", "neural speech recognition", "mel spectrogram filterbanks transform raw waveforms into acoustic frames", "conformer encoders combine depthwise convolutions with multi-head self-attention", "CTC and autoregressive decoders align acoustic frames to subword transcripts"),
            ("vision", "vision transformer embeddings", "image patches are linearly projected with learned positional encodings", "contrastive language-image pretraining aligns visual and textual spaces", "multi-crop self-distillation enforces view invariance across global and local crops"),
            ("caching", "semantic response caching", "incoming prompt embeddings probe cached tenant responses above a similarity threshold", "coarse inverted file routing narrows candidate entries before cosine scoring", "LRU eviction and TTL expiry bound per-tenant cache memory usage"),
            ("compilers", "Swift 6 strict concurrency", "actor isolation protects mutable state across asynchronous suspension points", "value-core reducers separate pure state transitions from side-effecting shells", "task cancellation shields guarantee deterministic cleanup of wired memory"),
            ("biology", "protein structure folding", "amino acid sequences fold into alpha helices and beta sheets", "attention over multiple sequence alignments captures evolutionary residue covariation", "predicted local distance difference tests score per-residue confidence"),
        ]
        return specs.map { name, concept, mechA, mechB, mechC in
            let docs = [
                "\(concept.capitalized) relies on \(mechA) to achieve strong efficiency.",
                "In modern systems, \(mechB) while maintaining numerical stability.",
                "Engineers pair \(concept) with \(mechC) for predictable latency.",
                "Benchmarks show that \(mechA) improves throughput whenever \(mechB).",
                "Careful tuning of \(concept) ensures \(mechC) without accuracy degradation.",
                "Ablation studies confirm \(mechA) and \(mechC) reinforce \(concept).",
                "Production deployments use \(concept) because \(mechB).",
                "Combining \(mechA) with \(mechB) yields robust behavior for \(name).",
            ]
            let qs = [
                "How does \(concept) use \(mechA)?",
                "Why is \(mechB) paired with \(mechC)?",
            ]
            let scenePairs = [
                [docs[0], docs[1], docs[2]],
                [docs[3], docs[4], docs[5]],
                [docs[6], docs[7], docs[0]],
                [qs[0], docs[0], docs[3]],
            ]
            return TopicSeed(name: name, passages: docs, queries: qs, scenes: scenePairs)
        }
    }
}

public struct QuantizerTrainerStats: Sendable, Codable, Equatable {
    public var mse: Double
    public var elapsedMS: Double
    public var deadClusters: Int
    public var revivals: Int

    public init(mse: Double, elapsedMS: Double, deadClusters: Int, revivals: Int = 0) {
        self.mse = mse
        self.elapsedMS = elapsedMS
        self.deadClusters = deadClusters
        self.revivals = revivals
    }
}

public struct LeJEPAQuantizerComparisonRow: Sendable, Codable, Equatable {
    public var clusters: Int
    public var eMeans: QuantizerTrainerStats
    public var lloyd: QuantizerTrainerStats
    public var indexStats: InvertedFileStatistics
    public var ivfRecallByProbe: [Int: Double]

    public init(
        clusters: Int,
        eMeans: QuantizerTrainerStats,
        lloyd: QuantizerTrainerStats,
        indexStats: InvertedFileStatistics,
        ivfRecallByProbe: [Int: Double]
    ) {
        self.clusters = clusters
        self.eMeans = eMeans
        self.lloyd = lloyd
        self.indexStats = indexStats
        self.ivfRecallByProbe = ivfRecallByProbe
    }
}

public struct LeJEPASemanticCacheRow: Sendable, Codable, Equatable {
    public var nprobe: Int
    public var bruteForceHits: Int
    public var coarseHits: Int
    public var hitAgreement: Double
    public var bruteForceMS: Double
    public var coarseMS: Double

    public init(
        nprobe: Int,
        bruteForceHits: Int,
        coarseHits: Int,
        hitAgreement: Double,
        bruteForceMS: Double,
        coarseMS: Double
    ) {
        self.nprobe = nprobe
        self.bruteForceHits = bruteForceHits
        self.coarseHits = coarseHits
        self.hitAgreement = hitAgreement
        self.bruteForceMS = bruteForceMS
        self.coarseMS = coarseMS
    }
}

public struct LeJEPAVariantMetrics: Sendable, Codable, Equatable {
    public var variant: String
    public var recallAt10: Double
    public var ndcgAt10: Double
    public var effectiveRank: Double
    public var eppsPulley: Double
    public var quantizerRows: [LeJEPAQuantizerComparisonRow]
    public var semanticCache: LeJEPASemanticCacheRow? = nil

    public init(
        variant: String,
        recallAt10: Double,
        ndcgAt10: Double,
        effectiveRank: Double,
        eppsPulley: Double,
        quantizerRows: [LeJEPAQuantizerComparisonRow]
    ) {
        self.variant = variant
        self.recallAt10 = recallAt10
        self.ndcgAt10 = ndcgAt10
        self.effectiveRank = effectiveRank
        self.eppsPulley = eppsPulley
        self.quantizerRows = quantizerRows
    }
}

public struct LeJEPAEvalReport: Sendable, Codable, Equatable {
    public var model: String
    public var corpusPassages: Int
    public var queryCount: Int
    public var trainReport: LeJEPATrainReport
    public var base: LeJEPAVariantMetrics
    public var tuned: LeJEPAVariantMetrics
    public var meanBaseTunedCosine: Double = 0

    public init(
        model: String,
        corpusPassages: Int,
        queryCount: Int,
        trainReport: LeJEPATrainReport,
        base: LeJEPAVariantMetrics,
        tuned: LeJEPAVariantMetrics
    ) {
        self.model = model
        self.corpusPassages = corpusPassages
        self.queryCount = queryCount
        self.trainReport = trainReport
        self.base = base
        self.tuned = tuned
    }

    public func markdownSummary() -> String {
        var lines: [String] = []
        lines.append("## LeJEPA + e-means Evaluation (\(model))")
        lines.append("Corpus: \(corpusPassages) passages, \(queryCount) queries | mean base-tuned cosine: \(Self.fmt(meanBaseTunedCosine, 4))")
        let guardStatus = (trainReport.rankCollapseGuardTriggered == true) ? "TRIGGERED" : "OK (never fired)"
        lines.append("Training loss: \(Self.fmt(Double(trainReport.losses.first ?? .nan), 4)) -> \(Self.fmt(Double(trainReport.losses.last ?? .nan), 4)) | rank-collapse guard: \(guardStatus)")
        lines.append("")
        lines.append("| Metric | Base | LeJEPA-Tuned |")
        lines.append("|---|---|---|")
        lines.append("| recall@10 | \(Self.fmt(base.recallAt10, 4)) | \(Self.fmt(tuned.recallAt10, 4)) |")
        lines.append("| nDCG@10 | \(Self.fmt(base.ndcgAt10, 4)) | \(Self.fmt(tuned.ndcgAt10, 4)) |")
        lines.append("| Effective Rank | \(Self.fmt(base.effectiveRank, 2)) | \(Self.fmt(tuned.effectiveRank, 2)) |")
        lines.append("| Epps-Pulley (lower = more isotropic) | \(Self.fmt(base.eppsPulley, 4)) | \(Self.fmt(tuned.eppsPulley, 4)) |")
        lines.append("")
        lines.append("| Variant | K | e-means MSE | Lloyd-25 MSE | e-means ms | Lloyd ms | Dead (EM/LL) | Gini | Max/Mean | IVF R@10 (1/4) |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---:|---:|---|")
        for metrics in [base, tuned] {
            for row in metrics.quantizerRows {
                let r1 = Self.fmt(row.ivfRecallByProbe[1] ?? .nan, 3)
                let r4 = Self.fmt(row.ivfRecallByProbe[4] ?? .nan, 3)
                lines.append(
                    "| \(metrics.variant) | \(row.clusters) | \(Self.fmt(row.eMeans.mse, 5)) | \(Self.fmt(row.lloyd.mse, 5)) | " +
                    "\(Self.fmt(row.eMeans.elapsedMS, 2)) | \(Self.fmt(row.lloyd.elapsedMS, 2)) | \(row.eMeans.deadClusters)/\(row.lloyd.deadClusters) | " +
                    "\(Self.fmt(row.indexStats.listGini, 3)) | \(Self.fmt(row.indexStats.maxToMeanListSize, 2)) | \(r1)/\(r4) |"
                )
            }
        }
        return lines.joined(separator: "\n")
    }

    private static func fmt(_ value: Double, _ digits: Int) -> String {
        String(format: "%.\(digits)f", value)
    }
}

public enum LeJEPAEvalCore {
    public static func evaluateRankCollapseGuard(
        projectedBefore: Int?,
        projectedAfter: Int?,
        effectiveBefore: Double?,
        effectiveAfter: Double?
    ) -> Bool {
        projectedCollapsed(before: projectedBefore, after: projectedAfter)
            || effectiveCollapsed(before: effectiveBefore, after: effectiveAfter)
    }

    private static func projectedCollapsed(before: Int?, after: Int?) -> Bool {
        guard let after else { return before != nil }
        if after <= 1 { return true }
        if let before, before > 2, after * 2 < before { return true }
        return false
    }

    private static func effectiveCollapsed(before: Double?, after: Double?) -> Bool {
        guard let after else { return before != nil }
        if !after.isFinite || after <= 1.0 { return true }
        if let before, before.isFinite, before > 2.0, after < before * 0.5 { return true }
        return false
    }
}
