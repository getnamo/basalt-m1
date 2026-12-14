import Foundation

public struct CensusFailureSignals: Sendable, Codable, Equatable {
    public let loopingCutRate: Double
    public let nonLoopCutRate: Double
    public let wrongFinishedRate: Double
    public let dominantFailureMode: String?

    public init(
        loopingCutRate: Double,
        nonLoopCutRate: Double,
        wrongFinishedRate: Double,
        dominantFailureMode: String? = nil
    ) {
        self.loopingCutRate = loopingCutRate
        self.nonLoopCutRate = nonLoopCutRate
        self.wrongFinishedRate = wrongFinishedRate
        self.dominantFailureMode = dominantFailureMode
    }
}

public struct OutlierPeakSummary: Sendable, Codable, Equatable {
    public let layerIndex: Int
    public let tensorName: String
    public let maxAbsOverP50Ratio: Double
    public let crestFactor: Double
    public let excessKurtosis: Double

    public init(
        layerIndex: Int,
        tensorName: String,
        maxAbsOverP50Ratio: Double,
        crestFactor: Double = 0,
        excessKurtosis: Double = 0
    ) {
        self.layerIndex = layerIndex
        self.tensorName = tensorName
        self.maxAbsOverP50Ratio = maxAbsOverP50Ratio
        self.crestFactor = crestFactor
        self.excessKurtosis = excessKurtosis
    }

    public init(from metric: LayerOutlierMetrics, tensorName: String, maxAbsOverP50Ratio: Double) {
        self.layerIndex = metric.layerIndex
        self.tensorName = tensorName
        self.maxAbsOverP50Ratio = maxAbsOverP50Ratio
        self.crestFactor = metric.crestFactor
        self.excessKurtosis = metric.excessKurtosis
    }
}

public struct CosinePeriodicityPeak: Sendable, Codable, Equatable {
    public let layerIndex: Int
    public let lag: Int
    public let cosineSimilarity: Double

    public init(layerIndex: Int, lag: Int, cosineSimilarity: Double) {
        self.layerIndex = layerIndex
        self.lag = lag
        self.cosineSimilarity = cosineSimilarity
    }
}

public struct FailureDiagnosisHint: Sendable, Codable, Equatable {
    public let priority: Int
    public let layerIndex: Int?
    public let targetPath: String
    public let recommendedOp: String
    public let reason: String
    public let blastRadiusWarning: String?

    public init(
        priority: Int,
        layerIndex: Int?,
        targetPath: String,
        recommendedOp: String,
        reason: String,
        blastRadiusWarning: String? = nil
    ) {
        self.priority = priority
        self.layerIndex = layerIndex
        self.targetPath = targetPath
        self.recommendedOp = recommendedOp
        self.reason = reason
        self.blastRadiusWarning = blastRadiusWarning
    }
}

public struct FailureDiagnosisSummary: Sendable, Codable, Equatable {
    public let census: CensusFailureSignals
    public let hints: [FailureDiagnosisHint]
    public let summaryLine: String

    public init(census: CensusFailureSignals, hints: [FailureDiagnosisHint], summaryLine: String) {
        self.census = census
        self.hints = hints
        self.summaryLine = summaryLine
    }

    public static func diagnose(
        census: CensusFailureSignals,
        anatomy: ModelAnatomy? = nil,
        gemma4Topology: Gemma4EditTopology? = nil,
        outliers: [OutlierPeakSummary] = [],
        periodicityPeaks: [CosinePeriodicityPeak] = []
    ) -> FailureDiagnosisSummary {
        var hints: [FailureDiagnosisHint] = []
        appendPeriodicityHints(periodicityPeaks, topology: gemma4Topology, into: &hints)
        appendOutlierHints(outliers, topology: gemma4Topology, into: &hints)
        appendCensusRoutingHints(census, anatomy: anatomy, topology: gemma4Topology, into: &hints)
        if census.wrongFinishedRate >= 0.25 {
            let layerIdx = candidateDenseLayer(anatomy: anatomy)
            let path = layerIdx.map { "model.layers.\($0).mlp.down_proj" } ?? "model.layers.0.mlp.down_proj"
            hints.append(
                FailureDiagnosisHint(
                    priority: 3,
                    layerIndex: layerIdx,
                    targetPath: path,
                    recommendedOp: "registerSVD+rank1",
                    reason: String(format: "wrongFinishedRate=%.2f without dominant cut/loop; run contrast + rank1 rather than blind clip", census.wrongFinishedRate),
                    blastRadiusWarning: gemma4Topology?.blastRadiusWarning(for: path)
                )
            )
        }
        let ordered = Array(hints.sorted { ($0.priority, $0.layerIndex ?? Int.max) < ($1.priority, $1.layerIndex ?? Int.max) }.prefix(8))
        let summaryLine = formatSummary(census: census, hints: ordered)
        return FailureDiagnosisSummary(census: census, hints: ordered, summaryLine: summaryLine)
    }

    private static func appendPeriodicityHints(
        _ peaks: [CosinePeriodicityPeak],
        topology: Gemma4EditTopology?,
        into hints: inout [FailureDiagnosisHint]
    ) {
        for peak in peaks where peak.lag >= 2 && peak.cosineSimilarity >= 0.85 {
            let path = "model.layers.\(peak.layerIndex).self_attn.o_proj"
            hints.append(
                FailureDiagnosisHint(
                    priority: 1,
                    layerIndex: peak.layerIndex,
                    targetPath: path,
                    recommendedOp: "registerSVD+rank1Damp",
                    reason: String(format: "periodic cosine similarity %.3f at lag %d indicates loop subspace", peak.cosineSimilarity, peak.lag),
                    blastRadiusWarning: topology?.blastRadiusWarning(for: path)
                )
            )
        }
    }

    private static func appendOutlierHints(
        _ outliers: [OutlierPeakSummary],
        topology: Gemma4EditTopology?,
        into hints: inout [FailureDiagnosisHint]
    ) {
        for outlier in outliers where outlier.maxAbsOverP50Ratio >= 12.0 || outlier.crestFactor >= 10.0 || outlier.excessKurtosis >= 15.0 {
            hints.append(
                FailureDiagnosisHint(
                    priority: 1,
                    layerIndex: outlier.layerIndex,
                    targetPath: outlier.tensorName,
                    recommendedOp: "clip",
                    reason: String(format: "maxAbs/p50=%.1f, crest=%.1f, kurtosis=%.1f points to weight outlier spike", outlier.maxAbsOverP50Ratio, outlier.crestFactor, outlier.excessKurtosis),
                    blastRadiusWarning: topology?.blastRadiusWarning(for: outlier.tensorName)
                )
            )
        }
    }

    private static func appendCensusRoutingHints(
        _ census: CensusFailureSignals,
        anatomy: ModelAnatomy?,
        topology: Gemma4EditTopology?,
        into hints: inout [FailureDiagnosisHint]
    ) {
        let cutRate = census.loopingCutRate + census.nonLoopCutRate
        guard cutRate >= 0.20, census.wrongFinishedRate < 0.40 else { return }
        if let moeLayer = anatomy?.layers.last(where: { ($0.experts ?? 0) > 1 }) {
            let path = "model.layers.\(moeLayer.index).mlp.per_expert_scale"
            hints.append(
                FailureDiagnosisHint(
                    priority: 2,
                    layerIndex: moeLayer.index,
                    targetPath: path,
                    recommendedOp: "per_expert_scale/contrast",
                    reason: String(format: "cutRate=%.2f without answer corruption (wrongFinished=%.2f); inspect MoE routing/expert scale or contrast direction", cutRate, census.wrongFinishedRate),
                    blastRadiusWarning: topology?.blastRadiusWarning(for: path)
                )
            )
        } else if let linearLayer = anatomy?.layers.first(where: { $0.kind.lowercased().contains("linear") || $0.kind.lowercased().contains("ssm") }) {
            let path = "model.layers.\(linearLayer.index).linear_attn.dt_bias"
            hints.append(
                FailureDiagnosisHint(
                    priority: 2,
                    layerIndex: linearLayer.index,
                    targetPath: path,
                    recommendedOp: "dt_bias/contrast",
                    reason: String(format: "cutRate=%.2f on linear-attention layer without wrong-answer spike; inspect dt_bias or residual contrast direction", cutRate),
                    blastRadiusWarning: topology?.blastRadiusWarning(for: path)
                )
            )
        } else {
            let layerIdx = candidateDenseLayer(anatomy: anatomy)
            let path = layerIdx.map { "model.layers.\($0).mlp.down_proj" } ?? "model.layers.0.mlp.down_proj"
            hints.append(
                FailureDiagnosisHint(
                    priority: 2,
                    layerIndex: layerIdx,
                    targetPath: path,
                    recommendedOp: "contrast/rank1",
                    reason: String(format: "cutRate=%.2f with low wrongFinishedRate=%.2f; target contrast direction on output projection", cutRate, census.wrongFinishedRate),
                    blastRadiusWarning: topology?.blastRadiusWarning(for: path)
                )
            )
        }
    }

    private static func candidateDenseLayer(anatomy: ModelAnatomy?) -> Int? {
        guard let layers = anatomy?.layers, !layers.isEmpty else { return nil }
        let idx = (layers.count * 2) / 3
        return layers[min(layers.count - 1, idx)].index
    }

    private static func formatSummary(census: CensusFailureSignals, hints: [FailureDiagnosisHint]) -> String {
        let base = String(format: "census(loopCut=%.2f, nonLoopCut=%.2f, wrongFinished=%.2f)", census.loopingCutRate, census.nonLoopCutRate, census.wrongFinishedRate)
        guard let top = hints.first else {
            return "\(base) -> no localized layer hints triggered"
        }
        return "\(base) -> \(hints.count) hint(s); top: \(top.recommendedOp) @ \(top.targetPath) (\(top.reason))"
    }
}
