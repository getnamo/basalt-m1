import Foundation

public enum QuantizationMethodChoice: String, Sendable, Codable, Equatable, CaseIterable {
    case affineGroup = "affine_group"
    case flatQuantRotation = "flatquant_rotation"
    case macaqRotation = "macaq_rotation"
    case lirQuantResidual = "lirquant_residual"
    case pvTuningRefined = "pv_tuning_refined"

    public func quantizationTarget(bits: Int, groupSize: Int, subspaceDim: Int = 128) -> QuantizationTarget {
        switch self {
        case .affineGroup, .pvTuningRefined:
            .affine(bits: bits, groupSize: groupSize)
        case .flatQuantRotation:
            .flatQuant(bits: bits, groupSize: groupSize)
        case .macaqRotation:
            .macaqAffine(bits: bits, groupSize: groupSize)
        case .lirQuantResidual:
            .lirQuant(bits: bits, groupSize: groupSize, subspaceDim: subspaceDim)
        }
    }

    public func metadataBitsPerWeight(groupSize: Int) -> Double {
        let g = Double(max(1, groupSize))
        switch self {
        case .affineGroup, .pvTuningRefined:
            return 32.0 / g
        case .flatQuantRotation, .macaqRotation:
            return 32.0 / g + 0.02
        case .lirQuantResidual:
            return 32.0 / g + 0.03
        }
    }

    public func effectiveBitsPerWeight(bits: Int, groupSize: Int) -> Double {
        Double(bits) + metadataBitsPerWeight(groupSize: groupSize)
    }

    public var outlierPenaltyFactor: Double {
        switch self {
        case .affineGroup: 1.0
        case .pvTuningRefined: 0.90
        case .flatQuantRotation: 0.15
        case .macaqRotation: 0.14
        case .lirQuantResidual: 0.06
        }
    }
}

public struct LayerOutlierStatistics: Sendable, Codable, Equatable {
    public var layerIndex: Int
    public var layerName: String
    public var parameterCount: Int64
    public var channelKurtosis: Double
    public var peakToMedianRatio: Double
    public var sensitivity: Double
    public var isMoE: Bool
    public var inFeatures: Int

    public init(
        layerIndex: Int,
        layerName: String,
        parameterCount: Int64,
        channelKurtosis: Double,
        peakToMedianRatio: Double,
        sensitivity: Double
    ) {
        self.layerIndex = layerIndex
        self.layerName = layerName
        self.parameterCount = parameterCount
        self.channelKurtosis = channelKurtosis
        self.peakToMedianRatio = peakToMedianRatio
        self.sensitivity = sensitivity
        self.isMoE = false
        self.inFeatures = 0
    }

    public func withGeometry(isMoE: Bool, inFeatures: Int = 0) -> LayerOutlierStatistics {
        var copy = self
        copy.isMoE = isMoE
        copy.inFeatures = max(0, inFeatures)
        return copy
    }

    public func validate() throws(BasaltError) {
        guard !layerName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "quantization policy: layerName must not be empty")
        }
        guard layerIndex >= 0 else {
            throw .invalidRequestStructure(details: "quantization policy: layerIndex for '\(layerName)' must be non-negative")
        }
        guard parameterCount > 0 else {
            throw .invalidRequestStructure(details: "quantization policy: parameterCount for '\(layerName)' must be positive")
        }
        guard channelKurtosis.isFinite else {
            throw .invalidRequestStructure(details: "quantization policy: channelKurtosis for '\(layerName)' must be finite")
        }
        guard peakToMedianRatio.isFinite, peakToMedianRatio >= 0 else {
            throw .invalidRequestStructure(details: "quantization policy: peakToMedianRatio for '\(layerName)' must be finite and non-negative")
        }
        guard sensitivity.isFinite, sensitivity >= 0 else {
            throw .invalidRequestStructure(details: "quantization policy: sensitivity for '\(layerName)' must be finite and non-negative")
        }
        guard inFeatures >= 0 else {
            throw .invalidRequestStructure(details: "quantization policy: inFeatures for '\(layerName)' must be non-negative")
        }
    }
}

public struct QuantizationPolicyConfig: Sendable, Codable, Equatable {
    public var targetBits: Int
    public var candidateBits: [Int]
    public var groupSize: Int
    public var kappaCrit: Double
    public var extremeKappaCrit: Double
    public var peakToMedianThreshold: Double
    public var extremePeakToMedianThreshold: Double
    public var criticalLayerMinBits: Int
    public var enablePVTuningForLowBits: Bool
    public var pvTuningMaxBits: Int
    public var lirQuantSubspaceDim: Int

    public init(
        targetBits: Int = 4,
        groupSize: Int = 64,
        kappaCrit: Double = 10.0,
        peakToMedianThreshold: Double = 12.0,
        criticalLayerMinBits: Int = 6,
        enablePVTuningForLowBits: Bool = true
    ) {
        self.targetBits = targetBits
        self.candidateBits = [2, 3, 4, 6, 8]
        self.groupSize = groupSize
        self.kappaCrit = kappaCrit
        self.extremeKappaCrit = max(40.0, kappaCrit * 3.5)
        self.peakToMedianThreshold = peakToMedianThreshold
        self.extremePeakToMedianThreshold = max(32.0, peakToMedianThreshold * 2.5)
        self.criticalLayerMinBits = criticalLayerMinBits
        self.enablePVTuningForLowBits = enablePVTuningForLowBits
        self.pvTuningMaxBits = 3
        self.lirQuantSubspaceDim = 128
    }

    public func validate() throws(BasaltError) {
        guard [2, 3, 4, 6, 8].contains(targetBits) else {
            throw .invalidRequestStructure(details: "quantization policy: targetBits must be one of 2, 3, 4, 6, 8")
        }
        guard [32, 64, 128].contains(groupSize) else {
            throw .invalidRequestStructure(details: "quantization policy: groupSize must be one of 32, 64, 128")
        }
        guard [32, 64, 128, 256].contains(lirQuantSubspaceDim) else {
            throw .invalidRequestStructure(details: "quantization policy: lirQuantSubspaceDim must be one of 32, 64, 128, 256")
        }
        guard !candidateBits.isEmpty, candidateBits.allSatisfy({ [2, 3, 4, 6, 8].contains($0) }) else {
            throw .invalidRequestStructure(details: "quantization policy: candidateBits must be non-empty and in {2,3,4,6,8}")
        }
        guard kappaCrit.isFinite, kappaCrit > 0, extremeKappaCrit.isFinite, extremeKappaCrit >= kappaCrit else {
            throw .invalidRequestStructure(details: "quantization policy: kurtosis thresholds must be finite and ordered")
        }
        guard peakToMedianThreshold.isFinite, peakToMedianThreshold > 0,
              extremePeakToMedianThreshold.isFinite, extremePeakToMedianThreshold >= peakToMedianThreshold else {
            throw .invalidRequestStructure(details: "quantization policy: peakToMedian thresholds must be finite and ordered")
        }
        guard [2, 3, 4, 6, 8].contains(criticalLayerMinBits), (2 ... 4).contains(pvTuningMaxBits) else {
            throw .invalidRequestStructure(details: "quantization policy: invalid criticalLayerMinBits or pvTuningMaxBits")
        }
    }
}

public struct QuantizationBitAllocation: Sendable, Codable, Equatable {
    public var allocatedBits: Int
    public var groupSize: Int
    public var method: QuantizationMethodChoice
    public var usePVTuning: Bool
    public var estimatedSQNRDb: Double
    public var distortionLoss: Double

    public init(
        allocatedBits: Int,
        groupSize: Int,
        method: QuantizationMethodChoice,
        usePVTuning: Bool,
        estimatedSQNRDb: Double,
        distortionLoss: Double
    ) {
        self.allocatedBits = allocatedBits
        self.groupSize = groupSize
        self.method = method
        self.usePVTuning = usePVTuning
        self.estimatedSQNRDb = estimatedSQNRDb
        self.distortionLoss = distortionLoss
    }
}

public struct QuantizationLayerDecision: Sendable, Codable, Equatable {
    public var layerIndex: Int
    public var layerName: String
    public var parameterCount: Int64
    public var isCriticalLayer: Bool
    public var isOutlierLayer: Bool
    public var allocatedBits: Int
    public var groupSize: Int
    public var effectiveBitsPerWeight: Double
    public var estimatedBytes: Int64
    public var method: QuantizationMethodChoice
    public var usePVTuning: Bool
    public var estimatedSQNRDb: Double
    public var distortionLoss: Double

    public init(
        layer: LayerOutlierStatistics,
        allocation: QuantizationBitAllocation,
        isCriticalLayer: Bool,
        isOutlierLayer: Bool
    ) {
        self.layerIndex = layer.layerIndex
        self.layerName = layer.layerName
        self.parameterCount = layer.parameterCount
        self.isCriticalLayer = isCriticalLayer
        self.isOutlierLayer = isOutlierLayer
        self.allocatedBits = allocation.allocatedBits
        self.groupSize = allocation.groupSize
        self.effectiveBitsPerWeight = allocation.method.effectiveBitsPerWeight(
            bits: allocation.allocatedBits,
            groupSize: allocation.groupSize
        )
        self.estimatedBytes = QuantizationPolicyEngine.estimatedBytes(
            parameterCount: layer.parameterCount,
            method: allocation.method,
            bits: allocation.allocatedBits,
            groupSize: allocation.groupSize
        )
        self.method = allocation.method
        self.usePVTuning = allocation.usePVTuning
        self.estimatedSQNRDb = allocation.estimatedSQNRDb
        self.distortionLoss = allocation.distortionLoss
    }
}

public struct QuantizationPolicyTrace: Sendable, Codable, Equatable {
    public var targetBits: Int
    public var weightBudgetBytes: Int64
    public var totalWeightBytes: Int64
    public var totalParameterCount: Int64
    public var effectiveAverageBitsPerWeight: Double
    public var estimatedGlobalSQNRDb: Double
    public var totalDistortionLoss: Double
    public var pvTuningEnabledLayers: Int
    public var outlierRoutedLayers: Int
    public var criticalProtectedLayers: Int
    public var decisions: [QuantizationLayerDecision]

    public init(
        targetBits: Int,
        weightBudgetBytes: Int64,
        decisions: [QuantizationLayerDecision],
        totalDistortionLoss: Double,
        estimatedGlobalSQNRDb: Double
    ) {
        self.targetBits = targetBits
        self.weightBudgetBytes = weightBudgetBytes
        self.decisions = decisions
        self.totalDistortionLoss = totalDistortionLoss
        self.estimatedGlobalSQNRDb = estimatedGlobalSQNRDb
        self.totalWeightBytes = decisions.reduce(0) { $0 + $1.estimatedBytes }
        self.totalParameterCount = decisions.reduce(0) { $0 + $1.parameterCount }
        self.effectiveAverageBitsPerWeight = self.totalParameterCount > 0
            ? (Double(self.totalWeightBytes) * 8.0) / Double(self.totalParameterCount)
            : 0.0
        self.pvTuningEnabledLayers = decisions.reduce(0) { $0 + ($1.usePVTuning ? 1 : 0) }
        self.outlierRoutedLayers = decisions.reduce(0) { $0 + ($1.isOutlierLayer ? 1 : 0) }
        self.criticalProtectedLayers = decisions.reduce(0) { $0 + ($1.isCriticalLayer ? 1 : 0) }
    }

    public func canonicalJSONData() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(self)
    }
}

public enum QuantizationPolicyEngine: Sendable {
    private enum CriticalKind {
        case none
        case embeddingOrHead
        case routerOrNorm
    }

    private struct LayerLadder {
        let stats: LayerOutlierStatistics
        let options: [QuantizationLayerDecision]
    }

    private struct UpgradeCandidate {
        let ladderIndex: Int
        let nextOptionIndex: Int
        let gainPerByte: Double
        let deltaBytes: Int64
        let layerIndex: Int
        let layerName: String
    }

    public static func isCriticalLayerName(_ name: String) -> Bool {
        criticalKind(for: name) != .none
    }

    public static func estimatedBytes(
        parameterCount: Int64,
        method: QuantizationMethodChoice,
        bits: Int,
        groupSize: Int
    ) -> Int64 {
        guard parameterCount > 0 else { return 0 }
        let effBits = method.effectiveBitsPerWeight(bits: bits, groupSize: groupSize)
        let raw = (Double(parameterCount) * effBits / 8.0).rounded(.up)
        return Int64(min(raw, Double(Int64.max)))
    }

    public static func selectMethod(
        stats: LayerOutlierStatistics,
        bits: Int,
        isCritical: Bool,
        config: QuantizationPolicyConfig
    ) -> (method: QuantizationMethodChoice, usePVTuning: Bool) {
        if isCritical {
            return (.affineGroup, false)
        }
        let usePV = config.enablePVTuningForLowBits && bits <= config.pvTuningMaxBits
        let isOutlier = stats.channelKurtosis > config.kappaCrit
            || stats.peakToMedianRatio > config.peakToMedianThreshold
        guard isOutlier else {
            return (usePV && bits <= 2 ? .pvTuningRefined : .affineGroup, usePV)
        }
        let isExtreme = stats.channelKurtosis > config.extremeKappaCrit
            || stats.peakToMedianRatio > config.extremePeakToMedianThreshold
        if isExtreme {
            return (.lirQuantResidual, usePV)
        }
        return (stats.isMoE ? .macaqRotation : .flatQuantRotation, usePV)
    }

    public static func estimateSQNRDb(
        stats: LayerOutlierStatistics,
        bits: Int,
        method: QuantizationMethodChoice,
        usePVTuning: Bool,
        groupSize: Int
    ) -> Double {
        let baseSQNR = 6.02 * Double(bits) + 1.76
        let groupPenalty = max(0.4, 3.2 - 0.35 * Double(bits))
            + 0.25 * Foundation.log2(Double(max(32, groupSize)) / 32.0)
        let excessK = max(1.0, stats.channelKurtosis / 3.0)
        let excessR = max(1.0, stats.peakToMedianRatio / 4.0)
        let rawOutlierPenalty = 3.0 * Foundation.log2(excessK) + 2.5 * Foundation.log2(excessR)
        let effectivePenalty = rawOutlierPenalty * method.outlierPenaltyFactor
        let pvGain = usePVTuning ? (bits <= 2 ? 2.5 : 1.5) : 0.0
        let raw = baseSQNR - groupPenalty - effectivePenalty + pvGain
        return min(60.0, max(-30.0, raw))
    }

    public static func plan(
        layers: [LayerOutlierStatistics],
        config: QuantizationPolicyConfig = .init(),
        capacityPlan: UMACapacityPlan
    ) throws(BasaltError) -> QuantizationPolicyTrace {
        guard capacityPlan.weightsBytes > 0 else {
            throw .invalidRequestStructure(details: "quantization policy: UMACapacityPlan weightsBytes must be positive")
        }
        return try plan(layers: layers, config: config, weightBudgetBytes: capacityPlan.weightsBytes)
    }

    public static func plan(
        layers: [LayerOutlierStatistics],
        config: QuantizationPolicyConfig = .init(),
        weightBudgetBytes: Int64
    ) throws(BasaltError) -> QuantizationPolicyTrace {
        try config.validate()
        guard weightBudgetBytes > 0 else {
            throw .invalidRequestStructure(details: "quantization policy: weightBudgetBytes must be positive")
        }
        guard !layers.isEmpty else {
            throw .invalidRequestStructure(details: "quantization policy: layers must not be empty")
        }
        for layer in layers { try layer.validate() }
        let sortedLayers = layers.sorted(by: canonicalLayerOrder)
        let ladders = sortedLayers.map { buildLadder(for: $0, config: config) }
        let decisions = try allocateKnapsack(ladders: ladders, budgetBytes: weightBudgetBytes)
        return summarizeTrace(decisions: decisions, targetBits: config.targetBits, weightBudgetBytes: weightBudgetBytes)
    }
}

extension QuantizationPolicyEngine {
    private static func criticalKind(for name: String) -> CriticalKind {
        let segments = name.lowercased().split(separator: ".").map(String.init)
        let isEmbedOrHead = segments.contains {
            $0.contains("embed_tokens") || $0.contains("word_embeddings") || $0.contains("tok_embeddings")
                || $0 == "embed" || $0 == "embedding" || $0 == "embeddings"
                || $0.contains("lm_head") || $0.contains("output_head")
        }
        if isEmbedOrHead { return .embeddingOrHead }
        let isRouter = segments.contains {
            $0 == "router" || $0 == "gate" || $0 == "shared_expert_gate" || $0.contains("router")
        }
        let isNorm = segments.last?.contains("norm") ?? false
        return (isRouter || isNorm) ? .routerOrNorm : .none
    }

    private static func canonicalLayerOrder(_ lhs: LayerOutlierStatistics, _ rhs: LayerOutlierStatistics) -> Bool {
        if lhs.layerIndex != rhs.layerIndex { return lhs.layerIndex < rhs.layerIndex }
        if lhs.layerName != rhs.layerName { return lhs.layerName < rhs.layerName }
        if lhs.parameterCount != rhs.parameterCount { return lhs.parameterCount < rhs.parameterCount }
        return lhs.channelKurtosis < rhs.channelKurtosis
    }

    private static func allowedBits(for stats: LayerOutlierStatistics, config: QuantizationPolicyConfig) -> [Int] {
        let candidates = Array(Set(config.candidateBits)).sorted()
        guard let maxCand = candidates.last else { return [config.targetBits] }
        let floorBits: Int
        switch criticalKind(for: stats.layerName) {
        case .routerOrNorm:
            floorBits = min(maxCand, max(config.targetBits, config.criticalLayerMinBits))
        case .embeddingOrHead:
            floorBits = min(maxCand, min(config.criticalLayerMinBits, max(4, config.targetBits)))
        case .none:
            floorBits = candidates[0]
        }
        let filtered = candidates.filter { $0 >= floorBits }
        return filtered.isEmpty ? [maxCand] : filtered
    }
}

extension QuantizationPolicyEngine {
    private static func buildLadder(for stats: LayerOutlierStatistics, config: QuantizationPolicyConfig) -> LayerLadder {
        let critical = isCriticalLayerName(stats.layerName)
        let outlier = !critical && (stats.channelKurtosis > config.kappaCrit
            || stats.peakToMedianRatio > config.peakToMedianThreshold)
        let sensWeight = max(1e-6, stats.sensitivity) * (critical ? 4.0 : 1.0)
        let options = allowedBits(for: stats, config: config).map { bits -> QuantizationLayerDecision in
            let (method, usePV) = selectMethod(stats: stats, bits: bits, isCritical: critical, config: config)
            let sqnr = estimateSQNRDb(
                stats: stats, bits: bits, method: method, usePVTuning: usePV, groupSize: config.groupSize
            )
            let loss = sensWeight * Double(stats.parameterCount) * Foundation.pow(10.0, -sqnr / 10.0)
            let allocation = QuantizationBitAllocation(
                allocatedBits: bits,
                groupSize: config.groupSize,
                method: method,
                usePVTuning: usePV,
                estimatedSQNRDb: sqnr,
                distortionLoss: loss
            )
            return QuantizationLayerDecision(
                layer: stats,
                allocation: allocation,
                isCriticalLayer: critical,
                isOutlierLayer: outlier
            )
        }
        return LayerLadder(stats: stats, options: options)
    }

    private static func allocateKnapsack(
        ladders: [LayerLadder],
        budgetBytes: Int64
    ) throws(BasaltError) -> [QuantizationLayerDecision] {
        var indices = Array(repeating: 0, count: ladders.count)
        var usedBytes: Int64 = 0
        for i in ladders.indices {
            usedBytes += ladders[i].options[0].estimatedBytes
        }
        guard usedBytes <= budgetBytes else {
            throw .invalidRequestStructure(
                details: "quantization policy: minimum allocation \(usedBytes) bytes exceeds budget \(budgetBytes) bytes"
            )
        }
        while true {
            let remaining = budgetBytes - usedBytes
            guard let best = bestUpgrade(ladders: ladders, indices: indices, remainingBytes: remaining) else {
                break
            }
            indices[best.ladderIndex] = best.nextOptionIndex
            usedBytes += best.deltaBytes
        }
        return ladders.indices.map { ladders[$0].options[indices[$0]] }
    }

    private static func bestUpgrade(
        ladders: [LayerLadder],
        indices: [Int],
        remainingBytes: Int64
    ) -> UpgradeCandidate? {
        var best: UpgradeCandidate?
        for i in ladders.indices {
            let curIdx = indices[i]
            let nextIdx = curIdx + 1
            guard nextIdx < ladders[i].options.count else { continue }
            let cur = ladders[i].options[curIdx]
            let next = ladders[i].options[nextIdx]
            let deltaBytes = next.estimatedBytes - cur.estimatedBytes
            guard deltaBytes > 0, deltaBytes <= remainingBytes else { continue }
            let lossGain = cur.distortionLoss - next.distortionLoss
            guard lossGain > 0 else { continue }
            let cand = UpgradeCandidate(
                ladderIndex: i,
                nextOptionIndex: nextIdx,
                gainPerByte: lossGain / Double(deltaBytes),
                deltaBytes: deltaBytes,
                layerIndex: cur.layerIndex,
                layerName: cur.layerName
            )
            if isBetterUpgrade(cand, than: best) {
                best = cand
            }
        }
        return best
    }

    private static func isBetterUpgrade(_ lhs: UpgradeCandidate, than rhs: UpgradeCandidate?) -> Bool {
        guard let rhs else { return true }
        if lhs.gainPerByte != rhs.gainPerByte { return lhs.gainPerByte > rhs.gainPerByte }
        if lhs.layerIndex != rhs.layerIndex { return lhs.layerIndex < rhs.layerIndex }
        return lhs.layerName < rhs.layerName
    }

    private static func summarizeTrace(
        decisions: [QuantizationLayerDecision],
        targetBits: Int,
        weightBudgetBytes: Int64
    ) -> QuantizationPolicyTrace {
        let totalParams = decisions.reduce(Int64(0)) { $0 + $1.parameterCount }
        let totalLoss = decisions.reduce(0.0) { $0 + $1.distortionLoss }
        let weightedMSE = decisions.reduce(0.0) { acc, d in
            acc + Double(d.parameterCount) * Foundation.pow(10.0, -d.estimatedSQNRDb / 10.0)
        }
        let meanMSE = totalParams > 0 ? weightedMSE / Double(totalParams) : 1.0
        let globalSQNR = -10.0 * Foundation.log10(max(1e-12, meanMSE))
        return QuantizationPolicyTrace(
            targetBits: targetBits,
            weightBudgetBytes: weightBudgetBytes,
            decisions: decisions,
            totalDistortionLoss: totalLoss,
            estimatedGlobalSQNRDb: globalSQNR
        )
    }
}
