import BasaltCore
import Foundation
import MLX

public struct ReasoningLoopSettings: Sendable, Equatable {
    public let threshold: Double?
    public let repetitionPenalty: Double?

    public init(threshold: Double? = nil, repetitionPenalty: Double? = nil) {
        self.threshold = threshold
        self.repetitionPenalty = repetitionPenalty
    }

    public var isLoopEnabled: Bool {
        threshold.map(ReasoningTelemetryMath.isValidReasoningLoopThreshold) == true
    }

    public var isRepetitionPenaltyEnabled: Bool {
        repetitionPenalty.map(ReasoningTelemetryMath.isValidReasoningRepetitionPenalty) == true
    }

    public var isEnabled: Bool {
        isLoopEnabled || isRepetitionPenaltyEnabled
    }
}

public struct IntraReasoningRepetitionPenalty: Sendable, Equatable {
    public static let defaultWindowSize = 256

    public let penalty: Float
    public let windowSize: Int
    public let protectedTokenIds: Set<Int>
    private var window: [Int] = []
    private var counts: [Int: Int] = [:]

    public init(
        penalty: Double,
        windowSize: Int = defaultWindowSize,
        protectedTokenIds: Set<Int> = []
    ) {
        self.penalty = ReasoningTelemetryMath.isValidReasoningRepetitionPenalty(penalty) ? Float(penalty) : 1.0
        self.windowSize = max(1, windowSize)
        self.protectedTokenIds = protectedTokenIds
    }

    public static let disabled = IntraReasoningRepetitionPenalty(penalty: 1.0)

    public var isEnabled: Bool { penalty > 1.0 }
    public var trackedTokenCount: Int { window.count }
    public var uniqueTrackedTokenCount: Int { counts.count }

    public mutating func record(_ tokenId: Int) {
        guard isEnabled, !protectedTokenIds.contains(tokenId) else { return }
        window.append(tokenId)
        counts[tokenId, default: 0] += 1
        if window.count > windowSize {
            let evicted = window.removeFirst()
            if let remaining = counts[evicted] {
                if remaining <= 1 {
                    counts.removeValue(forKey: evicted)
                } else {
                    counts[evicted] = remaining - 1
                }
            }
        }
    }

    public mutating func reset() {
        window.removeAll(keepingCapacity: true)
        counts.removeAll(keepingCapacity: true)
    }

    public func penalizedTokenIds(vocabSize: Int) -> [Int] {
        guard isEnabled, vocabSize > 0, !counts.isEmpty else { return [] }
        return counts.keys.filter { $0 >= 0 && $0 < vocabSize }.sorted()
    }

    public func apply(to logits: MLXArray) -> MLXArray {
        guard isEnabled, logits.ndim >= 1 else { return logits }
        let ids = penalizedTokenIds(vocabSize: logits.dim(-1))
        guard !ids.isEmpty else { return logits }
        let baseShape = Array(repeating: 1, count: max(0, logits.ndim - 1)) + [ids.count]
        let targetShape = Array(logits.shape.dropLast()) + [ids.count]
        let indices = broadcast(MLXArray(ids.map(Int32.init)).reshaped(baseShape), to: targetShape)
        let selected = takeAlong(logits, indices, axis: -1).asType(.float32)
        let factor = MLXArray(penalty, dtype: .float32)
        let adjusted = MLX.where(selected .< 0, selected * factor, selected / factor).asType(logits.dtype)
        return putAlong(logits, indices, values: adjusted, axis: -1)
    }
}
