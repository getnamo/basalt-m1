import Foundation

public struct AdapterScalePolicy: Sendable, Codable, Equatable {
    public static let defaultScale: Float = 10.0

    public var loraAlpha: Float
    public var useRSLoRA: Bool

    public init(loraAlpha: Float, useRSLoRA: Bool = false) {
        self.loraAlpha = loraAlpha
        self.useRSLoRA = useRSLoRA
    }

    public func validate(prefix: String = "adapter") throws(BasaltError) {
        guard loraAlpha.isFinite, loraAlpha > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): loraAlpha must be finite and positive")
        }
    }

    public func resolvedScale(rank: Int, prefix: String = "adapter") throws(BasaltError) -> Float {
        guard AdapterMethod.allowedRanks.contains(rank) else {
            throw .invalidRequestStructure(details: "\(prefix): rank must be in \(AdapterMethod.allowedRanks)")
        }
        try validate(prefix: prefix)
        return useRSLoRA ? loraAlpha / Float(rank).squareRoot() : loraAlpha / Float(rank)
    }

    public static func defaultAlpha(forRank rank: Int) -> Float {
        Float(max(1, rank) * 2)
    }

    public static func resolveScale(
        rank: Int,
        loraAlpha: Float?,
        useRSLoRA: Bool,
        defaultScale: Float = AdapterScalePolicy.defaultScale,
        prefix: String = "adapter"
    ) throws(BasaltError) -> Float {
        guard loraAlpha != nil || useRSLoRA else {
            guard defaultScale.isFinite, defaultScale > 0 else {
                throw .invalidRequestStructure(details: "\(prefix): scale must be finite and positive")
            }
            return defaultScale
        }
        let alpha = loraAlpha ?? defaultAlpha(forRank: rank)
        return try AdapterScalePolicy(loraAlpha: alpha, useRSLoRA: useRSLoRA).resolvedScale(rank: rank, prefix: prefix)
    }
}
