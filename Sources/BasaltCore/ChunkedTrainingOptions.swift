import Foundation

public struct ChunkedTrainingOptions: Sendable, Codable, Equatable {
    public static let allowedChunkSizes: Set<Int> = [128, 256, 512]
    public static let maxZLossWeight: Float = 1.0
    public static let disabled = ChunkedTrainingOptions()

    public var chunkedCrossEntropy: Bool
    public var packVarlen: Bool
    public var chunkSize: Int
    public var zLossWeight: Float

    public init(
        chunkedCrossEntropy: Bool = false,
        packVarlen: Bool = false,
        chunkSize: Int = 256,
        zLossWeight: Float = 0
    ) {
        self.chunkedCrossEntropy = chunkedCrossEntropy
        self.packVarlen = packVarlen
        self.chunkSize = chunkSize
        self.zLossWeight = zLossWeight
    }

    enum CodingKeys: String, CodingKey {
        case chunkedCrossEntropy
        case packVarlen
        case chunkSize
        case zLossWeight
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.chunkedCrossEntropy = try container.decodeIfPresent(Bool.self, forKey: .chunkedCrossEntropy) ?? false
        self.packVarlen = try container.decodeIfPresent(Bool.self, forKey: .packVarlen) ?? false
        self.chunkSize = try container.decodeIfPresent(Int.self, forKey: .chunkSize) ?? 256
        self.zLossWeight = try container.decodeIfPresent(Float.self, forKey: .zLossWeight) ?? 0
    }

    public func validate(prefix: String = "train") throws(BasaltError) {
        guard Self.allowedChunkSizes.contains(chunkSize) else {
            throw .invalidRequestStructure(
                details: "\(prefix): chunkSize must be one of 128, 256, 512, got \(chunkSize)"
            )
        }
        try ConfigBounds.requireNonNegative(zLossWeight, max: Self.maxZLossWeight, name: "zLossWeight", prefix: prefix)
    }
}
