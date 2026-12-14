import Foundation

public enum QATActivationGranularity: String, Sendable, Codable, Equatable, CaseIterable {
    case perTensor = "per_tensor"
    case perChannel = "per_channel"
    case perGroup = "per_group"
}

public struct QATStaticActivationSpec: Sendable, Codable, Equatable {
    public var granularity: QATActivationGranularity
    public var groupSize: Int
    public var activationBits: Int

    enum CodingKeys: String, CodingKey {
        case granularity
        case groupSize = "group_size"
        case activationBits = "activation_bits"
    }

    public init(
        granularity: QATActivationGranularity = .perChannel,
        groupSize: Int = 32,
        activationBits: Int = 8
    ) {
        self.granularity = granularity
        self.groupSize = groupSize
        self.activationBits = activationBits
    }

    public func validate() throws(BasaltError) {
        guard activationBits == 8 else {
            throw .invalidRequestStructure(details: "static W4A8: activation_bits must be 8, got \(activationBits)")
        }
        if granularity == .perGroup {
            guard [32, 64, 128].contains(groupSize) else {
                throw .invalidRequestStructure(details: "static W4A8: per_group group_size must be 32, 64, or 128, got \(groupSize)")
            }
        }
    }

    public func validateShape(_ shape: [Int], inputs: Int) throws(BasaltError) {
        try validate()
        guard inputs > 0 else {
            throw .invalidRequestStructure(details: "static W4A8: input dimension must be positive, got \(inputs)")
        }
        let valid: Bool = switch granularity {
        case .perTensor: shape == [] || shape == [1]
        case .perChannel: shape == [inputs]
        case .perGroup: inputs.isMultiple(of: groupSize) && shape == [inputs / groupSize]
        }
        guard valid else {
            throw .invalidRequestStructure(
                details: "static W4A8: act_scales shape \(shape) incompatible with \(granularity.rawValue) for inputs \(inputs)")
        }
    }

    public static func inferredGranularity(shape: [Int], inputs: Int) throws(BasaltError) -> QATStaticActivationSpec {
        guard inputs > 0 else {
            throw .invalidRequestStructure(details: "static W4A8: input dimension must be positive, got \(inputs)")
        }
        if shape == [] || shape == [1] {
            return QATStaticActivationSpec(granularity: .perTensor, groupSize: 0, activationBits: 8)
        }
        if shape == [inputs] {
            return QATStaticActivationSpec(granularity: .perChannel, groupSize: 0, activationBits: 8)
        }
        if shape.count == 1, shape[0] > 0, inputs.isMultiple(of: shape[0]) {
            let g = inputs / shape[0]
            if [32, 64, 128].contains(g) {
                return QATStaticActivationSpec(granularity: .perGroup, groupSize: g, activationBits: 8)
            }
        }
        throw .invalidRequestStructure(details: "static W4A8: invalid act_scales shape \(shape) for inputs \(inputs)")
    }

    public static func validateScaleValues(_ values: [Float]) throws(BasaltError) {
        guard !values.isEmpty else {
            throw .invalidRequestStructure(details: "static W4A8: act_scales must not be empty")
        }
        for value in values {
            guard value.isFinite, value > 0 else {
                throw .invalidRequestStructure(details: "static W4A8: act_scales must be finite and strictly positive, got \(value)")
            }
        }
    }
}
