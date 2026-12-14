import Foundation

public struct ComposePlanRequest: Codable, Sendable, Equatable {
    public var yaml: String
    public var base: String?
    public var variables: [String: String]?
    public var profiles: [String]?
    public var budgetGB: Double?
    public var assumeSizeGB: [String: Double]?

    public init(
        yaml: String,
        base: String? = nil,
        variables: [String: String]? = nil,
        profiles: [String]? = nil,
        budgetGB: Double? = nil,
        assumeSizeGB: [String: Double]? = nil
    ) {
        (self.yaml, self.base, self.variables, self.profiles, self.budgetGB, self.assumeSizeGB) =
            (yaml, base, variables, profiles, budgetGB, assumeSizeGB)
    }

    enum CodingKeys: String, CodingKey {
        case yaml, base, variables, profiles
        case budgetGB = "budget_gb"
        case assumeSizeGB = "assume_size_gb"
    }
}

public struct ComposePlanResponse: Codable, Sendable, Equatable {
    public var fits: Bool
    public var verdict: [String]
    public var refusal: String?
    public var unknownSizes: [String]

    public init(fits: Bool, verdict: [String], refusal: String?, unknownSizes: [String]) {
        (self.fits, self.verdict, self.refusal, self.unknownSizes) = (fits, verdict, refusal, unknownSizes)
    }

    enum CodingKeys: String, CodingKey {
        case fits, verdict, refusal
        case unknownSizes = "unknown_sizes"
    }
}

extension ComposeSpec {
    public static let bytesPerGigabyte: Double = 1_000_000_000

    public static func pipelinePath(_ name: String) -> String {
        name == defaultPipeline ? "pipeline" : "pipelines.\(name)"
    }

    public static func routeRulePath(pipeline: String = defaultPipeline, index: Int) -> String {
        "\(pipelinePath(pipeline)).answer.routes[\(index)]"
    }

    public static func bytes(fromGB gb: Double, field: String) throws(BasaltError) -> Int64 {
        let maxGB = Double(Int64.max / 2) / bytesPerGigabyte
        guard gb.isFinite, gb > 0, gb <= maxGB else {
            throw .invalidRequestStructure(details: "compose plan: \(field) must be a positive finite number")
        }
        return Int64((gb * bytesPerGigabyte).rounded())
    }

    public func dryRunPlan(
        sizes: Sizes,
        defaultBudgetBytes: Int64,
        power: PowerState = .desktop,
        budgetGB: Double? = nil,
        assumeSizeGB: [String: Double]? = nil
    ) throws(BasaltError) -> ComposePlanResponse {
        let budgetBytes: Int64
        if let budgetGB {
            budgetBytes = try Self.bytes(fromGB: budgetGB, field: "budget_gb")
        } else {
            budgetBytes = defaultBudgetBytes
        }
        let assumed = try resolvedAssumedBytes(assumeSizeGB)
        let layered = Sizes(bytes: { sizes.bytes($0) ?? assumed[$0] }, onNeuralEngine: sizes.onNeuralEngine)
        let (verdict, unknown) = plan(layered, budgetBytes: budgetBytes, power: power)
        let lines = ComputePlan.describe(verdict) + onDemandLines + cloudLines
        let refusal = verdict.refusal ?? (unknown.isEmpty ? nil : "size unknown for \(unknown.joined(separator: ", ")); pass assume_size_gb or pull the model")
        return ComposePlanResponse(fits: verdict.refusal == nil && unknown.isEmpty, verdict: lines, refusal: refusal, unknownSizes: unknown)
    }

    private func resolvedAssumedBytes(_ assumeSizeGB: [String: Double]?) throws(BasaltError) -> [String: Int64] {
        guard let assumeSizeGB else { return [:] }
        var assumed: [String: Int64] = [:]
        for (key, gb) in assumeSizeGB {
            assumed[key] = try Self.bytes(fromGB: gb, field: "assume_size_gb[\(key)]")
        }
        for name in models.keys {
            if let source = local(name), assumed[source] == nil, let gb = assumeSizeGB[name] {
                assumed[source] = try Self.bytes(fromGB: gb, field: "assume_size_gb[\(name)]")
            }
        }
        return assumed
    }
}
