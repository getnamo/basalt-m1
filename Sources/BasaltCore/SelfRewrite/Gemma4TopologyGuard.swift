import Foundation

public enum Gemma4TopologyError: Error, Sendable, Equatable, CustomStringConvertible {
    case unsupportedModelType(String?)
    case invalidLayerCount(Int)
    case invalidConfiguration(String)

    public var description: String {
        switch self {
        case .unsupportedModelType(let type):
            "unsupported model_type '\(type ?? "nil")'; Gemma 4 guard only accepts gemma4 / gemma4_unified configs"
        case .invalidLayerCount(let count): "invalid num_hidden_layers \(count); must be positive"
        case .invalidConfiguration(let detail): "invalid Gemma 4 configuration: \(detail)"
        }
    }
}

public enum Gemma4AttentionLayerKind: String, Sendable, Codable, Equatable {
    case slidingAttention = "sliding_attention"
    case fullAttention = "full_attention"

    static func parse(_ raw: String) -> Gemma4AttentionLayerKind? {
        switch raw.lowercased() {
        case "sliding_attention", "sliding": .slidingAttention
        case "full_attention", "full", "global_attention", "global": .fullAttention
        default: nil
        }
    }
}

public enum Gemma4SelfRewriteTier: String, Sendable, Codable, Equatable {
    case trackANativeEligible = "track_a_native_eligible"
    case trackBSurgeonOnly = "track_b_surgeon_only"
}

public struct Gemma4KVDonorInfo: Sendable, Codable, Equatable {
    public let donorLayer: Int
    public let attentionKind: Gemma4AttentionLayerKind
    public let sharedRecipientLayers: [Int]
    public var affectedLayerCount: Int { 1 + sharedRecipientLayers.count }

    public init(donorLayer: Int, attentionKind: Gemma4AttentionLayerKind, sharedRecipientLayers: [Int]) {
        self.donorLayer = donorLayer
        self.attentionKind = attentionKind
        self.sharedRecipientLayers = sharedRecipientLayers
    }
}

public struct Gemma4LayerTopology: Sendable, Equatable {
    public static let supportedModelTypes: Set<String> = ["gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text"]
    public static let trackAMinEstimatedParameters: Double = 22_000_000_000

    public private(set) var modelType = "gemma4"
    public let numHiddenLayers: Int
    public let numKVSharedLayers: Int
    public let attentionKEqV: Bool
    public let slidingWindowPattern: Int
    public let layerTypes: [Gemma4AttentionLayerKind]
    public private(set) var enableMoEBlock = false
    public private(set) var numExperts: Int?
    public private(set) var topKExperts: Int?
    public let hiddenSize: Int

    public init(
        numHiddenLayers: Int, hiddenSize: Int, numKVSharedLayers: Int = 0,
        attentionKEqV: Bool = false, slidingWindowPattern: Int = 5, layerTypes: [Gemma4AttentionLayerKind]? = nil
    ) throws(Gemma4TopologyError) {
        guard numHiddenLayers > 0 else { throw .invalidLayerCount(numHiddenLayers) }
        guard hiddenSize > 0 else { throw .invalidConfiguration("hidden_size must be positive") }
        guard numKVSharedLayers >= 0, numKVSharedLayers < numHiddenLayers else {
            throw .invalidConfiguration("num_kv_shared_layers must be in 0..<\(numHiddenLayers)")
        }
        guard slidingWindowPattern > 0 else { throw .invalidConfiguration("sliding_window_pattern must be positive") }
        let resolved = layerTypes ?? (0 ..< numHiddenLayers).map {
            ($0 + 1).isMultiple(of: slidingWindowPattern) ? .fullAttention : .slidingAttention
        }
        guard resolved.count == numHiddenLayers else {
            throw .invalidConfiguration("layer_types count \(resolved.count) != num_hidden_layers \(numHiddenLayers)")
        }
        self.numHiddenLayers = numHiddenLayers
        self.numKVSharedLayers = numKVSharedLayers
        self.attentionKEqV = attentionKEqV
        self.slidingWindowPattern = slidingWindowPattern
        self.layerTypes = resolved
        self.hiddenSize = hiddenSize
    }

    public func withMoE(numExperts: Int, topKExperts: Int) -> Gemma4LayerTopology {
        var copy = self
        copy.enableMoEBlock = true
        copy.numExperts = numExperts
        copy.topKExperts = topKExperts
        return copy
    }

    public var owningLayerCount: Int { max(0, numHiddenLayers - numKVSharedLayers) }
    public var firstSharedLayerIndex: Int { owningLayerCount }
    public var architectureSummary: Gemma4ArchitectureSummary { Gemma4ArchitectureSummary(topology: self) }
    public var kEqVLayers: [Int] {
        attentionKEqV ? layerTypes.enumerated().compactMap { $0.element == .fullAttention ? $0.offset : nil } : []
    }
    public var selfRewriteTier: Gemma4SelfRewriteTier {
        estimatedParameterCount >= Self.trackAMinEstimatedParameters ? .trackANativeEligible : .trackBSurgeonOnly
    }

    public var kvDonors: [Int: Gemma4KVDonorInfo] {
        guard numKVSharedLayers > 0, owningLayerCount > 0 else { return [:] }
        var lastOwning: [Gemma4AttentionLayerKind: Int] = [:]
        for idx in 0 ..< owningLayerCount { lastOwning[layerTypes[idx]] = idx }
        var recipients: [Int: [Int]] = [:]
        for idx in owningLayerCount ..< numHiddenLayers {
            if let donor = lastOwning[layerTypes[idx]] { recipients[donor, default: []].append(idx) }
        }
        return Dictionary(uniqueKeysWithValues: recipients.map {
            ($0.key, Gemma4KVDonorInfo(donorLayer: $0.key, attentionKind: layerTypes[$0.key], sharedRecipientLayers: $0.value))
        })
    }

    public func isKEqVLayer(_ layer: Int) -> Bool {
        attentionKEqV && layer >= 0 && layer < layerTypes.count && layerTypes[layer] == .fullAttention
    }

    public var estimatedParameterCount: Double {
        let h = Double(hiddenSize)
        let denseFactor = enableMoEBlock ? 6.25 : 16.0
        let expertFactor = (enableMoEBlock ? Double(max(0, numExperts ?? 0)) : 0.0) * 0.75
        return Double(numHiddenLayers) * (denseFactor + expertFactor) * h * h + 262_144.0 * h
    }

    public static func decode(from data: Data) throws(Gemma4TopologyError) -> Gemma4LayerTopology {
        do { return try JSONDecoder().decode(Gemma4LayerTopology.self, from: data) }
        catch let error as Gemma4TopologyError { throw error }
        catch { throw Gemma4TopologyError.invalidConfiguration(error.localizedDescription) }
    }
}

extension Gemma4LayerTopology: Codable {
    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfig = "text_config"
        case numHiddenLayers = "num_hidden_layers"
        case numKVSharedLayers = "num_kv_shared_layers"
        case attentionKEqV = "attention_k_eq_v"
        case slidingWindowPattern = "sliding_window_pattern"
        case layerTypes = "layer_types"
        case enableMoEBlock = "enable_moe_block"
        case numExperts = "num_experts"
        case topKExperts = "top_k_experts"
        case hiddenSize = "hidden_size"
    }

    public init(from decoder: Decoder) throws {
        let root = try decoder.container(keyedBy: CodingKeys.self)
        let hasNested = try root.contains(.textConfig) && !root.decodeNil(forKey: .textConfig)
        let text = try hasNested ? root.nestedContainer(keyedBy: CodingKeys.self, forKey: .textConfig) : root
        let textType = try hasNested ? text.decodeIfPresent(String.self, forKey: .modelType) : nil
        let resolvedType = try Self.validateModelTypes(rootType: root.decodeIfPresent(String.self, forKey: .modelType), textType: textType)
        guard let layers = try text.decodeIfPresent(Int.self, forKey: .numHiddenLayers),
              let hidden = try text.decodeIfPresent(Int.self, forKey: .hiddenSize) else {
            throw Gemma4TopologyError.invalidConfiguration("missing num_hidden_layers or hidden_size")
        }
        let parsedTypes = try Self.parseLayerTypes(text.decodeIfPresent([String].self, forKey: .layerTypes), expectedCount: layers)
        let pattern = try text.decodeIfPresent(Int.self, forKey: .slidingWindowPattern)
            ?? (parsedTypes?.firstIndex(of: .fullAttention).map { $0 + 1 } ?? 5)
        var topology = try Gemma4LayerTopology(
            numHiddenLayers: layers, hiddenSize: hidden,
            numKVSharedLayers: text.decodeIfPresent(Int.self, forKey: .numKVSharedLayers) ?? 0,
            attentionKEqV: text.decodeIfPresent(Bool.self, forKey: .attentionKEqV) ?? false,
            slidingWindowPattern: pattern, layerTypes: parsedTypes
        )
        topology.modelType = resolvedType
        topology.enableMoEBlock = try text.decodeIfPresent(Bool.self, forKey: .enableMoEBlock) ?? false
        if topology.enableMoEBlock {
            topology.numExperts = try text.decodeIfPresent(Int.self, forKey: .numExperts)
            topology.topKExperts = try text.decodeIfPresent(Int.self, forKey: .topKExperts)
        }
        self = topology
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
        try c.encode(numKVSharedLayers, forKey: .numKVSharedLayers)
        try c.encode(attentionKEqV, forKey: .attentionKEqV)
        try c.encode(slidingWindowPattern, forKey: .slidingWindowPattern)
        try c.encode(layerTypes, forKey: .layerTypes)
        try c.encode(enableMoEBlock, forKey: .enableMoEBlock)
        try c.encodeIfPresent(numExperts, forKey: .numExperts)
        try c.encodeIfPresent(topKExperts, forKey: .topKExperts)
        try c.encode(hiddenSize, forKey: .hiddenSize)
    }

    private static func validateModelTypes(rootType: String?, textType: String?) throws(Gemma4TopologyError) -> String {
        if let rootType, !supportedModelTypes.contains(rootType.lowercased()) { throw .unsupportedModelType(rootType) }
        if let textType, !supportedModelTypes.contains(textType.lowercased()) { throw .unsupportedModelType(textType) }
        guard let effective = (rootType ?? textType)?.lowercased(), supportedModelTypes.contains(effective) else {
            throw .unsupportedModelType(nil)
        }
        return effective
    }

    private static func parseLayerTypes(_ raw: [String]?, expectedCount: Int) throws(Gemma4TopologyError) -> [Gemma4AttentionLayerKind]? {
        guard let raw else { return nil }
        guard raw.count == expectedCount else {
            throw .invalidConfiguration("layer_types count \(raw.count) != num_hidden_layers \(expectedCount)")
        }
        var parsed: [Gemma4AttentionLayerKind] = []
        for item in raw {
            guard let kind = Gemma4AttentionLayerKind.parse(item) else {
                throw .invalidConfiguration("unknown Gemma 4 attention layer type '\(item)'")
            }
            parsed.append(kind)
        }
        return parsed
    }
}

public struct Gemma4ArchitectureSummary: Sendable, Codable, Equatable {
    public let topology: Gemma4LayerTopology
    public let tier: Gemma4SelfRewriteTier
    public let fullAttentionLayerCount: Int
    public let slidingAttentionLayerCount: Int
    public let kvDonors: [Gemma4KVDonorInfo]
    public let kEqVLayers: [Int]
    public let estimatedParameterCount: Double
    public var owningLayerCount: Int { topology.owningLayerCount }
    public var maxKVDonorBlastRadius: Int { kvDonors.map(\.affectedLayerCount).max() ?? 1 }
    public var requiresExternalSurgeon: Bool { tier == .trackBSurgeonOnly }

    public init(topology: Gemma4LayerTopology) {
        self.topology = topology
        tier = topology.selfRewriteTier
        fullAttentionLayerCount = topology.layerTypes.count(where: { $0 == .fullAttention })
        slidingAttentionLayerCount = topology.layerTypes.count(where: { $0 == .slidingAttention })
        kvDonors = topology.kvDonors.values.sorted { $0.donorLayer < $1.donorLayer }
        kEqVLayers = topology.kEqVLayers
        estimatedParameterCount = topology.estimatedParameterCount
    }
}

public enum QuantizedLayerKind: String, Sendable, Codable, Equatable, CaseIterable {
    case denseFloat = "dense_float"
    case affineQuantized = "affine_quantized"
    case macaqQuantized = "macaq_quantized"
    case nf4Quantized = "nf4_quantized"
    case nvfp4GlobalScale = "nvfp4_global_scale"
    case smallMQuantized = "small_m_quantized"
    case routedMoESwitch = "routed_moe_switch"
    public var isQuantized: Bool { self != .denseFloat }

    public static func infer(fromFormat format: String) -> QuantizedLayerKind {
        let lower = format.lowercased()
        let table: [(String, QuantizedLayerKind)] = [
            ("switch", .routedMoESwitch), ("macaq", .macaqQuantized), ("nvfp4", .nvfp4GlobalScale),
            ("nf4", .nf4Quantized), ("smallm", .smallMQuantized), ("affine", .affineQuantized),
            ("-bit", .affineQuantized), ("quant", .affineQuantized),
        ]
        return table.first { lower.contains($0.0) }?.1 ?? .denseFloat
    }
}

public enum EditOpExactness: String, Sendable, Codable, Equatable {
    case exact
    case requantizationLossy = "requantization_lossy"
}

public struct Gemma4EditPolicy: Sendable, Codable, Equatable {
    public let allowLossyRequantization: Bool
    public let maxBlastRadiusLayers: Int
    public let allowKVDonorEdits: Bool
    public let allowKEqVEdits: Bool
    public static let strict = Gemma4EditPolicy()
    public static let permissive = Gemma4EditPolicy(allowLossyRequantization: true, maxBlastRadiusLayers: 1024, allowKVDonorEdits: true, allowKEqVEdits: true)

    public init(allowLossyRequantization: Bool = false, maxBlastRadiusLayers: Int = 1, allowKVDonorEdits: Bool = false, allowKEqVEdits: Bool = false) {
        self.allowLossyRequantization = allowLossyRequantization
        self.maxBlastRadiusLayers = max(1, maxBlastRadiusLayers)
        self.allowKVDonorEdits = allowKVDonorEdits
        self.allowKEqVEdits = allowKEqVEdits
    }

    public func gated(by report: Control0RoundTripReport) -> Gemma4EditPolicy {
        Gemma4EditPolicy(
            allowLossyRequantization: report.recommendExactOpsOnly ? false : allowLossyRequantization,
            maxBlastRadiusLayers: maxBlastRadiusLayers, allowKVDonorEdits: allowKVDonorEdits, allowKEqVEdits: allowKEqVEdits
        )
    }
}

public struct Gemma4EditSafetyAssessment: Sendable, Codable, Equatable {
    public let opKind: String
    public let target: String
    public let layerIndex: Int?
    public let layerKind: QuantizedLayerKind
    public let blastRadiusLayers: Int
    public let affectsSharedKVDonors: Bool
    public let affectsKEqV: Bool
    public let affectsRoutedExperts: Bool
    public let exactness: EditOpExactness
    public let warnings: [String]
    public let rejectionReasons: [String]
    public let admitted: Bool
}

public struct Gemma4BatchSafetyReport: Sendable, Codable, Equatable {
    public let assessments: [Gemma4EditSafetyAssessment]
    public let worstBlastRadiusLayers: Int
    public let totalLossyOps: Int
    public let rejectedOpIndices: [Int]
    public var allAdmitted: Bool { rejectedOpIndices.isEmpty }
    public var rejectedOps: [Gemma4EditSafetyAssessment] { rejectedOpIndices.compactMap { $0 < assessments.count ? assessments[$0] : nil } }

    public var markdownRiskTable: String {
        var lines = ["| # | Op | Target | Layer Kind | Blast Radius | Flags | Exactness | Status |", "|---:|---|---|---|---:|---|---|---|"]
        for (idx, item) in assessments.enumerated() {
            let flags = [(item.affectsSharedKVDonors, "KV-donor"), (item.affectsKEqV, "K=V"), (item.affectsRoutedExperts, "MoE")].compactMap { $0.0 ? $0.1 : nil }
            lines.append("| \(idx) | \(item.opKind) | \(item.target) | \(item.layerKind.rawValue) | \(item.blastRadiusLayers) | \(flags.isEmpty ? "none" : flags.joined(separator: ",")) | \(item.exactness.rawValue) | \(item.admitted ? "ADMITTED" : "REJECTED") |")
        }
        lines.append("")
        lines.append("Summary: \(assessments.count) ops, worst blast radius \(worstBlastRadiusLayers) layers, \(totalLossyOps) lossy op(s), \(rejectedOpIndices.count) rejected op(s).")
        return lines.joined(separator: "\n")
    }
}

public enum Gemma4TopologyGuard {
    private static let routedExpertSegments: Set<String> = ["experts", "switch_glu", "switch_mlp", "router", "moe"]

    private struct TopologyImpact {
        let layerIndex: Int?
        let affectsRoutedExperts: Bool
        var blastRadius = 1
        var affectsSharedKVDonors = false
        var affectsKEqV = false
        var warnings: [String] = []
        var rejections: [String] = []
    }

    public static func exactness(of op: EditOp, on layerKind: QuantizedLayerKind) -> EditOpExactness {
        switch op {
        case .rank1Damp, .rank1, .shift, .shiftMatched: .exact
        case .clip, .rows: layerKind == .denseFloat ? .exact : .requantizationLossy
        }
    }

    public static func opKindLabel(_ op: EditOp) -> String {
        switch op {
        case .rank1Damp: "rank1_damp"
        case .rank1: "rank1"
        case .shift: "shift"
        case .shiftMatched: "shift_matched"
        case .clip: "clip"
        case .rows: "rows"
        }
    }

    public static func assess(
        op: EditOp, topology: Gemma4LayerTopology, layerKind: QuantizedLayerKind = .denseFloat, policy: Gemma4EditPolicy = .strict
    ) -> Gemma4EditSafetyAssessment {
        let target = op.targetName
        let kindLabel = opKindLabel(op)
        let opExactness = exactness(of: op, on: layerKind)
        var impact = analyzeTopology(target: target, topology: topology, layerKind: layerKind, policy: policy)
        if opExactness == .requantizationLossy {
            impact.warnings.append("\(kindLabel) on \(layerKind.rawValue) incurs Control-0 dequantize-repack quantization floor")
            if !policy.allowLossyRequantization { impact.rejections.append("lossy requantization op '\(kindLabel)' disallowed on \(layerKind.rawValue)") }
        }
        return Gemma4EditSafetyAssessment(
            opKind: kindLabel, target: target, layerIndex: impact.layerIndex, layerKind: layerKind,
            blastRadiusLayers: impact.blastRadius, affectsSharedKVDonors: impact.affectsSharedKVDonors,
            affectsKEqV: impact.affectsKEqV, affectsRoutedExperts: impact.affectsRoutedExperts,
            exactness: opExactness, warnings: impact.warnings, rejectionReasons: impact.rejections,
            admitted: impact.rejections.isEmpty
        )
    }

    public static func assessBatch(
        ops: [EditOp], topology: Gemma4LayerTopology, layerKinds: [String: QuantizedLayerKind] = [:],
        defaultLayerKind: QuantizedLayerKind = .denseFloat, policy: Gemma4EditPolicy = .strict
    ) -> Gemma4BatchSafetyReport {
        var assessments: [Gemma4EditSafetyAssessment] = []
        var worstRadius = 0
        var lossyCount = 0
        var rejectedIndices: [Int] = []
        for (idx, op) in ops.enumerated() {
            let kind = resolveLayerKind(for: op.targetName, layerKinds: layerKinds, defaultKind: defaultLayerKind)
            let item = assess(op: op, topology: topology, layerKind: kind, policy: policy)
            assessments.append(item)
            worstRadius = max(worstRadius, item.blastRadiusLayers)
            if item.exactness == .requantizationLossy { lossyCount += 1 }
            if !item.admitted { rejectedIndices.append(idx) }
        }
        return Gemma4BatchSafetyReport(assessments: assessments, worstBlastRadiusLayers: worstRadius, totalLossyOps: lossyCount, rejectedOpIndices: rejectedIndices)
    }

    private static func analyzeTopology(target: String, topology: Gemma4LayerTopology, layerKind: QuantizedLayerKind, policy: Gemma4EditPolicy) -> TopologyImpact {
        let parts = target.split(separator: ".").map { $0.lowercased() }
        let layerIndex = parts.firstIndex(of: "layers").flatMap { $0 + 1 < parts.count ? Int(parts[$0 + 1]) : nil }
        let affectsRouted = layerKind == .routedMoESwitch || parts.contains(where: routedExpertSegments.contains)
        var impact = TopologyImpact(layerIndex: layerIndex, affectsRoutedExperts: affectsRouted)
        if let layer = layerIndex { checkLayerImpact(layer: layer, parts: parts, topology: topology, policy: policy, impact: &impact) }
        if affectsRouted {
            impact.warnings.append("targets routed MoE weights (\(topology.numExperts.map { "\($0) experts" } ?? "routed MoE")); verify routing balance")
        }
        return impact
    }

    private static func checkLayerImpact(layer: Int, parts: [String], topology: Gemma4LayerTopology, policy: Gemma4EditPolicy, impact: inout TopologyImpact) {
        if layer < 0 || layer >= topology.numHiddenLayers {
            let msg = "target layer \(layer) is out of bounds for topology with \(topology.numHiddenLayers) layers"
            impact.warnings.append(msg)
            impact.rejections.append(msg)
            return
        }
        let isKProj = parts.contains("k_proj")
        if (isKProj || parts.contains("v_proj")), let donor = topology.kvDonors[layer] {
            impact.affectsSharedKVDonors = true
            impact.blastRadius = donor.affectedLayerCount
            let list = donor.sharedRecipientLayers.map(String.init).joined(separator: ",")
            impact.warnings.append("layer \(layer) is a KV donor feeding shared layers [\(list)] (blast radius \(donor.affectedLayerCount))")
            if !policy.allowKVDonorEdits { impact.rejections.append("KV-sharing donor edit disallowed by policy on layer \(layer)") }
        }
        if impact.blastRadius > policy.maxBlastRadiusLayers {
            impact.rejections.append("blast radius \(impact.blastRadius) exceeds policy limit \(policy.maxBlastRadiusLayers)")
        }
        if isKProj, topology.isKEqVLayer(layer) {
            impact.affectsKEqV = true
            impact.warnings.append("layer \(layer) uses attention_k_eq_v; editing k_proj mutates both Keys and Values")
            if !policy.allowKEqVEdits { impact.rejections.append("attention_k_eq_v edit disallowed by policy on layer \(layer)") }
        }
    }

    private static func resolveLayerKind(for target: String, layerKinds: [String: QuantizedLayerKind], defaultKind: QuantizedLayerKind) -> QuantizedLayerKind {
        if let exact = layerKinds[target] { return exact }
        for suffix in [".weight", ".bias"] where target.hasSuffix(suffix) {
            if let matched = layerKinds[String(target.dropLast(suffix.count))] { return matched }
        }
        return defaultKind
    }
}

public struct Control0RoundTripSample: Sendable, Codable, Equatable {
    public let tensor: String
    public let layerKind: QuantizedLayerKind
    public let rmse: Double
    public let maxAbsError: Double
    public let itemCount: Int
    public let flippedItemCount: Int
    public var pairedOutputFlipRate: Double { itemCount > 0 ? Double(flippedItemCount) / Double(itemCount) : 0.0 }
    var isValidMetric: Bool { rmse.isFinite && rmse >= 0 && maxAbsError.isFinite && maxAbsError >= 0 }

    public init(tensor: String, layerKind: QuantizedLayerKind, rmse: Double, maxAbsError: Double, itemCount: Int = 0, flippedItemCount: Int = 0) {
        let safeItems = max(0, itemCount)
        self.tensor = tensor
        self.layerKind = layerKind
        self.rmse = rmse
        self.maxAbsError = maxAbsError
        self.itemCount = safeItems
        self.flippedItemCount = min(max(0, flippedItemCount), safeItems)
    }

    public static func fromMetrics(_ metrics: QuantizationRoundTripMetrics, layerKind: QuantizedLayerKind? = nil, itemCount: Int = 0, flippedItemCount: Int = 0) -> Control0RoundTripSample {
        Control0RoundTripSample(
            tensor: metrics.tensor, layerKind: layerKind ?? QuantizedLayerKind.infer(fromFormat: metrics.format),
            rmse: Double(metrics.rmse), maxAbsError: Double(metrics.maxAbsError), itemCount: itemCount, flippedItemCount: flippedItemCount
        )
    }
}

public struct Control0LayerSummary: Sendable, Codable, Equatable {
    public let tensor: String
    public let layerKind: QuantizedLayerKind
    public let sampleCount: Int
    public let rmse: Double
    public let maxAbsError: Double
    public let itemCount: Int
    public let flippedItemCount: Int
    public var pairedOutputFlipRate: Double { itemCount > 0 ? Double(flippedItemCount) / Double(itemCount) : 0.0 }
    func exceeds(maxRMSE: Double, maxFlipRate: Double) -> Bool { rmse > maxRMSE || pairedOutputFlipRate > maxFlipRate }
}

public struct Control0RoundTripReport: Sendable, Codable, Equatable {
    public let sampleCount: Int
    public let totalItems: Int
    public let totalFlips: Int
    public let rmse: Double
    public let maxAbsError: Double
    public let pairedOutputFlipRate: Double
    public let maxAllowedRMSE: Double
    public let maxAllowedFlipRate: Double
    public let recommendExactOpsOnly: Bool
    public let perLayer: [Control0LayerSummary]

    public var markdownSummary: String {
        var lines = ["| Tensor | Layer Kind | RMSE | Max Abs | Flips | Flip Rate |", "|---|---|---:|---:|---:|---:|"]
        for layer in perLayer {
            lines.append("| \(layer.tensor) | \(layer.layerKind.rawValue) | \(Self.fmt(layer.rmse)) | \(Self.fmt(layer.maxAbsError)) | \(layer.flippedItemCount)/\(layer.itemCount) | \(Self.pct(layer.pairedOutputFlipRate)) |")
        }
        let gate = recommendExactOpsOnly ? "EXACT_OPS_ONLY" : "LOSSY_OPS_ALLOWED"
        lines.append("")
        lines.append("Control-0 Verdict: \(gate) (rmse=\(Self.fmt(rmse)), maxAbs=\(Self.fmt(maxAbsError)), flips=\(totalFlips)/\(totalItems) [\(Self.pct(pairedOutputFlipRate))]).")
        return lines.joined(separator: "\n")
    }

    public static func evaluate(
        samples: [Control0RoundTripSample], maxAllowedRMSE: Double = 0.01, maxAllowedFlipRate: Double = 0.01,
        overallItemCount: Int? = nil, overallFlippedCount: Int? = nil
    ) -> Control0RoundTripReport {
        let grouped = Dictionary(grouping: samples, by: \.tensor)
        var hasInvalid = false
        let perLayer = grouped.keys.sorted().map { summarizeLayer(tensor: $0, samples: grouped[$0] ?? [], hasInvalidMetric: &hasInvalid) }
        let valid = samples.filter(\.isValidMetric)
        let overallRMSE = rms(valid)
        let overallMax = valid.map(\.maxAbsError).max() ?? 0.0
        let totalItems = overallItemCount.map { max(0, $0) } ?? perLayer.reduce(0) { $0 + $1.itemCount }
        let totalFlips = overallFlippedCount.map { min(max(0, $0), totalItems) } ?? perLayer.reduce(0) { $0 + $1.flippedItemCount }
        let flipRate = totalItems > 0 ? Double(totalFlips) / Double(totalItems) : 0.0
        let layerExceeds = perLayer.contains { $0.exceeds(maxRMSE: maxAllowedRMSE, maxFlipRate: maxAllowedFlipRate) }
        let exactOnly = hasInvalid || overallRMSE > maxAllowedRMSE || flipRate > maxAllowedFlipRate || layerExceeds
        return Control0RoundTripReport(
            sampleCount: samples.count, totalItems: totalItems, totalFlips: totalFlips, rmse: overallRMSE,
            maxAbsError: overallMax, pairedOutputFlipRate: flipRate, maxAllowedRMSE: maxAllowedRMSE,
            maxAllowedFlipRate: maxAllowedFlipRate, recommendExactOpsOnly: exactOnly, perLayer: perLayer
        )
    }

    private static func summarizeLayer(tensor: String, samples: [Control0RoundTripSample], hasInvalidMetric: inout Bool) -> Control0LayerSummary {
        let valid = samples.filter(\.isValidMetric)
        if valid.count != samples.count { hasInvalidMetric = true }
        return Control0LayerSummary(
            tensor: tensor, layerKind: samples.first?.layerKind ?? .denseFloat, sampleCount: samples.count,
            rmse: rms(valid), maxAbsError: valid.map(\.maxAbsError).max() ?? 0.0,
            itemCount: samples.reduce(0) { $0 + $1.itemCount }, flippedItemCount: samples.reduce(0) { $0 + $1.flippedItemCount }
        )
    }

    private static func rms(_ valid: [Control0RoundTripSample]) -> Double {
        valid.isEmpty ? 0.0 : sqrt(valid.reduce(0.0) { $0 + $1.rmse * $1.rmse } / Double(valid.count))
    }
    private static func fmt(_ value: Double) -> String { String(format: "%.5f", value) }
    private static func pct(_ rate: Double) -> String { String(format: "%.2f%%", rate * 100.0) }
}
