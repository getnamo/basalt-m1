import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum DynamicKernelKind: String, Sendable, Equatable, Codable, Hashable, CaseIterable {
    case denseLinear = "dense_linear"
    case affineQuantized = "affine_quantized"
    case mxfp4 = "mxfp4"
    case nvfp4 = "nvfp4"
    case macaq = "macaq"
    case flatQuant = "flat_quant"
    case lirQuant = "lir_quant"
    case fusedMoERouter = "fused_moe_router"
    case gatedDeltaFastPath = "gated_delta_fast_path"
    case mlaLatent = "mla_latent"
    case standardAttention = "standard_attention"
    case zeroCenteredRMSNorm = "zero_centered_rms_norm"
    case rmsNorm = "rms_norm"
    case layerNorm = "layer_norm"
}

public struct DynamicBindingQuantization: Sendable, Equatable, Codable, Hashable {
    public let scheme: QuantizationSchemeKind
    public let bits: Int?
    public let groupSize: Int?

    public static let none = DynamicBindingQuantization(scheme: .none)

    public init(scheme: QuantizationSchemeKind, bits: Int? = nil, groupSize: Int? = nil) {
        self.scheme = scheme
        self.bits = bits
        self.groupSize = groupSize
    }
}

public struct DynamicKernelBindingTarget: Sendable, Equatable, Codable, Hashable {
    public let modulePath: String
    public let layerIndex: Int?
    public let selectedKernel: DynamicKernelKind
    public let quantization: DynamicBindingQuantization
    public let reason: String

    public var quantizationScheme: QuantizationSchemeKind { quantization.scheme }
    public var bits: Int? { quantization.bits }
    public var groupSize: Int? { quantization.groupSize }

    public init(
        modulePath: String,
        layerIndex: Int? = nil,
        selectedKernel: DynamicKernelKind,
        quantization: DynamicBindingQuantization = .none,
        reason: String
    ) {
        self.modulePath = modulePath
        self.layerIndex = layerIndex
        self.selectedKernel = selectedKernel
        self.quantization = quantization
        self.reason = reason
    }
}

public struct DynamicKernelBindingReport: Sendable, Equatable, Codable {
    public let targets: [DynamicKernelBindingTarget]
    public let activeTowers: [TowerModality]
    public let skippedTowers: [TowerModality]
    public let coldExpertLayers: [Int]
    public let summaryByKernel: [String: Int]

    public init(
        targets: [DynamicKernelBindingTarget],
        activeTowers: [TowerModality] = [],
        skippedTowers: [TowerModality] = [],
        coldExpertLayers: [Int] = []
    ) {
        let sortedTargets = targets.sorted { $0.modulePath < $1.modulePath }
        self.targets = sortedTargets
        self.activeTowers = activeTowers.sorted { $0.rawValue < $1.rawValue }
        self.skippedTowers = skippedTowers.sorted { $0.rawValue < $1.rawValue }
        self.coldExpertLayers = coldExpertLayers.sorted()
        var counts: [String: Int] = [:]
        for item in sortedTargets {
            counts[item.selectedKernel.rawValue, default: 0] += 1
        }
        self.summaryByKernel = counts
    }

    public func explain() -> String {
        var lines: [String] = []
        let summaryParts = summaryByKernel.keys.sorted().map { "\($0)=\(summaryByKernel[$0] ?? 0)" }
        lines.append("DynamicKernelBindingReport targets=\(targets.count) summary=[\(summaryParts.joined(separator: ", "))]")
        if !activeTowers.isEmpty || !skippedTowers.isEmpty {
            let active = activeTowers.map(\.rawValue).joined(separator: ",")
            let skipped = skippedTowers.map(\.rawValue).joined(separator: ",")
            lines.append("Towers active=[\(active)] skipped=[\(skipped)]")
        }
        if !coldExpertLayers.isEmpty {
            lines.append("LazyMoE coldExpertLayers=[\(coldExpertLayers.map(String.init).joined(separator: ","))]")
        }
        for target in targets {
            let b = target.bits.map { " bits=\($0)" } ?? ""
            let g = target.groupSize.map { " group=\($0)" } ?? ""
            lines.append("  \(target.modulePath) -> \(target.selectedKernel.rawValue) [\(target.quantizationScheme.rawValue)\(b)\(g)]: \(target.reason)")
        }
        return lines.joined(separator: "\n")
    }
}

public struct DynamicKernelBindingOptions: Sendable, Equatable {
    public var preferFusedMoERouter: Bool
    public var preferGatedDeltaFastPath: Bool
    public var activeTowers: Set<TowerModality>
    public var lazyMoEExperts: Bool
    public var warmExpertIndicesByLayer: [Int: Set<Int>]
    package var macaqSpecs: [String: MACaQLayerSpec] = [:]
    package var flatQuantSpecs: [String: FlatQuantLayerSpec] = [:]
    package var lirQuantSpecs: [String: LIRQuantLayerSpec] = [:]

    public init(
        preferFusedMoERouter: Bool = true,
        preferGatedDeltaFastPath: Bool = true,
        activeTowers: Set<TowerModality> = [],
        lazyMoEExperts: Bool = false,
        warmExpertIndicesByLayer: [Int: Set<Int>] = [:]
    ) {
        self.preferFusedMoERouter = preferFusedMoERouter
        self.preferGatedDeltaFastPath = preferGatedDeltaFastPath
        self.activeTowers = activeTowers
        self.lazyMoEExperts = lazyMoEExperts
        self.warmExpertIndicesByLayer = warmExpertIndicesByLayer
    }

    public static let `default` = DynamicKernelBindingOptions()
}

public struct DynamicRuntimeHints: Sendable, Equatable {
    public var queryPreAttnScalar: Float?
    public var ropeLocalBaseFreq: Float?
    public var embedScale: Float?
    public var ropeScaling: [String: StringOrNumber]?
    public var routedScalingFactor: Float?
    public var moeGroupCount: Int?
    public var moeTopKGroup: Int?

    public init() {}

    public static func from(config: ConfigSnapshot?, spec: InferredModelSpec) -> DynamicRuntimeHints {
        var hints = DynamicRuntimeHints()
        let zeroCenteredScale = (spec.norms.hasZeroCenteredNorm && spec.norms.hasPreFeedforwardNorm)
            ? Float(spec.dimensions.dModel).squareRoot()
            : nil
        guard let config else {
            hints.embedScale = zeroCenteredScale
            return hints
        }
        let tc = config.rawFields["text_config"]?.objectValue ?? [:]
        hints.queryPreAttnScalar = firstDouble(["query_pre_attn_scalar"], primary: config.rawFields, fallback: tc).map(Float.init)
        hints.ropeLocalBaseFreq = firstDouble(["rope_local_base_freq"], primary: config.rawFields, fallback: tc).map(Float.init)
        hints.embedScale = firstDouble(["embed_scale"], primary: config.rawFields, fallback: tc).map(Float.init) ?? zeroCenteredScale
        hints.routedScalingFactor = firstDouble(["routed_scaling_factor"], primary: config.rawFields, fallback: tc).map(Float.init)
        hints.moeGroupCount = firstInt(["n_group"], primary: config.rawFields, fallback: tc)
        hints.moeTopKGroup = firstInt(["topk_group"], primary: config.rawFields, fallback: tc)
        hints.ropeScaling = firstObject(["rope_parameters", "rope_scaling"], primary: config.rawFields, fallback: tc).map(convertStringOrNumberMap)
        return hints
    }
}

extension DynamicRuntimeHints {
    private static func firstValue(
        _ keys: [String], primary: [String: TopologyConfigValue], fallback: [String: TopologyConfigValue]
    ) -> TopologyConfigValue? {
        for key in keys {
            if let value = primary[key] { return value }
            if let value = fallback[key] { return value }
        }
        return nil
    }

    private static func firstDouble(
        _ keys: [String], primary: [String: TopologyConfigValue], fallback: [String: TopologyConfigValue]
    ) -> Double? {
        firstValue(keys, primary: primary, fallback: fallback)?.doubleValue
    }

    private static func firstInt(
        _ keys: [String], primary: [String: TopologyConfigValue], fallback: [String: TopologyConfigValue]
    ) -> Int? {
        firstValue(keys, primary: primary, fallback: fallback)?.intValue
    }

    private static func firstObject(
        _ keys: [String], primary: [String: TopologyConfigValue], fallback: [String: TopologyConfigValue]
    ) -> [String: TopologyConfigValue]? {
        firstValue(keys, primary: primary, fallback: fallback)?.objectValue
    }

    private static func convertStringOrNumberMap(_ obj: [String: TopologyConfigValue]) -> [String: StringOrNumber] {
        var out: [String: StringOrNumber] = [:]
        for (key, val) in obj {
            switch val {
            case .string(let s): out[key] = .string(s)
            case .int(let i): out[key] = .int(i)
            case .double(let d): out[key] = .float(Float(d))
            case .bool(let b): out[key] = .bool(b)
            case .array(let arr):
                let ints = arr.compactMap(\.intValue)
                if ints.count == arr.count {
                    out[key] = .ints(ints)
                } else {
                    let floats = arr.compactMap(\.doubleValue).map(Float.init)
                    if floats.count == arr.count { out[key] = .floats(floats) }
                }
            default: break
            }
        }
        return out
    }
}

public struct DynamicLayerComponents: Sendable, Equatable {
    public let attention: AttentionSpec?
    public let recurrence: RecurrenceSpec?
    public let mlp: MLPSpec?
    public let moe: MoESpec?

    public init(attention: AttentionSpec?, recurrence: RecurrenceSpec?, mlp: MLPSpec?, moe: MoESpec?) {
        self.attention = attention
        self.recurrence = recurrence
        self.mlp = mlp
        self.moe = moe
    }
}

public struct DynamicLayerNormConfig: Sendable, Equatable {
    public let kind: NormKind
    public let sites: Set<NormSite>
    public let eps: Float

    public init(kind: NormKind, sites: Set<NormSite>, eps: Float) {
        self.kind = kind
        self.sites = sites
        self.eps = eps
    }
}

public struct DynamicLayerPlan: Sendable, Equatable {
    public let layerIndex: Int
    public let architecture: LayerArchitectureSpec
    public let components: DynamicLayerComponents
    public let normConfig: DynamicLayerNormConfig
    public let effectiveHeadDim: Int
    public let effectiveIntermediateSize: Int

    public var attention: AttentionSpec? { components.attention }
    public var recurrence: RecurrenceSpec? { components.recurrence }
    public var mlp: MLPSpec? { components.mlp }
    public var moe: MoESpec? { components.moe }
    public var isSlidingWindow: Bool { architecture.isSlidingWindow }
    public var normKind: NormKind { normConfig.kind }
    public var normSites: Set<NormSite> { normConfig.sites }
    public var normEps: Float { normConfig.eps }

    public init(
        layerIndex: Int,
        architecture: LayerArchitectureSpec,
        components: DynamicLayerComponents,
        normConfig: DynamicLayerNormConfig,
        effectiveHeadDim: Int,
        effectiveIntermediateSize: Int
    ) {
        self.layerIndex = layerIndex
        self.architecture = architecture
        self.components = components
        self.normConfig = normConfig
        self.effectiveHeadDim = effectiveHeadDim
        self.effectiveIntermediateSize = effectiveIntermediateSize
    }
}

public struct DynamicGraphPlan: Sendable, Equatable {
    public let spec: InferredModelSpec
    public let hints: DynamicRuntimeHints
    public let layers: [DynamicLayerPlan]
    public let activeTowers: [MultimodalTowerSpec]
    public let inactiveTowers: [MultimodalTowerSpec]
    public let dModel: Int
    public let vocabSize: Int
    public let tieWordEmbeddings: Bool
    public let finalLogitSoftcapping: Float?
    public let embedScale: Float?

    public static func compile(
        from spec: InferredModelSpec,
        config: ConfigSnapshot? = nil,
        activeTowers: Set<TowerModality> = [],
        sourcePath: String = "<inferred>"
    ) throws(BasaltError) -> DynamicGraphPlan {
        _ = try spec.validateFailClosed(sourcePath: sourcePath)
        let dModel = spec.dimensions.dModel
        guard dModel > 0 else {
            throw .modelConfigurationInvalid(path: sourcePath, reason: "DynamicGraph requires positive dModel")
        }
        guard !spec.layerSchedule.isEmpty else {
            throw .modelConfigurationInvalid(path: sourcePath, reason: "DynamicGraph requires non-empty layerSchedule")
        }
        let vocab = spec.dimensions.vocabSize ?? 0
        guard vocab > 0 else {
            throw .modelConfigurationInvalid(path: sourcePath, reason: "DynamicGraph requires positive vocabSize")
        }
        let hints = DynamicRuntimeHints.from(config: config, spec: spec)
        let layers = try buildLayerPlans(spec: spec, dModel: dModel, sourcePath: sourcePath)
        let active = spec.multimodalTowers.filter { activeTowers.contains($0.modality) }
        let inactive = spec.multimodalTowers.filter { !activeTowers.contains($0.modality) }
        let tied = spec.dimensions.tieWordEmbeddings ?? !spec.embeddingsAndHead.hasLMHead
        return DynamicGraphPlan(
            spec: spec, hints: hints, layers: layers, activeTowers: active, inactiveTowers: inactive,
            dModel: dModel, vocabSize: vocab, tieWordEmbeddings: tied,
            finalLogitSoftcapping: spec.dimensions.finalLogitSoftcapping.map(Float.init),
            embedScale: hints.embedScale
        )
    }
}

extension DynamicGraphPlan {
    private static func buildLayerPlans(
        spec: InferredModelSpec,
        dModel: Int,
        sourcePath: String
    ) throws(BasaltError) -> [DynamicLayerPlan] {
        let ordered = spec.layerSchedule.sorted { $0.layerIndex < $1.layerIndex }
        var out: [DynamicLayerPlan] = []
        out.reserveCapacity(ordered.count)
        for item in ordered {
            out.append(try makeLayerPlan(item: item, spec: spec, dModel: dModel, sourcePath: sourcePath))
        }
        return out
    }

    private static func makeLayerPlan(
        item: LayerArchitectureSpec,
        spec: InferredModelSpec,
        dModel: Int,
        sourcePath: String
    ) throws(BasaltError) -> DynamicLayerPlan {
        let components = try validatedLayerComponents(item: item, spec: spec, sourcePath: sourcePath)
        let baseInter = spec.mlp?.intermediateSize ?? spec.dimensions.intermediateSize ?? (dModel * 4)
        let inter = (spec.mlp?.hasDoubleWideLayers == true && item.isKVShared) ? baseInter * 2 : baseInter
        let headDim = item.headDim ?? components.attention?.headDim ?? max(1, dModel / max(1, components.attention?.nHeads ?? 1))
        let normKind = item.normKind == .unknown ? spec.norms.primaryNorm : item.normKind
        return DynamicLayerPlan(
            layerIndex: item.layerIndex,
            architecture: item,
            components: components,
            normConfig: DynamicLayerNormConfig(kind: normKind, sites: spec.norms.placements, eps: Float(spec.norms.eps ?? 1e-5)),
            effectiveHeadDim: headDim,
            effectiveIntermediateSize: inter
        )
    }

    private static func validatedLayerComponents(
        item: LayerArchitectureSpec,
        spec: InferredModelSpec,
        sourcePath: String
    ) throws(BasaltError) -> DynamicLayerComponents {
        let idx = item.layerIndex
        let needsAttn = item.mixerKind == .attention || item.mixerKind == .hybridParallel
        let needsRec = item.mixerKind == .recurrence || item.mixerKind == .hybridParallel
        let attn = needsAttn ? spec.attention : nil
        let rec = needsRec ? spec.recurrence : nil
        if needsAttn && attn == nil {
            throw .modelConfigurationInvalid(path: sourcePath, reason: "layer \(idx) requires AttentionSpec")
        }
        if needsRec && rec == nil {
            throw .modelConfigurationInvalid(path: sourcePath, reason: "layer \(idx) requires RecurrenceSpec")
        }
        let moe = item.isMoE ? spec.moe : nil
        if item.isMoE && moe == nil {
            throw .modelConfigurationInvalid(path: sourcePath, reason: "MoE layer \(idx) requires MoESpec")
        }
        return DynamicLayerComponents(attention: attn, recurrence: rec, mlp: item.isMoE ? nil : spec.mlp, moe: moe)
    }
}

public protocol HiddenStateTap: AnyObject {
    var tappedLayerIndices: Set<Int> { get }
    var capturesAllLayers: Bool { get }
    func didProduceHiddenState(_ hiddenStates: MLXArray, layerIndex: Int)
    func didProduceFinalHiddenState(_ hiddenStates: MLXArray)
}

extension HiddenStateTap {
    public var capturesAllLayers: Bool { false }
    public func didProduceFinalHiddenState(_ hiddenStates: MLXArray) {}
}

public final class BufferedHiddenStateTap: HiddenStateTap {
    public let tappedLayerIndices: Set<Int>
    public let capturesAllLayers: Bool
    public var layerStates: [Int: MLXArray] = [:]
    public var finalHiddenState: MLXArray?

    public init(tappedLayerIndices: Set<Int> = [], capturesAllLayers: Bool = false) {
        self.tappedLayerIndices = tappedLayerIndices
        self.capturesAllLayers = capturesAllLayers
    }

    public func didProduceHiddenState(_ hiddenStates: MLXArray, layerIndex: Int) {
        if capturesAllLayers || tappedLayerIndices.contains(layerIndex) {
            layerStates[layerIndex] = hiddenStates
        }
    }

    public func didProduceFinalHiddenState(_ hiddenStates: MLXArray) {
        finalHiddenState = hiddenStates
    }

    public func reset() {
        layerStates.removeAll(keepingCapacity: true)
        finalHiddenState = nil
    }
}

public enum DraftHeadArchitecture: String, Sendable, Equatable {
    case eagle3
    case specTrOT = "spec_tr_ot"
}

public protocol DraftHeadBinding: AnyObject {
    var architecture: DraftHeadArchitecture { get }
    var requiredTapLayers: Set<Int> { get }
    func draftTopKCandidates(
        hiddenStates: [Int: MLXArray],
        finalHiddenState: MLXArray,
        k: Int
    ) throws(BasaltError) -> (tokens: MLXArray, logits: MLXArray)
}

package final class EAGLE3DraftHeadBinding: DraftHeadBinding {
    package let architecture: DraftHeadArchitecture = .eagle3
    package let head: EAGLE3FusionHead

    package init(head: EAGLE3FusionHead) {
        self.head = head
    }

    package var requiredTapLayers: Set<Int> {
        [head.tapConfig.lowLayer, head.tapConfig.midLayer, head.tapConfig.highLayer]
    }

    package func draftTopKCandidates(
        hiddenStates: [Int: MLXArray],
        finalHiddenState: MLXArray,
        k: Int
    ) throws(BasaltError) -> (tokens: MLXArray, logits: MLXArray) {
        let cfg = head.tapConfig
        guard let low = hiddenStates[cfg.lowLayer],
              let mid = hiddenStates[cfg.midLayer],
              let high = hiddenStates[cfg.highLayer] else {
            throw .invalidRequestStructure(
                details: "EAGLE-3 draft head requires tapped layers [\(cfg.lowLayer), \(cfg.midLayer), \(cfg.highLayer)]"
            )
        }
        return head.topKCandidates(low: low, mid: mid, high: high, k: k)
    }
}

package final class SpecTrDraftHeadBinding: DraftHeadBinding {
    package let architecture: DraftHeadArchitecture = .specTrOT
    package let requiredTapLayers: Set<Int>
    package let draftHead: Linear
    package let tapLayerIndex: Int?
    package let temperature: Float
    package let seed: UInt32

    package init(draftHead: Linear, tapLayerIndex: Int? = nil, temperature: Float = 0.0, seed: UInt32 = 42) {
        self.draftHead = draftHead
        self.tapLayerIndex = tapLayerIndex
        self.requiredTapLayers = tapLayerIndex.map { [$0] } ?? []
        self.temperature = temperature
        self.seed = seed
    }

    package func draftTopKCandidates(
        hiddenStates: [Int: MLXArray],
        finalHiddenState: MLXArray,
        k: Int
    ) throws(BasaltError) -> (tokens: MLXArray, logits: MLXArray) {
        let source: MLXArray
        if let tapLayerIndex {
            guard let tapped = hiddenStates[tapLayerIndex] else {
                throw .invalidRequestStructure(details: "SpecTr draft head requires tapped layer \(tapLayerIndex)")
            }
            source = tapped
        } else {
            source = finalHiddenState
        }
        let logits = draftHead(source)
        let vocab = logits.dim(-1)
        let clampedK = min(max(1, k), max(1, vocab))
        let topTokens = argSort(-logits, axis: -1)[.ellipsis, 0 ..< clampedK].asType(.int32)
        return (topTokens, logits)
    }

    package func verify(targetLogits: MLXArray, draftLogits: MLXArray, draftTokens: MLXArray) -> SpeculativeVerifyOutput {
        SpecTrAndResidualRaceMetal.verifyGPU(
            targetLogits: targetLogits, draftLogits: draftLogits, draftTokens: draftTokens,
            temperature: temperature, mode: .specTrOT, seed: seed
        )
    }
}

public struct DynamicDispatchTiming: Sendable, Equatable {
    public let compileDurationNs: UInt64
    public let bindDurationNs: UInt64
    public let totalAssemblyNs: UInt64

    public init(compileDurationNs: UInt64, bindDurationNs: UInt64, totalAssemblyNs: UInt64) {
        self.compileDurationNs = compileDurationNs
        self.bindDurationNs = bindDurationNs
        self.totalAssemblyNs = totalAssemblyNs
    }
}

public final class DynamicZeroCenteredRMSNorm: Module, UnaryLayer {
    @ParameterInfo(key: "weight") public var weight: MLXArray
    public let eps: Float

    public init(dimensions: Int, eps: Float = 1e-6) {
        self.eps = eps
        self._weight.wrappedValue = MLXArray.ones([dimensions])
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: 1.0 + weight, eps: eps)
    }
}

public final class DynamicGatedRMSNorm: Module {
    @ParameterInfo(key: "weight") public var weight: MLXArray
    public let eps: Float

    public init(dimensions: Int, eps: Float = 1e-6) {
        self.eps = eps
        self._weight.wrappedValue = MLXArray.ones([dimensions])
        super.init()
    }

    public func callAsFunction(_ hiddenStates: MLXArray, gate: MLXArray? = nil) -> MLXArray {
        let normed = MLXFast.rmsNorm(hiddenStates, weight: weight, eps: eps)
        guard let gate else { return normed }
        return (silu(gate.asType(.float32)) * normed.asType(.float32)).asType(hiddenStates.dtype)
    }
}

public enum DynamicNormFactory {
    public static func makeNorm(kind: NormKind, dimensions: Int, eps: Float) -> Module {
        switch kind {
        case .zeroCenteredRMSNorm: DynamicZeroCenteredRMSNorm(dimensions: dimensions, eps: eps)
        case .layerNorm: LayerNorm(dimensions: dimensions, eps: eps)
        case .gatedRMSNorm: DynamicGatedRMSNorm(dimensions: dimensions, eps: eps)
        case .rmsNorm, .adaLN, .batchNorm, .unknown: RMSNorm(dimensions: dimensions, eps: eps)
        }
    }

    public static func apply(_ norm: Module, to x: MLXArray) -> MLXArray {
        if let unary = norm as? UnaryLayer { return unary(x) }
        if let gated = norm as? DynamicGatedRMSNorm { return gated(x) }
        return x
    }
}
