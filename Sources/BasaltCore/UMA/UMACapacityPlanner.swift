import Foundation

public struct UMACapacityRequest: Sendable, Equatable {
    public var maxContextLength: Int
    public var kvPrecision: KVPrecision?
    public var prefillChunkSize: Int
    public var batchSlots: Int
    public var l2DiskCapacityBytes: Int64
    public var existingReservedBytes: Int64
    public var weightBitsOverride: Double?
    public var l0ShareRatio: Double
    public var metalOverheadOverrideBytes: Int64?

    public init(
        maxContextLength: Int = 4096,
        kvPrecision: KVPrecision? = nil,
        prefillChunkSize: Int = 512,
        batchSlots: Int = 1,
        l2DiskCapacityBytes: Int64 = 0,
        existingReservedBytes: Int64 = 0
    ) {
        self.maxContextLength = maxContextLength
        self.kvPrecision = kvPrecision
        self.prefillChunkSize = prefillChunkSize
        self.batchSlots = batchSlots
        self.l2DiskCapacityBytes = l2DiskCapacityBytes
        self.existingReservedBytes = existingReservedBytes
        self.weightBitsOverride = nil
        self.l0ShareRatio = 0.25
        self.metalOverheadOverrideBytes = nil
    }
}

public struct UMAPoolCaps: Sendable, Equatable, Codable {
    public static let defaultKVarNTileTokens = 64

    public let l0CapacityBytes: Int64
    public let l1CapacityBytes: Int64
    public let l2CapacityBytes: Int64
    public let unifiedMemoryBudgetBytes: Int64
    public let chunkTokens: Int
    public let kvarnTileCap: Int
    public let kvarnTileTokens: Int
    public let kvarnMaxTokens: Int
    public let maxAdmissibleContextTokens: Int

    public init(
        l0CapacityBytes: Int64,
        l1CapacityBytes: Int64,
        l2CapacityBytes: Int64,
        chunkTokens: Int,
        kvarnTileCap: Int,
        maxAdmissibleContextTokens: Int
    ) {
        let safeL0 = max(0, l0CapacityBytes)
        let safeL1 = max(0, l1CapacityBytes)
        self.l0CapacityBytes = safeL0
        self.l1CapacityBytes = safeL1
        self.l2CapacityBytes = max(0, l2CapacityBytes)
        self.unifiedMemoryBudgetBytes = UMACapacityPlanner.saturatingAdd(safeL0, safeL1)
        self.chunkTokens = max(1, chunkTokens)
        self.kvarnTileCap = max(0, kvarnTileCap)
        self.kvarnTileTokens = Self.defaultKVarNTileTokens
        self.kvarnMaxTokens = self.kvarnTileCap * Self.defaultKVarNTileTokens
        self.maxAdmissibleContextTokens = max(0, maxAdmissibleContextTokens)
    }

    public func tieredKVConfig(
        topology: KVMemoryTopology = .unifiedMemory,
        prefetchLookaheadLayers: Int = 1
    ) -> TieredKVConfig {
        let safeL0 = max(1, l0CapacityBytes)
        var config = TieredKVConfig(
            topology: topology,
            chunkTokens: max(1, chunkTokens),
            l0CapacityBytes: safeL0,
            l1CapacityBytes: max(0, l1CapacityBytes),
            l2CapacityBytes: max(0, l2CapacityBytes),
            prefetchLookaheadLayers: max(0, prefetchLookaheadLayers)
        )
        config.unifiedMemoryBudgetBytes = max(safeL0, unifiedMemoryBudgetBytes)
        return config
    }
}

public struct UMACapacityPlan: Sendable, Equatable, Codable {
    public let fits: Bool
    public let effectiveWeightBits: Double
    public let weightsBytes: Int64
    public let attentionKVBytes: Int64
    public let recurrentStateBytes: Int64
    public let kvPoolBytes: Int64
    public let activationsBytes: Int64
    public let metalOverheadBytes: Int64
    public let totalRequiredBytes: Int64
    public let existingReservedBytes: Int64
    public let availableMemoryBytes: Int64
    public let safetyFactor: Double
    public let gammaBudgetBytes: Int64
    public let effectiveBudgetBytes: Int64
    public let headroomBytes: Int64
    public let maxContextLength: Int
    public let prefillChunkSize: Int
    public let kvDescription: String
    public let poolCaps: UMAPoolCaps
    public let refusalReason: String?

    public var totalWithExistingBytes: Int64 {
        UMACapacityPlanner.saturatingAdd(totalRequiredBytes, existingReservedBytes)
    }
}

public struct UMACapacityPlanner: Sendable {
    public init() {}

    public static func plan(
        spec: InferredModelSpec,
        hardware: HardwareProfile,
        request: UMACapacityRequest = UMACapacityRequest()
    ) -> UMACapacityPlan {
        let contextLen = max(0, request.maxContextLength)
        let chunkSize = max(1, request.prefillChunkSize)
        let batchSlots = max(1, request.batchSlots)
        let existing = max(0, request.existingReservedBytes)
        let bEff = effectiveWeightBits(spec: spec, overrideBits: request.weightBitsOverride)
        let weights = weightBytes(spec: spec, effectiveBits: bEff)
        let kv = kvFootprint(spec: spec, contextLength: contextLen, kvPrecision: request.kvPrecision, batchSlots: batchSlots)
        let kvTotal = saturatingAdd(kv.attentionBytes, kv.recurrentBytes)
        let activations = prefillActivationBytes(spec: spec, chunkTokens: chunkSize)
        let overhead = request.metalOverheadOverrideBytes.map { max(0, $0) }
            ?? metalScratchOverheadBytes(hardware: hardware, weightsBytes: weights, activationsBytes: activations)
        let total = saturatingAdd(saturatingAdd(weights, kvTotal), saturatingAdd(activations, overhead))
        let totalWithExisting = saturatingAdd(total, existing)
        let budget = hardware.effectiveBudgetBytes
        let refusal = validateInputs(spec: spec, request: request, hardware: hardware)
            ?? overflowReason(totalWithExisting: totalWithExisting, budget: budget, hardware: hardware)
        let caps = buildPoolCaps(
            spec: spec, kvBreakdown: kv, request: request,
            remainingBudgetForKV: max(0, budget - existing - weights - activations - overhead)
        )
        return UMACapacityPlan(
            fits: refusal == nil, effectiveWeightBits: bEff, weightsBytes: weights,
            attentionKVBytes: kv.attentionBytes, recurrentStateBytes: kv.recurrentBytes, kvPoolBytes: kvTotal,
            activationsBytes: activations, metalOverheadBytes: overhead, totalRequiredBytes: total,
            existingReservedBytes: existing, availableMemoryBytes: hardware.availableMemoryBytes,
            safetyFactor: hardware.safetyFactor, gammaBudgetBytes: hardware.gammaBudgetBytes,
            effectiveBudgetBytes: budget, headroomBytes: budget - totalWithExisting,
            maxContextLength: contextLen, prefillChunkSize: chunkSize,
            kvDescription: request.kvPrecision?.description ?? "fp16", poolCaps: caps, refusalReason: refusal
        )
    }

    static func saturatingAdd(_ lhs: Int64, _ rhs: Int64) -> Int64 {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        if overflow { return lhs >= 0 && rhs >= 0 ? Int64.max : 0 }
        return sum
    }

    static func saturatingMul(_ lhs: Int64, _ rhs: Int64) -> Int64 {
        let (prod, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        return overflow ? Int64.max : prod
    }

    private static func validateInputs(
        spec: InferredModelSpec,
        request: UMACapacityRequest,
        hardware: HardwareProfile
    ) -> String? {
        if spec.requiresExoticIR {
            return spec.diagnostic?.formattedMessage ?? "model requires exotic IR fallback"
        }
        if spec.dimensions.dModel <= 0 || (spec.dimensions.numLayers <= 0 && spec.layerSchedule.isEmpty) {
            return "invalid model dimensions: dModel and numLayers must be positive"
        }
        if request.maxContextLength < 0 || request.prefillChunkSize < 1 || request.batchSlots < 1 {
            return "invalid capacity request: context must be >= 0, chunk and batchSlots >= 1"
        }
        if hardware.effectiveBudgetBytes <= 0 {
            return "available UMA memory budget is zero"
        }
        return nil
    }

    private static func overflowReason(totalWithExisting: Int64, budget: Int64, hardware: HardwareProfile) -> String? {
        guard totalWithExisting > budget else { return nil }
        let excess = totalWithExisting - budget
        let gammaString = String(format: "%.2f", hardware.safetyFactor)
        return "UMA pre-load footprint \(formatRAMBytes(totalWithExisting)) exceeds \(hardware.platform.rawValue) budget \(formatRAMBytes(budget)) (gamma=\(gammaString)) by \(formatRAMBytes(excess))"
    }
}

extension UMACapacityPlanner {
    struct ResolvedLayer: Sendable {
        let index: Int
        let hasAttention: Bool
        let hasRecurrence: Bool
        let isMoE: Bool
        let hasDenseMLP: Bool
        let isSlidingWindow: Bool
        let isKVShared: Bool
        let headDim: Int
    }

    static func resolveLayers(spec: InferredModelSpec) -> [ResolvedLayer] {
        let dModel = max(1, spec.dimensions.dModel)
        let attn = spec.attention
        let sliding = attn?.slidingWindow
        let defaultHeadDim = attn?.headDim ?? max(1, dModel / max(1, attn?.nHeads ?? 1))
        if !spec.layerSchedule.isEmpty {
            return spec.layerSchedule.map { layer in
                let mlpActive = spec.mlp.map {
                    $0.layerIndices.isEmpty ? !layer.isMoE : $0.layerIndices.contains(layer.layerIndex)
                } ?? (!layer.isMoE && spec.dimensions.intermediateSize != nil)
                return ResolvedLayer(
                    index: layer.layerIndex,
                    hasAttention: layer.mixerKind == .attention || layer.mixerKind == .hybridParallel,
                    hasRecurrence: layer.mixerKind == .recurrence || layer.mixerKind == .hybridParallel,
                    isMoE: layer.isMoE,
                    hasDenseMLP: mlpActive,
                    isSlidingWindow: layer.isSlidingWindow || isSlidingIndex(layer.layerIndex, pattern: sliding),
                    isKVShared: layer.isKVShared,
                    headDim: layer.headDim ?? defaultHeadDim
                )
            }
        }
        return (0 ..< max(0, spec.dimensions.numLayers)).map { idx in
            let isMoE = spec.moe.map { $0.layerIndices.isEmpty || $0.layerIndices.contains(idx) } ?? false
            let hasMLP = spec.mlp.map {
                $0.layerIndices.isEmpty ? !isMoE : $0.layerIndices.contains(idx)
            } ?? (!isMoE && spec.dimensions.intermediateSize != nil)
            return ResolvedLayer(
                index: idx,
                hasAttention: attn.map { $0.layerIndices.isEmpty || $0.layerIndices.contains(idx) } ?? false,
                hasRecurrence: spec.recurrence.map { $0.layerIndices.isEmpty || $0.layerIndices.contains(idx) } ?? false,
                isMoE: isMoE,
                hasDenseMLP: hasMLP,
                isSlidingWindow: isSlidingIndex(idx, pattern: sliding),
                isKVShared: attn?.variant == .kvShared,
                headDim: defaultHeadDim
            )
        }
    }

    private static func isSlidingIndex(_ index: Int, pattern: SlidingWindowPattern?) -> Bool {
        guard let pattern, pattern.windowSize != nil else { return false }
        if pattern.slidingLayerIndices.contains(index) { return true }
        if pattern.globalLayerIndices.contains(index) { return false }
        if let stride = pattern.stridePattern, stride > 0 { return (index + 1) % stride != 0 }
        return !pattern.isInterleaved && pattern.slidingLayerIndices.isEmpty && pattern.globalLayerIndices.isEmpty
    }

    public static func effectiveWeightBits(spec: InferredModelSpec, overrideBits: Double? = nil) -> Double {
        if let overrideBits, overrideBits.isFinite, overrideBits > 0 { return overrideBits }
        let quant = spec.quantization
        if quant.isQuantized {
            let base = Double(quant.bits ?? defaultBits(for: quant.primaryScheme))
            let groupSize = Double(max(1, quant.groupSize ?? KVCacheGeometry.defaultQuantizedGroupSize))
            if quant.primaryScheme == .fp8, quant.groupSize == nil { return base }
            if quant.hasMXFP4Scales { return base + 8.0 / Double(quant.groupSize ?? 32) }
            if quant.hasNVFP4Scales { return base + 8.0 / Double(quant.groupSize ?? 16) }
            let metaBits = (quant.hasScales ? 16.0 : 0.0) + (quant.hasBiases ? 16.0 : 0.0)
            return base + metaBits / groupSize
        }
        switch spec.dimensions.torchDType?.lowercased() {
        case "float32", "fp32", "f32": return 32.0
        case "float8", "fp8", "f8_e4m3", "f8_e5m2": return 8.0
        default: return 16.0
        }
    }

    private static func defaultBits(for scheme: QuantizationSchemeKind) -> Int {
        switch scheme {
        case .fp8: 8
        case .affine, .qweight, .mxfp4, .nvfp4, .nf4, .macaq, .flatquant, .lirquant, .qtip: 4
        case .none, .unknown: 16
        }
    }
}

extension UMACapacityPlanner {
    public static func weightBytes(spec: InferredModelSpec, effectiveBits: Double) -> Int64 {
        let params = totalParameterCount(spec: spec)
        guard params > 0, effectiveBits > 0 else { return 0 }
        let bytes = (Double(params) * effectiveBits / 8.0).rounded(.up)
        return Int64(min(bytes, Double(Int64.max)))
    }

    public static func totalParameterCount(spec: InferredModelSpec) -> Int64 {
        let d = Int64(max(1, spec.dimensions.dModel))
        let vocab = Int64(max(0, spec.dimensions.vocabSize ?? 0))
        let tied = spec.dimensions.tieWordEmbeddings ?? false
        var total: Int64 = 0
        if spec.embeddingsAndHead.hasTokenEmbeddings { total = saturatingAdd(total, saturatingMul(vocab, d)) }
        if spec.embeddingsAndHead.hasLMHead && !tied { total = saturatingAdd(total, saturatingMul(vocab, d)) }
        if spec.embeddingsAndHead.hasFinalNorm { total = saturatingAdd(total, d) }
        for layer in resolveLayers(spec: spec) {
            total = saturatingAdd(total, layerParameterCount(spec: spec, layer: layer, dModel: d))
        }
        for tower in spec.multimodalTowers where tower.layerCount > 0 {
            let th = Int64(max(1, tower.hiddenSize ?? spec.dimensions.dModel))
            total = saturatingAdd(total, saturatingMul(Int64(tower.layerCount) * 12, saturatingMul(th, th)))
        }
        return total
    }

    private static func layerParameterCount(spec: InferredModelSpec, layer: ResolvedLayer, dModel: Int64) -> Int64 {
        var count: Int64 = 2 * dModel
        if layer.hasAttention, let attn = spec.attention {
            count = saturatingAdd(count, attentionParameterCount(attn: attn, layer: layer, dModel: dModel))
        }
        if layer.hasRecurrence, let rec = spec.recurrence {
            count = saturatingAdd(count, recurrenceParameterCount(rec: rec, attn: spec.attention, dModel: dModel))
        }
        return saturatingAdd(count, mlpAndMoEParameterCount(spec: spec, layer: layer, dModel: dModel))
    }

    private static func attentionParameterCount(attn: AttentionSpec, layer: ResolvedLayer, dModel: Int64) -> Int64 {
        let nHeads = Int64(max(1, attn.nHeads))
        if attn.variant == .mla || attn.projectionLayout == .latentMLA, let mla = attn.mlaDims {
            let kvLora = Int64(max(1, mla.kvLoraRank ?? layer.headDim))
            let qkNope = Int64(max(0, mla.qkNopeHeadDim ?? layer.headDim))
            let qkRope = Int64(max(0, mla.qkRopeHeadDim ?? 0))
            let vDim = Int64(max(1, mla.vHeadDim ?? layer.headDim))
            let qOut = nHeads * (qkNope + qkRope)
            let qParams = mla.qLoraRank.map { dModel * Int64($0) + Int64($0) * qOut } ?? dModel * qOut
            let kvParams = dModel * (kvLora + qkRope) + kvLora * nHeads * (qkNope + vDim)
            return saturatingAdd(saturatingAdd(qParams, kvParams), nHeads * vDim * dModel)
        }
        let hd = Int64(max(1, layer.isSlidingWindow ? attn.headDim : (attn.globalHeadDim ?? layer.headDim)))
        let qParams = dModel * nHeads * hd
        let kvParams = layer.isKVShared ? 0 : 2 * dModel * Int64(max(1, attn.nKV)) * hd
        let oParams = nHeads * hd * dModel
        let gateParams = attn.hasOutputGate ? dModel * nHeads * hd : 0
        return saturatingAdd(saturatingAdd(qParams, kvParams), saturatingAdd(oParams, gateParams))
    }

    private static func recurrenceParameterCount(rec: RecurrenceSpec, attn: AttentionSpec?, dModel: Int64) -> Int64 {
        let kHeads = Int64(max(1, rec.numKeyHeads ?? attn?.nKV ?? 4))
        let vHeads = Int64(max(1, rec.numValueHeads ?? Int(kHeads)))
        let kDim = Int64(max(1, rec.keyHeadDim ?? attn?.headDim ?? 64))
        let vDim = Int64(max(1, rec.valueHeadDim ?? Int(kDim)))
        let kernel = Int64(max(1, rec.convKernelSize ?? 4))
        switch rec.kind {
        case .gatedDeltaNet, .kda:
            let qkvDim = 2 * kHeads * kDim + vHeads * vDim
            let vTotal = vHeads * vDim
            return saturatingAdd(dModel * (qkvDim + 2 * vTotal + 2 * vHeads), qkvDim * kernel)
        case .mamba2, .mamba3, .ssm:
            let inner = vHeads * vDim
            let state = Int64(max(1, rec.stateSize ?? 16))
            return saturatingAdd(dModel * (3 * inner + 2 * state + vHeads), (inner + 2 * state) * kernel)
        case .shortConv:
            let inner = kHeads * kDim
            return saturatingAdd(2 * dModel * inner, inner * kernel)
        }
    }

    private static func mlpAndMoEParameterCount(spec: InferredModelSpec, layer: ResolvedLayer, dModel: Int64) -> Int64 {
        let mats: Int64 = (spec.mlp?.variant ?? .swiglu) == .standard ? 2 : 3
        var total: Int64 = 0
        if layer.hasDenseMLP {
            let inter = Int64(max(1, spec.mlp?.intermediateSize ?? spec.dimensions.intermediateSize ?? Int(dModel) * 4))
            total = saturatingAdd(total, mats * dModel * inter)
        }
        if layer.isMoE, let moe = spec.moe {
            let experts = Int64(max(1, moe.numExperts))
            let moeInter = Int64(max(1, moe.moeIntermediateSize ?? spec.mlp?.intermediateSize ?? spec.dimensions.intermediateSize ?? Int(dModel) * 2))
            let expertParams = saturatingMul(experts, saturatingMul(mats, saturatingMul(dModel, moeInter)))
            let sharedParams = saturatingMul(Int64(max(0, moe.numSharedExperts)), saturatingMul(mats, saturatingMul(dModel, moeInter)))
            total = saturatingAdd(total, saturatingAdd(expertParams, saturatingAdd(dModel * experts, sharedParams)))
        }
        return total
    }
}

extension UMACapacityPlanner {
    struct KVFootprintBreakdown: Sendable {
        let attentionBytes: Int64
        let recurrentBytes: Int64
        let unboundedBytesPerToken: Double
        let windowedBytesPerToken: Double
        let windowSize: Int
        let perStepKVarNTileBytes: Int64
    }

    static func kvFootprint(
        spec: InferredModelSpec,
        contextLength: Int,
        kvPrecision: KVPrecision?,
        batchSlots: Int
    ) -> KVFootprintBreakdown {
        let layers = resolveLayers(spec: spec)
        let attn = spec.attention
        let window = attn?.slidingWindow?.windowSize
        let groupSize = kvGroupSize(attn: attn)
        var (attnBytes, recBytes, perStepKVarN): (Int64, Int64, Int64) = (0, 0, 0)
        var (unboundedPerToken, windowedPerToken) = (0.0, 0.0)
        for layer in layers {
            if layer.hasAttention, let attn, !layer.isKVShared {
                let isWindowed = layer.isSlidingWindow && window != nil
                let effTokens = isWindowed ? min(contextLength, max(1, window ?? contextLength)) : contextLength
                let (layerBytes, perTok, tileStep) = attentionLayerKV(
                    attn: attn, layer: layer, tokens: effTokens, kvPrecision: kvPrecision, groupSize: groupSize
                )
                attnBytes = saturatingAdd(attnBytes, saturatingMul(layerBytes, Int64(batchSlots)))
                if isWindowed { windowedPerToken += perTok } else { unboundedPerToken += perTok }
                perStepKVarN = saturatingAdd(perStepKVarN, saturatingMul(tileStep, Int64(batchSlots)))
            }
            if layer.hasRecurrence, let rec = spec.recurrence {
                let state = recurrenceLayerStateBytes(rec: rec, attn: attn, dModel: spec.dimensions.dModel)
                recBytes = saturatingAdd(recBytes, saturatingMul(state, Int64(batchSlots)))
            }
        }
        return KVFootprintBreakdown(
            attentionBytes: attnBytes, recurrentBytes: recBytes,
            unboundedBytesPerToken: unboundedPerToken, windowedBytesPerToken: windowedPerToken,
            windowSize: max(0, window ?? 0), perStepKVarNTileBytes: perStepKVarN
        )
    }

    private static func attentionLayerKV(
        attn: AttentionSpec,
        layer: ResolvedLayer,
        tokens: Int,
        kvPrecision: KVPrecision?,
        groupSize: Int
    ) -> (bytes: Int64, bytesPerToken: Double, kvarnTileStepBytes: Int64) {
        let hd = layer.isSlidingWindow ? attn.headDim : (attn.globalHeadDim ?? layer.headDim)
        let useQJL = kvPrecision?.useQJL ?? true
        if attn.variant == .mla || attn.projectionLayout == .latentMLA, let mla = attn.mlaDims {
            let latentDim = max(1, (mla.kvLoraRank ?? hd) + (mla.qkRopeHeadDim ?? 0))
            let (kb, _) = kvElementBytes(precision: kvPrecision, groupSize: groupSize)
            let perTok = Double(latentDim) * kb
            return (Int64((Double(tokens) * perTok).rounded(.up)), perTok, kvarnHeadTileBytes(headDim: latentDim, useQJL: useQJL) / 2)
        }
        let nKV = max(1, attn.nKV)
        let tileStep = Int64(nKV) * kvarnHeadTileBytes(headDim: hd, useQJL: useQJL)
        if let kvPrecision, kvPrecision.isKVarN {
            let tileTokens = UMAPoolCaps.defaultKVarNTileTokens
            let tilesTotal = Int64(tokens / tileTokens) * tileStep
            let tailTotal = Int64(tokens % tileTokens) * Int64(nKV) * Int64(hd) * 4
            return (saturatingAdd(tilesTotal, tailTotal), Double(tileStep) / Double(tileTokens), tileStep)
        }
        let (kb, vb) = kvElementBytes(precision: kvPrecision, groupSize: groupSize)
        let perTok = Double(nKV * hd) * (kb + vb)
        return (Int64((Double(tokens) * perTok).rounded(.up)), perTok, tileStep)
    }

    static func kvarnHeadTileBytes(headDim: Int, useQJL: Bool) -> Int64 {
        let t = Int64(UMAPoolCaps.defaultKVarNTileTokens)
        let d = Int64(max(1, headDim))
        let valueTile = (t * d) / 4 + t * 4 + d * 4
        let qjlExtra = useQJL ? ((t * d) / 8 + t * 4) : 0
        return valueTile + valueTile + qjlExtra
    }

    private static func kvElementBytes(precision: KVPrecision?, groupSize: Int) -> (key: Double, value: Double) {
        guard let precision else { return (KVCacheGeometry.activationBytes, KVCacheGeometry.activationBytes) }
        if precision.isGaugeRoPE {
            let k = KVCacheGeometry.bytesPerElement(kvBits: 8, groupSize: groupSize) * KVPrecision.gaugeRoPEBudgetVsK8v4
            let v = KVCacheGeometry.bytesPerElement(kvBits: 4, groupSize: groupSize) * KVPrecision.gaugeRoPEBudgetVsK8v4
            return (k, v)
        }
        return (
            KVCacheGeometry.bytesPerElement(kvBits: precision.keyBits, groupSize: groupSize),
            KVCacheGeometry.bytesPerElement(kvBits: precision.valueBits, groupSize: groupSize)
        )
    }

    private static func kvGroupSize(attn: AttentionSpec?) -> Int {
        guard let attn else { return KVCacheGeometry.defaultQuantizedGroupSize }
        return KVCacheGeometry.quantizedGroupSize(keyDim: attn.headDim, valueDim: attn.headDim)
            ?? KVCacheGeometry.defaultQuantizedGroupSize
    }
}

extension UMACapacityPlanner {
    static func recurrenceLayerStateBytes(rec: RecurrenceSpec, attn: AttentionSpec?, dModel: Int) -> Int64 {
        let kHeads = Int64(max(1, rec.numKeyHeads ?? attn?.nKV ?? 4))
        let vHeads = Int64(max(1, rec.numValueHeads ?? Int(kHeads)))
        let kDim = Int64(max(1, rec.keyHeadDim ?? attn?.headDim ?? 64))
        let vDim = Int64(max(1, rec.valueHeadDim ?? Int(kDim)))
        let kernel = Int64(max(1, rec.convKernelSize ?? 4))
        switch rec.kind {
        case .gatedDeltaNet, .kda:
            let conv = max(0, kernel - 1) * (2 * kHeads * kDim + vHeads * vDim) * 2
            return saturatingAdd(conv, vHeads * vDim * kDim * 4)
        case .mamba2, .mamba3, .ssm:
            let inner = vHeads * vDim
            let ssm = Int64(max(1, rec.stateSize ?? 16))
            let conv = max(0, kernel - 1) * (inner + 2 * ssm) * 2
            return saturatingAdd(conv, inner * ssm * 4)
        case .shortConv:
            return max(0, kernel - 1) * max(kHeads * kDim, Int64(max(1, dModel))) * 2
        }
    }

    public static func prefillActivationBytes(spec: InferredModelSpec, chunkTokens: Int) -> Int64 {
        let c = Int64(max(1, chunkTokens))
        let d = Int64(max(1, spec.dimensions.dModel))
        let act: Int64 = 2
        let residual = 4 * c * d * act
        var attnWorkspace: Int64 = 0
        if let attn = spec.attention {
            attnWorkspace = saturatingAdd(c * Int64(attn.nHeads + 2 * attn.nKV) * Int64(attn.headDim) * act, c * Int64(attn.nHeads) * min(c, 256) * 4)
        } else if let rec = spec.recurrence {
            attnWorkspace = 3 * c * Int64(max(1, rec.numValueHeads ?? 8) * max(1, rec.valueHeadDim ?? 64)) * act
        }
        let mlpWorkspace: Int64
        if let moe = spec.moe {
            let topK = Int64(max(1, moe.numExpertsPerToken ?? 2))
            let inter = Int64(max(1, moe.moeIntermediateSize ?? spec.mlp?.intermediateSize ?? spec.dimensions.intermediateSize ?? Int(d) * 2))
            mlpWorkspace = 3 * c * (topK + Int64(max(0, moe.numSharedExperts))) * inter * act
        } else {
            let inter = Int64(max(1, spec.mlp?.intermediateSize ?? spec.dimensions.intermediateSize ?? Int(d) * 4))
            mlpWorkspace = 3 * c * inter * act
        }
        let logits = c * Int64(max(0, spec.dimensions.vocabSize ?? 0)) * act
        return saturatingAdd(saturatingAdd(residual, attnWorkspace), saturatingAdd(mlpWorkspace, logits))
    }

    public static func metalScratchOverheadBytes(hardware: HardwareProfile, weightsBytes: Int64, activationsBytes: Int64) -> Int64 {
        let baseCap: Int64 = hardware.platform == .macOS ? 32 * 1_048_576 : 16 * 1_048_576
        let commandRing = min(baseCap, max(0, hardware.effectiveBudgetBytes / 32))
        let scratchCap: Int64 = hardware.platform == .macOS ? 512 * 1_048_576 : 256 * 1_048_576
        return saturatingAdd(commandRing, min(scratchCap, max(activationsBytes / 2, weightsBytes / 50)))
    }

    private static func buildPoolCaps(
        spec: InferredModelSpec,
        kvBreakdown: KVFootprintBreakdown,
        request: UMACapacityRequest,
        remainingBudgetForKV: Int64
    ) -> UMAPoolCaps {
        let kvTotal = saturatingAdd(kvBreakdown.attentionBytes, kvBreakdown.recurrentBytes)
        let share = request.l0ShareRatio.isFinite ? min(1.0, max(0.05, request.l0ShareRatio)) : 0.25
        let l0: Int64 = kvTotal > 0 ? min(kvTotal, max(1, max(kvBreakdown.recurrentBytes, Int64(Double(kvTotal) * share)))) : 0
        let l1 = max(0, kvTotal - l0)
        let kvarnCap = kvBreakdown.perStepKVarNTileBytes > 0
            ? Int(min(Int64(Int.max), max(0, kvBreakdown.attentionBytes) / kvBreakdown.perStepKVarNTileBytes))
            : 0
        let maxCtx = maxContextFitting(
            spec: spec, kvBreakdown: kvBreakdown, remainingBudgetForKV: remainingBudgetForKV, batchSlots: max(1, request.batchSlots)
        )
        return UMAPoolCaps(
            l0CapacityBytes: l0, l1CapacityBytes: l1, l2CapacityBytes: max(0, request.l2DiskCapacityBytes),
            chunkTokens: max(1, request.prefillChunkSize), kvarnTileCap: kvarnCap, maxAdmissibleContextTokens: maxCtx
        )
    }

    private static func maxContextFitting(
        spec: InferredModelSpec,
        kvBreakdown: KVFootprintBreakdown,
        remainingBudgetForKV: Int64,
        batchSlots: Int
    ) -> Int {
        let modelLimit = spec.dimensions.maxPositionEmbeddings ?? Int(Int32.max)
        let room = Double(remainingBudgetForKV - kvBreakdown.recurrentBytes)
        guard room >= 0 else { return 0 }
        let slots = Double(batchSlots)
        let (growing, windowed, window) = (kvBreakdown.unboundedBytesPerToken * slots, kvBreakdown.windowedBytesPerToken * slots, Double(kvBreakdown.windowSize))
        if window > 0, windowed > 0 {
            let fullWindowCost = (growing + windowed) * window
            if room < fullWindowCost {
                return min(modelLimit, Int(min(room / (growing + windowed), Double(Int32.max))))
            }
            guard growing > 0 else { return modelLimit }
            return min(modelLimit, Int(min(window + (room - fullWindowCost) / growing, Double(Int32.max))))
        }
        guard growing > 0 else { return modelLimit }
        return min(modelLimit, Int(min(room / growing, Double(Int32.max))))
    }
}
