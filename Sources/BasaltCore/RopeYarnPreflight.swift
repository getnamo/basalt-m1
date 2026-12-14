import Foundation

public enum RopeYarnPreflight {
    public static let defaultCapSeconds: Double = 7_200
    public static let tableBDepths: [TokenCount] = [TokenCount(196_608), TokenCount(307_200)]

    public enum PreflightError: Error, Sendable, Equatable {
        case invalidProbe(tokens: Int, seconds: Double)
        case invalidTargetTokens(Int)
        case invalidCapSeconds(Double)
        case invalidYarnFactor(Double)
    }

    public struct ModelProfile: Sendable, Equatable {
        public let totalLayers: Int
        public let fullAttentionLayers: Int
        public let numKVHeads: Int
        public let headDim: Int
        public let baseMaxPositionEmbeddings: Int
        public let fixedStateBytes: ByteCount

        public static let qwen38_27B = ModelProfile(
            totalLayers: 64,
            fullAttentionLayers: 16,
            numKVHeads: 4,
            headDim: 256,
            baseMaxPositionEmbeddings: 262_144,
            fixedStateBytes: ByteCount(153_944_064)
        )

        public init(
            totalLayers: Int,
            fullAttentionLayers: Int,
            numKVHeads: Int,
            headDim: Int,
            baseMaxPositionEmbeddings: Int,
            fixedStateBytes: ByteCount = .zero
        ) {
            let clampedTotal = max(0, totalLayers)
            self.totalLayers = clampedTotal
            self.fullAttentionLayers = min(max(0, fullAttentionLayers), clampedTotal)
            self.numKVHeads = max(0, numKVHeads)
            self.headDim = max(0, headDim)
            self.baseMaxPositionEmbeddings = max(0, baseMaxPositionEmbeddings)
            self.fixedStateBytes = max(.zero, fixedStateBytes)
        }

        public init?(config root: [String: Any]) {
            let text = root["text_config"] as? [String: Any] ?? root
            guard let total = text["num_hidden_layers"] as? Int, total > 0,
                  let heads = KVCacheGeometry.attentionHeads(text), heads > 0,
                  let native = text["max_position_embeddings"] as? Int, native > 0 else { return nil }
            let kvHeads = text["num_key_value_heads"] as? Int ?? heads
            guard let headDim = text["head_dim"] as? Int ?? (text["hidden_size"] as? Int).map({ $0 / heads }),
                  headDim > 0, kvHeads > 0 else { return nil }
            let kinds = KVCacheGeometry.layerKinds(text, layers: total)
            let full = kinds.filter { $0 == .full }.count
            let fixed = KVCacheGeometry(config: root)?.fixedStateBytes ?? 0
            self.init(
                totalLayers: total,
                fullAttentionLayers: full,
                numKVHeads: kvHeads,
                headDim: headDim,
                baseMaxPositionEmbeddings: native,
                fixedStateBytes: ByteCount(fixed)
            )
        }

        public var quantizedGroupSize: Int {
            KVCacheGeometry.quantizedGroupSize(keyDim: headDim, valueDim: headDim)
                ?? KVCacheGeometry.defaultQuantizedGroupSize
        }

        public var canQuantizeHeads: Bool {
            KVCacheGeometry.quantizedGroupSize(keyDim: headDim, valueDim: headDim) != nil
        }

        public var fullAttentionFraction: Double {
            totalLayers > 0 ? Double(fullAttentionLayers) / Double(totalLayers) : 0
        }
    }

    public struct KVConfiguration: Sendable, Equatable {
        public let precision: KVPrecision?
        public let zones: KVZones?

        public static let stockBF16 = KVConfiguration(precision: nil, zones: nil)
        public static let zonedQ4 = KVConfiguration(precision: .q4, zones: .standard)
        public static let zonedK8V4 = KVConfiguration(precision: .k8v4, zones: .standard)
        public static let uniformQ4 = KVConfiguration(precision: .q4, zones: nil)
        public static let uniformQ8 = KVConfiguration(precision: .q8, zones: nil)

        public init(precision: KVPrecision?, zones: KVZones?) {
            self.precision = precision
            self.zones = zones
        }
    }

    public struct MemoryBudget: Sendable, Equatable {
        public let workingSetBytes: ByteCount
        public let modelWeightsBytes: ByteCount
        public let activationScratchBytes: ByteCount

        public init(
            workingSetBytes: ByteCount,
            modelWeightsBytes: ByteCount,
            activationScratchBytes: ByteCount = .zero
        ) {
            self.workingSetBytes = max(.zero, workingSetBytes)
            self.modelWeightsBytes = max(.zero, modelWeightsBytes)
            self.activationScratchBytes = max(.zero, activationScratchBytes)
        }
    }

    public struct TimingProbe: Sendable, Equatable {
        public let promptTokens: TokenCount
        public let prefillSeconds: Double
        public let capSeconds: Double

        public init(
            promptTokens: TokenCount,
            prefillSeconds: Double,
            capSeconds: Double = RopeYarnPreflight.defaultCapSeconds
        ) {
            self.promptTokens = promptTokens
            self.prefillSeconds = prefillSeconds
            self.capSeconds = capSeconds
        }
    }
}

extension RopeYarnPreflight {
    public struct KVFootprint: Sendable, Equatable {
        public let tokens: TokenCount
        public let exactZoneTokens: TokenCount
        public let quantizedMiddleTokens: TokenCount
        public let exactBytes: ByteCount
        public let quantizedBytes: ByteCount
        public let fixedStateBytes: ByteCount
        public let stockBF16KVBytes: ByteCount

        public var totalKVBytes: ByteCount { exactBytes + quantizedBytes + fixedStateBytes }

        public var compressionRatio: Double {
            guard totalKVBytes.rawValue > 0 else { return 1 }
            return Double(stockBF16KVBytes.rawValue) / Double(totalKVBytes.rawValue)
        }
    }

    public enum MemoryFitVerdict: Sendable, Equatable {
        case fits(requiredBytes: ByteCount, budgetBytes: ByteCount, headroomBytes: ByteCount)
        case exceedsBudget(requiredBytes: ByteCount, budgetBytes: ByteCount, deficitBytes: ByteCount)

        public var fits: Bool {
            switch self {
            case .fits: true
            case .exceedsBudget: false
            }
        }
    }

    public enum PrefillFeasibility: Sendable, Equatable {
        case withinCap
        case exceedsCap(projectedSeconds: Double, capSeconds: Double)

        public var isWithinCap: Bool {
            switch self {
            case .withinCap: true
            case .exceedsCap: false
            }
        }
    }

    public struct PrefillProjection: Sendable, Equatable {
        public let probeTokens: TokenCount
        public let probeSeconds: Double
        public let targetTokens: TokenCount
        public let fullAttentionFraction: Double
        public let linearSeconds: Double
        public let quadraticAttentionSeconds: Double
        public let capSeconds: Double
        public let feasibility: PrefillFeasibility

        public var conservativeSeconds: Double {
            max(linearSeconds, quadraticAttentionSeconds)
        }
    }

    public enum ContextCapacityVerdict: Sendable, Equatable {
        case withinEffectiveContext(
            targetTokens: TokenCount,
            effectiveContext: TokenCount,
            nativeContext: TokenCount,
            yarnFactor: Double
        )
        case exceedsEffectiveContext(
            targetTokens: TokenCount,
            effectiveContext: TokenCount,
            nativeContext: TokenCount,
            yarnFactor: Double
        )

        public var isWithinEffectiveContext: Bool {
            switch self {
            case .withinEffectiveContext: true
            case .exceedsEffectiveContext: false
            }
        }

        public var exceedsNativeContext: Bool {
            switch self {
            case .withinEffectiveContext(let target, _, let native, _),
                 .exceedsEffectiveContext(let target, _, let native, _):
                target > native
            }
        }

        public var effectiveContext: TokenCount {
            switch self {
            case .withinEffectiveContext(_, let effective, _, _),
                 .exceedsEffectiveContext(_, let effective, _, _):
                effective
            }
        }
    }

    public struct Report: Sendable, Equatable {
        public let context: ContextCapacityVerdict
        public let footprint: KVFootprint
        public let memory: MemoryFitVerdict
        public let prefill: PrefillProjection?

        public var canProceed: Bool {
            context.isWithinEffectiveContext
                && memory.fits
                && (prefill?.feasibility.isWithinCap ?? true)
        }

        public var summaryLine: String {
            let kvGB = String(format: "%.2f", Double(footprint.totalKVBytes.rawValue) / 1_073_741_824.0)
            let stockGB = String(format: "%.2f", Double(footprint.stockBF16KVBytes.rawValue) / 1_073_741_824.0)
            let ratio = String(format: "%.2f", footprint.compressionRatio)
            let ctxState = context.isWithinEffectiveContext ? "ok" : "exceeds"
            let memState = memory.fits ? "fits" : "exceeds"
            let prefillPart: String
            if let prefill {
                let lin = String(format: "%.1f", prefill.linearSeconds)
                let quad = String(format: "%.1f", prefill.quadraticAttentionSeconds)
                let cap = String(format: "%.0f", prefill.capSeconds)
                let state = prefill.feasibility.isWithinCap ? "within-cap" : "exceeds-cap"
                prefillPart = "linear=\(lin)s quad=\(quad)s cap=\(cap)s prefill=\(state)"
            } else {
                prefillPart = "prefill=unprobed"
            }
            return "tokens=\(footprint.tokens.rawValue) effective=\(context.effectiveContext.rawValue) ctx=\(ctxState) kv=\(kvGB)GB(stock=\(stockGB)GB,\(ratio)x) mem=\(memState) \(prefillPart) proceed=\(canProceed)"
        }
    }
}

extension RopeYarnPreflight {
    public static func kvBytesPerToken(profile: ModelProfile, precision: KVPrecision?) -> Double {
        guard let precision else {
            return KVCacheGeometry.kvBytesPerToken(
                layers: profile.fullAttentionLayers,
                kvHeads: profile.numKVHeads,
                headDim: profile.headDim,
                bytesPerElement: KVCacheGeometry.activationBytes
            )
        }
        if precision.isGaugeRoPE {
            return KVPrecision.gaugeRoPEBudgetVsK8v4 * kvBytesPerToken(profile: profile, precision: .k8v4)
        }
        let groupSize = profile.quantizedGroupSize
        let keyBytes = KVCacheGeometry.bytesPerElement(kvBits: precision.keyBits, groupSize: groupSize)
        let valueBytes = KVCacheGeometry.bytesPerElement(kvBits: precision.valueBits, groupSize: groupSize)
        return Double(profile.fullAttentionLayers) * Double(profile.numKVHeads) * Double(profile.headDim) * (keyBytes + valueBytes)
    }

    public static func estimateKV(
        profile: ModelProfile,
        tokens: TokenCount,
        kv: KVConfiguration
    ) -> KVFootprint {
        let count = max(0, tokens.rawValue)
        let bf16PerToken = kvBytesPerToken(profile: profile, precision: nil)
        let stockBF16Bytes = ByteCount(Int64((Double(count) * bf16PerToken).rounded())) + profile.fixedStateBytes

        guard let precision = kv.precision else {
            let exactBytes = ByteCount(Int64((Double(count) * bf16PerToken).rounded()))
            return KVFootprint(
                tokens: TokenCount(count),
                exactZoneTokens: TokenCount(count),
                quantizedMiddleTokens: .zero,
                exactBytes: exactBytes,
                quantizedBytes: .zero,
                fixedStateBytes: profile.fixedStateBytes,
                stockBF16KVBytes: stockBF16Bytes
            )
        }

        let exactCount: Int
        let middleCount: Int
        let middlePrecision: KVPrecision?
        if let zones = kv.zones {
            exactCount = min(count, zones.maxFullPrecisionTokens)
            middleCount = zones.keptMiddleTokens(count - exactCount)
            middlePrecision = zones.middleStaysFullPrecision ? nil : precision
        } else {
            exactCount = 0
            middleCount = count
            middlePrecision = precision
        }
        let exactBytes = ByteCount(Int64((Double(exactCount) * bf16PerToken).rounded()))
        let middlePerToken = kvBytesPerToken(profile: profile, precision: middlePrecision)
        let quantizedBytes = ByteCount(Int64((Double(middleCount) * middlePerToken).rounded()))
        return KVFootprint(
            tokens: TokenCount(count),
            exactZoneTokens: TokenCount(exactCount),
            quantizedMiddleTokens: TokenCount(middleCount),
            exactBytes: exactBytes,
            quantizedBytes: quantizedBytes,
            fixedStateBytes: profile.fixedStateBytes,
            stockBF16KVBytes: stockBF16Bytes
        )
    }

    public static func checkMemoryFit(
        footprint: KVFootprint,
        budget: MemoryBudget
    ) -> MemoryFitVerdict {
        let required = budget.modelWeightsBytes + footprint.totalKVBytes + budget.activationScratchBytes
        if required <= budget.workingSetBytes {
            return .fits(
                requiredBytes: required,
                budgetBytes: budget.workingSetBytes,
                headroomBytes: budget.workingSetBytes - required
            )
        }
        return .exceedsBudget(
            requiredBytes: required,
            budgetBytes: budget.workingSetBytes,
            deficitBytes: required - budget.workingSetBytes
        )
    }
}

extension RopeYarnPreflight {
    public static func validateContext(
        profile: ModelProfile,
        targetTokens: TokenCount,
        yarnFactor: Double
    ) throws(PreflightError) -> ContextCapacityVerdict {
        guard targetTokens.rawValue > 0 else {
            throw .invalidTargetTokens(targetTokens.rawValue)
        }
        guard yarnFactor.isFinite, yarnFactor >= 1 else {
            throw .invalidYarnFactor(yarnFactor)
        }
        let scaled = (Double(profile.baseMaxPositionEmbeddings) * yarnFactor).rounded()
        guard scaled.isFinite, scaled < Double(Int.max / 2) else {
            throw .invalidYarnFactor(yarnFactor)
        }
        let native = TokenCount(profile.baseMaxPositionEmbeddings)
        let effective = TokenCount(Int(scaled))
        if targetTokens <= effective {
            return .withinEffectiveContext(
                targetTokens: targetTokens,
                effectiveContext: effective,
                nativeContext: native,
                yarnFactor: yarnFactor
            )
        }
        return .exceedsEffectiveContext(
            targetTokens: targetTokens,
            effectiveContext: effective,
            nativeContext: native,
            yarnFactor: yarnFactor
        )
    }

    public static func projectPrefill(
        profile: ModelProfile,
        probe: TimingProbe,
        targetTokens: TokenCount
    ) throws(PreflightError) -> PrefillProjection {
        guard probe.promptTokens.rawValue > 0, probe.prefillSeconds.isFinite, probe.prefillSeconds > 0 else {
            throw .invalidProbe(tokens: probe.promptTokens.rawValue, seconds: probe.prefillSeconds)
        }
        guard targetTokens.rawValue > 0 else {
            throw .invalidTargetTokens(targetTokens.rawValue)
        }
        guard probe.capSeconds.isFinite, probe.capSeconds > 0 else {
            throw .invalidCapSeconds(probe.capSeconds)
        }
        let ratio = Double(targetTokens.rawValue) / Double(probe.promptTokens.rawValue)
        let alpha = profile.fullAttentionFraction
        let linear = probe.prefillSeconds * ratio
        let quadratic = probe.prefillSeconds * ((1 - alpha) * ratio + alpha * ratio * ratio)
        let conservative = max(linear, quadratic)
        let feasibility: PrefillFeasibility = conservative <= probe.capSeconds
            ? .withinCap
            : .exceedsCap(projectedSeconds: conservative, capSeconds: probe.capSeconds)
        return PrefillProjection(
            probeTokens: probe.promptTokens,
            probeSeconds: probe.prefillSeconds,
            targetTokens: targetTokens,
            fullAttentionFraction: alpha,
            linearSeconds: linear,
            quadraticAttentionSeconds: quadratic,
            capSeconds: probe.capSeconds,
            feasibility: feasibility
        )
    }

    public static func evaluate(
        profile: ModelProfile,
        targetTokens: TokenCount,
        yarnFactor: Double,
        kv: KVConfiguration,
        budget: MemoryBudget,
        probe: TimingProbe? = nil
    ) throws(PreflightError) -> Report {
        let context = try validateContext(profile: profile, targetTokens: targetTokens, yarnFactor: yarnFactor)
        let footprint = estimateKV(profile: profile, tokens: targetTokens, kv: kv)
        let memory = checkMemoryFit(footprint: footprint, budget: budget)
        let prefill: PrefillProjection? = if let probe {
            try projectPrefill(profile: profile, probe: probe, targetTokens: targetTokens)
        } else {
            nil
        }
        return Report(context: context, footprint: footprint, memory: memory, prefill: prefill)
    }
}
