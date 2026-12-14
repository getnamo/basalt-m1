import Foundation
import Synchronization

public enum AttentionBackend: String, Sendable, Codable, CaseIterable, Equatable {
    case standard
    case sagemx
    case moba
    case nsa
}

public struct KVPrecision: Sendable, Hashable, CustomStringConvertible {
    public let keyBits: Int
    public let valueBits: Int
    public let rotatesValues: Bool
    public let turbo: Bool
    public let polarRotated: Int?
    public private(set) var isKVarN: Bool
    public private(set) var useQJL: Bool
    public private(set) var centroidClusters: Int?
    public private(set) var isGaugeRoPE = false

    public static let q8 = KVPrecision(bits: 8)
    public static let q4 = KVPrecision(bits: 4)
    public static let k8v4 = KVPrecision(keyBits: 8, valueBits: 4)
    public static let k8v4h = KVPrecision(keyBits: 8, valueBits: 4, rotatesValues: true)
    public static let turbo3 = KVPrecision(keyBits: 3, valueBits: 3, turbo: true)
    public static let turbo4 = KVPrecision(keyBits: 4, valueBits: 4, turbo: true)
    public static let turbo8v4 = KVPrecision(keyBits: 8, valueBits: 4, turbo: true)
    public static let polar4 = KVPrecision(keyBits: 4, valueBits: 4, polarRotated: 0)
    public static let kvarn = KVPrecision(bits: 2).withKVarN(qjl: false)
    public static let kvarnQJL = KVPrecision(bits: 2).withKVarN(qjl: true)
    public static let gaugeRoPE: KVPrecision = {
        var precision = KVPrecision(bits: 16)
        precision.isGaugeRoPE = true
        return precision
    }()
    public static let gaugeRoPEBudgetVsK8v4 = 0.6
    public static let supportedBits = [2, 3, 4, 5, 6, 8]
    public static let supportedCentroidClusters = [4, 8, 16]
    static let named = [k8v4, k8v4h, turbo3, turbo4, turbo8v4, polar4, kvarn, kvarnQJL, gaugeRoPE]

    public init(keyBits: Int, valueBits: Int, rotatesValues: Bool = false, turbo: Bool = false, polarRotated: Int? = nil) {
        self.keyBits = keyBits
        self.valueBits = valueBits
        self.rotatesValues = rotatesValues
        self.turbo = turbo
        self.polarRotated = polarRotated
        self.isKVarN = false
        self.useQJL = false
        self.centroidClusters = nil
    }

    public init(bits: Int) {
        self.init(keyBits: bits, valueBits: bits)
    }

    public init?(argument: String) {
        if let named = Self.named.first(where: { $0.description == argument }) {
            self = named
        } else if let bits = Int(argument), Self.supportedBits.contains(bits) {
            self.init(bits: bits)
        } else {
            return nil
        }
    }

    public var isUniform: Bool { keyBits == valueBits }
    public var isPolar: Bool { polarRotated != nil }
    public var isUniformAffine: Bool { isUniform && !turbo && !isPolar && !isKVarN && !isGaugeRoPE && !rotatesValues && centroidClusters == nil }

    public func resolvingPolar(rotated: Int) -> KVPrecision {
        var copy = KVPrecision(
            keyBits: keyBits, valueBits: valueBits, rotatesValues: rotatesValues,
            turbo: turbo, polarRotated: rotated)
        copy.isKVarN = isKVarN
        copy.useQJL = useQJL
        copy.centroidClusters = centroidClusters
        copy.isGaugeRoPE = isGaugeRoPE
        return copy
    }

    public func withKVarN(qjl: Bool) -> KVPrecision {
        var copy = self
        copy.isKVarN = true
        copy.useQJL = qjl
        return copy
    }

    public func withCentroids(_ clusters: Int) -> KVPrecision {
        precondition(Self.supportedCentroidClusters.contains(clusters), "RQ-KV supports 4, 8, or 16 centroids")
        var copy = self
        copy.centroidClusters = clusters
        return copy
    }

    public static var accepted: String {
        (supportedBits.map(String.init) + named.map(\.description)).joined(separator: ", ")
    }

    public static func flagConflict(kvBitsSet: Bool, fixed: KVPrecision?, zones: Bool) -> String? {
        if zones, !kvBitsSet {
            return "--kv-zones needs --kv-bits (one of \(accepted), or auto on serve and models check): it says which tokens stay fp16 in a quantized cache"
        }
        if let fixed, fixed.turbo, zones {
            return "--kv-bits \(fixed) replaces each full-attention cache with the TurboQuant cache, so it does not combine with --kv-zones; use \(k8v4) with --kv-zones, or \(fixed) alone"
        }
        if let fixed, fixed.isKVarN, zones {
            return "--kv-bits \(fixed) replaces each full-attention cache with the KVarN tile cache, so it does not combine with --kv-zones"
        }
        if let fixed, fixed.isGaugeRoPE, zones {
            return "--kv-bits \(fixed) replaces each full-attention cache with the GaugeRoPE latent cache, so it does not combine with --kv-zones"
        }
        if let fixed, fixed.isPolar, !zones {
            return "--kv-bits \(fixed) needs --kv-zones: polar keys are a format of the zoned cache's quantized middle (experimental, #351)"
        }
        if let fixed, fixed.centroidClusters != nil, !zones {
            return "--kv-bits \(fixed) needs --kv-zones: RQ-KV centroids quantize the zoned cache's middle"
        }
        if let fixed, !fixed.isUniform, !fixed.turbo, !zones {
            return "--kv-bits \(fixed) needs --kv-zones: 8-bit keys and 4-bit values are a precision of the zoned cache's quantized middle"
        }
        return nil
    }

    public var uniform: KVPrecision { isUniform || turbo ? self : KVPrecision(bits: max(keyBits, valueBits)) }

    public var scheme: String? { turbo ? description : nil }

    public var description: String {
        let suffix = centroidClusters.map { "+rq\($0)" } ?? ""
        if isKVarN { return (useQJL ? "kvarn-qjl" : "kvarn") + suffix }
        if isGaugeRoPE { return "gaugerope" }
        if turbo { return (isUniform ? "turbo\(keyBits)" : "turbo\(keyBits)v\(valueBits)") + suffix }
        if isPolar { return "polar\(valueBits)" + suffix }
        return (isUniform ? "\(keyBits)-bit" : "k\(keyBits)v\(valueBits)") + (rotatesValues ? "h" : "") + suffix
    }
}

public struct KVCacheGeometry: Sendable, Equatable {
    public let elementsPerToken: Double
    public let keyElementsPerToken: Double
    public let windowedElementsPerToken: Double
    public let window: Int
    public let fixedStateBytes: Int64
    public let quantizedGroupSize: Int
    public let isFromConfig: Bool

    public static let activationBytes = 2.0
    public static let defaultQuantizedGroupSize = 64
    public static let defaultQuantizedKVStart = 512
    public static let adaptiveKVPrecisionLadder: [KVPrecision?] = [nil, .q8, .k8v4, .q4]
    public static let supportedQuantizedGroupSizes = [32, 64, 128]
    static let fromConfig = Mutex<[String: (modified: Date, geometry: KVCacheGeometry)]>([:])
    static let recurrentStateBytes = 4.0
    static let proxyGBPer4kPerBillion = 0.034
    static let proxyGBPer4kFloor = 0.01
    static let proxyParameterCap = 32.0

    public static func kvBytesPerToken(layers: Int, kvHeads: Int, headDim: Int, bytesPerElement: Double) -> Double {
        2 * Double(layers) * Double(kvHeads) * Double(headDim) * bytesPerElement
    }

    public static func bytesPerElement(kvBits: Int?, groupSize: Int = defaultQuantizedGroupSize) -> Double {
        guard let kvBits else { return activationBytes }
        return Double(kvBits) / 8 + 2 * activationBytes / Double(groupSize)
    }

    public func bytesPerToken(_ precision: KVPrecision?) -> Double {
        guard let precision else { return elementsPerToken * Self.activationBytes }
        if precision.isGaugeRoPE { return KVPrecision.gaugeRoPEBudgetVsK8v4 * bytesPerToken(.k8v4) }
        let valueElements = elementsPerToken - keyElementsPerToken
        return keyElementsPerToken * Self.bytesPerElement(kvBits: precision.keyBits, groupSize: quantizedGroupSize)
            + valueElements * Self.bytesPerElement(kvBits: precision.valueBits, groupSize: quantizedGroupSize)
    }

    public init(parameterProxy parameters: Double) {
        let gbPer4k = min(Self.proxyParameterCap, parameters) * Self.proxyGBPer4kPerBillion + Self.proxyGBPer4kFloor
        elementsPerToken = gbPer4k * 1e9 / 4096 / Self.activationBytes
        keyElementsPerToken = elementsPerToken / 2
        windowedElementsPerToken = 0
        window = 0
        fixedStateBytes = 0
        quantizedGroupSize = Self.defaultQuantizedGroupSize
        isFromConfig = false
    }

    init(
        elementsPerToken: Double,
        keyElementsPerToken: Double,
        windowedElementsPerToken: Double,
        window: Int,
        fixedStateBytes: Int64,
        quantizedGroupSize: Int
    ) {
        self.elementsPerToken = elementsPerToken
        self.keyElementsPerToken = keyElementsPerToken
        self.windowedElementsPerToken = windowedElementsPerToken
        self.window = window
        self.fixedStateBytes = fixedStateBytes
        self.quantizedGroupSize = quantizedGroupSize
        self.isFromConfig = true
    }

    static let maxDimension = 1 << 16

    public init?(config root: [String: Any]) {
        let c = root["text_config"] as? [String: Any] ?? root
        if let xlstm = Self.xlstmGeometry(c) { self = xlstm; return }
        if let recurrent = Self.recurrentModelGeometry(c) ?? Self.photonGeometry(c) { self = recurrent; return }
        guard let layers = (c["num_hidden_layers"] as? Int) ?? (c["depth"] as? Int), (1 ... Self.maxDimension).contains(layers),
              let heads = Self.attentionHeads(c), (1 ... Self.maxDimension).contains(heads) else { return nil }
        let kvHeads = c["num_key_value_heads"] as? Int ?? heads
        let hiddenSize = (c["hidden_size"] as? Int) ?? (c["d_model"] as? Int)
        guard let headDim = c["head_dim"] as? Int ?? hiddenSize.map({ $0 / heads }),
              (1 ... Self.maxDimension).contains(headDim), (1 ... Self.maxDimension).contains(kvHeads) else { return nil }

        let shared = min(layers, max(0, c["num_kv_shared_layers"] as? Int ?? 0))
        let kinds = Self.visits(Array(Self.layerKinds(c, root: root, layers: layers).prefix(layers - shared)), c)
        let full = kinds.filter { $0 == .full }.count
        let windowedLayers = kinds.filter { $0 == .windowed }.count
        let linear = kinds.filter { $0 == .linear }.count
        let global = Self.fullAttentionShape(c, root: root, heads: heads, kvHeads: kvHeads, headDim: headDim)
        if let tucker = Self.tucker3dKVElements(root: root, fallbackLayers: full) {
            elementsPerToken = Double(tucker.total)
            keyElementsPerToken = Double(tucker.keys)
        } else {
            elementsPerToken = Double(full * global.heads * (global.keyDim + global.valueDim))
            keyElementsPerToken = Double(full * global.heads * global.keyDim)
        }
        windowedElementsPerToken = Self.kvBytesPerToken(
            layers: windowedLayers, kvHeads: kvHeads, headDim: headDim, bytesPerElement: 1
        )
        window = Self.slidingWindow(c)
        fixedStateBytes = Int64(linear) * Self.linearStateBytes(c, root: root)
            + Self.shortConvStateBytes(c, visits: kinds.count, kvHeads: kvHeads, headDim: headDim)
            + FastWeightFootprint.configFixedStateBytes(c)
            + Self.pleFixedStateBytes(c)
        quantizedGroupSize = Self.quantizedGroupSize(keyDim: global.keyDim, valueDim: global.valueDim)
            ?? Self.defaultQuantizedGroupSize
        isFromConfig = true
    }

    public static func quantizedGroupSize(keyDim: Int, valueDim: Int) -> Int? {
        supportedQuantizedGroupSizes
            .filter { keyDim.isMultiple(of: $0) && valueDim.isMultiple(of: $0) }
            .min { abs($0 - defaultQuantizedGroupSize) < abs($1 - defaultQuantizedGroupSize) }
    }

    static func fullAttentionShape(
        _ c: [String: Any], root: [String: Any]? = nil, heads: Int, kvHeads: Int, headDim: Int
    ) -> (heads: Int, keyDim: Int, valueDim: Int) {
        if let rank = c["kv_lora_rank"] as? Int, let rope = c["qk_rope_head_dim"] as? Int {
            let modelType = (c["model_type"] as? String ?? root?["model_type"] as? String ?? "").lowercased()
            if ["bailing_hybrid", "deepseek_v3", "deepseek-v3"].contains(modelType)
                || modelType.hasPrefix("raon1") || c["layer_group_size"] is Int {
                return (1, rank, rope)
            }
            if let nope = c["qk_nope_head_dim"] as? Int {
                return (heads, nope + rope, c["v_head_dim"] as? Int ?? nope)
            }
        }
        let dim = c["global_head_dim"] as? Int ?? headDim
        let globalHeads = c["attention_k_eq_v"] as? Bool == true ? c["num_global_key_value_heads"] as? Int : nil
        return (globalHeads ?? kvHeads, dim, dim)
    }

    public static func load(modelDirectory: URL) -> KVCacheGeometry? {
        guard let json = ModelCache.config(at: modelDirectory) else { return nil }
        return KVCacheGeometry(config: json)
    }

    public static func forModel(_ repoIdOrPath: String, parameters: Double) -> KVCacheGeometry {
        guard let dir = ModelCache.resolve(repoId: repoIdOrPath),
              let modified = try? dir.appendingPathComponent("config.json")
                .resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate else {
            return KVCacheGeometry(parameterProxy: parameters)
        }
        let key = dir.standardizedFileURL.path
        if let known = fromConfig.withLock({ $0[key] }), known.modified == modified { return known.geometry }
        guard let read = load(modelDirectory: dir) else { return KVCacheGeometry(parameterProxy: parameters) }
        fromConfig.withLock { $0[key] = (modified, read) }
        return read
    }

    public func bytes(tokens: TokenCount, kvPrecision: KVPrecision? = nil, zones: KVZones? = nil) -> ByteCount {
        let t = Double(max(0, tokens.rawValue))
        let windowed = window > 0 ? min(t, Double(window)) : t
        let exact = kvPrecision == nil ? t : min(t, Double(zones?.maxFullPrecisionTokens ?? 0))
        let middle = Double(zones?.keptMiddleTokens(Int(t - exact)) ?? Int(t - exact))
        let growing = exact * bytesPerToken(nil) + middle * bytesPerToken(zones?.middleStaysFullPrecision == true ? nil : kvPrecision)
        return ByteCount(Int64(growing + windowedElementsPerToken * windowed * Self.activationBytes) + fixedStateBytes)
    }

    public func conversionPeakBytes(tokens: TokenCount, kvPrecision: KVPrecision?, zones: KVZones? = nil) -> ByteCount {
        guard kvPrecision != nil, zones == nil else { return bytes(tokens: tokens, kvPrecision: kvPrecision, zones: zones) }
        let quantizedCopy = Double(max(0, tokens.rawValue)) * bytesPerToken(kvPrecision)
        return bytes(tokens: tokens) + ByteCount(Int64(quantizedCopy))
    }

    public func maxPromptTokens(fitting budget: ByteCount, kvPrecision: KVPrecision?, zones: KVZones? = nil) -> TokenCount {
        let unquantized = maxTokens(fitting: budget)
        guard kvPrecision != nil else { return unquantized }
        if zones != nil { return maxTokens(fitting: budget, kvPrecision: kvPrecision, zones: zones) }
        var fits = 0
        var tooMany = unquantized.rawValue + 1
        while tooMany - fits > 1 {
            let mid = fits + (tooMany - fits) / 2
            if conversionPeakBytes(tokens: TokenCount(mid), kvPrecision: kvPrecision) <= budget { fits = mid } else { tooMany = mid }
        }
        return TokenCount(fits)
    }

    public func maxTokens(
        fitting budget: ByteCount, kvPrecision: KVPrecision?, promptTokens: TokenCount, quantizedKVStart: Int = defaultQuantizedKVStart,
        zones: KVZones? = nil
    ) -> TokenCount {
        if zones != nil { return maxTokens(fitting: budget, kvPrecision: kvPrecision, zones: zones) }
        let unquantized = maxTokens(fitting: budget)
        guard kvPrecision != nil, unquantized.rawValue > quantizedKVStart else { return unquantized }
        let convertedAt = TokenCount(max(promptTokens.rawValue, quantizedKVStart + 1))
        guard conversionPeakBytes(tokens: convertedAt, kvPrecision: kvPrecision) <= budget else { return TokenCount(quantizedKVStart) }
        return maxTokens(fitting: budget, kvPrecision: kvPrecision)
    }

    public func maxTokens(fitting budget: ByteCount, kvPrecision: KVPrecision? = nil, zones: KVZones?) -> TokenCount {
        let uniform = maxTokens(fitting: budget, kvPrecision: kvPrecision).rawValue
        guard kvPrecision != nil, let zones, uniform < Int(Int32.max) else { return TokenCount(uniform) }
        var fits = min(uniform, maxTokens(fitting: budget).rawValue)
        var tooMany = Int(min(Double(uniform) / (1 - zones.evictedMiddleFraction), Double(Int32.max))) + 1
        while tooMany - fits > 1 {
            let mid = fits + (tooMany - fits) / 2
            if bytes(tokens: TokenCount(mid), kvPrecision: kvPrecision, zones: zones) <= budget { fits = mid } else { tooMany = mid }
        }
        return TokenCount(fits)
    }

    public func maxTokens(fitting budget: ByteCount, kvPrecision: KVPrecision? = nil) -> TokenCount {
        let room = Double(budget.rawValue - fixedStateBytes)
        guard room > 0 else { return 0 }
        let growing = bytesPerToken(kvPrecision)
        let windowed = windowedElementsPerToken * Self.activationBytes
        let tokens: Double
        if window > 0, windowed > 0, room >= (growing + windowed) * Double(window) {
            tokens = growing > 0 ? Double(window) + (room - (growing + windowed) * Double(window)) / growing : .infinity
        } else {
            tokens = growing + windowed > 0 ? room / (growing + windowed) : .infinity
        }
        return TokenCount(Int(min(tokens, Double(Int32.max))))
    }
}

extension KVCacheGeometry {
    enum LayerKind { case full, windowed, linear, cacheless }

    static func kind(of block: String) -> LayerKind {
        if block == "moe" || block == "mlp" { return .cacheless }
        if block.contains("sliding") { return .windowed }
        if ["linear", "mamba", "conv"].contains(where: { block.contains($0) }) { return .linear }
        return .full
    }

    static func layerKinds(_ c: [String: Any], root: [String: Any]? = nil, layers: Int) -> [LayerKind] {
        if let local = localLayerKinds(c, root: root, layers: layers) { return local }
        if let blockTypes = c["layers_block_type"] as? [String], !blockTypes.isEmpty {
            return blockTypes.map(kind(of:)) + Array(repeating: .cacheless, count: max(0, layers - blockTypes.count))
        }
        if let types = c["layer_types"] as? [String], types.count == layers {
            return types.map(kind(of:))
        }
        if let interval = c["full_attention_interval"] as? Int, interval > 0 {
            return (0..<layers).map { ($0 + 1) % interval == 0 ? .full : .linear }
        }
        if let period = c["attn_layer_period"] as? Int, period > 0 {
            let offset = c["attn_layer_offset"] as? Int ?? 0
            return (0..<layers).map { $0 % period == offset ? .full : .linear }
        }
        if let blocks = c["hybrid_override_pattern"] as? String ?? (c["hybrid_override_pattern"] as? [String])?.joined() {
            let kinds: [LayerKind] = blocks.map { $0 == "*" ? .full : $0 == "M" ? .linear : .cacheless }
            return kinds + Array(repeating: .cacheless, count: max(0, layers - kinds.count))
        }
        if let pattern = c["sliding_window_pattern"] as? Int, pattern > 0, c["sliding_window"] is Int {
            return (0..<layers).map { ($0 + 1) % pattern == 0 ? .full : .windowed }
        }
        return defaultLayerKinds(c, root: root, layers: layers)
    }

    private static func defaultLayerKinds(_ c: [String: Any], root: [String: Any]?, layers: Int) -> [LayerKind] {
        let modelType = (c["model_type"] as? String ?? root?["model_type"] as? String ?? "").lowercased()
        if modelType == "alice_ai" || modelType == "alice-ai" {
            return (0..<layers).map { ($0 + 1).isMultiple(of: 4) ? .full : .linear }
        }
        return Array(repeating: .full, count: layers)
    }

    static func linearStateBytes(_ c: [String: Any], root: [String: Any]? = nil) -> Int64 {
        if let mambaHeads = c["mamba_num_heads"] as? Int,
           let mambaDim = c["mamba_head_dim"] as? Int,
           let ssmState = c["ssm_state_size"] as? Int
        {
            let groups = max(1, c["n_groups"] as? Int ?? 1)
            let kernel = c["conv_kernel"] as? Int ?? 4
            let inner = mambaHeads * mambaDim
            let convChannels = inner + 2 * groups * ssmState
            let conv = Double(max(0, kernel - 1) * convChannels) * activationBytes
            let recurrent = Double(inner * ssmState) * recurrentStateBytes
            return Int64(conv + recurrent)
        }
        if let keyHeads = c["linear_num_key_heads"] as? Int,
           let valueHeads = c["linear_num_value_heads"] as? Int,
           let keyDim = c["linear_key_head_dim"] as? Int,
           let valueDim = c["linear_value_head_dim"] as? Int
        {
            let kernel = c["linear_conv_kernel_dim"] as? Int ?? 4
            let convChannels = 2 * keyHeads * keyDim + valueHeads * valueDim
            let conv = Double(max(0, kernel - 1) * convChannels) * activationBytes
            let recurrent = Double(valueHeads * valueDim * keyDim) * recurrentStateBytes
            return Int64(conv + recurrent)
        }
        return raonLinearStateBytes(c, root: root) ?? bailingLinearStateBytes(c)
    }

    static func pleFixedStateBytes(_ c: [String: Any]) -> Int64 {
        guard let pleIds = c["ple_layer_ids"] as? [Int], !pleIds.isEmpty,
              let hidden = c["hidden_size"] as? Int, hidden > 0 else { return 0 }
        let hcCount = max(1, c["hc_count"] as? Int ?? 4)
        let convKernel = max(1, c["ple_conv_kernel_size"] as? Int ?? 4)
        let ngramSize = max(1, (c["ngram_size"] as? Int) ?? (c["ple_ngram_size"] as? Int) ?? 2)
        let convStateLen = max(0, (convKernel - 1) * ngramSize)
        let convBytes = Int64(convStateLen) * Int64(hcCount * hidden) * Int64(activationBytes)
        let contextTokenBytes = Int64(max(0, ngramSize - 1)) * 8
        return Int64(pleIds.count) * (convBytes + contextTokenBytes)
    }

    public static func raonLayerCounts(_ root: [String: Any]) -> (linear: Int, full: Int)? {
        let c = root["text_config"] as? [String: Any] ?? root
        guard let layers = c["num_hidden_layers"] as? Int, (1 ... maxDimension).contains(layers),
              let kinds = raonLayerKinds(c, root: root, layers: layers) else { return nil }
        return (kinds.count { $0 == .linear }, kinds.count { $0 == .full })
    }

    static func isRaonConfig(_ c: [String: Any], root: [String: Any]?) -> Bool {
        let modelType = (c["model_type"] as? String ?? root?["model_type"] as? String)?.lowercased()
        return modelType?.hasPrefix("raon1") == true || c["rda_config"] != nil || root?["rda_config"] != nil
    }

    static func raonLayerKinds(_ c: [String: Any], root: [String: Any]? = nil, layers: Int) -> [LayerKind]? {
        let rda = c["rda_config"] as? [String: Any] ?? root?["rda_config"] as? [String: Any]
        let mla = rda?["mla_layers"] as? [Int] ?? c["mla_layers"] as? [Int] ?? root?["mla_layers"] as? [Int]
        let linear = rda?["rda_layers"] as? [Int] ?? c["rda_layers"] as? [Int] ?? root?["rda_layers"] as? [Int]
        guard mla?.isEmpty == false || linear?.isEmpty == false else { return nil }
        let mlaSet = Set(mla ?? [])
        let linearSet = Set(linear ?? [])
        let fallback: LayerKind = mla?.isEmpty == false ? .linear : .full
        return (0 ..< layers).map { index in
            let oneBased = index + 1
            if mlaSet.contains(oneBased) { return .full }
            if linearSet.contains(oneBased) { return .linear }
            return fallback
        }
    }

    static func raonLinearStateBytes(_ c: [String: Any], root: [String: Any]? = nil) -> Int64? {
        guard isRaonConfig(c, root: root) else { return nil }
        let rda = c["rda_config"] as? [String: Any] ?? root?["rda_config"] as? [String: Any]
        guard let heads = firstPositiveInt(["rda_num_heads", "num_heads"], in: [rda])
            ?? firstPositiveInt(["rda_num_heads", "num_attention_heads"], in: [c, root])
        else { return nil }
        let fallbackDim = firstPositiveInt(["head_dim"], in: [c, root]) ?? (c["hidden_size"] as? Int).map { $0 / heads }
        guard let qkDim = firstPositiveInt(["rda_qk_head_dim", "head_dim"], in: [rda])
            ?? firstPositiveInt(["rda_qk_head_dim"], in: [c, root]) ?? fallbackDim, qkDim > 0,
              let vDim = firstPositiveInt(["rda_v_head_dim", "head_dim"], in: [rda])
            ?? firstPositiveInt(["rda_v_head_dim"], in: [c, root]) ?? fallbackDim, vDim > 0
        else { return nil }
        let kernel = raonConvKernel(rda: rda, root: c)
        let convChannels = heads * (2 * qkDim + vDim)
        let conv = Double(max(0, kernel - 1) * convChannels) * activationBytes
        let recurrent = Double(heads * qkDim * vDim) * recurrentStateBytes
        return Int64(conv + recurrent)
    }

    private static func firstPositiveInt(_ keys: [String], in dicts: [[String: Any]?]) -> Int? {
        for dict in dicts {
            for key in keys {
                if let value = dict?[key] as? Int, value > 0 { return value }
            }
        }
        return nil
    }

    private static func raonConvKernel(rda: [String: Any]?, root: [String: Any]) -> Int {
        for key in ["use_short_conv", "short_conv"] {
            if (rda?[key] as? Bool ?? root[key] as? Bool) == false { return 0 }
        }
        if let nested = (rda?["short_conv"] as? [String: Any])?["kernel_size"] as? Int { return nested }
        for key in ["short_conv_kernel_size", "conv_kernel_size", "conv_kernel", "short_conv_kernel", "kernel_size", "conv_size", "linear_conv_kernel_dim"] {
            if let value = rda?[key] as? Int ?? root[key] as? Int { return value }
        }
        return 4
    }
}

extension ModelDefinition {
    public var kvGeometry: KVCacheGeometry {
        KVCacheGeometry.forModel(id, parameters: totalParameters)
    }
}

public struct KVZones: Sendable, Equatable {
    public let sinkTokens: Int
    public let windowTokens: Int
    public let migrationStep: Int
    public let evictedMiddleFraction: Double
    public private(set) var middleStaysFullPrecision = false

    public static let standard = KVZones(sinkTokens: 64, windowTokens: 1024, migrationStep: 256)
    public static let evictionFractions = 0.0...0.9

    public init(sinkTokens: Int, windowTokens: Int, migrationStep: Int, evictedMiddleFraction: Double = 0) {
        precondition(sinkTokens >= 0 && windowTokens >= 0 && migrationStep > 0, "KV zones need non-negative sizes and a positive migration step")
        precondition(Self.evictionFractions.contains(evictedMiddleFraction), "KV zones evict between 0 and 90% of the middle")
        self.sinkTokens = sinkTokens
        self.windowTokens = windowTokens
        self.migrationStep = migrationStep
        self.evictedMiddleFraction = evictedMiddleFraction
    }

    public func evicting(_ fraction: Double) -> KVZones {
        var zones = KVZones(sinkTokens: sinkTokens, windowTokens: windowTokens, migrationStep: migrationStep, evictedMiddleFraction: fraction)
        zones.middleStaysFullPrecision = middleStaysFullPrecision
        return zones
    }

    public func keepingMiddleFullPrecision() -> KVZones {
        var zones = self
        zones.middleStaysFullPrecision = true
        return zones
    }

    public var maxFullPrecisionTokens: Int { sinkTokens + windowTokens + migrationStep - 1 }

    public func keptMiddleTokens(_ middle: Int) -> Int {
        middle - Int((Double(middle) * evictedMiddleFraction).rounded(.down))
    }
}
