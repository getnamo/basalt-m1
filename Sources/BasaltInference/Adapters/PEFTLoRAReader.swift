import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum PEFTRankPatternEntry: Decodable, Equatable {
    case rank(Int)
    case mask([Bool])

    init(from decoder: Decoder) throws {
        let single = try decoder.singleValueContainer()
        if let intVal = try? single.decode(Int.self) {
            self = .rank(intVal)
        } else if let bools = try? single.decode([Bool].self) {
            self = .mask(bools)
        } else if let ints = try? single.decode([Int].self) {
            self = .mask(ints.map { $0 != 0 })
        } else {
            throw DecodingError.typeMismatch(Int.self, .init(codingPath: decoder.codingPath, debugDescription: "expected rank integer or boolean mask"))
        }
    }

    var scalarRank: Int? {
        if case .rank(let r) = self { return r }
        return nil
    }
}

struct PEFTLoRAConfiguration: Decodable, Equatable {
    var peftType: String
    var rank: Int
    var initRank: Int?
    var targetRank: Int?
    var alpha: Float
    var rsLoRA: Bool
    var dora: Bool
    var modulesToSave: [String]?
    var rankPattern: [String: PEFTRankPatternEntry]?
    var alphaPattern: [String: Float]?
    var initialization: String?
    var loftqConfig: PEFTLoFTQConfig?
    var basaltCompensated: Bool

    enum CodingKeys: String, CodingKey {
        case peftType = "peft_type", rank = "r", initRank = "init_r", targetRank = "target_r"
        case alpha = "lora_alpha", rsLoRA = "use_rslora", dora = "use_dora"
        case modulesToSave = "modules_to_save", rankPattern = "rank_pattern", alphaPattern = "alpha_pattern"
        case initialization = "init_lora_weights", loftqConfig = "loftq_config"
        case basaltCompensated = "basalt_compensated"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        peftType = try c.decode(String.self, forKey: .peftType)
        initRank = try c.decodeIfPresent(Int.self, forKey: .initRank)
        targetRank = try c.decodeIfPresent(Int.self, forKey: .targetRank)
        let decodedRank = try c.decodeIfPresent(Int.self, forKey: .rank)
        if let decodedRank {
            rank = decodedRank
        } else if peftType.uppercased() == "ADALORA", let fallback = initRank ?? targetRank {
            rank = fallback
        } else {
            rank = try c.decode(Int.self, forKey: .rank)
        }
        alpha = try c.decode(Float.self, forKey: .alpha)
        rsLoRA = try c.decodeIfPresent(Bool.self, forKey: .rsLoRA) ?? false
        dora = try c.decodeIfPresent(Bool.self, forKey: .dora) ?? false
        modulesToSave = try c.decodeIfPresent([String].self, forKey: .modulesToSave)
        rankPattern = try c.decodeIfPresent([String: PEFTRankPatternEntry].self, forKey: .rankPattern)
        alphaPattern = try c.decodeIfPresent([String: Float].self, forKey: .alphaPattern)
        if let strInit = try? c.decodeIfPresent(String.self, forKey: .initialization) {
            initialization = strInit
        } else {
            initialization = nil
        }
        loftqConfig = try c.decodeIfPresent(PEFTLoFTQConfig.self, forKey: .loftqConfig)
        basaltCompensated = try c.decodeIfPresent(Bool.self, forKey: .basaltCompensated) ?? false
    }

    static let baseChangingInitializations = ["pissa", "olora", "corda", "loftq"]

    var isAdaLoRA: Bool { peftType.uppercased() == "ADALORA" }
    var hasPatternOverrides: Bool { !(rankPattern ?? [:]).isEmpty || !(alphaPattern ?? [:]).isEmpty }
    var scale: Float { rsLoRA ? alpha / Float(rank).squareRoot() : alpha / Float(rank) }
    var refusal: String? { refusal(baseContext: PEFTBaseContext()) }

    func refusal(baseContext: PEFTBaseContext) -> String? {
        let upper = peftType.uppercased()
        if upper != "LORA" && upper != "ADALORA" { return "peft_type \(peftType) is not LORA or ADALORA" }
        if !(modulesToSave ?? []).isEmpty { return "modules_to_save \(modulesToSave ?? []) would replace whole modules, which a LoRA adapter cannot carry" }
        if let patternRefusal = validatePatterns(isAdaLoRA: upper == "ADALORA") { return patternRefusal }
        if let initialization, Self.baseChangingInitializations.contains(where: initialization.lowercased().hasPrefix) {
            if !allowsBaseChangingInit(initialization.lowercased(), baseContext: baseContext) {
                return "init_lora_weights \(initialization) trains against a changed base model; provide a matching quant_aligned_init base or pass --assume-residual-base"
            }
        }
        return rank > 0 && alpha > 0 && alpha.isFinite ? nil : "r \(rank) and lora_alpha \(alpha) must be positive and finite"
    }

    private func allowsBaseChangingInit(_ lowerInit: String, baseContext: PEFTBaseContext) -> Bool {
        if lowerInit.hasPrefix("corda") { return basaltCompensated }
        if basaltCompensated || baseContext.assumeResidualBase { return true }
        if baseContext.recomputeSpectralResidual && (lowerInit.hasPrefix("pissa") || lowerInit.hasPrefix("olora")) {
            return true
        }
        guard let manifestMethod = (baseContext.quantAlignedInit?.method ?? baseContext.quantAlignedInitMethod)?.lowercased() else {
            return false
        }
        return Self.matchesManifestMethod(lowerInit, manifestMethod: manifestMethod)
    }

    private static func matchesManifestMethod(_ lowerInit: String, manifestMethod: String) -> Bool {
        let map: [(prefix: String, allowed: Set<String>)] = [
            ("loftq", ["loftq"]),
            ("pissa", ["qpissa", "pissa"]),
            ("olora", ["olora"]),
        ]
        return map.contains { lowerInit.hasPrefix($0.prefix) && $0.allowed.contains(manifestMethod) }
    }

    private func validatePatterns(isAdaLoRA: Bool) -> String? {
        for (key, entry) in rankPattern ?? [:] {
            switch entry {
            case .rank(let value):
                if value <= 0 { return "rank_pattern[\(key)] must be positive, got \(value)" }
            case .mask:
                if !isAdaLoRA { return "rank_pattern[\(key)] mask is valid only for ADALORA" }
            }
        }
        for (key, value) in alphaPattern ?? [:] where !value.isFinite || value <= 0 {
            return "alpha_pattern[\(key)] must be finite and positive, got \(value)"
        }
        return nil
    }

    func resolvedRank(for path: String) -> Int {
        guard let matched = Self.longestMatchingValue(for: path, in: rankPattern)?.scalarRank else { return rank }
        return matched
    }

    func resolvedAlpha(for path: String) -> Float {
        Self.longestMatchingValue(for: path, in: alphaPattern) ?? alpha
    }

    func resolvedScale(for path: String, rank effectiveRank: Int) -> Float {
        let a = resolvedAlpha(for: path)
        return rsLoRA ? a / Float(effectiveRank).squareRoot() : a / Float(effectiveRank)
    }

    private static func longestMatchingValue<T>(for path: String, in map: [String: T]?) -> T? {
        guard let map, !map.isEmpty else { return nil }
        let matched = map.keys
            .filter { path == $0 || path.hasSuffix(".\($0)") || path.contains($0) }
            .max { lhs, rhs in lhs.count < rhs.count }
        return matched.flatMap { map[$0] }
    }
}

enum PEFTWeightKind {
    case loraA
    case loraB
    case loraE
    case rankNum
    case doraMagnitude
}

enum PEFTLoRAReader {
    struct Refused: Error, Equatable {
        let reason: String
    }

    static let weightsFile = "adapter_model.safetensors"

    static func isPEFT(_ directory: URL) -> Bool {
        guard let data = try? Data(contentsOf: directory.appending(component: "adapter_config.json")),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
        return object["peft_type"] != nil
    }

    static func container(at directory: URL, for model: Module, baseContext: PEFTBaseContext = PEFTBaseContext()) throws(Refused) -> LoRAContainer {
        let configuration = try loadConfiguration(at: directory)
        let raw = try loadWeights(at: directory)
        if let refusal = configuration.refusal(baseContext: baseContext) { throw Refused(reason: refusal) }
        guard !configuration.isAdaLoRA else { throw Refused(reason: "peft_type ADALORA uses AdaLoRA adapter loading") }
        guard !configuration.hasPatternOverrides else { throw Refused(reason: "rank_pattern or alpha_pattern requires heterogeneous adapter loading") }
        return try uniformContainer(configuration: configuration, raw: raw, for: model)
    }

    static func loadConfiguration(at directory: URL) throws(Refused) -> PEFTLoRAConfiguration {
        do {
            return try JSONDecoder().decode(PEFTLoRAConfiguration.self, from: Data(contentsOf: directory.appending(component: "adapter_config.json")))
        } catch {
            throw Refused(reason: "adapter_config.json is not a PEFT LoRA config: \(error)")
        }
    }

    static func loadWeights(at directory: URL) throws(Refused) -> [String: MLXArray] {
        do {
            return try MLX.loadArrays(url: directory.appending(component: weightsFile))
        } catch {
            throw Refused(reason: "\(weightsFile) is unreadable: \(error.localizedDescription)")
        }
    }

    static func restorableLinears(in model: Module, allowGlobalScale: Bool) -> [String: Linear] {
        Dictionary(
            model.namedModules().compactMap { path, module in
                (module as? Linear).flatMap { MLXInferenceEngine.restorable($0, allowGlobalScale: allowGlobalScale) ? (path, $0) : nil }
            },
            uniquingKeysWith: { first, _ in first }
        )
    }

    static func uniformContainer(configuration: PEFTLoRAConfiguration, raw: [String: MLXArray], for model: Module) throws(Refused) -> LoRAContainer {
        guard let lora = model as? LoRAModel else { throw Refused(reason: "the \(type(of: model)) architecture takes no LoRA adapter") }
        let linears = Dictionary(model.namedModules().compactMap { path, module -> (String, Linear)? in
            guard let linear = module as? Linear else { return nil }
            let allowed = configuration.dora
                ? MLXInferenceEngine.restorable(linear, allowGlobalScale: false)
                : MLXInferenceEngine.restorableForLoRA(linear)
            return allowed ? (path, linear) : nil
        }, uniquingKeysWith: { first, _ in first })
        let (parameters, keys) = try mapped(raw, linears: linears, dora: configuration.dora)
        let fineTuneType: LoRAConfiguration.FineTuneType = configuration.dora ? .dora : .lora
        let loraConfiguration = LoRAConfiguration(
            numLayers: lora.loraLayers.count, fineTuneType: fineTuneType,
            loraParameters: .init(rank: configuration.rank, scale: configuration.scale, keys: keys))
        return LoRAContainer(configuration: loraConfiguration, parameters: ModuleParameters.unflattened(parameters))
    }

    static func parseWeightKey(_ key: String) -> (peftPath: String, kind: PEFTWeightKind)? {
        let suffixes: [(String, PEFTWeightKind)] = [
            (".lora_A.default.weight", .loraA), (".lora_A.weight", .loraA), (".lora_A", .loraA),
            (".lora_B.default.weight", .loraB), (".lora_B.weight", .loraB), (".lora_B", .loraB),
            (".lora_E.default.weight", .loraE), (".lora_E.weight", .loraE), (".lora_E", .loraE),
            (".ranknum.default.weight", .rankNum), (".ranknum.default", .rankNum), (".ranknum.weight", .rankNum), (".ranknum", .rankNum),
            (".lora_magnitude_vector.default.weight", .doraMagnitude), (".lora_magnitude_vector.weight", .doraMagnitude),
            (".lora_magnitude_vector.default", .doraMagnitude), (".lora_magnitude_vector", .doraMagnitude),
        ]
        for (suffix, kind) in suffixes where key.hasSuffix(suffix) {
            let trimmed = String(key.dropLast(suffix.count).trimmingPrefix("base_model.model."))
            return (trimmed, kind)
        }
        return nil
    }

    static func normalizedMagnitude(_ tensor: MLXArray, expectedOutputs: Int? = nil) -> MLXArray? {
        if tensor.ndim == 1 {
            if let expectedOutputs, tensor.dim(0) != expectedOutputs { return nil }
            return tensor
        }
        if tensor.ndim == 2, tensor.dim(0) == 1 || tensor.dim(1) == 1 {
            let count = tensor.size
            if let expectedOutputs, count != expectedOutputs { return nil }
            return tensor.reshaped([count])
        }
        return nil
    }

    static func mapped(_ raw: [String: MLXArray], linears: [String: Linear], dora: Bool = false) throws(Refused) -> ([String: MLXArray], [String]) {
        var parameters = [String: MLXArray]()
        var keys = Set<String>()
        for (key, tensor) in raw {
            guard let parsed = parseWeightKey(key) else {
                throw Refused(reason: "\(key) is not a lora_A, lora_B, or lora_magnitude_vector weight")
            }
            if parsed.kind == .doraMagnitude && !dora { throw Refused(reason: "\(key) requires use_dora: true") }
            guard let path = modulePath(parsed.peftPath, in: linears), let linear = linears[path], let relative = layerRelative(path) else {
                throw Refused(reason: "\(key) belongs to no linear layer of this model")
            }
            let dtype = computeType(of: linear)
            switch parsed.kind {
            case .loraA: parameters["\(path).lora_a"] = tensor.transposed().asType(dtype)
            case .loraB: parameters["\(path).lora_b"] = tensor.transposed().asType(dtype)
            case .doraMagnitude:
                guard let normalized = normalizedMagnitude(tensor, expectedOutputs: linear.shape.0) else {
                    throw Refused(reason: "\(key) has shape \(tensor.shape), expected [\(linear.shape.0)]")
                }
                parameters["\(path).m"] = normalized.asType(dtype)
            case .loraE, .rankNum:
                throw Refused(reason: "\(key) is an AdaLoRA tensor inside a non-ADALORA adapter")
            }
            keys.insert(relative)
        }
        let paths = Set(parameters.keys.map { $0.split(separator: ".").dropLast().joined(separator: ".") })
        if let unpaired = paths.first(where: { parameters["\($0).lora_a"] == nil || parameters["\($0).lora_b"] == nil }) {
            throw Refused(reason: "\(unpaired) has only one of lora_A and lora_B")
        }
        if dora, let missingMag = paths.first(where: { parameters["\($0).m"] == nil }) {
            throw Refused(reason: "\(missingMag) has use_dora enabled but is missing lora_magnitude_vector")
        }
        guard !parameters.isEmpty else { throw Refused(reason: "\(weightsFile) holds no LoRA weights") }
        return (parameters, keys.sorted())
    }

    static let prefixRewrites: [(from: String, to: String)] = [
        ("", ""), ("model.language_model.", "language_model.model."), ("model.language_model.", "model."),
        ("model.language_model.", "language_model."), ("model.", "language_model.model."),
        ("", "language_model."), ("language_model.model.", "model."), ("language_model.", ""),
    ]

    static func modulePath(_ peftPath: String, in linears: [String: Linear]) -> String? {
        prefixRewrites.lazy.compactMap { rewrite -> String? in
            guard peftPath.hasPrefix(rewrite.from) else { return nil }
            let candidate = rewrite.to + peftPath.dropFirst(rewrite.from.count)
            return linears[candidate] == nil ? nil : candidate
        }.first
    }

    static func layerRelative(_ path: String) -> String? {
        let parts = path.split(separator: ".")
        guard let index = parts.indices.dropLast(2).first(where: { parts[$0] == "layers" && Int(parts[$0 + 1]) != nil }) else { return nil }
        return parts[(index + 2)...].joined(separator: ".")
    }

    static func computeType(of linear: Linear) -> DType {
        if let nf4 = linear as? NF4Linear {
            return nf4.scales.dtype.isFloatingPoint ? nf4.scales.dtype : .float16
        }
        if linear is Raon1GlobalScaledLinear {
            return .bfloat16
        }
        guard let quantized = linear as? QuantizedLinear else {
            return linear.weight.dtype.isFloatingPoint ? linear.weight.dtype : .bfloat16
        }
        let floats: Set<DType> = [.float16, .bfloat16, .float32]
        return [quantized.biases?.dtype, quantized.scales.dtype].compactMap { $0 }.first(where: floats.contains) ?? .bfloat16
    }
}
