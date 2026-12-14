import Foundation

extension UniversalBrainBaseConfiguration: Codable {
    private enum RootKeys: String, CodingKey {
        case modelType = "model_type"
        case brainModelConfig = "brain_model_config"
        case featureSpecs = "feature_specs"
        case encoder
        case encoderDim = "encoder_dim"
        case hiddenSize = "hidden_size"
        case dModel = "d_model"
        case depth
        case numHiddenLayers = "num_hidden_layers"
        case heads
        case numAttentionHeads = "num_attention_heads"
        case intermediateSize = "intermediate_size"
        case normEps = "norm_eps"
        case nRegisterTokens = "n_register_tokens"
        case modalityEmbedding = "modality_embedding"
        case tokenizers
        case torchDType = "torch_dtype"
        case dtype
    }

    private struct RawBrainModelConfig: Decodable {
        let encoder: UniversalBrainEncoderConfig?
        let encoderDim: Int?
        let nRegisterTokens: Int?
        let modalityEmbedding: Bool?
        let tokenizers: [String: RawTokenizerJSON]?

        enum CodingKeys: String, CodingKey {
            case encoder
            case encoderDim = "encoder_dim"
            case nRegisterTokens = "n_register_tokens"
            case modalityEmbedding = "modality_embedding"
            case tokenizers
        }
    }

    private struct RawFeatureSpec: Decodable {
        let frequency: Float?
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: RootKeys.self)
        let rawType = try c.decodeIfPresent(String.self, forKey: .modelType)
        modelType = rawType ?? Self.modelType
        torchDType = try c.decodeIfPresent(String.self, forKey: .torchDType)
            ?? c.decodeIfPresent(String.self, forKey: .dtype)

        if let bmc = try c.decodeIfPresent(RawBrainModelConfig.self, forKey: .brainModelConfig) {
            let specs = try c.decodeIfPresent([String: RawFeatureSpec].self, forKey: .featureSpecs) ?? [:]
            var enc = bmc.encoder ?? UniversalBrainEncoderConfig()
            if let explicitInter = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) {
                enc.intermediateSize = explicitInter
            }
            if let explicitEps = try c.decodeIfPresent(Float.self, forKey: .normEps) {
                enc.normEps = explicitEps
            }
            encoder = enc
            encoderDim = bmc.encoderDim ?? Self.defaultEncoderDim
            nRegisterTokens = bmc.nRegisterTokens ?? Self.defaultRegisterTokens
            modalityEmbedding = bmc.modalityEmbedding ?? true
            tokenizers = try Self.decodeTokenizerMap(bmc.tokenizers ?? [:], featureSpecs: specs)
            return
        }

        var enc = try c.decodeIfPresent(UniversalBrainEncoderConfig.self, forKey: .encoder) ?? UniversalBrainEncoderConfig()
        if let d = try c.decodeIfPresent(Int.self, forKey: .depth) ?? c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) {
            enc.depth = d
        }
        if let h = try c.decodeIfPresent(Int.self, forKey: .heads) ?? c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) {
            enc.heads = h
        }
        if let inter = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) { enc.intermediateSize = inter }
        if let eps = try c.decodeIfPresent(Float.self, forKey: .normEps) { enc.normEps = eps }
        encoder = enc
        encoderDim = try c.decodeIfPresent(Int.self, forKey: .encoderDim)
            ?? c.decodeIfPresent(Int.self, forKey: .hiddenSize)
            ?? c.decodeIfPresent(Int.self, forKey: .dModel)
            ?? Self.defaultEncoderDim
        nRegisterTokens = try c.decodeIfPresent(Int.self, forKey: .nRegisterTokens) ?? Self.defaultRegisterTokens
        modalityEmbedding = try c.decodeIfPresent(Bool.self, forKey: .modalityEmbedding) ?? true
        let rawTokenizers = try c.decodeIfPresent([String: RawTokenizerJSON].self, forKey: .tokenizers) ?? [:]
        tokenizers = try Self.decodeTokenizerMap(rawTokenizers, featureSpecs: [:])
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: RootKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(self.encoder, forKey: .encoder)
        try c.encode(encoderDim, forKey: .encoderDim)
        try c.encode(nRegisterTokens, forKey: .nRegisterTokens)
        try c.encode(modalityEmbedding, forKey: .modalityEmbedding)
        let keyed = Dictionary(uniqueKeysWithValues: tokenizers.map { ($0.key.rawValue, $0.value) })
        try c.encode(keyed, forKey: .tokenizers)
        try c.encodeIfPresent(torchDType, forKey: .torchDType)
    }

    private static func decodeTokenizerMap(
        _ rawMap: [String: RawTokenizerJSON],
        featureSpecs: [String: RawFeatureSpec]
    ) throws -> [UniversalBrainDeviceKind: UniversalBrainTokenizerSpec] {
        var out: [UniversalBrainDeviceKind: UniversalBrainTokenizerSpec] = [:]
        for (key, raw) in rawMap {
            guard let device = UniversalBrainDeviceKind(rawValue: key.lowercased()) else { continue }
            out[device] = raw.toSpec(device: device, featureFrequency: featureSpecs[key]?.frequency)
        }
        return out
    }
}

private struct RawTokenizerJSON: Decodable {
    struct Extractor: Decodable { let frequency: Float? }
    struct PosEmbed: Decodable {
        let name: String?
        let nSpatialDims: Int?
        let coordinateScale: Float?
        let minFrequency: Float?
        let maxFrequency: Float?
        let unknownPosition: Bool?
        let nDirectionFeatures: Int?
        let nCoilClasses: Int?
        let encoding: String?
        let nRegions: Int?
        let startSeconds: Float?
        let base: Float?
        let tokenTime: String?

        enum CodingKeys: String, CodingKey {
            case name, encoding, base
            case nSpatialDims = "n_spatial_dims"
            case coordinateScale = "coordinate_scale"
            case minFrequency = "min_frequency"
            case maxFrequency = "max_frequency"
            case unknownPosition = "unknown_position"
            case nDirectionFeatures = "n_direction_features"
            case nCoilClasses = "n_coil_classes"
            case nRegions = "n_regions"
            case startSeconds = "start_seconds"
            case tokenTime = "token_time"
        }
    }
    struct Patchifier: Decodable {
        let patchSize: Int?
        let posEmbed: PosEmbed?
        enum CodingKeys: String, CodingKey {
            case patchSize = "patch_size"
            case posEmbed = "pos_embed"
        }
    }
    struct Patchifiers: Decodable {
        let space: Patchifier?
        let time: Patchifier?
    }
    struct InputProj: Decodable {
        let name: String?
        let channels: [Int]?
        let kernelSizes: [Int]?
        let strides: [Int]?
        let paddings: [Int]?
        let groups: Int?
        let bias: Bool?
        let rank: Int?
        let sharedStage: String?
        let numPatches: Int?
        let inFeatures: Int?
        let inputSize: Int?
        let hiddenSizes: [Int]?

        enum CodingKeys: String, CodingKey {
            case name, channels, strides, paddings, groups, bias, rank
            case kernelSizes = "kernel_sizes"
            case sharedStage = "shared_stage"
            case numPatches = "num_patches"
            case inFeatures = "in_features"
            case inputSize = "input_size"
            case hiddenSizes = "hidden_sizes"
        }
    }

    let extractor: Extractor?
    let patchifiers: Patchifiers?
    let inputProj: InputProj?
    let canonicalPatchSize: Int?
    let canonicalSampleRateHz: Float?
    let canonicalInputProj: UniversalBrainInputProjectionSpec?
    let canonicalSpacePosEmbed: UniversalBrainSpacePosEmbedSpec?
    let canonicalTimePosEmbed: UniversalBrainTimePosEmbedSpec?

    enum CodingKeys: String, CodingKey {
        case extractor, patchifiers
        case inputProj = "input_proj"
        case canonicalPatchSize = "patchSize"
        case canonicalSampleRateHz = "sampleRateHz"
        case canonicalInputProj = "inputProj"
        case canonicalSpacePosEmbed = "spacePosEmbed"
        case canonicalTimePosEmbed = "timePosEmbed"
    }

    func toSpec(device: UniversalBrainDeviceKind, featureFrequency: Float?) -> UniversalBrainTokenizerSpec {
        if let canonicalPatchSize, let canonicalSampleRateHz, let canonicalInputProj, let canonicalSpacePosEmbed {
            return UniversalBrainTokenizerSpec(
                device: device, patchSize: canonicalPatchSize, sampleRateHz: canonicalSampleRateHz,
                inputProj: canonicalInputProj, spacePosEmbed: canonicalSpacePosEmbed,
                timePosEmbed: canonicalTimePosEmbed ?? UniversalBrainTimePosEmbedSpec()
            )
        }
        let patchSize = patchifiers?.time?.patchSize ?? Self.defaultPatchSize(for: device)
        let sampleRate = extractor?.frequency ?? featureFrequency ?? Self.defaultSampleRate(for: device)
        return UniversalBrainTokenizerSpec(
            device: device,
            patchSize: patchSize,
            sampleRateHz: sampleRate,
            inputProj: buildInputProj(device: device, patchSize: patchSize),
            spacePosEmbed: buildSpaceEmbed(device: device),
            timePosEmbed: buildTimeEmbed()
        )
    }

    private func buildInputProj(device: UniversalBrainDeviceKind, patchSize: Int) -> UniversalBrainInputProjectionSpec {
        let proj = inputProj
        switch proj?.name {
        case "PatchLayers":
            return .patchLayers(
                numPatches: proj?.numPatches ?? UniversalBrainBaseConfiguration.defaultFmriPatches,
                inFeatures: proj?.inFeatures ?? (UniversalBrainBaseConfiguration.defaultFmriVerticesPerPatch * patchSize),
                rank: proj?.rank,
                sharedStage: proj?.sharedStage ?? "first",
                bias: proj?.bias ?? true
            )
        case "Mlp":
            let defaultIn = device == .fnirs ? (2 * patchSize) : patchSize
            return .mlp(
                inFeatures: proj?.inFeatures ?? proj?.inputSize ?? defaultIn,
                hiddenSizes: proj?.hiddenSizes ?? [],
                bias: proj?.bias ?? true
            )
        default:
            return .convStack(
                channels: proj?.channels ?? [128, 128, 128, 128],
                kernelSizes: proj?.kernelSizes ?? [9, 7, 3, 3],
                strides: proj?.strides ?? [5, 4, 2, 2],
                paddings: proj?.paddings ?? [4, 3, 1, 1],
                groups: proj?.groups ?? 8
            )
        }
    }

    private func buildSpaceEmbed(device: UniversalBrainDeviceKind) -> UniversalBrainSpacePosEmbedSpec {
        let pe = patchifiers?.space?.posEmbed
        let nDims = pe?.nSpatialDims ?? 3
        let scale = pe?.coordinateScale ?? 5.0
        let minF = pe?.minFrequency ?? 1.0
        let maxF = pe?.maxFrequency ?? 32.0
        let unk = pe?.unknownPosition ?? true
        switch pe?.name {
        case "MegSensorEmbeddings":
            return .megSensor(
                nSpatialDims: nDims,
                nDirectionFeatures: pe?.nDirectionFeatures ?? 3,
                nCoilClasses: pe?.nCoilClasses ?? 2,
                coordinateScale: scale,
                minFrequency: minF,
                maxFrequency: maxF,
                unknownPosition: unk,
                encoding: pe?.encoding ?? "xyz"
            )
        case "ChannelFeatureEmbeddings":
            return .channelFeature(
                nSpatialDims: nDims,
                nRegions: pe?.nRegions ?? UniversalBrainBaseConfiguration.defaultRegionCount,
                nChannelTypes: UniversalBrainBaseConfiguration.defaultChannelTypeCount,
                coordinateScale: scale,
                minFrequency: minF,
                maxFrequency: maxF,
                unknownPosition: unk
            )
        default:
            return .channelPosition(
                nSpatialDims: nDims,
                coordinateScale: scale,
                minFrequency: minF,
                maxFrequency: maxF,
                unknownPosition: unk
            )
        }
    }

    private func buildTimeEmbed() -> UniversalBrainTimePosEmbedSpec {
        let te = patchifiers?.time?.posEmbed
        return UniversalBrainTimePosEmbedSpec(
            startSeconds: te?.startSeconds ?? 0.0,
            base: te?.base ?? 640.0,
            maxFrequency: te?.maxFrequency ?? 10.0,
            tokenTime: te?.tokenTime ?? "center"
        )
    }

    private static func defaultPatchSize(for device: UniversalBrainDeviceKind) -> Int {
        switch device {
        case .eeg, .meg: 100
        case .ieeg: 250
        case .fmri: 2
        case .fnirs: 10
        }
    }

    private static func defaultSampleRate(for device: UniversalBrainDeviceKind) -> Float {
        switch device {
        case .eeg, .meg: 200.0
        case .ieeg: 500.0
        case .fmri: 1.0
        case .fnirs: 5.0
        }
    }
}
