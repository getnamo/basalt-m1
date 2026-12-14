import Foundation

public enum GraniteDoclingRopeScalar: Codable, Sendable, Equatable {
    case bool(Bool)
    case int(Int)
    case float(Float)
    case ints([Int])
    case floats([Float])
    case string(String)

    public init(from decoder: any Decoder) throws {
        let c = try decoder.singleValueContainer()
        if let v = try? c.decode(Bool.self) { self = .bool(v) }
        else if let v = try? c.decode(Int.self) { self = .int(v) }
        else if let v = try? c.decode(Float.self) { self = .float(v) }
        else if let v = try? c.decode([Int].self) { self = .ints(v) }
        else if let v = try? c.decode([Float].self) { self = .floats(v) }
        else { self = .string(try c.decode(String.self)) }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .bool(let v): try c.encode(v)
        case .int(let v): try c.encode(v)
        case .float(let v): try c.encode(v)
        case .ints(let v): try c.encode(v)
        case .floats(let v): try c.encode(v)
        case .string(let v): try c.encode(v)
        }
    }

    public func asFloat() -> Float? {
        switch self {
        case .float(let v): v
        case .int(let v): Float(v)
        default: nil
        }
    }
}

public struct GraniteDoclingVisionConfiguration: Codable, Sendable, Equatable {
    public var modelType: String = "siglip_vision_model"
    public var hiddenSize: Int = 1152
    public var intermediateSize: Int = 4304
    public var numHiddenLayers: Int = 27
    public var numAttentionHeads: Int = 16
    public var imageSize: Int = 512
    public var tileSize: Int = 512
    public var patchSize: Int = 16
    public var numChannels: Int = 3
    public var layerNormEps: Float = 1e-6
    public var maxTiles: Int = 16
    public var useGlobalThumbnail: Bool = true
    public var outHiddenSize: Int? = nil
    public var scaleFactor: Int? = nil
    public var deepstackVisualIndexes: [Int] = []
    public var useFineRoute: Bool = false

    public var patchesPerSide: Int { tileSize / max(1, patchSize) }
    public var globalPatchesPerSide: Int { imageSize / max(1, patchSize) }
    public var headDim: Int { hiddenSize / max(1, numAttentionHeads) }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type", hiddenSize = "hidden_size", intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers", numAttentionHeads = "num_attention_heads"
        case imageSize = "image_size", tileSize = "tile_size", patchSize = "patch_size"
        case numChannels = "num_channels", layerNormEps = "layer_norm_eps"
        case maxTiles = "max_tiles", useGlobalThumbnail = "use_global_thumbnail"
        case outHiddenSize = "out_hidden_size", scaleFactor = "scale_factor"
        case deepstackVisualIndexes = "deepstack_visual_indexes", useFineRoute = "use_fine_route"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let img = try c.decodeIfPresent(Int.self, forKey: .imageSize) ?? 512
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "siglip_vision_model"
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 1152
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 4304
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 27
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 16
        imageSize = img
        tileSize = try c.decodeIfPresent(Int.self, forKey: .tileSize) ?? img
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 16
        numChannels = try c.decodeIfPresent(Int.self, forKey: .numChannels) ?? 3
        layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-6
        maxTiles = try c.decodeIfPresent(Int.self, forKey: .maxTiles) ?? 16
        useGlobalThumbnail = try c.decodeIfPresent(Bool.self, forKey: .useGlobalThumbnail) ?? true
        outHiddenSize = try c.decodeIfPresent(Int.self, forKey: .outHiddenSize)
        scaleFactor = try c.decodeIfPresent(Int.self, forKey: .scaleFactor)
        deepstackVisualIndexes = try c.decodeIfPresent([Int].self, forKey: .deepstackVisualIndexes) ?? []
        useFineRoute = try c.decodeIfPresent(Bool.self, forKey: .useFineRoute) ?? false
    }

    public func validate(scaleFactor: Int, path: String) throws(BasaltError) {
        guard hiddenSize > 0, intermediateSize > 0, numHiddenLayers > 0, numAttentionHeads > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "granite_docling vision dimensions and layers must be positive")
        }
        guard hiddenSize.isMultiple(of: numAttentionHeads) else {
            throw .modelConfigurationInvalid(path: path, reason: "granite_docling vision hidden_size (\(hiddenSize)) must divide num_attention_heads (\(numAttentionHeads))")
        }
        guard imageSize > 0, tileSize > 0, patchSize > 0, numChannels > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "granite_docling vision image/tile/patch/channel sizes must be positive")
        }
        guard imageSize.isMultiple(of: patchSize), tileSize.isMultiple(of: patchSize),
              (imageSize / patchSize).isMultiple(of: scaleFactor), (tileSize / patchSize).isMultiple(of: scaleFactor) else {
            throw .modelConfigurationInvalid(path: path, reason: "granite_docling patch grid must be divisible by patch_size (\(patchSize)) and scale_factor (\(scaleFactor))")
        }
        guard (1 ... 64).contains(maxTiles), layerNormEps.isFinite, layerNormEps > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "granite_docling vision max_tiles or layer_norm_eps out of range")
        }
        if let outHiddenSize, outHiddenSize <= 0 {
            throw .modelConfigurationInvalid(path: path, reason: "granite_docling vision out_hidden_size must be positive")
        }
        for idx in deepstackVisualIndexes {
            guard (0 ..< numHiddenLayers).contains(idx) else {
                throw .modelConfigurationInvalid(path: path, reason: "granite_docling deepstack_visual_indexes entry \(idx) out of bounds 0..<\(numHiddenLayers)")
            }
        }
        if useFineRoute {
            let fineScale = scaleFactor / 2
            guard scaleFactor.isMultiple(of: 2), fineScale > 0,
                  patchesPerSide.isMultiple(of: fineScale), globalPatchesPerSide.isMultiple(of: fineScale) else {
                throw .modelConfigurationInvalid(path: path, reason: "granite_docling use_fine_route requires even scale_factor dividing patch grid")
            }
        }
    }
}

public struct GraniteDoclingTextConfiguration: Codable, Sendable, Equatable {
    public var modelType: String = "granite"
    public var vocabSize: Int = 49152
    public var hiddenSize: Int = 2048
    public var intermediateSize: Int = 8192
    public var numHiddenLayers: Int = 40
    public var numAttentionHeads: Int = 32
    public var numKeyValueHeads: Int = 8
    public var headDim: Int = 64
    public var rmsNormEps: Float = 1e-5
    public var ropeTheta: Float = 10_000.0
    public var ropeScaling: [String: GraniteDoclingRopeScalar]? = nil
    public var maxPositionEmbeddings: Int = 131_072
    public var attentionBias: Bool = false
    public var mlpBias: Bool = false
    public var tieWordEmbeddings: Bool = true
    public var embeddingMultiplier: Float = 12.0
    public var logitsScaling: Float = 8.0
    public var residualMultiplier: Float = 0.22
    public var attentionMultiplier: Float = 0.125

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type", vocabSize = "vocab_size", hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size", numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads", numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim", rmsNormEps = "rms_norm_eps", ropeTheta = "rope_theta"
        case ropeScaling = "rope_scaling", maxPositionEmbeddings = "max_position_embeddings"
        case attentionBias = "attention_bias", mlpBias = "mlp_bias", tieWordEmbeddings = "tie_word_embeddings"
        case embeddingMultiplier = "embedding_multiplier", logitsScaling = "logits_scaling"
        case residualMultiplier = "residual_multiplier", attentionMultiplier = "attention_multiplier"
    }

    private enum AliasKeys: String, CodingKey { case ropeParameters = "rope_parameters" }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let a = try decoder.container(keyedBy: AliasKeys.self)
        let h = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 2048
        let heads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 32
        let hd = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? (h / max(1, heads))
        let rp = try a.decodeIfPresent([String: GraniteDoclingRopeScalar].self, forKey: .ropeParameters)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "granite"
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 49152
        hiddenSize = h
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 8192
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 40
        numAttentionHeads = heads
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? heads
        headDim = hd
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
        ropeScaling = try c.decodeIfPresent([String: GraniteDoclingRopeScalar].self, forKey: .ropeScaling) ?? rp
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? rp?["rope_theta"]?.asFloat() ?? 10_000.0
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 131_072
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        mlpBias = try c.decodeIfPresent(Bool.self, forKey: .mlpBias) ?? false
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true
        embeddingMultiplier = try c.decodeIfPresent(Float.self, forKey: .embeddingMultiplier) ?? 1.0
        logitsScaling = try c.decodeIfPresent(Float.self, forKey: .logitsScaling) ?? 1.0
        residualMultiplier = try c.decodeIfPresent(Float.self, forKey: .residualMultiplier) ?? 1.0
        attentionMultiplier = try c.decodeIfPresent(Float.self, forKey: .attentionMultiplier)
            ?? (1.0 / sqrt(Float(max(1, hd))))
    }

    public func validate(path: String) throws(BasaltError) {
        guard vocabSize > 0, hiddenSize > 0, intermediateSize > 0, numHiddenLayers > 0, maxPositionEmbeddings > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "granite_docling text dimensions must be positive")
        }
        guard numAttentionHeads > 0, numKeyValueHeads > 0, headDim > 0, headDim.isMultiple(of: 2),
              numAttentionHeads.isMultiple(of: numKeyValueHeads) else {
            throw .modelConfigurationInvalid(path: path, reason: "granite_docling text heads and even head_dim must be positive and divisible")
        }
        let scalars = [rmsNormEps, ropeTheta, embeddingMultiplier, logitsScaling, residualMultiplier, attentionMultiplier]
        guard scalars.allSatisfy({ $0.isFinite && $0 > 0 }) else {
            throw .modelConfigurationInvalid(path: path, reason: "granite_docling text scaling multipliers, rms_norm_eps, and rope_theta must be finite and positive")
        }
    }
}

public enum GraniteDoclingVariant: String, Codable, Sendable, Equatable, CaseIterable {
    case v2_2B = "2b"
    case v500M = "500m"
}

public struct GraniteDoclingConfiguration: Codable, Sendable, Equatable {
    public static let modelType = "granite_docling"
    public static let supportedModelTypes = [modelType, "granite-docling", "granite_docling_v2"]

    public var modelType: String
    public var textConfig: GraniteDoclingTextConfiguration
    public var visionConfig: GraniteDoclingVisionConfiguration
    public var scaleFactor: Int
    public var intermediateFusionLayers: [Int: Int]
    public var imageTokenId: Int
    public var vocabSize: Int
    public var tieWordEmbeddings: Bool
    public var densityRouterHiddenSize: Int?
    public var densityRouterThreshold: Float

    public var usesDeepStackConnector: Bool {
        !visionConfig.deepstackVisualIndexes.isEmpty
            || visionConfig.outHiddenSize != nil
            || visionConfig.useFineRoute
            || visionConfig.modelType == "granite_docling_vision"
    }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type", textConfig = "text_config", visionConfig = "vision_config"
        case scaleFactor = "scale_factor", pixelShuffleFactor = "pixel_shuffle_factor", pixelShuffle = "pixel_shuffle"
        case intermediateFusionLayers = "intermediate_fusion_layers"
        case imageTokenId = "image_token_id", imageTokenIndex = "image_token_index"
        case vocabSize = "vocab_size", tieWordEmbeddings = "tie_word_embeddings"
        case densityRouterHiddenSize = "density_router_hidden_size"
        case densityRouterThreshold = "density_router_threshold"
    }

    public init(
        textConfig: GraniteDoclingTextConfiguration = GraniteDoclingTextConfiguration(),
        visionConfig: GraniteDoclingVisionConfiguration = GraniteDoclingVisionConfiguration(),
        scaleFactor: Int = 2,
        intermediateFusionLayers: [Int: Int] = [:],
        imageTokenId: Int = 49150
    ) {
        self.modelType = Self.modelType
        self.textConfig = textConfig
        self.visionConfig = visionConfig
        self.scaleFactor = scaleFactor
        self.intermediateFusionLayers = intermediateFusionLayers
        self.imageTokenId = imageTokenId
        self.vocabSize = textConfig.vocabSize
        self.tieWordEmbeddings = textConfig.tieWordEmbeddings
        self.densityRouterHiddenSize = nil
        self.densityRouterThreshold = 0.4
    }

    public static func preset(_ variant: GraniteDoclingVariant) -> Self {
        switch variant {
        case .v2_2B:
            return GraniteDoclingConfiguration(
                textConfig: GraniteDoclingTextConfiguration(),
                visionConfig: GraniteDoclingVisionConfiguration(),
                scaleFactor: 2,
                intermediateFusionLayers: [6: 8, 12: 16, 18: 24, 24: 32],
                imageTokenId: 49150
            )
        case .v500M:
            let text = GraniteDoclingTextConfiguration {
                $0.hiddenSize = 1024
                $0.intermediateSize = 2816
                $0.numHiddenLayers = 24
                $0.numAttentionHeads = 16
                $0.numKeyValueHeads = 4
            }
            let vision = GraniteDoclingVisionConfiguration {
                $0.hiddenSize = 768
                $0.intermediateSize = 3072
                $0.numHiddenLayers = 12
                $0.numAttentionHeads = 12
                $0.maxTiles = 12
            }
            return GraniteDoclingConfiguration(
                textConfig: text,
                visionConfig: vision,
                scaleFactor: 2,
                intermediateFusionLayers: [3: 6, 6: 12, 9: 18],
                imageTokenId: 49150
            )
        }
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let text = try c.decodeIfPresent(GraniteDoclingTextConfiguration.self, forKey: .textConfig) ?? GraniteDoclingTextConfiguration()
        let vision = try c.decodeIfPresent(GraniteDoclingVisionConfiguration.self, forKey: .visionConfig) ?? GraniteDoclingVisionConfiguration()
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        textConfig = text
        visionConfig = vision
        scaleFactor = try c.decodeIfPresent(Int.self, forKey: .scaleFactor)
            ?? (try c.decodeIfPresent(Int.self, forKey: .pixelShuffleFactor))
            ?? (try c.decodeIfPresent(Int.self, forKey: .pixelShuffle)) ?? vision.scaleFactor ?? 2
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: .imageTokenId)
            ?? (try c.decodeIfPresent(Int.self, forKey: .imageTokenIndex)) ?? 49150
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? text.vocabSize
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? text.tieWordEmbeddings
        densityRouterHiddenSize = try c.decodeIfPresent(Int.self, forKey: .densityRouterHiddenSize)
        densityRouterThreshold = try c.decodeIfPresent(Float.self, forKey: .densityRouterThreshold) ?? 0.4
        intermediateFusionLayers = try Self.decodeFusionLayers(c, visionLayers: vision.numHiddenLayers)
    }

    private static func decodeFusionLayers(_ c: KeyedDecodingContainer<CodingKeys>, visionLayers: Int) throws -> [Int: Int] {
        guard c.contains(.intermediateFusionLayers) else { return [:] }
        if let dict = try? c.decode([String: Int].self, forKey: .intermediateFusionLayers) {
            var mapped: [Int: Int] = [:]
            for (k, v) in dict {
                guard let key = Int(k) else {
                    throw DecodingError.dataCorruptedError(forKey: .intermediateFusionLayers, in: c, debugDescription: "Non-integer vision tap key '\(k)'")
                }
                mapped[key] = v
            }
            return mapped
        }
        if let list = try? c.decode([Int].self, forKey: .intermediateFusionLayers) {
            let step = max(1, visionLayers / max(1, list.count + 1))
            return Dictionary(uniqueKeysWithValues: list.enumerated().map { (min(visionLayers - 1, ($0.offset + 1) * step - 1), $0.element) })
        }
        return [:]
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(textConfig, forKey: .textConfig)
        try c.encode(visionConfig, forKey: .visionConfig)
        try c.encode(scaleFactor, forKey: .scaleFactor)
        try c.encode(imageTokenId, forKey: .imageTokenId)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
        try c.encodeIfPresent(densityRouterHiddenSize, forKey: .densityRouterHiddenSize)
        try c.encode(densityRouterThreshold, forKey: .densityRouterThreshold)
        try c.encode(Dictionary(uniqueKeysWithValues: intermediateFusionLayers.map { (String($0.key), $0.value) }), forKey: .intermediateFusionLayers)
    }

    public func validated(path: String = "config.json") throws(BasaltError) -> Self {
        guard Self.supportedModelTypes.contains(modelType.lowercased()) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported model_type '\(modelType)' for GraniteDocling")
        }
        guard (1 ... 16).contains(scaleFactor) else {
            throw .modelConfigurationInvalid(path: path, reason: "granite_docling scale_factor (\(scaleFactor)) must be in 1...16")
        }
        try visionConfig.validate(scaleFactor: scaleFactor, path: path)
        try textConfig.validate(path: path)
        if let outHidden = visionConfig.outHiddenSize, outHidden != textConfig.hiddenSize {
            throw .modelConfigurationInvalid(path: path, reason: "granite_docling vision out_hidden_size (\(outHidden)) must equal text hidden_size (\(textConfig.hiddenSize))")
        }
        if usesDeepStackConnector, !textConfig.hiddenSize.isMultiple(of: 4) {
            throw .modelConfigurationInvalid(path: path, reason: "granite_docling text hidden_size (\(textConfig.hiddenSize)) must divide 4 for 2D sinusoidal connector embeddings")
        }
        if let routerHidden = densityRouterHiddenSize {
            guard routerHidden > 0, visionConfig.useFineRoute else {
                throw .modelConfigurationInvalid(path: path, reason: "granite_docling density_router requires positive hidden size and use_fine_route=true")
            }
        }
        guard densityRouterThreshold.isFinite, (0.0 ... 1.0).contains(densityRouterThreshold) else {
            throw .modelConfigurationInvalid(path: path, reason: "granite_docling density_router_threshold must be finite in 0...1")
        }
        guard vocabSize == textConfig.vocabSize, imageTokenId >= 0, imageTokenId < textConfig.vocabSize else {
            throw .modelConfigurationInvalid(path: path, reason: "granite_docling image_token_id (\(imageTokenId)) must be in 0..<\(textConfig.vocabSize) and match vocab_size")
        }
        for (visionLayer, decoderLayer) in intermediateFusionLayers {
            guard (0 ..< visionConfig.numHiddenLayers).contains(visionLayer), (0 ..< textConfig.numHiddenLayers).contains(decoderLayer) else {
                throw .modelConfigurationInvalid(path: path, reason: "granite_docling fusion layer (\(visionLayer)->\(decoderLayer)) out of bounds")
            }
        }
        return self
    }
}

public enum GraniteDocLang: Sendable {
    public enum BlockKind: String, Sendable, Equatable, Codable {
        case title, sectionHeader, text, listItem, table, formula, code, caption, footnote, picture, pageHeader, pageFooter
    }

    public struct BoundingBox: Sendable, Equatable, Codable {
        public let x1: Int
        public let y1: Int
        public let x2: Int
        public let y2: Int

        public init(x1: Int, y1: Int, x2: Int, y2: Int) {
            (self.x1, self.y1, self.x2, self.y2) = (x1, y1, x2, y2)
        }
    }

    public struct Block: Sendable, Equatable, Codable {
        public let kind: BlockKind
        public let level: Int
        public let content: String
        public let bbox: BoundingBox?
        public let readingOrder: Int
    }

    public struct Document: Sendable, Equatable, Codable {
        public let blocks: [Block]
        public let markdown: String
        public let tables: [String]
        public let formulas: [String]
    }

    private static let blockTagRegex = try? NSRegularExpression(
        pattern: #"<(title|section_header_level_(\d)|section_header|text|paragraph|list_item|otsl|table|formula|code|caption|footnote|page_header|page_footer|picture)>([\s\S]*?)</\1>"#
    )

    public static func parse(_ raw: String, sortByReadingOrder: Bool = false) -> Document {
        let stripped = stripDocumentWrappers(raw)
        var parsed = parseTaggedBlocks(stripped)
        if parsed.isEmpty {
            let trimmed = stripLocations(stripped).trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                parsed = [Block(kind: .text, level: 0, content: trimmed, bbox: extractBBox(stripped), readingOrder: 0)]
            }
        }
        let ordered = sortByReadingOrder ? orderByReadingGeometry(parsed) : parsed
        let markdown = ordered.compactMap(formatMarkdown).joined(separator: "\n\n")
        return Document(
            blocks: ordered, markdown: markdown,
            tables: ordered.filter { $0.kind == .table }.map(\.content),
            formulas: ordered.filter { $0.kind == .formula }.map(\.content)
        )
    }

    public static func extractMarkdown(_ raw: String, sortByReadingOrder: Bool = false) -> String {
        parse(raw, sortByReadingOrder: sortByReadingOrder).markdown
    }

    public static func otslToMarkdown(_ otsl: String) -> String {
        let rows = OTSLTable.grid(otsl)
        guard !rows.isEmpty else { return otsl.trimmingCharacters(in: .whitespacesAndNewlines) }
        var lines: [String] = []
        for (idx, row) in rows.enumerated() {
            let cells = row.map { $0.text.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "|", with: "\\|") }
            lines.append("| " + cells.joined(separator: " | ") + " |")
            if idx == 0 {
                lines.append("| " + Array(repeating: "---", count: cells.count).joined(separator: " | ") + " |")
            }
        }
        return lines.joined(separator: "\n")
    }

    public static func otslToHTML(_ otsl: String) -> String { OTSLTable.html(otsl) }

    public static func cleanLaTeX(_ raw: String) -> String {
        var text = stripLocations(raw).trimmingCharacters(in: .whitespacesAndNewlines)
        for (open, close) in [("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")] {
            if text.hasPrefix(open), text.hasSuffix(close), text.count >= open.count + close.count {
                text = String(text.dropFirst(open.count).dropLast(close.count)).trimmingCharacters(in: .whitespacesAndNewlines)
                break
            }
        }
        text = text.replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .replacingOccurrences(of: "{ ", with: "{").replacingOccurrences(of: " }", with: "}")
        let openBraces = text.count { $0 == "{" }, closeBraces = text.count { $0 == "}" }
        if openBraces > closeBraces { text += String(repeating: "}", count: openBraces - closeBraces) }
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func stripDocumentWrappers(_ raw: String) -> String {
        ["<doctag>", "</doctag>", "<doclang>", "</doclang>"].reduce(raw.trimmingCharacters(in: .whitespacesAndNewlines)) {
            $0.replacingOccurrences(of: $1, with: "")
        }
    }

    private static func parseTaggedBlocks(_ input: String) -> [Block] {
        guard let regex = blockTagRegex else { return [] }
        let nsInput = input as NSString
        var blocks: [Block] = []
        for match in regex.matches(in: input, range: NSRange(location: 0, length: nsInput.length)) {
            let tag = nsInput.substring(with: match.range(at: 1))
            let levelRange = match.range(at: 2)
            let level = levelRange.location != NSNotFound ? (Int(nsInput.substring(with: levelRange)) ?? 1) : 1
            let body = nsInput.substring(with: match.range(at: 3))
            let (kind, cleaned) = normalizeTag(tag: tag, body: body)
            if !cleaned.isEmpty || kind == .picture {
                blocks.append(Block(kind: kind, level: level, content: cleaned, bbox: extractBBox(body), readingOrder: blocks.count))
            }
        }
        return blocks
    }

    private static func normalizeTag(tag: String, body: String) -> (BlockKind, String) {
        let noLoc = stripLocations(body).trimmingCharacters(in: .whitespacesAndNewlines)
        switch tag {
        case "title": return (.title, noLoc)
        case "section_header": return (.sectionHeader, noLoc)
        case _ where tag.hasPrefix("section_header_level_"): return (.sectionHeader, noLoc)
        case "list_item": return (.listItem, noLoc)
        case "otsl", "table":
            return (.table, noLoc.contains("<fcel>") || noLoc.contains("<ecel>") ? otslToMarkdown(noLoc) : noLoc)
        case "formula": return (.formula, cleanLaTeX(noLoc))
        case "code": return (.code, noLoc)
        case "caption": return (.caption, noLoc)
        case "footnote": return (.footnote, noLoc)
        case "page_header": return (.pageHeader, noLoc)
        case "page_footer": return (.pageFooter, noLoc)
        case "picture": return (.picture, noLoc)
        default: return (.text, noLoc)
        }
    }

    private static func extractBBox(_ text: String) -> BoundingBox? {
        guard let m = text.firstMatch(of: #/<loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)>/#),
              let x1 = Int(m.output.1), let y1 = Int(m.output.2), let x2 = Int(m.output.3), let y2 = Int(m.output.4) else {
            return nil
        }
        return BoundingBox(x1: x1, y1: y1, x2: x2, y2: y2)
    }

    private static func stripLocations(_ text: String) -> String {
        text.replacingOccurrences(of: #"<loc_\d+>"#, with: "", options: .regularExpression)
    }

    private static func orderByReadingGeometry(_ blocks: [Block]) -> [Block] {
        blocks.sorted { lhs, rhs in
            guard let a = lhs.bbox, let b = rhs.bbox else { return lhs.readingOrder < rhs.readingOrder }
            let bandA = a.y1 / 20, bandB = b.y1 / 20
            return bandA != bandB ? bandA < bandB : (a.x1 != b.x1 ? a.x1 < b.x1 : lhs.readingOrder < rhs.readingOrder)
        }.enumerated().map { Block(kind: $1.kind, level: $1.level, content: $1.content, bbox: $1.bbox, readingOrder: $0) }
    }

    private static func formatMarkdown(_ block: Block) -> String? {
        switch block.kind {
        case .title: return "# \(block.content)"
        case .sectionHeader: return "\(String(repeating: "#", count: max(1, min(6, block.level)))) \(block.content)"
        case .listItem: return "- \(block.content)"
        case .formula: return "$$\n\(block.content)\n$$"
        case .code: return "```\n\(block.content)\n```"
        case .picture: return block.content.isEmpty ? "[figure]" : "![\(block.content)]"
        case .pageHeader, .pageFooter, .table, .caption, .footnote, .text: return block.content.isEmpty ? nil : block.content
        }
    }
}
