import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct DeepseekVLV2ImageLayout: Equatable, Sendable {
    package let side: Int
    package let columns: Int
    package let rows: Int
    package let tile: Int
    package let totalStride: Int
    package let downsampleRatio: Int
    package var includeSeparator: Bool = true

    package init(
        side: Int,
        columns: Int = 1,
        rows: Int = 1,
        tile: Int = 0,
        totalStride: Int = 64,
        downsampleRatio: Int = 1
    ) {
        self.side = side
        self.columns = columns
        self.rows = rows
        self.tile = tile
        self.totalStride = max(1, totalStride)
        self.downsampleRatio = max(1, downsampleRatio)
    }

    package func withSeparator(_ included: Bool) -> Self {
        var copy = self
        copy.includeSeparator = included
        return copy
    }

    package var tiled: Bool { columns * rows > 1 && tile > 0 }
    package var frames: [THW] { tiled ? [THW(1, side, side), THW(rows, columns, tile)] : [THW(1, side, side)] }
    package var globalValues: Int { side * side * 3 }
    package var values: Int { globalValues + (tiled ? columns * rows * tile * tile * 3 : 0) }

    package func tokensPerSide(_ imageSide: Int) -> Int {
        let grid = max(1, imageSide / totalStride)
        let pooled = max(1, (grid + downsampleRatio - 1) / downsampleRatio)
        return pooled * pooled
    }

    package var tokens: Int {
        let globalTokens = tokensPerSide(side)
        let localTokens = tiled ? columns * rows * tokensPerSide(tile) : 0
        return globalTokens + localTokens + (includeSeparator ? 1 : 0)
    }

    package static func parse(
        _ frames: [THW],
        configuration: DeepseekVLV2Configuration,
        includeSeparator: Bool = true
    ) throws(BasaltError) -> [Self] {
        guard !frames.isEmpty else {
            throw .invalidRequestStructure(details: "DeepseekVLV2: image frames cannot be empty")
        }
        let stride = configuration.visionConfig.sam.totalPatchStride
        let ratio = configuration.projectorConfig.downsampleRatio
        if frames.count.isMultiple(of: 2), hasTileGridPairs(frames, stride: stride) {
            return try strideLoop(frames, stride: stride, ratio: ratio, includeSeparator: includeSeparator)
        }
        return try frames.enumerated().map { idx, view throws(BasaltError) in
            try validateSquareView(view, index: idx + 1, stride: stride)
            return Self(side: view.h, totalStride: stride, downsampleRatio: ratio).withSeparator(includeSeparator)
        }
    }

    private static func hasTileGridPairs(_ frames: [THW], stride: Int) -> Bool {
        let grid = frames[1]
        return grid.w == 0 || grid.t > 1 || grid.h != grid.w || grid.h < stride
    }

    private static func strideLoop(
        _ frames: [THW], stride: Int, ratio: Int, includeSeparator: Bool
    ) throws(BasaltError) -> [Self] {
        var layouts: [Self] = []
        for idx in Swift.stride(from: 0, to: frames.count, by: 2) {
            let (view, grid) = (frames[idx], frames[idx + 1])
            try validateSquareView(view, index: idx / 2 + 1, stride: stride)
            guard grid.t > 0, grid.h > 0 else {
                throw .invalidRequestStructure(details: "DeepseekVLV2: invalid tile grid dimensions")
            }
            if grid.t * grid.h > 1 {
                guard grid.w > 0, grid.w.isMultiple(of: stride) else {
                    throw .invalidRequestStructure(details: "DeepseekVLV2: tile side \(grid.w) must be divisible by \(stride)")
                }
            }
            layouts.append(
                Self(side: view.h, columns: grid.h, rows: grid.t, tile: grid.w, totalStride: stride, downsampleRatio: ratio)
                    .withSeparator(includeSeparator)
            )
        }
        return layouts
    }

    private static func validateSquareView(_ view: THW, index: Int, stride: Int) throws(BasaltError) {
        guard view.t == 1, view.h == view.w, view.h > 0, view.h.isMultiple(of: stride) else {
            throw .invalidRequestStructure(details: "DeepseekVLV2: image \(index) view must be a square multiple of \(stride) pixels")
        }
    }
}

package final class DeepseekVLV2SAMPatchEmbed: Module {
    @ModuleInfo(key: "proj") var proj: Conv2d

    init(_ config: DeepseekVLV2SAMConfig) {
        _proj.wrappedValue = Conv2d(
            inputChannels: 3, outputChannels: config.width, kernelSize: .init(config.patchSize), stride: .init(config.patchSize)
        )
    }
}

package final class DeepseekVLV2SAMBlock: Module {
    let window: Int
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "attn") var attn: DeepSeekOCRSAM.Attention
    @ModuleInfo(key: "mlp") var mlp: DeepSeekOCRSAM.MLP

    init(_ config: DeepseekVLV2SAMConfig, layer: Int, grid: Int) {
        window = config.globalAttnIndexes.contains(layer) ? 0 : config.windowSize
        _norm1.wrappedValue = LayerNorm(dimensions: config.width, eps: 1e-6)
        _norm2.wrappedValue = LayerNorm(dimensions: config.width, eps: 1e-6)
        _attn.wrappedValue = DeepSeekOCRSAM.Attention(dimensions: config.width, heads: config.heads, side: window > 0 ? window : grid)
        _mlp.wrappedValue = DeepSeekOCRSAM.MLP(dimensions: config.width, hidden: config.width * 4)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = norm1(x)
        let y = x + (window > 0 ? windowed(h) : attn(h))
        return y + mlp(norm2(y))
    }

    private func windowed(_ x: MLXArray) -> MLXArray {
        let (b, h, w, c, s) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3), window)
        let (ph, pw) = ((s - h % s) % s, (s - w % s) % s)
        let padded = ph + pw > 0 ? MLX.padded(x, widths: [0, .init((0, ph)), .init((0, pw)), 0]) : x
        let (hp, wp) = (h + ph, w + pw)
        let windows = padded.reshaped(b, hp / s, s, wp / s, s, c).transposed(0, 1, 3, 2, 4, 5).reshaped(-1, s, s, c)
        let merged = attn(windows).reshaped(b, hp / s, wp / s, s, s, -1).transposed(0, 1, 3, 2, 4, 5).reshaped(b, hp, wp, -1)
        return merged[0..., ..<h, ..<w]
    }
}

package final class DeepseekVLV2SAMEncoder: Module {
    @ModuleInfo(key: "patch_embed") var patchEmbed: DeepseekVLV2SAMPatchEmbed
    @ParameterInfo(key: "pos_embed") var posEmbed: MLXArray
    @ModuleInfo(key: "blocks") var blocks: [DeepseekVLV2SAMBlock]
    @ModuleInfo(key: "neck") var neck: [UnaryLayer]
    @ModuleInfo(key: "net_2") var net2: Conv2d
    @ModuleInfo(key: "net_3") var net3: Conv2d

    init(_ config: DeepseekVLV2SAMConfig, imageSize: Int) {
        let resolvedSide = config.imageSize ?? imageSize
        let grid = max(1, resolvedSide / config.patchSize)
        let neckC = config.neckChannels
        let down = config.downsampleChannels
        _patchEmbed.wrappedValue = DeepseekVLV2SAMPatchEmbed(config)
        _posEmbed.wrappedValue = zeros([1, grid, grid, config.width])
        _blocks.wrappedValue = (0 ..< config.layers).map { DeepseekVLV2SAMBlock(config, layer: $0, grid: grid) }
        _neck.wrappedValue = [
            Conv2d(inputChannels: config.width, outputChannels: neckC, kernelSize: 1, bias: false),
            LayerNorm(dimensions: neckC, eps: 1e-6),
            Conv2d(inputChannels: neckC, outputChannels: neckC, kernelSize: 3, padding: 1, bias: false),
            LayerNorm(dimensions: neckC, eps: 1e-6),
        ]
        _net2.wrappedValue = Conv2d(inputChannels: neckC, outputChannels: down[0], kernelSize: 3, stride: 2, padding: 1, bias: false)
        _net3.wrappedValue = Conv2d(inputChannels: down[0], outputChannels: down[1], kernelSize: 3, stride: 2, padding: 1, bias: false)
    }

    func callAsFunction(_ pixels: MLXArray) -> MLXArray {
        var x = patchEmbed.proj(pixels)
        x = x + DeepSeekOCRResample.positions(posEmbed[0], side: x.dim(1))[.newAxis]
        for block in blocks { x = block(x) }
        for layer in neck { x = layer(x) }
        return net3(net2(x))
    }
}

package final class DeepseekVLV2CLIPEmbeddings: Module {
    let numPositions: Int
    @ParameterInfo(key: "class_embedding") var classEmbedding: MLXArray
    @ModuleInfo(key: "patch_embedding") var patchEmbedding: Conv2d
    @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding

    init(_ config: DeepseekVLV2CLIPConfig) {
        let side = max(1, config.imageSize / config.patchSize)
        self.numPositions = side * side + 1
        _classEmbedding.wrappedValue = zeros([config.width])
        _patchEmbedding.wrappedValue = Conv2d(
            inputChannels: 3, outputChannels: config.width, kernelSize: .init(config.patchSize), stride: .init(config.patchSize), bias: false
        )
        _positionEmbedding.wrappedValue = Embedding(embeddingCount: numPositions, dimensions: config.width)
    }

    func callAsFunction(_ samFeatures: MLXArray) -> MLXArray {
        let (b, side) = (samFeatures.dim(0), samFeatures.dim(1))
        let table = positionEmbedding(MLXArray(Int32(0) ..< Int32(numPositions)))
        let dtype = table.dtype
        let patches = samFeatures.reshaped(b, side * side, -1)
        let cls = broadcast(classEmbedding, to: [b, 1, classEmbedding.dim(0)]).asType(dtype)
        let source = max(1, Int(Double(table.dim(0) - 1).squareRoot()))
        let grid = DeepSeekOCRResample.positions(table[1...].reshaped(source, source, -1), side: side)
        let positions = concatenated([table[..<1], grid.reshaped(side * side, -1)], axis: 0)
        return concatenated([cls, patches], axis: 1) + positions.asType(dtype)
    }
}

package final class DeepseekVLV2CLIPLayer: Module {
    @ModuleInfo(key: "self_attn") var attention: DeepSeekOCRCLIP.Attention
    @ModuleInfo(key: "layer_norm1") var norm1: LayerNorm
    @ModuleInfo(key: "layer_norm2") var norm2: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: DeepSeekOCRCLIP.MLP

    init(_ config: DeepseekVLV2CLIPConfig) {
        let hidden = max(1, Int((Float(config.width) * config.mlpRatio).rounded()))
        _attention.wrappedValue = DeepSeekOCRCLIP.Attention(dimensions: config.width, heads: config.heads)
        _norm1.wrappedValue = LayerNorm(dimensions: config.width, eps: 1e-5)
        _norm2.wrappedValue = LayerNorm(dimensions: config.width, eps: 1e-5)
        _mlp.wrappedValue = DeepSeekOCRCLIP.MLP(dimensions: config.width, hidden: hidden)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + attention(norm1(x))
        return h + mlp(norm2(h))
    }
}

package final class DeepseekVLV2CLIPTransformer: Module {
    @ModuleInfo(key: "layers") var layers: [DeepseekVLV2CLIPLayer]

    init(_ config: DeepseekVLV2CLIPConfig) {
        _layers.wrappedValue = (0 ..< config.layers).map { _ in DeepseekVLV2CLIPLayer(config) }
    }
}

package final class DeepseekVLV2CLIPEncoder: Module {
    @ModuleInfo(key: "embeddings") var embeddings: DeepseekVLV2CLIPEmbeddings
    @ModuleInfo(key: "pre_layrnorm") var preNorm: LayerNorm
    @ModuleInfo(key: "transformer") var transformer: DeepseekVLV2CLIPTransformer

    init(_ config: DeepseekVLV2CLIPConfig) {
        _embeddings.wrappedValue = DeepseekVLV2CLIPEmbeddings(config)
        _preNorm.wrappedValue = LayerNorm(dimensions: config.width, eps: 1e-5)
        _transformer.wrappedValue = DeepseekVLV2CLIPTransformer(config)
    }

    func callAsFunction(_ samFeatures: MLXArray) -> MLXArray {
        var x = preNorm(embeddings(samFeatures))
        for layer in transformer.layers { x = layer(x) }
        return x
    }
}

package final class DeepseekVLV2Projector: Module {
    let projectorType: String
    let downsampleRatio: Int
    @ModuleInfo(key: "layers") var layers: [Linear]

    init(_ config: DeepseekVLV2ProjectorConfig) {
        self.projectorType = config.projectorType
        self.downsampleRatio = max(1, config.downsampleRatio)
        switch config.projectorType {
        case "identity":
            _layers.wrappedValue = []
        case "linear":
            _layers.wrappedValue = [Linear(config.inputDim, config.nEmbed)]
        default:
            let ratioSq = config.projectorType == "downsample_mlp_gelu" ? downsampleRatio * downsampleRatio : 1
            let firstIn = config.inputDim * ratioSq
            let hidden = config.nEmbed * max(1, config.mlpRatio)
            _layers.wrappedValue = (0 ..< max(1, config.depth)).map { idx in
                Linear(idx == 0 ? firstIn : hidden, idx == config.depth - 1 ? config.nEmbed : hidden)
            }
        }
    }

    func callAsFunction(_ gridFeatures: MLXArray) -> MLXArray {
        var x = projectorType == "downsample_mlp_gelu" && downsampleRatio > 1 ? spatialDownsample(gridFeatures, ratio: downsampleRatio) : gridFeatures
        x = x.reshaped(x.dim(0), -1, x.dim(-1))
        for (idx, layer) in layers.enumerated() {
            x = layer(x)
            if idx + 1 < layers.count { x = gelu(x) }
        }
        return x
    }

    private func spatialDownsample(_ x: MLXArray, ratio: Int) -> MLXArray {
        let (b, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let (ph, pw) = ((ratio - h % ratio) % ratio, (ratio - w % ratio) % ratio)
        let padded = ph + pw > 0 ? MLX.padded(x, widths: [0, .init((0, ph)), .init((0, pw)), 0]) : x
        let (hp, wp) = (h + ph, w + pw)
        return padded.reshaped(b, hp / ratio, ratio, wp / ratio, ratio, c)
            .transposed(0, 1, 3, 2, 4, 5).reshaped(b, hp / ratio, wp / ratio, c * ratio * ratio)
    }
}

public final class DeepseekVLV2DeepEncoder: Module {
    @ModuleInfo(key: "sam_model") var samModel: DeepseekVLV2SAMEncoder
    @ModuleInfo(key: "vision_model") var visionModel: DeepseekVLV2CLIPEncoder
    @ModuleInfo(key: "projector") var projector: DeepseekVLV2Projector
    @ParameterInfo(key: "image_newline") var imageNewline: MLXArray
    @ParameterInfo(key: "view_separator") var viewSeparator: MLXArray
    let globalViewPos: String

    public init(_ config: DeepseekVLV2Configuration) {
        self.globalViewPos = config.globalViewPos
        _samModel.wrappedValue = DeepseekVLV2SAMEncoder(config.visionConfig.sam, imageSize: config.visionConfig.imageSize)
        _visionModel.wrappedValue = DeepseekVLV2CLIPEncoder(config.visionConfig.clip)
        _projector.wrappedValue = DeepseekVLV2Projector(config.projectorConfig)
        _imageNewline.wrappedValue = zeros([config.languageConfig.hiddenSize])
        _viewSeparator.wrappedValue = zeros([config.languageConfig.hiddenSize])
    }

    public override func updateMissing(
        parameter: String, verify: VerifyUpdate, path: [String], modulePath: [String]
    ) throws {
        if parameter == "image_newline" { return }
        try super.updateMissing(parameter: parameter, verify: verify, path: path, modulePath: modulePath)
    }

    public func encodeViews(_ views: MLXArray) -> MLXArray {
        let samFeatures = samModel(views.asType(samModel.patchEmbed.proj.weight.dtype))
        let clipFeatures = visionModel(samFeatures)
        let (b, h, w, c) = (samFeatures.dim(0), samFeatures.dim(1), samFeatures.dim(2), samFeatures.dim(3))
        let combined = concatenated([clipFeatures[0..., 1...].reshaped(b, h, w, -1), samFeatures.reshaped(b, h, w, c)], axis: -1)
        return projector(combined)
    }

    package func encodeImage(pixels: MLXArray, layout: DeepseekVLV2ImageLayout) throws(BasaltError) -> MLXArray {
        guard pixels.size == layout.values else {
            throw .invalidRequestStructure(details: "DeepseekVLV2: expected \(layout.values) pixel values, got \(pixels.size)")
        }
        let flat = pixels.reshaped(-1)
        let globalTokens = encodeViews(flat[..<layout.globalValues].reshaped(1, layout.side, layout.side, 3)).reshaped(-1, viewSeparator.dim(0))
        var parts: [MLXArray] = [globalTokens]
        if layout.tiled {
            let views = flat[layout.globalValues ..< layout.values].reshaped(layout.rows * layout.columns, layout.tile, layout.tile, 3)
            let tileTokens = encodeViews(views).reshaped(-1, viewSeparator.dim(0))
            parts = globalViewPos == "tail" ? [tileTokens, globalTokens] : [globalTokens, tileTokens]
        }
        if layout.includeSeparator { parts.append(viewSeparator.reshaped(1, -1)) }
        return concatenated(parts, axis: 0)
    }
}

public enum SVGStreamSanityHarness {
    public struct SVGValidationResult: Sendable, Equatable {
        public let isValid: Bool
        public let reason: String?
        public let elementCount: Int
        public let pathCount: Int
        public let rectCount: Int
        public let maxDepth: Int
    }

    public struct QuantizationProtectionProfile: Sendable, Equatable {
        public let targetSpec: String
        public let pvTune: Bool
        public let protectedPathPrefixes: [String]
        public let protectedPathSuffixes: [String]

        public func isProtectedPath(_ path: String) -> Bool {
            if MACaQRefiner.isExcludedTargetPath(path) { return true }
            if protectedPathPrefixes.contains(where: { path.hasPrefix($0) }) { return true }
            return protectedPathSuffixes.contains(where: { path.hasSuffix($0) })
        }

        public func protectedPaths(in model: Module) -> [String] {
            model.leafModules().flattened().map(\.0).filter(isProtectedPath)
        }

        public func quantizablePaths(in model: Module) -> [String] {
            model.leafModules().flattened().compactMap { path, mod in
                guard !isProtectedPath(path), mod is Linear || mod is SwitchLinear else { return nil }
                return path
            }
        }
    }

    public struct SVGCacheBudgetReport: Sendable, Equatable {
        public let visualTokens: Int
        public let svgTokens: Int
        public let totalTokens: Int
        public let bytesPerToken: Double
        public let totalBytes: Int64
        public let megabytes: Double
        public let fitsMaxContext: Bool
    }

    public static let macaqPVTuneProfile = QuantizationProtectionProfile(
        targetSpec: "macaq:affine:4:64",
        pvTune: true,
        protectedPathPrefixes: [
            "vision_tower.", "sam_model.", "vision_model.", "projector.", "view_separator", "view_seperator", "image_newline",
            "model.sam_model.", "model.vision_model.", "model.projector.", "model.view_separator", "model.view_seperator", "model.image_newline",
            "language_model.model.embed_tokens", "language_model.lm_head", "model.embed_tokens", "lm_head",
        ],
        protectedPathSuffixes: [
            ".mlp.gate", ".mlp.gate.weight", ".mlp.gate.e_score_correction_bias",
            ".self_attn.kv_a_layernorm", ".self_attn.q_a_layernorm",
            ".input_layernorm", ".post_attention_layernorm",
        ]
    )

    public static func validate(_ svg: String) -> SVGValidationResult {
        var validator = SVGStreamValidator()
        validator.feed(svg)
        return validator.finish()
    }

    public static func estimateCacheBudget(
        config: DeepseekVLV2Configuration,
        svgTokens: Int = 10_240,
        kvPrecision: KVPrecision? = nil
    ) -> SVGCacheBudgetReport {
        let visual = config.visualTokensPerView()
        let clampedSVG = max(0, svgTokens)
        let total = visual + clampedSVG
        let geometry = KVCacheGeometry(config: config.languageConfig.kvCacheConfigDictionary)
            ?? KVCacheGeometry(parameterProxy: 3.4)
        let bytes = geometry.bytes(tokens: TokenCount(total), kvPrecision: kvPrecision).rawValue
        return SVGCacheBudgetReport(
            visualTokens: visual,
            svgTokens: clampedSVG,
            totalTokens: total,
            bytesPerToken: geometry.bytesPerToken(kvPrecision),
            totalBytes: bytes,
            megabytes: Double(bytes) / (1024 * 1024),
            fitsMaxContext: total <= config.languageConfig.maxPositionEmbeddings
        )
    }

    public typealias StreamValidator = SVGStreamValidator
}

public struct SVGStreamValidator: Sendable {
    public static let maxDepth = 128
    public static let maxBytes = 16 * 1024 * 1024
    private enum Mode: Sendable { case outside, text, tag, comment, processing }

    private var mode: Mode = .outside
    private var quote: UInt8? = nil
    private var buffer: [UInt8] = []
    private var stack: [String] = []
    private var sawRootOpen = false
    private var sawRootClose = false
    private var totalBytes = 0
    private var elementCount = 0
    private var pathCount = 0
    private var rectCount = 0
    private var maxDepthSeen = 0
    private var failure: String? = nil

    public init() {}

    public mutating func feed(_ chunk: String) {
        for byte in chunk.utf8 where failure == nil {
            totalBytes += 1
            if totalBytes > Self.maxBytes { failure = "SVG stream exceeded max byte cap"; return }
            switch mode {
            case .outside: consumeOutside(byte)
            case .text: if byte == 0x3C { buffer.removeAll(keepingCapacity: true); mode = .tag }
            case .tag: consumeTag(byte)
            case .comment: consumeComment(byte)
            case .processing: if byte == 0x3E { buffer.removeAll(keepingCapacity: true); mode = sawRootOpen && !sawRootClose ? .text : .outside }
            }
        }
    }

    public func finish() -> SVGStreamSanityHarness.SVGValidationResult {
        let reason = failure
            ?? (mode != .outside ? "unterminated XML construct in SVG stream" : nil)
            ?? (!sawRootOpen || !sawRootClose || !stack.isEmpty ? "unbalanced or missing <svg> root element" : nil)
        return SVGStreamSanityHarness.SVGValidationResult(
            isValid: reason == nil, reason: reason, elementCount: elementCount,
            pathCount: pathCount, rectCount: rectCount, maxDepth: maxDepthSeen
        )
    }

    private mutating func consumeOutside(_ byte: UInt8) {
        if byte == 0x3C { buffer.removeAll(keepingCapacity: true); mode = .tag; return }
        if ![0x20, 0x09, 0x0A, 0x0D].contains(byte) { failure = "unexpected content outside <svg> root" }
    }

    private mutating func consumeTag(_ byte: UInt8) {
        if let q = quote {
            if byte == q { quote = nil }
            buffer.append(byte)
            return
        }
        if byte == 0x22 || byte == 0x27 { quote = byte; buffer.append(byte); return }
        if byte == 0x3E { finalizeTag(); return }
        buffer.append(byte)
        if buffer == [0x21, 0x2D, 0x2D] { buffer.removeAll(keepingCapacity: true); mode = .comment }
        else if buffer.count == 1 && (byte == 0x3F || byte == 0x21) { mode = .processing }
    }

    private mutating func consumeComment(_ byte: UInt8) {
        buffer.append(byte)
        if buffer.count >= 3 && buffer.suffix(3) == [0x2D, 0x2D, 0x3E] {
            buffer.removeAll(keepingCapacity: true)
            mode = sawRootOpen && !sawRootClose ? .text : .outside
        }
    }

    private mutating func finalizeTag() {
        let trimmed = trimASCII(buffer)
        buffer.removeAll(keepingCapacity: true)
        guard !trimmed.isEmpty else { failure = "empty XML tag"; return }
        if trimmed[0] == 0x2F { handleClosingTag(Array(trimmed.dropFirst())) } else { handleOpeningTag(trimmed) }
        if failure == nil { mode = sawRootOpen && !sawRootClose ? .text : .outside }
    }

    private mutating func handleClosingTag(_ body: [UInt8]) {
        let name = extractName(trimASCII(body))
        guard !name.isEmpty, let expected = stack.popLast(), expected == name else {
            failure = "mismatched closing tag '</\(name)>'"
            return
        }
        if stack.isEmpty { sawRootClose = true }
    }

    private mutating func handleOpeningTag(_ body: [UInt8]) {
        let selfClosing = body.last == 0x2F
        let name = extractName(selfClosing ? trimASCII(Array(body.dropLast())) : body)
        guard !name.isEmpty else { failure = "malformed SVG opening tag"; return }
        if !sawRootOpen {
            guard name == "svg" else { failure = "root element must be <svg>, got <\(name)>"; return }
            sawRootOpen = true
        } else if sawRootClose {
            failure = "unexpected element <\(name)> after </svg>"
            return
        }
        let currentDepth = stack.count + 1
        maxDepthSeen = max(maxDepthSeen, currentDepth)
        if currentDepth > Self.maxDepth {
            failure = "SVG nesting exceeded depth \(Self.maxDepth)"
            return
        }
        elementCount += 1
        if name == "path" { pathCount += 1 } else if name == "rect" { rectCount += 1 }
        if !selfClosing {
            stack.append(name)
        } else if stack.isEmpty {
            sawRootClose = true
        }
    }

    private func trimASCII(_ bytes: [UInt8]) -> [UInt8] {
        let ws: Set<UInt8> = [0x20, 0x09, 0x0A, 0x0D]
        var start = 0
        var end = bytes.count
        while start < end && ws.contains(bytes[start]) { start += 1 }
        while end > start && ws.contains(bytes[end - 1]) { end -= 1 }
        return Array(bytes[start ..< end])
    }

    private func extractName(_ bytes: [UInt8]) -> String {
        let end = bytes.firstIndex(where: { [0x20, 0x09, 0x0A, 0x0D, 0x2F].contains($0) }) ?? bytes.count
        return String(decoding: bytes[..<end], as: UTF8.self).lowercased()
    }
}
