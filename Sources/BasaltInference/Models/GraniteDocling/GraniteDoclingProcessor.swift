import BasaltCore
import CoreGraphics
import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXVLM

public struct GraniteDoclingProcessorConfiguration: Codable, Sendable, Equatable {
    public var imageMean: [Float] = [0.5, 0.5, 0.5]
    public var imageStd: [Float] = [0.5, 0.5, 0.5]
    public var tileSize: Int = 512
    public var imageSize: Int = 512
    public var patchSize: Int = 16
    public var scaleFactor: Int = 2
    public var maxTiles: Int = 16
    public var useGlobalThumbnail: Bool = true
    public var imageToken: String = GraniteDoclingProcessor.imageToken
    public var imageTokenId: Int = 49150

    enum CodingKeys: String, CodingKey {
        case imageMean = "image_mean", imageStd = "image_std", tileSize = "tile_size"
        case imageSize = "image_size", patchSize = "patch_size", scaleFactor = "scale_factor"
        case maxTiles = "max_tiles", useGlobalThumbnail = "use_global_thumbnail"
        case imageToken = "image_token", imageTokenId = "image_token_id"
        case imageProcessor = "image_processor", imageSeqLen = "image_seq_len"
    }

    private enum SizeValue: Decodable {
        case scalar(Int)
        case dimensions(height: Int?, width: Int?)

        private enum Keys: String, CodingKey { case height, width }

        init(from decoder: any Decoder) throws {
            let single = try decoder.singleValueContainer()
            if let value = try? single.decode(Int.self) {
                self = .scalar(value)
                return
            }
            let c = try decoder.container(keyedBy: Keys.self)
            self = .dimensions(
                height: try c.decodeIfPresent(Int.self, forKey: .height),
                width: try c.decodeIfPresent(Int.self, forKey: .width)
            )
        }

        var side: Int? {
            switch self {
            case .scalar(let value): value
            case .dimensions(let height, let width): height ?? width
            }
        }
    }

    private struct NestedImageProcessor: Decodable {
        let imageMean: [Float]?
        let imageStd: [Float]?
        let tileSize: Int?
        let imageSize: Int?
        let patchSize: Int?
        let scaleFactor: Int?
        let maxTiles: Int?
        let maxTilesPerSide: Int?
        let useGlobalThumbnail: Bool?
        let size: SizeValue?

        enum CodingKeys: String, CodingKey {
            case imageMean = "image_mean", imageStd = "image_std", tileSize = "tile_size"
            case imageSize = "image_size", patchSize = "patch_size", scaleFactor = "scale_factor"
            case maxTiles = "max_tiles", maxTilesPerSide = "max_tiles_per_side"
            case useGlobalThumbnail = "use_global_thumbnail", size
        }
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let nested = try c.decodeIfPresent(NestedImageProcessor.self, forKey: .imageProcessor)
        let imgSize = try c.decodeIfPresent(Int.self, forKey: .imageSize)
            ?? nested?.imageSize ?? nested?.size?.side ?? 512
        let pSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? nested?.patchSize ?? 16
        let seqLen = try c.decodeIfPresent(Int.self, forKey: .imageSeqLen)
        imageMean = try c.decodeIfPresent([Float].self, forKey: .imageMean) ?? nested?.imageMean ?? [0.5, 0.5, 0.5]
        imageStd = try c.decodeIfPresent([Float].self, forKey: .imageStd) ?? nested?.imageStd ?? [0.5, 0.5, 0.5]
        imageSize = imgSize
        tileSize = try c.decodeIfPresent(Int.self, forKey: .tileSize) ?? nested?.tileSize ?? imgSize
        patchSize = pSize
        scaleFactor = try c.decodeIfPresent(Int.self, forKey: .scaleFactor)
            ?? nested?.scaleFactor
            ?? Self.inferredScaleFactor(imageSize: imgSize, patchSize: pSize, imageSeqLen: seqLen)
            ?? 2
        maxTiles = try c.decodeIfPresent(Int.self, forKey: .maxTiles)
            ?? nested?.maxTiles ?? nested?.maxTilesPerSide ?? 16
        useGlobalThumbnail = try c.decodeIfPresent(Bool.self, forKey: .useGlobalThumbnail)
            ?? nested?.useGlobalThumbnail ?? true
        imageToken = try c.decodeIfPresent(String.self, forKey: .imageToken) ?? GraniteDoclingProcessor.imageToken
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 49150
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(imageMean, forKey: .imageMean)
        try c.encode(imageStd, forKey: .imageStd)
        try c.encode(tileSize, forKey: .tileSize)
        try c.encode(imageSize, forKey: .imageSize)
        try c.encode(patchSize, forKey: .patchSize)
        try c.encode(scaleFactor, forKey: .scaleFactor)
        try c.encode(maxTiles, forKey: .maxTiles)
        try c.encode(useGlobalThumbnail, forKey: .useGlobalThumbnail)
        try c.encode(imageToken, forKey: .imageToken)
        try c.encode(imageTokenId, forKey: .imageTokenId)
    }

    private static func inferredScaleFactor(imageSize: Int, patchSize: Int, imageSeqLen: Int?) -> Int? {
        guard let imageSeqLen, imageSeqLen > 0, patchSize > 0 else { return nil }
        let patchesPerSide = imageSize / patchSize
        let seqSide = Int(Double(imageSeqLen).squareRoot())
        guard seqSide > 0, seqSide * seqSide == imageSeqLen, patchesPerSide.isMultiple(of: seqSide) else {
            return nil
        }
        return patchesPerSide / seqSide
    }
}

public enum GraniteDoclingImageTiler {
    public static func tileGrid(width: Int, height: Int, tileSize: Int, maxTiles: Int) -> (columns: Int, rows: Int) {
        guard width > 0, height > 0, tileSize > 0, maxTiles > 0 else { return (1, 1) }
        var cols = max(1, Int((Double(width) / Double(tileSize)).rounded(.up)))
        var rows = max(1, Int((Double(height) / Double(tileSize)).rounded(.up)))
        while cols * rows > maxTiles {
            if cols >= rows, cols > 1 { cols -= 1 }
            else if rows > 1 { rows -= 1 }
            else { break }
        }
        return (cols, rows)
    }

    public static func prepareTiles(
        _ image: CIImage,
        config: GraniteDoclingProcessorConfiguration
    ) throws(BasaltError) -> (pixels: MLXArray, frames: [THW]) {
        guard !image.extent.isInfinite, image.extent.width.isFinite, image.extent.height.isFinite,
              image.extent.width * image.extent.height <= CGFloat(ImageInput.maxPixels) else {
            throw .invalidRequestStructure(details: "granite_docling cannot read an unbounded or oversized image")
        }
        let extent = image.extent.integral
        let (width, height) = (Int(extent.width), Int(extent.height))
        guard width > 0, height > 0 else {
            throw .invalidRequestStructure(details: "granite_docling cannot read an empty image \(width)x\(height)")
        }
        let (cols, rows) = tileGrid(width: width, height: height, tileSize: config.tileSize, maxTiles: config.maxTiles)
        let tileSide = config.tileSize
        let canvas = try ImageCanvas.rgb(image, width: cols * tileSide, height: rows * tileSide)
        var views = [canvas.reshaped(rows, tileSide, cols, tileSide, 3).transposed(0, 2, 1, 3, 4).reshaped(rows * cols, tileSide, tileSide, 3)]
        if config.useGlobalThumbnail {
            let global = try ImageCanvas.rgb(image, width: tileSide, height: tileSide).expandedDimensions(axis: 0)
            views.append(global)
        }
        let stacked = concatenated(views, axis: 0).asType(.float32) / 255.0
        let normalized = (stacked - MLXArray(config.imageMean)) / MLXArray(config.imageStd)
        let patchGrid = tileSide / max(1, config.patchSize)
        let frames = (0 ..< normalized.dim(0)).map { _ in THW(1, patchGrid, patchGrid) }
        return (normalized, frames)
    }
}

public struct GraniteDoclingProcessor: UserInputProcessor {
    public static let processorType = "GraniteDoclingProcessor"
    public static let imageToken = "<image>"

    public let config: GraniteDoclingProcessorConfiguration
    public let tokenizer: any Tokenizer

    public init(_ config: GraniteDoclingProcessorConfiguration, tokenizer: any Tokenizer) {
        (self.config, self.tokenizer) = (config, tokenizer)
    }

    public static func messages(_ input: UserInput) -> [Message] {
        func message(_ role: String, _ text: String, images: Int) -> Message {
            ["role": role, "content": Array(repeating: ["type": "image"], count: images) + [["type": "text", "text": text]]]
        }
        return switch input.prompt {
        case .text(let text): [message("user", text, images: input.images.count)]
        case .messages(let messages): messages
        case .chat(let messages): messages.map { message($0.role.rawValue, $0.content, images: $0.images.count) }
        }
    }

    public static func expanded(
        _ tokens: [Int],
        token: Int,
        imageFrameCounts: [Int],
        tokensPerFrame: Int
    ) throws(BasaltError) -> [Int] {
        guard tokens.count(where: { $0 == token }) == imageFrameCounts.count else {
            throw .invalidRequestStructure(details: "granite_docling prompt image placeholder count does not match provided images")
        }
        var pending = imageFrameCounts[...]
        return tokens.flatMap { id -> [Int] in
            guard id == token, let count = pending.popFirst() else { return [id] }
            return Array(repeating: token, count: count * tokensPerFrame)
        }
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        let placeholderId = tokenizer.convertTokenToId(config.imageToken) ?? config.imageTokenId
        let tokens = try tokenizedPrompt(input, placeholderId: placeholderId)
        guard !input.images.isEmpty else {
            return LMInput(tokens: MLXArray(tokens.map { Int32($0) }))
        }
        let prepared = try input.images.map {
            try GraniteDoclingImageTiler.prepareTiles(
                MediaProcessing.apply(try $0.asCIImage(), processing: input.processing),
                config: config
            )
        }
        let patchGrid = config.tileSize / max(1, config.patchSize)
        let tokensPerFrame = (patchGrid / config.scaleFactor) * (patchGrid / config.scaleFactor)
        let expandedTokens = try Self.expanded(
            tokens, token: placeholderId,
            imageFrameCounts: prepared.map { $0.pixels.dim(0) }, tokensPerFrame: tokensPerFrame
        )
        let ids = MLXArray(expandedTokens.map { Int32($0) })[.newAxis]
        return LMInput(
            text: LMInput.Text(tokens: ids, mask: ones(like: ids).asType(.int8)),
            image: LMInput.ProcessedImage(
                pixels: concatenated(prepared.map(\.pixels), axis: 0),
                frames: prepared.flatMap(\.frames)
            )
        )
    }

    private func tokenizedPrompt(_ input: UserInput, placeholderId: Int) throws -> [Int] {
        if let applied = try? tokenizer.applyChatTemplate(
            messages: Self.messages(input), tools: input.tools, additionalContext: input.additionalContext
        ), input.images.isEmpty || applied.count(where: { $0 == placeholderId }) == input.images.count {
            return applied
        }
        let text = Self.extractText(input)
        if !input.images.isEmpty, tokenizer.convertTokenToId(config.imageToken) != nil {
            let prompt = String(repeating: config.imageToken + "\n", count: input.images.count) + text
            if let applied = try? tokenizer.applyChatTemplate(
                messages: [["role": "user", "content": prompt]],
                tools: input.tools,
                additionalContext: input.additionalContext
            ), applied.count(where: { $0 == placeholderId }) == input.images.count {
                return applied
            }
        }
        return Array(repeating: placeholderId, count: input.images.count)
            + tokenizer.encode(text: text, addSpecialTokens: false)
    }

    private static func extractText(_ input: UserInput) -> String {
        switch input.prompt {
        case .text(let text):
            return text
        case .chat(let msgs):
            return msgs.map(\.content).joined(separator: "\n")
        case .messages(let msgs):
            return msgs.compactMap { message -> String? in
                if let text = message["content"] as? String { return text }
                guard let parts = message["content"] as? [[String: any Sendable]] else { return nil }
                return parts.compactMap { $0["text"] as? String }.joined(separator: "\n")
            }.joined(separator: "\n")
        }
    }
}
