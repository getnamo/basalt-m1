import Foundation
import BasaltCore

extension EmbeddingsController {
    struct EmbeddingRequest: Decodable {
        let input: [EmbeddingInput]
        let encodingFormat: String?
        let dimensions: Int?

        enum CodingKeys: String, CodingKey {
            case input, dimensions
            case encodingFormat = "encoding_format"
        }

        init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            if let text = try? container.decode(String.self, forKey: .input) {
                input = [.text(text)]
            } else if let ids = try? container.decode([Int].self, forKey: .input) {
                input = [.tokens(ids)]
            } else {
                do {
                    input = try container.decode([InputElement].self, forKey: .input).map(\.value)
                } catch let error as BasaltError {
                    throw error
                } catch {
                    input = [try container.decode(InputElement.self, forKey: .input).value]
                }
            }
            encodingFormat = try container.decodeIfPresent(String.self, forKey: .encodingFormat)
            dimensions = try container.decodeIfPresent(Int.self, forKey: .dimensions)
        }
    }

    struct InputElement: Decodable {
        let value: EmbeddingInput

        private enum CodingKeys: String, CodingKey {
            case type, text, image, source
            case imageUrl = "image_url"
        }

        private struct URLObject: Decodable {
            let url: String?
        }

        private struct Base64Source: Decodable {
            let type: String?
            let mediaType: String?
            let data: String?

            enum CodingKeys: String, CodingKey {
                case type, data
                case mediaType = "media_type"
            }
        }

        init(from decoder: any Decoder) throws {
            let single = try decoder.singleValueContainer()
            if let text = try? single.decode(String.self) {
                value = .text(text)
                return
            }
            if let ids = try? single.decode([Int].self) {
                value = .tokens(ids)
                return
            }
            let c = try decoder.container(keyedBy: CodingKeys.self)
            let kind = try c.decodeIfPresent(String.self, forKey: .type)
            switch kind {
            case nil, "image_url", "input_image":
                if let url = try Self.decodeImageURL(from: c, requirePresence: kind != nil) {
                    value = .image(try ImageInput(url: url))
                    return
                }
                if let text = try c.decodeIfPresent(String.self, forKey: .text) {
                    value = .text(text)
                    return
                }
                throw BasaltError.invalidRequestStructure(details: "embedding input object must contain \"image\", \"image_url\" or \"text\"")
            case "image":
                if let source = try c.decodeIfPresent(Base64Source.self, forKey: .source) {
                    guard source.type == "base64", let mime = source.mediaType, let b64 = source.data else {
                        throw BasaltError.invalidRequestStructure(details: "an \"image\" embedding input needs source {\"type\":\"base64\",\"media_type\":\"...\",\"data\":\"...\"}")
                    }
                    value = .image(try ImageInput(base64: b64, mime: mime))
                    return
                }
                let url = try Self.decodeImageURL(from: c, requirePresence: true) ?? ""
                value = .image(try ImageInput(url: url))
            case "text", "input_text":
                guard let text = try c.decodeIfPresent(String.self, forKey: .text) else {
                    throw BasaltError.invalidRequestStructure(details: "a text embedding input object requires a \"text\" string")
                }
                value = .text(text)
            case let other?:
                throw BasaltError.invalidRequestStructure(details: "unsupported embedding input type '\(other)'")
            }
        }

        private static func decodeImageURL(
            from container: KeyedDecodingContainer<CodingKeys>,
            requirePresence: Bool
        ) throws -> String? {
            if container.contains(.imageUrl) {
                if let direct = try? container.decode(String.self, forKey: .imageUrl) {
                    return direct
                }
                let obj = try container.decode(URLObject.self, forKey: .imageUrl)
                guard let url = obj.url, !url.isEmpty else {
                    throw BasaltError.invalidRequestStructure(details: "\"image_url\" requires a non-empty \"url\" string")
                }
                return url
            }
            if container.contains(.image) {
                if let direct = try? container.decode(String.self, forKey: .image) {
                    return direct
                }
                let obj = try container.decode(URLObject.self, forKey: .image)
                guard let url = obj.url, !url.isEmpty else {
                    throw BasaltError.invalidRequestStructure(details: "\"image\" requires a non-empty URL string or {\"url\": \"...\"}")
                }
                return url
            }
            if requirePresence {
                throw BasaltError.invalidRequestStructure(details: "image embedding input is missing \"image_url\" or \"image\"")
            }
            return nil
        }
    }
}

extension EmbeddingInput {
    var hasContent: Bool {
        switch self {
        case .text(let text): !text.isEmpty
        case .tokens(let ids): !ids.isEmpty
        case .image(let image): !image.data.isEmpty
        }
    }

    var imageByteCount: Int {
        switch self {
        case .image(let image): image.data.count
        case .text, .tokens: 0
        }
    }
}
