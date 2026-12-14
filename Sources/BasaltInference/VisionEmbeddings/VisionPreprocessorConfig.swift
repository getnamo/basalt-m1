import Foundation
import BasaltCore

enum VisionResampleMode: Sendable, Equatable {
    case bilinear
    case bicubic

    static func resolve(_ raw: Int?, defaultMode: VisionResampleMode, path: String) throws(BasaltError) -> VisionResampleMode {
        guard let raw else { return defaultMode }
        switch raw {
        case 2: return .bilinear
        case 3: return .bicubic
        default:
            throw .modelConfigurationInvalid(path: path, reason: "unsupported image resample mode \(raw); expected 2 (bilinear) or 3 (bicubic)")
        }
    }
}

struct VisionPreprocessorConfig: Sendable, Equatable {
    let mean: [Float]
    let std: [Float]
    let scaleBeforeNormalize: Float
    let targetHeight: Int
    let targetWidth: Int
    let patchSize: Int
    let maxNumPatches: Int
    let isNaFlex: Bool
    let resample: VisionResampleMode

    private struct RawPreprocessor: Decodable {
        let imageMean: [Float]?
        let imageStd: [Float]?
        let doRescale: Bool?
        let rescaleFactor: Double?
        let doNormalize: Bool?
        let resample: Int?
        let patchSize: Int?
        let maxNumPatches: Int?
        let size: RawSize?

        enum CodingKeys: String, CodingKey {
            case imageMean = "image_mean"
            case imageStd = "image_std"
            case doRescale = "do_rescale"
            case rescaleFactor = "rescale_factor"
            case doNormalize = "do_normalize"
            case resample
            case patchSize = "patch_size"
            case maxNumPatches = "max_num_patches"
            case size
        }
    }

    private enum RawSize: Decodable {
        case uniform(Int)
        case heightWidth(height: Int, width: Int)
        case shortestEdge(Int)

        enum CodingKeys: String, CodingKey {
            case height, width
            case shortestEdge = "shortest_edge"
        }

        init(from decoder: any Decoder) throws {
            let single = try decoder.singleValueContainer()
            if let scalar = try? single.decode(Int.self) {
                self = .uniform(scalar)
                return
            }
            let c = try decoder.container(keyedBy: CodingKeys.self)
            if let height = try c.decodeIfPresent(Int.self, forKey: .height),
               let width = try c.decodeIfPresent(Int.self, forKey: .width) {
                self = .heightWidth(height: height, width: width)
            } else if let edge = try c.decodeIfPresent(Int.self, forKey: .shortestEdge) {
                self = .shortestEdge(edge)
            } else {
                throw DecodingError.dataCorrupted(
                    .init(codingPath: decoder.codingPath, debugDescription: "size must be an integer or contain height/width or shortest_edge"))
            }
        }
    }

    static func defaultDINOv3(_ config: DINOv3ViTConfiguration) -> VisionPreprocessorConfig {
        VisionPreprocessorConfig(
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
            scaleBeforeNormalize: 1.0,
            targetHeight: config.imageSize,
            targetWidth: config.imageSize,
            patchSize: config.patchSize,
            maxNumPatches: (config.imageSize / config.patchSize) * (config.imageSize / config.patchSize),
            isNaFlex: false,
            resample: .bilinear)
    }

    static func defaultSigLIP(_ config: SigLIP2Configuration) -> VisionPreprocessorConfig {
        let isNaFlex = config.kind.isNaFlexDefault
        let defaultPatches = config.vision.numPatches ?? config.vision.positionCount
        return VisionPreprocessorConfig(
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            scaleBeforeNormalize: 1.0,
            targetHeight: config.vision.imageSize,
            targetWidth: config.vision.imageSize,
            patchSize: config.vision.patchSize,
            maxNumPatches: max(1, defaultPatches),
            isNaFlex: isNaFlex,
            resample: isNaFlex ? .bilinear : .bicubic)
    }

    static func load(directory: URL, defaults: VisionPreprocessorConfig) throws(BasaltError) -> VisionPreprocessorConfig {
        let file = directory.appending(path: "preprocessor_config.json")
        guard FileManager.default.fileExists(atPath: file.path) else { return defaults }
        let data: Data
        do {
            data = try Data(contentsOf: file)
        } catch {
            throw .modelConfigurationInvalid(path: file.path, reason: "could not read preprocessor_config.json: \(error.localizedDescription)")
        }
        return try decode(data: data, path: file.path, defaults: defaults)
    }

    static func decode(data: Data, path: String, defaults: VisionPreprocessorConfig) throws(BasaltError) -> VisionPreprocessorConfig {
        let raw: RawPreprocessor
        do {
            raw = try JSONDecoder.json5().decode(RawPreprocessor.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "invalid preprocessor_config.json: \(error.localizedDescription)")
        }
        let doNormalize = raw.doNormalize ?? true
        let mean = doNormalize ? (raw.imageMean ?? defaults.mean) : [0, 0, 0]
        let std = doNormalize ? (raw.imageStd ?? defaults.std) : [1, 1, 1]
        guard mean.count == 3, mean.allSatisfy(\.isFinite) else {
            throw .modelConfigurationInvalid(path: path, reason: "image_mean must contain 3 finite floats")
        }
        guard std.count == 3, std.allSatisfy({ $0.isFinite && $0 > 0 }) else {
            throw .modelConfigurationInvalid(path: path, reason: "image_std must contain 3 positive finite floats")
        }
        let doRescale = raw.doRescale ?? true
        let rescaleFactor = raw.rescaleFactor ?? (1.0 / 255.0)
        guard rescaleFactor.isFinite, rescaleFactor > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "rescale_factor must be positive and finite")
        }
        let scale = doRescale ? Float(rescaleFactor * 255.0) : 255.0
        let (targetH, targetW) = try resolvedSize(raw.size, defaultH: defaults.targetHeight, defaultW: defaults.targetWidth, path: path)
        let patchSize = raw.patchSize ?? defaults.patchSize
        let maxNumPatches = raw.maxNumPatches ?? defaults.maxNumPatches
        guard patchSize > 0, maxNumPatches > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "patch_size and max_num_patches must be positive")
        }
        let isNaFlex: Bool
        if raw.maxNumPatches != nil {
            isNaFlex = true
        } else if raw.size != nil {
            isNaFlex = false
        } else {
            isNaFlex = defaults.isNaFlex
        }
        if !isNaFlex, (targetH < patchSize || targetW < patchSize) {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "target image size \(targetH)x\(targetW) must be at least patch_size (\(patchSize))")
        }
        let resample = try VisionResampleMode.resolve(raw.resample, defaultMode: defaults.resample, path: path)
        return VisionPreprocessorConfig(
            mean: mean,
            std: std,
            scaleBeforeNormalize: scale,
            targetHeight: targetH,
            targetWidth: targetW,
            patchSize: patchSize,
            maxNumPatches: maxNumPatches,
            isNaFlex: isNaFlex,
            resample: resample)
    }
}

extension VisionPreprocessorConfig {
    private static func resolvedSize(_ raw: RawSize?, defaultH: Int, defaultW: Int, path: String) throws(BasaltError) -> (Int, Int) {
        guard let raw else { return (defaultH, defaultW) }
        switch raw {
        case .uniform(let side):
            guard side > 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "preprocessor size must be positive")
            }
            return (side, side)
        case .heightWidth(let height, let width):
            guard height > 0, width > 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "preprocessor height and width must be positive")
            }
            return (height, width)
        case .shortestEdge(let edge):
            guard edge > 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "preprocessor shortest_edge must be positive")
            }
            return (edge, edge)
        }
    }

    func targetImageSize(originalWidth: Int, originalHeight: Int) -> (height: Int, width: Int) {
        guard isNaFlex else { return (targetHeight, targetWidth) }
        let p = max(1, patchSize)
        let maxP = max(1, maxNumPatches)
        let eps = 1e-5
        func scaledSize(_ scale: Double, _ size: Int) -> Int {
            max(p, Int(ceil(Double(size) * scale / Double(p))) * p)
        }
        var lo = eps / 10.0
        var hi = 100.0
        while (hi - lo) >= eps {
            let mid = 0.5 * (lo + hi)
            let h = scaledSize(mid, originalHeight)
            let w = scaledSize(mid, originalWidth)
            if (h / p) * (w / p) <= maxP {
                lo = mid
            } else {
                hi = mid
            }
        }
        return (scaledSize(lo, originalHeight), scaledSize(lo, originalWidth))
    }
}
