import BasaltCore
import Foundation
import MLX
import MLXNN

extension UniversalSourceReader {
    static func detectMediaDiTCheckpoint(
        _ rootJSON: [String: Any],
        at directory: URL,
        bytes: Int64
    ) -> DetectedSourceCheckpoint? {
        guard isMediaDiTCheckpointDirectory(directory) else { return nil }
        let dirs = [directory.appending(component: "transformer"), directory]
        for dir in dirs {
            let cfgURL = dir.appending(component: "config.json")
            guard let data = try? Data(contentsOf: cfgURL.resolvingSymlinksInPath()),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                continue
            }
            if let macaq = json["macaq_quantization"] as? [String: Any],
               let det = detectMACaQ(macaq, bytes: bytes) {
                return det
            }
            if let quant = (json["quantization"] as? [String: Any]) ?? (json["quantization_config"] as? [String: Any]) {
                return detectStandardQuant(quant, json: json, at: dir, bytes: bytes)
            }
        }
        let weightDir = resolveMediaDiTWeightDir(in: directory)
        if let firstShard = safetensorsFilesSorted(in: weightDir).first {
            let resolved = firstShard.resolvingSymlinksInPath()
            let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
            if case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size) {
                let dtypes = Set(header.tensors.values.map { $0.dtype.uppercased() })
                if dtypes.contains("F32") && !dtypes.contains("BF16") && !dtypes.contains("F16") {
                    return DetectedSourceCheckpoint(format: "dense:f32", effectiveBPW: 32.0, totalBytes: bytes, requiresCanonicalDecode: false)
                }
            }
        }
        return DetectedSourceCheckpoint(format: detectDenseDType(rootJSON), effectiveBPW: 16.0, totalBytes: bytes, requiresCanonicalDecode: false)
    }

    static func isMediaDiTCheckpointDirectory(_ directory: URL) -> Bool {
        Flux3KleinLoader.isRealFlux3Directory(directory)
            || KandinskyImageSR2Loader.isKandinskySR2Directory(directory)
            || Ideogram46Loader.isIdeogram46Directory(directory)
    }

    static func exportMediaDiTCanonicalDense(
        from source: URL,
        to output: URL,
        dtype: DType,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let model: Module
        let configURL: URL
        if Flux3KleinLoader.isRealFlux3Directory(source) {
            let cfg = try Flux3KleinConfiguration.load(from: source)
            model = try Flux3KleinLoader.loadTransformer(directory: source, config: cfg).model
            configURL = resolveMediaDiTConfigURL(in: source)
        } else if Ideogram46Loader.isIdeogram46Directory(source) {
            let cfg = try Ideogram46Configuration.load(from: source)
            model = try Ideogram46Loader.loadTransformer(directory: source, config: cfg).model
            configURL = resolveMediaDiTConfigURL(in: source)
        } else {
            let cfg = try KandinskyImageSR2Configuration.load(from: source)
            model = try KandinskyImageSR2Loader.loadTransformer(directory: source, config: cfg).model
            configURL = resolveMediaDiTConfigURL(in: source)
        }
        try writeCleanMediaDiTConfig(from: configURL, to: output, dtype: dtype)
        return try writeCanonicalDenseShards(module: model, source: source, to: output, dtype: dtype, onStep: onStep)
    }

    private static func writeCleanMediaDiTConfig(from configURL: URL, to output: URL, dtype: DType) throws {
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        var json = (try? JSONSerialization.jsonObject(with: Data(contentsOf: configURL.resolvingSymlinksInPath())) as? [String: Any]) ?? [:]
        for key in customConfigKeys { json[key] = nil }
        json["torch_dtype"] = dtype == .float16 ? "float16" : "bfloat16"
        let encoded = try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
        try encoded.write(to: output.appending(component: "config.json"))
    }

    private static func writeCanonicalDenseShards(
        module: Module,
        source: URL,
        to output: URL,
        dtype: DType,
        onStep: (@Sendable (String) -> Void)?
    ) throws -> WeightConverter.Summary {
        var writer = ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(directoryWeightBytes(source))
        var handled: Set<String> = []
        for (path, sub) in module.namedModules() {
            guard let decoded = decodeModule(path: path, module: sub, dtype: dtype, handledKeys: &handled) else { continue }
            summary.tensors += decoded.count
            summary.outputTensors += decoded.count
            summary.bytesAfter += decoded.values.reduce(0) { $0 + $1.nbytes }
            try writer.add(decoded)
        }
        for (paramKey, arr) in module.parameters().flattened() where !handled.contains(paramKey) {
            let casted = arr.dtype.isFloatingPoint ? arr.asType(dtype) : arr
            eval(casted)
            summary.tensors += 1
            summary.outputTensors += 1
            summary.bytesAfter += casted.nbytes
            try writer.add([paramKey: casted])
        }
        summary.shards = try writer.finish()
        onStep?("canonical Media DiT decode wrote \(summary.outputTensors) tensor(s) in \(summary.shards) shard(s)")
        return summary
    }

    private static func resolveMediaDiTConfigURL(in directory: URL) -> URL {
        let transformerCfg = directory.appending(path: "transformer/config.json")
        if ImageStrictWeightLoader.isRegularFile(transformerCfg) { return transformerCfg }
        return directory.appending(component: "config.json")
    }

    private static func resolveMediaDiTWeightDir(in directory: URL) -> URL {
        let transformerDir = directory.appending(component: "transformer")
        if !safetensorsFilesSorted(in: transformerDir).isEmpty { return transformerDir }
        return directory
    }

    private static func safetensorsFilesSorted(in directory: URL) -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension == "safetensors" && !$0.lastPathComponent.hasPrefix(".") }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }
}
