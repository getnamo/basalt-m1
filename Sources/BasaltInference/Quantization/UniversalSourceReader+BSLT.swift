import BasaltCore
import Foundation
import MLX

extension UniversalSourceReader {
    static func resolveBSLTFile(at url: URL) -> URL? {
        let fm = FileManager.default
        if url.pathExtension.lowercased() == "bslt" {
            let resolved = url.resolvingSymlinksInPath()
            return fm.fileExists(atPath: resolved.path) ? resolved : nil
        }
        let candidate = url.appending(component: "model.bslt").resolvingSymlinksInPath()
        return fm.fileExists(atPath: candidate.path) ? candidate : nil
    }

    static func detectBSLTIfPresent(at url: URL) throws(BasaltError) -> DetectedSourceCheckpoint? {
        guard let bsltURL = resolveBSLTFile(at: url) else { return nil }
        let mapping: BSLTFileMapping
        do {
            mapping = try BSLTFileMapping(url: bsltURL, verifyIntegrity: true)
        } catch {
            throw .weightsCorrupted(path: bsltURL.path, reason: error.localizedDescription)
        }
        let manifest = mapping.manifest
        mapping.close()
        let attrs = try? FileManager.default.attributesOfItem(atPath: bsltURL.path)
        let bytes = (attrs?[.size] as? Int64) ?? Int64(manifest.header.payloadBaseOffset + manifest.header.payloadTotalBytes + manifest.header.trailerBytes)
        let cfgData = loadBSLTConfigData(source: url, manifest: manifest)
        let inner = detectBSLTInnerFormat(cfgData: cfgData, manifest: manifest, source: url, bytes: bytes)
        return DetectedSourceCheckpoint(
            format: "bslt:\(inner.format)",
            effectiveBPW: inner.effectiveBPW,
            totalBytes: bytes,
            requiresCanonicalDecode: true)
    }

    private static func loadBSLTConfigData(source: URL, manifest: BSLTArtifactManifest) -> Data? {
        let dirCfg = source.appending(component: "config.json")
        if source.pathExtension.lowercased() != "bslt", let disk = try? Data(contentsOf: dirCfg) {
            return disk
        }
        return manifest.tlvValue(for: .modelConfigJSON)
    }

    private static func detectBSLTInnerFormat(
        cfgData: Data?, manifest: BSLTArtifactManifest, source: URL, bytes: Int64
    ) -> DetectedSourceCheckpoint {
        if let cfgData, let json = (try? JSONSerialization.jsonObject(with: cfgData)) as? [String: Any] {
            if let macaq = json["macaq_quantization"] as? [String: Any], let det = detectMACaQ(macaq, bytes: bytes) { return det }
            if let basis = detectBasisManifest(json, bytes: bytes) { return basis }
            if let qtip = json["qtip_quantization"] as? [String: Any] {
                let bpw = (qtip["bpw"] as? NSNumber)?.doubleValue ?? 2.5
                return DetectedSourceCheckpoint(format: String(format: "qtip:%.2f", bpw), effectiveBPW: bpw, totalBytes: bytes, requiresCanonicalDecode: true)
            }
            if let quant = (json["quantization"] as? [String: Any]) ?? (json["quantization_config"] as? [String: Any]) {
                return detectStandardQuant(quant, json: json, at: source, bytes: bytes)
            }
            return DetectedSourceCheckpoint(format: detectDenseDType(json), effectiveBPW: 16.0, totalBytes: bytes, requiresCanonicalDecode: true)
        }
        if let firstQ = manifest.quantDescriptors.first {
            let bpw = Double(firstQ.bits) + (firstQ.groupSize > 0 ? 32.0 / Double(firstQ.groupSize) : 0.0)
            return DetectedSourceCheckpoint(format: firstQ.scheme.wireName, effectiveBPW: max(2.0, bpw), totalBytes: bytes, requiresCanonicalDecode: true)
        }
        return DetectedSourceCheckpoint(format: "dense:bf16", effectiveBPW: 16.0, totalBytes: bytes, requiresCanonicalDecode: true)
    }

    static func exportBSLTDense(
        from source: URL, to output: URL, dtype: DType, onStep: (@Sendable (String) -> Void)?
    ) async throws -> WeightConverter.Summary {
        guard let bsltURL = resolveBSLTFile(at: source) else {
            throw BasaltError.modelNotFound(identifier: source.path)
        }
        let mapping = try BSLTFileMapping(url: bsltURL, verifyIntegrity: true)
        let manifest = mapping.manifest
        let arrays = try mapping.loadAllMLXArrays()
        mapping.close()
        let cfgData = loadBSLTConfigData(source: source, manifest: manifest)
        let detected = try detectBSLTIfPresent(at: source)
        let inner = detected.map { String($0.format.dropFirst("bslt:".count)) } ?? "dense:bf16"
        if inner.hasPrefix("dense:") {
            return try writeDenseBSLTToOutput(
                arrays: arrays, cfgData: cfgData, source: source, output: output, dtype: dtype, onStep: onStep)
        }
        let stage = FileManager.default.temporaryDirectory.appending(path: "basalt-bslt-unpack-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: stage) }
        try writeUnpackedSafetensorsDirectory(arrays: arrays, cfgData: cfgData, source: source, destination: stage)
        return try await exportCanonicalDense(from: stage, to: output, dtype: dtype, onStep: onStep)
    }

    private static func writeDenseBSLTToOutput(
        arrays: [String: MLXArray], cfgData: Data?, source: URL, output: URL,
        dtype: DType, onStep: (@Sendable (String) -> Void)?
    ) throws -> WeightConverter.Summary {
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        if source.pathExtension.lowercased() != "bslt" {
            try copyNonWeightSidecars(from: source, to: output)
        }
        if let cfgData, var json = (try? JSONSerialization.jsonObject(with: cfgData)) as? [String: Any] {
            for key in customConfigKeys { json[key] = nil }
            json["torch_dtype"] = dtype == .float16 ? "float16" : "bfloat16"
            try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
                .write(to: output.appending(component: "config.json"))
        }
        var writer = ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(directoryWeightBytes(source))
        for key in arrays.keys.sorted() {
            guard let tensor = arrays[key] else { continue }
            let casted = tensor.dtype.isFloatingPoint ? tensor.asType(dtype) : tensor
            eval(casted)
            summary.tensors += 1
            summary.outputTensors += 1
            summary.bytesAfter += casted.nbytes
            try writer.add([key: casted])
        }
        summary.shards = try writer.finish()
        onStep?("canonical BSLT decode wrote \(summary.outputTensors) tensor(s) in \(summary.shards) shard(s)")
        return summary
    }

    static func writeUnpackedSafetensorsDirectory(
        arrays: [String: MLXArray], cfgData: Data?, source: URL, destination: URL
    ) throws {
        try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
        if source.pathExtension.lowercased() != "bslt" {
            try copyNonWeightSidecars(from: source, to: destination)
        }
        if let cfgData {
            try cfgData.write(to: destination.appending(component: "config.json"))
        } else {
            try Data("{}".utf8).write(to: destination.appending(component: "config.json"))
        }
        var writer = ShardWriter(directory: destination, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        for key in arrays.keys.sorted() {
            if let arr = arrays[key] { try writer.add([key: arr]) }
        }
        _ = try writer.finish()
    }
}
