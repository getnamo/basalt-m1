import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class MACaQShardTeacherReader {
    let directory: URL
    let shardOf: [String: URL]
    let isNF4: Bool
    let quantization: BaseConfiguration.PerLayerQuantization?
    let directGlobalScaledLinears: Set<String>
    var cachedShard: URL?
    var cachedArrays: [String: MLXArray] = [:]

    init(directory: URL) throws {
        self.directory = directory
        let cfgURL = directory.appending(component: "config.json")
        let cfgData = try Data(contentsOf: cfgURL)
        let cfgJSON = (try JSONSerialization.jsonObject(with: cfgData) as? [String: Any]) ?? [:]
        self.isNF4 = NF4NativeLoader.isNF4Config(cfgJSON)
        self.directGlobalScaledLinears = SourceLayout.directGlobalScaledLayers(in: cfgJSON)
        let index = (try? Data(contentsOf: directory.appending(component: "model.safetensors.index.json")))
            .flatMap { (try? JSONSerialization.jsonObject(with: $0)) as? [String: Any] }
        let files = Set(try FileManager.default.contentsOfDirectory(atPath: directory.path))
        let shards = ModelDeepCheck.weightFiles(in: files, prefix: "", weightMap: index?["weight_map"] as? [String: String])
            .map { directory.appending(component: $0) }
        var map: [String: URL] = [:]
        for shard in shards {
            for key in try loadArrays(url: shard).keys { map[key] = shard }
        }
        self.shardOf = map
        if !isNF4, cfgJSON["quantization"] != nil || cfgJSON["quantization_config"] != nil {
            self.quantization = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: cfgData).perLayerQuantization
        } else {
            self.quantization = nil
        }
    }

    func denseWeight(for modulePath: String) throws -> MLXArray? {
        for base in candidateBases(for: modulePath) {
            if let weight = try resolveWeight(base: base, modulePath: modulePath) {
                return weight
            }
        }
        return try remappedGateUpWeight(for: modulePath)
    }

    private func fetch(_ key: String) throws -> MLXArray? {
        guard let url = shardOf[key] else { return nil }
        if cachedShard != url {
            cachedArrays = try loadArrays(url: url)
            cachedShard = url
        }
        return cachedArrays[key]
    }

    private func decode(base: String, modulePath: String, weight: MLXArray) throws -> MLXArray {
        if let scaleInv = try fetch(base + ".weight_scale_inv") {
            let block = UniversalSourceReader.hfMXFP8BlockSize(at: directory)
            let deq = try UniversalSourceReader.dequantizeHFMXFP8(weight, scaleInv: scaleInv, blockSize: block, dtype: .float32)
            eval(deq)
            return deq
        }
        guard let scales = try fetch(base + ".scales") else {
            return weight.asType(.float32)
        }
        let biases = try fetch(base + ".biases")
        let globalScale = try fetch(base + ".global_scale")
        if isNF4, biases == nil {
            let groupSize = (weight.dim(-1) * 8) / max(1, scales.dim(-1))
            let deq = NF4Metal.dequantized(weight, scales: scales, groupSize: groupSize).asType(.float32)
            eval(deq)
            return deq
        }
        let qSpec = quantization?.resolvedQuantization(layer: modulePath, extraCandidates: [base])
        if directGlobalScaledLinears.contains(base) || directGlobalScaledLinears.contains(modulePath) {
            let q = qSpec ?? BaseConfiguration.Quantization(groupSize: 16, bits: 4, mode: .nvfp4)
            let deq = UniversalSourceReader.dequantizeDirectGlobalScale(
                weight, scales: scales, biases: biases, globalScale: globalScale, quantization: q, dtype: .float32)
            eval(deq)
            return deq
        }
        if let q = qSpec {
            let deq = UniversalSourceReader.dequantizeWithGlobalScale(
                weight, scales: scales, biases: biases, globalScale: globalScale, quantization: q, dtype: .float32)
            eval(deq)
            return deq
        }
        if scales.dtype == .uint8, biases == nil {
            let fallbackQ = globalScale != nil
                ? BaseConfiguration.Quantization(groupSize: 16, bits: 4, mode: .nvfp4)
                : BaseConfiguration.Quantization(groupSize: 32, bits: 4, mode: .mxfp4)
            let deq = UniversalSourceReader.dequantizeWithGlobalScale(
                weight, scales: scales, biases: nil, globalScale: globalScale, quantization: fallbackQ, dtype: .float32)
            eval(deq)
            return deq
        }
        throw BasaltError.invalidRequestStructure(
            details: "MACaQShardTeacherReader: quantized tensor \(base).weight has scales but no matching quantization spec in config.json"
        )
    }
}

extension MACaQShardTeacherReader {
    private func candidateBases(for path: String) -> [String] {
        var out: [String] = []
        var seen: Set<String> = []
        func add(_ candidate: String) {
            if seen.insert(candidate).inserted { out.append(candidate) }
        }
        for base in LayerPathCandidates.candidates(for: path) {
            add(base)
            if base.contains(".experts.") {
                add(base.replacingOccurrences(of: ".experts.", with: ".switch_mlp."))
            } else if base.hasSuffix(".experts") {
                add(String(base.dropLast(".experts".count)) + ".switch_mlp")
            }
            if base.contains(".switch_mlp.") {
                add(base.replacingOccurrences(of: ".switch_mlp.", with: ".experts."))
            } else if base.hasSuffix(".switch_mlp") {
                add(String(base.dropLast(".switch_mlp".count)) + ".experts")
            }
        }
        return out
    }

    private func resolveWeight(base: String, modulePath: String) throws -> MLXArray? {
        if let tensor = try fetch(base + ".weight") {
            return try decode(base: base, modulePath: modulePath, weight: tensor)
        }
        return try stackedExpertWeight(base: base, modulePath: modulePath)
    }

    private func stackedExpertWeight(base: String, modulePath: String) throws -> MLXArray? {
        let parts = base.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count >= 2, parts[parts.count - 2] == "experts", let proj = parts.last else { return nil }
        let prefix = parts.dropLast(2).joined(separator: ".")
        guard shardOf["\(prefix).experts.0.\(proj).weight"] != nil else { return nil }
        var slices: [MLXArray] = []
        var idx = 0
        while let raw = try fetch("\(prefix).experts.\(idx).\(proj).weight") {
            slices.append(try decode(base: "\(prefix).experts.\(idx).\(proj)", modulePath: modulePath, weight: raw))
            idx += 1
        }
        guard !slices.isEmpty else { return nil }
        let stackedWeight = stacked(slices, axis: 0)
        eval(stackedWeight)
        return stackedWeight
    }

    private func remappedGateUpWeight(for modulePath: String) throws -> MLXArray? {
        if modulePath.hasSuffix(".gate_up") {
            let stem = String(modulePath.dropLast(".gate_up".count))
            for candStem in candidateBases(for: stem) {
                if let up = try resolveWeight(base: candStem + ".up_proj", modulePath: modulePath),
                   let gate = try resolveWeight(base: candStem + ".gate_proj", modulePath: modulePath) {
                    let merged = concatenated([up, gate], axis: 1)
                    eval(merged)
                    return merged
                }
            }
        }
        if modulePath.hasSuffix(".up_proj") || modulePath.hasSuffix(".gate_proj") {
            let isUp = modulePath.hasSuffix(".up_proj")
            let stem = String(modulePath.dropLast(isUp ? ".up_proj".count : ".gate_proj".count))
            for candStem in candidateBases(for: stem) {
                if let merged = try resolveWeight(base: candStem + ".gate_up", modulePath: modulePath) {
                    let half = merged.dim(1) / 2
                    let sliced = contiguous(isUp ? merged[0..., ..<half, 0...] : merged[0..., half..., 0...])
                    eval(sliced)
                    return sliced
                }
            }
        }
        return nil
    }
}

extension MACaQRefiner {
    static let maxShardBytes = 4_500_000_000

    package static func validateSourceDirectory(_ directory: URL) async throws {
        let cfgURL = directory.appending(component: "config.json")
        guard let raw = try? Data(contentsOf: cfgURL),
              let json = try? JSONSerialization.jsonObject(with: raw) as? [String: Any]
        else {
            throw BasaltError.invalidRequestStructure(details: "macaq: missing or invalid config.json in \(directory.path)")
        }
        let customKeys = [
            MACaQNativeLoader.configKey,
            BasisTransformNativeLoader.flatQuantConfigKey,
            BasisTransformNativeLoader.lirQuantConfigKey,
            "qtip_quantization",
            "gguf_quantization",
            Tucker3DGaugeConfig.configKey,
        ]
        for key in customKeys where json[key] != nil {
            throw BasaltError.invalidRequestStructure(details: "macaq: source checkpoint already uses custom block layout (\(key))")
        }
        guard let modelType = (json["model_type"] as? String)
            ?? ((json["text_config"] as? [String: Any])?["model_type"] as? String)
        else {
            throw BasaltError.invalidRequestStructure(details: "macaq: missing model_type in config.json")
        }
        if modelType == PrismHadamard.modelType {
            throw BasaltError.invalidRequestStructure(details: "macaq: source checkpoint is already Hadamard-rotated (\(modelType))")
        }
        await MLXInferenceEngine.registerAliases()
        var supported = false
        for family in ExpertStreamingLoader.families where await family.types.contains(modelType) {
            supported = true
            break
        }
        guard supported else {
            throw BasaltError.invalidRequestStructure(details: "macaq: model_type '\(modelType)' is not a supported causal LanguageModel")
        }
    }

    package static func refineConvertedDirectory(
        output: URL,
        teacher: URL,
        calibrationText: String? = nil,
        config: MACaQConfig = MACaQConfig(),
        onStep: (@Sendable (String) -> Void)? = nil
    ) async throws -> MACaQSummary {
        try await validateSourceDirectory(output)
        let engine = MLXInferenceEngine(.conversion)
        defer { await withTaskCancellationShield { await engine.unload(); Memory.clearCache() } }
        try await engine.load(modelPath: output.path)
        guard let container = await engine.container else { throw BasaltError.modelNotLoaded }
        let corpus = (calibrationText?.isEmpty == false ? calibrationText : nil) ?? PVTuner.defaultCalibrationCorpus
        let batches = await GSQRCOConverter.tokenizeCalibration(
            container, corpus: corpus, count: config.calibrationBatches, seqLen: config.calibrationSeqLen)
        guard !batches.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "macaq-refine: calibration text produced zero token batches")
        }
        return try await container.perform { ctx in
            let reader = try MACaQShardTeacherReader(directory: teacher)
            var summary = try refineModel(
                ctx.model, calibrationTokenBatches: batches, config: config,
                teacherWeight: { try reader.denseWeight(for: $0) }, onStep: onStep)
            summary.rewrittenTensors = try PVTuner.writeTunedShards(from: ctx.model as Module, into: output)
            return summary
        }
    }

    package static func convertDirectory(
        source: URL,
        output: URL,
        targetMode: MACaQTargetMode,
        calibrationText: String? = nil,
        config: MACaQConfig = MACaQConfig(),
        onStep: (@Sendable (String) -> Void)? = nil
    ) async throws -> (summary: MACaQSummary, shards: Int, bytesAfter: Int) {
        try QTIPNativeLoader.validateOutput(source: source, output: output)
        try await validateSourceDirectory(source)
        let engine = MLXInferenceEngine(.conversion)
        defer { await withTaskCancellationShield { await engine.unload(); Memory.clearCache() } }
        try await engine.load(modelPath: source.path)
        guard let container = await engine.container else { throw BasaltError.modelNotLoaded }
        let corpus = (calibrationText?.isEmpty == false ? calibrationText : nil) ?? PVTuner.defaultCalibrationCorpus
        let batches = await GSQRCOConverter.tokenizeCalibration(
            container, corpus: corpus, count: config.calibrationBatches, seqLen: config.calibrationSeqLen)
        guard !batches.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "macaq: calibration text produced zero token batches")
        }
        do {
            return try await container.perform { ctx in
                let result = try quantizeModel(
                    ctx.model, targetMode: targetMode, calibrationTokenBatches: batches, config: config, onStep: onStep)
                let written = try writeMACaQDirectory(
                    model: ctx.model as Module, manifest: result.manifest, alpha: config.alpha,
                    source: source, output: output)
                var summary = result.summary
                summary.rewrittenTensors = result.manifest.count
                return (summary, written.shards, written.bytes)
            }
        } catch {
            try? FileManager.default.removeItem(at: output)
            throw error
        }
    }

    package static func writeMACaQDirectory(
        model: Module,
        manifest: [String: MACaQLayerSpec],
        alpha: Float,
        moeBPW: Double? = nil,
        source: URL,
        output: URL
    ) throws -> (shards: Int, bytes: Int) {
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        var writer = ShardWriter(directory: output, maxBytes: maxShardBytes, metadata: ["format": "mlx"])
        var totalBytes = 0
        for (key, arr) in model.parameters().flattened().sorted(by: { $0.0 < $1.0 }) {
            totalBytes += arr.nbytes
            try writer.add([key: arr])
        }
        let shards = try writer.finish()
        let cfgURL = source.appending(component: "config.json")
        var cfg = try JSONSerialization.jsonObject(with: Data(contentsOf: cfgURL)) as? [String: Any] ?? [:]
        let manifestObj = MACaQNativeLoader.Manifest(version: 1, alpha: alpha, moeBPW: moeBPW, modules: manifest)
        cfg[MACaQNativeLoader.configKey] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(manifestObj))
        try JSONSerialization.data(withJSONObject: cfg, options: [.prettyPrinted, .sortedKeys])
            .write(to: output.appending(component: "config.json"))
        for name in try FileManager.default.contentsOfDirectory(atPath: source.path) where !name.hasPrefix(".") {
            let lowered = name.lowercased()
            guard lowered != "config.json", !lowered.hasSuffix(".safetensors"),
                  !lowered.hasSuffix(".safetensors.index.json") else { continue }
            try FileManager.default.copyItem(
                at: source.appending(component: name).resolvingSymlinksInPath(),
                to: output.appending(component: name))
        }
        return (shards, totalBytes)
    }
}
