import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct Tucker3DSurgeryResult: Sendable {
    package let layers: Int
    package let shards: Int
    package let bytesAfter: Int
    package let manifest: Tucker3DManifest
}

private struct Tucker3DSurgeryRunContext {
    let geometry: Tucker3DSurgeryGeometry
    let config: Tucker3DGaugeConfig
    let batches: [[Int32]]
    let source: URL
    let output: URL
    let onStep: (@Sendable (String) -> Void)?
}

package enum Tucker3DSurgeryConverter {
    static let maxShardBytes = 4_500_000_000
    static let calibrationBatches = 6
    static let calibrationSeqLen = 128
    static let blockGroupSize = 4

    package static func convertDirectory(
        source: URL,
        output: URL,
        config: Tucker3DGaugeConfig,
        calibrationText: String? = nil,
        onStep: (@Sendable (String) -> Void)? = nil
    ) async throws -> Tucker3DSurgeryResult {
        try config.validate()
        try QTIPNativeLoader.validateOutput(source: source, output: output)
        let geometry = try validateAndReadGeometry(at: source)
        let container = try await loadSourceContainer(from: source)
        let corpus = (calibrationText?.isEmpty == false ? calibrationText : nil) ?? PVTuner.defaultCalibrationCorpus
        let rawBatches = await GSQRCOConverter.tokenizeCalibration(
            container, corpus: corpus, count: calibrationBatches, seqLen: calibrationSeqLen)
        let vocab = vocabSize(in: source)
        let batches: [[Int32]] = rawBatches.isEmpty
            ? [(0 ..< 32).map { Int32(($0 * 11 + 3) % max(8, vocab)) }]
            : rawBatches
        let runCtx = Tucker3DSurgeryRunContext(
            geometry: geometry, config: config, batches: batches, source: source, output: output, onStep: onStep)
        do {
            return try await container.perform { ctx in
                try applySurgeryAndWrite(model: ctx.model, context: runCtx)
            }
        } catch {
            try? FileManager.default.removeItem(at: output)
            throw error
        }
    }

    static func validateAndReadGeometry(at directory: URL) throws(BasaltError) -> Tucker3DSurgeryGeometry {
        let cfgURL = directory.appending(component: "config.json")
        guard let raw = try? Data(contentsOf: cfgURL),
              let json = try? JSONSerialization.jsonObject(with: raw) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "tucker3d-gaugerope: missing or invalid config.json")
        }
        try rejectUnsupportedConfig(json, path: directory.path)
        let text = json["text_config"] as? [String: Any] ?? json
        let modelType = (text["model_type"] as? String ?? json["model_type"] as? String ?? "").lowercased()
        let ropeParams = text["rope_parameters"] as? [String: Any] ?? text["rope_scaling"] as? [String: Any] ?? text
        let ropeType = (ropeParams["rope_type"] as? String ?? ropeParams["type"] as? String ?? "default").lowercased()
        if ropeType == "proportional" {
            throw .modelConfigurationInvalid(path: directory.path, reason: "tucker3d-gaugerope: proportional RoPE (p-RoPE) is not supported")
        }
        guard let hiddenSize = text["hidden_size"] as? Int, hiddenSize > 0,
              let attnHeads = text["num_attention_heads"] as? Int, attnHeads > 0 else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "tucker3d-gaugerope: missing hidden_size or num_attention_heads")
        }
        let kvHeads = text["num_key_value_heads"] as? Int ?? attnHeads
        let headDim = text["head_dim"] as? Int ?? (hiddenSize / attnHeads)
        let ropeBase = (ropeParams["rope_theta"] as? NSNumber)?.floatValue ?? (text["rope_theta"] as? NSNumber)?.floatValue ?? 10_000.0
        let rotaryDims = resolvedRotaryDims(
            ropeParams: ropeParams, text: text, modelType: modelType, headDim: headDim)
        guard kvHeads > 0, headDim >= rotaryDims, ropeBase > 0 else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "tucker3d-gaugerope: invalid attention geometry")
        }
        return Tucker3DSurgeryGeometry(
            hiddenSize: hiddenSize, attentionHeads: attnHeads, kvHeads: kvHeads,
            headDim: headDim, rotaryDims: rotaryDims, ropeBase: ropeBase)
    }

    private static func rejectUnsupportedConfig(_ json: [String: Any], path: String) throws(BasaltError) {
        let customKeys = [
            MACaQNativeLoader.configKey, BasisTransformNativeLoader.flatQuantConfigKey,
            BasisTransformNativeLoader.lirQuantConfigKey, "qtip_quantization",
            "gguf_quantization", Tucker3DGaugeConfig.configKey,
        ]
        for key in customKeys where json[key] != nil {
            throw .modelConfigurationInvalid(path: path, reason: "tucker3d-gaugerope: source checkpoint already uses custom block layout (\(key))")
        }
        let text = json["text_config"] as? [String: Any] ?? json
        let modelType = (text["model_type"] as? String ?? json["model_type"] as? String ?? "").lowercased()
        if modelType.hasPrefix("gemma4") || text["attention_k_eq_v"] as? Bool == true || (text["num_kv_shared_layers"] as? Int ?? 0) > 0 {
            throw .modelConfigurationInvalid(path: path, reason: "tucker3d-gaugerope: Gemma 4 shared/k-eq-v attention is not supported")
        }
        if let globalHeadDim = text["global_head_dim"] as? Int,
           let headDim = text["head_dim"] as? Int, globalHeadDim != headDim {
            throw .modelConfigurationInvalid(path: path, reason: "tucker3d-gaugerope: heterogeneous global_head_dim is not supported")
        }
        if text["kv_lora_rank"] != nil {
            throw .modelConfigurationInvalid(path: path, reason: "tucker3d-gaugerope: model already uses MLA (kv_lora_rank)")
        }
    }

    private static func resolvedRotaryDims(
        ropeParams: [String: Any], text: [String: Any], modelType: String, headDim: Int
    ) -> Int {
        let factorNum = (ropeParams["partial_rotary_factor"] as? NSNumber) ?? (text["partial_rotary_factor"] as? NSNumber)
        let isPartialDefault = ["qwen3_5", "qwen3_6", "qwen3_8", "qwen3.6", "qwen3.8"].contains { modelType.hasPrefix($0) }
            || modelType == "qwen3_next"
        let factor = factorNum?.doubleValue ?? (isPartialDefault ? 0.25 : 1.0)
        return max(2, (Int((Double(headDim) * factor).rounded()) / 2) * 2)
    }

    private static func loadSourceContainer(from source: URL) async throws -> ModelContainer {
        let loader = FallbackCalibrationTokenizerLoader(vocabSize: vocabSize(in: source))
        if let nf4 = try await NF4NativeLoader.loadContainer(from: source, tokenizerLoader: loader) { return nf4 }
        if let injected = try await InjectedBiasLoader.loadContainer(from: source, tokenizerLoader: loader) { return injected }
        return try await loadModelContainer(from: source, using: loader)
    }

    private static func vocabSize(in directory: URL) -> Int {
        guard let data = try? Data(contentsOf: directory.appending(component: "config.json")),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { return 256 }
        if let v = json["vocab_size"] as? Int, v > 0 { return v }
        if let tc = json["text_config"] as? [String: Any], let v = tc["vocab_size"] as? Int, v > 0 { return v }
        return 256
    }
}

extension Tucker3DSurgeryConverter {
    private static func applySurgeryAndWrite(
        model: any LanguageModel,
        context: Tucker3DSurgeryRunContext
    ) throws -> Tucker3DSurgeryResult {
        let root = model as Module
        root.train(false)
        let targets = collectAttentionTargets(in: root)
        guard !targets.isEmpty else {
            throw BasaltError.modelConfigurationInvalid(
                path: context.source.path, reason: "tucker3d-gaugerope: no compatible GQA/MHA attention layers found")
        }
        let blockGroups = stride(from: 0, to: targets.count, by: blockGroupSize).map {
            Array(targets[$0 ..< min(targets.count, $0 + blockGroupSize)])
        }
        var layerManifests: [String: Tucker3DLayerManifest] = [:]
        var codecs: [Int: Tucker3DLayerCodec] = [:]
        for (gIdx, group) in blockGroups.enumerated() {
            try Task.checkCancellation()
            let captured = try captureGroupActivations(model: model, root: root, targets: group, batches: context.batches)
            for target in group {
                let xList = captured.inputs[target.attentionPath]?.batches ?? []
                let oList = captured.oRefs[target.attentionPath]?.batches ?? []
                let out = try Tucker3DSurgeryLayerProcessor.processLayer(
                    target: target, root: root, geometry: context.geometry, config: context.config,
                    batches: (x: xList, oRef: oList))
                try PVTuner.swapModule(target.kProjPath, with: out.kReplacement, in: root)
                try PVTuner.swapModule(target.vProjPath, with: out.vReplacement, in: root)
                try PVTuner.swapModule(target.oProjPath, with: out.oReplacement, in: root)
                layerManifests[target.attentionPath] = out.manifest
                codecs[target.layerIndex] = out.codec
            }
            Memory.clearCache()
            context.onStep?("tucker3d-gaugerope group \(gIdx + 1)/\(blockGroups.count) layers=\(layerManifests.count)/\(targets.count)")
        }
        MLXInferenceEngine.settle(root)
        let manifest = Tucker3DManifest(config: context.config, ropeBase: context.geometry.ropeBase, layers: layerManifests)
        let written = try writeOutputDirectory(
            model: root, manifest: manifest, codecs: codecs, source: context.source, output: context.output)
        return Tucker3DSurgeryResult(
            layers: layerManifests.count, shards: written.shards, bytesAfter: written.bytes, manifest: manifest)
    }

    private static func collectAttentionTargets(in root: Module) -> [Tucker3DAttentionTarget] {
        let named = Dictionary(root.namedModules(), uniquingKeysWith: { first, _ in first })
        var attnPaths: [(Int, String)] = []
        for (path, _) in named where !path.contains("vision") && !path.contains("audio") {
            guard path.hasSuffix(".self_attn") || path == "self_attn",
                  let idx = PVTuner.textBlockIndex(path) else { continue }
            attnPaths.append((idx, path))
        }
        attnPaths.sort { $0.0 < $1.0 }
        return attnPaths.compactMap { idx, path in
            let (qPath, kPath, vPath, oPath) = ("\(path).q_proj", "\(path).k_proj", "\(path).v_proj", "\(path).o_proj")
            guard named[qPath] is Linear, named[kPath] is Linear, named[vPath] is Linear, named[oPath] is Linear else {
                return nil
            }
            let (qNormPath, kNormPath) = ("\(path).q_norm", "\(path).k_norm")
            return Tucker3DAttentionTarget(
                layerIndex: idx, attentionPath: path, qProjPath: qPath, kProjPath: kPath, vProjPath: vPath, oProjPath: oPath,
                qNormPath: (named[qNormPath] is RMSNorm) ? qNormPath : nil,
                kNormPath: (named[kNormPath] is RMSNorm) ? kNormPath : nil)
        }
    }

    private static func captureGroupActivations(
        model: any LanguageModel, root: Module, targets: [Tucker3DAttentionTarget], batches: [[Int32]]
    ) throws -> (inputs: [String: Tucker3DSequenceBox], oRefs: [String: Tucker3DSequenceBox]) {
        let named = Dictionary(root.namedModules(), uniquingKeysWith: { first, _ in first })
        var inputBoxes: [String: Tucker3DSequenceBox] = [:]
        var oRefBoxes: [String: Tucker3DSequenceBox] = [:]
        var tapped: [(String, Module)] = []
        defer {
            for (path, mod) in tapped { try? PVTuner.swapModule(path, with: mod, in: root) }
        }
        for target in targets {
            guard let kMod = named[target.kProjPath], let oMod = named[target.oProjPath] else { continue }
            let inBox = Tucker3DSequenceBox(maxBatches: batches.count)
            let outBox = Tucker3DSequenceBox(maxBatches: batches.count)
            inputBoxes[target.attentionPath] = inBox
            oRefBoxes[target.attentionPath] = outBox
            try PVTuner.swapModule(target.kProjPath, with: Tucker3DLinearTap(wrapping: kMod) { inBox.record($0) }, in: root)
            tapped.append((target.kProjPath, kMod))
            try PVTuner.swapModule(target.oProjPath, with: Tucker3DLinearTap(wrapping: oMod) { outBox.record($0) }, in: root)
            tapped.append((target.oProjPath, oMod))
        }
        for tokens in batches {
            let out = model(LMInput.Text(tokens: MLXArray(tokens)[.newAxis]), cache: nil, state: nil)
            eval(out.logits)
        }
        return (inputBoxes, oRefBoxes)
    }

    private static func writeOutputDirectory(
        model: Module, manifest: Tucker3DManifest, codecs: [Int: Tucker3DLayerCodec], source: URL, output: URL
    ) throws -> (shards: Int, bytes: Int) {
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        var writer = ShardWriter(directory: output, maxBytes: maxShardBytes, metadata: ["format": "mlx"])
        var totalBytes = 0
        var handledKeys: Set<String> = []
        for (leafPath, leaf) in model.leafModules().flattened().sorted(by: { $0.0 < $1.0 }) {
            let prefix = leafPath.isEmpty ? "" : "\(leafPath)."
            var group: [String: MLXArray] = [:]
            for (k, arr) in leaf.parameters().flattened() {
                let full = "\(prefix)\(k)"
                group[full] = arr
                handledKeys.insert(full)
                totalBytes += arr.nbytes
            }
            if !group.isEmpty { try writer.add(group) }
        }
        for (key, arr) in model.parameters().flattened().sorted(by: { $0.0 < $1.0 }) where !handledKeys.contains(key) {
            totalBytes += arr.nbytes
            try writer.add([key: arr])
        }
        let shards = try writer.finish()
        let cfgURL = source.appending(component: "config.json")
        var cfg = try JSONSerialization.jsonObject(with: Data(contentsOf: cfgURL)) as? [String: Any] ?? [:]
        cfg[Tucker3DGaugeConfig.configKey] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(manifest))
        try JSONSerialization.data(withJSONObject: cfg, options: [.prettyPrinted, .sortedKeys])
            .write(to: output.appending(component: "config.json"))
        try Tucker3DCodecStore.save(codecs, manifest: manifest, to: output)
        for name in try FileManager.default.contentsOfDirectory(atPath: source.path) where !name.hasPrefix(".") {
            let lowered = name.lowercased()
            guard lowered != "config.json",
                  lowered != Tucker3DGaugeConfig.codecFileName,
                  lowered != GaugeRoPECodecStore.fileName,
                  !lowered.hasSuffix(".safetensors"),
                  !lowered.hasSuffix(".safetensors.index.json") else { continue }
            try FileManager.default.copyItem(
                at: source.appending(component: name).resolvingSymlinksInPath(),
                to: output.appending(component: name))
        }
        return (shards, totalBytes)
    }
}
