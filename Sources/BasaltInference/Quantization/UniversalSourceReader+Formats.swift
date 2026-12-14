import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension UniversalSourceReader {
    static func parseWeightBlockSize(_ raw: Any?) -> (Int, Int) {
        if let arr = raw as? [Int], arr.count >= 2 {
            return (max(1, arr[0]), max(1, arr[1]))
        }
        if let arr = raw as? [NSNumber], arr.count >= 2 {
            return (max(1, arr[0].intValue), max(1, arr[1].intValue))
        }
        return (1, 32)
    }

    static func hfMXFP8BlockSize(at source: URL) -> (Int, Int) {
        let cfg = ModelCache.config(at: source)
        let quant = (cfg?["quantization_config"] as? [String: Any])
            ?? (cfg?["quantization"] as? [String: Any])
            ?? ((cfg?["text_config"] as? [String: Any])?["quantization_config"] as? [String: Any])
        return parseWeightBlockSize(quant?["weight_block_size"])
    }

    static func hasGlobalScale(in directory: URL, quant: [String: Any]) -> Bool {
        if quant["global_scale"] as? Bool == true { return true }
        for value in quant.values {
            if let dict = value as? [String: Any], dict["global_scale"] as? Bool == true { return true }
        }
        return hasTensorSuffix(".global_scale", in: directory)
    }

    static func hasWeightScaleInv(in directory: URL) -> Bool {
        hasTensorSuffix(".weight_scale_inv", in: directory)
    }

    static func hasActScales(in directory: URL) -> Bool {
        hasTensorSuffix(".act_scales", in: directory)
    }

    private static func indexWeightMap(in directory: URL) -> [String: String]? {
        guard let data = try? Data(contentsOf: directory.appending(component: "model.safetensors.index.json")),
              let index = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let weightMap = index["weight_map"] as? [String: String],
              !weightMap.isEmpty else {
            return nil
        }
        return weightMap
    }

    static func shardNames(in directory: URL) -> [String] {
        let fm = FileManager.default
        let files = (try? fm.contentsOfDirectory(atPath: directory.path)) ?? []
        let present = Set(files.filter { $0.hasSuffix(".safetensors") && !$0.hasPrefix(".") })
        if let weightMap = indexWeightMap(in: directory) {
            let indexed = Set(weightMap.values).sorted()
            if indexed.allSatisfy(present.contains) {
                return indexed
            }
        }
        return present.sorted()
    }

    static func hasTensorSuffix(_ suffix: String, in directory: URL) -> Bool {
        let fm = FileManager.default
        if let weightMap = indexWeightMap(in: directory) {
            let files = Set((try? fm.contentsOfDirectory(atPath: directory.path)) ?? [])
            if Set(weightMap.values).allSatisfy(files.contains) {
                return weightMap.keys.contains { $0.hasSuffix(suffix) }
            }
        }
        for name in shardNames(in: directory) {
            let url = directory.appending(component: name).resolvingSymlinksInPath()
            let size = (try? fm.attributesOfItem(atPath: url.path)[.size] as? Int64) ?? 0
            if case .success(let header) = ModelInspector.readSafetensors(at: url, fileSize: size),
               header.tensors.keys.contains(where: { $0.hasSuffix(suffix) }) {
                return true
            }
        }
        return false
    }

    package static func dequantizeHFMXFP8(
        _ weight: MLXArray,
        scaleInv: MLXArray,
        blockSize: (Int, Int) = (1, 32),
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        let vals = weight.dtype == .uint8 ? fromFP8(weight, dtype: .float32) : weight.asType(.float32)
        let factor: MLXArray
        if scaleInv.dtype == .uint8 {
            let rawExp = scaleInv.asType(.float32)
            factor = MLX.where(
                rawExp .== Float(255),
                MLXArray(Float.nan),
                pow(Float(2.0), rawExp - Float(127.0))
            )
        } else {
            factor = scaleInv.asType(.float32)
        }
        return try blockwiseMultiply(vals, factor: factor, blockSize: blockSize).asType(dtype)
    }

    private static func blockwiseMultiply(
        _ values: MLXArray,
        factor: MLXArray,
        blockSize: (Int, Int)
    ) throws(BasaltError) -> MLXArray {
        guard values.ndim >= 2, factor.ndim >= 2 else {
            throw .modelConfigurationInvalid(
                path: "weight_scale_inv",
                reason: "HF MXFP8 requires >= 2D weight \(values.shape) and scale_inv \(factor.shape)")
        }
        let (m, n) = (values.dim(-2), values.dim(-1))
        let (br, bc) = (max(1, blockSize.0), max(1, blockSize.1))
        let (sm, sn) = (factor.dim(-2), factor.dim(-1))
        let leadV = Array(values.shape.dropLast(2))
        let leadF = Array(factor.shape.dropLast(2))
        guard leadV == leadF else {
            throw .modelConfigurationInvalid(
                path: "weight_scale_inv",
                reason: "HF MXFP8 leading shape mismatch: weight \(values.shape) vs scale_inv \(factor.shape)")
        }
        guard sm * br >= m, sn * bc >= n else {
            throw .modelConfigurationInvalid(
                path: "weight_scale_inv",
                reason: "HF MXFP8 scale_inv \(factor.shape) too small for weight \(values.shape) with blockSize (\(br), \(bc))")
        }
        if br == 1, m == sm, n == sn * bc {
            return (values.reshaped(leadV + [m, sn, bc]) * factor.reshaped(leadF + [m, sn, 1]))
                .reshaped(values.shape)
        }
        let (padM, padN) = (sm * br - m, sn * bc - n)
        var paddedValues = values
        if padM > 0 || padN > 0 {
            let widths = Array(repeating: IntOrPair(0), count: values.ndim - 2)
                + [IntOrPair((0, padM)), IntOrPair((0, padN))]
            paddedValues = padded(values, widths: widths)
        }
        let scaled = (paddedValues.reshaped(leadV + [sm, br, sn, bc])
            * factor.reshaped(leadF + [sm, 1, sn, 1]))
            .reshaped(leadV + [sm * br, sn * bc])
        return (padM > 0 || padN > 0) ? scaled[.ellipsis, 0 ..< m, 0 ..< n] : scaled
    }
}

extension UniversalSourceReader {
    static func exportHFMXFP8Shards(
        from source: URL,
        to output: URL,
        blockSize: (Int, Int),
        dtype: DType
    ) throws -> WeightConverter.Summary {
        try prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let shardNames = shardNames(in: source)
        var writer = ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(directoryWeightBytes(source))
        var companions = ShardCompanions(shards: shardNames.map { source.appending(component: $0) })
        for name in shardNames {
            let shard = source.appending(component: name)
            let arrays = try loadArrays(url: shard)
            for key in arrays.keys.sorted() where !key.hasSuffix(".weight_scale_inv") {
                guard let tensor = arrays[key] else { continue }
                let outTensor: MLXArray
                if key.hasSuffix(".weight"),
                   let scaleInv = try companions.tensor(String(key.dropLast(".weight".count)) + ".weight_scale_inv", in: arrays, shard: shard) {
                    outTensor = try dequantizeHFMXFP8(tensor, scaleInv: scaleInv, blockSize: blockSize, dtype: dtype)
                    summary.tensors += 2
                } else {
                    outTensor = tensor.dtype.isFloatingPoint ? tensor.asType(dtype) : tensor
                    summary.tensors += 1
                }
                eval(outTensor)
                summary.outputTensors += 1
                summary.bytesAfter += outTensor.nbytes
                try writer.add([key: outTensor])
            }
        }
        summary.shards = try writer.finish()
        return summary
    }
}

extension UniversalSourceReader {
    package static func isPerLeadingSliceGlobalScale(_ globalScale: MLXArray, count: Int) -> Bool {
        count > 1 && globalScale.ndim >= 1 && globalScale.dim(0) == count && globalScale.shape.dropFirst().allSatisfy { $0 == 1 }
    }

    package static func dequantizeWithGlobalScale(
        _ weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray?,
        globalScale: MLXArray?,
        quantization: BaseConfiguration.Quantization,
        dtype: DType? = nil
    ) -> MLXArray {
        let outDType = dtype ?? (scales.dtype.isFloatingPoint ? scales.dtype : .float32)
        if let gs = globalScale, weight.ndim >= 2, isPerLeadingSliceGlobalScale(gs, count: weight.dim(0)) {
            let count = weight.dim(0)
            let deq = dequantized(
                weight, scales: scales, biases: biases,
                groupSize: quantization.groupSize, bits: quantization.bits, mode: quantization.mode,
                dtype: .float32)
            let sliceShape = [count] + Array(repeating: 1, count: deq.ndim - 1)
            let factor = (gs.reshaped([count]).asType(.float32) / Float(448 * 6)).reshaped(sliceShape)
            return (deq * factor).asType(outDType)
        }
        let scalarGS = globalScale.flatMap { $0.size == 1 ? ($0.ndim == 0 ? $0 : $0.reshaped([])).asType(.float32) : nil }
        return dequantized(
            weight, scales: scales, biases: biases,
            groupSize: quantization.groupSize, bits: quantization.bits, mode: quantization.mode,
            globalScale: scalarGS, dtype: dtype)
    }

    private static let defaultNVFP4Quantization = BaseConfiguration.Quantization(groupSize: 16, bits: 4, mode: .nvfp4)

    package static func dequantizeDirectGlobalScale(
        _ weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray? = nil,
        globalScale: MLXArray?,
        quantization: BaseConfiguration.Quantization? = nil,
        dtype: DType = .float32
    ) -> MLXArray {
        let q = quantization ?? defaultNVFP4Quantization
        var dense = dequantized(
            weight, scales: scales, biases: biases,
            groupSize: q.groupSize, bits: q.bits, mode: q.mode,
            dtype: .float32)
        if let globalScale {
            let scale: MLXArray
            if dense.ndim >= 2, isPerLeadingSliceGlobalScale(globalScale, count: dense.dim(0)) {
                let shape = [dense.dim(0)] + Array(repeating: 1, count: dense.ndim - 1)
                scale = globalScale.reshaped(shape).asType(.float32)
            } else if globalScale.size == 1 {
                scale = globalScale.asType(.float32).reshaped([])
            } else {
                scale = globalScale.asType(.float32)
            }
            dense = dense * scale
        }
        return dense.dtype == dtype ? dense : dense.asType(dtype)
    }

    static func dequantizeSwitchLinear(
        _ qsw: QuantizedSwitchLinear,
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray?,
        dtype: DType
    ) -> MLXArray {
        let q = BaseConfiguration.Quantization(groupSize: qsw.groupSize, bits: qsw.bits, mode: qsw.mode)
        return dequantizeWithGlobalScale(
            weight, scales: scales, biases: biases, globalScale: qsw.globalScale, quantization: q, dtype: dtype)
    }

    static func decodeRaonGlobalScaledLinear(
        _ rgs: Raon1GlobalScaledLinear,
        prefix: String,
        dtype: DType,
        handledKeys: inout Set<String>
    ) -> [String: MLXArray] {
        markAllParameters(of: rgs, prefix: prefix, into: &handledKeys)
        let quant = BaseConfiguration.Quantization(groupSize: rgs.groupSize, bits: rgs.bits, mode: rgs.mode)
        let dense = dequantizeDirectGlobalScale(
            rgs.weight, scales: rgs.scales, biases: nil, globalScale: rgs.globalScale, quantization: quant, dtype: .float32)
        return weightBiasDict(prefix: prefix, weight: dense, bias: rgs.bias, dtype: dtype)
    }

    static func decodeRaonMultiLinear(
        _ rm: Raon1QuantizedMultiLinear,
        prefix: String,
        dtype: DType
    ) -> [String: MLXArray] {
        var w = dequantized(
            rm.weight, scales: rm.scales, biases: rm.biases,
            groupSize: rm.groupSize, bits: rm.bits, mode: rm.mode, dtype: .float32)
        if let gs = rm.globalScale {
            let h = w.dim(0)
            let factor = gs.asType(.float32) / Float(448 * 6)
            let shaped = (h > 0 && gs.size == h)
                ? factor.reshaped([h, 1, 1])
                : (gs.size == 1 ? factor.reshaped([]) : factor)
            w = w * shaped
        }
        return weightBiasDict(prefix: prefix, weight: w, bias: nil, dtype: dtype)
    }

    static func decodeGGUFLinear(_ gguf: GGUFLinear, prefix: String, dtype: DType) -> [String: MLXArray] {
        var w = GGUFKernels.dequantize(gguf.weight, type: gguf.type, columns: gguf.inputs, dtype: .float32)
        if let block = gguf.hadamardBlock, block > 1 {
            w = MACaQMath.rotateBlocks(w, blockSize: block)
        }
        if let pre = gguf.preScale {
            w = w * pre.asType(.float32).expandedDimensions(axis: 0)
        }
        if let order = gguf.inputOrder {
            let invOrder = argSort(order, axis: 0)
            w = w.take(invOrder, axis: -1)
        }
        var out: [String: MLXArray] = ["\(prefix)weight": w.asType(dtype)]
        if let b = gguf.bias { out["\(prefix)bias"] = b.asType(dtype) }
        eval(Array(out.values))
        return out
    }

    static func decodeGSQRCOSwitch(_ gsw: GSQRCOSwitchLinear, prefix: String, dtype: DType) -> [String: MLXArray] {
        let w = (try? gsw.dequantizedWeights(dtype: dtype))
            ?? MLXArray.zeros([gsw.spec.numExperts, gsw.spec.outputDims, gsw.spec.inputDims], dtype: dtype)
        var out: [String: MLXArray] = ["\(prefix)weight": w]
        if let b = gsw.expertBias { out["\(prefix)bias"] = b.asType(dtype) }
        eval(Array(out.values))
        return out
    }

    static func exportModelOptDense(
        from source: URL, to output: URL, dtype: DType, onStep: (@Sendable (String) -> Void)?
    ) async throws -> WeightConverter.Summary {
        let staging = output.deletingLastPathComponent().appending(component: ".\(output.lastPathComponent)-modelopt-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: staging) }
        let importer = try ModelOptImporter(source: source)
        let imported = try importer.run(output: staging, model: try await ModelOptImporter.skeleton(source: source))
        onStep?("ModelOpt \(importer.algorithm) import: \(imported.nvfp4) nvfp4, \(imported.fp8) fp8, \(imported.plain) plain tensors, \(imported.stackedExperts) expert groups")
        let summary = try WeightConverter(precision: .dense(dtype)).run(source: staging, output: output)
        onStep?("canonical decode wrote \(summary.outputTensors) tensor(s) in \(summary.shards) shard(s)")
        return summary
    }
}

extension UniversalSourceReader {
    static func detectFallbackWithoutConfig(
        at directory: URL,
        rootConfigURL: URL
    ) throws(BasaltError) -> DetectedSourceCheckpoint {
        if let magenta = detectMagentaUpstreamCheckpoint(at: directory) {
            return magenta
        }
        throw .modelConfigurationInvalid(path: rootConfigURL.path, reason: "missing or invalid config.json")
    }

    static func decodeNF4Switch(_ sw: NF4SwitchLinear, prefix: String, dtype: DType) -> [String: MLXArray]? {
        let p = Dictionary(uniqueKeysWithValues: sw.parameters().flattened())
        guard let codes = p["weight"] else { return nil }
        let experts = codes.dim(0)
        let pieces = (0 ..< experts).map { e in
            NF4Metal.dequantized(codes[e], scales: sw.scales[e], groupSize: sw.groupSize, dtype: dtype)
        }
        let stackedW = stacked(pieces, axis: 0)
        var out: [String: MLXArray] = ["\(prefix)weight": stackedW]
        if let b = p["bias"] { out["\(prefix)bias"] = b.asType(dtype) }
        eval(Array(out.values))
        return out
    }

    static func detectThetaOrMagentaOrDense(
        _ rootJSON: [String: Any],
        at directory: URL,
        bytes: Int64
    ) -> DetectedSourceCheckpoint {
        if let theta = detectThetaCheckpoint(rootJSON, at: directory, bytes: bytes) {
            return theta
        }
        if let magenta = detectMagentaConfigCheckpoint(rootJSON, at: directory, bytes: bytes) {
            return magenta
        }
        return DetectedSourceCheckpoint(format: detectDenseDType(rootJSON), effectiveBPW: 16.0, totalBytes: bytes, requiresCanonicalDecode: false)
    }

    static func detectThetaCheckpoint(
        _ rootJSON: [String: Any],
        at directory: URL,
        bytes: Int64
    ) -> DetectedSourceCheckpoint? {
        guard (rootJSON["model_type"] as? String)?.lowercased() == ThetaConfiguration.modelType else {
            return nil
        }
        let modelDir = ThetaLoader.resolveWeightDirectory(in: directory)
        if let modelCfgData = try? Data(contentsOf: modelDir.appending(component: "config.json")),
           let modelJSON = try? JSONSerialization.jsonObject(with: modelCfgData) as? [String: Any] {
            if let macaq = modelJSON["macaq_quantization"] as? [String: Any],
               let det = detectMACaQ(macaq, bytes: bytes) {
                return det
            }
            if let quant = (modelJSON["quantization"] as? [String: Any]) ?? (modelJSON["quantization_config"] as? [String: Any]) {
                return detectStandardQuant(quant, json: modelJSON, at: modelDir, bytes: bytes)
            }
        }
        return detectFirstShardDenseDType(shards: ThetaLoader.safetensorsFiles(in: modelDir), fallbackJSON: rootJSON, bytes: bytes)
    }

    static func detectUniversalBrainCheckpoint(
        _ rootJSON: [String: Any],
        at directory: URL,
        bytes: Int64
    ) -> DetectedSourceCheckpoint? {
        guard UniversalBrainBaseConfiguration.describes(rootJSON) else {
            return nil
        }
        return detectFirstShardDenseDType(shards: UniversalBrainBaseLoader.safetensorsFiles(in: directory), fallbackJSON: rootJSON, bytes: bytes)
    }

    static func detectMagentaUpstreamCheckpoint(at directory: URL) -> DetectedSourceCheckpoint? {
        guard MagentaRealtime3Configuration.isUpstreamCheckpointDirectory(directory) else { return nil }
        let bytes = directoryWeightBytes(directory)
        return DetectedSourceCheckpoint(format: "dense:f32", effectiveBPW: 32.0, totalBytes: bytes, requiresCanonicalDecode: true)
    }

    static func detectMagentaConfigCheckpoint(
        _ rootJSON: [String: Any],
        at directory: URL,
        bytes: Int64
    ) -> DetectedSourceCheckpoint? {
        guard let modelType = (rootJSON["model_type"] as? String)?.lowercased(),
              MagentaRealtime3Model.supportedModelTypes.contains(modelType) else {
            return nil
        }
        return detectFirstShardDenseDType(
            shards: MagentaRealtime3Loader.resolveWeightFiles(in: directory),
            fallbackJSON: rootJSON,
            bytes: bytes
        )
    }
}

extension UniversalSourceReader {
    private static func detectFirstShardDenseDType(
        shards: [URL],
        fallbackJSON: [String: Any],
        bytes: Int64
    ) -> DetectedSourceCheckpoint {
        if let firstShard = shards.first {
            let resolved = firstShard.resolvingSymlinksInPath()
            let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
            if case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size) {
                let dtypes = Set(header.tensors.values.map { $0.dtype.uppercased() })
                if dtypes.contains("F32") && !dtypes.contains("BF16") && !dtypes.contains("F16") {
                    return DetectedSourceCheckpoint(format: "dense:f32", effectiveBPW: 32.0, totalBytes: bytes, requiresCanonicalDecode: false)
                }
            }
        }
        return DetectedSourceCheckpoint(format: detectDenseDType(fallbackJSON), effectiveBPW: 16.0, totalBytes: bytes, requiresCanonicalDecode: false)
    }

    static func detectSAM3OrBodyYAMLCheckpoint(
        at directory: URL,
        bytes: Int64
    ) -> DetectedSourceCheckpoint? {
        guard SAM3Loader.isSAM3DBodyYAMLDirectory(directory),
              let cfg = try? SAM3Loader.loadSAM3DBodyConfiguration(from: directory) else {
            return nil
        }
        let dtype = (cfg.torchDType ?? "bfloat16").lowercased()
        let format = (dtype == "f16" || dtype == "fp16" || dtype == "float16") ? "dense:f16" : "dense:bf16"
        return DetectedSourceCheckpoint(format: format, effectiveBPW: 16.0, totalBytes: bytes, requiresCanonicalDecode: true)
    }

    static func detectSAM3OrBodyCheckpoint(
        _ json: [String: Any],
        at directory: URL,
        bytes: Int64
    ) -> DetectedSourceCheckpoint? {
        let modelType = (json["model_type"] as? String)?.lowercased() ?? ""
        let isSAM3 = SAM3Configuration.supportedModelTypes.map { $0.lowercased() }.contains(modelType)
        let isBody = SAM3DBodyConfiguration.supportedModelTypes.map { $0.lowercased() }.contains(modelType)
        guard isSAM3 || isBody else { return nil }
        let detCfg = json["detector_config"] as? [String: Any]
        let visCfg = (detCfg?["vision_config"] as? [String: Any]) ?? (json["vision_config"] as? [String: Any])
        let bbCfg = (visCfg?["backbone_config"] as? [String: Any]) ?? (json["backbone_config"] as? [String: Any])
        let rawDType = (json["torch_dtype"] as? String)
            ?? (json["dtype"] as? String)
            ?? (bbCfg?["torch_dtype"] as? String)
            ?? (bbCfg?["dtype"] as? String)
        if let rawDType {
            let lower = rawDType.lowercased()
            let fmt = (lower == "f16" || lower == "fp16" || (lower.contains("float16") && !lower.contains("bfloat"))) ? "dense:f16" : "dense:bf16"
            return DetectedSourceCheckpoint(format: fmt, effectiveBPW: 16.0, totalBytes: bytes, requiresCanonicalDecode: true)
        }
        let shards = SAM3Loader.safetensorsFiles(in: directory)
        if let firstShard = shards.first {
            let resolved = firstShard.resolvingSymlinksInPath()
            let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
            if case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size) {
                let dtypes = Set(header.tensors.values.map { $0.dtype.uppercased() })
                if dtypes.contains("F32") && !dtypes.contains("BF16") && !dtypes.contains("F16") {
                    return DetectedSourceCheckpoint(format: "dense:f32", effectiveBPW: 32.0, totalBytes: bytes, requiresCanonicalDecode: true)
                }
            }
        }
        return DetectedSourceCheckpoint(format: detectDenseDType(json), effectiveBPW: 16.0, totalBytes: bytes, requiresCanonicalDecode: true)
    }

    static func isSAM3OrBodyDirectory(_ directory: URL) -> Bool {
        if SAM3Loader.isSAM3DBodyYAMLDirectory(directory) { return true }
        let cfgURL = directory.appending(component: "config.json")
        guard let data = try? Data(contentsOf: cfgURL),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let modelType = (json["model_type"] as? String)?.lowercased() else {
            return false
        }
        return SAM3Configuration.supportedModelTypes.map { $0.lowercased() }.contains(modelType)
            || SAM3DBodyConfiguration.supportedModelTypes.map { $0.lowercased() }.contains(modelType)
    }

    static func synthesizeSAM3DBodyConfigJSON(from source: URL, dtype: DType) throws -> [String: Any] {
        var cfg = try SAM3Loader.loadSAM3DBodyConfiguration(from: source)
        cfg.torchDType = dtype == .float16 ? "float16" : "bfloat16"
        let encoded = try JSONEncoder().encode(cfg)
        guard let obj = try JSONSerialization.jsonObject(with: encoded) as? [String: Any] else {
            throw BasaltError.modelConfigurationInvalid(path: source.path, reason: "could not encode synthesized sam-3d-body config")
        }
        return obj
    }

    static func readConfigJSONObject(at directory: URL, dtype: DType) throws -> [String: Any] {
        let cfgURL = directory.appending(component: "config.json")
        if FileManager.default.fileExists(atPath: cfgURL.path) {
            let rawCfg = try Data(contentsOf: cfgURL)
            guard let parsed = (try JSONSerialization.jsonObject(with: rawCfg)) as? [String: Any] else {
                throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "invalid config.json")
            }
            return parsed
        }
        if SAM3Loader.isSAM3DBodyYAMLDirectory(directory) {
            return try synthesizeSAM3DBodyConfigJSON(from: directory, dtype: dtype)
        }
        if MagentaRealtime3Loader.isMagentaRealtime3Directory(directory) {
            let encoded = try JSONEncoder().encode(MagentaRealtime3Configuration())
            return (try? JSONSerialization.jsonObject(with: encoded)) as? [String: Any]
                ?? ["model_type": MagentaRealtime3Configuration.modelType]
        }
        throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "missing config.json")
    }

    static func readSourceConfigJSON(at directory: URL) throws(BasaltError) -> ([String: Any], DetectedSourceCheckpoint?) {
        let rootCfg = directory.appending(component: "config.json")
        let transCfg = directory.appending(path: "transformer/config.json")
        let cfgURL = FileManager.default.fileExists(atPath: rootCfg.path) ? rootCfg : transCfg
        let bytes = directoryWeightBytes(directory)
        if !FileManager.default.fileExists(atPath: cfgURL.path) {
            let layout = LTX25ComponentLayout.discover(in: directory)
            if layout.isLTX25Layout {
                let isNVFP4 = layout.transformerFiles.contains { $0.lastPathComponent.lowercased().contains("nvfp4") }
                let isInt8 = layout.transformerFiles.contains { $0.lastPathComponent.lowercased().contains("int8") }
                let fmt = isNVFP4 ? "nvfp4" : (isInt8 ? "int8" : "dense:bf16")
                let bpw = isNVFP4 ? 4.5 : (isInt8 ? 8.0 : 16.0)
                return ([:], DetectedSourceCheckpoint(format: fmt, effectiveBPW: bpw, totalBytes: bytes, requiresCanonicalDecode: isNVFP4 || isInt8))
            }
            if let yamlDet = detectSAM3OrBodyYAMLCheckpoint(at: directory, bytes: bytes) {
                return ([:], yamlDet)
            }
            if let magentaDet = detectMagentaUpstreamCheckpoint(at: directory) {
                return ([:], magentaDet)
            }
        }
        guard let cfgData = try? Data(contentsOf: cfgURL),
              let json = (try? JSONSerialization.jsonObject(with: cfgData)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: rootCfg.path, reason: "missing or invalid config.json")
        }
        return (json, nil)
    }
}
