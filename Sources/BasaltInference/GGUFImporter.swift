import BasaltCore
import Foundation
import MLX

package struct GGUFImporter: Sendable {
    package enum Grid: String, Sendable, CaseIterable {
        case native, affine
    }

    package struct Summary: Sendable, Equatable {
        package var tensors = 0
        package var bytes = 0
        package var bits: [Int: Int] = [:]
        package var types: [String: Int] = [:]
        package var skipped: [String] = []
    }

    package let file: GGUFFile
    package let layout: any GGUFTensorLayout
    package let grid: Grid
    package let groupSize: Int
    package let minimumBits: Int

    package init(file: GGUFFile, layout: any GGUFTensorLayout, grid: Grid = .native, groupSize: Int = 64, minimumBits: Int = 2) {
        (self.file, self.layout, self.grid, self.groupSize, self.minimumBits) = (file, layout, grid, groupSize, minimumBits)
    }

    package static func layout(template: URL) throws -> any GGUFTensorLayout {
        let data = try Data(contentsOf: template.appending(component: "config.json"))
        let config = try JSONSerialization.jsonObject(with: data) as? [String: Any] ?? [:]
        let text = config["text_config"] as? [String: Any] ?? config
        let modelType = (text["model_type"] as? String ?? config["model_type"] as? String)?.lowercased()
        let prefix = config["text_config"] == nil ? "model." : "language_model.model."
        if let specialized = specializedLayout(modelType: modelType, prefix: prefix) {
            return specialized
        }
        return try linearAttentionLayout(modelType: modelType, text: text, prefix: prefix, path: template.path)
    }

    private static func specializedLayout(modelType: String?, prefix: String) -> (any GGUFTensorLayout)? {
        if modelType == FlintModel.modelType { return GGUFFlintLayout(prefix: prefix) }
        if modelType == RicursiveModel.modelType || modelType == RicursiveModel.aliasModelType {
            return GGUFRicursiveLayout(prefix: prefix)
        }
        if modelType == MuseGlimmerTextModel.multimodalModelType
            || modelType == MuseGlimmerTextModel.modelType
            || modelType == "muse-glimmer" {
            return GGUFMuseGlimmerLayout(prefix: "model.")
        }
        return nil
    }

    private static func linearAttentionLayout(
        modelType: String?, text: [String: Any], prefix: String, path: String
    ) throws -> any GGUFTensorLayout {
        guard let keys = text["linear_num_key_heads"] as? Int, let values = text["linear_num_value_heads"] as? Int,
              let keyDim = text["linear_key_head_dim"] as? Int, let valueDim = text["linear_value_head_dim"] as? Int else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "the template is not a supported qwen3_5, qwen3_next or flint checkpoint")
        }
        guard keys > 0, values > 0, keyDim > 0, valueDim > 0, values % keys == 0 else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "linear attention heads must be positive and value heads a multiple of key heads (\(keys) key, \(values) value)")
        }
        if let modelType, GGUFQwen4ExpLayout.ggufArchitectures.contains(modelType) {
            let interval = (text["full_attention_interval"] as? Int) ?? 4
            guard interval > 0 else {
                throw BasaltError.modelConfigurationInvalid(path: path, reason: "full_attention_interval must be positive (\(interval))")
            }
            let firstPLE = (text["ple_layer_ids"] as? [Int])?.first.map { max(0, $0 - 1) }
                ?? (text["ple_layer_idx"] as? Int).map { max(0, $0) }
                ?? 0
            return GGUFQwen4ExpLayout(
                keyHeads: keys, valueHeads: values, keyHeadDim: keyDim, valueHeadDim: valueDim,
                fullAttentionInterval: interval, prefix: "model."
            )
            .withHiddenLayers(text["num_hidden_layers"] as? Int)
            .withHyperConnection(count: (text["hc_count"] as? Int) ?? 4, lowrank: (text["hc_lowrank"] as? Int) ?? 256)
            .withFirstPLELayer(firstPLE)
        }
        if modelType == GGUFQwen3NextLayout.modelType {
            let interval = (text["full_attention_interval"] as? Int) ?? 4
            guard interval > 0 else {
                throw BasaltError.modelConfigurationInvalid(path: path, reason: "full_attention_interval must be positive (\(interval))")
            }
            return GGUFQwen3NextLayout(
                keyHeads: keys, valueHeads: values, keyHeadDim: keyDim, valueHeadDim: valueDim,
                fullAttentionInterval: interval, prefix: prefix).withHiddenLayers(text["num_hidden_layers"] as? Int)
        }
        return GGUFQwen35Layout(keyHeads: keys, valueHeads: values, keyHeadDim: keyDim, valueHeadDim: valueDim, prefix: prefix)
    }

    struct LayerQuant: Hashable, Sendable {
        let bits: Int
        let groupSize: Int
    }

    struct ImportedTensorResult {
        let arrays: [String: MLXArray]
        let native: (base: String, entry: GGUFNativeLoader.Entry)?
        let layerQuant: (base: String, quant: LayerQuant)?
    }

    package func run(output: URL, template: URL) throws -> Summary {
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: false)
        var writer = ShardWriter(directory: output, maxBytes: 4 << 30, metadata: ["format": "mlx"])
        var (summary, layers, natives) = (Summary(), [String: LayerQuant](), [String: GGUFNativeLoader.Entry]())
        let macaqBlock = Self.macaqHadamardBlock(in: file)
        for tensor in file.tensors {
            if tensor.name.hasSuffix(".pre_scale"),
               file.tensor(String(tensor.name.dropLast(".pre_scale".count)) + ".weight") != nil {
                continue
            }
            if isConsumedQwen3NextCompanion(tensor.name) || isConsumedQwen4ExpCompanion(tensor.name) {
                continue
            }
            guard let plan = layout.plan(tensor) else {
                summary.skipped.append(tensor.name)
                continue
            }
            let results = try importQwen4ExpFused(tensor, plan: plan, macaqBlock: macaqBlock, summary: &summary)
                ?? [try importQwen3NextSplit(tensor, plan: plan, macaqBlock: macaqBlock, summary: &summary)
                    ?? importTensorArrays(tensor, plan: plan, macaqBlock: macaqBlock, summary: &summary)]
            for result in results {
                if let lq = result.layerQuant { layers[lq.base] = lq.quant }
                if let nat = result.native { natives[nat.base] = nat.entry }
                summary.tensors += 1
                summary.bytes += result.arrays.values.reduce(0) { $0 + $1.nbytes }
                try writer.add(result.arrays)
            }
        }
        _ = try writer.finish()
        try writeConfig(template: template, output: output, layers: layers, natives: natives)
        return summary
    }

    private func importTensorArrays(
        _ tensor: GGUFTensor, plan: GGUFTensorPlan, macaqBlock: Int?, summary: inout Summary
    ) throws -> ImportedTensorResult {
        let base = plan.target.hasSuffix(".weight") ? String(plan.target.dropLast(".weight".count)) : plan.target
        let preTensor = tensor.name.hasSuffix(".weight")
            ? file.tensor(String(tensor.name.dropLast(".weight".count)) + ".pre_scale")
            : nil
        let canNativePack = tensor.dims.count == 2
            || (tensor.dims.count == 3 && preTensor == nil && IQMetalKernels.supports(tensor.type))
        if canDirectRepackQ4_0(tensor, plan, preScale: preTensor) {
            let arrays = try repackQ4_0(tensor, plan, base: base)
            summary.bits[GGUFQ4Repacker.bits, default: 0] += 1
            return ImportedTensorResult(
                arrays: arrays, native: nil,
                layerQuant: (base, LayerQuant(bits: GGUFQ4Repacker.bits, groupSize: GGUFQ4Repacker.groupSize)))
        }
        if grid == .native, plan.bits != nil, canNativePack, tensor.type.block.elements > 1 {
            var built = packed(tensor, plan, base: base)
            if let preTensor {
                built[base + ".pre_scale"] = MLXArray(file.floats(preTensor), [preTensor.count])
            }
            let entry = makeNativePackEntry(tensor: tensor, built: built, base: base, hasPreScale: preTensor != nil, macaqBlock: macaqBlock)
            summary.types[tensor.type.name, default: 0] += 1
            return ImportedTensorResult(arrays: built, native: (base, entry), layerQuant: nil)
        }
        let bits = resolvedQuantBits(for: tensor, plan: plan)
        let effectiveGroup = resolvedAffineGroupSize(forColumns: tensor.dims.first ?? 0)
        let effectiveBits = effectiveGroup != nil ? bits : nil
        let arrays = convert(tensor, plan, bits: effectiveBits, preScale: preTensor, macaqBlock: macaqBlock)
        var layerQuant: (base: String, quant: LayerQuant)?
        if let effectiveBits, let effectiveGroup {
            layerQuant = (base, LayerQuant(bits: effectiveBits, groupSize: effectiveGroup))
            summary.bits[effectiveBits, default: 0] += 1
        }
        return ImportedTensorResult(arrays: arrays, native: nil, layerQuant: layerQuant)
    }

    static func macaqHadamardBlock(in file: GGUFFile) -> Int? {
        let raw: Int? = switch file.metadata["macaq.hadamard_block"] {
        case .uint(let v): Int(exactly: v)
        case .int(let v): Int(exactly: v)
        default: nil
        }
        guard let b = raw, b > 1, b <= 2048, (b & (b - 1)) == 0 else { return nil }
        return b
    }

    func packed(_ tensor: GGUFTensor, _ plan: GGUFTensorPlan, base: String) -> [String: MLXArray] {
        let shape = tensor.dims.count == 3
            ? [tensor.dims[2], tensor.dims[1], (tensor.rowLength / tensor.type.block.elements) * tensor.type.block.bytes]
            : [tensor.count / tensor.rowLength, tensor.byteCount / (tensor.count / tensor.rowLength)]
        let rows = tensor.count / tensor.rowLength
        var weight = MLXArray([UInt8](file.payload(tensor)), shape)
        var arrays: [String: MLXArray] = [:]
        switch plan.transform {
        case .vHeadRows(let from): weight = Self.regroupRows(weight, from: from, order: layout.tiledToGrouped(rows == layout.valueHeads ? 1 : layout.valueHeadDim))
        case .vHeadColumns: arrays[base + ".input_order"] = MLXArray(Self.inverse(layout.tiledToGrouped(layout.valueHeadDim)).map(Int32.init))
        case .none, .subtractOne, .logOfNegated, .convChannels: break
        }
        arrays[plan.target] = weight
        return arrays
    }
}

extension GGUFImporter {
    func convert(
        _ tensor: GGUFTensor,
        _ plan: GGUFTensorPlan,
        bits: Int?,
        dense: DType = .bfloat16,
        preScale: GGUFTensor? = nil,
        macaqBlock: Int? = nil
    ) -> [String: MLXArray] {
        let rows = tensor.count / tensor.rowLength
        let targetShape = tensor.dims.count == 1 ? [tensor.count] : Array(tensor.dims.reversed())
        var weight = untransformMACaQ(
            MLXArray(file.floats(tensor), targetShape),
            tensor: tensor, preScale: preScale, macaqBlock: macaqBlock)
        weight = applyTransform(weight, plan: plan, tensor: tensor, rows: rows)
        let targetDense: DType = plan.target.hasSuffix(".softmax_offset")
            || plan.target.hasSuffix(".expert_bias")
            || plan.target.hasSuffix(".value_res_lambda") ? .float32 : dense
        guard let bits, let effectiveGroup = resolvedAffineGroupSize(forColumns: weight.dim(-1)) else {
            return [plan.target: weight.asType(targetDense)]
        }
        let (wq, scales, biases) = quantized(weight.asType(.bfloat16), groupSize: effectiveGroup, bits: bits)
        let base = String(plan.target.dropLast(".weight".count))
        var arrays = [plan.target: wq, base + ".scales": scales]
        if let biases { arrays[base + ".biases"] = biases }
        return arrays
    }

    func untransformMACaQ(
        _ weight: MLXArray, tensor: GGUFTensor, preScale: GGUFTensor?, macaqBlock: Int?
    ) -> MLXArray {
        guard let preScale else { return weight }
        let width = tensor.rowLength
        let pArr: MLXArray
        if tensor.dims.count == 2, preScale.count == width {
            pArr = MLXArray(file.floats(preScale), [1, width])
        } else if tensor.dims.count == 3, preScale.count == tensor.dims[2] * width {
            pArr = MLXArray(file.floats(preScale), [tensor.dims[2], 1, width])
        } else if tensor.dims.count == 3, preScale.count == width {
            pArr = MLXArray(file.floats(preScale), [1, 1, width])
        } else {
            return weight
        }
        var out = weight
        if let b = macaqBlock, b > 1, width.isMultiple(of: b) {
            out = MACaQMath.rotateBlocks(out, blockSize: b)
        }
        return out * pArr
    }

    func resolvedAffineGroupSize(forColumns columns: Int) -> Int? {
        guard columns > 0 else { return nil }
        if columns.isMultiple(of: groupSize) { return groupSize }
        return [64, 32].first { columns.isMultiple(of: $0) }
    }

    private func applyTransform(_ weight: MLXArray, plan: GGUFTensorPlan, tensor: GGUFTensor, rows: Int) -> MLXArray {
        switch plan.transform {
        case .none:
            if weight.ndim == 1, plan.target.hasSuffix(".mlp.shared_expert_gate.weight") {
                return weight.expandedDimensions(axis: 0)
            }
            return weight
        case .subtractOne:
            return weight - 1
        case .logOfNegated:
            return Self.regroupRows(log(-weight), from: 0, order: layout.tiledToGrouped(1))
        case .vHeadRows(let from):
            let order = layout.tiledToGrouped(tensor.dims.count == 1 || rows == layout.valueHeads ? 1 : layout.valueHeadDim)
            return Self.regroupRows(weight, from: from, order: order)
        case .vHeadColumns:
            return weight.take(MLXArray(layout.tiledToGrouped(layout.valueHeadDim).map(Int32.init)), axis: 1)
        case .convChannels(let from):
            let squeezed = Self.squeezeConvWeight(weight)
            let order = layout.tiledToGrouped(layout.valueHeadDim)
            let regrouped = (from == 0 && squeezed.dim(0) != order.count)
                ? squeezed
                : Self.regroupRows(squeezed, from: from, order: order)
            return regrouped.expandedDimensions(axis: -1)
        }
    }

    static func regroupRows(_ weight: MLXArray, from: Int, order: [Int]) -> MLXArray {
        let head = weight[..<from]
        let tail = weight[from...].take(MLXArray(order.map(Int32.init)), axis: 0)
        return from == 0 ? tail : concatenated([head, tail], axis: 0)
    }

    static func inverse(_ order: [Int]) -> [Int] {
        var inverse = [Int](repeating: 0, count: order.count)
        for (index, value) in order.enumerated() { inverse[value] = index }
        return inverse
    }

    private func resolvedQuantBits(for tensor: GGUFTensor, plan: GGUFTensorPlan) -> Int? {
        if grid == .native && (tensor.dims.count != 3 || tensor.type.block.elements == 1) {
            return nil
        }
        return plan.bits.map { max($0, minimumBits) }
    }

    private func makeNativePackEntry(
        tensor: GGUFTensor, built: [String: MLXArray], base: String, hasPreScale: Bool, macaqBlock: Int?
    ) -> GGUFNativeLoader.Entry {
        GGUFNativeLoader.Entry(
            type: tensor.type.name,
            inputOrder: built[base + ".input_order"] == nil ? nil : true,
            hadamardBlock: hasPreScale ? macaqBlock : nil,
            preScale: hasPreScale ? true : nil)
    }
}

extension GGUFImporter {
    func writeConfig(template: URL, output: URL, layers: [String: LayerQuant], natives: [String: GGUFNativeLoader.Entry]) throws {
        var config = try JSONSerialization.jsonObject(with: Data(contentsOf: template.appending(component: "config.json"))) as? [String: Any] ?? [:]
        flattenLayoutTemplate(&config)
        (config["quantization"], config["quantization_config"]) = (nil, nil)
        if !layers.isEmpty {
            let common = Dictionary(layers.values.map { ($0, 1) }, uniquingKeysWith: +).max { $0.value < $1.value }?.key
                ?? LayerQuant(bits: 4, groupSize: groupSize)
            var block: [String: Any] = ["bits": common.bits, "group_size": common.groupSize, "mode": "affine"]
            for (layer, quant) in layers where quant != common {
                block[layer] = ["bits": quant.bits, "group_size": quant.groupSize, "mode": "affine"]
            }
            (config["quantization"], config["quantization_config"]) = (block, block)
        }
        if !natives.isEmpty {
            config["gguf_quantization"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(natives))
        }
        try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted, .sortedKeys]).write(to: output.appending(component: "config.json"))
        for name in try FileManager.default.contentsOfDirectory(atPath: template.path) where !name.hasPrefix(".") {
            let lowered = name.lowercased()
            guard lowered != "config.json", !lowered.hasSuffix(".safetensors"), !lowered.hasSuffix(".safetensors.index.json"), lowered != "readme.md" else { continue }
            try FileManager.default.copyItem(at: template.appending(component: name).resolvingSymlinksInPath(), to: output.appending(component: name))
        }
    }

    private func flattenLayoutTemplate(_ config: inout [String: Any]) {
        if layout is GGUFMuseGlimmerLayout {
            if let textConfig = config["text_config"] as? [String: Any] {
                for (key, value) in textConfig where config[key] == nil { config[key] = value }
                config["text_config"] = nil
            }
            config["vision_config"] = nil
            config["model_type"] = MuseGlimmerTextModel.modelType
            return
        }
        guard layout is GGUFQwen4ExpLayout else { return }
        let hadWrapper = config["text_config"] != nil || config["vision_config"] != nil
        if let textConfig = config["text_config"] as? [String: Any] {
            for (key, value) in textConfig where config[key] == nil { config[key] = value }
            if let textType = textConfig["model_type"] as? String { config["model_type"] = textType }
            config["text_config"] = nil
        }
        if (config["model_type"] as? String) == Qwen4ExpModel.moeModelType {
            config["model_type"] = Qwen4ExpModel.moeTextModelType
        }
        config["vision_config"] = nil
        if hadWrapper { config["language_model_only"] = true }
    }

    static func squeezeConvWeight(_ weight: MLXArray) -> MLXArray {
        guard weight.ndim == 3 else { return weight }
        if weight.dim(1) == 1 { return weight.squeezed(axis: 1) }
        if weight.dim(2) == 1 { return weight.squeezed(axis: 2) }
        return weight
    }

    func canDirectRepackQ4_0(_ tensor: GGUFTensor, _ plan: GGUFTensorPlan, preScale: GGUFTensor?) -> Bool {
        guard tensor.type == .q4_0, tensor.dims.count == 2 || tensor.dims.count == 3, preScale == nil, plan.bits == GGUFQ4Repacker.bits,
              grid == .native || minimumBits <= GGUFQ4Repacker.bits,
              tensor.rowLength.isMultiple(of: GGUFQ4Repacker.groupSize) else {
            return false
        }
        return switch plan.transform {
        case .none: true
        case .vHeadRows: tensor.dims.count == 2
        case .vHeadColumns: tensor.dims.count == 2 && layout.valueHeadDim > 0 && layout.valueHeadDim.isMultiple(of: GGUFQ4Repacker.groupSize)
        case .subtractOne, .logOfNegated, .convChannels: false
        }
    }

    func repackQ4_0(_ tensor: GGUFTensor, _ plan: GGUFTensorPlan, base: String, scaleDType: DType = .float16) throws -> [String: MLXArray] {
        let cols = tensor.rowLength
        let rows = tensor.count / cols
        let raw = file.payload(tensor)
        let repacked = try GGUFQ4Repacker.repack(raw, rows: rows, columns: cols)
        let leading = Array(tensor.dims.dropFirst().reversed())
        var w = MLXArray(repacked.weights, leading + [cols / 8])
        var s = MLXArray(repacked.scales, leading + [cols / GGUFQ4Repacker.groupSize])
        var b = MLXArray(repacked.biases, leading + [cols / GGUFQ4Repacker.groupSize])
        if scaleDType != .float16 {
            s = s.asType(scaleDType)
            b = b.asType(scaleDType)
        }
        switch plan.transform {
        case .vHeadRows(let from):
            let order = layout.tiledToGrouped(rows == layout.valueHeads ? 1 : layout.valueHeadDim)
            w = Self.regroupRows(w, from: from, order: order)
            s = Self.regroupRows(s, from: from, order: order)
            b = Self.regroupRows(b, from: from, order: order)
        case .vHeadColumns:
            let wOrder = MLXArray(layout.tiledToGrouped(layout.valueHeadDim / 8).map(Int32.init))
            let gOrder = MLXArray(layout.tiledToGrouped(layout.valueHeadDim / GGUFQ4Repacker.groupSize).map(Int32.init))
            w = w.take(wOrder, axis: 1)
            s = s.take(gOrder, axis: 1)
            b = b.take(gOrder, axis: 1)
        case .none, .subtractOne, .logOfNegated, .convChannels:
            break
        }
        return [plan.target: w, base + ".scales": s, base + ".biases": b]
    }
}
