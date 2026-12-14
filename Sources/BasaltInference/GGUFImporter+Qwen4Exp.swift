import BasaltCore
import Foundation
import MLX

extension GGUFImporter {
    func isConsumedQwen4ExpCompanion(_ name: String) -> Bool {
        guard layout is GGUFQwen4ExpLayout,
              let (block, suffix) = Qwen4ExpFusedHelper.parseBlock(name) else {
            return false
        }
        if suffix == "indexer.k_proj.weight" {
            return file.tensor("blk.\(block).indexer.qk_proj.weight") == nil
                && file.tensor("blk.\(block).indexer.q_proj.weight") != nil
        }
        return false
    }

    func importQwen4ExpFused(
        _ tensor: GGUFTensor,
        plan: GGUFTensorPlan,
        macaqBlock: Int?,
        summary: inout Summary
    ) throws -> [ImportedTensorResult]? {
        guard let q4 = layout as? GGUFQwen4ExpLayout,
              let (block, suffix) = Qwen4ExpFusedHelper.parseBlock(tensor.name) else {
            return nil
        }
        let blockPrefix = "\(q4.prefix)layers.\(block)."
        if let spec = Qwen4ExpFusedHelper.splitSpec(suffix: suffix, tensor: tensor, q4: q4, blockPrefix: blockPrefix) {
            return try splitQwen4ExpRows(tensor, plan: plan, spec: spec, macaqBlock: macaqBlock, summary: &summary)
        }
        if suffix == "indexer.q_proj.weight",
           file.tensor("blk.\(block).indexer.qk_proj.weight") == nil,
           let kTensor = file.tensor("blk.\(block).indexer.k_proj.weight") {
            return [try mergeIndexerQK(qTensor: tensor, kTensor: kTensor, plan: plan, target: blockPrefix + "self_attn.indexer.index_qk_proj.weight", macaqBlock: macaqBlock, summary: &summary)]
        }
        return nil
    }
}

private enum Qwen4ExpFusedHelper {
    struct RowSplitSpec {
        let firstRows: Int
        let secondRows: Int
        let firstTarget: String
        let secondTarget: String
    }

    static func splitSpec(
        suffix: String,
        tensor: GGUFTensor,
        q4: GGUFQwen4ExpLayout,
        blockPrefix: String
    ) -> RowSplitSpec? {
        switch suffix {
        case "attn_qkv_gate.weight":
            return RowSplitSpec(
                firstRows: q4.convDim,
                secondRows: q4.valueChannels,
                firstTarget: blockPrefix + "linear_attn.in_proj_qkv.weight",
                secondTarget: blockPrefix + "linear_attn.in_proj_z.weight"
            )
        case "ssm_beta_alpha.weight":
            return RowSplitSpec(
                firstRows: q4.valueHeads,
                secondRows: q4.valueHeads,
                firstTarget: blockPrefix + "linear_attn.in_proj_b.weight",
                secondTarget: blockPrefix + "linear_attn.in_proj_a.weight"
            )
        case "hc_attn_down_inject.weight", "hc_ffn_down_inject.weight":
            let hcKind = suffix == "hc_attn_down_inject.weight" ? "attn_hyper_connection" : "mlp_hyper_connection"
            let rows = tensor.dims.count == 2 ? tensor.count / max(1, tensor.rowLength) : 0
            return RowSplitSpec(
                firstRows: rows - q4.hcCount,
                secondRows: q4.hcCount,
                firstTarget: blockPrefix + "\(hcKind).input_mix_weight_down.weight",
                secondTarget: blockPrefix + "\(hcKind).block_inject_weight.weight"
            )
        default:
            return nil
        }
    }

    static func stem(_ target: String) -> String {
        target.hasSuffix(".weight") ? String(target.dropLast(".weight".count)) : target
    }

    static func parseBlock(_ name: String) -> (block: Int, suffix: String)? {
        let parts = name.split(separator: ".", maxSplits: 2)
        guard parts.count == 3, parts[0] == "blk", let block = Int(parts[1]), block >= 0 else {
            return nil
        }
        return (block, String(parts[2]))
    }
}

private extension GGUFImporter {
    func splitQwen4ExpRows(
        _ tensor: GGUFTensor,
        plan: GGUFTensorPlan,
        spec: Qwen4ExpFusedHelper.RowSplitSpec,
        macaqBlock: Int?,
        summary: inout Summary
    ) throws -> [ImportedTensorResult] {
        let cols = tensor.rowLength
        let rows = cols > 0 ? tensor.count / cols : 0
        guard tensor.dims.count == 2, spec.firstRows > 0, spec.secondRows > 0, rows == spec.firstRows + spec.secondRows else {
            throw BasaltError.modelConfigurationInvalid(
                path: file.url.path,
                reason: "qwen4_exp fused tensor \(tensor.name) shape \(tensor.dims) does not match \(spec.firstRows)+\(spec.secondRows) rows"
            )
        }
        let preTensor = tensor.name.hasSuffix(".weight")
            ? file.tensor(String(tensor.name.dropLast(".weight".count)) + ".pre_scale")
            : nil
        if grid == .native, preTensor == nil, tensor.type.block.elements > 1,
           GGUFTensorPlan.bits(for: tensor.type, rank: 2) != nil {
            let packedAll = packed(tensor, plan, base: "")[plan.target]!
            let entry = GGUFNativeLoader.Entry(type: tensor.type.name)
            summary.types[tensor.type.name, default: 0] += 2
            return [
                ImportedTensorResult(arrays: [spec.firstTarget: packedAll[0 ..< spec.firstRows]], native: (Qwen4ExpFusedHelper.stem(spec.firstTarget), entry), layerQuant: nil),
                ImportedTensorResult(arrays: [spec.secondTarget: packedAll[spec.firstRows...]], native: (Qwen4ExpFusedHelper.stem(spec.secondTarget), entry), layerQuant: nil),
            ]
        }
        let full = denseMatrix(tensor, macaqBlock: macaqBlock)
        let rawBits = GGUFTensorPlan.bits(for: tensor.type, rank: 2)
        return [
            encodeQwen4ExpMatrix(full[0 ..< spec.firstRows], target: spec.firstTarget, rawBits: rawBits, summary: &summary),
            encodeQwen4ExpMatrix(full[spec.firstRows...], target: spec.secondTarget, rawBits: rawBits, summary: &summary),
        ]
    }

    func mergeIndexerQK(
        qTensor: GGUFTensor,
        kTensor: GGUFTensor,
        plan: GGUFTensorPlan,
        target: String,
        macaqBlock: Int?,
        summary: inout Summary
    ) throws -> ImportedTensorResult {
        guard qTensor.dims.count == 2, kTensor.dims.count == 2, qTensor.rowLength == kTensor.rowLength else {
            throw BasaltError.modelConfigurationInvalid(
                path: file.url.path,
                reason: "qwen4_exp indexer q_proj \(qTensor.dims) and k_proj \(kTensor.dims) must be 2D with matching input dims"
            )
        }
        let base = Qwen4ExpFusedHelper.stem(target)
        if grid == .native, qTensor.type == kTensor.type, qTensor.type.block.elements > 1,
           GGUFTensorPlan.bits(for: qTensor.type, rank: 2) != nil {
            let qArr = packed(qTensor, plan, base: base)[plan.target]!
            let kArr = packed(kTensor, plan, base: base)[plan.target]!
            summary.types[qTensor.type.name, default: 0] += 1
            return ImportedTensorResult(
                arrays: [target: concatenated([qArr, kArr], axis: 0)],
                native: (base, GGUFNativeLoader.Entry(type: qTensor.type.name)),
                layerQuant: nil
            )
        }
        let merged = concatenated([denseMatrix(qTensor, macaqBlock: macaqBlock), denseMatrix(kTensor, macaqBlock: macaqBlock)], axis: 0)
        let qBits = GGUFTensorPlan.bits(for: qTensor.type, rank: 2)
        let kBits = GGUFTensorPlan.bits(for: kTensor.type, rank: 2)
        let rawBits: Int? = if let qBits, let kBits { max(qBits, kBits) } else { qBits ?? kBits }
        return encodeQwen4ExpMatrix(merged, target: target, rawBits: rawBits, summary: &summary)
    }

    func encodeQwen4ExpMatrix(
        _ weight: MLXArray,
        target: String,
        rawBits: Int?,
        summary: inout Summary
    ) -> ImportedTensorResult {
        let base = Qwen4ExpFusedHelper.stem(target)
        let bits = grid == .native ? nil : rawBits.map { max($0, minimumBits) }
        guard let bits, let effectiveGroup = resolvedAffineGroupSize(forColumns: weight.dim(-1)) else {
            return ImportedTensorResult(arrays: [target: weight.asType(.bfloat16)], native: nil, layerQuant: nil)
        }
        let (wq, scales, biases) = quantized(weight.asType(.bfloat16), groupSize: effectiveGroup, bits: bits)
        var arrays = [target: wq, base + ".scales": scales]
        if let biases { arrays[base + ".biases"] = biases }
        summary.bits[bits, default: 0] += 1
        return ImportedTensorResult(
            arrays: arrays, native: nil, layerQuant: (base, LayerQuant(bits: bits, groupSize: effectiveGroup)))
    }
}
