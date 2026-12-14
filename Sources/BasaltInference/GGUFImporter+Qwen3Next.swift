import BasaltCore
import Foundation
import MLX

extension GGUFImporter {
    func isConsumedQwen3NextCompanion(_ name: String) -> Bool {
        guard layout is GGUFQwen3NextLayout, let (block, suffix) = Self.parseQwen3NextBlock(name) else {
            return false
        }
        if suffix == "attn_gate.weight" {
            return file.tensor("blk.\(block).ssm_in.weight") == nil
                && file.tensor("blk.\(block).attn_qkv.weight") != nil
        }
        if suffix == "ssm_alpha.weight" {
            return file.tensor("blk.\(block).ssm_ba.weight") == nil
                && file.tensor("blk.\(block).ssm_beta.weight") != nil
        }
        return false
    }

    func importQwen3NextSplit(
        _ tensor: GGUFTensor,
        plan: GGUFTensorPlan,
        macaqBlock: Int?,
        summary: inout Summary
    ) throws -> ImportedTensorResult? {
        guard let qwen3 = layout as? GGUFQwen3NextLayout,
              let (block, suffix) = Self.parseQwen3NextBlock(tensor.name)
        else {
            return nil
        }
        if suffix == "attn_qkv.weight",
           file.tensor("blk.\(block).ssm_in.weight") == nil,
           let gateTensor = file.tensor("blk.\(block).attn_gate.weight") {
            let fused = try fuseQwen3NextQKVZ(
                qkvTensor: tensor, gateTensor: gateTensor, layout: qwen3, macaqBlock: macaqBlock)
            let target = "\(qwen3.prefix)layers.\(block).linear_attn.in_proj_qkvz.weight"
            let rawBits = plan.bits ?? GGUFTensorPlan.bits(for: gateTensor.type, rank: 2)
            return encodeFusedMatrix(fused, target: target, rawBits: rawBits, summary: &summary)
        }
        if suffix == "ssm_beta.weight",
           file.tensor("blk.\(block).ssm_ba.weight") == nil,
           let alphaTensor = file.tensor("blk.\(block).ssm_alpha.weight") {
            let fused = try fuseQwen3NextBA(
                betaTensor: tensor, alphaTensor: alphaTensor, layout: qwen3, macaqBlock: macaqBlock)
            let target = "\(qwen3.prefix)layers.\(block).linear_attn.in_proj_ba.weight"
            let rawBits = plan.bits ?? GGUFTensorPlan.bits(for: alphaTensor.type, rank: 2)
            return encodeFusedMatrix(fused, target: target, rawBits: rawBits, summary: &summary)
        }
        return nil
    }

    private func fuseQwen3NextQKVZ(
        qkvTensor: GGUFTensor,
        gateTensor: GGUFTensor,
        layout: GGUFQwen3NextLayout,
        macaqBlock: Int?
    ) throws -> MLXArray {
        let qkv = denseMatrix(qkvTensor, macaqBlock: macaqBlock)
        let gate = denseMatrix(gateTensor, macaqBlock: macaqBlock)
        let nk = layout.keyHeads
        let dn = layout.keyHeadDim
        let nv = layout.valueHeads
        let dv = layout.valueHeadDim
        guard qkv.ndim == 2, gate.ndim == 2, qkv.dim(1) == gate.dim(1),
              nk > 0, nv >= nk, nv.isMultiple(of: nk)
        else {
            throw BasaltError.modelConfigurationInvalid(
                path: file.url.path,
                reason: "invalid qwen3_next attn_qkv/attn_gate dimensions for \(qkvTensor.name)")
        }
        let hidden = qkv.dim(1)
        let vPerK = nv / nk
        let qkDim = nk * dn
        let vDim = nv * dv
        guard qkv.dim(0) == 2 * qkDim + vDim, gate.dim(0) == vDim else {
            throw BasaltError.modelConfigurationInvalid(
                path: file.url.path,
                reason: "qwen3_next attn_qkv/attn_gate rows mismatch expected \(2 * qkDim + vDim) and \(vDim)")
        }
        let q = qkv[0 ..< qkDim].reshaped(nk, dn, hidden)
        let k = qkv[qkDim ..< (2 * qkDim)].reshaped(nk, dn, hidden)
        let v = qkv[(2 * qkDim)...].reshaped(nk, vPerK * dv, hidden)
        let z = gate.reshaped(nk, vPerK * dv, hidden)
        return concatenated([q, k, v, z], axis: 1).reshaped(2 * qkDim + 2 * vDim, hidden)
    }

    private func fuseQwen3NextBA(
        betaTensor: GGUFTensor,
        alphaTensor: GGUFTensor,
        layout: GGUFQwen3NextLayout,
        macaqBlock: Int?
    ) throws -> MLXArray {
        let beta = denseMatrix(betaTensor, macaqBlock: macaqBlock)
        let alpha = denseMatrix(alphaTensor, macaqBlock: macaqBlock)
        let nk = layout.keyHeads
        let nv = layout.valueHeads
        guard beta.ndim == 2, alpha.ndim == 2, beta.dim(1) == alpha.dim(1),
              nk > 0, nv >= nk, nv.isMultiple(of: nk),
              beta.dim(0) == nv, alpha.dim(0) == nv
        else {
            throw BasaltError.modelConfigurationInvalid(
                path: file.url.path,
                reason: "invalid qwen3_next ssm_beta/ssm_alpha dimensions for \(betaTensor.name)")
        }
        let hidden = beta.dim(1)
        let vPerK = nv / nk
        let b = beta.reshaped(nk, vPerK, hidden)
        let a = alpha.reshaped(nk, vPerK, hidden)
        return concatenated([b, a], axis: 1).reshaped(2 * nv, hidden)
    }

    private func encodeFusedMatrix(
        _ weight: MLXArray,
        target: String,
        rawBits: Int?,
        summary: inout Summary
    ) -> ImportedTensorResult {
        let base = target.hasSuffix(".weight") ? String(target.dropLast(".weight".count)) : target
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

    package func denseMatrix(_ tensor: GGUFTensor, macaqBlock: Int?) -> MLXArray {
        let shape = tensor.dims.count == 1 ? [tensor.count] : Array(tensor.dims.reversed())
        let weight = MLXArray(file.floats(tensor), shape)
        let preTensor = tensor.name.hasSuffix(".weight")
            ? file.tensor(String(tensor.name.dropLast(".weight".count)) + ".pre_scale")
            : nil
        return untransformMACaQ(weight, tensor: tensor, preScale: preTensor, macaqBlock: macaqBlock)
    }

    private static func parseQwen3NextBlock(_ name: String) -> (block: Int, suffix: String)? {
        let parts = name.split(separator: ".", maxSplits: 2)
        guard parts.count == 3, parts[0] == "blk", let block = Int(parts[1]), block >= 0 else {
            return nil
        }
        return (block, String(parts[2]))
    }
}
