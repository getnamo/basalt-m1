import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension ChunkedVarlenTrainingSupport {
    package struct ValidatedChunkedPlan {
        package let options: ChunkedTrainingOptions
        package let readout: HeadlessModelReadout
    }

    package static func preparePlan(
        for model: any LanguageModel,
        options: ChunkedTrainingOptions,
        prefix: String = "train"
    ) throws(BasaltError) -> ValidatedChunkedPlan? {
        try options.validate(prefix: prefix)
        guard options.chunkedCrossEntropy || options.packVarlen else { return nil }
        let readout = try extractReadout(of: model as Module)
        return ValidatedChunkedPlan(options: options, readout: readout)
    }

    static func packDistillRows(
        _ rows: [DistillRow],
        isTraining: Bool = true
    ) throws(BasaltError) -> PackedVarlenBatch {
        var docs: [VarlenDocument] = []
        docs.reserveCapacity(rows.count)
        for row in rows {
            docs.append(try VarlenDocument(tokens: row.tokens, promptCount: row.promptCount))
        }
        let packOpts = VarlenPackingOptions(shiftForCausalLM: true, minPackedLength: isTraining ? 8 : 0)
        return try VarlenPackingCore.pack(docs, options: packOpts, prefix: "train")
    }

    package static func prevalidatedTokenLoss(
        model: any LanguageModel,
        plan: ValidatedChunkedPlan,
        inputs: MLXArray,
        targets: MLXArray,
        mask: MLXArray,
        isTraining: Bool = true
    ) -> MLXArray {
        withTrainingMode(model as Module, isTraining: isTraining) {
            let ceConfig = ChunkedCrossEntropyConfig(
                chunkSize: plan.options.chunkSize,
                softcap: plan.readout.finalLogitSoftcap,
                zLossWeight: plan.options.zLossWeight
            )
            if plan.options.chunkedCrossEntropy, let hidden = headlessHiddenStates(model: model, tokens: inputs, varlenBatch: nil) {
                return ChunkedCrossEntropyKernel.loss(
                    hidden: hidden, head: plan.readout.readoutModule, targets: targets, lossMask: mask, config: ceConfig
                )
            }
            let out = model(LMInput.Text(tokens: inputs), cache: nil, state: nil)
            _ = out.state
            return ChunkedCrossEntropyKernel.chunkedLogitLoss(logits: out.logits, targets: targets, lossMask: mask, config: ceConfig)
        }
    }

    package static func prevalidatedPackedLoss(
        model: any LanguageModel,
        plan: ValidatedChunkedPlan,
        packed: PackedVarlenBatch,
        isTraining: Bool = true
    ) -> MLXArray {
        withTrainingMode(model as Module, isTraining: isTraining) {
            let ceConfig = ChunkedCrossEntropyConfig(
                chunkSize: plan.options.chunkSize,
                softcap: plan.readout.finalLogitSoftcap,
                zLossWeight: plan.options.zLossWeight
            )
            let tokenArr = MLXArray(packed.tokens).reshaped(1, packed.tokens.count)
            if let hidden = headlessHiddenStates(model: model, tokens: tokenArr, varlenBatch: packed) {
                let targetArr = MLXArray(packed.targets).reshaped(1, packed.targets.count)
                let maskArr = MLXArray(packed.lossMask).reshaped(1, packed.lossMask.count)
                if plan.options.chunkedCrossEntropy {
                    return ChunkedCrossEntropyKernel.loss(
                        hidden: hidden, head: plan.readout.readoutModule, targets: targetArr, lossMask: maskArr, config: ceConfig
                    )
                }
                return ChunkedCrossEntropyKernel.chunkedLogitLoss(
                    logits: projectReadout(hidden: hidden, readout: plan.readout),
                    targets: targetArr,
                    lossMask: maskArr,
                    config: ceConfig
                )
            }
            return recurrentBoundaryResetLoss(model: model, packed: packed, config: ceConfig, isTraining: isTraining)
        }
    }

    package static func prevalidatedTokenLogProbs(
        model: any LanguageModel,
        plan: ValidatedChunkedPlan?,
        promptIds: [Int],
        responseIds: [Int],
        isTraining: Bool = true
    ) -> MLXArray {
        guard let plan else {
            return ADPOTrainer.tokenLogProbs(model: model, promptIds: promptIds, responseIds: responseIds)
        }
        let pLen = promptIds.count
        let rLen = responseIds.count
        guard pLen >= 1, rLen >= 1 else { return MLXArray([Float](), [0]) }
        return withTrainingMode(model as Module, isTraining: isTraining) {
            var seq = (promptIds + responseIds).dropLast().map(Int32.init)
            if isTraining && seq.count < 8 {
                seq.append(contentsOf: repeatElement(Int32(0), count: 8 - seq.count))
            }
            let inputs = MLXArray(seq).reshaped([1, seq.count])
            let targetArr = MLXArray(responseIds.map(Int32.init)).reshaped([rLen])
            let ceConfig = ChunkedCrossEntropyConfig(
                chunkSize: plan.options.chunkSize, softcap: plan.readout.finalLogitSoftcap, zLossWeight: 0
            )
            if plan.options.chunkedCrossEntropy, let hidden = headlessHiddenStates(model: model, tokens: inputs, varlenBatch: nil) {
                return ChunkedCrossEntropyKernel.tokenLogProbs(
                    hidden: hidden[0, (pLen - 1) ..< (pLen - 1 + rLen), 0...],
                    head: plan.readout.readoutModule,
                    targets: targetArr,
                    config: ceConfig
                )
            }
            let out = model(LMInput.Text(tokens: inputs), cache: nil, state: nil)
            _ = out.state
            let rLogits = out.logits[0, (pLen - 1) ..< (pLen - 1 + rLen), 0...].asType(.float32)
            let capped = applySoftcapIfNeeded(rLogits, softcap: plan.readout.finalLogitSoftcap)
            return MLX.takeAlong(capped, targetArr.reshaped([rLen, 1]), axis: -1).reshaped([rLen]) - MLX.logSumExp(capped, axis: -1)
        }
    }
}
