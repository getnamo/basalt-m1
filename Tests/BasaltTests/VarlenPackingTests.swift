import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Varlen document packing core, block-diagonal causal mask, state reset, and TinyModel gradient parity (#1209, #228)")
struct VarlenPackingTests {
    @Test("Multi-document causal-shift packing produces exact cuSeqlens, positionIds, docIds, targets, and lossMask")
    func multiDocumentCausalPacking() throws {
        let docs = [
            try VarlenDocument(tokens: [10, 11, 12, 13], promptCount: 2),
            try VarlenDocument(tokens: [20, 21, 22], promptCount: 0),
            try VarlenDocument(tokens: [30, 31, 32, 33, 34], promptCount: 3),
        ]
        let packed = try VarlenPackingCore.pack(docs, options: VarlenPackingOptions(shiftForCausalLM: true, minPackedLength: 12))
        try packed.validate()
        #expect(packed.documentCount == 3)
        #expect(packed.activeTokenCount == 9)
        #expect(packed.maxSeqlen == 4)
        #expect(packed.cuSeqlens == [0, 3, 5, 9])
        #expect(packed.tokens == [10, 11, 12, 20, 21, 30, 31, 32, 33, 0, 0, 0])
        #expect(packed.targets == [-100, 12, 13, 21, 22, -100, -100, 33, 34, -100, -100, -100])
        #expect(packed.lossMask == [0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0])
        #expect(packed.positionIds == [0, 1, 2, 0, 1, 0, 1, 2, 3, 0, 0, 0])
        #expect(packed.docIds == [0, 0, 0, 1, 1, 2, 2, 2, 2, -1, -1, -1])
    }

    @Test("Block-diagonal causal mask and sliding-window mask isolate documents and padded slots without all-false rows")
    func blockDiagonalAndStateResetSpecs() throws {
        let docs = [
            try VarlenDocument(tokens: [1, 2, 3, 4], promptCount: 1),
            try VarlenDocument(tokens: [5, 6, 7], promptCount: 1),
        ]
        let packed = try VarlenPackingCore.pack(docs, options: VarlenPackingOptions(minPackedLength: 8))
        let maskSpec = packed.blockMaskSpec
        let boolMask = maskSpec.booleanCausalMask()
        let n = packed.tokens.count
        #expect(n == 8)
        #expect(boolMask.count == 64)
        for q in 0 ..< n {
            var rowHasTrue = false
            for k in 0 ..< n {
                let allowed = boolMask[q * n + k]
                if allowed { rowHasTrue = true }
                if q < packed.activeTokenCount && k < packed.activeTokenCount {
                    #expect(allowed == (packed.docIds[q] == packed.docIds[k] && k <= q))
                } else {
                    #expect(allowed == (q == k))
                }
            }
            #expect(rowHasTrue)
        }
        let sliding = maskSpec.booleanCausalMask(slidingWindow: 2)
        #expect(sliding[2 * n + 0] == false)
        #expect(sliding[2 * n + 1] == true)
        #expect(sliding[2 * n + 2] == true)
        #expect(sliding[3 * n + 2] == false)
        let additive = maskSpec.additiveCausalMask(negativeInfinity: -1e9)
        #expect(additive[2 * n + 1] == 0)
        #expect(additive[3 * n + 0] == -1e9)
        let resetSpec = packed.stateResetSpec
        #expect(resetSpec.documentCount == 2)
        #expect(resetSpec.resetPositions == [0, 3])
        #expect(resetSpec.documentRanges == [0 ..< 3, 3 ..< 5])
    }

    @Test("Bin packing and fail-closed validation enforce bounds, DJ-5 finite masks, and ChunkedTrainingOptions constraints")
    func validationAndBinPacking() throws {
        let docs = [
            try VarlenDocument(tokens: [1, 2, 3, 4], promptCount: 1),
            try VarlenDocument(tokens: [5, 6, 7], promptCount: 1),
            try VarlenDocument(tokens: [8, 9, 10, 11], promptCount: 1),
        ]
        let bins = try VarlenPackingCore.packBins(docs, maxTokensPerBin: 5)
        #expect(bins.count == 2)
        #expect(bins[0].activeTokenCount == 5)
        #expect(bins[1].activeTokenCount == 3)
        #expect(throws: BasaltError.self) {
            _ = try VarlenPackingCore.pack([VarlenDocument]())
        }
        #expect(throws: BasaltError.self) {
            _ = try VarlenPackingCore.pack([VarlenDocument(tokens: [1])])
        }
        #expect(throws: BasaltError.self) {
            _ = try VarlenPackingCore.pack([VarlenDocument(tokens: [1, -2, 3])])
        }
        #expect(throws: BasaltError.self) {
            _ = try VarlenPackingCore.pack([VarlenDocument(tokens: [1, 2, 3], lossMask: [1.0, Float.nan])])
        }
        #expect(throws: BasaltError.self) {
            _ = try VarlenPackingCore.pack([VarlenDocument(tokens: [1, 2, 3], lossMask: [1.0, -0.5])])
        }
        #expect(throws: BasaltError.self) {
            _ = try ChunkedTrainingOptions(chunkedCrossEntropy: true, chunkSize: 100).validate()
        }
        #expect(throws: BasaltError.self) {
            _ = try ChunkedTrainingOptions(chunkedCrossEntropy: true, zLossWeight: -0.1).validate()
        }
        #expect(throws: BasaltError.self) {
            _ = try ChunkedTrainingOptions(chunkedCrossEntropy: true, zLossWeight: .nan).validate()
        }
        try ChunkedTrainingOptions(chunkedCrossEntropy: true, packVarlen: true, chunkSize: 256, zLossWeight: 1e-4).validate()
    }

    @Test("TinyModel.make(.qwen3) packed varlen + chunked CE loss and gradients match unpacked stock MLX within 1e-4 (#228)")
    func tinyQwen3VarlenGradientParity() throws {
        let model = try TinyModel.make(.qwen3)
        let config = try MLXInferenceEngine.attachLoRA(to: model, rank: 4, scale: 8.0)
        _ = config
        let wasTraining = model.training
        model.train(true)
        defer { model.train(wasTraining) }
        let row0 = DistillRow(tokens: [3, 14, 27, 42, 55, 61, 72], promptCount: 2)
        let row1 = DistillRow(tokens: [9, 18, 33, 47, 52, 68], promptCount: 3)
        let options = ChunkedTrainingOptions(chunkedCrossEntropy: true, packVarlen: true, chunkSize: 128, zLossWeight: 0)
        let packedFn = valueAndGrad(model: model as Module) { _, _ in
            let loss = (try? ChunkedVarlenTrainingSupport.sftLoss(model: model, rows: [row0, row1], options: options))
                ?? MLXArray(Float.nan)
            return [loss]
        }
        let (packedVals, packedGrads) = packedFn(model as Module, [])
        let stockFn = valueAndGrad(model: model as Module) { _, _ in
            [Self.unpackedStockLoss(model: model, rows: [row0, row1])]
        }
        let (stockVals, stockGrads) = stockFn(model as Module, [])
        let packedFlat = Dictionary(uniqueKeysWithValues: packedGrads.flattened())
        let stockFlat = Dictionary(uniqueKeysWithValues: stockGrads.flattened())
        eval(packedVals + stockVals + Array(packedFlat.values) + Array(stockFlat.values))
        let lossDiff = abs(packedVals[0].item(Float.self) - stockVals[0].item(Float.self))
        #expect(lossDiff < 1e-4)
        #expect(!packedFlat.isEmpty)
        for (key, expectedGrad) in stockFlat {
            let actualGrad = try #require(packedFlat[key])
            let diff = abs(actualGrad.asType(.float32) - expectedGrad.asType(.float32)).max().item(Float.self)
            #expect(diff < 1e-4, "grad mismatch at \(key): \(diff)")
        }
    }

    @Test("Cross-document zero leak on TinyModel.qwen3 and recurrent boundary-reset parity on TinyModel.lfm2 (#228)")
    func crossDocumentZeroLeakAndRecurrentBoundaryReset() throws {
        let qwen = try TinyModel.make(.qwen3)
        let opts = ChunkedTrainingOptions(chunkedCrossEntropy: true, packVarlen: true, chunkSize: 128)
        let seqA = (promptIds: [4, 15, 22], responseIds: [31, 44, 57])
        let seqB = (promptIds: [91, 104, 117, 128], responseIds: [139, 145])
        let seqC = (promptIds: [201, 212, 223, 234, 245], responseIds: [11, 22, 33])
        let aloneA = try ChunkedVarlenTrainingSupport.tokenLogProbs(
            model: qwen, promptIds: seqA.promptIds, responseIds: seqA.responseIds, options: opts, isTraining: false
        )
        let aloneB = try ChunkedVarlenTrainingSupport.tokenLogProbs(
            model: qwen, promptIds: seqB.promptIds, responseIds: seqB.responseIds, options: opts, isTraining: false
        )
        let packedAB = try ChunkedVarlenTrainingSupport.packedTokenLogProbs(
            model: qwen, sequences: [seqA, seqB], options: opts, isTraining: false
        )
        let packedCB = try ChunkedVarlenTrainingSupport.packedTokenLogProbs(
            model: qwen, sequences: [seqC, seqB], options: opts, isTraining: false
        )
        eval(aloneA, aloneB, packedAB[0], packedAB[1], packedCB[1])
        #expect(abs(packedAB[0] - aloneA).max().item(Float.self) < 1e-5)
        #expect(abs(packedAB[1] - aloneB).max().item(Float.self) < 1e-5)
        #expect(abs(packedCB[1] - aloneB).max().item(Float.self) < 1e-5)

        let lfm = try TinyModel.make(.lfm2)
        let row0 = DistillRow(tokens: [5, 16, 29, 38, 49, 61, 74, 82, 95], promptCount: 2)
        let row1 = DistillRow(tokens: [12, 24, 36, 48, 60, 72, 84, 96, 108], promptCount: 3)
        let lfmPacked = try ChunkedVarlenTrainingSupport.sftLoss(model: lfm, rows: [row0, row1], options: opts, isTraining: false)
        let lfmUnpacked = Self.unpackedStockLoss(model: lfm, rows: [row0, row1])
        eval(lfmPacked, lfmUnpacked)
        #expect(abs(lfmPacked.item(Float.self) - lfmUnpacked.item(Float.self)) < 1e-4)
    }

    @Test("cADPO / GRPO packedTokenLogProbs matches stock ADPOTrainer.tokenLogProbs and preserves model.training (#228)")
    func packedLogProbsAndTrainingModePreservation() throws {
        let model = try TinyModel.make(.qwen3)
        model.train(false)
        let seqs = [
            (promptIds: [2, 11, 25], responseIds: [37, 48, 59, 64]),
            (promptIds: [7, 19, 31, 43], responseIds: [52, 68, 79]),
        ]
        let opts = ChunkedTrainingOptions(chunkedCrossEntropy: true, packVarlen: true, chunkSize: 128)
        let packed = try ChunkedVarlenTrainingSupport.packedTokenLogProbs(
            model: model, sequences: seqs, options: opts, isTraining: true
        )
        #expect(model.training == false)
        for (idx, item) in seqs.enumerated() {
            let stock = ADPOTrainer.tokenLogProbs(model: model, promptIds: item.promptIds, responseIds: item.responseIds)
            eval(packed[idx], stock)
            #expect(abs(packed[idx] - stock).max().item(Float.self) < 1e-4)
        }
    }

    fileprivate static func unpackedStockLoss(model: any LanguageModel, rows: [DistillRow]) -> MLXArray {
        var totalLoss = MLXArray(Float(0), dtype: .float32)
        var totalTokens = MLXArray(Float(0), dtype: .float32)
        for row in rows {
            let (inputs, targets, mask) = MLXInferenceEngine.distillBatch([row])
            let logits = model(inputs, cache: nil).asType(.float32)
            let ce = crossEntropy(logits: logits, targets: targets, reduction: .none) * mask
            totalLoss = totalLoss + ce.sum()
            totalTokens = totalTokens + mask.sum()
        }
        return totalLoss / MLX.maximum(totalTokens, MLXArray(Float(1)))
    }
}

@Suite("Varlen packedTokenLogProbs VJP parity, custom ignoreIndex, and Gemma3/Gemma4 sliding-window parity (#1209, #228)")
struct VarlenPackingParityTests {
    @Test("packedTokenLogProbs valueAndGrad VJP matches unpacked ADPOTrainer.tokenLogProbs within 1e-4")
    func packedTokenLogProbsVJPParity() throws {
        let model = try TinyModel.make(.qwen3)
        _ = try MLXInferenceEngine.attachLoRA(to: model, rank: 4, scale: 8.0)
        model.train(false)
        let seqs = [
            (promptIds: [2, 11, 25], responseIds: [37, 48, 59, 64]),
            (promptIds: [7, 19, 31, 43], responseIds: [52, 68, 79]),
        ]
        let weights = [
            MLXArray([Float(1.2), -0.5, 0.8, -1.1]),
            MLXArray([Float(-0.7), 1.5, -0.3]),
        ]
        let opts = ChunkedTrainingOptions(chunkedCrossEntropy: true, packVarlen: true, chunkSize: 128)
        let (packedVals, packedGrads) = valueAndGrad(model: model as Module) { _, _ in
            guard let lps = try? ChunkedVarlenTrainingSupport.packedTokenLogProbs(
                model: model, sequences: seqs, options: opts, isTraining: true
            ), lps.count == 2 else { return [MLXArray(Float.nan)] }
            return [(lps[0] * weights[0]).sum() + (lps[1] * weights[1]).sum()]
        }(model as Module, [])
        #expect(model.training == false)
        let (stockVals, stockGrads) = valueAndGrad(model: model as Module) { _, _ in
            let lp0 = ADPOTrainer.tokenLogProbs(model: model, promptIds: seqs[0].promptIds, responseIds: seqs[0].responseIds)
            let lp1 = ADPOTrainer.tokenLogProbs(model: model, promptIds: seqs[1].promptIds, responseIds: seqs[1].responseIds)
            return [(lp0 * weights[0]).sum() + (lp1 * weights[1]).sum()]
        }(model as Module, [])
        assertGradParity(packedVals: packedVals, packedGrads: packedGrads, stockVals: stockVals, stockGrads: stockGrads)
    }

    @Test("TinyModel.make(.gemma4) and (.gemma3) sliding-window varlen SFT parity and cross-document zero leak (#228)")
    func gemmaSlidingWindowVarlenParity() throws {
        for family in [TinyModel.Family.gemma4, .gemma3] {
            let model = try TinyModel.make(family)
            _ = try MLXInferenceEngine.attachLoRA(to: model, rank: 4, scale: 8.0)
            let row0 = DistillRow(tokens: [3, 11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 132], promptCount: 4)
            let row1 = DistillRow(tokens: [5, 17, 29, 41, 53, 65, 77, 89, 101, 113, 125, 137], promptCount: 3)
            let opts = ChunkedTrainingOptions(chunkedCrossEntropy: true, packVarlen: true, chunkSize: 128)
            let (packedVals, packedGrads) = valueAndGrad(model: model as Module) { _, _ in
                let loss = (try? ChunkedVarlenTrainingSupport.sftLoss(model: model, rows: [row0, row1], options: opts))
                    ?? MLXArray(Float.nan)
                return [loss]
            }(model as Module, [])
            let (stockVals, stockGrads) = valueAndGrad(model: model as Module) { _, _ in
                [VarlenPackingTests.unpackedStockLoss(model: model, rows: [row0, row1])]
            }(model as Module, [])
            assertGradParity(
                packedVals: packedVals, packedGrads: packedGrads,
                stockVals: stockVals, stockGrads: stockGrads,
                tol: family == .gemma3 ? 5e-4 : 1e-4
            )
        }
        let gemma4 = try TinyModel.make(.gemma4)
        let opts = ChunkedTrainingOptions(chunkedCrossEntropy: true, packVarlen: true, chunkSize: 128)
        let seqA = (promptIds: [4, 15, 22, 33, 44, 55], responseIds: [66, 77, 88, 99, 110])
        let seqB = (promptIds: [12, 24, 36, 48, 60, 72, 84], responseIds: [96, 108, 120, 132])
        let seqC = (promptIds: [201, 212, 223, 234, 245, 11, 22], responseIds: [33, 44, 55, 66])
        let aloneB = try ChunkedVarlenTrainingSupport.tokenLogProbs(
            model: gemma4, promptIds: seqB.promptIds, responseIds: seqB.responseIds, options: opts, isTraining: false
        )
        let packedAB = try ChunkedVarlenTrainingSupport.packedTokenLogProbs(
            model: gemma4, sequences: [seqA, seqB], options: opts, isTraining: false
        )
        let packedCB = try ChunkedVarlenTrainingSupport.packedTokenLogProbs(
            model: gemma4, sequences: [seqC, seqB], options: opts, isTraining: false
        )
        eval(aloneB, packedAB[1], packedCB[1])
        #expect(abs(packedAB[1] - aloneB).max().item(Float.self) < 1e-4)
        #expect(abs(packedCB[1] - aloneB).max().item(Float.self) < 1e-4)
    }

    @Test("VarlenPackingCore.pack threads custom ignoreIndex through PackedVarlenBatch validation")
    func customIgnoreIndexPackingValidation() throws {
        let docs = [
            try VarlenDocument(tokens: [10, 11, 12, 13], promptCount: 2),
            try VarlenDocument(tokens: [20, 21, 22], promptCount: 1),
        ]
        let packed = try VarlenPackingCore.pack(docs, options: VarlenPackingOptions(minPackedLength: 8, ignoreIndex: -1))
        try packed.validate()
        #expect(packed.ignoreIndex == -1)
        #expect(packed.targets == [-1, 12, 13, 21, 22, -1, -1, -1])
        #expect(packed.lossMask == [0, 1, 1, 1, 1, 0, 0, 0])
    }

    private func assertGradParity(
        packedVals: [MLXArray],
        packedGrads: ModuleParameters,
        stockVals: [MLXArray],
        stockGrads: ModuleParameters,
        tol: Float = 1e-4
    ) {
        let packedFlat = Dictionary(uniqueKeysWithValues: packedGrads.flattened())
        let stockFlat = Dictionary(uniqueKeysWithValues: stockGrads.flattened())
        eval(packedVals + stockVals + Array(packedFlat.values) + Array(stockFlat.values))
        #expect(abs(packedVals[0].item(Float.self) - stockVals[0].item(Float.self)) < tol)
        #expect(!packedFlat.isEmpty)
        for (key, expected) in stockFlat {
            if let actual = packedFlat[key] {
                #expect(abs(actual.asType(.float32) - expected.asType(.float32)).max().item(Float.self) < tol)
            } else {
                Issue.record("missing grad for \(key)")
            }
        }
    }
}
