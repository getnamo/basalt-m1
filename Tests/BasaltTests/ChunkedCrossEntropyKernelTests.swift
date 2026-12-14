import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Metal chunked online-LSE linear + cross-entropy kernel parity (#1209, #228)")
struct ChunkedCrossEntropyKernelTests {
    private struct LinearTriplet {
        let h: MLXArray
        let w: MLXArray
        let b: MLXArray
    }
    @Test(
        "Loss and dH/dW/dBias parity across edge N (1, 3, 7, 255, 256, 257, 515), chunkSize, FP32/BF16, odd V, and non-64 d",
        arguments: [1, 3, 7, 255, 256, 257, 515], [128, 256, 512]
    )
    func edgeShapeAndChunkParity(rows: Int, chunkSize: Int) {
        let cases: [(vocab: Int, dim: Int, dtype: DType, tol: Float)] = [
            (37, 48, .float32, 1e-4),
            (257, 37, .bfloat16, 5e-3),
        ]
        for item in cases {
            let seed = UInt64(rows * 31 + chunkSize * 7 + item.vocab)
            let h = (MLXRandom.normal([rows, item.dim], key: MLXRandom.key(seed)) * 0.4).asType(item.dtype)
            let w = (MLXRandom.normal([item.vocab, item.dim], key: MLXRandom.key(seed + 1)) * 0.2).asType(item.dtype)
            let b = (MLXRandom.normal([item.vocab], key: MLXRandom.key(seed + 2)) * 0.1).asType(item.dtype)
            let targets = Self.deterministicTargets(count: rows, vocab: item.vocab, seed: seed + 3)
            let mask = MLXArray((0 ..< rows).map { $0 % 5 == 0 ? Float(0) : Float(1) })
            let cfg = ChunkedCrossEntropyConfig(chunkSize: chunkSize)
            Self.assertGradParity(
                tensors: LinearTriplet(h: h, w: w, b: b), targets: targets, mask: mask, config: cfg, tol: item.tol
            )
        }
    }

    @Test("Tiny V < 8 (N=1, V=3) exercises DJ-12 template pointer path without Metal constant address mismatch")
    func tinySetBytesVocabParity() {
        let h = MLXRandom.normal([1, 13], key: MLXRandom.key(901)).asType(.float32)
        let w = MLXRandom.normal([3, 13], key: MLXRandom.key(902)).asType(.float32)
        let b = MLXRandom.normal([3], key: MLXRandom.key(903)).asType(.float32)
        let targets = MLXArray([Int32(2)])
        let mask = MLXArray([Float(1)])
        Self.assertGradParity(
            tensors: LinearTriplet(h: h, w: w, b: b), targets: targets, mask: mask,
            config: ChunkedCrossEntropyConfig(chunkSize: 128, softcap: 12.0, zLossWeight: 0.02),
            tol: 1e-4
        )
    }

    @Test("-100 ignore mask, all-ignored zero loss/grad, softcap, and z-loss parity in FP32 and BF16")
    func ignoreMaskSoftcapAndZLossParity() {
        for dtype in [DType.float32, .bfloat16] {
            let tol: Float = dtype == .float32 ? 1e-4 : 5e-3
            let rows = 33
            let vocab = 131
            let dim = 53
            let h = (MLXRandom.normal([rows, dim], key: MLXRandom.key(411)) * 0.5).asType(dtype)
            let w = (MLXRandom.normal([vocab, dim], key: MLXRandom.key(412)) * 0.3).asType(dtype)
            let b = (MLXRandom.normal([vocab], key: MLXRandom.key(413)) * 0.1).asType(dtype)
            var rawTargets = (0 ..< rows).map { Int32(($0 * 17 + 3) % vocab) }
            rawTargets[0] = -100
            rawTargets[7] = -100
            rawTargets[32] = -100
            let targets = MLXArray(rawTargets)
            let mask = MLXArray((0 ..< rows).map { $0 == 4 ? Float(0) : Float(1) })
            let cfg = ChunkedCrossEntropyConfig(chunkSize: 128, softcap: 30.0, zLossWeight: 1e-3)
            Self.assertGradParity(tensors: LinearTriplet(h: h, w: w, b: b), targets: targets, mask: mask, config: cfg, tol: tol)
        }
        let hZero = MLXRandom.normal([5, 19], key: MLXRandom.key(511)).asType(.float32)
        let wZero = MLXRandom.normal([23, 19], key: MLXRandom.key(512)).asType(.float32)
        let allIgnored = MLXArray([Int32](repeating: -100, count: 5))
        let (_, grads) = MLX.valueAndGrad({ p in
            [ChunkedCrossEntropyKernel.loss(hidden: p[0], weight: p[1], bias: nil, targets: allIgnored)]
        }, argumentNumbers: [0, 1])([hZero, wZero])
        eval(grads[0], grads[1])
        let lossVal = ChunkedCrossEntropyKernel.loss(hidden: hZero, weight: wZero, bias: nil, targets: allIgnored)
        eval(lossVal)
        #expect(lossVal.item(Float.self) == 0)
        #expect(abs(grads[0]).max().item(Float.self) == 0)
        #expect(abs(grads[1]).max().item(Float.self) == 0)
    }

    @Test("Gradient accumulation (gradAccumSteps = 3) matches stock MLX accumulated gradients within 1e-4")
    func gradAccumStepsParity() {
        let accumSteps = 3
        let vocab = 73
        let dim = 45
        let w = (MLXRandom.normal([vocab, dim], key: MLXRandom.key(601)) * 0.25).asType(.float32)
        let b = (MLXRandom.normal([vocab], key: MLXRandom.key(602)) * 0.1).asType(.float32)
        let cfg = ChunkedCrossEntropyConfig(chunkSize: 128, softcap: 20.0, zLossWeight: 5e-4)
        var kernelDW = MLXArray.zeros(like: w)
        var kernelDB = MLXArray.zeros(like: b)
        var stockDW = MLXArray.zeros(like: w)
        var stockDB = MLXArray.zeros(like: b)
        let scale = Float(1) / Float(accumSteps)
        for micro in 0 ..< accumSteps {
            let rows = 140 + micro * 3
            let h = (MLXRandom.normal([rows, dim], key: MLXRandom.key(UInt64(700 + micro))) * 0.3).asType(.float32)
            let targets = Self.deterministicTargets(count: rows, vocab: vocab, seed: UInt64(750 + micro))
            let (_, kGrads) = MLX.valueAndGrad({ p in
                [ChunkedCrossEntropyKernel.loss(hidden: p[0], weight: p[1], bias: p[2], targets: targets, config: cfg) * scale]
            }, argumentNumbers: [0, 1, 2])([h, w, b])
            let (_, sGrads) = MLX.valueAndGrad({ p in
                [Self.stockLoss(hidden: p[0], weight: p[1], bias: p[2], targets: targets, mask: nil, config: cfg) * scale]
            }, argumentNumbers: [0, 1, 2])([h, w, b])
            kernelDW = kernelDW + kGrads[1]
            kernelDB = kernelDB + kGrads[2]
            stockDW = stockDW + sGrads[1]
            stockDB = stockDB + sGrads[2]
        }
        eval(kernelDW, kernelDB, stockDW, stockDB)
        #expect(abs(kernelDW - stockDW).max().item(Float.self) < 1e-4)
        #expect(abs(kernelDB - stockDB).max().item(Float.self) < 1e-4)
    }

    @Test("Tied Embedding, QuantizedLinear, QuantizedEmbedding, and NF4Linear heads match stock CE loss and dH gradients")
    func tiedAndQuantizedHeadParity() {
        let rows = 260
        let dim = 64
        let vocab = 128
        let h = (MLXRandom.normal([rows, dim], key: MLXRandom.key(801)) * 0.4).asType(.float32)
        let targets = Self.deterministicTargets(count: rows, vocab: vocab, seed: 802)
        let cfg = ChunkedCrossEntropyConfig(chunkSize: 128, softcap: 25.0, zLossWeight: 1e-4)

        let tied = Embedding(embeddingCount: vocab, dimensions: dim)
        eval(tied)
        let (kTiedLoss, kTiedGrads) = MLX.valueAndGrad({ p in
            [ChunkedCrossEntropyKernel.loss(hidden: p[0], head: tied, targets: targets, config: cfg)]
        })([h])
        let (sTiedLoss, sTiedGrads) = MLX.valueAndGrad({ p in
            [Self.stockModuleLoss(hidden: p[0], projector: { tied.asLinear($0) }, targets: targets, config: cfg)]
        })([h])
        eval(kTiedLoss + sTiedLoss + kTiedGrads + sTiedGrads)
        #expect(abs(kTiedLoss[0].item(Float.self) - sTiedLoss[0].item(Float.self)) < 1e-4)
        #expect(abs(kTiedGrads[0] - sTiedGrads[0]).max().item(Float.self) < 1e-4)

        let denseW = (MLXRandom.normal([vocab, dim], key: MLXRandom.key(803)) * 0.25).asType(.float32)
        let qLin = QuantizedLinear(weight: denseW, bias: nil, groupSize: 64, bits: 4)
        qLin.freeze()
        let qEmb = QuantizedEmbedding(weight: denseW, groupSize: 64, bits: 4)
        qEmb.freeze()
        let nf4 = NF4Linear(dense: denseW, bias: nil, groupSize: 64)
        nf4.freeze()
        nf4.train(true)
        eval(qLin, qEmb, nf4)
        for (head, proj) in [
            (qLin as Module, { (x: MLXArray) in qLin(x) }),
            (qEmb as Module, { (x: MLXArray) in qEmb.asLinear(x) }),
            (nf4 as Module, { (x: MLXArray) in nf4(x) }),
        ] {
            let (kOut, kG) = MLX.valueAndGrad({ p in
                [ChunkedCrossEntropyKernel.loss(hidden: p[0], head: head, targets: targets, config: cfg)]
            })([h])
            let (sOut, sG) = MLX.valueAndGrad({ p in
                [Self.stockModuleLoss(hidden: p[0], projector: proj, targets: targets, config: cfg)]
            })([h])
            eval(kOut + sOut + kG + sG)
            #expect(abs(kOut[0].item(Float.self) - sOut[0].item(Float.self)) < 1e-4)
            #expect(abs(kG[0] - sG[0]).max().item(Float.self) < 1e-4)
        }
    }

    @Test("Float16 loss/gradient parity and empty [0, D] rows zero loss/grads")
    func float16AndEmptyRowsParity() {
        let rows = 135, vocab = 83, dim = 39
        let h = (MLXRandom.normal([rows, dim], key: MLXRandom.key(1001)) * 0.35).asType(.float16)
        let w = (MLXRandom.normal([vocab, dim], key: MLXRandom.key(1002)) * 0.25).asType(.float16)
        let b = (MLXRandom.normal([vocab], key: MLXRandom.key(1003)) * 0.1).asType(.float16)
        let targets = Self.deterministicTargets(count: rows, vocab: vocab, seed: 1004)
        let mask = MLXArray((0 ..< rows).map { $0 % 4 == 0 ? Float(0) : Float(1) })
        let cfg = ChunkedCrossEntropyConfig(chunkSize: 128, softcap: 20.0, zLossWeight: 5e-4)
        Self.assertGradParity(tensors: LinearTriplet(h: h, w: w, b: b), targets: targets, mask: mask, config: cfg, tol: 5e-3)
        let hEmpty = MLXArray.zeros([0, 24], dtype: .float32)
        let wEmpty = MLXRandom.normal([37, 24], key: MLXRandom.key(1010)).asType(.float32)
        let bEmpty = MLXRandom.normal([37], key: MLXRandom.key(1011)).asType(.float32)
        let tEmpty = MLXArray([Int32]())
        let (emptyLoss, emptyGrads) = MLX.valueAndGrad({ p in
            [ChunkedCrossEntropyKernel.loss(hidden: p[0], weight: p[1], bias: p[2], targets: tEmpty, lossMask: MLXArray([Float]()))]
        }, argumentNumbers: [0, 1, 2])([hEmpty, wEmpty, bEmpty])
        let emptyLP = ChunkedCrossEntropyKernel.tokenLogProbs(hidden: hEmpty, weight: wEmpty, bias: bEmpty, targets: tEmpty)
        eval(emptyLoss + emptyGrads + [emptyLP])
        #expect(emptyLoss[0].item(Float.self) == 0)
        #expect(emptyGrads[0].shape == [0, 24])
        #expect(abs(emptyGrads[1]).max().item(Float.self) == 0)
        #expect(abs(emptyGrads[2]).max().item(Float.self) == 0)
        #expect(emptyLP.shape == [0])
    }

    @Test("NaN/+inf logits trigger row_bad NaN and custom ignoreIndex (-1, 7) matches stock CE")
    func rowBadNaNInfAndCustomIgnoreIndex() {
        Self.assertRowBadProducesNaN(badHidden: MLXArray([Float.nan, 0.1, 0.2, 0.3], [1, 4]))
        Self.assertRowBadProducesNaN(badHidden: MLXArray([Float.infinity, 0.1, 0.2, 0.3], [1, 4]))
        for customIgnore in [Int32(-1), Int32(7)] {
            let rows = 40, vocab = 43, dim = 32
            let h = (MLXRandom.normal([rows, dim], key: MLXRandom.key(1210)) * 0.4).asType(.float32)
            let w = (MLXRandom.normal([vocab, dim], key: MLXRandom.key(1211)) * 0.25).asType(.float32)
            let b = (MLXRandom.normal([vocab], key: MLXRandom.key(1212)) * 0.1).asType(.float32)
            var rawTargets = (0 ..< rows).map { Int32(($0 * 11 + 2) % vocab) }
            rawTargets[0] = customIgnore
            rawTargets[13] = customIgnore
            rawTargets[39] = customIgnore
            let targets = MLXArray(rawTargets)
            let mask = MLXArray.ones([rows], dtype: .float32)
            let cfg = ChunkedCrossEntropyConfig(chunkSize: 128, softcap: 15.0, zLossWeight: 1e-3, ignoreIndex: customIgnore)
            Self.assertGradParity(tensors: LinearTriplet(h: h, w: w, b: b), targets: targets, mask: mask, config: cfg, tol: 1e-4)
            let lp = ChunkedCrossEntropyKernel.tokenLogProbs(hidden: h, weight: w, bias: b, targets: targets, config: cfg)
            eval(lp)
            let lpVals = lp.asArray(Float.self)
            #expect(lpVals[0] == 0 && lpVals[13] == 0 && lpVals[39] == 0)
        }
    }
}

@Suite("Chunked cross-entropy tokenLogProbs and TinyModel headless SFT parity (#1209, #228)")
struct ChunkedCrossEntropyModelTests {
    @Test("Per-token tokenLogProbs forward and signed-advantage VJP match stock logSoftmax within 1e-4")
    func tokenLogProbsSignedVJPParity() {
        let rows = 135
        let vocab = 59
        let dim = 41
        let h = (MLXRandom.normal([rows, dim], key: MLXRandom.key(910)) * 0.4).asType(.float32)
        let w = (MLXRandom.normal([vocab, dim], key: MLXRandom.key(911)) * 0.2).asType(.float32)
        let targets = ChunkedCrossEntropyKernelTests.deterministicTargets(count: rows, vocab: vocab, seed: 912)
        let adv = MLXRandom.normal([rows], key: MLXRandom.key(913))
        let cfg = ChunkedCrossEntropyConfig(chunkSize: 128, softcap: 18.0)
        let (kVal, kGrads) = MLX.valueAndGrad({ p in
            let lp = ChunkedCrossEntropyKernel.tokenLogProbs(hidden: p[0], weight: p[1], targets: targets, config: cfg)
            return [(lp * adv).sum()]
        }, argumentNumbers: [0, 1])([h, w])
        let (sVal, sGrads) = MLX.valueAndGrad({ p in
            let raw = matmul(p[0], p[1].T).asType(.float32)
            let capped = MLX.tanh(raw / 18.0) * 18.0
            let sel = MLX.takeAlong(capped, targets.reshaped([rows, 1]), axis: -1).reshaped([rows])
            let lp = sel - MLX.logSumExp(capped, axis: -1)
            return [(lp * adv).sum()]
        }, argumentNumbers: [0, 1])([h, w])
        eval(kVal + sVal + kGrads + sGrads)
        #expect(abs(kVal[0].item(Float.self) - sVal[0].item(Float.self)) < 1e-4)
        #expect(abs(kGrads[0] - sGrads[0]).max().item(Float.self) < 1e-4)
        #expect(abs(kGrads[1] - sGrads[1]).max().item(Float.self) < 1e-4)
    }

    @Test("TinyModel.make(.qwen3) headless SFT + LoRA training parity against stock model(inputs) + crossEntropy (#228)")
    func tinyQwen3HeadlessChunkedParity() throws {
        let model = try TinyModel.make(.qwen3)
        _ = try MLXInferenceEngine.attachLoRA(to: model, rank: 4, scale: 8.0)
        model.train(false)
        let rows = [
            DistillRow(tokens: [2, 13, 27, 41, 55, 69, 83, 97, 111], promptCount: 3),
            DistillRow(tokens: [5, 19, 33, 47, 61, 75, 89, 103, 117], promptCount: 4),
        ]
        let opts = ChunkedTrainingOptions(chunkedCrossEntropy: true, packVarlen: false, chunkSize: 128)
        let plan = try #require(try ChunkedVarlenTrainingSupport.preparePlan(for: model, options: opts))
        let (inputs, targets, mask) = MLXInferenceEngine.distillBatch(rows)
        let (chunkVals, chunkGrads) = valueAndGrad(model: model as Module) { _, arrays in
            [ChunkedVarlenTrainingSupport.prevalidatedTokenLoss(model: model, plan: plan, inputs: arrays[0], targets: arrays[1], mask: arrays[2], isTraining: false)]
        }(model as Module, [inputs, targets, mask])
        #expect(model.training == false)
        let (stockVals, stockGrads) = valueAndGrad(model: model as Module) { _, arrays in
            let logits = model(arrays[0], cache: nil).asType(.float32)
            return [(crossEntropy(logits: logits, targets: arrays[1], reduction: .none) * arrays[2]).sum() / maximum(arrays[2].sum(), 1)]
        }(model as Module, [inputs, targets, mask])
        let chunkFlat = Dictionary(uniqueKeysWithValues: chunkGrads.flattened())
        let stockFlat = Dictionary(uniqueKeysWithValues: stockGrads.flattened())
        eval(chunkVals + stockVals + Array(chunkFlat.values) + Array(stockFlat.values))
        #expect(abs(chunkVals[0].item(Float.self) - stockVals[0].item(Float.self)) < 1e-4)
        for (key, expected) in stockFlat {
            let actual = try #require(chunkFlat[key])
            #expect(abs(actual.asType(.float32) - expected.asType(.float32)).max().item(Float.self) < 1e-4)
        }
    }
}

extension ChunkedCrossEntropyKernelTests {
    static func deterministicTargets(count: Int, vocab: Int, seed: UInt64) -> MLXArray {
        var state = seed | 1
        var out: [Int32] = []
        out.reserveCapacity(count)
        for _ in 0 ..< count {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            out.append(Int32(truncatingIfNeeded: (state >> 16) % UInt64(vocab)))
        }
        return MLXArray(out)
    }

    private static func stockLoss(
        hidden: MLXArray,
        weight: MLXArray,
        bias: MLXArray?,
        targets: MLXArray,
        mask: MLXArray?,
        config: ChunkedCrossEntropyConfig
    ) -> MLXArray {
        stockModuleLoss(
            hidden: hidden,
            projector: { x in
                let raw = x.dtype == weight.dtype
                    ? matmul(x, weight.T)
                    : matmul(x.asType(.float32), weight.asType(.float32).T)
                return bias.map { raw + $0.asType(raw.dtype) } ?? raw
            },
            targets: targets,
            mask: mask,
            config: config
        )
    }

    private static func stockModuleLoss(
        hidden: MLXArray,
        projector: (MLXArray) -> MLXArray,
        targets: MLXArray,
        mask: MLXArray? = nil,
        config: ChunkedCrossEntropyConfig
    ) -> MLXArray {
        var logits = projector(hidden).asType(.float32)
        if let cap = config.softcap, cap > 0 { logits = MLX.tanh(logits / cap) * cap }
        let baseMask = mask ?? MLXArray.ones([targets.size], dtype: .float32)
        let active = MLX.where(targets .== MLXArray(config.ignoreIndex), MLXArray(Float(0)), baseMask)
        let safeT = MLX.where(targets .== MLXArray(config.ignoreIndex), MLXArray.zeros(like: targets), targets)
        var loss = crossEntropy(logits: logits, targets: safeT, reduction: .none)
        if config.zLossWeight > 0 {
            let lse = MLX.logSumExp(logits, axis: -1)
            loss = loss + MLXArray(config.zLossWeight) * lse * lse
        }
        return (loss * active).sum() / MLX.maximum(active.sum(), MLXArray(Float(1)))
    }

    private static func assertGradParity(
        tensors: LinearTriplet,
        targets: MLXArray,
        mask: MLXArray,
        config: ChunkedCrossEntropyConfig,
        tol: Float
    ) {
        let (kVals, kGrads) = MLX.valueAndGrad({ p in
            [ChunkedCrossEntropyKernel.loss(hidden: p[0], weight: p[1], bias: p[2], targets: targets, lossMask: mask, config: config)]
        }, argumentNumbers: [0, 1, 2])([tensors.h, tensors.w, tensors.b])
        let (sVals, sGrads) = MLX.valueAndGrad({ p in
            [stockLoss(hidden: p[0], weight: p[1], bias: p[2], targets: targets, mask: mask, config: config)]
        }, argumentNumbers: [0, 1, 2])([tensors.h, tensors.w, tensors.b])
        eval(kVals + sVals + kGrads + sGrads)
        #expect(abs(kVals[0].item(Float.self) - sVals[0].item(Float.self)) < tol)
        for idx in 0 ..< 3 {
            let diff = abs(kGrads[idx].asType(.float32) - sGrads[idx].asType(.float32)).max().item(Float.self)
            #expect(diff < tol)
        }
    }

    private static func assertRowBadProducesNaN(badHidden: MLXArray) {
        let w = MLXArray([Float](repeating: 0.5, count: 8 * 4), [8, 4])
        let targets = MLXArray([Int32(2)])
        let (lossVals, grads) = MLX.valueAndGrad({ p in
            [ChunkedCrossEntropyKernel.loss(hidden: p[0], weight: p[1], targets: targets)]
        }, argumentNumbers: [0, 1])([badHidden, w])
        eval(lossVals + grads)
        #expect(lossVals[0].item(Float.self).isNaN)
        let hasNaN0 = grads[0].asArray(Float.self).contains(where: { $0.isNaN })
        let hasNaN1 = grads[1].asArray(Float.self).contains(where: { $0.isNaN })
        #expect(hasNaN0)
        #expect(hasNaN1)
    }
}
