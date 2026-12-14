import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltAppCore
@testable import BasaltCore
@testable import BasaltInference

@Suite("Format A macaq-lv universal converter target, MACaQRefiner/MoERW conversion, and strict reload (#929, #546)", .serialized)
struct MACaQLearnedLevelsConverterTests {
    @Test("QuantizationTarget, MACaQTargetMode, and ConversionDraft parse and round-trip macaq-lv specs (#929, #546)")
    func targetParsingAndAppDraft() throws {
        #expect(try QuantizationTarget.parse("macaq-lv") == .macaqLearnedLevels(groupSize: 64))
        #expect(try QuantizationTarget.parse("macaq-lv:32") == .macaqLearnedLevels(groupSize: 32))
        #expect(try QuantizationTarget.parse("macaq-lv:4:64") == .macaqLearnedLevels(groupSize: 64))
        #expect(try QuantizationTarget.parse("macaq-lv:4:128") == .macaqLearnedLevels(groupSize: 128))
        #expect(QuantizationTarget.macaqLearnedLevels(groupSize: 64).specString == "macaq-lv:4:64")
        #expect(QuantizationTarget.macaqLearnedLevels(groupSize: 64).suggestedTag == "MACaQ-LV-g64")
        #expect(QuantizationTarget.standardCatalogSpecs.contains("macaq-lv:4:64"))
        #expect(try MACaQTargetMode.parse("lv:4:64") == .learnedLevels(groupSize: 64))
        #expect(try MACaQTargetMode.parse("macaq-lv:32") == .learnedLevels(groupSize: 32))

        var draft = ConversionDraft(sourceId: "goodmai/demo-bf16", sourceBytes: 1_000_000)
        draft.bits = 2
        draft.family = .macaqLearnedLevels
        draft.groupSize = 64
        draft.hadamardBlock = 32
        #expect(draft.supportedBits == [4])
        #expect(draft.resolvedTarget == .macaqLearnedLevels(groupSize: 64))
        let req = draft.toRequest()
        #expect(req.target == .macaqLearnedLevels(groupSize: 64))
        #expect(req.hadamardBlock == 32)
        #expect(!req.pvTune)
    }

    @Test("LearnedLevelsMetal.quantizeWithFlipRefine matches PVCodeGrid.packCodes nibble order and reconstructs weights accurately (#929)")
    func flipRefineNibbleOrderAndAccuracy() {
        let rows = 64
        let cols = 128
        let values = (0 ..< rows * cols).map { sin(Float($0 * 13 + 7) * 0.019) * 0.45 }
        let w = MLXArray(values, [rows, cols])
        let h = eye(cols, dtype: .float32)
        let lv = LearnedLevelsMetal.quantizeWithFlipRefine(frame: (weight: w, hessian: h), groupSize: 32, maxIters: 4)
        let levels = lv.packed.levels!
        let packed = LearnedLevelsWeights(
            codes: lv.packed.weight, scales: lv.packed.scales, biases: lv.packed.biases,
            levels: levels, groupSize: 32)
        let reconstructed = LearnedLevelsMetal.dequantized(packed).asType(.float32)
        eval(reconstructed)
        let relRMSE = sqrt(mean((reconstructed - w) * (reconstructed - w))).item(Float.self)
            / sqrt(mean(w * w)).item(Float.self)
        #expect(relRMSE.isFinite && relRMSE < 0.08, "learned-levels flip-refine relRMSE=\(relRMSE)")
    }

    @Test("MACaQRefiner.quantizeModel with .learnedLevels matches bf16 TinyModel(.qwen3) within affine-4bit error and reloads strictly (#929, #228)")
    func convertAndStrictReloadDense() throws {
        let tokens = MLXArray([Int32(5), 19, 42, 7])[.newAxis]
        let cal: [[Int32]] = [[5, 19, 42, 7, 88, 13, 64, 21], [11, 22, 33, 44, 55, 66, 77, 88]]
        var cfg = MACaQConfig()
        cfg.hadamardBlock = 32
        cfg.maxFlipIterations = 4

        let model = try TinyModel.make(.qwen3)
        model.train(false)
        let origLogits = model(tokens, cache: nil).asType(.float32)
        eval(origLogits)

        let affineModel = try TinyModel.make(.qwen3)
        _ = try MACaQRefiner.quantizeModel(
            affineModel, targetMode: .affine(bits: 4, groupSize: 32), calibrationTokenBatches: cal, config: cfg)
        affineModel.train(false)
        let affineLogits = affineModel(tokens, cache: nil).asType(.float32)
        eval(affineLogits)
        let affineMAE = mean(abs(affineLogits - origLogits)).item(Float.self)

        let (summary, manifest) = try MACaQRefiner.quantizeModel(
            model, targetMode: .learnedLevels(groupSize: 32), calibrationTokenBatches: cal, config: cfg)
        #expect(summary.refinedLayers > 0)
        #expect(!manifest.isEmpty)
        let allLV = manifest.values.allSatisfy { spec in spec.levels == true && spec.bits == 4 && spec.groupSize == 32 }
        #expect(allLV)

        model.train(false)
        let refLogits = model(tokens, cache: nil).asType(.float32)
        eval(refLogits)
        let lvMAE = mean(abs(refLogits - origLogits)).item(Float.self)
        #expect(lvMAE.isFinite && lvMAE <= affineMAE * 1.25 + 0.05, "lvMAE=\(lvMAE) vs affineMAE=\(affineMAE)")

        let reloaded = try TinyModel.make(.qwen3)
        try MACaQNativeLoader.install(manifest, in: reloaded)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try reloaded.update(parameters: ModuleParameters.unflattened(flat), verify: .all)
        reloaded.train(false)
        let gotLogits = reloaded(tokens, cache: nil).asType(.float32)
        eval(gotLogits)
        let gap = abs(gotLogits - refLogits).max().item(Float.self)
        #expect(gap < 1e-4, "macaq-lv dense reload max logit gap \(gap)")
        #expect(argMax(gotLogits, axis: -1).asArray(Int32.self) == argMax(refLogits, axis: -1).asArray(Int32.self))
    }

    @Test("MACaQRefiner and MoERWPipeline with .learnedLevels preserve per_expert_levels on TinyModel(.qwen3Moe), match bf16 within bound, and reload strictly (#929, #228)")
    func convertAndStrictReloadMoEAndMoERW() throws {
        let tokens = MLXArray([Int32(5), 19, 42, 7])[.newAxis]
        let cal: [[Int32]] = [[5, 19, 42, 7, 88, 13, 64, 21]]
        var cfg = MACaQConfig()
        cfg.hadamardBlock = 32
        cfg.maxFlipIterations = 1

        let baseline = try TinyModel.make(.qwen3Moe)
        baseline.train(false)
        let origLogits = baseline(tokens, cache: nil).asType(.float32)
        eval(origLogits)

        let affineMoE = try TinyModel.make(.qwen3Moe)
        _ = try MACaQRefiner.quantizeModel(
            affineMoE, targetMode: .affine(bits: 4, groupSize: 32), calibrationTokenBatches: cal, config: cfg)
        affineMoE.train(false)
        let affineMAE = mean(abs(affineMoE(tokens, cache: nil).asType(.float32) - origLogits)).item(Float.self)

        for useMoERW in [false, true] {
            let model = try TinyModel.make(.qwen3Moe)
            let (summary, manifest) = useMoERW
                ? try MoERWPipeline.quantizeUniformMACaQ(
                    model, targetMode: .learnedLevels(groupSize: 32), batches: cal,
                    estimator: MoERouterWeightedHessian(), config: cfg, onStep: nil)
                : try MACaQRefiner.quantizeModel(
                    model, targetMode: .learnedLevels(groupSize: 32), calibrationTokenBatches: cal, config: cfg)
            #expect(summary.refinedLayers > 0)
            let everyLayerUsesLevels = manifest.values.allSatisfy { spec in spec.levels == true || spec.perExpertLevels == true }
            #expect(everyLayerUsesLevels)
            #expect(manifest.values.contains { $0.perExpertLevels == true })

            model.train(false)
            let refLogits = model(tokens, cache: nil).asType(.float32)
            eval(refLogits)
            let lvMAE = mean(abs(refLogits - origLogits)).item(Float.self)
            #expect(lvMAE.isFinite && lvMAE <= affineMAE * 1.35 + 0.05, "useMoERW=\(useMoERW) lvMAE=\(lvMAE) affineMAE=\(affineMAE)")

            let reloaded = try TinyModel.make(.qwen3Moe)
            try MACaQNativeLoader.install(manifest, in: reloaded)
            let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
            try reloaded.update(parameters: ModuleParameters.unflattened(flat), verify: .all)
            reloaded.train(false)
            let gotLogits = reloaded(tokens, cache: nil).asType(.float32)
            eval(gotLogits)
            let gap = abs(gotLogits - refLogits).max().item(Float.self)
            #expect(gap < 1e-4, "useMoERW=\(useMoERW) reload gap \(gap)")
            #expect(argMax(gotLogits, axis: -1).asArray(Int32.self) == argMax(refLogits, axis: -1).asArray(Int32.self))
        }
    }

    @Test("DiTBlockQuantizer refuses macaq-lv instead of silently downgrading to affine (#929)")
    func ditRefusesLearnedLevels() {
        let tmp = FileManager.default.temporaryDirectory
        #expect(throws: BasaltError.self) {
            _ = try DiTBlockQuantizer.convertMACaQDirectory(
                source: tmp, output: tmp.appendingPathComponent("dit-lv-out-\(UUID().uuidString)"),
                targetMode: .learnedLevels(groupSize: 64))
        }
    }
}
