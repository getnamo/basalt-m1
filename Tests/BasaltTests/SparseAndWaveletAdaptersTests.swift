import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private enum SparseWaveletTestSupport {
    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func matrixRankDouble(_ matrix: MLXArray, tol: Double = 1e-6) -> Int {
        eval(matrix)
        let rows = matrix.dim(0)
        let cols = matrix.dim(1)
        let flat = matrix.asType(.float32).asArray(Float.self)
        var grid = (0 ..< rows).map { r in
            (0 ..< cols).map { c in Double(flat[r * cols + c]) }
        }
        var rank = 0
        var r = 0
        for c in 0 ..< cols where r < rows {
            var pivot = r
            for i in (r + 1) ..< rows where abs(grid[i][c]) > abs(grid[pivot][c]) {
                pivot = i
            }
            guard abs(grid[pivot][c]) > tol else { continue }
            grid.swapAt(r, pivot)
            let div = grid[r][c]
            for j in c ..< cols { grid[r][j] /= div }
            for i in 0 ..< rows where i != r {
                let factor = grid[i][c]
                if abs(factor) > 0 {
                    for j in c ..< cols { grid[i][j] -= factor * grid[r][j] }
                }
            }
            rank += 1
            r += 1
        }
        return rank
    }

    static func verifyFuseParity(
        model: any LanguageModel,
        prompt: MLXArray,
        trainedLogits: MLXArray,
        trainedGreedy: [Int32],
        exactQuantized: Bool
    ) {
        let expectedByPath: [String: MLXArray] = Dictionary(uniqueKeysWithValues: model.namedModules().compactMap { path, mod in
            guard let ql = mod as? QuantizedLinear, let delta = (mod as? any ParameterEfficientLayer)?.materializeDeltaWeight() else {
                return nil
            }
            return (path, SpectralLoRAMath.baseDenseWeight(of: ql) + delta)
        })
        eval(Array(expectedByPath.values))
        _ = PHMAdapterApplicator.fuse(in: model)
        #expect(!model.namedModules().contains { $0.1 is LoRALayer })
        let fusedLogits = model(prompt, cache: nil).asType(.float32)
        let fusedIds = argMax(fusedLogits, axis: -1).reshaped([-1])
        eval(fusedLogits, fusedIds)
        let allFinite = fusedLogits.asArray(Float.self).allSatisfy(\.isFinite)
        #expect(allFinite)
        if exactQuantized {
            #expect(maxAbsDiff(fusedLogits, trainedLogits) < 1e-4)
            #expect(fusedIds.asArray(Int32.self) == trainedGreedy)
        } else {
            for (path, mod) in model.namedModules() {
                if let expectedW = expectedByPath[path], let ql = mod as? QuantizedLinear {
                    let meanErr = abs(SpectralLoRAMath.baseDenseWeight(of: ql) - expectedW).mean()
                    eval(meanErr)
                    #expect(meanErr.item(Float.self) < 0.05)
                }
            }
        }
    }
}

@Suite(.serialized)
struct SparseAndWaveletAdaptersTests {
    @Test("WaveletTransform2D idwt2D(dwt2D(X)) == X within < 1e-5 for Haar and circular db2")
    func waveletRoundTripParity() throws {
        for family in [WaveletFamily.haar, .db2] {
            for shape in [(2, 2), (16, 16), (32, 32), (24, 48)] {
                let x = withRandomState(MLXRandom.RandomState(seed: UInt64(shape.0 * 100 + shape.1))) {
                    MLXRandom.normal([shape.0, shape.1], dtype: .float32)
                }
                let coeffs = WaveletTransform2D.dwt2D(x, family: family)
                let reconstructed = WaveletTransform2D.idwt2D(coeffs, family: family)
                eval(x, reconstructed)
                #expect(SparseWaveletTestSupport.maxAbsDiff(reconstructed, x) < 1e-5)
            }
        }
    }

    @Test("SHiRA & WaveFT asymptotic full-rank lemma achieves rank 32 on 32x32 matrices")
    func sparseAndWaveletFullRankLemma() throws {
        let base = Linear(32, 32, bias: false)
        let shiraCfg = SparseWeightConfig(kind: .shira, scale: 1.0, seed: 42)
        let shiraMask = SHiRAMath.buildMask(for: base, config: shiraCfg, layerSeed: 42)
        let shira = try SHiRALinear(linear: base, rows: shiraMask.rows, cols: shiraMask.cols, scale: 1.0)
        let sVals = withRandomState(MLXRandom.RandomState(seed: 55)) {
            MLXRandom.normal([shira.sparseValues.size], dtype: .float32)
        }
        shira.update(parameters: .unflattened(["sparse_values": sVals]))
        let shiraRank = SparseWaveletTestSupport.matrixRankDouble(shira.materializeDeltaWeight())
        #expect(shiraRank == 32)

        for family in [WaveletFamily.haar, .db2] {
            let tuning = SparseTuning(wavelet: family)
            let wCfg = SparseWeightConfig(kind: .waveft, scale: 1.0, seed: 77, tuning: tuning)
            let waveft = try WaveFTLinear(linear: base, config: wCfg, layerSeed: 77)
            let wVals = withRandomState(MLXRandom.RandomState(seed: 88)) {
                MLXRandom.normal([waveft.waveCoeffs.size], dtype: .float32)
            }
            waveft.update(parameters: .unflattened(["wave_coeffs": wVals]))
            let wRank = SparseWaveletTestSupport.matrixRankDouble(waveft.materializeDeltaWeight())
            #expect(wRank == 32)
        }
    }

    @Test("Sparse & wavelet bases satisfy step-0 identity, COO schema, and save/load/fuse on Qwen3Small & Gemma4", arguments: [
        AdapterMethod.sparse(SparseWeightConfig(kind: .shira, sparsityCount: 24, scale: 1.0, seed: 13)),
        AdapterMethod.sparse(SparseWeightConfig(kind: .shira, sparsityCount: 24, scale: 1.0, seed: 13, tuning: SparseTuning(maskStrategy: .magnitudeTopK))),
        AdapterMethod.sparse(SparseWeightConfig(kind: .waveft, sparsityCount: 32, scale: 2.0, seed: 19, tuning: SparseTuning(wavelet: .db2))),
        AdapterMethod.sparse(SparseWeightConfig(kind: .fishmask, sparsityRatio: 0.05, scale: 1.0, seed: 23, tuning: SparseTuning(calibrationSamples: 2))),
        AdapterMethod.bitFit(BitFitConfig(mode: .injectMissing)),
    ])
    func sparseWaveletBitFitLifecycle(method: AdapterMethod) throws {
        for (family, quantized) in [(TinyModel.Family.qwen3Small, false), (.gemma4, false), (.qwen3Small, true)] {
            let model = try TinyModel.make(family)
            if quantized {
                quantize(model: model, groupSize: 32, bits: 4) { _, mod in
                    (mod as? Linear)?.shape.1.isMultiple(of: 32) == true
                }
                eval(model)
            }
            let prompt = MLXArray([Int32(2), 6, 11, 17, 25], [1, 5])
            let baseLogits = model(prompt, cache: nil).asType(.float32)
            eval(baseLogits)

            let configured = try MLXInferenceEngine.attachConfiguredAdapter(to: model, layers: [0], method: method)
            let step0Logits = model(prompt, cache: nil).asType(.float32)
            eval(step0Logits)
            #expect(SparseWaveletTestSupport.maxAbsDiff(step0Logits, baseLogits) < 1e-5)

            let targets = MLXArray([Int32(6), 11, 17, 25, 3], [1, 5])
            let mod = model as Module
            eval(mod)
            let lr: Float = quantized ? 5e-4 : 2e-2
            let opt = AdamW(learningRate: lr)
            let step = valueAndGrad(model: mod) { _, arrays in
                [crossEntropy(logits: model(arrays[0], cache: nil).asType(.float32), targets: arrays[1], reduction: .mean)]
            }
            for _ in 0 ..< 3 {
                let (vals, grads) = step(mod, [prompt, targets])
                opt.update(model: mod, gradients: grads)
                eval(mod, opt, vals)
            }
            let trainedLogits = model(prompt, cache: nil).asType(.float32)
            let trainedIds = argMax(trainedLogits, axis: -1).reshaped([-1])
            eval(trainedLogits, trainedIds)
            let trainedGreedy = trainedIds.asArray(Int32.self)

            let dir = FileManager.default.temporaryDirectory.appending(component: "sparse-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: dir) }
            try MLXInferenceEngine.saveConfiguredAdapter(configured, model: model, to: dir)
            let savedArrays = try MLX.loadArrays(url: dir.appending(component: "adapters.safetensors"))
            if let kind = method.sparseConfig?.kind, kind == .shira || kind == .fishmask {
                #expect(savedArrays.keys.contains { $0.hasSuffix(".sparse_rows") })
                #expect(savedArrays.keys.contains { $0.hasSuffix(".sparse_cols") })
                #expect(savedArrays.keys.contains { $0.hasSuffix(".sparse_values") })
            }

            _ = PHMAdapterApplicator.revert(in: model)
            let revertedLogits = model(prompt, cache: nil).asType(.float32)
            eval(revertedLogits)
            #expect(SparseWaveletTestSupport.maxAbsDiff(revertedLogits, baseLogits) == 0.0)

            let loaded = try GenericBasisAdapterContainer.from(directory: dir)
            try model.load(adapter: loaded)
            let reloadedLogits = model(prompt, cache: nil).asType(.float32)
            eval(reloadedLogits)
            #expect(SparseWaveletTestSupport.maxAbsDiff(reloadedLogits, trainedLogits) < 1e-4)

            SparseWaveletTestSupport.verifyFuseParity(
                model: model,
                prompt: prompt,
                trainedLogits: trainedLogits,
                trainedGreedy: trainedGreedy,
                exactQuantized: !quantized || method.fineTuneType == "bitfit"
            )
        }
    }

    @Test("BitFit existingOnly refuses bias-free Qwen3Small cleanly & succeeds on bias-bearing Linear")
    func bitfitModesBehavior() throws {
        let model = try TinyModel.make(.qwen3Small)
        #expect(throws: BasaltError.self) {
            _ = try PHMAdapterApplicator.apply(
                to: model,
                spec: AdapterSpec(method: .bitFit(BitFitConfig(mode: .existingOnly)), layers: [0])
            )
        }
        #expect(!model.namedModules().contains { $0.1 is LoRALayer })

        let biased = Linear(8, 6, bias: true)
        let bitfit = try BitFitLinear(linear: biased, config: BitFitConfig(mode: .existingOnly))
        bitfit.update(parameters: .unflattened(["delta_bias": MLXArray([Float](repeating: 0.25, count: 6))]))
        let fused = try #require(bitfit.fused() as? Linear)
        #expect(fused.bias != nil)
        let reverted = try #require(bitfit.reverted() as? Linear)
        #expect(reverted.bias != nil)

        let biasFree = Linear(8, 6, bias: false)
        let injected = try BitFitLinear(linear: biasFree, config: BitFitConfig(mode: .injectMissing))
        let revertedNoBias = try #require(injected.reverted() as? Linear)
        #expect(revertedNoBias.bias == nil)
    }

    @Test("Diff Pruning L0 penalty reduces active fraction, exports compact sparse COO only, and enforces kebab-case CLI & RAM guard")
    func diffPruningL0AndCompactExport() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tuning = SparseTuning(l0Weight: 2.0, allowAllLayers: true)
        let method = AdapterMethod.sparse(SparseWeightConfig(kind: .diffPruning, scale: 1.0, tuning: tuning))
        let configured = try MLXInferenceEngine.attachConfiguredAdapter(to: model, layers: [0], method: method)

        let initExpected = DiffPruningMath.l0Loss(in: model as Module).item(Float.self)
        let rows = [DistillRow(tokens: [2, 7, 13, 19, 23], promptCount: 1)]
        let opt = TrainingOptimizerFactory.make(options: TrainingOptimizerOptions(kind: .adamw), learningRate: 0.2)
        for step in 0 ..< 8 {
            _ = try MLXInferenceEngine.distillStepMonitored(
                rows, index: step, batchSize: 1, optimizer: opt, model: model, monitor: TrainingStabilityMonitor()
            )
        }
        let afterExpected = DiffPruningMath.l0Loss(in: model as Module).item(Float.self)
        #expect(afterExpected < initExpected)

        let dir = FileManager.default.temporaryDirectory.appending(component: "diffprune-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try MLXInferenceEngine.saveConfiguredAdapter(configured, model: model, to: dir)
        let saved = try MLX.loadArrays(url: dir.appending(component: "adapters.safetensors"))
        #expect(!saved.keys.contains { $0.contains("diff_delta") || $0.contains("log_alpha") })
        #expect(saved.keys.contains { $0.hasSuffix(".sparse_rows") })
        #expect(saved.keys.contains { $0.hasSuffix(".sparse_values") })

        _ = PHMAdapterApplicator.revert(in: model)
        let loaded = try GenericBasisAdapterContainer.from(directory: dir)
        try model.load(adapter: loaded)
        #expect(model.namedModules().contains { $0.1 is SHiRALinear })

        let parsedKebab = try TrainSubcommand.parse(["tiny-model", "--dataset", "nemotron:math", "--adapter-method", "diff-pruning"])
        let resolvedKebab = try parsedKebab.adapter.resolveMethod(fallbackRank: 16, basisOptions: parsedKebab.basisOptions)
        #expect(resolvedKebab?.fineTuneType == "diff_pruning")

        let parsedSnake = try TrainSubcommand.parse(["tiny-model", "--dataset", "nemotron:math", "--adapter-method", "diff_pruning"])
        #expect(throws: ValidationError.self) {
            _ = try parsedSnake.adapter.resolveMethod(fallbackRank: 16, basisOptions: parsedSnake.basisOptions)
        }
    }
}

extension SparseAndWaveletAdaptersTests {
    @Test("FishMask excludes non-selected coordinates from trainable gradients & preserves sparse mask on checkpoint")
    func fishMaskZeroGradExclusionAndCheckpoint() throws {
        let model = try TinyModel.make(.qwen3Small)
        let method = AdapterMethod.sparse(SparseWeightConfig(kind: .fishmask, sparsityCount: 16, scale: 1.0, seed: 5))
        let targetCount = try PHMAdapterApplicator.projectionDims(in: model, spec: AdapterSpec(method: method, layers: [0])).count
        _ = try MLXInferenceEngine.attachConfiguredAdapter(
            to: model,
            layers: [0],
            method: method,
            calibrationBatches: [MLXArray([Int32(2), 5, 9, 14, 21], [1, 5])]
        )
        let trainableKeys = Set(model.trainableParameters().flattened().map(\.0))
        #expect(!trainableKeys.isEmpty)
        #expect(trainableKeys.allSatisfy { $0.hasSuffix(".sparse_values") })

        var totalSelected = 0
        var savedMasks: [String: (rows: MLXArray, cols: MLXArray)] = [:]
        for (path, mod) in (model as Module).leafModules().flattened() {
            if let shira = mod as? SHiRALinear {
                totalSelected += shira.rowIdx.size
                #expect(shira.sparseValues.size == shira.rowIdx.size)
                savedMasks[path] = (rows: shira.rowIdx, cols: shira.colIdx)
            }
        }
        #expect(totalSelected > 0 && totalSelected <= targetCount * 16)

        let opt = TrainingOptimizerFactory.make(options: TrainingOptimizerOptions(kind: .adamw), learningRate: 1e-2)
        var state = AdapterState(optimizer: opt)
        state.weights = model.trainableParameters().flattened()
        state.sparseMasks = savedMasks
        let ckptDir = FileManager.default.temporaryDirectory.appending(component: "fishmask-ckpt-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: ckptDir) }
        try FileManager.default.createDirectory(at: ckptDir, withIntermediateDirectories: true)
        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: "inline"))
        req.method = method
        try AdapterCheckpoint.write(state, AdapterProgress(req, model: "qwen3-small", data: "h", layerCount: 1), to: ckptDir)
        var restored = AdapterState(optimizer: opt)
        try AdapterCheckpoint.restore(&restored, from: ckptDir, trainable: Dictionary(uniqueKeysWithValues: state.weights.map { ($0.0, $0.1.shape) }))
        #expect(restored.sparseMasks.count == savedMasks.count)
    }

    @MainActor
    @Test("DiffPruning enforces RAM guard and ConvertModelSheet adapter draft & UI render work cleanly (#546)")
    func diffPruningMemoryGuardAndConvertSheetRender() throws {
        let model = try TinyModel.make(.qwen3Small)
        let req = DenseMemoryRequest(
            methodName: "diff_pruning",
            allowFlag: "diff-pruning-allow-all-layers",
            bytesPerWeight: 24,
            hasExplicitLayers: false,
            allowAllLayers: false,
            availableBytesOverride: 24 * (1 << 30)
        )
        #expect(throws: BasaltError.self) {
            try BasisLayerSupport.validateDenseMemory(
                req,
                modelLinearWeights: 10_000_000_000,
                adaptedTargets: Array(repeating: (3840, 4096), count: 48)
            )
        }
        #expect(model.namedModules().allSatisfy { !($0.1 is LoRALayer) })

        var state = LibraryState()
        var draft = ConversionDraft(sourceId: "ai-sage/GigaEdge-LLM", sourceBytes: 4_000_000_000)
        draft.adapterRepoId = "local/waveft-adapter"
        #expect(ConvertModelSheet.isValidOptionalAdapter(draft.adapterRepoId))
        state.convertDraft = draft
        let env = LibraryEnvironment(client: { nil }, savePending: { _ in })
        let store = LibraryStore(state, reduce: LibraryReducer.reduce, handle: LibraryEffects.handler(env))
        for variant in [TraitVariant.lightStandard, .darkStandard, .darkRussian] {
            let bmp = try OffscreenSceneRenderer.render(
                ConvertModelSheet(store: store),
                spec: .init(id: .libraryMixed, width: 580, height: 700),
                variant: variant
            )
            #expect(bmp.width == 1_160 && bmp.height == 1_400 && !bmp.png.isEmpty)
        }
    }

    @Test("Raon1 4-bit hybrid RDA+MLA trains cleanly from eval mode with BitFit, VeRA, and FishMask")
    func raon1HybridEvalModeTrainingAndFishMask() throws {
        let model = try TinyModel.make(.raon1Nano)
        quantize(model: model, groupSize: 32, bits: 4) { _, mod in
            (mod as? Linear).map { $0.shape.1.isMultiple(of: 32) } ?? false
        }
        eval(model)
        model.train(false)
        let rows = [
            DistillRow(tokens: [1, 2, 3, 4, 5, 6], promptCount: 2),
            DistillRow(tokens: [7, 8, 9, 10, 11, 12], promptCount: 2),
        ]
        let cal = [MLXArray([Int32(1), 2, 3, 4, 5]).reshaped([1, 5])]
        let methods: [AdapterMethod] = [
            .bitFit(BitFitConfig(mode: .injectMissing)),
            .vera(VeRAConfig(rank: 4)),
            .sparse(SparseWeightConfig(kind: .fishmask, sparsityCount: 16, scale: 1.0, seed: 5)),
        ]
        for method in methods {
            let spec = AdapterSpec(method: method, layers: [0])
            let opt = TrainingOptimizerFactory.make(options: TrainingOptimizerOptions(kind: .adamw), learningRate: 1e-3)
            _ = try PHMAdapterApplicator.applyAlternative(
                to: model,
                spec: spec,
                context: AlternativeApplyContext(calibrationBatches: cal)
            )
            defer { _ = PHMAdapterApplicator.revert(in: model) }
            let (out, _) = try MLXInferenceEngine.distillStepTracked(
                rows,
                batch: DistillBatchSlice(index: 0, size: 2),
                adaLoRA: AdaLoRAStepContext(),
                optimizer: opt,
                model: model,
                monitor: TrainingStabilityMonitor()
            )
            #expect(out.loss.isFinite && out.loss > 0)
            #expect(model.training == false)
        }
    }
}
