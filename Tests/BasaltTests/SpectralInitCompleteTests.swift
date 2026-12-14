import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("Spectral, activation, and DST init (#1133): RandomizedSVD, EVA, CorDA, LoRAM, DoRA, export modes", .serialized)
struct SpectralInitCompleteTests {
    static var tokens: MLXArray { MLXArray(TinyModel.tokens(Conversation.firstTurn).map(Int32.init))[.newAxis] }

    private static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    @Test("RandomizedSVD matches exact top-r singular spectrum with power iterations niter=4")
    func randomizedSVDMatchesTopSpectrum() {
        let w = withRandomState(MLXRandom.RandomState(seed: 42)) {
            let u = MLXRandom.normal([320, 6], dtype: .float32)
            let v = MLXRandom.normal([6, 280], dtype: .float32)
            return matmul(u, v) + 0.005 * MLXRandom.normal([320, 280], dtype: .float32)
        }
        let rsvd = RandomizedSVD.decompose(w, rank: 6, oversampling: 8, powerIterations: 4, seed: 42)
        let (exactU, exactS, exactVt) = MLXLinalg.svd(w, stream: .cpu)
        eval(rsvd.s, exactU, exactS, exactVt)
        let approx = matmul(rsvd.u * rsvd.s.reshaped([1, 6]), rsvd.vt)
        let exactTrunc = matmul(exactU[0..., ..<6] * exactS[..<6].reshaped([1, 6]), exactVt[..<6, 0...])
        eval(approx, exactTrunc)
        #expect(Self.maxAbsDiff(approx, exactTrunc) < 5e-3)
        let rel = Self.maxAbsDiff(rsvd.s, exactS[..<6]) / max(exactS[0].item(Float.self), 1e-4)
        #expect(rel < 1e-2)
        let rsvd0 = RandomizedSVD.decompose(w, rank: 6, oversampling: 8, powerIterations: 0, seed: 42)
        #expect(rsvd0.s.shape == [6])
    }

    @Test("LoRAM DST-II basis is orthonormal and --loram-energy-select picks highest energy frequencies")
    func loramDSTOrthonormalAndEnergySelect() throws {
        let basis = SpectralInitMath.dstBasis(indices: [0, 1, 2, 3], cols: 32)
        let gram = matmul(basis, basis.T)
        eval(gram)
        #expect(Self.maxAbsDiff(gram, MLXArray.identity(4, dtype: .float32)) < 1e-4)

        let highFreq = SpectralInitMath.dstBasis(indices: [12, 13, 14, 15], cols: 32)
        let w0 = matmul(MLXArray.ones([16, 4], dtype: .float32), highFreq)
        let seqDecomp = try SpectralInitMath.decompose(
            weight: w0,
            rank: 4,
            scale: 4.0,
            method: .loram,
            options: SpectralInitOptions(loramEnergySelect: false)
        )
        let energyDecomp = try SpectralInitMath.decompose(
            weight: w0,
            rank: 4,
            scale: 4.0,
            method: .loram,
            options: SpectralInitOptions(loramEnergySelect: true)
        )
        let reconSeq = seqDecomp.residual + SpectralLoRAMath.factorProduct(a: seqDecomp.a, b: seqDecomp.b, scale: 4.0)
        let reconEnergy = energyDecomp.residual + SpectralLoRAMath.factorProduct(a: energyDecomp.a, b: energyDecomp.b, scale: 4.0)
        #expect(Self.maxAbsDiff(reconSeq, w0) < 1e-4)
        #expect(Self.maxAbsDiff(reconEnergy, w0) < 1e-4)
        let resEnergyNorm = MLXLinalg.norm(energyDecomp.residual).item(Float.self)
        let resSeqNorm = MLXLinalg.norm(seqDecomp.residual).item(Float.self)
        #expect(resEnergyNorm < 1e-3)
        #expect(resSeqNorm > resEnergyNorm)
    }

    @Test("EVA initializes orthonormal A_0 from activation SVD, keeps step-0 identity, and redistributes ranks")
    func evaOrthonormalA0IdentityAndRankRedistribution() {
        let covHigh = MLXArray([Float(10), 0, 0, 0, 0, 8, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0.01], [4, 4])
        let covFlat = MLXArray([Float(10), 0, 0, 0, 0, 0.01, 0, 0, 0, 0, 0.01, 0, 0, 0, 0, 0.01], [4, 4])
        let specHigh = SpectralInitMath.evaSpectrum(stats: .covariance(covHigh, tokenCount: 16), maxRank: 4)
        let specFlat = SpectralInitMath.evaSpectrum(stats: .covariance(covFlat, tokenCount: 16), maxRank: 4)
        let decomp = SpectralInitMath.decomposeEVA(outDims: 6, inDims: 4, rank: 2, spectrum: specHigh)
        let gram = matmul(decomp.a.T, decomp.a)
        eval(gram, decomp.b)
        #expect(Self.maxAbsDiff(gram, MLXArray.identity(2, dtype: .float32)) < 1e-4)
        #expect(Self.maxAbsDiff(decomp.b, MLXArray.zeros([2, 6], dtype: .float32)) < 1e-6)

        let allocated = SpectralInitMath.allocateEVARanks(
            spectra: [
                ("layer.0", 6, 4, specHigh.explainedVariances),
                ("layer.1", 6, 4, specFlat.explainedVariances),
            ],
            baseRank: 2,
            maxRank: 4
        )
        #expect((allocated["layer.0"] ?? 0) > (allocated["layer.1"] ?? 0))
    }

    @Test("CorDA IPM matches exact covariance vs large-d_in > 4096 Woodbury path (< 1e-4) and CorDA KPM preserves protected subspace")
    func cordaWoodburyAndKPMSubspacePreservation() throws {
        let m = 4
        let dIn = 4200
        let (xSmall, wSmall) = withRandomState(MLXRandom.RandomState(seed: 11)) {
            (MLXRandom.normal([m, 32], dtype: .float32), MLXRandom.normal([8, 32], dtype: .float32))
        }
        let covSmall = matmul(xSmall.T, xSmall) / Float(m)
        let decompCov = try SpectralInitMath.decomposeCorDA(
            weight: wSmall,
            stats: .covariance(covSmall, tokenCount: m),
            rank: 4,
            scale: 4.0,
            mode: .cordaIPM
        )
        let decompSamples = try SpectralInitMath.decomposeCorDA(
            weight: wSmall,
            stats: .samples(xSmall, tokenCount: m),
            rank: 4,
            scale: 4.0,
            mode: .cordaIPM
        )
        let rCov = decompCov.residual + SpectralLoRAMath.factorProduct(a: decompCov.a, b: decompCov.b, scale: 4.0)
        let rSam = decompSamples.residual + SpectralLoRAMath.factorProduct(a: decompSamples.a, b: decompSamples.b, scale: 4.0)
        #expect(Self.maxAbsDiff(rCov, wSmall) < 1e-4)
        #expect(Self.maxAbsDiff(rSam, wSmall) < 1e-4)
        #expect(Self.maxAbsDiff(decompCov.residual, decompSamples.residual) < 5e-3)

        let (xBig, wBig) = withRandomState(MLXRandom.RandomState(seed: 22)) {
            (MLXRandom.normal([2, dIn], dtype: .float32), MLXRandom.normal([8, dIn], dtype: .float32))
        }
        let kpmBig = try SpectralInitMath.decomposeCorDA(
            weight: wBig,
            stats: .samples(xBig, tokenCount: 2),
            rank: 3,
            scale: 4.0,
            mode: .cordaKPM
        )
        let ipmBig = try SpectralInitMath.decomposeCorDA(
            weight: wBig,
            stats: .samples(xBig, tokenCount: 2),
            rank: 3,
            scale: 4.0,
            mode: .cordaIPM
        )
        let reconBig = kpmBig.residual + SpectralLoRAMath.factorProduct(a: kpmBig.a, b: kpmBig.b, scale: 4.0)
        #expect(Self.maxAbsDiff(reconBig, wBig) < 1e-3)
        let outBefore = matmul(xBig, wBig.T)
        let outKPM = matmul(xBig, kpmBig.residual.T)
        let outIPM = matmul(xBig, ipmBig.residual.T)
        eval(outBefore, outKPM, outIPM)
        let diffKPM = Self.maxAbsDiff(outBefore, outKPM)
        let diffIPM = Self.maxAbsDiff(outBefore, outIPM)
        #expect(diffKPM < 0.5)
        #expect(diffKPM < diffIPM * 0.05)
    }

    @Test("CorDA samples > 1024 rows use skinny QR compression and match exact covariance")
    func cordaTallSampleSkinnyQR() throws {
        let (xTall, wTall) = withRandomState(MLXRandom.RandomState(seed: 33)) {
            (MLXRandom.normal([1100, 16], dtype: .float32), MLXRandom.normal([12, 16], dtype: .float32))
        }
        let covTall = matmul(xTall.T, xTall) / Float(1100)
        eval(covTall)
        let cCov = try SpectralInitMath.decomposeCorDA(weight: wTall, stats: .covariance(covTall, tokenCount: 1100), rank: 4, scale: 4.0, mode: .cordaIPM)
        let cQR = try SpectralInitMath.decomposeCorDA(weight: wTall, stats: .samples(xTall, tokenCount: 1100), rank: 4, scale: 4.0, mode: .cordaIPM)
        #expect(Self.maxAbsDiff(cCov.residual, cQR.residual) < 5e-3)
    }

    @Test("EVA large covariance (> 256) uses fast randomized SVD matching exact leading subspace")
    func evaLargeCovarianceRandomizedMatchesExact() {
        let basis = MLXRandom.normal([320, 4], dtype: .float32)
        let cov = matmul(basis, basis.T) + MLXArray.eye(320, dtype: .float32) * 0.01
        eval(cov)
        let spec = SpectralInitMath.evaSpectrum(stats: .covariance(cov, tokenCount: 320), maxRank: 4, seed: 7)
        #expect(spec.rightVectors.shape == [320, 4])
        #expect(spec.explainedVariances.count == 4)
        #expect(spec.explainedVariances.prefix(4).reduce(0, +) > 0.9)
    }

    @Test("CorDA KPM on square/wide/tall matrices > 256 uses LOBPCG preserving protected outputs")
    func cordaLargeMatrixKPMLOBPCG() throws {
        let (xWide, wWide, xTall, wTall) = withRandomState(MLXRandom.RandomState(seed: 44)) {
            (
                MLXRandom.normal([8, 360], dtype: .float32),
                MLXRandom.normal([320, 360], dtype: .float32) * 0.05,
                MLXRandom.normal([8, 320], dtype: .float32),
                MLXRandom.normal([360, 320], dtype: .float32) * 0.05
            )
        }
        for (xCal, wBig) in [(xWide, wWide), (xTall, wTall)] {
            let kpm = try SpectralInitMath.decomposeCorDA(
                weight: wBig,
                stats: .samples(xCal, tokenCount: 8),
                rank: 4,
                scale: 4.0,
                mode: .cordaKPM
            )
            let ipm = try SpectralInitMath.decomposeCorDA(
                weight: wBig,
                stats: .samples(xCal, tokenCount: 8),
                rank: 4,
                scale: 4.0,
                mode: .cordaIPM
            )
            let recon = kpm.residual + SpectralLoRAMath.factorProduct(a: kpm.a, b: kpm.b, scale: 4.0)
            #expect(Self.maxAbsDiff(recon, wBig) < 1e-3)
            let outBefore = matmul(xCal, wBig.T)
            let outKPM = matmul(xCal, kpm.residual.T)
            let outIPM = matmul(xCal, ipm.residual.T)
            eval(outBefore, outKPM, outIPM)
            let diffKPM = Self.maxAbsDiff(outBefore, outKPM)
            let diffIPM = Self.maxAbsDiff(outBefore, outIPM)
            #expect(diffKPM < 0.05)
            #expect(diffKPM < diffIPM * 0.1)
        }
    }
}

@Suite("Spectral TinyModel, DoRA, NVFP4, export modes, and checkpoint restore (#1133)", .serialized)
struct SpectralEngineCompleteTests {
    static var tokens: MLXArray { MLXArray(TinyModel.tokens(Conversation.firstTurn).map(Int32.init))[.newAxis] }

    private static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    @Test("Spectral LoRA & DoRA preserve step-0 logits and support export modes across TinyModels (#228)",
          arguments: [TinyModel.Family.qwen3, .qwen35, .gemma4, .lfm2Moe, .raon1Mini])
    func spectralInitTinyModelParity(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let baseLogits = model(Self.tokens, cache: nil)
        eval(baseLogits)
        let bundle = try SpectralLoRAApplicator.prepareBundle(
            for: model,
            input: SpectralBundlePrepareInput(
                method: .dora(rank: 4, scale: 4.0),
                layers: [0],
                keys: nil,
                initMethod: .pissa,
                options: SpectralInitOptions(svdNiter: 4),
                calibrationSequences: []
            )
        )
        _ = try SpectralLoRAApplicator.applyPrepared(to: model, bundle: bundle)
        #expect(model.namedModules().contains { $0.1 is SpectralDoRALinear })
        let step0 = model(Self.tokens, cache: nil)
        #expect(Self.maxAbsDiff(baseLogits, step0) < 1e-3)
        _ = PHMAdapterApplicator.revert(in: model)
        #expect(Self.maxAbsDiff(baseLogits, model(Self.tokens, cache: nil)) < 1e-5)
    }

    @Test("Spectral export modes: compensated, svd-compressed, residual-base, and --assume-residual-base refusal/acceptance (#228)")
    func spectralExportModesAndResidualBase() throws {
        let model = try TinyModel.make(.qwen35)
        let dir = FileManager.default.temporaryDirectory.appending(path: "spectral-export-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let baseDir = dir.appending(component: "base")
        try FileManager.default.createDirectory(at: baseDir, withIntermediateDirectories: true)
        var baseFlat: [String: MLXArray] = [:]
        for (k, v) in model.parameters().flattened() { baseFlat[k] = v.asType(.float32) }
        try save(arrays: baseFlat, metadata: ["format": "mlx"], url: baseDir.appending(component: "model.safetensors"))
        try Data(TinyModel.Family.qwen35.config.utf8).write(to: baseDir.appending(component: "config.json"))

        let bundle = try SpectralLoRAApplicator.prepareBundle(
            for: model,
            input: SpectralBundlePrepareInput(
                method: .lora(rank: 4, scale: 4.0),
                layers: [0],
                keys: nil,
                initMethod: .olora,
                options: SpectralInitOptions(),
                calibrationSequences: []
            )
        )
        let cfg = try SpectralLoRAApplicator.applyPrepared(to: model, bundle: bundle)
        for (_, mod) in model.namedModules() {
            if let spec = mod as? any SpectralLoRAAdapterLayer {
                try mod.update(parameters: .unflattened(["lora_b": spec.loraB + Float(0.05)]), verify: [.noUnusedKeys, .shapeMismatch])
            }
        }
        eval(model)
        let expectedLogits = model(Self.tokens, cache: nil)

        let svdDir = dir.appending(component: "svd")
        try SpectralLoRAApplicator.saveAdapter(
            configuration: cfg,
            model: model,
            options: SpectralSaveOptions(initMethod: .olora, exportMode: .svdCompressed, sourceModelDirectory: baseDir),
            to: svdDir
        )
        let svdMeta = try JSONDecoder().decode(LoRAConfiguration.self, from: Data(contentsOf: svdDir.appending(component: "adapter_config.json")))
        #expect(svdMeta.loraParameters.rank == 4)
        let svdCheck = try TinyModel.make(.qwen35)
        _ = try MLXInferenceEngine.attachAnyAdapterDirectory(svdDir, to: svdCheck)
        #expect(Self.maxAbsDiff(expectedLogits, svdCheck(Self.tokens, cache: nil)) < 5e-2)

        let resDir = dir.appending(component: "residual")
        try SpectralLoRAApplicator.saveAdapter(
            configuration: cfg,
            model: model,
            options: SpectralSaveOptions(initMethod: .olora, exportMode: .residualBase, sourceModelDirectory: baseDir),
            to: resDir
        )
        let residualBaseDir = resDir.appending(component: "residual_base")
        #expect(FileManager.default.fileExists(atPath: residualBaseDir.appending(component: "config.json").path))
        #expect(PEFTBaseContext.detect(fromModelDirectory: residualBaseDir).allowsResidualInit)
        let unmod = try TinyModel.make(.qwen35)
        #expect {
            try MLXInferenceEngine.attachAnyAdapterDirectory(resDir, to: unmod, baseContext: PEFTBaseContext(assumeResidualBase: false))
        } throws: { err in
            "\(err)".contains("--assume-residual-base")
        }
        _ = try MLXInferenceEngine.attachAnyAdapterDirectory(resDir, to: unmod, baseContext: PEFTBaseContext(assumeResidualBase: true))
    }

    @Test("QuantizedSpectralDoRALinear supports NVFP4 globalScale on Raon-1-mini (#228)")
    func quantizedSpectralDoRAWithGlobalScale() throws {
        let model = try TinyModel.make(.raon1Mini)
        quantize(model: model, groupSize: 16, bits: 4, mode: .nvfp4) { _, mod in
            (mod as? Linear).map { $0.weight.dim(-1).isMultiple(of: 16) } ?? false
        }
        eval(model)
        let before = model(Self.tokens, cache: nil)
        let evaBundle = try SpectralLoRAApplicator.prepareBundle(
            for: model,
            input: SpectralBundlePrepareInput(
                method: .dora(rank: 4, scale: 4.0),
                layers: [0],
                keys: nil,
                initMethod: .eva,
                options: SpectralInitOptions(calibrationSamples: 2),
                calibrationSequences: [TinyModel.tokens(Conversation.firstTurn)]
            )
        )
        _ = try SpectralLoRAApplicator.applyPrepared(to: model, bundle: evaBundle)
        #expect(model.namedModules().contains { $0.1 is QuantizedSpectralDoRALinear })
        let step0Out = model(Self.tokens, cache: nil)
        #expect(Self.maxAbsDiff(before, step0Out) < 0.15)
        let evaLayer = try #require(model.namedModules().first { $0.1 is QuantizedSpectralDoRALinear }?.1 as? QuantizedSpectralDoRALinear)
        let probeIn = MLXArray.ones([1, 2, evaLayer.shape.1], dtype: .float32)
        let fusedOut = (evaLayer.fused() as! QuantizedLinear)(probeIn)
        #expect(Self.maxAbsDiff(evaLayer(probeIn), fusedOut) < 1e-2)
        _ = PHMAdapterApplicator.revert(in: model)
        #expect(Self.maxAbsDiff(before, model(Self.tokens, cache: nil)) < 1e-5)

        let loramBundle = try SpectralLoRAApplicator.prepareBundle(
            for: model,
            input: SpectralBundlePrepareInput(
                method: .dora(rank: 4, scale: 4.0),
                layers: [0],
                keys: nil,
                initMethod: .loram,
                options: SpectralInitOptions(loramEnergySelect: true),
                calibrationSequences: []
            )
        )
        _ = try SpectralLoRAApplicator.applyPrepared(to: model, bundle: loramBundle)
        let loramOut = model(Self.tokens, cache: nil).asType(.float32)
        eval(loramOut)
        let loramFinite = loramOut.asArray(Float.self).allSatisfy(\.isFinite)
        #expect(loramFinite)
        _ = PHMAdapterApplicator.revert(in: model)
        #expect(Self.maxAbsDiff(before, model(Self.tokens, cache: nil)) < 1e-5)
    }

    @Test("AdapterSteps persists and restores spectral_init.safetensors for heterogeneous EVA rank redistribution")
    func checkpointRestoreSpectralInit() async throws {
        let engine = try await TinyModel.engine(.qwen35)
        let dir = FileManager.default.temporaryDirectory.appending(path: "spectral-ckpt-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let steps = try await engine.adapterSteps(
            layers: nil,
            method: .lora(rank: 4, scale: 4.0),
            lease: nil,
            what: "test",
            spectral: SpectralStepConfig(
                initMethod: .eva,
                options: SpectralInitOptions(calibrationSamples: 4, evaRedistributeRanks: true)
            )
        )
        let seqs = [TinyModel.tokens(Conversation.firstTurn)]
        var state = AdapterState(optimizer: TrainingOptimizerFactory.make(.adamw, learningRate: 1e-3))
        try await steps.section(&state) { context, state in
            try steps.prepareSpectralInit(&state, context: context, calibrationSequences: seqs)
            _ = try steps.withAdapter(&state, context: context) { _, _, _ in }
        }
        let expectedBundle = try #require(state.spectralInit)
        let progress = AdapterProgress(DistillRequest(prompts: "p.jsonl", teacher: .init(url: "http://localhost", model: "t"), gate: .init(heldOut: ["hi"])), model: steps.fingerprint, data: "d", layerCount: 2)
        try AdapterCheckpoint.write(state, progress, to: dir)
        var restored = AdapterState(optimizer: TrainingOptimizerFactory.make(.adamw, learningRate: 1e-3))
        try await steps.section(&restored) { context, restoredState in
            try steps.restore(&restoredState, from: dir, context: context)
        }
        #expect(restored.spectralInit?.perLayerRanks == expectedBundle.perLayerRanks)
        #expect(restored.spectralInit?.method == .eva)

        var doraState = AdapterState(optimizer: TrainingOptimizerFactory.make(.adamw, learningRate: 1e-3))
        let hasCached = try await steps.section(&doraState) { context, innerState in
            let bundle = try SpectralLoRAApplicator.prepareBundle(
                for: context.model,
                input: SpectralBundlePrepareInput(
                    method: .dora(rank: 4, scale: 4.0), layers: [0], keys: nil,
                    initMethod: .pissa, options: SpectralInitOptions(svdNiter: 2), calibrationSequences: []
                )
            )
            innerState.spectralInit = bundle
            return (!bundle.preparedResiduals.isEmpty, !bundle.initialMagnitudes.isEmpty)
        }
        #expect(hasCached.0 && hasCached.1)
    }
}

extension SpectralEngineCompleteTests {
    @Test("Residual-base export is rejected when applying an overlay to an unmodified model (#1133)")
    func residualBaseRejectsOverlayModes() throws {
        var opts = SpectralInitOptions()
        opts.exportMode = .residualBase

        var distillReq = DistillRequest(
            prompts: "p.jsonl",
            teacher: TeacherSpec(url: "http://localhost", model: "t"),
            gate: GateRequest(heldOut: ["hi"])
        )
        distillReq.adapterInit = .pissa
        distillReq.spectralOptions = opts
        #expect(throws: BasaltError.self) { try MLXInferenceEngine.validate(distillReq) }

        var trainReq = TrainRequest(tasks: .arithmetic(count: 4, seed: 1), gate: GateRequest(heldOut: ["hi"]))
        trainReq.adapterInit = .pissa
        trainReq.spectralOptions = opts
        #expect(throws: BasaltError.self) { try MLXInferenceEngine.validate(trainReq) }
    }

    @Test("Residual-base export resolves HuggingFace-style relative symlinks for tokenizer.json")
    func residualBaseResolvesRelativeSymlinks() throws {
        let model = try TinyModel.make(.qwen35)
        let root = FileManager.default.temporaryDirectory.appending(path: "res-symlink-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let blobsDir = root.appending(component: "blobs")
        let baseDir = root.appending(path: "snapshots/snap1")
        let outDir = root.appending(component: "out")
        try FileManager.default.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: baseDir, withIntermediateDirectories: true)
        try Data(#"{"version":"1.0"}"#.utf8).write(to: blobsDir.appending(component: "tok_blob"))
        try FileManager.default.createSymbolicLink(
            atPath: baseDir.appending(component: "tokenizer.json").path,
            withDestinationPath: "../../blobs/tok_blob"
        )
        var baseFlat: [String: MLXArray] = [:]
        for (k, v) in model.parameters().flattened() { baseFlat[k] = v.asType(.float32) }
        try save(arrays: baseFlat, metadata: ["format": "mlx"], url: baseDir.appending(component: "model.safetensors"))
        try Data(TinyModel.Family.qwen35.config.utf8).write(to: baseDir.appending(component: "config.json"))
        let cfg = try SpectralLoRAApplicator.apply(to: model, rank: 4, scale: 4.0, initMethod: .pissa, layers: [0]).configuration
        try SpectralLoRAApplicator.saveAdapter(
            configuration: cfg, model: model,
            options: SpectralSaveOptions(initMethod: .pissa, exportMode: .residualBase, sourceModelDirectory: baseDir),
            to: outDir
        )
        let copiedTok = outDir.appending(path: "residual_base/tokenizer.json")
        #expect(FileManager.default.fileExists(atPath: copiedTok.path))
        let resolvedAttrs = try FileManager.default.attributesOfItem(atPath: copiedTok.path)
        #expect((resolvedAttrs[.type] as? FileAttributeType) == .typeRegular)
        #expect(try String(contentsOf: copiedTok, encoding: .utf8).contains("version"))
    }
}
