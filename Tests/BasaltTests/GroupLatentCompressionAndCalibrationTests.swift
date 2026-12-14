import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

private final class GeGLUHolderModule: Module {
    @ModuleInfo(key: "switch_glu") var switchGLU: SwitchGLU

    init(inputDims: Int, hiddenDims: Int, numExperts: Int) {
        self._switchGLU.wrappedValue = SwitchGLU(
            inputDims: inputDims,
            hiddenDims: hiddenDims,
            numExperts: numExperts,
            activation: MLXNN.geluApproximate,
            bias: false)
        super.init()
    }
}

private enum GroupLatentTestBuilders {
    static func makeSwitchGLU(
        gate: MLXArray, up: MLXArray, down: MLXArray
    ) throws -> SwitchGLU {
        let glu = SwitchGLU(inputDims: gate.dim(2), hiddenDims: gate.dim(1), numExperts: gate.dim(0), bias: false)
        try glu.update(
            parameters: ModuleParameters.unflattened([
                "gate_proj.weight": gate,
                "up_proj.weight": up,
                "down_proj.weight": down,
            ]),
            verify: .all)
        eval(glu)
        return glu
    }

    static func quantizeSwitchGLU(
        _ glu: SwitchGLU,
        mode: QuantizationMode,
        bits: Int,
        groupSize: Int,
        globalScale: MLXArray? = nil
    ) throws {
        let children = Dictionary(glu.namedModules(), uniquingKeysWith: { first, _ in first })
        var updates: [(String, Module)] = []
        for key in ["gate_proj", "up_proj", "down_proj"] {
            guard let sw = children[key] as? SwitchLinear else { continue }
            updates.append((key, QuantizedSwitchLinear(sw, groupSize: groupSize, bits: bits, mode: mode, globalScale: globalScale)))
        }
        try glu.update(modules: ModuleChildren.unflattened(updates), verify: .noUnusedKeys)
        eval(glu)
    }

    static func routedIndices(tokens: Int, topK: Int, numExperts: Int) -> MLXArray {
        let vals = (0 ..< (tokens * topK)).map { Int32(($0 * 7 + $0 / topK) % numExperts) }
        return MLXArray(vals, [tokens, topK])
    }

    static func inferSourceCoreQuantization(in root: Module) -> GroupLatentCoreQuantization {
        for (_, glu) in GroupLatentFactorizer.switchGLUModules(in: root) {
            let children = Dictionary(glu.namedModules(), uniquingKeysWith: { first, _ in first })
            if let gateMod = children["gate_proj"], let reader = SwitchLinearReader(module: gateMod),
               let q = reader.coreQuantization {
                return q
            }
        }
        return .affine(bits: 4, groupSize: 64)
    }
}

@Suite("Group-latent MoE #644: G=1/4/8 affine+NVFP4 parity, quantized cores, calibrated whitening, activation preservation, and equal-byte accounting", .serialized)
struct GroupLatentCompressionTests {
    @Test(
        "Full-rank (l = d) parity holds for G = 1, 4, 8 across input+output and input-only on affine and NVFP4 SwitchGLU, including sorted prefill",
        arguments: [1, 4, 8], [true, false]
    )
    func fullRankParityAcrossGroupsAndFormats(groups: Int, compressOutput: Bool) throws {
        try withRandomState(MLXRandom.RandomState(seed: UInt64(64410 + groups * 10 + (compressOutput ? 1 : 0)))) {
            let (experts, hidden, intermediate) = (8, 64, 32)
            let gate = MLXRandom.normal([experts, intermediate, hidden]) * Float(0.25)
            let up = MLXRandom.normal([experts, intermediate, hidden]) * Float(0.25)
            let down = MLXRandom.normal([experts, hidden, intermediate]) * Float(0.25)
            let xDecode = MLXRandom.normal([6, hidden])
            let idxDecode = GroupLatentTestBuilders.routedIndices(tokens: 6, topK: 2, numExperts: experts)
            let xPrefill = MLXRandom.normal([40, hidden])
            let idxPrefill = GroupLatentTestBuilders.routedIndices(tokens: 40, topK: 2, numExperts: experts)
            let nvGS = MLXArray([0.4, 1.2, 2.3, 0.7, 1.8, 0.5, 2.9, 1.1] as [Float], [experts]).asType(.float32)

            let formats: [(QuantizationMode, Int, MLXArray?, Float)] = [
                (.affine, 32, nil, 1e-3),
                (.nvfp4, 16, nvGS, 1.5e-2),
            ]
            for (mode, gSize, gs, tol) in formats {
                let glu = try GroupLatentTestBuilders.makeSwitchGLU(gate: gate, up: up, down: down)
                try GroupLatentTestBuilders.quantizeSwitchGLU(glu, mode: mode, bits: 4, groupSize: gSize, globalScale: gs)
                var cfg = GroupLatentConfig(groups: groups, latentRatio: 1.0, grouping: .cosineKMeans, seed: 64410)
                cfg.compressOutput = compressOutput
                let layer = try #require(GroupLatentFactorizer.factorize(switchGLU: glu, config: cfg))
                #expect(layer.metrics.groups == groups)
                #expect(layer.metrics.compressOutput == compressOutput)
                #expect(abs(layer.inputEnergyRetained - 1.0) < 1e-4)
                #expect(abs(layer.outputEnergyRetained - 1.0) < 1e-4)
                #expect(layer.relativeFrobeniusError < 1e-4)

                let refD = glu(xDecode, idxDecode)
                let gotD = layer.forwardFactorized(x: xDecode, indices: idxDecode)
                let refP = glu(xPrefill, idxPrefill)
                let gotP = layer.forwardFactorized(x: xPrefill, indices: idxPrefill)
                eval(refD, gotD, refP, gotP)
                #expect(abs(gotD - refD).max().item(Float.self) < tol)
                #expect(abs(gotP - refP).max().item(Float.self) < tol)
            }
        }
    }

    @Test("Quantized core packing (affine:4:32, affine:3:32, mxfp4, nvfp4) aligns l/d=0.7 ranks and matches reconstructed forward on decode and prefill")
    func quantizedCorePackingAlignmentAndParity() throws {
        var gemmaCfg = GroupLatentConfig(groups: 8, latentRatio: 0.7)
        gemmaCfg.coreQuantization = .affine(bits: 4, groupSize: 64)
        #expect(gemmaCfg.resolvedLatentRank(hiddenSize: 2816) == 1984)
        #expect(gemmaCfg.resolvedLatentRank(hiddenSize: 2048) == 1408)
        gemmaCfg.latentRatio = 0.5
        #expect(gemmaCfg.resolvedLatentRank(hiddenSize: 2816) == 1408)
        #expect(gemmaCfg.resolvedLatentRank(hiddenSize: 2048) == 1024)

        try withRandomState(MLXRandom.RandomState(seed: 64411)) {
            let (experts, hidden, intermediate) = (8, 64, 64)
            let gate = MLXRandom.normal([experts, intermediate, hidden]) * Float(0.2)
            let up = MLXRandom.normal([experts, intermediate, hidden]) * Float(0.2)
            let down = MLXRandom.normal([experts, hidden, intermediate]) * Float(0.2)
            let xDecode = MLXRandom.normal([4, hidden], dtype: .bfloat16)
            let idxDecode = GroupLatentTestBuilders.routedIndices(tokens: 4, topK: 2, numExperts: experts)
            let xPrefill = MLXRandom.normal([36, hidden], dtype: .bfloat16)
            let idxPrefill = GroupLatentTestBuilders.routedIndices(tokens: 36, topK: 2, numExperts: experts)

            let targets: [(GroupLatentCoreQuantization, Float)] = [
                (.affine(bits: 4, groupSize: 32), 2e-2),
                (.affine(bits: 3, groupSize: 32), 3e-2),
                (.mxfp4, 3e-2),
                (.nvfp4, 4e-2),
            ]
            for (coreQ, tol) in targets {
                var cfg = GroupLatentConfig(groups: 4, latentRatio: 0.5, grouping: .cosineKMeans, seed: 64411)
                cfg.coreQuantization = coreQ
                cfg.basisDType = .bfloat16
                let layer = GroupLatentFactorizer.factorize(gate: gate, up: up, down: down, config: cfg)
                #expect(layer.quantizedCores != nil)
                #expect(layer.actualBytes == layer.metrics.factorizedBytes)
                let recon = layer.reconstruct()
                let refGLU = try GroupLatentTestBuilders.makeSwitchGLU(gate: recon.gate, up: recon.up, down: recon.down)
                let outD = layer.forwardFactorized(x: xDecode, indices: idxDecode)
                let expD = refGLU(xDecode.asType(.float32), idxDecode)
                let outP = layer.forwardFactorized(x: xPrefill, indices: idxPrefill)
                let expP = refGLU(xPrefill.asType(.float32), idxPrefill)
                eval(outD, expD, outP, expP)
                #expect(all(isFinite(outD)).item(Bool.self) && all(isFinite(outP)).item(Bool.self))
                let relD = abs(outD.asType(.float32) - expD).max().item(Float.self) / max(Float(1.0), abs(expD).max().item(Float.self))
                let relP = abs(outP.asType(.float32) - expP).max().item(Float.self) / max(Float(1.0), abs(expP).max().item(Float.self))
                #expect(relD < tol)
                #expect(relP < tol)
            }
        }
    }

    @Test("Equal-byte compression accounting matches real MLXArray.nbytes across affine 4/3/2-bit, mxfp4, nvfp4, and target model geometries")
    func equalByteAccountingMatchesActualBytes() throws {
        try withRandomState(MLXRandom.RandomState(seed: 64412)) {
            let (experts, hidden, intermediate) = (8, 64, 64)
            let geom = GroupLatentByteBudget.Geometry(numExperts: experts, hiddenSize: hidden, intermediateSize: intermediate)
            let gate = (MLXRandom.normal([experts, intermediate, hidden]) * Float(0.2)).asType(.bfloat16)
            let up = (MLXRandom.normal([experts, intermediate, hidden]) * Float(0.2)).asType(.bfloat16)
            let down = (MLXRandom.normal([experts, hidden, intermediate]) * Float(0.2)).asType(.bfloat16)
            let nvGS = MLXArray([Float](repeating: 1.0, count: experts), [experts]).asType(.float32)

            let checks: [(GroupLatentCoreQuantization, MLXArray?)] = [
                (.affine(bits: 4, groupSize: 32), nil),
                (.affine(bits: 3, groupSize: 32), nil),
                (.affine(bits: 2, groupSize: 32), nil),
                (.mxfp4, nil),
                (.nvfp4, nvGS),
            ]
            for (coreQ, gs) in checks {
                let glu = try GroupLatentTestBuilders.makeSwitchGLU(gate: gate, up: up, down: down)
                try GroupLatentTestBuilders.quantizeSwitchGLU(glu, mode: coreQ.mode, bits: coreQ.bits, groupSize: coreQ.groupSize, globalScale: gs)
                var cfg = GroupLatentConfig(groups: 4, latentRatio: 0.5, grouping: .contiguous, seed: 64412)
                cfg.coreQuantization = coreQ
                cfg.basisDType = .bfloat16
                let layer = try #require(GroupLatentFactorizer.factorize(switchGLU: glu, config: cfg))
                let expectedOrig = GroupLatentByteBudget.switchGLUBytes(geometry: geom, format: coreQ.expertFormat)
                let expectedFact = GroupLatentByteBudget.factorizedBytes(
                    geometry: geom,
                    spec: GroupLatentByteBudget.Spec(
                        groups: 4, latentRank: 32, compressOutput: true,
                        coreFormat: coreQ.expertFormat, basisBytesPerElement: 2))
                #expect(layer.metrics.originalBytes == expectedOrig)
                #expect(layer.metrics.factorizedBytes == expectedFact.totalBytes)
                #expect(layer.actualBytes == expectedFact.totalBytes)
            }
        }
    }

    @Test("Equal-byte target model budget arithmetic matches Gemma 4 26B and Qwen3.6-35B baselines")
    func equalByteTargetModelBudgetArithmetic() throws {
        let gemma = GroupLatentByteBudget.Geometry(numExperts: 128, hiddenSize: 2816, intermediateSize: 704)
        let qwen36 = GroupLatentByteBudget.Geometry(numExperts: 256, hiddenSize: 2048, intermediateSize: 512)
        let gemmaComp = GroupLatentByteBudget.compareAgainstBaselines(
            geometry: gemma,
            originalFormat: .affine(bits: 4, groupSize: 64),
            spec: GroupLatentByteBudget.Spec(
                groups: 8, latentRank: 1408, compressOutput: true,
                coreFormat: .affine(bits: 4, groupSize: 64), basisBytesPerElement: 2))
        #expect(abs(gemmaComp[0].baselineRatioVsOriginal - (4.5 / 3.5)) < 1e-3)
        #expect(abs(gemmaComp[1].baselineRatioVsOriginal - (4.5 / 2.5)) < 1e-3)
        #expect(!gemmaComp[0].fitsWithinBaseline)

        let equalRank = try #require(GroupLatentByteBudget.equalByteLatentRank(
            geometry: gemma, groups: 8, compressOutput: true,
            coreFormat: .affine(bits: 4, groupSize: 64), baselineFormat: .affine(bits: 3, groupSize: 64)))
        #expect(equalRank.isMultiple(of: 64) && equalRank < 1408)
        let equalBytes = GroupLatentByteBudget.factorizedBytes(
            geometry: gemma,
            spec: GroupLatentByteBudget.Spec(
                groups: 8, latentRank: equalRank, compressOutput: true,
                coreFormat: .affine(bits: 4, groupSize: 64))).totalBytes
        #expect(equalBytes <= GroupLatentByteBudget.switchGLUBytes(geometry: gemma, format: .affine(bits: 3, groupSize: 64)))

        let qwenComp = GroupLatentByteBudget.compareAgainstBaselines(
            geometry: qwen36,
            originalFormat: .nvfp4,
            spec: GroupLatentByteBudget.Spec(
                groups: 8, latentRank: 1024, compressOutput: true,
                coreFormat: .nvfp4, basisBytesPerElement: 2))
        #expect(qwenComp[0].fitsWithinBaseline)
        #expect(qwenComp[0].ratioVsOriginal > 1.5)
    }
}

@Suite("Group-latent MoE #644: calibrated whitened SVD, activation preservation, and end-to-end S1 pipeline", .serialized)
struct GroupLatentCalibrationTests {
    @Test("Calibrated whitened SVD beats unwhitened SVD under anisotropic Hessians and preserves full-rank parity")
    func calibratedWhitenedSVDBeatsUnwhitened() {
        withRandomState(MLXRandom.RandomState(seed: 64413)) {
            let (experts, hidden, intermediate) = (4, 32, 16)
            let scales = MLXArray((0 ..< hidden).map { $0 < 12 ? Float(12.0) : Float(0.2) }).reshaped(1, hidden)
            let xCal = MLXRandom.normal([128, hidden]) * scales
            let hIn = matmul(xCal.T, xCal)
            let gate = MLXRandom.normal([experts, intermediate, hidden])
            let up = MLXRandom.normal([experts, intermediate, hidden])
            let down = MLXRandom.normal([experts, hidden, intermediate])
            let outH: [MLXArray?] = (0 ..< experts).map { _ in
                let hAct = MLXRandom.normal([64, intermediate]) * MLXArray((0 ..< intermediate).map { $0 < 6 ? Float(10.0) : Float(0.2) }).reshaped(1, intermediate)
                return matmul(hAct.T, hAct)
            }
            let cal = GroupLatentLayerCalibration(inputHessian: hIn, expertWeights: [1, 1, 1, 1], outputHessians: outH)
            let cfgHalf = GroupLatentConfig(groups: 1, latentRatio: 0.5, grouping: .contiguous, seed: 64413)
            let calibrated = GroupLatentFactorizer.factorize(gate: gate, up: up, down: down, config: cfgHalf, calibration: cal)
            let unwhitened = GroupLatentFactorizer.factorize(gate: gate, up: up, down: down, config: cfgHalf)

            let calRec = calibrated.reconstruct()
            let unwRec = unwhitened.reconstruct()
            var (calErr, unwErr) = (Float(0), Float(0))
            for e in 0 ..< experts {
                let dCal = matmul(xCal, (gate[e] - calRec.gate[e]).T)
                let dUnw = matmul(xCal, (gate[e] - unwRec.gate[e]).T)
                calErr += (dCal * dCal).sum().item(Float.self)
                unwErr += (dUnw * dUnw).sum().item(Float.self)
            }
            #expect(calErr < unwErr * 0.5)

            let cfgFull = GroupLatentConfig(groups: 2, latentRatio: 1.0, grouping: .cosineKMeans, seed: 64413)
            let fullCal = GroupLatentFactorizer.factorize(gate: gate, up: up, down: down, config: cfgFull, calibration: cal)
            let fullRec = fullCal.reconstruct()
            #expect(abs(fullRec.gate - gate).max().item(Float.self) < 1e-3)
            #expect(abs(fullRec.down - down).max().item(Float.self) < 1e-3)
        }
    }

    @Test("Normalized whitening, SharedBasisSwitchLinear, and balancedKernelKMeans guard zero Hessians, empty batches, and NaN similarities")
    func whiteningAndClusteringGuardZeroAndNaN() {
        withRandomState(MLXRandom.RandomState(seed: 64419)) {
            let (sZero, sInvZero) = GroupLatentFactorizer.normalizedWhiteningPair(hessian: MLXArray.zeros([16, 16], dtype: .float32))
            #expect(abs(sZero - MLXArray.eye(16, dtype: .float32)).max().item(Float.self) < 1e-6)
            #expect(abs(sInvZero - MLXArray.eye(16, dtype: .float32)).max().item(Float.self) < 1e-6)

            let sharedZero = SharedBasisSwitchLinear.factorizeExperts(
                expertWeights: [MLXRandom.normal([8, 16]), MLXRandom.normal([8, 16])],
                hessian: MLXArray.zeros([16, 16], dtype: .float32),
                rank: 16)
            let emptyOut = sharedZero(
                MLXArray.zeros([0, 16], dtype: .float32),
                routerIndices: MLXArray.zeros([0, 1], dtype: .int32),
                routerWeights: MLXArray.zeros([0, 1], dtype: .float32))
            eval(emptyOut)
            #expect(emptyOut.shape == [0, 8])

            var rawSim = [Float](repeating: 0.5, count: 64)
            rawSim[3] = Float.nan
            rawSim[17] = Float.infinity
            let nanLabels = GroupLatentFactorizer.balancedKernelKMeans(
                similarity: MLXArray(rawSim, [8, 8]), groups: 4, iterations: 8, seed: 1, restarts: 2)
            #expect(nanLabels.count == 8)
            #expect(Set(nanLabels) == Set([0, 1, 2, 3]))
        }
    }

    @Test("GroupLatentFactorizer.factorizeModel preserves non-SiLU SwitchGLU activation (Gemma 4 geluApproximate)")
    func factorizeModelPreservesGeluActivation() throws {
        try withRandomState(MLXRandom.RandomState(seed: 64414)) {
            let holder = GeGLUHolderModule(inputDims: 32, hiddenDims: 16, numExperts: 4)
            let x = MLXRandom.normal([6, 32]) * Float(2.0)
            let idx = GroupLatentTestBuilders.routedIndices(tokens: 6, topK: 2, numExperts: 4)
            let ref = holder.switchGLU(x, idx)
            eval(ref)

            let report = try GroupLatentFactorizer.factorizeModel(
                holder, config: GroupLatentConfig(groups: 2, latentRatio: 1.0, grouping: .cosineKMeans, seed: 64414))
            #expect(report.count == 1)
            let swapped = try #require(holder.switchGLU as? GroupLatentSwitchGLU)
            let got = swapped(x, idx)
            let wrongSilu = swapped.factorized.forwardFactorized(x: x, indices: idx, activation: MLXNN.silu)
            eval(got, wrongSilu)
            #expect(abs(got - ref).max().item(Float.self) < 1e-4)
            #expect(abs(wrongSilu - ref).max().item(Float.self) > 1e-2)
        }
    }

    @Test("Calibrated S1 pipeline and plain lower-bit affine baseline run end-to-end on TinyModel qwen35Moe with KL, top-1, PPL, and decode tok/s")
    func calibratedS1PipelineAndPlainBaselineOnTinyQwen35Moe() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "gl-s1-tiny-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let batches: [[Int32]] = [
            [1, 5, 12, 23, 45, 7, 19, 31, 9, 14, 28, 3],
            [2, 11, 17, 29, 41, 6, 18, 22, 33, 44, 55, 8],
        ]
        let teacher = try TinyModel.make(.qwen35Moe)
        let saved = try GroupLatentCalibration.saveTeacherLogits(teacher, batches: batches, directory: dir)
        #expect(saved.perplexity.isFinite && saved.perplexity > 0)
        #expect(saved.tokens == 22)

        let fullStudent = try TinyModel.make(.qwen35Moe)
        let fullMetrics = try GroupLatentCalibration.factorizeModelCalibrated(
            fullStudent, batches: batches,
            config: GroupLatentConfig(groups: 2, latentRatio: 1.0, grouping: .cosineKMeans, seed: 64415))
        #expect(fullMetrics.count == 4)
        let fullEval = try GroupLatentCalibration.evaluateAgainstSavedTeacher(
            teacherDirectory: dir, student: fullStudent, batches: batches, decodeTokens: 4)
        #expect(fullEval.meanKL < 1e-4)
        #expect(fullEval.top1Agreement == 1.0)
        #expect(fullEval.decodeTokensPerSec > 0)

        let compressedStudent = try TinyModel.make(.qwen35Moe)
        var compCfg = GroupLatentConfig(groups: 2, latentRatio: 0.5, grouping: .cosineKMeans, seed: 64415)
        compCfg.coreQuantization = .affine(bits: 4, groupSize: 32)
        compCfg.basisDType = .bfloat16
        let compMetrics = try GroupLatentCalibration.factorizeModelCalibrated(
            compressedStudent, batches: batches, config: compCfg)
        #expect(compMetrics.count == 4)
        let compEval = try GroupLatentCalibration.evaluateAgainstSavedTeacher(
            teacherDirectory: dir, student: compressedStudent, batches: batches, decodeTokens: 4)
        #expect(compEval.meanKL.isFinite && compEval.meanKL >= 0)
        #expect(compEval.perplexity.isFinite && compEval.decodeTokensPerSec > 0)

        let affineBaseline = try TinyModel.make(.qwen35Moe)
        let plainStats = try GroupLatentCalibration.quantizeExpertsPlainAffine(
            affineBaseline as Module, bits: 3, groupSize: 32)
        #expect(plainStats.layers == 4 && plainStats.quantizedBytes < plainStats.originalBytes)
        let plainEval = try GroupLatentCalibration.evaluateAgainstSavedTeacher(
            teacherDirectory: dir, student: affineBaseline, batches: batches, decodeTokens: 4)
        #expect(plainEval.meanKL.isFinite && plainEval.perplexity.isFinite && plainEval.decodeTokensPerSec > 0)
    }
}

private struct S1GateParams: Sendable {
    let modelPath: String
    let arm: String
    let maxLayers: Int
    let groups: Int
    let ratio: Float
    let compressOutput: Bool
    let evalBatchesCount: Int
    let evalSeqLen: Int
    let decodeTokens: Int
    let teacherDir: URL

    init(env: [String: String]) throws {
        modelPath = try #require(env["BASALT_E2E_644_MODEL_PATH"])
        arm = env["BASALT_E2E_644_ARM"] ?? "gl"
        maxLayers = env["BASALT_E2E_644_MAX_LAYERS"].flatMap(Int.init) ?? .max
        groups = env["BASALT_E2E_644_GROUPS"].flatMap(Int.init) ?? 8
        ratio = env["BASALT_E2E_644_RATIO"].flatMap(Float.init) ?? 0.5
        compressOutput = (env["BASALT_E2E_644_COMPRESS_OUTPUT"] ?? "1") != "0"
        evalBatchesCount = env["BASALT_E2E_644_EVAL_BATCHES"].flatMap(Int.init) ?? 5
        evalSeqLen = env["BASALT_E2E_644_EVAL_SEQ_LEN"].flatMap(Int.init) ?? 1000
        decodeTokens = env["BASALT_E2E_644_DECODE_TOKENS"].flatMap(Int.init) ?? 64
        let dirPath = env["BASALT_E2E_644_TEACHER_DIR"]
            ?? FileManager.default.temporaryDirectory.appending(component: "basalt-gl644-teacher").path
        teacherDir = URL(filePath: dirPath)
    }
}

@Suite("Group-latent MoE #644 real-model S1 equal-byte gate (Gemma 4 26B-A4B & Qwen3.6-35B-A3B)", .serialized)
struct GroupLatentRealModelS1GateTests {
    private static func executeArm(
        model: any LanguageModel,
        calBatches: [[Int32]],
        evalBatches: [[Int32]],
        params: S1GateParams
    ) throws -> String {
        let root = model as Module
        if params.arm == "teacher" {
            let saved = try GroupLatentCalibration.saveTeacherLogits(model, batches: evalBatches, directory: params.teacherDir)
            let tps = try GroupLatentCalibration.benchmarkDecodeTokPerSec(
                model, prompt: Array(evalBatches[0].prefix(64)), decodeTokens: params.decodeTokens)
            return String(format: "teacher | - | - | 1.00x | 0.0000 | 1.0000 | %.3f | %.2f", saved.perplexity, tps)
        }
        if params.arm == "affine3" || params.arm == "affine2" {
            let bits = params.arm == "affine2" ? 2 : 3
            let stats = try GroupLatentCalibration.quantizeExpertsPlainAffine(root, bits: bits, groupSize: 64, maxLayers: params.maxLayers)
            let q = try GroupLatentCalibration.evaluateAgainstSavedTeacher(
                teacherDirectory: params.teacherDir, student: model, batches: evalBatches, decodeTokens: params.decodeTokens)
            let byteRatio = stats.quantizedBytes > 0 ? Double(stats.originalBytes) / Double(stats.quantizedBytes) : 1.0
            return String(
                format: "%@ | %lld | %lld | %.2fx | %.4f | %.4f | %.3f | %.2f",
                params.arm, stats.originalBytes, stats.quantizedBytes, byteRatio,
                q.meanKL, q.top1Agreement, q.perplexity, q.decodeTokensPerSec)
        }
        var cfg = GroupLatentConfig(groups: params.groups, latentRatio: params.ratio, grouping: .cosineKMeans, seed: 6440)
        cfg.compressOutput = params.compressOutput
        cfg.basisDType = .bfloat16
        cfg.coreQuantization = GroupLatentTestBuilders.inferSourceCoreQuantization(in: root)
        let metrics = try GroupLatentCalibration.factorizeModelCalibrated(
            model, batches: calBatches, config: cfg, maxLayers: params.maxLayers)
        let origB = metrics.values.reduce(Int64(0)) { $0 + $1.originalBytes }
        let factB = metrics.values.reduce(Int64(0)) { $0 + $1.factorizedBytes }
        let byteRatio = factB > 0 ? Double(origB) / Double(factB) : 1.0
        let q = try GroupLatentCalibration.evaluateAgainstSavedTeacher(
            teacherDirectory: params.teacherDir, student: model, batches: evalBatches, decodeTokens: params.decodeTokens)
        let tag = "gl-G\(params.groups)-r\(String(format: "%.1f", params.ratio))-\(params.compressOutput ? "io" : "in")"
        return String(
            format: "%@ | %lld | %lld | %.2fx | %.4f | %.4f | %.3f | %.2f",
            tag, origB, factB, byteRatio,
            q.meanKL, q.top1Agreement, q.perplexity, q.decodeTokensPerSec)
    }

    @Test(
        "Real-model S1 equal-byte gate evaluates teacher, plain lower-bit affine, or calibrated GroupLatent arm",
        .enabled(if: ProcessInfo.processInfo.environment["BASALT_E2E_644_S1"] == "1")
    )
    func realModelS1EqualByteArm() async throws {
        let params = try S1GateParams(env: ProcessInfo.processInfo.environment)
        let log = try await ModelRunLog("grouplatent-s1-\(params.arm)", modelPath: params.modelPath)
        defer { log.releaseGPU() }
        let engine = MLXInferenceEngine(.conversion)
        defer { await withTaskCancellationShield { await engine.unload(); Memory.clearCache() } }
        try await log.step("load") { try await engine.load(modelPath: params.modelPath) }
        let container = try #require(await engine.container)
        let calCfg = MACaQConfig()
        let calBatches = await GSQRCOConverter.tokenizeCalibration(
            container, corpus: MultilingualMoECalibrationCorpus.defaultText,
            count: calCfg.calibrationBatches, seqLen: calCfg.calibrationSeqLen)
        let evalBatches = await GSQRCOConverter.tokenizeCalibration(
            container, corpus: MultilingualMoECalibrationCorpus.defaultText,
            count: params.evalBatchesCount, seqLen: params.evalSeqLen)
        try #require(!calBatches.isEmpty && !evalBatches.isEmpty)
        let row = try await log.step("eval-\(params.arm)") {
            try await container.perform { context in
                try Self.executeArm(model: context.model, calBatches: calBatches, evalBatches: evalBatches, params: params)
            }
        }
        log.record("GROUPLATENT-S1-ROW", row)
        #expect(!row.isEmpty)
    }
}
