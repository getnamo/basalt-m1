import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
import Yams
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

private enum PilotWaveTestSupport {
    static func makeScaledQwen3(width: Int, seed: UInt64 = 17) throws -> any LanguageModel {
        let m = width / 64
        let raw = TinyModel.Family.qwen3Small.config
            .replacingOccurrences(of: "\"hidden_size\": 64", with: "\"hidden_size\": \(width)")
            .replacingOccurrences(of: "\"intermediate_size\": 128", with: "\"intermediate_size\": \(128 * m)")
            .replacingOccurrences(of: "\"num_attention_heads\": 4", with: "\"num_attention_heads\": \(4 * m)")
            .replacingOccurrences(of: "\"num_key_value_heads\": 2", with: "\"num_key_value_heads\": \(2 * m)")
        let model = try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let model = try TinyModel.Family.qwen3Small.model(Data(raw.utf8))
            var scaled: [(String, MLXArray)] = []
            for (key, param) in model.parameters().flattened() {
                switch MuPConfig.classifyParameter(key: key, ndim: param.ndim) {
                case .matrix:
                    let fanIn = Float(max(1, param.dim(1)))
                    let std = Float(1.0 / Double(fanIn).squareRoot())
                    scaled.append((key, MLXRandom.normal(param.shape, dtype: .float32) * std))
                case .head:
                    let std = Float(0.25)
                    scaled.append((key, MLXRandom.normal(param.shape, dtype: .float32) * std))
                case .embeddingOrNorm:
                    if param.ndim == 2 {
                        scaled.append((key, MLXRandom.normal(param.shape, dtype: .float32) * Float(0.25)))
                    } else {
                        scaled.append((key, MLXArray.ones(param.shape, dtype: .float32)))
                    }
                }
            }
            model.update(parameters: ModuleParameters.unflattened(scaled))
            return model
        }
        try model.prepare()
        eval(model)
        return model
    }

    static func sampleBatches(count: Int = 4, seqLen: Int = 8, vocab: Int = 256) -> [PilotWaveTrainer.Batch] {
        (0 ..< count).map { idx in
            let row = (0 ..< seqLen).map { Int32((idx * 13 + $0 * 7 + 3) % vocab) }
            let targetRow = (0 ..< seqLen).map { Int32((idx * 13 + ($0 + 1) * 7 + 3) % vocab) }
            let inputs = MLXArray(row, [1, seqLen])
            let targets = MLXArray(targetRow, [1, seqLen])
            let mask = MLXArray.ones([1, seqLen], dtype: .float32)
            return (inputs, targets, mask)
        }
    }

    static func scratch(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func rms(_ array: MLXArray) -> Float {
        let val = MLX.sqrt(MLX.mean(square(array.asType(.float32))))
        eval(val)
        return val.item(Float.self)
    }
}

@Suite("Pilot-Wave protocol: muP Muon+AdamW width-invariance, WSD trunk branching, LAWA, and DJ-5/DJ-16 guards (#1210)", .serialized, .timeLimit(.minutes(2)))
struct PilotWaveProtocolTests {
    @Test("Width-invariance across d = 64 -> 128 -> 256 on TinyModel qwen3Small with 3-group muP partitioning")
    func widthInvarianceAcrossWidths() throws {
        let widths = [64, 128, 256]
        let batches = PilotWaveTestSupport.sampleBatches()
        var logitRMSByWidth: [Float] = []
        var matrixStepRMSByWidth: [Float] = []

        for width in widths {
            let model = try PilotWaveTestSupport.makeScaledQwen3(width: width)
            try PilotWaveTrainer.configureTrainableParameters(in: model)
            var mup = MuPConfig(baseWidth: 64, width: width, baseLearningRate: 2e-3)
            mup.newtonSchulzSteps = 5
            let optimizer = try PilotWaveOptimizer(config: mup)
            #expect(abs(mup.widthMultiplier - Double(width) / 64.0) < 1e-9)
            #expect(abs(mup.logitScale - 64.0 / Double(width)) < 1e-9)

            let beforeQ = model.trainableParameters().flattened().first { $0.0.contains("q_proj") }!.1 + MLXArray(Float(0))
            let logits0 = PilotWaveOptimizer.scaleLogits(model(batches[0].inputs, cache: nil).asType(.float32), config: mup)
            logitRMSByWidth.append(PilotWaveTestSupport.rms(logits0))

            var losses: [Float] = []
            for _ in 0 ..< 3 {
                losses.append(try PilotWaveTrainer.step(model: model, optimizer: optimizer, batch: batches[0], mup: mup, lrMultiplier: 1.0))
            }
            let allFinite = losses.allSatisfy(\.isFinite)
            #expect(allFinite)
            #expect(losses[2] < losses[0])

            let afterQ = model.trainableParameters().flattened().first { $0.0.contains("q_proj") }!.1
            let stepNorm = MLX.sqrt(MLX.sum(square((afterQ - beforeQ).asType(.float32))))
            eval(stepNorm)
            matrixStepRMSByWidth.append(stepNorm.item(Float.self))

            let optKeys = Set(optimizer.state().flattened().map(\.0))
            #expect(optKeys.contains(where: { $0.hasPrefix("states.0.") && $0.contains("q_proj") }))
            #expect(optKeys.contains(where: { $0.hasPrefix("states.1.") && $0.contains("embed_tokens") }))
            #expect(optKeys.contains(where: { $0.hasPrefix("states.2.") && $0.contains("lm_head") }))
            let trainableShapes = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
            let optShapes = Dictionary(uniqueKeysWithValues: optimizer.state().flattened().map { ($0.0, $0.1.shape) })
            #expect(PilotWaveOptimizer.validate3GroupState(optimizerArrays: optShapes, trainable: trainableShapes) == nil)
        }

        let logitRatio = (logitRMSByWidth.max() ?? 1) / max(1e-6, logitRMSByWidth.min() ?? 1)
        let stepRatio = (matrixStepRMSByWidth.max() ?? 1) / max(1e-6, matrixStepRMSByWidth.min() ?? 1)
        #expect(logitRatio < 2.5, "logit RMS drifted across widths: \(logitRMSByWidth)")
        #expect(stepRatio < 2.5, "muP matrix step RMS drifted across widths: \(matrixStepRMSByWidth)")
        #expect(abs(MatrixOptimizerMath.matchedRMSScale(rows: 128, cols: 64) - Float(0.2 * 128.0.squareRoot())) < 1e-4)
        #expect(abs(MuPConfig.muonAspectScale(rows: 128, cols: 64) - 2.0.squareRoot()) < 1e-9)
    }

    @Test("WSD trunk checkpoint forks 2 decay branches with identical pre-branch hash and rejects tampered states.2")
    func wsdTrunkForksTwoDivergentBranches() throws {
        let root = try PilotWaveTestSupport.scratch("pilot-wave-wsd")
        defer { try? FileManager.default.removeItem(at: root) }

        let model = try TinyModel.make(.qwen3Small)
        let branchA = WSDBranchSpec(name: "cosine-branch", fromStep: 3, decaySteps: 2, decayKind: .cosine, minLRRatio: 0.1, seed: 101)
        let branchB = WSDBranchSpec(name: "linear-branch", fromStep: 3, decaySteps: 2, decayKind: .linear, minLRRatio: 0.0, seed: 202)
        var wsd = WSDScheduleConfig(warmupSteps: 1, stableSteps: 2, decaySteps: 2, branches: [branchA, branchB])
        wsd.trunkCheckpointSteps = [2, 3]
        let spec = PilotWaveSpec(
            baseModel: "qwen",
            mup: MuPConfig(baseWidth: 64, width: 64, baseLearningRate: 2e-3),
            wsd: wsd,
            lawa: LAWAConfig(enabled: true, windowSize: 2, sampleInterval: 1, startStep: 4, precision: .float32)
        )

        let result = try PilotWaveTrainer.runWSDTree(model: model, spec: spec, batches: PilotWaveTestSupport.sampleBatches(), under: root)
        let trunkHash = try #require(result.trunkHashes[3])
        let resA = try #require(result.branches["cosine-branch"])
        let resB = try #require(result.branches["linear-branch"])

        #expect(resA.preBranchHash == trunkHash)
        #expect(resB.preBranchHash == trunkHash)
        #expect(resA.postBranchHash != trunkHash && resB.postBranchHash != trunkHash)
        #expect(resA.postBranchHash != resB.postBranchHash)
        #expect(resA.lawaCount == 2 && resB.lawaCount == 2)

        let restoreOpt = try PilotWaveOptimizer(config: spec.mup)
        let restored = try WSDTrunkStore.restoreCheckpoint(
            relativePath: WSDTrunkStore.trunkRelativePath(step: 3), under: root, model: model, optimizer: restoreOpt
        )
        #expect(restored.weightsSHA256 == trunkHash && restored.prngOffset == 3)

        let trainable = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
        let fullOptShapes = Dictionary(uniqueKeysWithValues: restoreOpt.state().flattened().map { ($0.0, $0.1.shape) })
        let missingHead = fullOptShapes.filter { !$0.key.hasPrefix("states.2.") }
        #expect(PilotWaveOptimizer.validate3GroupState(optimizerArrays: fullOptShapes, trainable: trainable) == nil)
        #expect(PilotWaveOptimizer.validate3GroupState(optimizerArrays: missingHead, trainable: trainable) != nil)
    }
}

extension PilotWaveProtocolTests {
    @Test("LAWA streaming arithmetic mean matches exact Double reference within 1e-6 in Float32 and Float64")
    func lawaStreamingArithmeticMeanParity() throws {
        for precision in [LAWAConfig.Precision.float32, .float64] {
            let cfg = LAWAConfig(enabled: true, windowSize: 3, sampleInterval: 1, startStep: 1, precision: precision)
            var averager = try LAWAAverager(config: cfg)
            let steps: [[Float]] = [
                [10.0, -4.0, 2.5, 0.5],
                [1.0, 2.0, 3.0, 4.0],
                [2.0, -1.0, 0.5, 1.5],
                [4.0, 3.0, -1.5, 2.5],
                [6.0, 4.0, 2.5, -1.0],
            ]
            for (idx, vals) in steps.enumerated() {
                let recorded = try averager.record(parameters: [("w", MLXArray(vals, [2, 2]))], step: idx)
                #expect(recorded == (idx >= 1))
            }
            #expect(averager.count == 3)
            let mean = try #require(try averager.averagedWeights(targetDTypes: ["w": .float32])["w"])
            eval(mean)
            let got = mean.asArray(Float.self)
            let expected: [Double] = (0 ..< 4).map { col in (steps[2][col].doubleValue + steps[3][col].doubleValue + steps[4][col].doubleValue) / 3.0 }
            for idx in 0 ..< 4 {
                #expect(abs(Double(got[idx]) - expected[idx]) < 1e-6)
            }
        }

        let model = try TinyModel.make(.qwen3Small)
        var modelLawa = try LAWAAverager(config: LAWAConfig(enabled: true, windowSize: 2, sampleInterval: 1, startStep: 0))
        let baseParams = model.trainableParameters().flattened().map { ($0.0, stopGradient($0.1)) }
        eval(baseParams.map(\.1))
        let scaledParams = baseParams.map { ($0.0, $0.1 * Float(3.0)) }
        _ = try modelLawa.record(parameters: model.trainableParameters().flattened(), step: 0)
        try model.update(parameters: ModuleParameters.unflattened(scaledParams), verify: .noUnusedKeys)
        _ = try modelLawa.record(parameters: model.trainableParameters().flattened(), step: 1)
        try modelLawa.applyAveragedWeights(to: model)
        let baseMap = Dictionary(uniqueKeysWithValues: baseParams)
        let afterMap = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
        for (key, baseVal) in baseMap {
            let afterVal = try #require(afterMap[key])
            let expectedVal = baseVal * Float(2.0)
            let diff = abs(afterVal.asType(.float32) - expectedVal.asType(.float32)).max()
            eval(diff)
            #expect(diff.item(Float.self) < 1e-5)
        }
    }

    @Test("DJ-5 zero-division, invalid schedule, and non-finite NaN/Inf guards fail closed")
    func dj5ZeroDivisionAndNonFiniteGuards() throws {
        #expect(throws: BasaltError.self) { try MuPConfig(baseWidth: 0, width: 64, baseLearningRate: 1e-3).validate() }
        #expect(throws: BasaltError.self) { try MuPConfig(baseWidth: 64, width: 0, baseLearningRate: 1e-3).validate() }
        #expect(throws: BasaltError.self) { try MuPConfig(baseWidth: 64, width: 128, baseLearningRate: .nan).validate() }
        #expect(throws: BasaltError.self) { try MuPConfig(baseWidth: 64, width: 128, baseLearningRate: 0).validate() }
        #expect(MuPConfig.muonAspectScale(rows: 0, cols: 64).isNaN)
        #expect(MuPConfig.muonAspectScale(rows: 64, cols: 0).isNaN)

        #expect(throws: BasaltError.self) { try WSDScheduleConfig(warmupSteps: 0, stableSteps: 0, decaySteps: 0).validate() }
        #expect(throws: BasaltError.self) { try WSDScheduleConfig(warmupSteps: 1, stableSteps: 2, decaySteps: 2, minLRRatio: 1.5).validate() }
        #expect(throws: BasaltError.self) { try LAWAConfig(windowSize: 0).validate() }
        #expect(throws: BasaltError.self) { try LAWAConfig(sampleInterval: 0).validate() }

        var lawa = try LAWAAverager(config: LAWAConfig(windowSize: 2, sampleInterval: 1, startStep: 0))
        _ = try lawa.record(parameters: [("w", MLXArray([Float(1.0), 2.0]))], step: 0)
        #expect(throws: BasaltError.self) {
            _ = try lawa.record(parameters: [("w", MLXArray([Float.nan, 1.0]))], step: 1)
        }
        #expect(throws: BasaltError.self) {
            _ = try lawa.record(parameters: [("w", MLXArray([Float.infinity, 1.0]))], step: 2)
        }
        #expect(lawa.count == 1)
    }
}

extension PilotWaveProtocolTests {
    @Test("DJ-16 O_NOFOLLOW symlink, parent symlink, and path-traversal refusals")
    func dj16SymlinkAndTraversalRefusals() throws {
        let root = try PilotWaveTestSupport.scratch("pilot-wave-sec-root")
        let outside = try PilotWaveTestSupport.scratch("pilot-wave-sec-outside")
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }

        #expect(throws: BasaltError.self) { _ = try PilotWavePathGuard.resolveContainedURL("../escape", under: root, label: "sec") }
        #expect(throws: BasaltError.self) { _ = try PilotWavePathGuard.resolveContainedURL("/etc/passwd", under: root, label: "sec") }

        let secretFile = outside.appending(component: "secret.json")
        try Data("{\"step\":0}".utf8).write(to: secretFile)
        let linkedFile = root.appending(component: "ledger.json")
        try FileManager.default.createSymbolicLink(at: linkedFile, withDestinationURL: secretFile)
        #expect(throws: BasaltError.self) {
            _ = try PilotWavePathGuard.readRegularFileNoFollow(at: linkedFile, under: root, maxBytes: 1024, label: "sec")
        }

        let linkedDir = root.appending(component: "linked-dir")
        try FileManager.default.createSymbolicLink(at: linkedDir, withDestinationURL: outside)
        #expect(throws: BasaltError.self) {
            _ = try PilotWavePathGuard.resolveContainedURL("linked-dir/secret.json", under: root, label: "sec")
        }
    }

    @Test("ComposeFile.Walk.pilotWave, PilotWaveComposePlanner, and PilotWaveComposeRunner work end-to-end")
    func composeWalkPlannerAndRunner() throws {
        let yaml = """
            enabled: true
            base: qwen
            mup:
              base_width: 64
              width: 128
              base_learning_rate: 0.002
            wsd:
              warmup_steps: 1
              stable_steps: 2
              decay_steps: 2
              decay_kind: cosine
              branches:
                - name: cos
                  from_step: 3
                  decay_steps: 2
            lawa:
              enabled: true
              window_size: 2
              sample_interval: 1
              start_step: 4
              precision: float32
            seed: 42
            """
        let node = try #require(try Yams.compose(yaml: yaml))
        var walk = ComposeFile.Walk()
        var parsed: PilotWaveSpec?
        walk.pilotWave(node, into: &parsed)
        #expect(walk.issues.isEmpty)
        let pw = try #require(parsed)
        #expect(pw.mup.width == 128 && pw.mup.widthMultiplier == 2.0)
        #expect(pw.summary(currentStep: 1).activePhase == "stable")

        var compose = ComposeSpec(name: "pw-sys", models: ["qwen": ComposeSpec.Model(source: .local("org/qwen"))], answer: "qwen")
        compose.version = 3
        let gb: Int64 = 1_000_000_000
        let sizes = ComposeSpec.Sizes(bytes: { _ in 2 * gb }, onNeuralEngine: { _ in false })
        let fits = try PilotWaveComposePlanner.plan(pw, compose: compose, sizes: sizes, budgetBytes: 16 * gb)
        #expect(fits.fits && fits.totalPeakBytes == 8 * gb)
        let tooTight = try PilotWaveComposePlanner.plan(pw, compose: compose, sizes: sizes, budgetBytes: 4 * gb)
        #expect(!tooTight.fits && tooTight.refusal != nil)

        let trunkRoot = try PilotWaveTestSupport.scratch("pilot-wave-runner")
        defer { try? FileManager.default.removeItem(at: trunkRoot) }
        var tinyPW = pw
        tinyPW.mup.width = 64
        let model = try TinyModel.make(.qwen3Small)
        let result = try PilotWaveComposeRunner.run(
            pilotWave: tinyPW, compose: compose, trunkRoot: trunkRoot, batches: PilotWaveTestSupport.sampleBatches(), model: model
        )
        #expect(result.branches["cos"]?.preBranchHash == result.trunkHashes[3])
        #expect(!PilotWaveComposeRunner.lines(for: result, summary: tinyPW.summary()).isEmpty)
    }
}

private extension Float {
    var doubleValue: Double { Double(self) }
}

extension PilotWaveProtocolTests {
    @Test("WSD trunk and branches advance through distinct batches without XOR lock or double-counted localStep")
    func wsdMultiBatchSamplingProgression() throws {
        let root = try PilotWaveTestSupport.scratch("pilot-wave-batch-prog")
        defer { try? FileManager.default.removeItem(at: root) }

        let zeroMask = MLXArray.zeros([1, 8], dtype: .float32)
        let onesMask = MLXArray.ones([1, 8], dtype: .float32)
        let base = PilotWaveTestSupport.sampleBatches(count: 4)
        let batches: [PilotWaveTrainer.Batch] = [
            (base[0].inputs, base[0].targets, zeroMask),
            (base[1].inputs, base[1].targets, onesMask),
            (base[2].inputs, base[2].targets, onesMask),
            (base[3].inputs, base[3].targets, onesMask),
        ]

        let branch0 = WSDBranchSpec(name: "b0", fromStep: 4, decaySteps: 2, decayKind: .linear, seed: 0)
        let branch1 = WSDBranchSpec(name: "b1", fromStep: 4, decaySteps: 2, decayKind: .linear, seed: 1)
        let wsd = WSDScheduleConfig(warmupSteps: 1, stableSteps: 3, decaySteps: 2, branches: [branch0, branch1])
        let spec0 = PilotWaveSpec(
            baseModel: "qwen",
            mup: MuPConfig(baseWidth: 64, width: 64, baseLearningRate: 1e-3),
            wsd: wsd,
            lawa: LAWAConfig(enabled: false),
            seed: 0
        )

        let model0 = try TinyModel.make(.qwen3Small)
        let res0 = try PilotWaveTrainer.runWSDTree(model: model0, spec: spec0, batches: batches, under: root)
        #expect(res0.trunkLosses.count == 4)
        #expect(res0.trunkLosses[0] == 0)
        #expect(res0.trunkLosses[1] > 0 && res0.trunkLosses[2] > 0 && res0.trunkLosses[3] > 0)
        let b0 = try #require(res0.branches["b0"])
        let b1 = try #require(res0.branches["b1"])
        #expect(b0.losses[0] == 0 && b0.losses[1] > 0)
        #expect(b1.losses[0] > 0 && b1.losses[1] > 0)

        var spec1 = spec0
        spec1.seed = 1
        let model1 = try TinyModel.make(.qwen3Small)
        let res1 = try PilotWaveTrainer.runWSDTree(model: model1, spec: spec1, batches: batches, under: root)
        #expect(res1.trunkLosses[0] > 0 && res1.trunkLosses[1] > 0 && res1.trunkLosses[2] > 0 && res1.trunkLosses[3] == 0)
    }

    @Test("LAWA window recomputation resists 1e8 spike eviction cancellation in Float32 and Float64")
    func lawaSpikeEvictionCancellationImmunity() throws {
        for precision in [LAWAConfig.Precision.float32, .float64] {
            var lawa = try LAWAAverager(config: LAWAConfig(enabled: true, windowSize: 2, sampleInterval: 1, startStep: 0, precision: precision))
            _ = try lawa.record(parameters: [("w", MLXArray([Float(1e8), Float(-1e8)], [2]))], step: 0)
            _ = try lawa.record(parameters: [("w", MLXArray([Float(0.125), Float(0.25)], [2]))], step: 1)
            _ = try lawa.record(parameters: [("w", MLXArray([Float(0.375), Float(0.75)], [2]))], step: 2)
            #expect(lawa.count == 2)
            let mean = try #require(try lawa.averagedWeights(targetDTypes: ["w": .float32])["w"])
            eval(mean)
            let vals = mean.asArray(Float.self)
            #expect(abs(vals[0] - 0.25) < 1e-6)
            #expect(abs(vals[1] - 0.5) < 1e-6)
        }
    }

    @Test("MuPConfig.enabled == false disables muP scaling across head LR, logit scale, optimizer, and didSet guards")
    func mupDisabledAndLearningRateGuards() throws {
        var mup = MuPConfig(baseWidth: 64, width: 256, baseLearningRate: 2e-3)
        mup.enabled = false
        #expect(mup.headLearningRate == mup.baseLearningRate)
        #expect(mup.logitScale == 1.0)

        let opt = try PilotWaveOptimizer(config: mup)
        #expect(opt.headAdamW.learningRate == Float(mup.baseLearningRate))
        #expect(opt.matrixMuon.useMuPScaling == false)

        opt.learningRate = 5e-4
        #expect(opt.matrixMuon.learningRate == 5e-4)
        #expect(opt.embedNormAdamW.learningRate == 5e-4)
        #expect(opt.headAdamW.learningRate == 5e-4)

        opt.learningRate = .nan
        #expect(opt.learningRate == 5e-4)
        opt.learningRate = -1.0
        #expect(opt.learningRate == 5e-4)

        let logits = MLXArray([Float(1.0), 2.0, 3.0, 4.0], [1, 4])
        let scaled = PilotWaveOptimizer.scaleLogits(logits, config: mup)
        let diff = abs(scaled - logits).max()
        eval(diff)
        #expect(diff.item(Float.self) == 0)

        let muonScaled = MuPMuonOptimizer(learningRate: 0.1, momentum: 0.0, weightDecay: 0.0, nesterov: false, useMuPScaling: true)
        let muonPlain = MuPMuonOptimizer(learningRate: 0.1, momentum: 0.0, weightDecay: 0.0, nesterov: false, useMuPScaling: false)
        let p = MLXArray.zeros([8, 2], dtype: .float32)
        let g = MLXArray([Float](repeating: 1.0, count: 16), [8, 2])
        let (uScaled, _) = muonScaled.applySingle(gradient: g, parameter: p, state: nil)
        let (uPlain, _) = muonPlain.applySingle(gradient: g, parameter: p, state: nil)
        let ratioDiff = abs(uScaled - uPlain * Float(2.0)).max()
        eval(ratioDiff)
        #expect(ratioDiff.item(Float.self) < 1e-5)

        let (uEmpty, _) = muonScaled.applySingle(gradient: MLXArray.zeros([0, 4], dtype: .float32), parameter: MLXArray.zeros([0, 4], dtype: .float32), state: nil)
        #expect(uEmpty.shape == [0, 4])
        #expect(throws: BasaltError.self) { try MuPConfig(baseWidth: 64, width: 64, baseLearningRate: 1e-50).validate() }
    }
}

extension PilotWaveProtocolTests {
    @Test("ComposeSchema pilot-wave types, ComposeSpec base check, PathGuard, and TokenBatch validation")
    func schemaAndInputValidationGuards() throws {
        let wsdFields = Dictionary(uniqueKeysWithValues: (ComposeSchema.sections["pilot_wave_wsd"] ?? []).map { ($0.name, $0.kind) })
        let branchFields = Dictionary(uniqueKeysWithValues: (ComposeSchema.sections["pilot_wave_branch"] ?? []).map { ($0.name, $0.kind) })
        let lawaFields = Dictionary(uniqueKeysWithValues: (ComposeSchema.sections["pilot_wave_lawa"] ?? []).map { ($0.name, $0.kind) })
        #expect(wsdFields["trunk_checkpoint_steps"] == .integers)
        #expect(wsdFields["decay_kind"] == .choice(WSDScheduleConfig.DecayKind.allCases.map(\.rawValue)))
        #expect(branchFields["decay_kind"] == .choice(WSDScheduleConfig.DecayKind.allCases.map(\.rawValue)))
        #expect(lawaFields["precision"] == .choice(LAWAConfig.Precision.allCases.map(\.rawValue)))

        var compose = ComposeSpec(name: "pw-check", models: ["qwen": ComposeSpec.Model(source: .local("org/qwen"))], answer: "qwen")
        compose.version = 3
        compose.pilotWave = PilotWaveSpec(baseModel: "missing")
        #expect(compose.issues.contains { $0.path == "pilot_wave.base" })

        let root = try PilotWaveTestSupport.scratch("pilot-wave-path-guard")
        defer { try? FileManager.default.removeItem(at: root) }
        #expect(throws: BasaltError.self) { _ = try PilotWavePathGuard.resolveContainedURL(".", under: root, label: "pg") }
        #expect(throws: BasaltError.self) { try PilotWavePathGuard.validateRelativeDirectorySpec("~/trunks", label: "pg") }
        #expect(throws: BasaltError.self) { try PilotWavePathGuard.validateRelativeDirectorySpec("/abs", label: "pg") }
        #expect(throws: BasaltError.self) { try PilotWavePathGuard.validateRelativeDirectorySpec("a\\b", label: "pg") }

        let badBatch = PilotWaveComposeRunner.TokenBatch(inputs: [1, 2], targets: [1, 2], mask: [1.0], shape: [1, 2])
        #expect(throws: BasaltError.self) { try PilotWaveComposeRunner.validateTokenBatches([badBatch]) }
        let badShape = PilotWaveComposeRunner.TokenBatch(inputs: [1, 2], targets: [1, 2], mask: [1.0, 1.0], shape: [2])
        #expect(throws: BasaltError.self) { try PilotWaveComposeRunner.validateTokenBatches([badShape]) }
    }

    @Test("Non-finite loss throws before optimizer.update and leaves weights/state intact; restore rejects bad ledger/symlink")
    func nonFinitePreUpdateAndRestoreGuards() throws {
        let model = try TinyModel.make(.qwen3Small)
        try PilotWaveTrainer.configureTrainableParameters(in: model)
        let mup = MuPConfig(baseWidth: 64, width: 64, baseLearningRate: 1e-3)
        let optimizer = try PilotWaveOptimizer(config: mup)
        let beforeDigest = WSDTrunkStore.tensorDigest(Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened()))

        let nanBatch: PilotWaveTrainer.Batch = (
            MLXArray([Int32](repeating: 1, count: 8), [1, 8]),
            MLXArray([Int32](repeating: 2, count: 8), [1, 8]),
            MLXArray([Float](repeating: .nan, count: 8), [1, 8])
        )
        #expect(throws: BasaltError.self) {
            _ = try PilotWaveTrainer.step(model: model, optimizer: optimizer, batch: nanBatch, mup: mup, lrMultiplier: 1.0)
        }
        let afterDigest = WSDTrunkStore.tensorDigest(Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened()))
        #expect(beforeDigest == afterDigest)
        #expect(optimizer.innerState().isEmpty)

        let root = try PilotWaveTestSupport.scratch("pilot-wave-restore-guard")
        defer { try? FileManager.default.removeItem(at: root) }
        let spec = PilotWaveSpec(baseModel: "qwen", mup: mup)
        var ledger = WSDTrunkLedger(step: 0, branchName: "trunk", parentStep: nil, prngOffset: 0, losses: [], spec: spec)
        try WSDTrunkStore.saveCheckpoint(relativePath: "trunks/step_0", under: root, model: model, optimizer: optimizer, ledger: &ledger)

        let ledgerURL = root.appending(components: "trunks", "step_0", "ledger.json")
        var badLedger = ledger
        badLedger.step = -1
        try JSONEncoder().encode(badLedger).write(to: ledgerURL)
        #expect(throws: BasaltError.self) {
            _ = try WSDTrunkStore.restoreCheckpoint(relativePath: "trunks/step_0", under: root, model: model, optimizer: optimizer)
        }

        try JSONEncoder().encode(ledger).write(to: ledgerURL)
        let optURL = root.appending(components: "trunks", "step_0", "optimizer.safetensors")
        try FileManager.default.createSymbolicLink(at: optURL, withDestinationURL: ledgerURL)
        #expect(throws: BasaltError.self) {
            _ = try WSDTrunkStore.restoreCheckpoint(relativePath: "trunks/step_0", under: root, model: model, optimizer: optimizer)
        }
    }
}
