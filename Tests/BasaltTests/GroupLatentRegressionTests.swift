import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class StateTrackingLM: Module, LanguageModel {
    static let stepKey = LMOutput.Key<Int>("group_latent.regression.step")

    var observedSteps: [Int?] = []

    func prepare(
        _ input: LMInput,
        cache: [KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        []
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let current = state?[Self.stepKey]
        observedSteps.append(current)
        var next = LMOutput.State()
        next[Self.stepKey] = (current ?? 0) + 1
        let seqLen = input.tokens.dim(1)
        return LMOutput(logits: MLXArray.zeros([1, seqLen, 8], dtype: .float32), state: next)
    }
}

private final class RegressionSwitchGLUHolder: Module {
    @ModuleInfo(key: "switch_glu") var switchGLU: SwitchGLU

    init(
        inputDims: Int,
        hiddenDims: Int,
        numExperts: Int,
        activation: @escaping (MLXArray) -> MLXArray = MLXNN.silu,
        bias: Bool = false
    ) {
        self._switchGLU.wrappedValue = SwitchGLU(
            inputDims: inputDims,
            hiddenDims: hiddenDims,
            numExperts: numExperts,
            activation: activation,
            bias: bias)
        super.init()
    }
}

private enum GroupLatentRegressionFixtures {
    static func writeFloatFile(_ values: [Float], to url: URL) throws {
        var copy = values
        let data = copy.withUnsafeMutableBytes { Data($0) }
        try data.write(to: url)
    }

    static func makeStreamedSwitchGLU(
        directory: URL,
        numExperts: Int,
        inputDims: Int,
        hiddenDims: Int
    ) throws -> (glu: SwitchGLU, store: ExpertStore) {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appending(component: "streamed.bin")
        let gateCount = numExperts * hiddenDims * inputDims
        let downCount = numExperts * inputDims * hiddenDims
        try writeFloatFile([Float](repeating: 0.1, count: gateCount * 2 + downCount), to: url)
        let gateExpertBytes = hiddenDims * inputDims * MemoryLayout<Float>.stride
        let downExpertBytes = inputDims * hiddenDims * MemoryLayout<Float>.stride
        let gateOff = Int64(0)
        let upOff = Int64(gateCount * MemoryLayout<Float>.stride)
        let downOff = upOff + Int64(gateCount * MemoryLayout<Float>.stride)
        let layouts = [
            ExpertLayout(
                path: "layers.0.mlp.gate_proj", numExperts: numExperts,
                weight: ExpertTensor(file: 0, offset: gateOff, expertBytes: gateExpertBytes, shape: [hiddenDims, inputDims], dtype: .float32)),
            ExpertLayout(
                path: "layers.0.mlp.up_proj", numExperts: numExperts,
                weight: ExpertTensor(file: 0, offset: upOff, expertBytes: gateExpertBytes, shape: [hiddenDims, inputDims], dtype: .float32)),
            ExpertLayout(
                path: "layers.0.mlp.down_proj", numExperts: numExperts,
                weight: ExpertTensor(file: 0, offset: downOff, expertBytes: downExpertBytes, shape: [inputDims, hiddenDims], dtype: .float32)),
        ]
        let store = try ExpertStore(files: [url], layouts: layouts, capacity: .zero)
        let glu = SwitchGLU(inputDims: inputDims, hiddenDims: hiddenDims, numExperts: numExperts, bias: false)
        try glu.update(
            modules: ModuleChildren.unflattened([
                ("gate_proj", StreamedSwitchLinear(store: store, module: 0)),
                ("up_proj", StreamedSwitchLinear(store: store, module: 1)),
                ("down_proj", StreamedSwitchLinear(store: store, module: 2)),
            ]),
            verify: .noUnusedKeys)
        return (glu, store)
    }
}

@Suite("Group-latent MoE #644 Wave 9 regression tests", .serialized)
struct GroupLatentRegressionTests {
    @Test("benchmarkDecodeTokPerSec threads LMOutput.State through prefill, warmup, and timed decode loops")
    func benchmarkDecodeThreadsLMOutputState() throws {
        let model = StateTrackingLM()
        let tokPerSec = try GroupLatentCalibration.benchmarkDecodeTokPerSec(
            model, prompt: [1, 2, 3, 4], decodeTokens: 3)
        #expect(tokPerSec > 0)
        #expect(model.observedSteps == [nil, 1, 2, 3, 4, 5])
    }

    @Test("factorizeModel releases replaced SwitchGLU via ARC and GroupLatentSwitchGLU does not conform to UntracedModule")
    func factorizeModelReleasesSwitchGLUAndAllowsTrace() throws {
        let holder = RegressionSwitchGLUHolder(inputDims: 32, hiddenDims: 16, numExperts: 4)
        weak let weakOldGLU: SwitchGLU? = holder.switchGLU
        let report = try GroupLatentFactorizer.factorizeModel(
            holder, config: GroupLatentConfig(groups: 2, latentRatio: 1.0, grouping: .contiguous, seed: 64420))
        #expect(report.count == 1)
        #expect(weakOldGLU == nil)
        let swapped = try #require(holder.switchGLU as? GroupLatentSwitchGLU)
        #expect(!(swapped is UntracedModule))
    }

    @Test("SwitchLinearReader rejects NF4SwitchLinear and integer weights, and returns nil coreQuantization for mxfp8")
    func switchLinearReaderGuardsSubclassesDTypesAndMXFP8() throws {
        let base = SwitchLinear(inputDims: 64, outputDims: 16, numExperts: 2, bias: false)
        let nf4 = NF4SwitchLinear(base, groupSize: 32)
        #expect(SwitchLinearReader(module: nf4) == nil)

        let packedLike = SwitchLinear(
            inputDims: 32, outputDims: 8, numExperts: 2,
            weight: MLXArray.zeros([2, 8, 32], dtype: .uint32))
        #expect(SwitchLinearReader(module: packedLike) == nil)

        let mxfp8 = QuantizedSwitchLinear(base, groupSize: 32, bits: 8, mode: .mxfp8)
        let mxfp8Reader = try #require(SwitchLinearReader(module: mxfp8))
        #expect(mxfp8Reader.coreQuantization == nil)
    }

    @Test("extractActivation skips zero expert 0, detects geluApproximate on expert 1, and does not probe StreamedSwitchLinear")
    func extractActivationHandlesZeroExpertAndStreamedModules() throws {
        let glu = SwitchGLU(
            inputDims: 32, hiddenDims: 16, numExperts: 3,
            activation: MLXNN.geluApproximate, bias: false)
        try withRandomState(MLXRandom.RandomState(seed: 64421)) {
            let zeroGate = MLXArray.zeros([1, 16, 32], dtype: .float32)
            let zeroDown = MLXArray.zeros([1, 32, 16], dtype: .float32)
            let gate = concatenated([zeroGate, MLXRandom.normal([2, 16, 32]) * Float(0.3)], axis: 0)
            let up = concatenated([zeroGate, MLXRandom.normal([2, 16, 32]) * Float(0.3)], axis: 0)
            let down = concatenated([zeroDown, MLXRandom.normal([2, 32, 16]) * Float(0.3)], axis: 0)
            try glu.update(
                parameters: ModuleParameters.unflattened([
                    "gate_proj.weight": gate,
                    "up_proj.weight": up,
                    "down_proj.weight": down,
                ]),
                verify: .all)
            eval(glu)
        }
        let detected = GroupLatentFactorizer.extractActivation(from: glu)
        let probe = MLXArray([-1.5, -0.5, 0.5, 1.5] as [Float])
        let got = detected(probe)
        let expGelu = MLXNN.geluApproximate(probe)
        let expSilu = MLXNN.silu(probe)
        eval(got, expGelu, expSilu)
        #expect(abs(got - expGelu).max().item(Float.self) < 1e-6)
        #expect(abs(got - expSilu).max().item(Float.self) > 1e-2)

        let dir = FileManager.default.temporaryDirectory.appending(component: "gl-streamed-act-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let (streamedGLU, store) = try GroupLatentRegressionFixtures.makeStreamedSwitchGLU(
            directory: dir, numExperts: 2, inputDims: 16, hiddenDims: 8)
        let beforeBytes = store.stats.bytesRead
        let beforeMisses = store.stats.misses
        let beforeHits = store.stats.hits
        let streamedFn = GroupLatentFactorizer.extractActivation(from: streamedGLU)
        #expect(store.stats.bytesRead == beforeBytes)
        #expect(store.stats.misses == beforeMisses)
        #expect(store.stats.hits == beforeHits)
        let out = streamedFn(probe)
        eval(out)
        #expect(abs(out - expSilu).max().item(Float.self) < 1e-6)
    }

    @Test("StreamedSwitchLinear SwitchLinearReader counts globalScales bytes and reads only bias via ExpertStore.readBias")
    func streamedReaderAccountsGlobalScalesAndReadsOnlyBias() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "gl-streamed-bias-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let url = dir.appending(component: "weights.bin")
        let (numExperts, outDims, inDims) = (2, 8, 16)
        let weightCount = numExperts * outDims * inDims
        let biasValues = (0 ..< (numExperts * outDims)).map { Float($0 + 1) * 0.25 }
        try GroupLatentRegressionFixtures.writeFloatFile(
            [Float](repeating: 0.5, count: weightCount) + biasValues, to: url)
        let weightExpertBytes = outDims * inDims * MemoryLayout<Float>.stride
        let biasExpertBytes = outDims * MemoryLayout<Float>.stride
        let biasOffset = Int64(weightCount * MemoryLayout<Float>.stride)
        let layout = ExpertLayout(
            path: "layers.0.mlp.gate_proj",
            numExperts: numExperts,
            weight: ExpertTensor(file: 0, offset: 0, expertBytes: weightExpertBytes, shape: [outDims, inDims], dtype: .float32),
            bias: ExpertTensor(file: 0, offset: biasOffset, expertBytes: biasExpertBytes, shape: [outDims], dtype: .float32),
            globalScales: [1.25, 2.5])
        let store = try ExpertStore(files: [url], layouts: [layout], capacity: .zero)
        let streamed = StreamedSwitchLinear(store: store, module: 0)
        let reader = try #require(SwitchLinearReader(module: streamed))
        let expectedBytes = layout.totalBytes.rawValue + Int64(2 * MemoryLayout<Float>.stride)
        #expect(reader.exactByteSize == expectedBytes)
        #expect(store.stats.misses == 0)
        #expect(store.stats.bytesRead == ByteCount(Int64(numExperts * biasExpertBytes)))
        let loadedBias = try #require(reader.bias)
        eval(loadedBias)
        let expectedBias = MLXArray(biasValues, [numExperts, outDims])
        #expect(abs(loadedBias - expectedBias).max().item(Float.self) < 1e-6)
    }

    @Test("compareBatchLogits preserves NaN in KL and gates top1Hits on finite teacher and student rows")
    func compareBatchLogitsPreservesNaNAndGatesTop1() {
        let teacher = MLXArray([1.0, 2.0, 3.0, 4.0, 1.0, 0.0] as [Float], [2, 3])
        let nanStudent = MLXArray([Float.nan, 2.0, 3.0, 4.0, 1.0, 0.0] as [Float], [2, 3])
        let stats = GroupLatentCalibration.compareBatchLogits(
            teacher: teacher, student: nanStudent, tokens: [0, 1])
        #expect(stats.klSum == Double.infinity)
        #expect(stats.top1Hits == 1)
        #expect(stats.positions == 2)

        let nanTeacher = MLXArray([Float.nan, 0.0, 0.0, 1.0, 5.0, 0.0] as [Float], [2, 3])
        let finiteStudent = MLXArray([0.0, 0.0, 0.0, 1.0, 5.0, 0.0] as [Float], [2, 3])
        let teacherStats = GroupLatentCalibration.compareBatchLogits(
            teacher: nanTeacher, student: finiteStudent, tokens: [0, 1])
        #expect(teacherStats.klSum == Double.infinity)
        #expect(teacherStats.top1Hits == 1)
    }

    @Test("Biased SwitchGLU factorization casts biases to config.basisDType and aligns explicit latentRank to coreQuantization.groupSize")
    func biasedBasisDTypeAndExplicitLatentRankAlignment() throws {
        var cfg = GroupLatentConfig(groups: 2, latentRatio: 0.5, latentRank: 50, grouping: .contiguous, seed: 64422)
        #expect(cfg.resolvedLatentRank(hiddenSize: 256) == 50)
        cfg.coreQuantization = .affine(bits: 4, groupSize: 64)
        #expect(cfg.resolvedLatentRank(hiddenSize: 256) == 64)
        cfg.latentRank = 100
        #expect(cfg.resolvedLatentRank(hiddenSize: 256) == 128)
        cfg.coreQuantization = .mxfp4
        #expect(cfg.resolvedLatentRank(hiddenSize: 256) == 96)
        cfg.coreQuantization = .nvfp4
        #expect(cfg.resolvedLatentRank(hiddenSize: 256) == 96)

        let biased = SwitchGLU(inputDims: 64, hiddenDims: 32, numExperts: 4, bias: true)
        var biasCfg = GroupLatentConfig(groups: 2, latentRatio: 0.5, latentRank: 20, grouping: .contiguous, seed: 64422)
        biasCfg.coreQuantization = .affine(bits: 4, groupSize: 32)
        biasCfg.basisDType = .bfloat16
        let layer = try #require(GroupLatentFactorizer.factorize(switchGLU: biased, config: biasCfg))
        #expect(layer.metrics.latentRank == 32)
        #expect(layer.gateBias?.dtype == .bfloat16)
        #expect(layer.upBias?.dtype == .bfloat16)
        #expect(layer.downBias?.dtype == .bfloat16)
        #expect(layer.actualBytes == layer.metrics.factorizedBytes)
    }
}
