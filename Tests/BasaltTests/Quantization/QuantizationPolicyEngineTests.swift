@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

private struct PolicyTestMemoryQuery: PlatformMemoryQuery {
    let snapshot: PlatformMemorySnapshot

    func queryMemory() -> PlatformMemorySnapshot {
        snapshot
    }
}

private enum PolicyTestFixtures {
    static let gib: Int64 = 1_073_741_824

    static func macHardware() -> HardwareProfile {
        let query = PolicyTestMemoryQuery(
            snapshot: PlatformMemorySnapshot(
                platform: .macOS,
                gpu: UMAGPUInfo(chipModel: "Apple M4 Pro", gpuName: "Apple M4 Pro", gpuArchitecture: "applegpu_g16s", gpuCoreCount: 20),
                memory: UMAMemoryReading(physicalMemoryBytes: 24 * gib, recommendedWorkingSetBytes: 18 * gib, availableMemoryBytes: 20 * gib)
            )
        )
        return HardwareProfile.current(using: query)
    }

    static func denseModelSpec(bits: Int, layers: Int = 4, dModel: Int = 512, intermediateSize: Int = 1024, vocabSize: Int = 2048) -> InferredModelSpec {
        let dims = ModelDimensionsSpec(
            vocabSize: vocabSize,
            dModel: dModel,
            numLayers: layers,
            intermediateSize: intermediateSize,
            limits: ModelLimitsSpec(maxPositionEmbeddings: 4096, tieWordEmbeddings: false)
        )
        let emb = EmbeddingsAndHeadSpec(hasTokenEmbeddings: true, hasLMHead: true, hasFinalNorm: true)
        let backbone = ArchitectureBackbone(dimensions: dims, embeddingsAndHead: emb, norms: ModelNormProfile(primaryNorm: .rmsNorm))
        let attn = AttentionSpec(
            variant: .gqa,
            projectionLayout: .splitQKV,
            geometry: AttentionGeometry(dModel: dModel, nHeads: 8, nKV: 2, headDim: 64),
            layerIndices: Array(0 ..< layers)
        )
        let mlp = MLPSpec(variant: .swiglu, layout: .splitGateUpDown, intermediateSize: intermediateSize, layerIndices: Array(0 ..< layers))
        let schedule = (0 ..< layers).map { idx in
            LayerArchitectureSpec(
                layerIndex: idx,
                components: LayerComponentKinds(mixerKind: .attention, attentionVariant: .gqa, mlpVariant: .swiglu),
                capabilities: LayerCapabilities(headDim: 64)
            )
        }
        let quant = QuantizationMetadataHint(
            primaryScheme: .affine,
            detectedSchemes: [.affine],
            flags: QuantizationMetadataHint.Flags(hasScales: true, hasBiases: true),
            details: QuantizationMetadataHint.Details(bits: bits, groupSize: 64)
        )
        return InferredModelSpec(
            backbone: backbone,
            components: ArchitectureComponents(attention: attn, mlp: mlp, layerSchedule: schedule),
            quantization: quant,
            outcome: ArchitectureInspectionOutcome(confidence: 1.0, resolvedExecutionPath: .composedNative)
        )
    }

    static func mixedOutlierLayers(count: Int = 4, dModel: Int = 512, intermediateSize: Int = 1024, vocabSize: Int = 2048) -> [LayerOutlierStatistics] {
        var layers: [LayerOutlierStatistics] = [
            LayerOutlierStatistics(
                layerIndex: 0,
                layerName: "model.embed_tokens",
                parameterCount: Int64(vocabSize * dModel),
                channelKurtosis: 3.1,
                peakToMedianRatio: 3.2,
                sensitivity: 0.95
            ),
        ]
        for idx in 0 ..< count {
            layers.append(contentsOf: transformerBlockStats(index: idx, dModel: dModel, intermediateSize: intermediateSize))
        }
        layers.append(
            LayerOutlierStatistics(
                layerIndex: count,
                layerName: "lm_head",
                parameterCount: Int64(vocabSize * dModel),
                channelKurtosis: 3.2,
                peakToMedianRatio: 3.1,
                sensitivity: 1.2
            )
        )
        return layers
    }

    private static func stat(_ idx: Int, _ name: String, _ params: Int64, _ kappa: Double, _ ratio: Double, _ sens: Double) -> LayerOutlierStatistics {
        LayerOutlierStatistics(
            layerIndex: idx,
            layerName: name,
            parameterCount: params,
            channelKurtosis: kappa,
            peakToMedianRatio: ratio,
            sensitivity: sens
        )
    }

    private static func transformerBlockStats(index idx: Int, dModel: Int, intermediateSize: Int) -> [LayerOutlierStatistics] {
        let qK = idx == 0 ? 62.0 : (idx == 1 ? 18.5 : 3.2)
        let qR = idx == 0 ? 40.0 : (idx == 1 ? 15.0 : 3.4)
        let qS = idx == 0 ? 1.8 : 0.7
        let isMoE = idx == 2
        let kvParams = Int64(dModel * (dModel / 4))
        let mlpParams = Int64(dModel * intermediateSize)
        return [
            stat(idx, "model.layers.\(idx).self_attn.q_proj", Int64(dModel * dModel), qK, qR, qS),
            stat(idx, "model.layers.\(idx).self_attn.k_proj", kvParams, 3.1, 3.2, 0.65),
            stat(idx, "model.layers.\(idx).self_attn.v_proj", kvParams, 3.1, 3.2, 0.65),
            stat(idx, "model.layers.\(idx).self_attn.o_proj", Int64(dModel * dModel), 3.2, 3.3, 0.75),
            stat(idx, "model.layers.\(idx).mlp.gate_proj", mlpParams, isMoE ? 16.0 : 3.4, isMoE ? 14.0 : 3.6, isMoE ? 1.1 : 0.5)
                .withGeometry(isMoE: isMoE, inFeatures: dModel),
            stat(idx, "model.layers.\(idx).mlp.up_proj", mlpParams, 3.3, 3.4, 0.55),
            stat(idx, "model.layers.\(idx).mlp.down_proj", mlpParams, 3.3, 3.5, 0.6),
            stat(idx, "model.layers.\(idx).mlp.router", Int64(dModel * 8), 4.5, 4.0, 2.0),
            stat(idx, "model.layers.\(idx).input_layernorm", Int64(dModel), 3.0, 2.5, 2.5),
        ]
    }
}

@Suite("Outlier-driven quantization policy engine (#1221)")
struct QuantizationPolicyEngineTests {
    @Test("Bit-exact determinism across repeated runs and shuffled layer orders")
    func bitExactDeterminism() throws {
        let forward = PolicyTestFixtures.mixedOutlierLayers()
        let reversed = Array(forward.reversed())
        let interleaved = forward.enumerated().sorted { ($0.offset % 3, -$0.offset) < ($1.offset % 3, -$1.offset) }.map(\.element)
        let budget: Int64 = 7_500_000
        let config = QuantizationPolicyConfig(targetBits: 4)

        let traceA = try QuantizationPolicyEngine.plan(layers: forward, config: config, weightBudgetBytes: budget)
        let traceB = try QuantizationPolicyEngine.plan(layers: forward, config: config, weightBudgetBytes: budget)
        let traceRev = try QuantizationPolicyEngine.plan(layers: reversed, config: config, weightBudgetBytes: budget)
        let traceMixed = try QuantizationPolicyEngine.plan(layers: interleaved, config: config, weightBudgetBytes: budget)

        #expect(traceA == traceB)
        #expect(traceA == traceRev)
        #expect(traceA == traceMixed)
        #expect(try traceA.canonicalJSONData() == traceB.canonicalJSONData())
        #expect(try traceA.canonicalJSONData() == traceRev.canonicalJSONData())
        #expect(try traceA.canonicalJSONData() == traceMixed.canonicalJSONData())
    }

    @Test("Outlier routing dispatches rotation or LIRQuant while benign layers use group affine and 2-3 bit enables PV-Tuning")
    func outlierRoutingAndPVTuning() throws {
        let layers = PolicyTestFixtures.mixedOutlierLayers()
        let config4 = QuantizationPolicyConfig(targetBits: 4)
        let trace4 = try QuantizationPolicyEngine.plan(layers: layers, config: config4, weightBudgetBytes: 12_000_000)

        let byName4 = Dictionary(uniqueKeysWithValues: trace4.decisions.map { ($0.layerName, $0) })
        let extremeOutlier = try #require(byName4["model.layers.0.self_attn.q_proj"])
        let moderateOutlier = try #require(byName4["model.layers.1.self_attn.q_proj"])
        let moeOutlier = try #require(byName4["model.layers.2.mlp.gate_proj"])
        let benign = try #require(byName4["model.layers.3.self_attn.q_proj"])
        let router = try #require(byName4["model.layers.0.mlp.router"])
        let norm = try #require(byName4["model.layers.0.input_layernorm"])
        let embed = try #require(byName4["model.embed_tokens"])
        let lmHead = try #require(byName4["lm_head"])
        let mlpGateProj = try #require(byName4["model.layers.0.mlp.gate_proj"])

        #expect(extremeOutlier.method == .lirQuantResidual)
        #expect(extremeOutlier.isOutlierLayer)
        #expect(moderateOutlier.method == .flatQuantRotation)
        #expect(moeOutlier.method == .macaqRotation)
        #expect(benign.method == .affineGroup)
        #expect(!benign.usePVTuning)
        #expect(!mlpGateProj.isCriticalLayer)

        #expect(router.isCriticalLayer)
        #expect(norm.isCriticalLayer)
        #expect(embed.isCriticalLayer)
        #expect(lmHead.isCriticalLayer)
        #expect(router.allocatedBits >= 6)
        #expect(norm.allocatedBits >= 6)
        #expect(embed.allocatedBits >= 4)
        #expect(lmHead.allocatedBits >= 4)

        var config3 = QuantizationPolicyConfig(targetBits: 3)
        config3.candidateBits = [2, 3]
        let trace3 = try QuantizationPolicyEngine.plan(layers: layers, config: config3, weightBudgetBytes: 7_000_000)
        let nonCritical3 = trace3.decisions.filter { !$0.isCriticalLayer }
        #expect(!nonCritical3.isEmpty)
        #expect(nonCritical3.allSatisfy { $0.usePVTuning })
        #expect(trace3.pvTuningEnabledLayers == nonCritical3.count)

        var config2 = QuantizationPolicyConfig(targetBits: 2)
        config2.candidateBits = [2]
        let trace2 = try QuantizationPolicyEngine.plan(layers: layers, config: config2, weightBudgetBytes: 6_500_000)
        let benign2 = try #require(trace2.decisions.first { $0.layerName == "model.layers.3.self_attn.q_proj" })
        #expect(benign2.method == .pvTuningRefined)
        #expect(benign2.usePVTuning)
    }

    @Test("Knapsack compliance under UMACapacityPlanner weightBudgetBytes achieves SQNR targets at 4-bit and 3-bit")
    func knapsackComplianceUnderUMABudget() throws {
        let hardware = PolicyTestFixtures.macHardware()
        let layers = PolicyTestFixtures.mixedOutlierLayers()

        let spec4 = PolicyTestFixtures.denseModelSpec(bits: 4)
        let plan4 = UMACapacityPlanner.plan(spec: spec4, hardware: hardware)
        #expect(plan4.fits)
        let trace4 = try QuantizationPolicyEngine.plan(
            layers: layers,
            config: QuantizationPolicyConfig(targetBits: 4),
            capacityPlan: plan4
        )
        #expect(trace4.totalWeightBytes <= plan4.weightsBytes)
        #expect(trace4.estimatedGlobalSQNRDb >= 20.0)

        let spec3 = PolicyTestFixtures.denseModelSpec(bits: 3)
        let plan3 = UMACapacityPlanner.plan(spec: spec3, hardware: hardware)
        #expect(plan3.fits)
        let trace3 = try QuantizationPolicyEngine.plan(
            layers: layers,
            config: QuantizationPolicyConfig(targetBits: 3),
            capacityPlan: plan3
        )
        #expect(trace3.totalWeightBytes <= plan3.weightsBytes)
        #expect(trace3.estimatedGlobalSQNRDb >= 15.0)
    }
}

@Suite("Outlier calibration pass (#1221)")
struct OutlierCalibrationPassTests {
    @Test("OutlierCalibrationPass measures real MLXArray linear and MoE tensors and routes accurately")
    func calibrationPassRealTensors() throws {
        let inputs: [CalibratedLayerTensorInput] = withRandomState(MLXRandom.RandomState(seed: 1221)) {
            let benignW = MLXRandom.normal([64, 128]) * Float(0.05)
            let benignX = MLXRandom.normal([64, 128])

            let spikeMask = MLXArray([Float(35.0)] + Array(repeating: Float(1.0), count: 127)).reshaped(1, 128)
            let outlierW = MLXRandom.normal([64, 128]) * Float(0.05)
            let outlierX = MLXRandom.normal([64, 128]) * spikeMask

            var moeFlat = Array(repeating: Float(0.02), count: 4 * 32 * 64)
            for idx in moeFlat.indices {
                moeFlat[idx] = Float(((idx % 17) - 8)) * 0.01
            }
            moeFlat[0] = 60.0
            let moeW = MLXArray(moeFlat, [4, 32, 64])
            let embedW = MLXRandom.normal([128, 128]) * Float(0.03)
            let lmHeadW = MLXRandom.normal([128, 128]) * Float(0.03)

            return [
                CalibratedLayerTensorInput(layerIndex: 0, layerName: "model.embed_tokens", weight: embedW),
                CalibratedLayerTensorInput(layerIndex: 0, layerName: "model.layers.0.self_attn.q_proj", weight: benignW, activations: [benignX]),
                CalibratedLayerTensorInput(layerIndex: 1, layerName: "model.layers.1.self_attn.k_proj", weight: outlierW, activations: [outlierX]),
                CalibratedLayerTensorInput(layerIndex: 2, layerName: "model.layers.2.mlp.experts", weight: moeW, isMoE: true),
                CalibratedLayerTensorInput(layerIndex: 3, layerName: "lm_head", weight: lmHeadW),
            ]
        }

        let trace = try OutlierCalibrationPass.calibrateAndPlan(
            inputs: inputs,
            config: QuantizationPolicyConfig(targetBits: 4),
            weightBudgetBytes: 40_000
        )
        let byName = Dictionary(uniqueKeysWithValues: trace.decisions.map { ($0.layerName, $0) })
        let benign = try #require(byName["model.layers.0.self_attn.q_proj"])
        let outlier = try #require(byName["model.layers.1.self_attn.k_proj"])
        let moe = try #require(byName["model.layers.2.mlp.experts"])

        #expect(trace.totalWeightBytes <= 40_000)
        #expect(benign.method == .affineGroup)
        #expect(!benign.isOutlierLayer)
        #expect(outlier.isOutlierLayer)
        #expect([.flatQuantRotation, .lirQuantResidual].contains(outlier.method))
        #expect(moe.isOutlierLayer)
        #expect([.macaqRotation, .lirQuantResidual].contains(moe.method))
    }

    @Test("OutlierCalibrationPass calibrates a live TinyModel with token batches")
    func calibrationPassTinyModel() throws {
        let model = try withRandomState(MLXRandom.RandomState(seed: 1222)) {
            try TinyModel.make(.qwen3Small)
        }
        let batches: [[Int32]] = [[1, 4, 9, 12], [2, 7, 15, 20]]
        let measured = try OutlierCalibrationPass.measureModel(model, calibrationBatches: batches)
        #expect(!measured.isEmpty)
        let totalParams = measured.reduce(Int64(0)) { $0 + $1.parameterCount }
        let budget = Int64((Double(totalParams) * 4.75 / 8.0).rounded(.up))
        let trace = try QuantizationPolicyEngine.plan(
            layers: measured,
            config: QuantizationPolicyConfig(targetBits: 4),
            weightBudgetBytes: budget
        )
        #expect(trace.totalWeightBytes <= budget)
        #expect(trace.decisions.count == measured.count)
    }

    @Test("Fail-closed rejection of NaN, Inf, and non-positive or infeasible budgets")
    func failClosedValidation() throws {
        let nanWeight = MLXArray([Float.nan, 1.0, 2.0, 3.0], [2, 2])
        #expect(throws: BasaltError.self) {
            try OutlierCalibrationPass.measureLayer(layerIndex: 0, layerName: "layers.0.q_proj", weight: nanWeight)
        }

        let validWeight = MLXArray([Float(1.0), 2.0, 3.0, 4.0], [2, 2])
        let infAct = MLXArray([Float.infinity, 0.5, -0.5, 1.0], [2, 2])
        #expect(throws: BasaltError.self) {
            try OutlierCalibrationPass.measureLayer(layerIndex: 0, layerName: "layers.0.q_proj", weight: validWeight, activations: [infAct])
        }

        let badKurtosis = LayerOutlierStatistics(
            layerIndex: 0,
            layerName: "layers.0.q_proj",
            parameterCount: 4096,
            channelKurtosis: .nan,
            peakToMedianRatio: 3.0,
            sensitivity: 1.0
        )
        #expect(throws: BasaltError.self) {
            try QuantizationPolicyEngine.plan(layers: [badKurtosis], weightBudgetBytes: 10_000)
        }

        let badSensitivity = LayerOutlierStatistics(
            layerIndex: 0,
            layerName: "layers.0.q_proj",
            parameterCount: 4096,
            channelKurtosis: 3.0,
            peakToMedianRatio: 3.0,
            sensitivity: .infinity
        )
        #expect(throws: BasaltError.self) {
            try QuantizationPolicyEngine.plan(layers: [badSensitivity], weightBudgetBytes: 10_000)
        }

        let validLayer = LayerOutlierStatistics(
            layerIndex: 0,
            layerName: "layers.0.q_proj",
            parameterCount: 4096,
            channelKurtosis: 3.0,
            peakToMedianRatio: 3.0,
            sensitivity: 1.0
        )
        #expect(throws: BasaltError.self) {
            try QuantizationPolicyEngine.plan(layers: [validLayer], weightBudgetBytes: 0)
        }
        #expect(throws: BasaltError.self) {
            try QuantizationPolicyEngine.plan(layers: [validLayer], weightBudgetBytes: 100)
        }
    }
}
