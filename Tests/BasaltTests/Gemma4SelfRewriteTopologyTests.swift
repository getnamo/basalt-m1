import Foundation
import Testing
@testable import BasaltCore

@Suite("Gemma 4 self-rewriting P1: topology blast-radius guard, quantized op safety matrix, and Control-0 evaluator (#770)")
struct Gemma4SelfRewriteTopologyTests {
    static let e2bConfigJSON = #"""
    {
      "model_type": "gemma4",
      "text_config": {
        "model_type": "gemma4_text",
        "num_hidden_layers": 35,
        "num_kv_shared_layers": 20,
        "attention_k_eq_v": false,
        "sliding_window_pattern": 5,
        "enable_moe_block": false,
        "hidden_size": 1536
      }
    }
    """#

    static let dense12BUnifiedConfigJSON = #"""
    {
      "model_type": "gemma4_unified",
      "text_config": {
        "model_type": "gemma4_unified_text",
        "num_hidden_layers": 48,
        "num_kv_shared_layers": 0,
        "attention_k_eq_v": true,
        "sliding_window_pattern": 6,
        "enable_moe_block": false,
        "hidden_size": 3840
      }
    }
    """#

    static let moe26BA4BConfigJSON = #"""
    {
      "model_type": "gemma4",
      "text_config": {
        "model_type": "gemma4_text",
        "num_hidden_layers": 30,
        "num_kv_shared_layers": 0,
        "attention_k_eq_v": true,
        "sliding_window_pattern": 6,
        "enable_moe_block": true,
        "num_experts": 128,
        "top_k_experts": 8,
        "hidden_size": 2816
      }
    }
    """#

    static let dense31BConfigJSON = #"""
    {
      "model_type": "gemma4",
      "text_config": {
        "model_type": "gemma4_text",
        "num_hidden_layers": 60,
        "num_kv_shared_layers": 0,
        "attention_k_eq_v": true,
        "sliding_window_pattern": 6,
        "enable_moe_block": false,
        "hidden_size": 5376
      }
    }
    """#

    static func decodeConfig(_ json: String) throws -> Gemma4LayerTopology {
        try Gemma4LayerTopology.decode(from: Data(json.utf8))
    }
}

extension Gemma4SelfRewriteTopologyTests {
    @Test("Decodes Gemma 4 E2B, 12B unified, 26B-A4B MoE, and 31B nested text_config topologies with accurate Track A vs Track B tier classification")
    func parsesGemma4FamilyConfigsAndClassifiesTiers() throws {
        let e2b = try Self.decodeConfig(Self.e2bConfigJSON)
        #expect(e2b.numHiddenLayers == 35)
        #expect(e2b.numKVSharedLayers == 20)
        #expect(e2b.owningLayerCount == 15)
        #expect(e2b.hiddenSize == 1536)
        #expect(!e2b.enableMoEBlock)
        #expect(!e2b.attentionKEqV)
        #expect(e2b.selfRewriteTier == .trackBSurgeonOnly)
        #expect(e2b.architectureSummary.requiresExternalSurgeon)

        let dense12B = try Self.decodeConfig(Self.dense12BUnifiedConfigJSON)
        #expect(dense12B.modelType == "gemma4_unified")
        #expect(dense12B.numHiddenLayers == 48)
        #expect(dense12B.numKVSharedLayers == 0)
        #expect(dense12B.attentionKEqV)
        #expect(dense12B.kEqVLayers.count == 8)
        #expect(dense12B.selfRewriteTier == .trackBSurgeonOnly)

        let moe26B = try Self.decodeConfig(Self.moe26BA4BConfigJSON)
        #expect(moe26B.numHiddenLayers == 30)
        #expect(moe26B.hiddenSize == 2816)
        #expect(moe26B.enableMoEBlock)
        #expect(moe26B.numExperts == 128)
        #expect(moe26B.topKExperts == 8)
        #expect(moe26B.attentionKEqV)
        #expect(moe26B.kEqVLayers == [5, 11, 17, 23, 29])
        #expect(moe26B.selfRewriteTier == .trackANativeEligible)
        #expect(!moe26B.architectureSummary.requiresExternalSurgeon)

        let dense31B = try Self.decodeConfig(Self.dense31BConfigJSON)
        #expect(dense31B.numHiddenLayers == 60)
        #expect(dense31B.hiddenSize == 5376)
        #expect(dense31B.attentionKEqV)
        #expect(dense31B.kEqVLayers.count == 10)
        #expect(dense31B.selfRewriteTier == .trackANativeEligible)

        let encoded = try JSONEncoder().encode(moe26B)
        let roundTripped = try JSONDecoder().decode(Gemma4LayerTopology.self, from: encoded)
        #expect(roundTripped == moe26B)
        let summaryData = try JSONEncoder().encode(e2b.architectureSummary)
        let decodedSummary = try JSONDecoder().decode(Gemma4ArchitectureSummary.self, from: summaryData)
        #expect(decodedSummary == e2b.architectureSummary)
    }

    @Test("Explicitly rejects gemma3, gemma3_text, nested gemma3_text, and unknown model_type configs")
    func rejectsGemma3AndUnsupportedConfigs() {
        let rejectedCases: [(json: String, expected: String?)] = [
            (#"{"model_type":"gemma3","text_config":{"model_type":"gemma3_text","num_hidden_layers":48,"hidden_size":3840}}"#, "gemma3"),
            (#"{"model_type":"gemma3_text","num_hidden_layers":34,"hidden_size":2560}"#, "gemma3_text"),
            (#"{"model_type":"gemma4","text_config":{"model_type":"gemma3_text","num_hidden_layers":34,"hidden_size":2560}}"#, "gemma3_text"),
            (#"{"model_type":"qwen3_5_text","num_hidden_layers":32,"hidden_size":4096}"#, "qwen3_5_text"),
            (#"{"num_hidden_layers":30,"hidden_size":2816}"#, nil),
        ]
        for entry in rejectedCases {
            let err = #expect(throws: Gemma4TopologyError.self) {
                _ = try Gemma4LayerTopology.decode(from: Data(entry.json.utf8))
            }
            #expect(err == .unsupportedModelType(entry.expected))
        }
    }
}

extension Gemma4SelfRewriteTopologyTests {
    @Test("Computes exact KV-sharing donor blast radius on E2B pattern and uniform 20-layer shared tail")
    func computesKVSharingDonorBlastRadius() throws {
        let e2b = try Self.decodeConfig(Self.e2bConfigJSON)
        let slidingDonor = try #require(e2b.kvDonors[13])
        let fullDonor = try #require(e2b.kvDonors[14])
        #expect(slidingDonor.affectedLayerCount == 17)
        #expect(fullDonor.affectedLayerCount == 5)
        #expect(slidingDonor.sharedRecipientLayers.count + fullDonor.sharedRecipientLayers.count == 20)
        #expect(e2b.architectureSummary.maxKVDonorBlastRadius == 17)

        let donorOp = EditOp.rank1Damp(module: "language_model.model.layers.13.self_attn.k_proj", vectorKey: "u", alpha: 0.2)
        let donorStrict = Gemma4TopologyGuard.assess(op: donorOp, topology: e2b, layerKind: .macaqQuantized, policy: .strict)
        #expect(donorStrict.blastRadiusLayers == 17)
        #expect(donorStrict.affectsSharedKVDonors)
        #expect(!donorStrict.affectsKEqV)
        #expect(!donorStrict.admitted)

        let uniformTailTypes = Array(repeating: Gemma4AttentionLayerKind.slidingAttention, count: 14)
            + [.fullAttention]
            + Array(repeating: Gemma4AttentionLayerKind.slidingAttention, count: 20)
        let e2bUniformTail = try Gemma4LayerTopology(
            numHiddenLayers: 35, hiddenSize: 1536, numKVSharedLayers: 20, layerTypes: uniformTailTypes
        )
        let uniformCheck = Gemma4TopologyGuard.assess(op: donorOp, topology: e2bUniformTail, layerKind: .denseFloat, policy: .strict)
        #expect(uniformCheck.blastRadiusLayers == 21)
        #expect(uniformCheck.affectsSharedKVDonors)
        #expect(!uniformCheck.admitted)

        let allowDonors = Gemma4EditPolicy(allowLossyRequantization: false, maxBlastRadiusLayers: 25, allowKVDonorEdits: true, allowKEqVEdits: false)
        let admittedDonor = Gemma4TopologyGuard.assess(op: donorOp, topology: e2bUniformTail, layerKind: .denseFloat, policy: allowDonors)
        #expect(admittedDonor.admitted)
        #expect(!admittedDonor.warnings.isEmpty)
    }

    @Test("Flags K=V global attention k_proj, routed MoE switches, out-of-bounds layers, and admits safe non-donor mlp.down_proj with blast radius 1")
    func flagsKEqVAndRoutedExpertsAndAdmitsSafeMLP() throws {
        let moe26B = try Self.decodeConfig(Self.moe26BA4BConfigJSON)
        let kEqVOp = EditOp.rank1Damp(module: "model.layers.5.self_attn.k_proj", vectorKey: "u", alpha: 0.15)
        let kEqVBlocked = Gemma4TopologyGuard.assess(op: kEqVOp, topology: moe26B, layerKind: .macaqQuantized, policy: .strict)
        #expect(kEqVBlocked.affectsKEqV)
        #expect(kEqVBlocked.blastRadiusLayers == 1)
        #expect(!kEqVBlocked.admitted)

        let allowKEqV = Gemma4EditPolicy(allowLossyRequantization: false, maxBlastRadiusLayers: 1, allowKVDonorEdits: false, allowKEqVEdits: true)
        let kEqVAdmitted = Gemma4TopologyGuard.assess(op: kEqVOp, topology: moe26B, layerKind: .macaqQuantized, policy: allowKEqV)
        #expect(kEqVAdmitted.affectsKEqV)
        #expect(kEqVAdmitted.admitted)
        #expect(!kEqVAdmitted.warnings.isEmpty)

        let slidingKOp = EditOp.rank1Damp(module: "model.layers.0.self_attn.k_proj", vectorKey: "u", alpha: 0.15)
        let slidingK = Gemma4TopologyGuard.assess(op: slidingKOp, topology: moe26B, layerKind: .macaqQuantized, policy: .strict)
        #expect(!slidingK.affectsKEqV)
        #expect(slidingK.admitted)

        let safeOp = EditOp.rank1Damp(module: "model.layers.0.mlp.down_proj", vectorKey: "u", alpha: 0.25)
        let safeAssessment = Gemma4TopologyGuard.assess(op: safeOp, topology: moe26B, layerKind: .macaqQuantized, policy: .strict)
        #expect(safeAssessment.blastRadiusLayers == 1)
        #expect(!safeAssessment.affectsSharedKVDonors)
        #expect(!safeAssessment.affectsKEqV)
        #expect(!safeAssessment.affectsRoutedExperts)
        #expect(safeAssessment.warnings.isEmpty)
        #expect(safeAssessment.admitted)

        let switchOp = EditOp.clip(tensor: "model.layers.0.experts.switch_glu.gate_proj.weight", factor: 1.5)
        let switchAssessment = Gemma4TopologyGuard.assess(op: switchOp, topology: moe26B, layerKind: .routedMoESwitch, policy: .strict)
        #expect(switchAssessment.affectsRoutedExperts)
        #expect(switchAssessment.exactness == .requantizationLossy)
        #expect(!switchAssessment.admitted)

        let oobOp = EditOp.rank1Damp(module: "model.layers.99.mlp.down_proj", vectorKey: "u", alpha: 0.1)
        let oobCheck = Gemma4TopologyGuard.assess(op: oobOp, topology: moe26B, layerKind: .denseFloat, policy: .permissive)
        #expect(!oobCheck.admitted)
    }
}

extension Gemma4SelfRewriteTopologyTests {
    @Test("Quantized op safety matrix marks rank1Damp, rank1, and shift exact on all quantized kinds and gates lossy clip and rows by policy")
    func quantizedOpSafetyMatrixAndPolicyGating() throws {
        let dense31B = try Self.decodeConfig(Self.dense31BConfigJSON)
        let exactOps: [EditOp] = [
            .rank1Damp(module: "model.layers.2.mlp.down_proj", vectorKey: "u", alpha: 0.2),
            .rank1(module: "model.layers.2.mlp.down_proj", outputKey: "a", inputKey: "b", scale: 0.1),
            .shift(tensor: "model.layers.2.input_layernorm.weight", start: 0, count: 4, valueKey: "s"),
        ]
        let quantizedKinds: [QuantizedLayerKind] = [
            .macaqQuantized, .nvfp4GlobalScale, .nf4Quantized, .smallMQuantized, .affineQuantized,
        ]
        for op in exactOps {
            for kind in quantizedKinds {
                let assessment = Gemma4TopologyGuard.assess(op: op, topology: dense31B, layerKind: kind, policy: .strict)
                #expect(assessment.exactness == .exact)
                #expect(assessment.admitted)
            }
        }

        let lossyOps: [EditOp] = [
            .clip(tensor: "model.layers.2.mlp.down_proj.weight", factor: 1.5),
            .rows(tensor: "model.layers.2.mlp.down_proj.weight", rowIndices: [0, 1], valuesKey: "r"),
        ]
        let allowLossy = Gemma4EditPolicy(allowLossyRequantization: true, maxBlastRadiusLayers: 1, allowKVDonorEdits: false, allowKEqVEdits: false)
        for op in lossyOps {
            let denseCheck = Gemma4TopologyGuard.assess(op: op, topology: dense31B, layerKind: .denseFloat, policy: .strict)
            #expect(denseCheck.exactness == .exact)
            #expect(denseCheck.admitted)
            #expect(denseCheck.warnings.isEmpty)
            for kind in quantizedKinds {
                let blocked = Gemma4TopologyGuard.assess(op: op, topology: dense31B, layerKind: kind, policy: .strict)
                #expect(blocked.exactness == .requantizationLossy)
                #expect(!blocked.admitted)
                #expect(!blocked.rejectionReasons.isEmpty)
                let warned = Gemma4TopologyGuard.assess(op: op, topology: dense31B, layerKind: kind, policy: allowLossy)
                #expect(warned.exactness == .requantizationLossy)
                #expect(warned.admitted)
                #expect(!warned.warnings.isEmpty)
            }
        }
    }

    @Test("Batch assessment summarizes worst blast radius, lossy counts, rejected ops, format inference, and Markdown risk table")
    func batchSafetyReportAndMarkdownRiskTable() throws {
        let e2b = try Self.decodeConfig(Self.e2bConfigJSON)
        let ops: [EditOp] = [
            .rank1Damp(module: "model.layers.0.mlp.down_proj", vectorKey: "u", alpha: 0.2),
            .clip(tensor: "model.layers.13.self_attn.k_proj.weight", factor: 1.2),
            .rows(tensor: "model.layers.1.mlp.down_proj.weight", rowIndices: [3], valuesKey: "r"),
        ]
        let kinds: [String: QuantizedLayerKind] = [
            "model.layers.0.mlp.down_proj": .macaqQuantized,
            "model.layers.13.self_attn.k_proj": .nvfp4GlobalScale,
            "model.layers.1.mlp.down_proj": .denseFloat,
        ]
        let report = Gemma4TopologyGuard.assessBatch(ops: ops, topology: e2b, layerKinds: kinds, policy: .strict)
        #expect(report.assessments.count == 3)
        #expect(report.worstBlastRadiusLayers == 17)
        #expect(report.totalLossyOps == 1)
        #expect(report.rejectedOpIndices == [1])
        #expect(report.rejectedOps.count == 1)
        #expect(!report.allAdmitted)

        let table = report.markdownRiskTable
        #expect(table.contains("| # | Op | Target | Layer Kind | Blast Radius | Flags | Exactness | Status |"))
        #expect(table.contains("KV-donor"))
        #expect(table.contains("ADMITTED"))
        #expect(table.contains("REJECTED"))
        #expect(table.contains("worst blast radius 17 layers, 1 lossy op(s), 1 rejected op(s)"))

        #expect(QuantizedLayerKind.infer(fromFormat: "4-bit macaq-mxfp4 g32 h32") == .macaqQuantized)
        #expect(QuantizedLayerKind.infer(fromFormat: "4-bit nvfp4 g16") == .nvfp4GlobalScale)
        #expect(QuantizedLayerKind.infer(fromFormat: "4-bit nf4 g32") == .nf4Quantized)
        #expect(QuantizedLayerKind.infer(fromFormat: "4-bit smallm g32") == .smallMQuantized)
        #expect(QuantizedLayerKind.infer(fromFormat: "4-bit switch") == .routedMoESwitch)
        #expect(QuantizedLayerKind.infer(fromFormat: "bfloat16") == .denseFloat)

        let encoded = try JSONEncoder().encode(report)
        let decoded = try JSONDecoder().decode(Gemma4BatchSafetyReport.self, from: encoded)
        #expect(decoded == report)
    }
}

extension Gemma4SelfRewriteTopologyTests {
    @Test("Control-0 evaluator allows lossy ops on a clean zero-flip 200-item baseline and preserves policy allowance")
    func control0CleanBaselineAllowsLossyOps() throws {
        let cleanSamples: [Control0RoundTripSample] = [
            Control0RoundTripSample(
                tensor: "model.layers.0.self_attn.o_proj.weight", layerKind: .macaqQuantized,
                rmse: 0.002, maxAbsError: 0.009, itemCount: 200, flippedItemCount: 0
            ),
            Control0RoundTripSample.fromMetrics(
                QuantizationRoundTripMetrics(
                    tensor: "model.layers.0.mlp.down_proj.weight", format: "4-bit nvfp4 g16",
                    rmse: 0.003, maxAbsError: 0.011, relativeError: 0.01
                ),
                itemCount: 200, flippedItemCount: 0
            ),
        ]
        let cleanReport = Control0RoundTripReport.evaluate(samples: cleanSamples, maxAllowedRMSE: 0.01, maxAllowedFlipRate: 0.01)
        #expect(!cleanReport.recommendExactOpsOnly)
        #expect(cleanReport.totalItems == 400)
        #expect(cleanReport.totalFlips == 0)
        #expect(cleanReport.pairedOutputFlipRate == 0.0)
        #expect(cleanReport.perLayer.count == 2)
        #expect(abs(cleanReport.maxAbsError - 0.011) < 1e-5)
        let metrics = [cleanReport.rmse, cleanReport.maxAbsError, cleanReport.pairedOutputFlipRate]
        #expect(metrics.allSatisfy { $0.isFinite })
        #expect(cleanReport.markdownSummary.contains("LOSSY_OPS_ALLOWED"))

        let basePolicy = Gemma4EditPolicy(allowLossyRequantization: true, maxBlastRadiusLayers: 1, allowKVDonorEdits: false, allowKEqVEdits: false)
        #expect(basePolicy.gated(by: cleanReport).allowLossyRequantization)

        let encoded = try JSONEncoder().encode(cleanReport)
        let decoded = try JSONDecoder().decode(Control0RoundTripReport.self, from: encoded)
        #expect(decoded == cleanReport)
    }

    @Test("Control-0 evaluator gates noisy requantization floors on flip rate, RMSE, non-finite samples, and model-level 200-item overrides")
    func control0NoisyFloorRestrictsToExactOpsOnly() throws {
        let noisyFlipSamples = [
            Control0RoundTripSample(
                tensor: "model.layers.4.self_attn.o_proj.weight", layerKind: .nvfp4GlobalScale,
                rmse: 0.004, maxAbsError: 0.019, itemCount: 200, flippedItemCount: 7
            ),
        ]
        let flipReport = Control0RoundTripReport.evaluate(samples: noisyFlipSamples, maxAllowedRMSE: 0.01, maxAllowedFlipRate: 0.01)
        #expect(flipReport.recommendExactOpsOnly)
        #expect(abs(flipReport.pairedOutputFlipRate - 0.035) < 1e-9)
        #expect(flipReport.markdownSummary.contains("EXACT_OPS_ONLY"))
        #expect(flipReport.markdownSummary.contains("7/200"))

        let basePolicy = Gemma4EditPolicy(allowLossyRequantization: true, maxBlastRadiusLayers: 1, allowKVDonorEdits: false, allowKEqVEdits: false)
        #expect(!basePolicy.gated(by: flipReport).allowLossyRequantization)

        let noisyRMSESamples = [
            Control0RoundTripSample(
                tensor: "model.layers.1.mlp.down_proj.weight", layerKind: .macaqQuantized,
                rmse: 0.025, maxAbsError: 0.12, itemCount: 200, flippedItemCount: 0
            ),
        ]
        #expect(Control0RoundTripReport.evaluate(samples: noisyRMSESamples, maxAllowedRMSE: 0.01, maxAllowedFlipRate: 0.01).recommendExactOpsOnly)

        let weightOnlySamples = [
            Control0RoundTripSample(tensor: "model.layers.2.mlp.down_proj.weight", layerKind: .macaqQuantized, rmse: 0.003, maxAbsError: 0.01),
        ]
        let overallOverride = Control0RoundTripReport.evaluate(
            samples: weightOnlySamples, maxAllowedRMSE: 0.01, maxAllowedFlipRate: 0.01,
            overallItemCount: 200, overallFlippedCount: 6
        )
        #expect(overallOverride.recommendExactOpsOnly)
        #expect(abs(overallOverride.pairedOutputFlipRate - 0.03) < 1e-9)

        let nanSamples = [
            Control0RoundTripSample(tensor: "model.layers.3.mlp.down_proj.weight", layerKind: .nf4Quantized, rmse: .nan, maxAbsError: 0.01),
        ]
        #expect(Control0RoundTripReport.evaluate(samples: nanSamples).recommendExactOpsOnly)

        let encoded = try JSONEncoder().encode(flipReport)
        let decoded = try JSONDecoder().decode(Control0RoundTripReport.self, from: encoded)
        #expect(decoded == flipReport)
    }
}
