import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("MedGemma 2: HAI-DEF variants, clinical FHIR/SQL validation, multimodal audio+vision, and MACaQ/PV-Tuning masks (#1188)", .serialized)
struct MedGemma2IntegrationTests {
    struct VariantExpectation: Sendable {
        let variant: MedGemma2Variant
        let modelType: String
        let context: Int
        let audio: Bool
        let moe: Bool
    }

    @Test("Auto-detects MedGemma 2 26B-A4B MoE and E4B Unified variants from HuggingFace IDs and model configs",
          arguments: [
            ("google/medgemma-2-26B-A4B-it", nil as String?, VariantExpectation(variant: .moe26BA4B, modelType: "gemma4_moe", context: 262_144, audio: false, moe: true)),
            ("google/medgemma-2-26b-a4b-it", "gemma4", VariantExpectation(variant: .moe26BA4B, modelType: "gemma4", context: 262_144, audio: false, moe: true)),
            ("google/medgemma-2-E4B-it", nil as String?, VariantExpectation(variant: .unifiedE4B, modelType: "gemma4_unified", context: 131_072, audio: true, moe: false)),
            ("google/medgemma-2-e4b-it", "gemma4", VariantExpectation(variant: .unifiedE4B, modelType: "gemma4", context: 131_072, audio: true, moe: false)),
          ])
    func variantAutoDetectionAndCodableRoundTrip(
        identifier: String,
        modelType: String?,
        expected: VariantExpectation
    ) throws {
        let profile = try #require(MedGemma2Profile.detect(identifier: identifier, modelType: modelType))
        #expect(profile.variant == expected.variant)
        #expect(profile.modelType == expected.modelType)
        #expect(profile.contextWindow == expected.context)
        #expect(profile.supportsVision)
        #expect(profile.supportsAudio == expected.audio)
        #expect(profile.isMoE == expected.moe)
        #expect(profile.targetScope == .textBackboneOnly)
        #expect(profile.pvTuneEnabled)

        let encoded = try JSONEncoder().encode(profile)
        let decoded = try JSONDecoder().decode(MedGemma2Profile.self, from: encoded)
        #expect(decoded == profile)
        let definition = profile.asModelDefinition
        #expect(definition.family == .gemma)
        #expect(definition.modality == .multimodal)
        #expect(definition.isMoE == expected.moe)
    }

    @Test("Config-based detection disambiguates MoE vs Unified audio checkpoints and rejects invalid variant configs")
    func configDisambiguationAndValidation() throws {
        let moeCfg: [String: Any] = [
            "model_type": "gemma4",
            "text_config": ["enable_moe_block": true, "num_experts": 128, "top_k_experts": 8],
        ]
        let moe = try #require(MedGemma2Profile.detect(identifier: "medgemma-2-custom", config: moeCfg))
        #expect(moe.variant == .moe26BA4B)
        #expect(moe.recommendedTargetSpec == "macaq:moe:3.25")

        let unifiedCfg: [String: Any] = [
            "model_type": "gemma4_unified",
            "audio_config": ["audio_samples_per_token": 640],
        ]
        let unified = try #require(MedGemma2Profile.detect(identifier: "medgemma-2-custom", config: unifiedCfg))
        #expect(unified.variant == .unifiedE4B)
        #expect(unified.recommendedTargetSpec == "macaq:affine:4:64")

        #expect(MedGemma2Profile.detect(identifier: "mlx-community/gemma-4-12B-it") == nil)
        #expect(throws: BasaltError.self) {
            _ = try MedGemma2Profile(variant: .moe26BA4B, modelType: "gemma4_unified")
        }
        #expect(throws: BasaltError.self) {
            _ = try MedGemma2Profile(variant: .unifiedE4B, contextWindow: 500_000)
        }
    }

    @Test("HAI-DEF gated access diagnostic explains license acceptance and token steps on HTTP 401 and 403")
    func gatedAccessDiagnostics() throws {
        let unauthorized = try #require(
            MedGemma2Profile.gatedAccessDiagnostic(
                repoId: "google/medgemma-2-26B-A4B-it",
                statusCode: 401,
                hasToken: false))
        #expect(unauthorized.statusCode == 401)
        #expect(!unauthorized.tokenConfigured)
        #expect(unauthorized.licenseURL == "https://huggingface.co/google/medgemma-2-26B-A4B-it")
        #expect(unauthorized.formattedMessage.contains("HAI-DEF"))
        #expect(unauthorized.formattedMessage.contains("HF_TOKEN"))

        let forbidden = try #require(
            MedGemma2Profile.gatedAccessDiagnostic(
                repoId: "google/medgemma-2-E4B-it",
                statusCode: 403,
                hasToken: true))
        #expect(forbidden.statusCode == 403)
        #expect(forbidden.tokenConfigured)
        #expect(forbidden.formattedMessage.contains("not accepted the HAI-DEF license"))
        #expect(forbidden.cliHints.contains { $0.contains("google/medgemma-2-E4B-it") })

        #expect(MedGemma2Profile.gatedAccessDiagnostic(repoId: "google/medgemma-2-E4B-it", statusCode: 404, hasToken: true) == nil)
        let err = try #require(HAIDEFGatedAccessDiagnostic.authenticationError(
            repoId: "google/medgemma-2-26B-A4B-it",
            statusCode: 403,
            hasToken: true))
        #expect(err.httpStatus == 401)
    }
}

extension MedGemma2IntegrationTests {
    @Test("Clinical FHIR and read-only SQL tool schemas build valid ToolSpecs and accept safe queries")
    func clinicalToolSchemasAndValidCalls() throws {
        let defs = MedGemma2Profile.clinicalToolDefinitions
        #expect(defs.map(\.name) == ["fhir_patient_lookup", "fhir_observation_lookup", "clinical_sql_query"])
        let specs = try #require(MLXInferenceEngine.toolSpecs(defs))
        #expect(specs.count == 3)

        let patientCall = ToolCallOutput(
            id: "call_fhir_1",
            name: "fhir_patient_lookup",
            arguments: #"{"patient_id":"PAT-1042_A","include_summary":true}"#)
        try MedGemmaClinicalToolValidator.validateToolCall(patientCall)

        let obsCall = ToolCallOutput(
            id: "call_fhir_2",
            name: "fhir_observation_lookup",
            arguments: #"{"patient_id":"PAT-1042_A","loinc_code":"29463-7","category":"vital-signs","limit":25}"#)
        try MedGemmaClinicalToolValidator.validateToolCall(obsCall)

        let sqlCall = ToolCallOutput(
            id: "call_sql_1",
            name: "clinical_sql_query",
            arguments: #"{"query":"WITH recent AS (SELECT patient_id, loinc, value FROM labs WHERE patient_id = 'PAT-1042_A') SELECT patient_id, loinc, value FROM recent","clinical_schema":"labs","max_rows":50}"#)
        try MedGemmaClinicalToolValidator.validateToolCall(sqlCall)
    }

    @Test("Clinical SQL and FHIR tool validator fails closed on mutating SQL and injection vectors",
          arguments: [
            ("clinical_sql_query", #"{"query":"DROP TABLE patients"}"#),
            ("clinical_sql_query", #"{"query":"INSERT INTO labs VALUES ('p1', 'x', 1)"}"#),
            ("clinical_sql_query", #"{"query":"UPDATE patients SET dob = '2000-01-01'"}"#),
            ("clinical_sql_query", #"{"query":"DELETE FROM encounters WHERE id = 1"}"#),
            ("clinical_sql_query", #"{"query":"SELECT * FROM labs; DROP TABLE patients"}"#),
            ("clinical_sql_query", #"{"query":"SELECT * FROM labs -- comment bypass"}"#),
            ("clinical_sql_query", #"{"query":"SELECT /*bypass*/ * FROM labs"}"#),
            ("clinical_sql_query", #"{"query":"SELECT * FROM labs UNION SELECT * FROM secrets"}"#),
            ("clinical_sql_query", #"{"query":"SELECT * FROM sqlite_master"}"#),
            ("clinical_sql_query", #"{"query":"SELECT * FROM labs WHERE id = '1' OR 1=1"}"#),
            ("clinical_sql_query", #"{"query":"SELECT * FROM labs WHERE id = 'unterminated"}"#),
            ("clinical_sql_query", #"{"query":"PRAGMA table_info(patients)"}"#),
            ("clinical_sql_query", #"{"query":"SELECT * FROM labs","max_rows":0}"#),
            ("fhir_patient_lookup", #"{"patient_id":"../etc/passwd"}"#),
            ("fhir_patient_lookup", #"{"patient_id":"P1'; DROP TABLE patients;--"}"#),
            ("fhir_observation_lookup", #"{"patient_id":"PAT-1","loinc_code":"invalid;1"}"#),
            ("fhir_observation_lookup", #"{"patient_id":"PAT-1","limit":500}"#),
            ("unknown_shell_exec", #"{"cmd":"whoami"}"#),
          ])
    func clinicalToolValidatorRejectsUnsafeInputs(toolName: String, arguments: String) {
        let call = ToolCallOutput(id: "call_bad", name: toolName, arguments: arguments)
        let error = #expect(throws: BasaltError.self) {
            try MedGemmaClinicalToolValidator.validateToolCall(call)
        }
        #expect(error?.httpStatus == 400)
    }
}

extension MedGemma2IntegrationTests {
    @Test("Multimodal validation routes input_audio + image + text on E4B unified and refuses input_audio on 26B-A4B MoE")
    func multimodalRoutingAndUnifiedAudioCompatibility() throws {
        let e4b = try MedGemma2Profile(variant: .unifiedE4B)
        let moe = try MedGemma2Profile(variant: .moe26BA4B)
        let wav = AudioFixture.sine(seconds: 0.02, rate: 16_000, channels: 1).base64EncodedString()
        let audio = try AudioInput(base64: wav, format: "wav")
        let image = try ImageInput(data: Data("png".utf8), mime: "image/png")

        let combinedMessage = ChatMessageInput(role: .user, text: "Describe chest radiograph and lung sounds.", images: [image])
            .withAudios([audio])
        let unifiedData = Data(TinyModel.Family.gemma4Unified.config.utf8)

        let e4bCheck = try MedGemma2RuntimeAdapter.validateMultimodalRequest(
            profile: e4b,
            messages: [combinedMessage],
            unifiedConfigData: unifiedData)
        #expect(e4bCheck.imageCount == 1)
        #expect(e4bCheck.audioCount == 1)
        #expect(!e4bCheck.isPromptCacheEligible)
        let layoutSummary = try #require(e4bCheck.audioLayoutSummary)
        #expect(layoutSummary.audioTokenId == 254)
        #expect(layoutSummary.samplesPerToken == 8)
        #expect(layoutSummary.expectedAudioTokenCount == (audio.samples.count + 7) / 8)

        let imageOnlyCheck = try MedGemma2RuntimeAdapter.validateMultimodalRequest(
            profile: moe,
            messages: [ChatMessageInput(role: .user, text: "Describe CT slice.", images: [image])])
        #expect(imageOnlyCheck.imageCount == 1)
        #expect(imageOnlyCheck.audioCount == 0)
        #expect(imageOnlyCheck.isPromptCacheEligible)

        let moeAudioError = #expect(throws: BasaltError.self) {
            _ = try MedGemma2RuntimeAdapter.validateMultimodalRequest(
                profile: moe,
                messages: [combinedMessage])
        }
        #expect(moeAudioError?.httpStatus == 400)
        #expect(moeAudioError?.localizedDescription.contains("does not support input_audio") == true)

        let missingAudioCfg = Data(
            TinyModel.Family.gemma4Unified.config.replacingOccurrences(of: "\"audio_config\": {", with: "\"unused\": {").utf8)
        #expect(throws: BasaltError.self) {
            _ = try MedGemma2RuntimeAdapter.validateUnifiedAudioConfiguration(data: missingAudioCfg)
        }
    }

    @Test("Quantization plans enforce textBackboneOnly and 24 GB UMA budgets for E4B and 26B-A4B")
    func quantizationPlansAnd24GBHeadroom() throws {
        let e4b = try MedGemma2Profile(variant: .unifiedE4B)
        let e4bPlan = try MedGemmaQuantizationPlan.build(profile: e4b, availableRAMGB: 24)
        #expect(e4bPlan.targetSpec == "macaq:affine:4:64")
        #expect(e4bPlan.targetScope == .textBackboneOnly)
        #expect(e4bPlan.pvTuneEnabled)
        #expect(!e4bPlan.requiresExpertStreaming)
        #expect(e4bPlan.fitsWithinUMA)
        #expect(e4bPlan.estimatedPeakGB <= e4bPlan.workingSetCapGB)
        #expect(e4bPlan.makePVTuneConfig().maxContinuousSwitchExperts == PVTuneConfig.defaultMaxContinuousSwitchExperts)

        let moe = try MedGemma2Profile(variant: .moe26BA4B)
        let moePlan = try MedGemmaQuantizationPlan.build(profile: moe, availableRAMGB: 24)
        #expect(moePlan.targetSpec == "macaq:moe:3.25")
        #expect(moePlan.targetScope == .textBackboneOnly)
        #expect(moePlan.pvTuneEnabled)
        #expect(moePlan.fitsWithinUMA)
        #expect(moePlan.estimatedPeakGB <= moePlan.workingSetCapGB)
        #expect(moePlan.makePVTuneConfig().maxContinuousSwitchExperts == PVTuneConfig.largeMoEMaxContinuousSwitchExperts)

        let moeTight16 = try MedGemmaQuantizationPlan.build(profile: moe, availableRAMGB: 16)
        #expect(moeTight16.requiresExpertStreaming)
        #expect(moeTight16.fitsWithinUMA)

        let unsafeProfile = try MedGemma2Profile(variant: .unifiedE4B, targetScope: .includeMultimodal)
        #expect(throws: BasaltError.self) {
            _ = try MedGemmaQuantizationPlan.build(profile: unsafeProfile, availableRAMGB: 24)
        }
        #expect(throws: BasaltError.self) {
            _ = try MedGemmaQuantizationPlan.build(profile: e4b, targetSpec: "dense:bf16", pvTune: true)
        }
    }
}

extension MedGemma2IntegrationTests {
    @Test("PV-Tuning layer-exclusion mask protects vision_tower, audio_tower, projectors, embeddings, and MoE routers")
    func exclusionMaskProtectsMultimodalAndRouterLayers() {
        let paths = [
            "vision_tower.encoder.layers.0.self_attn.q_proj",
            "audio_tower.layers.0.self_attn.q_proj",
            "embed_vision.embedding_projection",
            "embed_audio.embedding_projection",
            "multi_modal_projector.linear_1",
            "language_model.model.embed_tokens",
            "language_model.model.per_layer_model_projection",
            "language_model.model.norm",
            "language_model.lm_head",
            "language_model.model.layers.0.router.proj",
            "language_model.model.layers.0.router.per_expert_scale",
            "language_model.model.layers.0.mlp.gate",
            "language_model.model.layers.0.self_attn.q_proj",
            "language_model.model.layers.0.self_attn.o_proj",
            "language_model.model.layers.0.mlp.gate_proj",
            "language_model.model.layers.0.experts.switch_glu.gate_proj",
            "language_model.model.layers.0.experts.switch_glu.down_proj",
        ]
        let mask = MedGemma2RuntimeAdapter.buildExclusionMask(modulePaths: paths)
        #expect(mask.isExcluded("vision_tower.encoder.layers.0.self_attn.q_proj"))
        #expect(mask.isExcluded("audio_tower.layers.0.self_attn.q_proj"))
        #expect(mask.isExcluded("embed_vision.embedding_projection"))
        #expect(mask.isExcluded("embed_audio.embedding_projection"))
        #expect(mask.isExcluded("multi_modal_projector.linear_1"))
        #expect(mask.isExcluded("language_model.model.embed_tokens"))
        #expect(mask.isExcluded("language_model.model.per_layer_model_projection"))
        #expect(mask.isExcluded("language_model.model.norm"))
        #expect(mask.isExcluded("language_model.lm_head"))
        #expect(mask.isExcluded("language_model.model.layers.0.router.proj"))
        #expect(mask.isExcluded("language_model.model.layers.0.router.per_expert_scale"))
        #expect(mask.isExcluded("language_model.model.layers.0.mlp.gate"))
        #expect(!mask.isExcluded("language_model.model.layers.0.self_attn.q_proj"))
        #expect(!mask.isExcluded("language_model.model.layers.0.self_attn.o_proj"))
        #expect(!mask.isExcluded("language_model.model.layers.0.mlp.gate_proj"))
        #expect(!mask.isExcluded("language_model.model.layers.0.experts.switch_glu.gate_proj"))
        #expect(!mask.isExcluded("language_model.model.layers.0.experts.switch_glu.down_proj"))
    }

    @Test("TinyModel Gemma4 MoE, Vision+MoE, and Unified audio+vision models pass compatibility and exclusion checks (#228)")
    func tinyModelGemma4CompatibilityAndAudioPrefill() throws {
        let moeProfile = try MedGemma2Profile(variant: .moe26BA4B, modelType: "gemma4")
        let moeModel = try TinyModel.make(.gemma4Vision)
        let moeConfig = try #require(
            JSONSerialization.jsonObject(with: Data(TinyModel.Family.gemma4Vision.config.utf8)) as? [String: Any])
        let moeReport = try MedGemma2RuntimeAdapter.verifyCompatibility(
            model: moeModel,
            profile: moeProfile,
            config: moeConfig)
        #expect(moeReport.topologyValidated)
        #expect(moeReport.hasMoERouting)
        #expect(moeReport.quantizableLayerCount > 0)
        #expect(moeReport.protectedLayerCount > 0)
        #expect(moeReport.allLogitsFinite)

        let moeMask = MedGemma2RuntimeAdapter.inspectExclusionMask(
            model: moeModel as Module,
            plan: try MedGemmaQuantizationPlan.build(profile: moeProfile))
        #expect(moeMask.protectedPaths.contains { $0.contains("vision_tower") })
        #expect(moeMask.protectedPaths.contains { $0.contains("router") })
        #expect(!moeMask.quantizablePaths.contains { $0.contains("vision_tower") || $0.contains("router") })

        let e4bProfile = try MedGemma2Profile(variant: .unifiedE4B)
        let unifiedModel = try #require(try TinyModel.make(.gemma4Unified) as? Gemma4Unified)
        let unifiedConfig = try #require(
            JSONSerialization.jsonObject(with: Data(TinyModel.Family.gemma4Unified.config.utf8)) as? [String: Any])
        let e4bReport = try MedGemma2RuntimeAdapter.verifyCompatibility(
            model: unifiedModel,
            profile: e4bProfile,
            config: unifiedConfig)
        #expect(e4bReport.topologyValidated)
        #expect(!e4bReport.hasMoERouting)
        #expect(e4bReport.kvDonorCount > 0)
        #expect(e4bReport.kEqVLayerCount > 0)
        #expect(e4bReport.allLogitsFinite)

        let clip = (0 ..< 16).map { Darwin.sin(Float($0) * 0.25) * 0.4 }
        let lmInput = try MedGemma2RuntimeAdapter.attachAudio(
            [clip],
            to: LMInput(tokens: MLXArray([Int32(2), Int32(254), Int32(3)]).reshaped(1, 3)),
            model: unifiedModel)
        let cache = try unifiedModel.newCache(parameters: nil)
        guard case .logits(let prepared) = try unifiedModel.prepare(lmInput, cache: cache, state: nil, prefill: .init()) else {
            Issue.record("Gemma4Unified audio prefill should return logits")
            return
        }
        let tail = prepared.logits[0, -1].asType(.float32)
        eval(tail)
        let values = tail.asArray(Float.self)
        #expect(values.allSatisfy { $0.isFinite })
    }
}
