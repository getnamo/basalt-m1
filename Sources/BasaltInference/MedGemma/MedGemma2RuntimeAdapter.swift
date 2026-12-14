import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

public struct MedGemmaAudioLayoutSummary: Sendable, Equatable {
    public let audioTokenId: Int
    public let samplesPerToken: Int
    public let maxAudioTokens: Int
    public let boaTokenId: Int?
    public let eoaTokenId: Int?
    public let expectedAudioTokenCount: Int
}

public struct MedGemmaMultimodalValidationResult: Sendable, Equatable {
    public let imageCount: Int
    public let audioCount: Int
    public let totalAudioSeconds: Double
    public let isPromptCacheEligible: Bool
    public let audioLayoutSummary: MedGemmaAudioLayoutSummary?
}

public struct MedGemmaLayerExclusionMask: Sendable, Equatable {
    public let targetScope: EditTargetScope
    public let quantizablePaths: [String]
    public let excludedReasons: [String: String]

    public var protectedPaths: [String] {
        excludedReasons.keys.sorted()
    }

    public func isExcluded(_ path: String) -> Bool {
        excludedReasons[path] != nil
    }

    public func reason(for path: String) -> String? {
        excludedReasons[path]
    }
}

public struct MedGemmaCompatibilityReport: Sendable, Equatable {
    public let variant: MedGemma2Variant
    public let topologyValidated: Bool
    public let hasMoERouting: Bool
    public let kvDonorCount: Int
    public let kEqVLayerCount: Int
    public let quantizableLayerCount: Int
    public let protectedLayerCount: Int
    public let logitsCount: Int
    public let allLogitsFinite: Bool
}

public struct MedGemmaQuantizationPlan: Sendable, Codable, Equatable {
    public let variant: MedGemma2Variant
    public let targetSpec: String
    public let targetScope: EditTargetScope
    public let pvTuneEnabled: Bool
    public let pvPreset: PVTunePreset
    public let requiresExpertStreaming: Bool
    public let maxContinuousSwitchExperts: Int
    public let estimatedWeightsGB: Double
    public let estimatedReserveGB: Double
    public let estimatedKVAndScratchGB: Double
    public let estimatedPeakGB: Double
    public let availableRAMGB: Int
    public let workingSetCapGB: Double
    public let fitsWithinUMA: Bool
    public let protectedModulePrefixes: [String]

    public static let defaultProtectedPrefixes: [String] = [
        "vision_tower", "audio_tower", "vision_embedder", "embed_vision", "embed_audio",
        "multi_modal_projector", "mm_projector", "router", "gate",
        "embed_tokens", "lm_head", "per_layer_model_projection",
    ]

    public static func build(
        profile: MedGemma2Profile,
        targetSpec: String? = nil,
        pvTune: Bool = true,
        pvPreset: PVTunePreset = .balanced,
        availableRAMGB: Int = 24,
        allowMultimodalQuantization: Bool = false
    ) throws(BasaltError) -> MedGemmaQuantizationPlan {
        guard availableRAMGB >= 8 else {
            throw .outOfMemory(requestedMB: 8_192, availableMB: availableRAMGB * 1_024)
        }
        if !allowMultimodalQuantization && profile.targetScope != .textBackboneOnly {
            throw .invalidRequestStructure(
                details: "medgemma2 quantization enforces text_backbone_only scope to protect vision_tower, audio_tower, and routers")
        }
        let resolvedSpec = targetSpec ?? profile.recommendedTargetSpec
        let target = try QuantizationTarget.parse(resolvedSpec)
        if pvTune && !target.supportsPVTune {
            throw .invalidRequestStructure(
                details: "medgemma2 target '\(target.specString)' does not support PV-Tuning")
        }
        let tier = ComposeMemoryTier.detect(ramGB: availableRAMGB)
        let capGB = tier.workingSetGB
        let footprint = estimateFootprint(
            profile: profile,
            bpw: target.effectiveBitsPerWeight,
            capGB: capGB)
        let expertLimit = profile.isMoE
            ? PVTuneConfig.largeMoEMaxContinuousSwitchExperts
            : PVTuneConfig.defaultMaxContinuousSwitchExperts
        return MedGemmaQuantizationPlan(
            variant: profile.variant,
            targetSpec: target.specString,
            targetScope: profile.targetScope,
            pvTuneEnabled: pvTune,
            pvPreset: pvPreset,
            requiresExpertStreaming: footprint.requiresStreaming,
            maxContinuousSwitchExperts: expertLimit,
            estimatedWeightsGB: footprint.weightsGB,
            estimatedReserveGB: footprint.reserveGB,
            estimatedKVAndScratchGB: footprint.kvAndScratchGB,
            estimatedPeakGB: footprint.peakGB,
            availableRAMGB: availableRAMGB,
            workingSetCapGB: capGB,
            fitsWithinUMA: footprint.peakGB <= capGB,
            protectedModulePrefixes: defaultProtectedPrefixes)
    }

    package func makePVTuneConfig() -> PVTuneConfig {
        PVTuneConfig(preset: pvPreset, maxContinuousSwitchExperts: maxContinuousSwitchExperts)
    }

    private struct FootprintEstimate {
        let weightsGB: Double
        let reserveGB: Double
        let kvAndScratchGB: Double
        let peakGB: Double
        let requiresStreaming: Bool
    }

    private static func estimateFootprint(
        profile: MedGemma2Profile,
        bpw: Double,
        capGB: Double
    ) -> FootprintEstimate {
        switch profile.variant {
        case .unifiedE4B:
            let weightsGB = (4.0 * bpw) / 8.0
            let reserveGB = 1.65
            let kvAndScratchGB = 1.50
            let peakGB = weightsGB + reserveGB + kvAndScratchGB
            return FootprintEstimate(
                weightsGB: weightsGB,
                reserveGB: reserveGB,
                kvAndScratchGB: kvAndScratchGB,
                peakGB: peakGB,
                requiresStreaming: false)
        case .moe26BA4B:
            let totalQuantizedGB = (25.0 * bpw) / 8.0
            let reserveGB = 1.35
            let kvAndScratchGB = 2.20
            let residentPeak = totalQuantizedGB + reserveGB + kvAndScratchGB
            let needsStreaming = residentPeak > capGB
            let activeWeightsGB = needsStreaming ? min(totalQuantizedGB, 4.2 + (bpw * 0.6)) : totalQuantizedGB
            let effectivePeak = activeWeightsGB + reserveGB + kvAndScratchGB
            return FootprintEstimate(
                weightsGB: totalQuantizedGB,
                reserveGB: reserveGB,
                kvAndScratchGB: kvAndScratchGB,
                peakGB: effectivePeak,
                requiresStreaming: needsStreaming)
        }
    }
}

public enum MedGemma2RuntimeAdapter {
    private static let extraProtectedSegments: Set<String> = [
        "vision_tower", "audio_tower", "vision_encoder", "audio_encoder",
        "vision_projector", "audio_projector", "vision_embedder",
        "embed_vision", "embed_audio", "multi_modal_projector", "mm_projector",
    ]

    public static func validateMultimodalRequest(
        profile: MedGemma2Profile,
        messages: [ChatMessageInput],
        unifiedConfigData: Data? = nil,
        audioMarker: String = "<|audio|>"
    ) throws(BasaltError) -> MedGemmaMultimodalValidationResult {
        guard !messages.isEmpty else {
            throw .invalidRequestStructure(details: "medgemma2 request requires at least one message")
        }
        let allImages = messages.flatMap(\.images)
        let allAudios = messages.flatMap(\.audios)
        if !allImages.isEmpty {
            guard profile.supportsVision else {
                throw .invalidRequestStructure(details: "\(profile.repoId) does not accept image inputs")
            }
            try ImageInput.checkLimits(allImages)
        }
        var audioSummary: MedGemmaAudioLayoutSummary? = nil
        if !allAudios.isEmpty {
            guard profile.supportsAudio else {
                throw .invalidRequestStructure(
                    details: "\(profile.repoId) (\(profile.modelType)) does not support input_audio; route medical audio to google/medgemma-2-E4B-it (gemma4_unified)")
            }
            try AudioInput.checkLimits(allAudios)
            if let unifiedConfigData {
                audioSummary = try validateUnifiedAudio(
                    configData: unifiedConfigData,
                    audios: allAudios,
                    audioMarker: audioMarker,
                    repoId: profile.repoId)
            }
        }
        let totalSeconds = allAudios.reduce(0.0) { $0 + $1.seconds }
        return MedGemmaMultimodalValidationResult(
            imageCount: allImages.count,
            audioCount: allAudios.count,
            totalAudioSeconds: totalSeconds,
            isPromptCacheEligible: allAudios.isEmpty,
            audioLayoutSummary: audioSummary)
    }

    public static func validateUnifiedAudioConfiguration(
        data: Data,
        audioMarker: String = "<|audio|>",
        repoId: String = MedGemma2Variant.unifiedE4B.canonicalRepoId
    ) throws(BasaltError) -> MedGemmaAudioLayoutSummary {
        try validateUnifiedAudio(configData: data, audios: [], audioMarker: audioMarker, repoId: repoId)
    }

    public static func exclusionReason(
        for path: String,
        scope: EditTargetScope = .textBackboneOnly
    ) -> String? {
        if let forbidden = EditProgramValidator.forbiddenTargetKind(for: path, scope: scope) {
            return forbidden.rawValue
        }
        let segments = path.split(separator: ".").map { $0.lowercased() }
        if scope == .textBackboneOnly, segments.contains(where: extraProtectedSegments.contains) {
            return "multimodal_tower"
        }
        if MoERWPipeline.isRouterPath(path)
            || segments.contains("router")
            || segments.contains("per_expert_scale")
            || segments.last == "gate" {
            return "moe_router"
        }
        if MACaQRefiner.isExcludedTargetPath(path) {
            return "macaq_excluded"
        }
        if PVTuner.textBlockIndex(path) == nil {
            return "non_text_block"
        }
        return nil
    }

    public static func buildExclusionMask(
        modulePaths: [String],
        scope: EditTargetScope = .textBackboneOnly
    ) -> MedGemmaLayerExclusionMask {
        var quantizable: [String] = []
        var excluded: [String: String] = [:]
        for path in modulePaths.sorted() {
            if let reason = exclusionReason(for: path, scope: scope) {
                excluded[path] = reason
            } else {
                quantizable.append(path)
            }
        }
        return MedGemmaLayerExclusionMask(
            targetScope: scope,
            quantizablePaths: quantizable,
            excludedReasons: excluded)
    }

    public static func inspectExclusionMask(
        model: Module,
        plan: MedGemmaQuantizationPlan
    ) -> MedGemmaLayerExclusionMask {
        let leafPaths = model.namedModules().compactMap { path, mod -> String? in
            isQuantizableLeafModule(mod) ? path : nil
        }
        return buildExclusionMask(modulePaths: leafPaths, scope: plan.targetScope)
    }

    public static func verifyCompatibility(
        model: any LanguageModel,
        profile: MedGemma2Profile,
        config: [String: Any]? = nil,
        plan: MedGemmaQuantizationPlan? = nil
    ) throws(BasaltError) -> MedGemmaCompatibilityReport {
        let topology = try validatedTopology(config: config, profile: profile)
        let root = model as Module
        let hasSwitch = root.namedModules().contains { $0.1 is SwitchLinear }
        if profile.isMoE && !hasSwitch {
            throw .modelConfigurationInvalid(
                path: profile.repoId,
                reason: "medgemma2 MoE variant requires SwitchLinear expert layers")
        }
        try validateUnifiedModelAudioIfNeeded(model: model, profile: profile)
        let activePlan: MedGemmaQuantizationPlan = if let plan {
            plan
        } else {
            try MedGemmaQuantizationPlan.build(profile: profile)
        }
        let mask = inspectExclusionMask(model: root, plan: activePlan)
        let logits = try evaluateProbeLogits(model: model, repoId: profile.repoId)
        return MedGemmaCompatibilityReport(
            variant: profile.variant,
            topologyValidated: topology != nil,
            hasMoERouting: hasSwitch,
            kvDonorCount: topology?.kvDonorForLayers.count ?? 0,
            kEqVLayerCount: topology?.kEqVLayers.count ?? 0,
            quantizableLayerCount: mask.quantizablePaths.count,
            protectedLayerCount: mask.excludedReasons.count,
            logitsCount: logits.count,
            allLogitsFinite: !logits.isEmpty && logits.allSatisfy(\.isFinite))
    }

    static func attachAudio(
        _ clips: [[Float]],
        to input: LMInput,
        model: Gemma4Unified,
        marker: String = "<|audio|>"
    ) throws(BasaltError) -> LMInput {
        guard let layout = AudioPromptLayout(model.config, marker: marker) else {
            throw .modelConfigurationInvalid(
                path: model.config.modelType,
                reason: "Gemma4Unified lacks audio_config or audio_token_id")
        }
        return try layout.attach(clips, to: input)
    }
}

extension MedGemma2RuntimeAdapter {
    private static func validateUnifiedAudio(
        configData: Data,
        audios: [AudioInput],
        audioMarker: String,
        repoId: String
    ) throws(BasaltError) -> MedGemmaAudioLayoutSummary {
        let config: Gemma4UnifiedConfiguration
        do {
            config = try JSONDecoder.json5().decode(Gemma4UnifiedConfiguration.self, from: configData)
        } catch {
            throw .modelConfigurationInvalid(
                path: repoId,
                reason: "failed to decode Gemma4UnifiedConfiguration: \(error.localizedDescription)")
        }
        guard let layout = AudioPromptLayout(config, marker: audioMarker) else {
            throw .modelConfigurationInvalid(
                path: repoId,
                reason: "gemma4_unified audio_config or audio_token_id is missing or invalid")
        }
        let nonEmptyClips = audios.map(\.samples).filter { !$0.isEmpty }
        let counts = nonEmptyClips.isEmpty ? [] : try layout.tokenCounts(nonEmptyClips)
        return MedGemmaAudioLayoutSummary(
            audioTokenId: layout.token,
            samplesPerToken: layout.samplesPerToken,
            maxAudioTokens: layout.maxTokens ?? config.audioSoftTokensPerImage,
            boaTokenId: layout.begin,
            eoaTokenId: layout.end,
            expectedAudioTokenCount: counts.reduce(0, +))
    }

    private static func isQuantizableLeafModule(_ module: Module) -> Bool {
        module is Linear
            || module is QuantizedLinear
            || module is NF4Linear
            || module is SwitchLinear
            || module is QuantizedSwitchLinear
            || module is MACaQQuantizedLinear
            || module is MACaQSwitchLinear
    }

    private static func validatedTopology(
        config: [String: Any]?,
        profile: MedGemma2Profile
    ) throws(BasaltError) -> Gemma4EditTopology? {
        guard let config else { return nil }
        guard let topology = Gemma4EditTopology(config: config) else {
            throw .modelConfigurationInvalid(
                path: profile.repoId,
                reason: "Gemma4EditTopology rejected config for \(profile.modelType)")
        }
        return topology
    }

    private static func validateUnifiedModelAudioIfNeeded(
        model: any LanguageModel,
        profile: MedGemma2Profile
    ) throws(BasaltError) {
        guard profile.supportsAudio, let unified = model as? Gemma4Unified else { return }
        guard AudioPromptLayout(unified.config, marker: "<|audio|>") != nil else {
            throw .modelConfigurationInvalid(
                path: profile.repoId,
                reason: "Gemma4Unified model lacks valid AudioPromptLayout configuration")
        }
    }

    private static func evaluateProbeLogits(
        model: any LanguageModel,
        repoId: String
    ) throws(BasaltError) -> [Float] {
        do {
            let cache = try model.newCache(parameters: nil)
            let tokens = MLXArray([Int32(1), Int32(2), Int32(3)]).reshaped(1, 3)
            let output = model(LMInput.Text(tokens: tokens), cache: cache, state: nil)
            let last = output.logits[0, -1].asType(.float32)
            eval(last)
            return last.asArray(Float.self)
        } catch {
            throw .modelInferenceError(details: "\(repoId) compatibility forward failed: \(error.localizedDescription)")
        }
    }
}
