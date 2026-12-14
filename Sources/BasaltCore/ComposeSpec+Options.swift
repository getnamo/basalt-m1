import Foundation

extension ComposeSpec {
    public struct Experimental: Sendable, Equatable {
        public var zeroCopyBody = false
        public var smallMKernel = false
        public var q3Kernel = false
        public var learnedLevelsKernel = false
        public var vectorCodebookKernel = false
        public var pleOnDisk = false
        public var kvSharedRow = false
        public var kvUnrotatedKey = false
        public var pagedKV = false
        public var speechAnalyzer = false
        public var imageFallback: String?
        public var aneVisionTower: String?
        public var imageTokenBudget: Int?
        public var telemetryConfidenceEvery: Int?
        public var adaptiveThinkingBudget = false
        public var reasoningLoopThreshold: Double?
        public var reasoningRepetitionPenalty: Double?
        public var samplers = false
        public var mtpDraftHead = false
        public var mtpDraftExperts: Int?
        public var expertStreaming = false
        public var expertCacheGB: Double?
        public var expertRoutingTelemetry = false
        public var kvHeadSplit: Double?
        public var questTopK: Int?
        public var ropeYarn: Double?
        public var ringAttention: Int?

        public init() {}
    }

    public struct MCP: Sendable, Equatable {
        public var enabled = false
        public var rest = false
        public var researchTools = false
        public var enable: [String] = []
        public var disable: [String] = []
        public var imageDirs: [String] = []

        public init() {}
    }

    public var usesSpeechAnalyzer: Bool {
        experimental.speechAnalyzer
            || audio.contains(Self.speechAnalyzer)
            || graphs.values.contains { graph in
                graph.steps.contains { $0.type == .perceive && $0.audio.contains(Self.speechAnalyzer) }
            }
    }

    var experimentalIssues: [Issue] {
        var issues: [Issue] = []
        if let fallback = experimental.imageFallback, fallback != "ocr" {
            issues.append(Issue("experimental.image_fallback", "must be ocr"))
        }
        if let every = experimental.telemetryConfidenceEvery, every < 0 {
            issues.append(Issue("experimental.telemetry_confidence_every", "must be 0 or a positive integer"))
        }
        if let threshold = experimental.reasoningLoopThreshold,
           !ReasoningTelemetryMath.isValidReasoningLoopThreshold(threshold) {
            issues.append(Issue("experimental.reasoning_loop_threshold", "must lie in (0, 1]"))
        }
        if let penalty = experimental.reasoningRepetitionPenalty,
           !ReasoningTelemetryMath.isValidReasoningRepetitionPenalty(penalty) {
            issues.append(Issue("experimental.reasoning_repetition_penalty", "must lie in (1, 2]"))
        }
        if let tower = experimental.aneVisionTower, !Self.isVisionTowerBundle(tower) {
            issues.append(Issue("experimental.ane_vision_tower", "\(tower) is not a Core AI vision tower bundle (metadata.json and tower.aimodel)"))
        }
        if let cacheGB = experimental.expertCacheGB {
            if !experimental.expertStreaming {
                issues.append(Issue("experimental.expert_cache_gb", "needs experimental.expert_streaming: true"))
            }
            if !(cacheGB > 0) || !cacheGB.isFinite {
                issues.append(Issue("experimental.expert_cache_gb", "must be positive"))
            }
        }
        if let factor = experimental.ropeYarn, !(factor > 1 && factor <= 64) {
            issues.append(Issue("experimental.rope_yarn", "must lie in (1, 64]"))
        }
        if let split = experimental.kvHeadSplit, !(0.05 ... 1).contains(split) {
            issues.append(Issue("experimental.kv_head_split", "must lie between 0.05 and 1"))
        }
        if let topK = experimental.questTopK {
            if !(1 ... 4096).contains(topK) {
                issues.append(Issue("experimental.quest_top_k", "must lie between 1 and 4096"))
            }
            if experimental.kvHeadSplit != nil {
                issues.append(Issue("experimental.quest_top_k", "does not combine with experimental.kv_head_split"))
            }
        }
        if let k = experimental.mtpDraftExperts, k < 1 {
            issues.append(Issue("experimental.mtp_draft_experts", "must be at least 1"))
        }
        return issues
    }

    var imageTokenBudgetIssues: [Issue] {
        guard let budget = experimental.imageTokenBudget, !ImageTokenBudget.supported.contains(budget) else { return [] }
        return [Issue("experimental.image_token_budget", "must be one of \(ImageTokenBudget.supportedList)")]
    }

    var mcpIssues: [Issue] {
        var issues: [Issue] = []
        do {
            _ = try MCPToolFilter(enable: mcp.enable)
        } catch {
            issues.append(Issue("mcp.enable", error.description))
        }
        do {
            _ = try MCPToolFilter(disable: mcp.disable)
        } catch {
            issues.append(Issue("mcp.disable", error.description))
        }
        return issues
    }

    var reasoningMonitorIssues: [Issue] {
        reasoningMonitor.validationIssues().map { Issue($0.field, $0.message) }
    }

    static func isVisionTowerBundle(_ path: String) -> Bool {
        let directory = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        return FileManager.default.fileExists(atPath: directory.appending(component: "metadata.json").path)
            && FileManager.default.fileExists(atPath: directory.appending(component: "tower.aimodel").path)
    }
}

extension ComposeSpec {
    var optionArguments: [String] {
        var arguments: [String] = []
        for (enabled, flag) in [
            (experimental.zeroCopyBody, "--experimental-zero-copy-body"),
            (experimental.smallMKernel, "--experimental-smallm-kernel"),
            (experimental.q3Kernel, "--experimental-q3-kernel"),
            (experimental.learnedLevelsKernel, "--experimental-learned-levels-kernel"),
            (experimental.vectorCodebookKernel, "--experimental-vector-codebook-kernel"),
            (experimental.pleOnDisk, "--experimental-ple-on-disk"),
            (experimental.kvSharedRow, "--experimental-kv-shared-row"),
            (experimental.kvUnrotatedKey, "--experimental-kv-unrotated-key"),
            (experimental.pagedKV, "--experimental-paged-kv"),
            (experimental.adaptiveThinkingBudget, "--experimental-adaptive-thinking-budget"),
            (experimental.samplers, "--experimental-samplers"),
            (experimental.mtpDraftHead, "--experimental-mtp-draft-head"),
            (experimental.expertStreaming, "--experimental-expert-streaming"),
            (experimental.expertRoutingTelemetry, "--expert-routing-telemetry"),
            (mcp.enabled, "--mcp"),
            (mcp.rest, "--rest"),
            (mcp.researchTools, "--research-tools"),
        ] where enabled {
            arguments.append(flag)
        }
        if let fallback = experimental.imageFallback { arguments += ["--image-fallback", fallback] }
        if let tower = experimental.aneVisionTower { arguments += ["--experimental-ane-vision-tower", (tower as NSString).expandingTildeInPath] }
        if let budget = experimental.imageTokenBudget { arguments += ["--image-token-budget", String(budget)] }
        if let every = experimental.telemetryConfidenceEvery { arguments += ["--telemetry-confidence-every", String(every)] }
        if let threshold = experimental.reasoningLoopThreshold {
            arguments += ["--experimental-reasoning-loop-threshold", String(threshold)]
        }
        if let penalty = experimental.reasoningRepetitionPenalty {
            arguments += ["--experimental-reasoning-repetition-penalty", String(penalty)]
        }
        if let cacheGB = experimental.expertCacheGB { arguments += ["--expert-cache-gb", String(cacheGB)] }
        if let split = experimental.kvHeadSplit { arguments += ["--kv-head-split", String(split)] }
        if let topK = experimental.questTopK { arguments += ["--quest-top-k", String(topK)] }
        if let factor = experimental.ropeYarn { arguments += ["--rope-yarn", String(factor)] }
        if let shards = experimental.ringAttention { arguments += ["--experimental-ring-attention", String(shards)] }
        if let draftExperts = experimental.mtpDraftExperts { arguments += ["--experimental-mtp-draft-experts", String(draftExperts)] }
        arguments += mcp.enable.flatMap { ["--mcp-enable", $0] }
        arguments += mcp.disable.flatMap { ["--mcp-disable", $0] }
        arguments += mcp.imageDirs.flatMap { ["--image-dir", ($0 as NSString).expandingTildeInPath] }
        return arguments
    }

    func hotReloadedExperimentalKeys(to next: ComposeSpec) -> [String] {
        var changed: [String] = []
        if usesSpeechAnalyzer != next.usesSpeechAnalyzer { changed.append("speech_analyzer") }
        if experimental.imageFallback != next.experimental.imageFallback { changed.append("image_fallback") }
        if (experimental.telemetryConfidenceEvery ?? 0) != (next.experimental.telemetryConfidenceEvery ?? 0) {
            changed.append("telemetry_confidence_every")
        }
        if experimental.adaptiveThinkingBudget != next.experimental.adaptiveThinkingBudget {
            changed.append("adaptive_thinking_budget")
        }
        if reasoningMonitor != next.reasoningMonitor {
            changed.append("reasoning_monitor")
        }
        return changed
    }

    func experimentalRestartReason(to next: ComposeSpec) -> String? {
        let checks: [(Bool, String)] = [
            (experimental.zeroCopyBody != next.experimental.zeroCopyBody, "experimental.zero_copy_body is configured when the HTTP server starts"),
            (experimental.smallMKernel != next.experimental.smallMKernel, "experimental.smallm_kernel is enabled once for the process at start"),
            (experimental.q3Kernel != next.experimental.q3Kernel, "experimental.q3_kernel is enabled once for the process at start"),
            (experimental.learnedLevelsKernel != next.experimental.learnedLevelsKernel, "experimental.learned_levels_kernel is enabled once for the process at start"),
            (experimental.vectorCodebookKernel != next.experimental.vectorCodebookKernel, "experimental.vector_codebook_kernel is enabled once for the process at start"),
            (experimental.pleOnDisk != next.experimental.pleOnDisk, "experimental.ple_on_disk is bound to the model load at start"),
            (experimental.kvSharedRow != next.experimental.kvSharedRow, "experimental.kv_shared_row is bound to the engine configuration at start"),
            (experimental.kvUnrotatedKey != next.experimental.kvUnrotatedKey, "experimental.kv_unrotated_key is bound to the engine configuration at start"),
            (experimental.pagedKV != next.experimental.pagedKV, "experimental.paged_kv is bound to the engine configuration at start"),
            (experimental.aneVisionTower != next.experimental.aneVisionTower, "experimental.ane_vision_tower is bound to the engine at start"),
            (experimental.imageTokenBudget != next.experimental.imageTokenBudget, "experimental.image_token_budget is bound to the engine configuration at start"),
            (experimental.samplers != next.experimental.samplers, "experimental.samplers is bound to the engine configuration at start"),
            (experimental.mtpDraftHead != next.experimental.mtpDraftHead, "experimental.mtp_draft_head is bound to the engine configuration at start"),
            (experimental.mtpDraftExperts != next.experimental.mtpDraftExperts, "experimental.mtp_draft_experts is bound to the engine configuration at start"),
            (experimental.reasoningLoopThreshold != next.experimental.reasoningLoopThreshold, "experimental.reasoning_loop_threshold is bound to the engine configuration at start"),
            (experimental.reasoningRepetitionPenalty != next.experimental.reasoningRepetitionPenalty, "experimental.reasoning_repetition_penalty is bound to the engine configuration at start"),
            (experimental.expertStreaming != next.experimental.expertStreaming || experimental.expertCacheGB != next.experimental.expertCacheGB,
             "experimental.expert_streaming is bound to the engine configuration at start"),
            (experimental.expertRoutingTelemetry != next.experimental.expertRoutingTelemetry,
             "experimental.expert_routing_telemetry is bound to the model load at start"),
            (experimental.kvHeadSplit != next.experimental.kvHeadSplit, "experimental.kv_head_split is bound to the engine configuration at start"),
            (experimental.questTopK != next.experimental.questTopK, "experimental.quest_top_k is bound to the engine configuration at start"),
            (experimental.ropeYarn != next.experimental.ropeYarn, "experimental.rope_yarn is bound to the model load at start"),
            (experimental.ringAttention != next.experimental.ringAttention, "experimental.ring_attention is bound to the engine configuration at start"),
            (mcp != next.mcp, "mcp options are bound to the server transport at start"),
        ]
        return checks.first(where: \.0)?.1
    }
}
