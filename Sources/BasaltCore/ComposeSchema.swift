import Foundation

public enum ComposeSchema {
    public enum Kind: Sendable, Equatable {
        case string, number, integer, boolean, duration, names, integers
        case choice([String])
        case section(String)
        case sections(String)
        case list(String)
        case nameOrSection(String)
        case namesOrSection(String)
        case suiteMap(item: String, section: String)
        case variables
    }

    public struct Field: Sendable, Equatable {
        public let name: String
        public let kind: Kind
        public let since: Int

        init(_ name: String, _ kind: Kind, since: Int = 1) {
            (self.name, self.kind, self.since) = (name, kind, since)
        }
    }

    public static let versions = 1 ... 3

    public static var sections: [String: [Field]] {
        baseSections.merging(pilotWaveSections) { _, b in b }
    }

    private static let baseSections: [String: [Field]] = [
        "root": [
            Field("version", .choice(["1", "2", "2.2", "3"])), Field("name", .string), Field("memory", .choice(PipelineMemory.allCases.map(\.rawValue))),
            Field("budget", .section("budget")), Field("models", .sections("model")), Field("pipeline", .section("pipeline")),
            Field("pipelines", .sections("pipeline")), Field("experimental", .section("experimental")), Field("mcp", .section("mcp")),
            Field("variables", .variables, since: 2), Field("profiles", .sections("profile"), since: 2),
            Field("adapters", .sections("compose_adapter"), since: 2),
            Field("benchmarks", .section("benchmarks"), since: 2),
            Field("voice", .section("voice_v22"), since: 2),
            Field("music", .section("music_v22"), since: 2),
            Field("video", .section("video_v22"), since: 2),
            Field("train", .section("train_v22"), since: 2), Field("cluster", .section("cluster_v22"), since: 2), Field("reasoning_monitor", .section("reasoning_monitor"), since: 2),
            Field("containers", .sections("compose_container"), since: 2),
            Field("graphs", .sections("graph"), since: 3),
            Field("vault", .section("vault"), since: 2),
            Field("attestation", .section("attestation"), since: 2),
            Field("pilot_wave", .section("pilot_wave"), since: 3),
        ],
        "experimental": [
            Field("zero_copy_body", .boolean), Field("ple_on_disk", .boolean), Field("smallm_kernel", .boolean), Field("q3_kernel", .boolean), Field("learned_levels_kernel", .boolean), Field("kv_shared_row", .boolean), Field("kv_unrotated_key", .boolean), Field("speech_analyzer", .boolean),
            Field("image_fallback", .choice(["ocr"])), Field("image_token_budget", .integer), Field("ane_vision_tower", .string),
            Field("telemetry_confidence_every", .integer), Field("adaptive_thinking_budget", .boolean),
            Field("reasoning_loop_threshold", .number), Field("reasoning_repetition_penalty", .number),
            Field("samplers", .boolean), Field("mtp_draft_head", .boolean), Field("mtp_draft_experts", .integer),
            Field("expert_streaming", .boolean), Field("expert_cache_gb", .number),
            Field("expert_routing_telemetry", .boolean),
            Field("kv_head_split", .number), Field("quest_top_k", .integer), Field("rope_yarn", .number),
            Field("paged_kv", .boolean),
            Field("ring_attention", .integer),
        ],
        "mcp": [
            Field("enabled", .boolean), Field("rest", .boolean), Field("research_tools", .boolean),
            Field("enable", .names), Field("disable", .names), Field("image_dirs", .names),
        ],
        "model": [
            Field("source", .string), Field("keep", .choice(ComposeSpec.Keep.allCases.map(\.rawValue))), Field("idle_unload", .duration),
            Field("api_key_env", .string), Field("data", .choice([ComposeSpec.noPerceived])), Field("budget", .section("budget")),
            Field("profiles", .names, since: 2),
            Field("speculative", .section("model_speculative"), since: 2),
            Field("diffusion_text", .section("diffusion_text"), since: 2),
        ],
        "pipeline": [
            Field("perceive", .section("perceive")), Field("decide", .section("decide")),
            Field("answer", .nameOrSection("answer")), Field("speak", .namesOrSection("speak")),
            Field("imagine", .namesOrSection("imagine")),
            Field("profiles", .names, since: 2),
        ],
        "speak": [
            Field("chain", .names), Field("voice", .string), Field("language", .string),
            Field("reference_audio", .string),
            Field("on_gpu_busy", .choice(SpeechOnGPUBusy.allCases.map(\.rawValue))),
            Field("sentence_streaming", .boolean),
            Field("format", .choice(SpeechAudioFormat.allCases.map(\.rawValue))),
            Field("exaggeration", .number), Field("max_ttfa_ms", .integer),
        ],
        "imagine": [
            Field("chain", .names), Field("upsample_via", .string), Field("share_encoder", .string),
            Field("share_text_encoder_with", .string, since: 2), Field("kv_cache_references", .boolean, since: 2),
            Field("rgba", .boolean, since: 2), Field("upscale", .section("imagine_upscale"), since: 2),
            Field("decoder_via", .string), Field("steps", .integer), Field("size", .string),
            Field("format", .choice(ImageOutputFormat.allCases.map(\.rawValue))),
            Field("teacache_threshold", .number), Field("preview_every_steps", .integer),
            Field("candidates", .integer), Field("judge_via", .string),
            Field("on_gpu_busy", .choice(ImageOnGPUBusy.allCases.map(\.rawValue))),
        ],
        "perceive": [Field("documents", .names), Field("audio", .names)],
        "decide": [
            Field("cascade", .names), Field("escalate_below", .number), Field("abstain_below", .number), Field("min_margin", .number),
            Field("epistemic", .section("epistemic"), since: 2),
        ],
        "epistemic": [
            Field("enabled", .boolean), Field("support_threshold", .number), Field("refutation_threshold", .number),
            Field("tool_threshold", .number),
            Field("on_no_evidence", .choice(EpistemicGateSpec.NoEvidencePolicy.allCases.map(\.rawValue))),
            Field("on_conflict", .choice(EpistemicGateSpec.ConflictPolicy.allCases.map(\.rawValue))),
            Field("abstain_message", .string),
        ],
        "reasoning_monitor": [Field("enabled", .boolean), Field("max_non_language_share", .number), Field("max_loop_rate", .number), Field("threshold_action", .choice(ReasoningMonitorVerdict.Action.allCases.map(\.rawValue))), Field("rules", .list("reasoning_monitor_rule"))],
        "reasoning_monitor_rule": [Field("id", .string), Field("pattern", .string), Field("action", .choice(ReasoningMonitorVerdict.Action.allCases.map(\.rawValue))), Field("severity_score", .number), Field("reason", .string)],
        "answer": [Field("model", .string), Field("adapter", .string, since: 2), Field("routes", .list("route"))],
        "route": [Field("when", .section("when")), Field("model", .string), Field("adapter", .string, since: 2), Field("fallback", .string)],
        "when": [
            Field("modality", .choice(AnswerRoute.Modality.allCases.map(\.rawValue))), Field("decide", .variables),
            Field("prompt_tokens", .section("over")), Field("escalated", .boolean), Field("cost_left", .boolean),
        ],
        "over": [Field("over", .integer)],
        "budget": [Field("usd_per_day", .number)],
        "profile": [Field("when", .section("machine")), Field("variables", .variables)],
        "machine": [Field("memory_gb", .section("range")), Field("chip", .string)],
        "range": [Field("under", .number), Field("over", .number)],
        "benchmarks": [
            Field("defaults", .section("benchmark_defaults"), since: 2),
            Field("suites", .suiteMap(item: "benchmark_task", section: "benchmark_suite"), since: 2),
        ],
        "benchmark_defaults": [
            Field("seed", .integer), Field("temperature", .number),
            Field("gpu_lock", .boolean), Field("output_dir", .string),
        ],
        "benchmark_suite": [
            Field("profiles", .names), Field("budget", .section("benchmark_budget")),
            Field("tasks", .list("benchmark_task")),
        ],
        "benchmark_budget": [Field("usd_max", .number), Field("max_minutes", .number)],
        "benchmark_task": [
            Field("adapter", .choice(BenchmarkAdapterID.known.sorted())), Field("dataset", .string),
            Field("target", .string), Field("params", .variables),
            Field("gates", .section("benchmark_gates")), Field("submit", .section("benchmark_submit")),
        ],
        "benchmark_gates": [
            Field("min_decode_tps", .number), Field("max_peak_gb", .number), Field("min_accuracy", .number),
            Field("max_p50_ms", .number), Field("max_ppl", .number), Field("max_ece", .number),
        ],
        "benchmark_submit": [
            Field("target", .choice(SubmissionTarget.allCases.map(\.rawValue))), Field("api_key_env", .string),
            Field("endpoint", .string), Field("subset", .string), Field("split", .string),
        ],
        "compose_adapter": adapterFields,
        "adapter_corpus": [
            Field("source", .string), Field("subset", .string), Field("split", .string),
            Field("max_rows", .integer), Field("min_pass_rate", .number),
            Field("include_reasoning", .boolean), Field("seed", .integer),
        ],
        "adapter_gate": [
            Field("max_kl", .number), Field("max_ppl_rise", .number), Field("held_out", .names),
        ],
        "model_speculative": [
            Field("mode", .choice(ModelSpeculativeSpec.validModes.sorted())),
            Field("drafter", .string), Field("block_size", .integer),
            Field("verify", .choice(ModelSpeculativeSpec.validVerifiers.sorted())),
        ],
        "diffusion_text": [
            Field("dual_kv_cache", .boolean), Field("confidence_threshold", .number), Field("contrastive_alpha", .number),
        ],
        "imagine_upscale": [
            Field("model", .string), Field("steps", .integer), Field("target_resolution", .integer),
        ],
        "voice_v22": [
            Field("mode", .choice(VoiceDuplexSpec.validModes.sorted())), Field("sts_model", .string),
            Field("denoise", .string), Field("turn_detection", .section("voice_turn_detection")),
            Field("tts_fallback", .string), Field("aligner", .string),
        ],
        "voice_turn_detection": [
            Field("model", .string), Field("diarization", .string),
        ],
        "music_v22": [
            Field("model", .string), Field("steps", .integer), Field("duration_seconds", .integer),
        ],
        "video_v22": [
            Field("model", .string), Field("vae_tiling", .boolean), Field("sta_sparse", .boolean),
            Field("fps", .integer), Field("frames", .integer),
        ],
        "train_v22": [
            Field("method", .choice(ComposeTrainSpec.validMethods.sorted())),
            Field("segments", .integer), Field("ema_decay", .number),
        ],
        "cluster_v22": [
            Field("topology", .choice(ComposeClusterSpec.validTopologies.sorted())),
            Field("peers", .names),
            Field("compression", .choice(ComposeClusterSpec.validCompressions.sorted())),
        ],
        "compose_container": containerFields,
        "vault": vaultFields,
        "attestation": attestationFields,
    ]
}

extension ComposeSchema {
    private static let pilotWaveSections: [String: [Field]] = [
        "pilot_wave": [
            Field("enabled", .boolean, since: 3), Field("base", .string, since: 3),
            Field("mup", .section("pilot_wave_mup"), since: 3), Field("wsd", .section("pilot_wave_wsd"), since: 3),
            Field("lawa", .section("pilot_wave_lawa"), since: 3), Field("trunk_dir", .string, since: 3),
            Field("seed", .integer, since: 3), Field("max_seq_len", .integer, since: 3),
            Field("batch_size", .integer, since: 3),
        ],
        "pilot_wave_mup": [
            Field("enabled", .boolean, since: 3), Field("base_width", .integer, since: 3),
            Field("width", .integer, since: 3), Field("base_learning_rate", .number, since: 3),
            Field("weight_decay", .number, since: 3), Field("muon_momentum", .number, since: 3),
            Field("ns_steps", .integer, since: 3), Field("scale_logits_by_width", .boolean, since: 3),
        ],
        "pilot_wave_wsd": [
            Field("warmup_steps", .integer, since: 3), Field("stable_steps", .integer, since: 3),
            Field("decay_steps", .integer, since: 3), Field("decay_kind", .choice(WSDScheduleConfig.DecayKind.allCases.map(\.rawValue)), since: 3),
            Field("min_lr_ratio", .number, since: 3), Field("trunk_checkpoint_steps", .integers, since: 3),
            Field("trunk_every", .integer, since: 3), Field("branches", .list("pilot_wave_branch"), since: 3),
        ],
        "pilot_wave_branch": [
            Field("name", .string, since: 3), Field("from_step", .integer, since: 3),
            Field("decay_steps", .integer, since: 3), Field("decay_kind", .choice(WSDScheduleConfig.DecayKind.allCases.map(\.rawValue)), since: 3),
            Field("min_lr_ratio", .number, since: 3), Field("seed", .integer, since: 3),
            Field("data_tag", .string, since: 3),
        ],
        "pilot_wave_lawa": [
            Field("enabled", .boolean, since: 3), Field("window_size", .integer, since: 3),
            Field("sample_interval", .integer, since: 3), Field("start_step", .integer, since: 3),
            Field("precision", .choice(LAWAConfig.Precision.allCases.map(\.rawValue)), since: 3),
        ],
    ]
}

extension ComposeSchema {
    private static let graphSections: [String: [Field]] = [
        "graph": [
            Field("budget", .section("graph_budget")),
            Field("steps", .list("graph_step")),
            Field("output", .string),
            Field("profiles", .names),
        ],
        "graph_budget": [
            Field("max_model_calls", .integer),
            Field("max_tokens", .integer),
            Field("max_seconds", .number),
            Field("usd_max", .number),
        ],
        "graph_retry": [
            Field("max", .integer),
        ],
        "graph_step": [
            Field("id", .string),
            Field("type", .choice(GraphStepType.allCases.map(\.rawValue))),
            Field("needs", .names),
            Field("when", .section("when")),
            Field("in", .variables),
            Field("out", .choice(GraphOutputKind.allCases.map(\.rawValue))),
            Field("timeout", .duration),
            Field("retry", .section("graph_retry")),
            Field("on_error", .string),
            Field("documents", .names),
            Field("audio", .names),
            Field("cascade", .names),
            Field("escalate_below", .number),
            Field("abstain_below", .number),
            Field("min_margin", .number),
            Field("epistemic", .section("epistemic")),
            Field("model", .string),
            Field("adapter", .string),
            Field("routes", .list("route")),
            Field("max_tokens", .integer),
            Field("temperature", .number),
            Field("tool", .string),
            Field("store", .choice(GraphMemoryStore.allCases.map(\.rawValue))),
            Field("operation", .choice(GraphMemoryOperation.allCases.map(\.rawValue))),
            Field("graph", .string),
        ],
    ]

    public static var allSections: [String: [Field]] {
        sections.merging(graphSections) { _, graph in graph }
    }

    public static func keys(_ section: String, version: Int = versions.upperBound) -> Set<String> {
        Set((allSections[section] ?? []).filter { $0.since <= version }.map(\.name))
    }

    public static func since(_ key: String, in section: String) -> Int {
        allSections[section]?.first { $0.name == key }?.since ?? 1
    }

    public static var allKeys: Set<String> { Set(allSections.values.flatMap { $0.map(\.name) }) }

    static let adapterFields: [Field] = [
        Field("base", .string),
        Field("method", .choice([
            "lora", "dora", "qalora", "adalora", "phm", "oft", "moe_lora",
            "vera", "fourierft", "hira", "rora", "lrlora", "red",
            "bitfit", "shira", "waveft", "fishmask", "diff_pruning",
            "ia3", "adapter_h", "adapter_p", "prefix_tuning", "prompt_tuning", "p_tuning", "mam", "unipelt",
        ])),
        Field("qalora_group_size", .integer),
        Field("vera_rank", .integer), Field("vera_d_initial", .number), Field("vera_seed", .integer),
        Field("basis_seed", .integer), Field("fourierft_n", .integer), Field("hira_allow_all_layers", .boolean),
        Field("rora_rank_power", .number), Field("rora_gamma", .boolean), Field("lrlora_knots", .integer),
        Field("bitfit_mode", .choice(BitFitMode.allCases.map(\.rawValue))),
        Field("sparse_count", .integer), Field("sparse_ratio", .number),
        Field("shira_mask", .choice(SHiRAMaskStrategy.allCases.map(\.rawValue))),
        Field("waveft_wavelet", .choice(WaveletFamily.allCases.map(\.rawValue))),
        Field("fishmask_samples", .integer), Field("l0_weight", .number), Field("diff_pruning_allow_all_layers", .boolean),
        Field("rank", .integer), Field("target_rank", .integer), Field("scale", .number),
        Field("lora_alpha", .number), Field("use_rslora", .boolean),
        Field("prefix_length", .integer), Field("bottleneck_dim", .integer),
        Field("prompt_reparam_dim", .integer), Field("adapter_scaling", .number),
        Field("ia3_targets", .names),
        Field("ulmfit_stlr", .boolean), Field("ulmfit_stlr_cut_frac", .number), Field("ulmfit_stlr_ratio", .number),
        Field("ulmfit_discriminative_divisor", .number),
        Field("ulmfit_gradual_unfreeze", .boolean), Field("ulmfit_unfreeze_every", .integer),
        Field("moe_experts", .integer), Field("moe_top_k", .integer),
        Field("moe_shared_a", .boolean), Field("moe_load_balance_weight", .number),
        Field("orth_reg_weight", .number), Field("warmup_steps", .integer),
        Field("prune_interval", .integer), Field("beta1", .number),
        Field("beta2", .number), Field("final_fraction", .number),
        Field("adapter_init", .choice(AdapterInitMethod.allCases.map(\.rawValue))),
        Field("svd_niter", .integer), Field("calibration_samples", .integer),
        Field("eva_redistribute_ranks", .boolean), Field("corda_protected_prompts", .string),
        Field("loram_energy_select", .boolean),
        Field("spectral_export", .choice(SpectralExportMode.allCases.map(\.rawValue))),
        Field("hypercomplex_dim", .integer), Field("factor_rank", .integer), Field("shared_basis", .boolean),
        Field("block_size", .integer), Field("parameterization", .choice(OrthogonalParameterization.allCases.map(\.rawValue))),
        Field("block_shared", .boolean), Field("corpus", .section("adapter_corpus")),
        Field("output", .string), Field("layers", .integers),
        Field("iterations", .integer), Field("batch_size", .integer),
        Field("learning_rate", .number), Field("max_seq_len", .integer),
        Field("optimizer", .choice(TrainingOptimizerKind.allCases.map(\.rawValue))),
        Field("lora_plus_ratio", .number), Field("quantized_base_bits", .integer),
        Field("checkpoint_every", .integer), Field("gate", .section("adapter_gate")),
        Field("profiles", .names),
    ]

    public static var jsonSchema: String {
        var definitions: [String: Any] = [:]
        for (name, fields) in allSections {
            var entry = object(fields)
            if name == "benchmarks" {
                entry["additionalProperties"] = suiteValueSchema(item: "benchmark_task", section: "benchmark_suite")
            }
            definitions[name] = entry
        }
        let schema: [String: Any] = [
            "$schema": "https://json-schema.org/draft/2020-12/schema", "title": "basalt compose file", "$ref": "#/$defs/root", "$defs": definitions,
        ]
        let data = (try? JSONSerialization.data(withJSONObject: schema, options: [.prettyPrinted, .sortedKeys])) ?? Data()
        return String(decoding: data, as: UTF8.self)
    }

    static func suiteValueSchema(item: String, section: String) -> [String: Any] {
        ["oneOf": [["type": "array", "items": ["$ref": "#/$defs/\(item)"]], ["$ref": "#/$defs/\(section)"]]]
    }

    static func object(_ fields: [Field]) -> [String: Any] {
        ["type": "object", "additionalProperties": false, "properties": Dictionary(uniqueKeysWithValues: fields.map { ($0.name, json($0.kind)) })]
    }

    static func json(_ kind: Kind) -> [String: Any] {
        if let leaf = scalarJson(kind) { return leaf }
        switch kind {
        case .choice(let values): return ["enum": values]
        case .section(let name): return ["$ref": "#/$defs/\(name)"]
        case .sections(let name): return ["type": "object", "additionalProperties": ["$ref": "#/$defs/\(name)"]]
        case .list(let name): return ["type": "array", "items": ["$ref": "#/$defs/\(name)"]]
        case .nameOrSection(let name): return ["oneOf": [["type": "string"], ["$ref": "#/$defs/\(name)"]]]
        case .namesOrSection(let name):
            return ["oneOf": [["type": "string"], ["type": "array", "items": ["type": "string"]], ["$ref": "#/$defs/\(name)"]]]
        case .suiteMap(let item, let section): return ["type": "object", "additionalProperties": suiteValueSchema(item: item, section: section)]
        case .variables: return ["type": "object", "additionalProperties": ["type": ["string", "number", "boolean"]]]
        case .string, .number, .integer, .boolean, .duration, .names, .integers: return [:]
        }
    }

    private static func scalarJson(_ kind: Kind) -> [String: Any]? {
        switch kind {
        case .string: ["type": "string"]
        case .number: ["type": "number"]
        case .integer: ["type": "integer"]
        case .boolean: ["type": "boolean"]
        case .duration: ["oneOf": [["type": "integer"], ["type": "string", "pattern": "^[0-9]+[smh]$"]]]
        case .names: ["type": "array", "items": ["type": "string"]]
        case .integers: ["type": "array", "items": ["type": "integer"]]
        default: nil
        }
    }
}
