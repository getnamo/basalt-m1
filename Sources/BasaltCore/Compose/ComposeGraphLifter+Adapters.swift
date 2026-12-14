import Foundation

extension ComposeGraphLifter {
    static func adapterYAML(name: String, adapter: ComposeAdapterSpec) -> [String] {
        var out = ["  \(name):", "    base: \(adapter.base)"]
        out += adapterMethodYAML(adapter.method)
        out += adapterCorpusYAML(adapter.corpus)
        if let output = adapter.output, !output.hasPrefix("/"), !output.hasPrefix("~") {
            out.append("    output: \(yamlScalar(output))")
        }
        if let layers = adapter.layers {
            out.append("    layers: [\(layers.map(String.init).joined(separator: ", "))]")
        }
        out += [
            "    iterations: \(adapter.iterations)",
            "    batch_size: \(adapter.batchSize)",
            "    learning_rate: \(formatNumber(Double(adapter.learningRate)))",
            "    max_seq_len: \(adapter.maxSeqLen)",
            "    optimizer: \(adapter.optimizer.rawValue)",
            "    lora_plus_ratio: \(formatNumber(Double(adapter.loraPlusRatio)))",
            "    checkpoint_every: \(adapter.checkpointEvery)",
        ]
        if let bits = adapter.quantizedBaseBits { out.append("    quantized_base_bits: \(bits)") }
        out += adapterExtraYAML(adapter)
        return out
    }

    private static func adapterCorpusYAML(_ corpus: CorpusSourceSpec) -> [String] {
        var out = ["    corpus:", "      source: \(yamlScalar(corpus.source))"]
        if let subset = corpus.subset { out.append("      subset: \(yamlScalar(subset))") }
        if let split = corpus.split { out.append("      split: \(yamlScalar(split))") }
        out.append("      max_rows: \(corpus.maxRows)")
        if let pass = corpus.minPassRate { out.append("      min_pass_rate: \(formatNumber(pass))") }
        out.append("      include_reasoning: \(corpus.includeReasoning)")
        out.append("      seed: \(corpus.seed)")
        return out
    }

    private static func adapterExtraYAML(_ adapter: ComposeAdapterSpec) -> [String] {
        var out: [String] = []
        if let sched = adapter.adaLoRASchedule {
            out += [
                "    orth_reg_weight: \(formatNumber(Double(sched.orthRegWeight)))",
                "    warmup_steps: \(sched.warmupSteps)",
                "    prune_interval: \(sched.pruneInterval)",
                "    beta1: \(formatNumber(Double(sched.importanceBeta)))",
                "    beta2: \(formatNumber(Double(sched.uncertaintyBeta)))",
                "    final_fraction: \(formatNumber(Double(sched.finalPruneFraction)))",
            ]
        }
        if let initMethod = adapter.adapterInit { out.append("    adapter_init: \(initMethod.rawValue)") }
        if let spectral = adapter.spectralOptions {
            out += [
                "    svd_niter: \(spectral.svdNiter)",
                "    calibration_samples: \(spectral.calibrationSamples)",
                "    eva_redistribute_ranks: \(spectral.evaRedistributeRanks)",
                "    loram_energy_select: \(spectral.loramEnergySelect)",
                "    spectral_export: \(spectral.exportMode.rawValue)",
            ]
            if let prompts = spectral.cordaProtectedPromptsPath {
                out.append("    corda_protected_prompts: \(yamlScalar(prompts))")
            }
        }
        if let gate = adapter.gate {
            out.append("    gate:")
            if let kl = gate.maxKL { out.append("      max_kl: \(formatNumber(Double(kl)))") }
            if let ppl = gate.maxPPLRise { out.append("      max_ppl_rise: \(formatNumber(Double(ppl)))") }
            if let held = gate.heldOut {
                out.append("      held_out: [\(held.map(yamlScalar).joined(separator: ", "))]")
            }
        }
        return out
    }

    private static func adapterMethodYAML(_ method: AdapterMethod) -> [String] {
        switch method {
        case .lora(let rank, let scale):
            ["    method: lora", "    rank: \(rank)", "    scale: \(formatNumber(Double(scale)))"]
        case .dora(let rank, let scale):
            ["    method: dora", "    rank: \(rank)", "    scale: \(formatNumber(Double(scale)))"]
        case .qalora(let rank, let groupSize, let scale):
            ["    method: qalora", "    rank: \(rank)", "    qalora_group_size: \(groupSize)", "    scale: \(formatNumber(Double(scale)))"]
        case .adalora(let initRank, let targetAvg, let scale):
            ["    method: adalora", "    rank: \(initRank)", "    target_rank: \(targetAvg)", "    scale: \(formatNumber(Double(scale)))"]
        case .phm(let dim, let factorRank, let sharedBasis, let scale):
            ["    method: phm", "    hypercomplex_dim: \(dim)", "    factor_rank: \(factorRank)", "    shared_basis: \(sharedBasis)", "    scale: \(formatNumber(Double(scale)))"]
        case .oft(let blockSize, let param, let blockShared):
            ["    method: oft", "    block_size: \(blockSize)", "    parameterization: \(param.rawValue)", "    block_shared: \(blockShared)"]
        case .moeLoRA(let cfg):
            [
                "    method: moe_lora", "    rank: \(cfg.rank)", "    moe_experts: \(cfg.numExperts)",
                "    moe_top_k: \(cfg.topK ?? min(2, cfg.numExperts))", "    moe_shared_a: \(cfg.sharedA)",
                "    scale: \(formatNumber(Double(cfg.scale)))", "    moe_load_balance_weight: \(formatNumber(Double(cfg.loadBalanceWeight)))",
            ]
        case .ia3(let cfg):
            ["    method: ia3", "    ia3_targets: [\(cfg.targets.map(yamlScalar).joined(separator: ", "))]"]
        case .softPrompt(let cfg):
            ["    method: \(cfg.variant.rawValue)", "    prefix_length: \(cfg.length)"]
                + (cfg.reparamHiddenDim.map { ["    prompt_reparam_dim: \($0)"] } ?? [])
        case .bottleneck(let cfg):
            [
                "    method: \(cfg.variant.rawValue)", "    bottleneck_dim: \(cfg.bottleneckDim)",
                "    prefix_length: \(cfg.prefixLength)", "    rank: \(cfg.loraRank)",
                "    adapter_scaling: \(formatNumber(Double(cfg.scaling)))",
            ] + (cfg.variant == .unipelt ? ["    scale: \(formatNumber(Double(cfg.loraScale)))"] : [])
        default:
            alternativeMethodYAML(method)
        }
    }

    private static func alternativeMethodYAML(_ method: AdapterMethod) -> [String] {
        switch method {
        case .vera(let cfg):
            ["    method: vera", "    vera_rank: \(cfg.rank)", "    vera_d_initial: \(formatNumber(Double(cfg.dInitial)))", "    scale: \(formatNumber(Double(cfg.scale)))", "    vera_seed: \(cfg.seed)"]
        case .fourierFT(let cfg):
            ["    method: fourierft", "    fourierft_n: \(cfg.n)", "    scale: \(formatNumber(Double(cfg.scale)))", "    basis_seed: \(cfg.seed)"]
        case .hira(let cfg):
            ["    method: hira", "    rank: \(cfg.rank)", "    scale: \(formatNumber(Double(cfg.scale)))", "    hira_allow_all_layers: \(cfg.allowAllLayers)"]
        case .rora(let cfg):
            ["    method: rora", "    rank: \(cfg.rank)", "    scale: \(formatNumber(Double(cfg.scale)))", "    rora_rank_power: \(formatNumber(Double(cfg.rankScalePower)))", "    rora_gamma: \(cfg.learnableResidualScale)"]
        case .lrLoRA(let cfg):
            ["    method: lrlora", "    rank: \(cfg.rank)", "    scale: \(formatNumber(Double(cfg.scale)))", "    lrlora_knots: \(cfg.numKnots)"]
        case .red(let cfg):
            ["    method: red", "    scale: \(formatNumber(Double(cfg.scale)))"]
        case .bitFit(let cfg):
            ["    method: bitfit", "    bitfit_mode: \(cfg.mode.rawValue)"]
        case .sparse(let cfg):
            [
                "    method: \(cfg.kind.rawValue)", "    scale: \(formatNumber(Double(cfg.scale)))", "    basis_seed: \(cfg.seed)",
                "    shira_mask: \(cfg.tuning.maskStrategy.rawValue)", "    waveft_wavelet: \(cfg.tuning.wavelet.rawValue)",
                "    fishmask_samples: \(cfg.tuning.calibrationSamples)", "    l0_weight: \(formatNumber(Double(cfg.tuning.l0Weight)))",
                "    diff_pruning_allow_all_layers: \(cfg.tuning.allowAllLayers)",
            ]
                + (cfg.sparsityCount.map { ["    sparse_count: \($0)"] } ?? [])
                + (cfg.sparsityRatio.map { ["    sparse_ratio: \(formatNumber($0))"] } ?? [])
        default:
            []
        }
    }
}
