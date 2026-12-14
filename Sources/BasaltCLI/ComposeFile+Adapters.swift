import Foundation
import BasaltCore
import Yams

extension ComposeFile {
    static func relativeAdapters(_ adapters: [String: ComposeAdapterSpec], base: URL?) -> [String: ComposeAdapterSpec] {
        var updated = adapters
        for (adapterName, var adapterSpec) in adapters {
            if case .localFile(let localPath) = adapterSpec.corpus.location {
                adapterSpec.corpus.source = resolvedPath(localPath, base: base)
            }
            if let out = adapterSpec.output {
                adapterSpec.output = resolvedPath(out, base: base)
            }
            updated[adapterName] = adapterSpec
        }
        return updated
    }
}

extension ComposeFile.Walk {
    mutating func adapters(_ node: Node?, answerNode: Node?, into spec: inout ComposeSpec) {
        spec.answerAdapter = answerNode?.mapping?["adapter"].flatMap { text($0, "pipeline.answer.adapter") }
        guard let node else { return }
        lines["adapters"] = node.mark?.line
        guard node.mapping != nil else {
            issue("adapters", node, "must be a mapping of adapter name to adapter specification")
            return
        }
        for (name, item) in named(node, path: "adapters") {
            if let parsed = composeAdapter(item, path: "adapters.\(name)") {
                spec.adapters[name] = parsed
            }
        }
    }

    mutating func composeAdapter(_ node: Node, path: String) -> ComposeAdapterSpec? {
        lines[path] = node.mark?.line
        guard let field = fields(node, path: path, section: "compose_adapter"),
              included(field["profiles"], path: "\(path).profiles") else { return nil }
        let base = text(field["base"], "\(path).base") ?? ""
        if field["base"] == nil { issue("\(path).base", node, "an adapter needs base: <model>") }
        guard let corpusNode = field["corpus"], let corpus = adapterCorpus(corpusNode, path: "\(path).corpus") else {
            if field["corpus"] == nil { issue("\(path).corpus", node, "an adapter needs corpus: { source: ... }") }
            return nil
        }
        guard let method = parseAdapterMethod(field, path: path, node: node) else { return nil }
        var out = ComposeAdapterSpec(base: base, method: method, corpus: corpus)
        out.output = text(field["output"], "\(path).output")
        if let layersNode = field["layers"] { out.layers = integerList(layersNode, path: "\(path).layers") }
        if let iters = integer(field["iterations"], "\(path).iterations") { out.iterations = iters }
        if let bs = integer(field["batch_size"], "\(path).batch_size") { out.batchSize = bs }
        if let lr = number(field["learning_rate"], "\(path).learning_rate") { out.learningRate = Float(lr) }
        if let seq = integer(field["max_seq_len"], "\(path).max_seq_len") { out.maxSeqLen = seq }
        if let ckpt = integer(field["checkpoint_every"], "\(path).checkpoint_every") { out.checkpointEvery = ckpt }
        parseAdapterTrainingOptions(field, path: path, node: node, into: &out)
        if let gateNode = field["gate"] { out.gate = adapterGate(gateNode, path: "\(path).gate") }
        out.adaLoRASchedule = ComposeAdapterFieldHelper.parseAdaLoRASchedule(
            field, method: method, iterations: out.iterations, path: path, walk: &self
        )
        ComposeAdapterFieldHelper.parseSpectralFields(field, path: path, walk: &self, into: &out)
        out.ulmfit = ComposeClassicPEFTHelper.parseULMFiT(field: field, path: path, node: node, walk: &self)
        return out
    }

    private mutating func parseAdapterMethod(_ field: [String: Node], path: String, node: Node) -> AdapterMethod? {
        let methodName = text(field["method"], "\(path).method") ?? "lora"
        let rank = integer(field["rank"], "\(path).rank") ?? 16
        let hasExplicitScale = field["scale"] != nil
        let explicitScale = number(field["scale"], "\(path).scale").map(Float.init)
        let loraAlpha = number(field["lora_alpha"], "\(path).lora_alpha").map(Float.init)
        let useRSLoRA = flag(field["use_rslora"], "\(path).use_rslora") ?? false
        let hasScalePolicy = loraAlpha != nil || useRSLoRA
        if hasExplicitScale && hasScalePolicy {
            issue("\(path).scale", field["scale"] ?? node, "cannot combine scale with lora_alpha or use_rslora")
            return nil
        }
        switch methodName {
        case "lora":
            guard let scale = resolvedComposeScale(rank: rank, explicit: explicitScale, alpha: loraAlpha, rslora: useRSLoRA, path: path, node: field["lora_alpha"] ?? node) else { return nil }
            return .lora(rank: rank, scale: scale)
        case "dora":
            guard let scale = resolvedComposeScale(rank: rank, explicit: explicitScale, alpha: loraAlpha, rslora: useRSLoRA, path: path, node: field["lora_alpha"] ?? node) else { return nil }
            return .dora(rank: rank, scale: scale)
        case "qalora":
            guard let scale = resolvedComposeScale(rank: rank, explicit: explicitScale, alpha: loraAlpha, rslora: useRSLoRA, path: path, node: field["lora_alpha"] ?? node) else { return nil }
            let groupSize = integer(field["qalora_group_size"], "\(path).qalora_group_size") ?? 64
            return .qalora(rank: rank, groupSize: groupSize, scale: scale)
        case "adalora":
            guard let scale = resolvedComposeScale(rank: rank, explicit: explicitScale, alpha: loraAlpha, rslora: useRSLoRA, path: path, node: field["lora_alpha"] ?? node) else { return nil }
            let targetRank = integer(field["target_rank"], "\(path).target_rank") ?? max(1, rank / 2)
            return .adalora(initRank: rank, targetAverageRank: targetRank, scale: scale)
        case "phm":
            if hasScalePolicy {
                issue("\(path).lora_alpha", field["lora_alpha"] ?? node, "lora_alpha and use_rslora apply to lora, dora or adalora only")
                return nil
            }
            let dim = integer(field["hypercomplex_dim"], "\(path).hypercomplex_dim") ?? 8
            let factorRank = integer(field["factor_rank"], "\(path).factor_rank") ?? 1
            let shared = flag(field["shared_basis"], "\(path).shared_basis") ?? true
            return .phm(hypercomplexDim: dim, factorRank: factorRank, sharedBasis: shared, scale: explicitScale ?? 10.0)
        case "oft":
            if hasScalePolicy {
                issue("\(path).lora_alpha", field["lora_alpha"] ?? node, "lora_alpha and use_rslora apply to lora, dora, adalora or moe_lora only")
                return nil
            }
            let blockSize = integer(field["block_size"], "\(path).block_size") ?? 16
            let paramText = text(field["parameterization"], "\(path).parameterization") ?? OrthogonalParameterization.cayley.rawValue
            guard let param = OrthogonalParameterization(rawValue: paramText) else {
                issue("\(path).parameterization", field["parameterization"] ?? node, "must be cayley or matrixExp")
                return nil
            }
            let blockShared = flag(field["block_shared"], "\(path).block_shared") ?? false
            return .oft(blockSize: blockSize, parameterization: param, blockShared: blockShared)
        case "moe_lora":
            guard let scale = resolvedComposeScale(rank: rank, explicit: explicitScale, alpha: loraAlpha, rslora: useRSLoRA, path: path, node: field["lora_alpha"] ?? node) else { return nil }
            let experts = integer(field["moe_experts"], "\(path).moe_experts") ?? 4
            let topK = integer(field["moe_top_k"], "\(path).moe_top_k") ?? min(2, experts)
            let sharedA = flag(field["moe_shared_a"], "\(path).moe_shared_a") ?? true
            let lbWeight = number(field["moe_load_balance_weight"], "\(path).moe_load_balance_weight").map(Float.init) ?? 0.01
            return .moeLoRA(MoELoRAConfig(
                rank: rank,
                numExperts: experts,
                topK: topK,
                sharedA: sharedA,
                scale: scale,
                loadBalanceWeight: lbWeight
            ))
        default:
            if hasScalePolicy && methodName != "unipelt" {
                issue("\(path).lora_alpha", field["lora_alpha"] ?? node, "lora_alpha and use_rslora apply to lora, dora, qalora, adalora, moe_lora or unipelt only")
                return nil
            }
            if let alt = parseAlternativeMethod(methodName, field: field, rank: rank, explicitScale: explicitScale, path: path) {
                return alt
            }
            if ComposeClassicPEFTHelper.isClassicMethod(methodName) {
                let scale = methodName == "unipelt"
                    ? resolvedComposeScale(rank: rank, explicit: explicitScale, alpha: loraAlpha, rslora: useRSLoRA, path: path, node: field["lora_alpha"] ?? node)
                    : explicitScale
                return ComposeClassicPEFTHelper.parseMethod(
                    methodName, field: field, path: path, node: node, rank: rank, scale: scale, walk: &self
                )
            }
            issue("\(path).method", field["method"] ?? node, "unsupported adapter method '\(methodName)'")
            return nil
        }
    }
}

extension ComposeFile.Walk {
    private mutating func adapterCorpus(_ node: Node, path: String) -> CorpusSourceSpec? {
        lines[path] = node.mark?.line
        guard let field = fields(node, path: path, section: "adapter_corpus") else { return nil }
        guard let sourceNode = field["source"], let source = text(sourceNode, "\(path).source") else {
            issue("\(path).source", node, "corpus needs source (nemotron:*, hf:<org>/<repo>, or path)")
            return nil
        }
        var spec = CorpusSourceSpec(
            source: source,
            subset: text(field["subset"], "\(path).subset"),
            split: text(field["split"], "\(path).split"),
            maxRows: integer(field["max_rows"], "\(path).max_rows") ?? 512,
            includeReasoning: flag(field["include_reasoning"], "\(path).include_reasoning") ?? true
        )
        spec.minPassRate = number(field["min_pass_rate"], "\(path).min_pass_rate")
        if let rawSeed = integer(field["seed"], "\(path).seed") {
            if rawSeed < 0 {
                issue("\(path).seed", field["seed"]!, "must be non-negative")
            } else {
                spec.seed = UInt64(rawSeed)
            }
        }
        return spec
    }

    private mutating func adapterGate(_ node: Node, path: String) -> ComposeAdapterGateSpec? {
        lines[path] = node.mark?.line
        guard let field = fields(node, path: path, section: "adapter_gate") else { return nil }
        return ComposeAdapterGateSpec(
            maxKL: number(field["max_kl"], "\(path).max_kl").map(Float.init),
            maxPPLRise: number(field["max_ppl_rise"], "\(path).max_ppl_rise").map(Float.init),
            heldOut: field["held_out"].map { list($0, "\(path).held_out") }
        )
    }

    mutating func integerList(_ node: Node, path: String) -> [Int]? {
        guard let seq = node.sequence else {
            issue(path, node, "must be a list of non-negative layer indices")
            return nil
        }
        var out: [Int] = []
        for item in seq {
            guard let val = item.int, val >= 0 else {
                issue(path, item, "each layer index must be a non-negative integer")
                return nil
            }
            out.append(val)
        }
        return out
    }
}

extension ComposeFile.Walk {
    private mutating func parseAdapterTrainingOptions(
        _ field: [String: Node],
        path: String,
        node: Node,
        into out: inout ComposeAdapterSpec
    ) {
        if let rawOpt = text(field["optimizer"], "\(path).optimizer") {
            if let parsed = TrainingOptimizerKind(rawValue: rawOpt) {
                out.optimizer = parsed
            } else {
                let allowed = TrainingOptimizerKind.allCases.map(\.rawValue).joined(separator: ", ")
                issue("\(path).optimizer", field["optimizer"] ?? node, "must be one of: \(allowed)")
            }
        }
        if let ratio = number(field["lora_plus_ratio"], "\(path).lora_plus_ratio") {
            out.loraPlusRatio = Float(ratio)
        }
        if let bits = integer(field["quantized_base_bits"], "\(path).quantized_base_bits") {
            out.quantizedBaseBits = bits
        }
    }

    private mutating func resolvedComposeScale(
        rank: Int,
        explicit: Float?,
        alpha: Float?,
        rslora: Bool,
        path: String,
        node: Node
    ) -> Float? {
        if let explicit { return explicit }
        do {
            return try AdapterScalePolicy.resolveScale(rank: rank, loraAlpha: alpha, useRSLoRA: rslora, prefix: path)
        } catch {
            issue("\(path).lora_alpha", node, error.localizedDescription)
            return nil
        }
    }
}

private enum ComposeAdapterFieldHelper {
    static func parseAdaLoRASchedule(
        _ field: [String: Node],
        method: AdapterMethod,
        iterations: Int,
        path: String,
        walk: inout ComposeFile.Walk
    ) -> AdaLoRARankScheduleConfig? {
        guard case .adalora(let initRank, let targetAvg, _) = method else { return nil }
        var cfg = AdaLoRARankScheduler.defaultConfig(
            initRank: initRank,
            targetAverageRank: targetAvg,
            totalSteps: iterations
        )
        if let w = walk.number(field["orth_reg_weight"], "\(path).orth_reg_weight") { cfg.orthRegWeight = Float(w) }
        if let wu = walk.integer(field["warmup_steps"], "\(path).warmup_steps") { cfg.warmupSteps = wu }
        if let pi = walk.integer(field["prune_interval"], "\(path).prune_interval") { cfg.pruneInterval = pi }
        if let b1 = walk.number(field["beta1"], "\(path).beta1") { cfg.importanceBeta = Float(b1) }
        if let b2 = walk.number(field["beta2"], "\(path).beta2") { cfg.uncertaintyBeta = Float(b2) }
        if let ff = walk.number(field["final_fraction"], "\(path).final_fraction") { cfg.finalPruneFraction = Float(ff) }
        do {
            try cfg.validate()
        } catch {
            walk.issue(path, field["method"] ?? Node.scalar(.init("")), error.localizedDescription)
        }
        return cfg
    }

    static func parseSpectralFields(
        _ field: [String: Node],
        path: String,
        walk: inout ComposeFile.Walk,
        into spec: inout ComposeAdapterSpec
    ) {
        if let rawInit = walk.text(field["adapter_init"], "\(path).adapter_init") {
            if let parsed = AdapterInitMethod(rawValue: rawInit) {
                spec.adapterInit = parsed
            } else {
                walk.issue("\(path).adapter_init", field["adapter_init"]!, "unsupported adapter_init '\(rawInit)'")
            }
        }
        var opts = SpectralInitOptions()
        var hasOpts = false
        if let niter = walk.integer(field["svd_niter"], "\(path).svd_niter") { opts.svdNiter = niter; hasOpts = true }
        if let cal = walk.integer(field["calibration_samples"], "\(path).calibration_samples") { opts.calibrationSamples = cal; hasOpts = true }
        if let redist = walk.flag(field["eva_redistribute_ranks"], "\(path).eva_redistribute_ranks") { opts.evaRedistributeRanks = redist; hasOpts = true }
        if let prot = walk.text(field["corda_protected_prompts"], "\(path).corda_protected_prompts") { opts.cordaProtectedPromptsPath = prot; hasOpts = true }
        if let sel = walk.flag(field["loram_energy_select"], "\(path).loram_energy_select") { opts.loramEnergySelect = sel; hasOpts = true }
        if let expRaw = walk.text(field["spectral_export"], "\(path).spectral_export") {
            if let exp = SpectralExportMode(rawValue: expRaw) {
                opts.exportMode = exp
                hasOpts = true
            } else {
                walk.issue("\(path).spectral_export", field["spectral_export"]!, "must be compensated, svd-compressed or residual-base")
            }
        }
        if hasOpts {
            do {
                try opts.validate(prefix: path)
            } catch {
                walk.issue(path, field["adapter_init"] ?? Node.scalar(.init("")), error.localizedDescription)
            }
            spec.spectralOptions = opts
        }
    }
}

private extension ComposeFile.Walk {
    mutating func parseAlternativeMethod(
        _ methodName: String,
        field: [String: Node],
        rank: Int,
        explicitScale: Float?,
        path: String
    ) -> AdapterMethod? {
        let seed = UInt64(max(0, integer(field["basis_seed"], "\(path).basis_seed") ?? 42))
        switch methodName {
        case "vera":
            let r = integer(field["vera_rank"], "\(path).vera_rank") ?? rank
            let d0 = number(field["vera_d_initial"], "\(path).vera_d_initial").map(Float.init) ?? 0.1
            let explicitVeraSeed = integer(field["vera_seed"], "\(path).vera_seed")
            let explicitBasisSeed = integer(field["basis_seed"], "\(path).basis_seed")
            if let explicitVeraSeed, let explicitBasisSeed, explicitVeraSeed != explicitBasisSeed, let node = field["vera_seed"] {
                issue("\(path).vera_seed", node, "vera_seed and basis_seed cannot specify different seeds")
            }
            let vSeed = UInt64(max(0, explicitVeraSeed ?? explicitBasisSeed ?? 42))
            return .vera(VeRAConfig(rank: r, dInitial: d0, scale: explicitScale ?? 1.0, seed: vSeed))
        case "fourierft":
            let n = integer(field["fourierft_n"], "\(path).fourierft_n") ?? 1000
            return .fourierFT(FourierFTConfig(n: n, scale: explicitScale ?? 20.0, seed: seed))
        case "hira":
            let allowAll = flag(field["hira_allow_all_layers"], "\(path).hira_allow_all_layers") ?? false
            return .hira(HiRAConfig(rank: rank, scale: explicitScale ?? 20.0, allowAllLayers: allowAll))
        case "rora":
            let power = number(field["rora_rank_power"], "\(path).rora_rank_power").map(Float.init) ?? 0.5
            let gamma = flag(field["rora_gamma"], "\(path).rora_gamma") ?? true
            return .rora(RoRAConfig(rank: rank, scale: explicitScale ?? 20.0, rankScalePower: power, learnableResidualScale: gamma))
        case "lrlora":
            let knots = integer(field["lrlora_knots"], "\(path).lrlora_knots") ?? 4
            return .lrLoRA(LRLoRAConfig(rank: rank, scale: explicitScale ?? 20.0, numKnots: knots))
        case "red":
            return .red(REDConfig(scale: explicitScale ?? 1.0))
        case "bitfit":
            let rawMode = text(field["bitfit_mode"], "\(path).bitfit_mode") ?? BitFitMode.injectMissing.rawValue
            guard let mode = BitFitMode(rawValue: rawMode) else {
                issue("\(path).bitfit_mode", field["bitfit_mode"] ?? Node.scalar(.init("")), "must be inject_missing or existing_only")
                return nil
            }
            return .bitFit(BitFitConfig(mode: mode))
        case "shira", "waveft", "fishmask", "diff_pruning":
            return parseComposeSparseMethod(methodName, field: field, explicitScale: explicitScale, seed: seed, path: path)
        default:
            return nil
        }
    }

    mutating func parseComposeSparseMethod(
        _ methodName: String,
        field: [String: Node],
        explicitScale: Float?,
        seed: UInt64,
        path: String
    ) -> AdapterMethod? {
        guard let kind = SparseBasisKind(rawValue: methodName) else { return nil }
        let maskRaw = text(field["shira_mask"], "\(path).shira_mask") ?? SHiRAMaskStrategy.random.rawValue
        guard let mask = SHiRAMaskStrategy(rawValue: maskRaw) else {
            issue("\(path).shira_mask", field["shira_mask"] ?? Node.scalar(.init("")), "must be random or magnitude_top_k")
            return nil
        }
        let waveletRaw = text(field["waveft_wavelet"], "\(path).waveft_wavelet") ?? WaveletFamily.haar.rawValue
        guard let wavelet = WaveletFamily(rawValue: waveletRaw) else {
            issue("\(path).waveft_wavelet", field["waveft_wavelet"] ?? Node.scalar(.init("")), "must be haar or db2")
            return nil
        }
        let tuning = SparseTuning(
            maskStrategy: mask,
            wavelet: wavelet,
            calibrationSamples: integer(field["fishmask_samples"], "\(path).fishmask_samples") ?? 8,
            l0Weight: number(field["l0_weight"], "\(path).l0_weight").map(Float.init) ?? 1e-3,
            allowAllLayers: flag(field["diff_pruning_allow_all_layers"], "\(path).diff_pruning_allow_all_layers") ?? false
        )
        return .sparse(SparseWeightConfig(
            kind: kind,
            sparsityCount: integer(field["sparse_count"], "\(path).sparse_count"),
            sparsityRatio: number(field["sparse_ratio"], "\(path).sparse_ratio"),
            scale: explicitScale ?? 1.0,
            seed: seed,
            tuning: tuning
        ))
    }
}
