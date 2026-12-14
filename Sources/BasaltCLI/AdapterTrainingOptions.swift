import ArgumentParser
import BasaltCore

extension TrainingOptimizerKind: ExpressibleByArgument {}

struct AdapterTrainingOptions: ParsableArguments {
    @Option(name: [.long, .customLong("adapter-type")], help: "Adapter method: lora, dora, qalora, adalora, phm, oft, moe-lora, vera, fourierft, hira, rora, lrlora, red, bitfit, diff-pruning, fishmask, shira, waveft, ia3, adapter-h, adapter-p, prefix-tuning, prompt-tuning, p-tuning, mam or unipelt")
    var adapterMethod: String?

    @Option(name: .customLong("qalora-group-size"), help: "QA-LoRA column grouping size L: 32, 64 (default), or 128")
    var qaLoRAGroupSize: Int = 64

    @Option(name: .long, help: "OFT diagonal block size (default 16; must divide adapted input feature dimensions)")
    var oftBlockSize: Int = 16

    @Option(name: .long, help: "OFT orthogonal parameterization: cayley or matrixExp")
    var oftParameterization: String = OrthogonalParameterization.cayley.rawValue

    @Flag(name: .long, help: "Share one orthogonal block across all blocks within each adapted projection")
    var oftBlockShared = false

    @Option(name: .long, help: "PHM hypercomplex algebra dimension (default 8)")
    var phmDim: Int = 8

    @Flag(name: .long, help: "Give each adapted PHM projection an independent hypercomplex basis instead of sharing")
    var phmIndependentBasis = false

    @Option(name: .customLong("lora-alpha"), help: "LoRA/DoRA scaling alpha (scale = alpha / r, or alpha / sqrt(r) with --rslora)")
    var loraAlpha: Float?

    @Flag(name: .customLong("rslora"), help: "Use rank-stabilized LoRA scaling alpha / sqrt(r)")
    var rslora = false

    var hasImpliedQALoRA: Bool {
        qaLoRAGroupSize != 64
    }

    var hasImpliedOFT: Bool {
        oftBlockShared || oftBlockSize != 16 || oftParameterization != OrthogonalParameterization.cayley.rawValue
    }

    var hasImpliedPHM: Bool {
        phmIndependentBasis || phmDim != 8
    }

    var hasImpliedLoRA: Bool {
        loraAlpha != nil || rslora
    }

    func validate() throws {
        if let loraAlpha {
            do {
                try AdapterScalePolicy(loraAlpha: loraAlpha, useRSLoRA: rslora).validate(prefix: "adapter")
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        }
        if !QALoRAConfig.allowedGroupSizes.contains(qaLoRAGroupSize) {
            throw ValidationError("--qalora-group-size must be 32, 64, or 128")
        }
        let loraScaledMethods = ["lora", "dora", "qalora", "adalora", "moe-lora", "moe_lora", "unipelt"]
        if hasImpliedLoRA, let adapterMethod, !loraScaledMethods.contains(adapterMethod) {
            throw ValidationError("--lora-alpha and --rslora apply to lora, dora, qalora, adalora, moe-lora or unipelt only")
        }
        if hasImpliedLoRA, adapterMethod == nil, hasImpliedOFT || hasImpliedPHM {
            throw ValidationError("--lora-alpha and --rslora cannot be combined with PHM or OFT options")
        }
        if hasImpliedQALoRA, let adapterMethod, adapterMethod != "qalora" {
            throw ValidationError("--qalora-group-size applies to --adapter-method qalora only")
        }
        if hasImpliedQALoRA, adapterMethod == nil, hasImpliedOFT || hasImpliedPHM {
            throw ValidationError("--qalora-group-size cannot be combined with PHM or OFT options")
        }
    }

    func resolvedLoRAScale(rank: Int) throws -> Float {
        do {
            return try AdapterScalePolicy.resolveScale(
                rank: rank,
                loraAlpha: loraAlpha,
                useRSLoRA: rslora,
                prefix: "adapter"
            )
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    private func inferredMethod(impliedMoE: Bool, veraOptions: SpectralVeRATrainingOptions?) -> String? {
        if impliedMoE { return "moe-lora" }
        if veraOptions?.isVeRAMethod(self) == true { return "vera" }
        if hasImpliedOFT { return "oft" }
        if hasImpliedPHM { return "phm" }
        if hasImpliedQALoRA { return "qalora" }
        return hasImpliedLoRA ? "lora" : nil
    }
}

extension AdapterTrainingOptions {
    func resolveMethod(
        fallbackRank: Int,
        adaLoRATargetRank: Int? = nil,
        moeOptions: MoELoRATrainingOptions? = nil,
        basisOptions: AlternativeBasisTrainingOptions? = nil,
        veraOptions: SpectralVeRATrainingOptions? = nil,
        classicOptions: ClassicPEFTTrainingOptions? = nil
    ) throws -> AdapterMethod? {
        try validateAll(
            adapterMethod: adapterMethod,
            moeOptions: moeOptions,
            veraOptions: veraOptions,
            classicOptions: classicOptions,
            basisOptions: basisOptions
        )
        let impliedMoE = moeOptions?.hasImpliedMoE == true
        if let adaLoRATargetRank {
            return try resolveAdaLoRAMethod(
                fallbackRank: fallbackRank,
                targetRank: adaLoRATargetRank,
                impliedMoE: impliedMoE,
                veraOptions: veraOptions
            )
        }
        guard let raw = resolvedRawMethod(impliedMoE: impliedMoE, veraOptions: veraOptions) else { return nil }
        if let classic = try (classicOptions ?? ClassicPEFTTrainingOptions()).resolveClassicMethod(
            rawMethod: raw,
            fallbackRank: fallbackRank,
            loraScale: (loraAlpha != nil || rslora) ? try resolvedLoRAScale(rank: fallbackRank) : nil
        ) {
            return classic
        }
        return try buildMethod(
            raw: raw,
            fallbackRank: fallbackRank,
            moeOptions: moeOptions,
            basisOptions: basisOptions,
            veraOptions: veraOptions
        )
    }

    private func validateAll(
        adapterMethod: String?,
        moeOptions: MoELoRATrainingOptions?,
        veraOptions: SpectralVeRATrainingOptions?,
        classicOptions: ClassicPEFTTrainingOptions?,
        basisOptions: AlternativeBasisTrainingOptions?
    ) throws {
        try validate()
        try moeOptions?.validate(adapterMethod: adapterMethod)
        try classicOptions?.validate(adapterMethod: adapterMethod)
        try basisOptions?.validate(adapterMethod: adapterMethod)
        let impliedMoE = moeOptions?.hasImpliedMoE == true
        let impliedSpecial = hasImpliedOFT || hasImpliedPHM || hasImpliedQALoRA || veraOptions?.isVeRAMethod(self) == true
        if impliedMoE, adapterMethod == nil, impliedSpecial {
            throw ValidationError("MoE-LoRA options cannot be combined with QA-LoRA, PHM, OFT or VeRA options")
        }
    }

    private func resolveAdaLoRAMethod(
        fallbackRank: Int,
        targetRank: Int,
        impliedMoE: Bool,
        veraOptions: SpectralVeRATrainingOptions?
    ) throws -> AdapterMethod {
        if let adapterMethod, adapterMethod != "lora", adapterMethod != "adalora" {
            throw ValidationError("--adalora-target-rank requires lora or adalora adapter method")
        }
        let impliedSpecial = hasImpliedOFT || hasImpliedPHM || hasImpliedQALoRA || veraOptions?.isVeRAMethod(self) == true
        if adapterMethod == nil, impliedSpecial || impliedMoE {
            throw ValidationError("--adalora-target-rank cannot be combined with QA-LoRA, PHM, OFT, MoE-LoRA or VeRA options")
        }
        let scale = try resolvedLoRAScale(rank: fallbackRank)
        let method = AdapterMethod.adalora(initRank: fallbackRank, targetAverageRank: targetRank, scale: scale)
        try validate(method)
        return method
    }

    private func resolvedRawMethod(impliedMoE: Bool, veraOptions: SpectralVeRATrainingOptions?) -> String? {
        adapterMethod ?? inferredMethod(impliedMoE: impliedMoE, veraOptions: veraOptions)
    }

    private func buildMethod(
        raw: String,
        fallbackRank: Int,
        moeOptions: MoELoRATrainingOptions?,
        basisOptions: AlternativeBasisTrainingOptions?,
        veraOptions: SpectralVeRATrainingOptions?
    ) throws -> AdapterMethod {
        let method: AdapterMethod
        switch raw {
        case "lora":
            method = .lora(rank: fallbackRank, scale: try resolvedLoRAScale(rank: fallbackRank))
        case "dora":
            method = .dora(rank: fallbackRank, scale: try resolvedLoRAScale(rank: fallbackRank))
        case "qalora":
            method = .qalora(rank: fallbackRank, groupSize: qaLoRAGroupSize, scale: try resolvedLoRAScale(rank: fallbackRank))
        case "adalora":
            method = .adalora(initRank: fallbackRank, targetAverageRank: max(1, fallbackRank / 2), scale: try resolvedLoRAScale(rank: fallbackRank))
        case "phm":
            method = .phm(hypercomplexDim: phmDim, factorRank: fallbackRank, sharedBasis: !phmIndependentBasis)
        case "oft":
            guard let param = OrthogonalParameterization(rawValue: oftParameterization) else {
                throw ValidationError("--oft-parameterization must be cayley or matrixExp")
            }
            method = .oft(blockSize: oftBlockSize, parameterization: param, blockShared: oftBlockShared)
        case "moe-lora", "moe_lora":
            let scale = try resolvedLoRAScale(rank: fallbackRank)
            let config = try (moeOptions ?? MoELoRATrainingOptions()).buildConfig(rank: fallbackRank, scale: scale)
            method = .moeLoRA(config)
        case "vera":
            method = .vera(try (veraOptions ?? SpectralVeRATrainingOptions()).resolvedVeRAConfig(
                fallbackRank: fallbackRank,
                basisOptions: basisOptions
            ))
        default:
            if let alt = try (basisOptions ?? AlternativeBasisTrainingOptions()).buildMethod(raw: raw, fallbackRank: fallbackRank) {
                method = alt
            } else {
                let supported = [
                    "lora", "dora", "qalora", "adalora", "phm", "oft", "moe-lora", "vera",
                    "ia3", "adapter-h", "adapter-p", "prefix-tuning", "prompt-tuning", "p-tuning", "mam", "unipelt",
                ] + AlternativeBasisTrainingOptions.supportedMethodNames
                throw ValidationError("--adapter-method must be one of: \(supported.joined(separator: ", "))")
            }
        }
        try validate(method)
        return method
    }

    private func validate(_ method: AdapterMethod) throws {
        do {
            try method.validate(prefix: "adapter")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }
}
