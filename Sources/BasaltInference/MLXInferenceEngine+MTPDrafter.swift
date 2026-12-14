import BasaltCore
import Foundation
import MLXLMCommon
import MLXVLM

enum Gemma4AssistantAdmission: Equatable, Sendable {
    case admit(reserving: ByteCount)
    case admitMoEExplicit(reserving: ByteCount)
    case skipTargetStreamsExperts
    case skipPushesIntoExpertStreaming(drafterBytes: ByteCount, workingSet: ByteCount)
    case skipExceedsWorkingSet(drafterBytes: ByteCount, workingSet: ByteCount)
    case skipMoEAuto

    struct Request: Sendable {
        let directory: URL
        let isMoE: Bool
        let drafterBytes: ByteCount
        let explicitModel: Bool
        let workingSet: ByteCount
        let kvBytes: ByteCount
        let explicitStreaming: ExpertStreaming?
        let disableStreaming: Bool
        let environment: [String: String]
        var perLayerTableOnDisk: Bool = false
    }

    var admitsDrafter: Bool {
        switch self {
        case .admit, .admitMoEExplicit: true
        case .skipTargetStreamsExperts, .skipPushesIntoExpertStreaming, .skipExceedsWorkingSet, .skipMoEAuto: false
        }
    }

    var reserveBytes: ByteCount {
        switch self {
        case .admit(let bytes), .admitMoEExplicit(let bytes): bytes
        case .skipTargetStreamsExperts, .skipPushesIntoExpertStreaming, .skipExceedsWorkingSet, .skipMoEAuto: .zero
        }
    }

    static func evaluate(_ request: Request) -> Gemma4AssistantAdmission {
        let streamingWithout = ModelFitAnalyzer.autoExpertStreaming(
            directory: request.directory,
            workingSetBudget: request.workingSet,
            kvBytes: request.kvBytes,
            explicit: request.explicitStreaming,
            disabled: request.disableStreaming,
            environment: request.environment
        )
        if streamingWithout != nil {
            return .skipTargetStreamsExperts
        }
        let reservedBudget = MLXInferenceEngine.fitBudget(request.workingSet, reserving: request.drafterBytes)
        let streamingWith = ModelFitAnalyzer.autoExpertStreaming(
            directory: request.directory,
            workingSetBudget: reservedBudget,
            kvBytes: request.kvBytes,
            explicit: request.explicitStreaming,
            disabled: request.disableStreaming,
            environment: request.environment
        )
        if streamingWith != nil {
            return .skipPushesIntoExpertStreaming(drafterBytes: request.drafterBytes, workingSet: request.workingSet)
        }
        if request.drafterBytes > .zero {
            let withoutFit = ModelFitAnalyzer.classifyDirectory(
                request.directory, workingSetBudget: request.workingSet, kvBytes: request.kvBytes,
                perLayerTableOnDisk: request.perLayerTableOnDisk
            ).fitLevel
            let withFit = ModelFitAnalyzer.classifyDirectory(
                request.directory, workingSetBudget: reservedBudget, kvBytes: request.kvBytes,
                perLayerTableOnDisk: request.perLayerTableOnDisk
            ).fitLevel
            if withoutFit.fitsResident, !withFit.fitsResident {
                return .skipExceedsWorkingSet(drafterBytes: request.drafterBytes, workingSet: request.workingSet)
            }
        }
        if request.isMoE {
            return request.explicitModel ? .admitMoEExplicit(reserving: request.drafterBytes) : .skipMoEAuto
        }
        return .admit(reserving: request.drafterBytes)
    }

    func warning(modelPath: String) -> String? {
        switch self {
        case .admit:
            nil
        case .admitMoEExplicit:
            "--mtp: \(modelPath) is a Gemma 4 MoE target; multi-token verification activates extra experts per drafted token, so assistant drafting can raise TTFT and memory with little or no decode gain (#967)"
        case .skipTargetStreamsExperts:
            "--mtp: \(modelPath) streams routed experts from SSD, where multi-token speculative verification disables single-token expert prefetch and multiplies SSD reads; skipping the Gemma 4 assistant drafter and decoding plainly (#967)"
        case .skipPushesIntoExpertStreaming(let drafter, let workingSet):
            "--mtp: reserving \(formatRAMBytes(drafter.rawValue)) for the Gemma 4 assistant drafter would push \(modelPath) from resident RAM into SSD expert streaming (working set \(formatRAMBytes(workingSet.rawValue))); keeping the target resident and decoding plainly (#967)"
        case .skipExceedsWorkingSet(let drafter, let workingSet):
            "--mtp: adding \(formatRAMBytes(drafter.rawValue)) for the Gemma 4 assistant drafter would exceed the \(formatRAMBytes(workingSet.rawValue)) resident working set of \(modelPath); keeping the target resident and decoding plainly (#967)"
        case .skipMoEAuto:
            "--mtp: skipping automatic Gemma 4 assistant drafting on MoE target \(modelPath) because multi-token verification activates extra experts per step with no measured decode gain (#967); pass --mtp-model <repo id or path> to force it"
        }
    }
}

struct MTPAssistantPlan: Equatable, Sendable {
    let assistants: [URL]
    let reserveBytes: ByteCount
    let skipDrafterLoad: Bool

    static let plain = MTPAssistantPlan(assistants: [], reserveBytes: .zero, skipDrafterLoad: false)
}

extension MLXInferenceEngine {
    static func loadedDrafterBytes(drafts: Bool, _ assistants: [URL]) -> UInt64 {
        drafts ? UInt64(max(0, drafterBytes(assistants).rawValue)) : 0
    }

    static func fitBudget(_ workingSet: ByteCount, reserving drafter: ByteCount) -> ByteCount {
        max(.zero, workingSet - drafter)
    }

    static func drafterBytes(_ assistants: [URL]) -> ByteCount {
        ByteCount(assistants.map { ModelFitAnalyzer.safetensorsShards(in: $0).reduce(Int64(0)) { total, shard in
            total + ((try? FileManager.default.attributesOfItem(atPath: shard.resolvingSymlinksInPath().path)[.size] as? Int64) ?? 0)
        } }.max() ?? 0)
    }

    func mtpAssistants(target directory: URL, modelPath: String, root: URL = ModelCache.root) -> [URL] {
        guard configuration.mtp else { return [] }
        let named = configuration.mtpModel
        guard let text = Gemma4AssistantDrafter.textConfiguration(at: directory) else {
            if let named {
                logger.warn("--mtp-model \(named) is ignored: \(modelPath) is not a Gemma 4 target (gemma4, gemma4_unified), the only models that draft with a separate assistant checkpoint")
            }
            return []
        }
        let found = Gemma4AssistantDrafter.candidates(named: named, targetPath: modelPath, root: root)
        return named == nil ? found.filter { Gemma4AssistantDrafter.fits($0, text: text) } : found
    }

    func mtpAssistantPlan(
        target directory: URL, source: URL, modelPath: String, root: URL = ModelCache.root, workingSet: ByteCount? = nil
    ) -> MTPAssistantPlan {
        guard configuration.mtp else { return .plain }
        let candidates = mtpAssistants(target: directory, modelPath: modelPath, root: root)
        guard let text = Gemma4AssistantDrafter.textConfiguration(at: directory) else { return .plain }
        let explicitModel = configuration.mtpModel != nil
        if candidates.isEmpty, explicitModel || !text.enableMoEBlock { return .plain }
        let kvBytes = ModelFitAnalyzer.estimatedKVBytes(
            directory: source, kvPrecision: configuration.kvPrecision, kvZones: configuration.kvZones)
        let budget = workingSet ?? PromptCacheBudget.gpuWorkingSet()
        let perLayerTableOnDisk = configuration.pleOnDisk || ModelFitAnalyzer.shouldAutoEnablePLEOnDisk(
            directory: source, workingSetBudget: budget, kvBytes: kvBytes)
        let admission = Gemma4AssistantAdmission.evaluate(Gemma4AssistantAdmission.Request(
            directory: source,
            isMoE: text.enableMoEBlock,
            drafterBytes: Self.drafterBytes(candidates),
            explicitModel: explicitModel,
            workingSet: budget,
            kvBytes: kvBytes,
            explicitStreaming: configuration.expertStreaming,
            disableStreaming: configuration.disableExpertStreaming,
            environment: ProcessInfo.processInfo.environment,
            perLayerTableOnDisk: perLayerTableOnDisk
        ))
        if let warning = admission.warning(modelPath: modelPath) { logger.warn(warning) }
        return MTPAssistantPlan(
            assistants: admission.admitsDrafter ? candidates : [],
            reserveBytes: admission.reserveBytes,
            skipDrafterLoad: !admission.admitsDrafter
        )
    }

    func loadMTPDrafterIfEnabled(
        for loaded: ModelContainer, directory: URL, modelPath: String, capabilities: ModelCapabilities?, plan: MTPAssistantPlan
    ) async -> Bool {
        guard configuration.mtp, !plan.skipDrafterLoad else { return false }
        return await loadMTPDrafter(
            for: loaded, directory: directory, modelPath: modelPath, capabilities: capabilities, assistants: plan.assistants)
    }

    func loadMTPDrafter(
        for loaded: ModelContainer, directory: URL, modelPath: String, capabilities: ModelCapabilities?, assistants: [URL]
    ) async -> Bool {
        let logger = self.logger, speculativeLookup = configuration.speculativeLookup, draftHead = configuration.mtpDraftHead, draftExperts = configuration.mtpDraftExperts, named = configuration.mtpModel
        guard capabilities?.allows(.mtp) == true else {
            logger.warn("--mtp: \(modelPath) is not a model family with a verified MTP path; decoding stays plain")
            return false
        }
        return await useMTPDrafter(in: loaded) { context in
            if context.model is Qwen4ExpModel, ExpertStreamingLoader.isStreamingModel(context.model) {
                if ProcessInfo.processInfo.physicalMemory < 96 * 1_073_741_824 {
                    // Experiment override: the 96 GB gate reserves RAM for the expert arena, but the
                    // capped block-3 drafter may still win on acceptance. Warn and proceed; the arena
                    // planner sees the drafter reserve via MTPAssistantPlan when it is accounted for.
                    logger.warn("--mtp: streaming \(modelPath) below 96 GB — drafter RAM may shrink the expert arena (experiment override, was: decoding stays plain)")
                }
            }
            if Gemma4AssistantDrafter.drafts(for: context.model), ExpertStreamingLoader.store(in: context.model) != nil {
                if let warning = Gemma4AssistantAdmission.skipTargetStreamsExperts.warning(modelPath: modelPath) {
                    logger.warn(warning)
                }
                return nil
            }
            do {
                guard let found = try MTPSidecar.drafter(
                    directory: directory, assistants: assistants, strict: named != nil, target: context.model, draftHead: draftHead, draftExperts: draftExperts) else {
                    logger.warn(Gemma4AssistantDrafter.drafts(for: context.model)
                        ? Gemma4AssistantDrafter.refusal(named: named, targetPath: modelPath, target: context.model)
                        : "--mtp: \(modelPath) has no MTP head this build can use (a Qwen3.5-family, Qwen4Exp, AliceAI, Nemotron Lightning or Inkling 2 target plus mtp.safetensors or in-shard mtp.* tensors); decoding stays plain")
                    return nil
                }
                let effectiveDrafter: any MTPDrafterModel = (context.model is Qwen4ExpModel && ExpertStreamingLoader.isStreamingModel(context.model))
                    ? MTPSidecar.capped(found.drafter, maximumBlockSize: 3)
                    : found.drafter
                logger.info("MTP head loaded from \(found.source.path); requests without constraints, lookup or --kv-bits and prompts up to \(Self.mtpPromptLimit) tokens draft with it")
                if speculativeLookup {
                    logger.warn("--mtp with --speculative-lookup: lookup wins, so the MTP head drafts only for requests that set speculative_lookup to false")
                }
                return effectiveDrafter
            } catch {
                logger.warn("--mtp: the MTP head of \(modelPath) did not load (\(error.localizedDescription)); decoding stays plain")
                return nil
            }
        }
    }
}
