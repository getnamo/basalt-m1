import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

final class GreedySharedKVDrafter: Module, MTPDrafterModel {
    let inner: any MTPDrafterModel
    private let argMax = ArgMaxSampler()

    init(_ inner: any MTPDrafterModel) {
        self.inner = inner
        super.init()
    }

    var maximumBlockSize: Int? { inner.maximumBlockSize }
    var requiresSharedTargetKV: Bool { inner.requiresSharedTargetKV }
    var requiresPromptPrefill: Bool { inner.requiresPromptPrefill }
    var requiresGreedySampling: Bool { false }
    var draftWidthCost: Double? { inner.draftWidthCost }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { inner.sanitize(weights: weights) }

    func draftBlock(target: any LanguageModel, input: MTPDraftInput, sampler _: any LogitSampler) -> MLXArray {
        inner.draftBlock(target: target, input: input, sampler: argMax)
    }
}

enum Gemma4AssistantDrafter {
    static let modelTypes: Set = ["gemma4_assistant", "gemma4_unified_assistant"]
    static let officialSizes = [1536: "E2B", 2560: "E4B", 2816: "26B-A4B", 3840: "12B", 5376: "31B"]

    static func drafts(for target: any LanguageModel) -> Bool {
        target is MLXVLM.Gemma4 || target is Gemma4Unified
    }

    static func textConfiguration(of target: any LanguageModel) -> MLXVLM.Gemma4TextConfiguration? {
        (target as? MLXVLM.Gemma4)?.config.textConfiguration ?? (target as? Gemma4Unified)?.config.textConfiguration
    }

    static func textConfiguration(at directory: URL) -> MLXVLM.Gemma4TextConfiguration? {
        let decoder = JSONDecoder.json5()
        guard let data = try? Data(contentsOf: directory.appending(component: "config.json")),
              let modelType = try? decoder.decode(BaseConfiguration.self, from: data).modelType else { return nil }
        return switch modelType {
        case "gemma4": try? decoder.decode(MLXVLM.Gemma4Configuration.self, from: data).textConfiguration
        case "gemma4_unified": try? decoder.decode(Gemma4UnifiedConfiguration.self, from: data).textConfiguration
        default: nil
        }
    }

    static func officialRepo(hiddenSize: Int) -> String? {
        officialSizes[hiddenSize].map { "google/gemma-4-\($0)-it-assistant" }
    }

    static func candidates(named name: String?, targetPath: String, root: URL = ModelCache.root) -> [URL] {
        if let name {
            return assistant(at: ModelCache.resolve(repoId: name, root: root)).map { [$0] } ?? []
        }
        let preferred = ModelCache.canonicalRepoId(from: targetPath) + "-assistant"
        var found: [(rank: Int, id: String, url: URL)] = []
        for id in cachedRepoIds(root: root) {
            guard let url = assistant(at: ModelCache.resolve(repoId: id, root: root)) else { continue }
            found.append((rank: rank(id, preferred: preferred), id: id, url: url))
        }
        return found.sorted { ($0.rank, $0.id) < ($1.rank, $1.id) }.map(\.url)
    }

    static func rank(_ id: String, preferred: String) -> Int {
        if id == preferred { return 0 }
        return id.hasPrefix("google/gemma-4-") && id.hasSuffix("-it-assistant") ? 1 : 2
    }

    static func cachedRepoIds(root: URL) -> [String] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? []
        return names.filter { $0.hasPrefix("models--") }.map { ModelCache.canonicalRepoId(from: $0) }
    }

    private static func assistant(at url: URL?) -> URL? {
        guard let url, let modelType = ModelCache.config(at: url)?["model_type"] as? String, modelTypes.contains(modelType) else { return nil }
        return url
    }

    static func refusal(named name: String?, targetPath: String, target: any LanguageModel) -> String {
        let official = textConfiguration(of: target).flatMap { officialRepo(hiddenSize: $0.hiddenSize) }
        let looked = name.map { "--mtp-model \($0) is not a cached repo or directory whose config.json has model_type gemma4_assistant or gemma4_unified_assistant" }
            ?? "no cached checkpoint with model_type gemma4_assistant or gemma4_unified_assistant matches \(targetPath) in backbone width, head dims and counts, vocab and sliding window, or every match failed to load"
        let download = official.map { "download \($0) (basalt models download \($0))" } ?? "download Google's assistant for this Gemma 4 size"
        return "--mtp: \(looked); \(download), or name a drafter with --mtp-model <repo id or path>; decoding stays plain"
    }

    static func load(from candidates: [URL], strict: Bool, target: any LanguageModel) throws -> (drafter: any MTPDrafterModel, source: URL)? {
        if strict { return try candidates.first.map { (drafter: try load(directory: $0, target: target), source: $0) } }
        for candidate in candidates where fits(candidate, target: target) {
            do {
                return (drafter: try load(directory: candidate, target: target), source: candidate)
            } catch {
                BasaltLogger(module: "MTP").warn("--mtp: the assistant at \(candidate.path) did not load (\(error.localizedDescription)); trying the next cached candidate")
            }
        }
        return nil
    }

    static func fits(_ directory: URL, target: any LanguageModel) -> Bool {
        textConfiguration(of: target).map { fits(directory, text: $0) } ?? false
    }

    static func fits(_ directory: URL, text: MLXVLM.Gemma4TextConfiguration) -> Bool {
        guard let data = try? Data(contentsOf: directory.appending(component: "config.json")),
              let configuration = try? JSONDecoder.json5().decode(Gemma4AssistantConfiguration.self, from: data) else { return false }
        return mismatch(configuration, text: text) == nil
    }

    static func load(directory: URL, target: any LanguageModel) throws -> any MTPDrafterModel {
        let data = try Data(contentsOf: directory.appending(component: "config.json"))
        let configuration = try JSONDecoder.json5().decode(Gemma4AssistantConfiguration.self, from: data)
        if let reason = mismatch(configuration, target: target) { throw MTPSidecarError.malformed(reason) }
        let model = Gemma4AssistantDraftModel(configuration)
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: data)
        try MLXLMCommon.loadWeights(
            modelDirectory: directory,
            model: model,
            perLayerQuantization: base.perLayerQuantization?.normalized(for: model))
        eval(model)
        let drafter = GreedySharedKVDrafter(model)
        warmUp(drafter, configuration: configuration, target: target)
        return drafter
    }

    static func mismatch(_ drafter: Gemma4AssistantConfiguration, target: any LanguageModel) -> String? {
        guard let text = textConfiguration(of: target) else {
            return "the target \(type(of: target)) is not a Gemma 4 model the assistant drafts for"
        }
        return mismatch(drafter, text: text)
    }

    static func mismatch(_ drafter: Gemma4AssistantConfiguration, text: MLXVLM.Gemma4TextConfiguration) -> String? {
        let own = drafter.textConfiguration
        let pairs = [
            ("backbone_hidden_size", drafter.backboneHiddenSize, text.hiddenSize),
            ("head_dim", own.headDim, text.headDim),
            ("global_head_dim", own.globalHeadDim, text.globalHeadDim),
            ("vocab_size", own.vocabularySize, text.vocabularySize),
            ("sliding_window", own.slidingWindow, text.slidingWindow),
        ]
        if let pair = pairs.first(where: { $0.1 != $0.2 }) {
            return "the drafter's \(pair.0) \(pair.1) does not match the target's \(pair.2)"
        }
        guard text.slidingWindow > 0 else {
            return "the target's sliding_window \(text.slidingWindow) is not positive, so its sliding layers would hand the drafter more K/V than its window"
        }
        return headMismatch(own, text: text)
    }

    static func headMismatch(_ own: MLXVLM.Gemma4TextConfiguration, text: MLXVLM.Gemma4TextConfiguration) -> String? {
        let global = text.attentionKEqV ? ("num_global_key_value_heads", text.globalKVHeads ?? text.kvHeads) : ("num_key_value_heads", text.kvHeads)
        let shared = [("sliding_attention", "num_key_value_heads", text.kvHeads), ("full_attention", global.0, global.1)]
        return shared.first { own.layerTypes.contains($0.0) && ($0.2 <= 0 || own.attentionHeads % $0.2 != 0) }.map {
            "the drafter's num_attention_heads \(own.attentionHeads) is not a multiple of the target's \($0.1) \($0.2), the K/V heads its \($0.0) layers attend over"
        }
    }
}

extension MTPSidecar {
    static func drafter(
        directory: URL, assistants: [URL], strict: Bool, target: any LanguageModel, draftHead: Bool, draftExperts: Int? = nil
    ) throws -> (drafter: any MTPDrafterModel, source: URL)? {
        guard Gemma4AssistantDrafter.drafts(for: target) else {
            return try loadWithSource(directory: directory, target: target, draftHead: draftHead, draftExperts: draftExperts)
        }
        return try Gemma4AssistantDrafter.load(from: assistants, strict: strict, target: target)
    }
}

extension Gemma4AssistantDrafter {
    static func warmUp(_ drafter: any MTPDrafterModel, configuration: Gemma4AssistantConfiguration, target: any LanguageModel) {
        let underlying: Module = (drafter as? GreedySharedKVDrafter)?.inner ?? drafter
        eval(underlying)
        guard let text = textConfiguration(of: target),
              text.kvHeads > 0, text.headDim > 0, text.slidingWindow > 0 else { return }
        let fullKVHeads = text.attentionKEqV ? (text.globalKVHeads ?? text.kvHeads) : text.kvHeads
        let fullHeadDim = text.globalHeadDim > 0 ? text.globalHeadDim : text.headDim
        guard fullKVHeads > 0, fullHeadDim > 0 else { return }
        autoreleasepool {
            let dtype = activationDType(target: target, drafter: drafter)
            let slidingKV = MLXArray.zeros([1, text.kvHeads, 1, text.headDim], dtype: dtype)
            let fullKV = MLXArray.zeros([1, fullKVHeads, 1, fullHeadDim], dtype: dtype)
            let probe = MTPDraftInput(
                lastToken: MLXArray([Int32(0)]),
                lastHidden: MLXArray.zeros([1, 1, configuration.backboneHiddenSize], dtype: dtype),
                sharedKV: [
                    "sliding_attention": (slidingKV, slidingKV),
                    "full_attention": (fullKV, fullKV),
                ],
                queryOffset: 1,
                blockSize: 2
            )
            let warmed = drafter.draftBlock(target: target, input: probe, sampler: ArgMaxSampler())
            eval(warmed)
        }
    }

    static func activationDType(target: any LanguageModel, drafter: any MTPDrafterModel) -> DType {
        let underlying: Module = (drafter as? GreedySharedKVDrafter)?.inner ?? drafter
        if let dtype = normWeightDType(in: target, keys: ["language_model.model.norm.weight", "model.norm.weight"]) {
            return dtype
        }
        if let dtype = normWeightDType(in: underlying, keys: ["model.norm.weight"]) {
            return dtype
        }
        return .bfloat16
    }

    private static func normWeightDType(in module: Module, keys: [String]) -> DType? {
        for (path, array) in module.parameters().flattened() where keys.contains(path) && array.dtype.isFloatingPoint {
            return array.dtype
        }
        return nil
    }
}
