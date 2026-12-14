import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

struct MTPPrefix: Sendable {
    private enum CacheKind: Sendable {
        case simple
        case qwen4QSA(compressRatio: Int)
    }

    let layers: [[MaterializedArray]]
    private let kinds: [CacheKind]
    let nextPosition: Int
    let carryHidden: MaterializedArray

    init?(_ state: MTPDrafterState) {
        guard let carryHidden = state.carryHidden else { return nil }
        var kinds: [CacheKind] = []
        kinds.reserveCapacity(state.cache.count)
        for layer in state.cache {
            if type(of: layer) == KVCacheSimple.self {
                kinds.append(.simple)
            } else if let qsa = layer as? Qwen4QSACache {
                kinds.append(.qwen4QSA(compressRatio: qsa.compressRatio))
            } else {
                return nil
            }
        }
        let layers = state.cache.map(\.state)
        eval(layers.joined() + [carryHidden])
        self.layers = layers.map { $0.map { $0.materialized() } }
        self.kinds = kinds
        nextPosition = state.nextPosition
        self.carryHidden = carryHidden.materialized()
    }

    var state: MTPDrafterState {
        MTPDrafterState(
            cache: zip(kinds, layers).map(Self.cache),
            nextPosition: nextPosition,
            carryHidden: carryHidden[.ellipsis]
        )
    }

    private static func cache(_ kind: CacheKind, _ state: [MaterializedArray]) -> any KVCache {
        var cache: any KVCache = switch kind {
        case .simple: KVCacheSimple()
        case .qwen4QSA(let compressRatio): Qwen4QSACache(compressRatio: compressRatio)
        }
        if !state.isEmpty { cache.state = state.map { $0[.ellipsis] } }
        return cache
    }
}

final class GreedyDraftingMTPDrafter: Module, StatefulMTPDrafterModel {
    let inner: any StatefulMTPDrafterModel
    private let maxBlockSizeOverride: Int?
    private let argMax = ArgMaxSampler()

    init(_ inner: any StatefulMTPDrafterModel, maximumBlockSize: Int? = nil) {
        self.inner = inner
        self.maxBlockSizeOverride = maximumBlockSize
        super.init()
    }

    var maximumBlockSize: Int? { maxBlockSizeOverride ?? inner.maximumBlockSize }
    var requiresSharedTargetKV: Bool { inner.requiresSharedTargetKV }
    var requiresPromptPrefill: Bool { inner.requiresPromptPrefill }
    var requiresGreedySampling: Bool { false }
    var draftWidthCost: Double? { inner.draftWidthCost }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { inner.sanitize(weights: weights) }

    func makeState(parameters: GenerateParameters?) -> MTPDrafterState { inner.makeState(parameters: parameters) }

    func prepareDrafterState(target: any LanguageModel, input: MTPPrefillInput, state: inout MTPDrafterState, sampler _: any LogitSampler) {
        inner.prepareDrafterState(target: target, input: input, state: &state, sampler: argMax)
    }

    func draftBlock(target: any LanguageModel, input: MTPDraftInput, sampler _: any LogitSampler) -> MLXArray {
        inner.draftBlock(target: target, input: input, sampler: argMax)
    }

    func draftBlock(target: any LanguageModel, input: MTPDraftInput, state: inout MTPDrafterState, sampler _: any LogitSampler) -> MLXArray {
        inner.draftBlock(target: target, input: input, state: &state, sampler: argMax)
    }

    func commitDrafterState(target: any LanguageModel, input: MTPCommitInput, state: inout MTPDrafterState, sampler _: any LogitSampler) {
        inner.commitDrafterState(target: target, input: input, state: &state, sampler: argMax)
    }
}

final class ProbingMTPDrafter: Module, StatefulMTPDrafterModel {
    let inner: any StatefulMTPDrafterModel
    let probe: ConfidenceProbe

    init(_ inner: any StatefulMTPDrafterModel, probe: ConfidenceProbe) {
        self.inner = inner
        self.probe = probe
        super.init()
    }

    var maximumBlockSize: Int? { inner.maximumBlockSize }
    var requiresSharedTargetKV: Bool { inner.requiresSharedTargetKV }
    var requiresPromptPrefill: Bool { inner.requiresPromptPrefill }
    var requiresGreedySampling: Bool { inner.requiresGreedySampling }
    var draftWidthCost: Double? { inner.draftWidthCost }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { inner.sanitize(weights: weights) }

    func makeState(parameters: GenerateParameters?) -> MTPDrafterState { inner.makeState(parameters: parameters) }

    func prepareDrafterState(target: any LanguageModel, input: MTPPrefillInput, state: inout MTPDrafterState, sampler: any LogitSampler) {
        inner.prepareDrafterState(target: target, input: input, state: &state, sampler: sampler)
    }

    func draftBlock(target: any LanguageModel, input: MTPDraftInput, sampler: any LogitSampler) -> MLXArray {
        inner.draftBlock(target: target, input: input, sampler: sampler)
    }

    func draftBlock(target: any LanguageModel, input: MTPDraftInput, state: inout MTPDrafterState, sampler: any LogitSampler) -> MLXArray {
        inner.draftBlock(target: target, input: input, state: &state, sampler: sampler)
    }

    func commitDrafterState(target: any LanguageModel, input: MTPCommitInput, state: inout MTPDrafterState, sampler: any LogitSampler) {
        inner.commitDrafterState(target: target, input: input, state: &state, sampler: sampler)
        ConfidenceProbeRecorder.recordDraftRound(probe: probe, accepted: input.acceptedCount, drafted: input.draftTokens.dim(-1))
    }
}

enum MTPSidecarError: LocalizedError, Equatable {
    case malformed(String)

    var errorDescription: String? {
        switch self {
        case .malformed(let reason): "MTP head not usable: \(reason)"
        }
    }
}

enum MTPSidecar {
    static func probing(_ drafter: any MTPDrafterModel, processor: (any LogitProcessor)?) -> any MTPDrafterModel {
        guard let stateful = drafter as? any StatefulMTPDrafterModel,
              let probe = ConfidenceProbeRecorder.findProbe(in: processor) else { return drafter }
        return ProbingMTPDrafter(stateful, probe: probe)
    }

    static func defaultBlockSize(for drafter: any MTPDrafterModel) -> Int {
        let base = drafter.draftWidthCost == nil ? 4 : max(2, drafter.maximumBlockSize ?? 4)
        return drafter.maximumBlockSize.map { min(base, $0) } ?? base
    }

    static func capped(_ drafter: any MTPDrafterModel, maximumBlockSize: Int) -> any MTPDrafterModel {
        guard let stateful = drafter as? any StatefulMTPDrafterModel else { return drafter }
        return GreedyDraftingMTPDrafter(stateful, maximumBlockSize: maximumBlockSize)
    }

    static func file(in directory: URL) -> URL? {
        let config = ModelCache.config(at: directory)
        let declared = (config?["mlx_lm_extra_tensors"] as? [String: Any])?["mtp_file"] as? String
        let root = directory.standardizedFileURL.path + "/"
        let candidates = [declared].compactMap { $0 }
            + ["mtp.safetensors", "model-mtp.safetensors", "mtp-4bit.safetensors", "mtp-8bit.safetensors", "mtp/weights.safetensors", "mtp/model.safetensors", "mtp-q2_0.gguf"]
        return candidates
            .map { directory.appending(path: $0).standardizedFileURL }
            .first {
                var isDir: ObjCBool = false
                return $0.path.hasPrefix(root)
                    && FileManager.default.fileExists(atPath: $0.path, isDirectory: &isDir)
                    && !isDir.boolValue
            }
    }

    static func quantization(of weights: [String: MLXArray], hiddenSize: Int) throws -> (groupSize: Int, bits: Int)? {
        guard let scales = weights["mtp.fc.scales"] else { return nil }
        guard let packed = weights["mtp.fc.weight"], packed.dtype == .uint32, packed.ndim == 2, scales.ndim == 2 else {
            throw MTPSidecarError.malformed("mtp.fc has scales but no packed uint32 weight")
        }
        let inputs = 2 * hiddenSize
        let bits = packed.dim(1) * 32 / inputs
        guard scales.dim(1) > 0, inputs % scales.dim(1) == 0, [2, 3, 4, 5, 6, 8].contains(bits), packed.dim(1) * 32 == inputs * bits else {
            throw MTPSidecarError.malformed("mtp.fc shapes \(packed.shape) and \(scales.shape) do not match hidden size \(hiddenSize)")
        }
        return (inputs / scales.dim(1), bits)
    }

    static func preconvertedNorms(_ weights: [String: MLXArray]) -> Bool? {
        guard let norm = weights["mtp.layers.0.input_layernorm.weight"] ?? weights["mtp.norm.weight"] else { return nil }
        return norm.asType(.float32).mean().item(Float.self) > 0.5
    }

    static func load(
        directory: URL, target: any LanguageModel, draftHead: Bool = false, draftExperts: Int? = nil
    ) throws -> (any MTPDrafterModel)? {
        try loadWithSource(directory: directory, target: target, draftHead: draftHead, draftExperts: draftExperts)?.drafter
    }

    static func loadWithSource(
        directory: URL, target: any LanguageModel, draftHead: Bool = false, draftExperts: Int? = nil
    ) throws -> (drafter: any MTPDrafterModel, source: URL)? {
        if let url = file(in: directory) {
            if let nemotron = target as? NemotronLightningModel {
                return (try loadNemotron(url: url, target: nemotron), url)
            }
            if let inkling = target as? Inkling2Model {
                return (GreedyDraftingMTPDrafter(try Inkling2DSparkDraftModel.load(url: url, directory: directory, target: inkling)), url)
            }
            if let alice = target as? AliceAIModel {
                let weights = normalizeMTPWeights(try loadArrays(url: url))
                return (try loadAliceAI(weights: weights, target: alice, draftExperts: draftExperts), url)
            }
            if let qwen4Exp = target as? Qwen4ExpModel {
                let weights = try loadQwen4ExpRawWeights(url: url)
                return (try loadQwen4Exp(weights: weights, target: qwen4Exp, draftExperts: draftExperts), url)
            }
            guard isQwen35Target(target) else { return nil }
            let weights = normalizeMTPWeights(try loadArrays(url: url))
            return (try loadQwen35(directory: directory, weights: weights, sourceLabel: url.lastPathComponent, target: target, draftHead: draftHead, draftExperts: draftExperts), url)
        }
        if let alice = target as? AliceAIModel {
            guard let inShard = try inShardWeights(in: directory) else { return nil }
            return (try loadAliceAI(weights: inShard.weights, target: alice, draftExperts: draftExperts), inShard.source)
        }
        if let qwen4Exp = target as? Qwen4ExpModel {
            guard let inShard = try inShardWeights(in: directory) else { return nil }
            return (try loadQwen4Exp(weights: inShard.weights, target: qwen4Exp, draftExperts: draftExperts), inShard.source)
        }
        guard isQwen35Target(target) else { return nil }
        guard let inShard = try inShardWeights(in: directory) else { return nil }
        let drafter = try loadQwen35(
            directory: directory, weights: inShard.weights, sourceLabel: inShard.source.lastPathComponent,
            target: target, draftHead: draftHead, draftExperts: draftExperts)
        return (drafter, inShard.source)
    }

    private static func isQwen35Target(_ target: any LanguageModel) -> Bool {
        target is Qwen35Model || target is Qwen35TextModel || target is MLXVLM.Qwen35
    }

    private static func loadQwen35(
        directory: URL, weights rawWeights: [String: MLXArray], sourceLabel: String,
        target: any LanguageModel, draftHead: Bool, draftExperts: Int?
    ) throws -> any MTPDrafterModel {
        let rawData = try Data(contentsOf: directory.appending(component: "config.json"))
        let pruned = prunedMoEConfigData(rawData, draftExperts: draftExperts)
        let data = pruned?.data ?? rawData
        let root = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        let textConfig = root?["text_config"] as? [String: Any] ?? root
        guard textConfig?["hidden_size"] is Int else { throw MTPSidecarError.malformed("config.json has no hidden_size") }
        guard let preconvertedNorms = preconvertedNorms(rawWeights) else { throw MTPSidecarError.malformed("\(sourceLabel) has no mtp.norm.weight") }
        var stackedRaw = rawWeights
        Qwen35MoEUnfusedLoader.stackUnfusedExperts(in: &stackedRaw)
        if target is MLXVLM.Qwen35 {
            let vlmModel = Qwen35VLMNextNDraftModel(
                try JSONDecoder.json5().decode(MLXVLM.Qwen35Configuration.self, from: data),
                preconvertedNorms: preconvertedNorms)
            let weights = vlmModel.sanitize(weights: stackedRaw)
            try validateQuantizedWeights(in: vlmModel, weights: weights)
            FlintModel.quantizeModulesMatchingPackedWeights(in: vlmModel, weights: weights)
            try vlmModel.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
            eval(vlmModel)
            return GreedyDraftingMTPDrafter(vlmModel)
        }
        let model = target is Qwen35Model
            ? Qwen35MTPDraftModel(try JSONDecoder.json5().decode(MLXLLM.Qwen35Configuration.self, from: data), preconvertedNorms: preconvertedNorms)
            : Qwen35MTPDraftModel(try JSONDecoder.json5().decode(Qwen35TextConfiguration.self, from: data), preconvertedNorms: preconvertedNorms)
        let weights = model.sanitize(weights: stackedRaw)
        try validateQuantizedWeights(in: model, weights: weights)
        FlintModel.quantizeModulesMatchingPackedWeights(in: model, weights: weights)
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)
        if let pruned {
            BasaltLogger(module: "MTPSidecar").info(
                "--experimental-mtp-draft-experts: pruned MTP router active experts from \(pruned.original) to \(pruned.pruned)")
        }
        if draftHead, !model.useDraftHead(of: target) {
            BasaltLogger(module: "MTPSidecar").warn("--experimental-mtp-draft-head: the target head is already 4-bit or narrower, or its width is not a multiple of 64, so the MTP head drafts through it unchanged")
        }
        return GreedyDraftingMTPDrafter(model)
    }

    private static func loadNemotron(url: URL, target: NemotronLightningModel) throws -> any MTPDrafterModel {
        let model = NemotronHMTPDraftModel(target.configuration, moeLatentSize: target.moeLatentSize)
        var weights = try loadArrays(url: url)
        weights = model.sanitize(weights: weights)
        FlintModel.quantizeModulesMatchingPackedWeights(in: model, weights: weights)
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)
        return GreedyDraftingMTPDrafter(model)
    }

    private static func loadAliceAI(
        weights rawWeights: [String: MLXArray], target: AliceAIModel, draftExperts: Int?
    ) throws -> any MTPDrafterModel {
        var config = target.configuration
        if let draftExperts, config.numExperts > 0, config.numExpertsPerTok > draftExperts {
            let clamped = max(1, min(config.numExperts, draftExperts))
            BasaltLogger(module: "MTPSidecar").info(
                "--experimental-mtp-draft-experts: pruned AliceAI MTP router active experts from \(config.numExpertsPerTok) to \(clamped)")
            config.numExpertsPerTok = clamped
        }
        let model = AliceAIMTPDraftModel(config)
        let weights = model.sanitize(weights: rawWeights)
        try validateQuantizedWeights(in: model, weights: weights)
        FlintModel.quantizeModulesMatchingPackedWeights(in: model, weights: weights)
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)
        return GreedyDraftingMTPDrafter(model)
    }

    private static func loadQwen4ExpRawWeights(url: URL) throws -> [String: MLXArray] {
        guard url.pathExtension.lowercased() == "gguf" else {
            return normalizeMTPWeights(try loadArrays(url: url))
        }
        let gguf = try GGUFFile(url: url)
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(gguf.tensors.count)
        for tensor in gguf.tensors {
            let shape = tensor.dims.count == 1 ? [tensor.count] : Array(tensor.dims.reversed())
            let array = MLXArray(gguf.floats(tensor), shape).asType(.bfloat16)
            let normalized = normalizedMTPKey(tensor.name) ?? (tensor.name.hasPrefix("mtp.") ? tensor.name : "mtp.\(tensor.name)")
            out[normalized] = array
        }
        return out
    }

    private static func loadQwen4Exp(
        weights rawWeights: [String: MLXArray], target: Qwen4ExpModel, draftExperts: Int?
    ) throws -> any MTPDrafterModel {
        var config = target.configuration
        if let draftExperts, config.numExperts > 0, config.numExpertsPerToken > draftExperts {
            let clamped = max(1, min(config.numExperts, draftExperts))
            BasaltLogger(module: "MTPSidecar").info(
                "--experimental-mtp-draft-experts: pruned Qwen4Exp MTP router active experts from \(config.numExpertsPerToken) to \(clamped)")
            config.numExpertsPerToken = clamped
        }
        let model = Qwen4ExpMTPDraftModel(config)
        let weights = model.sanitize(weights: rawWeights)
        try validateQuantizedWeights(in: model, weights: weights)
        FlintModel.quantizeModulesMatchingPackedWeights(in: model, weights: weights)
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)
        return GreedyDraftingMTPDrafter(model)
    }
}

extension MTPSidecar {
    static func prunedMoEConfigData(
        _ rawData: Data, draftExperts: Int?
    ) -> (data: Data, original: Int, pruned: Int)? {
        guard let draftExperts,
              var root = try? JSONSerialization.jsonObject(with: rawData) as? [String: Any] else { return nil }
        if var textConfig = root["text_config"] as? [String: Any] {
            guard let pair = updatedMoETopK(&textConfig, target: draftExperts) else { return nil }
            root["text_config"] = textConfig
            guard let updated = try? JSONSerialization.data(withJSONObject: root) else { return nil }
            return (updated, pair.original, pair.pruned)
        }
        guard let pair = updatedMoETopK(&root, target: draftExperts),
              let updated = try? JSONSerialization.data(withJSONObject: root) else { return nil }
        return (updated, pair.original, pair.pruned)
    }

    private static func updatedMoETopK(
        _ dict: inout [String: Any], target: Int
    ) -> (original: Int, pruned: Int)? {
        guard let experts = dict["num_experts"] as? Int, experts > 0,
              let current = dict["num_experts_per_tok"] as? Int else { return nil }
        let clamped = max(1, min(experts, target))
        guard current > clamped else { return nil }
        dict["num_experts_per_tok"] = clamped
        return (current, clamped)
    }

    static func normalizedMTPKey(_ key: String) -> String? {
        if key.hasPrefix("mtp.") { return key }
        for prefix in ["language_model.model.", "language_model.", "model.language_model.", "model."] {
            if key.hasPrefix(prefix + "mtp.") {
                return String(key.dropFirst(prefix.count))
            }
        }
        return nil
    }

    static func normalizeMTPWeights(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (key, value) in weights {
            out[normalizedMTPKey(key) ?? key] = value
        }
        return out
    }

    static func inShardWeights(in directory: URL) throws -> (weights: [String: MLXArray], source: URL)? {
        let entries = indexedMTPShards(in: directory) ?? scannedMTPShards(in: directory)
        var collected: [String: MLXArray] = [:]
        var matchedShards: [URL] = []
        for entry in entries {
            let lazy = try loadArrays(url: entry.shard)
            var matched = false
            for key in entry.keys {
                guard let normalized = normalizedMTPKey(key), let value = lazy[key] else { continue }
                collected[normalized] = value
                matched = true
            }
            if matched { matchedShards.append(entry.shard) }
        }
        guard !collected.isEmpty, let first = matchedShards.first else { return nil }
        return (collected, matchedShards.count == 1 ? first : directory)
    }

    static func validateQuantizedWeights(in model: Module, weights: [String: MLXArray]) throws(MTPSidecarError) {
        for (path, module) in model.leafModules().flattened() {
            let scales = weights["\(path).scales"]
            let packed = weights["\(path).weight"]
            guard scales != nil || packed?.dtype == .uint32 else { continue }
            let pair = try packedWeightPair(path: path, module: module, packed: packed, scales: scales)
            try validatePackedGeometry(path: path, unquantized: pair.unquantized, packed: pair.packed, scales: pair.scales, weights: weights)
        }
    }

    private static func packedWeightPair(
        path: String, module: Module, packed: MLXArray?, scales: MLXArray?
    ) throws(MTPSidecarError) -> (unquantized: MLXArray, packed: MLXArray, scales: MLXArray) {
        guard case .value(let unquantized) = module.parameters()["weight"],
              let scales, let packed, packed.dtype == .uint32,
              unquantized.ndim >= 2, packed.ndim == unquantized.ndim, scales.ndim == unquantized.ndim else {
            throw MTPSidecarError.malformed("\(path) has invalid quantized weight or scales")
        }
        return (unquantized, packed, scales)
    }

    private static func validatePackedGeometry(
        path: String, unquantized: MLXArray, packed: MLXArray, scales: MLXArray, weights: [String: MLXArray]
    ) throws(MTPSidecarError) {
        let origInCols = unquantized.dim(-1)
        let groups = scales.dim(-1)
        let totalBits = packed.dim(-1) * 32
        guard origInCols > 0, groups > 0, origInCols.isMultiple(of: groups), totalBits.isMultiple(of: origInCols) else {
            throw MTPSidecarError.malformed("\(path) shapes \(packed.shape) and \(scales.shape) do not match width \(origInCols)")
        }
        let groupSize = origInCols / groups
        let bits = totalBits / origInCols
        let globalScale = weights["\(path).global_scale"]
        guard isValidQuantization(
            groupSize: groupSize, bits: bits,
            hasBiases: weights["\(path).biases"] != nil,
            hasGlobalScale: globalScale != nil) else {
            throw MTPSidecarError.malformed("\(path) quantization (bits=\(bits), group_size=\(groupSize)) is not supported")
        }
        if let globalScale {
            let validShape = unquantized.ndim == 3 ? globalScale.shape == [unquantized.dim(0)] : globalScale.size == 1
            guard validShape else {
                throw MTPSidecarError.malformed("\(path).global_scale has invalid shape \(globalScale.shape)")
            }
        }
    }

    private static func isValidQuantization(
        groupSize: Int, bits: Int, hasBiases: Bool, hasGlobalScale: Bool
    ) -> Bool {
        if hasGlobalScale { return !hasBiases && bits == 4 && groupSize == 16 }
        if hasBiases { return [2, 3, 4, 5, 6, 8].contains(bits) && [32, 64, 128].contains(groupSize) }
        return (bits == 4 && (groupSize == 16 || groupSize == 32)) || (bits == 8 && groupSize == 32)
    }

    private static func indexedMTPShards(in directory: URL) -> [(shard: URL, keys: [String])]? {
        let index = directory.appending(component: "model.safetensors.index.json")
        guard let data = try? Data(contentsOf: index),
              let map = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["weight_map"] as? [String: String],
              !map.isEmpty else { return nil }
        let files = Set(map.values)
        guard files.allSatisfy({ isSafeShardName($0) && FileManager.default.fileExists(atPath: directory.appending(component: $0).path) }) else {
            return nil
        }
        var byFile: [String: [String]] = [:]
        for (key, file) in map where normalizedMTPKey(key) != nil {
            byFile[file, default: []].append(key)
        }
        return byFile.keys.sorted().map { (shard: directory.appending(component: $0), keys: byFile[$0] ?? []) }
    }

    private static func isSafeShardName(_ name: String) -> Bool {
        !name.isEmpty && !name.contains("/") && name != "." && name != ".."
    }

    private static func scannedMTPShards(in directory: URL) -> [(shard: URL, keys: [String])] {
        var result: [(shard: URL, keys: [String])] = []
        for shard in ModelFitAnalyzer.safetensorsShards(in: directory) {
            let size = (try? FileManager.default.attributesOfItem(atPath: shard.resolvingSymlinksInPath().path)[.size] as? Int64) ?? 0
            guard case .success(let header) = ModelInspector.readSafetensors(at: shard, fileSize: size) else { continue }
            let mtpKeys = header.tensors.keys.filter { normalizedMTPKey($0) != nil }
            if !mtpKeys.isEmpty { result.append((shard: shard, keys: mtpKeys)) }
        }
        return result
    }
}
