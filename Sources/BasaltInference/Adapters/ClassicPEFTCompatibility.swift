import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum ClassicPEFTCompatibility {
    package static func validateCoDesignSupport(
        model: any LanguageModel,
        hints: CoDesignModelHints?,
        methodLabel: String
    ) throws(BasaltError) -> CoDesignModelGraph {
        guard let graph = CoDesignModelGraph(model, hints: hints) else {
            throw .invalidRequestStructure(
                details: "\(methodLabel): model architecture is hybrid or lacks standard causal transformer attention layers supported by CoDesignModelGraph"
            )
        }
        guard graph.architecture == .standard else {
            throw .invalidRequestStructure(
                details: "\(methodLabel): Gemma 3/4 sliding-window and shared-KV layers are excluded cleanly from opt-in CoDesignGraph routing to keep the hot path untouched"
            )
        }
        if graph.layers.contains(where: { $0.isSliding || $0.kvSourceLayerIndex != nil || $0.kEqV }) {
            throw .invalidRequestStructure(
                details: "\(methodLabel): sliding-window, shared-KV, and K=V layers cannot use static KV prefixes or CoDesignGraph routing"
            )
        }
        return graph
    }

    package static func validateSimpleKVCaches(
        _ caches: [any KVCache],
        methodLabel: String
    ) throws(BasaltError) {
        guard !caches.isEmpty else {
            throw .invalidRequestStructure(details: "\(methodLabel): model has no KV caches to initialize")
        }
        for (index, cache) in caches.enumerated() {
            if cache is RotatingKVCache || cache is ArraysCache || cache is CacheList || !(cache is KVCacheSimple) {
                throw .invalidRequestStructure(
                    details: "\(methodLabel): layer \(index) uses \(type(of: cache)), whereas \(methodLabel) requires uniform KVCacheSimple layers"
                )
            }
        }
    }

    package static func validateSingleRequestServing(
        batchSlots: Int,
        methodLabel: String
    ) throws(BasaltError) {
        guard batchSlots <= 1 else {
            throw .invalidRequestStructure(
                details: "\(methodLabel): batched decoding (--max-concurrent >= 2 with --batch-slots > 1) is unsupported; serve with --max-concurrent 1"
            )
        }
    }
}

package struct PrefixKVSlice {
    package let keys: MLXArray
    package let values: MLXArray
}

package struct ClassicPEFTServingRuntime {
    package enum Mode {
        case softPrompt(MLXArray)
        case prefixTuning([PrefixKVSlice])
        case mam(MAMUniPELTModule)
        case unipelt(MAMUniPELTModule)
    }

    package let mode: Mode
    package let graph: CoDesignModelGraph

    package var requiresCoDesignForward: Bool {
        switch mode {
        case .softPrompt, .mam, .unipelt: true
        case .prefixTuning: false
        }
    }

    package var prefixKVPairs: [PrefixKVSlice]? {
        if case .prefixTuning(let pairs) = mode { return pairs }
        return nil
    }

    package func validatePrefixKVCompatibility(parameters: GenerateParameters) throws(BasaltError) {
        if prefixKVPairs != nil, parameters.kvBits != nil || parameters.kvScheme != nil {
            throw .invalidRequestStructure(
                details: "prefix_tuning: compressed or quantized KV caches (--kv-bits) cannot combine with initial KV prefix prefill"
            )
        }
    }

    package func injectPrefixCachesIfNeeded(into caches: [any KVCache]) throws {
        guard case .prefixTuning(let pairs) = mode else { return }
        try ClassicPEFTCompatibility.validateSimpleKVCaches(caches, methodLabel: "prefix_tuning")
        guard caches.count == pairs.count else {
            throw BasaltError.invalidRequestStructure(
                details: "prefix_tuning: cache layer count \(caches.count) does not match prefix layer count \(pairs.count)"
            )
        }
        for idx in pairs.indices {
            _ = caches[idx].update(keys: pairs[idx].keys, values: pairs[idx].values)
        }
        eval(caches.flatMap { $0.innerState() })
    }

    package func forward(tokens: MLXArray, cache: [any KVCache]?) -> MLXArray {
        switch mode {
        case .softPrompt(let promptMatrix):
            return SoftPromptForward.forward(tokens: tokens, cache: cache, graph: graph, softPrompt: promptMatrix)
        case .prefixTuning(let pairs):
            return SoftPromptForward.forwardPrefix(tokens: tokens, cache: cache, graph: graph, prefixKV: pairs)
        case .mam(let module), .unipelt(let module):
            return MAMUniPELTForward.forward(tokens: tokens, cache: cache, graph: graph, module: module)
        }
    }

    package static func build(
        from adapter: any ModelAdapter,
        model: any LanguageModel,
        hints: CoDesignModelHints?
    ) throws -> ClassicPEFTServingRuntime? {
        if let container = adapter as? SoftPromptAdapterContainer {
            let graph = try ClassicPEFTCompatibility.validateCoDesignSupport(
                model: model,
                hints: hints,
                methodLabel: container.configuration.fineTuneType
            )
            return try container.makeServingRuntime(graph: graph)
        }
        if let container = adapter as? MAMAndUniPELTContainer {
            let graph = try ClassicPEFTCompatibility.validateCoDesignSupport(
                model: model,
                hints: hints,
                methodLabel: container.configuration.fineTuneType
            )
            return try container.makeServingRuntime(graph: graph)
        }
        return nil
    }
}
