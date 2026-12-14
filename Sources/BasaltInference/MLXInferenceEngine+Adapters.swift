import Foundation
import MLXNN
import MLXLMCommon
import BasaltCore

struct ServedAdapter: Sendable {
    let weights: any ModelAdapter
    let namespace: String
    let sharedALoRA: SharedALoRABundle?
    let usesCoDesignRuntime: Bool
}

extension MLXInferenceEngine {
    public var adapterNames: [String] { modelFacts.adapters.keys.sorted() }
    public var activeAdapter: String? { modelFacts.adapter }
    var adapterNamespace: String? { modelFacts.adapter.flatMap { modelFacts.adapters[$0]?.namespace } }
    var activeServedAdapter: ServedAdapter? { modelFacts.adapter.flatMap { modelFacts.adapters[$0] } }

    public func loadAdapters(_ directories: [String: URL]) async throws(BasaltError) {
        guard let container else { throw .modelNotLoaded }
        guard modelFacts.adapter == nil, !modelModified else {
            throw .invalidRequestStructure(details: "adapters register on the plain base model; undo every overlay first")
        }
        let epoch = modelEpoch
        let hints = modelFacts.coDesignHints
        let batchSlots = configuration.batchSlots
        let allowExperimentalWSC = configuration.experimentalWSCAdapter
        let baseContext = PEFTBaseContext.detect(fromModelDirectory: resolvedSourceDirectory())
        var served: [String: ServedAdapter] = [:]
        for (name, directory) in directories.sorted(by: { $0.key < $1.key }) {
            let weights = try await Self.labRun(container, "checking adapter \(name)") { context in
                let loaded = try Self.loadServedAdapter(
                    at: directory,
                    into: context.model,
                    baseContext: baseContext,
                    allowExperimentalWSC: allowExperimentalWSC,
                    refused: Self.adapterRefusal(name)
                )
                if loaded is SoftPromptAdapterContainer || loaded is MAMAndUniPELTContainer {
                    let label = (loaded as? SoftPromptAdapterContainer)?.configuration.fineTuneType
                        ?? (loaded as? MAMAndUniPELTContainer)?.configuration.fineTuneType
                        ?? name
                    _ = try ClassicPEFTCompatibility.validateCoDesignSupport(
                        model: context.model, hints: hints, methodLabel: label
                    )
                    try ClassicPEFTCompatibility.validateSingleRequestServing(
                        batchSlots: batchSlots, methodLabel: label
                    )
                }
                return loaded
            }
            let bundle = SharedALoRAExtractor.extract(from: weights, name: name)
            let isCoDesign = (weights is SoftPromptAdapterContainer) || (weights is MAMAndUniPELTContainer)
            served[name] = ServedAdapter(
                weights: weights,
                namespace: "\(name)@\(PromptCacheDiskStore.fingerprint(modelDirectory: directory))",
                sharedALoRA: bundle,
                usesCoDesignRuntime: isCoDesign)
        }
        guard modelEpoch == epoch else { throw .inferenceError("the model changed while the adapters were checked; none is registered") }
        record(.learned(epoch) { [served] in
            $0.adapters = served
            $0.patchKVResiduals.removeAll()
        })
    }

    public func useAdapter(_ name: String?) async throws(BasaltError) {
        guard !modelFacts.switchingAdapter else { throw .inferenceError("another adapter switch is in progress; try again when it finishes") }
        guard name != modelFacts.adapter else { return }
        guard let container else { throw .modelNotLoaded }
        guard !modelModified else { throw .invalidRequestStructure(details: "adapter: an overlay changes the live model; undo it before switching adapters") }
        let current = modelFacts.adapter.flatMap { modelFacts.adapters[$0] }
        let next = name.flatMap { modelFacts.adapters[$0] }
        guard name == nil || next != nil else { throw .invalidRequestStructure(details: "unknown adapter \(name ?? "")") }
        let epoch = modelEpoch
        record(.learned(epoch) { $0.switchingAdapter = true })
        var active: String?
        defer {
            let fence = leases.keys.max() ?? 0
            record(.learned(epoch) { [active] in
                ($0.adapter, $0.switchingAdapter, $0.cacheFence) = (active, false, max($0.cacheFence, fence))
                $0.patchKVResiduals.removeAll()
            })
        }
        try await Self.labRun(container, "the adapter switch") { context in
            try Self.swapAdapter(current?.weights, for: next?.weights, in: context.model)
        }
        active = name
    }

    static func swapAdapter(_ current: (any ModelAdapter)?, for next: (any ModelAdapter)?, in model: any LanguageModel) throws {
        current?.unload(from: model)
        settle(model)
        guard let next else { return }
        do {
            try model.load(adapter: next)
        } catch {
            next.unload(from: model)
            settle(model)
            throw error
        }
    }

    static func adapterRefusal(_ name: String) -> (String) -> BasaltError {
        { .invalidRequestStructure(details: "adapter \(name): \($0)") }
    }
}
