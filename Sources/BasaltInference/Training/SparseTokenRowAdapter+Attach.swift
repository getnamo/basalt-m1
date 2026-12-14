import Foundation
import MLX
import MLXNN
import BasaltCore

public struct SparseTokenRowAttachment: Sendable, Equatable {
    public let embedPath: String?
    public let headPath: String?
    public let tied: Bool
    public let plan: SparseTokenRowPlan

    public var trainableElementCount: Int {
        let tableCount = (embedPath != nil ? 1 : 0) + (headPath != nil ? 1 : 0)
        return plan.activeCount * plan.hiddenSize * tableCount
    }
}

public enum SparseTokenRowAdapter {
    private static let embedSuffixes = [
        "embed_tokens",
        "tok_embeddings",
        "word_embeddings",
        "embeddings",
        "shared",
        "wte",
    ]
    private static let headSuffixes = [
        "lm_head",
        "lm_head.out_proj",
    ]
    private static let headExactPaths: Set<String> = [
        "output",
        "model.output",
        "language_model.output",
    ]
    private static let ignoredComponents: Set<String> = [
        "vision", "vision_tower", "vision_model", "visual",
        "audio", "audio_tower", "audio_model", "speech",
        "projector", "mtp", "draft",
    ]

    public static func attach(
        to model: Module,
        tokenIds: [Int],
        trainEmbed: Bool = true,
        trainHead: Bool = true
    ) throws(BasaltError) -> SparseTokenRowAttachment {
        let named = model.namedModules()
        guard !named.contains(where: { $0.1 is any SparseTokenRowLayer }) else {
            throw .invalidRequestStructure(details: "sparse token-row adapter is already attached; revert before attaching again")
        }
        guard let embedMatch = locateEmbedding(in: named) else {
            throw .modelConfigurationInvalid(path: "model", reason: "no supported Embedding module found for sparse token-row adapter")
        }
        let headMatch = locateHead(in: named, excluding: embedMatch.path)
        let tied = headMatch == nil
        if let headMatch, headMatch.linear.shape != embedMatch.embedding.shape {
            throw .modelConfigurationInvalid(
                path: headMatch.path,
                reason: "output head shape \(headMatch.linear.shape) does not match embedding shape \(embedMatch.embedding.shape)"
            )
        }
        try validateSelection(tied: tied, trainEmbed: trainEmbed, trainHead: trainHead)

        let (vocabSize, hiddenSize) = embedMatch.embedding.shape
        let plan = try SparseTokenRowPlan(vocabSize: vocabSize, hiddenSize: hiddenSize, tokenIds: tokenIds)
        model.freeze()

        var updates: [(String, Module)] = []
        let attachedEmbedPath = trainEmbed ? embedMatch.path : nil
        let attachedHeadPath = (!tied && trainHead) ? headMatch?.path : nil
        if let attachedEmbedPath {
            updates.append((attachedEmbedPath, wrapEmbedding(embedMatch.embedding, plan: plan)))
        }
        if let attachedHeadPath, let head = headMatch?.linear {
            updates.append((attachedHeadPath, wrapHead(head, plan: plan)))
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: updates)
        MLXInferenceEngine.settle(model)

        return SparseTokenRowAttachment(
            embedPath: attachedEmbedPath,
            headPath: attachedHeadPath,
            tied: tied,
            plan: plan
        )
    }

    public static func extractDeltas(
        from model: Module,
        attachment: SparseTokenRowAttachment
    ) throws(BasaltError) -> VocabSparseDeltaSet {
        let named = model.namedModules()
        var embedDeltas: [[Float]]?
        var headDeltas: [[Float]]?
        if let embedPath = attachment.embedPath {
            guard let layer = named.first(where: { $0.0 == embedPath })?.1 as? any SparseTokenRowLayer else {
                throw .invalidRequestStructure(details: "sparse embedding layer not found at '\(embedPath)'")
            }
            embedDeltas = SparseTokenRowOps.extractRows(layer.sparseDelta)
        }
        if let headPath = attachment.headPath {
            guard let layer = named.first(where: { $0.0 == headPath })?.1 as? any SparseTokenRowLayer else {
                throw .invalidRequestStructure(details: "sparse head layer not found at '\(headPath)'")
            }
            headDeltas = SparseTokenRowOps.extractRows(layer.sparseDelta)
        }
        let deltas = VocabSparseDeltaSet(
            tokenIds: attachment.plan.activeTokenIds,
            hiddenSize: attachment.plan.hiddenSize,
            embedDeltas: embedDeltas,
            headDeltas: headDeltas
        )
        try deltas.validate(vocabSize: attachment.plan.vocabSize)
        return deltas
    }

    @discardableResult
    public static func revert(in model: Module) -> [String] {
        let updates: [(String, Module)] = model.namedModules().compactMap { path, module in
            guard !path.isEmpty, let layer = module as? any SparseTokenRowLayer else { return nil }
            return (path, layer.revertedModule())
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: updates)
        model.unfreeze()
        for (_, module) in model.namedModules() where module is Quantized {
            module.freeze(recursive: false)
        }
        MLXInferenceEngine.settle(model)
        return updates.map(\.0)
    }

    public static func trainableParameterCount(in model: Module) -> Int {
        model.trainableParameters().flattened().reduce(0) { $0 + $1.1.size }
    }

    private static func validateSelection(tied: Bool, trainEmbed: Bool, trainHead: Bool) throws(BasaltError) {
        if tied && !trainEmbed {
            throw .invalidRequestStructure(details: "cannot disable embed training on a tied-embedding model")
        }
        if !tied && !trainEmbed && !trainHead {
            throw .invalidRequestStructure(details: "must train at least one of embed or head tables")
        }
    }

    private static func wrapEmbedding(_ embedding: Embedding, plan: SparseTokenRowPlan) -> Module {
        if let quantized = embedding as? QuantizedEmbedding {
            return QuantizedSparseTokenRowEmbedding(base: quantized, plan: plan)
        }
        return SparseTokenRowEmbedding(base: embedding, plan: plan)
    }

    private static func wrapHead(_ linear: Linear, plan: SparseTokenRowPlan) -> Module {
        if let quantized = linear as? QuantizedLinear {
            return QuantizedSparseTokenRowLinear(base: quantized, plan: plan)
        }
        return SparseTokenRowLinear(base: linear, plan: plan)
    }

    static func locateEmbedding(in named: [(String, Module)]) -> (path: String, embedding: Embedding)? {
        let candidates: [(String, Embedding)] = named.compactMap { path, module in
            guard !path.isEmpty, !isIgnored(path), let emb = module as? Embedding else { return nil }
            let kind = ObjectIdentifier(type(of: module))
            guard kind == ObjectIdentifier(Embedding.self) || kind == ObjectIdentifier(QuantizedEmbedding.self) else { return nil }
            return (path, emb)
        }
        for suffix in embedSuffixes {
            let matches = candidates.filter { matchesPath($0.0, suffix: suffix) }
            if let best = matches.min(by: { $0.0.count < $1.0.count || ($0.0.count == $1.0.count && $0.0 < $1.0) }) {
                return best
            }
        }
        return nil
    }

    static func locateHead(in named: [(String, Module)], excluding embedPath: String) -> (path: String, linear: Linear)? {
        let candidates: [(String, Linear)] = named.compactMap { path, module in
            guard !path.isEmpty, path != embedPath, !isIgnored(path), let linear = module as? Linear else { return nil }
            let kind = ObjectIdentifier(type(of: module))
            guard kind == ObjectIdentifier(Linear.self) || kind == ObjectIdentifier(QuantizedLinear.self) else { return nil }
            return (path, linear)
        }
        for suffix in headSuffixes {
            let matches = candidates.filter { matchesPath($0.0, suffix: suffix) }
            if let best = matches.min(by: { $0.0.count < $1.0.count || ($0.0.count == $1.0.count && $0.0 < $1.0) }) {
                return best
            }
        }
        let exact = candidates.filter { headExactPaths.contains($0.0) }
        return exact.min(by: { $0.0.count < $1.0.count || ($0.0.count == $1.0.count && $0.0 < $1.0) })
    }

    private static func matchesPath(_ path: String, suffix: String) -> Bool {
        path == suffix || path.hasSuffix(".\(suffix)")
    }

    private static func isIgnored(_ path: String) -> Bool {
        path.split(separator: ".").contains { ignoredComponents.contains(String($0)) }
    }
}

extension SparseTokenRowAdapter {
    public static func validateAttachment(
        _ attachment: SparseTokenRowAttachment,
        in model: Module
    ) throws(BasaltError) {
        guard attachment.embedPath != nil || attachment.headPath != nil else {
            throw .invalidRequestStructure(details: "sparse token-row attachment has no target paths")
        }
        let named = model.namedModules()
        if let embedPath = attachment.embedPath {
            guard let module = named.first(where: { $0.0 == embedPath })?.1,
                  module is Embedding,
                  let layer = module as? any SparseTokenRowLayer,
                  layer.sparsePlan == attachment.plan else {
                throw .invalidRequestStructure(details: "sparse embedding layer not found or mismatched at '\(embedPath)'")
            }
        }
        if let headPath = attachment.headPath {
            guard let module = named.first(where: { $0.0 == headPath })?.1,
                  module is Linear,
                  let layer = module as? any SparseTokenRowLayer,
                  layer.sparsePlan == attachment.plan else {
                throw .invalidRequestStructure(details: "sparse head layer not found or mismatched at '\(headPath)'")
            }
        }
    }
}
