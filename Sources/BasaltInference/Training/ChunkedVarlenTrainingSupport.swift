import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

public struct HeadlessModelReadout {
    public let embedding: Embedding
    public let norm: (any UnaryLayer)?
    public let head: Module?
    public let embedScale: Float?
    public let finalLogitSoftcap: Float?

    public var readoutModule: Module { head ?? embedding }
    public var vocabSize: Int { (head as? Linear)?.weight.dim(0) ?? embedding.weight.dim(0) }
}

public enum ChunkedVarlenTrainingSupport {
    public static func withTrainingMode<R>(
        _ model: Module,
        isTraining: Bool = true,
        _ body: () throws -> R
    ) rethrows -> R {
        let wasTraining = model.training
        model.train(isTraining)
        defer { model.train(wasTraining) }
        return try body()
    }

    public static func extractReadout(of model: Module) throws(BasaltError) -> HeadlessModelReadout {
        let inner = LeJEPABackbone.headlessBackbone(of: model)
        let modules: [(path: String, name: String?, module: Module)] = model.namedModules().map {
            (path: $0.0, name: $0.0.split(separator: ".").last.map(String.init), module: $0.1)
        }.sorted { $0.path.split(separator: ".").count < $1.path.split(separator: ".").count }
        guard let embedding = locateEmbedding(in: modules, innerModules: inner.namedModules()) else {
            throw .invalidRequestStructure(details: "chunked_varlen: model exposes no embed_tokens, embeddings, or word_embeddings module")
        }
        let parent = embedding.path.split(separator: ".").dropLast().map { $0 + "." }.joined()
        let norm = ["norm", "norm_f", "embedding_norm", "final_norm"].lazy.compactMap { name in
            modules.first { $0.path == parent + name }?.module as? any UnaryLayer
        }.first ?? MultiHeadDecisionEngine.finalNorm(of: model)
        let head = modules.first { $0.name == "lm_head" }?.module
        let embedScale = resolveEmbedScale(model: model, modules: modules, embeddingPath: embedding.path, embedding: embedding.module)
        let softcap = MLXInferenceEngine.resolveFinalLogitSoftcap(of: model).map(Float.init)
        return HeadlessModelReadout(
            embedding: embedding.module, norm: norm, head: head,
            embedScale: embedScale, finalLogitSoftcap: softcap
        )
    }

    public static func tokenLoss(
        model: any LanguageModel,
        inputs: MLXArray,
        targets: MLXArray,
        mask: MLXArray,
        options: ChunkedTrainingOptions,
        isTraining: Bool = true
    ) throws -> MLXArray {
        try withTrainingMode(model as Module, isTraining: isTraining) {
            let readout = try extractReadout(of: model)
            let ceConfig = ChunkedCrossEntropyConfig(
                chunkSize: options.chunkSize,
                softcap: readout.finalLogitSoftcap,
                zLossWeight: options.zLossWeight,
                ignoreIndex: VarlenPackingCore.ignoreIndex
            )
            if options.chunkedCrossEntropy, let hidden = headlessHiddenStates(model: model, tokens: inputs, varlenBatch: nil) {
                return ChunkedCrossEntropyKernel.loss(
                    hidden: hidden, head: readout.readoutModule, targets: targets, lossMask: mask, config: ceConfig
                )
            }
            let out = model(LMInput.Text(tokens: inputs), cache: nil, state: nil)
            _ = out.state
            return ChunkedCrossEntropyKernel.chunkedLogitLoss(logits: out.logits, targets: targets, lossMask: mask, config: ceConfig)
        }
    }

    static func sftLoss(
        model: any LanguageModel,
        rows: [DistillRow],
        options: ChunkedTrainingOptions,
        isTraining: Bool = true
    ) throws -> MLXArray {
        try withTrainingMode(model as Module, isTraining: isTraining) {
            if options.packVarlen {
                let docs = try rows.map { try VarlenDocument(tokens: $0.tokens, promptCount: $0.promptCount) }
                let packOpts = VarlenPackingOptions(shiftForCausalLM: true, minPackedLength: isTraining ? 8 : 0)
                let packed = try VarlenPackingCore.pack(docs, options: packOpts, prefix: "train")
                return try packedLoss(model: model, packed: packed, options: options, isTraining: isTraining)
            }
            let (inputs, targets, mask) = MLXInferenceEngine.distillBatch(rows)
            return try tokenLoss(model: model, inputs: inputs, targets: targets, mask: mask, options: options, isTraining: isTraining)
        }
    }

    static func distillLoss(
        model: any LanguageModel,
        rows: [DistillRow],
        options: ChunkedTrainingOptions,
        isTraining: Bool = true
    ) throws -> MLXArray {
        try sftLoss(model: model, rows: rows, options: options, isTraining: isTraining)
    }

    public static func packedLoss(
        model: any LanguageModel,
        packed: PackedVarlenBatch,
        options: ChunkedTrainingOptions,
        isTraining: Bool = true
    ) throws -> MLXArray {
        try packed.validate(prefix: "varlen")
        return try withTrainingMode(model as Module, isTraining: isTraining) {
            let readout = try extractReadout(of: model)
            let ceConfig = ChunkedCrossEntropyConfig(
                chunkSize: options.chunkSize,
                softcap: readout.finalLogitSoftcap,
                zLossWeight: options.zLossWeight,
                ignoreIndex: packed.ignoreIndex
            )
            let tokenArr = MLXArray(packed.tokens).reshaped(1, packed.tokens.count)
            if let hidden = headlessHiddenStates(model: model, tokens: tokenArr, varlenBatch: packed) {
                let targetArr = MLXArray(packed.targets).reshaped(1, packed.targets.count)
                let maskArr = MLXArray(packed.lossMask).reshaped(1, packed.lossMask.count)
                if options.chunkedCrossEntropy {
                    return ChunkedCrossEntropyKernel.loss(
                        hidden: hidden, head: readout.readoutModule, targets: targetArr, lossMask: maskArr, config: ceConfig
                    )
                }
                return ChunkedCrossEntropyKernel.chunkedLogitLoss(
                    logits: projectReadout(hidden: hidden, readout: readout), targets: targetArr, lossMask: maskArr, config: ceConfig
                )
            }
            return recurrentBoundaryResetLoss(model: model, packed: packed, config: ceConfig, isTraining: isTraining)
        }
    }

    public static func tokenLogProbs(
        model: any LanguageModel,
        promptIds: [Int],
        responseIds: [Int],
        options: ChunkedTrainingOptions,
        isTraining: Bool = true
    ) throws -> MLXArray {
        let pLen = promptIds.count
        let rLen = responseIds.count
        guard pLen >= 1, rLen >= 1 else { return MLXArray([Float](), [0]) }
        return try withTrainingMode(model as Module, isTraining: isTraining) {
            let readout = try extractReadout(of: model)
            var seq = (promptIds + responseIds).dropLast().map(Int32.init)
            if isTraining && seq.count < 8 {
                seq.append(contentsOf: repeatElement(Int32(0), count: 8 - seq.count))
            }
            let inputs = MLXArray(seq).reshaped([1, seq.count])
            let targetArr = MLXArray(responseIds.map(Int32.init)).reshaped([rLen])
            let ceConfig = ChunkedCrossEntropyConfig(chunkSize: options.chunkSize, softcap: readout.finalLogitSoftcap, zLossWeight: 0)
            if options.chunkedCrossEntropy, let hidden = headlessHiddenStates(model: model, tokens: inputs, varlenBatch: nil) {
                return ChunkedCrossEntropyKernel.tokenLogProbs(
                    hidden: hidden[0, (pLen - 1) ..< (pLen - 1 + rLen), 0...],
                    head: readout.readoutModule, targets: targetArr, config: ceConfig
                )
            }
            let out = model(LMInput.Text(tokens: inputs), cache: nil, state: nil)
            _ = out.state
            let rLogits = out.logits[0, (pLen - 1) ..< (pLen - 1 + rLen), 0...].asType(.float32)
            let capped = applySoftcapIfNeeded(rLogits, softcap: readout.finalLogitSoftcap)
            return MLX.takeAlong(capped, targetArr.reshaped([rLen, 1]), axis: -1).reshaped([rLen]) - MLX.logSumExp(capped, axis: -1)
        }
    }

    public static func packedTokenLogProbs(
        model: any LanguageModel,
        sequences: [(promptIds: [Int], responseIds: [Int])],
        options: ChunkedTrainingOptions,
        isTraining: Bool = true
    ) throws -> [MLXArray] {
        guard !sequences.isEmpty else { return [] }
        return try withTrainingMode(model as Module, isTraining: isTraining) {
            if !options.packVarlen {
                return try sequences.map {
                    try tokenLogProbs(model: model, promptIds: $0.promptIds, responseIds: $0.responseIds, options: options, isTraining: isTraining)
                }
            }
            let docs = try sequences.map { item -> VarlenDocument in
                guard item.promptIds.count >= 1, item.responseIds.count >= 1 else {
                    throw BasaltError.invalidRequestStructure(details: "varlen: empty prompt or response in log-prob batch")
                }
                return try VarlenDocument(tokens: item.promptIds + item.responseIds, promptCount: item.promptIds.count)
            }
            let packed = try VarlenPackingCore.pack(
                docs, options: VarlenPackingOptions(shiftForCausalLM: true, minPackedLength: isTraining ? 8 : 0)
            )
            return try extractPackedLogProbs(model: model, packed: packed, sequences: sequences, options: options, isTraining: isTraining)
        }
    }
}

extension ChunkedVarlenTrainingSupport {
    private static func locateEmbedding(
        in modules: [(path: String, name: String?, module: Module)],
        innerModules: [(String, Module)]
    ) -> (path: String, module: Embedding)? {
        for target in ["embed_tokens", "embeddings", "word_embeddings"] {
            if let hit = modules.first(where: { $0.name == target && $0.module is Embedding }),
               let emb = hit.module as? Embedding {
                return (hit.path, emb)
            }
            if let innerHit = innerModules.first(where: { $0.0.split(separator: ".").last.map(String.init) == target }),
               let emb = innerHit.1 as? Embedding {
                return (innerHit.0, emb)
            }
        }
        return nil
    }

    private static func resolveEmbedScale(
        model: Module,
        modules: [(path: String, name: String?, module: Module)],
        embeddingPath: String,
        embedding: Embedding
    ) -> Float? {
        let parentPath = embeddingPath.split(separator: ".").dropLast().joined(separator: ".")
        let parentModule = parentPath.isEmpty ? model : modules.first { $0.path == parentPath }?.module
        if let parentModule {
            for child in Mirror(reflecting: parentModule).children {
                guard let label = child.label,
                      ["embedScale", "embed_scale", "hiddenScale", "hidden_scale"].contains(label) else { continue }
                if let f = child.value as? Float, f.isFinite, f > 0 { return f }
                if let d = child.value as? Double, d.isFinite, d > 0 { return Float(d) }
            }
        }
        return modules.contains(where: { $0.name == "pre_feedforward_layernorm" }) ? Float(embedding.weight.dim(-1)).squareRoot() : nil
    }

    static func extractPackedLogProbs(
        model: any LanguageModel,
        packed: PackedVarlenBatch,
        sequences: [(promptIds: [Int], responseIds: [Int])],
        options: ChunkedTrainingOptions,
        isTraining: Bool
    ) throws -> [MLXArray] {
        let readout = try extractReadout(of: model)
        let ceConfig = ChunkedCrossEntropyConfig(chunkSize: options.chunkSize, softcap: readout.finalLogitSoftcap, zLossWeight: 0)
        let tokenArr = MLXArray(packed.tokens).reshaped(1, packed.tokens.count)
        guard let hidden = headlessHiddenStates(model: model, tokens: tokenArr, varlenBatch: packed) else {
            return try sequences.map {
                try tokenLogProbs(model: model, promptIds: $0.promptIds, responseIds: $0.responseIds, options: options, isTraining: isTraining)
            }
        }
        var responseIndices: [Int32] = []
        var responseTargets: [Int32] = []
        var lengths: [Int] = []
        for (idx, seq) in sequences.enumerated() {
            let rStart = Int(packed.cuSeqlens[idx]) + seq.promptIds.count - 1
            lengths.append(seq.responseIds.count)
            for pos in rStart ..< (rStart + seq.responseIds.count) {
                responseIndices.append(Int32(pos))
                responseTargets.append(packed.targets[pos])
            }
        }
        let hResp = hidden[0, MLXArray(responseIndices), 0...]
        let tResp = MLXArray(responseTargets)
        let allLogProbs: MLXArray
        if options.chunkedCrossEntropy {
            allLogProbs = ChunkedCrossEntropyKernel.tokenLogProbs(
                hidden: hResp, head: readout.readoutModule, targets: tResp, config: ceConfig
            )
        } else {
            let capped = applySoftcapIfNeeded(projectReadout(hidden: hResp, readout: readout).asType(.float32), softcap: readout.finalLogitSoftcap)
            allLogProbs = MLX.takeAlong(capped, tResp.reshaped([-1, 1]), axis: -1).reshaped([-1]) - MLX.logSumExp(capped, axis: -1)
        }
        var result: [MLXArray] = []
        var offset = 0
        for len in lengths {
            result.append(allLogProbs[offset ..< (offset + len)])
            offset += len
        }
        return result
    }
}

extension ChunkedVarlenTrainingSupport {
    static func headlessHiddenStates(
        model: any LanguageModel,
        tokens: MLXArray,
        varlenBatch: PackedVarlenBatch?
    ) -> MLXArray? {
        if let graph = CoDesignModelGraph(model, hints: resolveCoDesignHints(for: model)) {
            return runCoDesignHeadless(graph: graph, tokens: tokens, varlenBatch: varlenBatch)
        }
        guard varlenBatch == nil || varlenBatch?.documentCount == 1 else {
            return runNativeInnerVarlen(model: model, varlenBatch: varlenBatch)
        }
        return runNativeInner(LeJEPABackbone.headlessBackbone(of: model), tokens: tokens)
    }

    private static func runNativeInnerVarlen(model: any LanguageModel, varlenBatch: PackedVarlenBatch?) -> MLXArray? {
        guard let varlenBatch else { return nil }
        let inner = LeJEPABackbone.headlessBackbone(of: model)
        var pieces: [MLXArray] = []
        for range in varlenBatch.stateResetSpec.documentRanges {
            let docTokens = MLXArray(Array(varlenBatch.tokens[range])).reshaped(1, range.count)
            guard let hidden = runNativeInner(inner, tokens: docTokens) else { return nil }
            pieces.append(hidden)
        }
        let padCount = varlenBatch.tokens.count - varlenBatch.activeTokenCount
        if padCount > 0, let first = pieces.first {
            pieces.append(MLXArray.zeros([1, padCount, first.dim(-1)], dtype: first.dtype))
        }
        return pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 1)
    }

    private static func runNativeInner(_ inner: Module, tokens: MLXArray) -> MLXArray? {
        switch inner {
        case let m as GatedDeltaNet2ModelInner: m(tokens, cache: nil)
        case let m as RWKV7ModelInner: m(tokens, cache: nil)
        case let m as RetNetModelInner: m(tokens, cache: nil)
        case let m as FlintModelInner: m(tokens, cache: nil)
        case let m as BailingHybridModelInner: m(tokens, cache: nil)
        case let m as Mamba3ModelInner: m(tokens, cache: nil)
        case let m as AliceAIModelInner: m(tokens, cache: nil)
        case let m as HyperConnectionModelInner: m(tokens, cache: nil)
        case let m as RicursiveModelInner: m(tokens, cache: nil)
        case let m as TTTModelInner: m(tokens, cache: nil)
        case let m as TitansModelInner: m(tokens, cache: nil)
        case let m as LaCTModelInner: m(tokens, cache: nil)
        case let m as OuroInner: m(tokens, cache: nil)
        default: nil
        }
    }
}

extension ChunkedVarlenTrainingSupport {
    private static func runCoDesignHeadless(
        graph: CoDesignModelGraph,
        tokens: MLXArray,
        varlenBatch: PackedVarlenBatch?
    ) -> MLXArray {
        var hidden = graph.embedInput(tokens)
        let perLayer = graph.projectPerLayerInputs(tokens, hidden: hidden)
        let seqLen = tokens.dim(1)
        let posArray = varlenBatch.map { MLXArray($0.positionIds) }
        let fullMask = varlenBatch.map { makeBlockMask($0.blockMaskSpec, slidingWindow: nil) }
        var slidingMasks: [Int: MLXArray] = [:]
        var sharedKV: [Int: CoDesignLayerKVState] = [:]
        for idx in graph.layers.indices {
            let layer = graph.layers[idx]
            let layerMask = resolveLayerMask(
                layer: layer, seqLen: seqLen, fullMask: fullMask, varlenBatch: varlenBatch, slidingMasks: &slidingMasks
            )
            let (out, kvState) = forwardCoDesignLayer(
                layer: layer, hidden: hidden, mask: layerMask, posArray: posArray,
                sharedKV: layer.kvSourceLayerIndex.flatMap { sharedKV[$0] },
                perLayerInput: perLayer.map { $0[0..., 0..., idx, 0...] }
            )
            sharedKV[idx] = kvState
            hidden = out
        }
        return graph.norm(hidden)
    }

    private static func resolveLayerMask(
        layer: CoDesignAttentionLayer,
        seqLen: Int,
        fullMask: MLXArray?,
        varlenBatch: PackedVarlenBatch?,
        slidingMasks: inout [Int: MLXArray]
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if let varlenBatch {
            if layer.isSliding, let window = layer.slidingWindow, window > 0 {
                let cached = slidingMasks[window] ?? makeBlockMask(varlenBatch.blockMaskSpec, slidingWindow: window)
                slidingMasks[window] = cached
                return .array(cached)
            }
            if let fullMask { return .array(fullMask) }
        }
        return layer.attentionMaskMode(seqLen: seqLen, keyLen: seqLen, cache: nil)
    }

    private static func makeBlockMask(_ spec: VarlenBlockMaskSpec, slidingWindow: Int?) -> MLXArray {
        MLXArray(spec.booleanCausalMask(slidingWindow: slidingWindow)).reshaped(1, 1, spec.sequenceLength, spec.sequenceLength)
    }

    private static func forwardCoDesignLayer(
        layer: CoDesignAttentionLayer,
        hidden: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        posArray: MLXArray?,
        sharedKV: CoDesignLayerKVState?,
        perLayerInput: MLXArray?
    ) -> (MLXArray, CoDesignLayerKVState) {
        let (batch, seqLen) = (hidden.dim(0), hidden.dim(1))
        let xNorm = layer.inputNorm(hidden)
        var q = layer.q(xNorm).reshaped(batch, seqLen, layer.attentionHeads, layer.headDim)
        if let qNorm = layer.qNorm { q = qNorm(q) }
        q = applyRoPE(layer.rope, to: q.transposed(0, 2, 1, 3), posArray: posArray)
        let kvState = resolveLayerKV(layer: layer, xNorm: xNorm, posArray: posArray, sharedKV: sharedKV)
        let attended: MLXArray = switch kvState {
        case .regular(let k, let v):
            MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: layer.attentionScale, mask: mask)
        case .quantized(let qk, let qv, let gs, let bits, let mode):
            quantizedScaledDotProductAttention(
                queries: q, quantizedKeys: qk, quantizedValues: qv,
                scale: layer.attentionScale, mask: mask, groupSize: gs, bits: bits, mode: mode
            )
        }
        let attnOut = layer.o(attended.transposed(0, 2, 1, 3).reshaped(batch, seqLen, -1))
        return (layer.finishLayer(hidden: hidden, attnOut: attnOut, patchResidual: nil, perLayerInput: perLayerInput), kvState)
    }

    private static func resolveLayerKV(
        layer: CoDesignAttentionLayer,
        xNorm: MLXArray,
        posArray: MLXArray?,
        sharedKV: CoDesignLayerKVState?
    ) -> CoDesignLayerKVState {
        if let sharedKV { return sharedKV }
        let (batch, seqLen) = (xNorm.dim(0), xNorm.dim(1))
        guard let kProj = layer.k else {
            let empty = MLXArray.zeros([batch, layer.kvHeads, 0, layer.headDim], dtype: xNorm.dtype)
            return .regular(keys: empty, values: empty)
        }
        let kRaw = kProj(xNorm).reshaped(batch, seqLen, layer.kvHeads, layer.headDim)
        let rotK = applyRoPE(layer.rope, to: (layer.kNorm?(kRaw) ?? kRaw).transposed(0, 2, 1, 3), posArray: posArray)
        let rawV: MLXArray
        if layer.kEqV {
            rawV = layer.applyVNorm(kRaw).transposed(0, 2, 1, 3)
        } else if let vProj = layer.v {
            rawV = layer.applyVNorm(vProj(xNorm).reshaped(batch, seqLen, layer.kvHeads, layer.headDim)).transposed(0, 2, 1, 3)
        } else {
            rawV = rotK
        }
        return .regular(keys: rotK, values: rawV)
    }

    private static func applyRoPE(_ rope: any RoPELayer, to tensor: MLXArray, posArray: MLXArray?) -> MLXArray {
        guard let posArray, tensor.dim(0) == 1 else { return rope(tensor, offset: 0) }
        return rope(tensor.transposed(2, 1, 0, 3), offset: posArray).transposed(2, 1, 0, 3)
    }

    static func recurrentBoundaryResetLoss(
        model: any LanguageModel,
        packed: PackedVarlenBatch,
        config: ChunkedCrossEntropyConfig,
        isTraining: Bool
    ) -> MLXArray {
        var weightedSum = MLXArray(Float(0), dtype: .float32)
        var totalMask = MLXArray(Float(0), dtype: .float32)
        for range in packed.stateResetSpec.documentRanges {
            var docState: LMOutput.State? = nil
            var docTokens = Array(packed.tokens[range])
            var docTargets = Array(packed.targets[range])
            var docMask = Array(packed.lossMask[range])
            if isTraining && docTokens.count < 8 {
                let pad = 8 - docTokens.count
                docTokens.append(contentsOf: repeatElement(Int32(0), count: pad))
                docTargets.append(contentsOf: repeatElement(config.ignoreIndex, count: pad))
                docMask.append(contentsOf: repeatElement(Float(0), count: pad))
            }
            let out = model(LMInput.Text(tokens: MLXArray(docTokens).reshaped(1, docTokens.count)), cache: nil, state: docState)
            docState = out.state
            _ = docState
            let maskArr = MLXArray(docMask).reshaped(1, docMask.count)
            let docWeight = maskArr.sum()
            let docLoss = ChunkedCrossEntropyKernel.chunkedLogitLoss(
                logits: out.logits, targets: MLXArray(docTargets).reshaped(1, docTargets.count), lossMask: maskArr, config: config
            )
            weightedSum = weightedSum + docLoss * docWeight
            totalMask = totalMask + docWeight
        }
        return weightedSum / MLX.maximum(totalMask, MLXArray(Float(1)))
    }

    static func projectReadout(hidden: MLXArray, readout: HeadlessModelReadout) -> MLXArray {
        (readout.head as? any UnaryLayer)?(hidden) ?? readout.embedding.asLinear(hidden)
    }

    static func applySoftcapIfNeeded(_ logits: MLXArray, softcap: Float?) -> MLXArray {
        guard let softcap, softcap > 0 else { return logits }
        return MLX.tanh(logits / softcap) * softcap
    }
}

extension ChunkedVarlenTrainingSupport {
    private static func resolveCoDesignHints(for model: any LanguageModel) -> CoDesignModelHints? {
        if let m = model as? MLXVLM.Gemma4Unified {
            return hintsFromEncodable(m.config.textConfiguration)
        }
        if let m = model as? MLXVLM.Gemma4 {
            return hintsFromEncodable(m.config.textConfiguration)
        }
        if let m = model as? MLXVLM.Gemma3 {
            return gemma3VLMHints(m.config.textConfiguration)
        }
        if let m = model as? MLXLLM.Gemma3TextModel {
            return hintsFromEncodable(m.config)
        }
        if let encodable = reflectedConfig(of: model) {
            return hintsFromEncodable(encodable)
        }
        if let lm = model.namedModules().first(where: { $0.0 == "language_model" })?.1,
           let encodable = reflectedConfig(of: lm) {
            return hintsFromEncodable(encodable)
        }
        return nil
    }

    private static func gemma3VLMHints(_ text: MLXVLM.Gemma3TextConfiguration) -> CoDesignModelHints {
        var hints = CoDesignModelHints()
        hints.slidingWindow = text.slidingWindow
        hints.slidingPattern = text.slidingWindowPattern
        hints.queryPreAttnScalar = text.queryPreAttnScalar
        hints.finalSoftcap = text.finalLogitSoftcapping.flatMap { $0 > 0 ? $0 : nil }
        hints.numAttentionHeads = text.attentionHeads
        hints.numKeyValueHeads = text.kvHeads
        hints.rmsNormEps = text.rmsNormEps
        return hints
    }

    private static func reflectedConfig(of object: Any) -> (any Encodable)? {
        for child in Mirror(reflecting: object).children {
            guard child.label == "config" || child.label == "configuration" else { continue }
            if let encodable = child.value as? any Encodable { return encodable }
        }
        return nil
    }

    private static func encodeToData<T: Encodable>(_ value: T) -> Data? {
        try? JSONEncoder().encode(value)
    }

    private static func hintsFromEncodable(_ value: any Encodable) -> CoDesignModelHints? {
        guard let data = encodeToData(value),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        return CoDesignModelHints(configJSON: json)
    }

    package struct PreferencePairTokens {
        package let promptIds: [Int]
        package let chosenIds: [Int]
        package let rejectedIds: [Int]

        package init(promptIds: [Int], chosenIds: [Int], rejectedIds: [Int]) {
            (self.promptIds, self.chosenIds, self.rejectedIds) = (promptIds, chosenIds, rejectedIds)
        }
    }

    package static func pairLogProbs(
        model: any LanguageModel,
        pairs: [PreferencePairTokens],
        plan: ValidatedChunkedPlan?,
        isTraining: Bool,
        chunkSize: Int = 8
    ) throws -> [(chosen: MLXArray, rejected: MLXArray)] {
        guard let plan, plan.options.packVarlen else {
            return pairs.map { pair in
                (
                    prevalidatedTokenLogProbs(model: model, plan: plan, promptIds: pair.promptIds, responseIds: pair.chosenIds, isTraining: isTraining),
                    prevalidatedTokenLogProbs(model: model, plan: plan, promptIds: pair.promptIds, responseIds: pair.rejectedIds, isTraining: isTraining)
                )
            }
        }
        let step = max(1, chunkSize)
        var results: [(chosen: MLXArray, rejected: MLXArray)] = []
        results.reserveCapacity(pairs.count)
        for start in stride(from: 0, to: pairs.count, by: step) {
            let slice = pairs[start ..< min(start + step, pairs.count)]
            let sequences = slice.flatMap { [($0.promptIds, $0.chosenIds), ($0.promptIds, $0.rejectedIds)] }
            let logProbs = try packedTokenLogProbs(model: model, sequences: sequences, options: plan.options, isTraining: isTraining)
            guard logProbs.count == sequences.count else {
                throw BasaltError.inferenceError("varlen: packed log-prob count mismatch")
            }
            for idx in 0 ..< slice.count {
                results.append((chosen: logProbs[2 * idx], rejected: logProbs[2 * idx + 1]))
            }
        }
        return results
    }
}
