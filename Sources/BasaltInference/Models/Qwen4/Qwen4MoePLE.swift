import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package protocol Qwen4PLEHost: AnyObject {
    var pleConfiguration: Qwen4ExpConfiguration { get }
    func attachNGramRowStore(_ store: NGramRowStore?, layerIdx: Int?)
}

protocol Qwen4SlotCache: AnyObject {
    subscript(index: Int) -> MLXArray? { get set }
}

extension ArraysCache: Qwen4SlotCache {}
extension Qwen4GDNCache: Qwen4SlotCache {}

package final class Qwen4MoePLEEmbedding: Module {
    @ModuleInfo(key: "ngram_embedding") var ngramEmbedding: [Embedding]

    let ngramSize: Int
    let contextLen: Int
    let headsPerNGram: Int
    let totalHeads: Int
    let headDim: Int
    let pleEmbedDim: Int
    let eosTokenId: Int64
    let headVocabSizes: [Int]
    let headOffsets: [Int]
    let layerMultipliers: [Int64]
    private var rowStore: NGramRowStore?

    package init(_ config: Qwen4ExpConfiguration, pleLayerIndex: Int) {
        self.ngramSize = config.pleNGramSize
        self.contextLen = max(1, config.pleNGramSize - 1)
        self.headsPerNGram = config.headsPerNGram
        let heads = Qwen4PLEHashCore.totalHeads(ngramSize: config.pleNGramSize, headsPerNGram: config.headsPerNGram)
        self.totalHeads = heads
        self.pleEmbedDim = config.pleEmbeddingDim
        self.headDim = config.pleEmbeddingDim / max(1, heads)
        self.eosTokenId = Int64(config.base.eosTokenId ?? 0)
        let vocabBase = config.ngramVocabSizeBase ?? max(1, config.pleVocabSize)
        let sizes = Qwen4PLEHashCore.headVocabSizes(
            ngramVocabSizeBase: vocabBase,
            totalHeads: heads,
            pleLayerIndex: pleLayerIndex
        )
        self.headVocabSizes = sizes
        self.headOffsets = Qwen4PLEHashCore.headOffsets(headVocabSizes: sizes)
        self.layerMultipliers = Qwen4PLEHashCore.layerMultipliers(
            vocabSize: config.base.vocabSize,
            ngramSize: config.pleNGramSize,
            pleLayerIndex: pleLayerIndex,
            seed: config.seed
        )
        self._ngramEmbedding.wrappedValue = sizes.map { size in
            Embedding(embeddingCount: size, dimensions: config.pleEmbeddingDim / max(1, heads))
        }
        super.init()
    }

    package var hasAttachedRowStore: Bool { rowStore != nil }

    package func attachRowStore(_ store: NGramRowStore?) {
        self.rowStore = store
    }

    package func shrinkToPlaceholder(dtype: DType) {
        let stub = MLXArray.zeros([1], dtype: dtype)
        let replacements: [Embedding] = ngramEmbedding.map { _ in
            let plain = Embedding(weight: stub)
            plain.freeze()
            return plain
        }
        update(modules: ModuleChildren(values: ["ngram_embedding": .array(replacements.map { .value($0) })]))
    }

    package func localHeadIndices(tokenIds: MLXArray, cache: KVCache?) -> MLXArray {
        let normalized = tokenIds.ndim == 1 ? tokenIds.reshaped(1, -1) : tokenIds
        let ids64 = normalized.asType(.int64)
        let batch = ids64.dim(0)
        let engramCache = Self.engramArraysCache(cache)
        let eosScalar = MLXArray(eosTokenId)
        let previousContext: MLXArray
        if let cached = engramCache?[3] {
            previousContext = MLX.bitwiseXOr(cached.asType(.int64), eosScalar)
        } else {
            previousContext = MLXArray.full([batch, contextLen], values: eosScalar, dtype: .int64)
        }
        let history = concatenated([previousContext, ids64], axis: 1)
        if let engramCache {
            let nextLast = contiguous(history[0..., (history.dim(1) - contextLen)...])
            engramCache[3] = MLX.bitwiseXOr(nextLast, eosScalar)
        }
        let shifted = Self.shiftRightIgnoreEOS(
            history: history,
            current: ids64,
            contextLen: contextLen,
            ngramSize: ngramSize,
            eosScalar: eosScalar
        )
        return hashShiftedTokens(shifted)
    }

    package func callAsFunction(tokenIds: MLXArray, cache: KVCache?) -> MLXArray {
        let localRows = localHeadIndices(tokenIds: tokenIds, cache: cache)
        if let rowStore {
            let offsets = MLXArray(headOffsets.map(Int64.init)).reshaped(1, 1, totalHeads)
            let globalRows = localRows + offsets
            do {
                let gathered = try rowStore.lookup(globalRows)
                return gathered.reshaped(localRows.dim(0), localRows.dim(1), pleEmbedDim)
            } catch {
                if ngramEmbedding.first?.weight.ndim != 2 {
                    preconditionFailure("Qwen4MoePLEEmbedding: SSD rowStore lookup failed with placeholder table: \(error)")
                }
                BasaltLogger(module: "Qwen4MoePLE").warn("Falling back to resident table after rowStore error: \(error)")
            }
        }
        var pieces: [MLXArray] = []
        pieces.reserveCapacity(totalHeads)
        for h in 0 ..< totalHeads {
            let idx = localRows[0..., 0..., h].asType(.int32)
            pieces.append(ngramEmbedding[h](idx))
        }
        return pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: -1)
    }

    private func hashShiftedTokens(_ shifted: [MLXArray]) -> MLXArray {
        var blocks: [MLXArray] = []
        blocks.reserveCapacity(max(1, ngramSize - 1))
        for ngram in 2 ... ngramSize {
            let startHead = (ngram - 2) * headsPerNGram
            let endHead = startHead + headsPerNGram
            var mixed = shifted[0] * MLXArray(layerMultipliers[0])
            for pos in 1 ..< ngram {
                mixed = MLX.bitwiseXOr(mixed, shifted[pos] * MLXArray(layerMultipliers[pos]))
            }
            let sizes = MLXArray(headVocabSizes[startHead ..< endHead].map(Int64.init))
                .reshaped(1, 1, headsPerNGram)
            let rem = MLX.remainder(mixed.expandedDimensions(axis: -1), sizes)
            let nonNeg = MLX.remainder(rem + sizes, sizes)
            blocks.append(nonNeg)
        }
        return blocks.count == 1 ? blocks[0] : concatenated(blocks, axis: -1)
    }

    private static func shiftRightIgnoreEOS(
        history: MLXArray,
        current: MLXArray,
        contextLen: Int,
        ngramSize: Int,
        eosScalar: MLXArray
    ) -> [MLXArray] {
        let batch = current.dim(0)
        let seqLen = current.dim(1)
        var shifted: [MLXArray] = []
        shifted.reserveCapacity(ngramSize)
        shifted.append(current)
        var alive = MLXArray.ones([batch, seqLen], dtype: .bool)
        for shift in 1 ..< ngramSize {
            let start = contextLen - shift
            let prev = history[0..., start ..< (start + seqLen)]
            alive = alive & (prev .!= eosScalar)
            shifted.append(MLX.where(alive, prev, eosScalar))
        }
        return shifted
    }

    fileprivate static func engramArraysCache(_ cache: KVCache?) -> (any Qwen4SlotCache)? {
        guard !(cache is MambaCache) else { return nil }
        return cache as? any Qwen4SlotCache
    }
}

package final class Qwen4MoePLEBlock: Module {
    @ModuleInfo(key: "ple_embedding") var pleEmbedding: Qwen4MoePLEEmbedding
    @ModuleInfo(key: "key_proj") var keyProj: Linear
    @ModuleInfo(key: "value_proj") var valueProj: Linear
    @ModuleInfo(key: "norm_key") var normKey: Qwen4RMSNorm
    @ModuleInfo(key: "norm_query") var normQuery: Qwen4RMSNorm
    @ModuleInfo(key: "norm_conv") var normConv: Qwen4RMSNorm
    @ModuleInfo(key: "conv1d") var conv1d: Conv1d

    let hiddenSize: Int
    let hcCount: Int
    let shortConvStateLen: Int

    package init(_ config: Qwen4ExpConfiguration, pleLayerIndex: Int) {
        let hidden = config.base.hiddenSize
        let hcHidden = config.base.hcCount * hidden
        let convKernel = config.pleConvKernelSize
        let dilation = config.pleNGramSize
        self.hiddenSize = hidden
        self.hcCount = config.base.hcCount
        self.shortConvStateLen = max(0, (convKernel - 1) * dilation)
        self._pleEmbedding.wrappedValue = Qwen4MoePLEEmbedding(config, pleLayerIndex: pleLayerIndex)
        self._keyProj.wrappedValue = Linear(config.pleEmbeddingDim, hcHidden, bias: false)
        self._valueProj.wrappedValue = Linear(config.pleEmbeddingDim, hidden, bias: false)
        self._normKey.wrappedValue = Qwen4RMSNorm(dimensions: hcHidden, groupSize: hidden, eps: config.base.rmsNormEps)
        self._normQuery.wrappedValue = Qwen4RMSNorm(dimensions: hcHidden, groupSize: hidden, eps: config.base.rmsNormEps)
        self._normConv.wrappedValue = Qwen4RMSNorm(dimensions: hcHidden, groupSize: hidden, eps: config.base.rmsNormEps)
        self._conv1d.wrappedValue = Conv1d(
            inputChannels: hcHidden,
            outputChannels: hcHidden,
            kernelSize: convKernel,
            stride: 1,
            padding: 0,
            dilation: dilation,
            groups: hcHidden,
            bias: false
        )
        super.init()
    }

    package var hasAttachedRowStore: Bool { pleEmbedding.hasAttachedRowStore }

    package func attachRowStore(_ store: NGramRowStore?) {
        pleEmbedding.attachRowStore(store)
    }

    package func callAsFunction(
        _ hyperStates: MLXArray,
        tokenIds: MLXArray,
        cache: KVCache?
    ) -> MLXArray {
        let batch = hyperStates.dim(0)
        let seqLen = hyperStates.dim(1)
        let dtype = hyperStates.dtype
        var embeddings = pleEmbedding(tokenIds: tokenIds, cache: cache)
        if embeddings.dtype != dtype {
            embeddings = embeddings.asType(dtype)
        }
        let key = normKey(keyProj(embeddings)).reshaped(batch, seqLen, hcCount, hiddenSize)
        let value = valueProj(embeddings)
        let query = normQuery(hyperStates).reshaped(batch, seqLen, hcCount, hiddenSize)
        let gated: MLXArray
        if let fusedGate = Qwen4FusedOps.pleGateGPU(key: key, query: query, value: value, hcCount: hcCount, hiddenSize: hiddenSize) {
            gated = fusedGate
        } else {
            let invSqrtH = Float(1.0 / Double(hiddenSize).squareRoot())
            let gate = (key.asType(.float32) * query.asType(.float32)).sum(axis: -1, keepDims: true) * invSqrtH
            let signedGate = sqrt(maximum(abs(gate), Float(1e-6))) * sign(gate)
            gated = (sigmoid(signedGate) * value.asType(.float32).expandedDimensions(axis: -2))
                .asType(dtype)
                .reshaped(batch, seqLen, hcCount * hiddenSize)
        }
        let convIn = normConv(gated)
        let convOut = applyDilatedShortConv(convIn, cache: cache)
        return Qwen4FusedOps.addSiluGPU(gated, convOut) ?? (gated + silu(convOut))
    }

    private func applyDilatedShortConv(_ x: MLXArray, cache: KVCache?) -> MLXArray {
        guard shortConvStateLen > 0 else { return conv1d(x) }
        let batch = x.dim(0)
        let hcHidden = x.dim(2)
        let engramCache = Qwen4MoePLEEmbedding.engramArraysCache(cache)
        if !training, x.dim(1) == 1, conv1d.bias == nil, conv1d.groups == hcHidden,
           conv1d.padding == 0, conv1d.stride == 1, conv1d.dilation >= 1,
           (conv1d.weight.dim(1) - 1) * conv1d.dilation == shortConvStateLen,
           let step = Qwen4FusedOps.depthwiseConv1dStepGPU(
               prior: engramCache?[2], stepInput: x, weight: conv1d.weight,
               kernelSize: conv1d.weight.dim(1), dilation: conv1d.dilation, applySilu: false
           ) {
            if let engramCache { engramCache[2] = step.nextState }
            return step.out
        }
        let prior = engramCache?[2] ?? MLXArray.zeros([batch, shortConvStateLen, hcHidden], dtype: x.dtype)
        let full = concatenated([prior, x], axis: 1)
        if let engramCache {
            engramCache[2] = contiguous(full[0..., (full.dim(1) - shortConvStateLen)..., 0...])
        }
        return conv1d(full)
    }
}

extension NGramRowStore {
    static let plePlaceholderFilename = "model-ple-placeholders.safetensors"

    struct DiskPLESetup {
        let stores: [NGramRowStore]
        let placeholders: [String: MLXArray]
        func closeAll() { for store in stores { store.close() } }
    }

    static func loadDiskPLEContainer(from directory: URL, tokenizerLoader: any TokenizerLoader) async throws -> ModelContainer? {
        await MLXInferenceEngine.registerAliases()
        let configuration = try Data(contentsOf: directory.appending(component: "config.json"))
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configuration)
        var failure: (any Error)?
        for family in ExpertStreamingLoader.families where await family.types.contains(base.modelType) {
            do {
                let model = try await family.types.createModel(configuration: configuration, modelType: base.modelType)
                guard let prepared = try prepareDiskPLEView(for: model, in: directory) else { return nil }
                defer { try? FileManager.default.removeItem(at: prepared.view) }
                do {
                    try InjectedBiasLoader.installIfPresent(in: directory, model: model)
                    let registry = ModelTypeRegistry<any LanguageModel>(creators: [base.modelType: { _ in model }])
                    return try await family.factory(registry).loadContainer(from: prepared.view, using: tokenizerLoader)
                } catch {
                    prepared.setup.closeAll()
                    throw error
                }
            } catch {
                failure = error
            }
        }
        if let failure { throw failure }
        return nil
    }

    static func prepareDiskPLEView(
        for model: any LanguageModel,
        in directory: URL,
        maxCacheBytes: ByteCount = ModelFitAnalyzer.defaultNGramRowCacheBytes,
        bypassOSPageCache: Bool = true
    ) throws -> (view: URL, setup: DiskPLESetup)? {
        guard model is any Qwen4PLEHost else { return nil }
        let urls = try ExpertStreamingLoader.shardURLs(in: directory)
        let shards = try urls.map { try SafetensorsShard(url: $0) }
        let dropped = droppedResidentKeys(in: shards)
        guard !dropped.isEmpty,
              let setup = try prepareDiskPLE(
                  for: model, shards: shards, maxCacheBytes: maxCacheBytes, bypassOSPageCache: bypassOSPageCache
              ) else { return nil }
        do {
            let plan = ExpertPlan(placeholders: [:], dropped: dropped)
            let view = try ExpertStreamingLoader.residentView(
                of: directory, shards: shards, plan: plan, extraPlaceholders: setup.placeholders
            )
            return (view, setup)
        } catch {
            setup.closeAll()
            throw error
        }
    }

    static func prepareDiskPLE(
        for model: any LanguageModel,
        shards: [SafetensorsShard],
        maxCacheBytes: ByteCount = ModelFitAnalyzer.defaultNGramRowCacheBytes,
        bypassOSPageCache: Bool = true
    ) throws -> DiskPLESetup? {
        guard let pleHost = model as? any Qwen4PLEHost, !droppedResidentKeys(in: shards).isEmpty else { return nil }
        let config = pleHost.pleConfiguration
        let layerIndices: [Int] = switch config.pleMode {
        case .engramMultiHead: config.engramPLELayerIndices
        case .legacySharded: [config.pleLayerIdx]
        case .none: []
        }
        guard !layerIndices.isEmpty else { return nil }
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        let shardURLs = shards.map(\.url)
        var stores: [NGramRowStore] = []
        var placeholders: [String: MLXArray] = [:]
        do {
            for layerIdx in layerIndices {
                let prefix = findPLEPrefix(in: shards, layerIdx: layerIdx)
                if prefix == nil && layerIndices.count > 1 {
                    throw BasaltError.inferenceError("ngram row store: missing shards for PLE layer \(layerIdx)")
                }
                let store = try NGramRowStore(
                    shards: shardURLs,
                    config: NGramRowStoreConfig(
                        tablePrefix: prefix, maxCacheBytes: maxCacheBytes,
                        layerID: layerIdx, bypassOSPageCache: bypassOSPageCache
                    )
                )
                stores.append(store)
                pleHost.attachNGramRowStore(store, layerIdx: layerIdx)
                collectPLEPlaceholders(layerIdx: layerIdx, dtype: store.index.outputDType, named: named, into: &placeholders)
            }
        } catch {
            for store in stores { store.close() }
            throw error
        }
        return DiskPLESetup(stores: stores, placeholders: placeholders)
    }

    private static func collectPLEPlaceholders(
        layerIdx: Int, dtype: DType, named: [String: Module], into placeholders: inout [String: MLXArray]
    ) {
        let stub = MLXArray.zeros([1], dtype: dtype)
        for path in ["model.layers.\(layerIdx).ple", "model.language_model.layers.\(layerIdx).ple"] {
            if let engram = named[path] as? Qwen4MoePLEBlock {
                engram.pleEmbedding.shrinkToPlaceholder(dtype: dtype)
                for h in 0 ..< engram.pleEmbedding.ngramEmbedding.count {
                    placeholders["\(path).ple_embedding.ngram_embedding.\(h).weight"] = stub
                }
            } else if let legacy = named[path] as? Qwen4ExpPLEBlock {
                for (s, emb) in legacy.pleEmbedding.ngramEmbedding.shards.enumerated() {
                    emb.update(parameters: ModuleParameters.unflattened([("weight", stub)]))
                    emb.freeze()
                    placeholders["\(path).ple_embedding.ngram_embedding.shards.\(s).weight"] = stub
                }
            }
        }
    }

    private static func findPLEPrefix(in shards: [SafetensorsShard], layerIdx: Int) -> String? {
        let needle = "layers.\(layerIdx).ple.ple_embedding.ngram_embedding."
        for shard in shards {
            for key in shard.entries.keys.sorted() where key.hasSuffix(".weight") && ModelFitAnalyzer.isSSDResidentPLEKey(key) {
                let matchRange: Range<String.Index>? = key.range(of: "." + needle)
                    ?? (key.hasPrefix(needle) ? key.startIndex ..< key.index(key.startIndex, offsetBy: needle.count) : nil)
                if let range = matchRange {
                    let base = String(key[..<range.upperBound].dropLast())
                    return key.contains(".ngram_embedding.shards.") ? base + ".shards" : base
                }
            }
        }
        return nil
    }
}
