import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import BasaltCore

public struct PlatonicTextBank {
    public let texts: [String]
    public let embeddings: MLXArray
    public let invertedFile: InvertedFileIndex?

    public init(
        texts: [String],
        embeddings: MLXArray,
        eMeansClusters: Int? = nil,
        seed: UInt64 = 0
    ) throws(BasaltError) {
        guard !texts.isEmpty, embeddings.ndim == 2, embeddings.dim(0) == texts.count, embeddings.dim(1) > 0 else {
            throw .invalidRequestStructure(
                details: "platonic bank: expected matching non-empty texts (\(texts.count)) and 2-D embeddings \(embeddings.shape)"
            )
        }
        let f32 = embeddings.asType(.float32)
        let finiteCheck = MLX.all(MLX.isFinite(f32))
        eval(finiteCheck)
        guard finiteCheck.item(Bool.self) else {
            throw .invalidRequestStructure(details: "platonic bank: embeddings contain NaN or infinite values")
        }
        let unit = f32 / MLX.maximum(MLX.sqrt(MLX.sum(f32 * f32, axis: -1, keepDims: true)), MLXArray(Float(1e-9)))
        eval(unit)
        self.texts = texts
        self.embeddings = unit
        if let clusters = eMeansClusters, clusters >= 1, clusters < texts.count {
            do {
                self.invertedFile = try EMeans.invertedFile(unit, config: EMeansConfig(clusters: clusters, seed: seed))
            } catch {
                throw .invalidRequestStructure(details: "platonic bank: e-means index failed: \(error.localizedDescription)")
            }
        } else {
            self.invertedFile = nil
        }
    }

    public func retrieve(
        queryVectors: MLXArray,
        topK: Int,
        nprobe: Int = 4
    ) throws(BasaltError) -> [PlatonicRetrievalResult] {
        let matrix = queryVectors.ndim == 1 ? queryVectors.reshaped(1, queryVectors.dim(0)) : queryVectors
        guard matrix.ndim == 2, matrix.dim(0) > 0, matrix.dim(1) == embeddings.dim(1) else {
            throw .invalidRequestStructure(
                details: "platonic bank: query shape \(queryVectors.shape) does not match bank width \(embeddings.dim(1))"
            )
        }
        let k = min(max(1, topK), texts.count)
        let unitQueries = matrix.asType(.float32)
            / MLX.maximum(MLX.sqrt(MLX.sum(matrix.asType(.float32) * matrix.asType(.float32), axis: -1, keepDims: true)), MLXArray(Float(1e-9)))
        eval(unitQueries)
        if let index = invertedFile {
            return retrieveCoarse(unitQueries: unitQueries, index: index, k: k, nprobe: max(1, nprobe))
        }
        return retrieveExact(unitQueries: unitQueries, k: k)
    }

    private func retrieveExact(unitQueries: MLXArray, k: Int) -> [PlatonicRetrievalResult] {
        let sims = matmul(unitQueries, embeddings.T)
        eval(sims)
        let width = embeddings.dim(0)
        let flat = sims.asArray(Float.self)
        return (0 ..< unitQueries.dim(0)).map { row in
            let rowScores = flat[row * width ..< (row + 1) * width]
            let ranked = rowScores.enumerated().sorted { ($0.element, -$0.offset) > ($1.element, -$1.offset) }.prefix(k)
            let scores = ranked.map(\.element)
            let (probs, margin) = PlatonicPromptBuilder.softmaxMargins(scores: scores)
            let matches = zip(ranked, probs).map { item, prob in
                PlatonicRetrievalMatch(index: item.offset, text: texts[item.offset], score: item.element, probability: prob)
            }
            return PlatonicRetrievalResult(matches: matches, confidenceMargin: margin, usedCoarseIndex: false)
        }
    }

    private func retrieveCoarse(
        unitQueries: MLXArray,
        index: InvertedFileIndex,
        k: Int,
        nprobe: Int
    ) -> [PlatonicRetrievalResult] {
        let width = unitQueries.dim(1)
        let flat = unitQueries.asArray(Float.self)
        return (0 ..< unitQueries.dim(0)).map { row in
            let query = Array(flat[row * width ..< (row + 1) * width])
            let probed = index.search(query, k: k, nprobe: min(nprobe, index.lists.count))
            let hits = probed.count < k ? index.exact(query, k: k) : probed
            let scores = hits.map { hit -> Float in
                let base = hit.index * width
                var dot = 0.0
                for d in 0 ..< width { dot += Double(query[d]) * Double(index.vectors[base + d]) }
                return Float(dot)
            }
            let (probs, margin) = PlatonicPromptBuilder.softmaxMargins(scores: scores)
            let matches = zip(zip(hits, scores), probs).map { pair, prob in
                PlatonicRetrievalMatch(index: pair.0.index, text: texts[pair.0.index], score: pair.1, probability: prob)
            }
            return PlatonicRetrievalResult(matches: matches, confidenceMargin: margin, usedCoarseIndex: true)
        }
    }
}

public final class PlatonicLatentPrefixModule: Module {
    public static let weightsFileName = "latent_decoder.safetensors"
    public static let configFileName = "latent_decoder_config.json"

    public let config: PlatonicLatentDecoderConfig
    @ModuleInfo(key: "proj1") public var proj1: Linear
    @ModuleInfo(key: "proj2") public var proj2: Linear?

    public init(config: PlatonicLatentDecoderConfig) {
        self.config = config
        let outDim = config.prefixLength * config.hiddenDim
        if let hidden = config.projectorHiddenDim {
            _proj1.wrappedValue = Linear(config.latentDim, hidden)
            _proj2.wrappedValue = Linear(hidden, outDim)
        } else {
            _proj1.wrappedValue = Linear(config.latentDim, outDim)
        }
        super.init()
        eval(self)
    }

    public func callAsFunction(_ z: MLXArray) -> MLXArray {
        let input = (z.ndim == 1 ? z.reshaped(1, z.dim(0)) : z).asType(.float32)
        let flat = proj2.map { $0(gelu(proj1(input))) } ?? proj1(input)
        return flat.reshaped(input.dim(0), config.prefixLength, config.hiddenDim)
    }
}

extension PlatonicLatentPrefixModule {
    public func save(to directory: URL) throws(BasaltError) {
        let manager = FileManager.default
        let resolved = directory.resolvingSymlinksInPath()
        let weightsURL = resolved.appending(component: Self.weightsFileName)
        let configURL = resolved.appending(component: Self.configFileName)
        do {
            try withTaskCancellationShield {
                try manager.createDirectory(at: resolved, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
                try manager.setAttributes([.posixPermissions: 0o700], ofItemAtPath: resolved.path)
                let arrays = Dictionary(uniqueKeysWithValues: parameters().flattened())
                try MLX.save(arrays: arrays, url: weightsURL)
                try manager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: weightsURL.path)
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                try encoder.encode(config).write(to: configURL, options: .atomic)
                try manager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: configURL.path)
            }
        } catch {
            throw .inferenceError("platonic decoder: failed to save to \(resolved.path): \(error.localizedDescription)")
        }
    }

    public static func load(from directory: URL) throws(BasaltError) -> PlatonicLatentPrefixModule {
        let resolved = directory.resolvingSymlinksInPath()
        let configURL = resolved.appending(component: Self.configFileName)
        let weightsURL = resolved.appending(component: Self.weightsFileName)
        let config: PlatonicLatentDecoderConfig
        do {
            config = try JSONDecoder().decode(PlatonicLatentDecoderConfig.self, from: Data(contentsOf: configURL))
        } catch {
            throw .invalidRequestStructure(details: "platonic decoder: invalid or missing \(configFileName): \(error.localizedDescription)")
        }
        guard config.latentDim > 0, config.hiddenDim > 0, (1 ... 64).contains(config.prefixLength),
              config.projectorHiddenDim.map({ $0 > 0 }) ?? true else {
            throw .invalidRequestStructure(details: "platonic decoder: invalid dimensions in \(configFileName)")
        }
        let module = PlatonicLatentPrefixModule(config: config)
        do {
            let weights = try MLX.loadArrays(url: weightsURL, stream: .cpu)
            for (name, tensor) in weights {
                let finite = MLX.all(MLX.isFinite(tensor.asType(.float32)))
                eval(finite)
                guard finite.item(Bool.self) else {
                    throw BasaltError.invalidRequestStructure(details: "platonic decoder: weight '\(name)' contains NaN or Inf")
                }
            }
            try module.update(parameters: ModuleParameters.unflattened(weights), verify: [.noUnusedKeys, .shapeMismatch])
            eval(module)
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .invalidRequestStructure(details: "platonic decoder: failed to load \(weightsFileName): \(error.localizedDescription)")
        }
        return module
    }
}

package enum CoDesignLatentPrefixForward {
    package static func forward(
        prefixEmbeds: MLXArray,
        tokens: MLXArray,
        cache: [any KVCache]?,
        graph: CoDesignModelGraph
    ) -> MLXArray {
        var hidden = graph.embedInput(tokens)
        let prefixLen = prefixEmbeds.dim(1)
        let shouldPrepend = (cache == nil) || (cache?.first?.offset ?? 0) == 0
        if shouldPrepend {
            hidden = concatenated([prefixEmbeds.asType(hidden.dtype), hidden], axis: 1)
        }
        for idx in graph.layers.indices {
            var ctx = CoDesignStepContext()
            ctx.cache = cache.flatMap { idx < $0.count ? $0[idx] : nil }
            hidden = graph.layers[idx].causalLayerAttention(hidden: hidden, context: ctx).hiddenOut
        }
        let logits = graph.projectLogits(hidden)
        return shouldPrepend ? logits[0..., prefixLen..., 0...] : logits
    }
}

public enum PlatonicReasoner {
    public static func reasonInContext(
        _ request: PlatonicReasonRequest,
        anchors: MLXArray,
        bridge: PlatonicBridge,
        bank: PlatonicTextBank,
        context: ModelContext
    ) throws -> PlatonicReasonResponse {
        try PlatonicPromptBuilder.validate(request)
        let queries = try bridge.mapAnchorToText(anchors, normalize: true)
        let retrievals = try bank.retrieve(queryVectors: queries, topK: request.topK, nprobe: request.nprobe)
        guard let first = retrievals.first else {
            throw BasaltError.invalidRequestStructure(details: "platonic reason: empty retrieval result")
        }
        let grounded = PlatonicPromptBuilder.buildGroundedPrompt(question: request.prompt, retrieval: first)
        let answer = try generateText(
            prompt: grounded,
            maxTokens: request.maxTokens,
            temperature: request.temperature,
            context: context
        )
        return PlatonicReasonResponse(
            mode: .inContext,
            answer: answer,
            retrieval: retrievals,
            bridgeCosine: bridge.metadata.meanCosine,
            bridgeLOORecallAt1: bridge.metadata.leaveOneOutRecallAt1
        )
    }

    public static func trainLatentDecoder(
        _ request: PlatonicLatentDecoderTrainRequest,
        context: ModelContext
    ) throws -> PlatonicLatentDecoderTrainReport {
        try PlatonicPromptBuilder.validate(request)
        let graph = try ClassicPEFTCompatibility.validateCoDesignSupport(
            model: context.model, hints: nil, methodLabel: "platonic_decoder"
        )
        let examples = try loadExamples(path: request.textsPath)
        let latents = try resolveTrainingLatents(request, examples: examples, context: context)
        let tokenized = try tokenizeExamples(examples, maxSeqLen: request.maxSeqLen, context: context)
        let config = PlatonicLatentDecoderConfig(
            latentDim: latents.dim(1),
            hiddenDim: graph.hiddenDim,
            prefixLength: request.prefixLength,
            projectorHiddenDim: request.projectorHiddenDim,
            noiseSigma: request.noiseSigma
        )
        let decoder = withRandomState(MLXRandom.RandomState(seed: request.seed)) {
            PlatonicLatentPrefixModule(config: config)
        }
        let wasTraining = context.model.training
        context.model.train(true)
        defer { context.model.train(wasTraining) }
        let losses = try runDecoderOptimization(
            decoder: decoder, latents: latents, rows: tokenized, graph: graph, request: request
        )
        let outDir = URL(fileURLWithPath: (request.output as NSString).expandingTildeInPath)
        try decoder.save(to: outDir)
        return PlatonicLatentDecoderTrainReport(
            losses: losses,
            outputDirectory: outDir.path,
            prefixLength: request.prefixLength,
            latentDim: latents.dim(1),
            sampleCount: examples.count
        )
    }

    public static func reasonWithLatentDecoder(
        _ request: PlatonicReasonRequest,
        anchors: MLXArray,
        bridge: PlatonicBridge,
        context: ModelContext
    ) throws -> PlatonicReasonResponse {
        try PlatonicPromptBuilder.validate(request)
        guard let decoderPath = request.decoderPath else {
            throw BasaltError.invalidRequestStructure(details: "platonic reason: latent-decoder mode requires decoderPath")
        }
        let graph = try ClassicPEFTCompatibility.validateCoDesignSupport(
            model: context.model, hints: nil, methodLabel: "platonic_decoder"
        )
        let decoder = try PlatonicLatentPrefixModule.load(
            from: URL(fileURLWithPath: (decoderPath as NSString).expandingTildeInPath)
        )
        let mapped = try bridge.mapAnchorToText(anchors, normalize: true)
        guard mapped.dim(1) == decoder.config.latentDim else {
            throw BasaltError.invalidRequestStructure(
                details: "platonic reason: bridge textDim \(mapped.dim(1)) does not match decoder latentDim \(decoder.config.latentDim)"
            )
        }
        guard decoder.config.hiddenDim == graph.hiddenDim else {
            throw BasaltError.invalidRequestStructure(
                details: "platonic reason: decoder hiddenDim \(decoder.config.hiddenDim) does not match model hiddenDim \(graph.hiddenDim)"
            )
        }
        let prefixEmbeds = decoder(mapped[0 ..< 1])
        let answer = try decodeWithLatentPrefix(
            prefixEmbeds: prefixEmbeds,
            prompt: request.prompt,
            maxTokens: request.maxTokens,
            temperature: request.temperature,
            graph: graph,
            context: context
        )
        return PlatonicReasonResponse(
            mode: .latentDecoder,
            answer: answer,
            retrieval: [],
            bridgeCosine: bridge.metadata.meanCosine,
            bridgeLOORecallAt1: bridge.metadata.leaveOneOutRecallAt1
        )
    }
}

extension PlatonicReasoner {
    public static func loadTextBank(
        textsURL: URL,
        embeddingsURL: URL?,
        tensorKey: String? = nil,
        eMeansClusters: Int? = nil,
        context: ModelContext? = nil,
        isCausal: Bool = false
    ) throws(BasaltError) -> PlatonicTextBank {
        let resolvedTexts = textsURL.resolvingSymlinksInPath()
        let ext = textsURL.pathExtension.isEmpty ? resolvedTexts.pathExtension : textsURL.pathExtension
        let raw: String
        do {
            raw = try String(contentsOf: resolvedTexts, encoding: .utf8)
        } catch {
            throw .invalidRequestStructure(details: "platonic bank: could not read \(textsURL.path): \(error.localizedDescription)")
        }
        let texts = try PlatonicViewSearchCore.parseCorpus(raw, pathExtension: ext)
        let matrix: MLXArray
        if let embeddingsURL {
            matrix = try PlatonicBridge.loadMatrix(from: embeddingsURL, tensorKey: tensorKey)
        } else if let context {
            matrix = try PlatonicViewGenerator.encodeTexts(texts, context: context, maxSeqLen: 128, isCausal: isCausal)
        } else {
            throw .invalidRequestStructure(details: "platonic bank: provide bankEmbeddingsPath or load a model to embed the text bank")
        }
        return try PlatonicTextBank(texts: texts, embeddings: matrix, eMeansClusters: eMeansClusters)
    }

    private static func generateText(
        prompt: String,
        maxTokens: Int,
        temperature: Double,
        context: ModelContext
    ) throws -> String {
        let ids = MLXInferenceEngine.encodeChatPrompt(prompt, tokenizer: context.tokenizer, enableThinking: false)
        let stops = MLXInferenceEngine.stopTokenIds(context)
        let params = GenerateParameters(maxTokens: maxTokens, temperature: Float(temperature), seed: 42)
        var iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray(ids.map(Int32.init))),
            model: context.model,
            parameters: params
        )
        var out: [Int] = []
        while let token = iterator.next() {
            try Task.checkCancellation()
            if stops.contains(token) { break }
            out.append(token)
        }
        return context.tokenizer.decode(tokenIds: out, skipSpecialTokens: true)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func loadExamples(path: String) throws(BasaltError) -> [PlatonicDecoderExample] {
        let resolved = URL(fileURLWithPath: (path as NSString).expandingTildeInPath).resolvingSymlinksInPath()
        let raw: String
        do {
            raw = try String(contentsOf: resolved, encoding: .utf8)
        } catch {
            throw .invalidRequestStructure(details: "platonic decoder: could not read \(path): \(error.localizedDescription)")
        }
        return try PlatonicPromptBuilder.parseDecoderExamples(jsonl: raw)
    }

    private static func resolveTrainingLatents(
        _ request: PlatonicLatentDecoderTrainRequest,
        examples: [PlatonicDecoderExample],
        context: ModelContext
    ) throws -> MLXArray {
        let raw: MLXArray
        if let path = request.embeddingsPath {
            raw = try PlatonicBridge.loadMatrix(from: URL(fileURLWithPath: (path as NSString).expandingTildeInPath))
        } else {
            var attached = false
            if let adapterPath = request.jepaAdapterPath {
                let dir = URL(fileURLWithPath: (adapterPath as NSString).expandingTildeInPath).resolvingSymlinksInPath()
                let lora = try LoRAContainer.from(directory: dir)
                try LeJEPABackbone.applyLoRA(lora, to: context.model)
                attached = true
            }
            defer { if attached { MLXInferenceEngine.detachLoRA(from: context.model) } }
            raw = try PlatonicViewGenerator.encodeTexts(
                examples.map(\.text), context: context, maxSeqLen: request.maxSeqLen, isCausal: request.isCausal
            )
        }
        guard raw.dim(0) == examples.count else {
            throw BasaltError.invalidRequestStructure(
                details: "platonic decoder: embedding row count \(raw.dim(0)) does not match example count \(examples.count)"
            )
        }
        let unit = raw.asType(.float32) / MLX.maximum(MLX.sqrt(MLX.sum(raw.asType(.float32) * raw.asType(.float32), axis: -1, keepDims: true)), MLXArray(Float(1e-9)))
        eval(unit)
        return unit
    }

    private static func tokenizeExamples(
        _ examples: [PlatonicDecoderExample],
        maxSeqLen: Int,
        context: ModelContext
    ) throws(BasaltError) -> [DistillRow] {
        let eos = context.tokenizer.eosTokenId.map { [$0] } ?? []
        return try examples.map { example throws(BasaltError) -> DistillRow in
            let promptIds = MLXInferenceEngine.encodeChatPrompt(example.prompt, tokenizer: context.tokenizer, enableThinking: false)
            let compIds = context.tokenizer.encode(text: example.completion, addSpecialTokens: false) + eos
            guard !promptIds.isEmpty, !compIds.isEmpty else {
                throw .invalidRequestStructure(details: "platonic decoder: example produced empty prompt or completion tokens")
            }
            let combined = Array((promptIds + compIds).prefix(maxSeqLen))
            guard promptIds.count < combined.count else {
                throw .invalidRequestStructure(details: "platonic decoder: prompt fills maxSeqLen \(maxSeqLen), leaving no completion tokens")
            }
            return DistillRow(tokens: combined, promptCount: promptIds.count)
        }
    }
}

extension PlatonicReasoner {
    private static func runDecoderOptimization(
        decoder: PlatonicLatentPrefixModule,
        latents: MLXArray,
        rows: [DistillRow],
        graph: CoDesignModelGraph,
        request: PlatonicLatentDecoderTrainRequest
    ) throws -> [Float] {
        let optimizer = AdamW(learningRate: request.learningRate)
        let stepFn = valueAndGrad(model: decoder) { mod, arrays in
            let prefixEmbeds = mod(arrays[0])
            let logits = CoDesignLatentPrefixForward.forward(
                prefixEmbeds: prefixEmbeds, tokens: arrays[1], cache: nil, graph: graph
            ).asType(.float32)
            let loss = (crossEntropy(logits: logits, targets: arrays[2], reduction: .none) * arrays[3]).sum()
                / maximum(arrays[3].sum(), MLXArray(Float(1)))
            return [loss]
        }
        let batchSize = min(request.batchSize, rows.count)
        var losses: [Float] = []
        losses.reserveCapacity(request.iterations)
        for iter in 0 ..< request.iterations {
            try Task.checkCancellation()
            let indices = (0 ..< batchSize).map { (iter * batchSize + $0) % rows.count }
            let batchRows = indices.map { rows[$0] }
            let (inputs, targets, mask) = MLXInferenceEngine.distillBatch(batchRows)
            var zBatch = latents.take(MLXArray(indices.map(Int32.init)), axis: 0)
            if let sigma = request.noiseSigma, sigma > 0 {
                zBatch = CalibratedNoiseInjector.perturb(zBatch, sigma: sigma, key: MLXRandom.key(request.seed ^ UInt64(iter)))
            }
            let (values, grads) = stepFn(decoder, [zBatch, inputs, targets, mask])
            optimizer.update(model: decoder, gradients: grads)
            eval(decoder, optimizer, values)
            let lossVal = values[0].item(Float.self)
            guard lossVal.isFinite else {
                throw BasaltError.inferenceError("platonic decoder: non-finite loss at step \(iter)")
            }
            losses.append(lossVal)
        }
        return losses
    }

    private static func decodeWithLatentPrefix(
        prefixEmbeds: MLXArray,
        prompt: String,
        maxTokens: Int,
        temperature: Double,
        graph: CoDesignModelGraph,
        context: ModelContext
    ) throws -> String {
        let promptIds = MLXInferenceEngine.encodeChatPrompt(prompt, tokenizer: context.tokenizer, enableThinking: false)
        guard !promptIds.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "platonic reason: prompt tokenized to 0 tokens")
        }
        let stops = MLXInferenceEngine.stopTokenIds(context)
        let cache = try context.model.newCache(parameters: nil)
        try ClassicPEFTCompatibility.validateSimpleKVCaches(cache, methodLabel: "platonic_decoder")
        guard cache.count == graph.layers.count else {
            throw BasaltError.invalidRequestStructure(
                details: "platonic decoder: cache layer count \(cache.count) does not match graph \(graph.layers.count)"
            )
        }
        let prefillLogits = CoDesignLatentPrefixForward.forward(
            prefixEmbeds: prefixEmbeds,
            tokens: MLXArray(promptIds.map(Int32.init)).reshaped(1, -1),
            cache: cache,
            graph: graph
        )
        var nextToken = sampleToken(logits: prefillLogits[0, -1], temperature: temperature)
        var generated: [Int] = []
        while generated.count < maxTokens {
            try Task.checkCancellation()
            if stops.contains(nextToken) { break }
            generated.append(nextToken)
            if generated.count >= maxTokens { break }
            let stepLogits = CoDesignLatentPrefixForward.forward(
                prefixEmbeds: prefixEmbeds,
                tokens: MLXArray([Int32(nextToken)]).reshaped(1, 1),
                cache: cache,
                graph: graph
            )
            nextToken = sampleToken(logits: stepLogits[0, -1], temperature: temperature)
        }
        return context.tokenizer.decode(tokenIds: generated, skipSpecialTokens: true)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func sampleToken(logits: MLXArray, temperature: Double) -> Int {
        if temperature <= 0 {
            let idx = argMax(logits.asType(.float32), axis: -1)
            eval(idx)
            return idx.item(Int.self)
        }
        let scaled = logits.asType(.float32) / Float(temperature)
        let idx = MLXRandom.categorical(scaled)
        eval(idx)
        return idx.item(Int.self)
    }
}

extension MLXInferenceEngine {
    public func platonicReason(_ request: PlatonicReasonRequest) async throws(BasaltError) -> PlatonicReasonResponse {
        guard let container else { throw .modelNotLoaded }
        try PlatonicPromptBuilder.validate(request)
        let epoch = modelEpoch
        let bridgeURL = URL(fileURLWithPath: (request.bridgePath as NSString).expandingTildeInPath)
        let anchorURL = URL(fileURLWithPath: (request.anchorPath as NSString).expandingTildeInPath)
        let result = try await Self.labRun(container, "platonic reasoning") { context in
            let bridge = try PlatonicBridge.load(from: bridgeURL)
            let anchors = try PlatonicBridge.loadMatrix(from: anchorURL, tensorKey: request.anchorKey, allow1D: true)
            switch request.mode {
            case .inContext:
                let bankURL = URL(fileURLWithPath: ((request.bankPath ?? "") as NSString).expandingTildeInPath)
                let embURL = request.bankEmbeddingsPath.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
                let bank = try PlatonicReasoner.loadTextBank(
                    textsURL: bankURL, embeddingsURL: embURL, eMeansClusters: request.eMeansClusters, context: context
                )
                return try PlatonicReasoner.reasonInContext(
                    request, anchors: anchors, bridge: bridge, bank: bank, context: context
                )
            case .latentDecoder:
                return try PlatonicReasoner.reasonWithLatentDecoder(
                    request, anchors: anchors, bridge: bridge, context: context
                )
            }
        }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("the model changed during platonic reasoning")
        }
        return result
    }

    public func trainPlatonicLatentDecoder(
        _ request: PlatonicLatentDecoderTrainRequest
    ) async throws(BasaltError) -> PlatonicLatentDecoderTrainReport {
        guard let container else { throw .modelNotLoaded }
        try PlatonicPromptBuilder.validate(request)
        let epoch = modelEpoch
        let report = try await Self.labRun(container, "platonic decoder training") { context in
            try PlatonicReasoner.trainLatentDecoder(request, context: context)
        }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("the model changed during platonic decoder training")
        }
        return report
    }
}
