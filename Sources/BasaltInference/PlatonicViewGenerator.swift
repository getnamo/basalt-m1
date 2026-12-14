import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

public enum PlatonicViewGenerator {
    public typealias TextGenerator = @Sendable (String, PlatonicViewStrategy, ModelContext, UInt64) throws -> String

    struct EvaluationContext {
        let context: ModelContext
        let texts: [String]
        let maxSeqLen: Int
        let isCausal: Bool
        let sliceCount: Int
        let seed: UInt64
        let probeAnchors: MLXArray?
        let probeTexts: [String]?
        let weights: PlatonicViewSearchWeights
        let generator: TextGenerator
    }

    static func search(
        _ request: PlatonicViewSearchRequest,
        context: ModelContext,
        textGenerator: TextGenerator? = nil
    ) throws -> (report: PlatonicViewSearchReport, dataset: GoodViewDataset) {
        try PlatonicViewSearchCore.validate(request)
        try ensureAttentionEncoderSupported(context.model)
        let corpus = try loadCorpus(from: request.corpusPath, limit: request.maxCorpusScenes)
        let validationTexts = Array(corpus.prefix(min(request.validationScenes, corpus.count)))
        let (probeAnchors, probeTexts) = try loadProbePairs(request)
        let recipes = PlatonicViewRecipe.defaultRecipes(
            from: request.strategies,
            samplesPerStrategy: request.samplesPerStrategy,
            includeOriginal: request.includeOriginal
        )
        let env = EvaluationContext(
            context: context,
            texts: validationTexts,
            maxSeqLen: request.maxSeqLen,
            isCausal: request.isCausal,
            sliceCount: request.sliceCount,
            seed: request.seed,
            probeAnchors: probeAnchors,
            probeTexts: probeTexts,
            weights: request.weights,
            generator: textGenerator ?? defaultGenerateView
        )
        var cache: [String: String] = [:]
        var candidates: [PlatonicViewCandidateScore] = []
        for recipe in recipes {
            try Task.checkCancellation()
            try recipe.validate(prefix: "pvs")
            candidates.append(try evaluateRecipe(recipe, env: env, cache: &cache))
        }
        guard let winnerScore = PlatonicViewSearchCore.selectWinner(candidates),
              let winnerRecipe = recipes.first(where: { $0.id == winnerScore.recipeId }) else {
            throw BasaltError.invalidRequestStructure(details: "pvs: no valid candidate view strategy succeeded")
        }
        let fullEnv = EvaluationContext(
            context: context, texts: corpus, maxSeqLen: request.maxSeqLen, isCausal: request.isCausal,
            sliceCount: request.sliceCount, seed: request.seed, probeAnchors: nil, probeTexts: nil,
            weights: request.weights, generator: env.generator
        )
        let scenes = try buildScenes(recipe: winnerRecipe, env: fullEnv, cache: &cache)
        let dataset = try GoodViewDataset(scenes: scenes.map { GoodViewScene(views: $0) })
        if let outputPath = request.outputPath {
            try writeJSONL(scenes: scenes, to: outputPath)
        }
        let report = PlatonicViewSearchReport(
            winningRecipeId: winnerRecipe.id,
            winningStrategyIds: winnerRecipe.strategies.map(\.id),
            sceneCount: scenes.count,
            viewsPerScene: winnerRecipe.viewsPerScene,
            outputPath: request.outputPath,
            candidates: candidates
        )
        return (report, dataset)
    }

    public static func encodeTexts(
        _ texts: [String],
        context: ModelContext,
        maxSeqLen: Int = 128,
        isCausal: Bool = false
    ) throws(BasaltError) -> MLXArray {
        guard !texts.isEmpty else {
            throw .invalidRequestStructure(details: "platonic: cannot encode empty text list")
        }
        let tokenized = try texts.map { text throws(BasaltError) -> [Int] in
            let ids = Array(context.tokenizer.encode(text: text, addSpecialTokens: true).prefix(maxSeqLen))
            guard !ids.isEmpty else {
                throw .invalidRequestStructure(details: "platonic: text tokenized to 0 tokens")
            }
            return ids
        }
        let width = max(1, tokenized.map(\.count).max() ?? 1)
        var flatIds: [Int32] = []
        var flatMask: [Int32] = []
        flatIds.reserveCapacity(tokenized.count * width)
        flatMask.reserveCapacity(tokenized.count * width)
        for ids in tokenized {
            let pad = width - ids.count
            flatIds.append(contentsOf: ids.map(Int32.init))
            flatMask.append(contentsOf: repeatElement(Int32(1), count: ids.count))
            if pad > 0 {
                flatIds.append(contentsOf: repeatElement(Int32(0), count: pad))
                flatMask.append(contentsOf: repeatElement(Int32(0), count: pad))
            }
        }
        let idsArray = MLXArray(flatIds).reshaped(tokenized.count, width)
        let maskArray = MLXArray(flatMask).reshaped(tokenized.count, width)
        let output = LeJEPABackbone.encode(
            model: context.model,
            inputIds: idsArray,
            attentionMask: maskArray,
            isCausal: isCausal,
            activations: .float32
        )
        guard output.hiddenStates != nil || output.pooledOutput != nil else {
            throw .invalidRequestStructure(details: "platonic: this architecture has no attention-only encoder path")
        }
        let pooled = LeJEPABackbone.pool(output, mask: maskArray, strategy: .mean)
        eval(pooled)
        return pooled
    }
}

extension PlatonicViewGenerator {
    static func defaultGenerateView(
        text: String,
        strategy: PlatonicViewStrategy,
        context: ModelContext,
        seed: UInt64
    ) throws -> String {
        try Task.checkCancellation()
        let prompt = strategy.renderPrompt(for: text)
        let ids = MLXInferenceEngine.encodeChatPrompt(prompt, tokenizer: context.tokenizer, enableThinking: false)
        let stops = MLXInferenceEngine.stopTokenIds(context)
        let params = GenerateParameters(maxTokens: strategy.maxTokens, temperature: Float(strategy.temperature), seed: seed)
        let generated = try withRandomState(MLXRandom.RandomState(seed: seed)) {
            var iterator = try TokenIterator(
                input: LMInput(tokens: MLXArray(ids.map(Int32.init))),
                model: context.model,
                parameters: params
            )
            var out: [Int] = []
            while let token = iterator.next() {
                if stops.contains(token) { break }
                out.append(token)
            }
            return out
        }
        return context.tokenizer.decode(tokenIds: generated, skipSpecialTokens: true)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func ensureAttentionEncoderSupported(_ model: any LanguageModel) throws(BasaltError) {
        let probe = LeJEPABackbone.encode(
            model: model,
            inputIds: MLXArray([Int32(0)]).reshaped(1, 1),
            attentionMask: MLXArray([Int32(1)]).reshaped(1, 1),
            isCausal: false
        )
        guard probe.hiddenStates != nil || probe.pooledOutput != nil else {
            throw .invalidRequestStructure(details: "platonic: this architecture has no attention-only encoder path")
        }
    }

    private static func loadCorpus(from path: String, limit: Int) throws(BasaltError) -> [String] {
        let rawURL = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        let resolved = rawURL.resolvingSymlinksInPath()
        let ext = rawURL.pathExtension.isEmpty ? resolved.pathExtension : rawURL.pathExtension
        let raw: String
        do {
            raw = try String(contentsOf: resolved, encoding: .utf8)
        } catch {
            throw .invalidRequestStructure(details: "pvs: could not read corpus at \(path): \(error.localizedDescription)")
        }
        let parsed = try PlatonicViewSearchCore.parseCorpus(raw, pathExtension: ext)
        return Array(parsed.prefix(limit))
    }

    private static func loadProbePairs(_ request: PlatonicViewSearchRequest) throws(BasaltError) -> (MLXArray?, [String]?) {
        guard let anchorsPath = request.probeAnchorsPath, let textsPath = request.probeTextsPath else {
            return (nil, nil)
        }
        let anchorsURL = URL(fileURLWithPath: (anchorsPath as NSString).expandingTildeInPath)
        let anchors = try PlatonicBridge.loadMatrix(from: anchorsURL)
        let rawTextsURL = URL(fileURLWithPath: (textsPath as NSString).expandingTildeInPath)
        let textsURL = rawTextsURL.resolvingSymlinksInPath()
        let ext = rawTextsURL.pathExtension.isEmpty ? textsURL.pathExtension : rawTextsURL.pathExtension
        let raw: String
        do {
            raw = try String(contentsOf: textsURL, encoding: .utf8)
        } catch {
            throw .invalidRequestStructure(details: "pvs: could not read probe texts at \(textsPath): \(error.localizedDescription)")
        }
        let texts = try PlatonicViewSearchCore.parseCorpus(raw, pathExtension: ext)
        guard texts.count == anchors.dim(0), texts.count >= 2 else {
            throw .invalidRequestStructure(
                details: "pvs: probe pairs require equal counts >= 2, got \(anchors.dim(0)) anchors and \(texts.count) texts"
            )
        }
        return (anchors, texts)
    }

    private static func writeJSONL(scenes: [[String]], to path: String) throws(BasaltError) {
        let jsonl = try PlatonicViewSearchCore.encodeGoodViewJSONL(scenes)
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath).resolvingSymlinksInPath()
        let parent = url.deletingLastPathComponent()
        do {
            try withTaskCancellationShield {
                if !parent.path.isEmpty {
                    try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
                }
                try Data(jsonl.utf8).write(to: url, options: .atomic)
                try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
            }
        } catch {
            throw .inferenceError("pvs: failed to write views JSONL to \(url.path): \(error.localizedDescription)")
        }
    }
}

extension PlatonicViewGenerator {
    private static func evaluateRecipe(
        _ recipe: PlatonicViewRecipe,
        env: EvaluationContext,
        cache: inout [String: String]
    ) throws -> PlatonicViewCandidateScore {
        let scenes = try buildScenes(recipe: recipe, env: env, cache: &cache)
        let flatViews = scenes.flatMap { $0 }
        let expectedRows = env.texts.count * recipe.viewsPerScene
        guard flatViews.count == expectedRows,
              scenes.allSatisfy({ $0.count == recipe.viewsPerScene && $0.allSatisfy { !$0.isEmpty } }) else {
            let collapsed = PlatonicViewProxyMetrics(
                sceneCount: env.texts.count, dimensions: 1, invarianceLoss: .infinity,
                sigRegLoss: .infinity, effectiveRank: 0, eppsPulley: .infinity
            )
            return PlatonicViewSearchCore.scoreCandidate(recipe: recipe, metrics: collapsed, weights: env.weights)
        }
        let pooled = try encodeTexts(flatViews, context: env.context, maxSeqLen: env.maxSeqLen, isCausal: env.isCausal)
        let unit = pooled / MLX.maximum(MLX.sqrt(MLX.sum(pooled * pooled, axis: -1, keepDims: true)), MLXArray(Float(1e-9)))
        let invTensor = LeJEPALoss.invarianceLoss(unit, viewsPerScene: recipe.viewsPerScene)
        let sigTensor = LeJEPALoss(sliceCount: env.sliceCount, viewsPerScene: recipe.viewsPerScene)
            .sigRegLoss(LeJEPALoss.servedSpace(unit), seed: env.seed)
        eval(invTensor, sigTensor)
        let isotropy: EmbeddingIsotropy
        do {
            isotropy = try EmbeddingIsotropy.measure(unit, sliceCount: env.sliceCount, seed: env.seed)
        } catch {
            let collapsed = PlatonicViewProxyMetrics(
                sceneCount: env.texts.count, dimensions: unit.dim(1), invarianceLoss: Double(invTensor.item(Float.self)),
                sigRegLoss: Double(sigTensor.item(Float.self)), effectiveRank: 1.0, eppsPulley: .infinity
            )
            return PlatonicViewSearchCore.scoreCandidate(recipe: recipe, metrics: collapsed, weights: env.weights)
        }
        let collapsedGenerated = env.texts.count > 1 && generatedViewsCollapsed(scenes: scenes, includeOriginal: recipe.includeOriginal)
        var metrics = PlatonicViewProxyMetrics(
            sceneCount: env.texts.count,
            dimensions: unit.dim(1),
            invarianceLoss: Double(invTensor.item(Float.self)),
            sigRegLoss: Double(sigTensor.item(Float.self)),
            effectiveRank: collapsedGenerated ? 1.0 : isotropy.effectiveRank,
            eppsPulley: collapsedGenerated ? .infinity : isotropy.eppsPulley
        )
        if let probeAnchors = env.probeAnchors, let probeTexts = env.probeTexts {
            let probeResult = try evaluateProbeAlignment(anchors: probeAnchors, texts: probeTexts, strategies: recipe.strategies, env: env, cache: &cache)
            metrics.probeMeanCosine = probeResult.cosine
            metrics.probeRecallAt1 = probeResult.recallAt1
        }
        return PlatonicViewSearchCore.scoreCandidate(recipe: recipe, metrics: metrics, weights: env.weights)
    }

    private static func generatedViewsCollapsed(scenes: [[String]], includeOriginal: Bool) -> Bool {
        let drop = includeOriginal ? 1 : 0
        let generated = scenes.flatMap { $0.dropFirst(drop) }
        return Set(generated).count <= 1
    }

    private static func evaluateProbeAlignment(
        anchors: MLXArray,
        texts: [String],
        strategies: [PlatonicViewStrategy],
        env: EvaluationContext,
        cache: inout [String: String]
    ) throws -> (cosine: Double, recallAt1: Double) {
        var summed: MLXArray?
        for strategy in strategies {
            var views: [String] = []
            views.reserveCapacity(texts.count)
            for (idx, text) in texts.enumerated() {
                let view = try cachedView(
                    text: text, strategy: strategy, sampleIndex: 0,
                    seed: env.seed ^ UInt64(0x9E37_79B9 &+ idx), env: env, cache: &cache
                )
                views.append(view.isEmpty ? text : view)
            }
            let emb = try encodeTexts(views, context: env.context, maxSeqLen: env.maxSeqLen, isCausal: env.isCausal)
            summed = summed.map { $0 + emb } ?? emb
        }
        guard let combined = summed else { return (0.0, 0.0) }
        let averaged = combined / Float(max(1, strategies.count))
        eval(averaged)
        do {
            let bridge = try PlatonicBridge.fit(anchors: anchors, texts: averaged)
            return (Double(bridge.metadata.leaveOneOutMeanCosine), Double(bridge.metadata.leaveOneOutRecallAt1))
        } catch {
            return (0.0, 0.0)
        }
    }

    private static func buildScenes(
        recipe: PlatonicViewRecipe,
        env: EvaluationContext,
        cache: inout [String: String]
    ) throws -> [[String]] {
        var scenes: [[String]] = []
        scenes.reserveCapacity(env.texts.count)
        for (sceneIdx, text) in env.texts.enumerated() {
            var views: [String] = []
            if recipe.includeOriginal { views.append(text) }
            for (stratIdx, strategy) in recipe.strategies.enumerated() {
                for sampleIdx in 0 ..< recipe.samplesPerStrategy {
                    let viewSeed = env.seed ^ UInt64(sceneIdx * 1009 + stratIdx * 37 + sampleIdx)
                    let view = try cachedView(
                        text: text, strategy: strategy, sampleIndex: sampleIdx,
                        seed: viewSeed, env: env, cache: &cache
                    )
                    if !view.isEmpty { views.append(view) }
                }
            }
            scenes.append(views)
        }
        return scenes
    }

    private static func cachedView(
        text: String,
        strategy: PlatonicViewStrategy,
        sampleIndex: Int,
        seed: UInt64,
        env: EvaluationContext,
        cache: inout [String: String]
    ) throws -> String {
        let key = "\(strategy.id)#\(sampleIndex)#\(text)"
        if let existing = cache[key] { return existing }
        let generated = try env.generator(text, strategy, env.context, seed).trimmingCharacters(in: .whitespacesAndNewlines)
        cache[key] = generated
        return generated
    }
}

extension MLXInferenceEngine {
    public func searchPlatonicViews(_ request: PlatonicViewSearchRequest) async throws(BasaltError) -> PlatonicViewSearchReport {
        guard let container else { throw .modelNotLoaded }
        try PlatonicViewSearchCore.validate(request)
        let epoch = modelEpoch
        let result = try await Self.labRun(container, "platonic view search") { context in
            try PlatonicViewGenerator.search(request, context: context).report
        }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("the model changed during platonic view search")
        }
        return result
    }

    public func embedPlatonicTexts(
        _ texts: [String],
        adapterPath: String? = nil,
        maxSeqLen: Int = 128,
        isCausal: Bool = false
    ) async throws(BasaltError) -> [[Float]] {
        guard let container else { throw .modelNotLoaded }
        let epoch = modelEpoch
        let (flat, width) = try await Self.labRun(container, "platonic embedding") { context in
            var attachedLoRA = false
            if let adapterPath {
                let dir = URL(fileURLWithPath: (adapterPath as NSString).expandingTildeInPath).resolvingSymlinksInPath()
                let lora = try LoRAContainer.from(directory: dir)
                try LeJEPABackbone.applyLoRA(lora, to: context.model)
                attachedLoRA = true
            }
            defer {
                if attachedLoRA { MLXInferenceEngine.detachLoRA(from: context.model) }
            }
            let matrix = try PlatonicViewGenerator.encodeTexts(texts, context: context, maxSeqLen: maxSeqLen, isCausal: isCausal)
            eval(matrix)
            return (matrix.asArray(Float.self), matrix.dim(1))
        }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("the model changed during platonic embedding")
        }
        return stride(from: 0, to: flat.count, by: width).map { Array(flat[$0 ..< ($0 + width)]) }
    }
}
