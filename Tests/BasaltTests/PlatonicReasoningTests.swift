import Foundation
import Testing
import MLX
import MLXNN
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltCLI
@testable import BasaltServer

@Suite("Platonic Reasoning: PVS over unpaired text, 10-pair linear/Procrustes bridge, and zero-pair multimodal reasoning (#1101)", .serialized)
struct PlatonicReasoningTests {
    static func scratchDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "platonic-tests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func orthogonalMatrix(rows: Int, cols: Int, seed: UInt64) -> MLXArray {
        let side = max(rows, cols)
        let (q, _) = MLXLinalg.qr(MLXRandom.normal([side, side], key: MLXRandom.key(seed)), stream: .cpu)
        return q[0 ..< rows, 0 ..< cols]
    }

    static func lowRankSubspacePairs(
        count: Int,
        anchorDim: Int,
        textDim: Int,
        intrinsicDim: Int,
        noiseStd: Float,
        seed: UInt64
    ) -> (anchors: MLXArray, texts: MLXArray, transform: MLXArray) {
        let basisA = orthogonalMatrix(rows: intrinsicDim, cols: anchorDim, seed: seed)
        let transform = orthogonalMatrix(rows: anchorDim, cols: textDim, seed: seed &+ 1)
        let latents = MLXRandom.normal([count, intrinsicDim], key: MLXRandom.key(seed &+ 2))
        let anchors = matmul(latents, basisA)
        let noise = noiseStd > 0
            ? MLXRandom.normal([count, textDim], key: MLXRandom.key(seed &+ 3)) * noiseStd
            : MLXArray.zeros([count, textDim], dtype: .float32)
        let texts = matmul(anchors, transform) + noise
        eval(anchors, texts, transform)
        return (anchors, texts, transform)
    }

    @Test("PVS core strategy parsing, corpus parsing, proxy scoring, and GoodView JSONL round-trip reject collapsed or malformed inputs")
    func corePVSAndScoring() throws {
        let parsed = try PlatonicViewStrategy.parseList("structural, causal, multi_scale, structural")
        #expect(parsed.map(\.id) == ["structural", "causal", "multi-scale"])
        #expect(parsed[0].renderPrompt(for: "alpha").contains("Passage:\nalpha"))
        #expect(throws: BasaltError.self) { _ = try PlatonicViewStrategy.parseList("bogus") }

        let txtCorpus = try PlatonicViewSearchCore.parseCorpus("first line\n\nsecond line\n", pathExtension: "txt")
        #expect(txtCorpus == ["first line", "second line"])
        let jsonlCorpus = try PlatonicViewSearchCore.parseCorpus(
            #"{"title":"Doc","text":"Body"}"# + "\n" + #"{"passage":"Second"}"# + "\n" + #""Third""#,
            pathExtension: "jsonl"
        )
        #expect(jsonlCorpus == ["Doc. Body", "Second", "Third"])

        let recipes = PlatonicViewRecipe.defaultRecipes(from: parsed)
        #expect(recipes.count == 4 && recipes.last?.id == "ensemble" && recipes.last?.viewsPerScene == 4)

        let collapsedMetrics = PlatonicViewProxyMetrics(
            sceneCount: 4, dimensions: 64, invarianceLoss: 0.0, sigRegLoss: 12.0, effectiveRank: 1.0, eppsPulley: 8.0
        )
        let weakMetrics = PlatonicViewProxyMetrics(
            sceneCount: 4, dimensions: 64, invarianceLoss: 0.8, sigRegLoss: 1.5, effectiveRank: 6.0, eppsPulley: 2.0
        )
        var strongMetrics = PlatonicViewProxyMetrics(
            sceneCount: 4, dimensions: 64, invarianceLoss: 0.08, sigRegLoss: 0.3, effectiveRank: 12.0, eppsPulley: 0.4
        )
        strongMetrics.probeMeanCosine = 0.92
        strongMetrics.probeRecallAt1 = 1.0

        let collapsedScore = PlatonicViewSearchCore.scoreCandidate(recipe: recipes[0], metrics: collapsedMetrics)
        let weakScore = PlatonicViewSearchCore.scoreCandidate(recipe: recipes[1], metrics: weakMetrics)
        let strongScore = PlatonicViewSearchCore.scoreCandidate(recipe: recipes[2], metrics: strongMetrics)
        #expect(collapsedScore.collapsed && !weakScore.collapsed && !strongScore.collapsed)
        let winner = try #require(PlatonicViewSearchCore.selectWinner([collapsedScore, weakScore, strongScore]))
        #expect(winner.recipeId == recipes[2].id)

        let jsonl = try PlatonicViewSearchCore.encodeGoodViewJSONL([["view a1", "view a2"], ["view b1", "view b2", "view b3"]])
        let dataset = try GoodViewDataset.parse(jsonl: jsonl)
        #expect(dataset.scenes.count == 2 && dataset.scenes[1].views.count == 3)
        #expect(throws: BasaltError.self) { _ = try PlatonicViewSearchCore.encodeGoodViewJSONL([["only one"]]) }
    }

    @Test("PlatonicPromptBuilder and request validation enforce bounds and build grounded prompts with calibrated margins")
    func promptBuilderAndValidation() throws {
        let (probs, margin) = PlatonicPromptBuilder.softmaxMargins(scores: [0.95, 0.72, 0.40])
        #expect(probs.count == 3 && abs(probs.reduce(0, +) - 1.0) < 1e-5)
        #expect(probs[0] > probs[1] && probs[1] > probs[2])
        #expect(abs(margin - (0.95 - 0.72)) < 1e-6)

        let retrieval = PlatonicRetrievalResult(
            matches: [PlatonicRetrievalMatch(index: 0, text: "slow sleep spindles", score: 0.95, probability: probs[0])],
            confidenceMargin: margin,
            usedCoarseIndex: true
        )
        let prompt = PlatonicPromptBuilder.buildGroundedPrompt(question: "Which stage?", retrieval: retrieval)
        #expect(prompt.contains("slow sleep spindles") && prompt.contains("Which stage?") && prompt.contains("0.230"))

        var badReason = PlatonicReasonRequest(bridgePath: "/b", anchorPath: "/a", prompt: "q", mode: .inContext)
        #expect(throws: BasaltError.self) { try PlatonicPromptBuilder.validate(badReason) }
        badReason.mode = .latentDecoder
        #expect(throws: BasaltError.self) { try PlatonicPromptBuilder.validate(badReason) }

        let badDecoder = PlatonicLatentDecoderTrainRequest(textsPath: "", output: "/tmp/out")
        #expect(throws: BasaltError.self) { try PlatonicPromptBuilder.validate(badDecoder) }

        var badPVS = PlatonicViewSearchRequest(corpusPath: "/tmp/c.txt")
        badPVS.probeAnchorsPath = "/tmp/p.npy"
        #expect(throws: BasaltError.self) { try PlatonicViewSearchCore.validate(badPVS) }
    }
}

extension PlatonicReasoningTests {
    @Test("PlatonicBridge recovers exact planted linear transforms with d_a != d_t in both directions",
          arguments: [(32, 20, PlatonicBridgeMethod.ridge), (20, 32, PlatonicBridgeMethod.ridgeProcrustes), (32, 20, PlatonicBridgeMethod.ridgeProcrustes)])
    func recoversPlantedLinearTransforms(anchorDim: Int, textDim: Int, method: PlatonicBridgeMethod) throws {
        let pairs = 80
        let x = MLXRandom.normal([pairs, anchorDim], key: MLXRandom.key(101))
        let wTrue = MLXRandom.normal([anchorDim, textDim], key: MLXRandom.key(102)) * Float(0.35)
        let bias = MLXRandom.normal([1, textDim], key: MLXRandom.key(103)) * Float(0.2)
        let y = matmul(x, wTrue) + bias
        eval(x, wTrue, bias, y)

        let config = PlatonicBridgeConfig(method: method, regularization: 0.0, normalizeRows: false, center: true)
        let bridge = try PlatonicBridge.fit(anchors: x, texts: y, config: config)
        let predicted = try bridge.mapAnchorToText(x, normalize: false)
        let maxAbs = MLX.max(MLX.abs(predicted - y)).item(Float.self)
        #expect(maxAbs < 1e-3, "maxAbs \(maxAbs)")
        #expect(bridge.metadata.meanCosine > 0.999)
        #expect(bridge.metadata.recallAt1 == 1.0)
        #expect(bridge.metadata.conditionNumber.isFinite && bridge.metadata.conditionNumber >= 1.0)
        #expect(bridge.metadata.numericalRank == min(pairs, anchorDim))

        if method == .ridge {
            let weightError = MLX.max(MLX.abs(bridge.weights - wTrue)).item(Float.self)
            #expect(weightError < 1e-3, "weightError \(weightError)")
        }

        let evalHeld = try bridge.evaluate(anchors: x[..<20], texts: y[..<20])
        #expect(evalHeld.recallAt1 == 1.0 && evalHeld.meanCosine > 0.999)
    }

    @Test("Few-pair N=10 bridge with d_a=64 != d_t=48 achieves high LOO Recall@1, bidirectional retrieval, and 0700 safetensors/.npy/.jsonl persistence")
    func fewPairBridgeAndPersistence() throws {
        let dir = try Self.scratchDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let (anchors, texts, _) = Self.lowRankSubspacePairs(
            count: 10, anchorDim: 64, textDim: 48, intrinsicDim: 5, noiseStd: 0.02, seed: 77
        )
        let config = PlatonicBridgeConfig(method: .ridgeProcrustes, regularization: 1e-3, normalizeRows: false, center: true)
        let bridge = try PlatonicBridge.fit(anchors: anchors, texts: texts, config: config)

        #expect(bridge.anchorDim == 64 && bridge.textDim == 48)
        #expect(bridge.metadata.pairCount == 10)
        #expect(bridge.metadata.meanCosine > 0.98)
        #expect(bridge.metadata.recallAt1 == 1.0)
        #expect(bridge.metadata.leaveOneOutMeanCosine > 0.9)
        #expect(bridge.metadata.leaveOneOutRecallAt1 >= 0.9)
        #expect(bridge.metadata.reverseRecallAt1 == 1.0)

        let mappedToText = try bridge.mapAnchorToText(anchors, normalize: false)
        let mappedToAnchor = try bridge.mapTextToAnchor(texts, normalize: false)
        #expect(mappedToText.shape == [10, 48] && mappedToAnchor.shape == [10, 64])

        let bridgeDir = dir.appending(path: "bridge_out")
        try bridge.save(to: bridgeDir)

        let dirPerms = try FileManager.default.attributesOfItem(atPath: bridgeDir.path)[.posixPermissions] as? Int
        let stPerms = try FileManager.default.attributesOfItem(atPath: bridgeDir.appending(component: PlatonicBridge.weightsFileName).path)[.posixPermissions] as? Int
        let metaPerms = try FileManager.default.attributesOfItem(atPath: bridgeDir.appending(component: PlatonicBridge.metadataFileName).path)[.posixPermissions] as? Int
        #expect(dirPerms == 0o700 && stPerms == 0o600 && metaPerms == 0o600)

        let loaded = try PlatonicBridge.load(from: bridgeDir)
        #expect(loaded.metadata == bridge.metadata)
        #expect(loaded.weights.asArray(Float.self) == bridge.weights.asArray(Float.self))
        #expect(loaded.reverseWeights.asArray(Float.self) == bridge.reverseWeights.asArray(Float.self))

        let npyURL = dir.appending(path: "anchors.npy")
        let stURL = dir.appending(path: "anchors.safetensors")
        let jsonlURL = dir.appending(path: "texts.jsonl")
        try MLX.save(array: anchors, url: npyURL)
        try MLX.save(arrays: ["emb": anchors], url: stURL)
        let textRows = stride(from: 0, to: 10, by: 1).map { row -> String in
            let vals = texts[row].asArray(Float.self)
            let data = (try? JSONSerialization.data(withJSONObject: ["embedding": vals])) ?? Data()
            return String(decoding: data, as: UTF8.self)
        }.joined(separator: "\n") + "\n"
        try Data(textRows.utf8).write(to: jsonlURL)

        let fromNpy = try PlatonicBridge.loadMatrix(from: npyURL)
        let fromSt = try PlatonicBridge.loadMatrix(from: stURL, tensorKey: "emb")
        let fromJsonl = try PlatonicBridge.loadMatrix(from: jsonlURL)
        #expect(fromNpy.shape == [10, 64] && fromSt.shape == [10, 64] && fromJsonl.shape == [10, 48])
        #expect(MLX.max(MLX.abs(fromNpy - anchors)).item(Float.self) < 1e-6)
        #expect(MLX.max(MLX.abs(fromSt - anchors)).item(Float.self) < 1e-6)
        #expect(MLX.max(MLX.abs(fromJsonl - texts)).item(Float.self) < 1e-5)

        let symlinkURL = dir.appending(path: "symlink_anchors.npy")
        try FileManager.default.createSymbolicLink(at: symlinkURL, withDestinationURL: npyURL)
        let fromSymlink = try PlatonicBridge.loadMatrix(from: symlinkURL)
        #expect(fromSymlink.shape == [10, 64])
    }

    @Test("PlatonicBridge rejects constant rank-0 inputs, NaN entries, dimension mismatches, and corrupted artifacts")
    func bridgeGuards() throws {
        let dir = try Self.scratchDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let constant = MLXArray.ones([6, 12], dtype: .float32)
        let target = MLXRandom.normal([6, 8], key: MLXRandom.key(201))
        #expect(throws: BasaltError.self) { _ = try PlatonicBridge.fit(anchors: constant, texts: target) }

        var nanVals = [Float](repeating: 1.0, count: 6 * 12)
        nanVals[0] = .nan
        #expect(throws: BasaltError.self) { _ = try PlatonicBridge.fit(anchors: MLXArray(nanVals, [6, 12]), texts: target) }

        let valid = try PlatonicBridge.fit(anchors: MLXRandom.normal([6, 12], key: MLXRandom.key(202)), texts: target)
        #expect(throws: BasaltError.self) { _ = try valid.mapAnchorToText(MLXArray.zeros([2, 10])) }
        #expect(throws: BasaltError.self) { _ = try PlatonicBridge.load(from: dir.appending(path: "missing")) }
    }
}

extension PlatonicReasoningTests {
    private static let sampleCorpusLines = [
        "The cat rested quietly on the warm sunlit windowsill.",
        "Ocean currents transport thermal energy across hemispheres.",
        "Photosynthesis converts solar photons into chemical bonds.",
        "Acoustic waves propagate through elastic media via compression.",
        "Sleep spindles oscillate between twelve and fifteen hertz.",
        "Gravitational lensing bends light rays around massive clusters.",
    ]

    private static func writePVSCorpusFiles(in dir: URL) throws -> (corpusURL: URL, viewsOutURL: URL, probeAnchorsURL: URL, probeTextsURL: URL) {
        let corpusURL = dir.appending(path: "corpus.txt")
        let viewsOutURL = dir.appending(path: "good_views.jsonl")
        let probeAnchorsURL = dir.appending(path: "probe_anchors.npy")
        let probeTextsURL = dir.appending(path: "probe_texts.txt")
        try Data((sampleCorpusLines.joined(separator: "\n") + "\n").utf8).write(to: corpusURL)
        try Data((sampleCorpusLines.prefix(4).joined(separator: "\n") + "\n").utf8).write(to: probeTextsURL)
        let probeAnchorMat = MLXRandom.normal([4, 24], key: MLXRandom.key(301))
        try MLX.save(array: probeAnchorMat, url: probeAnchorsURL)
        return (corpusURL, viewsOutURL, probeAnchorsURL, probeTextsURL)
    }

    @Test("PVS on TinyModel searches candidate strategies over unpaired corpus, picks non-collapsed winner, emits GoodViewDataset JSONL, and feeds trainJEPA")
    func pvsSearchAndTrainJEPA() async throws {
        let dir = try Self.scratchDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let files = try Self.writePVSCorpusFiles(in: dir)
        let container = try TinyModel.container(.qwen3)

        var request = PlatonicViewSearchRequest(corpusPath: files.corpusURL.path, outputPath: files.viewsOutURL.path)
        request.strategies = [.preset(.structural), .preset(.causal)]
        request.validationScenes = 4
        request.maxCorpusScenes = 6
        request.maxSeqLen = 24
        request.sliceCount = 32
        request.probeAnchorsPath = files.probeAnchorsURL.path
        request.probeTextsPath = files.probeTextsURL.path

        let generator: PlatonicViewGenerator.TextGenerator = { text, strategy, _, _ in
            strategy.id == "structural" ? "identical constant collapsed output" : "causal mechanism view of: \(text)"
        }

        let (report, dataset) = try await container.performEvaluating(nonSendable: ()) { [request] context, _ in
            try PlatonicViewGenerator.search(request, context: context, textGenerator: generator)
        }
        #expect(report.candidates.count == 3)
        #expect(report.winningRecipeId == "causal" || report.winningRecipeId == "ensemble")
        #expect(dataset.scenes.count == 6)
        #expect(report.candidates.first { $0.recipeId == "structural" }?.collapsed == true)
        #expect(report.candidates.first { $0.recipeId == report.winningRecipeId }?.collapsed == false)
        #expect(report.candidates.allSatisfy { $0.probeMeanCosine != nil && $0.probeRecallAt1 != nil })

        let loadedDataset = try GoodViewDataset.load(from: files.viewsOutURL.path)
        #expect(loadedDataset.scenes.count == 6)

        var jepaReq = LeJEPATrainRequest(datasetPath: files.viewsOutURL.path, iterations: 4)
        (jepaReq.rank, jepaReq.batchSize, jepaReq.maxSeqLen, jepaReq.learningRate) = (4, 4, 24, 3e-4)
        let adapterDir = dir.appending(path: "jepa_adapter")
        let jepaReport = try await container.performEvaluating(nonSendable: ()) { [jepaReq] context, _ in
            try withRandomState(MLXRandom.RandomState(seed: 7)) {
                try MLXInferenceEngine.trainJEPA(jepaReq, dataset: loadedDataset, directory: adapterDir, context: context)
            }
        }
        #expect(jepaReport.losses.count == 4 && jepaReport.losses.allSatisfy(\.isFinite))
    }

    @Test("PVS runs default TinyModel generation without injected stub and rejects hybrid architectures")
    func pvsDefaultGenerationAndHybridRefusal() async throws {
        let dir = try Self.scratchDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let corpusURL = dir.appending(path: "corpus.txt")
        try Data((Self.sampleCorpusLines.prefix(2).joined(separator: "\n") + "\n").utf8).write(to: corpusURL)

        var defaultReq = PlatonicViewSearchRequest(corpusPath: corpusURL.path)
        defaultReq.strategies = [PlatonicViewStrategy(id: "structural", kind: .structural, instruction: "Rewrite:", temperature: 0, maxTokens: 6)]
        defaultReq.validationScenes = 2
        defaultReq.maxCorpusScenes = 2
        defaultReq.maxSeqLen = 24
        defaultReq.sliceCount = 32

        let container = try TinyModel.container(.qwen3)
        let defaultReport = try await container.performEvaluating(nonSendable: ()) { [defaultReq] context, _ in
            try PlatonicViewGenerator.search(defaultReq, context: context).report
        }
        #expect(defaultReport.sceneCount == 2 && defaultReport.viewsPerScene == 2)

        let hybrid = try TinyModel.container(.qwen35)
        await #expect(throws: BasaltError.self) {
            try await hybrid.performEvaluating(nonSendable: ()) { [defaultReq] context, _ in
                _ = try PlatonicViewGenerator.search(defaultReq, context: context)
            }
        }
    }
}

private struct TinyPlatonicBankFixture {
    let bankTexts: [String]
    let bankMatrix: MLXArray
    let anchors: MLXArray
    let bridge: PlatonicBridge
    let bridgeDir: URL
    let anchorFile: URL
    let bankTextsURL: URL
    let bankEmbURL: URL
}

extension PlatonicReasoningTests {
    private static func makeTinyBankFixture(in dir: URL, engine: MLXInferenceEngine) async throws -> TinyPlatonicBankFixture {
        let bankTexts = [
            "alpha slow wave sleep spindle rhythm",
            "beta ocean thermal thermocline current",
            "gamma photon photosynthesis chlorophyll reaction",
            "delta crystal lattice phonon vibration",
            "epsilon gravitational cluster lensing arc",
            "zeta magnetic plasma confinement tokamak",
            "eta enzyme catalysis substrate binding",
            "theta cortical neural spike train",
            "iota orbital resonance eccentricity drift",
            "kappa laminar boundary layer shear",
        ]
        let bankRows = try await engine.embedPlatonicTexts(bankTexts, maxSeqLen: 24)
        let textDim = bankRows[0].count
        let bankMatrix = MLXArray(bankRows.flatMap { $0 }, [bankRows.count, textDim])
        let trueMap = orthogonalMatrix(rows: textDim, cols: 24, seed: 404)
        let anchors = matmul(bankMatrix, trueMap)
        eval(anchors)

        let bridge = try PlatonicBridge.fit(
            anchors: anchors,
            texts: bankMatrix,
            config: PlatonicBridgeConfig(method: .ridgeProcrustes, regularization: 1e-4)
        )
        let bridgeDir = dir.appending(path: "bridge")
        try bridge.save(to: bridgeDir)
        let anchorFile = dir.appending(path: "query_anchor.npy")
        let bankTextsURL = dir.appending(path: "bank.txt")
        let bankEmbURL = dir.appending(path: "bank.safetensors")
        try MLX.save(array: anchors[4], url: anchorFile)
        try Data((bankTexts.joined(separator: "\n") + "\n").utf8).write(to: bankTextsURL)
        try MLX.save(arrays: ["bank": bankMatrix], url: bankEmbURL)
        return TinyPlatonicBankFixture(
            bankTexts: bankTexts, bankMatrix: bankMatrix, anchors: anchors, bridge: bridge,
            bridgeDir: bridgeDir, anchorFile: anchorFile, bankTextsURL: bankTextsURL, bankEmbURL: bankEmbURL
        )
    }

    @Test("Mode A performs exact and EMeans coarse IVF retrieval and grounds TinyModel reasoning")
    func modeABridgeAndInContextRetrieval() async throws {
        let dir = try Self.scratchDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let engine = try await TinyModel.engine(.qwen3)
        let fixture = try await Self.makeTinyBankFixture(in: dir, engine: engine)
        #expect(fixture.bridge.metadata.recallAt1 == 1.0 && fixture.bridge.metadata.reverseRecallAt1 == 1.0)
        #expect(fixture.bridge.metadata.leaveOneOutMeanCosine.isFinite && fixture.bridge.metadata.conditionNumber.isFinite)

        let exactBank = try PlatonicTextBank(texts: fixture.bankTexts, embeddings: fixture.bankMatrix, eMeansClusters: nil)
        let coarseBank = try PlatonicTextBank(texts: fixture.bankTexts, embeddings: fixture.bankMatrix, eMeansClusters: 3, seed: 9)
        let queryProjected = try fixture.bridge.mapAnchorToText(fixture.anchors[2 ..< 3], normalize: true)
        let exactHit = try #require(exactBank.retrieve(queryVectors: queryProjected, topK: 3).first)
        let coarseHit = try #require(coarseBank.retrieve(queryVectors: queryProjected, topK: 3, nprobe: 3).first)
        #expect(exactHit.matches.first?.index == 2 && !exactHit.usedCoarseIndex)
        #expect(coarseHit.matches.first?.index == 2 && coarseHit.usedCoarseIndex)

        var modeAReq = PlatonicReasonRequest(bridgePath: fixture.bridgeDir.path, anchorPath: fixture.anchorFile.path, prompt: "Describe the match", mode: .inContext)
        modeAReq.bankPath = fixture.bankTextsURL.path
        modeAReq.bankEmbeddingsPath = fixture.bankEmbURL.path
        modeAReq.topK = 3
        modeAReq.eMeansClusters = 3
        modeAReq.nprobe = 3
        modeAReq.maxTokens = 8

        let modeAResponse = try await engine.platonicReason(modeAReq)
        #expect(modeAResponse.mode == .inContext && !modeAResponse.answer.isEmpty)
        #expect(modeAResponse.retrieval.first?.matches.first?.index == 4)
    }

    @Test("Mode B trains text-only latent decoder with 0700 save, reasons from bridged anchor, and rejects hybrid architectures")
    func modeBTextOnlyLatentDecoderAndHybridRefusal() async throws {
        let dir = try Self.scratchDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let engine = try await TinyModel.engine(.qwen3)
        let fixture = try await Self.makeTinyBankFixture(in: dir, engine: engine)
        let decoderTextsURL = dir.appending(path: "decoder_texts.jsonl")
        let decoderRows = fixture.bankTexts.map { text -> String in
            let obj: [String: String] = ["text": text, "prompt": "Caption:", "completion": text]
            let data = (try? JSONSerialization.data(withJSONObject: obj)) ?? Data()
            return String(decoding: data, as: UTF8.self)
        }.joined(separator: "\n") + "\n"
        try Data(decoderRows.utf8).write(to: decoderTextsURL)

        let decoderDir = dir.appending(path: "latent_decoder")
        var trainDecReq = PlatonicLatentDecoderTrainRequest(textsPath: decoderTextsURL.path, output: decoderDir.path)
        trainDecReq.prefixLength = 3
        trainDecReq.projectorHiddenDim = 32
        trainDecReq.iterations = 8
        trainDecReq.batchSize = 4
        trainDecReq.learningRate = 5e-3
        trainDecReq.maxSeqLen = 48
        trainDecReq.noiseSigma = 0.05

        let trainDecReport = try await engine.trainPlatonicLatentDecoder(trainDecReq)
        #expect(trainDecReport.losses.count == 8 && trainDecReport.losses.allSatisfy(\.isFinite))
        #expect(trainDecReport.losses.last! < trainDecReport.losses.first!)
        let decPerms = try FileManager.default.attributesOfItem(atPath: decoderDir.path)[.posixPermissions] as? Int
        #expect(decPerms == 0o700)

        var modeBReq = PlatonicReasonRequest(bridgePath: fixture.bridgeDir.path, anchorPath: fixture.anchorFile.path, prompt: "Caption:", mode: .latentDecoder)
        modeBReq.decoderPath = decoderDir.path
        modeBReq.maxTokens = 8
        let modeBResponse = try await engine.platonicReason(modeBReq)
        #expect(modeBResponse.mode == .latentDecoder && !modeBResponse.answer.isEmpty && modeBResponse.retrieval.isEmpty)

        let hybridEngine = try await TinyModel.engine(.qwen35)
        await #expect(throws: BasaltError.self) { try await hybridEngine.trainPlatonicLatentDecoder(trainDecReq) }
    }
}

extension PlatonicReasoningTests {
    private static func makeOfflineBridgeFiles(in dir: URL) async throws -> (bridgeOut: URL, queryURL: URL, bankTextsURL: URL, textsURL: URL) {
        let (anchors, texts, _) = lowRankSubspacePairs(count: 10, anchorDim: 16, textDim: 12, intrinsicDim: 4, noiseStd: 0.0, seed: 88)
        let anchorsURL = dir.appending(path: "a.safetensors")
        let textsURL = dir.appending(path: "t.jsonl")
        let bankTextsURL = dir.appending(path: "bank.txt")
        let queryURL = dir.appending(path: "q.npy")
        let bridgeOut = dir.appending(path: "cli_bridge")
        try MLX.save(arrays: ["x": anchors], url: anchorsURL)
        try MLX.save(array: anchors[1], url: queryURL)
        let textLines = (0 ..< 10).map { row -> String in
            let data = (try? JSONSerialization.data(withJSONObject: ["embedding": texts[row].asArray(Float.self)])) ?? Data()
            return String(decoding: data, as: UTF8.self)
        }.joined(separator: "\n") + "\n"
        try Data(textLines.utf8).write(to: textsURL)
        try Data((0 ..< 10).map { "concept-\($0)" }.joined(separator: "\n").appending("\n").utf8).write(to: bankTextsURL)

        var fitCmd = try PlatonicFitBridgeSubcommand.parse([
            "--anchors", anchorsURL.path, "--anchor-key", "x",
            "--texts", textsURL.path, "--out", bridgeOut.path,
            "--method", "ridge-procrustes", "--lambda", "0.001", "--json",
        ])
        try await fitCmd.run()
        return (bridgeOut, queryURL, bankTextsURL, textsURL)
    }

    @Test("CLI subcommands parse flags, enforce mutual exclusions, and run offline fit-bridge and retrieval reason")
    func cliAndOfflineExecution() async throws {
        let dir = try Self.scratchDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        #expect(ModelsCommand.configuration.subcommands.contains { $0 == PlatonicCommand.self })
        let parsedTrain = try TrainJepaSubcommand.parse([
            "org/model", "--pvs", "corpus.txt", "--pvs-strategies", "structural,causal",
            "--pvs-validation-scenes", "8", "--pvs-max-scenes", "32",
            "--pvs-probe-anchors", "a.npy", "--pvs-probe-texts", "t.txt",
        ])
        #expect(parsedTrain.pvs == "corpus.txt" && parsedTrain.pvsValidationScenes == 8)
        #expect(throws: (any Error).self) { _ = try TrainJepaSubcommand.parse(["org/model", "--dataset", "d.jsonl", "--pvs", "c.txt"]) }
        #expect(throws: (any Error).self) { _ = try TrainJepaSubcommand.parse(["org/model", "--pvs", "c.txt", "--pvs-probe-anchors", "a.npy"]) }
        _ = try PlatonicGenerateViewsSubcommand.parse(["org/model", "--corpus", "c.txt", "--output", "v.jsonl", "--strategies", "causal,counterfactual"])
        _ = try PlatonicTrainDecoderSubcommand.parse(["org/model", "--texts", "t.jsonl", "--out", "dec", "--prefix-length", "4"])

        let files = try await Self.makeOfflineBridgeFiles(in: dir)
        let reloaded = try PlatonicBridge.load(from: files.bridgeOut)
        #expect(reloaded.metadata.recallAt1 == 1.0 && reloaded.metadata.pairCount == 10)

        var reasonCmd = try PlatonicReasonSubcommand.parse([
            "--bridge", files.bridgeOut.path, "--anchor", files.queryURL.path,
            "--bank", files.bankTextsURL.path, "--bank-embeddings", files.textsURL.path,
            "--prompt", "Identify concept", "--top-k", "3", "--json",
        ])
        try await reasonCmd.run()
    }

    @Test("MCP platonic_reason executes Mode A retrieval reasoning over TinyModel")
    func mcpPlatonicReasonExecution() async throws {
        let dir = try Self.scratchDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let files = try await Self.makeOfflineBridgeFiles(in: dir)
        let engine = try await TinyModel.engine(.qwen3)
        let capturer = OutputCapturer()
        let server = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { capturer.capture($0) }.withResearchTools(true)
        let callPayload: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": [
                "name": "platonic_reason",
                "arguments": [
                    "bridgePath": files.bridgeOut.path,
                    "anchorPath": files.queryURL.path,
                    "prompt": "Identify",
                    "mode": "in-context",
                    "bankPath": files.bankTextsURL.path,
                    "bankEmbeddingsPath": files.textsURL.path,
                    "topK": 3,
                    "maxTokens": 4,
                ],
            ],
        ]
        let reqData = try JSONSerialization.data(withJSONObject: callPayload)
        await server.dispatch(String(decoding: reqData, as: UTF8.self))
        let responseLine = try #require(capturer.lines.first)
        #expect(responseLine.contains("\"result\"") && responseLine.contains("concept-1"))
    }
}

extension PlatonicReasoningTests {
    @Test("PlatonicBridge handles uncentered Procrustes, rank-0 LOO folds, HF extensionless symlinks, and rejects malformed .npy headers")
    func bridgeUncenteredRankDeficientSymlinkAndNpyGuards() throws {
        let dir = try Self.scratchDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let x2 = MLXArray([Float(1), 0, 0, 1], [2, 2])
        let y2 = MLXArray([Float(0), 1, -1, 0], [2, 2])
        let uncentered = try PlatonicBridge.fit(
            anchors: x2, texts: y2,
            config: PlatonicBridgeConfig(method: .procrustes, regularization: 0, normalizeRows: false, center: false))
        let pred2 = try uncentered.mapAnchorToText(x2, normalize: false)
        #expect(MLX.max(MLX.abs(pred2 - y2)).item(Float.self) < 1e-4)
        #expect(uncentered.metadata.meanCosine > 0.999)

        let dupX = MLXArray([Float(1), 0, 0, 1, 0, 0, 0, 1, 0], [3, 3])
        let dupY = MLXArray([Float(0), 1, 0, 0, 1, 0, 1, 0, 0], [3, 3])
        let dupBridge = try PlatonicBridge.fit(anchors: dupX, texts: dupY)
        #expect(dupBridge.metadata.leaveOneOutMeanCosine.isFinite)

        let blobsDir = dir.appending(path: "blobs")
        try FileManager.default.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        let rawNpy = dir.appending(path: "tmp.npy")
        let rawSt = dir.appending(path: "tmp.safetensors")
        try MLX.save(array: x2, url: rawNpy)
        try MLX.save(arrays: ["emb": x2], url: rawSt)
        let npyBlob = blobsDir.appending(path: "abcdef123456")
        let stBlob = blobsDir.appending(path: "fedcba654321")
        let jsonlBlob = blobsDir.appending(path: "998877665544")
        try FileManager.default.moveItem(at: rawNpy, to: npyBlob)
        try FileManager.default.moveItem(at: rawSt, to: stBlob)
        try Data("{\"text\":\"hello from jsonl\"}\n{\"text\":\"second entry\"}\n".utf8).write(to: jsonlBlob)
        let symNpy = dir.appending(path: "hf_anchors.npy")
        let symSt = dir.appending(path: "hf_anchors.safetensors")
        let symJsonl = dir.appending(path: "hf_bank.jsonl")
        try FileManager.default.createSymbolicLink(at: symNpy, withDestinationURL: npyBlob)
        try FileManager.default.createSymbolicLink(at: symSt, withDestinationURL: stBlob)
        try FileManager.default.createSymbolicLink(at: symJsonl, withDestinationURL: jsonlBlob)
        #expect(try PlatonicBridge.loadMatrix(from: symNpy).shape == [2, 2])
        #expect(try PlatonicBridge.loadMatrix(from: symSt, tensorKey: "emb").shape == [2, 2])
        let loadedBank = try PlatonicReasoner.loadTextBank(textsURL: symJsonl, embeddingsURL: symNpy)
        #expect(loadedBank.texts == ["hello from jsonl", "second entry"])

        let bombNpy = dir.appending(path: "bomb.npy")
        let headerStr = "{'descr': '<f4', 'fortran_order': False, 'shape': (1000000000, 1024), }\n"
        var bombData = Data([0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59, 1, 0, UInt8(headerStr.utf8.count & 0xFF), UInt8((headerStr.utf8.count >> 8) & 0xFF)])
        bombData.append(contentsOf: headerStr.utf8)
        try bombData.write(to: bombNpy)
        #expect(throws: BasaltError.self) { _ = try PlatonicBridge.loadMatrix(from: bombNpy) }

        let badDtypeNpy = dir.appending(path: "int32.npy")
        let intHeader = "{'descr': '<i4', 'fortran_order': False, 'shape': (2, 2), }\n"
        var intData = Data([0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59, 1, 0, UInt8(intHeader.utf8.count & 0xFF), 0])
        intData.append(contentsOf: intHeader.utf8)
        intData.append(Data(repeating: 0, count: 16))
        try intData.write(to: badDtypeNpy)
        #expect(throws: BasaltError.self) { _ = try PlatonicBridge.loadMatrix(from: badDtypeNpy) }
    }

    @Test("PlatonicTextBank coarse fallback handles duplicate/zero vectors, Mode B guards hiddenDim and restores training mode, and MCP/CLI reject conflicts")
    func platonicCoarseEdgeCasesDecoderGuardsAndValidation() async throws {
        let dir = try Self.scratchDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        var dupRows: [Float] = []
        for _ in 0 ..< 8 { dupRows.append(contentsOf: [1, 0, 0, 0]) }
        dupRows.append(contentsOf: [0, 1, 0, 0])
        dupRows.append(contentsOf: [0, 0, 0, 0])
        let texts = (0 ..< 10).map { "item-\($0)" }
        let bank = try PlatonicTextBank(texts: texts, embeddings: MLXArray(dupRows, [10, 4]), eMeansClusters: 4, seed: 3)
        let query = MLXArray([Float(0), 1, 0, 0], [1, 4])
        let res = try #require(bank.retrieve(queryVectors: query, topK: 10, nprobe: 1).first)
        #expect(res.matches.count == 10 && res.matches.first?.index == 8)
        let zeroMatch = try #require(res.matches.first(where: { $0.index == 9 }))
        #expect(abs(zeroMatch.score) < 1e-5)

        let badDecDir = dir.appending(path: "bad_decoder")
        let badMod = PlatonicLatentPrefixModule(config: PlatonicLatentDecoderConfig(latentDim: 4, hiddenDim: 9999, prefixLength: 2))
        try badMod.save(to: badDecDir)
        let decWPerms = try FileManager.default.attributesOfItem(atPath: badDecDir.appending(component: PlatonicLatentPrefixModule.weightsFileName).path)[.posixPermissions] as? Int
        #expect(decWPerms == 0o600)

        let engine = try await TinyModel.engine(.qwen3)
        let fixture = try await Self.makeTinyBankFixture(in: dir, engine: engine)
        let mismatchedMod = PlatonicLatentPrefixModule(
            config: PlatonicLatentDecoderConfig(latentDim: fixture.bridge.textDim, hiddenDim: 9999, prefixLength: 2))
        let mismatchDir = dir.appending(path: "mismatch_decoder")
        try mismatchedMod.save(to: mismatchDir)
        var mismatchReq = PlatonicReasonRequest(bridgePath: fixture.bridgeDir.path, anchorPath: fixture.anchorFile.path, prompt: "Hi", mode: .latentDecoder)
        mismatchReq.decoderPath = mismatchDir.path
        await #expect(throws: BasaltError.self) { _ = try await engine.platonicReason(mismatchReq) }

        #expect(throws: MCPFailure.self) {
            _ = try PlatonicViewSearchRequest(mcp: ["corpusPath": "/tmp/c.txt", "probeAnchorsPath": "/tmp/a.npy"])
        }
        var badClusterReq = PlatonicReasonRequest(bridgePath: "/b", anchorPath: "/a", prompt: "q", mode: .inContext)
        badClusterReq.bankPath = "/bank.txt"
        badClusterReq.eMeansClusters = 0
        #expect(throws: BasaltError.self) { try PlatonicPromptBuilder.validate(badClusterReq) }
        var conflictDec = PlatonicLatentDecoderTrainRequest(textsPath: "/t.jsonl", output: "/out")
        conflictDec.embeddingsPath = "/e.npy"
        conflictDec.jepaAdapterPath = "/a"
        #expect(throws: BasaltError.self) { try PlatonicPromptBuilder.validate(conflictDec) }
        #expect(throws: (any Error).self) {
            _ = try PlatonicFitBridgeSubcommand.parse(["--anchors", "a.npy", "--texts", "t.npy", "--out", "o", "--adapter", "ad"])
        }
        #expect(throws: (any Error).self) {
            _ = try TrainJepaSubcommand.parse(["org/m", "--dataset", "d.jsonl", "--pvs-strategies", "causal"])
        }
    }
}
