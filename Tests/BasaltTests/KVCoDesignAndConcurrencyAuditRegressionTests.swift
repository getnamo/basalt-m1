import Foundation
import Hummingbird
import HummingbirdCore
import HummingbirdTesting
import MLX
import MLXLMCommon
import MLXNN
import NIOCore
import Synchronization
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private actor StreamPauseEngine: InferenceEngine {
    nonisolated let streamPauses: AsyncStream<CheckedContinuation<Void, Never>>
    private let streamPause: AsyncStream<CheckedContinuation<Void, Never>>.Continuation
    private var loadedPath = ""

    init() {
        (streamPauses, streamPause) = AsyncStream.makeStream(of: CheckedContinuation<Void, Never>.self)
    }

    func load(modelPath: String) async throws(BasaltError) {
        loadedPath = modelPath
    }

    var isLoaded: Bool { !loadedPath.isEmpty }

    func generate(request: GenerationRequest) async throws(BasaltError) -> GenerationResponse {
        GenerationResponse(
            generatedText: "ok", promptTokens: 1, completionTokens: 1, tokensPerSecond: 1,
            generationTime: 0.01, timeToFirstToken: 0.01,
            memory: .init(peakBytes: 0, activeBytes: 0, cacheBytes: 0), finishReason: .stop)
    }

    func generateStream(request: GenerationRequest) async throws(BasaltError) -> AsyncStream<StreamChunk> {
        await withCheckedContinuation { streamPause.yield($0) }
        return AsyncStream { $0.finish() }
    }
}

@Suite("Server Lifecycle Audit Regressions (#300)", .serialized, .timeLimit(.minutes(1)))
struct ServerLifecycleAuditRegressionTests {
    @Test("BasaltHTTPServer finishes outbound writers when live server cancels mid-stream")
    func serverCancellationWithBufferedAndStreamingConnections() async throws {
        for _ in 0 ..< 3 {
            let (holdGate, holdGateCont) = AsyncStream<Void>.makeStream()
            let (firstOpened, firstOpenedCont) = AsyncStream<Void>.makeStream()
            let router = Router()
            router.get("/hold") { _, _ in
                let stream = AsyncStream<ByteBuffer> { cont in
                    cont.yield(ByteBuffer(string: "data: ready\n\n"))
                    firstOpenedCont.finish()
                    let watcher = Task {
                        for await _ in holdGate {}
                        cont.finish()
                    }
                    cont.onTermination = { _ in watcher.cancel() }
                }
                return Response(
                    status: .ok,
                    headers: [.contentType: "text/event-stream", .cacheControl: "no-cache"],
                    body: ResponseBody(asyncSequence: stream)
                )
            }
            router.get("/ping") { _, _ in "pong" }

            let app = Application(
                router: router,
                server: BasaltHTTPServer.http1(),
                onServerRunning: { _ in }
            )
            let (cancelledSignal, cancelledCont) = AsyncStream<Void>.makeStream()
            let liveTask = Task {
                try await app.test(.live) { client in
                    let port = try #require(client.port)
                    let session = URLSession.isolated
                    defer {
                        holdGateCont.finish()
                        session.invalidateAndCancel()
                    }
                    let streamTask = Task {
                        let (bytes, _) = try await session.bytes(from: try #require(URL(string: "http://localhost:\(port)/hold")))
                        for try await line in bytes.lines {
                            if line.contains("ready") { break }
                        }
                    }
                    var it = firstOpened.makeAsyncIterator()
                    _ = await it.next()
                    let res = try await client.execute(uri: "/ping", method: .get)
                    #expect(res.status == .ok)
                    cancelledCont.finish()
                    streamTask.cancel()
                    _ = await streamTask.result
                }
            }
            var cancelIt = cancelledSignal.makeAsyncIterator()
            _ = await cancelIt.next()
            liveTask.cancel()
            _ = await liveTask.result
            holdGateCont.finish()
        }
    }

    @Test("Direct server task cancellation with active keep-alive and pending connections does not crash NIOAsyncWriter")
    func directTaskCancelOfBasaltHTTPServer() async throws {
        let (portStream, portCont) = AsyncStream.makeStream(of: Int.self)
        let (openedStream, openedCont) = AsyncStream.makeStream(of: Void.self)
        let router = Router()
        router.get("/hang") { _, _ in
            let stream = AsyncStream<ByteBuffer> { cont in
                cont.yield(ByteBuffer(string: "data: open\n\n"))
                openedCont.yield()
                cont.onTermination = { _ in cont.finish() }
            }
            return Response(status: .ok, headers: [.contentType: "text/event-stream"], body: ResponseBody(asyncSequence: stream))
        }
        let app = Application(
            router: router,
            server: BasaltHTTPServer.http1(),
            configuration: ApplicationConfiguration(address: .hostname("127.0.0.1", port: 0)),
            onServerRunning: { channel in
                if let port = channel.localAddress?.port {
                    portCont.yield(port)
                    portCont.finish()
                }
            }
        )
        let serverTask = Task { try await app.run() }
        var portIt = portStream.makeAsyncIterator()
        let port = try #require(await portIt.next())
        let session = URLSession.isolated
        defer { session.invalidateAndCancel() }
        let clientTask = Task {
            let (bytes, _) = try await session.bytes(from: try #require(URL(string: "http://127.0.0.1:\(port)/hang")))
            for try await _ in bytes.lines { break }
        }
        var openedIt = openedStream.makeAsyncIterator()
        _ = await openedIt.next()
        serverTask.cancel()
        _ = await serverTask.result
        clientTask.cancel()
        _ = await clientTask.result
    }
}

@Suite("KV Co-Design Audit Regressions (#1137, #1141)", .serialized, .timeLimit(.minutes(1)))
struct KVCoDesignAuditRegressionTests {
    @Test("ProbedTokenIterator multi-chunk prefill updates QuantizedKVCache across chunks for Soft-Prompt PEFT")
    func probedIteratorQuantizesMultiChunkCoDesignCache() throws {
        let model = try TinyModel.make(.qwen3HeadDim32)
        let graph = try #require(CoDesignModelGraph(model))
        let cfg = SoftPromptConfig(variant: .promptTuning, length: 2)
        let mod = try SoftPromptModule(hiddenDim: graph.hiddenDim, config: cfg)
        let container = SoftPromptAdapterContainer(
            configuration: SoftPromptForward.makeConfiguration(graph: graph, config: cfg),
            tensors: mod.savedMaterializedArrays().mapValues { PHMAdapterContainer.SavedTensor($0) }
        )
        let runtime = try ClassicPEFTServingRuntime.build(from: container, model: model, hints: nil)
        let tokens = MLXArray((1 ... 10).map(Int32.init)).reshaped(1, 10)
        var exactRef = GenerateParameters(temperature: 0)
        exactRef.prefill.stepSize = 64
        var exactChunk = exactRef
        exactChunk.prefill.stepSize = 4

        var exactRefIter = try ProbedTokenIterator(
            input: LMInput(tokens: tokens), model: model, cache: try model.newCache(parameters: exactRef),
            state: nil, decoding: DecodingSettings(processor: nil, parameters: exactRef), classicPEFT: runtime
        )
        var exactChunkIter = try ProbedTokenIterator(
            input: LMInput(tokens: tokens), model: model, cache: try model.newCache(parameters: exactChunk),
            state: nil, decoding: DecodingSettings(processor: nil, parameters: exactChunk), classicPEFT: runtime
        )
        let exactRefOut = (0 ..< 4).compactMap { _ in exactRefIter.next() }
        let exactChunkOut = (0 ..< 4).compactMap { _ in exactChunkIter.next() }
        #expect(exactRefOut.count == 4 && exactChunkOut == exactRefOut)

        var qParams = GenerateParameters(kvBits: 4, kvGroupSize: 32, quantizedKVStart: 2, temperature: 0)
        qParams.prefill.stepSize = 4
        var qChunkIter = try ProbedTokenIterator(
            input: LMInput(tokens: tokens), model: model, cache: try model.newCache(parameters: qParams),
            state: nil, decoding: DecodingSettings(processor: nil, parameters: qParams), classicPEFT: runtime
        )
        let qOut = (0 ..< 4).compactMap { _ in qChunkIter.next() }
        #expect(qOut.count == 4)
        #expect(qChunkIter.cache.allSatisfy { $0 is QuantizedKVCache })
        #expect(qChunkIter.cache.map { $0.offset } == exactRefIter.cache.map { $0.offset })
    }

    @Test("qualityPositions refuses prefix_tuning with quantized KV caches")
    func qualityPositionsRefusesPrefixTuningWithQuantizedKV() async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "pfx-qkv-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let pfxDir = root.appending(component: "pfx")
        let model = try TinyModel.make(.qwen3HeadDim32)
        let graph = try #require(CoDesignModelGraph(model))
        let cfg = SoftPromptConfig(variant: .prefixTuning, length: 2)
        let mod = try PrefixTuningModule(graph: graph, config: cfg)
        try SoftPromptAdapterContainer.save(
            configuration: SoftPromptForward.makeConfiguration(graph: graph, config: cfg),
            module: mod, to: pfxDir
        )

        var engineCfg = EngineConfiguration.standard
        engineCfg.promptCacheBytes = 0
        engineCfg.kvPrecision = .q4
        engineCfg.quantizedKVStart = 0
        let engine = MLXInferenceEngine(engineCfg)
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen3"),
            model: model, processor: ByteInputProcessor(), tokenizer: ByteTokenizer()
        )))
        try await engine.loadAdapters(["pfx": pfxDir])
        try await engine.useAdapter("pfx")
        let row = QualityReferenceRow(
            id: "q-pfx", model: "tiny-qwen3", revision: "main", tokenizerSha: "s",
            promptTokens: [1, 2, 3], continuationTokens: [4, 5],
            topkIds: [[4, 1], [5, 2]], topkLogprobs: [[-0.5, -1.0], [-0.5, -1.0]], tokenLogprob: [-0.5, -0.5]
        )
        await #expect(throws: BasaltError.self) {
            _ = try await engine.qualityPositions(row)
        }
    }

    @Test("PromptCacheTree keeps combined regular and Shared-A bytes within byteBudget")
    func promptCacheCombinedBudgetEnforcement() throws {
        let model = try TinyModel.make(.qwen3)
        let basis = SharedALoRASharedBasis(layers: [
            0: SharedALoRALayerBasis(kA: MLXArray.ones([64, 2]), vA: MLXArray.ones([64, 2]))
        ])
        let layers = try SharedALoRAExtractor.captureBasePrefix(
            model: model, tokens: Array(1 ... 12), sharedBasis: basis, hints: nil
        )
        let sharedBytes = layers.reduce(0) { $0 + $1.byteCount }
        let totalBudget = ByteCount(Int64(sharedBytes + sharedBytes / 3))
        var tree = PromptCacheTree(byteBudget: totalBudget)
        tree.storeSharedAPrefix(baseNamespace: "base", fingerprint: basis.sharedAFingerprint, tokens: Array(1 ... 12), layers: layers)
        #expect(tree.sharedABytes <= totalBudget)

        let cache = PromptCache([
            KVCacheSimple(), KVCacheSimple(), KVCacheSimple(), KVCacheSimple()
        ])
        for layer in cache.layers {
            _ = layer.update(keys: MLXArray.ones([1, 2, 10, 16]), values: MLXArray.ones([1, 2, 10, 16]))
        }
        eval(cache.layers.flatMap { $0.innerState() })
        tree.store("reg", tokens: Array(20 ... 29), cache: cache)
        #expect(tree.byteCount + tree.sharedABytes <= totalBudget)
    }

    @Test("GenerationPlan disables MTP, ring shards, speculative lookup, anchors, and cache blend for Classic CoDesign adapters")
    func generationPlanGuardsClassicCoDesignRuntime() {
        let request = GenerationRequest(prompt: "hello").withSpeculativeLookup(true)
        var settings = GenerationPlan.Settings()
        settings.speculativeLookup = true
        settings.capabilities = .unrestricted
        settings.ringShards = 2
        settings.adapterUsesCoDesignRuntime = true
        let facts = GenerationPlan.Facts(
            namespace: "ns", promptTokens: 8, hasMTPDrafter: true,
            blendAvailable: true, modelIsHybrid: false, modelHasRecurrentState: true
        )
        let guarded = GenerationPlan.make(request, settings, facts)
        #expect(guarded.usesClassicCoDesignRuntime)
        #expect(!guarded.drafts && !guarded.speculativeLookup && !guarded.findsAnchors && !guarded.blends)
        #expect(guarded.ringShards == nil && !guarded.batchable)

        settings.adapterUsesCoDesignRuntime = false
        let normal = GenerationPlan.make(request, settings, facts)
        #expect(!normal.usesClassicCoDesignRuntime && normal.speculativeLookup && normal.ringShards != nil)
    }

    @Test("DiffPruning stochasticGate and LoRA-overwrite adapters stay safe on 512 KB cooperative stacks after deep lazy draws")
    func diffPruningAndLoRAOverwriteSafeOnCoopStack() async throws {
        let base = Linear(16, 16)
        eval(base)
        for _ in 0 ..< 400 {
            let zeroA = MLXArray.zeros([16, 2], dtype: .float32)
            let zeroB = MLXArray.zeros([2, 16], dtype: .float32)
            let wrapped = EditOpExecutor.wrapRankOne(base: base, loraA: zeroA, loraB: zeroB, scale: 1.0)
            eval(wrapped)
        }
        let isolatedLoss: Float = await Task { @concurrent in
            let isolatedFrozen = Linear(16, 16)
            isolatedFrozen.freeze()
            let probe = Linear(16, 16)
            let x = MLXArray.ones([2, 16], dtype: .float32)
            let vg = valueAndGrad(model: probe) { mod, arrays in
                [MLX.mean(mod(isolatedFrozen(arrays[0])).square())]
            }
            let (vals, _) = vg(probe, [x])
            eval(vals)
            return vals[0].item(Float.self)
        }.value
        #expect(isolatedLoss.isFinite)

        let (softPrompt, prefixMod, phm, moe, fedmed, rewardHead) = try (
            SoftPromptModule(hiddenDim: 16, config: SoftPromptConfig(variant: .pTuning, length: 2, reparamHiddenDim: 8)),
            PrefixTuningModule(
                graph: ClassicPEFTCompatibility.validateCoDesignSupport(model: try TinyModel.make(.qwen3Small), hints: nil, methodLabel: "prefix_tuning"),
                config: SoftPromptConfig(variant: .prefixTuning, length: 2, reparamHiddenDim: 8)
            ),
            PHMLinear(16, 16, hypercomplexDim: 4),
            MoELoRALinear(linear: base, config: MoELoRAConfig(rank: 2, numExperts: 2, topK: 1, scale: 2.0)),
            FedMedLoRALinear(linear: base, rank: 2, scale: 2.0, gateAlpha: 0.5),
            ScalarProjectionHead(inputDim: 16, hiddenDim: 8)
        )
        _ = (softPrompt.materializedPrompt().shape, prefixMod.savedMaterializedArrays().count, phm.shape, moe.shape, fedmed.shape, rewardHead(MLXArray.ones([1, 16])).shape)

        for _ in 0 ..< 1500 {
            _ = MLXRandom.uniform(low: Float(-0.1), high: Float(0.1), [4, 4])
        }
        let lossValue: Float = try await Task { @concurrent in
            let innerBase = Linear(16, 16)
            let diff = try DiffPruningLinear(linear: innerBase, config: SparseWeightConfig(kind: .diffPruning, scale: 1.0))
            eval(diff)
            diff.train(true)
            let x = MLXArray.ones([2, 16], dtype: .float32)
            let vg = valueAndGrad(model: diff) { mod, arrays in
                let out = mod(arrays[0])
                return [MLX.mean(out * out)]
            }
            let (vals, _) = vg(diff, [x])
            eval(vals)
            return vals[0].item(Float.self)
        }.value
        #expect(lossValue.isFinite)
    }
}

@Suite("Concurrency & Reentrancy Audit Regressions (#300)", .serialized, .timeLimit(.minutes(1)))
struct ConcurrencyReentrancyAuditRegressionTests {
    @Test("ModelOrchestratorActor.performStream shields release and telemetry when stream setup is cancelled")
    func performStreamCancelReleasesResourcesCleanly() async throws {
        let engine = StreamPauseEngine()
        let telemetry = TelemetryTracker()
        let orchestrator = ModelOrchestratorActor(
            engine: engine, telemetry: telemetry, gate: GenerationGate(maxConcurrent: 1)
        )
        try await orchestrator.loadModel(path: "m")
        var pauses = engine.streamPauses.makeAsyncIterator()
        let streamTask = Task {
            try await orchestrator.generateStream(request: GenerationRequest(prompt: "hello", maxTokens: 8))
        }
        let continuation = try #require(await pauses.next())
        streamTask.cancel()
        continuation.resume()
        let result = await streamTask.result
        if case .success = result {
            Issue.record("expected stream setup to fail after cancellation")
        }
        #expect(await orchestrator.gate.inFlight == 0)
        #expect(await orchestrator.gate.checkInvariants(idle: true) == [])
        #expect(await orchestrator.kvReservations.isEmpty)
        #expect(await telemetry.snapshot().activeRequests == 0)
    }

    @Test("ClusterWorkerNodeActor and LoopbackPeerNodeActor reject stale frames when disconnected across await")
    func clusterNodeRejectsFrameAfterDisconnectAcrossAwait() async throws {
        let secret = "0123456789abcdef0123456789abcdef"
        let buildSmallModel: @Sendable () throws -> any LanguageModel = {
            let model = try TinyModel.make(.qwen3Small)
            _ = try MLXInferenceEngine.attachLoRA(to: model, rank: 4, scale: 8.0)
            return model
        }
        let computeGate = LoopbackComputeGate()
        try await computeGate.registerRank(peerId: "w0", buildModel: buildSmallModel)

        let (pauseStream, pauseCont) = AsyncStream<CheckedContinuation<Void, Never>>.makeStream()
        await computeGate.setExecuteHook {
            await withCheckedContinuation { pauseCont.yield($0) }
        }
        let worker = ClusterWorkerNodeActor(
            identity: try .generate(peerId: "w0"),
            secret: secret, expectedRunId: "run-epoch", computeGate: computeGate
        )
        let coord = try ClusterFrameAuth.NodeIdentity.generate(peerId: "coord")
        let challenge = try ClusterFrameAuth.makeChallenge(runId: "run-epoch", challenger: coord, secret: secret)
        let accept = try await worker.handleHandshake(challenge)
        let sessionKey = try ClusterFrameAuth.finalizeHandshake(challenge: challenge, accept: accept, secret: secret)
        let payload = try JSONEncoder().encode(ClusterWorkRequest.syncSharedParameters(federatedMode: nil, parameters: [:]))
        let frame = try ClusterFrameAuth.sealFrame(kind: .tensor, epoch: 0, sequence: 1, payload: payload, sessionKey: sessionKey)

        var pauses = pauseStream.makeAsyncIterator()
        let frameTask = Task { try await worker.handleFrame(frame) }
        let cont = try #require(await pauses.next())
        try await worker.handleDisconnect(peerId: "w0")
        cont.resume()
        await #expect(throws: ClusterError.unauthenticatedPeer(peerId: "w0")) {
            _ = try await frameTask.value
        }

        let peer = LoopbackPeerNodeActor(identity: try .generate(peerId: "p0"), secret: secret, computeGate: computeGate)
        try await computeGate.registerRank(peerId: "p0", buildModel: buildSmallModel)
        let pChallenge = try ClusterFrameAuth.makeChallenge(runId: "run-epoch-2", challenger: coord, secret: secret)
        let pAccept = try await peer.handleHandshake(pChallenge)
        let pKey = try ClusterFrameAuth.finalizeHandshake(challenge: pChallenge, accept: pAccept, secret: secret)
        let pFrame = try ClusterFrameAuth.sealFrame(kind: .tensor, epoch: 0, sequence: 1, payload: payload, sessionKey: pKey)
        let pTask = Task { try await peer.handleFrame(pFrame) }
        let pCont = try #require(await pauses.next())
        await peer.markDisconnected()
        pCont.resume()
        await #expect {
            _ = try await pTask.value
        } throws: { error in
            if case ClusterError.peerDisconnected = error { true } else { false }
        }
    }

    @Test("AdapterSteps shields StepLease.leave when training task is cancelled")
    func adapterStepsShieldsLeaveOnCancel() async throws {
        let engine = try await TinyModel.engine(.qwen3Small)
        let leftTickets = Mutex<[Int]>([])
        let leaveObservedCancel = Mutex(false)
        let lease = StepLease(
            enter: { 42 },
            leave: { ticket in
                leaveObservedCancel.withLock { $0 = Task.isCancelled }
                leftTickets.withLock { $0.append(ticket) }
            }
        )
        let steps = try await engine.adapterSteps(layers: nil, rank: 2, lease: lease, what: "shielded-test")
        try await steps.read { _ in
            withUnsafeCurrentTask { $0?.cancel() }
        }
        #expect(leftTickets.withLock { $0 } == [42])
        #expect(!leaveObservedCancel.withLock { $0 })
    }

    @Test("PatchKV residual cache clears across applyDelta and useAdapter")
    func patchKVResidualsClearedOnDeltaAndAdapterSwitch() async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "patch-inval-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        var cfg = EngineConfiguration.standard
        cfg.promptCacheBytes = 0
        cfg.kvPrecision = .q4
        cfg.quantizedKVStart = 0
        cfg.peftKVCoDesign = PEFTKVCoDesignConfig(patchKV: PatchKVConfig(ridgeLambda: 1e-3, patchRank: 8))
        let engine = MLXInferenceEngine(cfg)
        await engine.attach(try TinyModel.container(.qwen3HeadDim32))

        let row = QualityReferenceRow(
            id: "q-patch", model: "tiny-qwen3", revision: "main", tokenizerSha: "s",
            promptTokens: [1, 2, 3, 4, 5, 6, 7, 8], continuationTokens: [9, 10],
            topkIds: [[9, 1], [10, 2]], topkLogprobs: [[-0.5, -1.0], [-0.5, -1.0]], tokenLogprob: [-0.5, -0.5]
        )
        _ = try await engine.qualityPositions(row)
        #expect(await !engine.modelFacts.patchKVResiduals.isEmpty)

        let info = try await engine.applyDelta(WeightDelta(tensor: "model.norm.weight", slice: [0 ..< 4], values: [0.05]))
        #expect(await engine.modelFacts.patchKVResiduals.isEmpty)
        #expect(try await engine.undoDelta(info.id))

        _ = try await engine.qualityPositions(row)
        #expect(await !engine.modelFacts.patchKVResiduals.isEmpty)

        let adapterDir = root.appending(component: "lora-a")
        try FileManager.default.createDirectory(at: adapterDir, withIntermediateDirectories: true)
        let loraCfg = LoRAConfiguration(
            numLayers: 4, fineTuneType: .lora,
            loraParameters: LoRAConfiguration.LoRAParameters(rank: 2, scale: 1.0, dropout: 0, keys: ["self_attn.k_proj"])
        )
        try JSONEncoder().encode(loraCfg).write(to: adapterDir.appending(component: "adapter_config.json"))
        try MLX.save(arrays: [
            "model.layers.0.self_attn.k_proj.lora_a": MLXArray.zeros([64, 2], dtype: .float32),
            "model.layers.0.self_attn.k_proj.lora_b": MLXArray.zeros([2, 64], dtype: .float32),
        ], url: adapterDir.appending(component: "adapters.safetensors"))

        try await engine.loadAdapters(["lora-a": adapterDir])
        try await engine.useAdapter("lora-a")
        _ = try await engine.qualityPositions(row)
        let keysAfterAdapter = await engine.modelFacts.patchKVResiduals.keys.sorted()
        #expect(keysAfterAdapter.contains(where: { $0.hasSuffix("|lora-a") }))
        try await engine.useAdapter(nil)
        #expect(await engine.modelFacts.patchKVResiduals.isEmpty)
    }
}
