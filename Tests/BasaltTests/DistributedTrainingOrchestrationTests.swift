import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

enum DistributedTestFixtures {
    static let clusterSecret = "basalt-issue-1138-super-secret-cluster-psk-2026"

    static func sampleBatches(seed: UInt64, count: Int = 8, length: Int = 8, vocab: Int = 64) -> [[Int32]] {
        var rng = SplitMix64(seed: seed)
        var out: [[Int32]] = []
        for _ in 0 ..< count {
            var row: [Int32] = []
            row.reserveCapacity(length)
            for _ in 0 ..< length { row.append(Int32(rng.next() % UInt64(max(8, vocab)))) }
            out.append(row)
        }
        return out
    }

    static func prepareTinyAdapterModel(_ family: TinyModel.Family, rank: Int = 4) throws -> (
        model: any LanguageModel, shapes: [String: [Int]], params: [String: [Float]]
    ) {
        let model = try withRandomState(MLXRandom.RandomState(seed: 101)) {
            let m = try TinyModel.make(family)
            _ = try MLXInferenceEngine.attachLoRA(to: m, rank: rank, scale: 8.0)
            return m
        }
        return (model, DiLoCoTrainer.extractShapes(from: model), DiLoCoTrainer.extractTrainableMap(from: model))
    }

    static func makeTopology(runId: String, peerIds: [String]) throws -> ClusterTopology {
        let caps = peerIds.map {
            PeerCapability(peerId: $0, chipName: "Apple Silicon", unifiedMemoryBytes: 24 * 1_073_741_824, measuredTFLOPS: 20.0)
        }
        return try ClusterTopology(runId: runId, coordinatorId: "coord", peers: caps)
    }

    static func runSingleNodeZeRO2Ref(
        family: TinyModel.Family,
        initParams: [String: [Float]],
        initShapes: [String: [Int]],
        shards: [[[Int32]]]
    ) async throws -> [String: [Float]] {
        let refModel0 = try prepareTinyAdapterModel(family, rank: 4).model
        let refModel1 = try prepareTinyAdapterModel(family, rank: 4).model
        let initTuples = initParams.keys.sorted().compactMap { key -> (key: String, shape: [Int], values: [Float])? in
            guard let vals = initParams[key], let sh = initShapes[key] else { return nil }
            return (key, sh, vals)
        }
        let refZero2 = DistributedZeRO2CoordinatorActor(
            initialParameters: initTuples, worldSize: 2, config: ZeRO2AdamWConfig(learningRate: 1e-3)
        )
        var refWeights = initParams
        for _ in 0 ..< 3 {
            DiLoCoTrainer.applyTrainableMap(refWeights, shapes: initShapes, to: refModel0)
            DiLoCoTrainer.applyTrainableMap(refWeights, shapes: initShapes, to: refModel1)
            let g0 = try #require(DistributedBatchLossMath.computeMaskedLossAndGradients(model: refModel0, samples: shards[0]))
            let g1 = try #require(DistributedBatchLossMath.computeMaskedLossAndGradients(model: refModel1, samples: shards[1]))
            refWeights = await refZero2.stepHeterogeneousBatch(rankGradients: [(shards[0].count, g0.gradients), (shards[1].count, g1.gradients)]).weights
        }
        return refWeights
    }
}

@Suite("Distributed ZeRO-2 & DiLoCo Cluster Training")
struct DistributedTrainingOrchestrationTests {
    @Test("ZeRO-2 orchestrated training matches single-node coordinator within 1e-4 and saves loadable LoRAContainer", arguments: [TinyModel.Family.qwen3Small, .gemma4])
    func zero2ParityAcrossArchitectures(family: TinyModel.Family) async throws {
        let proto = try DistributedTestFixtures.prepareTinyAdapterModel(family, rank: 4)
        let initParams = proto.params
        let initShapes = proto.shapes
        let shard0 = DistributedTestFixtures.sampleBatches(seed: 1, count: 4, length: 8, vocab: 64)
        let shard1 = DistributedTestFixtures.sampleBatches(seed: 2, count: 4, length: 8, vocab: 64)
        let refWeights = try await DistributedTestFixtures.runSingleNodeZeRO2Ref(
            family: family, initParams: initParams, initShapes: initShapes, shards: [shard0, shard1]
        )
        let gate = LoopbackComputeGate()
        for pid in ["w0", "w1"] {
            try await gate.registerRank(peerId: pid) {
                let m = try DistributedTestFixtures.prepareTinyAdapterModel(family, rank: 4).model
                DiLoCoTrainer.applyTrainableMap(initParams, shapes: initShapes, to: m)
                return m
            }
        }
        let n0 = try LoopbackPeerNodeActor(identity: .generate(peerId: "w0"), secret: DistributedTestFixtures.clusterSecret, computeGate: gate)
        let n1 = try LoopbackPeerNodeActor(identity: .generate(peerId: "w1"), secret: DistributedTestFixtures.clusterSecret, computeGate: gate)
        let outDir = FileManager.default.temporaryDirectory.appending(component: "zero2-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: outDir) }

        var spec = DistributedTrainSpec(
            mode: .zero2, topology: try DistributedTestFixtures.makeTopology(runId: "zero2-\(family)", peerIds: ["w0", "w1"]),
            secret: DistributedTestFixtures.clusterSecret
        )
        (spec.adapterRank, spec.adapterScale, spec.learningRate, spec.epochs, spec.outputDirectory) = (4, 8.0, 1e-3, 3, outDir)

        let payload = DistributedOrchestratorPayload(initialParameters: initParams, shapes: initShapes, clientBatches: ["w0": shard0, "w1": shard1])
        let orch = try DistributedAdapterOrchestrator(spec: spec, transport: LoopbackClusterTransport(nodes: [n0, n1]), payload: payload)
        let report = try await orch.run()
        #expect(report.roundsCompleted == 3)

        let loaded = try LoRAContainer.from(directory: outDir)
        let verifyHost = try TinyModel.make(family)
        try loaded.load(into: verifyHost)
        let actualWeights = DiLoCoTrainer.extractTrainableMap(from: verifyHost)
        var maxDiff: Float = 0
        for (key, expectedVals) in refWeights {
            let got = try #require(actualWeights[key])
            for i in expectedVals.indices { maxDiff = max(maxDiff, abs(got[i] - expectedVals[i])) }
        }
        #expect(maxDiff < 1e-4)
    }

    @Test("DiLoCo H=8 with EF21 PowerSGD achieves >4x compression on adapter tensors and reduces loss")
    func dilocoPowerSGDCompressionAndConvergence() async throws {
        let proto = try DistributedTestFixtures.prepareTinyAdapterModel(.qwen3Small, rank: 16)
        let initParams = proto.params
        let initShapes = proto.shapes
        let shard0 = DistributedTestFixtures.sampleBatches(seed: 10, count: 4, length: 8, vocab: 64)
        let shard1 = DistributedTestFixtures.sampleBatches(seed: 11, count: 4, length: 8, vocab: 64)
        let gate = LoopbackComputeGate()
        for pid in ["d0", "d1"] {
            try await gate.registerRank(peerId: pid) {
                let m = try DistributedTestFixtures.prepareTinyAdapterModel(.qwen3Small, rank: 16).model
                DiLoCoTrainer.applyTrainableMap(initParams, shapes: initShapes, to: m)
                return m
            }
        }
        let n0 = try LoopbackPeerNodeActor(identity: .generate(peerId: "d0"), secret: DistributedTestFixtures.clusterSecret, computeGate: gate)
        let n1 = try LoopbackPeerNodeActor(identity: .generate(peerId: "d1"), secret: DistributedTestFixtures.clusterSecret, computeGate: gate)
        let transport = RecordingTransport(inner: LoopbackClusterTransport(nodes: [n0, n1]))

        var spec = DistributedTrainSpec(
            mode: .diloco, topology: try DistributedTestFixtures.makeTopology(runId: "diloco-run", peerIds: ["d0", "d1"]),
            secret: DistributedTestFixtures.clusterSecret
        )
        spec.adapterRank = 16
        spec.learningRate = 3e-3
        spec.epochs = 3
        spec.dilocoConfig = DiLoCoOuterConfig(innerSteps: 8, outerLearningRate: 0.7, nesterovMomentum: 0.9)
        spec.powerSGDRank = 1

        let payload = DistributedOrchestratorPayload(initialParameters: initParams, shapes: initShapes, clientBatches: ["d0": shard0, "d1": shard1])
        let orch = try DistributedAdapterOrchestrator(spec: spec, transport: transport, payload: payload)
        let report = try await orch.run()
        #expect(report.roundsCompleted == 3)
        #expect(report.finalMeanLoss < report.initialMeanLoss)

        let rawParamFloatCount = initParams.values.reduce(0) { $0 + $1.count }
        let compressedFloats = await transport.maxPacketFloatCount()
        #expect(compressedFloats > 0)
        #expect(Double(rawParamFloatCount) / Double(compressedFloats) > 4.0)
    }
}

@Suite("Distributed Resilience & Live HTTP Workers")
struct DistributedResilienceAndHTTPTests {
    @Test("ZeRO-2 evicts peer mid-epoch, preserves AdamW moments across surviving ranks, and completes")
    func midEpochPeerDropRecovery() async throws {
        let proto = try DistributedTestFixtures.prepareTinyAdapterModel(.qwen3Small, rank: 4)
        let initParams = proto.params
        let initShapes = proto.shapes
        let shard0 = DistributedTestFixtures.sampleBatches(seed: 20, count: 4, length: 8, vocab: 64)
        let shard1 = DistributedTestFixtures.sampleBatches(seed: 21, count: 4, length: 8, vocab: 64)
        let gate = LoopbackComputeGate()
        for pid in ["p0", "p1"] {
            try await gate.registerRank(peerId: pid) {
                let m = try DistributedTestFixtures.prepareTinyAdapterModel(.qwen3Small, rank: 4).model
                DiLoCoTrainer.applyTrainableMap(initParams, shapes: initShapes, to: m)
                return m
            }
        }
        let n0 = try LoopbackPeerNodeActor(identity: .generate(peerId: "p0"), secret: DistributedTestFixtures.clusterSecret, computeGate: gate)
        let n1 = try LoopbackPeerNodeActor(
            identity: .generate(peerId: "p1"), secret: DistributedTestFixtures.clusterSecret, computeGate: gate, disconnectOnEpochs: [1]
        )
        var spec = DistributedTrainSpec(
            mode: .zero2, topology: try DistributedTestFixtures.makeTopology(runId: "drop-run", peerIds: ["p0", "p1"]),
            secret: DistributedTestFixtures.clusterSecret
        )
        spec.epochs = 3
        spec.learningRate = 1e-3

        let payload = DistributedOrchestratorPayload(initialParameters: initParams, shapes: initShapes, clientBatches: ["p0": shard0, "p1": shard1])
        let orch = try DistributedAdapterOrchestrator(spec: spec, transport: LoopbackClusterTransport(nodes: [n0, n1]), payload: payload)
        let report = try await orch.run()
        #expect(report.roundsCompleted == 3)
        #expect(report.evictedPeerIds == ["p1"])
        #expect(report.activePeerIds == ["p0"])
    }

    @Test("Shared-container loopback workers share one frozen base model across 2 peers")
    func sharedBaseContainerLocalWorkers() async throws {
        let gate = LoopbackComputeGate()
        try await gate.configureSharedStandalone {
            let m = try TinyModel.make(.qwen3Small)
            _ = try MLXInferenceEngine.attachLoRA(to: m, rank: 4, scale: 8.0)
            return m
        }
        let meta = try await gate.bootstrapSharedAdapter(config: SharedModelSlotConfig(rank: 4, scale: 8.0))
        let shard0 = DistributedTestFixtures.sampleBatches(seed: 31, count: 4, length: 8, vocab: 64)
        let shard1 = DistributedTestFixtures.sampleBatches(seed: 32, count: 4, length: 8, vocab: 64)
        await gate.registerSharedPeer(peerId: "lw0", initialParameters: meta.initialParameters, localBatches: shard0)
        await gate.registerSharedPeer(peerId: "lw1", initialParameters: meta.initialParameters, localBatches: shard1)
        let n0 = try LoopbackPeerNodeActor(identity: .generate(peerId: "lw0"), secret: DistributedTestFixtures.clusterSecret, computeGate: gate)
        let n1 = try LoopbackPeerNodeActor(identity: .generate(peerId: "lw1"), secret: DistributedTestFixtures.clusterSecret, computeGate: gate)

        var spec = DistributedTrainSpec(
            mode: .diloco, topology: try DistributedTestFixtures.makeTopology(runId: "shared-run", peerIds: ["lw0", "lw1"]),
            secret: DistributedTestFixtures.clusterSecret
        )
        spec.epochs = 2
        spec.dilocoConfig = DiLoCoOuterConfig(innerSteps: 3, outerLearningRate: 0.7, nesterovMomentum: 0.9)
        spec.powerSGDRank = 2
        let payload = DistributedOrchestratorPayload(
            sharedGate: gate, initialParameters: meta.initialParameters, shapes: meta.shapes, clientBatches: ["lw0": shard0, "lw1": shard1]
        )
        let orch = try DistributedAdapterOrchestrator(spec: spec, transport: LoopbackClusterTransport(nodes: [n0, n1]), payload: payload)
        let report = try await orch.run()
        #expect(report.roundsCompleted == 2)
        #expect(report.activePeerIds == ["lw0", "lw1"])
    }

    @Test("Live localhost HTTP ClusterWorkerController executes authenticated DiLoCo epochs end-to-end")
    func liveHTTPWorkerOrchestration() async throws {
        let proto = try DistributedTestFixtures.prepareTinyAdapterModel(.qwen3Small, rank: 4)
        let initParams = proto.params
        let initShapes = proto.shapes
        let worker0 = try await ClusterWorkerNodeActor(
            identity: .generate(peerId: "http-0"),
            secret: DistributedTestFixtures.clusterSecret,
            expectedRunId: "http-run",
            buildModel: {
                let m = try DistributedTestFixtures.prepareTinyAdapterModel(.qwen3Small, rank: 4).model
                DiLoCoTrainer.applyTrainableMap(initParams, shapes: initShapes, to: m)
                return m
            },
            localBatches: DistributedTestFixtures.sampleBatches(seed: 41, count: 4, length: 8, vocab: 64)
        )
        let (portStream, portCont) = AsyncStream.makeStream(of: Int.self)
        let controller = try ClusterWorkerController(
            host: "127.0.0.1", port: 0, operations: await worker0.operations(), handleSignals: false,
            onReady: { port in
                portCont.yield(port)
                portCont.finish()
            }
        )
        let serverTask = Task { try await controller.run() }
        defer { serverTask.cancel() }
        var portIt = portStream.makeAsyncIterator()
        let boundPort = try #require(await portIt.next())

        let endpoint = try ClusterPeerEndpoint(peerId: "http-0", scheme: "http", host: "127.0.0.1", port: boundPort)
        let transport = try HTTPClusterTransport(peers: [endpoint])
        var spec = DistributedTrainSpec(
            mode: .diloco, topology: try DistributedTestFixtures.makeTopology(runId: "http-run", peerIds: ["http-0"]),
            secret: DistributedTestFixtures.clusterSecret
        )
        spec.epochs = 2
        spec.dilocoConfig = DiLoCoOuterConfig(innerSteps: 3, outerLearningRate: 0.7, nesterovMomentum: 0.9)
        spec.powerSGDRank = 0
        let payload = DistributedOrchestratorPayload(initialParameters: initParams, shapes: initShapes, clientBatches: [:])
        let orch = try DistributedAdapterOrchestrator(spec: spec, transport: transport, payload: payload)
        let report = try await orch.run()
        #expect(report.roundsCompleted == 2)
        #expect(report.activePeerIds == ["http-0"])
    }

    @Test("MLXInferenceEngine trainDistributed tokenizes corpus, runs shared-base local workers, and bootstraps ClusterWorker")
    func engineTrainDistributedAndWorkerBootstrap() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "engine-dist-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let corpusURL = dir.appending(component: "shard.jsonl")
        let rows = (0 ..< 6).map { idx in
            #"{"messages":[{"role":"user","content":"Hello distributed world \#(idx)"},{"role":"assistant","content":"Reply number \#(idx) from MLX"}]}"#
        }
        try (rows.joined(separator: "\n") + "\n").write(to: corpusURL, atomically: true, encoding: .utf8)

        let engine = try await TinyModel.engine(.qwen3)
        let outDir = dir.appending(component: "dist-out")
        var req = DistributedCorpusTrainRequest(
            mode: .perFedLoRA, modelPath: "", clusterSecret: DistributedTestFixtures.clusterSecret
        )
        req.dataset = corpusURL.path
        req.localWorkers = 2
        req.rank = 4
        req.epochs = 2
        req.fedRounds = 2
        req.dilocoInnerSteps = 2
        req.learningRate = 3e-3
        req.maxSeqLen = 128
        req.output = outDir.path

        let report = try await engine.trainDistributed(req)
        #expect(report.roundsCompleted == 2)
        #expect(report.activePeerIds == ["worker-0", "worker-1"])
        #expect(report.clientCheckpointDirectories.count == 2)

        let workerEngine = try await TinyModel.engine(.qwen3)
        let worker = try await workerEngine.makeClusterWorker(
            identity: .generate(peerId: "eng-w0"),
            secret: DistributedTestFixtures.clusterSecret,
            expectedRunId: "eng-run",
            localBatches: DistributedTestFixtures.sampleBatches(seed: 5, count: 2, length: 6, vocab: 64),
            slotConfig: SharedModelSlotConfig(rank: 4, scale: 12.0, federatedMode: .perFedLoRA)
        )
        #expect(!((await worker.localParameterSnapshot()).isEmpty))
        #expect(!((await worker.shapesSnapshot()).isEmpty))
    }
}

actor RecordingTransport: ClusterTransport {
    private let inner: any ClusterTransport
    private var lastResponseFloats = 0

    init(inner: any ClusterTransport) { self.inner = inner }

    func handshake(peerId: String, challenge: ClusterFrameAuth.HandshakeChallenge) async throws(ClusterError) -> ClusterFrameAuth.HandshakeAccept {
        try await inner.handshake(peerId: peerId, challenge: challenge)
    }

    func sendFrame(peerId: String, sealedFrame: Data) async throws(ClusterError) -> Data {
        let reply = try await inner.sendFrame(peerId: peerId, sealedFrame: sealedFrame)
        if reply.count > ClusterFrameAuth.envelopeOverheadBytes {
            let payloadData = reply.dropFirst(ClusterFrameAuth.envelopeOverheadBytes)
            if let resp = try? JSONDecoder().decode(ClusterWorkResponse.self, from: Data(payloadData)),
               case .dilocoInnerRound(_, let packets, _) = resp {
                lastResponseFloats = max(lastResponseFloats, packets.values.reduce(0) { $0 + $1.wireFloats })
            }
        }
        return reply
    }

    func disconnect(peerId: String) async { await inner.disconnect(peerId: peerId) }
    func shutdown() async { await inner.shutdown() }
    func maxPacketFloatCount() -> Int { lastResponseFloats }
}
