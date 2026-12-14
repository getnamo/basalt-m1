import ArgumentParser
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

enum FederatedTestHelper {
    static let secret = "basalt-federated-privacy-cluster-psk-2026"

    static func clientPatternBatch(tokenOffset: Int32, count: Int = 6) -> [[Int32]] {
        var rows: [[Int32]] = []
        for idx in 0 ..< count {
            let base = (tokenOffset + Int32(idx)) % 40 + 4
            rows.append([base, base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base + 7])
        }
        return rows
    }

    static func assertPerFedClientsDivergeAndBeatBaseline(
        report: DistributedTrainReport,
        client0Batch: [[Int32]]
    ) throws {
        let c0Dir = try #require(report.clientCheckpointDirectories["client-0"])
        let c1Dir = try #require(report.clientCheckpointDirectories["client-1"])
        let c0Container = try LoRAContainer.from(directory: URL(fileURLWithPath: c0Dir))
        let c1Container = try LoRAContainer.from(directory: URL(fileURLWithPath: c1Dir))

        let c0Map = Dictionary(uniqueKeysWithValues: c0Container.parameters.flattened())
        let c1Map = Dictionary(uniqueKeysWithValues: c1Container.parameters.flattened())
        var sharedADiff: Float = 0
        var privateBDiff: Float = 0
        for (key, a0) in c0Map where key.hasSuffix(".lora_a") {
            let a1 = try #require(c1Map[key])
            sharedADiff = max(sharedADiff, MLX.abs(a0.asType(.float32) - a1.asType(.float32)).max().item(Float.self))
        }
        for (key, b0) in c0Map where key.hasSuffix(".lora_b") {
            let b1 = try #require(c1Map[key])
            privateBDiff = max(privateBDiff, MLX.abs(b0.asType(.float32) - b1.asType(.float32)).max().item(Float.self))
        }
        #expect(sharedADiff < 1e-6)
        #expect(privateBDiff > 1e-5)

        let baselineHost = try withRandomState(MLXRandom.RandomState(seed: 77)) { try TinyModel.make(.qwen3Small) }
        let baseLoss0 = DiLoCoTrainer.evaluateMeanCE(model: baselineHost, batch: client0Batch)
        let personalizedHost = try withRandomState(MLXRandom.RandomState(seed: 77)) { try TinyModel.make(.qwen3Small) }
        try c0Container.load(into: personalizedHost)
        let personalizedLoss0 = DiLoCoTrainer.evaluateMeanCE(model: personalizedHost, batch: client0Batch)
        #expect(personalizedLoss0 < baseLoss0)
        #expect(SharedALoRAExtractor.extract(from: c0Container, name: "client-0") != nil)
    }

    static func verifyFedMedLogitEquivalence(
        report: DistributedTrainReport,
        med0Params: [String: [Float]],
        shapes: [String: [Int]]
    ) throws {
        #expect(!med0Params.isEmpty)
        let dualHost = try TinyModel.make(.qwen3Small)
        _ = try FedMedLoRAAttachment.attach(to: dualHost, rank: 4, scale: 10.0, gateAlpha: 0.4)
        DiLoCoTrainer.applyTrainableMap(med0Params, shapes: shapes, to: dualHost)
        let exportedDual = try FedMedLoRAAttachment.exportMergedContainer(from: dualHost, rank: 4, scale: 10.0, numLayers: 2)
        #expect(exportedDual.configuration.loraParameters.rank == 8)
        let directMergeHost = try TinyModel.make(.qwen3Small)
        try exportedDual.load(into: directMergeHost)

        let c0Dir = try #require(report.clientCheckpointDirectories["med-0"])
        let loadedMerged = try LoRAContainer.from(directory: URL(fileURLWithPath: c0Dir))
        let expMap = Dictionary(uniqueKeysWithValues: exportedDual.parameters.flattened())
        let loadMap = Dictionary(uniqueKeysWithValues: loadedMerged.parameters.flattened())
        #expect(Set(expMap.keys) == Set(loadMap.keys))
        var maxParamDiff: Float = 0
        for (k, ev) in expMap {
            let lv = try #require(loadMap[k])
            maxParamDiff = max(maxParamDiff, MLX.abs(ev.asType(.float32) - lv.asType(.float32)).max().item(Float.self))
        }
        #expect(maxParamDiff < 1e-5)

        let mergeHost = try TinyModel.make(.qwen3Small)
        try loadedMerged.load(into: mergeHost)

        let probeTokens = MLXArray([Int32](arrayLiteral: 3, 7, 11, 15), [1, 4])
        let logitsDual = dualHost(LMInput.Text(tokens: probeTokens), cache: nil, state: nil).logits
        let logitsDirect = directMergeHost(LMInput.Text(tokens: probeTokens), cache: nil, state: nil).logits
        let logitsMerged = mergeHost(LMInput.Text(tokens: probeTokens), cache: nil, state: nil).logits
        eval(logitsDual, logitsDirect, logitsMerged)
        #expect(MLX.abs(logitsDual.asType(.float32) - logitsDirect.asType(.float32)).max().item(Float.self) < 1e-4)
        #expect(MLX.abs(logitsDual.asType(.float32) - logitsMerged.asType(.float32)).max().item(Float.self) < 1e-4)
    }
}

@Suite("Per-FedLoRA & FedMed-LoRA Wire Privacy")
struct PerFedLoRAPrivacyTests {
    @Test("PerFedLoRAAggregator enforces wire privacy keys and performs sample-weighted aggregation")
    func aggregatorEnforcesPrivacyKeysAndWeighting() throws {
        let anchor = ["model.layers.0.self_attn.q_proj.lora_a": [Float](repeating: 0, count: 16)]
        let shapes = ["model.layers.0.self_attn.q_proj.lora_a": [4, 4]]
        let cfg = PerFedLoRAConfig(mode: .perFedLoRA, rounds: 3, innerSteps: 2, fedProxMu: 0.05, powerSGDRank: 2)
        var aggregator = PerFedLoRAAggregator()

        let leakContrib = ClientAggregationContribution(
            peerId: "bad-client", sampleCount: 4,
            sharedParameters: [
                "model.layers.0.self_attn.q_proj.lora_a": [Float](repeating: 1, count: 16),
                "model.layers.0.self_attn.q_proj.lora_b": [Float](repeating: 9, count: 16),
            ]
        )
        #expect(throws: ClusterError.self) {
            _ = try aggregator.aggregate(globalAnchor: anchor, shapes: shapes, contributions: [leakContrib], config: cfg)
        }

        let c0 = ClientAggregationContribution(
            peerId: "c0", sampleCount: 8, sharedParameters: ["model.layers.0.self_attn.q_proj.lora_a": [Float](repeating: 1.0, count: 16)]
        )
        let c1 = ClientAggregationContribution(
            peerId: "c1", sampleCount: 2, sharedParameters: ["model.layers.0.self_attn.q_proj.lora_a": [Float](repeating: 6.0, count: 16)]
        )
        var noCompress = cfg
        noCompress.powerSGDRank = 0
        let weighted = try aggregator.aggregate(globalAnchor: anchor, shapes: shapes, contributions: [c0, c1], config: noCompress)
        let avg = try #require(weighted.updatedGlobal["model.layers.0.self_attn.q_proj.lora_a"])
        #expect(abs(avg[0] - 2.0) < 1e-5)

        let penalty = PerFedLoRAAggregator.fedProxPenalty(local: ["a": [2, 2]], anchor: ["a": [0, 0]], mu: 0.5)
        #expect(abs(penalty - 2.0) < 1e-5)
    }

    @Test("3 non-IID Per-FedLoRA clients transmit zero lora_b bytes, keep identical shared A, personalize B_k, and beat baseline")
    func threeClientPerFedLoRAWirePrivacyAndPersonalization() async throws {
        let gate = LoopbackComputeGate()
        try await gate.configureSharedStandalone {
            try withRandomState(MLXRandom.RandomState(seed: 77)) {
                let model = try TinyModel.make(.qwen3Small)
                _ = try MLXInferenceEngine.attachLoRA(to: model, rank: 4, scale: 12.0)
                return model
            }
        }
        let meta = try await gate.bootstrapSharedAdapter(config: SharedModelSlotConfig(rank: 4, scale: 12.0, federatedMode: .perFedLoRA))
        let clientData: [String: [[Int32]]] = [
            "client-0": FederatedTestHelper.clientPatternBatch(tokenOffset: 2),
            "client-1": FederatedTestHelper.clientPatternBatch(tokenOffset: 18),
            "client-2": FederatedTestHelper.clientPatternBatch(tokenOffset: 34),
        ]
        var nodes: [LoopbackPeerNodeActor] = []
        for pid in ["client-0", "client-1", "client-2"] {
            await gate.registerSharedPeer(peerId: pid, initialParameters: meta.initialParameters, localBatches: clientData[pid] ?? [])
            try nodes.append(LoopbackPeerNodeActor(identity: .generate(peerId: pid), secret: FederatedTestHelper.secret, computeGate: gate))
        }
        let auditingTransport = WireAuditingTransport(inner: LoopbackClusterTransport(nodes: nodes))
        let outDir = FileManager.default.temporaryDirectory.appending(component: "perfed-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: outDir) }

        let caps = ["client-0", "client-1", "client-2"].map {
            PeerCapability(peerId: $0, chipName: "Apple Silicon", unifiedMemoryBytes: 24 * 1_073_741_824, measuredTFLOPS: 20.0)
        }
        var spec = DistributedTrainSpec(
            mode: .perFedLoRA, topology: try ClusterTopology(runId: "perfed-run", coordinatorId: "coord", peers: caps), secret: FederatedTestHelper.secret
        )
        (spec.adapterRank, spec.adapterScale, spec.learningRate, spec.outputDirectory) = (4, 12.0, 5e-3, outDir)
        spec.perFedConfig = PerFedLoRAConfig(mode: .perFedLoRA, rounds: 3, innerSteps: 4, fedProxMu: 0.01, powerSGDRank: 0)

        let payload = DistributedOrchestratorPayload(
            sharedGate: gate, initialParameters: meta.initialParameters, shapes: meta.shapes, clientBatches: clientData
        )
        let report = try await DistributedAdapterOrchestrator(spec: spec, transport: auditingTransport, payload: payload).run()
        #expect(report.roundsCompleted == 3)
        #expect(report.finalMeanLoss < report.initialMeanLoss)

        let audit = await auditingTransport.auditResult(for: .perFedLoRA)
        #expect(audit.frameCount > 0 && audit.forbiddenWireKeys.isEmpty && audit.loraBTokenHits == 0)
        try FederatedTestHelper.assertPerFedClientsDivergeAndBeatBaseline(report: report, client0Batch: clientData["client-0"] ?? [])
    }

    @Test("FedMed-LoRA dual-branch keeps local weights off wire and exports exact rank-2r LoRAContainer")
    func fedMedDualBranchAndLoRAContainerRoundTrip() async throws {
        let model = try withRandomState(MLXRandom.RandomState(seed: 88)) {
            let m = try TinyModel.make(.qwen3Small)
            _ = try FedMedLoRAAttachment.attach(to: m, rank: 4, scale: 10.0, gateAlpha: 0.4)
            return m
        }
        let shapes = DiLoCoTrainer.extractShapes(from: model)
        let initParams = DiLoCoTrainer.extractTrainableMap(from: model)
        let gate = LoopbackComputeGate()
        try await gate.configureSharedStandalone {
            let m = try TinyModel.make(.qwen3Small)
            _ = try FedMedLoRAAttachment.attach(to: m, rank: 4, scale: 10.0, gateAlpha: 0.4)
            return m
        }
        for pid in ["med-0", "med-1"] {
            await gate.registerSharedPeer(
                peerId: pid, initialParameters: initParams, localBatches: FederatedTestHelper.clientPatternBatch(tokenOffset: pid == "med-0" ? 4 : 22)
            )
        }
        let n0 = try LoopbackPeerNodeActor(identity: .generate(peerId: "med-0"), secret: FederatedTestHelper.secret, computeGate: gate)
        let n1 = try LoopbackPeerNodeActor(identity: .generate(peerId: "med-1"), secret: FederatedTestHelper.secret, computeGate: gate)
        let auditTransport = WireAuditingTransport(
            inner: LoopbackClusterTransport(nodes: [n0, n1]), snapshotGate: gate, snapshotPeerId: "med-0"
        )
        let outDir = FileManager.default.temporaryDirectory.appending(component: "fedmed-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: outDir) }

        let caps = ["med-0", "med-1"].map {
            PeerCapability(peerId: $0, chipName: "Apple Silicon", unifiedMemoryBytes: 24 * 1_073_741_824, measuredTFLOPS: 20.0)
        }
        var spec = DistributedTrainSpec(
            mode: .fedMedDualBranch, topology: try ClusterTopology(runId: "fedmed-run", coordinatorId: "coord", peers: caps), secret: FederatedTestHelper.secret
        )
        (spec.adapterRank, spec.adapterScale, spec.learningRate, spec.outputDirectory) = (4, 10.0, 4e-3, outDir)
        spec.perFedConfig = PerFedLoRAConfig(
            mode: .fedMedDualBranch, rounds: 2, innerSteps: 3, fedProxMu: 0.0, powerSGDRank: 0, dualBranchGateAlpha: 0.4
        )

        let payload = DistributedOrchestratorPayload(sharedGate: gate, initialParameters: initParams, shapes: shapes, clientBatches: [:])
        let report = try await DistributedAdapterOrchestrator(spec: spec, transport: auditTransport, payload: payload).run()
        #expect(report.roundsCompleted == 2)
        let audit = await auditTransport.auditResult(for: .fedMedDualBranch)
        #expect(audit.frameCount > 0 && audit.forbiddenWireKeys.isEmpty)
        let med0Params = await auditTransport.capturedParameters()
        try FederatedTestHelper.verifyFedMedLogitEquivalence(report: report, med0Params: med0Params, shapes: shapes)
    }

    @Test("QuantizedFedMedLoRALinear trains finite gradients, merges, fuses, and reverts on 4-bit TinyModel")
    func quantizedFedMedLoRAGradientMergeAndRevert() throws {
        let model = try withRandomState(MLXRandom.RandomState(seed: 91)) {
            let m = try TinyModel.make(.qwen3Small)
            MLXNN.quantize(model: m as Module, groupSize: 32, bits: 4, mode: .affine)
            _ = try FedMedLoRAAttachment.attach(to: m, rank: 4, scale: 10.0, gateAlpha: 0.4)
            return m
        }
        let qLayers = (model as Module).namedModules().compactMap { $0.1 as? QuantizedFedMedLoRALinear }
        #expect(!qLayers.isEmpty)
        let tokens = MLXArray([Int32](arrayLiteral: 3, 7, 11, 15), [1, 4])
        let baseOut = model(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits
        eval(baseOut)
        let batch = FederatedTestHelper.clientPatternBatch(tokenOffset: 5, count: 3)
        let loss = DistributedBatchLossMath.trainSingleStep(model: model, optimizer: AdamW(learningRate: 5e-3), samples: batch)
        #expect(loss.isFinite)
        let trainedOut = model(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits
        eval(trainedOut)
        #expect(MLX.abs(trainedOut.asType(.float32) - baseOut.asType(.float32)).max().item(Float.self) > 1e-4)
        let merged = try FedMedLoRAAttachment.exportMergedContainer(from: model, rank: 4, scale: 10.0, numLayers: 2)
        #expect(merged.configuration.loraParameters.rank == 8)
        let q0 = try #require(qLayers.first)
        #expect(q0.fused() is QuantizedLinear)
        #expect(q0.reverted() is QuantizedLinear)
    }
}

@Suite("Remote Worker Output & Consensus Sync")
struct RemoteWorkerSyncAndOutputTests {
    @Test("ClusterCommand.Worker persistWorkerOutputIfNeeded writes valid LoRA and merged FedMed-LoRA directories")
    func clusterWorkerPersistOutputRoundTrip() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "worker-out-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let engine = try await TinyModel.engine(.qwen3)
        let worker = try await engine.makeClusterWorker(
            identity: .generate(peerId: "out-w0"),
            secret: FederatedTestHelper.secret,
            expectedRunId: "out-run",
            localBatches: FederatedTestHelper.clientPatternBatch(tokenOffset: 1, count: 2),
            slotConfig: SharedModelSlotConfig(rank: 4, scale: 10.0, federatedMode: .fedMedDualBranch, dualBranchGateAlpha: 0.4)
        )
        let outDir = dir.appending(component: "saved-fedmed")
        let cmd = try ClusterCommand.Worker.parse([
            "--model", "m", "--cluster-secret", FederatedTestHelper.secret,
            "--rank", "4", "--scale", "10", "--fed-mode", "fedmed-lora", "--fedmed-alpha", "0.4", "--output", outDir.path,
        ])
        await cmd.persistWorkerOutputIfNeeded(worker: worker, fedMode: .fedMedDualBranch)
        let container = try LoRAContainer.from(directory: outDir)
        #expect(container.configuration.loraParameters.rank == 8)

        let loraOut = dir.appending(component: "saved-lora")
        let cmdLora = try ClusterCommand.Worker.parse([
            "--model", "m", "--cluster-secret", FederatedTestHelper.secret, "--rank", "4", "--scale", "10", "--output", loraOut.path,
        ])
        let eng2 = try await TinyModel.engine(.qwen3)
        let w2 = try await eng2.makeClusterWorker(
            identity: .generate(peerId: "out-w1"),
            secret: FederatedTestHelper.secret,
            slotConfig: SharedModelSlotConfig(rank: 4, scale: 10.0)
        )
        await cmdLora.persistWorkerOutputIfNeeded(worker: w2, fedMode: nil)
        let c2 = try LoRAContainer.from(directory: loraOut)
        #expect(c2.configuration.loraParameters.rank == 4)
    }

    @Test("DistributedBatchLossMath pads short sequences >= 10 tokens so Metal SDPA VJP avoids vector kernel on head_dim 64")
    func shortSequenceMetalSDPAVJPGuard() throws {
        let cfgJSON = Data(#"{"hidden_size":128,"num_hidden_layers":1,"intermediate_size":256,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"rms_norm_eps":1e-5,"vocab_size":64,"rope_theta":10000.0,"tie_word_embeddings":false}"#.utf8)
        let cfg = try JSONDecoder().decode(Qwen3Configuration.self, from: cfgJSON)
        let model = try withRandomState(MLXRandom.RandomState(seed: 19)) {
            let m = Qwen3Model(cfg)
            m.train(false)
            _ = try MLXInferenceEngine.attachLoRA(to: m, rank: 2, scale: 8.0)
            return m
        }
        let short = [[Int32(2), Int32(3), Int32(4)]]
        let padded = try #require(DistributedBatchLossMath.padTokenBatch(short))
        #expect(padded.inputs.dim(1) >= 9)
        let res = try #require(DistributedBatchLossMath.computeMaskedLossAndGradients(model: model, samples: short))
        #expect(res.loss.isFinite)
        #expect(!res.gradients.isEmpty)
        let optLoss = DistributedBatchLossMath.trainSingleStep(model: model, optimizer: AdamW(learningRate: 1e-3), samples: short)
        #expect(optLoss.isFinite)
    }

    private static func launchHTTPWorker(_ worker: ClusterWorkerNodeActor) async throws -> (port: Int, task: Task<Void, any Error>) {
        let ops = await worker.operations()
        let (stream, cont) = AsyncStream.makeStream(of: Int.self)
        let controller = try ClusterWorkerController(
            host: "127.0.0.1", port: 0, operations: ops, handleSignals: false,
            onReady: { port in
                cont.yield(port)
                cont.finish()
            }
        )
        let task = Task { try await controller.run() }
        var it = stream.makeAsyncIterator()
        return (try #require(await it.next()), task)
    }

    @Test("Independent HTTP ClusterWorkerNodeActors receive final consensus shared A without leaking B")
    func independentWorkersSyncConsensusSharedA() async throws {
        let initSeed = try DistributedTestFixtures.prepareTinyAdapterModel(.qwen3Small, rank: 4)
        let w0 = try await ClusterWorkerNodeActor(
            identity: .generate(peerId: "remote-0"), secret: FederatedTestHelper.secret,
            buildModel: { try DistributedTestFixtures.prepareTinyAdapterModel(.qwen3Small, rank: 4).model },
            localBatches: FederatedTestHelper.clientPatternBatch(tokenOffset: 1, count: 4)
        )
        let w1 = try await ClusterWorkerNodeActor(
            identity: .generate(peerId: "remote-1"), secret: FederatedTestHelper.secret,
            buildModel: { try DistributedTestFixtures.prepareTinyAdapterModel(.qwen3Small, rank: 4).model },
            localBatches: FederatedTestHelper.clientPatternBatch(tokenOffset: 24, count: 4)
        )
        let h0 = try await Self.launchHTTPWorker(w0)
        let h1 = try await Self.launchHTTPWorker(w1)
        defer { h0.task.cancel(); h1.task.cancel() }
        let endpoints = [
            try ClusterPeerEndpoint(peerId: "remote-0", scheme: "http", host: "127.0.0.1", port: h0.port),
            try ClusterPeerEndpoint(peerId: "remote-1", scheme: "http", host: "127.0.0.1", port: h1.port),
        ]
        let auditingTransport = WireAuditingTransport(inner: try HTTPClusterTransport(peers: endpoints))
        let caps = endpoints.map {
            PeerCapability(peerId: $0.peerId, chipName: "Apple Silicon", unifiedMemoryBytes: 16_000_000_000, measuredTFLOPS: 20)
        }
        var spec = DistributedTrainSpec(mode: .perFedLoRA, topology: try ClusterTopology(runId: "sync-r", coordinatorId: "coord", peers: caps), secret: FederatedTestHelper.secret)
        spec.learningRate = 5e-3
        spec.perFedConfig = PerFedLoRAConfig(mode: .perFedLoRA, rounds: 2, innerSteps: 2, fedProxMu: 0.01, powerSGDRank: 0)
        let shapes = DiLoCoTrainer.extractShapes(from: initSeed.model)
        let payload = DistributedOrchestratorPayload(sharedGate: nil, initialParameters: initSeed.params, shapes: shapes, clientBatches: [:])
        let report = try await DistributedAdapterOrchestrator(spec: spec, transport: auditingTransport, payload: payload).run()
        #expect(report.roundsCompleted == 2)

        let snap0 = await w0.localParameterSnapshot()
        let snap1 = await w1.localParameterSnapshot()
        var maxADiff: Float = 0
        var maxBDiff: Float = 0
        for (key, v0) in snap0 where key.hasSuffix(".lora_a") {
            let v1 = try #require(snap1[key])
            for (a, b) in zip(v0, v1) { maxADiff = max(maxADiff, abs(a - b)) }
        }
        for (key, v0) in snap0 where key.hasSuffix(".lora_b") {
            let v1 = try #require(snap1[key])
            for (a, b) in zip(v0, v1) { maxBDiff = max(maxBDiff, abs(a - b)) }
        }
        #expect(maxADiff < 1e-6 && maxBDiff > 1e-5)

        let audit = await auditingTransport.auditResult(for: .perFedLoRA)
        #expect(audit.frameCount == 12 && audit.forbiddenWireKeys.isEmpty && audit.loraBTokenHits == 0)
    }

    @Test("ClusterWorkerComputeMath syncSharedParameters rejects private lora_b keys under Per-FedLoRA")
    func syncSharedParametersRejectsPrivateKeys() throws {
        let seed = try DistributedTestFixtures.prepareTinyAdapterModel(.qwen3Small, rank: 4)
        let shapes = DiLoCoTrainer.extractShapes(from: seed.model)
        var dummyEF: [String: EF21ResidualState] = [:]
        let badReq = ClusterWorkRequest.syncSharedParameters(
            federatedMode: .perFedLoRA, parameters: ["model.layers.0.lora_b": SerializedTensor.fromFloats([1, 2], shape: [1, 2])]
        )
        let dummyCtx = ClusterWorkerExecutionContext(peerId: "remote-0", params: seed.params, shapes: shapes, fallbackBatches: [])
        #expect(throws: ClusterError.self) {
            _ = try ClusterWorkerComputeMath.executeOnModel(model: seed.model, request: badReq, context: dummyCtx, efByKey: &dummyEF)
        }
    }
}

@Suite("HTTP Cluster Worker Security & Anti-Replay")
struct ClusterWorkerSecurityTests {
    @Test("HTTP ClusterWorkerController refuses wildcard bind and rejects unauthenticated, tampered, and replayed frames")
    func workerSecurityAndBindRefusals() async throws {
        let worker = try await ClusterWorkerNodeActor(
            identity: .generate(peerId: "sec-0"), secret: FederatedTestHelper.secret, expectedRunId: "sec-run",
            buildModel: { try DistributedTestFixtures.prepareTinyAdapterModel(.qwen3Small, rank: 4).model },
            localBatches: FederatedTestHelper.clientPatternBatch(tokenOffset: 1)
        )
        let ops = await worker.operations()
        #expect(throws: ClusterError.self) { _ = try ClusterWorkerController(host: "0.0.0.0", port: 9421, allowInsecureWildcardBind: false, operations: ops) }
        #expect(throws: ClusterError.self) { _ = try ClusterWorkerController(host: "::", port: 9421, allowInsecureWildcardBind: false, operations: ops) }
        _ = try ClusterWorkerController(host: "0.0.0.0", port: 9421, allowInsecureWildcardBind: true, operations: ops)

        let (portStream, portCont) = AsyncStream.makeStream(of: Int.self)
        let controller = try ClusterWorkerController(
            host: "127.0.0.1", port: 0, operations: ops, handleSignals: false,
            onReady: { port in
                portCont.yield(port)
                portCont.finish()
            }
        )
        let serverTask = Task { try await controller.run() }
        defer { serverTask.cancel() }
        var it = portStream.makeAsyncIterator()
        let port = try #require(await it.next())
        let baseURL = try #require(URL(string: "http://127.0.0.1:\(port)"))

        #expect(try await postRaw(url: baseURL.appending(path: "v1/cluster/frame"), body: Data([0x01, 0x02, 0x03]), contentType: "application/octet-stream") == 401)

        let challenger = try ClusterFrameAuth.NodeIdentity.generate(peerId: "coord")
        let challenge = try ClusterFrameAuth.makeChallenge(runId: "sec-run", challenger: challenger, secret: FederatedTestHelper.secret)
        let challengeData = try JSONEncoder().encode(challenge)
        let hs1 = try await postRawWithBody(url: baseURL.appending(path: "v1/cluster/handshake"), body: challengeData, contentType: "application/json")
        #expect(hs1.status == 200)
        let accept = try JSONDecoder().decode(ClusterFrameAuth.HandshakeAccept.self, from: hs1.data)
        let sessionKey = try ClusterFrameAuth.finalizeHandshake(challenge: challenge, accept: accept, secret: FederatedTestHelper.secret)

        #expect(try await postRaw(url: baseURL.appending(path: "v1/cluster/handshake"), body: challengeData, contentType: "application/json") == 403)
        let reqPayload = try JSONEncoder().encode(ClusterWorkRequest.zero2GradStep(step: 0, tokenBatches: [], parameters: [:]))
        var sealedFrame = try ClusterFrameAuth.sealFrame(kind: .tensor, epoch: 0, sequence: 1, payload: reqPayload, sessionKey: sessionKey)
        #expect(try await postRaw(url: baseURL.appending(path: "v1/cluster/frame"), body: sealedFrame, contentType: "application/octet-stream") == 200)
        #expect(try await postRaw(url: baseURL.appending(path: "v1/cluster/frame"), body: sealedFrame, contentType: "application/octet-stream") == 403)

        sealedFrame[sealedFrame.count - 1] ^= 0xAA
        #expect(try await postRaw(url: baseURL.appending(path: "v1/cluster/frame"), body: sealedFrame, contentType: "application/octet-stream") == 401)
        #expect(try await postRaw(url: baseURL.appending(path: "v1/cluster/disconnect"), body: Data("wrong-peer".utf8), contentType: "text/plain") == 401)
        #expect(try await postRaw(url: baseURL.appending(path: "v1/cluster/disconnect"), body: Data("sec-0".utf8), contentType: "text/plain") == 204)
        #expect(try await postRaw(url: baseURL.appending(path: "v1/cluster/frame"), body: sealedFrame, contentType: "application/octet-stream") == 401)
    }

    private func postRaw(url: URL, body: Data, contentType: String) async throws -> Int {
        try await postRawWithBody(url: url, body: body, contentType: contentType).status
    }

    private func postRawWithBody(url: URL, body: Data, contentType: String) async throws -> (status: Int, data: Data) {
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue(contentType, forHTTPHeaderField: "Content-Type")
        req.httpBody = body
        let (data, resp) = try await URLSession.withIsolated { session in
            try await session.data(for: req)
        }
        return ((resp as? HTTPURLResponse)?.statusCode ?? 0, data)
    }
}

actor WireAuditingTransport: ClusterTransport {
    private let inner: any ClusterTransport
    private let snapshotGate: LoopbackComputeGate?
    private let snapshotPeerId: String?
    private var capturedPeerParams: [String: [Float]] = [:]
    private var frameCount = 0
    private var capturedKeys: [String] = []
    private var loraBSubstringHits = 0

    init(inner: any ClusterTransport, snapshotGate: LoopbackComputeGate? = nil, snapshotPeerId: String? = nil) {
        self.inner = inner
        self.snapshotGate = snapshotGate
        self.snapshotPeerId = snapshotPeerId
    }

    func handshake(peerId: String, challenge: ClusterFrameAuth.HandshakeChallenge) async throws(ClusterError) -> ClusterFrameAuth.HandshakeAccept {
        try await inner.handshake(peerId: peerId, challenge: challenge)
    }

    func sendFrame(peerId: String, sealedFrame: Data) async throws(ClusterError) -> Data {
        inspectEnvelopePayload(sealedFrame, isResponse: false)
        let reply = try await inner.sendFrame(peerId: peerId, sealedFrame: sealedFrame)
        inspectEnvelopePayload(reply, isResponse: true)
        return reply
    }

    func disconnect(peerId: String) async { await inner.disconnect(peerId: peerId) }
    func shutdown() async {
        if let snapshotGate, let snapshotPeerId {
            capturedPeerParams = await snapshotGate.parameters(for: snapshotPeerId)
        }
        await inner.shutdown()
    }

    func capturedParameters() -> [String: [Float]] { capturedPeerParams }

    func auditResult(for mode: FederatedPEFTMode) -> (frameCount: Int, forbiddenWireKeys: [String], loraBTokenHits: Int) {
        (frameCount, capturedKeys.filter { !PerFedLoRAAggregator.isPermittedWireKey($0, mode: mode) }, loraBSubstringHits)
    }

    private func inspectEnvelopePayload(_ frame: Data, isResponse: Bool) {
        guard frame.count > ClusterFrameAuth.envelopeOverheadBytes else { return }
        frameCount += 1
        let payload = Data(frame.dropFirst(ClusterFrameAuth.envelopeOverheadBytes))
        if let text = String(data: payload, encoding: .utf8),
           text.contains("lora_b") || text.contains("local_lora_") {
            loraBSubstringHits += 1
        }
        if isResponse, let resp = try? JSONDecoder().decode(ClusterWorkResponse.self, from: payload),
           case .perFedLoRARound(let shared, let packets, _, _) = resp {
            capturedKeys.append(contentsOf: shared.keys)
            capturedKeys.append(contentsOf: packets.keys)
        } else if !isResponse, let req = try? JSONDecoder().decode(ClusterWorkRequest.self, from: payload) {
            switch req {
            case .perFedLoRARound(_, _, _, _, let shared):
                capturedKeys.append(contentsOf: shared.keys)
            case .syncSharedParameters(_, let parameters):
                capturedKeys.append(contentsOf: parameters.keys)
            default:
                break
            }
        }
    }
}
