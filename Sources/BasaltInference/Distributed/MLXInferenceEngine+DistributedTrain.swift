import BasaltCore
import Foundation
import MLX
import MLXLMCommon

package struct DistributedCorpusTrainRequest: Sendable {
    package var mode: DistributedTrainingMode
    package var modelPath: String
    package var dataset: String?
    package var clientDatasets: [String]
    package var subset: String?
    package var split: String?
    package var maxRows: Int
    package var maxSeqLen: Int
    package var includeReasoning: Bool
    package var seed: UInt64
    package var localWorkers: Int?
    package var peerEndpoints: [ClusterPeerEndpoint]
    package var clusterSecret: String
    package var runId: String
    package var coordinatorId: String
    package var rank: Int
    package var scale: Float
    package var epochs: Int
    package var learningRate: Float
    package var dilocoInnerSteps: Int
    package var dilocoOuterLR: Float
    package var dilocoNesterov: Float
    package var powerSGDRank: Int
    package var fedRounds: Int
    package var fedProxMu: Float
    package var dualBranchGateAlpha: Float
    package var output: String?

    package init(
        mode: DistributedTrainingMode,
        modelPath: String,
        clusterSecret: String,
        runId: String = "basalt-distributed-run",
        coordinatorId: String = "coordinator"
    ) {
        self.mode = mode
        self.modelPath = modelPath
        self.clientDatasets = []
        self.maxRows = 512
        self.maxSeqLen = 512
        self.includeReasoning = false
        self.seed = 42
        self.peerEndpoints = []
        self.clusterSecret = clusterSecret
        self.runId = runId
        self.coordinatorId = coordinatorId
        self.rank = 8
        self.scale = 20.0
        self.epochs = 4
        self.learningRate = 1e-4
        self.dilocoInnerSteps = 8
        self.dilocoOuterLR = 0.7
        self.dilocoNesterov = 0.9
        self.powerSGDRank = 4
        self.fedRounds = 5
        self.fedProxMu = 0.0
        self.dualBranchGateAlpha = 0.5
    }
}

extension MLXInferenceEngine {
    package func makeClusterWorker(
        identity: ClusterFrameAuth.NodeIdentity,
        secret: String,
        expectedRunId: String? = nil,
        localBatches: [[Int32]] = [],
        slotConfig: SharedModelSlotConfig = SharedModelSlotConfig()
    ) async throws(BasaltError) -> ClusterWorkerNodeActor {
        let container = try requireContainer()
        let worker = await ClusterWorkerNodeActor(
            identity: identity,
            secret: secret,
            expectedRunId: expectedRunId,
            container: container,
            localBatches: localBatches
        )
        try await worker.bootstrapAdapter(config: slotConfig)
        return worker
    }

    package func encodeCorpusToTokenBatches(
        spec corpusSpec: CorpusSourceSpec,
        maxSeqLen: Int = 512
    ) async throws(BasaltError) -> [[Int32]] {
        let fetched = try await HFDatasetStreamer.load(
            corpusSpec,
            transport: URLSessionCorpusTransport(),
            home: FileManager.default.homeDirectoryForCurrentUser,
            environment: ProcessInfo.processInfo.environment
        )
        let parsedRows = try NemotronRowMapper.parseJSONLines(fetched.jsonl)
        let prepared = try NemotronRowMapper.prepare(rows: parsedRows, spec: corpusSpec, heldOutFraction: 0.1)
        let examples = prepared.train + prepared.heldOut
        let container = try requireContainer()
        let markers = profile.thinkingMarkers
        return try await Self.labRun(container, "distributed tokenize") { context in
            var batches: [[Int32]] = []
            for example in examples {
                let encoded = try CorpusAdapterRunner.encodeExample(
                    example,
                    includeReasoning: corpusSpec.includeReasoning,
                    markers: markers,
                    context: context
                )
                if encoded.tokens.count >= 2 && encoded.tokens.count <= maxSeqLen {
                    batches.append(encoded.tokens.map(Int32.init))
                }
            }
            guard !batches.isEmpty else {
                throw BasaltError.invalidRequestStructure(
                    details: "distributed train: every example from '\(corpusSpec.source)' exceeded maxSeqLen \(maxSeqLen)"
                )
            }
            return batches
        }
    }

    package func trainDistributed(_ request: DistributedCorpusTrainRequest) async throws(BasaltError) -> DistributedTrainReport {
        if container == nil || !request.modelPath.isEmpty {
            try await load(modelPath: request.modelPath)
        }
        let container = try requireContainer()
        let outputDir = try adapterDirectory(request.output)
        let clientBatches = try await resolveDistributedBatches(request: request)
        let fedMode: FederatedPEFTMode? = switch request.mode {
        case .perFedLoRA: .perFedLoRA
        case .fedMedDualBranch: .fedMedDualBranch
        default: nil
        }
        let slotConfig = SharedModelSlotConfig(
            rank: request.rank,
            scale: request.scale,
            federatedMode: fedMode,
            dualBranchGateAlpha: request.dualBranchGateAlpha
        )
        let sharedGate = LoopbackComputeGate()
        await sharedGate.configureSharedContainer(container)
        let adapterMeta = try await sharedGate.bootstrapSharedAdapter(config: slotConfig)
        let peerCount = request.localWorkers ?? request.peerEndpoints.count
        let capabilities = try Self.buildCapabilities(request: request, count: peerCount)
        let topology: ClusterTopology
        do {
            topology = try ClusterTopology(runId: request.runId, coordinatorId: request.coordinatorId, peers: capabilities)
        } catch {
            throw .invalidRequestStructure(details: error.localizedDescription)
        }
        var trainSpec = Self.makeDistributedTrainSpec(request: request, topology: topology, outputDir: outputDir)
        trainSpec.perFedConfig.dualBranchGateAlpha = request.dualBranchGateAlpha
        return try await runOrchestratedTraining(
            request: request,
            trainSpec: trainSpec,
            sharedGate: sharedGate,
            adapterMeta: adapterMeta,
            clientBatches: clientBatches
        )
    }

    private func runOrchestratedTraining(
        request: DistributedCorpusTrainRequest,
        trainSpec: DistributedTrainSpec,
        sharedGate: LoopbackComputeGate,
        adapterMeta: (shapes: [String: [Int]], initialParameters: [String: [Float]]),
        clientBatches: [String: [[Int32]]]
    ) async throws(BasaltError) -> DistributedTrainReport {
        do {
            if let localCount = request.localWorkers {
                let nodes = try await Self.registerLocalPeers(
                    count: localCount,
                    secret: request.clusterSecret,
                    sharedGate: sharedGate,
                    initialParams: adapterMeta.initialParameters,
                    clientBatches: clientBatches
                )
                let payload = DistributedOrchestratorPayload(
                    sharedGate: sharedGate,
                    initialParameters: adapterMeta.initialParameters,
                    shapes: adapterMeta.shapes,
                    clientBatches: clientBatches
                )
                let orchestrator = try DistributedAdapterOrchestrator(
                    spec: trainSpec,
                    transport: LoopbackClusterTransport(nodes: nodes),
                    payload: payload
                )
                return try await orchestrator.run()
            }
            await unload()
            let transport = try HTTPClusterTransport(peers: request.peerEndpoints)
            let payload = DistributedOrchestratorPayload(
                sharedGate: nil,
                initialParameters: adapterMeta.initialParameters,
                shapes: adapterMeta.shapes,
                clientBatches: clientBatches
            )
            let orchestrator = try DistributedAdapterOrchestrator(spec: trainSpec, transport: transport, payload: payload)
            return try await orchestrator.run()
        } catch {
            throw .invalidRequestStructure(details: "distributed train failed: \(error.localizedDescription)")
        }
    }
}

extension MLXInferenceEngine {
    private func resolveDistributedBatches(request: DistributedCorpusTrainRequest) async throws(BasaltError) -> [String: [[Int32]]] {
        let peerIds: [String] = if let local = request.localWorkers {
            (0 ..< local).map { "worker-\($0)" }
        } else {
            request.peerEndpoints.map(\.peerId)
        }
        if !request.clientDatasets.isEmpty {
            guard request.clientDatasets.count == peerIds.count else {
                throw .invalidRequestStructure(
                    details: "distributed train clientDatasets count (\(request.clientDatasets.count)) must match peer count (\(peerIds.count))"
                )
            }
            var map: [String: [[Int32]]] = [:]
            for (idx, path) in request.clientDatasets.enumerated() {
                var corpusSpec = CorpusSourceSpec(
                    source: path,
                    subset: request.subset,
                    split: request.split,
                    maxRows: request.maxRows,
                    includeReasoning: request.includeReasoning
                )
                corpusSpec.seed = request.seed + UInt64(idx)
                map[peerIds[idx]] = try await encodeCorpusToTokenBatches(spec: corpusSpec, maxSeqLen: request.maxSeqLen)
            }
            return map
        }
        guard let dataset = request.dataset else {
            return Dictionary(uniqueKeysWithValues: peerIds.map { ($0, []) })
        }
        var sharedSpec = CorpusSourceSpec(
            source: dataset,
            subset: request.subset,
            split: request.split,
            maxRows: request.maxRows,
            includeReasoning: request.includeReasoning
        )
        sharedSpec.seed = request.seed
        let all = try await encodeCorpusToTokenBatches(spec: sharedSpec, maxSeqLen: request.maxSeqLen)
        var map: [String: [[Int32]]] = Dictionary(uniqueKeysWithValues: peerIds.map { ($0, [[Int32]]()) })
        for (idx, row) in all.enumerated() {
            let pid = peerIds[idx % max(1, peerIds.count)]
            map[pid, default: []].append(row)
        }
        for pid in peerIds where (map[pid] ?? []).isEmpty {
            map[pid] = Array(all.prefix(1))
        }
        return map
    }

    private static func buildCapabilities(request: DistributedCorpusTrainRequest, count: Int) throws(BasaltError) -> [PeerCapability] {
        guard count > 0 else {
            throw .invalidRequestStructure(details: "distributed train requires >= 1 peer or --local-workers >= 2")
        }
        let ram = Int64(max(UInt64(8) * 1_073_741_824, ProcessInfo.processInfo.physicalMemory))
        if request.localWorkers != nil {
            return (0 ..< count).map {
                PeerCapability(peerId: "worker-\($0)", chipName: "Apple Silicon", unifiedMemoryBytes: ram, measuredTFLOPS: 20.0)
            }
        }
        return request.peerEndpoints.map {
            PeerCapability(peerId: $0.peerId, chipName: "Apple Silicon", unifiedMemoryBytes: ram, measuredTFLOPS: 20.0)
        }
    }

    private static func registerLocalPeers(
        count: Int,
        secret: String,
        sharedGate: LoopbackComputeGate,
        initialParams: [String: [Float]],
        clientBatches: [String: [[Int32]]]
    ) async throws(ClusterError) -> [LoopbackPeerNodeActor] {
        var nodes: [LoopbackPeerNodeActor] = []
        nodes.reserveCapacity(count)
        for i in 0 ..< count {
            let pid = "worker-\(i)"
            await sharedGate.registerSharedPeer(
                peerId: pid,
                initialParameters: initialParams,
                localBatches: clientBatches[pid] ?? []
            )
            let identity = try ClusterFrameAuth.NodeIdentity.generate(peerId: pid)
            nodes.append(LoopbackPeerNodeActor(identity: identity, secret: secret, computeGate: sharedGate))
        }
        return nodes
    }

    private static func makeDistributedTrainSpec(
        request: DistributedCorpusTrainRequest,
        topology: ClusterTopology,
        outputDir: URL
    ) -> DistributedTrainSpec {
        var spec = DistributedTrainSpec(mode: request.mode, topology: topology, secret: request.clusterSecret)
        spec.adapterRank = request.rank
        spec.adapterScale = request.scale
        spec.learningRate = request.learningRate
        spec.epochs = request.epochs
        spec.dilocoConfig = DiLoCoOuterConfig(
            innerSteps: request.dilocoInnerSteps,
            outerLearningRate: request.dilocoOuterLR,
            nesterovMomentum: request.dilocoNesterov
        )
        let fedMode: FederatedPEFTMode = request.mode == .fedMedDualBranch ? .fedMedDualBranch : .perFedLoRA
        spec.perFedConfig = PerFedLoRAConfig(
            mode: fedMode,
            rounds: request.fedRounds,
            innerSteps: request.dilocoInnerSteps,
            fedProxMu: request.fedProxMu,
            powerSGDRank: request.powerSGDRank,
            dualBranchGateAlpha: request.dualBranchGateAlpha
        )
        spec.powerSGDRank = request.powerSGDRank
        spec.outputDirectory = outputDir
        return spec
    }
}
