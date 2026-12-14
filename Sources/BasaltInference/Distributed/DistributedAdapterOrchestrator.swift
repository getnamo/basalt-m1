import BasaltCore
import Foundation
import MLX
import MLXLMCommon

package enum DistributedTrainingMode: String, Sendable, Codable, Equatable, CaseIterable {
    case zero2
    case diloco
    case perFedLoRA = "per-fedlora"
    case fedMedDualBranch = "fedmed-lora"
}

package struct DistributedTrainSpec: Sendable {
    package var mode: DistributedTrainingMode
    package var topology: ClusterTopology
    package var secret: String
    package var adapterRank: Int
    package var adapterScale: Float
    package var learningRate: Float
    package var epochs: Int
    package var dilocoConfig: DiLoCoOuterConfig
    package var perFedConfig: PerFedLoRAConfig
    package var powerSGDRank: Int
    package var emaDecay: Float?
    package var outputDirectory: URL?

    package init(
        mode: DistributedTrainingMode,
        topology: ClusterTopology,
        secret: String
    ) {
        self.mode = mode
        self.topology = topology
        self.secret = secret
        self.adapterRank = 8
        self.adapterScale = 20.0
        self.learningRate = 1e-4
        self.epochs = 4
        self.dilocoConfig = DiLoCoOuterConfig()
        self.perFedConfig = PerFedLoRAConfig(mode: mode == .fedMedDualBranch ? .fedMedDualBranch : .perFedLoRA)
        self.powerSGDRank = 4
        self.emaDecay = nil
        self.outputDirectory = nil
    }
}

package struct DistributedTrainReport: Sendable, Codable, Equatable {
    package var mode: DistributedTrainingMode
    package var roundsCompleted: Int
    package var initialMeanLoss: Float
    package var finalMeanLoss: Float
    package var lossHistory: [Float]
    package var activePeerIds: [String]
    package var evictedPeerIds: [String]
    package var meanEF21ResidualNorm: Float
    package var outputDirectory: String?
    package var clientCheckpointDirectories: [String: String]
}

package struct DistributedOrchestratorPayload: Sendable {
    package var sharedGate: LoopbackComputeGate?
    package var initialParameters: [String: [Float]]
    package var shapes: [String: [Int]]
    package var clientBatches: [String: [[Int32]]]

    package init(
        sharedGate: LoopbackComputeGate? = nil,
        initialParameters: [String: [Float]],
        shapes: [String: [Int]],
        clientBatches: [String: [[Int32]]]
    ) {
        self.sharedGate = sharedGate
        self.initialParameters = initialParameters
        self.shapes = shapes
        self.clientBatches = clientBatches
    }
}

package actor DistributedAdapterOrchestrator {
    private let spec: DistributedTrainSpec
    private let coordinator: ClusterCoordinatorActor
    private let sharedGate: LoopbackComputeGate?
    private let initialParameters: [String: [Float]]
    private let shapes: [String: [Int]]
    private let clientBatches: [String: [[Int32]]]

    package init(
        spec: DistributedTrainSpec,
        identity: ClusterFrameAuth.NodeIdentity? = nil,
        transport: any ClusterTransport,
        payload: DistributedOrchestratorPayload
    ) throws(ClusterError) {
        self.spec = spec
        let coordIdentity: ClusterFrameAuth.NodeIdentity = if let identity {
            identity
        } else {
            try ClusterFrameAuth.NodeIdentity.generate(peerId: spec.topology.coordinatorId)
        }
        self.coordinator = try ClusterCoordinatorActor(
            topology: spec.topology,
            identity: coordIdentity,
            secret: spec.secret,
            transport: transport
        )
        self.sharedGate = payload.sharedGate
        self.initialParameters = payload.initialParameters
        self.shapes = payload.shapes
        self.clientBatches = payload.clientBatches
    }

    package func run() async throws(ClusterError) -> DistributedTrainReport {
        defer { await coordinator.shutdown() }
        try await coordinator.connectAllPeers()
        return try await dispatchTrainingMode()
    }

    private func dispatchTrainingMode() async throws(ClusterError) -> DistributedTrainReport {
        switch spec.mode {
        case .zero2:
            return try await runZeRO2Loop()
        case .diloco:
            return try await runDiLoCoLoop()
        case .perFedLoRA, .fedMedDualBranch:
            return try await runFederatedLoop()
        }
    }

    package func executeWithFailover(
        evictedPeers: inout [String],
        telemetry: [String: PeerStepTelemetry],
        buildRequest: ([PeerCapability]) -> [String: ClusterWorkRequest]
    ) async throws(ClusterError) -> [String: ClusterWorkResponse] {
        _ = telemetry
        while true {
            let topo = await coordinator.currentTopology()
            guard !topo.peers.isEmpty else {
                throw .quorumLost(remainingPeers: 0)
            }
            let requests = buildRequest(topo.peers)
            do {
                return try await coordinator.executeEpoch(workByPeer: requests).responses
            } catch .peerDisconnected(let failedPeerId, _) {
                try await withTaskCancellationShield { () async throws(ClusterError) in
                    _ = try await coordinator.evictDisconnectedPeer(failedPeerId)
                }
                evictedPeers.append(failedPeerId)
                continue
            } catch {
                throw error
            }
        }
    }

    package func shardBatches(for peerId: String) -> [[Int32]] {
        clientBatches[peerId] ?? []
    }

    package func specSnapshot() -> DistributedTrainSpec {
        spec
    }

    package func initialStateSnapshot() -> (params: [String: [Float]], shapes: [String: [Int]]) {
        (initialParameters, shapes)
    }

    package func sharedGateRef() -> LoopbackComputeGate? {
        sharedGate
    }

    package func currentActivePeerIds() async -> [String] {
        await coordinator.currentTopology().peers.map(\.peerId).sorted()
    }
}
