import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct SharedModelSlotConfig: Sendable {
    package var rank: Int
    package var scale: Float
    package var federatedMode: FederatedPEFTMode?
    package var dualBranchGateAlpha: Float

    package init(
        rank: Int = 8,
        scale: Float = 20.0,
        federatedMode: FederatedPEFTMode? = nil,
        dualBranchGateAlpha: Float = 0.5
    ) {
        self.rank = rank
        self.scale = scale
        self.federatedMode = federatedMode
        self.dualBranchGateAlpha = dualBranchGateAlpha
    }
}

package actor ClusterWorkerNodeActor {
    package let identity: ClusterFrameAuth.NodeIdentity
    private let secret: String
    private let expectedRunId: String?
    private let computeGate: LoopbackComputeGate
    private var seenChallengeNonces = ClusterFrameAuth.BoundedNonceCache()
    private var sessionKey: Data?
    private var sessionEpoch: UInt64 = 0
    private var activeChallengerId: String?
    private var inboundReplay = ClusterFrameAuth.ReplayWindow()
    private var nextOutboundSeq: UInt64 = 1

    package init(
        identity: ClusterFrameAuth.NodeIdentity,
        secret: String,
        expectedRunId: String? = nil,
        container: ModelContainer,
        localBatches: [[Int32]] = []
    ) async {
        self.identity = identity
        self.secret = secret
        self.expectedRunId = expectedRunId
        let gate = LoopbackComputeGate()
        await gate.configureSharedContainer(container)
        await gate.registerSharedPeer(peerId: identity.peerId, initialParameters: [:], localBatches: localBatches)
        self.computeGate = gate
    }

    package init(
        identity: ClusterFrameAuth.NodeIdentity,
        secret: String,
        expectedRunId: String? = nil,
        buildModel: @Sendable () throws -> any LanguageModel,
        localBatches: [[Int32]] = []
    ) async throws {
        self.identity = identity
        self.secret = secret
        self.expectedRunId = expectedRunId
        let gate = LoopbackComputeGate()
        try await gate.registerRank(peerId: identity.peerId, localBatches: localBatches, buildModel: buildModel)
        self.computeGate = gate
    }

    package init(
        identity: ClusterFrameAuth.NodeIdentity,
        secret: String,
        expectedRunId: String? = nil,
        computeGate: LoopbackComputeGate
    ) {
        self.identity = identity
        self.secret = secret
        self.expectedRunId = expectedRunId
        self.computeGate = computeGate
    }

    package func bootstrapAdapter(config: SharedModelSlotConfig) async throws(BasaltError) {
        let meta = try await computeGate.bootstrapSharedAdapter(config: config)
        await computeGate.setParameters(meta.initialParameters, for: identity.peerId)
    }

    package func operations() -> ClusterWorkerOperations {
        ClusterWorkerOperations(
            handshake: { [self] challenge throws(ClusterError) in try await self.handleHandshake(challenge) },
            handleFrame: { [self] frame throws(ClusterError) in try await self.handleFrame(frame) },
            disconnect: { [self] peerId throws(ClusterError) in try await self.handleDisconnect(peerId: peerId) }
        )
    }

    package func localParameterSnapshot() async -> [String: [Float]] {
        await computeGate.parameters(for: identity.peerId)
    }

    package func shapesSnapshot() async -> [String: [Int]] {
        await computeGate.shapesSnapshot()
    }

    package func handleHandshake(
        _ challenge: ClusterFrameAuth.HandshakeChallenge
    ) throws(ClusterError) -> ClusterFrameAuth.HandshakeAccept {
        if let expectedRunId, challenge.runId != expectedRunId {
            throw .runMismatch(expected: expectedRunId, actual: challenge.runId)
        }
        guard !seenChallengeNonces.contains(challenge.nonce) else {
            throw .replaySequenceRejected(sequence: 0)
        }
        let accepted = try ClusterFrameAuth.acceptChallenge(challenge, responder: identity, secret: secret)
        seenChallengeNonces.insert(challenge.nonce)
        sessionEpoch &+= 1
        sessionKey = accepted.sessionKey
        activeChallengerId = challenge.challengerId
        inboundReplay = ClusterFrameAuth.ReplayWindow()
        nextOutboundSeq = 1
        return accepted.accept
    }

    package func handleFrame(_ sealedFrame: Data) async throws(ClusterError) -> Data {
        guard let key = sessionKey else {
            throw .unauthenticatedPeer(peerId: identity.peerId)
        }
        let expectedSessionEpoch = sessionEpoch
        let decoded = try ClusterFrameAuth.openFrame(
            sealedFrame.bytes, sessionKey: key, replayWindow: &inboundReplay)
        guard let request = try? JSONDecoder().decode(ClusterWorkRequest.self, from: decoded.payload) else {
            throw .malformedFrame("unable to decode work request on '\(identity.peerId)'")
        }
        let response = try await computeGate.execute(peerId: identity.peerId, request: request)
        guard sessionEpoch == expectedSessionEpoch, let activeKey = sessionKey else {
            throw .unauthenticatedPeer(peerId: identity.peerId)
        }
        guard let payload = try? JSONEncoder().encode(response) else {
            throw .malformedFrame("unable to encode work response on '\(identity.peerId)'")
        }
        let seq = nextOutboundSeq
        nextOutboundSeq += 1
        return try ClusterFrameAuth.sealFrame(
            kind: .tensor, epoch: decoded.epoch, sequence: seq, payload: payload, sessionKey: activeKey)
    }

    package func handleDisconnect(peerId: String) throws(ClusterError) {
        guard !peerId.isEmpty else {
            throw .malformedFrame("disconnect requires non-empty peerId")
        }
        guard peerId == identity.peerId || peerId == activeChallengerId else {
            throw .unauthenticatedPeer(peerId: peerId)
        }
        sessionEpoch &+= 1
        sessionKey = nil
        activeChallengerId = nil
    }
}
