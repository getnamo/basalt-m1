import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public enum RingWorkerRunner {
    public struct Config: Sendable {
        public let modelPath: String
        public let shards: Int
        public let hostfile: String
        public let rank: Int
        public let backend: RingTransportBackend
        public let connectAttempts: Int

        public init(
            modelPath: String,
            shards: Int,
            hostfile: String,
            rank: Int,
            backend: RingTransportBackend = .auto,
            connectAttempts: Int = 12
        ) {
            self.modelPath = modelPath
            self.shards = shards
            self.hostfile = hostfile
            self.rank = rank
            self.backend = backend
            self.connectAttempts = connectAttempts
        }
    }

    public static let readyPrefix = "RING_WORKER_READY"

    public static func run(
        _ config: Config,
        onReady: (@Sendable (String) -> Void)? = nil
    ) async throws {
        let expandedHostfile = (config.hostfile as NSString).expandingTildeInPath
        let parsed = try RingHostfilePlan.loadHostfile(path: expandedHostfile)
        guard parsed.worldSize == config.shards else {
            throw BasaltError.invalidRequestStructure(
                details: "ring hostfile \(config.hostfile) defines \(parsed.worldSize) ranks, but --experimental-ring-attention asked for \(config.shards)"
            )
        }
        guard config.rank > 0, config.rank < config.shards else {
            throw BasaltError.invalidRequestStructure(
                details: "ring-worker rank must be in 1..<\(config.shards), got \(config.rank)"
            )
        }
        _ = try DistributedRingSession.resolveInitialBackend(config.backend)
        let fingerprint = try RingModelFingerprint.compute(directory: URL(fileURLWithPath: config.modelPath))
        let container = try await MLXInferenceEngine.loadWorkerContainer(modelPath: config.modelPath)
        let supports = try await container.perform { try ShardedKVCache.modelAttendsThroughShards($0.model) }
        guard supports else {
            throw BasaltError.invalidRequestStructure(
                details: "--experimental-ring-attention does not apply to \(config.modelPath): KV-shared, latent-cache, or non-sharded attention layers"
            )
        }
        let readyLine = "\(readyPrefix) rank=\(config.rank) world=\(config.shards)"
        onReady?(readyLine)
        try await container.performEvaluating(nonSendable: ()) { context, _ in
            let session = try DistributedRingSession(
                hostfile: expandedHostfile,
                rank: config.rank,
                expectedShards: config.shards,
                fingerprint: fingerprint,
                backend: config.backend,
                connectAttempts: config.connectAttempts)
            BasaltLogger(module: "RingAttention").info(
                "rank \(session.rank)/\(session.worldSize) connected via \(session.backend.rawValue)"
            )
            try driveLoop(model: context.model, session: session)
        }
    }

    public static func run(
        modelPath: String,
        shards: Int,
        hostfile: String,
        rank: Int,
        connectAttempts: Int = 12,
        onReady: (@Sendable (String) -> Void)? = nil
    ) async throws {
        let config = Config(
            modelPath: modelPath,
            shards: shards,
            hostfile: hostfile,
            rank: rank,
            backend: .auto,
            connectAttempts: connectAttempts
        )
        try await run(config, onReady: onReady)
    }

    private static func makeCaches(model: any LanguageModel, session: DistributedRingSession) throws -> [any KVCache] {
        ShardedKVCache.replacingFullAttention(
            try model.newCache(parameters: nil),
            shards: session.worldSize,
            localRank: session.rank,
            transport: session.transport)
    }

    private static func driveLoop(model: any LanguageModel, session: DistributedRingSession) throws {
        var caches = try makeCaches(model: model, session: session)
        var state: LMOutput.State?
        var loggedPrefill = false
        func logPrefillIfNeeded() {
            guard !loggedPrefill else { return }
            let summary = ShardedKVCache.fullAttentionSummary(caches)
            guard summary.totalTokens > 0 else { return }
            loggedPrefill = true
            BasaltLogger(module: "RingAttention").info(
                "rank \(session.rank)/\(session.worldSize) prefill complete: \(summary.layers) full-attention layers hold \(summary.localTokens)/\(summary.totalTokens) tokens (\(summary.localBytes) bytes local KV)"
            )
        }
        while true {
            let (command, tokens) = try session.receiveCommand()
            switch command.op {
            case .hello:
                session.markStepCompleted(command.step)
            case .stop:
                logPrefillIfNeeded()
                return
            case .reset:
                logPrefillIfNeeded()
                caches = try makeCaches(model: model, session: session)
                state = nil
                loggedPrefill = false
                Memory.clearCache()
                session.markStepCompleted(command.step)
            case .prefill, .decode:
                if command.op == .decode { logPrefillIfNeeded() }
                session.beginForwardStep(command.step)
                try autoreleasepool {
                    let input = LMInput.Text(tokens: MLXArray(tokens).reshaped(1, tokens.count))
                    let output = model(input, cache: caches, state: state)
                    state = output.state
                    let cacheArrays = caches.flatMap { $0.innerState() }
                    let targets = cacheArrays.isEmpty ? [output.logits[0..., -1, 0...]] : cacheArrays
                    try withError { try checkedEval(targets) }
                }
                if let reason = session.poisonedReason {
                    throw BasaltError.inferenceHardwareFailure(reason: "Ring Attention peer failed: \(reason)")
                }
                session.markStepCompleted(command.step)
            }
        }
    }
}
