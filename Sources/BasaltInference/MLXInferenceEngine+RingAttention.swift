import Foundation
import BasaltCore
import MLX
import MLXLMCommon
import Synchronization

private struct RingBackendRegistryEntry: Sendable {
    weak var engine: MLXInferenceEngine?
    let backend: RingTransportBackend
}

private let ringBackendRegistry = Mutex<[ObjectIdentifier: RingBackendRegistryEntry]>([:])

extension MLXInferenceEngine {
    var ringShards: Int? { modelFacts.ringApplies ? configuration.ringShards : nil }

    public var ringAttentionApplies: Bool { ringShards != nil }
    public var ringAttentionDistributed: Bool { modelFacts.ringDistributed }

    var ringAttentionYields: Bool {
        configuration.kvPrecision != nil || configuration.kvZones != nil || configuration.kvHeadSplit != nil
            || configuration.questTopK != nil || configuration.attentionBackend != .standard || kvRowRequested
            || configuration.pagedKV || configuration.mtp
    }

    func probeRingAttention() async {
        guard let shards = configuration.ringShards, let container = warmingContainer else { return }
        let epoch = modelEpoch
        let flag = "--experimental-ring-attention"
        guard !ringAttentionYields else {
            return logger.warn("\(flag) is off: it shards only the stock full-precision KV cache and does not combine with --experimental-paged-kv, --kv-bits, --kv-zones, --kv-head-split, --quest-top-k, --attention-backend, the Gemma 4 K=V row flags or --mtp")
        }
        guard modelFacts.capabilities.allows(.promptCacheReuse) else {
            return logger.warn("\(flag) does not apply: this model family is not verified for full-attention sharded caches; the KV cache stays stock")
        }
        do {
            guard try await container.perform({ try ShardedKVCache.modelAttendsThroughShards($0.model) }) else {
                return logger.warn("\(flag) does not apply to this model: it has KV-shared layers (num_kv_shared_layers > 0), latent MLA caches, or attention that reads the whole cache through cache.update; the KV cache stays stock")
            }
        } catch {
            return logger.warn("\(flag) probe failed (\(error.localizedDescription)); the KV cache stays stock")
        }
        record(.learned(epoch) { $0.ringApplies = true })
        if configuration.ringHostfile == nil {
            logger.info("Ring Attention (experimental, #1000 P1): each full-attention layer keeps its KV in \(shards) contiguous sequence shards in this process and merges per-shard partial attention with an exact online softmax; sliding-window and recurrent layers keep their native caches; sharded requests decode without speculative lookup, cache blend or batched rows")
        }
    }

    func connectDistributedRingIfNeeded(_ loaded: ModelContainer, directory: URL, epoch: ModelEpoch) async throws {
        guard let hostfile = configuration.ringHostfile, let shards = configuration.ringShards else { return }
        guard modelFacts.ringApplies else {
            throw BasaltError.invalidRequestStructure(
                details: "--experimental-ring-hostfile cannot be used with this model: --experimental-ring-attention does not apply"
            )
        }
        let expanded = (hostfile as NSString).expandingTildeInPath
        let parsed = try RingHostfilePlan.loadHostfile(path: expanded)
        let selectedBackend = ringBackend
        _ = try DistributedRingSession.resolveInitialBackend(selectedBackend)
        let fingerprint = try RingModelFingerprint.compute(directory: directory)
        logger.info("Ring Attention (experimental, #1000 P3): waiting for \(shards - 1) worker rank(s) on \(parsed.ranks[0].joined(separator: ", ")) via \(expanded) (backend \(selectedBackend.rawValue), fingerprint \(fingerprint.hexString))")
        let failure = RingFailureAlarm()
        let connectedBackend = Mutex<RingTransportBackend.Resolved?>(nil)
        await loaded.update { context in
            do {
                let session = try DistributedRingSession(
                    hostfile: expanded,
                    rank: 0,
                    expectedShards: shards,
                    fingerprint: fingerprint,
                    backend: selectedBackend
                )
                context.ringSession = session
                connectedBackend.withLock { $0 = session.backend }
            } catch let basaltError as BasaltError {
                if case .inferenceHardwareFailure(let reason) = basaltError {
                    failure.trip(reason)
                } else {
                    failure.trip(basaltError.localizedDescription)
                }
            } catch {
                failure.trip(error.localizedDescription)
            }
        }
        if let reason = failure.reason {
            throw BasaltError.inferenceHardwareFailure(reason: reason)
        }
        let resolvedLabel = connectedBackend.withLock { $0?.rawValue } ?? selectedBackend.rawValue
        record(.learned(epoch) { $0.ringDistributed = true })
        logger.info("Ring Attention (experimental, #1000 P3): connected rank 0/\(shards) via \(expanded) using \(resolvedLabel); each rank holds 1/\(shards) of every full-attention KV cache and merges partials over MLX \(resolvedLabel) allGather")
    }

    func generationFailureError() async -> BasaltError {
        if modelFacts.ringDistributed, let reason = await ringFailureReason() {
            return .inferenceHardwareFailure(reason: "Ring Attention peer failed: \(reason)")
        }
        return .nonFiniteLogits
    }

    func ringFailureReason() async -> String? {
        guard let container else { return nil }
        return await container.perform { $0.ringSession?.poisonedReason }
    }

    public func shutdownDistributedRing() async {
        for (_, launch) in launches {
            await Self.settle(launch.task, cancelled: true)
        }
        guard let current = state.attached?.container else { return }
        await current.performEvaluating(nonSendable: ()) { context, _ in
            context.ringSession?.shutdown()
        }
        await current.update { $0.ringSession = nil }
    }

    static func loadWorkerContainer(modelPath: String) async throws -> ModelContainer {
        await registerAliases()
        let directory = URL(fileURLWithPath: modelPath)
        guard ModelCache.hasUsableConfig(at: directory) else {
            throw BasaltError.modelNotFound(identifier: modelPath)
        }
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 0, probesModel: false))
        let loaded = try await engine.loadContainer(from: directory)
        try await loaded.perform {
            try Self.validateLoadedModel($0.model, modelPath: modelPath)
            try PrismHadamard.prepareLoaded($0.model)
            MACaQSwitchLinear.runInScaleDType($0.model)
        }
        return loaded
    }
}

extension MLXInferenceEngine {
    public nonisolated func configureRingBackend(_ backend: RingTransportBackend) {
        let key = ObjectIdentifier(self)
        ringBackendRegistry.withLock { table in
            table = table.filter { $0.value.engine != nil }
            table[key] = RingBackendRegistryEntry(engine: self, backend: backend)
        }
    }

    public nonisolated var ringBackend: RingTransportBackend {
        let key = ObjectIdentifier(self)
        return ringBackendRegistry.withLock { table in
            guard let entry = table[key], entry.engine === self else { return .auto }
            return entry.backend
        }
    }
}
