import ArgumentParser
import BasaltCore
import BasaltInference
import BasaltServer
import Foundation

extension ClusterCommand {
    public struct Worker: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "worker",
            abstract: "Start an authenticated HTTP distributed training worker node (#1138)"
        )

        @Option(name: .long, help: "Model repo id from the local cache, or a local model directory")
        var model: String

        @Option(name: .long, help: "Cluster config path (default: ~/.basalt/cluster.json)")
        var config: String?

        @Option(name: .customLong("peer-id"), help: "Worker peer ID")
        var peerId: String?

        @Option(name: .long, help: "Bind IP host (defaults to 127.0.0.1; wildcard hosts require opt-in)")
        var bind: String = "127.0.0.1"

        @Option(name: .long, help: "HTTP worker port")
        var port: Int = 9420

        @Option(name: .customLong("cluster-secret"), help: "Pre-shared HMAC secret (overrides config)")
        var clusterSecret: String?

        @Option(name: .customLong("run-id"), help: "Expected cluster runId")
        var runId: String?

        @Flag(name: .customLong("allow-insecure-wildcard-bind"), help: "Explicitly opt into wildcard bind addresses such as 0.0.0.0")
        var allowInsecureWildcardBind = false

        @Option(name: .long, help: "Optional private worker JSONL dataset shard")
        var dataset: String?

        @Option(name: .long, help: "LoRA adapter rank")
        var rank: Int = 8

        @Option(name: .long, help: "LoRA scaling factor")
        var scale: Float = 20.0

        @Option(name: .customLong("fed-mode"), help: "Adapter layout: lora | per-fedlora | fedmed-lora")
        var fedMode: String = "lora"

        @Option(name: .customLong("fedmed-alpha"), help: "FedMed dual-branch alpha in [0, 1]")
        var fedMedAlpha: Float = 0.5

        @Option(name: .long, help: "Maximum sequence length for dataset tokenization")
        var maxSeqLen: Int = 512

        @Option(name: .long, help: "Deterministic dataset seed")
        var seed: UInt64 = 42

        @Option(name: .long, help: "Optional directory to save this worker's private/personalized adapter on shutdown")
        var output: String?

        public init() {}

        public func validate() throws {
            do {
                _ = try ClusterWorkerController.validateBindHost(bind, allowWildcard: allowInsecureWildcardBind)
            } catch {
                throw ValidationError(error.localizedDescription)
            }
            guard (1 ... 65_535).contains(port) else {
                throw ValidationError("--port must be in 1...65535, got \(port)")
            }
            guard rank > 0, scale.isFinite, scale > 0, (0 ... 1).contains(fedMedAlpha) else {
                throw ValidationError("--rank, --scale, and --fedmed-alpha out of range")
            }
            guard ["lora", "per-fedlora", "fedmed-lora"].contains(fedMode) else {
                throw ValidationError("--fed-mode must be lora, per-fedlora, or fedmed-lora")
            }
            _ = try resolveCredentials()
        }

        public mutating func run() async throws {
            let expandedModel = (model as NSString).expandingTildeInPath
            guard let modelPath = FileManager.default.fileExists(atPath: expandedModel)
                    ? expandedModel
                    : ModelCache.resolve(repoId: model)?.path else {
                throw ValidationError("Model '\(model)' is not in the local cache; run `basalt models download \(model)` first")
            }
            let creds = try resolveCredentials()
            var engineConfig = EngineConfiguration.standard
            engineConfig.promptCacheBytes = 0
            let engine = MLXInferenceEngine(engineConfig)
            try await engine.load(modelPath: modelPath)
            let batches: [[Int32]]
            if let dataset {
                var corpusSpec = CorpusSourceSpec(source: dataset, maxRows: 512, includeReasoning: false)
                corpusSpec.seed = seed
                batches = try await engine.encodeCorpusToTokenBatches(spec: corpusSpec, maxSeqLen: maxSeqLen)
            } else {
                batches = []
            }
            let slotMode: FederatedPEFTMode? = switch fedMode {
            case "per-fedlora": .perFedLoRA
            case "fedmed-lora": .fedMedDualBranch
            default: nil
            }
            let worker = try await engine.makeClusterWorker(
                identity: creds.identity,
                secret: creds.secret,
                expectedRunId: runId,
                localBatches: batches,
                slotConfig: SharedModelSlotConfig(
                    rank: rank,
                    scale: scale,
                    federatedMode: slotMode,
                    dualBranchGateAlpha: fedMedAlpha
                )
            )
            let ops = await worker.operations()
            let validatedBind = try ClusterWorkerController.validateBindHost(bind, allowWildcard: allowInsecureWildcardBind)
            let controller = try ClusterWorkerController(
                host: validatedBind,
                port: port,
                allowInsecureWildcardBind: allowInsecureWildcardBind,
                operations: ops,
                handleSignals: true,
                onReady: { [peerId = creds.identity.peerId, validatedBind] boundPort in
                    print("Cluster worker '\(peerId)' listening on http://\(validatedBind):\(boundPort)")
                    fflush(stdout)
                }
            )
            do {
                try await controller.run()
            } catch where error is CancellationError {}
            await persistWorkerOutputIfNeeded(worker: worker, fedMode: slotMode)
        }

        package func persistWorkerOutputIfNeeded(worker: ClusterWorkerNodeActor, fedMode: FederatedPEFTMode?) async {
            guard let output else { return }
            let url = URL(fileURLWithPath: (output as NSString).expandingTildeInPath)
            let params = await worker.localParameterSnapshot()
            let shapes = await worker.shapesSnapshot()
            guard !params.isEmpty else { return }
            if fedMode == .fedMedDualBranch {
                let merged = DistributedAdapterExport.mergeFedMedExport(local: params, shapes: shapes, gateAlpha: fedMedAlpha)
                try? DistributedAdapterExport.writeLoRADirectory(merged.weights, shapes: merged.shapes, rank: rank * 2, scale: scale, to: url)
            } else {
                try? DistributedAdapterExport.writeLoRADirectory(params, shapes: shapes, rank: rank, scale: scale, to: url)
            }
        }

        private func resolveCredentials() throws -> (identity: ClusterFrameAuth.NodeIdentity, secret: String) {
            let envSecret = ProcessInfo.processInfo.environment["BASALT_CLUSTER_SECRET"]
            let cfgURL = ClusterCommand.resolveConfigURL(config)
            let cfg: ClusterNodeConfig? = FileManager.default.fileExists(atPath: cfgURL.path)
                ? try ClusterCommand.loadConfig(from: cfgURL)
                : nil
            let resolvedSecret = clusterSecret ?? envSecret ?? cfg?.secret
            guard let resolvedSecret, !resolvedSecret.isEmpty else {
                throw ValidationError("provide --cluster-secret, BASALT_CLUSTER_SECRET, or a paired ~/.basalt/cluster.json")
            }
            _ = try ClusterFrameAuth.validateSecret(resolvedSecret)
            let resolvedPeerId = peerId ?? cfg?.peerId ?? "\(bind):\(port)"
            let identity: ClusterFrameAuth.NodeIdentity
            if let cfg, cfg.identity.peerId == resolvedPeerId {
                identity = cfg.identity
            } else {
                identity = try ClusterFrameAuth.NodeIdentity.generate(peerId: resolvedPeerId)
            }
            return (identity, resolvedSecret)
        }
    }
}
