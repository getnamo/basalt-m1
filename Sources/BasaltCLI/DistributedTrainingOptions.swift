import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

enum DistributedModeOption: String, ExpressibleByArgument, CaseIterable, Sendable {
    case zero2
    case diloco
    case perFedLoRA = "per-fedlora"
    case fedMedDualBranch = "fedmed-lora"

    var coreMode: DistributedTrainingMode {
        switch self {
        case .zero2: .zero2
        case .diloco: .diloco
        case .perFedLoRA: .perFedLoRA
        case .fedMedDualBranch: .fedMedDualBranch
        }
    }
}

struct DistributedTrainingOptions: ParsableArguments {
    @Option(name: .customLong("distributed"), help: "Distributed training mode: zero2 | diloco | per-fedlora | fedmed-lora")
    var distributed: DistributedModeOption?

    @Option(name: .customLong("local-workers"), help: "Simulate N workers in-process sharing a single frozen quantized base model")
    var localWorkers: Int?

    @Option(name: .customLong("cluster-peers"), help: "Comma-separated authenticated HTTP worker endpoints ([peerId@]http://host:port,...)")
    var clusterPeers: String?

    @Option(name: .customLong("cluster-config"), help: "Cluster config JSON with peer endpoints and secret (default ~/.basalt/cluster.json)")
    var clusterConfig: String?

    @Option(name: .customLong("cluster-secret"), help: "Pre-shared HMAC secret for cluster authentication")
    var clusterSecret: String?

    @Option(name: .customLong("run-id"), help: "Cluster run identifier")
    var runId: String = "basalt-distributed-run"

    @Option(name: .customLong("diloco-inner-steps"), help: "Inner local optimizer steps between DiLoCo/federated outer rounds")
    var dilocoInnerSteps: Int = 8

    @Option(name: .customLong("diloco-outer-lr"), help: "DiLoCo outer Nesterov learning rate")
    var dilocoOuterLR: Float = 0.7

    @Option(name: .customLong("diloco-nesterov"), help: "DiLoCo outer Nesterov momentum")
    var dilocoNesterov: Float = 0.9

    @Option(name: .customLong("powersgd-rank"), help: "EF21 PowerSGD compression rank (0 disables compression)")
    var powerSGDRank: Int = 4

    @Option(name: .customLong("fed-rounds"), help: "Federated communication rounds for per-fedlora or fedmed-lora")
    var fedRounds: Int = 5

    @Option(name: .customLong("fed-prox-mu"), help: "FedProx anchor penalty coefficient mu (>= 0)")
    var fedProxMu: Float = 0.0

    @Option(name: .customLong("fedmed-alpha"), help: "FedMed dual-branch global/local mixing coefficient in [0, 1]")
    var fedMedAlpha: Float = 0.5

    @Option(name: .customLong("client-datasets"), help: "Comma-separated non-IID JSONL dataset paths matching workers or peers")
    var clientDatasets: String?

    var isEnabled: Bool { distributed != nil }

    func validate(
        dataset: String?,
        hasPreferenceOrRL: Bool,
        resume: Bool,
        hasLongLoRA: Bool,
        adaLoRATargetRank: Int?
    ) throws {
        guard let distributed else {
            if localWorkers != nil || clusterPeers != nil || clusterConfig != nil || clientDatasets != nil {
                throw ValidationError("distributed flags require --distributed <zero2|diloco|per-fedlora|fedmed-lora>")
            }
            return
        }
        guard !hasPreferenceOrRL, !resume, !hasLongLoRA, adaLoRATargetRank == nil else {
            throw ValidationError("--distributed cannot be combined with preference/RL, --resume, --longlora-group-size, or --adalora-target-rank")
        }
        try validateWorkerTopology(dataset: dataset)
        try validateHyperparameters(mode: distributed)
    }

    private func validateWorkerTopology(dataset: String?) throws {
        if localWorkers != nil && (clusterPeers != nil || clusterConfig != nil) {
            throw ValidationError("choose either --local-workers OR --cluster-peers/--cluster-config, not both")
        }
        if let localWorkers {
            guard localWorkers >= 2 else {
                throw ValidationError("--local-workers must be at least 2, got \(localWorkers)")
            }
            guard dataset != nil || clientDatasets != nil else {
                throw ValidationError("--distributed --local-workers requires --dataset or --client-datasets")
            }
        } else if clusterPeers == nil && clusterConfig == nil {
            throw ValidationError("--distributed requires --local-workers >= 2 or --cluster-peers / --cluster-config")
        }
        let resolvedPeers = try resolvePeerEndpointsForValidation()
        let count = localWorkers ?? resolvedPeers.count
        let paths = parsedClientDatasets()
        if !paths.isEmpty && paths.count != count {
            throw ValidationError("--client-datasets count (\(paths.count)) must match worker count (\(count))")
        }
    }

    func parsedClientDatasets() -> [String] {
        guard let clientDatasets else { return [] }
        return clientDatasets
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
    }

    func resolvePeersAndSecret(env: [String: String] = ProcessInfo.processInfo.environment) throws -> (
        peers: [ClusterPeerEndpoint],
        secret: String,
        coordinatorId: String
    ) {
        var configData: ClusterNodeConfig?
        if let clusterConfig {
            let url = ClusterCommand.resolveConfigURL(clusterConfig)
            configData = try ClusterCommand.loadConfig(from: url)
        } else if clusterPeers == nil, localWorkers == nil {
            let defURL = ClusterCommand.defaultConfigURL()
            if FileManager.default.fileExists(atPath: defURL.path) {
                configData = try ClusterCommand.loadConfig(from: defURL)
            }
        }
        let peers: [ClusterPeerEndpoint]
        if let clusterPeers {
            peers = try ClusterPeerEndpoint.parseList([clusterPeers])
        } else if let configData, !configData.peers.isEmpty {
            peers = configData.peers
        } else {
            peers = []
        }
        let rawSecret = clusterSecret ?? env["BASALT_CLUSTER_SECRET"] ?? configData?.secret
        let resolvedSecret: String
        if let rawSecret, !rawSecret.isEmpty {
            _ = try ClusterFrameAuth.validateSecret(rawSecret)
            resolvedSecret = rawSecret
        } else if localWorkers != nil {
            resolvedSecret = try ClusterFrameAuth.randomBytes(count: 32).base64EncodedString()
        } else {
            throw ValidationError("distributed cluster mode requires --cluster-secret, BASALT_CLUSTER_SECRET, or --cluster-config")
        }
        return (peers, resolvedSecret, configData?.peerId ?? "coordinator")
    }

    func buildRequest(
        modelPath: String,
        corpusTemplate: CorpusTrainRequest,
        adapterScale: Float? = nil
    ) throws -> DistributedCorpusTrainRequest {
        guard let distributed else {
            throw ValidationError("missing --distributed mode")
        }
        let cluster = try resolvePeersAndSecret()
        var req = DistributedCorpusTrainRequest(
            mode: distributed.coreMode,
            modelPath: modelPath,
            clusterSecret: cluster.secret,
            runId: runId,
            coordinatorId: cluster.coordinatorId
        )
        req.dataset = corpusTemplate.corpus.source.isEmpty ? nil : corpusTemplate.corpus.source
        req.clientDatasets = parsedClientDatasets()
        req.subset = corpusTemplate.corpus.subset
        req.split = corpusTemplate.corpus.split
        req.maxRows = corpusTemplate.corpus.maxRows
        req.maxSeqLen = corpusTemplate.maxSeqLen
        req.includeReasoning = corpusTemplate.corpus.includeReasoning
        req.seed = corpusTemplate.corpus.seed
        req.localWorkers = localWorkers
        req.peerEndpoints = cluster.peers
        req.rank = corpusTemplate.rank
        if let adapterScale {
            req.scale = adapterScale
        } else if case .lora(_, let scale)? = corpusTemplate.method {
            req.scale = scale
        }
        req.learningRate = corpusTemplate.learningRate
        req.epochs = max(1, corpusTemplate.iterations)
        req.dilocoInnerSteps = dilocoInnerSteps
        req.dilocoOuterLR = dilocoOuterLR
        req.dilocoNesterov = dilocoNesterov
        req.powerSGDRank = powerSGDRank
        req.fedRounds = fedRounds
        req.fedProxMu = fedProxMu
        req.dualBranchGateAlpha = fedMedAlpha
        req.output = corpusTemplate.output
        return req
    }

    private func validateHyperparameters(mode: DistributedModeOption) throws {
        guard dilocoInnerSteps >= 1, fedRounds >= 1, powerSGDRank >= 0 else {
            throw ValidationError("--diloco-inner-steps (>=1), --fed-rounds (>=1), and --powersgd-rank (>=0) invalid")
        }
        guard dilocoOuterLR.isFinite, dilocoOuterLR > 0,
              dilocoNesterov.isFinite, (0 ..< 1).contains(dilocoNesterov),
              fedProxMu.isFinite, fedProxMu >= 0,
              fedMedAlpha.isFinite, (0 ... 1).contains(fedMedAlpha) else {
            throw ValidationError("invalid DiLoCo/federated hyperparameter range")
        }
        _ = mode
    }

    private func resolvePeerEndpointsForValidation() throws -> [ClusterPeerEndpoint] {
        if let clusterPeers {
            return try ClusterPeerEndpoint.parseList([clusterPeers])
        }
        if let clusterConfig {
            let cfg = try ClusterCommand.loadConfig(from: ClusterCommand.resolveConfigURL(clusterConfig))
            guard !cfg.peers.isEmpty else {
                throw ValidationError("cluster config at '\(clusterConfig)' lists no peers")
            }
            return cfg.peers
        }
        return []
    }

    func validateOptimizerAndLayerConflicts(optimizerOptions: OptimizerTrainingOptions, layers: String?) throws {
        if optimizerOptions.optimizer != .adamw || optimizerOptions.loraPlusRatio != nil || optimizerOptions.hasGaLoreOverrides || layers != nil {
            throw ValidationError("--distributed uses AdamW across all layers and cannot be combined with --optimizer, --lora-plus-ratio, --galore-*, or --layers")
        }
    }
}
