import BasaltCore
import Foundation

extension DistributedAdapterOrchestrator {
    func runZeRO2Loop() async throws(ClusterError) -> DistributedTrainReport {
        let spec = specSnapshot()
        let state = initialStateSnapshot()
        let orderedKeys = state.params.keys.sorted()
        let initList = orderedKeys.compactMap { key -> (key: String, shape: [Int], values: [Float])? in
            guard let vals = state.params[key], let sh = state.shapes[key] else { return nil }
            return (key, sh, vals)
        }
        let zero2 = DistributedZeRO2CoordinatorActor(
            initialParameters: initList,
            worldSize: max(1, spec.topology.peers.count),
            config: ZeRO2AdamWConfig(learningRate: spec.learningRate, emaDecay: spec.emaDecay)
        )
        defer { await zero2.shutdown() }
        var currentWeights = state.params
        var latestEMA: [String: [Float]]?
        var evicted: [String] = []
        var telemetryMap: [String: PeerStepTelemetry] = [:]
        var lossHistory: [Float] = []
        var umaOracle = UMAOracleTrainingHook.forParameterShapes(state.shapes, pilotSteps: 3)
        for step in 0 ..< max(1, spec.epochs) {
            let oracleStart = umaOracle.beginStep()
            let wireParams = DistributedWireCodec.serializeMap(currentWeights, shapes: state.shapes)
            let responses = try await executeWithFailover(evictedPeers: &evicted, telemetry: telemetryMap) { peers in
                DistributedWireCodec.buildZeRO2Requests(step: step, peers: peers, wireParams: wireParams, batchLookup: shardBatches)
            }
            if !evicted.isEmpty {
                let currentWorld = Set(responses.keys).count
                let planWorld = await zero2.plan.worldSize
                if currentWorld > 0, currentWorld != planWorld {
                    await zero2.rebalance(worldSize: currentWorld)
                }
            }
            let parsed = try DistributedWireCodec.collectZeRO2Responses(responses, telemetryMap: &telemetryMap)
            try recordZeRO2OracleStep(
                umaOracle: &umaOracle, startedAt: oracleStart, step: step, responses: responses, telemetryMap: telemetryMap)
            lossHistory.append(parsed.meanLoss)
            let gathered = await zero2.stepHeterogeneousBatch(rankGradients: parsed.rankGradients)
            currentWeights = gathered.weights
            if let ema = gathered.emaWeights { latestEMA = ema }
        }
        let outDir = try DistributedAdapterExport.persistStandard(
            weights: latestEMA ?? currentWeights, initial: state.params, shapes: state.shapes, spec: spec)
        let activeIds = await currentActivePeerIds()
        return DistributedTrainReport(
            mode: .zero2,
            roundsCompleted: lossHistory.count,
            initialMeanLoss: lossHistory.first ?? 0,
            finalMeanLoss: lossHistory.last ?? 0,
            lossHistory: lossHistory,
            activePeerIds: activeIds,
            evictedPeerIds: evicted,
            meanEF21ResidualNorm: 0,
            outputDirectory: outDir?.path,
            clientCheckpointDirectories: [:]
        )
    }

    private func recordZeRO2OracleStep(
        umaOracle: inout UMAOracleTrainingHook,
        startedAt: Double,
        step: Int,
        responses: [String: ClusterWorkResponse],
        telemetryMap: [String: PeerStepTelemetry]
    ) throws(ClusterError) {
        let peerLatenciesMs = responses.keys.compactMap { telemetryMap[$0]?.stepLatencyMs }
        let roundTokens = responses.keys.reduce(0) { acc, peerId in
            acc + shardBatches(for: peerId).reduce(0) { $0 + $1.count }
        }
        let alert = umaOracle.finishZeRO2Step(
            startedAt: startedAt,
            peerLatenciesMs: peerLatenciesMs,
            worldSize: responses.count,
            tokens: roundTokens
        )
        if alert?.remediation == .abortUnfairTiming {
            throw .invalidTopology("zero-swap watchdog aborted unfair timing at step \(step): \(alert?.reason ?? "unfair_timing")")
        }
    }

    func runDiLoCoLoop() async throws(ClusterError) -> DistributedTrainReport {
        let spec = specSnapshot()
        let state = initialStateSnapshot()
        var currentGlobal = state.params
        var outer = DiLoCoOuterOptimizer(config: spec.dilocoConfig)
        var evicted: [String] = []
        var telemetryMap: [String: PeerStepTelemetry] = [:]
        var lossHistory: [Float] = []
        for round in 0 ..< max(1, spec.epochs) {
            let wireGlobal = DistributedWireCodec.serializeMap(currentGlobal, shapes: state.shapes)
            let responses = try await executeWithFailover(evictedPeers: &evicted, telemetry: telemetryMap) { peers in
                DistributedWireCodec.buildDiLoCoRequests(
                    round: round, peers: peers, wireGlobal: wireGlobal, spec: spec, batchLookup: shardBatches)
            }
            let parsed = try DistributedWireCodec.collectDiLoCoResponses(responses, telemetryMap: &telemetryMap)
            lossHistory.append(parsed.meanLoss)
            currentGlobal = outer.step(globalParameters: currentGlobal, workerPseudoGradients: parsed.deltas)
        }
        if sharedGateRef() == nil {
            try await syncRemoteParameters(currentGlobal, shapes: state.shapes, fedMode: nil, evictedPeers: &evicted, telemetry: telemetryMap)
        }
        let outDir = try DistributedAdapterExport.persistStandard(
            weights: currentGlobal, initial: state.params, shapes: state.shapes, spec: spec)
        let activeIds = await currentActivePeerIds()
        return DistributedTrainReport(
            mode: .diloco,
            roundsCompleted: lossHistory.count,
            initialMeanLoss: lossHistory.first ?? 0,
            finalMeanLoss: lossHistory.last ?? 0,
            lossHistory: lossHistory,
            activePeerIds: activeIds,
            evictedPeerIds: evicted,
            meanEF21ResidualNorm: 0,
            outputDirectory: outDir?.path,
            clientCheckpointDirectories: [:]
        )
    }
}

extension DistributedAdapterOrchestrator {
    func runFederatedLoop() async throws(ClusterError) -> DistributedTrainReport {
        let spec = specSnapshot()
        let state = initialStateSnapshot()
        var config = spec.perFedConfig
        config.mode = spec.mode == .fedMedDualBranch ? .fedMedDualBranch : .perFedLoRA
        try config.validate()
        var currentShared = PerFedLoRAAggregator.filterSharedParameters(state.params, mode: config.mode)
        var aggregator = PerFedLoRAAggregator()
        var evicted: [String] = []
        var telemetryMap: [String: PeerStepTelemetry] = [:]
        var lossHistory: [Float] = []
        var residualHistory: [Float] = []
        var lastActivePeers: [String] = []
        for round in 0 ..< config.rounds {
            let wireShared = DistributedWireCodec.serializeMap(currentShared, shapes: state.shapes)
            let responses = try await executeWithFailover(evictedPeers: &evicted, telemetry: telemetryMap) { peers in
                DistributedWireCodec.buildFederatedRequests(
                    round: round, peers: peers, wireShared: wireShared, config: config, spec: spec, batchLookup: shardBatches)
            }
            lastActivePeers = Array(responses.keys).sorted()
            let parsed = try DistributedWireCodec.collectFederatedResponses(responses, mode: config.mode, telemetryMap: &telemetryMap)
            lossHistory.append(parsed.meanLoss)
            let aggregated = try aggregator.aggregate(
                globalAnchor: currentShared, shapes: state.shapes, contributions: parsed.contributions, config: config)
            currentShared = aggregated.updatedGlobal
            residualHistory.append(aggregated.meanResidualNorm)
        }
        let clientParamsByPeer = try await finalizeClientParameters(
            shared: currentShared, peers: lastActivePeers, fedMode: config.mode, evicted: &evicted, telemetry: telemetryMap)
        let saved = try DistributedAdapterExport.persistFederated(
            shared: currentShared, initial: state.params, shapes: state.shapes, clientParamsByPeer: clientParamsByPeer, config: config, spec: spec)
        let meanResidual = residualHistory.isEmpty ? 0 : residualHistory.reduce(0, +) / Float(residualHistory.count)
        return DistributedTrainReport(
            mode: spec.mode, roundsCompleted: lossHistory.count, initialMeanLoss: lossHistory.first ?? 0, finalMeanLoss: lossHistory.last ?? 0,
            lossHistory: lossHistory, activePeerIds: lastActivePeers, evictedPeerIds: evicted,
            meanEF21ResidualNorm: meanResidual, outputDirectory: saved.rootPath, clientCheckpointDirectories: saved.clientPaths
        )
    }

    private func finalizeClientParameters(
        shared: [String: [Float]],
        peers: [String],
        fedMode: FederatedPEFTMode,
        evicted: inout [String],
        telemetry: [String: PeerStepTelemetry]
    ) async throws(ClusterError) -> [String: [String: [Float]]] {
        let state = initialStateSnapshot()
        if sharedGateRef() == nil {
            try await syncRemoteParameters(shared, shapes: state.shapes, fedMode: fedMode, evictedPeers: &evicted, telemetry: telemetry)
        }
        var clientParamsByPeer: [String: [String: [Float]]] = [:]
        for peerId in peers {
            var params = await sharedGateRef()?.parameters(for: peerId) ?? state.params
            for (k, v) in shared { params[k] = v }
            if let gate = sharedGateRef() { await gate.setParameters(params, for: peerId) }
            clientParamsByPeer[peerId] = params
        }
        return clientParamsByPeer
    }

    private func syncRemoteParameters(
        _ params: [String: [Float]],
        shapes: [String: [Int]],
        fedMode: FederatedPEFTMode?,
        evictedPeers: inout [String],
        telemetry: [String: PeerStepTelemetry]
    ) async throws(ClusterError) {
        let wireSync = DistributedWireCodec.serializeMap(params, shapes: shapes)
        _ = try await executeWithFailover(evictedPeers: &evictedPeers, telemetry: telemetry) { peers in
            Dictionary(uniqueKeysWithValues: peers.map { ($0.peerId, .syncSharedParameters(federatedMode: fedMode, parameters: wireSync)) })
        }
    }
}
