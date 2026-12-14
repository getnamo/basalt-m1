import BasaltCore
import Foundation
import MLX
import MLXLMCommon

package enum DistributedWireCodec {
    package static func serializeMap(_ map: [String: [Float]], shapes: [String: [Int]]) -> [String: SerializedTensor] {
        var out: [String: SerializedTensor] = [:]
        out.reserveCapacity(map.count)
        for (key, vals) in map {
            out[key] = SerializedTensor.fromFloats(vals, shape: shapes[key] ?? [vals.count])
        }
        return out
    }

    package static func buildZeRO2Requests(
        step: Int,
        peers: [PeerCapability],
        wireParams: [String: SerializedTensor],
        batchLookup: (String) -> [[Int32]]
    ) -> [String: ClusterWorkRequest] {
        var map: [String: ClusterWorkRequest] = [:]
        for peer in peers {
            map[peer.peerId] = .zero2GradStep(step: step, tokenBatches: batchLookup(peer.peerId), parameters: wireParams)
        }
        return map
    }

    package static func buildDiLoCoRequests(
        round: Int,
        peers: [PeerCapability],
        wireGlobal: [String: SerializedTensor],
        spec: DistributedTrainSpec,
        batchLookup: (String) -> [[Int32]]
    ) -> [String: ClusterWorkRequest] {
        var map: [String: ClusterWorkRequest] = [:]
        for peer in peers {
            map[peer.peerId] = .dilocoInnerRound(
                round: round,
                innerSteps: spec.dilocoConfig.innerSteps,
                learningRate: spec.learningRate,
                tokenBatches: batchLookup(peer.peerId),
                globalParameters: wireGlobal,
                powerSGDRank: spec.powerSGDRank
            )
        }
        return map
    }

    package static func buildFederatedRequests(
        round: Int,
        peers: [PeerCapability],
        wireShared: [String: SerializedTensor],
        config: PerFedLoRAConfig,
        spec: DistributedTrainSpec,
        batchLookup: (String) -> [[Int32]]
    ) -> [String: ClusterWorkRequest] {
        var map: [String: ClusterWorkRequest] = [:]
        for peer in peers {
            map[peer.peerId] = .perFedLoRARound(
                round: round,
                config: config,
                learningRate: spec.learningRate,
                tokenBatches: batchLookup(peer.peerId),
                sharedParameters: wireShared
            )
        }
        return map
    }

    package static func collectZeRO2Responses(
        _ responses: [String: ClusterWorkResponse],
        telemetryMap: inout [String: PeerStepTelemetry]
    ) throws(ClusterError) -> (rankGradients: [(microbatchCount: Int, grads: [String: [Float]])], meanLoss: Float) {
        var list: [(Int, [String: [Float]])] = []
        var lossSum: Double = 0
        for (rankIdx, peerId) in responses.keys.sorted().enumerated() {
            guard let response = responses[peerId], case .zero2GradStep(let grads, let tel) = response else {
                throw .malformedFrame("expected zero2GradStep response from '\(peerId)'")
            }
            telemetryMap[peerId] = PeerStepTelemetry(
                rank: rankIdx,
                stepLatencyMs: max(0.1, tel.stepDurationSeconds * 1000.0),
                thermal: tel.thermalState
            )
            var decoded: [String: [Float]] = [:]
            for (k, tensor) in grads { decoded[k] = try tensor.decodeFloats() }
            list.append((max(1, tel.sampleCount), decoded))
            lossSum += Double(tel.meanLoss)
        }
        return (list, responses.isEmpty ? 0 : Float(lossSum / Double(responses.count)))
    }

    package static func collectDiLoCoResponses(
        _ responses: [String: ClusterWorkResponse],
        telemetryMap: inout [String: PeerStepTelemetry]
    ) throws(ClusterError) -> (deltas: [(tokenCount: Int, delta: [String: [Float]])], meanLoss: Float) {
        var deltas: [(Int, [String: [Float]])] = []
        var lossSum: Double = 0
        for (rankIdx, peerId) in responses.keys.sorted().enumerated() {
            guard let response = responses[peerId], case .dilocoInnerRound(let raw, let packets, let tel) = response else {
                throw .malformedFrame("expected dilocoInnerRound response from '\(peerId)'")
            }
            telemetryMap[peerId] = PeerStepTelemetry(
                rank: rankIdx,
                stepLatencyMs: max(0.1, tel.stepDurationSeconds * 1000.0),
                thermal: tel.thermalState
            )
            var deltaMap: [String: [Float]] = [:]
            for (k, tensor) in raw { deltaMap[k] = try tensor.decodeFloats() }
            for (k, packet) in packets {
                guard packet.hasValidShape else {
                    throw .malformedFrame("client '\(peerId)' sent invalid PowerSGD packet for '\(k)'")
                }
                deltaMap[k] = PowerSGDCompressor.decompress(packet)
            }
            deltas.append((max(1, tel.sampleCount), deltaMap))
            lossSum += Double(tel.meanLoss)
        }
        return (deltas, responses.isEmpty ? 0 : Float(lossSum / Double(responses.count)))
    }

    package static func collectFederatedResponses(
        _ responses: [String: ClusterWorkResponse],
        mode: FederatedPEFTMode,
        telemetryMap: inout [String: PeerStepTelemetry]
    ) throws(ClusterError) -> (contributions: [ClientAggregationContribution], meanLoss: Float) {
        var list: [ClientAggregationContribution] = []
        var lossSum: Double = 0
        for (rankIdx, peerId) in responses.keys.sorted().enumerated() {
            guard let response = responses[peerId],
                  case .perFedLoRARound(let shared, let packets, let shapes, let tel) = response else {
                throw .malformedFrame("expected perFedLoRARound response from '\(peerId)'")
            }
            try PerFedLoRAAggregator.validateWireKeys(shared.keys, mode: mode, peerId: peerId)
            try PerFedLoRAAggregator.validateWireKeys(packets.keys, mode: mode, peerId: peerId)
            telemetryMap[peerId] = PeerStepTelemetry(
                rank: rankIdx,
                stepLatencyMs: max(0.1, tel.stepDurationSeconds * 1000.0),
                thermal: tel.thermalState
            )
            var decoded: [String: [Float]] = [:]
            for (k, tensor) in shared { decoded[k] = try tensor.decodeFloats() }
            list.append(ClientAggregationContribution(
                peerId: peerId,
                sampleCount: max(1, tel.sampleCount),
                sharedParameters: decoded,
                shapes: shapes,
                powerSGDPackets: packets,
                isDelta: false
            ))
            lossSum += Double(tel.meanLoss)
        }
        return (list, responses.isEmpty ? 0 : Float(lossSum / Double(responses.count)))
    }
}

package enum DistributedAdapterExport {
    package static func persistStandard(
        weights: [String: [Float]],
        initial: [String: [Float]],
        shapes: [String: [Int]],
        spec: DistributedTrainSpec
    ) throws(ClusterError) -> URL? {
        guard let outputDir = spec.outputDirectory else { return nil }
        var merged = initial
        for (k, v) in weights where shapes[k] != nil { merged[k] = v }
        try writeLoRADirectory(merged, shapes: shapes, rank: spec.adapterRank, scale: spec.adapterScale, to: outputDir)
        return outputDir
    }

    package static func persistFederated(
        shared: [String: [Float]],
        initial: [String: [Float]],
        shapes: [String: [Int]],
        clientParamsByPeer: [String: [String: [Float]]],
        config: PerFedLoRAConfig,
        spec: DistributedTrainSpec
    ) throws(ClusterError) -> (rootPath: String?, clientPaths: [String: String]) {
        guard let outputDir = spec.outputDirectory else { return (nil, [:]) }
        let clientsRoot = outputDir.appending(component: "clients").standardizedFileURL
        var clientPaths: [String: String] = [:]
        var firstExport: ([String: [Float]], [String: [Int]], Int)?
        for peerId in clientParamsByPeer.keys.sorted() {
            let clientDir = try validatedClientDir(clientsRoot: clientsRoot, peerId: peerId)
            var local = clientParamsByPeer[peerId] ?? initial
            for (k, v) in shared { local[k] = v }
            let exported: ([String: [Float]], [String: [Int]], Int)
            if config.mode == .fedMedDualBranch {
                let merged = mergeFedMedExport(local: local, shapes: shapes, gateAlpha: config.dualBranchGateAlpha)
                exported = (merged.weights, merged.shapes, spec.adapterRank * 2)
            } else {
                exported = (local, shapes, spec.adapterRank)
            }
            if firstExport == nil { firstExport = exported }
            try writeLoRADirectory(exported.0, shapes: exported.1, rank: exported.2, scale: spec.adapterScale, to: clientDir)
            clientPaths[peerId] = clientDir.path
        }
        try writeLoRADirectory(
            firstExport?.0 ?? shared,
            shapes: firstExport?.1 ?? shapes,
            rank: firstExport?.2 ?? spec.adapterRank,
            scale: spec.adapterScale,
            to: outputDir
        )
        return (outputDir.path, clientPaths)
    }

    private static func validatedClientDir(clientsRoot: URL, peerId: String) throws(ClusterError) -> URL {
        guard !peerId.isEmpty,
              peerId != ".",
              peerId != "..",
              !peerId.contains("/"),
              !peerId.contains("\\"),
              !peerId.contains("\0") else {
            throw .invalidTopology("unsafe peerId '\(peerId)' for checkpoint export path")
        }
        let clientDir = clientsRoot.appending(component: peerId).standardizedFileURL
        guard clientDir.path.hasPrefix(clientsRoot.path + "/") else {
            throw .invalidTopology("unsafe peerId '\(peerId)' escapes checkpoint directory")
        }
        return clientDir
    }

    package static func mergeFedMedExport(
        local: [String: [Float]],
        shapes: [String: [Int]],
        gateAlpha: Float
    ) -> (weights: [String: [Float]], shapes: [String: [Int]]) {
        var byPath: [String: [String: [Float]]] = [:]
        for (key, vals) in local {
            guard let dot = key.lastIndex(of: ".") else { continue }
            byPath[String(key[..<dot]), default: [:]][String(key[key.index(after: dot)...])] = vals
        }
        var out: [String: [Float]] = [:]
        var outShapes: [String: [Int]] = [:]
        for path in byPath.keys.sorted() {
            guard let bucket = byPath[path],
                  let ga = bucket["global_lora_a"],
                  let gb = bucket["global_lora_b"],
                  let la = bucket["local_lora_a"],
                  let lb = bucket["local_lora_b"],
                  let aShape = shapes["\(path).global_lora_a"], aShape.count == 2,
                  let bShape = shapes["\(path).global_lora_b"], bShape.count == 2,
                  aShape[0] > 0, aShape[1] > 0, bShape[0] > 0, bShape[1] > 0,
                  ga.count == aShape[0] * aShape[1], la.count == aShape[0] * aShape[1],
                  gb.count == bShape[0] * bShape[1], lb.count == bShape[0] * bShape[1] else { continue }
            let merged = FedMedLoRAMath.mergedPair(
                branches: FedMedBranchArrays(
                    globalA: MLXArray(ga, aShape),
                    globalB: MLXArray(gb, bShape),
                    localA: MLXArray(la, aShape),
                    localB: MLXArray(lb, bShape),
                    gateAlpha: gateAlpha
                )
            )
            eval(merged.a, merged.b)
            out["\(path).lora_a"] = merged.a.reshaped(-1).asArray(Float.self)
            out["\(path).lora_b"] = merged.b.reshaped(-1).asArray(Float.self)
            outShapes["\(path).lora_a"] = merged.a.shape
            outShapes["\(path).lora_b"] = merged.b.shape
        }
        return (out, outShapes)
    }

    package static func writeLoRADirectory(
        _ weights: [String: [Float]],
        shapes: [String: [Int]],
        rank: Int,
        scale: Float,
        to directory: URL
    ) throws(ClusterError) {
        var arrays: [String: MLXArray] = [:]
        var layerIndices: Set<Int> = []
        var relativeKeys: Set<String> = []
        for (key, vals) in weights {
            let shape = (shapes[key].flatMap { $0.reduce(1, *) == vals.count ? $0 : nil }) ?? (vals.isEmpty ? nil : [vals.count])
            guard let shape else { continue }
            arrays[key] = MLXArray(vals, shape)
            if let extracted = parseProjectionMeta(key) {
                if let idx = extracted.layerIndex { layerIndices.insert(idx) }
                relativeKeys.insert(extracted.relativeKey)
            }
        }
        let config = LoRAConfiguration(
            numLayers: max(1, layerIndices.count),
            fineTuneType: .lora,
            loraParameters: LoRAConfiguration.LoRAParameters(rank: max(1, rank), scale: scale, keys: relativeKeys.sorted())
        )
        do {
            try withTaskCancellationShield {
                try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
                try JSONEncoder().encode(config).write(to: directory.appending(component: "adapter_config.json"))
                try MLX.save(arrays: arrays, url: directory.appending(component: "adapters.safetensors"))
            }
        } catch {
            throw .malformedFrame("failed writing checkpoint to '\(directory.path)': \(error.localizedDescription)")
        }
    }

    private static func parseProjectionMeta(_ key: String) -> (layerIndex: Int?, relativeKey: String)? {
        let parts = key.split(separator: ".").map(String.init)
        guard parts.count >= 2 else { return nil }
        if let layersIdx = parts.firstIndex(of: "layers"), layersIdx + 2 < parts.count - 1, let idx = Int(parts[layersIdx + 1]) {
            return (idx, parts[(layersIdx + 2) ..< (parts.count - 1)].joined(separator: "."))
        }
        return (nil, parts[..<(parts.count - 1)].joined(separator: "."))
    }
}
