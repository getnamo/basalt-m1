import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers

package struct ClusterWorkerExecutionContext {
    package var peerId: String
    package var params: [String: [Float]]
    package var shapes: [String: [Int]]
    package var fallbackBatches: [[Int32]]

    package init(
        peerId: String,
        params: [String: [Float]],
        shapes: [String: [Int]],
        fallbackBatches: [[Int32]]
    ) {
        self.peerId = peerId
        self.params = params
        self.shapes = shapes
        self.fallbackBatches = fallbackBatches
    }
}

package enum DistributedBatchLossMath {
    package static func padTokenBatch(_ samples: [[Int32]]) -> (inputs: MLXArray, targets: MLXArray, mask: MLXArray)? {
        let usable = samples.filter { $0.count >= 2 }
        guard !usable.isEmpty else { return nil }
        let maxLen = max(10, usable.reduce(0) { max($0, $1.count) })
        let b = usable.count
        var tokens = [Int32](repeating: 0, count: b * maxLen)
        var targetMask = [Float](repeating: 0, count: b * (maxLen - 1))
        for (rowIdx, row) in usable.enumerated() {
            let offset = rowIdx * maxLen
            for i in row.indices { tokens[offset + i] = row[i] }
            let maskOffset = rowIdx * (maxLen - 1)
            for i in 0 ..< (row.count - 1) { targetMask[maskOffset + i] = 1 }
        }
        let arr = MLXArray(tokens, [b, maxLen])
        return (arr[0..., ..<(maxLen - 1)], arr[0..., 1...], MLXArray(targetMask, [b, maxLen - 1]))
    }

    private static func maskedLossModule(
        module: Module,
        batch: (inputs: MLXArray, targets: MLXArray, mask: MLXArray),
        anchorParams: [String: MLXArray]?,
        fedProxMu: Float
    ) -> MLXArray {
        guard let lm = module as? any LanguageModel else { return MLXArray(0.0, dtype: .float32) }
        let logits = lm(LMInput.Text(tokens: batch.inputs), cache: nil, state: nil).logits
        let perToken = crossEntropy(logits: logits, targets: batch.targets, reduction: .none)
        let denom = maximum(MLXArray(1.0, dtype: .float32), batch.mask.sum())
        var total = (perToken.asType(.float32) * batch.mask).sum() / denom
        if fedProxMu > 0, let anchorParams {
            var prox = MLXArray(0.0, dtype: .float32)
            for (key, param) in module.trainableParameters().flattened() {
                if let ref = anchorParams[key] {
                    let diff = param.asType(.float32) - ref.asType(.float32)
                    prox = prox + (diff * diff).sum()
                }
            }
            total = total + (0.5 * fedProxMu) * prox
        }
        return total
    }

    package static func computeMaskedLossAndGradients(
        model: any LanguageModel,
        samples: [[Int32]],
        anchorParams: [String: MLXArray]? = nil,
        fedProxMu: Float = 0
    ) -> (loss: Float, gradients: [String: [Float]])? {
        let usable = samples.filter { $0.count >= 2 }
        guard !usable.isEmpty else { return nil }
        if usable.count <= 2 {
            return singleChunkLossAndGradients(model: model, samples: usable, anchorParams: anchorParams, fedProxMu: fedProxMu)
        }
        return accumulatedLossAndGradients(model: model, usable: usable, anchorParams: anchorParams, fedProxMu: fedProxMu)
    }

    private static func singleChunkLossAndGradients(
        model: any LanguageModel,
        samples: [[Int32]],
        anchorParams: [String: MLXArray]?,
        fedProxMu: Float
    ) -> (loss: Float, gradients: [String: [Float]])? {
        guard let batch = padTokenBatch(samples) else { return nil }
        let root = model as Module
        let wasTraining = root.training
        root.train(true)
        defer { root.train(wasTraining) }
        let vg = valueAndGrad(model: root) { (mod: Module, _: MLXArray, _: MLXArray) -> MLXArray in
            maskedLossModule(module: mod, batch: batch, anchorParams: anchorParams, fedProxMu: fedProxMu)
        }
        let (lossArr, gradParams) = vg(root, batch.inputs, batch.targets)
        let flatGrads = gradParams.flattened()
        eval([lossArr] + flatGrads.map(\.1))
        var outGrads: [String: [Float]] = [:]
        outGrads.reserveCapacity(flatGrads.count)
        for (key, arr) in flatGrads {
            outGrads[key] = arr.asType(.float32).reshaped(-1).asArray(Float.self)
        }
        return (lossArr.item(Float.self), outGrads)
    }

    private static func accumulatedLossAndGradients(
        model: any LanguageModel,
        usable: [[Int32]],
        anchorParams: [String: MLXArray]?,
        fedProxMu: Float
    ) -> (loss: Float, gradients: [String: [Float]])? {
        var totalTokens = 0
        var weightedLoss: Double = 0
        var gradSums: [String: [Double]] = [:]
        var idx = 0
        while idx < usable.count {
            let end = min(usable.count, idx + 2)
            let chunk = Array(usable[idx ..< end])
            idx = end
            let tokCount = max(1, chunk.reduce(0) { $0 + ($1.count - 1) })
            guard let part = singleChunkLossAndGradients(model: model, samples: chunk, anchorParams: anchorParams, fedProxMu: fedProxMu) else {
                continue
            }
            totalTokens += tokCount
            weightedLoss += Double(part.loss) * Double(tokCount)
            for (k, g) in part.gradients {
                var acc = gradSums[k] ?? [Double](repeating: 0, count: g.count)
                for i in g.indices { acc[i] += Double(g[i]) * Double(tokCount) }
                gradSums[k] = acc
            }
        }
        guard totalTokens > 0 else { return nil }
        let inv = 1.0 / Double(totalTokens)
        let averaged = gradSums.mapValues { vals in vals.map { Float($0 * inv) } }
        return (Float(weightedLoss * inv), averaged)
    }

    @discardableResult
    package static func trainSingleStep(
        model: any LanguageModel,
        optimizer: AdamW,
        samples: [[Int32]],
        anchorParams: [String: MLXArray]? = nil,
        fedProxMu: Float = 0
    ) -> Float {
        guard let batch = padTokenBatch(samples) else { return 0 }
        let root = model as Module
        let wasTraining = root.training
        root.train(true)
        defer { root.train(wasTraining) }
        let vg = valueAndGrad(model: root) { (mod: Module, _: MLXArray, _: MLXArray) -> MLXArray in
            maskedLossModule(module: mod, batch: batch, anchorParams: anchorParams, fedProxMu: fedProxMu)
        }
        let (loss, grads) = vg(root, batch.inputs, batch.targets)
        optimizer.update(model: root, gradients: grads)
        eval(root, optimizer, loss)
        return loss.item(Float.self)
    }

    package static func evaluateMeanCE(model: any LanguageModel, batch: [[Int32]]) -> Float {
        guard let padded = padTokenBatch(batch) else { return 0 }
        let logits = model(LMInput.Text(tokens: padded.inputs), cache: nil, state: nil).logits
        let perToken = crossEntropy(logits: logits, targets: padded.targets, reduction: .none)
        let denom = maximum(MLXArray(1.0, dtype: .float32), padded.mask.sum())
        let loss = (perToken.asType(.float32) * padded.mask).sum() / denom
        eval(loss)
        return loss.item(Float.self)
    }
}

package enum ClusterWorkerComputeMath {
    package static func executeOnModel(
        model: any LanguageModel,
        request: ClusterWorkRequest,
        context: ClusterWorkerExecutionContext,
        efByKey: inout [String: EF21ResidualState]
    ) throws(ClusterError) -> (response: ClusterWorkResponse, updatedParams: [String: [Float]]) {
        do {
            switch request {
            case .hessian(let blocks, let batches, _):
                let computed = try DistributedHessianAggregator.computeHessianShard(
                    model: model, blockIndices: Set(blocks), tokenBatches: batches)
                return (.hessian(hessianSums: computed.hessianSums, tokenCounts: computed.tokenCounts), context.params)
            case .pvGradients(let blocks, let maxExperts, let payloads):
                let teacherBatches = payloads.map { $0.toTeacherBatch() }
                let computed = try DistributedHessianAggregator.computePVGradientShard(
                    model: model, blockIndices: Set(blocks), maxSwitchExperts: maxExperts, batches: teacherBatches)
                return (.pvGradients(meanGradients: computed.meanGradients, sampleCount: computed.sampleCount), context.params)
            case .zero2GradStep(_, let batches, let wireParams):
                return try runZeRO2GradStep(model: model, batches: batches, wireParams: wireParams, context: context)
            case .dilocoInnerRound(let round, let innerSteps, let lr, let batches, let wireGlobal, let rank):
                return try ClusterWorkerFederatedMath.runDiLoCoRound(
                    model: model,
                    roundSpec: DiLoCoRoundSpec(round: round, innerSteps: innerSteps, lr: lr, rank: rank, batches: batches, wireGlobal: wireGlobal),
                    context: context,
                    efByKey: &efByKey
                )
            case .perFedLoRARound(let round, let config, let lr, let batches, let wireShared):
                return try ClusterWorkerFederatedMath.runPerFedLoRARound(
                    model: model,
                    roundSpec: PerFedRoundSpec(round: round, config: config, lr: lr, batches: batches, wireShared: wireShared),
                    context: context,
                    efByKey: &efByKey
                )
            case .syncSharedParameters(let fedMode, let wireParams):
                return try runSyncParameters(model: model, fedMode: fedMode, wireParams: wireParams, context: context)
            }
        } catch let err as ClusterError {
            throw err
        } catch {
            throw .malformedFrame("worker compute failure on '\(context.peerId)': \(error.localizedDescription)")
        }
    }

    static func decodeCheckedFloats(
        _ serialized: SerializedTensor,
        key: String,
        activeShapes: [String: [Int]]
    ) throws(ClusterError) -> (floats: [Float], shape: [Int]) {
        let decoded = try serialized.decodeFloats()
        if let expected = activeShapes[key] {
            guard expected == serialized.shape else {
                throw .malformedFrame("tensor shape mismatch for '\(key)': expected \(expected), got \(serialized.shape)")
            }
            return (decoded, expected)
        }
        return (decoded, serialized.shape)
    }

    private static func runSyncParameters(
        model: any LanguageModel,
        fedMode: FederatedPEFTMode?,
        wireParams: [String: SerializedTensor],
        context: ClusterWorkerExecutionContext
    ) throws(ClusterError) -> (ClusterWorkResponse, [String: [Float]]) {
        if let fedMode {
            try PerFedLoRAAggregator.validateWireKeys(wireParams.keys, mode: fedMode, peerId: "coordinator")
        }
        var active = context.params
        let activeShapes = context.shapes.isEmpty ? DiLoCoTrainer.extractShapes(from: model) : context.shapes
        for (key, serialized) in wireParams {
            active[key] = try decodeCheckedFloats(serialized, key: key, activeShapes: activeShapes).floats
        }
        DiLoCoTrainer.applyTrainableMap(active, shapes: activeShapes, to: model)
        return (.syncAck(peerId: context.peerId), active)
    }

    private static func runZeRO2GradStep(
        model: any LanguageModel,
        batches: [[Int32]],
        wireParams: [String: SerializedTensor],
        context: ClusterWorkerExecutionContext
    ) throws(ClusterError) -> (ClusterWorkResponse, [String: [Float]]) {
        let resolvedBatches = batches.isEmpty ? context.fallbackBatches : batches
        guard !resolvedBatches.isEmpty else {
            throw .invalidTopology("zero2 worker '\(context.peerId)' received empty token batches")
        }
        let started = ContinuousClock.now
        var active = context.params
        let activeShapes = context.shapes.isEmpty ? DiLoCoTrainer.extractShapes(from: model) : context.shapes
        for (key, serialized) in wireParams {
            active[key] = try decodeCheckedFloats(serialized, key: key, activeShapes: activeShapes).floats
        }
        DiLoCoTrainer.applyTrainableMap(active, shapes: activeShapes, to: model)
        guard let step = DistributedBatchLossMath.computeMaskedLossAndGradients(model: model, samples: resolvedBatches) else {
            throw .malformedFrame("zero2 worker '\(context.peerId)' failed gradient computation on batch")
        }
        var serializedGrads: [String: SerializedTensor] = [:]
        serializedGrads.reserveCapacity(step.gradients.count)
        for (key, gradVec) in step.gradients {
            serializedGrads[key] = SerializedTensor.fromFloats(gradVec, shape: activeShapes[key] ?? [gradVec.count])
        }
        let telemetry = DistributedWorkerTelemetry(
            peerId: context.peerId, stepDurationSeconds: durationSeconds(since: started),
            meanLoss: step.loss, sampleCount: resolvedBatches.count
        )
        return (.zero2GradStep(gradients: serializedGrads, telemetry: telemetry), active)
    }

    static func durationSeconds(since start: ContinuousClock.Instant) -> Double {
        let dur = start.duration(to: .now)
        return Double(dur.components.seconds) + Double(dur.components.attoseconds) * 1e-18
    }
}

struct DiLoCoRoundSpec {
    let round: Int
    let innerSteps: Int
    let lr: Float
    let rank: Int
    let batches: [[Int32]]
    let wireGlobal: [String: SerializedTensor]
}

struct PerFedRoundSpec {
    let round: Int
    let config: PerFedLoRAConfig
    let lr: Float
    let batches: [[Int32]]
    let wireShared: [String: SerializedTensor]
}

struct InnerStepSchedule {
    let batches: [[Int32]]
    let round: Int
    let steps: Int
    let anchorParams: [String: MLXArray]?
    let fedProxMu: Float
}

enum ClusterWorkerFederatedMath {
    static func runDiLoCoRound(
        model: any LanguageModel,
        roundSpec: DiLoCoRoundSpec,
        context: ClusterWorkerExecutionContext,
        efByKey: inout [String: EF21ResidualState]
    ) throws(ClusterError) -> (ClusterWorkResponse, [String: [Float]]) {
        let resolvedBatches = roundSpec.batches.isEmpty ? context.fallbackBatches : roundSpec.batches
        guard !resolvedBatches.isEmpty else {
            throw .invalidTopology("diloco worker '\(context.peerId)' received empty token batches")
        }
        let started = ContinuousClock.now
        var globalMap: [String: [Float]] = [:]
        var activeShapes = context.shapes.isEmpty ? DiLoCoTrainer.extractShapes(from: model) : context.shapes
        for (key, serialized) in roundSpec.wireGlobal {
            let decoded = try ClusterWorkerComputeMath.decodeCheckedFloats(serialized, key: key, activeShapes: activeShapes)
            globalMap[key] = decoded.floats
            activeShapes[key] = decoded.shape
        }
        DiLoCoTrainer.applyTrainableMap(globalMap, shapes: activeShapes, to: model)
        let innerOpt = AdamW(learningRate: roundSpec.lr, weightDecay: 0.01)
        let schedule = InnerStepSchedule(
            batches: resolvedBatches, round: roundSpec.round, steps: max(1, roundSpec.innerSteps), anchorParams: nil, fedProxMu: 0
        )
        let stats = runInnerSteps(model: model, optimizer: innerOpt, schedule: schedule)
        let updatedLocal = DiLoCoTrainer.extractTrainableMap(from: model)
        var rawPseudo: [String: SerializedTensor] = [:]
        var packets: [String: PowerSGDLowRankPacket] = [:]
        for key in globalMap.keys.sorted() {
            guard let gTheta = globalMap[key], let lTheta = updatedLocal[key] else { continue }
            guard gTheta.count == lTheta.count else {
                throw .malformedFrame("diloco parameter length mismatch for '\(key)': \(gTheta.count) vs \(lTheta.count)")
            }
            var delta = [Float](repeating: 0, count: gTheta.count)
            for i in gTheta.indices { delta[i] = gTheta[i] - lTheta[i] }
            let shape = activeShapes[key] ?? [delta.count]
            if roundSpec.rank > 0 {
                let (rows, cols) = DiLoCoTrainer.factor2D(shape: shape, total: delta.count)
                var keyEF = efByKey[key] ?? EF21ResidualState(dimension: delta.count)
                packets[key] = keyEF.stepPowerSGD(target: delta, rows: rows, cols: cols, rank: roundSpec.rank).packet
                efByKey[key] = keyEF
            } else {
                rawPseudo[key] = SerializedTensor.fromFloats(delta, shape: shape)
            }
        }
        let telemetry = DistributedWorkerTelemetry(
            peerId: context.peerId, stepDurationSeconds: ClusterWorkerComputeMath.durationSeconds(since: started),
            meanLoss: stats.meanLoss, sampleCount: max(1, stats.sampleCount)
        )
        return (.dilocoInnerRound(pseudoGradients: rawPseudo, powerSGDPackets: packets, telemetry: telemetry), updatedLocal)
    }

    static func runPerFedLoRARound(
        model: any LanguageModel,
        roundSpec: PerFedRoundSpec,
        context: ClusterWorkerExecutionContext,
        efByKey: inout [String: EF21ResidualState]
    ) throws(ClusterError) -> (ClusterWorkResponse, [String: [Float]]) {
        let resolvedBatches = roundSpec.batches.isEmpty ? context.fallbackBatches : roundSpec.batches
        guard !resolvedBatches.isEmpty else {
            throw .invalidTopology("federated worker '\(context.peerId)' received empty token batches")
        }
        try PerFedLoRAAggregator.validateWireKeys(roundSpec.wireShared.keys, mode: roundSpec.config.mode, peerId: "coordinator")
        let started = ContinuousClock.now
        var activeShapes = context.shapes.isEmpty ? DiLoCoTrainer.extractShapes(from: model) : context.shapes
        var mergedInit = context.params.isEmpty ? DiLoCoTrainer.extractTrainableMap(from: model) : context.params
        var anchorVectors: [String: [Float]] = [:]
        var anchorArrays: [String: MLXArray] = [:]
        for (key, tensor) in roundSpec.wireShared {
            let decoded = try ClusterWorkerComputeMath.decodeCheckedFloats(tensor, key: key, activeShapes: activeShapes)
            mergedInit[key] = decoded.floats
            anchorVectors[key] = decoded.floats
            activeShapes[key] = decoded.shape
            anchorArrays[key] = MLXArray(decoded.floats, decoded.shape)
        }
        DiLoCoTrainer.applyTrainableMap(mergedInit, shapes: activeShapes, to: model)
        let innerOpt = AdamW(learningRate: roundSpec.lr, weightDecay: 0.0)
        let schedule = InnerStepSchedule(
            batches: resolvedBatches, round: roundSpec.round, steps: roundSpec.config.innerSteps,
            anchorParams: roundSpec.config.fedProxMu > 0 ? anchorArrays : nil, fedProxMu: roundSpec.config.fedProxMu
        )
        let stats = runInnerSteps(model: model, optimizer: innerOpt, schedule: schedule)
        let updatedLocal = DiLoCoTrainer.extractTrainableMap(from: model)
        let encoded = encodeFederatedWireOutput(
            updatedLocal: updatedLocal, anchorVectors: anchorVectors, shapes: activeShapes, config: roundSpec.config, efByKey: &efByKey
        )
        let telemetry = DistributedWorkerTelemetry(
            peerId: context.peerId, stepDurationSeconds: ClusterWorkerComputeMath.durationSeconds(since: started),
            meanLoss: stats.meanLoss, sampleCount: max(1, resolvedBatches.count)
        )
        return (.perFedLoRARound(
            sharedParameters: encoded.shared, powerSGDPackets: encoded.packets, shapes: encoded.shapes, telemetry: telemetry
        ), updatedLocal)
    }

    private static func runInnerSteps(
        model: any LanguageModel,
        optimizer: AdamW,
        schedule: InnerStepSchedule
    ) -> (meanLoss: Float, sampleCount: Int) {
        let count = max(1, schedule.steps)
        let stride = max(1, min(4, schedule.batches.count / count))
        var lossSum: Double = 0
        var totalTokens = 0
        for step in 0 ..< count {
            let start = (schedule.round * count + step) * stride % schedule.batches.count
            var miniBatch: [[Int32]] = []
            miniBatch.reserveCapacity(stride)
            for offset in 0 ..< stride {
                let row = schedule.batches[(start + offset) % schedule.batches.count]
                miniBatch.append(row)
                totalTokens += row.count
            }
            lossSum += Double(DistributedBatchLossMath.trainSingleStep(
                model: model, optimizer: optimizer, samples: miniBatch,
                anchorParams: schedule.anchorParams, fedProxMu: schedule.fedProxMu
            ))
        }
        return (Float(lossSum / Double(count)), totalTokens)
    }

    private static func encodeFederatedWireOutput(
        updatedLocal: [String: [Float]],
        anchorVectors: [String: [Float]],
        shapes: [String: [Int]],
        config: PerFedLoRAConfig,
        efByKey: inout [String: EF21ResidualState]
    ) -> (shared: [String: SerializedTensor], packets: [String: PowerSGDLowRankPacket], shapes: [String: [Int]]) {
        let filtered = PerFedLoRAAggregator.filterSharedParameters(updatedLocal, mode: config.mode)
        var wireTensors: [String: SerializedTensor] = [:]
        var packets: [String: PowerSGDLowRankPacket] = [:]
        var wireShapes: [String: [Int]] = [:]
        for key in filtered.keys.sorted() {
            guard let vals = filtered[key] else { continue }
            let shape = shapes[key] ?? [vals.count]
            wireShapes[key] = shape
            if config.powerSGDRank > 0, let anchor = anchorVectors[key], anchor.count == vals.count {
                var delta = [Float](repeating: 0, count: vals.count)
                for i in vals.indices { delta[i] = vals[i] - anchor[i] }
                let (rows, cols) = DiLoCoTrainer.factor2D(shape: shape, total: vals.count)
                var keyEF = efByKey[key] ?? EF21ResidualState(dimension: vals.count)
                packets[key] = keyEF.stepPowerSGD(target: delta, rows: rows, cols: cols, rank: config.powerSGDRank).packet
                efByKey[key] = keyEF
            } else {
                wireTensors[key] = SerializedTensor.fromFloats(vals, shape: shape)
            }
        }
        return (wireTensors, packets, wireShapes)
    }
}

extension LoopbackComputeGate {
    package func bootstrapSharedAdapter(
        config: SharedModelSlotConfig
    ) async throws(BasaltError) -> (shapes: [String: [Int]], initialParameters: [String: [Float]]) {
        if let sharedContainer {
            let extracted = try await MLXInferenceEngine.labRun(sharedContainer, "shared adapter attach") { context in
                try Self.ensureAdapterAttached(on: context.model, config: config)
                return (DiLoCoTrainer.extractShapes(from: context.model), DiLoCoTrainer.extractTrainableMap(from: context.model))
            }
            setPeerShapes(extracted.0)
            return extracted
        }
        if let sharedStandaloneModel {
            try Self.ensureAdapterAttached(on: sharedStandaloneModel, config: config)
            let sh = DiLoCoTrainer.extractShapes(from: sharedStandaloneModel)
            setPeerShapes(sh)
            return (sh, DiLoCoTrainer.extractTrainableMap(from: sharedStandaloneModel))
        }
        if let firstModel = models.values.first {
            try Self.ensureAdapterAttached(on: firstModel, config: config)
            let sh = DiLoCoTrainer.extractShapes(from: firstModel)
            setPeerShapes(sh)
            return (sh, DiLoCoTrainer.extractTrainableMap(from: firstModel))
        }
        throw .modelNotLoaded
    }

    private static func ensureAdapterAttached(on model: Module, config: SharedModelSlotConfig) throws(BasaltError) {
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else { return }
        if config.federatedMode == .fedMedDualBranch {
            _ = try FedMedLoRAAttachment.attach(
                to: model, rank: config.rank, scale: config.scale, gateAlpha: config.dualBranchGateAlpha
            )
        } else {
            _ = try MLXInferenceEngine.attachLoRA(to: model, rank: config.rank, scale: config.scale)
        }
    }

    package func execute(peerId: String, request: ClusterWorkRequest) async throws(ClusterError) -> ClusterWorkResponse {
        if let hook = consumeExecuteHook() { await hook() }
        let context = ClusterWorkerExecutionContext(
            peerId: peerId, params: peerParameters[peerId] ?? [:], shapes: peerShapes, fallbackBatches: peerBatches[peerId] ?? []
        )
        var efByKey = peerEF21[peerId] ?? [:]
        let result: (response: ClusterWorkResponse, updatedParams: [String: [Float]])
        if let model = models[peerId] {
            result = try ClusterWorkerComputeMath.executeOnModel(
                model: model, request: request, context: context, efByKey: &efByKey)
        } else if let sharedStandaloneModel {
            result = try ClusterWorkerComputeMath.executeOnModel(
                model: sharedStandaloneModel, request: request, context: context, efByKey: &efByKey)
        } else if let sharedContainer {
            let outcome = try await executeInContainer(sharedContainer, request: request, context: context, efByKey: efByKey)
            guard peerParameters[peerId] != nil else {
                throw .peerDisconnected(peerId: peerId, reason: "rank removed while executing")
            }
            peerParameters[peerId] = outcome.updatedParams
            peerEF21[peerId] = outcome.efByKey
            return outcome.response
        } else {
            throw .peerDisconnected(peerId: peerId, reason: "rank model is not resident")
        }
        peerParameters[peerId] = result.updatedParams
        peerEF21[peerId] = efByKey
        return result.response
    }

    private func executeInContainer(
        _ container: ModelContainer,
        request: ClusterWorkRequest,
        context: ClusterWorkerExecutionContext,
        efByKey: [String: EF21ResidualState]
    ) async throws(ClusterError) -> (response: ClusterWorkResponse, updatedParams: [String: [Float]], efByKey: [String: EF21ResidualState]) {
        do {
            return try await container.performEvaluating(nonSendable: ()) { modelContext, _ in
                var mutableEF = efByKey
                let out = try ClusterWorkerComputeMath.executeOnModel(
                    model: modelContext.model, request: request, context: context, efByKey: &mutableEF)
                return (out.response, out.updatedParams, mutableEF)
            }
        } catch let err as ClusterError {
            throw err
        } catch {
            throw .malformedFrame("worker container compute failure on '\(context.peerId)': \(error.localizedDescription)")
        }
    }
}
