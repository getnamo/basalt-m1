import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers

public struct PHOTONLossBreakdown: Sendable, Equatable {
    public let totalLoss: Float
    public let crossEntropyLoss: Float
    public let recursiveLoss: Float
    public let matchedLevelCount: Int
}

public struct PHOTONUpcycleReport: Sendable, Equatable {
    public let copiedTensorCount: Int
    public let initializedBridgeTensorCount: Int
    public let sourceLayerCount: Int
    public let targetBlockCount: Int
    public let missingSourceKeys: [String]
}

public enum PHOTONUpcycler {
    public static func upcycle(
        from sourceModel: Module,
        configuration: PHOTONConfiguration
    ) throws(BasaltError) -> (model: PHOTONModel, report: PHOTONUpcycleReport) {
        let validated = try configuration.validated()
        let photon = PHOTONModel(validated)
        let weights = Dictionary(sourceModel.parameters().flattened(), uniquingKeysWith: { _, latest in latest })
        let report = try upcycleWeights(from: weights, into: photon)
        return (photon, report)
    }

    public static func upcycleWeights(
        from sourceWeights: [String: MLXArray],
        into model: PHOTONModel
    ) throws(BasaltError) -> PHOTONUpcycleReport {
        let normalized = normalizeSourceKeys(sourceWeights)
        let srcLayerCount = detectSourceLayerCount(in: normalized)
        guard srcLayerCount > 0 else {
            throw .modelConfigurationInvalid(
                path: model.configuration.modelType,
                reason: "upcycleWeights requires at least one source Transformer layer under model.layers.0"
            )
        }
        var patch = PHOTONWeightPatchBuffer()
        try collectEmbeddingAndHeadUpdates(from: normalized, into: model, patch: &patch)
        let targetBlocks = try collectTransformerBlockUpdates(
            from: normalized, sourceLayers: srcLayerCount, into: model, patch: &patch
        )
        let bridgeCount = collectBridgeInitializations(into: model, updates: &patch.updates)
        model.update(parameters: ModuleParameters.unflattened(patch.updates))
        eval(model)
        model.invalidateCompiledTraces()
        return PHOTONUpcycleReport(
            copiedTensorCount: patch.updates.count - bridgeCount,
            initializedBridgeTensorCount: bridgeCount,
            sourceLayerCount: srcLayerCount,
            targetBlockCount: targetBlocks,
            missingSourceKeys: patch.missing
        )
    }

    public static func evaluateLoss(
        model: PHOTONModel, tokens: MLXArray, mask: MLXArray? = nil, alpha: Float? = nil
    ) throws(BasaltError) -> PHOTONLossBreakdown {
        let batchTokens = try validatedTokenBatch(tokens, model: model)
        let resolvedAlpha = try validatedAlpha(alpha ?? model.configuration.recursiveLossAlpha, model: model)
        let out = computeLossArrays(model: model, tokens: batchTokens, mask: mask, alpha: resolvedAlpha)
        eval(out.total, out.ce, out.rec)
        return try buildBreakdown(total: out.total, ce: out.ce, rec: out.rec, levels: out.levelCount, model: model)
    }

    public static func trainStep(
        model: PHOTONModel, optimizer: some Optimizer, tokens: MLXArray, mask: MLXArray? = nil, alpha: Float? = nil
    ) throws(BasaltError) -> PHOTONLossBreakdown {
        let batchTokens = try validatedTokenBatch(tokens, model: model)
        let resolvedAlpha = try validatedAlpha(alpha ?? model.configuration.recursiveLossAlpha, model: model)
        let wasTraining = model.training
        model.train(true)
        defer { model.train(wasTraining) }
        eval(model)
        let lossGrad = valueAndGrad(model: model) { (mod: PHOTONModel, arrays: [MLXArray]) -> [MLXArray] in
            let maskArg = arrays.count > 1 ? arrays[1] : nil
            let computed = computeLossArrays(model: mod, tokens: arrays[0], mask: maskArg, alpha: resolvedAlpha)
            return [computed.total]
        }
        let inputs = mask.map { [batchTokens, $0] } ?? [batchTokens]
        let (values, grads) = lossGrad(model, inputs)
        optimizer.update(model: model, gradients: grads)
        eval(values[0], model, optimizer)
        let updated = computeLossArrays(model: model, tokens: batchTokens, mask: mask, alpha: resolvedAlpha)
        eval(updated.total, updated.ce, updated.rec)
        return try buildBreakdown(
            total: updated.total, ce: updated.ce, rec: updated.rec, levels: updated.levelCount, model: model
        )
    }
}

extension PHOTONUpcycler {
    static func computeLossArrays(
        model: PHOTONModel, tokens: MLXArray, mask: MLXArray?, alpha: Float
    ) -> (total: MLXArray, ce: MLXArray, rec: MLXArray, levelCount: Int) {
        let encoderStates = encodeAllLevels(model: model, tokens: tokens)
        let dtype = encoderStates[0].dtype
        let decoded = decodeAllLevelsForLoss(model: model, tokens: tokens, encoderStates: encoderStates, dtype: dtype)
        let ce = computeNextTokenCrossEntropy(model: model, hiddenStates: decoded.tokenHidden, tokens: tokens, mask: mask)
        let rec = decoded.recLosses.isEmpty
            ? MLXArray(Float(0))
            : (decoded.recLosses.reduce(MLXArray(Float(0)), +) / Float(decoded.recLosses.count))
        return (total: ce + alpha * rec, ce: ce, rec: rec, levelCount: decoded.recLosses.count)
    }

    static func encodeAllLevels(model: PHOTONModel, tokens: MLXArray) -> [MLXArray] {
        let config = model.configuration
        var states: [MLXArray] = [model.encoderEmbedTokens(tokens)]
        for levelIdx in 0 ..< config.levels {
            let prev = states[levelIdx]
            let chunk = config.chunkFactors[levelIdx]
            let complete = prev.dim(1) / chunk
            if complete > 0 {
                let aligned = prev[0..., ..<(complete * chunk), 0...]
                let chunked = model.levels[levelIdx].chunker(aligned)
                states.append(model.levels[levelIdx].encoder(chunked, caches: nil))
            } else {
                states.append(MLXArray.zeros([prev.dim(0), 0, config.hiddenDim], dtype: prev.dtype))
            }
        }
        return states
    }

    static func decodeAllLevelsForLoss(
        model: PHOTONModel, tokens: MLXArray, encoderStates: [MLXArray], dtype: DType
    ) -> (tokenHidden: MLXArray, recLosses: [MLXArray]) {
        let config = model.configuration
        var recLosses: [MLXArray] = []
        var parentPredictions: MLXArray?
        for levelIdx in stride(from: config.levels - 1, through: 1, by: -1) {
            let decodedLevel = decodeIntermediateLevel(
                model: model, levelIdx: levelIdx, parentCond: parentPredictions,
                encoderStates: encoderStates, dtype: dtype
            )
            if let recLoss = decodedLevel.recLoss { recLosses.append(recLoss) }
            parentPredictions = decodedLevel.childConditioning
        }
        let tokenHidden = decodeTokenLevel(
            model: model, decEmbeds: model.decoderEmbedTokens(tokens), parentCond: parentPredictions,
            encoderTop: config.levels == 1 ? encoderStates[1] : nil, batchSize: tokens.dim(0)
        )
        return (tokenHidden: tokenHidden, recLosses: recLosses)
    }

    private struct PHOTONChunkPrefix {
        let decoded: MLXArray?
        let target: MLXArray?
        let startLatent: MLXArray
    }

    private static func decodeIntermediateLevel(
        model: PHOTONModel,
        levelIdx: Int,
        parentCond: MLXArray?,
        encoderStates: [MLXArray],
        dtype: DType
    ) -> (childConditioning: MLXArray, recLoss: MLXArray?) {
        let config = model.configuration
        let b = encoderStates[0].dim(0)
        let startLatent = broadcast(model.levels[levelIdx].startLatent.asType(dtype), to: [b, 1, config.hiddenDim])
        let chunkOut = decodeIntermediateCompleteChunks(
            model: model, levelIdx: levelIdx, parentCond: parentCond,
            encoderStates: encoderStates, startLatent: startLatent
        )
        return appendIntermediateTail(
            model: model, levelIdx: levelIdx, parentCond: parentCond,
            encoderStates: encoderStates, prefix: chunkOut
        )
    }

    private static func decodeIntermediateCompleteChunks(
        model: PHOTONModel,
        levelIdx: Int,
        parentCond: MLXArray?,
        encoderStates: [MLXArray],
        startLatent: MLXArray
    ) -> PHOTONChunkPrefix {
        let config = model.configuration
        let level = model.levels[levelIdx]
        let childStates = encoderStates[levelIdx]
        let selfStates = encoderStates[levelIdx + 1]
        let completeChunks = selfStates.dim(1)
        guard completeChunks > 0 else { return PHOTONChunkPrefix(decoded: nil, target: nil, startLatent: startLatent) }
        let b = childStates.dim(0)
        let chunk = config.chunkFactors[levelIdx]
        let condStream = resolveChunkConditioningStream(
            completeChunks: completeChunks, isTopLevel: levelIdx == config.levels - 1,
            selfStates: selfStates, parentCond: parentCond, startLatent: startLatent
        )
        let u = level.converter(condStream)
        let alignedTarget = childStates[0..., ..<(completeChunks * chunk), 0...]
        let history = chunk > 1 ? alignedTarget.reshaped(b, completeChunks, chunk, config.hiddenDim)[0..., 0..., ..<(chunk - 1), 0...] : nil
        let decoded = level.decoder.decodeParallelChunks(conditioning: u, history: history)
            .reshaped(b, completeChunks * chunk, config.hiddenDim)
        return PHOTONChunkPrefix(decoded: decoded, target: alignedTarget, startLatent: startLatent)
    }
}

extension PHOTONUpcycler {
    private static func appendIntermediateTail(
        model: PHOTONModel,
        levelIdx: Int,
        parentCond: MLXArray?,
        encoderStates: [MLXArray],
        prefix: PHOTONChunkPrefix
    ) -> (childConditioning: MLXArray, recLoss: MLXArray?) {
        let config = model.configuration
        let level = model.levels[levelIdx]
        let childStates = encoderStates[levelIdx]
        let selfStates = encoderStates[levelIdx + 1]
        let chunk = config.chunkFactors[levelIdx]
        let condLen = config.conditioningLengths[levelIdx]
        let completeChunks = selfStates.dim(1)
        let totalChildLen = childStates.dim(1)
        let rem = totalChildLen - completeChunks * chunk
        let tailLatent = resolveTailLatent(
            completeChunks: completeChunks,
            isTopLevel: levelIdx == config.levels - 1,
            selfStates: selfStates,
            parentCond: parentCond,
            startLatent: prefix.startLatent
        )
        let uTail = level.converter(tailLatent).reshaped(childStates.dim(0), condLen, config.hiddenDim)
        let tailSlice = rem > 0 ? childStates[0..., (completeChunks * chunk) ..< totalChildLen, 0...] : nil
        let tailInput = tailSlice.map { concatenated([uTail, $0], axis: 1) } ?? uTail
        let tailPredAndNext = level.decoder(tailInput, caches: nil)[0..., (condLen - 1) ..< tailInput.dim(1), 0...]
        let allPreds = prefix.decoded.map { concatenated([$0, tailPredAndNext], axis: 1) } ?? tailPredAndNext
        var recPreds = prefix.decoded.map { [$0] } ?? []
        var recTargets = prefix.target.map { [$0] } ?? []
        if let tailSlice {
            recPreds.append(tailPredAndNext[0..., ..<rem, 0...])
            recTargets.append(tailSlice)
        }
        let recLoss: MLXArray? = recPreds.isEmpty ? nil : cosineDistance(
            recPreds.count == 1 ? recPreds[0] : concatenated(recPreds, axis: 1),
            recTargets.count == 1 ? recTargets[0] : concatenated(recTargets, axis: 1)
        )
        return (childConditioning: allPreds, recLoss: recLoss)
    }

    private static func resolveChunkConditioningStream(
        completeChunks: Int,
        isTopLevel: Bool,
        selfStates: MLXArray,
        parentCond: MLXArray?,
        startLatent: MLXArray
    ) -> MLXArray {
        guard completeChunks > 1 else { return startLatent }
        if isTopLevel {
            return concatenated([startLatent, selfStates[0..., ..<(completeChunks - 1), 0...]], axis: 1)
        }
        if let parentCond, parentCond.dim(1) >= completeChunks {
            return concatenated([startLatent, parentCond[0..., 1 ..< completeChunks, 0...]], axis: 1)
        }
        return broadcast(startLatent, to: [startLatent.dim(0), completeChunks, startLatent.dim(2)])
    }

    private static func resolveTailLatent(
        completeChunks: Int,
        isTopLevel: Bool,
        selfStates: MLXArray,
        parentCond: MLXArray?,
        startLatent: MLXArray
    ) -> MLXArray {
        guard completeChunks > 0 else { return startLatent }
        if isTopLevel {
            return selfStates[0..., (completeChunks - 1) ..< completeChunks, 0...]
        }
        if let parentCond, parentCond.dim(1) > completeChunks {
            return parentCond[0..., completeChunks ..< (completeChunks + 1), 0...]
        }
        return startLatent
    }

    private static func decodeTokenLevel(
        model: PHOTONModel,
        decEmbeds: MLXArray,
        parentCond: MLXArray?,
        encoderTop: MLXArray?,
        batchSize: Int
    ) -> MLXArray {
        let config = model.configuration
        let level0 = model.levels[0]
        let totalLen = decEmbeds.dim(1)
        let chunk = config.chunkFactors[0]
        let condLen = config.conditioningLengths[0]
        let completeChunks = totalLen / chunk
        let isSingleLevel = parentCond == nil
        let startLatent = broadcast(level0.startLatent.asType(decEmbeds.dtype), to: [batchSize, 1, config.hiddenDim])
        var outputs: [MLXArray] = []

        if completeChunks > 0 {
            let condStream = resolveChunkConditioningStream(
                completeChunks: completeChunks,
                isTopLevel: isSingleLevel,
                selfStates: encoderTop ?? startLatent,
                parentCond: parentCond,
                startLatent: startLatent
            )
            let u = level0.converter(condStream)
            let aligned = decEmbeds[0..., ..<(completeChunks * chunk), 0...].reshaped(batchSize, completeChunks, chunk, config.hiddenDim)
            let history = chunk > 1 ? aligned[0..., 0..., ..<(chunk - 1), 0...] : nil
            outputs.append(
                level0.decoder.decodeParallelChunks(conditioning: u, history: history)
                    .reshaped(batchSize, completeChunks * chunk, config.hiddenDim)
            )
        }

        let rem = totalLen - completeChunks * chunk
        if rem > 0 {
            let tailLatent = resolveTailLatent(
                completeChunks: completeChunks,
                isTopLevel: isSingleLevel,
                selfStates: encoderTop ?? startLatent,
                parentCond: parentCond,
                startLatent: startLatent
            )
            let uTail = level0.converter(tailLatent).reshaped(batchSize, condLen, config.hiddenDim)
            let tailInput = rem > 1
                ? concatenated([uTail, decEmbeds[0..., (completeChunks * chunk) ..< (totalLen - 1), 0...]], axis: 1)
                : uTail
            let tailOut = level0.decoder(tailInput, caches: nil)
            outputs.append(tailOut[0..., (condLen - 1) ..< tailInput.dim(1), 0...])
        }
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 1)
    }

    private static func computeNextTokenCrossEntropy(
        model: PHOTONModel,
        hiddenStates: MLXArray,
        tokens: MLXArray,
        mask: MLXArray?
    ) -> MLXArray {
        let seqLen = tokens.dim(1)
        let predHidden = hiddenStates[0..., 1 ..< seqLen, 0...]
        let logits = model.projectLogits(predHidden).asType(.float32)
        let targets = tokens[0..., 1 ..< seqLen]
        let perToken = crossEntropy(logits: logits, targets: targets, reduction: .none)
        if let mask {
            let targetMask = mask[0..., 1 ..< seqLen].asType(.float32)
            return (perToken * targetMask).sum() / MLX.maximum(targetMask.sum(), Float(1))
        }
        return perToken.mean()
    }

    static func cosineDistance(_ predicted: MLXArray, _ target: MLXArray) -> MLXArray {
        let p = predicted.asType(.float32)
        let t = target.asType(.float32)
        let pSq = MLX.maximum(sum(square(p), axis: -1), Float(1e-24))
        let tSq = MLX.maximum(sum(square(t), axis: -1), Float(1e-24))
        let pNorm = MLX.maximum(sqrt(pSq), Float(1e-12))
        let tNorm = MLX.maximum(sqrt(tSq), Float(1e-12))
        let cosSim = sum(p * t, axis: -1) / MLX.maximum(pNorm * tNorm, Float(1e-12))
        return mean(1.0 - cosSim)
    }
}

extension PHOTONUpcycler {
    private struct PHOTONWeightPatchBuffer {
        var updates: [(String, MLXArray)] = []
        var missing: [String] = []
    }

    private static func normalizeSourceKeys(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            let stripped = rawKey.hasPrefix("language_model.")
                ? String(rawKey.dropFirst("language_model.".count))
                : rawKey
            out[stripped] = value
        }
        return out
    }

    private static func detectSourceLayerCount(in weights: [String: MLXArray]) -> Int {
        var count = 0
        while weights["model.layers.\(count).self_attn.q_proj.weight"] != nil { count += 1 }
        return count
    }

    private static func collectEmbeddingAndHeadUpdates(
        from source: [String: MLXArray],
        into model: PHOTONModel,
        patch: inout PHOTONWeightPatchBuffer
    ) throws(BasaltError) {
        let config = model.configuration
        guard let embedWeight = source["model.embed_tokens.weight"] else {
            patch.missing.append("model.embed_tokens.weight")
            throw .modelConfigurationInvalid(path: config.modelType, reason: "source weights missing model.embed_tokens.weight")
        }
        guard embedWeight.ndim == 2, embedWeight.dim(0) == config.vocabSize, embedWeight.dim(1) == config.hiddenDim else {
            throw .modelConfigurationInvalid(
                path: config.modelType,
                reason: "source embed_tokens shape \(embedWeight.shape) does not match [\(config.vocabSize), \(config.hiddenDim)]"
            )
        }
        patch.updates.append(("decoder_embed_tokens.weight", embedWeight))
        let encDim = config.resolvedEncoderEmbedDim
        if encDim == config.hiddenDim {
            patch.updates.append(("encoder_embed_tokens.weight", embedWeight))
        } else if config.hiddenDim.isMultiple(of: encDim) {
            let factor = config.hiddenDim / encDim
            let folded = embedWeight.reshaped(config.vocabSize, encDim, factor).mean(axis: 2) * Float(factor).squareRoot()
            patch.updates.append(("encoder_embed_tokens.weight", folded.asType(embedWeight.dtype)))
        } else {
            patch.updates.append(("encoder_embed_tokens.weight", embedWeight[0..., ..<encDim]))
        }
        if !config.tieWordEmbeddings {
            if let headWeight = source["lm_head.weight"], headWeight.shape == [config.vocabSize, config.hiddenDim] {
                patch.updates.append(("lm_head.weight", headWeight))
            } else {
                patch.missing.append("lm_head.weight")
                patch.updates.append(("lm_head.weight", embedWeight))
            }
        }
    }

    private static func collectTransformerBlockUpdates(
        from source: [String: MLXArray],
        sourceLayers: Int,
        into model: PHOTONModel,
        patch: inout PHOTONWeightPatchBuffer
    ) throws(BasaltError) -> Int {
        let config = model.configuration
        let modelParams = Dictionary(model.parameters().flattened(), uniquingKeysWith: { _, latest in latest })
        let orderedStacks = (0 ..< config.levels).map { ($0, "encoder") }
            + (0 ..< config.levels).reversed().map { ($0, "decoder") }
        var blockIndex = 0
        for (levelIdx, stackName) in orderedStacks {
            let stackPrefix = "levels.\(levelIdx).\(stackName)"
            for layerIdx in 0 ..< config.numLayers {
                let srcLayerIdx = blockIndex % sourceLayers
                try copyBlockWeights(
                    srcPrefix: "model.layers.\(srcLayerIdx)",
                    dstPrefix: "\(stackPrefix).layers.\(layerIdx)",
                    source: source,
                    targetParams: modelParams,
                    patch: &patch
                )
                blockIndex += 1
            }
            if let normWeight = source["model.norm.weight"],
               modelParams["\(stackPrefix).norm.weight"]?.shape == normWeight.shape {
                patch.updates.append(("\(stackPrefix).norm.weight", normWeight))
            }
        }
        return blockIndex
    }

    private static func copyBlockWeights(
        srcPrefix: String,
        dstPrefix: String,
        source: [String: MLXArray],
        targetParams: [String: MLXArray],
        patch: inout PHOTONWeightPatchBuffer
    ) throws(BasaltError) {
        let suffixes = [
            "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
            "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
            "mlp.gate_proj.weight", "mlp.up_proj.weight",
            "mlp.down_proj.weight", "input_layernorm.weight", "post_attention_layernorm.weight",
        ]
        for suffix in suffixes {
            let dstKey = "\(dstPrefix).\(suffix)"
            guard let expected = targetParams[dstKey] else { continue }
            let srcKey = "\(srcPrefix).\(suffix)"
            guard let tensor = source[srcKey] else {
                patch.missing.append(srcKey)
                continue
            }
            guard tensor.shape == expected.shape else {
                throw .modelConfigurationInvalid(
                    path: PHOTONConfiguration.modelType,
                    reason: "upcycle shape mismatch for \(dstKey): got \(tensor.shape), expected \(expected.shape)"
                )
            }
            patch.updates.append((dstKey, tensor))
        }
    }
}

extension PHOTONUpcycler {

    private static func collectBridgeInitializations(
        into model: PHOTONModel,
        updates: inout [(String, MLXArray)]
    ) -> Int {
        let config = model.configuration
        let params = Dictionary(model.parameters().flattened(), uniquingKeysWith: { _, latest in latest })
        var count = 0
        for levelIdx in 0 ..< config.levels {
            let prefix = "levels.\(levelIdx)"
            count += initializeLevelBridge(
                prefix: prefix,
                levelIdx: levelIdx,
                config: config,
                params: params,
                updates: &updates
            )
        }
        return count
    }

    private static func initializeLevelBridge(
        prefix: String,
        levelIdx: Int,
        config: PHOTONConfiguration,
        params: [String: MLXArray],
        updates: inout [(String, MLXArray)]
    ) -> Int {
        var count = 0
        let startKey = "\(prefix).start_latent"
        if let startShape = params[startKey]?.shape {
            updates.append((startKey, MLXRandom.normal(startShape, dtype: .float32) * 0.02))
            count += 1
        }
        let chunkFactor = config.chunkFactors[levelIdx]
        let inDim = levelIdx == 0 ? config.resolvedEncoderEmbedDim : config.hiddenDim
        if let projShape = params["\(prefix).chunker.proj.weight"]?.shape,
           inDim == config.hiddenDim, projShape == [config.hiddenDim, chunkFactor * config.hiddenDim] {
            let eye = MLXArray.eye(config.hiddenDim, dtype: .float32) / Float(chunkFactor)
            updates.append(("\(prefix).chunker.proj.weight", MLX.tiled(eye, repetitions: [1, chunkFactor])))
            count += 1
        }
        if let biasShape = params["\(prefix).chunker.proj.bias"]?.shape {
            updates.append(("\(prefix).chunker.proj.bias", MLXArray.zeros(biasShape, dtype: .float32)))
            count += 1
        }
        let condLen = config.conditioningLengths[levelIdx]
        let convEye = MLXArray.eye(config.hiddenDim, dtype: .float32) / Float(condLen)
        if let convShape = params["\(prefix).converter.conv.weight"]?.shape,
           convShape == [condLen * config.hiddenDim, 1, config.hiddenDim] {
            let tiled = MLX.tiled(convEye, repetitions: [condLen, 1]).reshaped(convShape)
            updates.append(("\(prefix).converter.conv.weight", tiled))
            count += 1
        }
        if let convBiasShape = params["\(prefix).converter.conv.bias"]?.shape {
            updates.append(("\(prefix).converter.conv.bias", MLXArray.zeros(convBiasShape, dtype: .float32)))
            count += 1
        }
        if let linShape = params["\(prefix).converter.proj.weight"]?.shape,
           linShape == [condLen * config.hiddenDim, config.hiddenDim] {
            updates.append(("\(prefix).converter.proj.weight", MLX.tiled(convEye, repetitions: [condLen, 1])))
            count += 1
        }
        return count
    }

    private static func validatedTokenBatch(
        _ tokens: MLXArray,
        model: PHOTONModel
    ) throws(BasaltError) -> MLXArray {
        let batch = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        guard batch.ndim == 2, batch.dim(0) >= 1, batch.dim(1) >= 2 else {
            throw .invalidRequestStructure(details: "PHOTON loss requires [batch, seqLen >= 2] token array")
        }
        return batch
    }

    private static func validatedAlpha(_ alpha: Float, model: PHOTONModel) throws(BasaltError) -> Float {
        guard alpha.isFinite, alpha >= 0 else {
            throw .modelConfigurationInvalid(path: model.configuration.modelType, reason: "recursive_loss_alpha must be finite and >= 0")
        }
        return alpha
    }

    private static func buildBreakdown(
        total: MLXArray,
        ce: MLXArray,
        rec: MLXArray,
        levels: Int,
        model: PHOTONModel
    ) throws(BasaltError) -> PHOTONLossBreakdown {
        let totalVal = total.item(Float.self)
        let ceVal = ce.item(Float.self)
        let recVal = rec.item(Float.self)
        guard totalVal.isFinite, ceVal.isFinite, recVal.isFinite else {
            throw .nonFiniteLogits
        }
        return PHOTONLossBreakdown(
            totalLoss: totalVal,
            crossEntropyLoss: ceVal,
            recursiveLoss: recVal,
            matchedLevelCount: levels
        )
    }
}
