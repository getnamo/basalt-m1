import Accelerate
import BasaltCore
import BasaltDKECore
import CryptoKit
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct WhiteningCalibrationReport: Sendable, Codable, Equatable {
    public let layer: Int
    public let hiddenDim: Int
    public let projectedDim: Int
    public let tokensProcessed: Int
    public let negBankSize: Int
    public let medianEigenvalue: Double
    public let minEigenvalue: Double
    public let maxEigenvalue: Double
    public let flooredEigenvalueCount: Int
    public let metadata: DKECalibMetadata
}

public enum WhiteningCalibrator {
    public static func defaultLayer(layerCount: Int) -> Int {
        guard layerCount > 1 else { return 0 }
        return max(0, min(layerCount - 1, Int((0.65 * Double(layerCount)).rounded(.down))))
    }

    public static func packTokenBatches(_ tokenIDs: [Int32], batchTokens: Int = 512) -> [MLXArray] {
        guard batchTokens > 0, !tokenIDs.isEmpty else { return [] }
        var batches: [MLXArray] = []
        var offset = 0
        while offset < tokenIDs.count {
            let end = min(tokenIDs.count, offset + batchTokens)
            batches.append(MLXArray(Array(tokenIDs[offset ..< end]), [1, end - offset]))
            offset = end
        }
        return batches
    }

    public static func encodeWithBOS(_ text: String, tokenizer: any Tokenizer) -> [Int] {
        let ids = tokenizer.encode(text: text, addSpecialTokens: false)
        guard !ids.isEmpty else { return ids }
        guard let bos = tokenizer.bosToken.flatMap(tokenizer.convertTokenToId), ids.first != bos else {
            return ids
        }
        return [bos] + ids
    }

    public static func tokenizeDocuments(
        _ documents: [String],
        tokenizer: any Tokenizer,
        maxTokens: Int? = nil
    ) -> [Int32] {
        var ids: [Int32] = []
        for document in documents {
            let encoded = encodeWithBOS(document, tokenizer: tokenizer)
            for token in encoded {
                ids.append(Int32(token))
                if let maxTokens, ids.count >= maxTokens {
                    return ids
                }
            }
        }
        return ids
    }

    public static func calibrate(
        container: ModelContainer,
        tokenIDs: [Int32],
        config: WhiteningCalibrationConfig = WhiteningCalibrationConfig(),
        modelDirectory: URL? = nil
    ) async throws(BasaltError) -> (artifact: DKECalibArtifact, report: WhiteningCalibrationReport) {
        let batchTokens = config.batchTokens
        return try await MLXInferenceEngine.labRun(container, "dke calibrate") { context in
            let tokenBatches = packTokenBatches(tokenIDs, batchTokens: batchTokens)
            return try calibrate(
                model: context.model,
                tokenizer: context.tokenizer,
                tokenBatches: tokenBatches,
                config: config,
                modelDirectory: modelDirectory)
        }
    }

    public static func calibrate(
        model: any LanguageModel,
        tokenizer: any Tokenizer,
        tokenBatches: [MLXArray],
        config: WhiteningCalibrationConfig = WhiteningCalibrationConfig(),
        modelDirectory: URL? = nil
    ) throws(BasaltError) -> (artifact: DKECalibArtifact, report: WhiteningCalibrationReport) {
        let layerCount = try resolveLayerCount(model: model, tokenBatches: tokenBatches)
        try config.validate(layerCount: layerCount)
        let targetLayer = config.layer ?? defaultLayer(layerCount: layerCount)
        let state = try collectResiduals(
            model: model,
            tokenBatches: tokenBatches,
            targetLayer: targetLayer,
            config: config,
            modelDirectory: modelDirectory)
        let fit = try state.accumulator.fitWhitening(
            projectedDim: config.projectedDim,
            relativeFloor: config.relativeFloor,
            absoluteFloor: config.absoluteFloor)
        let bNegBits = fit.transform.projectAndNormalizeFP16Bits(state.reservoir.samples, count: state.reservoir.storedCount)
        let metadata = buildMetadata(model: model, tokenizer: tokenizer, modelDirectory: modelDirectory)
        let shape = DKECalibShape(
            layer: targetLayer,
            hiddenDim: fit.hiddenDim,
            projectedDim: fit.projectedDim,
            negCount: state.reservoir.storedCount)
        let artifact: DKECalibArtifact
        do {
            artifact = try DKECalibArtifact(metadata: metadata, shape: shape, mu: fit.mu, wWhit: fit.wWhit, bNegBits: bNegBits)
        } catch {
            throw .inferenceHardwareFailure(reason: error.localizedDescription)
        }
        let report = buildReport(targetLayer: targetLayer, tokensProcessed: state.accumulator.count, negBankSize: state.reservoir.storedCount, fit: fit, metadata: metadata)
        return (artifact, report)
    }

    public static func transform(for artifact: DKECalibArtifact) -> WhiteningTransform {
        WhiteningTransform(mu: artifact.mu, wWhit: artifact.wWhit, hiddenDim: artifact.hiddenDim, projectedDim: artifact.projectedDim)
    }
}

extension WhiteningCalibrator {
    public static func estimateBoundedThreshold(
        artifact: DKECalibArtifact,
        projectedUnitKey: [Float],
        projectedUnitHardNegatives: [[Float]],
        config: DKEThresholdConfig = DKEThresholdConfig()
    ) throws(BasaltError) -> (estimate: DKEThresholdEstimate, empiricalBackgroundMax: Double) {
        guard projectedUnitKey.count == artifact.projectedDim else {
            throw .invalidRequestStructure(details: "key length \(projectedUnitKey.count) mismatches projectedDim \(artifact.projectedDim)")
        }
        let keyBits = normalizeToFP16Bits(projectedUnitKey)
        let bgScores = scoreFP16BankFast(
            keyBits: keyBits,
            bankBits: artifact.bNegBits,
            dimension: artifact.projectedDim,
            count: artifact.negCount)
        var hardBits: [UInt16] = []
        hardBits.reserveCapacity(projectedUnitHardNegatives.count * artifact.projectedDim)
        for vector in projectedUnitHardNegatives {
            guard vector.count == artifact.projectedDim else {
                throw .invalidRequestStructure(details: "hard negative length \(vector.count) mismatches projectedDim \(artifact.projectedDim)")
            }
            hardBits.append(contentsOf: normalizeToFP16Bits(vector))
        }
        let hardScores = scoreFP16BankFast(
            keyBits: keyBits,
            bankBits: hardBits,
            dimension: artifact.projectedDim,
            count: projectedUnitHardNegatives.count)
        let estimate = EVTThresholdEngine.estimateThreshold(backgroundScores: bgScores, hardNegativeScores: hardScores, config: config)
        let bgMax = bgScores.filter(\.isFinite).map(Double.init).max() ?? -.infinity
        return (estimate, bgMax)
    }

    public static func estimateThreshold(
        artifact: DKECalibArtifact,
        projectedUnitKey: [Float],
        projectedUnitHardNegatives: [[Float]],
        config: DKEThresholdConfig = DKEThresholdConfig()
    ) throws(BasaltError) -> DKEThresholdEstimate {
        try estimateBoundedThreshold(
            artifact: artifact,
            projectedUnitKey: projectedUnitKey,
            projectedUnitHardNegatives: projectedUnitHardNegatives,
            config: config
        ).estimate
    }

    public static func scoreFP16BankFast(
        keyBits: [UInt16],
        bankBits: [UInt16],
        dimension: Int,
        count: Int
    ) -> [Float] {
        guard dimension > 0, count > 0, keyBits.count == dimension, bankBits.count >= count * dimension else {
            return []
        }
        let keyF32 = keyBits.map { Float(Float16(bitPattern: $0)) }
        var scores = [Float](repeating: 0, count: count)
        let chunkRows = min(count, 4096)
        var chunkF32 = [Float](repeating: 0, count: chunkRows * dimension)
        bankBits.withUnsafeBufferPointer { bankBuf in
            keyF32.withUnsafeBufferPointer { keyBuf in
                scores.withUnsafeMutableBufferPointer { outBuf in
                    chunkF32.withUnsafeMutableBufferPointer { tmpBuf in
                        guard let bankBase = bankBuf.baseAddress,
                              let keyBase = keyBuf.baseAddress,
                              let outBase = outBuf.baseAddress,
                              let tmpBase = tmpBuf.baseAddress else { return }
                        var rowOffset = 0
                        while rowOffset < count {
                            let rows = min(chunkRows, count - rowOffset)
                            let elemCount = rows * dimension
                            var src = vImage_Buffer(
                                data: UnsafeMutableRawPointer(mutating: bankBase.advanced(by: rowOffset * dimension)),
                                height: 1,
                                width: vImagePixelCount(elemCount),
                                rowBytes: elemCount * MemoryLayout<UInt16>.stride)
                            var dst = vImage_Buffer(
                                data: UnsafeMutableRawPointer(tmpBase),
                                height: 1,
                                width: vImagePixelCount(elemCount),
                                rowBytes: elemCount * MemoryLayout<Float>.stride)
                            vImageConvert_Planar16FtoPlanarF(&src, &dst, vImage_Flags(kvImageNoFlags))
                            cblas_sgemv(
                                CblasRowMajor, CblasNoTrans,
                                Int32(rows), Int32(dimension),
                                1.0, tmpBase, Int32(dimension),
                                keyBase, 1, 0.0, outBase.advanced(by: rowOffset), 1)
                            rowOffset += rows
                        }
                    }
                }
            }
        }
        return scores
    }

    public static func estimateThresholdFromRaw(
        artifact: DKECalibArtifact,
        rawKey: [Float],
        rawHardNegatives: [[Float]],
        config: DKEThresholdConfig = DKEThresholdConfig()
    ) throws(BasaltError) -> DKEThresholdEstimate {
        guard rawKey.count == artifact.hiddenDim else {
            throw .invalidRequestStructure(details: "raw key length \(rawKey.count) mismatches hiddenDim \(artifact.hiddenDim)")
        }
        let xform = transform(for: artifact)
        let unitKey = xform.projectAndNormalize(rawKey)
        var unitHards: [[Float]] = []
        unitHards.reserveCapacity(rawHardNegatives.count)
        for raw in rawHardNegatives {
            guard raw.count == artifact.hiddenDim else {
                throw .invalidRequestStructure(details: "raw hard negative length \(raw.count) mismatches hiddenDim \(artifact.hiddenDim)")
            }
            unitHards.append(xform.projectAndNormalize(raw))
        }
        return try estimateThreshold(artifact: artifact, projectedUnitKey: unitKey, projectedUnitHardNegatives: unitHards, config: config)
    }
}

extension WhiteningCalibrator {
    private static func resolveLayerCount(model: any LanguageModel, tokenBatches: [MLXArray]) throws(BasaltError) -> Int {
        let blocks = LeJEPABackbone.transformerBlocks(of: model)
        if !blocks.isEmpty { return blocks.count }
        guard let sample = tokenBatches.first(where: { $0.size > 0 }) else {
            throw .invalidRequestStructure(details: "dke calibrate requires at least one non-empty token batch")
        }
        let batch = normalizedBatch(sample)
        let probe = ResidualCaptureProbe(targetLayer: -1)
        _ = try runForward(model: model, tokens: batch, probe: probe)
        if let maxLayer = probe.maxObservedLayer {
            return maxLayer + 1
        }
        throw .invalidRequestStructure(details: "model does not report transformer layers to ForwardProbe")
    }

    private static func collectResiduals(
        model: any LanguageModel,
        tokenBatches: [MLXArray],
        targetLayer: Int,
        config: WhiteningCalibrationConfig,
        modelDirectory: URL?
    ) throws(BasaltError) -> (accumulator: CovarianceAccumulator, reservoir: StratifiedResidualReservoir) {
        var accumulator: CovarianceAccumulator?
        var reservoir: StratifiedResidualReservoir?
        let runner = PartialForwardRunner(model: model, modelDirectory: modelDirectory)
        let superBatches = groupEqualLengthBatches(tokenBatches, maxRows: 4, maxTokens: 2048)

        for (batchIndex, batch) in superBatches.enumerated() {
            do { try Task.checkCancellation() } catch {
                throw .inferenceError("dke calibrate was cancelled")
            }
            guard batch.ndim == 2, batch.dim(0) > 0, batch.dim(1) > 0 else { continue }
            let captured = try captureLayerResidual(
                model: model,
                runner: runner,
                batch: batch,
                targetLayer: targetLayer)
            eval(captured)
            let hiddenDim = captured.dim(-1)
            guard hiddenDim > 0 else { continue }
            let tokenCount = captured.size / hiddenDim
            guard tokenCount > 0 else { continue }
            let flat = captured.asArray(Float.self)
            if accumulator == nil {
                accumulator = try CovarianceAccumulator(hiddenDim: hiddenDim)
                reservoir = StratifiedResidualReservoir(capacity: config.negBankSize, hiddenDim: hiddenDim, seed: config.seed)
            }
            try accumulator?.update(batch: flat, count: tokenCount)
            reservoir?.append(batch: flat, count: tokenCount)
            if batchIndex > 0, batchIndex.isMultiple(of: 8) {
                Memory.clearCache()
            }
        }

        guard let acc = accumulator, let res = reservoir, acc.count > 0 else {
            throw .invalidRequestStructure(details: "dke calibrate received zero residual vectors")
        }
        let required = config.resolvedMinTokens(hiddenDim: acc.hiddenDim)
        guard acc.count >= required else {
            throw .invalidRequestStructure(
                details: "dke calibrate processed \(acc.count) tokens, fewer than required \(required) (>= max(8d, 32768) or --min-tokens)")
        }
        return (acc, res)
    }

    private static func captureLayerResidual(
        model: any LanguageModel,
        runner: PartialForwardRunner,
        batch: MLXArray,
        targetLayer: Int
    ) throws(BasaltError) -> MLXArray {
        if runner.usesPrefixOnlyPath {
            do {
                let hiddenByLayer = try runner.partialForwardHiddenStates(tokens: batch, throughLayer: targetLayer)
                if let hidden = hiddenByLayer[targetLayer] {
                    return stopGradient(hidden).asType(.float32)
                }
            } catch let error as BasaltError {
                throw error
            } catch {}
        }
        let probe = ResidualCaptureProbe(targetLayer: targetLayer)
        _ = try runForward(model: model, tokens: batch, probe: probe)
        guard let captured = probe.captured else {
            throw .invalidRequestStructure(details: "ForwardProbe did not observe layer \(targetLayer)")
        }
        return captured
    }

    private static func groupEqualLengthBatches(
        _ rawBatches: [MLXArray],
        maxRows: Int,
        maxTokens: Int
    ) -> [MLXArray] {
        var result: [MLXArray] = []
        var pending: [MLXArray] = []
        var pendingSeqLen = 0
        var pendingRows = 0

        func flush() {
            guard !pending.isEmpty else { return }
            result.append(pending.count == 1 ? pending[0] : concatenated(pending, axis: 0))
            pending.removeAll(keepingCapacity: true)
            pendingSeqLen = 0
            pendingRows = 0
        }

        for raw in rawBatches {
            let batch = normalizedBatch(raw)
            guard batch.ndim == 2, batch.dim(0) > 0, batch.dim(1) > 0 else { continue }
            let rows = batch.dim(0)
            let seqLen = batch.dim(1)
            let fitsCurrent = !pending.isEmpty
                && seqLen == pendingSeqLen
                && (pendingRows + rows) <= maxRows
                && (pendingRows + rows) * seqLen <= maxTokens
            if !fitsCurrent {
                flush()
            }
            pending.append(batch)
            pendingSeqLen = seqLen
            pendingRows += rows
            if pendingRows >= maxRows || pendingRows * pendingSeqLen >= maxTokens {
                flush()
            }
        }
        flush()
        return result
    }

    private static func runForward(model: any LanguageModel, tokens: MLXArray, probe: any ForwardProbe) throws(BasaltError) -> MLXArray {
        let cache: [any KVCache]
        do {
            cache = try model.newCache(parameters: nil)
        } catch {
            throw .inferenceHardwareFailure(reason: "Failed to allocate KV cache: \(error.localizedDescription)")
        }
        if let probable = model as? any BasaltProbableModel {
            return probable.forwardWithProbe(tokens, cache: cache, probe: probe)
        }
        return withForwardProbe(probe) {
            model(LMInput.Text(tokens: tokens), cache: cache, state: nil).logits
        }
    }

    private static func normalizedBatch(_ raw: MLXArray) -> MLXArray {
        raw.ndim == 1 ? raw.reshaped(1, -1) : raw
    }
}

extension WhiteningCalibrator {
    private static func normalizeToFP16Bits(_ vector: [Float]) -> [UInt16] {
        var normSq = 0.0
        for value in vector {
            let d = Double(value)
            normSq += d * d
        }
        let invNorm = Float(1.0 / max(normSq, 1e-24).squareRoot())
        return vector.map { Float16($0 * invNorm).bitPattern }
    }

    private static func buildMetadata(model: any LanguageModel, tokenizer: any Tokenizer, modelDirectory: URL?) -> DKECalibMetadata {
        let modelFP = resolveModelFingerprint(model: model)
        let tokSHA256 = resolveTokenizerSHA256(tokenizer: tokenizer, modelDirectory: modelDirectory)
        let quantProfile = resolveQuantProfile(model: model, modelDirectory: modelDirectory)
        return DKECalibMetadata(modelFP: modelFP, tokSHA256: tokSHA256, quantProfile: quantProfile)
    }

    public static func resolveModelFingerprint(model: any LanguageModel) -> String {
        ParameterFingerprint.capturePristine(of: model).aggregateHash
    }

    public static func resolveTokenizerSHA256(tokenizer: any Tokenizer, modelDirectory: URL?) -> String {
        if let modelDirectory,
           let fileData = ["tokenizer.json", "tokenizer.model", "tokenizer_config.json"].lazy
               .compactMap({ try? Data(contentsOf: modelDirectory.appending(component: $0)) }).first {
            return SHA256.hash(data: fileData).map { String(format: "%02x", $0) }.joined()
        }
        let probes = ["<bos>", "<eos>", "The quick brown fox jumps over 0123456789."]
        let signature = probes.map { prompt in
            tokenizer.encode(text: prompt, addSpecialTokens: false).map(String.init).joined(separator: ",")
        }.joined(separator: "|")
        return SHA256.hash(data: Data(signature.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    public static func resolveQuantProfile(model: any LanguageModel, modelDirectory: URL?) -> String {
        if let modelDirectory, let json = ModelCache.config(at: modelDirectory) {
            let scan = AnatomyScan(model: model, caches: [])
            if let quant = scan.anatomy(config: json).quantization, !quant.isEmpty {
                return quant
            }
        }
        let dtypes = Set(model.parameters().flattened().map { "\($0.1.dtype)" })
        return dtypes.sorted().joined(separator: "+")
    }

    private static func buildReport(
        targetLayer: Int,
        tokensProcessed: Int,
        negBankSize: Int,
        fit: WhiteningFitResult,
        metadata: DKECalibMetadata
    ) -> WhiteningCalibrationReport {
        let flooredCount = zip(fit.rawEigenvalues, fit.flooredEigenvalues).reduce(0) { count, pair in
            count + (pair.1 > pair.0 ? 1 : 0)
        }
        return WhiteningCalibrationReport(
            layer: targetLayer,
            hiddenDim: fit.hiddenDim,
            projectedDim: fit.projectedDim,
            tokensProcessed: tokensProcessed,
            negBankSize: negBankSize,
            medianEigenvalue: fit.medianEigenvalue,
            minEigenvalue: fit.rawEigenvalues.last ?? 0,
            maxEigenvalue: fit.rawEigenvalues.first ?? 0,
            flooredEigenvalueCount: flooredCount,
            metadata: metadata)
    }
}

private final class ResidualCaptureProbe: ForwardProbe {
    let targetLayer: Int
    private(set) var maxObservedLayer: Int?
    private(set) var captured: MLXArray?

    init(targetLayer: Int) {
        self.targetLayer = targetLayer
    }

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        maxObservedLayer = max(maxObservedLayer ?? layer, layer)
        if layer == targetLayer {
            captured = stopGradient(hidden).asType(.float32)
        }
        return hidden
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {}

    func wantsAttention(layer: Int) -> Bool { false }

    func headMask(layer: Int) -> MLXArray? { nil }

    func routerLogits(layer: Int, _ logits: MLXArray) {}

    func expertMask(layer: Int) -> MLXArray? { nil }
}

extension MLXInferenceEngine {
    public func calibrateDKE(
        documents: [String],
        maxTokens: Int? = nil,
        config: WhiteningCalibrationConfig = WhiteningCalibrationConfig()
    ) async throws(BasaltError) -> (artifact: DKECalibArtifact, report: WhiteningCalibrationReport) {
        guard let container else { throw .modelNotLoaded }
        let epoch = modelEpoch
        let directory = modelDescription.isEmpty ? nil : URL(fileURLWithPath: modelDescription)
        let cap = maxTokens
        let tokenIDs = await container.perform { context in
            WhiteningCalibrator.tokenizeDocuments(documents, tokenizer: context.tokenizer, maxTokens: cap)
        }
        guard modelEpoch == epoch else {
            throw .inferenceError("the model changed while DKE calibration prepared; retry")
        }
        let result = try await WhiteningCalibrator.calibrate(
            container: container,
            tokenIDs: tokenIDs,
            config: config,
            modelDirectory: directory)
        guard modelEpoch == epoch else {
            throw .inferenceError("the model changed while DKE calibration ran; retry")
        }
        return result
    }
}
