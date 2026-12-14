import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package protocol VerifySequenceRunner {
    var vocabSize: Int { get }
    func makeCaches() throws -> [any KVCache]
    func forward(tokens: [Int], cache: [any KVCache]?, state: inout LMOutput.State?) throws -> MLXArray
    func forwardPackedSegments(_ segments: [[Int]]) throws -> [MLXArray]
}

extension VerifySequenceRunner {
    package func forwardPackedSegments(_ segments: [[Int]]) throws -> [MLXArray] {
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(segments.count)
        for segment in segments {
            let caches = try makeCaches()
            var state: LMOutput.State?
            let logits = try forward(tokens: segment, cache: caches, state: &state)
            outputs.append(logits)
        }
        return outputs
    }
}

package struct LanguageModelVerifyRunner: VerifySequenceRunner {
    private let model: any LanguageModel
    private let hints: CoDesignModelHints?
    package let vocabSize: Int

    package init(model: any LanguageModel, hints: CoDesignModelHints? = nil) {
        self.model = model
        self.hints = hints ?? VerifyPackedForward.inferHints(from: model)
        self.vocabSize = MLXInferenceEngine.vocabularySize(model)
    }

    package func makeCaches() throws -> [any KVCache] {
        try model.newCache(parameters: nil)
    }

    package func forward(tokens: [Int], cache: [any KVCache]?, state: inout LMOutput.State?) throws -> MLXArray {
        let input = LMInput.Text(tokens: MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count))
        let out = model(input, cache: cache, state: state)
        state = out.state
        return out.logits
    }

    package func forwardPackedSegments(_ segments: [[Int]]) throws -> [MLXArray] {
        let docs = try segments.map { try VarlenDocument(tokens: $0, promptCount: 0) }
        let packed = try VarlenPackingCore.pack(
            docs,
            options: VarlenPackingOptions(shiftForCausalLM: false, minPackedLength: 0),
            prefix: "verify"
        )
        if let packedLogits = try VerifyPackedForward.forward(model: model, packed: packed, hints: hints) {
            return packed.stateResetSpec.documentRanges.map { range in
                packedLogits[0..., range.lowerBound ..< range.upperBound, 0...]
            }
        }
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(segments.count)
        for segment in segments {
            let caches = try makeCaches()
            var state: LMOutput.State?
            outputs.append(try forward(tokens: segment, cache: caches, state: &state))
        }
        return outputs
    }
}

private enum VerifyPackedForward {
    static func inferHints(from object: Any, depth: Int = 0) -> CoDesignModelHints? {
        guard depth <= 2 else { return nil }
        for child in Mirror(reflecting: object).children {
            guard let label = child.label else { continue }
            if (label == "config" || label == "configuration"),
               let encodable = child.value as? any Encodable,
               let data = try? JSONEncoder().encode(encodable),
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let hints = CoDesignModelHints(configJSON: json) {
                return hints
            }
            if ["model", "languageModel", "language_model"].contains(label),
               let nested = inferHints(from: child.value, depth: depth + 1) {
                return nested
            }
        }
        return nil
    }

    static func forward(
        model: any LanguageModel,
        packed: PackedVarlenBatch,
        hints: CoDesignModelHints?
    ) throws -> MLXArray? {
        try ChunkedVarlenTrainingSupport.withTrainingMode(model as Module, isTraining: false) {
            let tokenArr = MLXArray(packed.tokens).reshaped(1, packed.tokens.count)
            if let graph = CoDesignModelGraph(model, hints: hints) {
                return runCoDesign(graph: graph, tokens: tokenArr, packed: packed)
            }
            guard let hidden = ChunkedVarlenTrainingSupport.headlessHiddenStates(
                model: model, tokens: tokenArr, varlenBatch: packed
            ) else {
                return nil
            }
            let readout = try ChunkedVarlenTrainingSupport.extractReadout(of: model as Module)
            let raw = ChunkedVarlenTrainingSupport.projectReadout(hidden: hidden, readout: readout)
            return ChunkedVarlenTrainingSupport.applySoftcapIfNeeded(raw, softcap: readout.finalLogitSoftcap)
        }
    }

    private static func runCoDesign(
        graph: CoDesignModelGraph,
        tokens: MLXArray,
        packed: PackedVarlenBatch
    ) -> MLXArray {
        var hidden = graph.embedInput(tokens)
        let perLayer = graph.projectPerLayerInputs(tokens, hidden: hidden)
        let seqLen = tokens.dim(1)
        let posArray = MLXArray(packed.positionIds)
        let fullMask = MLXArray(packed.blockMaskSpec.booleanCausalMask(slidingWindow: nil)).reshaped(1, 1, seqLen, seqLen)
        var slidingMasks: [Int: MLXArray] = [:]
        var sharedKV: [Int: CoDesignLayerKVState] = [:]
        for idx in graph.layers.indices {
            let layer = graph.layers[idx]
            let layerMask = resolveMask(layer: layer, packed: packed, fullMask: fullMask, slidingMasks: &slidingMasks)
            let (out, kvState) = forwardLayer(
                layer: layer,
                hidden: hidden,
                mask: layerMask,
                posArray: posArray,
                sharedKV: layer.kvSourceLayerIndex.flatMap { sharedKV[$0] },
                perLayerInput: perLayer.map { $0[0..., 0..., idx, 0...] }
            )
            sharedKV[idx] = kvState
            hidden = out
        }
        return graph.projectLogits(hidden)
    }

    private static func resolveMask(
        layer: CoDesignAttentionLayer,
        packed: PackedVarlenBatch,
        fullMask: MLXArray,
        slidingMasks: inout [Int: MLXArray]
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if layer.isSliding, let window = layer.slidingWindow, window > 0 {
            let cached = slidingMasks[window] ?? MLXArray(
                packed.blockMaskSpec.booleanCausalMask(slidingWindow: window)
            ).reshaped(1, 1, packed.tokens.count, packed.tokens.count)
            slidingMasks[window] = cached
            return .array(cached)
        }
        return .array(fullMask)
    }

    private static func forwardLayer(
        layer: CoDesignAttentionLayer,
        hidden: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        posArray: MLXArray,
        sharedKV: CoDesignLayerKVState?,
        perLayerInput: MLXArray?
    ) -> (MLXArray, CoDesignLayerKVState) {
        let (batch, seqLen) = (hidden.dim(0), hidden.dim(1))
        let xNorm = layer.inputNorm(hidden)
        var q = layer.q(xNorm).reshaped(batch, seqLen, layer.attentionHeads, layer.headDim)
        if let qNorm = layer.qNorm { q = qNorm(q) }
        q = applyRoPE(layer.rope, to: q.transposed(0, 2, 1, 3), posArray: posArray)
        let kvState = resolveKV(layer: layer, xNorm: xNorm, posArray: posArray, sharedKV: sharedKV)
        let attended: MLXArray = switch kvState {
        case .regular(let k, let v):
            MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: layer.attentionScale, mask: mask)
        case .quantized(let qk, let qv, let gs, let bits, let mode):
            quantizedScaledDotProductAttention(
                queries: q, quantizedKeys: qk, quantizedValues: qv,
                scale: layer.attentionScale, mask: mask, groupSize: gs, bits: bits, mode: mode
            )
        }
        let attnOut = layer.o(attended.transposed(0, 2, 1, 3).reshaped(batch, seqLen, -1))
        return (layer.finishLayer(hidden: hidden, attnOut: attnOut, patchResidual: nil, perLayerInput: perLayerInput), kvState)
    }

    private static func resolveKV(
        layer: CoDesignAttentionLayer,
        xNorm: MLXArray,
        posArray: MLXArray,
        sharedKV: CoDesignLayerKVState?
    ) -> CoDesignLayerKVState {
        if let sharedKV { return sharedKV }
        let (batch, seqLen) = (xNorm.dim(0), xNorm.dim(1))
        guard let kProj = layer.k else {
            let empty = MLXArray.zeros([batch, layer.kvHeads, 0, layer.headDim], dtype: xNorm.dtype)
            return .regular(keys: empty, values: empty)
        }
        let kRaw = kProj(xNorm).reshaped(batch, seqLen, layer.kvHeads, layer.headDim)
        let rotK = applyRoPE(layer.rope, to: (layer.kNorm?(kRaw) ?? kRaw).transposed(0, 2, 1, 3), posArray: posArray)
        let rawV: MLXArray
        if layer.kEqV {
            rawV = layer.applyVNorm(kRaw).transposed(0, 2, 1, 3)
        } else if let vProj = layer.v {
            rawV = layer.applyVNorm(vProj(xNorm).reshaped(batch, seqLen, layer.kvHeads, layer.headDim)).transposed(0, 2, 1, 3)
        } else {
            rawV = rotK
        }
        return .regular(keys: rotK, values: rawV)
    }

    private static func applyRoPE(_ rope: any RoPELayer, to tensor: MLXArray, posArray: MLXArray) -> MLXArray {
        guard tensor.dim(0) == 1 else { return rope(tensor, offset: 0) }
        return rope(tensor.transposed(2, 1, 0, 3), offset: posArray).transposed(2, 1, 0, 3)
    }
}

package enum VerifyTokenizerBeam {
    package static func candidates(
        for text: String,
        tokenizer: any MLXLMCommon.Tokenizer,
        maxBeamWidth: Int
    ) -> [[Int]] {
        let canonical = tokenizer.encode(text: text, addSpecialTokens: false)
        guard maxBeamWidth > 1, text.unicodeScalars.count >= 2 else {
            return canonical.isEmpty ? [] : [canonical]
        }
        var results: [[Int]] = []
        var seen: Set<[Int]> = []
        if !canonical.isEmpty, seen.insert(canonical).inserted {
            results.append(canonical)
        }
        let piecesList = alternativeSplits(of: text, maxVariants: maxBeamWidth * 3)
        for pieces in piecesList {
            if results.count >= maxBeamWidth { break }
            let encoded = pieces.flatMap { tokenizer.encode(text: $0, addSpecialTokens: false) }
            guard !encoded.isEmpty, seen.insert(encoded).inserted else { continue }
            if tokenizer.decode(tokenIds: encoded, skipSpecialTokens: false) == text {
                results.append(encoded)
            }
        }
        return results
    }

    private static func alternativeSplits(of text: String, maxVariants: Int) -> [[String]] {
        let scalars = Array(text.unicodeScalars)
        guard scalars.count >= 2 else { return [] }
        var splits: [[String]] = []
        let mid = scalars.count / 2
        splits.append([
            String(String.UnicodeScalarView(scalars[0 ..< mid])),
            String(String.UnicodeScalarView(scalars[mid ..< scalars.count])),
        ])
        for step in [1, 2, 3, 4] where scalars.count > step {
            var chunks: [String] = []
            var idx = 0
            while idx < scalars.count {
                let end = min(idx + step, scalars.count)
                chunks.append(String(String.UnicodeScalarView(scalars[idx ..< end])))
                idx = end
            }
            splits.append(chunks)
            if splits.count >= maxVariants { break }
        }
        if splits.count < maxVariants {
            let spaced = splitPreservingSpaces(text)
            if spaced.count > 1 { splits.append(spaced) }
        }
        return splits
    }

    private static func splitPreservingSpaces(_ text: String) -> [String] {
        var parts: [String] = []
        var current = ""
        for ch in text {
            if ch.isWhitespace && !current.isEmpty {
                parts.append(current)
                current = String(ch)
            } else {
                current.append(ch)
            }
        }
        if !current.isEmpty { parts.append(current) }
        return parts
    }
}

package enum VerifyCausalityProbe {
    package struct EvaluationOutput {
        package let canonicalBPB: Double
        package let unweightedBPB: Double
        package let marginalizedBPB: Double?
        package let totalBytes: Int
        package let totalTokens: Int
        package let nonFiniteLogits: Int
        package let causality: VerifyCausalityResult
        package let packedIsolation: VerifyPackedIsolationResult
    }

    package static func evaluate(
        request: VerifyCheckpointRequest,
        documents: [String],
        runner: any VerifySequenceRunner,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws(BasaltError) -> EvaluationOutput {
        let docs = documents.filter { !$0.isEmpty }
        guard !docs.isEmpty else {
            throw .invalidRequestStructure(details: "verify: at least one non-empty document is required")
        }
        var tokenizedDocs: [[Int]] = []
        var canonScores: [BPBMath.DocumentScore] = []
        var margScores: [BPBMath.DocumentScore] = []
        var totalTokens = 0
        var totalBytes = 0
        for doc in docs {
            let ids = try encodeBounded(doc, tokenizer: tokenizer, vocabSize: runner.vocabSize)
            let bytes = max(1, doc.utf8.count)
            let canon = try evaluateWindowedNLL(tokens: ids, windowSize: request.windowSize, stride: request.stride, runner: runner)
            canonScores.append(BPBMath.DocumentScore(nllNats: canon.nllNats, utf8Bytes: bytes))
            tokenizedDocs.append(ids)
            totalTokens += ids.count
            totalBytes += bytes
            if request.marginalizedBPB {
                let margNLL = try evaluateMarginalizedDocument(
                    doc: doc, canonicalNLL: canon.nllNats, request: request, runner: runner, tokenizer: tokenizer
                )
                margScores.append(BPBMath.DocumentScore(nllNats: margNLL, utf8Bytes: bytes))
            }
        }
        let canonicalBPB = try BPBMath.byteWeightedBPB(documents: canonScores)
        let unweightedBPB = try BPBMath.unweightedBPB(documents: canonScores)
        let marginalizedBPB = request.marginalizedBPB ? try BPBMath.byteWeightedBPB(documents: margScores) : nil
        let causality = request.checkCausality
            ? try probeCausality(tokens: tokenizedDocs[0], runner: runner, maxBpbGain: request.maxBpbGain)
            : VerifyCausalityResult(passed: true, isolatedPrefixBPB: canonicalBPB, prefixWithFutureBPB: canonicalBPB, bpbGain: 0, absDelta: 0, maxLogitDiff: 0)
        let packed = request.checkPackedIsolation
            ? try probePackedIsolation(segments: tokenizedDocs, runner: runner, maxBpbGain: request.maxBpbGain)
            : VerifyPackedIsolationResult(passed: true, isolatedBPB: canonicalBPB, packedBPB: canonicalBPB, bpbGain: 0, absDelta: 0, cuSeqlens: [])
        return EvaluationOutput(
            canonicalBPB: canonicalBPB,
            unweightedBPB: unweightedBPB,
            marginalizedBPB: marginalizedBPB,
            totalBytes: totalBytes,
            totalTokens: totalTokens,
            nonFiniteLogits: 0,
            causality: causality,
            packedIsolation: packed
        )
    }

    package static func evaluateWindowedNLL(
        tokens: [Int],
        windowSize: Int,
        stride: Int,
        runner: any VerifySequenceRunner
    ) throws(BasaltError) -> (nllNats: Double, scoredTokens: Int) {
        guard tokens.count >= 2 else {
            throw .invalidRequestStructure(details: "verify: document tokenized to fewer than 2 tokens")
        }
        let windows = VerifyWindowPlanner.windows(n: tokens.count, window: windowSize, stride: stride)
        var totalNLL = 0.0
        var scoredCount = 0
        for win in windows {
            let sliceTokens = Array(tokens[win.start ..< win.end])
            let logits = try runSingleForward(tokens: sliceTokens, runner: runner)
            let logProbs = try finiteLogProbabilities(logits)
            let posStart = win.targetStart - 1 - win.start
            let posEnd = win.end - 1 - win.start
            let targets = Array(tokens[win.targetStart ..< win.end])
            let nll = try sliceNLL(logProbs: logProbs, posStart: posStart, posEnd: posEnd, targets: targets)
            totalNLL += nll
            scoredCount += targets.count
        }
        return (totalNLL, scoredCount)
    }

    package static func probeCausality(
        tokens: [Int],
        runner: any VerifySequenceRunner,
        maxBpbGain: Double
    ) throws(BasaltError) -> VerifyCausalityResult {
        let probeSeq = makeProbeSequence(from: tokens, minLength: 8, vocabSize: runner.vocabSize)
        let split = max(4, probeSeq.count / 2)
        let prefix = Array(probeSeq.prefix(split))
        let futureSuffix = Array(probeSeq.dropFirst(split))
        let isolatedLogits = try runSingleForward(tokens: prefix, runner: runner)
        let futureLogits = try runSingleForward(tokens: prefix + futureSuffix, runner: runner)
        let isolatedLogProbs = try finiteLogProbabilities(isolatedLogits)[0 ..< (prefix.count - 1)]
        let futureLogProbs = try finiteLogProbabilities(futureLogits)[0 ..< (prefix.count - 1)]
        let targets = Array(prefix[1 ..< prefix.count])
        let isolatedNLL = try sliceNLL(logProbs: isolatedLogProbs, posStart: 0, posEnd: prefix.count - 1, targets: targets)
        let futureNLL = try sliceNLL(logProbs: futureLogProbs, posStart: 0, posEnd: prefix.count - 1, targets: targets)
        let diffArray = MLX.abs(isolatedLogProbs - futureLogProbs).max()
        eval(diffArray)
        let maxDiff = Double(diffArray.item(Float.self))
        let isolatedBPB = try BPBMath.bpb(totalNats: isolatedNLL, totalBytes: targets.count)
        let futureBPB = try BPBMath.bpb(totalNats: futureNLL, totalBytes: targets.count)
        return try CausalityIsolationEvaluator.evaluateCausality(
            isolatedPrefixBPB: isolatedBPB,
            prefixWithFutureBPB: futureBPB,
            maxGain: maxBpbGain,
            maxLogitDiff: maxDiff
        )
    }

    package static func probePackedIsolation(
        segments: [[Int]],
        runner: any VerifySequenceRunner,
        maxBpbGain: Double
    ) throws(BasaltError) -> VerifyPackedIsolationResult {
        let pair = makeSegmentPair(from: segments, vocabSize: runner.vocabSize)
        var cuSeqlens = [0]
        for seg in pair { cuSeqlens.append(cuSeqlens[cuSeqlens.count - 1] + seg.count) }
        var isolatedNLL = 0.0
        var totalTargets = 0
        for seg in pair {
            let logits = try runSingleForward(tokens: seg, runner: runner)
            let logProbs = try finiteLogProbabilities(logits)
            let targets = Array(seg[1 ..< seg.count])
            isolatedNLL += try sliceNLL(logProbs: logProbs, posStart: 0, posEnd: seg.count - 1, targets: targets)
            totalTargets += targets.count
        }
        let packedOutputs: [MLXArray]
        do {
            packedOutputs = try runner.forwardPackedSegments(pair)
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("verify: packed forward failed: \(error.localizedDescription)")
        }
        guard packedOutputs.count == pair.count else {
            throw .inferenceError("verify: packed forward returned \(packedOutputs.count) segments, expected \(pair.count)")
        }
        var packedNLL = 0.0
        for (seg, logits) in zip(pair, packedOutputs) {
            let logProbs = try finiteLogProbabilities(logits)
            let targets = Array(seg[1 ..< seg.count])
            packedNLL += try sliceNLL(logProbs: logProbs, posStart: 0, posEnd: seg.count - 1, targets: targets)
        }
        let isolatedBPB = try BPBMath.bpb(totalNats: isolatedNLL, totalBytes: totalTargets)
        let packedBPB = try BPBMath.bpb(totalNats: packedNLL, totalBytes: totalTargets)
        return try CausalityIsolationEvaluator.evaluatePackedIsolation(
            isolatedBPB: isolatedBPB,
            packedBPB: packedBPB,
            cuSeqlens: cuSeqlens,
            maxGain: maxBpbGain
        )
    }
}

private extension VerifyCausalityProbe {
    static func evaluateMarginalizedDocument(
        doc: String,
        canonicalNLL: Double,
        request: VerifyCheckpointRequest,
        runner: any VerifySequenceRunner,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws(BasaltError) -> Double {
        let beams = VerifyTokenizerBeam.candidates(for: doc, tokenizer: tokenizer, maxBeamWidth: request.bpeBeamWidth)
        guard beams.count > 1 else { return canonicalNLL }
        let bosId = tokenizer.bosToken.flatMap(tokenizer.convertTokenToId).flatMap {
            (0 ..< runner.vocabSize).contains($0) ? $0 : nil
        }
        var nlls: [Double] = []
        let candidatesToScore: ArraySlice<[Int]>
        if bosId != nil {
            candidatesToScore = beams[...]
        } else {
            nlls.append(canonicalNLL)
            candidatesToScore = beams.dropFirst()
        }
        for candidate in candidatesToScore {
            let seq = if let bosId, candidate.first != bosId { [bosId] + candidate } else { candidate }
            guard seq.count >= 2, seq.count <= VerifyLimits.maxTokens,
                  seq.allSatisfy({ (0 ..< runner.vocabSize).contains($0) }) else { continue }
            let result = try evaluateWindowedNLL(tokens: seq, windowSize: request.windowSize, stride: request.stride, runner: runner)
            nlls.append(result.nllNats)
        }
        guard !nlls.isEmpty else { return canonicalNLL }
        return try BPBMath.marginalizedNLL(beamNLLsNats: nlls)
    }

    static func encodeBounded(
        _ text: String,
        tokenizer: any MLXLMCommon.Tokenizer,
        vocabSize: Int
    ) throws(BasaltError) -> [Int] {
        let ids = tokenizer.encode(text: text, addSpecialTokens: false)
        guard ids.count >= 2 else {
            throw .invalidRequestStructure(details: "verify: document tokenized to fewer than 2 tokens")
        }
        guard ids.count <= VerifyLimits.maxTokens else {
            throw .contextLengthExceeded(maxTokens: VerifyLimits.maxTokens, requested: ids.count)
        }
        guard ids.allSatisfy({ (0 ..< vocabSize).contains($0) }) else {
            throw .invalidRequestStructure(details: "verify: token id outside vocabulary [0, \(vocabSize))")
        }
        return ids
    }

    static func runSingleForward(tokens: [Int], runner: any VerifySequenceRunner) throws(BasaltError) -> MLXArray {
        do {
            let caches = try runner.makeCaches()
            var state: LMOutput.State?
            return try runner.forward(tokens: tokens, cache: caches, state: &state)
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("verify: forward pass failed: \(error.localizedDescription)")
        }
    }

    static func finiteLogProbabilities(_ logits: MLXArray) throws(BasaltError) -> MLXArray {
        let raw2D = (logits.ndim == 3 ? logits[0] : logits).asType(.float32)
        let nonFinite = MLX.isNaN(raw2D).sum() + MLX.isInf(raw2D).sum()
        eval(nonFinite)
        guard nonFinite.item(Int.self) == 0 else {
            throw .nonFiniteLogits
        }
        let logProbs = LogitDrift.normalizedLogProbabilities(raw2D)
        let lpNonFinite = MLX.isNaN(logProbs).sum() + MLX.isInf(logProbs).sum()
        eval(lpNonFinite)
        guard lpNonFinite.item(Int.self) == 0 else {
            throw .nonFiniteLogits
        }
        return logProbs
    }

    static func sliceNLL(
        logProbs: MLXArray,
        posStart: Int,
        posEnd: Int,
        targets: [Int]
    ) throws(BasaltError) -> Double {
        let targetArray = MLXArray(targets.map(Int32.init))[0..., .newAxis]
        let selected = takeAlong(logProbs[posStart ..< posEnd], targetArray, axis: -1).squeezed(axis: -1)
        eval(selected)
        let values = selected.asType(.float32).asArray(Float.self)
        var nll = 0.0
        for value in values {
            guard value.isFinite else { throw .nonFiniteLogits }
            nll -= Double(value)
        }
        guard nll.isFinite else { throw .nonFiniteLogits }
        return nll
    }

    static func makeProbeSequence(from tokens: [Int], minLength: Int, vocabSize: Int) -> [Int] {
        let safeVocab = max(vocabSize, 2)
        if tokens.count >= minLength {
            return Array(tokens.prefix(min(tokens.count, 32)))
        }
        return (0 ..< minLength).map { idx in
            idx < tokens.count ? tokens[idx] : ((idx * 7 + 3) % safeVocab)
        }
    }

    static func makeSegmentPair(from segments: [[Int]], vocabSize: Int) -> [[Int]] {
        let first = makeProbeSequence(from: segments.first ?? [], minLength: 6, vocabSize: vocabSize)
        if segments.count >= 2 {
            let second = makeProbeSequence(from: segments[1], minLength: 6, vocabSize: vocabSize)
            return [first, second]
        }
        let safeVocab = max(vocabSize, 2)
        let second = first.enumerated().map { idx, tok in (tok + idx + 5) % safeVocab }
        return [first, second]
    }
}
