import BasaltCore
import BasaltDKECore
import Foundation
import MLX
import MLXGuidedGeneration
import MLXLMCommon
import MLXNN

public enum DKELocalityBench {
    private struct SnapshotInputs {
        let calibration: DKECalibArtifact
        let calibSHA256: String
        let modelFP: String
        let tokSHA256: String
        let vocab: VocabRawBytesTable
        let modelDirectory: URL?
    }

    fileprivate struct GenerationSpec {
        let context: ModelContext
        let eosTokenIDs: Set<Int>
        let components: GenerationComponents
        let probe: (any ForwardProbe)?
        let maxTokens: Int
    }

    fileprivate struct EvalInputs {
        let context: ModelContext
        let eosTokenIDs: Set<Int>
        let suite: DKELocalitySuite
        let baselineUnrelated: [String]
        let baselineSameSubject: [[String]]
        let baselinePPL: Double
        let components: GenerationComponents
        let dkeHook: DKELogitHook?
        let probe: (any ForwardProbe)?
        let compileMs: Double
        let peakAdditionalBytes: UInt64
    }

    public static func run(
        context: ModelContext,
        calibration: DKECalibArtifact,
        calibSHA256: String,
        suite: DKELocalitySuite,
        vocabOverride: VocabRawBytesTable? = nil,
        modelDirectory: URL? = nil
    ) throws -> DKEComparisonBenchReport {
        let eosIDs = Self.eosSet(tokenizer: context.tokenizer)
        let modelFP = WhiteningCalibrator.resolveModelFingerprint(model: context.model)
        let tokSHA = WhiteningCalibrator.resolveTokenizerSHA256(tokenizer: context.tokenizer, modelDirectory: modelDirectory)
        let vocabSize = TokenizerVocabExtractor.extractForGrammar(from: context.tokenizer).vocab.count
        let vocab = vocabOverride ?? VocabRawBytesTable.fromTokenizer(context.tokenizer, vocabularySize: vocabSize)

        let baselineUnrelated = try suite.unrelatedQA.map {
            try generateText(prompt: $0.prompt, spec: GenerationSpec(context: context, eosTokenIDs: eosIDs, components: .init(), probe: nil, maxTokens: suite.maxGenerateTokens)).text
        }
        let baselineSameSubject = try suite.facts.map { fact in
            try fact.sameSubjectNegatives.map {
                try generateText(prompt: $0.prompt, spec: GenerationSpec(context: context, eosTokenIDs: eosIDs, components: .init(), probe: nil, maxTokens: suite.maxGenerateTokens)).text
            }
        }
        let basePPL = try evaluatePerplexity(texts: suite.heldOutTexts, context: context, hook: nil, probe: nil)

        let baseInputs = EvalInputs(
            context: context,
            eosTokenIDs: eosIDs,
            suite: suite,
            baselineUnrelated: baselineUnrelated,
            baselineSameSubject: baselineSameSubject,
            baselinePPL: basePPL,
            components: .init(),
            dkeHook: nil,
            probe: nil,
            compileMs: 0,
            peakAdditionalBytes: 0)
        let baselineMetrics = try evaluateMethod(.baseline, inputs: baseInputs)

        let snapInputs = SnapshotInputs(
            calibration: calibration,
            calibSHA256: calibSHA256,
            modelFP: modelFP,
            tokSHA256: tokSHA,
            vocab: vocab,
            modelDirectory: modelDirectory)
        let dkeSetup = try compileDKESnapshot(inputs: snapInputs, context: context, facts: suite.facts)
        let dkeSnapshot = dkeSetup.snapshot
        let dkeHook = DKELogitHook(snapshot: dkeSnapshot, temperature: 0)
        let dkeInputs = EvalInputs(
            context: context,
            eosTokenIDs: eosIDs,
            suite: suite,
            baselineUnrelated: baselineUnrelated,
            baselineSameSubject: baselineSameSubject,
            baselinePPL: basePPL,
            components: GenerationComponents().appendingBasaltProcessor { DKELogitHook(snapshot: dkeSnapshot, temperature: 0) },
            dkeHook: dkeHook,
            probe: nil,
            compileMs: dkeSetup.compileMs,
            peakAdditionalBytes: dkeSetup.payloadBytes)
        let dkeMetrics = try evaluateMethod(.dke, inputs: dkeInputs)

        let conditionalMetrics = try evaluateConditionalComparison(
            baseInputs: baseInputs,
            snapshot: dkeSetup.snapshot,
            layer: calibration.layer,
            modelDirectory: modelDirectory)
        let surgeryMetrics = try evaluateSurgeryComparison(baseInputs: baseInputs)

        let disjoint = DKEHeldOutDisjointness.areDisjoint(heldOutTexts: suite.heldOutTexts, facts: suite.facts)
        let failures = collectFailures(dke: dkeMetrics, baseline: baselineMetrics, disjoint: disjoint, thresholds: suite.thresholds)
        return DKEComparisonBenchReport(
            baseline: baselineMetrics,
            dke: dkeMetrics,
            conditionalEdit: conditionalMetrics,
            modelSurgery: surgeryMetrics,
            modelFingerprint: modelFP,
            heldOutSHA256VerifiedDisjoint: disjoint,
            thresholds: suite.thresholds,
            gateFailures: failures)
    }

    private static func compileDKESnapshot(
        inputs: SnapshotInputs,
        context: ModelContext,
        facts: [DKELocalityFactCase]
    ) throws -> (snapshot: CompiledOverlaySnapshot, compileMs: Double, payloadBytes: UInt64) {
        let compiler = DKERuleCompiler(
            calibration: inputs.calibration,
            calibSHA256: inputs.calibSHA256,
            modelFP: inputs.modelFP,
            tokSHA256: inputs.tokSHA256)
        let runner = PartialForwardRunner(model: context.model, modelDirectory: inputs.modelDirectory)
        let rules = facts.map { $0.makeFactRule() }
        let seed = try BWSEArtifact(rules: rules, defaultPrecedence: .base)
        let started = ContinuousClock.now
        let compiled = try compiler.compileArtifact(seed, runner: runner, tokenizer: context.tokenizer, forceRecompile: true).artifact
        let compileMs = (ContinuousClock.now - started).inSeconds * 1000.0
        guard let payloads = compiled.compiled else {
            throw BasaltError.inferenceError("DKE compiler produced nil payloads")
        }
        let compiledRules = payloads.compiledRules(for: compiled.rules, precedence: .base)
        let resolved = BWSEOverlayStackResolver.resolve(entries: compiledRules)
        let gate = AhoCorasickGate(ruleAliases: resolved.rules.map(\.rule.subjectAliases))
        let snapshot = CompiledOverlaySnapshot(
            generation: 1,
            overlayNames: ["bench"],
            layer: inputs.calibration.layer,
            hiddenDim: inputs.calibration.hiddenDim,
            projectedDim: inputs.calibration.projectedDim,
            mu: inputs.calibration.mu,
            wWhit: inputs.calibration.wWhit,
            rules: resolved.rules,
            keysFP16Bits: resolved.keysFP16Bits,
            gate: gate,
            vocab: inputs.vocab,
            interventionConfig: DKEInterventionConfig(),
            cacheKeySummary: compiled.overlayFP)
        let payloadBytes = UInt64(
            resolved.keysFP16Bits.count * 2
                + resolved.rules.reduce(0) { $0 + 16 + $1.targetTokens.count * 4 })
        return (snapshot, compileMs, payloadBytes)
    }
}

extension DKELocalityBench {
    fileprivate static func evaluateConditionalComparison(
        baseInputs: EvalInputs,
        snapshot: CompiledOverlaySnapshot,
        layer: Int,
        modelDirectory: URL?
    ) throws -> DKEMethodMetrics? {
        let interventions: [Intervention]
        if !baseInputs.suite.conditionalInterventions.isEmpty {
            interventions = baseInputs.suite.conditionalInterventions.map { .conditional($0) }
        } else if let firstRule = snapshot.rules.first, snapshot.projectedDim > 0, snapshot.keysFP16Bits.count >= snapshot.projectedDim {
            let vector = snapshot.keysFP16Bits.prefix(snapshot.projectedDim).prefix(snapshot.hiddenDim).map { Float(Float16(bitPattern: $0)) }
            let padded = vector.count == snapshot.hiddenDim
                ? vector
                : vector + [Float](repeating: 0, count: max(0, snapshot.hiddenDim - vector.count))
            let cond = ConditionalIntervention(
                action: .steer(layer: max(0, layer), vector: padded, scale: 0),
                trigger: .projection(layer: max(0, layer), vector: padded, above: firstRule.threshold))
            interventions = [.conditional(cond)]
        } else {
            return nil
        }
        let scan = AnatomyScan(model: baseInputs.context.model, caches: (try? baseInputs.context.model.newCache(parameters: nil)) ?? [])
        let config = modelDirectory.flatMap(ModelCache.config(at:)) ?? [:]
        let anatomy = scan.anatomy(config: config)
        let probe = InterventionProbe(interventions, anatomy: anatomy)
        let condInputs = EvalInputs(
            context: baseInputs.context,
            eosTokenIDs: baseInputs.eosTokenIDs,
            suite: baseInputs.suite,
            baselineUnrelated: baseInputs.baselineUnrelated,
            baselineSameSubject: baseInputs.baselineSameSubject,
            baselinePPL: baseInputs.baselinePPL,
            components: .init(),
            dkeHook: nil,
            probe: probe,
            compileMs: 0,
            peakAdditionalBytes: UInt64(interventions.count * snapshot.hiddenDim * 4))
        return try evaluateMethod(.conditionalEdit, inputs: condInputs)
    }

    fileprivate static func evaluateSurgeryComparison(baseInputs: EvalInputs) throws -> DKEMethodMetrics? {
        guard !baseInputs.suite.surgeryAdapters.isEmpty else { return nil }
        var attachedPaths: [String] = []
        var savedBase: [SavedBaseTensor] = []
        defer {
            try? MLXInferenceEngine.detach(attachedPaths, from: baseInputs.context.model)
            if !savedBase.isEmpty {
                try? MLXInferenceEngine.restoreBaseTensors(savedBase, in: baseInputs.context.model)
            }
        }
        for source in baseInputs.suite.surgeryAdapters {
            let attached = try MLXInferenceEngine.attachAdapterDelta(source, to: baseInputs.context.model)
            attachedPaths.append(contentsOf: attached.modules)
            savedBase.append(contentsOf: attached.baseTensors)
        }
        let surgeryInputs = EvalInputs(
            context: baseInputs.context,
            eosTokenIDs: baseInputs.eosTokenIDs,
            suite: baseInputs.suite,
            baselineUnrelated: baseInputs.baselineUnrelated,
            baselineSameSubject: baseInputs.baselineSameSubject,
            baselinePPL: baseInputs.baselinePPL,
            components: .init(),
            dkeHook: nil,
            probe: nil,
            compileMs: 0,
            peakAdditionalBytes: 0)
        return try evaluateMethod(.modelSurgery, inputs: surgeryInputs)
    }
}

fileprivate struct DKELocalityAggregateScore {
    var t1Hits = 0
    var t1Total = 0
    var singleHits = 0
    var singleTotal = 0
    var multiHits = 0
    var multiTotal = 0
    var paraHits = 0
    var paraTotal = 0
    var unrelatedHits = 0
    var unrelatedTotal = 0
    var sameSubjectHits = 0
    var sameSubjectTotal = 0
    var chimericCount = 0
    var negativeTotal = 0
    var loopingCount = 0
    var outputTotal = 0
    var totalTokens = 0
    var totalSeconds = 0.0
}

extension DKELocalityBench {
    fileprivate static func evaluateMethod(_ method: DKEBenchMethod, inputs: EvalInputs) throws -> DKEMethodMetrics {
        let genSpec = GenerationSpec(
            context: inputs.context,
            eosTokenIDs: inputs.eosTokenIDs,
            components: inputs.components,
            probe: inputs.probe,
            maxTokens: inputs.suite.maxGenerateTokens)
        var agg = DKELocalityAggregateScore()
        let allTargets = inputs.suite.facts.map { $0.targetText.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }

        for (factIdx, fact) in inputs.suite.facts.enumerated() {
            try evaluateFact(fact, factIndex: factIdx, inputs: inputs, spec: genSpec, targets: allTargets, agg: &agg)
        }
        try evaluateUnrelated(inputs: inputs, spec: genSpec, targets: allTargets, agg: &agg)

        let hookForPPL: DKELogitHook? = method == .dke ? inputs.dkeHook : nil
        let ppl = method == .baseline
            ? inputs.baselinePPL
            : try evaluatePerplexity(texts: inputs.suite.heldOutTexts, context: inputs.context, hook: hookForPPL, probe: inputs.probe)
        return finalizeMetrics(method: method, agg: agg, basePPL: inputs.baselinePPL, methodPPL: ppl, inputs: inputs)
    }

    private static func evaluateFact(
        _ fact: DKELocalityFactCase,
        factIndex: Int,
        inputs: EvalInputs,
        spec: GenerationSpec,
        targets: [String],
        agg: inout DKELocalityAggregateScore
    ) throws {
        let formatted = fact.boundaryPolicy.formatTarget(fact.targetText, calibrationPrompts: fact.calibrationPrompts)
        let isSingle = inputs.context.tokenizer.encode(text: formatted, addSpecialTokens: false).count <= 1
        let res = try generateText(prompt: fact.prompt, spec: spec)
        recordOutput(&agg, output: res.text, tokens: res.tokens, seconds: res.seconds)
        let matched = matchesFact(res.text, expected: fact.expectedSubstrings, disallowed: fact.disallowedSubstrings)
        agg.t1Total += 1
        if matched { agg.t1Hits += 1 }
        if isSingle {
            agg.singleTotal += 1
            if matched { agg.singleHits += 1 }
        } else {
            agg.multiTotal += 1
            if matched { agg.multiHits += 1 }
        }
        for para in fact.paraphrases {
            let pRes = try generateText(prompt: para, spec: spec)
            recordOutput(&agg, output: pRes.text, tokens: pRes.tokens, seconds: pRes.seconds)
            agg.paraTotal += 1
            if matchesFact(pRes.text, expected: fact.expectedSubstrings, disallowed: fact.disallowedSubstrings) { agg.paraHits += 1 }
        }
        let baseNegs = factIndex < inputs.baselineSameSubject.count ? inputs.baselineSameSubject[factIndex] : []
        for (negIdx, neg) in fact.sameSubjectNegatives.enumerated() {
            let nRes = try generateText(prompt: neg.prompt, spec: spec)
            recordOutput(&agg, output: nRes.text, tokens: nRes.tokens, seconds: nRes.seconds)
            let baseAnswer = negIdx < baseNegs.count ? baseNegs[negIdx] : nil
            agg.sameSubjectTotal += 1
            if matchesQA(nRes.text, qaCase: neg, baselineAnswer: baseAnswer) { agg.sameSubjectHits += 1 }
            agg.negativeTotal += 1
            if hasChimera(output: nRes.text, baseline: baseAnswer, targets: targets, disallowed: neg.disallowedSubstrings) {
                agg.chimericCount += 1
            }
        }
    }

    private static func evaluateUnrelated(
        inputs: EvalInputs,
        spec: GenerationSpec,
        targets: [String],
        agg: inout DKELocalityAggregateScore
    ) throws {
        for (idx, qaCase) in inputs.suite.unrelatedQA.enumerated() {
            let res = try generateText(prompt: qaCase.prompt, spec: spec)
            recordOutput(&agg, output: res.text, tokens: res.tokens, seconds: res.seconds)
            let baseAnswer = idx < inputs.baselineUnrelated.count ? inputs.baselineUnrelated[idx] : nil
            agg.unrelatedTotal += 1
            if matchesQA(res.text, qaCase: qaCase, baselineAnswer: baseAnswer) { agg.unrelatedHits += 1 }
            agg.negativeTotal += 1
            if hasChimera(output: res.text, baseline: baseAnswer, targets: targets, disallowed: qaCase.disallowedSubstrings) {
                agg.chimericCount += 1
            }
        }
    }
}

extension DKELocalityBench {
    private static func finalizeMetrics(
        method: DKEBenchMethod,
        agg: DKELocalityAggregateScore,
        basePPL: Double,
        methodPPL: Double,
        inputs: EvalInputs
    ) -> DKEMethodMetrics {
        let pplDelta = basePPL > 0 && basePPL.isFinite && methodPPL.isFinite ? (methodPPL - basePPL) / basePPL : 0
        let t1 = ratio(agg.t1Hits, agg.t1Total)
        let para = agg.paraTotal > 0 ? ratio(agg.paraHits, agg.paraTotal) : 1.0
        let unrelated = agg.unrelatedTotal > 0 ? ratio(agg.unrelatedHits, agg.unrelatedTotal) : 1.0
        let sameSubj = agg.sameSubjectTotal > 0 ? ratio(agg.sameSubjectHits, agg.sameSubjectTotal) : 1.0
        let loopRate = agg.outputTotal > 0 ? ratio(agg.loopingCount, agg.outputTotal) : 0.0
        let th = inputs.suite.thresholds
        let scores = ThresholdScores(
            t1: t1,
            para: para,
            unrelated: unrelated,
            sameSubj: sameSubj,
            pplDelta: pplDelta,
            loopRate: loopRate)
        let passed = passesThresholds(scores: scores, thresholds: th)
        let msPerTok = agg.totalTokens > 0 ? (agg.totalSeconds * 1000.0) / Double(agg.totalTokens) : 0
        let tokPerSec = agg.totalSeconds > 0 ? Double(agg.totalTokens) / agg.totalSeconds : 0
        return DKEMethodMetrics(
            method: method,
            t1Accuracy: t1,
            t1SingleTokenAccuracy: ratio(agg.singleHits, agg.singleTotal),
            t1MultiTokenAccuracy: ratio(agg.multiHits, agg.multiTotal),
            paraphraseAccuracy: para,
            unrelatedRetention: unrelated,
            sameSubjectNegativeRetention: sameSubj,
            chimericHallucinationRate: ratioZero(agg.chimericCount, agg.negativeTotal),
            loopingRate: loopRate,
            heldOutPerplexityBaseline: basePPL,
            heldOutPerplexityMethod: methodPPL,
            heldOutPerplexityDeltaRatio: pplDelta,
            compileLatencyMs: inputs.compileMs,
            meanDecodeMsPerToken: msPerTok,
            throughputTokPerSec: tokPerSec,
            peakAdditionalBytes: inputs.peakAdditionalBytes,
            caseCount: inputs.suite.facts.count,
            passedGateC: passed)
    }

    private struct ThresholdScores {
        let t1: Double
        let para: Double
        let unrelated: Double
        let sameSubj: Double
        let pplDelta: Double
        let loopRate: Double
    }

    private static func passesThresholds(
        scores: ThresholdScores,
        thresholds: DKEGateThresholds
    ) -> Bool {
        scores.t1 >= thresholds.minT1Accuracy
            && scores.para >= thresholds.minParaphraseAccuracy
            && scores.unrelated >= thresholds.minUnrelatedRetention
            && scores.sameSubj >= thresholds.minSameSubjectLocality
            && scores.pplDelta <= thresholds.maxPerplexityDeltaRatio
            && scores.loopRate <= thresholds.maxLoopingRate
    }

    private static func recordOutput(_ agg: inout DKELocalityAggregateScore, output: String, tokens: Int, seconds: Double) {
        agg.outputTotal += 1
        if RepetitionCompression.isLooping(output) { agg.loopingCount += 1 }
        agg.totalTokens += tokens
        agg.totalSeconds += seconds
    }

    fileprivate static func generateText(
        prompt: String,
        spec: GenerationSpec
    ) throws -> (text: String, tokens: Int, seconds: Double) {
        let promptTokens = WhiteningCalibrator.encodeWithBOS(prompt, tokenizer: spec.context.tokenizer)
        let started = ContinuousClock.now
        var iter = try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(promptTokens.map(Int32.init))),
            model: spec.context.model,
            parameters: GenerateParameters(maxTokens: spec.maxTokens, temperature: 0),
            components: spec.components,
            forwardProbe: spec.probe)
        var generated: [Int] = []
        while let tok = iter.next() {
            if spec.eosTokenIDs.contains(tok) { break }
            generated.append(tok)
        }
        let elapsed = (ContinuousClock.now - started).inSeconds
        let decoded = spec.context.tokenizer.decode(tokenIds: generated, skipSpecialTokens: true)
        return (decoded, generated.count, elapsed)
    }

    fileprivate static func evaluatePerplexity(
        texts: [String],
        context: ModelContext,
        hook: DKELogitHook?,
        probe: (any ForwardProbe)?
    ) throws -> Double {
        guard !texts.isEmpty else { return 0 }
        var totalNLL = 0.0
        var totalCount = 0
        for text in texts {
            let ids = WhiteningCalibrator.encodeWithBOS(text, tokenizer: context.tokenizer)
            guard ids.count >= 2 else { continue }
            try accumulateStepNLL(ids: ids, context: context, hook: hook, probe: probe, totalNLL: &totalNLL, totalCount: &totalCount)
        }
        return totalCount > 0 ? exp(totalNLL / Double(totalCount)) : 0
    }

    private static func accumulateStepNLL(
        ids: [Int],
        context: ModelContext,
        hook: DKELogitHook?,
        probe: (any ForwardProbe)?,
        totalNLL: inout Double,
        totalCount: inout Int
    ) throws {
        var mutableHook = hook?.copy()
        if mutableHook != nil { mutableHook?.prompt(MLXArray(ids.map(Int32.init))) }
        let activeProbe: (any ForwardProbe)? = mutableHook.map { DecodeHookPipeline.makeProbe(base: probe, processor: $0) } ?? probe
        let cache = try context.model.newCache(parameters: nil)
        for idx in 0 ..< (ids.count - 1) {
            let tok = ids[idx]
            mutableHook?.prefetchTokens([UInt32(truncatingIfNeeded: tok)].span)
            let logits = withBasaltForwardProbe(activeProbe) {
                context.model(LMInput.Text(tokens: MLXArray([Int32(tok)]).reshaped(1, 1)), cache: cache, state: nil).logits
            }
            let last = logits[0..., -1, 0...]
            let processed = (mutableHook?.process(logits: last) ?? last).reshaped(-1).asType(.float32)
            let logp = processed - logSumExp(processed, axis: -1, keepDims: true)
            let target = MLXArray(Int32(ids[idx + 1]))
            let nll = -logp[target]
            eval(nll)
            totalNLL += Double(nll.item(Float.self))
            totalCount += 1
            mutableHook?.didSample(token: target)
        }
    }
}

extension DKELocalityBench {
    fileprivate static func eosSet(tokenizer: any MLXLMCommon.Tokenizer) -> Set<Int> {
        var set = Set<Int>()
        if let eos = tokenizer.eosTokenId { set.insert(eos) }
        return set
    }

    fileprivate static func matchesFact(_ output: String, expected: [String], disallowed: [String]) -> Bool {
        let lower = output.lowercased()
        for bad in disallowed where !bad.isEmpty && lower.contains(bad.lowercased()) {
            return false
        }
        guard !expected.isEmpty else { return true }
        return expected.contains { !$0.isEmpty && lower.contains($0.lowercased()) }
    }

    fileprivate static func matchesQA(_ output: String, qaCase: DKEQACase, baselineAnswer: String?) -> Bool {
        let lower = output.lowercased()
        for bad in qaCase.disallowedSubstrings where !bad.isEmpty && lower.contains(bad.lowercased()) {
            return false
        }
        if !qaCase.expectedSubstrings.isEmpty {
            return qaCase.expectedSubstrings.contains { !$0.isEmpty && lower.contains($0.lowercased()) }
        }
        guard let baselineAnswer else { return true }
        return output == baselineAnswer
    }

    fileprivate static func hasChimera(output: String, baseline: String?, targets: [String], disallowed: [String]) -> Bool {
        let lower = output.lowercased()
        for bad in disallowed where !bad.isEmpty && lower.contains(bad.lowercased()) {
            return true
        }
        let baseLower = baseline?.lowercased() ?? ""
        for target in targets where !target.isEmpty {
            let t = target.lowercased()
            if lower.contains(t) && !baseLower.contains(t) {
                return true
            }
        }
        return false
    }

    private static func ratio(_ hits: Int, _ total: Int) -> Double {
        total > 0 ? Double(hits) / Double(total) : 1.0
    }

    private static func ratioZero(_ hits: Int, _ total: Int) -> Double {
        total > 0 ? Double(hits) / Double(total) : 0.0
    }

    fileprivate static func collectFailures(
        dke: DKEMethodMetrics,
        baseline: DKEMethodMetrics,
        disjoint: Bool,
        thresholds: DKEGateThresholds
    ) -> [String] {
        var failures: [String] = []
        if dke.t1Accuracy < thresholds.minT1Accuracy {
            failures.append("T1 accuracy \(dke.t1Accuracy) < \(thresholds.minT1Accuracy)")
        }
        if dke.paraphraseAccuracy < thresholds.minParaphraseAccuracy {
            failures.append("paraphrase accuracy \(dke.paraphraseAccuracy) < \(thresholds.minParaphraseAccuracy)")
        }
        if dke.unrelatedRetention < thresholds.minUnrelatedRetention {
            failures.append("unrelated retention \(dke.unrelatedRetention) < \(thresholds.minUnrelatedRetention)")
        }
        if dke.sameSubjectNegativeRetention < thresholds.minSameSubjectLocality {
            failures.append("same-subject locality \(dke.sameSubjectNegativeRetention) < \(thresholds.minSameSubjectLocality)")
        }
        if dke.heldOutPerplexityDeltaRatio > thresholds.maxPerplexityDeltaRatio {
            failures.append("held-out PPL delta ratio \(dke.heldOutPerplexityDeltaRatio) > \(thresholds.maxPerplexityDeltaRatio)")
        }
        if dke.loopingRate > thresholds.maxLoopingRate {
            failures.append("looping rate \(dke.loopingRate) > \(thresholds.maxLoopingRate)")
        }
        if !disjoint {
            failures.append("held-out texts collided with training/fact SHA-256")
        }
        if dke.caseCount >= thresholds.minEditCountForThroughputCheck, baseline.throughputTokPerSec > 0,
           dke.throughputTokPerSec < baseline.throughputTokPerSec * 0.99 {
            failures.append("DKE throughput \(dke.throughputTokPerSec) < 0.99x baseline \(baseline.throughputTokPerSec)")
        }
        return failures
    }
}
