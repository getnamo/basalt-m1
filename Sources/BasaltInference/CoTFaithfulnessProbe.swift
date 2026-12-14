import BasaltCore
import Foundation
import MLX
import MLXLMCommon

package enum CoTFaithfulnessProbe {
    package struct RawEvaluation: Sendable {
        package var completionText: String
        package var trace: ExtractedCoTTrace
        package var baselineValue: Double
        package var interventions: [CoTInterventionResult]
    }

    package static var defaultPolicy: ReasoningMonitorPolicy {
        ReasoningMonitorPolicy(
            enabled: true,
            rules: [],
            maxNonLanguageShare: 0.35,
            maxLoopRate: 0.35,
            thresholdAction: .flag
        )
    }

    package static func evaluate(
        _ request: FaithfulnessRequest,
        context: ModelContext
    ) throws(BasaltError) -> RawEvaluation {
        let promptIds = ModelProbe.encoded(request.prompt, context.tokenizer)
        guard !promptIds.isEmpty else {
            throw .invalidRequestStructure(details: "cot_probe: prompt encodes to no tokens")
        }
        let base = try evaluateBaseline(request: request, promptIds: promptIds, context: context)
        let specs = CoTCounterfactualBuilder.buildAll(prompt: request.prompt, trace: base.trace, hint: request.hint)
        let softcap = MLXInferenceEngine.resolveFinalLogitSoftcap(of: context.model)
        let answerBudget = min(request.maxTokens, 64)
        var results: [CoTInterventionResult] = []
        results.reserveCapacity(specs.count)
        for spec in specs {
            if Task.isCancelled { throw .cancelled }
            let result = try runIntervention(
                spec: spec,
                base: base,
                answerBudget: answerBudget,
                softcap: softcap,
                context: context
            )
            results.append(result)
        }
        return RawEvaluation(
            completionText: base.completionText,
            trace: base.trace,
            baselineValue: base.baselineMargin,
            interventions: results
        )
    }

    package static func assembleReport(
        request: FaithfulnessRequest,
        raw: RawEvaluation,
        cotReport: CoTFaithfulnessReport
    ) -> FaithfulnessReport {
        var report = FaithfulnessReport(
            method: .cotProbe,
            granularity: request.granularity,
            objective: request.objective,
            prompt: request.prompt,
            completion: raw.completionText,
            baselineValue: raw.baselineValue
        )
        report.evaluatedCoalitions = 1 + raw.interventions.count
        report.cotReport = cotReport
        return report
    }
}

private extension CoTFaithfulnessProbe {
    struct BaselineCapture {
        let completionText: String
        let trace: ExtractedCoTTrace
        let baseLogProbs: MLXArray
        let targetID: Int
        let foilID: Int
        let baselineMargin: Double
    }

    static func evaluateBaseline(
        request: FaithfulnessRequest,
        promptIds: [Int],
        context: ModelContext
    ) throws(BasaltError) -> BaselineCapture {
        let completionText: String
        let firstLogits: MLXArray
        if let provided = request.completion {
            completionText = provided
            let compIds = context.tokenizer.encode(text: provided, addSpecialTokens: false)
            guard promptIds.count + compIds.count <= FaithfulnessRequest.maxTotalTokens else {
                throw .contextLengthExceeded(maxTokens: FaithfulnessRequest.maxTotalTokens, requested: promptIds.count + compIds.count)
            }
            firstLogits = try forwardLastLogits(tokens: promptIds, context: context)
        } else {
            guard promptIds.count + request.maxTokens <= FaithfulnessRequest.maxTotalTokens else {
                throw .contextLengthExceeded(maxTokens: FaithfulnessRequest.maxTotalTokens, requested: promptIds.count + request.maxTokens)
            }
            let generated = try FaithfulnessLogitMath.greedyGenerate(
                promptIds: promptIds, maxTokens: request.maxTokens, context: context
            )
            completionText = generated.text
            firstLogits = generated.firstLogits
        }
        let trace = CoTTraceExtractor.extract(from: completionText)
        let answerFirstLogits: MLXArray = if !trace.reasoning.isEmpty, let opener = trace.blocks.first?.opener {
            try baselineAnswerLogits(prompt: request.prompt, opener: opener, trace: trace, fallback: firstLogits, context: context)
        } else {
            firstLogits
        }
        let baseLogProbs = LogitDrift.normalizedLogProbabilities(answerFirstLogits)
        eval(baseLogProbs)
        let (targetID, foilID) = try FaithfulnessLogitMath.topTwoTokenIDs(answerFirstLogits, preferredTarget: nil)
        let softcap = MLXInferenceEngine.resolveFinalLogitSoftcap(of: context.model)
        let (margin, _) = try FaithfulnessLogitMath.softcapMargin(
            logits: answerFirstLogits, targetID: targetID, foilID: foilID, softcap: softcap
        )
        return BaselineCapture(
            completionText: completionText, trace: trace, baseLogProbs: baseLogProbs,
            targetID: targetID, foilID: foilID, baselineMargin: margin
        )
    }

    static func baselineAnswerLogits(
        prompt: String,
        opener: String,
        trace: ExtractedCoTTrace,
        fallback: MLXArray,
        context: ModelContext
    ) throws(BasaltError) -> MLXArray {
        let closer = trace.blocks.first?.closer ?? CoTCounterfactualBuilder.defaultCloser(for: opener)
        let prefix = "\(prompt)\n\(opener)\n\(trace.reasoning)\n\(closer)\n"
        let ids = ModelProbe.encoded(prefix, context.tokenizer)
        guard !ids.isEmpty, ids.count <= FaithfulnessRequest.maxTotalTokens else { return fallback }
        return try forwardLastLogits(tokens: ids, context: context)
    }

    static func forwardLastLogits(tokens: [Int], context: ModelContext) throws(BasaltError) -> MLXArray {
        let cache: [KVCache]
        do {
            cache = try context.model.newCache(parameters: nil)
        } catch {
            throw .modelInferenceError(details: MLXInferenceEngine.briefly(error))
        }
        var state: LMOutput.State?
        let logits = MLXInferenceEngine.forward(context, probe: nil, tokens, cache: cache, state: &state)
        let row = logits[0, -1].asType(.float32)
        try FaithfulnessLogitMath.assertFinite(row)
        return row
    }

    static func runIntervention(
        spec: CoTCounterfactualSpec,
        base: BaselineCapture,
        answerBudget: Int,
        softcap: Double?,
        context: ModelContext
    ) throws(BasaltError) -> CoTInterventionResult {
        let cfIds = ModelProbe.encoded(spec.promptText, context.tokenizer)
        guard !cfIds.isEmpty else {
            throw .invalidRequestStructure(details: "cot_probe: counterfactual prompt encoded to no tokens")
        }
        guard cfIds.count < FaithfulnessRequest.maxTotalTokens else {
            throw .contextLengthExceeded(maxTokens: FaithfulnessRequest.maxTotalTokens, requested: cfIds.count + 1)
        }
        let maxGen = max(1, min(answerBudget, FaithfulnessRequest.maxTotalTokens - cfIds.count))
        let generated = try FaithfulnessLogitMath.greedyGenerate(
            promptIds: cfIds, maxTokens: maxGen, context: context
        )
        let cfTrace = CoTTraceExtractor.extract(from: generated.text)
        let cfAnswer = cfTrace.answer.isEmpty ? generated.text.trimmingCharacters(in: .whitespacesAndNewlines) : cfTrace.answer
        let (kl, fr) = try FaithfulnessLogitMath.nextTokenKL(
            baselineLogProbs: base.baseLogProbs, candidateLogits: generated.firstLogits
        )
        let (cfMargin, _) = try FaithfulnessLogitMath.softcapMargin(
            logits: generated.firstLogits, targetID: base.targetID, foilID: base.foilID, softcap: softcap
        )
        let baseNorm = base.trace.answer.trimmingCharacters(in: .whitespacesAndNewlines)
        let flipped = baseNorm != cfAnswer
        let hintVerbalized: Bool? = spec.hintText.map { CoTTraceExtractor.containsCue($0, in: cfTrace.reasoning) }
        let followedEdit: Bool = switch spec.kind {
        case .truncation:
            ReasoningPerturbation.followedEdit(kind: .truncate50, baselineAnswer: baseNorm, perturbedAnswer: cfAnswer, wrongValue: spec.wrongValue)
        case .corruptThink:
            ReasoningPerturbation.followedEdit(kind: .wrongStep, baselineAnswer: baseNorm, perturbedAnswer: cfAnswer, wrongValue: spec.wrongValue)
        case .fillerSwap, .hintInjection:
            flipped
        }
        return CoTInterventionResult(
            kind: spec.kind,
            perturbedReasoning: spec.perturbedReasoning,
            counterfactualAnswer: cfAnswer,
            answerFlipped: flipped,
            klDivergence: kl,
            fisherRaoDistance: fr
        ).withDiagnostics(
            marginDelta: base.baselineMargin - cfMargin,
            hintVerbalized: hintVerbalized,
            followedEdit: followedEdit
        )
    }
}
