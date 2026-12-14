import Foundation
import BasaltCore

extension GraphRunner {
    func executeStep(
        step: GraphStepSpec,
        snapshot: StepSnapshot,
        context: RunContext,
        started: ContinuousClock.Instant
    ) async -> GraphPlan.Event {
        do throws(BasaltError) {
            let result = try await dispatchStep(
                step: step,
                snapshot: snapshot,
                context: context
            )
            let ms = PipelineCore.milliseconds(ContinuousClock.now - started)
            var receipt = result.receipt
            receipt.id = step.id
            receipt.index = snapshot.index
            receipt.type = step.type
            receipt.status = .ok
            receipt.attempt = snapshot.attempt
            receipt.ms = ms
            return .succeed(index: snapshot.index, output: result.output, receipt: receipt)
        } catch {
            let ms = PipelineCore.milliseconds(ContinuousClock.now - started)
            let cancelled = Task.isCancelled || error.localizedDescription == BasaltError.cancelled.localizedDescription
            let status: GraphStepStatus = cancelled ? .cancelled : .failed
            let retryable = !cancelled && isRetryableError(error, step: step)
            let modelCalls = (!cancelled && (step.type == .model || step.type == .decide)) ? 1 : 0
            let receipt = GraphStepReceipt(
                id: step.id,
                index: snapshot.index,
                type: step.type,
                status: status,
                attempt: snapshot.attempt,
                error: error.localizedDescription
            ).withMetrics(ms: ms, modelCalls: modelCalls)
            return .fail(index: snapshot.index, status: status, error: error.localizedDescription, receipt: receipt, retryable: retryable)
        }
    }

    struct StepExecutionResult: Sendable {
        let output: GraphStepOutput
        let receipt: GraphStepReceipt
    }

    private func dispatchStep(
        step: GraphStepSpec,
        snapshot: StepSnapshot,
        context: RunContext
    ) async throws(BasaltError) -> StepExecutionResult {
        switch step.type {
        case .perceive: return try await runPerceiveStep(step: step, context: context)
        case .decide: return try await runDecideStep(step: step, outputs: snapshot.outputs, replacements: snapshot.replacements, context: context)
        case .model: return try await runModelStep(step: step, outputs: snapshot.outputs, replacements: snapshot.replacements, context: context)
        case .tool: return try await runToolStep(step: step, outputs: snapshot.outputs, replacements: snapshot.replacements, context: context)
        case .memory: return try await runMemoryStep(step: step, outputs: snapshot.outputs, replacements: snapshot.replacements, context: context)
        case .approve: return try await runApproveStep(step: step, outputs: snapshot.outputs, replacements: snapshot.replacements, context: context)
        case .graph: return try await runSubgraphStep(step: step, snapshot: snapshot, context: context)
        }
    }

    private func isRetryableError(_ error: BasaltError, step: GraphStepSpec) -> Bool {
        switch error {
        case .rateLimitExceeded, .serverBusy:
            return true
        case .modelInferenceError:
            guard step.type == .model else { return false }
            if let model = step.model, system.targets[model]?.isCloud == true { return true }
            return step.routes.contains { system.targets[$0.model]?.isCloud == true }
        case .authenticationFailed, .invalidRequestStructure, .contextLengthExceeded, .modelNotLoaded,
             .modelNotFound, .modelNotCached, .modelSwitching, .modelConfigurationInvalid, .modelProbeFailed,
             .weightsCorrupted, .outOfMemory, .inferenceHardwareFailure, .nonFiniteLogits, .inferenceError, .memoryPressure:
            return false
        }
    }
}

extension GraphRunner {
    private func runPerceiveStep(step: GraphStepSpec, context: RunContext) async throws(BasaltError) -> StepExecutionResult {
        guard !context.input.attachments.isEmpty else {
            var output = GraphStepOutput(text: "")
            output.perceived = PipelinePerceived()
            return StepExecutionResult(output: output, receipt: GraphStepReceipt(id: step.id, index: 0, type: .perceive, status: .ok))
        }
        let stages = perceiveStages(for: step)
        let runner = PipelineRunner(chat: chat, decisions: nil, stages: stages)
        let perceivers = await runner.perceivers()
        let synthetic = try PipelineRequest(
            attachments: context.input.attachments,
            text: context.input.text,
            questions: context.input.questions,
            task: context.input.task ?? "_",
            pages: context.input.pages,
            seed: context.input.seed
        )
        if let missing = PipelineCore.missingStage(synthetic, perceivers: perceivers, hasDecisions: true) {
            throw .invalidRequestStructure(details: missing)
        }
        let perception = try await runner.perceiveStage(synthetic, perceivers: perceivers)
        let perceived = perception.perceived
        let text = PipelineCore.state(perceived, text: nil)
        let tokens = perception.receipts.reduce(0) { $0 + $1.tokens }
        let modelCalls = perception.receipts.filter {
            $0.model != OCRRequest.appleVision && $0.model != PipelineCore.speechAnalyzerModel
        }.count
        var receipt = GraphStepReceipt(id: step.id, index: 0, type: .perceive, status: .ok)
            .withMetrics(model: perception.receipts.first?.model, tokens: tokens, modelCalls: modelCalls)
        receipt.stageReceipts = perception.receipts
        var output = GraphStepOutput(text: text)
        output.perceived = perceived
        return StepExecutionResult(output: output, receipt: receipt)
    }

    private func perceiveStages(for step: GraphStepSpec) -> PipelineStages {
        let base = system.stages
        let doc = resolvedPerceiver(names: step.documents, builtin: ComposeSpec.appleVision)
        let aud = resolvedPerceiver(names: step.audio, builtin: ComposeSpec.speechAnalyzer)
        let speech = (!step.audio.isEmpty && !step.audio.contains(ComposeSpec.speechAnalyzer)) ? nil : base.speech
        var stages = PipelineStages(
            ocr: doc.orchestrator ?? base.ocr,
            audio: aud.orchestrator ?? base.audio,
            speech: speech,
            abstainBelow: base.abstainBelow,
            minMargin: base.minMargin,
            questions: base.questions
        )
        stages.swap = base.swap
        stages.onDemand = base.onDemand
        if let ocrOnDemand = doc.onDemand { stages.onDemand[.ocrModel] = ocrOnDemand }
        if let audioOnDemand = aud.onDemand { stages.onDemand[.speechModel] = audioOnDemand }
        stages.answers = base.answers
        stages.shareMedia = base.shareMedia
        stages.epistemic = base.epistemic
        stages.hasTools = base.hasTools
        return stages
    }

    private func resolvedPerceiver(
        names: [String],
        builtin: String
    ) -> (orchestrator: (any ModelOrchestrating)?, onDemand: OnDemandModel?) {
        guard let name = names.first(where: { $0 != builtin }),
              let target = system.targets[name]
        else { return (nil, nil) }
        if let local = target as? LocalAnswer {
            return (local.orchestrator, nil)
        }
        if let onDemand = target as? OnDemandAnswer {
            return (onDemand.held.model, onDemand.held)
        }
        return (nil, nil)
    }
}

extension GraphRunner {
    private func runDecideStep(
        step: GraphStepSpec,
        outputs: [String: GraphStepOutput],
        replacements: [String: String],
        context: RunContext
    ) async throws(BasaltError) -> StepExecutionResult {
        guard let engine = system.deciders[step.id] ?? system.deciders[ComposeSpec.defaultPipeline] else {
            throw .invalidRequestStructure(details: "compose graph: step '\(step.id)' has no decision engine")
        }
        let stateText = resolvedDecideState(step: step, outputs: outputs, replacements: replacements, input: context.input)
        let epistemic = step.epistemic
        let hasTools = system.spec.steps.contains { $0.type == .tool } || system.stages.hasTools
        let merged = EpistemicGateCore.mergedQuestions(context.input.questions, spec: epistemic, includeTools: hasTools)
        guard !merged.isEmpty else {
            return StepExecutionResult(
                output: GraphStepOutput(decision: nil, epistemic: nil),
                receipt: GraphStepReceipt(id: step.id, index: 0, type: .decide, status: .ok)
            )
        }
        guard !stateText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              stateText.count <= SystemOneCore.maxStateCharacters
        else {
            let skipped = PipelineCore.skipped(engine.modelID, ms: 0)
            var receipt = GraphStepReceipt(id: step.id, index: 0, type: .decide, status: .ok).withMetrics(model: engine.modelID)
            receipt.escalated = true
            receipt.stageReceipts = [skipped]
            return StepExecutionResult(output: GraphStepOutput(), receipt: receipt)
        }
        var request = SystemOneRequest(
            state: stateText,
            questions: merged,
            abstainBelow: step.abstainBelow ?? system.stages.abstainBelow,
            minMargin: step.minMargin ?? system.stages.minMargin
        )
        let perceived = outputs.values.contains { $0.perceived?.pages != nil || $0.perceived?.transcript != nil }
        let sharesMedia = perceived && step.cascade.contains { system.shareMediaModels.contains($0) } && engine.sharesPerceived
        if sharesMedia {
            request.media = context.input.attachments.compactMap(\.media)
        }
        request.hasPerceivedContent = perceived ? true : nil
        let targetEngine = (perceived && !sharesMedia) ? engine.onDevice : engine
        guard let activeEngine = targetEngine else {
            let skipped = PipelineCore.skipped(engine.modelID, ms: 0)
            var receipt = GraphStepReceipt(id: step.id, index: 0, type: .decide, status: .ok).withMetrics(model: engine.modelID)
            receipt.escalated = true
            receipt.stageReceipts = [skipped]
            return StepExecutionResult(output: GraphStepOutput(), receipt: receipt)
        }
        let response = try await SystemOneController.decide(
            activeEngine, request, log: chat.sessionLog, origin: context.origin, sessionId: context.sessionId, telemetry: chat.telemetry
        )
        return decidedOutcome(step: step, response: response, userKeys: Set(context.input.questions.keys), epistemic: epistemic, hasTools: hasTools)
    }

    private func decidedOutcome(
        step: GraphStepSpec,
        response: SystemOneResponse,
        userKeys: Set<String>,
        epistemic: EpistemicGateSpec?,
        hasTools: Bool
    ) -> StepExecutionResult {
        var stageReceipt = PipelineCore.decided(response, ms: 0)
        var userDecision: SystemOneResponse? = response
        var gateDecision: EpistemicGateDecision?
        if let epistemic, epistemic.enabled {
            gateDecision = EpistemicGateCore.reduce(response, spec: epistemic, hasTools: hasTools)
            userDecision = EpistemicGateCore.userResponse(response, keeping: userKeys)
            stageReceipt = PipelineStageReceipt(
                stage: .decide,
                model: stageReceipt.model,
                ms: stageReceipt.ms,
                tokens: stageReceipt.tokens,
                confidence: stageReceipt.confidence,
                escalated: (userDecision?.escalate ?? false) || gateDecision?.action == .escalate
            )
            stageReceipt.cost = response.usage.cost
            let stageSkipped = response.usage.stages?.compactMap { st in st.fallback.map { "\(st.model): \($0)" } }
            stageReceipt.skipped = (stageSkipped?.isEmpty == false) ? stageSkipped : nil
        }
        var receipt = GraphStepReceipt(id: step.id, index: 0, type: .decide, status: .ok)
            .withMetrics(model: stageReceipt.model, tokens: stageReceipt.tokens, cost: stageReceipt.cost, modelCalls: 1)
        receipt.confidence = stageReceipt.confidence
        receipt.escalated = stageReceipt.escalated
        receipt.skipped = stageReceipt.skipped
        receipt.stageReceipts = [stageReceipt]
        return StepExecutionResult(output: GraphStepOutput(decision: userDecision, epistemic: gateDecision), receipt: receipt)
    }

    private func resolvedDecideState(
        step: GraphStepSpec,
        outputs: [String: GraphStepOutput],
        replacements: [String: String],
        input: GraphInput
    ) -> String {
        if let perceived = latestPerceived(outputs: outputs),
           perceived.pages != nil || perceived.transcript != nil
        {
            return PipelineCore.state(perceived, text: input.text)
        }
        if let raw = step.inputs["state"]?.stringValue {
            return GraphTemplate.resolveString(raw, input: input, outputs: outputs, replacements: replacements)
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return input.text ?? ""
    }
}
