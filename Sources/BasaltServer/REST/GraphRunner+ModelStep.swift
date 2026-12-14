import Foundation
import BasaltCore

extension GraphRunner {
    func runModelStep(
        step: GraphStepSpec,
        outputs: [String: GraphStepOutput],
        replacements: [String: String],
        context: RunContext
    ) async throws(BasaltError) -> StepExecutionResult {
        if step.inputs["questions"] != nil || step.inputs["task"] != nil {
            return try await runPipelineAnswerStep(step: step, outputs: outputs, context: context)
        }
        return try await runDirectModelStep(step: step, outputs: outputs, replacements: replacements, context: context)
    }

    private func runDirectModelStep(
        step: GraphStepSpec,
        outputs: [String: GraphStepOutput],
        replacements: [String: String],
        context: RunContext
    ) async throws(BasaltError) -> StepExecutionResult {
        let template = step.inputs["prompt"]?.stringValue ?? step.inputs["text"]?.stringValue
        let prompt = template.map {
            GraphTemplate.resolveString($0, input: context.input, outputs: outputs, replacements: replacements)
        } ?? (context.input.text ?? "")
        var request = GenerationRequest(
            prompt: prompt,
            maxTokens: step.maxTokens,
            temperature: step.temperature,
            topP: nil,
            messages: [ChatMessageInput(role: .user, text: prompt)]
        )
        request.seed = context.input.seed
        if let adapter = step.adapter ?? system.defaultAdapter {
            request = request.withAdapter(adapter)
        }
        let perceived = outputs.values.contains { $0.perceived?.pages != nil || $0.perceived?.transcript != nil }
        let origin = perceived
            ? RequestOrigin(source: PipelineCore.perceivedSource, endpoint: context.origin.endpoint, stream: false)
            : context.origin
        request = request.withOrigin(origin).withRouting(sessionId: context.sessionId, budgetKey: context.budgetKey)
        let routed = try await invokeModelTarget(step: step, request: request, outputs: outputs, input: context.input, perceived: perceived)
        let reply = routed.reply
        let parsedJSON: GraphValue? = step.out == .json ? try parseJSONOutput(reply.text) : nil
        var receipt = GraphStepReceipt(id: step.id, index: 0, type: .model, status: .ok)
            .withMetrics(model: reply.model, tokens: reply.tokens, cost: reply.cost, modelCalls: 1)
        receipt.route = routed.rule
        receipt.rule = routed.rulePath
        receipt.skipped = routed.skipped.isEmpty ? nil : routed.skipped
        var output = GraphStepOutput(text: reply.text, json: parsedJSON)
        output.system2 = PipelineSystem2(model: reply.model, text: reply.text)
        return StepExecutionResult(output: output, receipt: receipt)
    }

    private func runPipelineAnswerStep(
        step: GraphStepSpec,
        outputs: [String: GraphStepOutput],
        context: RunContext
    ) async throws(BasaltError) -> StepExecutionResult {
        let perceived = latestPerceived(outputs: outputs) ?? PipelinePerceived()
        let state = PipelineCore.state(perceived, text: context.input.text)
        let typed = perceived.pages == nil && perceived.transcript == nil
        let (decision, epistemic) = latestDecision(outputs: outputs)
        if let epistemic, epistemic.shortCircuitsAnswer {
            return shortCircuitedAnswer(step: step, input: context.input, decision: decision, epistemic: epistemic)
        }
        let route = PipelineCore.route(questions: context.input.questions, decision: decision, task: context.input.task, state: state)
        let origin = typed ? context.origin : RequestOrigin(source: PipelineCore.perceivedSource, endpoint: context.origin.endpoint, stream: false)
        var replies: [PipelineCore.System2Reply] = []
        for call in route.calls {
            let started = ContinuousClock.now
            var req = PipelineCore.request(for: call, origin: origin, seed: context.input.seed)
                .withRouting(sessionId: context.sessionId, budgetKey: context.budgetKey)
            if let adapter = step.adapter ?? system.defaultAdapter { req = req.withAdapter(adapter) }
            let routed = try await invokeModelTarget(
                step: step, request: req, outputs: outputs, input: context.input, perceived: !typed, escalated: decision?.escalate ?? false
            )
            let ms = PipelineCore.milliseconds(ContinuousClock.now - started)
            var reply = PipelineCore.System2Reply(call: call, model: routed.reply.model, text: routed.reply.text, tokens: routed.reply.tokens, ms: ms)
            (reply.route, reply.rule, reply.cost, reply.skipped) = (routed.rule, routed.rulePath, routed.reply.cost, routed.skipped)
            replies.append(reply)
        }
        let (answers, system2) = PipelineCore.answers(route, replies: replies, questions: context.input.questions, decision: decision)
        let stageReceipts = replies.map(PipelineStageReceipt.init)
        let costSum = stageReceipts.compactMap(\.cost).reduce(0, +)
        var receipt = GraphStepReceipt(id: step.id, index: 0, type: .model, status: .ok).withMetrics(
            model: stageReceipts.last?.model,
            tokens: stageReceipts.reduce(0) { $0 + $1.tokens },
            cost: stageReceipts.contains(where: { $0.cost != nil }) ? costSum : nil,
            modelCalls: replies.count
        )
        receipt.route = stageReceipts.last?.route
        receipt.rule = stageReceipts.last?.rule
        receipt.skipped = stageReceipts.last?.skipped
        receipt.stageReceipts = stageReceipts
        var output = GraphStepOutput(text: system2?.text)
        output.answers = answers
        output.system2 = system2
        return StepExecutionResult(output: output, receipt: receipt)
    }

    private func shortCircuitedAnswer(
        step: GraphStepSpec,
        input: GraphInput,
        decision: SystemOneResponse?,
        epistemic: EpistemicGateDecision
    ) -> StepExecutionResult {
        var answers: [String: PipelineAnswer] = [:]
        for (id, question) in input.questions {
            if let existing = decision?.answers[id], existing.abstain != true {
                answers[id] = PipelineAnswer(answeredBy: .decide, label: PipelineCore.label(of: existing, question), decision: existing)
            } else {
                answers[id] = PipelineAnswer(answeredBy: .decide, label: nil, decision: decision?.answers[id], text: epistemic.message)
            }
        }
        let model = decision?.model ?? system.deciders.values.first?.modelID ?? "epistemic-gate"
        let system2 = input.task == nil ? nil : PipelineSystem2(model: model, text: epistemic.message ?? "")
        var output = GraphStepOutput(text: system2?.text)
        output.answers = answers
        output.system2 = system2
        return StepExecutionResult(output: output, receipt: GraphStepReceipt(id: step.id, index: 0, type: .model, status: .ok))
    }
}

extension GraphRunner {
    private func parseJSONOutput(_ text: String) throws(BasaltError) -> GraphValue {
        var trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("```") {
            let lines = trimmed.split(separator: "\n", omittingEmptySubsequences: false)
            if lines.count >= 2 {
                let dropLast = lines.last?.trimmingCharacters(in: .whitespacesAndNewlines) == "```" ? 1 : 0
                trimmed = lines.dropFirst().dropLast(dropLast).joined(separator: "\n")
            }
        }
        guard let data = trimmed.data(using: .utf8),
              let parsed = try? JSONSerialization.jsonObject(with: data)
        else {
            throw .modelInferenceError(details: "model step with out: json returned invalid JSON")
        }
        return GraphValue.fromJSON(parsed)
    }

    func invokeModelTarget(
        step: GraphStepSpec,
        request: GenerationRequest,
        outputs: [String: GraphStepOutput],
        input: GraphInput,
        perceived: Bool,
        escalated: Bool = false
    ) async throws(BasaltError) -> (reply: AnswerReply, rule: Int?, rulePath: String?, skipped: [String]) {
        let targets = gatedTargets()
        let fallbackName = step.model ?? step.routes.last?.model ?? ""
        let fallback = targets[fallbackName] ?? LocalAnswer(chat)
        if !step.routes.isEmpty {
            let router = AnswerRouter(
                routes: step.routes,
                targets: targets,
                fallback: fallback,
                defaultAdapter: step.adapter ?? system.defaultAdapter,
                pipelineName: system.name
            )
            let situation = await buildSituation(
                request: request, outputs: outputs, input: input, perceived: perceived, escalated: escalated, router: router
            )
            let routed = try await router.answer(request, situation: situation)
            return (routed.reply, routed.rule, routed.rulePath, routed.skipped)
        }
        let target = targets[fallbackName] ?? LocalAnswer(chat)
        let reply = try await target.answer(request)
        return (reply, nil, nil, [])
    }

    private func gatedTargets() -> [String: any AnswerTarget] {
        var result: [String: any AnswerTarget] = [:]
        for (name, target) in system.targets {
            if let local = target as? LocalAnswer, local.orchestrator.gate !== chat.gate {
                result[name] = GateSerializedAnswer(gate: chat.gate, inner: target)
            } else if target is OnDemandAnswer {
                result[name] = GateSerializedAnswer(gate: chat.gate, inner: target)
            } else {
                result[name] = target
            }
        }
        return result
    }

    private func buildSituation(
        request: GenerationRequest,
        outputs: [String: GraphStepOutput],
        input: GraphInput,
        perceived: Bool,
        escalated: Bool,
        router: AnswerRouter
    ) async -> AnswerSituation {
        var modalities: Set<AnswerRoute.Modality> = input.text == nil ? [] : [.text]
        for attachment in input.attachments {
            switch attachment {
            case .document: modalities.insert(.documents)
            case .audio: modalities.insert(.audio)
            }
        }
        if modalities.isEmpty { modalities.insert(.text) }
        let (decision, epistemic) = latestDecision(outputs: outputs)
        var labels: [String: String] = [:]
        for (id, question) in input.questions {
            if let ans = decision?.answers[id], ans.abstain != true, let lbl = PipelineCore.label(of: ans, question) {
                labels[id] = lbl
            }
        }
        if let verdict = epistemic?.verdict { labels["epistemic_verdict"] = verdict.rawValue }
        let hasEscalation = escalated || (decision?.escalate ?? false) || epistemic?.action == .escalate
            || input.questions.keys.contains { decision?.answers[$0]?.abstain ?? true }
        return AnswerSituation(
            modalities: modalities,
            labels: labels,
            promptTokens: AnswerSituation.estimatedTokens(request.prompt),
            escalated: hasEscalation,
            costLeft: await router.costLeft()
        )
    }

    func latestPerceived(outputs: [String: GraphStepOutput]) -> PipelinePerceived? {
        for step in system.spec.steps.reversed() where step.type == .perceive {
            if let perceived = outputs[step.id]?.perceived { return perceived }
        }
        return nil
    }

    func latestDecision(outputs: [String: GraphStepOutput]) -> (SystemOneResponse?, EpistemicGateDecision?) {
        for step in system.spec.steps.reversed() where step.type == .decide {
            if let out = outputs[step.id] { return (out.decision, out.epistemic) }
        }
        return (nil, nil)
    }
}

private struct GateSerializedAnswer: AnswerTarget {
    let gate: GenerationGate
    let inner: any AnswerTarget

    var isCloud: Bool { inner.isCloud }
    func unavailable() async -> String? { await inner.unavailable() }

    func answer(_ request: GenerationRequest) async throws(BasaltError) -> AnswerReply {
        do {
            return try await gate.boundedExclusively { try await inner.answer(request) }
        } catch let error as BasaltError {
            throw error
        } catch is CancellationError {
            throw .cancelled
        } catch {
            throw .inferenceError(error.localizedDescription)
        }
    }
}
