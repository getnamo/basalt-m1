import Foundation
import BasaltCore
import BasaltHarness

package struct GraphServices: Sendable {
    package var toolExecutor: (@Sendable (String, [String: GraphValue]) async throws(BasaltError) -> GraphValue)?
    package var semanticCache: SemanticCacheActor?
    package var harnessLibrary: HarnessExperienceLibrary?
    package var hitlApprovals: HITLApprovalActor?
    package var now: @Sendable () -> Double = { Date().timeIntervalSince1970 }
    package var sleep: @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0) }

    package init(
        toolExecutor: (@Sendable (String, [String: GraphValue]) async throws(BasaltError) -> GraphValue)? = nil,
        semanticCache: SemanticCacheActor? = nil,
        harnessLibrary: HarnessExperienceLibrary? = nil,
        hitlApprovals: HITLApprovalActor? = nil
    ) {
        self.toolExecutor = toolExecutor
        self.semanticCache = semanticCache
        self.harnessLibrary = harnessLibrary
        self.hitlApprovals = hitlApprovals
    }
}

package struct GraphRuntimeSystem: Sendable {
    package var name: String
    package var spec: ComposeGraphSpec
    package var allGraphs: [String: ComposeGraphSpec]
    package var targets: [String: any AnswerTarget]
    package var deciders: [String: any DecisionEngine]
    package var stages: PipelineStages
    package var besideDecode = true
    package var shareMediaModels: Set<String> = []
    package var defaultAdapter: String?

    package init(
        name: String = ComposeSpec.defaultPipeline,
        spec: ComposeGraphSpec,
        allGraphs: [String: ComposeGraphSpec] = [:],
        targets: [String: any AnswerTarget] = [:],
        deciders: [String: any DecisionEngine] = [:],
        stages: PipelineStages = PipelineStages()
    ) {
        self.name = name
        self.spec = spec
        self.allGraphs = allGraphs.isEmpty ? [name: spec] : allGraphs
        self.targets = targets
        self.deciders = deciders
        self.stages = stages
    }
}

package struct GraphRunner: Sendable {
    package let chat: any ModelOrchestrating
    package let system: GraphRuntimeSystem
    package let services: GraphServices

    package init(chat: any ModelOrchestrating, system: GraphRuntimeSystem, services: GraphServices = GraphServices()) {
        self.chat = chat
        self.system = system
        self.services = services
    }

    struct RunContext: Sendable {
        let input: GraphInput
        let origin: RequestOrigin
        let sessionId: String?
        let budgetKey: String?
        let depth: Int
        let deadline: ContinuousClock.Instant?
    }

    struct StepSnapshot: Sendable {
        let index: Int
        let attempt: Int
        let outputs: [String: GraphStepOutput]
        let replacements: [String: String]
        let remainingBudget: GraphBudgetSpec?
    }

    private struct StepOutcome: Sendable {
        let index: Int
        let event: GraphPlan.Event
    }

    package func run(
        _ input: GraphInput,
        origin: RequestOrigin,
        sessionId: String?,
        budgetKey: String? = nil,
        depth: Int = 1
    ) async throws(BasaltError) -> GraphRunResponse {
        try await runWithReceipt(input, origin: origin, sessionId: sessionId, budgetKey: budgetKey, depth: depth).response
    }

    package func runWithReceipt(
        _ input: GraphInput,
        origin: RequestOrigin,
        sessionId: String?,
        budgetKey: String? = nil,
        depth: Int = 1
    ) async throws(BasaltError) -> (response: GraphRunResponse, runReceipt: ComposeRunReceipt) {
        guard depth <= ComposeGraphValidator.maxGraphDepth else {
            throw .invalidRequestStructure(details: "compose graph: maximum graph call depth (\(ComposeGraphValidator.maxGraphDepth)) exceeded")
        }
        let validInput = try input.validated()
        let started = ContinuousClock.now
        let deadline = system.spec.budget?.maxSeconds.map { started + .seconds($0) }
        let context = RunContext(
            input: validInput,
            origin: origin,
            sessionId: sessionId,
            budgetKey: budgetKey,
            depth: depth,
            deadline: deadline
        )
        let state = await driveGraph(state: GraphPlan.State(graph: system.spec), context: context)
        let ms = PipelineCore.milliseconds(ContinuousClock.now - started)
        var response = GraphRunResponse(
            graph: system.name,
            outputStep: system.spec.output,
            output: state.outputs[system.spec.output],
            steps: state.receipts,
            ms: ms,
            cancelled: state.cancelledReason != nil
        )
        response.error = state.cancelledReason
        response.pipelineResponse = projectPipelineResponse(input: validInput, state: state, ms: ms)
        let recorded = await chat.telemetry.recordGraphRunAndReturnReceipt(response) ?? ComposeRunReceipt(
            id: "run-0",
            graph: response.graph,
            startedAt: Date().addingTimeInterval(-Double(max(0, response.ms)) / 1000.0),
            ms: response.ms,
            status: response.cancelled ? "cancelled" : (response.steps.contains { $0.status == .failed || $0.status == .timeout } ? "failed" : "ok"),
            steps: response.steps.sorted { $0.index < $1.index }.map(ComposeRunStepReceipt.init)
        )
        return (response, recorded)
    }

    private func driveGraph(state initial: GraphPlan.State, context: RunContext) async -> GraphPlan.State {
        var state = initial
        return await withTaskGroup(of: StepOutcome.self) { group in
            var inFlight = 0
            while !state.isFinished {
                if let deadline = context.deadline, ContinuousClock.now >= deadline {
                    state = GraphPlan.reduce(state, .cancelRun(reason: "budget exceeded: max_seconds"))
                    group.cancelAll()
                    break
                }
                state = await skipDisabledReadySteps(state: state, context: context)
                if state.isFinished { break }
                for index in state.readyStepIndices {
                    let attempt = state.attempts[index]
                    state = GraphPlan.reduce(state, .start(index: index, attempt: attempt))
                    if state.cancelledReason != nil {
                        group.cancelAll()
                        break
                    }
                    let step = state.steps[index]
                    let snapshot = StepSnapshot(
                        index: index,
                        attempt: attempt,
                        outputs: state.outputs,
                        replacements: state.fallbackReplacements,
                        remainingBudget: state.remainingBudget(maxSecondsRemaining: remainingSeconds(deadline: context.deadline))
                    )
                    inFlight += 1
                    group.addTask {
                        let event = await executeWithTimeout(step: step, snapshot: snapshot, context: context)
                        return StepOutcome(index: index, event: event)
                    }
                }
                if state.cancelledReason != nil || inFlight == 0 {
                    if state.cancelledReason != nil { group.cancelAll() }
                    break
                }
                guard let outcome = await group.next() else { break }
                inFlight -= 1
                if Task.isCancelled {
                    state = GraphPlan.reduce(state, .cancelRun(reason: "cancelled"))
                    group.cancelAll()
                    break
                }
                state = GraphPlan.reduce(state, outcome.event)
                if state.cancelledReason != nil {
                    group.cancelAll()
                    break
                }
                if let deadline = context.deadline, ContinuousClock.now >= deadline {
                    state = GraphPlan.reduce(state, .cancelRun(reason: "budget exceeded: max_seconds"))
                    group.cancelAll()
                    break
                }
            }
            while await group.next() != nil {}
            return state
        }
    }
}

private extension GraphRunner {
    func skipDisabledReadySteps(state initial: GraphPlan.State, context: RunContext) async -> GraphPlan.State {
        var state = initial
        var madeProgress = true
        while madeProgress {
            madeProgress = false
            for index in state.readyStepIndices {
                let step = state.steps[index]
                guard let when = step.when else { continue }
                let allowed = await matchesWhen(when, step: step, state: state, input: context.input)
                if !allowed {
                    state = GraphPlan.reduce(state, .skip(index: index, reason: "when condition not met"))
                    madeProgress = true
                    break
                }
            }
        }
        return state
    }

    func matchesWhen(_ when: AnswerRoute.When, step: GraphStepSpec, state: GraphPlan.State, input: GraphInput) async -> Bool {
        let modalities = inputModalities(input)
        let (labels, escalated) = decisionSignals(state: state, input: input)
        var costLeft: Set<String> = []
        for (name, target) in system.targets where await target.unavailable() == nil {
            costLeft.insert(name)
        }
        let situation = AnswerSituation(
            modalities: modalities,
            labels: labels,
            promptTokens: AnswerSituation.estimatedTokens(input.text ?? ""),
            escalated: escalated,
            costLeft: costLeft
        )
        return AnswerRouting.matches(AnswerRoute(when: when, model: step.model ?? ""), situation)
    }

    func inputModalities(_ input: GraphInput) -> Set<AnswerRoute.Modality> {
        var modalities: Set<AnswerRoute.Modality> = input.text == nil ? [] : [.text]
        for attachment in input.attachments {
            switch attachment {
            case .document: modalities.insert(.documents)
            case .audio: modalities.insert(.audio)
            }
        }
        if modalities.isEmpty { modalities.insert(.text) }
        return modalities
    }

    func decisionSignals(state: GraphPlan.State, input: GraphInput) -> (labels: [String: String], escalated: Bool) {
        var labels: [String: String] = [:]
        var escalated = false
        for s in state.steps where s.type == .decide {
            guard let out = state.outputs[s.id] else { continue }
            if let decision = out.decision {
                if decision.escalate { escalated = true }
                for (qID, ans) in decision.answers where ans.abstain != true {
                    if let lbl = answerLabel(ans, question: input.questions[qID]) { labels[qID] = lbl }
                }
            }
            if let ep = out.epistemic {
                labels["epistemic_verdict"] = ep.verdict.rawValue
                if ep.action == .escalate { escalated = true }
            }
        }
        return (labels, escalated)
    }

    func answerLabel(_ ans: SystemOneAnswer, question: SystemOneQuestion?) -> String? {
        if let question, let lbl = PipelineCore.label(of: ans, question) { return lbl }
        if let choice = ans.choice { return choice }
        return ans.noul.map { $0 >= 0.5 ? "true" : "false" }
    }

    func remainingSeconds(deadline: ContinuousClock.Instant?, now: ContinuousClock.Instant = ContinuousClock.now) -> Double? {
        deadline.map {
            let comp = ($0 - now).components
            return Double(comp.seconds) + Double(comp.attoseconds) / 1e18
        }
    }

    func executeWithTimeout(step: GraphStepSpec, snapshot: StepSnapshot, context: RunContext) async -> GraphPlan.Event {
        let started = ContinuousClock.now
        let stepLimit = step.timeoutSeconds
        let budgetRemaining = remainingSeconds(deadline: context.deadline, now: started).map { max(0.001, $0) }
        guard let timeout = [stepLimit, budgetRemaining].compactMap({ $0 }).min() else {
            return await executeStep(step: step, snapshot: snapshot, context: context, started: started)
        }
        let isBudgetTimeout = budgetRemaining != nil && (stepLimit == nil || budgetRemaining! <= stepLimit!)
        let sleep = services.sleep
        return await withTaskGroup(of: GraphPlan.Event?.self) { group in
            group.addTask { await executeStep(step: step, snapshot: snapshot, context: context, started: started) }
            group.addTask {
                do { try await sleep(.seconds(timeout)) } catch { return nil }
                if isBudgetTimeout {
                    return .cancelRun(reason: "budget exceeded: max_seconds")
                }
                let ms = PipelineCore.milliseconds(ContinuousClock.now - started)
                let receipt = GraphStepReceipt(id: step.id, index: snapshot.index, type: step.type, status: .timeout, attempt: snapshot.attempt, error: "timed out after \(timeout)s")
                    .withMetrics(ms: ms)
                return .fail(index: snapshot.index, status: .timeout, error: "timed out after \(timeout)s", receipt: receipt, retryable: true)
            }
            while let next = await group.next() {
                if let event = next { group.cancelAll(); return event }
            }
            let ms = PipelineCore.milliseconds(ContinuousClock.now - started)
            let receipt = GraphStepReceipt(id: step.id, index: snapshot.index, type: step.type, status: .cancelled, attempt: snapshot.attempt, error: "cancelled").withMetrics(ms: ms)
            return .fail(index: snapshot.index, status: .cancelled, error: "cancelled", receipt: receipt, retryable: false)
        }
    }
}

extension TelemetryTracker {
    func recordGraphRunAndReturnReceipt(_ response: GraphRunResponse) -> ComposeRunReceipt? {
        recordGraphRun(response)
        return coreState.runReceipts.last
    }
}
