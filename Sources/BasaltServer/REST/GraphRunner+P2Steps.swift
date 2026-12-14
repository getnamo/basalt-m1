import Foundation
import BasaltCore
import BasaltHarness

extension GraphRunner {
    func runToolStep(
        step: GraphStepSpec,
        outputs: [String: GraphStepOutput],
        replacements: [String: String],
        context: RunContext
    ) async throws(BasaltError) -> StepExecutionResult {
        guard let tool = step.tool else {
            throw .invalidRequestStructure(details: "compose graph: step '\(step.id)' has no tool")
        }
        guard let executor = services.toolExecutor else {
            throw .invalidRequestStructure(details: "compose graph: tool '\(tool)' requires an in-process MCP executor")
        }
        let resolved = step.inputs.mapValues {
            GraphTemplate.resolve($0, input: context.input, outputs: outputs, replacements: replacements)
        }
        let value = try await executor(tool, resolved)
        return StepExecutionResult(
            output: GraphStepOutput(json: value),
            receipt: GraphStepReceipt(id: step.id, index: 0, type: .tool, status: .ok).withMetrics(model: tool)
        )
    }

    func runMemoryStep(
        step: GraphStepSpec,
        outputs: [String: GraphStepOutput],
        replacements: [String: String],
        context: RunContext
    ) async throws(BasaltError) -> StepExecutionResult {
        let resolved = step.inputs.mapValues {
            GraphTemplate.resolve($0, input: context.input, outputs: outputs, replacements: replacements)
        }
        let store = step.store.flatMap(GraphMemoryStore.init(rawValue:))
        switch store {
        case .semanticCache:
            return try await runSemanticCacheStep(step: step, resolved: resolved)
        case .harnessLibrary:
            return try await runHarnessLibraryStep(step: step, resolved: resolved)
        case nil:
            throw .invalidRequestStructure(details: "compose graph: step '\(step.id)' has invalid store")
        }
    }

    private func runSemanticCacheStep(
        step: GraphStepSpec,
        resolved: [String: GraphValue]
    ) async throws(BasaltError) -> StepExecutionResult {
        guard let cache = services.semanticCache else {
            throw .invalidRequestStructure(details: "compose graph: semantic_cache store is not configured")
        }
        let tenant = resolved["tenant_id"]?.stringValue ?? "default"
        let query = resolved["query"]?.asText ?? resolved["key"]?.asText ?? ""
        let operation = step.operation.flatMap(GraphMemoryOperation.init(rawValue:)) ?? .lookup
        if operation == .store {
            let value = resolved["value"]?.asText ?? resolved["response"]?.asText ?? resolved["content"]?.asText ?? ""
            let key = resolved["key"]?.asText ?? query
            try await cache.storeText(key: key, tenantId: tenant, query: query, response: value, now: services.now())
            if (try? await cache.lookupText(tenantId: tenant, query: query, now: services.now())) == nil {
                await cache.storeEntry(key: key, tenantId: tenant, embedding: [1.0], response: value, now: services.now())
            }
            return StepExecutionResult(
                output: GraphStepOutput(text: value),
                receipt: GraphStepReceipt(id: step.id, index: 0, type: .memory, status: .ok).withMetrics(model: GraphMemoryStore.semanticCache.rawValue)
            )
        }
        let text: String
        if let hit = try await cache.lookupText(tenantId: tenant, query: query, now: services.now()) {
            text = hit.response
        } else {
            let key = resolved["key"]?.asText ?? query
            let snapshot = await cache.entriesSnapshot(forTenant: tenant)
            text = snapshot.entries.last(where: { $0.key == key })?.response ?? ""
        }
        return StepExecutionResult(
            output: GraphStepOutput(text: text),
            receipt: GraphStepReceipt(id: step.id, index: 0, type: .memory, status: .ok).withMetrics(model: GraphMemoryStore.semanticCache.rawValue)
        )
    }

    private func runHarnessLibraryStep(
        step: GraphStepSpec,
        resolved: [String: GraphValue]
    ) async throws(BasaltError) -> StepExecutionResult {
        guard let library = services.harnessLibrary else {
            throw .invalidRequestStructure(details: "compose graph: harness_library store is not configured")
        }
        let query = resolved["query"]?.asText
        let domain = resolved["domain"]?.stringValue ?? "compose"
        let operation = step.operation.flatMap(GraphMemoryOperation.init(rawValue:)) ?? .lookup
        if operation == .store {
            let topic = resolved["topic"]?.asText ?? query ?? step.id
            let content = resolved["content"]?.asText ?? resolved["value"]?.asText ?? ""
            let cue = resolved["cue"]?.asText ?? topic
            let confidence = resolved["confidence"]?.stringValue ?? "medium"
            do {
                let entry = try await library.addKnowledge(
                    topic: topic, content: content, domain: domain, cue: cue, confidence: confidence
                )
                return StepExecutionResult(
                    output: GraphStepOutput(text: entry.content),
                    receipt: GraphStepReceipt(id: step.id, index: 0, type: .memory, status: .ok).withMetrics(model: GraphMemoryStore.harnessLibrary.rawValue)
                )
            } catch {
                throw .invalidRequestStructure(details: "harness_library store failed: \(error.localizedDescription)")
            }
        }
        do {
            let includeStaged = if case .bool(let flag) = resolved["include_staged"] { flag } else { true }
            let entries = try await library.query(query, domain: resolved["domain"]?.stringValue, includeStaged: includeStaged)
            let formatted = entries.map { "[\($0.domain)/\($0.slug)] \($0.topic): \($0.content)" }.joined(separator: "\n")
            return StepExecutionResult(
                output: GraphStepOutput(text: formatted),
                receipt: GraphStepReceipt(id: step.id, index: 0, type: .memory, status: .ok).withMetrics(model: GraphMemoryStore.harnessLibrary.rawValue)
            )
        } catch {
            throw .invalidRequestStructure(details: "harness_library query failed: \(error.localizedDescription)")
        }
    }
}

extension GraphRunner {
    func runApproveStep(
        step: GraphStepSpec,
        outputs: [String: GraphStepOutput],
        replacements: [String: String],
        context: RunContext
    ) async throws(BasaltError) -> StepExecutionResult {
        guard let approvals = services.hitlApprovals else {
            throw .invalidRequestStructure(details: "compose graph: approve step '\(step.id)' requires HITLApprovalActor")
        }
        let resolved = step.inputs.mapValues {
            GraphTemplate.resolve($0, input: context.input, outputs: outputs, replacements: replacements)
        }
        let summary = resolved["prompt"]?.asText ?? resolved["reason"]?.asText ?? "compose step \(step.id)"
        let requestId = UUID().uuidString
        _ = try await approvals.enqueue(
            id: requestId,
            toolName: "compose_step:\(step.id)",
            argumentsSummary: String(summary.prefix(256)),
            now: services.now()
        )
        let decision = await approvals.awaitDecision(id: requestId)
        guard decision.approved else {
            throw .invalidRequestStructure(details: "approval denied: \(decision.reason)")
        }
        return StepExecutionResult(
            output: GraphStepOutput(text: "approved", approval: decision),
            receipt: GraphStepReceipt(id: step.id, index: 0, type: .approve, status: .ok).withMetrics(model: decision.reviewer)
        )
    }

    func runSubgraphStep(
        step: GraphStepSpec,
        snapshot: StepSnapshot,
        context: RunContext
    ) async throws(BasaltError) -> StepExecutionResult {
        guard let targetName = step.graph, let targetSpec = system.allGraphs[targetName] else {
            throw .invalidRequestStructure(details: "compose graph: unknown target graph '\(step.graph ?? "")'")
        }
        let resolved = step.inputs.mapValues {
            GraphTemplate.resolve($0, input: context.input, outputs: snapshot.outputs, replacements: snapshot.replacements)
        }
        let childInput = GraphInput(
            attachments: context.input.attachments,
            text: resolved["text"]?.asText ?? resolved["prompt"]?.asText ?? context.input.text,
            questions: context.input.questions,
            task: resolved["task"]?.asText ?? context.input.task,
            pages: resolved["pages"]?.asText ?? context.input.pages,
            seed: context.input.seed
        )
        var childSystem = system
        childSystem.name = targetName
        childSystem.spec = targetSpec
        childSystem.spec.budget = mergedBudget(parent: snapshot.remainingBudget, child: targetSpec.budget)
        let runner = GraphRunner(chat: chat, system: childSystem, services: services)
        let response = try await runner.run(
            childInput,
            origin: context.origin,
            sessionId: context.sessionId,
            budgetKey: context.budgetKey,
            depth: context.depth + 1
        )
        if response.cancelled {
            throw .inferenceError(response.error ?? "subgraph '\(targetName)' cancelled")
        }
        if let outReceipt = response.steps.first(where: { $0.id == targetSpec.output }), outReceipt.status != .ok {
            throw .inferenceError(outReceipt.error ?? "subgraph '\(targetName)' output step \(outReceipt.status.rawValue)")
        }
        let tokens = response.steps.reduce(0) { $0 + $1.tokens }
        let modelCalls = response.steps.reduce(0) { $0 + $1.modelCalls }
        let costValues = response.steps.compactMap(\.cost)
        var receipt = GraphStepReceipt(id: step.id, index: 0, type: .graph, status: .ok).withMetrics(
            model: targetName,
            tokens: tokens,
            cost: costValues.isEmpty ? nil : costValues.reduce(0, +),
            modelCalls: modelCalls
        )
        receipt.nestedSteps = response.steps
        return StepExecutionResult(output: response.output ?? GraphStepOutput(), receipt: receipt)
    }

    private func mergedBudget(parent: GraphBudgetSpec?, child: GraphBudgetSpec?) -> GraphBudgetSpec? {
        let calls = [parent?.maxModelCalls, child?.maxModelCalls].compactMap { $0 }.min()
        let tokens = [parent?.maxTokens, child?.maxTokens].compactMap { $0 }.min()
        let seconds = [parent?.maxSeconds, child?.maxSeconds].compactMap { $0 }.min()
        let usd = [parent?.usdMax, child?.usdMax].compactMap { $0 }.min()
        if calls == nil && tokens == nil && seconds == nil && usd == nil {
            return nil
        }
        return GraphBudgetSpec(maxModelCalls: calls, maxTokens: tokens, maxSeconds: seconds, usdMax: usd)
    }

    func projectPipelineResponse(input: GraphInput, state: GraphPlan.State, ms: Int) -> PipelineResponse? {
        guard !input.questions.isEmpty || input.task != nil else { return nil }
        let perceived = latestPerceived(outputs: state.outputs) ?? PipelinePerceived()
        let (_, epistemic) = latestDecision(outputs: state.outputs)
        let answerOut = state.outputs[system.spec.output]
        guard let answers = answerOut?.answers else { return nil }
        let stages = state.receipts.flatMap { $0.stageReceipts ?? [] }
        let repliesCount = state.receipts.filter { $0.type == .model }.reduce(0) { $0 + $1.modelCalls }
        var receipt = PipelineReceipt(
            stages: stages,
            answeredBy: answers.mapValues(\.answeredBy),
            escalated: answers.values.contains { $0.answeredBy == .answer } || (epistemic?.action == .escalate),
            system2Calls: repliesCount,
            ms: ms,
            swapMs: nil
        )
        receipt.epistemic = epistemic
        return PipelineResponse(perceived: perceived, answers: answers, system2: answerOut?.system2, receipt: receipt)
    }
}
