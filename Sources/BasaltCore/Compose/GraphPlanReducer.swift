import Foundation

public enum GraphTemplate {
    public static func resolve(_ value: GraphValue, input: GraphInput, outputs: [String: GraphStepOutput], replacements: [String: String] = [:]) -> GraphValue {
        switch value {
        case .string(let text):
            return .string(resolveString(text, input: input, outputs: outputs, replacements: replacements))
        case .array(let items):
            return .array(items.map { resolve($0, input: input, outputs: outputs, replacements: replacements) })
        case .object(let map):
            return .object(map.mapValues { resolve($0, input: input, outputs: outputs, replacements: replacements) })
        case .null, .bool, .int, .double:
            return value
        }
    }

    public static func resolveString(
        _ text: String,
        input: GraphInput,
        outputs: [String: GraphStepOutput],
        replacements: [String: String] = [:]
    ) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("$input.") {
            return inputString(String(trimmed.dropFirst("$input.".count)), input: input)
        }
        return text.replacing(ComposeGraphValidator.templatePattern) { match in
            let expr = match.1.trimmingCharacters(in: .whitespacesAndNewlines)
            if expr.hasPrefix("$input.") {
                return inputString(String(expr.dropFirst("$input.".count)), input: input)
            }
            return resolveExpression(expr, outputs: outputs, replacements: replacements)
        }
    }

    private static func inputString(_ field: String, input: GraphInput) -> String {
        switch field {
        case "text", "state": input.text ?? ""
        case "task": input.task ?? ""
        case "pages": input.pages ?? ""
        case "attachments": input.attachments.isEmpty ? "" : "\(input.attachments.count) attachment(s)"
        case "questions": input.questions.keys.sorted().joined(separator: ", ")
        default: ""
        }
    }

    private static func resolveExpression(
        _ expr: String,
        outputs: [String: GraphStepOutput],
        replacements: [String: String]
    ) -> String {
        let parts = expr.split(separator: ".", maxSplits: 1).map(String.init)
        guard let base = parts.first else { return "" }
        let effectiveID = outputs[base] != nil ? base : (replacements[base] ?? base)
        guard let output = outputs[effectiveID] else { return "" }
        if parts.count == 2 {
            return output.resolvePath(parts[1]) ?? ""
        }
        return output.stringValue
    }
}

public enum GraphPlan {
    public enum StepPhase: Sendable, Equatable {
        case pending
        case running(attempt: Int)
        case finished(GraphStepReceipt)

        public var isFinished: Bool {
            if case .finished = self { return true }
            return false
        }

        public var receipt: GraphStepReceipt? {
            if case .finished(let r) = self { return r }
            return nil
        }
    }

    public struct State: Sendable, Equatable {
        public let steps: [GraphStepSpec]
        public let budget: GraphBudgetSpec?
        public let outputStep: String
        public let indexByID: [String: Int]
        public let fallbackSources: [Int: Set<Int>]
        public private(set) var phases: [StepPhase]
        public private(set) var attempts: [Int]
        public private(set) var outputs: [String: GraphStepOutput] = [:]
        public private(set) var fallbackReplacements: [String: String] = [:]
        public private(set) var activatedFallbacks: Set<Int> = []
        public private(set) var activatedFrom: [Int: Set<Int>] = [:]
        public private(set) var failedFallbacks: Set<Int> = []
        public private(set) var modelCallsUsed = 0
        public private(set) var tokensUsed = 0
        public private(set) var usdSpent = 0.0
        public private(set) var cancelledReason: String?

        public init(graph: ComposeGraphSpec) {
            self.steps = graph.steps
            self.budget = graph.budget
            self.outputStep = graph.output
            var indexMap: [String: Int] = [:]
            for (idx, step) in graph.steps.enumerated() { indexMap[step.id] = idx }
            self.indexByID = indexMap
            var sources: [Int: Set<Int>] = [:]
            for (idx, step) in graph.steps.enumerated() {
                if let fb = step.onError.fallbackStep, let fbIdx = indexMap[fb] {
                    sources[fbIdx, default: []].insert(idx)
                }
            }
            self.fallbackSources = sources
            self.phases = Array(repeating: .pending, count: graph.steps.count)
            self.attempts = Array(repeating: 1, count: graph.steps.count)
        }

        public var isFinished: Bool {
            phases.allSatisfy(\.isFinished)
        }

        public var receipts: [GraphStepReceipt] {
            phases.compactMap(\.receipt)
        }

        public var inFlightModelCalls: Int {
            zip(steps, phases).count { step, phase in
                if case .running = phase, step.type == .model || step.type == .decide {
                    return true
                }
                return false
            }
        }

        public func remainingBudget(maxSecondsRemaining: Double? = nil) -> GraphBudgetSpec? {
            let calls = budget?.maxModelCalls.map { max(0, $0 - modelCallsUsed - inFlightModelCalls) }
            let tokens = budget?.maxTokens.map { max(0, $0 - tokensUsed) }
            let usd = budget?.usdMax.map { max(0.0, $0 - usdSpent) }
            let seconds = maxSecondsRemaining.map { max(0.0, $0) }
            if calls == nil && tokens == nil && usd == nil && seconds == nil {
                return nil
            }
            return GraphBudgetSpec(maxModelCalls: calls, maxTokens: tokens, maxSeconds: seconds, usdMax: usd)
        }

        public var readyStepIndices: [Int] {
            guard cancelledReason == nil else { return [] }
            var ready: [Int] = []
            for index in steps.indices {
                guard case .pending = phases[index] else { continue }
                if let srcs = fallbackSources[index], !srcs.isEmpty, !activatedFallbacks.contains(index) {
                    continue
                }
                if needsSatisfied(steps[index].needs) {
                    ready.append(index)
                }
            }
            return ready
        }

        private func needsSatisfied(_ needs: [String]) -> Bool {
            for dep in needs {
                guard let depIdx = indexByID[dep], let receipt = phases[depIdx].receipt else { return false }
                if receipt.status == .ok || fallbackReplacements[dep] != nil { continue }
                return false
            }
            return true
        }
    }

    public enum Event: Sendable, Equatable {
        case start(index: Int, attempt: Int)
        case succeed(index: Int, output: GraphStepOutput, receipt: GraphStepReceipt)
        case fail(index: Int, status: GraphStepStatus, error: String, receipt: GraphStepReceipt, retryable: Bool)
        case skip(index: Int, reason: String)
        case cancelRun(reason: String)
    }

    public static func levels(for steps: [GraphStepSpec]) -> [[Int]] {
        var indexByID: [String: Int] = [:]
        for (idx, step) in steps.enumerated() { indexByID[step.id] = idx }
        var depth = Array(repeating: 0, count: steps.count)
        for (idx, step) in steps.enumerated() {
            let maxDep = step.needs.compactMap { indexByID[$0] }.filter { $0 < idx }.map { depth[$0] }.max() ?? -1
            depth[idx] = maxDep + 1
        }
        let maxLevel = depth.max() ?? -1
        guard maxLevel >= 0 else { return [] }
        return (0 ... maxLevel).map { level in
            steps.indices.filter { depth[$0] == level }
        }
    }

    public static func reduce(_ state: State, _ event: Event) -> State {
        var next = state
        switch event {
        case .start(let index, let attempt):
            reduceStart(&next, index: index, attempt: attempt)
        case .skip(let index, let reason):
            reduceSkip(&next, index: index, reason: reason)
        case .succeed(let index, let output, let receipt):
            reduceSucceed(&next, index: index, output: output, receipt: receipt)
        case .fail(let index, let status, let error, let receipt, let retryable):
            reduceFail(&next, index: index, status: status, error: error, receipt: receipt, retryable: retryable)
        case .cancelRun(let reason):
            next.cancelPending(reason: reason)
        }
        return next
    }
}

private extension GraphPlan {
    static func reduceStart(_ next: inout State, index: Int, attempt: Int) {
        guard next.steps.indices.contains(index),
              case .pending = next.phases[index],
              next.cancelledReason == nil
        else { return }
        let type = next.steps[index].type
        if (type == .model || type == .decide),
           let maxCalls = next.budget?.maxModelCalls,
           next.modelCallsUsed + next.inFlightModelCalls >= maxCalls
        {
            next.cancelPending(reason: "budget exceeded: max_model_calls")
            return
        }
        next.setPhase(index, .running(attempt: attempt))
    }

    static func reduceSkip(_ next: inout State, index: Int, reason: String) {
        guard next.steps.indices.contains(index), case .pending = next.phases[index] else { return }
        let step = next.steps[index]
        let receipt = GraphStepReceipt(
            id: step.id,
            index: index,
            type: step.type,
            status: .skipped,
            attempt: next.attempts[index],
            error: reason
        )
        next.setPhase(index, .finished(receipt))
        next.propagate()
    }

    static func reduceSucceed(_ next: inout State, index: Int, output: GraphStepOutput, receipt: GraphStepReceipt) {
        guard next.steps.indices.contains(index) else { return }
        var finalReceipt = receipt
        finalReceipt.status = .ok
        finalReceipt.attempt = next.attempts[index]
        finalReceipt.error = nil
        next.setPhase(index, .finished(finalReceipt))
        next.recordSuccess(index: index, output: output, receipt: finalReceipt)
        if let breach = next.budgetBreach() {
            next.cancelPending(reason: breach)
        } else {
            next.propagate()
        }
    }

    static func reduceFail(
        _ next: inout State,
        index: Int,
        status: GraphStepStatus,
        error: String,
        receipt: GraphStepReceipt,
        retryable: Bool
    ) {
        guard next.steps.indices.contains(index) else { return }
        let step = next.steps[index]
        let attempt = next.attempts[index]
        next.recordUsage(receipt)
        if let breach = next.budgetBreach() {
            var failed = receipt
            (failed.status, failed.attempt, failed.error) = (status, attempt, error)
            next.setPhase(index, .finished(failed))
            next.cancelPending(reason: breach)
            return
        }
        let maxRetries = step.retry?.max ?? 0
        if retryable, attempt <= maxRetries {
            next.retryStep(index: index, nextAttempt: attempt + 1)
            return
        }
        var terminal = receipt
        terminal.status = step.onError == .skip ? .skipped : status
        terminal.attempt = attempt
        terminal.error = error
        next.setPhase(index, .finished(terminal))
        next.recordFailure(index: index, step: step)
        next.propagate()
    }
}

private extension GraphPlan.State {
    mutating func setPhase(_ index: Int, _ phase: GraphPlan.StepPhase) {
        phases[index] = phase
    }

    mutating func recordUsage(_ receipt: GraphStepReceipt) {
        modelCallsUsed += receipt.modelCalls
        tokensUsed += receipt.tokens
        usdSpent += receipt.cost ?? 0
    }

    mutating func recordSuccess(index: Int, output: GraphStepOutput, receipt: GraphStepReceipt) {
        let step = steps[index]
        outputs[step.id] = output
        propagateReplacement(from: index, targetID: step.id)
        recordUsage(receipt)
    }

    mutating func retryStep(index: Int, nextAttempt: Int) {
        attempts[index] = nextAttempt
        phases[index] = .pending
    }

    mutating func recordFailure(index: Int, step: GraphStepSpec) {
        activateFallback(for: index)
        if let srcs = fallbackSources[index], !srcs.isEmpty {
            failedFallbacks.insert(index)
        }
    }

    mutating func activateFallback(for srcIdx: Int) {
        guard let fb = steps[srcIdx].onError.fallbackStep, let fbIdx = indexByID[fb] else { return }
        activatedFallbacks.insert(fbIdx)
        activatedFrom[fbIdx, default: []].insert(srcIdx)
        if let targetID = resolvedTargetID(for: fbIdx) {
            fallbackReplacements[steps[srcIdx].id] = targetID
            propagateReplacement(from: srcIdx, targetID: targetID)
        }
    }

    private func resolvedTargetID(for idx: Int) -> String? {
        if phases[idx].receipt?.status == .ok {
            return steps[idx].id
        }
        return fallbackReplacements[steps[idx].id]
    }

    mutating func propagateReplacement(from index: Int, targetID: String) {
        var queue = Array(activatedFrom[index] ?? [])
        var visited: Set<Int> = [index]
        var cursor = 0
        while cursor < queue.count {
            let srcIdx = queue[cursor]
            cursor += 1
            guard visited.insert(srcIdx).inserted else { continue }
            fallbackReplacements[steps[srcIdx].id] = targetID
            if let parents = activatedFrom[srcIdx] {
                queue.append(contentsOf: parents)
            }
        }
    }

    func budgetBreach() -> String? {
        if let maxCalls = budget?.maxModelCalls, modelCallsUsed > maxCalls {
            return "budget exceeded: max_model_calls"
        }
        if let maxTokens = budget?.maxTokens, tokensUsed > maxTokens {
            return "budget exceeded: max_tokens"
        }
        if let usdMax = budget?.usdMax, usdSpent > usdMax {
            return "budget exceeded: usd_max"
        }
        return nil
    }

    mutating func cancelPending(reason: String) {
        cancelledReason = cancelledReason ?? reason
        for idx in steps.indices {
            guard !phases[idx].isFinished else { continue }
            let step = steps[idx]
            let receipt = GraphStepReceipt(
                id: step.id,
                index: idx,
                type: step.type,
                status: .cancelled,
                attempt: attempts[idx],
                error: reason
            )
            phases[idx] = .finished(receipt)
        }
    }
}

private extension GraphPlan.State {
    mutating func propagate() {
        var changed = true
        while changed {
            changed = propagateStep()
        }
    }

    mutating func propagateStep() -> Bool {
        var changed = false
        for idx in steps.indices {
            if let srcs = fallbackSources[idx], !srcs.isEmpty, let r = phases[idx].receipt, r.status != .ok {
                if failedFallbacks.insert(idx).inserted { changed = true }
            }
            guard case .pending = phases[idx] else { continue }
            if let srcs = fallbackSources[idx], !srcs.isEmpty, !activatedFallbacks.contains(idx),
               srcs.allSatisfy({ phases[$0].isFinished })
            {
                let step = steps[idx]
                phases[idx] = .finished(GraphStepReceipt(id: step.id, index: idx, type: step.type, status: .skipped, attempt: attempts[idx], error: "fallback not needed"))
                changed = true
                continue
            }
            if let failedDep = failedDependency(for: steps[idx]) {
                let step = steps[idx]
                phases[idx] = .finished(GraphStepReceipt(id: step.id, index: idx, type: step.type, status: .skipped, attempt: attempts[idx], error: failedDep))
                activateFallback(for: idx)
                if let srcs = fallbackSources[idx], !srcs.isEmpty {
                    failedFallbacks.insert(idx)
                }
                changed = true
            }
        }
        return changed
    }

    func failedDependency(for step: GraphStepSpec) -> String? {
        for dep in step.needs {
            guard let depIdx = indexByID[dep], let receipt = phases[depIdx].receipt else { continue }
            if receipt.status == .ok || fallbackReplacements[dep] != nil { continue }
            if hasActiveFallbackChain(for: depIdx) { continue }
            return "dependency '\(dep)' \(receipt.status.rawValue)"
        }
        return nil
    }

    private func hasActiveFallbackChain(for stepIdx: Int) -> Bool {
        var current = stepIdx
        var visited: Set<Int> = [stepIdx]
        while let fb = steps[current].onError.fallbackStep,
              let fbIdx = indexByID[fb],
              visited.insert(fbIdx).inserted,
              activatedFallbacks.contains(fbIdx)
        {
            if let receipt = phases[fbIdx].receipt {
                if receipt.status == .ok || fallbackReplacements[fb] != nil { return true }
                current = fbIdx
                continue
            }
            if !failedFallbacks.contains(fbIdx) {
                return true
            }
            current = fbIdx
        }
        return false
    }
}
