import BasaltCore
import Foundation

struct GEPAProposalContext {
    let base: HarnessTree
    let report: HarnessValidationReport
    let siblings: [HarnessTree]
    let spec: HarnessSurfaceSpec
    let maxTokens: Int
    let temperature: Double
}

struct GEPACandidateEval {
    let scores: [String: Double]
    let traces: [GEPAInstanceTrace]
    let totalTokens: Int
}

struct GEPAProposeAdmitMeta {
    let id: String
    let parentIDs: [String]
    let operation: String
    let generation: Int
}

enum GEPAProposalSupport {
    static func proposeAndAdmit(
        orchestrator: any ModelOrchestrating,
        prompt: String,
        fallbackSources: [[String: String]],
        ctx: GEPAProposalContext
    ) async throws -> HarnessProposal.Admitted? {
        var req = GenerationRequest(prompt: prompt, maxTokens: ctx.maxTokens, temperature: ctx.temperature)
        req.enableThinking = false
        req.assistantPrefix = HarnessProposal.replyPrefix
        let response = try await orchestrator.generate(
            request: req.withOrigin(RequestOrigin(source: "harness", endpoint: "gepa_propose", stream: false))
        )
        let modelParsed: [String: String]? = response.finishReason == .length
            ? nil
            : (HarnessProposal.parse(response.generatedText)
                ?? HarnessProposal.parse(HarnessProposal.replyPrefix + response.generatedText))
        let parsed = modelParsed ?? HarnessSearch.union(fallbackSources)
        guard let delta = parsed else { return nil }
        do {
            let admitted = try HarnessProposal.admit(
                delta, base: ctx.base, baseReport: ctx.report, siblings: ctx.siblings, spec: ctx.spec
            ).get()
            try HarnessLeakGuard.assertClean(harness: admitted.tree)
            return admitted
        } catch {
            return nil
        }
    }

    static func deltaBetween(base: HarnessTree, candidate: HarnessTree) -> [String: String] {
        var delta: [String: String] = [:]
        for (path, content) in candidate.files where base.files[path] != content {
            delta[path] = content
        }
        return delta
    }

    static func reflectionPrompt(
        parentTree: HarnessTree,
        anchorTask: GEPATask,
        traces: [GEPAInstanceTrace],
        spec: HarnessSurfaceSpec,
        axis: HarnessProposal.Axis,
        libraryIndex: String
    ) -> String {
        let basePrompt = HarnessProposal.prompt(
            axis: axis,
            task: anchorTask.asHarnessTask(),
            harness: HarnessProposal.view(parentTree, spec: spec),
            spec: spec,
            libraryIndex: libraryIndex
        )
        let lines = traces.map { t in
            "- task=\(t.taskId) score=\(String(format: "%.2f", t.score)) conforms=\(t.conforms) notes=\(GEPAParetoScorer.sanitizeFailureTrace(t.errorSummary))"
        }
        return basePrompt + "\n\n<failure_trace>\n\(HarnessText.inert(lines.joined(separator: "\n")))\n</failure_trace>"
    }

    static func drawMinibatch(from pool: [GEPATask], count: Int, using rng: inout SplitMix64) -> [GEPATask] {
        guard !pool.isEmpty else { return [] }
        let target = min(count, pool.count)
        var picked: [GEPATask] = []
        var seen: Set<Int> = []
        var attempts = 0
        while picked.count < target && attempts < pool.count * 4 {
            attempts += 1
            let idx = Int(rng.next() % UInt64(pool.count))
            if seen.insert(idx).inserted { picked.append(pool[idx]) }
        }
        return picked.isEmpty ? Array(pool.prefix(target)) : picked
    }

    static func discardCandidate(_ candidateId: String, state: inout GEPAMutableRunState) {
        state.bestDeliverables.removeValue(forKey: candidateId)
        state.cachedEvals.removeValue(forKey: candidateId)
    }

    static func commitAdmitted(
        meta: GEPAProposeAdmitMeta,
        admitted: HarnessProposal.Admitted,
        base: HarnessTree,
        paretoEval: GEPACandidateEval,
        failures: [GEPAInstanceTrace],
        state: inout GEPAMutableRunState
    ) {
        let record = admitRecord(
            meta: meta, tree: admitted.tree, base: base, evalResult: paretoEval, failures: failures
        )
        state.pool.admit(record)
        state.nextGeneration += 1
        state.siblings.append(admitted.tree)
        state.warnings += admitted.warnings
    }

    static func meanScore(of scores: [String: Double]) -> Double {
        guard !scores.isEmpty else { return 0 }
        return scores.values.reduce(0, +) / Double(scores.count)
    }

    static func admitRecord(
        meta: GEPAProposeAdmitMeta,
        tree: HarnessTree,
        base: HarnessTree,
        evalResult: GEPACandidateEval,
        failures: [GEPAInstanceTrace]
    ) -> GEPACandidateRecord {
        GEPACandidateRecord(
            id: meta.id,
            parentIDs: meta.parentIDs,
            sourceOperation: meta.operation,
            delta: deltaBetween(base: base, candidate: tree),
            metrics: GEPAEvalMetrics(
                scoresByTask: evalResult.scores,
                totalTokens: evalResult.totalTokens,
                failures: failures.filter { $0.score < 0.99 }
            ),
            generation: meta.generation
        )
    }

    static func loadLibraryIndex(library: HarnessExperienceLibrary?, domain: String, warnings: inout [String]) async -> String {
        guard let library else { return "" }
        do {
            return try await library.index(domain: domain)
        } catch {
            warnings.append("library read skipped: \(error)")
            return ""
        }
    }

    static func buildFinalResult(
        tasks: [GEPATask],
        paretoTasks: [GEPATask],
        base: HarnessTree,
        spec: HarnessSurfaceSpec,
        library: HarnessExperienceLibrary?,
        state: inout GEPAMutableRunState
    ) async -> GEPAOptimizationResult {
        let frontier = state.pool.frontierCandidates()
        let best = frontier.first ?? GEPACandidateRecord(
            id: "c0", parentIDs: [], sourceOperation: "seed", delta: [:], metrics: GEPAEvalMetrics(scoresByTask: [:], totalTokens: 0)
        )
        let chosenTree = base.applying(delta: best.delta)
        let rows = buildBetterTogetherRows(
            tasks: tasks, best: best, deliverables: state.bestDeliverables[best.id] ?? [:], chosenTree: chosenTree, spec: spec
        )
        var librarySlug: String?
        if let library, !best.delta.isEmpty {
            let domain = paretoTasks.first?.domain ?? "general"
            let lesson = "GEPA frontier winner \(best.id) achieved mean Pareto score \(String(format: "%.3f", best.meanScore)) across \(paretoTasks.count) tasks."
            librarySlug = try? await library.addKnowledge(HarnessKnowledgeDraft(
                topic: best.id, content: lesson, domain: domain, cue: paretoTasks.first?.prompt ?? domain,
                confidence: best.meanScore >= 0.8 ? "high" : "medium", attributions: [], delta: best.delta
            )).slug
        }
        return GEPAOptimizationResult(
            bestCandidateId: best.id, meanParetoScore: best.meanScore, chosenDelta: best.delta, chosenTree: chosenTree,
            frontier: frontier, bestScoreByTask: state.pool.bestScoreByTask, rolloutsUsed: state.rolloutsUsed,
            mutationsProposed: state.mutationsProposed, minibatchAccepted: state.minibatchAccepted,
            mergesAttempted: state.mergesAttempted, mergesAccepted: state.mergesAccepted,
            betterTogetherRows: rows, librarySlug: librarySlug, warnings: state.warnings
        )
    }

    private static func buildBetterTogetherRows(
        tasks: [GEPATask],
        best: GEPACandidateRecord,
        deliverables: [String: String],
        chosenTree: HarnessTree,
        spec: HarnessSurfaceSpec
    ) -> [GEPABetterTogetherRow] {
        let harnessHeader = HarnessOptimizer.warmupPrompt(base: chosenTree, spec: spec)
        var rows: [GEPABetterTogetherRow] = []
        for task in tasks where !task.prompt.isEmpty {
            let score = best.scoresByTask[task.id] ?? 0
            if let answer = deliverables[task.id], !answer.isEmpty, score >= 0.5 {
                rows.append(GEPABetterTogetherRow(
                    taskId: task.id,
                    score: score,
                    messages: [
                        ["role": "system", "content": harnessHeader],
                        ["role": "user", "content": task.prompt],
                        ["role": "assistant", "content": answer],
                    ]
                ))
            }
        }
        return rows
    }
}

extension GEPAOptimizer {
    func evaluateSplit(
        tasks: [GEPATask],
        tree: HarnessTree,
        base: HarnessTree,
        candidateId: String,
        split: GEPATaskSplit,
        state: inout GEPAMutableRunState
    ) async throws -> GEPACandidateEval {
        var scores: [String: Double] = [:]
        var traces: [GEPAInstanceTrace] = []
        var totalTokens = 0
        var deliverables = state.bestDeliverables[candidateId] ?? [:]
        var cached = state.cachedEvals[candidateId] ?? [:]
        for task in tasks {
            if let hit = cached[task.id], deliverables[task.id] != nil {
                scores[task.id] = hit.score
                traces.append(hit.trace)
                continue
            }
            if state.rolloutsUsed >= config.maxRollouts { break }
            state.rolloutsUsed += 1
            let prompt = HarnessOptimizer.rolloutPrompt(task: task.asHarnessTask(), tree: tree, base: base, spec: spec)
            var request = GenerationRequest(prompt: prompt, maxTokens: config.maxExecutionTokens, temperature: 0.2)
            request.enableThinking = false
            request.cacheKey = "gepa:\(task.id)"
            let response = try await orchestrator.generate(
                request: request.withOrigin(RequestOrigin(source: "harness", endpoint: "gepa", stream: false))
            )
            let scored = GEPAParetoScorer.scoreResponse(
                response, task: task, split: split, candidateId: candidateId, maxExecutionTokens: config.maxExecutionTokens
            )
            scores[task.id] = scored.trace.score
            traces.append(scored.trace)
            totalTokens += response.completionTokens
            deliverables[task.id] = scored.deliverable
            cached[task.id] = (scored.trace.score, scored.trace)
        }
        state.bestDeliverables[candidateId] = deliverables
        state.cachedEvals[candidateId] = cached
        return GEPACandidateEval(scores: scores, traces: traces, totalTokens: totalTokens)
    }

    private func runCompleteParetoEval(
        paretoTasks: [GEPATask],
        tree: HarnessTree,
        base: HarnessTree,
        childId: String,
        state: inout GEPAMutableRunState
    ) async throws -> GEPACandidateEval? {
        guard state.rolloutsUsed + paretoTasks.count <= config.maxRollouts else {
            GEPAProposalSupport.discardCandidate(childId, state: &state)
            return nil
        }
        let paretoEval = try await evaluateSplit(
            tasks: paretoTasks, tree: tree, base: base, candidateId: childId, split: .pareto, state: &state
        )
        guard paretoEval.scores.count == paretoTasks.count else {
            GEPAProposalSupport.discardCandidate(childId, state: &state)
            return nil
        }
        return paretoEval
    }
}

extension GEPAOptimizer {
    func attemptMutationStep(
        partitioned: (train: [GEPATask], pareto: [GEPATask]),
        base: HarnessTree,
        baseReport: HarnessValidationReport,
        libraryIndex: String,
        state: inout GEPAMutableRunState
    ) async throws -> Bool {
        guard state.rolloutsUsed + 2 <= config.maxRollouts,
              let parent = state.pool.sampleParent(using: &state.rng) else { return false }
        let parentTree = base.applying(delta: parent.delta)
        let minibatch = GEPAProposalSupport.drawMinibatch(from: partitioned.train, count: config.minibatchSize, using: &state.rng)
        let parentMini = try await evaluateSplit(
            tasks: minibatch, tree: parentTree, base: base, candidateId: parent.id, split: .train, state: &state
        )
        guard state.rolloutsUsed < config.maxRollouts else { return false }
        let parentMiniMean = GEPAProposalSupport.meanScore(of: parentMini.scores)
        let anchorTask = minibatch.first { (parentMini.scores[$0.id] ?? 0) < 0.99 } ?? minibatch[0]
        let axis: HarnessProposal.Axis = state.mutationsProposed.isMultiple(of: 2) ? .domain : .invariant
        state.mutationsProposed += 1
        let sortedTraces = Array(parentMini.traces.sorted { $0.score < $1.score }.prefix(config.minibatchSize))
        let prompt = GEPAProposalSupport.reflectionPrompt(
            parentTree: parentTree, anchorTask: anchorTask, traces: sortedTraces,
            spec: spec, axis: axis, libraryIndex: libraryIndex
        )
        let ctx = GEPAProposalContext(
            base: base, report: baseReport, siblings: state.siblings, spec: spec, maxTokens: config.maxProposerTokens, temperature: 0.7
        )
        guard let admitted = try await GEPAProposalSupport.proposeAndAdmit(
            orchestrator: orchestrator, prompt: prompt, fallbackSources: [], ctx: ctx
        ), state.seenCandidateFiles.insert(admitted.tree.files).inserted else {
            state.consecutiveRejectedProposals += 1
            return true
        }
        state.consecutiveRejectedProposals = 0
        let childId = "c\(state.nextGeneration)"
        let childMini = try await evaluateSplit(
            tasks: minibatch, tree: admitted.tree, base: base, candidateId: childId, split: .train, state: &state
        )
        guard !childMini.scores.isEmpty,
              GEPAProposalSupport.meanScore(of: childMini.scores) >= parentMiniMean + config.scoreGainEpsilon else {
            let hadScores = !childMini.scores.isEmpty
            GEPAProposalSupport.discardCandidate(childId, state: &state)
            return hadScores
        }
        state.minibatchAccepted += 1
        guard let paretoEval = try await runCompleteParetoEval(
            paretoTasks: partitioned.pareto, tree: admitted.tree, base: base, childId: childId, state: &state
        ) else {
            return false
        }
        let meta = GEPAProposeAdmitMeta(id: childId, parentIDs: [parent.id], operation: "mutate", generation: state.nextGeneration)
        GEPAProposalSupport.commitAdmitted(
            meta: meta, admitted: admitted, base: base, paretoEval: paretoEval, failures: childMini.traces, state: &state
        )
        return true
    }

    func attemptMergeStep(
        partitioned: (train: [GEPATask], pareto: [GEPATask]),
        base: HarnessTree,
        baseReport: HarnessValidationReport,
        libraryIndex: String,
        state: inout GEPAMutableRunState
    ) async throws -> Bool {
        guard state.rolloutsUsed + config.minibatchSize + partitioned.pareto.count <= config.maxRollouts,
              let pair = state.pool.selectMergePair(using: &state.rng) else { return false }
        state.mergesAttempted += 1
        let sources = [pair.0.delta, pair.1.delta]
        let prompt = HarnessProposal.prompt(
            axis: .compose, task: partitioned.train[0].asHarnessTask(),
            harness: HarnessProposal.view(base, spec: spec), spec: spec, libraryIndex: libraryIndex, sources: sources
        )
        let ctx = GEPAProposalContext(
            base: base, report: baseReport, siblings: state.siblings, spec: spec, maxTokens: config.maxProposerTokens, temperature: 0.4
        )
        guard let admitted = try await GEPAProposalSupport.proposeAndAdmit(
            orchestrator: orchestrator, prompt: prompt, fallbackSources: sources, ctx: ctx
        ) else { return false }
        guard state.seenCandidateFiles.insert(admitted.tree.files).inserted else { return false }
        let minibatch = GEPAProposalSupport.drawMinibatch(from: partitioned.train, count: config.minibatchSize, using: &state.rng)
        let childId = "c\(state.nextGeneration)"
        let childMini = try await evaluateSplit(
            tasks: minibatch, tree: admitted.tree, base: base, candidateId: childId, split: .train, state: &state
        )
        guard let paretoEval = try await runCompleteParetoEval(
            paretoTasks: partitioned.pareto, tree: admitted.tree, base: base, childId: childId, state: &state
        ) else {
            return false
        }
        let parentAvg = max(pair.0.meanScore, pair.1.meanScore)
        guard GEPAProposalSupport.meanScore(of: paretoEval.scores) >= parentAvg else {
            GEPAProposalSupport.discardCandidate(childId, state: &state)
            return true
        }
        state.mergesAccepted += 1
        let meta = GEPAProposeAdmitMeta(id: childId, parentIDs: [pair.0.id, pair.1.id], operation: "merge", generation: state.nextGeneration)
        GEPAProposalSupport.commitAdmitted(
            meta: meta, admitted: admitted, base: base, paretoEval: paretoEval, failures: childMini.traces, state: &state
        )
        return true
    }
}
