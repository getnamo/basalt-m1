import Foundation

extension GraphSearchState {
    public func budgetBreach(elapsedSeconds: Double) -> String? {
        if rolloutsUsed >= budget.maxRollouts {
            return "budget exceeded: max_rollouts"
        }
        if tokensUsed >= budget.maxTokens {
            return "budget exceeded: max_tokens"
        }
        if budget.usdMax > 0 ? costUsed >= budget.usdMax : costUsed > 0 {
            return "budget exceeded: usd_max"
        }
        if elapsedSeconds >= budget.maxSeconds {
            return "budget exceeded: max_seconds"
        }
        return nil
    }

    public mutating func recordRolloutUsage(tokens: Int, cost: Double) {
        rolloutsUsed += 1
        tokensUsed += max(0, tokens)
        costUsed += cost.isFinite ? max(0.0, cost) : 0.0
    }

    public mutating func markStopped(_ reason: String) {
        stopReason = reason
    }

    public mutating func allocateCandidateId(prefix: String = "cand") -> String {
        let id = "\(prefix)_\(nextCandidateIndex)"
        nextCandidateIndex += 1
        return id
    }

    public mutating func registerSeenSignature(_ signature: String) -> Bool {
        seenSignatures.insert(signature).inserted
    }

    public mutating func recordStaticRejection(
        candidateId: String,
        parentId: String?,
        generation: Int,
        rejected: GraphRejectedMutation
    ) {
        var entry = SearchLedgerEntry(
            candidateId: candidateId,
            mutation: rejected.mutation,
            score: 0.0,
            admitted: false,
            isWinner: false,
            reasons: rejected.reasons
        )
        entry.parentId = parentId
        entry.generation = generation
        entry.signature = rejected.signature
        entry.evaluated = false
        entries.append(entry)
    }

    public mutating func recordIncompleteCandidate(
        _ candidate: GraphSearchCandidate,
        partialEvaluations: [GraphTaskEvaluation],
        reason: String
    ) {
        let partial = GraphSearchScorer.aggregate(partialEvaluations, weights: taskWeights)
        let taskScores = Dictionary(partialEvaluations.map { ($0.taskId, $0.score) }) { first, _ in first }
        let reasons = [reason] + partial.failureReasons
        var entry = SearchLedgerEntry(
            candidateId: candidate.id,
            mutation: candidate.mutation,
            score: partialEvaluations.isEmpty ? 0.0 : partial.meanScore,
            admitted: false,
            isWinner: false,
            reasons: reasons
        )
        entry.parentId = candidate.parentId
        entry.generation = candidate.generation
        entry.signature = candidate.signature
        entry.evaluated = !partialEvaluations.isEmpty
        entry.taskScores = taskScores
        entry.tokens = partial.totalTokens
        entry.cost = partial.totalCost
        entry.ms = partial.totalMs
        entries.append(entry)
        stopReason = reason
    }

    public mutating func recordEvaluation(_ candidate: GraphSearchCandidate, score: GraphMultiTaskScore) {
        let taskScores = Dictionary(score.taskEvaluations.map { ($0.taskId, $0.score) }) { first, _ in first }
        if candidate.id == "baseline" {
            baselineScore = score
            bestScore = score
            bestGraph = candidate.graph
            bestCandidateId = candidate.id
            frontier = [GraphFrontierItem(candidate: candidate, score: score)]
            entries.append(makeEntry(candidate: candidate, score: score, taskScores: taskScores, admitted: true, isWinner: true, reasons: score.failureReasons))
            return
        }
        let incumbent = bestScore ?? baselineScore
        let beatsBest = incumbent.map { GraphSearchScorer.beatsThreshold(score, over: $0, epsilon: budget.scoreGainEpsilon) } ?? true
        let beatsBaseline = baselineScore.map { GraphSearchScorer.beatsThreshold(score, over: $0, epsilon: budget.scoreGainEpsilon) } ?? true
        let beatsTail = frontier.count < budget.populationSize || frontier.last.map {
            GraphSearchScorer.beatsThreshold(score, over: $0.score, epsilon: budget.scoreGainEpsilon)
        } ?? true
        let admitted = beatsBest || (beatsBaseline && beatsTail)
        if admitted {
            admitIntoFrontier(candidate: candidate, score: score, beatsBest: beatsBest)
        }
        let reasons: [String] = admitted
            ? score.failureReasons
            : failureAttribution(score: score, incumbent: incumbent, parentId: candidate.parentId)
        entries.append(makeEntry(candidate: candidate, score: score, taskScores: taskScores, admitted: admitted, isWinner: beatsBest, reasons: reasons))
    }

    public func selectParent(using rng: inout SplitMix64) -> GraphSearchCandidate {
        guard !frontier.isEmpty else {
            return GraphSearchCandidate(
                id: bestCandidateId,
                parentId: nil,
                generation: 0,
                mutation: "baseline",
                signature: ComposeGraphMutator.signature(of: bestGraph),
                graph: bestGraph
            )
        }
        let idx = Int(rng.next() % UInt64(frontier.count))
        return frontier[idx].candidate
    }

    public func toSearchRun(elapsedSeconds: Double, createdAt: String) -> SearchRun {
        let lines = ComposeGraphLifter.graphYAML(name: graphName, graph: bestGraph)
        var run = SearchRun(
            runId: runId,
            kind: .composeGraph,
            domain: domain,
            targetName: graphName,
            createdAt: createdAt,
            winningCandidateId: bestCandidateId
        )
        run.baselineScore = baselineScore?.meanScore ?? 0
        run.winningScore = bestScore?.meanScore ?? 0
        run.winningGraphYAML = lines.joined(separator: "\n") + "\n"
        run.entries = entries
        run.rolloutsUsed = rolloutsUsed
        run.tokensUsed = tokensUsed
        run.costUsed = costUsed
        run.elapsedSeconds = elapsedSeconds
        run.stopReason = stopReason
        run.taskIds = tasks.map(\.id)
        run.syntheticEval = tasks.contains(where: \.synthetic)
        return run
    }
}

private extension GraphSearchState {
    mutating func admitIntoFrontier(candidate: GraphSearchCandidate, score: GraphMultiTaskScore, beatsBest: Bool) {
        frontier.append(GraphFrontierItem(candidate: candidate, score: score))
        frontier.sort { lhs, rhs in
            let cmp = GraphSearchScorer.compareExact(lhs.score, rhs.score)
            return cmp != 0 ? cmp > 0 : lhs.candidate.id < rhs.candidate.id
        }
        if frontier.count > budget.populationSize {
            frontier = Array(frontier.prefix(budget.populationSize))
        }
        if beatsBest {
            bestCandidateId = candidate.id
            bestGraph = candidate.graph
            bestScore = score
            entries = entries.map { entry in
                guard entry.isWinner else { return entry }
                var copy = entry
                copy.isWinner = false
                return copy
            }
        }
    }

    func failureAttribution(score: GraphMultiTaskScore, incumbent: GraphMultiTaskScore?, parentId: String?) -> [String] {
        var reasons: [String] = []
        if let incumbent {
            let label = parentId ?? bestCandidateId
            reasons.append("score \(String(format: "%.3f", score.meanScore)) did not beat \(label) (\(String(format: "%.3f", incumbent.meanScore)))")
        }
        reasons.append(contentsOf: score.failureReasons)
        return reasons
    }

    func makeEntry(
        candidate: GraphSearchCandidate,
        score: GraphMultiTaskScore,
        taskScores: [String: Double],
        admitted: Bool,
        isWinner: Bool,
        reasons: [String]
    ) -> SearchLedgerEntry {
        var entry = SearchLedgerEntry(
            candidateId: candidate.id,
            mutation: candidate.mutation,
            score: score.meanScore,
            admitted: admitted,
            isWinner: isWinner,
            reasons: reasons
        )
        entry.parentId = candidate.parentId
        entry.generation = candidate.generation
        entry.signature = candidate.signature
        entry.evaluated = true
        entry.taskScores = taskScores
        entry.tokens = score.totalTokens
        entry.cost = score.totalCost
        entry.ms = score.totalMs
        return entry
    }
}
