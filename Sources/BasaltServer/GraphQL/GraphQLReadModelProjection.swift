import Foundation
import BasaltCore

enum GraphQLReadModelProjection {
    static func finite(_ value: Double) -> Double {
        value.isFinite ? value : 0
    }

    static func finiteOptional(_ value: Double?) -> Double? {
        guard let value, value.isFinite else { return nil }
        return value
    }

    private static func isoString(_ date: Date) -> String {
        let formatter = ISO8601DateFormatter()
        return formatter.string(from: date)
    }

    static func project(_ model: BasaltReadModel) -> [String: any Sendable] {
        var root: [String: any Sendable] = [
            "schemaVersion": model.schemaVersion,
            "telemetry": projectTelemetry(model.telemetry),
            "model": projectModelFacts(model.model),
        ]
        if let compose = model.compose {
            root["compose"] = projectCompose(compose)
        }
        return root
    }

    static func projectModelFacts(_ facts: ModelFacts) -> [String: any Sendable] {
        [
            "id": facts.id,
            "loaded": facts.loaded,
            "ramMB": facts.ramMB,
            "chip": facts.chip,
            "totalRAMGB": facts.totalRAMGB,
        ]
    }

    static func projectTelemetry(_ t: ServerTelemetrySnapshot) -> [String: any Sendable] {
        var out: [String: any Sendable] = [
            "timestamp": isoString(t.timestamp),
            "totals": [
                "requests": t.totalRequests,
                "tokens": t.totalTokensGenerated,
                "activeRequests": t.activeRequests,
                "gpuActiveBytes": Double(t.gpuActiveBytes),
                "tokensPerSecond": finite(t.tokensPerSecond),
                "ttftSeconds": finite(t.timeToFirstToken),
            ] as [String: any Sendable],
            "windows": (t.windows ?? []).map(projectWindow) as [any Sendable],
        ]
        if let slo = t.servingSLO { out["slo"] = projectSLO(slo) }
        if let cache = t.cache { out["cache"] = projectCache(cache) }
        if let experts = t.experts { out["experts"] = projectExperts(experts) }
        if let stateHealth = t.stateHealth { out["stateHealth"] = projectStateHealth(stateHealth) }
        if let reasoning = t.reasoning { out["reasoning"] = projectReasoning(reasoning) }
        if let memory = t.memory { out["memory"] = projectMemory(memory) }
        if let health = t.health { out["health"] = projectHealth(health) }
        if let umaOracle = t.umaOracle { out["umaOracle"] = projectUMAOracle(umaOracle) }
        return out
    }

    static func projectWindow(_ w: TelemetryWindow) -> [String: any Sendable] {
        var out: [String: any Sendable] = ["seconds": w.seconds, "requests": w.requests]
        if let v = finiteOptional(w.ttftP50) { out["ttftP50"] = v }
        if let v = finiteOptional(w.ttftP95) { out["ttftP95"] = v }
        if let v = finiteOptional(w.tokensPerSecondP50) { out["tpsP50"] = v }
        if let v = finiteOptional(w.tokensPerSecondP95) { out["tpsP95"] = v }
        if let v = finiteOptional(w.promptCacheHitRatio) { out["cacheHitRatio"] = v }
        return out
    }

    static func projectCompose(_ c: ComposeReadModel) -> [String: any Sendable] {
        var out: [String: any Sendable] = [
            "name": c.name,
            "pipelines": c.pipelines as [any Sendable],
            "spentToday": finite(c.spentToday),
            "models": c.models.map(projectComposeModel) as [any Sendable],
            "graphs": c.graphs.map(projectGraph) as [any Sendable],
            "runs": c.runs.map(projectRun) as [any Sendable],
            "searches": c.searches.map(projectSearch) as [any Sendable],
        ]
        if let pw = c.pilotWave {
            out["pilotWave"] = [
                "enabled": pw.enabled, "baseWidth": pw.baseWidth, "width": pw.width,
                "widthMultiplier": finite(pw.widthMultiplier), "totalSteps": pw.totalSteps,
                "trunkCount": pw.trunkCount, "branchCount": pw.branchCount,
                "lawaWindowSize": pw.lawaWindowSize, "currentStep": pw.currentStep,
                "activePhase": pw.activePhase,
            ] as [String: any Sendable]
        }
        return out
    }

    static func projectComposeModel(_ m: ComposeModelStatus) -> [String: any Sendable] {
        var out: [String: any Sendable] = [
            "name": m.name,
            "source": m.source,
            "keep": m.keep,
            "state": m.state.rawValue,
        ]
        if let lastUsed = m.lastUsed { out["lastUsed"] = isoString(lastUsed) }
        if let idleUnload = m.idleUnload { out["idleUnload"] = idleUnload }
        if let spent = finiteOptional(m.spentToday) { out["spentToday"] = spent }
        if let limit = finiteOptional(m.limit) { out["limit"] = limit }
        if let refusal = m.refusal { out["refusal"] = refusal }
        return out
    }

    static func projectGraph(_ g: ComposeGraphSummary) -> [String: any Sendable] {
        [
            "name": g.name,
            "steps": g.steps.map { step in
                var item: [String: any Sendable] = ["id": step.id, "type": step.type, "out": step.out]
                if let model = step.model { item["model"] = model }
                if let tool = step.tool { item["tool"] = tool }
                return item
            } as [any Sendable],
            "edges": g.edges.map { ["from": $0.from, "to": $0.to] as [String: any Sendable] } as [any Sendable],
            "output": g.output,
        ]
    }

    static func projectRun(_ r: ComposeRunReceipt) -> [String: any Sendable] {
        [
            "id": r.id,
            "graph": r.graph,
            "startedAt": isoString(r.startedAt),
            "ms": r.ms,
            "status": r.status,
            "steps": r.steps.map { step in
                var item: [String: any Sendable] = [
                    "step": step.step,
                    "status": step.status,
                    "ms": step.ms,
                    "tokens": step.tokens,
                    "attempt": step.attempt,
                ]
                if let model = step.model { item["model"] = model }
                if let cost = finiteOptional(step.cost) { item["cost"] = cost }
                if let error = step.error { item["error"] = error }
                return item
            } as [any Sendable],
        ]
    }

    static func projectSearch(_ s: ComposeSearchRun) -> [String: any Sendable] {
        var out: [String: any Sendable] = [
            "id": s.id,
            "graph": s.graph,
            "status": s.status,
            "entries": s.entries.map { entry in
                var item: [String: any Sendable] = [
                    "candidateId": entry.candidateId,
                    "admitted": entry.admitted,
                    "reasons": entry.reasons as [any Sendable],
                ]
                if let score = finiteOptional(entry.score) { item["score"] = score }
                return item
            } as [any Sendable],
        ]
        if let createdAt = s.createdAt { out["createdAt"] = createdAt }
        return out
    }

    static func projectDiff(_ diff: ComposeDiff) -> [String: any Sendable] {
        var out: [String: any Sendable] = [
            "added": diff.added as [any Sendable],
            "removed": diff.removed as [any Sendable],
            "reloaded": diff.reloaded as [any Sendable],
            "kept": diff.kept as [any Sendable],
            "pipelines": diff.pipelines as [any Sendable],
            "lines": diff.lines as [any Sendable],
        ]
        if let restart = diff.restart { out["restart"] = restart }
        if let refusal = diff.refusal { out["refusal"] = refusal }
        return out
    }
}
