import CryptoKit
import Foundation
import BasaltCore

extension HarnessExperienceLibrary {
    public var searchRunsURL: URL { rootDirectory.appendingPathComponent("search-runs.jsonl") }

    @discardableResult
    public func recordSearchRun(_ run: SearchRun) async throws -> SearchRun {
        try await onWriterQueue { try withLock {
            var runs = try loadSearchRuns(quarantineCorrupt: true)
            runs.append(run)
            let data = try Self.encodeSearchRunsJSONL(runs, maxBytes: limits.maxLibraryBytes)
            try writeOwnerOnlyAtomic(data, to: searchRunsURL)
            return run
        } }
    }

    @concurrent public func recentSearchRuns(limit: Int = 20) async throws -> [SearchRun] {
        guard limit > 0 else { return [] }
        let runs = try loadSearchRuns(quarantineCorrupt: false)
        return Array(runs.suffix(limit).reversed())
    }

    @concurrent public func failedVariants(
        domain: String? = nil,
        kind: SearchKind? = nil,
        limit: Int = 50
    ) async throws -> [SearchLedgerEntry] {
        guard limit > 0 else { return [] }
        let domainSlug = domain.flatMap { $0.isEmpty ? nil : Self.slugify($0) }
        let runs = try loadSearchRuns(quarantineCorrupt: false).reversed()
        var out: [SearchLedgerEntry] = []
        for run in runs {
            if let domainSlug, Self.slugify(run.domain) != domainSlug { continue }
            if let kind, run.kind != kind { continue }
            for entry in run.entries where Self.isFailedVariant(entry) {
                out.append(entry)
                if out.count >= limit { return out }
            }
        }
        return out
    }

    @concurrent public func failedVariantSignatures(
        domain: String? = nil,
        kind: SearchKind? = nil
    ) async throws -> Set<String> {
        let entries = try await failedVariants(domain: domain, kind: kind, limit: 500)
        return Set(entries.map(\.signature).filter { !$0.isEmpty })
    }
}

private extension HarnessExperienceLibrary {
    static func isFailedVariant(_ entry: SearchLedgerEntry) -> Bool {
        guard entry.evaluated, !entry.admitted, !entry.isWinner else { return false }
        return !entry.reasons.contains { $0 == "cancelled" || $0.hasPrefix("budget exceeded:") }
    }

    func loadSearchRuns(quarantineCorrupt: Bool) throws -> [SearchRun] {
        try assertNoSymlinkInsideRoot(searchRunsURL)
        guard let data = try Self.readRegularFileNoFollow(at: searchRunsURL) else { return [] }
        guard let text = String(data: data, encoding: .utf8) else {
            return try handleCorruptSearchRuns(quarantineCorrupt: quarantineCorrupt, detail: "not valid UTF-8")
        }
        let decoder = JSONDecoder()
        var runs: [SearchRun] = []
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, let lineData = trimmed.data(using: .utf8) else { continue }
            do {
                runs.append(try decoder.decode(SearchRun.self, from: lineData))
            } catch {
                return try handleCorruptSearchRuns(quarantineCorrupt: quarantineCorrupt, detail: "invalid JSONL entry")
            }
        }
        return runs
    }

    func handleCorruptSearchRuns(quarantineCorrupt: Bool, detail: String) throws -> [SearchRun] {
        guard quarantineCorrupt else {
            throw HarnessLibraryError.io("\(searchRunsURL.path) is not a valid search-runs JSONL (\(detail))")
        }
        let quarantineName = "\(searchRunsURL.lastPathComponent).corrupt-\(Int(Date().timeIntervalSince1970))-\(UUID().uuidString.prefix(8))"
        let quarantine = rootDirectory.appendingPathComponent(quarantineName)
        do {
            try FileManager.default.moveItem(at: searchRunsURL, to: quarantine)
        } catch {
            throw HarnessLibraryError.io("\(searchRunsURL.path) is corrupt and cannot be moved aside: \(error.localizedDescription)")
        }
        logger.warn("\(searchRunsURL.path) is corrupt; moved to \(quarantine.lastPathComponent), starting clean")
        return []
    }

    static func encodeSearchRunsJSONL(_ runs: [SearchRun], maxBytes: Int) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var lines = try runs.map { run -> String in
            let lineData = try encoder.encode(run)
            return String(decoding: lineData, as: UTF8.self)
        }
        var payload = lines.joined(separator: "\n") + (lines.isEmpty ? "" : "\n")
        while payload.utf8.count > maxBytes && lines.count > 1 {
            lines.removeFirst()
            payload = lines.joined(separator: "\n") + "\n"
        }
        let data = Data(payload.utf8)
        guard data.count <= maxBytes else {
            throw HarnessLibraryError.full("search run exceeds library limit of \(maxBytes) bytes")
        }
        return data
    }
}

extension HarnessSearch {
    func toSearchRun(verdict: HarnessVerdict, elapsedSeconds: Double) -> SearchRun {
        let byCandidate = Dictionary(grouping: verdict.attributions, by: \.candidateId)
        let best = bestBase
        let evaluated = evaluatedLedgerEntries(verdict: verdict, baseline: best, byCandidate: byCandidate)
        let rejectedEntries = rejectedLedgerEntries()
        var run = SearchRun(
            runId: "harness-\(task.slug)-\(UUID().uuidString.prefix(8))",
            kind: .harness,
            domain: task.domain,
            targetName: task.slug,
            createdAt: ISO8601DateFormatter().string(from: Date()),
            winningCandidateId: verdict.winner.candidateId
        )
        run.baselineScore = Self.scalarScore(for: best)
        run.winningScore = Self.scalarScore(for: verdict.winner)
        run.entries = evaluated + rejectedEntries
        run.rolloutsUsed = ledger.rolloutIds.count
        run.tokensUsed = runs.reduce(0) { $0 + $1.promptTokens }
        run.elapsedSeconds = elapsedSeconds
        run.taskIds = [task.slug]
        return run
    }

    private func evaluatedLedgerEntries(
        verdict: HarnessVerdict,
        baseline: HarnessRunView,
        byCandidate: [String: [HarnessComponentAttribution]]
    ) -> [SearchLedgerEntry] {
        runs.map { run in
            let isWinner = run.candidateId == verdict.winner.candidateId
            let score = Self.scalarScore(for: run)
            let reasons = isWinner ? [] : Self.failureReasons(for: run, baseline: baseline, attributions: byCandidate[run.candidateId] ?? [])
            let sig = (deltas[run.candidateId] ?? [:])
                .sorted(by: { $0.key < $1.key })
                .map { "\($0.key):\(Self.sha256Hex($0.value))" }
                .joined(separator: "|")
            var entry = SearchLedgerEntry(
                candidateId: run.candidateId,
                mutation: run.candidateId,
                score: score,
                admitted: isWinner || run.compareMeasured(baseline) > 0,
                isWinner: isWinner,
                reasons: reasons
            )
            entry.parentId = run.candidateId.hasPrefix("base_") ? nil : "base_r0"
            entry.signature = sig
            entry.taskScores = [task.slug: score]
            entry.tokens = run.promptTokens
            return entry
        }
    }

    private func rejectedLedgerEntries() -> [SearchLedgerEntry] {
        rejected.map { rej in
            var entry = SearchLedgerEntry(
                candidateId: rej.candidateId,
                mutation: rej.candidateId,
                score: 0.0,
                admitted: false,
                isWinner: false,
                reasons: rej.reasons
            )
            entry.parentId = "base_r0"
            entry.signature = rej.candidateId
            entry.evaluated = false
            return entry
        }
    }

    private static func sha256Hex(_ text: String) -> String {
        SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    private static func scalarScore(for run: HarnessRunView) -> Double {
        let base = (run.delivered ? 0.4 : 0.0) + (run.conforms ? 0.4 : 0.0) + (run.loopFree ? 0.2 : 0.0)
        return run.tNorm?.productSatisfaction ?? base
    }

    private static func failureReasons(
        for run: HarnessRunView,
        baseline: HarnessRunView,
        attributions: [HarnessComponentAttribution]
    ) -> [String] {
        var reasons: [String] = []
        if !run.delivered { reasons.append("not delivered (empty or truncated)") }
        if !run.conforms { reasons.append("failed task conformance (terms or JSON)") }
        if !run.loopFree { reasons.append("repeated-line loop detected") }
        if run.compareMeasured(baseline) < 0 { reasons.append("regressed below baseline \(baseline.candidateId)") }
        for attr in attributions where attr.verdict == .hurt || attr.verdict == .noObservedEffect || attr.verdict == .confounded {
            reasons.append("\(attr.component.rawValue): \(attr.verdict.rawValue)")
        }
        if reasons.isEmpty { reasons.append("lost finalist selection") }
        return reasons
    }
}

extension HarnessOptimizer {
    func persistOutcome(_ verdict: HarnessVerdict, search: inout HarnessSearch, elapsedSeconds: Double) async -> String? {
        guard let library else { return nil }
        var slug: String?
        do {
            slug = try await library.addKnowledge(HarnessKnowledgeDraft(
                topic: search.task.slug,
                content: verdict.lesson,
                domain: search.task.domain,
                cue: String(HarnessExperienceLibrary.singleLine(search.task.prompt).prefix(library.limits.maxCueChars)),
                confidence: verdict.confidence,
                attributions: verdict.attributions,
                delta: verdict.delta
            )).slug
        } catch {
            search.warnings.append("lesson not stored in the Experience Library: \(error)")
        }
        do {
            let run = search.toSearchRun(verdict: verdict, elapsedSeconds: elapsedSeconds)
            _ = try await withTaskCancellationShield {
                try await library.recordSearchRun(run)
            }
        } catch {
            search.warnings.append("search ledger not stored in the Experience Library: \(error)")
        }
        return slug
    }
}
