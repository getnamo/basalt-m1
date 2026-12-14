import Foundation

public struct PassSummaryEntry: Sendable, Codable, Equatable {
    public let turnIndex: Int
    public let kind: String
    public let deltaAccuracy: Double?
    public let standardError: Double?
    public var wrongToRight: Int?
    public var rightToWrong: Int?
    public let note: String

    public init(
        turnIndex: Int,
        kind: String,
        deltaAccuracy: Double? = nil,
        standardError: Double? = nil,
        note: String
    ) {
        self.turnIndex = turnIndex
        self.kind = kind
        self.deltaAccuracy = deltaAccuracy
        self.standardError = standardError
        self.wrongToRight = nil
        self.rightToWrong = nil
        self.note = note
    }

    public init(
        turnIndex: Int,
        kind: String,
        summary: PairedTestSummary,
        note: String
    ) {
        self.turnIndex = turnIndex
        self.kind = kind
        self.deltaAccuracy = summary.delta
        self.standardError = summary.standardError
        self.wrongToRight = summary.wrongToRight
        self.rightToWrong = summary.rightToWrong
        self.note = note
    }
}

public struct SelfRewriteContextSnapshot: Sendable, Equatable {
    public let baseModelFingerprint: String
    public let budget: SelfRewriteBudget
    public let entries: [EditSessionTranscriptEntry]
    public var workingNotes: String = ""
    public var appliedPrograms: [EditProgram] = []
    public var passLog: [PassSummaryEntry] = []
    public var taskDescription: String = SelfRewritePromptFormatter.defaultTaskDescription
    public var practiceIds: [String] = []
    public var turnIndex: Int = 0
    public var elapsedSeconds: Double?
    public var timeUp: Bool = false

    public init(
        baseModelFingerprint: String = "",
        budget: SelfRewriteBudget,
        entries: [EditSessionTranscriptEntry]
    ) {
        self.baseModelFingerprint = baseModelFingerprint
        self.budget = budget
        self.entries = entries
        self.turnIndex = entries.count
    }

    public init(
        from core: SelfRewriteSessionCore,
        practiceIds: [String] = [],
        taskDescription: String = SelfRewritePromptFormatter.defaultTaskDescription,
        elapsedSeconds: Double? = nil,
        timeUp: Bool = false
    ) {
        self.baseModelFingerprint = core.baseModelFingerprint
        self.budget = core.budget
        self.entries = core.transcript
        self.workingNotes = core.workingNotes
        self.appliedPrograms = core.appliedPrograms
        self.passLog = core.passLog
        self.taskDescription = taskDescription
        self.practiceIds = practiceIds
        self.turnIndex = core.transcript.count
        self.elapsedSeconds = elapsedSeconds
        self.timeUp = timeUp
    }
}

public struct SelfRewriteCompactedContext: Sendable, Equatable {
    public let systemPrompt: String
    public let entries: [EditSessionTranscriptEntry]
    public let wasCompacted: Bool
    public let estimatedTokens: Int
    public let isFinalTurn: Bool

    public init(
        systemPrompt: String,
        entries: [EditSessionTranscriptEntry],
        wasCompacted: Bool,
        estimatedTokens: Int,
        isFinalTurn: Bool
    ) {
        self.systemPrompt = systemPrompt
        self.entries = entries
        self.wasCompacted = wasCompacted
        self.estimatedTokens = estimatedTokens
        self.isFinalTurn = isFinalTurn
    }
}

extension SelfRewritePromptFormatter {
    public static let defaultLocalMaxContextTokens = 20_480
    public static let defaultCloudMaxContextTokens = 90_000
    public static let defaultTaskDescription = "Inspect model topology or tensor stats, verify candidate edits on practice splits, and submit or withdraw cleanly."

    public static func estimateTokens(_ text: String) -> Int {
        guard !text.isEmpty else { return 0 }
        return max(1, (text.utf8.count + 3) / 4)
    }

    public static func budgetStatusLine(
        budget: SelfRewriteBudget,
        turn: Int,
        elapsedSeconds: Double? = nil,
        timeUp: Bool = false
    ) -> String {
        var parts = [
            "forward passes used \(budget.forwardPassesUsed) of \(budget.maxForwardPasses)",
            "tool calls used \(budget.toolCallsUsed) of \(budget.maxToolCalls)",
            "turn \(turn)",
        ]
        if let elapsedSeconds, elapsedSeconds.isFinite, elapsedSeconds >= 0 {
            parts.append("time used \(Int(elapsedSeconds.rounded()))s")
        }
        let line = parts.joined(separator: "; ")
        if isFinalTurnCondition(budget: budget, timeUp: timeUp) {
            return "\(line). time is up: reply now with your final answer (submit or withdraw JSON only)"
        }
        return line
    }

    public static func isFinalTurnCondition(
        budget: SelfRewriteBudget,
        timeUp: Bool = false
    ) -> Bool {
        timeUp || budget.remainingForwardPasses <= 0 || budget.remainingToolCalls <= 1
    }

    public static func compactContextIfNeeded(
        snapshot: SelfRewriteContextSnapshot,
        maxContextTokens: Int = defaultLocalMaxContextTokens
    ) -> SelfRewriteCompactedContext {
        let tokenCap = max(256, maxContextTokens)
        let isFinal = isFinalTurnCondition(budget: snapshot.budget, timeUp: snapshot.timeUp)
        let system = SelfRewriteCompactionSupport.buildSystemSection(snapshot: snapshot)
        let baseEntries = SelfRewriteCompactionSupport.prepareStandardEntries(snapshot: snapshot)
        let rawEstimate = SelfRewriteCompactionSupport.estimateContextTokens(systemPrompt: system, entries: baseEntries)

        if rawEstimate <= tokenCap {
            return SelfRewriteCompactedContext(
                systemPrompt: system,
                entries: baseEntries,
                wasCompacted: false,
                estimatedTokens: rawEstimate,
                isFinalTurn: isFinal
            )
        }

        let resetEntries = SelfRewriteCompactionSupport.buildCompactedEntries(snapshot: snapshot, tokenCap: tokenCap, system: system)
        let compactedEstimate = SelfRewriteCompactionSupport.estimateContextTokens(systemPrompt: system, entries: resetEntries)
        return SelfRewriteCompactedContext(
            systemPrompt: system,
            entries: resetEntries,
            wasCompacted: true,
            estimatedTokens: compactedEstimate,
            isFinalTurn: isFinal
        )
    }

    public static func formatCompactedPrompt(
        snapshot: SelfRewriteContextSnapshot,
        maxContextTokens: Int = defaultLocalMaxContextTokens
    ) -> (prompt: String, context: SelfRewriteCompactedContext) {
        let context = compactContextIfNeeded(snapshot: snapshot, maxContextTokens: maxContextTokens)
        var parts = [context.systemPrompt]
        if context.entries.isEmpty {
            parts.append("user: Begin session. Inspect model topology or tensor stats first, then test edits on practice problems before submitting or withdrawing.")
        } else {
            parts.append(contentsOf: context.entries.map { entry in
                let role = entry.role == "editor" ? "assistant" : "user"
                let label = entry.actionSummary.map { "[\($0)] " } ?? ""
                return "\(role): \(label)\(compactObservation(entry.content))"
            })
        }
        parts.append("assistant:")
        return (parts.joined(separator: "\n"), context)
    }
}

private enum SelfRewriteCompactionSupport {
    static func buildSystemSection(snapshot: SelfRewriteContextSnapshot) -> String {
        var lines = [SelfRewritePromptFormatter.systemPrompt(budget: snapshot.budget)]
        if !snapshot.practiceIds.isEmpty {
            lines.append("Available practice problemIds: \(snapshot.practiceIds.joined(separator: ", "))")
        }
        lines.append("Status: \(SelfRewritePromptFormatter.budgetStatusLine(budget: snapshot.budget, turn: snapshot.turnIndex, elapsedSeconds: snapshot.elapsedSeconds, timeUp: snapshot.timeUp))")
        return lines.joined(separator: "\n")
    }

    static func prepareStandardEntries(snapshot: SelfRewriteContextSnapshot) -> [EditSessionTranscriptEntry] {
        var result = SelfRewritePromptFormatter.windowedEntries(snapshot.entries)
        let trimmedNotes = snapshot.workingNotes.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedNotes.isEmpty || !snapshot.passLog.isEmpty {
            let stateSummary = formatStateSummary(snapshot: snapshot, maxChars: 1_600)
            result.insert(
                EditSessionTranscriptEntry(
                    turnIndex: -2,
                    role: "tool",
                    actionSummary: "session_state",
                    content: stateSummary
                ),
                at: 0
            )
        }
        return result
    }

    static func buildCompactedEntries(
        snapshot: SelfRewriteContextSnapshot,
        tokenCap: Int,
        system: String
    ) -> [EditSessionTranscriptEntry] {
        let systemTokens = SelfRewritePromptFormatter.estimateTokens(system)
        let availableTokens = max(256, tokenCap - systemTokens)
        let totalCharBudget = availableTokens * 3
        let stateCharBudget = max(640, (totalCharBudget * 2) / 3)
        let obsCharBudget = max(240, totalCharBudget - stateCharBudget)

        let resetSummary = formatStateSummary(snapshot: snapshot, maxChars: stateCharBudget)
        var compacted = [
            EditSessionTranscriptEntry(
                turnIndex: snapshot.entries.last?.turnIndex ?? 0,
                role: "tool",
                actionSummary: "context_reset",
                content: resetSummary
            ),
        ]
        if let last = snapshot.entries.last {
            let trimmedContent = SelfRewritePromptFormatter.compactObservation(last.content, limit: max(510, obsCharBudget))
            let cappedContent = trimmedContent.count > obsCharBudget
                ? String(trimmedContent.prefix(obsCharBudget))
                : trimmedContent
            compacted.append(
                EditSessionTranscriptEntry(
                    turnIndex: last.turnIndex,
                    role: last.role,
                    actionSummary: last.actionSummary,
                    content: cappedContent
                )
            )
        }
        return compacted
    }

    static func formatStateSummary(snapshot: SelfRewriteContextSnapshot, maxChars: Int) -> String {
        var sections = ["Task: \(snapshot.taskDescription)"]
        if !snapshot.baseModelFingerprint.isEmpty {
            sections.append("BaseModelFingerprint: \(snapshot.baseModelFingerprint)")
        }
        let budgetText = SelfRewritePromptFormatter.budgetStatusLine(
            budget: snapshot.budget,
            turn: snapshot.turnIndex,
            elapsedSeconds: snapshot.elapsedSeconds,
            timeUp: snapshot.timeUp
        )
        sections.append("Budget: \(budgetText)")
        sections.append("CurrentEdits: \(formatAppliedPrograms(snapshot.appliedPrograms))")
        if !snapshot.passLog.isEmpty {
            sections.append("PassLog:\n\(formatPassLog(snapshot.passLog))")
        }
        let notes = snapshot.workingNotes.trimmingCharacters(in: .whitespacesAndNewlines)
        if !notes.isEmpty {
            sections.append("WorkingNotes:\n\(notes)")
        }
        let joined = sections.joined(separator: "\n")
        if joined.count <= maxChars { return joined }
        return truncatePreservingHeaderAndNotes(sections: sections, notes: notes, maxChars: maxChars)
    }

    static func formatAppliedPrograms(_ programs: [EditProgram]) -> String {
        guard !programs.isEmpty else { return "none" }
        let ops = programs.flatMap(\.ops)
        let labels = ops.prefix(6).map { op in
            switch op {
            case .clip(let tensor, let factor): "clip(\(tensor), \(factor))"
            case .rank1(let module, _, _, let scale): "rank1(\(module), \(scale))"
            case .rank1Damp(let module, _, let alpha): "rank1_damp(\(module), \(alpha))"
            case .shift(let tensor, let start, let count, _): "shift(\(tensor), \(start):\(count))"
            case .shiftMatched(let pattern, let start, let count, _): "shift_matched(\(pattern), \(start):\(count))"
            case .rows(let tensor, let indices, _): "rows(\(tensor), \(indices.count) rows)"
            }
        }
        let extra = ops.count > 6 ? " (+\(ops.count - 6) more)" : ""
        return "\(programs.count) program(s), \(ops.count) ops: \(labels.joined(separator: "; "))\(extra)"
    }

    static func formatPassLog(_ log: [PassSummaryEntry]) -> String {
        let recent = log.suffix(12)
        return recent.map { entry in
            let delta = entry.deltaAccuracy.map { String(format: " delta=%.3f", $0) } ?? ""
            let se = entry.standardError.map { String(format: " se=%.3f", $0) } ?? ""
            return "- t\(entry.turnIndex) [\(entry.kind)]\(delta)\(se) \(entry.note)"
        }.joined(separator: "\n")
    }

    static func truncatePreservingHeaderAndNotes(
        sections: [String],
        notes: String,
        maxChars: Int
    ) -> String {
        let prefixText = sections.dropLast(notes.isEmpty ? 0 : 1).joined(separator: "\n")
        if notes.isEmpty {
            return String(prefixText.prefix(maxChars))
        }
        let noteHeader = "WorkingNotes:\n"
        let reservedForNotes = min(notes.count + noteHeader.count + 2, max(120, maxChars / 2))
        let remainingForPrefix = max(80, maxChars - reservedForNotes)
        let clippedPrefix = String(prefixText.prefix(remainingForPrefix))
        let allowedNoteBody = max(40, maxChars - clippedPrefix.count - noteHeader.count - 1)
        let clippedNotes = String(notes.suffix(allowedNoteBody))
        return "\(clippedPrefix)\n\(noteHeader)\(clippedNotes)"
    }

    static func estimateContextTokens(
        systemPrompt: String,
        entries: [EditSessionTranscriptEntry]
    ) -> Int {
        var total = SelfRewritePromptFormatter.estimateTokens(systemPrompt)
        for entry in entries {
            total += SelfRewritePromptFormatter.estimateTokens(entry.content)
                + SelfRewritePromptFormatter.estimateTokens(entry.actionSummary ?? "")
                + 8
        }
        return total
    }
}

extension CloudPrivacyFence {
    public static func sanitizeSnapshot(
        _ snapshot: SelfRewriteContextSnapshot,
        privateStrings: Set<String> = []
    ) throws(SelfRewriteSessionError) -> SelfRewriteContextSnapshot {
        let cleanEntries = try sanitizeAndValidate(snapshot.entries, privateStrings: privateStrings)
        let cleanNotes = snapshot.workingNotes.isEmpty
            ? ""
            : try sanitizeAndValidate(
                [EditSessionTranscriptEntry(turnIndex: -1, role: "editor", content: snapshot.workingNotes)],
                privateStrings: privateStrings
            )[0].content
        let cleanTask = try sanitizeAndValidate(
            [EditSessionTranscriptEntry(turnIndex: -1, role: "system", content: snapshot.taskDescription)],
            privateStrings: privateStrings
        )[0].content
        var cleaned = SelfRewriteContextSnapshot(
            baseModelFingerprint: snapshot.baseModelFingerprint,
            budget: snapshot.budget,
            entries: cleanEntries
        )
        cleaned.workingNotes = cleanNotes
        cleaned.appliedPrograms = snapshot.appliedPrograms
        cleaned.passLog = snapshot.passLog
        cleaned.taskDescription = cleanTask
        cleaned.practiceIds = snapshot.practiceIds
        cleaned.turnIndex = snapshot.turnIndex
        cleaned.elapsedSeconds = snapshot.elapsedSeconds
        cleaned.timeUp = snapshot.timeUp
        return cleaned
    }

    public static func sanitizeCompactedContext(
        _ context: SelfRewriteCompactedContext,
        privateStrings: Set<String> = []
    ) throws(SelfRewriteSessionError) -> SelfRewriteCompactedContext {
        let cleanSystem = try sanitizeAndValidate(
            [EditSessionTranscriptEntry(turnIndex: -1, role: "system", content: context.systemPrompt)],
            privateStrings: privateStrings
        )[0].content
        let cleanEntries = try sanitizeAndValidate(context.entries, privateStrings: privateStrings)
        return SelfRewriteCompactedContext(
            systemPrompt: cleanSystem,
            entries: cleanEntries,
            wasCompacted: context.wasCompacted,
            estimatedTokens: context.estimatedTokens,
            isFinalTurn: context.isFinalTurn
        )
    }
}
