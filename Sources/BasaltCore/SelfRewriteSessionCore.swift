import Foundation

public enum SelfRewriteSessionError: Error, Sendable, Equatable, CustomStringConvertible {
    case sessionAlreadyEnded(EditSessionPhase)
    case staleEpoch(expected: UInt64, actual: UInt64)
    case noCandidateEdit
    case invalidEditorTurn(String)
    case cloudEditorDisabled
    case privacyFenceViolation(String)
    case invalidEditorSpecifier(String)
    case unapprovedBaseAdapter(path: String, status: EditApprovalStatus)

    public var description: String {
        switch self {
        case .sessionAlreadyEnded(let phase):
            return "self-rewrite session has already ended (\(phase))"
        case .staleEpoch(let expected, let actual):
            return "dropped stale session result (expected epoch \(expected), actual \(actual))"
        case .noCandidateEdit:
            return "cannot submit self-rewrite session with no applied edits"
        case .invalidEditorTurn(let detail):
            return "invalid editor turn: \(detail)"
        case .cloudEditorDisabled:
            return "cloud editor is disabled; pass --allow-cloud-editor explicitly to enable external Gemini surgery"
        case .privacyFenceViolation(let detail):
            return "blocked outbound cloud editor payload: \(detail)"
        case .invalidEditorSpecifier(let value):
            return "invalid editor specifier '\(value)' (expected 'local' or 'cloud:gemini/<model>')"
        case .unapprovedBaseAdapter(let path, let status):
            return "base adapter '\(path)' has approval '\(status.rawValue)'; only 'approved' adapters may be chained"
        }
    }
}

public enum EditSessionPhase: Sendable, Codable, Equatable {
    case running
    case submitted(rationale: String, pairedTest: PairedTestSummary?)
    case withdrawn(rationale: String)
    case exhausted(reason: String)

    public var isTerminal: Bool {
        switch self {
        case .running: false
        case .submitted, .withdrawn, .exhausted: true
        }
    }
}

public enum EditSessionAction: Sendable, Codable, Equatable {
    case describeModel
    case inspectTensor(name: String)
    case measureRoundTrip(tensor: String)
    case summarizeMoERouter(text: String, layers: [Int]?)
    case registerSVD(key: String, tensor: String, iterations: Int?)
    case registerConstant(key: String, values: [Float], shape: [Int]?)
    case registerContrast(
        key: String,
        positiveTexts: [String],
        negativeTexts: [String],
        layer: Int,
        aggregation: ContrastAggregation?
    )
    case registerSlice(key: String, tensor: String, slice: EditTensorSlice)
    case scanOutliers(filter: String?, topK: Int?)
    case readHidden(texts: [String], layers: [Int]?, mode: HiddenReadMode?)
    case applyEdit(EditProgram)
    case undoLastEdit
    case pairedPractice(problemIds: [String], seeds: [UInt64]?)
    case pairedReserved(seeds: [UInt64]?)
    case compareCandidates(candidates: [NamedEditProgram], problemIds: [String], seeds: [UInt64]?)
    case ablateCandidate(program: EditProgram, mode: EditAblationMode?, problemIds: [String], seeds: [UInt64]?)
    case updateNotes(notes: String)
    case submit(rationale: String)
    case withdraw(rationale: String)

    public var summaryLabel: String {
        switch self {
        case .describeModel: "describeModel"
        case .inspectTensor(let name): "inspectTensor(\(name))"
        case .measureRoundTrip(let tensor): "measureRoundTrip(\(tensor))"
        case .summarizeMoERouter(_, let layers): "summarizeMoERouter(layers:\(layers?.count ?? 0))"
        case .registerSVD(let key, let tensor, _): "registerSVD(\(key)<-\(tensor))"
        case .registerConstant(let key, let values, _): "registerConstant(\(key):\(values.count))"
        case .registerContrast(let key, let pos, let neg, let layer, _):
            "registerContrast(\(key) L\(layer) +\(pos.count)/-\(neg.count))"
        case .registerSlice(let key, let tensor, _): "registerSlice(\(key)<-\(tensor))"
        case .scanOutliers(let filter, _): "scanOutliers(\(filter ?? "*"))"
        case .readHidden(let texts, let layers, _): "readHidden(\(texts.count)x\(layers?.count ?? 0))"
        case .applyEdit(let program): "applyEdit(\(program.ops.count) ops)"
        case .undoLastEdit: "undoLastEdit"
        case .pairedPractice(let ids, _): "pairedPractice(\(ids.count))"
        case .pairedReserved: "pairedReserved"
        case .compareCandidates(let candidates, let ids, _): "compareCandidates(\(candidates.count)x\(ids.count))"
        case .ablateCandidate(let program, let mode, let ids, _):
            "ablateCandidate(\(program.ops.count) \(mode?.rawValue ?? "leave_one_out") x\(ids.count))"
        case .updateNotes(let notes): "updateNotes(\(notes.count) chars)"
        case .submit: "submit"
        case .withdraw: "withdraw"
        }
    }
}

public struct EditEditorTurn: Sendable, Codable, Equatable {
    public let rationale: String
    public let action: EditSessionAction
    public let costUSD: Double

    enum CodingKeys: String, CodingKey {
        case rationale
        case action
        case costUSD
    }

    public init(rationale: String, action: EditSessionAction, costUSD: Double = 0) {
        self.rationale = rationale
        self.action = action
        self.costUSD = costUSD
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.rationale = try container.decodeIfPresent(String.self, forKey: .rationale) ?? ""
        self.action = try container.decode(EditSessionAction.self, forKey: .action)
        self.costUSD = try container.decodeIfPresent(Double.self, forKey: .costUSD) ?? 0
    }

    public static let readOnlyActionKeys: [String] = [
        "pairedPractice", "compareCandidates", "ablateCandidate", "registerSVD", "registerConstant", "registerContrast", "registerSlice",
        "scanOutliers", "readHidden", "summarizeMoERouter", "measureRoundTrip",
        "inspectTensor", "describeModel", "updateNotes",
    ]

    public static let knownActionKeys: [String] = [
        "submit", "withdraw", "applyEdit", "undoLastEdit", "pairedReserved",
    ] + readOnlyActionKeys

    public static func stripThinkingBlocks(_ text: String) -> String {
        var result = text
        let delimiters = [
            ("<think>", "</think>"),
            ("<|thought|>", "<|thought|>"),
            ("<thought>", "</thought>"),
            ("<|channel>thought", "<channel|>"),
        ]
        for (open, close) in delimiters {
            while let start = result.range(of: open) {
                if let end = result.range(of: close, range: start.upperBound ..< result.endIndex) {
                    result.removeSubrange(start.lowerBound ..< end.upperBound)
                } else {
                    result.removeSubrange(start.lowerBound ..< result.endIndex)
                }
            }
        }
        let unmatchedClosers = ["</think>", "</thought>", "<channel|>"]
        var latestCloseEnd: String.Index?
        for closer in unmatchedClosers {
            if let range = result.range(of: closer, options: .backwards) {
                if let current = latestCloseEnd {
                    if range.upperBound > current { latestCloseEnd = range.upperBound }
                } else {
                    latestCloseEnd = range.upperBound
                }
            }
        }
        if let cutEnd = latestCloseEnd {
            result.removeSubrange(result.startIndex ..< cutEnd)
        }
        return result
    }

    static func normalizeActionPayload(_ data: Data) -> Data {
        guard var obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { return data }
        if let name = obj["action"] as? String, knownActionKeys.contains(name) {
            obj["action"] = normalizeShorthandAction([name: [String: Any]()], fallbackRationale: obj["rationale"] as? String)
            return (try? JSONSerialization.data(withJSONObject: obj)) ?? data
        }
        if let rawDict = obj["action"] as? [String: Any] {
            let actionDict = normalizeShorthandAction(rawDict, fallbackRationale: obj["rationale"] as? String)
            if actionDict.count > 1 {
                let matched = knownActionKeys.filter { actionDict[$0] != nil }
                let chosen: String?
                if matched.count == 1 {
                    chosen = matched[0]
                } else if matched.count > 1, matched.allSatisfy(readOnlyActionKeys.contains) {
                    chosen = readOnlyActionKeys.first(where: { actionDict[$0] != nil })
                } else {
                    chosen = nil
                }
                if let key = chosen, let value = actionDict[key] {
                    obj["action"] = [key: value]
                    return (try? JSONSerialization.data(withJSONObject: obj)) ?? data
                }
            }
            obj["action"] = actionDict
            return (try? JSONSerialization.data(withJSONObject: obj)) ?? data
        }
        return data
    }

    public static func extractBalancedJSONObjects(from text: String) -> [String] {
        var objects: [String] = []
        var depth = 0
        var inString = false
        var escaped = false
        var startIndex: String.Index?
        for idx in text.indices {
            let ch = text[idx]
            if escaped {
                escaped = false
                continue
            }
            if inString {
                if ch == "\\" { escaped = true } else if ch == "\"" { inString = false }
                continue
            }
            if depth > 0, ch == "\"" {
                inString = true
            } else if ch == "{" {
                if depth == 0 { startIndex = idx }
                depth += 1
            } else if ch == "}" && depth > 0 {
                depth -= 1
                if depth == 0, let start = startIndex {
                    objects.append(String(text[start ... idx]))
                    startIndex = nil
                }
            }
        }
        return objects
    }

    public static func parseJSON(from content: String) throws(SelfRewriteSessionError) -> EditEditorTurn {
        let cleaned = stripThinkingBlocks(content).trimmingCharacters(in: .whitespacesAndNewlines)
        let candidates = extractBalancedJSONObjects(from: cleaned)
        let decoder = JSONDecoder()
        var lastError: (any Error)?
        for candidate in candidates.reversed() {
            if let data = candidate.data(using: .utf8) {
                do {
                    return try decoder.decode(EditEditorTurn.self, from: normalizeActionPayload(data))
                } catch {
                    lastError = error
                }
            }
        }
        guard let fallbackData = cleaned.data(using: .utf8) else {
            throw .invalidEditorTurn("response is not valid UTF-8 JSON")
        }
        do {
            return try decoder.decode(EditEditorTurn.self, from: normalizeActionPayload(fallbackData))
        } catch {
            throw .invalidEditorTurn("could not decode EditEditorTurn JSON: \(lastError ?? error)")
        }
    }
}

public enum SelfRewritePromptFormatter {
    public static func systemPrompt(budget: SelfRewriteBudget) -> String {
        """
        You are a weight-surgery editor operating strictly through symbolic handles and aggregate stats on a copy-on-write WeightCopy.
        Respond with ONLY one JSON object matching EditEditorTurn: {"rationale":"brief reason","action":<Action>,"costUSD":0}.
        Valid <Action> shapes:
        - {"describeModel":{}}
        - {"inspectTensor":{"name":"<tensor>"}}
        - {"measureRoundTrip":{"tensor":"<tensor>"}}
        - {"summarizeMoERouter":{"text":"<probe>","layers":[0]}}
        - {"registerSVD":{"key":"<k>","tensor":"<tensor>","iterations":6}}
        - {"registerConstant":{"key":"<k>","values":[0.5],"shape":[1]}}
        - {"registerContrast":{"key":"<k>","positiveTexts":["..."],"negativeTexts":["..."],"layer":0,"aggregation":"last_token"}}
        - {"registerSlice":{"key":"<k>","tensor":"<tensor>","slice":{"start":0,"count":4}}}
        - {"scanOutliers":{"filter":"norm","topK":10}}
        - {"readHidden":{"texts":["..."],"layers":[0,1],"mode":{"periodicityLag":{"lastK":32,"maxLag":16}}}}
        - {"applyEdit":{"_0":{"format_version":1,"session_id":"s","base_model_fingerprint":"","approval":"pending","ops":[{"op":"clip","tensor":"<t>","factor":1.5}]}}}
        - {"undoLastEdit":{}}
        - {"pairedPractice":{"problemIds":["id1"],"seeds":[42]}}
        - {"compareCandidates":{"candidates":[{"name":"c1","program":{...}}],"problemIds":["id1"],"seeds":[42]}}
        - {"ablateCandidate":{"program":{...},"mode":"leave_one_out","problemIds":["id1"],"seeds":[42]}}
        - {"pairedReserved":{"seeds":[42]}}
        - {"updateNotes":{"notes":"<concise findings kept across context resets>"}}
        - {"submit":{"rationale":"why"}}
        - {"withdraw":{"rationale":"why"}}
        Supported EditOp kinds: clip(tensor,factor), rank1_damp(module,vector_key,alpha) [uses 1 registered SVD or contrast key on module path without '.weight'], rank1(module,output_key,input_key,scale) [needs 2 registered keys], shift(tensor,start,count,value_key), shift_matched(pattern,start,count,value_key), rows(tensor,row_indices,values_key).
        Rules: call describeModel at most once; never repeat an already completed action; maintain concise findings with updateNotes so nothing is lost on context resets; use exact '.weight' tensor names for inspectTensor/measureRoundTrip/registerSVD/clip and module path (no '.weight') with a registered SVD key for rank1_damp; run pairedPractice before submitting or withdrawing.
        Remaining budget: forwardPasses=\(budget.remainingForwardPasses), toolCalls=\(budget.remainingToolCalls), reservedTests=\(budget.remainingReservedTests).
        """
    }

    public static let maxObservationChars = 2400
    public static let maxPromptEntries = 16

    public static func compactObservation(_ text: String, limit: Int = maxObservationChars) -> String {
        guard text.count > limit, limit > 500 else { return text }
        let head = text.prefix(limit - 450)
        let tail = text.suffix(350)
        return "\(head) ... [truncated \(text.count) chars] ... \(tail)"
    }

    public static func windowedEntries(
        _ entries: [EditSessionTranscriptEntry],
        limit: Int = maxPromptEntries
    ) -> [EditSessionTranscriptEntry] {
        let cap = max(3, limit)
        guard entries.count > cap else { return entries }
        let headCount = 2
        let tailCount = cap - headCount
        let dropped = entries.count - cap
        let marker = EditSessionTranscriptEntry(
            turnIndex: -1,
            role: "tool",
            content: "[... \(dropped) earlier transcript entries omitted ...]"
        )
        return Array(entries.prefix(headCount)) + [marker] + Array(entries.suffix(tailCount))
    }

    private static func formatEntry(_ entry: EditSessionTranscriptEntry) -> String {
        let role = entry.role == "editor" ? "assistant" : "user"
        let body = entry.role == "tool" ? compactObservation(entry.content) : entry.content
        return "\(role): \(body)"
    }

    public static func formatSinglePrompt(
        entries: [EditSessionTranscriptEntry],
        budget: SelfRewriteBudget,
        practiceIds: [String] = []
    ) -> String {
        var snapshot = SelfRewriteContextSnapshot(budget: budget, entries: entries)
        snapshot.practiceIds = practiceIds
        return formatCompactedPrompt(snapshot: snapshot).prompt
    }
}

public struct EditSessionTranscriptEntry: Sendable, Codable, Equatable {
    public let turnIndex: Int
    public let role: String
    public let actionSummary: String?
    public let content: String

    enum CodingKeys: String, CodingKey {
        case turnIndex
        case role
        case actionSummary
        case content
    }

    public init(turnIndex: Int, role: String, actionSummary: String? = nil, content: String) {
        self.turnIndex = turnIndex
        self.role = role
        self.actionSummary = actionSummary
        self.content = content
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.turnIndex = try container.decode(Int.self, forKey: .turnIndex)
        self.role = try container.decode(String.self, forKey: .role)
        self.actionSummary = try container.decodeIfPresent(String.self, forKey: .actionSummary)
        self.content = try container.decode(String.self, forKey: .content)
    }
}

public protocol EditSessionEditor: Sendable {
    var editorLabel: String { get }
    func nextTurn(
        transcript: [EditSessionTranscriptEntry],
        remainingBudget: SelfRewriteBudget
    ) async throws -> EditEditorTurn
    func nextTurn(snapshot: SelfRewriteContextSnapshot) async throws -> EditEditorTurn
}

extension EditSessionEditor {
    public func nextTurn(snapshot: SelfRewriteContextSnapshot) async throws -> EditEditorTurn {
        try await nextTurn(transcript: snapshot.entries, remainingBudget: snapshot.budget)
    }
}

public struct SelfRewriteSessionCore: Sendable, Equatable {
    public let sessionId: String
    public let baseModelFingerprint: String
    public private(set) var phase: EditSessionPhase = .running
    public private(set) var epoch: UInt64 = 0
    public var budget: SelfRewriteBudget
    public private(set) var appliedPrograms: [EditProgram] = []
    public private(set) var workingNotes: String = ""
    public private(set) var passLog: [PassSummaryEntry] = []
    public private(set) var lastPracticeSummary: PairedTestSummary?
    public private(set) var lastReservedSummary: PairedTestSummary?
    public private(set) var transcript: [EditSessionTranscriptEntry] = []

    public init(
        sessionId: String,
        baseModelFingerprint: String,
        budget: SelfRewriteBudget
    ) {
        self.sessionId = sessionId
        self.baseModelFingerprint = baseModelFingerprint
        self.budget = budget
    }

    public mutating func appendObservation(_ text: String) {
        transcript.append(EditSessionTranscriptEntry(turnIndex: transcript.count, role: "tool", content: text))
    }

    public mutating func beginAction(_ turn: EditEditorTurn) throws -> UInt64 {
        guard case .running = phase else {
            throw SelfRewriteSessionError.sessionAlreadyEnded(phase)
        }
        do {
            try budget.consumeToolCall()
            if turn.costUSD > 0 {
                try budget.consumeCloudCost(usd: turn.costUSD)
            }
        } catch {
            phase = .exhausted(reason: error.description)
            epoch &+= 1
            throw error
        }
        epoch &+= 1
        let summary = turn.rationale.isEmpty ? turn.action.summaryLabel : "[\(turn.action.summaryLabel)] \(turn.rationale)"
        transcript.append(
            EditSessionTranscriptEntry(
                turnIndex: transcript.count,
                role: "editor",
                actionSummary: turn.action.summaryLabel,
                content: summary
            )
        )
        return epoch
    }

    public mutating func completeEdit(program: EditProgram, expectedEpoch: UInt64) throws -> Bool {
        guard expectedEpoch == epoch, case .running = phase else { return false }
        try budget.consumeEditApply()
        appliedPrograms.append(program)
        return true
    }

    public mutating func completeUndo(expectedEpoch: UInt64) -> Bool {
        guard expectedEpoch == epoch, case .running = phase else { return false }
        _ = appliedPrograms.popLast()
        return true
    }

    public mutating func completePractice(summary: PairedTestSummary, expectedEpoch: UInt64) -> Bool {
        guard expectedEpoch == epoch, case .running = phase else { return false }
        lastPracticeSummary = summary
        return true
    }

    public mutating func completeReserved(summary: PairedTestSummary, expectedEpoch: UInt64) -> Bool {
        guard expectedEpoch == epoch, case .running = phase else { return false }
        lastReservedSummary = summary
        return true
    }

    public mutating func completeSubmit(rationale: String, expectedEpoch: UInt64) throws -> EditProgram? {
        guard expectedEpoch == epoch, case .running = phase else { return nil }
        guard let merged = mergedCandidateProgram() else {
            throw SelfRewriteSessionError.noCandidateEdit
        }
        phase = .submitted(rationale: rationale, pairedTest: merged.pairedTest)
        epoch &+= 1
        return merged
    }

    public mutating func completeWithdraw(rationale: String, expectedEpoch: UInt64) -> Bool {
        guard expectedEpoch == epoch, case .running = phase else { return false }
        phase = .withdrawn(rationale: rationale)
        epoch &+= 1
        return true
    }

    public mutating func updateNotes(_ notes: String, expectedEpoch: UInt64) -> Bool {
        guard expectedEpoch == epoch, case .running = phase else { return false }
        workingNotes = notes.trimmingCharacters(in: .whitespacesAndNewlines)
        return true
    }

    public mutating func recordPassSummary(_ entry: PassSummaryEntry, expectedEpoch: UInt64) -> Bool {
        guard expectedEpoch == epoch, case .running = phase else { return false }
        passLog.append(entry)
        return true
    }

    public mutating func markExhausted(reason: String) {
        guard case .running = phase else { return }
        phase = .exhausted(reason: reason)
        epoch &+= 1
    }

    public func mergedCandidateProgram() -> EditProgram? {
        let allOps = appliedPrograms.flatMap(\.ops)
        guard !allOps.isEmpty else { return nil }
        let scope = appliedPrograms.compactMap(\.targetScope).last
        let maxAlpha = appliedPrograms.compactMap(\.maxAlpha).max()
        return EditProgram(
            sessionId: sessionId,
            baseModelFingerprint: baseModelFingerprint,
            approval: .pending,
            pairedTest: lastReservedSummary ?? lastPracticeSummary,
            ops: allOps
        ).withPolicy(targetScope: scope, maxAlpha: maxAlpha)
    }
}

public enum CloudPrivacyFence {
    public static let maxInlineNumericTokens = 64
    private static let forbiddenPathSubstrings = [
        "/Users/", "/private/", "/Volumes/", "/home/", ".safetensors",
    ]

    public static func sanitizeAndValidate(
        _ entries: [EditSessionTranscriptEntry],
        privateStrings: Set<String> = []
    ) throws(SelfRewriteSessionError) -> [EditSessionTranscriptEntry] {
        var sanitized: [EditSessionTranscriptEntry] = []
        sanitized.reserveCapacity(entries.count)
        for entry in entries {
            let redactedContent = SecretRedactor.redact(entry.content)
            try verifyNoLeakage(redactedContent, privateStrings: privateStrings)
            let redactedSummary: String?
            if let summary = entry.actionSummary {
                let cleanedSummary = SecretRedactor.redact(summary)
                try verifyNoLeakage(cleanedSummary, privateStrings: privateStrings)
                redactedSummary = cleanedSummary
            } else {
                redactedSummary = nil
            }
            sanitized.append(EditSessionTranscriptEntry(
                turnIndex: entry.turnIndex,
                role: entry.role,
                actionSummary: redactedSummary,
                content: redactedContent
            ))
        }
        return sanitized
    }

    private static func verifyNoLeakage(
        _ text: String,
        privateStrings: Set<String>
    ) throws(SelfRewriteSessionError) {
        for forbidden in forbiddenPathSubstrings where text.range(of: forbidden, options: .caseInsensitive) != nil {
            throw .privacyFenceViolation("outbound text contains forbidden path or checkpoint token '\(forbidden)'")
        }
        for secret in privateStrings where secret.count >= 16 && text.contains(secret) {
            throw .privacyFenceViolation("outbound text contains reserved benchmark content")
        }
        if exceedsInlineFloatLimit(text) {
            throw .privacyFenceViolation("outbound text contains inline numeric array exceeding \(maxInlineNumericTokens) elements")
        }
    }

    private static func exceedsInlineFloatLimit(_ text: String) -> Bool {
        var depth = 0
        var numericRun = 0
        var token = ""
        for ch in text {
            if ch == "[" {
                if depth == 0 {
                    numericRun = 0
                    token.removeAll(keepingCapacity: true)
                } else if flushNumericToken(&token, run: &numericRun) {
                    return true
                }
                depth += 1
            } else if ch == "]" {
                if depth > 0, flushNumericToken(&token, run: &numericRun) { return true }
                depth = max(0, depth - 1)
                if depth == 0 { numericRun = 0 }
            } else if depth > 0 {
                if ch == "," || ch.isWhitespace {
                    if flushNumericToken(&token, run: &numericRun) { return true }
                } else {
                    token.append(ch)
                }
            }
        }
        return false
    }

    private static func flushNumericToken(_ token: inout String, run: inout Int) -> Bool {
        defer { token.removeAll(keepingCapacity: true) }
        guard !token.isEmpty else { return false }
        if Double(token) != nil {
            run += 1
            return run > maxInlineNumericTokens
        }
        run = 0
        return false
    }
}
