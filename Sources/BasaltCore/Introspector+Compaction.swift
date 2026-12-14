import Foundation

extension Introspector {
    public static func compactToolResult(_ text: String, to budget: Int) -> String {
        guard text.count > budget else { return text }
        let safeBudget = max(64, budget)
        if let summarized = IntrospectorJSONSummary.compact(text, budget: safeBudget) {
            return summarized
        }
        return "\(text.prefix(safeBudget))… [truncated \(text.count - safeBudget) characters]"
    }

    public static func updateWorkingNotes(from reply: String, into currentNotes: inout String) {
        let lines = reply.split(whereSeparator: \.isNewline)
        var captured: [String] = []
        for raw in lines {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            let stripped = trimmed
                .replacingOccurrences(of: "**", with: "")
                .replacingOccurrences(of: "*", with: "")
            for prefix in ["Notes:", "Note:", "notes:", "note:"] {
                if stripped.hasPrefix(prefix) {
                    let body = stripped.dropFirst(prefix.count).trimmingCharacters(in: .whitespacesAndNewlines)
                    if !body.isEmpty {
                        captured.append(String(body))
                    }
                    break
                }
            }
        }
        guard !captured.isEmpty else { return }
        let joined = captured.joined(separator: "; ")
        if currentNotes.isEmpty {
            currentNotes = String(joined.prefix(2_000))
        } else if !currentNotes.contains(joined) {
            let combined = "\(currentNotes)\n\(joined)"
            currentNotes = combined.count > 2_000 ? String(combined.suffix(2_000)) : combined
        }
    }

    public static func compactMessagesIfNeeded(
        messages: [ChatMessageInput],
        report: IntrospectReport,
        request: IntrospectRequest,
        stepIndex: Int
    ) -> (messages: [ChatMessageInput], didCompact: Bool) {
        let cap = max(256, request.maxContextTokens)
        let currentTokens = estimateMessageTokens(messages)
        guard currentTokens > cap else {
            return (messages, false)
        }
        let system = messages.first ?? ChatMessageInput(role: .system, text: Self.instructions)
        let checkpoint = buildCheckpointSummary(
            report: report,
            stepIndex: stepIndex,
            maxSteps: request.maxSteps
        )
        var reset: [ChatMessageInput] = [
            system,
            ChatMessageInput(role: .user, text: checkpoint),
        ]
        if let tail = trailingObservationPair(from: messages, maxBodyChars: max(200, cap * 2)) {
            reset.append(contentsOf: tail)
        }
        return (reset, true)
    }

    private static func buildCheckpointSummary(
        report: IntrospectReport,
        stepIndex: Int,
        maxSteps: Int
    ) -> String {
        var lines = [
            "Context reset checkpoint (step \(stepIndex) of \(maxSteps)):",
            "Goal: \(report.goal)",
        ]
        let notes = report.workingNotes.trimmingCharacters(in: .whitespacesAndNewlines)
        if !notes.isEmpty {
            lines.append("WorkingNotes: \(notes)")
        }
        if !report.hypotheses.isEmpty {
            lines.append("ActiveHypotheses (Belnap SIXTEEN_3):")
            for h in report.hypotheses {
                let testPart = h.test.isEmpty ? "" : " | test: \(h.test)"
                let outcomePart = h.outcome.isEmpty ? "" : " | outcome: \(h.outcome)"
                lines.append("- [\(h.evidenceState.rawValue)] \(h.statement)\(testPart)\(outcomePart)")
            }
        }
        if stepIndex + 1 >= maxSteps {
            lines.append("Final step: synthesize confirmed/refuted hypotheses and reply now with your Answer (no tool call).")
        }
        return lines.joined(separator: "\n")
    }

    private static func trailingObservationPair(
        from messages: [ChatMessageInput],
        maxBodyChars: Int
    ) -> [ChatMessageInput]? {
        guard let last = messages.last, last.role == .tool else { return nil }
        let clippedLast = ChatMessageInput(
            role: .tool,
            text: last.text.count > maxBodyChars ? String(last.text.prefix(maxBodyChars)) : last.text,
            toolCallId: last.toolCallId,
            toolName: last.toolName
        )
        if messages.count >= 2 {
            let prev = messages[messages.count - 2]
            if prev.role == .assistant {
                return [prev, clippedLast]
            }
        }
        return [clippedLast]
    }

    private static func estimateMessageTokens(_ messages: [ChatMessageInput]) -> Int {
        messages.reduce(0) { acc, msg in
            acc + SelfRewritePromptFormatter.estimateTokens(msg.text) + 12
        }
    }
}

private enum IntrospectorJSONSummary {
    static func compact(_ text: String, budget: Int) -> String? {
        guard let data = text.data(using: .utf8),
              let rawObj = try? JSONSerialization.jsonObject(with: data),
              rawObj is [String: Any] || rawObj is [Any]
        else {
            return nil
        }
        let suffix = " [compacted \(text.count) characters]"
        let bodyBudget = max(32, budget - suffix.count)
        let summarized = summarizeJSONValue(rawObj, depth: 0, maxArrayItems: 2, maxStringChars: 96)
        guard JSONSerialization.isValidJSONObject(summarized),
              let encodedData = try? JSONSerialization.data(withJSONObject: summarized, options: [.sortedKeys]),
              let encoded = String(data: encodedData, encoding: .utf8)
        else {
            return nil
        }
        if encoded.count <= bodyBudget {
            return "\(encoded)\(suffix)"
        }
        for (maxItems, maxStr) in [(1, 40), (0, 24)] {
            let candidate = summarizeJSONValue(rawObj, depth: 0, maxArrayItems: maxItems, maxStringChars: maxStr)
            if JSONSerialization.isValidJSONObject(candidate),
               let tighterData = try? JSONSerialization.data(withJSONObject: candidate, options: [.sortedKeys]),
               let tighter = String(data: tighterData, encoding: .utf8),
               tighter.count <= bodyBudget {
                return "\(tighter)\(suffix)"
            }
        }
        return "\(encoded.prefix(bodyBudget))… [truncated \(text.count - budget) characters]"
    }

    private static func summarizeJSONValue(
        _ value: Any,
        depth: Int,
        maxArrayItems: Int,
        maxStringChars: Int
    ) -> Any {
        if let dict = value as? [String: Any] {
            var out: [String: Any] = [:]
            let sortedKeys = dict.keys.sorted().prefix(depth == 0 ? 16 : 8)
            for key in sortedKeys {
                if let val = dict[key] {
                    out[key] = summarizeJSONValue(val, depth: depth + 1, maxArrayItems: maxArrayItems, maxStringChars: maxStringChars)
                }
            }
            if dict.count > sortedKeys.count {
                out["_omittedKeys"] = dict.count - sortedKeys.count
            }
            return out
        }
        if let arr = value as? [Any] {
            guard arr.count > maxArrayItems else {
                return arr.map { summarizeJSONValue($0, depth: depth + 1, maxArrayItems: maxArrayItems, maxStringChars: maxStringChars) }
            }
            var head = arr.prefix(maxArrayItems).map {
                summarizeJSONValue($0, depth: depth + 1, maxArrayItems: maxArrayItems, maxStringChars: maxStringChars)
            }
            head.append("...(\(arr.count) total)")
            return head
        }
        if let str = value as? String, str.count > maxStringChars {
            return "\(str.prefix(maxStringChars))...(\(str.count) chars)"
        }
        return value
    }
}
