import Foundation

public struct IntrospectRequest: Sendable, Codable, Equatable {
    public static let steps = 1...32
    public static let budgets = 200...20_000
    public static let contextBudgets = 256...128_000

    public var goal: String
    public var maxSteps = 8
    public var allowInterventions = false
    public var resultBudget = 2_000
    public var maxContextTokens = 20_480

    public init(goal: String, maxSteps: Int = 8, allowInterventions: Bool = false) {
        self.goal = goal
        self.maxSteps = maxSteps
        self.allowInterventions = allowInterventions
    }
}

public struct IntrospectStep: Sendable, Codable, Equatable {
    public var text: String
    public var tool: String?
    public var arguments: String?
    public var result: String?

    public init(text: String, tool: String? = nil, arguments: String? = nil, result: String? = nil) {
        self.text = text
        self.tool = tool
        self.arguments = arguments
        self.result = result
    }
}

public struct Hypothesis: Sendable, Codable, Equatable {
    public var statement: String
    public var test: String
    public var outcome: String
    public var evidenceState: BelnapState

    public init(
        statement: String,
        test: String = "",
        outcome: String = "",
        evidenceState: BelnapState? = nil
    ) {
        self.statement = statement
        self.test = test
        self.outcome = outcome
        self.evidenceState = evidenceState ?? Self.classifyOutcome(outcome)
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let statement = try container.decode(String.self, forKey: .statement)
        let test = try container.decodeIfPresent(String.self, forKey: .test) ?? ""
        let outcome = try container.decodeIfPresent(String.self, forKey: .outcome) ?? ""
        let state = try container.decodeIfPresent(BelnapState.self, forKey: .evidenceState)
        self.init(statement: statement, test: test, outcome: outcome, evidenceState: state)
    }

    enum CodingKeys: String, CodingKey {
        case statement, test, outcome, evidenceState
    }
}

public struct IntrospectReport: Sendable, Codable, Equatable {
    public enum Stop: String, Sendable, Codable {
        case answered, maxSteps, repeatedCall, failed
    }

    public var goal: String
    public var steps: [IntrospectStep] = []
    public var hypotheses: [Hypothesis] = []
    public var workingNotes: String = ""
    public var compactionCount: Int = 0
    public var answer: String?
    public var stop = Stop.maxSteps
    public var undone: [OverlayID] = []
    public var failure: String?
    public var cleanupFailure: String?

    public init(goal: String) {
        self.goal = goal
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.goal = try container.decode(String.self, forKey: .goal)
        self.steps = try container.decodeIfPresent([IntrospectStep].self, forKey: .steps) ?? []
        self.hypotheses = try container.decodeIfPresent([Hypothesis].self, forKey: .hypotheses) ?? []
        self.workingNotes = try container.decodeIfPresent(String.self, forKey: .workingNotes) ?? ""
        self.compactionCount = try container.decodeIfPresent(Int.self, forKey: .compactionCount) ?? 0
        self.answer = try container.decodeIfPresent(String.self, forKey: .answer)
        self.stop = try container.decodeIfPresent(Stop.self, forKey: .stop) ?? .maxSteps
        self.undone = try container.decodeIfPresent([OverlayID].self, forKey: .undone) ?? []
        self.failure = try container.decodeIfPresent(String.self, forKey: .failure)
        self.cleanupFailure = try container.decodeIfPresent(String.self, forKey: .cleanupFailure)
    }

    enum CodingKeys: String, CodingKey {
        case goal, steps, hypotheses, workingNotes, compactionCount, answer, stop, undone, failure, cleanupFailure
    }

    public static func reduceHypotheses(_ reports: [IntrospectReport]) -> [Hypothesis] {
        Hypothesis.reduceRuns(reports.map(\.hypotheses))
    }
}

public struct Introspector: Sendable {
    public typealias Run = @Sendable (ToolCallOutput, any ModelResearch) async throws(BasaltError) -> String

    static let maxTokens = 1_024
    static let instructions = """
        You are the model being served, and you are studying yourself with X-ray tools that read your own weights, \
        activations, attention and prompt cache. Work towards the user's goal one tool call at a time. \
        Before each call, write the hypothesis it tests in exactly this format, one field per line:
        Hypothesis: <one sentence>
        Test: <the tool call and what result would confirm or refute it>
        Outcome: <confirmed, refuted or open, with the numbers that decide it>
        Restate a hypothesis with its outcome once a result decides it. Never repeat a call you already made. \
        Write concise takeaways after Notes: <summary> so working memory persists if history compacts. \
        When you can answer the goal, reply without a tool call: list every hypothesis with its outcome, then the answer.
        """

    let orchestrator: any ModelOrchestrating
    let tools: [ToolDefinition]
    let journal: URL?
    let run: Run

    public init(orchestrator: any ModelOrchestrating, tools: [ToolDefinition], journal: URL? = OverlayRegistry.defaultJournal, run: @escaping Run) {
        self.orchestrator = orchestrator
        self.tools = tools
        self.journal = journal
        self.run = run
    }

    public func introspect(_ request: IntrospectRequest) async throws(BasaltError) -> IntrospectReport {
        let before = Set(try await orchestrator.research { model in await model.overlays() }.map(\.id))
        let outcome: Result<IntrospectReport, BasaltError>
        do throws(BasaltError) {
            outcome = .success(try await loop(request, protected: before))
        } catch {
            outcome = .failure(error)
        }
        let cleanup = await withTaskCancellationShield { await undoOverlays(except: before) }
        var report = try outcome.get()
        (report.undone, report.cleanupFailure) = cleanup
        return report
    }

    func loop(_ request: IntrospectRequest, protected: Set<OverlayID> = []) async throws(BasaltError) -> IntrospectReport {
        var report = IntrospectReport(goal: request.goal)
        var messages = [ChatMessageInput(role: .system, text: Self.instructions), ChatMessageInput(role: .user, text: request.goal)]
        var made: Set<String> = []
        for stepIndex in 0 ..< request.maxSteps {
            guard !Task.isCancelled else { throw .cancelled }
            let compacted = Self.compactMessagesIfNeeded(
                messages: messages,
                report: report,
                request: request,
                stepIndex: stepIndex
            )
            if compacted.didCompact {
                messages = compacted.messages
                report.compactionCount += 1
            }
            let response: GenerationResponse
            do throws(BasaltError) {
                response = try await orchestrator.generate(request: generation(request.goal, messages))
            } catch {
                if Task.isCancelled { throw error }
                (report.stop, report.failure) = (.failed, error.localizedDescription)
                return report
            }
            Hypothesis.merge(Hypothesis.parse(response.generatedText), into: &report.hypotheses)
            Self.updateWorkingNotes(from: response.generatedText, into: &report.workingNotes)
            guard let call = response.toolCalls?.first else {
                let step = IntrospectStep(text: response.generatedText)
                report.steps.append(step)
                await record(report.steps.count, step)
                report.answer = response.generatedText
                report.stop = .answered
                return report
            }
            var step = IntrospectStep(text: response.generatedText, tool: call.name, arguments: call.arguments)
            let repeated = !made.insert(Self.key(call)).inserted
            if !repeated { step.result = Self.compactToolResult(try await execute(call, protected: protected), to: request.resultBudget) }
            report.steps.append(step)
            await record(report.steps.count, step)
            if repeated {
                report.stop = .repeatedCall
                return report
            }
            messages.append(ChatMessageInput(role: .assistant, text: response.generatedText, toolCalls: [call]))
            messages.append(ChatMessageInput(role: .tool, text: step.result ?? "", toolCallId: call.id, toolName: call.name))
        }
        return report
    }

    func generation(_ goal: String, _ messages: [ChatMessageInput]) -> GenerationRequest {
        var request = GenerationRequest(prompt: goal, maxTokens: Self.maxTokens, temperature: 0, tools: tools, messages: messages)
        request.toolChoice = ToolChoice(parallel: false)
        request.enableThinking = false
        request.cacheKey = "introspect"
        return request.withOrigin(RequestOrigin(source: "introspect", endpoint: "introspect", stream: false))
    }

    func execute(_ call: ToolCallOutput, protected: Set<OverlayID> = []) async throws(BasaltError) -> String {
        guard tools.contains(where: { $0.name == call.name }) else {
            return "error: \(call.name) is not one of the tools offered in this session"
        }
        if call.name == "overlay_undo" {
            guard let id = Self.overlayID(call) else {
                return "error: overlay_undo requires a valid integer id"
            }
            if protected.contains(id) {
                return "error: overlay \(id.rawValue) existed before this introspection; only overlays made during it can be undone"
            }
        }
        let run = self.run
        do throws(BasaltError) {
            return try await orchestrator.research { model throws(BasaltError) in try await run(call, model) }
        } catch {
            guard !Task.isCancelled else { throw error }
            return "error: \(error.localizedDescription)"
        }
    }

    func undoOverlays(except kept: Set<OverlayID>) async -> ([OverlayID], String?) {
        do throws(BasaltError) {
            return try await orchestrator.research { model in
                var undone: [OverlayID] = []
                var failures: [String] = []
                for overlay in await model.overlays() where !kept.contains(overlay.id) {
                    do throws(BasaltError) {
                        try await model.undo(overlay.id)
                        undone.append(overlay.id)
                    } catch {
                        failures.append("overlay \(overlay.id.rawValue): \(error.localizedDescription)")
                    }
                }
                return (undone, failures.isEmpty ? nil : failures.joined(separator: "; "))
            }
        } catch {
            BasaltLogger(module: "Introspector").warn("Overlays made during introspection were not undone: \(error.localizedDescription)")
            return ([], "the cleanup was refused: \(error.localizedDescription); overlays made during the loop expire at their TTL")
        }
    }

    static func overlayID(_ call: ToolCallOutput) -> OverlayID? {
        let repaired = ToolCallRepairer.repairJSON(call.arguments) ?? call.arguments
        let arguments = (try? JSONSerialization.jsonObject(with: Data(repaired.utf8))) as? [String: Any]
        return (arguments?["id"] as? Int).map { OverlayID($0) }
    }

    func record(_ index: Int, _ step: IntrospectStep) async {
        let now = Date()
        let model = await orchestrator.currentModelId
        let call = step.tool.map { "\($0)(\(step.arguments ?? "")) → \(String((step.result ?? "not run: repeated").prefix(200)))" }
        let description = "\(model) step \(index): \(call ?? "answer: \(step.text.prefix(200))")"
        do {
            try OverlayRegistry(journal: journal).record(
                "introspect", OverlayInfo(id: OverlayID(index), description: description, createdAt: now), at: now, fingerprint: "introspect")
        } catch {
            BasaltLogger(module: "Introspector").warn("The experiment journal was not written: \(error)")
        }
    }

    static func key(_ call: ToolCallOutput) -> String {
        let normalized = (try? JSONSerialization.jsonObject(with: Data(call.arguments.utf8)))
            .flatMap { try? JSONSerialization.data(withJSONObject: $0, options: .sortedKeys) }
            .map { String(decoding: $0, as: UTF8.self) }
        return call.name + (normalized ?? call.arguments.filter { !$0.isWhitespace })
    }

    static func truncated(_ text: String, to budget: Int) -> String {
        compactToolResult(text, to: budget)
    }
}

extension Hypothesis {
    public static func classifyOutcome(_ outcome: String) -> BelnapState {
        let words = outcome.lowercased().split { !$0.isLetter }.map(String.init)
        guard !words.isEmpty else { return .neither }
        let positiveTerms: Set<String> = ["confirmed", "confirm", "confirms", "supported", "supports", "proven", "verified", "true"]
        let negativeTerms: Set<String> = ["refuted", "refute", "refutes", "falsified", "disproved", "disproven", "contradicted", "false"]
        let bothTerms: Set<String> = ["conflicted", "contradictory", "both"]
        var supported = false
        var refuted = false
        for (index, word) in words.enumerated() {
            let negated = index > 0 && (words[index - 1] == "not" || words[index - 1] == "never")
            if bothTerms.contains(word) && !negated {
                supported = true
                refuted = true
            } else if positiveTerms.contains(word) {
                if negated { refuted = true } else { supported = true }
            } else if negativeTerms.contains(word) {
                if negated { supported = true } else { refuted = true }
            }
        }
        return BelnapState.from(supported: supported, refuted: refuted)
    }

    public func infoJoin(_ other: Hypothesis) -> Hypothesis {
        let joinedState = evidenceState.infoJoin(other.evidenceState)
        let joinedTest = Self.joinClauses(test, other.test)
        let joinedOutcome: String
        switch (evidenceState == .neither, other.evidenceState == .neither) {
        case (true, false):
            joinedOutcome = other.outcome.isEmpty ? outcome : other.outcome
        case (false, true):
            joinedOutcome = outcome.isEmpty ? other.outcome : outcome
        case (true, true), (false, false):
            joinedOutcome = Self.joinClauses(outcome, other.outcome)
        }
        return Hypothesis(
            statement: statement,
            test: joinedTest,
            outcome: joinedOutcome,
            evidenceState: joinedState
        )
    }

    public static func reduceRuns(_ runs: [[Hypothesis]]) -> [Hypothesis] {
        var byStatement: [String: Hypothesis] = [:]
        for run in runs {
            for hypothesis in run {
                if let existing = byStatement[hypothesis.statement] {
                    byStatement[hypothesis.statement] = existing.infoJoin(hypothesis)
                } else {
                    byStatement[hypothesis.statement] = hypothesis
                }
            }
        }
        return byStatement.keys.sorted().compactMap { byStatement[$0] }
    }

    static func parse(_ text: String) -> [Hypothesis] {
        var found: [Hypothesis] = []
        for line in text.split(whereSeparator: \.isNewline) {
            guard case let (key, value)? = field(line) else { continue }
            if key.hasPrefix("hypothes") || key.hasPrefix("statement") {
                if !value.isEmpty { found.append(Hypothesis(statement: value)) }
            } else if !found.isEmpty, key.hasPrefix("test") {
                found[found.count - 1].test = value
            } else if !found.isEmpty, key.hasPrefix("outcome") || key.hasPrefix("result") {
                found[found.count - 1].outcome = value
                found[found.count - 1].evidenceState = classifyOutcome(value)
            } else if !found.isEmpty, key.hasPrefix("evidence"), let state = BelnapState(rawValue: value.lowercased()) {
                found[found.count - 1].evidenceState = state
            }
        }
        return found
    }

    static func merge(_ new: [Hypothesis], into all: inout [Hypothesis]) {
        for hypothesis in new {
            if let index = all.firstIndex(where: { $0.statement == hypothesis.statement }) {
                all[index] = all[index].infoJoin(hypothesis)
            } else {
                all.append(hypothesis)
            }
        }
    }

    private static func joinClauses(_ lhs: String, _ rhs: String) -> String {
        if lhs.isEmpty { return rhs }
        if rhs.isEmpty || lhs == rhs { return lhs }
        let clauses = Set(
            (lhs.split(separator: ";") + rhs.split(separator: ";"))
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }
        )
        return clauses.sorted().joined(separator: "; ")
    }

    private static func field(_ line: Substring) -> (key: String, value: String)? {
        let start = line.drop { " \t-*#>•.)".contains($0) || $0.isNumber }
        guard let colon = start.firstIndex(of: ":") else { return nil }
        let decoration = CharacterSet.whitespaces.union(CharacterSet(charactersIn: "*_`"))
        let key = start[..<colon].trimmingCharacters(in: decoration).lowercased()
        let value = start[start.index(after: colon)...].trimmingCharacters(in: decoration)
        return (key, value)
    }
}
