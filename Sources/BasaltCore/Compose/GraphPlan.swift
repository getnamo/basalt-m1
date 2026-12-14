import Foundation

public enum GraphStepStatus: String, Sendable, Codable, Equatable {
    case ok
    case skipped
    case failed
    case timeout
    case cancelled
}

public struct GraphStepOutput: Sendable, Codable, Equatable {
    public var text: String?
    public var json: GraphValue?
    public var decision: SystemOneResponse?
    public var epistemic: EpistemicGateDecision?
    public var approval: HITLApprovalDecision?
    public var answers: [String: PipelineAnswer]?
    public var perceived: PipelinePerceived?
    public var system2: PipelineSystem2?

    public init(
        text: String? = nil,
        json: GraphValue? = nil,
        decision: SystemOneResponse? = nil,
        epistemic: EpistemicGateDecision? = nil,
        approval: HITLApprovalDecision? = nil
    ) {
        self.text = text
        self.json = json
        self.decision = decision
        self.epistemic = epistemic
        self.approval = approval
    }

    public var stringValue: String {
        if let text { return text }
        if let json { return json.asText }
        if let system2 { return system2.text }
        if let approval { return approval.approved ? "approved" : "rejected" }
        if let decision {
            return decision.answers.keys.sorted().compactMap { key in
                guard let ans = decision.answers[key] else { return nil }
                if let choice = ans.choice { return "\(key)=\(choice)" }
                if let noul = ans.noul { return "\(key)=\(String(format: "%.2f", noul))" }
                if let score = ans.score { return "\(key)=\(String(format: "%.2f", score))" }
                return nil
            }.joined(separator: ", ")
        }
        return ""
    }

    public func resolvePath(_ field: String) -> String? {
        if field == "text" { return text ?? system2?.text }
        if let json, let resolved = resolveJSONPath(field, in: json) {
            return resolved.asText
        }
        if let approval {
            if field == "approved" { return approval.approved ? "true" : "false" }
            if field == "status" { return approval.approved ? "approved" : "rejected" }
            if field == "reason" { return approval.reason }
            if field == "reviewer" { return approval.reviewer }
        }
        if let decision, let answer = decision.answers[field] {
            return answer.choice ?? answer.noul.map { $0 >= 0.5 ? "true" : "false" } ?? answer.score.map { String($0) }
        }
        return nil
    }

    private func resolveJSONPath(_ path: String, in root: GraphValue) -> GraphValue? {
        var current: GraphValue = root
        for segment in path.split(separator: ".") {
            let key = String(segment)
            switch current {
            case .object(let map):
                guard let next = map[key] else { return nil }
                current = next
            case .array(let items):
                guard let idx = Int(key), items.indices.contains(idx) else { return nil }
                current = items[idx]
            default:
                return nil
            }
        }
        return current
    }
}

public struct GraphStepReceipt: Sendable, Codable, Equatable {
    public var id: String
    public var index: Int
    public var type: GraphStepType
    public var status: GraphStepStatus
    public var attempt: Int
    public var error: String?
    public var ms = 0
    public var model: String?
    public var tokens = 0
    public var confidence: Double?
    public var escalated: Bool?
    public var route: Int?
    public var rule: String?
    public var cost: Double?
    public var skipped: [String]?
    public var stageReceipts: [PipelineStageReceipt]?
    public var nestedSteps: [GraphStepReceipt]?
    public var modelCalls = 0

    public init(
        id: String,
        index: Int,
        type: GraphStepType,
        status: GraphStepStatus,
        attempt: Int = 1,
        error: String? = nil
    ) {
        self.id = id
        self.index = index
        self.type = type
        self.status = status
        self.attempt = attempt
        self.error = error
    }

    public func withMetrics(
        ms: Int = 0,
        model: String? = nil,
        tokens: Int = 0,
        cost: Double? = nil,
        modelCalls: Int = 0
    ) -> GraphStepReceipt {
        var copy = self
        copy.ms = ms
        copy.model = model
        copy.tokens = tokens
        copy.cost = cost
        copy.modelCalls = modelCalls
        return copy
    }

    enum CodingKeys: String, CodingKey {
        case id, index, type, status, attempt, error, ms, model, tokens
        case confidence, escalated, route, rule, cost, skipped
        case stageReceipts = "stage_receipts"
        case nestedSteps = "nested_steps"
        case modelCalls = "model_calls"
    }
}

public struct GraphInput: Sendable {
    public var attachments: [PipelineAttachment]
    public var text: String?
    public var questions: [String: SystemOneQuestion]
    public var task: String?
    public var pages: String?
    public var seed: UInt64?

    public init(
        attachments: [PipelineAttachment] = [],
        text: String? = nil,
        questions: [String: SystemOneQuestion] = [:],
        task: String? = nil,
        pages: String? = nil,
        seed: UInt64? = nil
    ) {
        self.attachments = attachments
        self.text = text
        self.questions = questions
        self.task = task
        self.pages = pages
        self.seed = seed
    }

    public init(pipeline request: PipelineRequest) {
        self.init(
            attachments: request.attachments,
            text: request.text,
            questions: request.questions,
            task: request.task,
            pages: request.pages,
            seed: request.seed
        )
    }

    public func validated() throws(BasaltError) -> GraphInput {
        guard attachments.count <= PipelineRequest.maxAttachments else {
            throw .invalidRequestStructure(details: "graph: at most \(PipelineRequest.maxAttachments) attachments are allowed")
        }
        guard PipelineRunnerChecks.audioSeconds(attachments) <= AudioClip.maxSeconds else {
            throw .invalidRequestStructure(details: "graph: audio attachments exceed \(Int(AudioClip.maxSeconds)) s")
        }
        if let text, text.count > SystemOneCore.maxStateCharacters {
            throw .invalidRequestStructure(details: "graph: text exceeds \(SystemOneCore.maxStateCharacters) characters")
        }
        if let task, task.count > SystemOneCore.maxStateCharacters {
            throw .invalidRequestStructure(details: "graph: task exceeds \(SystemOneCore.maxStateCharacters) characters")
        }
        guard questions.count <= SystemOneCore.maxQuestions else {
            throw .invalidRequestStructure(details: "graph: at most \(SystemOneCore.maxQuestions) questions")
        }
        for (name, question) in questions {
            guard !name.trimmingCharacters(in: .whitespaces).isEmpty else {
                throw .invalidRequestStructure(details: "graph: question IDs cannot be blank")
            }
            try SystemOneCore.validate(question, name: name)
        }
        if let pages { _ = try OCRPageSelection(pages) }
        return self
    }
}

private enum PipelineRunnerChecks {
    static func audioSeconds(_ attachments: [PipelineAttachment]) -> Double {
        attachments.reduce(0) { total, attachment in
            guard case .audio(let clip) = attachment else { return total }
            return total + Double(clip.samples.count) / AudioClip.sampleRate
        }
    }
}

public struct GraphRunResponse: Sendable, Codable, Equatable {
    public var graph: String
    public var outputStep: String
    public var output: GraphStepOutput?
    public var steps: [GraphStepReceipt]
    public var ms: Int
    public var cancelled: Bool
    public var error: String?
    public var pipelineResponse: PipelineResponse?

    public init(
        graph: String,
        outputStep: String,
        output: GraphStepOutput?,
        steps: [GraphStepReceipt],
        ms: Int,
        cancelled: Bool = false
    ) {
        self.graph = graph
        self.outputStep = outputStep
        self.output = output
        self.steps = steps
        self.ms = ms
        self.cancelled = cancelled
    }

    enum CodingKeys: String, CodingKey {
        case graph, output, steps, ms, cancelled, error
        case outputStep = "output_step"
        case pipelineResponse = "pipeline_response"
    }
}
