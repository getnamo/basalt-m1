import BasaltCore
import Foundation

extension MCPToolCatalog {
    static let rubricValidateDescriptor = MCPToolDescriptor(
        name: "rubric_validate",
        description: "Validate a declarative weighted Auto-Rubric JSON schema and its criterion weights and parameters.",
        inputSchema: ResearchTool.object([
            "rubric": ["type": "object", "description": "Declarative RubricDefinition object"],
            "rubricJSON": ["type": "string", "description": "Alternative JSON string encoding a RubricDefinition"],
        ])
    )

    static let rubricScoreDescriptor = MCPToolDescriptor(
        name: "rubric_score",
        description: "Score a response against a declarative weighted rubric, returning additive scalar score, normalized score, pass status, and per-criterion RLVR channels.",
        inputSchema: ResearchTool.object([
            "rubric": ["type": "object", "description": "Declarative RubricDefinition object"],
            "prompt": ["type": "string", "description": "Task prompt"],
            "response": ["type": "string", "description": "Candidate model response to evaluate"],
            "answer": ["type": "string", "description": "Optional reference answer for math/numeric_tolerance criteria"],
            "metadata": ["type": "object", "additionalProperties": ["type": "string"], "description": "Optional task metadata"],
            "judgeLogits": ["type": "object", "description": "Optional map of criterion id to {yes, no} logits for calibrated llm_judge scoring"],
            "formatWeight": ["type": "number", "minimum": 0, "description": "Optional <think>/<answer> format channel weight"],
        ], required: ["rubric", "prompt", "response"])
    )

    static let rubricGenerateDescriptor = MCPToolDescriptor(
        name: "rubric_generate",
        description: "Synthesize and optionally recalibrate a weighted verifiable rubric from preference pairs (prompt, chosen, rejected) and/or evaluation failure traces.",
        inputSchema: ResearchTool.object([
            "pairs": [
                "type": "array",
                "description": "Preference pairs [{prompt, chosen, rejected}]",
                "items": [
                    "type": "object",
                    "required": ["prompt", "chosen", "rejected"],
                    "properties": [
                        "prompt": ["type": "string"],
                        "chosen": ["type": "string"],
                        "rejected": ["type": "string"],
                    ],
                ],
            ],
            "failures": [
                "type": "array",
                "description": "Optional evaluation failure traces [{prompt, response, expectedAnswer?, failureReason?}]",
                "items": ["type": "object"],
            ],
            "rubric": ["type": "object", "description": "Optional existing rubric to recalibrate"],
            "recalibrate": ["type": "boolean", "description": "Run ridge logistic margin recalibration over pairs"],
            "regularization": ["type": "number", "minimum": 0, "description": "L2 ridge regularization strength (default 0.05)"],
            "name": ["type": "string", "description": "Synthesized rubric name (default auto-rubric)"],
            "includeJudge": ["type": "boolean", "description": "Include calibrated llm_judge criterion alongside deterministic criteria"],
        ])
    )
}

extension MCPServer {
    func rubricValidate(_ args: [String: Any]?) throws(MCPFailure) -> ToolResult {
        let rubric = try decodeRubricArg(args, allowTopLevelStringKey: "rubricJSON")
        struct Out: Encodable {
            let valid: Bool
            let name: String
            let criteriaCount: Int
            let totalWeight: Double
            let rubric: RubricDefinition
        }
        return .json(Out(
            valid: true,
            name: rubric.name,
            criteriaCount: rubric.criteria.count,
            totalWeight: rubric.totalWeight,
            rubric: rubric
        ))
    }

    func rubricScore(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let rubric = try decodeRubricArg(args, allowTopLevelStringKey: nil)
        if rubric.containsCodeCriterion {
            throw .invalidParams("rubric: code sandbox criteria are disabled on MCP rubric_score")
        }
        guard let prompt = try MCPArguments.string("prompt", in: args),
              let response = try MCPArguments.string("response", in: args) else {
            throw .invalidParams("Missing required arguments: prompt and response")
        }
        let answer = try MCPArguments.string("answer", in: args) ?? ""
        let metadata = (args?["metadata"] as? [String: String]) ?? [:]
        let formatWeight = Float(try MCPArguments.number("formatWeight", in: args) ?? 0)
        guard formatWeight.isFinite, formatWeight >= 0 else {
            throw .invalidParams("formatWeight must be finite and >= 0")
        }
        let judgeLogits = try decodeJudgeLogits(args?["judgeLogits"])
        let evaluator = RubricEvaluator(
            rubric: rubric,
            formatWeight: formatWeight,
            allowCodeSandbox: false,
            syncJudge: { _, _, criterion in judgeLogits[criterion.id] }
        )
        let task = RLVRTask(prompt: prompt, answer: answer, metadata: metadata)
        return .json(await evaluator.evaluate(task: task, response: response))
    }

    func rubricGenerate(_ args: [String: Any]?) throws(MCPFailure) -> ToolResult {
        let pairs: [PreferencePair] = try decodeJSONValue(args?["pairs"], key: "pairs") ?? []
        let failures: [RubricFailureTrace] = try decodeJSONValue(args?["failures"], key: "failures") ?? []
        let existing: RubricDefinition? = (args?["rubric"] != nil && !(args?["rubric"] is NSNull))
            ? try decodeRubricArg(args, allowTopLevelStringKey: nil)
            : nil
        let recalibrate = try MCPArguments.optionalBoolean("recalibrate", in: args) ?? false
        let regularization = Double(try MCPArguments.number("regularization", in: args) ?? 0.05)
        let name = try MCPArguments.string("name", in: args) ?? "auto-rubric"
        let includeJudge = try MCPArguments.optionalBoolean("includeJudge", in: args) ?? false
        do throws(BasaltError) {
            let base: RubricDefinition = if let existing {
                existing
            } else {
                try AutoRubricCore.synthesize(
                    pairs: pairs,
                    failures: failures,
                    name: name,
                    includeJudgeFallback: includeJudge
                )
            }
            return .json(try AutoRubricCore.generateReport(
                pairs: pairs,
                failures: failures,
                existingRubric: base,
                recalibrate: recalibrate,
                calibration: RubricCalibrationOptions(regularization: regularization),
                name: name
            ))
        } catch {
            throw MCPFailure(error)
        }
    }

    private func decodeRubricArg(_ args: [String: Any]?, allowTopLevelStringKey: String?) throws(MCPFailure) -> RubricDefinition {
        if let key = allowTopLevelStringKey, let raw = try MCPArguments.string(key, in: args) {
            do throws(BasaltError) {
                return try RubricDefinition.decodeAndValidate(from: Data(raw.utf8), prefix: "rubric")
            } catch {
                throw .invalidParams(error.localizedDescription)
            }
        }
        guard let obj = args?["rubric"] as? [String: Any],
              JSONSerialization.isValidJSONObject(obj),
              let data = try? JSONSerialization.data(withJSONObject: obj) else {
            throw .invalidParams("Missing or invalid 'rubric' JSON object")
        }
        do throws(BasaltError) {
            return try RubricDefinition.decodeAndValidate(from: data, prefix: "rubric")
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
    }

    private func decodeJudgeLogits(_ raw: Any?) throws(MCPFailure) -> [String: RubricJudgeLogits] {
        guard let raw, !(raw is NSNull) else { return [:] }
        return try decodeJSONValue(raw, key: "judgeLogits") ?? [:]
    }

    private func decodeJSONValue<T: Decodable>(_ raw: Any?, key: String) throws(MCPFailure) -> T? {
        guard let raw, !(raw is NSNull) else { return nil }
        guard JSONSerialization.isValidJSONObject(raw),
              let data = try? JSONSerialization.data(withJSONObject: raw),
              let decoded = try? JSONDecoder().decode(T.self, from: data) else {
            throw .invalidParams("Invalid '\(key)' JSON payload")
        }
        return decoded
    }
}
