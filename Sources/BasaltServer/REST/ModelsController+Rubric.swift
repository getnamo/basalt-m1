import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

struct ModelsRubricController: Sendable {
    static let bodyLimit = 512 * 1024

    struct ValidateEnvelope: Decodable, Sendable {
        var rubric: RubricDefinition
    }

    struct ValidateResponse: Encodable, Sendable {
        let valid: Bool
        let name: String
        let criteriaCount: Int
        let totalWeight: Double
        let rubric: RubricDefinition
    }

    struct ScoreRequest: Decodable, Sendable {
        var rubric: RubricDefinition
        var prompt: String
        var response: String
        var answer: String?
        var metadata: [String: String]?
        var judgeLogits: [String: RubricJudgeLogits]?
        var formatWeight: Float?
    }

    struct GenerateRequest: Decodable, Sendable {
        var pairs: [PreferencePair]?
        var failures: [RubricFailureTrace]?
        var rubric: RubricDefinition?
        var recalibrate: Bool?
        var regularization: Double?
        var name: String?
        var includeJudge: Bool?
    }

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/models/rubric/validate", use: validateRubric)
        group.post("/models/rubric/score", use: scoreRubric)
        group.post("/models/rubric/generate", use: generateRubric)
    }

    @Sendable
    func validateRubric(request: Request, context: BasicRequestContext) async throws -> Response {
        let data = try await collectBody(request)
        let rubric: RubricDefinition
        do {
            if let root = OrderedJSON.parse(data), root["rubric"] != nil {
                let envelope = try JSONDecoder().decode(ValidateEnvelope.self, from: data)
                rubric = envelope.rubric
                try rubric.validate(prefix: "rubric")
            } else {
                rubric = try RubricDefinition.decodeAndValidate(from: data, prefix: "rubric")
            }
        } catch {
            return badRequest(error.localizedDescription)
        }
        return jsonResponse(ValidateResponse(
            valid: true,
            name: rubric.name,
            criteriaCount: rubric.criteria.count,
            totalWeight: rubric.totalWeight,
            rubric: rubric
        ))
    }

    @Sendable
    func scoreRubric(request: Request, context: BasicRequestContext) async throws -> Response {
        let data = try await collectBody(request)
        let req: ScoreRequest
        do {
            req = try JSONDecoder().decode(ScoreRequest.self, from: data)
            try req.rubric.validate(prefix: "rubric")
            if req.rubric.containsCodeCriterion {
                throw BasaltError.invalidRequestStructure(details: "rubric: code sandbox criteria are disabled on /v1/models/rubric/score")
            }
            if let fw = req.formatWeight, !fw.isFinite || fw < 0 {
                throw BasaltError.invalidRequestStructure(details: "rubric: formatWeight must be finite and >= 0")
            }
        } catch {
            return badRequest(error.localizedDescription)
        }
        let logitsMap = req.judgeLogits ?? [:]
        let evaluator = RubricEvaluator(
            rubric: req.rubric,
            formatWeight: req.formatWeight ?? 0,
            allowCodeSandbox: false,
            syncJudge: { _, _, criterion in logitsMap[criterion.id] }
        )
        let task = RLVRTask(prompt: req.prompt, answer: req.answer ?? "", metadata: req.metadata ?? [:])
        let result = await evaluator.evaluate(task: task, response: req.response)
        return jsonResponse(result)
    }

    @Sendable
    func generateRubric(request: Request, context: BasicRequestContext) async throws -> Response {
        let data = try await collectBody(request)
        let req: GenerateRequest
        do {
            req = try JSONDecoder().decode(GenerateRequest.self, from: data)
        } catch {
            return badRequest("Invalid rubric generation request JSON: \(error.localizedDescription)")
        }
        do {
            let pairs = req.pairs ?? []
            let failures = req.failures ?? []
            let base: RubricDefinition = if let existing = req.rubric {
                existing
            } else {
                try AutoRubricCore.synthesize(
                    pairs: pairs,
                    failures: failures,
                    name: req.name ?? "auto-rubric",
                    includeJudgeFallback: req.includeJudge ?? false
                )
            }
            let report = try AutoRubricCore.generateReport(
                pairs: pairs,
                failures: failures,
                existingRubric: base,
                recalibrate: req.recalibrate ?? false,
                calibration: RubricCalibrationOptions(regularization: req.regularization ?? 0.05),
                name: req.name ?? "auto-rubric"
            )
            return jsonResponse(report)
        } catch {
            return badRequest(error.localizedDescription)
        }
    }

    private func collectBody(_ request: Request) async throws -> Data {
        let buffer = try await request.body.collect(upTo: Self.bodyLimit)
        return Data(buffer.readableBytesView)
    }

    private func badRequest(_ message: String) -> Response {
        ProviderErrorResponse.response(status: .badRequest, message: message, shape: .openAI)
    }

    private func jsonResponse<T: Encodable>(_ value: T) -> Response {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        do {
            let encoded = try encoder.encode(value)
            return Response(
                status: .ok,
                headers: [.contentType: "application/json"],
                body: ResponseBody(byteBuffer: ByteBuffer(bytes: encoded))
            )
        } catch {
            return ProviderErrorResponse.response(
                status: .internalServerError,
                message: "Failed to encode rubric JSON response: \(error.localizedDescription)",
                shape: .openAI
            )
        }
    }
}
