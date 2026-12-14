import BasaltCore
import Foundation

extension MCPServer {
    func dataValuation(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let payload = try TrainingValuationHTTPPayload(mcp: args)
        if let importanceMethod = payload.importanceMethod {
            guard let game = payload.game else {
                throw .invalidParams("data_valuation: importanceMethod requires inline game")
            }
            let config = GlobalImportanceConfig(
                method: importanceMethod,
                budget: payload.budget,
                paired: payload.paired,
                seed: payload.seed,
                confidenceLevel: payload.confidenceLevel,
                topK: payload.topK
            )
            let report: GlobalImportanceReport
            do throws(BasaltError) {
                report = try GlobalImportanceCore.evaluateInlineGame(game, config: config)
            } catch {
                throw MCPFailure(error)
            }
            return try encodeDataValuationResult(report)
        }
        var request = payload.toValuationRequest()
        let report: DataValuationReport
        do throws(BasaltError) {
            try request.validate()
            if request.game != nil {
                report = try DataValuationCore.evaluateInlineGame(request)
            } else {
                let roots = harnessRoots + DataValuationFileReader.configuredRoots()
                if let datasetPath = request.datasetPath {
                    request.datasetPath = try TrainingValuationPathGuard.validateInputPath(datasetPath, allowedRoots: roots)
                }
                if let valPath = request.validationPath {
                    request.validationPath = try TrainingValuationPathGuard.validateInputPath(valPath, allowedRoots: roots)
                }
                if let outPath = request.outputPath {
                    request.outputPath = try TrainingValuationPathGuard.validateOutputPath(outPath, allowedRoots: roots)
                }
                let validated = request
                report = try await orchestrator.research { model throws(BasaltError) in
                    try await ResearchCall.lab(model).runDataValuation(validated)
                }
            }
        } catch {
            throw MCPFailure(error)
        }
        return try encodeDataValuationResult(report)
    }

    private func encodeDataValuationResult<T: Encodable>(_ value: T) throws(MCPFailure) -> ToolResult {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf",
            negativeInfinity: "-inf",
            nan: "nan"
        )
        do {
            let encoded = try encoder.encode(value)
            return .text(String(decoding: encoded, as: UTF8.self))
        } catch {
            throw .internalError("data_valuation: failed to encode result: \(error.localizedDescription)")
        }
    }
}
