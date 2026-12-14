import BasaltCore
import Foundation

extension MCPServer {
    func conceptControl(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        try await conceptControl(args, allowedRoots: sarmAllowedHeadRoots)
    }

    func conceptControl(
        _ args: [String: Any]?,
        allowedRoots: [URL]
    ) async throws(MCPFailure) -> ToolResult {
        var request = try ConceptControlRequest(mcp: args)
        do throws(BasaltError) {
            request.cbaePath = try SARMHeadPathPolicy.validateHeadPath(request.cbaePath, allowedRoots: allowedRoots)
            let sanitized = request
            let report = try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runConceptControl(sanitized)
            }
            await orchestrator.telemetry.recordIntervention(InterventionTelemetryEvent(kind: "concept_control"))
            let encoded = try ConceptMixMath.encodeJSON(report)
            return .text(String(decoding: encoded, as: UTF8.self))
        } catch {
            throw MCPFailure(error)
        }
    }
}
