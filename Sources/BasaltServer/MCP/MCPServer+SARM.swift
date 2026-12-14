import BasaltCore
import Foundation

extension MCPServer {
    var sarmAllowedHeadRoots: [URL] {
        SARMHeadPathPolicy.defaultAllowedRoots() + harnessRoots
    }

    func sarmAttribute(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        try await sarmAttribute(args, allowedRoots: sarmAllowedHeadRoots)
    }

    func sarmAttribute(
        _ args: [String: Any]?,
        allowedRoots: [URL]
    ) async throws(MCPFailure) -> ToolResult {
        var request = try SARMAttributeRequest(mcp: args)
        do throws(BasaltError) {
            request.headPath = try SARMHeadPathPolicy.validateHeadPath(request.headPath, allowedRoots: allowedRoots)
            let sanitized = request
            return .json(try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runSARMAttribute(sanitized)
            })
        } catch {
            throw MCPFailure(error)
        }
    }

    func sarmSteer(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        try await sarmSteer(args, allowedRoots: sarmAllowedHeadRoots)
    }

    func sarmSteer(
        _ args: [String: Any]?,
        allowedRoots: [URL]
    ) async throws(MCPFailure) -> ToolResult {
        var request = try SARMSteerRequest(mcp: args)
        do throws(BasaltError) {
            request.headPath = try SARMHeadPathPolicy.validateHeadPath(request.headPath, allowedRoots: allowedRoots)
            let sanitized = request
            let report = try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runSARMSteer(sanitized)
            }
            await orchestrator.telemetry.recordIntervention(InterventionTelemetryEvent(kind: "sarm_steer"))
            return .json(report)
        } catch {
            throw MCPFailure(error)
        }
    }
}
