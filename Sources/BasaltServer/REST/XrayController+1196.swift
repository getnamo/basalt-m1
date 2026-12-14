import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

extension XrayController {
    @Sendable
    package func indices1196(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows(MCPTool1196.toolName, researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: MCPTool1196.toolName)
        }
        return try await postJSON(request, path: "/v1/xray/indices-1196", bodyLimit: Self.interactionsBodyLimit) { (dto: ScreeningAndIndices1196Request) in
            try dto.validate()
            if dto.prompt == nil && dto.spans == nil {
                return try ScreeningAndIndices1196Runner.run(dto)
            }
            return try await orchestrator.research { model throws(BasaltError) in
                try await MCPTool1196.evaluateLivePrompt(dto, on: model)
            }
        }
    }
}
