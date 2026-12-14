import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

extension XrayController {
    static let graphExplain1200BodyLimit = Graph1200Limits.maxBodyBytes

    @Sendable
    func explainGraph1200(request: Request, context: BasicRequestContext) async throws -> Response {
        let allowed = toolFilter.allows(MCPToolCatalog.graphExplain1200ToolName, researchTools: researchTools)
            || (researchTools && !toolFilter.isExplicitlyDisabled(MCPToolCatalog.graphExplain1200ToolName))
        guard allowed else {
            return Self.researchDisabledResponse(tool: MCPToolCatalog.graphExplain1200ToolName)
        }
        return try await postJSON(
            request,
            path: "/v1/compose/explain-graph",
            bodyLimit: Self.graphExplain1200BodyLimit
        ) { (dto: GraphExplainRequest) in
            try GraphExplain1200Core.explain(dto)
        }
    }
}
