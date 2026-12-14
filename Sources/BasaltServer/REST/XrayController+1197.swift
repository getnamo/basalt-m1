import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

extension XrayController {
    static let amortizedBodyLimit = ExplainabilityLimits.interactionsBodyLimit

    @Sendable
    func amortizedSHAP(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows(MCPToolCatalog.explainMetagameToolName, researchTools: researchTools)
                || toolFilter.allows("explain_interactions", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: MCPToolCatalog.explainMetagameToolName)
        }
        return try await postJSON(request, path: "/v1/xray/amortized", bodyLimit: Self.amortizedBodyLimit) { (dto: AmortizedExplainRequest) in
            try dto.validate()
            if dto.game != nil {
                return try AmortizedSHAP1197Core.explainInline(dto)
            }
            return try await orchestrator.research { model throws(BasaltError) in
                let lab = try ResearchCall.lab(model)
                guard let amortizedLab = lab as? any AmortizedSHAPModelLab else {
                    throw .inferenceError("amortized SHAP explanation is unavailable on this engine")
                }
                return try await amortizedLab.explainAmortized(dto)
            }
        }
    }
}
