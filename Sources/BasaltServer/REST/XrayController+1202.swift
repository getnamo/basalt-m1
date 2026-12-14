import BasaltCore
import Foundation
import Hummingbird

extension XrayController {
    static let survivalBodyLimit1202 = SurvivalExplainLimits1202.maxFileBytes

    @Sendable
    func explainSurvival1202(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("explain_survival", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "explain_survival")
        }
        return try await postJSON(request, path: "/v1/explain/survival", bodyLimit: Self.survivalBodyLimit1202) {
            (dto: SurvivalExplainRequest1202) in
            try SurvivalAdditive1202CoreRunner.run(dto)
        }
    }
}
