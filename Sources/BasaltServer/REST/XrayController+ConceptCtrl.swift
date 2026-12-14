import BasaltCore
import Foundation
import Hummingbird

extension XrayController {
    func addConceptCtrlRoutes(to group: RouterGroup<BasicRequestContext>) {
        group.post("/xray/concept-controller", use: conceptController)
    }

    @Sendable
    func conceptController(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("concept_control", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "concept_control")
        }
        let data: Data
        do {
            let buffer = try await request.body.collect(upTo: ChatPipeline.textBodyLimit)
            data = Data(buffer.readableBytesView)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(
                status: .contentTooLarge,
                message: "Request body exceeds \(ChatPipeline.textBodyLimit) byte limit.",
                path: "/v1/xray/concept-controller"
            )
        }
        do {
            var dto = try ConceptMixMath.decodeStrictJSON(ConceptControlRequest.self, from: data, prefix: "cbae")
            try dto.validate(prefix: "cbae")
            dto.cbaePath = try SARMHeadPathPolicy.validateHeadPath(dto.cbaePath, allowedRoots: allowedHeadRoots)
            let finalRequest = dto
            let report = try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runConceptControl(finalRequest)
            }
            await orchestrator.telemetry.recordIntervention(InterventionTelemetryEvent(kind: "concept_control"))
            return Self.jsonResponse(try ConceptMixMath.encodeJSON(report))
        } catch {
            return ProviderErrorResponse.response(for: error, path: "/v1/xray/concept-controller")
        }
    }
}
