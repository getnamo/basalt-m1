import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

extension XrayController {
    static let faithfulnessBodyLimit = 512 * 1024

    @Sendable
    func faithfulness(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows(MCPToolCatalog.faithfulnessToolName, researchTools: researchTools) else {
            return ProviderErrorResponse.response(
                status: .forbidden,
                message: "\(MCPToolCatalog.faithfulnessToolName) is disabled; start the server with serve --research-tools (or --mcp-enable \(MCPToolCatalog.faithfulnessToolName))",
                shape: .openAI
            )
        }
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: Self.faithfulnessBodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(
                status: .contentTooLarge,
                message: "Request body too large.",
                path: "/v1/xray/faithfulness"
            )
        }
        let dto: FaithfulnessRequest
        do {
            dto = try JSONDecoder().decode(FaithfulnessRequest.self, from: Data(buffer.readableBytesView))
        } catch {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "Invalid /v1/xray/faithfulness body: \(error.localizedDescription)",
                error: error,
                shape: .openAI
            )
        }
        do {
            try dto.validate()
            let report = try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runFaithfulness(dto)
            }
            var headers = HTTPFields()
            headers[.contentType] = "application/json; charset=utf-8"
            let data = try JSONEncoder().encode(report)
            return Response(status: .ok, headers: headers, body: .init(byteBuffer: ByteBuffer(data: data)))
        } catch {
            return ProviderErrorResponse.response(for: error, path: "/v1/xray/faithfulness")
        }
    }
}
