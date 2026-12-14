import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

extension XrayController {
    static let fanovaBodyLimit = FANOVALimits1198.maxPayloadBytes

    @Sendable
    func fanova(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows(MCPToolCatalog.fanovaToolName, researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: MCPToolCatalog.fanovaToolName)
        }
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: Self.fanovaBodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(
                status: .contentTooLarge,
                message: "Request body exceeds \(Self.fanovaBodyLimit) byte limit.",
                path: "/v1/xray/fanova"
            )
        }
        do {
            let report = try GeneralizedFANOVA1198Core.decodeAndAnalyze(from: Data(buffer.readableBytesView))
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            encoder.nonConformingFloatEncodingStrategy = .convertToString(
                positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan"
            )
            return Self.jsonResponse(try encoder.encode(report))
        } catch {
            return ProviderErrorResponse.response(for: error, path: "/v1/xray/fanova")
        }
    }
}
