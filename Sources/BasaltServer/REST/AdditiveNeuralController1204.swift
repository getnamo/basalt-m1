import BasaltAdditiveMLX
import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

struct AdditiveNeuralController1204: Sendable {
    static let bodyLimit = NeuralGAMLimits.maxPayloadBytes
    static let routePath = "/v1/additive/neural"

    var researchTools: Bool = false
    var toolFilter: MCPToolFilter = .standard

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/additive/neural", use: runNeural)
    }

    @Sendable
    func runNeural(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows(MCPToolCatalog.additiveNeuralToolName, researchTools: researchTools) else {
            return XrayController.researchDisabledResponse(tool: MCPToolCatalog.additiveNeuralToolName)
        }
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: Self.bodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(
                status: .contentTooLarge,
                message: "Request body exceeds \(Self.bodyLimit) byte limit.",
                path: Self.routePath
            )
        }
        do {
            let req = try NeuralGAMRequest.decodeAndValidate(from: Data(buffer.readableBytesView))
            let report = try AdditiveMLXRunner.run(req)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            return XrayController.jsonResponse(try encoder.encode(report))
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.routePath)
        }
    }
}
