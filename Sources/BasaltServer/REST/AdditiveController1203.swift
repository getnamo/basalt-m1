import BasaltAdditive
import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

struct AdditiveController1203: Sendable {
    static let bodyLimit = AdditiveLimits1203.maxPayloadBytes
    static let fitRoutePath = "/v1/additive/fit"
    static let predictRoutePath = "/v1/additive/predict"
    static let inspectRoutePath = "/v1/additive/inspect"

    var researchTools: Bool = false
    var toolFilter: MCPToolFilter = .standard

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/additive/fit", use: fit)
        group.post("/additive/predict", use: predict)
        group.post("/additive/inspect", use: inspect)
    }

    @Sendable
    func fit(request: Request, context: BasicRequestContext) async throws -> Response {
        try await handle(request, path: Self.fitRoutePath) { data throws(BasaltError) in
            try Additive1203Runner.decodeAndFit(from: data)
        }
    }

    @Sendable
    func predict(request: Request, context: BasicRequestContext) async throws -> Response {
        try await handle(request, path: Self.predictRoutePath) { data throws(BasaltError) in
            try Additive1203Runner.decodeAndPredict(from: data)
        }
    }

    @Sendable
    func inspect(request: Request, context: BasicRequestContext) async throws -> Response {
        try await handle(request, path: Self.inspectRoutePath) { data throws(BasaltError) in
            try Additive1203Runner.decodeAndInspect(from: data)
        }
    }

    private func handle(
        _ request: Request,
        path: String,
        run: (Data) throws(BasaltError) -> AdditiveReport1203
    ) async throws -> Response {
        guard toolFilter.allows(MCPToolCatalog.additiveToolName, researchTools: researchTools) else {
            return XrayController.researchDisabledResponse(tool: MCPToolCatalog.additiveToolName)
        }
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: Self.bodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(
                status: .contentTooLarge,
                message: "Request body exceeds \(Self.bodyLimit) byte limit.",
                path: path
            )
        }
        do {
            let report = try run(Data(buffer.readableBytesView))
            let encoded = try Additive1203Runner.defaultEncoder().encode(report)
            return XrayController.jsonResponse(encoded)
        } catch {
            return ProviderErrorResponse.response(for: error, path: path)
        }
    }
}
