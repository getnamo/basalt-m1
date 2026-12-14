import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

extension XrayController {
    static let explain1199BodyLimit = CircuitValidationLimits.maxPayloadBytes

    func addExplain1199Routes(to group: RouterGroup<BasicRequestContext>) {
        group.post("/explain/verify", use: explainVerify1199)
        group.post("/explain/causal-shap", use: explainCausalSHAP1199)
    }

    @Sendable
    func explainVerify1199(request: Request, context: BasicRequestContext) async throws -> Response {
        try await handleExplain1199(request: request, tool: "explain_verify", path: "/v1/explain/verify") { data throws(BasaltError) in
            let dto = try Self.decodeExplain1199(ExplainVerifyRequest1199.self, from: data, path: "/v1/explain/verify")
            return try ComputationalExplainability1199.evaluate(dto)
        }
    }

    @Sendable
    func explainCausalSHAP1199(request: Request, context: BasicRequestContext) async throws -> Response {
        try await handleExplain1199(request: request, tool: "explain_causal_shap", path: "/v1/explain/causal-shap") { data throws(BasaltError) in
            let dto = try Self.decodeExplain1199(CausalDoShapleyRequest1199.self, from: data, path: "/v1/explain/causal-shap")
            return try CausalDoShapley1199.evaluate(dto)
        }
    }

    private func allowsExplain1199(_ tool: String) -> Bool {
        if MCPToolFilter.allTools.contains(tool) {
            return toolFilter.allows(tool, researchTools: researchTools)
        }
        return researchTools && !toolFilter.isExplicitlyDisabled(tool) && !toolFilter.isExplicitlyDisabled("explain_interactions")
    }

    private func handleExplain1199<Res: Encodable>(
        request: Request,
        tool: String,
        path: String,
        execute: (Data) throws(BasaltError) -> Res
    ) async throws -> Response {
        guard allowsExplain1199(tool) else {
            return Self.researchDisabledResponse(tool: tool)
        }
        let data: Data
        do {
            let buffer = try await request.body.collect(upTo: Self.explain1199BodyLimit)
            data = Data(buffer.readableBytesView)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(status: .contentTooLarge, message: "Request body too large.", path: path)
        }
        do {
            try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: tool)
            let result = try execute(data)
            return Self.jsonResponse(try Self.encodeExplain1199JSON(result))
        } catch {
            return ProviderErrorResponse.response(for: error, path: path)
        }
    }

    private static func decodeExplain1199<T: Decodable>(_ type: T.Type, from data: Data, path: String) throws(BasaltError) -> T {
        do {
            return try JSONDecoder().decode(type, from: data)
        } catch {
            throw .invalidRequestStructure(details: "Invalid \(path) body: \(error.localizedDescription)")
        }
    }

    private static func encodeExplain1199JSON<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return try encoder.encode(value)
    }
}
