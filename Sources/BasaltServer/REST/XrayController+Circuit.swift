import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

extension XrayController {
    static let circuitBodyLimit = CircuitValidationLimits.maxPayloadBytes

    @Sendable
    func circuit(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("circuit_infer", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "circuit_infer")
        }
        let data: Data
        do {
            data = try await collectCircuitBody(request)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(status: .contentTooLarge, message: "Request body too large.", path: "/v1/xray/circuit")
        }
        do {
            let result = try ProbabilisticCircuitEvaluator.decodeAndExecute(from: data)
            return Self.jsonResponse(try Self.encodeCircuitJSON(result))
        } catch {
            return ProviderErrorResponse.response(for: error, path: "/v1/xray/circuit")
        }
    }

    @Sendable
    func klDecompose(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("kl_decompose", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "kl_decompose")
        }
        let data: Data
        do {
            data = try await collectCircuitBody(request)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(status: .contentTooLarge, message: "Request body too large.", path: "/v1/xray/kl-decompose")
        }
        do {
            try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "kl_decompose")
            if let root = OrderedJSON.parse(data), case .array? = root["prompts"] {
                let dto = try decodeJSON(AdditiveEBMDistillRequest.self, from: data, path: "/v1/xray/kl-decompose")
                try dto.validate()
                let report = try await orchestrator.research { model throws(BasaltError) in
                    try await ResearchCall.lab(model).distillAdditiveEBM(dto)
                }
                return Self.jsonResponse(try Self.encodeCircuitJSON(report))
            }
            let dto = try decodeJSON(AdditiveKLDecompositionRequest.self, from: data, path: "/v1/xray/kl-decompose")
            let report = try AdditiveEnergyKLCore.decompose(dto)
            return Self.jsonResponse(try Self.encodeCircuitJSON(report))
        } catch {
            return ProviderErrorResponse.response(for: error, path: "/v1/xray/kl-decompose")
        }
    }

    private func collectCircuitBody(_ request: Request) async throws -> Data {
        let buffer = try await request.body.collect(upTo: Self.circuitBodyLimit)
        return Data(buffer.readableBytesView)
    }

    private func decodeJSON<T: Decodable>(_ type: T.Type, from data: Data, path: String) throws(BasaltError) -> T {
        do {
            return try JSONDecoder().decode(type, from: data)
        } catch {
            throw .invalidRequestStructure(details: "Invalid \(path) body: \(error.localizedDescription)")
        }
    }

    private static func encodeCircuitJSON<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan"
        )
        return try encoder.encode(value)
    }
}
