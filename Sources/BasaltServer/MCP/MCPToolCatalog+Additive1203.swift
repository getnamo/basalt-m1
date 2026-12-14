import BasaltAdditive
import BasaltCore
import Foundation

extension MCPToolCatalog {
    static let additiveToolName = "additive_model"

    static var additiveDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: additiveToolName,
            description: "Experiment: Fit, predict, and inspect interpretable additive models (spline with GCV/REML, COSSO, SpAM, HDAM, EBM, GA2M with FAST pairwise detection, OAK orthogonal GP, Additive GP, SKIM-FA, gamboostLSS, NAM-LSS, and Laplace LA-NAM). Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "requestJSON": [
                    "type": "string",
                    "description": "Optional raw JSON string encoding an AdditiveDispatchRequest1203 (enforces duplicate-key rejection)",
                ],
                "action": [
                    "type": "string",
                    "enum": AdditiveAction1203.allCases.map(\.rawValue),
                    "description": "Operation: fit (default), predict, or inspect",
                ],
                "method": [
                    "type": "string",
                    "enum": AdditiveMethod1203.allCases.map(\.rawValue),
                    "description": "Additive model family method",
                ],
                "dataset": [
                    "type": "object",
                    "description": "Tabular dataset {samples, targets, featureNames?}",
                ],
                "config": [
                    "type": "object",
                    "description": "Optional AdditiveConfig1203 hyperparameters",
                ],
                "fittedModel": [
                    "type": "object",
                    "description": "Serialized AdditiveFittedModel1203 for predict or inspect",
                ],
                "querySamples": [
                    "type": "array",
                    "items": ["type": "array", "items": ["type": "number"]],
                    "description": "Query rows for predict or post-fit prediction",
                ],
            ])
        )
    }

    static var additiveToolDefinition: ToolDefinition {
        let descriptor = additiveDescriptor
        let json = (try? MCPWire.encoder.encode(descriptor.inputSchema)).map { String(decoding: $0, as: UTF8.self) }
        return ToolDefinition(name: descriptor.name, description: descriptor.description, parametersJSON: json)
    }
}

extension MCPServer {
    func additiveModel1203(_ args: [String: Any]?) throws(MCPFailure) -> ToolResult {
        guard let args else {
            throw .invalidParams("additive_model requires requestJSON or action/dataset/fittedModel")
        }
        let report = try runAdditiveRequest1203(args)
        return try encodeAdditiveResult1203(report)
    }

    private func runAdditiveRequest1203(_ args: [String: Any]) throws(MCPFailure) -> AdditiveReport1203 {
        let data: Data
        if let rawJSON = try MCPArguments.string("requestJSON", in: args) {
            data = Data(rawJSON.utf8)
        } else {
            guard JSONSerialization.isValidJSONObject(args) else {
                throw .invalidParams("additive_model: arguments must be a valid JSON object")
            }
            do {
                data = try JSONSerialization.data(withJSONObject: args)
            } catch {
                throw .invalidParams("additive_model: failed to serialize arguments: \(error.localizedDescription)")
            }
        }
        guard data.count <= AdditiveLimits1203.maxPayloadBytes else {
            throw .invalidParams("additive_model: payload exceeds \(AdditiveLimits1203.maxPayloadBytes) bytes")
        }
        do throws(BasaltError) {
            return try Additive1203Runner.decodeAndRun(from: data)
        } catch {
            throw MCPFailure(error)
        }
    }

    private func encodeAdditiveResult1203(_ report: AdditiveReport1203) throws(MCPFailure) -> ToolResult {
        do {
            let data = try Additive1203Runner.defaultEncoder().encode(report)
            return .text(String(decoding: data, as: UTF8.self))
        } catch {
            throw .internalError("additive_model: failed to encode result: \(error.localizedDescription)")
        }
    }
}
