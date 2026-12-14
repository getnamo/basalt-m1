import BasaltAdditiveMLX
import BasaltCore
import Foundation

extension MCPToolCatalog {
    static let additiveNeuralToolName = "additive_neural"

    static var additiveNeuralDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: additiveNeuralToolName,
            description: "Experiment: Run MLX neural, higher-order, orthogonally purified, regional, and in-context GAMformer additive models (NAM, GAMI-Net, NODE-GA2M, NBM, HONAM, ScalPol-AM, SIAN, G-SLAMIN, AHOFM, OptFeature, SALSA, NIT, ORSF, ANOVA-TPNN, RAM, CALM, FlagGAM, GAMformer). Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "requestJSON": [
                    "type": "string",
                    "description": "Optional raw JSON string encoding a NeuralGAMRequest (enforces duplicate-key rejection)",
                ],
                "method": [
                    "type": "string",
                    "enum": NeuralGAMMethod.allCases.map(\.rawValue),
                    "description": "Neural additive model method",
                ],
                "dataset": [
                    "type": "object",
                    "description": "Tabular dataset {features, targets, queryFeatures?, featureNames?}",
                ],
                "targetIndex": [
                    "type": "integer",
                    "description": "Query sample index for feature/interaction attribution",
                ],
                "config": [
                    "type": "object",
                    "description": "Optional NeuralGAMTrainConfig hyperparameters",
                ],
            ])
        )
    }

    static var additiveNeuralToolDefinition: ToolDefinition {
        let descriptor = additiveNeuralDescriptor
        let json = (try? MCPWire.encoder.encode(descriptor.inputSchema)).map { String(decoding: $0, as: UTF8.self) }
        return ToolDefinition(name: descriptor.name, description: descriptor.description, parametersJSON: json)
    }
}

extension MCPServer {
    func additiveNeural1204(_ args: [String: Any]?) throws(MCPFailure) -> ToolResult {
        guard let args else {
            throw .invalidParams("additive_neural requires requestJSON or method + dataset")
        }
        let report = try runAdditiveNeural1204(args)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        do {
            let data = try encoder.encode(report)
            return .text(String(decoding: data, as: UTF8.self))
        } catch {
            throw .internalError("additive_neural: failed to encode result: \(error.localizedDescription)")
        }
    }

    private func runAdditiveNeural1204(_ args: [String: Any]) throws(MCPFailure) -> NeuralGAMReport {
        let data: Data
        if let rawJSON = try MCPArguments.string("requestJSON", in: args) {
            data = Data(rawJSON.utf8)
        } else {
            guard JSONSerialization.isValidJSONObject(args) else {
                throw .invalidParams("additive_neural: arguments must be a valid JSON object")
            }
            do {
                data = try JSONSerialization.data(withJSONObject: args)
            } catch {
                throw .invalidParams("additive_neural: failed to serialize arguments: \(error.localizedDescription)")
            }
        }
        guard data.count <= NeuralGAMLimits.maxPayloadBytes else {
            throw .invalidParams("additive_neural: payload exceeds \(NeuralGAMLimits.maxPayloadBytes) bytes")
        }
        do throws(BasaltError) {
            let req = try NeuralGAMRequest.decodeAndValidate(from: data)
            return try AdditiveMLXRunner.run(req)
        } catch {
            throw MCPFailure(error)
        }
    }
}
