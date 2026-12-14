import BasaltCore
import Foundation

extension MCPToolCatalog {
    static let fanovaToolName = "explain_fanova"

    static var fanovaDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: fanovaToolName,
            description: "Experiment: Generalized fANOVA (Sobol-Hoeffding, c-fANOVA, Stone-Hooker orthogonal purification, Amari-ANOVA, DIP), suppressor correction (pureGAM, PatternGAM), and Rashomon ellipsoids, VIP bounds, and diverse representative Rashomon sets. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "requestJSON": [
                    "type": "string",
                    "description": "Optional raw JSON string encoding a FANOVADispatchRequest (enforces duplicate-key rejection)",
                ],
                "method": [
                    "type": "string",
                    "enum": FANOVAMethod.allCases.map(\.rawValue),
                    "description": "Decomposition or suppressor/Rashomon method",
                ],
                "dataset": [
                    "type": "object",
                    "description": "Tabular dataset {featureNames?, samples, targets, weights?, binCount?}",
                ],
                "grid": [
                    "type": "object",
                    "description": "Discrete weighted grid {variableIDs, cardinalities, values?, probabilities?, intercept?, mainEffects?, pairEffects?}",
                ],
                "maxOrder": [
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 3,
                    "description": "Maximum interaction order (1..3, default 2)",
                ],
                "maxIterations": [
                    "type": "integer",
                    "minimum": 1,
                    "maximum": FANOVALimits1198.maxIterations,
                    "description": "Maximum purification or IPF iterations (default 128)",
                ],
                "tolerance": [
                    "type": "number",
                    "description": "Purification/IPF convergence tolerance (default 1e-12)",
                ],
                "ridge": [
                    "type": "number",
                    "description": "Ridge regularization strength (default 1e-6)",
                ],
                "suppressorThreshold": [
                    "type": "number",
                    "description": "Unique incremental R2 threshold for pureGAM suppressor pruning (default 0.02)",
                ],
                "clusterCorrelationThreshold": [
                    "type": "number",
                    "description": "Correlation clustering threshold for PatternGAM (default 0.75)",
                ],
                "rashomonEpsilon": [
                    "type": "number",
                    "description": "Rashomon loss sublevel tolerance epsilon (default 0.05)",
                ],
                "rashomonRelative": [
                    "type": "boolean",
                    "description": "Interpret rashomonEpsilon relative to optimal loss (default true)",
                ],
                "representativeCount": [
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 64,
                    "description": "Number of diverse Rashomon representatives to select (default 5)",
                ],
                "seed": [
                    "type": "integer",
                    "minimum": 0,
                    "description": "Deterministic SplitMix64 seed (default 42)",
                ],
            ])
        )
    }

    static var fanovaToolDefinition: ToolDefinition {
        let descriptor = fanovaDescriptor
        let json = (try? MCPWire.encoder.encode(descriptor.inputSchema)).map { String(decoding: $0, as: UTF8.self) }
        return ToolDefinition(name: descriptor.name, description: descriptor.description, parametersJSON: json)
    }
}

extension MCPServer {
    func explainFANOVA(_ args: [String: Any]?) throws(MCPFailure) -> ToolResult {
        guard let args else {
            throw .invalidParams("explain_fanova requires requestJSON or method + dataset/grid")
        }
        let report = try runFANOVARequest(args)
        return try encodeFANOVAResult(report)
    }

    private func runFANOVARequest(_ args: [String: Any]) throws(MCPFailure) -> FANOVAReport {
        if let rawJSON = try MCPArguments.string("requestJSON", in: args) {
            let data = Data(rawJSON.utf8)
            guard data.count <= FANOVALimits1198.maxPayloadBytes else {
                throw .invalidParams("explain_fanova: requestJSON exceeds \(FANOVALimits1198.maxPayloadBytes) bytes")
            }
            do throws(BasaltError) {
                return try GeneralizedFANOVA1198Core.decodeAndAnalyze(from: data)
            } catch {
                throw MCPFailure(error)
            }
        }
        guard JSONSerialization.isValidJSONObject(args) else {
            throw .invalidParams("explain_fanova: arguments must be a valid JSON object")
        }
        let data: Data
        do { data = try JSONSerialization.data(withJSONObject: args) }
        catch { throw .invalidParams("explain_fanova: failed to serialize arguments: \(error.localizedDescription)") }
        guard data.count <= FANOVALimits1198.maxPayloadBytes else {
            throw .invalidParams("explain_fanova: payload exceeds \(FANOVALimits1198.maxPayloadBytes) bytes")
        }
        let request: FANOVADispatchRequest
        do { request = try JSONDecoder().decode(FANOVADispatchRequest.self, from: data) }
        catch { throw .invalidParams("explain_fanova: invalid request: \(error.localizedDescription)") }
        do throws(BasaltError) { return try GeneralizedFANOVA1198Core.analyze(request) }
        catch { throw MCPFailure(error) }
    }

    private func encodeFANOVAResult(_ report: FANOVAReport) throws(MCPFailure) -> ToolResult {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan"
        )
        do {
            return .text(String(decoding: try encoder.encode(report), as: UTF8.self))
        } catch {
            throw .internalError("explain_fanova: failed to encode result: \(error.localizedDescription)")
        }
    }
}
