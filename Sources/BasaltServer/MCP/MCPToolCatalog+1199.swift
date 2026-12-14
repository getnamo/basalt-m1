import BasaltCore
import Foundation

extension MCPToolCatalog {
    static var explainVerifyDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: "explain_verify",
            description: "Experiment: Formal computational explainability verifier (CSR, cardinality-minimal MSR, MCR, CXp, exact completion count CC, and bidirectional MARCO AXp/CXp hitting-set enumeration) over linear, piecewise-linear GAM, 1st-order/interacting NAM, decision tree, and tree ensemble predictors. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "requestJSON": ["type": "string", "description": "Optional raw JSON string encoding ExplainVerifyRequest1199 (enforces duplicate-key rejection)"],
                "predictor": ["type": "object", "description": "ExplainablePredictor1199 object ({kind: linear|gam|nam|decision_tree|tree_ensemble, ...})"],
                "domains": ["type": "array", "items": ["type": "object"], "description": "FeatureDomain1199 array ({kind: discrete|interval, ...})"],
                "instance": ["type": "array", "items": ["type": "number"], "description": "Instance vector matching domains"],
                "query": ["type": "string", "enum": ExplainabilityQuery1199.allCases.map(\.rawValue), "description": "Query: csr, msr, mcr, cxp, cc, or enumerate_all"],
                "fixedFeatures": ["type": "array", "items": ["type": "integer", "minimum": 0], "description": "Fixed feature indices for csr or cc queries"],
                "maxExplanations": ["type": "integer", "minimum": 1, "maximum": Explainability1199Limits.maxExplanations, "description": "Maximum explanations for enumerate_all (default 64)"],
            ])
        )
    }

    static var explainCausalSHAPDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: "explain_causal_shap",
            description: "Experiment: Exact Pearl do-Shapley over a DirectedAcyclicSCM via topological truncated factorization and O(r(d+e)) irreducible-set enumeration, with optional observational conditional SHAP comparison on confounders. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "requestJSON": ["type": "string", "description": "Optional raw JSON string encoding CausalDoShapleyRequest1199 (enforces duplicate-key rejection)"],
                "scm": ["type": "object", "description": "DirectedAcyclicSCM specification ({nodes, targetIndex, featureIndices?})"],
                "instance": ["type": "array", "items": ["type": "number"], "description": "Intervention values matching scm.featureIndices"],
                "includeObservationalComparison": ["type": "boolean", "description": "Compute observational conditional SHAP for comparison (default false)"],
                "maxIrreducibleSets": ["type": "integer", "minimum": 1, "description": "Maximum irreducible coalitions to enumerate (default 65536)"],
            ])
        )
    }

    static var explainVerifyToolDefinition: ToolDefinition {
        toolDefinition1199(for: explainVerifyDescriptor)
    }

    static var explainCausalSHAPToolDefinition: ToolDefinition {
        toolDefinition1199(for: explainCausalSHAPDescriptor)
    }

    private static func toolDefinition1199(for descriptor: MCPToolDescriptor) -> ToolDefinition {
        let json = (try? MCPWire.encoder.encode(descriptor.inputSchema)).map { String(decoding: $0, as: UTF8.self) }
        return ToolDefinition(name: descriptor.name, description: descriptor.description, parametersJSON: json)
    }
}

extension MCPServer {
    func explainVerify1199(_ args: [String: Any]?) throws(MCPFailure) -> ToolResult {
        let data = try extractExplain1199Payload(args, label: "explain_verify")
        do throws(BasaltError) {
            try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "explain_verify")
            let request = try decodeExplain1199(ExplainVerifyRequest1199.self, from: data, label: "explain_verify")
            return try encodeExplain1199Result(try ComputationalExplainability1199.evaluate(request), label: "explain_verify")
        } catch {
            throw MCPFailure(error)
        }
    }

    func explainCausalSHAP1199(_ args: [String: Any]?) throws(MCPFailure) -> ToolResult {
        let data = try extractExplain1199Payload(args, label: "explain_causal_shap")
        do throws(BasaltError) {
            try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: data, prefix: "explain_causal_shap")
            let request = try decodeExplain1199(CausalDoShapleyRequest1199.self, from: data, label: "explain_causal_shap")
            return try encodeExplain1199Result(try CausalDoShapley1199.evaluate(request), label: "explain_causal_shap")
        } catch {
            throw MCPFailure(error)
        }
    }

    private func extractExplain1199Payload(_ args: [String: Any]?, label: String) throws(MCPFailure) -> Data {
        guard let args else { throw .invalidParams("\(label) requires arguments") }
        if let rawJSON = try MCPArguments.string("requestJSON", in: args) {
            let data = Data(rawJSON.utf8)
            guard data.count <= CircuitValidationLimits.maxPayloadBytes else {
                throw .invalidParams("\(label): payload exceeds \(CircuitValidationLimits.maxPayloadBytes) bytes")
            }
            return data
        }
        guard JSONSerialization.isValidJSONObject(args) else {
            throw .invalidParams("\(label): arguments must be a valid JSON object")
        }
        let data: Data
        do {
            data = try JSONSerialization.data(withJSONObject: args)
        } catch {
            throw .invalidParams("\(label): failed to serialize arguments: \(error.localizedDescription)")
        }
        guard data.count <= CircuitValidationLimits.maxPayloadBytes else {
            throw .invalidParams("\(label): payload exceeds \(CircuitValidationLimits.maxPayloadBytes) bytes")
        }
        return data
    }

    private func decodeExplain1199<T: Decodable>(_ type: T.Type, from data: Data, label: String) throws(BasaltError) -> T {
        do {
            return try JSONDecoder().decode(type, from: data)
        } catch {
            throw .invalidRequestStructure(details: "\(label): invalid request JSON: \(error.localizedDescription)")
        }
    }

    private func encodeExplain1199Result<T: Encodable>(_ value: T, label: String) throws(BasaltError) -> ToolResult {
        do {
            let encoded = try MCPWire.encoder.encode(value)
            return .text(String(decoding: encoded, as: UTF8.self))
        } catch {
            throw .inferenceError("\(label): failed to encode result: \(error.localizedDescription)")
        }
    }
}
