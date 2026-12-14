import Foundation

public enum DeclarativeIRValidationLimits {
    public static let maxInputs = 1_024
    public static let maxWeights = 262_144
    public static let maxNodes = 262_144
    public static let maxOutputs = 1_024
    public static let maxLayerTaps = 4_096
    public static let maxRank = 16
    public static let maxTensorElements: Int64 = 17_179_869_184
    public static let maxConstantValues = 1_048_576
}

public enum DeclarativeIRValidator {
    public static func validate(_ graph: DeclarativeIRGraph) throws(BasaltError) {
        _ = try topologicalOrder(graph)
    }

    public static func topologicalOrder(_ graph: DeclarativeIRGraph) throws(BasaltError) -> [DeclarativeIRNode] {
        try validateEnvelope(graph)
        var definedValues: Set<String> = []
        definedValues.reserveCapacity(graph.inputs.count + graph.weights.count + graph.nodes.count)
        try registerSpecs(graph.inputs, allowDynamic: true, path: graph.modelName, defined: &definedValues)
        try registerSpecs(graph.weights, allowDynamic: false, path: graph.modelName, defined: &definedValues)
        let producerByValue = try registerNodes(graph.nodes, path: graph.modelName, defined: &definedValues)
        try validateReferences(graph: graph, defined: definedValues)
        return try sortAcyclic(nodes: graph.nodes, producerByValue: producerByValue, path: graph.modelName)
    }
}

extension DeclarativeIRValidator {
    private struct ArityRule {
        let minInputs: Int
        let maxInputs: Int
        let minOutputs: Int
        let maxOutputs: Int
    }

    private static let arityRules: [DeclarativeIROp: ArityRule] = [
        .rmsNorm: ArityRule(minInputs: 1, maxInputs: 2, minOutputs: 1, maxOutputs: 1),
        .layerNorm: ArityRule(minInputs: 1, maxInputs: 3, minOutputs: 1, maxOutputs: 1),
        .rope: ArityRule(minInputs: 1, maxInputs: 2, minOutputs: 1, maxOutputs: 1),
        .sdpa: ArityRule(minInputs: 3, maxInputs: 4, minOutputs: 1, maxOutputs: 1),
        .gatedDeltaStep: ArityRule(minInputs: 5, maxInputs: 7, minOutputs: 1, maxOutputs: 2),
        .fusedMoEDispatch: ArityRule(minInputs: 1, maxInputs: 5, minOutputs: 1, maxOutputs: 2),
        .quantizedMatmul: ArityRule(minInputs: 3, maxInputs: 4, minOutputs: 1, maxOutputs: 1),
        .matmul: ArityRule(minInputs: 2, maxInputs: 2, minOutputs: 1, maxOutputs: 1),
        .add: ArityRule(minInputs: 2, maxInputs: 2, minOutputs: 1, maxOutputs: 1),
        .sub: ArityRule(minInputs: 2, maxInputs: 2, minOutputs: 1, maxOutputs: 1),
        .mul: ArityRule(minInputs: 2, maxInputs: 2, minOutputs: 1, maxOutputs: 1),
        .div: ArityRule(minInputs: 2, maxInputs: 2, minOutputs: 1, maxOutputs: 1),
        .silu: ArityRule(minInputs: 1, maxInputs: 1, minOutputs: 1, maxOutputs: 1),
        .gelu: ArityRule(minInputs: 1, maxInputs: 1, minOutputs: 1, maxOutputs: 1),
        .relu: ArityRule(minInputs: 1, maxInputs: 1, minOutputs: 1, maxOutputs: 1),
        .softmax: ArityRule(minInputs: 1, maxInputs: 1, minOutputs: 1, maxOutputs: 1),
        .transpose: ArityRule(minInputs: 1, maxInputs: 1, minOutputs: 1, maxOutputs: 1),
        .reshape: ArityRule(minInputs: 1, maxInputs: 1, minOutputs: 1, maxOutputs: 1),
        .slice: ArityRule(minInputs: 1, maxInputs: 1, minOutputs: 1, maxOutputs: 1),
        .concat: ArityRule(minInputs: 1, maxInputs: 256, minOutputs: 1, maxOutputs: 1),
        .embedding: ArityRule(minInputs: 2, maxInputs: 2, minOutputs: 1, maxOutputs: 1),
        .cast: ArityRule(minInputs: 1, maxInputs: 1, minOutputs: 1, maxOutputs: 1),
        .reduceSum: ArityRule(minInputs: 1, maxInputs: 1, minOutputs: 1, maxOutputs: 1),
        .reduceMean: ArityRule(minInputs: 1, maxInputs: 1, minOutputs: 1, maxOutputs: 1),
        .constant: ArityRule(minInputs: 0, maxInputs: 0, minOutputs: 1, maxOutputs: 1),
    ]

    private static func fail(_ path: String, _ reason: String) -> BasaltError {
        .modelConfigurationInvalid(path: path, reason: reason)
    }

    private static func validateEnvelope(_ graph: DeclarativeIRGraph) throws(BasaltError) {
        let name = graph.modelName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty, !graph.modelName.contains("\0") else {
            throw fail("declarative_ir", "model_name must be non-empty")
        }
        guard !graph.irVersion.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw fail(graph.modelName, "ir_version must be non-empty")
        }
        guard graph.inputs.count <= DeclarativeIRValidationLimits.maxInputs else {
            throw fail(graph.modelName, "input count \(graph.inputs.count) exceeds limit")
        }
        guard graph.weights.count <= DeclarativeIRValidationLimits.maxWeights else {
            throw fail(graph.modelName, "weight count \(graph.weights.count) exceeds limit")
        }
        guard !graph.nodes.isEmpty, graph.nodes.count <= DeclarativeIRValidationLimits.maxNodes else {
            throw fail(graph.modelName, "node count \(graph.nodes.count) out of bounds")
        }
        guard !graph.outputs.isEmpty, graph.outputs.count <= DeclarativeIRValidationLimits.maxOutputs else {
            throw fail(graph.modelName, "output count \(graph.outputs.count) out of bounds")
        }
        guard graph.layerOutputTaps.count <= DeclarativeIRValidationLimits.maxLayerTaps else {
            throw fail(graph.modelName, "layer tap count \(graph.layerOutputTaps.count) exceeds limit")
        }
    }

    private static func registerSpecs(
        _ specs: [DeclarativeIRTensorSpec],
        allowDynamic: Bool,
        path: String,
        defined: inout Set<String>
    ) throws(BasaltError) {
        for spec in specs {
            guard !spec.name.isEmpty, !spec.name.contains("\0") else {
                throw fail(path, "tensor spec name must be non-empty")
            }
            guard defined.insert(spec.name).inserted else {
                throw fail(path, "duplicate SSA value name '\(spec.name)'")
            }
            try validateShape(spec.shape, allowDynamic: allowDynamic, name: spec.name, path: path)
        }
    }

    private static func validateShape(
        _ shape: [Int],
        allowDynamic: Bool,
        name: String,
        path: String
    ) throws(BasaltError) {
        guard shape.count <= DeclarativeIRValidationLimits.maxRank else {
            throw fail(path, "tensor '\(name)' rank \(shape.count) exceeds maxRank")
        }
        var product: Int64 = 1
        for dim in shape {
            let valid = allowDynamic ? (dim >= -1) : (dim >= 0)
            guard valid else { throw fail(path, "tensor '\(name)' has invalid dimension \(dim)") }
            if dim >= 0 {
                let (next, overflow) = product.multipliedReportingOverflow(by: Int64(dim))
                guard !overflow, next <= DeclarativeIRValidationLimits.maxTensorElements else {
                    throw fail(path, "tensor '\(name)' element count exceeds bounds")
                }
                product = next
            }
        }
    }
}

extension DeclarativeIRValidator {
    private static func registerNodes(
        _ nodes: [DeclarativeIRNode],
        path: String,
        defined: inout Set<String>
    ) throws(BasaltError) -> [String: Int] {
        var nodeIDs: Set<String> = []
        var producerByValue: [String: Int] = [:]
        nodeIDs.reserveCapacity(nodes.count)
        for (index, node) in nodes.enumerated() {
            guard !node.id.isEmpty, !node.id.contains("\0") else {
                throw fail(path, "node at index \(index) has empty id")
            }
            guard nodeIDs.insert(node.id).inserted else {
                throw fail(path, "duplicate node id '\(node.id)'")
            }
            try validateNodeOp(node, path: path)
            try validateAttributes(node, path: path)
            for outName in node.outputs {
                guard !outName.isEmpty, !outName.contains("\0") else {
                    throw fail(path, "node '\(node.id)' has empty output name")
                }
                guard defined.insert(outName).inserted else {
                    throw fail(path, "duplicate SSA value name '\(outName)'")
                }
                producerByValue[outName] = index
            }
        }
        return producerByValue
    }

    private static func validateNodeOp(_ node: DeclarativeIRNode, path: String) throws(BasaltError) {
        guard let rule = arityRules[node.op] else {
            throw fail(path, "unsupported op '\(node.op.rawValue)'")
        }
        guard node.inputs.count >= rule.minInputs, node.inputs.count <= rule.maxInputs else {
            throw fail(path, "node '\(node.id)' (\(node.op.rawValue)) expects \(rule.minInputs)...\(rule.maxInputs) inputs, got \(node.inputs.count)")
        }
        guard node.outputs.count >= rule.minOutputs, node.outputs.count <= rule.maxOutputs else {
            throw fail(path, "node '\(node.id)' (\(node.op.rawValue)) expects \(rule.minOutputs)...\(rule.maxOutputs) outputs, got \(node.outputs.count)")
        }
        if node.op == .fusedMoEDispatch, !(node.inputs.count == 1 || node.inputs.count >= 4) {
            throw fail(path, "node '\(node.id)' fused_moe_dispatch expects 1, 4, or 5 inputs")
        }
    }

    private static func validateAttributes(_ node: DeclarativeIRNode, path: String) throws(BasaltError) {
        let a = node.attributes
        let scalars: [(String, Double?)] = [("eps", a.eps), ("base", a.base), ("scale", a.scale), ("scalar_float", a.scalarFloat)]
        for (key, value) in scalars {
            if let value, !value.isFinite {
                throw fail(path, "node '\(node.id)' attribute '\(key)' must be finite")
            }
        }
        if let eps = a.eps, eps < 0 { throw fail(path, "node '\(node.id)' eps must be >= 0") }
        if let base = a.base, base <= 0 { throw fail(path, "node '\(node.id)' base must be > 0") }
        if let dims = a.dims, dims <= 0 { throw fail(path, "node '\(node.id)' dims must be > 0") }
        if let topK = a.topK, topK <= 0 { throw fail(path, "node '\(node.id)' top_k must be > 0") }
        if let gs = a.groupSize, gs <= 0 { throw fail(path, "node '\(node.id)' group_size must be > 0") }
        if let bits = a.bits, bits <= 0 { throw fail(path, "node '\(node.id)' bits must be > 0") }
        try validateConstantAttributes(node, path: path)
    }

    private static func validateConstantAttributes(_ node: DeclarativeIRNode, path: String) throws(BasaltError) {
        let a = node.attributes
        if let vals = a.valuesFloat {
            guard vals.count <= DeclarativeIRValidationLimits.maxConstantValues else {
                throw fail(path, "node '\(node.id)' values_float exceeds limit")
            }
            guard vals.allSatisfy(\.isFinite) else {
                throw fail(path, "node '\(node.id)' values_float contains non-finite value")
            }
        }
        if let ints = a.valuesInt, ints.count > DeclarativeIRValidationLimits.maxConstantValues {
            throw fail(path, "node '\(node.id)' values_int exceeds limit")
        }
        if node.op == .constant {
            let hasPayload = a.scalarFloat != nil || a.scalarInt != nil || a.scalarBool != nil || a.valuesFloat != nil || a.valuesInt != nil
            guard hasPayload else {
                throw fail(path, "constant node '\(node.id)' requires a scalar or array literal")
            }
        }
    }

    private static func validateReferences(graph: DeclarativeIRGraph, defined: Set<String>) throws(BasaltError) {
        for node in graph.nodes {
            for inputName in node.inputs where !defined.contains(inputName) {
                throw fail(graph.modelName, "node '\(node.id)' references undefined SSA value '\(inputName)'")
            }
        }
        for outputName in graph.outputs where !defined.contains(outputName) {
            throw fail(graph.modelName, "graph output '\(outputName)' is undefined")
        }
        for tap in graph.layerOutputTaps where !defined.contains(tap.value) {
            throw fail(graph.modelName, "layer tap \(tap.layerIndex) references undefined SSA value '\(tap.value)'")
        }
        if let finalOut = graph.finalHiddenOutput, !defined.contains(finalOut) {
            throw fail(graph.modelName, "final_hidden_output '\(finalOut)' is undefined")
        }
    }

    private static func sortAcyclic(
        nodes: [DeclarativeIRNode],
        producerByValue: [String: Int],
        path: String
    ) throws(BasaltError) -> [DeclarativeIRNode] {
        var indegree = [Int](repeating: 0, count: nodes.count)
        var dependents = [[Int]](repeating: [], count: nodes.count)
        for (idx, node) in nodes.enumerated() {
            var seenDeps: Set<Int> = []
            for input in node.inputs {
                if let prod = producerByValue[input], seenDeps.insert(prod).inserted {
                    guard prod != idx else { throw fail(path, "self-loop cycle on node '\(node.id)'") }
                    dependents[prod].append(idx)
                    indegree[idx] += 1
                }
            }
        }
        var queue = nodes.indices.filter { indegree[$0] == 0 }
        var head = 0
        var ordered: [DeclarativeIRNode] = []
        ordered.reserveCapacity(nodes.count)
        while head < queue.count {
            let cur = queue[head]
            head += 1
            ordered.append(nodes[cur])
            for next in dependents[cur] {
                indegree[next] -= 1
                if indegree[next] == 0 { queue.append(next) }
            }
        }
        guard ordered.count == nodes.count else {
            throw fail(path, "DeclarativeIR graph contains a dependency cycle")
        }
        return ordered
    }
}
