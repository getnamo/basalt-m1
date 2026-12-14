import BasaltCore
import Foundation
import MLX
import MLXNN

public struct DeclarativeIRRunResult {
    public let outputs: [String: MLXArray]
    public let layerSnapshots: [Int: MLXArray]
    public let finalHiddenState: MLXArray?
    public let primaryOutputName: String?

    public var logits: MLXArray? {
        primaryOutputName.flatMap { outputs[$0] }
    }

    public init(
        outputs: [String: MLXArray],
        layerSnapshots: [Int: MLXArray] = [:],
        finalHiddenState: MLXArray? = nil,
        primaryOutputName: String? = nil
    ) {
        self.outputs = outputs
        self.layerSnapshots = layerSnapshots
        self.finalHiddenState = finalHiddenState
        self.primaryOutputName = primaryOutputName
    }
}

public enum DeclarativeIRInterpreter {
    public static func run(
        mapping: borrowing BSLTFileMapping,
        inputs: [String: MLXArray],
        tap: (any HiddenStateTap)? = nil
    ) throws(BasaltError) -> DeclarativeIRRunResult {
        let graph = try DeclarativeIRGraph.decode(from: mapping.manifest)
        let weights = try loadWeights(for: graph, from: mapping)
        return try run(graph: graph, inputs: inputs, weights: weights, tap: tap)
    }

    public static func loadWeights(
        for graph: DeclarativeIRGraph,
        from mapping: borrowing BSLTFileMapping
    ) throws(BasaltError) -> [String: MLXArray] {
        var loaded: [String: MLXArray] = [:]
        loaded.reserveCapacity(graph.weights.count)
        for spec in graph.weights {
            let array: MLXArray
            do {
                array = try mapping.loadMLXArray(named: spec.name)
            } catch {
                throw .weightsCorrupted(
                    path: mapping.url.path,
                    reason: "failed loading weight '\(spec.name)': \(error.localizedDescription)"
                )
            }
            try validateTensor(array, against: spec, allowDynamic: false, modelName: graph.modelName)
            loaded[spec.name] = array
        }
        return loaded
    }

    public static func run(
        graph: DeclarativeIRGraph,
        inputs: [String: MLXArray],
        weights: [String: MLXArray],
        tap: (any HiddenStateTap)? = nil
    ) throws(BasaltError) -> DeclarativeIRRunResult {
        let ordered = try DeclarativeIRValidator.topologicalOrder(graph)
        var env = try seedEnvironment(graph: graph, inputs: inputs, weights: weights)
        var layerSnapshots: [Int: MLXArray] = [:]
        var emittedLayers: Set<Int> = []

        for node in ordered {
            var args: [MLXArray] = []
            args.reserveCapacity(node.inputs.count)
            for name in node.inputs {
                guard let value = env[name] else {
                    throw .modelInferenceError(details: "missing SSA value '\(name)' for node '\(node.id)'")
                }
                args.append(value)
            }
            let produced = try evaluateNode(node, args: args, modelName: graph.modelName)
            guard produced.count == node.outputs.count else {
                throw .modelInferenceError(
                    details: "node '\(node.id)' produced \(produced.count) outputs, expected \(node.outputs.count)"
                )
            }
            for (outName, arr) in zip(node.outputs, produced) {
                env[outName] = arr
            }
            if let layerIdx = node.attributes.layerIndex, let primary = produced.first {
                recordLayerTap(layerIdx, array: primary, snapshots: &layerSnapshots, emitted: &emittedLayers, tap: tap)
            }
        }

        collectGraphTaps(graph: graph, env: env, snapshots: &layerSnapshots, emitted: &emittedLayers, tap: tap)
        let finalHidden = emitFinalTap(graph: graph, env: env, tap: tap)
        let outputs = try collectGraphOutputs(graph: graph, env: env)
        return DeclarativeIRRunResult(
            outputs: outputs,
            layerSnapshots: layerSnapshots,
            finalHiddenState: finalHidden,
            primaryOutputName: graph.outputs.first
        )
    }
}

extension DeclarativeIRInterpreter {
    private static func seedEnvironment(
        graph: DeclarativeIRGraph,
        inputs: [String: MLXArray],
        weights: [String: MLXArray]
    ) throws(BasaltError) -> [String: MLXArray] {
        var env: [String: MLXArray] = [:]
        env.reserveCapacity(graph.inputs.count + graph.weights.count + graph.nodes.count)
        for spec in graph.inputs {
            guard let array = inputs[spec.name] else {
                throw .invalidRequestStructure(details: "missing required graph input '\(spec.name)'")
            }
            try validateTensor(array, against: spec, allowDynamic: true, modelName: graph.modelName)
            env[spec.name] = array
        }
        for spec in graph.weights {
            guard let array = weights[spec.name] else {
                throw .weightsCorrupted(path: graph.modelName, reason: "missing required graph weight '\(spec.name)'")
            }
            try validateTensor(array, against: spec, allowDynamic: false, modelName: graph.modelName)
            env[spec.name] = array
        }
        return env
    }

    static func validateTensor(
        _ array: MLXArray,
        against spec: DeclarativeIRTensorSpec,
        allowDynamic: Bool,
        modelName: String
    ) throws(BasaltError) {
        let expectedDType = BSLTMLXBridge.mlxDType(from: spec.dtype.bsltDType)
        guard array.dtype == expectedDType else {
            throw .modelConfigurationInvalid(
                path: modelName,
                reason: "tensor '\(spec.name)' dtype \(array.dtype) does not match IR \(spec.dtype.rawValue)"
            )
        }
        guard array.ndim == spec.shape.count else {
            throw .modelConfigurationInvalid(
                path: modelName,
                reason: "tensor '\(spec.name)' rank \(array.ndim) does not match IR shape \(spec.shape)"
            )
        }
        for (axis, expectedDim) in spec.shape.enumerated() {
            if allowDynamic && expectedDim == -1 { continue }
            guard array.dim(axis) == expectedDim else {
                throw .modelConfigurationInvalid(
                    path: modelName,
                    reason: "tensor '\(spec.name)' axis \(axis) dim \(array.dim(axis)) != expected \(expectedDim)"
                )
            }
        }
    }

    private static func recordLayerTap(
        _ layerIdx: Int,
        array: MLXArray,
        snapshots: inout [Int: MLXArray],
        emitted: inout Set<Int>,
        tap: (any HiddenStateTap)?
    ) {
        snapshots[layerIdx] = array
        if emitted.insert(layerIdx).inserted {
            tap?.didProduceHiddenState(array, layerIndex: layerIdx)
        }
    }

    private static func collectGraphTaps(
        graph: DeclarativeIRGraph,
        env: [String: MLXArray],
        snapshots: inout [Int: MLXArray],
        emitted: inout Set<Int>,
        tap: (any HiddenStateTap)?
    ) {
        for spec in graph.layerOutputTaps {
            if let arr = env[spec.value] {
                recordLayerTap(spec.layerIndex, array: arr, snapshots: &snapshots, emitted: &emitted, tap: tap)
            }
        }
    }

    private static func emitFinalTap(
        graph: DeclarativeIRGraph,
        env: [String: MLXArray],
        tap: (any HiddenStateTap)?
    ) -> MLXArray? {
        guard let name = graph.finalHiddenOutput, let arr = env[name] else { return nil }
        tap?.didProduceFinalHiddenState(arr)
        return arr
    }

    private static func collectGraphOutputs(
        graph: DeclarativeIRGraph,
        env: [String: MLXArray]
    ) throws(BasaltError) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(graph.outputs.count)
        for name in graph.outputs {
            guard let arr = env[name] else {
                throw .modelInferenceError(details: "missing declared output '\(name)'")
            }
            out[name] = arr
        }
        return out
    }
}
