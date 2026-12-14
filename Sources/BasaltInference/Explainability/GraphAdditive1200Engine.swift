import BasaltCore
import Foundation
import MLX

public enum GraphAdditive1200Engine: Sendable {
    public static func evaluateGNAN(
        topology: GraphTopologyInput,
        kernel: GraphKernelMatrix,
        parameters: GNANParameters
    ) throws(BasaltError) -> GNANExplanation {
        try topology.validate()
        let n = topology.nodeCount
        let p = topology.featureDim
        guard parameters.featureShapes.count == p else {
            throw .invalidRequestStructure(details: "GNAN featureShapes count (\(parameters.featureShapes.count)) != featureDim (\(p))")
        }
        guard kernel.weights.count == n, kernel.weights.allSatisfy({ $0.count == n }) else {
            throw .invalidRequestStructure(details: "kernel matrix shape mismatch")
        }
        let xArr = MLXArray(topology.nodeFeatures.flatMap { $0.map(Float.init) }).reshaped(n, p)
        let kArr = MLXArray(kernel.weights.flatMap { $0.map(Float.init) }).reshaped(n, n)
        let rho = evalDistanceShape(kArr: kArr, shape: parameters.distanceShape)
        let phi = evalFeatureShapes(xArr: xArr, shapes: parameters.featureShapes, dim: p)
        let phiSum = MLX.sum(phi, axis: -1)
        let pairwise = rho * phiSum.expandedDimensions(axis: 0)
        let nodePreds = MLX.sum(pairwise, axis: -1) + MLXArray(Float(parameters.bias))
        let nodeFeatureAttr = MLX.sum(rho, axis: 0).expandedDimensions(axis: -1) * phi
        let nodeAttr = MLX.sum(nodeFeatureAttr, axis: -1)
        let graphPred = MLX.sum(nodePreds)
        eval([nodePreds, graphPred, nodeAttr, nodeFeatureAttr, pairwise])
        return buildGNANExplanation(
            dims: (n, p, parameters.bias),
            tensors: (nodePreds, graphPred, nodeAttr, nodeFeatureAttr, pairwise)
        )
    }

    public static func explainGraphSHAPIQ(_ request: GraphExplainRequest) throws(BasaltError) -> GraphExplainReport {
        try request.validate()
        let kernelMatrix = try GraphKernelComputer.compute(topology: request.topology, config: request.kernel)
        let params = request.gnanParameters ?? GNANParameters.deterministic(featureDim: request.topology.featureDim, seed: request.seed)
        let gnan = try evaluateGNAN(topology: request.topology, kernel: kernelMatrix, parameters: params)
        let labels = request.topology.resolvedNodeLabels()
        let game = try DeterministicMPNNGame(topology: request.topology, hops: request.mpnnLayers ?? request.hops, seed: request.seed)
        let iq = try solveMPNNWithMLX(game: game, index: request.index, maxOrder: request.order, banzhafP: request.banzhafP)
        let report = InteractionExplainReport(method: .polySHAP, featureLabels: labels, explanation: iq.explanation, topK: request.topK)
        return GraphExplainReport(
            method: .graphShapIQ, kernelKind: request.kernel.kind,
            nodeCount: request.topology.nodeCount, nodeLabels: labels, gnan: gnan
        ).withMetrics(
            interactions: report, evaluationsUsed: iq.evaluationsUsed,
            naiveEvaluations: iq.naiveEvaluations, mobiusTermCount: iq.mobiusTermCount,
            maxReceptiveFieldSize: iq.maxReceptiveFieldSize
        )
    }

    public static func explain(_ request: GraphExplainRequest) throws(BasaltError) -> GraphExplainReport {
        try request.validate()
        if request.method == .gnan {
            let kernelMatrix = try GraphKernelComputer.compute(topology: request.topology, config: request.kernel)
            let params = request.gnanParameters ?? GNANParameters.deterministic(featureDim: request.topology.featureDim, seed: request.seed)
            let gnan = try evaluateGNAN(topology: request.topology, kernel: kernelMatrix, parameters: params)
            return GraphExplainReport(
                method: .gnan, kernelKind: request.kernel.kind,
                nodeCount: request.topology.nodeCount, nodeLabels: request.topology.resolvedNodeLabels(), gnan: gnan
            ).withMetrics(interactions: nil, evaluationsUsed: 1, naiveEvaluations: 1, mobiusTermCount: request.topology.nodeCount, maxReceptiveFieldSize: 1)
        }
        return try explainGraphSHAPIQ(request)
    }

    public static func explainComposeGraph(
        _ spec: ComposeGraphSpec,
        method: GraphExplainMethod = .graphShapIQ,
        kernel: GraphKernelConfig = GraphKernelConfig(),
        order: Int = 2,
        hops: Int = 2
    ) throws(BasaltError) -> GraphExplainReport {
        let topology = try GraphTopologyInput(composeGraph: spec)
        var req = GraphExplainRequest(topology: topology, method: method)
        req.kernel = kernel
        req.order = order
        req.hops = hops
        return try explain(req)
    }
}

private extension GraphAdditive1200Engine {
    static func evalDistanceShape(kArr: MLXArray, shape: GNANShapeMLP) -> MLXArray {
        let width = max(1, shape.w1.count)
        let w1 = MLXArray(shape.w1.isEmpty ? [Float(0)] : shape.w1.map(Float.init)).reshaped(1, 1, width)
        let b1 = MLXArray(shape.b1.isEmpty ? [Float(0)] : shape.b1.map(Float.init)).reshaped(1, 1, width)
        let w2 = MLXArray(shape.w2.isEmpty ? [Float(0)] : shape.w2.map(Float.init)).reshaped(1, 1, width)
        let hidden = MLX.tanh(kArr.expandedDimensions(axis: -1) * w1 + b1)
        return MLX.sum(hidden * w2, axis: -1) + MLXArray(Float(shape.b2))
    }

    static func evalFeatureShapes(xArr: MLXArray, shapes: [GNANShapeMLP], dim p: Int) -> MLXArray {
        let width = max(1, shapes.map(\.w1.count).max() ?? 1)
        var w1Flat = [Float](repeating: 0, count: p * width)
        var b1Flat = [Float](repeating: 0, count: p * width)
        var w2Flat = [Float](repeating: 0, count: p * width)
        var b2Flat = [Float](repeating: 0, count: p)
        for k in 0 ..< p {
            let s = shapes[k]
            b2Flat[k] = Float(s.b2)
            for h in 0 ..< min(width, s.w1.count) {
                let idx = k * width + h
                w1Flat[idx] = Float(s.w1[h])
                b1Flat[idx] = Float(s.b1[h])
                w2Flat[idx] = Float(s.w2[h])
            }
        }
        let w1 = MLXArray(w1Flat).reshaped(1, p, width)
        let b1 = MLXArray(b1Flat).reshaped(1, p, width)
        let w2 = MLXArray(w2Flat).reshaped(1, p, width)
        let b2 = MLXArray(b2Flat).reshaped(1, p)
        let hidden = MLX.tanh(xArr.expandedDimensions(axis: -1) * w1 + b1)
        return MLX.sum(hidden * w2, axis: -1) + b2
    }

    static func buildGNANExplanation(
        dims: (n: Int, p: Int, bias: Double),
        tensors: (nodePreds: MLXArray, graphPred: MLXArray, nodeAttr: MLXArray, nodeFeatureAttr: MLXArray, pairwise: MLXArray)
    ) -> GNANExplanation {
        let nodePreds = tensors.nodePreds.asArray(Float.self).map(Double.init)
        let graphPred = Double(tensors.graphPred.item(Float.self))
        let nodeAttr = tensors.nodeAttr.asArray(Float.self).map(Double.init)
        let nfFlat = tensors.nodeFeatureAttr.asArray(Float.self).map(Double.init)
        let pwFlat = tensors.pairwise.asArray(Float.self).map(Double.init)
        let nodeFeatureAttr = (0 ..< dims.n).map { v in Array(nfFlat[(v * dims.p) ..< ((v + 1) * dims.p)]) }
        let pairwise = (0 ..< dims.n).map { u in Array(pwFlat[(u * dims.n) ..< ((u + 1) * dims.n)]) }
        let graphBias = Double(dims.n) * dims.bias
        let addErr = abs(graphPred - (graphBias + nodeAttr.reduce(0.0, +)))
        let nodeErr = (0 ..< dims.n).map { abs(nodePreds[$0] - (dims.bias + pairwise[$0].reduce(0.0, +))) }.max() ?? 0.0
        return GNANExplanation(
            nodePredictions: nodePreds, graphPrediction: graphPred, graphBias: graphBias,
            nodeAttributions: nodeAttr, nodeFeatureAttributions: nodeFeatureAttr, pairwiseNodeMatrix: pairwise
        ).withErrors(additivityError: addErr, nodeAdditivityError: nodeErr)
    }

    static func solveMPNNWithMLX(
        game: DeterministicMPNNGame,
        index: InteractionIndexKind,
        maxOrder: Int,
        banzhafP: Double
    ) throws(BasaltError) -> GraphSHAPIQResult {
        try GraphSHAPIQ.validateOptions(maxOrder: maxOrder, banzhafP: banzhafP)
        let n = game.nodeCount
        let prepared = prepareMPNNTensors(game: game)
        var globalMobius: [InteractionSubset: Double] = [:]
        var active = Set((0 ..< n).map { InteractionSubset(validatedSortedUnique: [$0]) })
        var baseline = 0.0, grand = 0.0, evals = 0, maxR = 0
        for u in 0 ..< n {
            let field = game.receptiveField(for: u).sorted()
            guard field.count <= Graph1200Limits.maxExactReceptiveField else {
                throw .invalidRequestStructure(details: "receptive field exceeds limit")
            }
            maxR = max(maxR, field.count)
            let vals = evalNodePowerSetMLX(node: u, field: field, nodeCount: n, prepared: prepared)
            let local = GraphSHAPIQ.fastMobiusTransform(vals, field: field)
            evals += vals.count; baseline += local.empty; grand += local.full
            for (subset, val) in local.terms { globalMobius[subset, default: 0.0] += val }
            for sub in GraphSHAPIQ.subsets(of: field, maxOrder: index == .shapley ? 1 : maxOrder) { active.insert(sub) }
        }
        let summary = GraphMobiusSummary(
            nodeCount: n, globalMobius: globalMobius, activeSubsets: active,
            baseline: baseline, grand: grand, evaluationsUsed: evals
        ).withMaxReceptiveFieldSize(maxR)
        return try GraphSHAPIQ.buildExplanation(summary: summary, index: index, maxOrder: maxOrder, banzhafP: banzhafP)
    }

    struct PreparedMPNN {
        let xProj: MLXArray
        let aNorm: MLXArray
        let layers: [(wSelfT: MLXArray, wMsgT: MLXArray, bias: MLXArray)]
        let outHead: MLXArray
        let outBias: MLXArray
    }

    static func prepareMPNNTensors(game: DeterministicMPNNGame) -> PreparedMPNN {
        let n = game.nodeCount, p = game.nodeFeatures.first?.count ?? 1, h = game.hiddenDim
        let xArr = MLXArray(game.nodeFeatures.flatMap { $0.map(Float.init) }).reshaped(n, p)
        let wIn = MLXArray(game.inputProj.flatMap { $0.map(Float.init) }).reshaped(h, p)
        let xProj = MLX.matmul(xArr, wIn.T)
        let aNorm = MLXArray(game.normIncoming.flatMap { $0.map(Float.init) }).reshaped(1, n, n)
        let layers = game.layers.map { layer in
            (
                wSelfT: MLXArray(layer.wSelf.flatMap { $0.map(Float.init) }).reshaped(h, h).T,
                wMsgT: MLXArray(layer.wMsg.flatMap { $0.map(Float.init) }).reshaped(h, h).T,
                bias: MLXArray(layer.bias.map(Float.init)).reshaped(1, 1, h)
            )
        }
        let outHead = MLXArray(game.outputHead.map(Float.init)).reshaped(h, 1)
        let outBias = MLXArray(Float(game.outputBias))
        return PreparedMPNN(xProj: xProj, aNorm: aNorm, layers: layers, outHead: outHead, outBias: outBias)
    }

    static func evalNodePowerSetMLX(node u: Int, field: [Int], nodeCount n: Int, prepared: PreparedMPNN) -> [Double] {
        let r = field.count
        let total = 1 << r
        var maskFlat = [Float](repeating: 0, count: total * n)
        for bits in 0 ..< total {
            let base = bits * n
            for pos in 0 ..< r where (bits & (1 << pos)) != 0 {
                maskFlat[base + field[pos]] = 1.0
            }
        }
        let maskArr = MLXArray(maskFlat).reshaped(total, n, 1)
        var state = prepared.xProj.expandedDimensions(axis: 0) * maskArr
        for layer in prepared.layers {
            let agg = MLX.matmul(prepared.aNorm, state)
            state = MLX.tanh(MLX.matmul(state, layer.wSelfT) + MLX.matmul(agg, layer.wMsgT) + layer.bias)
        }
        let nodeSlice = state[0..., u, 0...]
        let preds = MLX.matmul(nodeSlice, prepared.outHead).reshaped(total) + prepared.outBias
        eval(preds)
        return preds.asArray(Float.self).map(Double.init)
    }
}
