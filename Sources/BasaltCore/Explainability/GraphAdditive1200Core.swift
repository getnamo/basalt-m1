import Foundation

public enum Graph1200Limits: Sendable {
    public static let maxNodes = 64
    public static let maxFeaturesPerNode = 128
    public static let maxEdges = 2048
    public static let maxHops = 6
    public static let maxOrder = 3
    public static let maxExactReceptiveField = 12
    public static let maxBodyBytes = 2 * 1024 * 1024
}

public struct GraphEdge1200: Sendable, Equatable, Hashable, Codable {
    public var source: Int
    public var target: Int
    public var weight: Double

    public init(source: Int, target: Int, weight: Double = 1.0) {
        self.source = source; self.target = target; self.weight = weight
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        source = try c.decode(Int.self, forKey: .source)
        target = try c.decode(Int.self, forKey: .target)
        weight = try c.decodeIfPresent(Double.self, forKey: .weight) ?? 1.0
    }
}

public enum GraphDistanceKernelKind: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case shortestPath = "shortest_path"
    case ppr = "ppr"
    case diffusion = "diffusion"
}

public struct GraphKernelConfig: Sendable, Equatable, Codable {
    public var kind: GraphDistanceKernelKind = .ppr
    public var gamma: Double = 1.0
    public var alpha: Double = 0.15
    public var time: Double = 1.0
    public var maxHops: Int?

    public init(kind: GraphDistanceKernelKind = .ppr, gamma: Double = 1.0, alpha: Double = 0.15, time: Double = 1.0, maxHops: Int? = nil) {
        self.kind = kind; self.gamma = gamma; self.alpha = alpha; self.time = time; self.maxHops = maxHops
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        kind = try c.decodeIfPresent(GraphDistanceKernelKind.self, forKey: .kind) ?? .ppr
        gamma = try c.decodeIfPresent(Double.self, forKey: .gamma) ?? 1.0
        alpha = try c.decodeIfPresent(Double.self, forKey: .alpha) ?? 0.15
        time = try c.decodeIfPresent(Double.self, forKey: .time) ?? 1.0
        maxHops = try c.decodeIfPresent(Int.self, forKey: .maxHops)
    }

    public func validate() throws(BasaltError) {
        guard gamma.isFinite, gamma > 0.0, alpha.isFinite, alpha > 0.0, alpha < 1.0, time.isFinite, time >= 0.0 else {
            throw .invalidRequestStructure(details: "invalid graph kernel parameters")
        }
        if let maxHops, !(0 ... Graph1200Limits.maxHops).contains(maxHops) {
            throw .invalidRequestStructure(details: "graph kernel maxHops must be in 0...\(Graph1200Limits.maxHops)")
        }
    }
}

public enum GraphExplainMethod: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case gnan = "gnan"
    case graphShapIQ = "graph_shap_iq"
}

public struct GraphTopologyInput: Sendable, Equatable, Codable {
    public var nodeCount: Int
    public var nodeLabels: [String]?
    public var edges: [GraphEdge1200]
    public var nodeFeatures: [[Double]]
    public var directed: Bool
    public var featureLabels: [String]?

    public init(nodeCount: Int, nodeLabels: [String]? = nil, edges: [GraphEdge1200], nodeFeatures: [[Double]], directed: Bool = false, featureLabels: [String]? = nil) {
        self.nodeCount = nodeCount; self.nodeLabels = nodeLabels; self.edges = edges
        self.nodeFeatures = nodeFeatures; self.directed = directed; self.featureLabels = featureLabels
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        nodeCount = try c.decode(Int.self, forKey: .nodeCount); nodeLabels = try c.decodeIfPresent([String].self, forKey: .nodeLabels)
        edges = try c.decodeIfPresent([GraphEdge1200].self, forKey: .edges) ?? []; nodeFeatures = try c.decode([[Double]].self, forKey: .nodeFeatures)
        directed = try c.decodeIfPresent(Bool.self, forKey: .directed) ?? false; featureLabels = try c.decodeIfPresent([String].self, forKey: .featureLabels)
    }

    public var featureDim: Int { nodeFeatures.first?.count ?? 0 }
    public func resolvedNodeLabels() -> [String] { (nodeLabels?.count == nodeCount ? nodeLabels : nil) ?? (0 ..< nodeCount).map { "n\($0)" } }

    public func validate() throws(BasaltError) {
        guard (1 ... Graph1200Limits.maxNodes).contains(nodeCount), edges.count <= Graph1200Limits.maxEdges else {
            throw .invalidRequestStructure(details: "nodeCount or edges count exceeds limits")
        }
        guard nodeFeatures.count == nodeCount, let dim = nodeFeatures.first?.count, (1 ... Graph1200Limits.maxFeaturesPerNode).contains(dim),
              nodeFeatures.allSatisfy({ $0.count == dim && $0.allSatisfy(\.isFinite) }) else {
            throw .invalidRequestStructure(details: "nodeFeatures must match nodeCount and have uniform finite columns")
        }
        guard edges.allSatisfy({ (0 ..< nodeCount).contains($0.source) && (0 ..< nodeCount).contains($0.target) && $0.weight.isFinite && $0.weight > 0.0 }) else {
            throw .invalidRequestStructure(details: "edge endpoints out of range or non-positive weight")
        }
        if (nodeLabels != nil && nodeLabels?.count != nodeCount) || (featureLabels != nil && featureLabels?.count != dim) {
            throw .invalidRequestStructure(details: "nodeLabels or featureLabels count mismatch")
        }
    }

    public func permuted(by permutation: [Int]) throws(BasaltError) -> GraphTopologyInput {
        try validate()
        guard permutation.count == nodeCount, Set(permutation).count == nodeCount, permutation.allSatisfy({ (0 ..< nodeCount).contains($0) }) else {
            throw .invalidRequestStructure(details: "permutation must be a bijection on 0..<\(nodeCount)")
        }
        var newFeatures = Array(repeating: [Double](), count: nodeCount), newLabels = nodeLabels.map { Array(repeating: "", count: $0.count) }
        for old in 0 ..< nodeCount {
            newFeatures[permutation[old]] = nodeFeatures[old]
            if let oldLabels = nodeLabels { newLabels?[permutation[old]] = oldLabels[old] }
        }
        let newEdges = edges.map { GraphEdge1200(source: permutation[$0.source], target: permutation[$0.target], weight: $0.weight) }
        return GraphTopologyInput(nodeCount: nodeCount, nodeLabels: newLabels, edges: newEdges, nodeFeatures: newFeatures, directed: directed, featureLabels: featureLabels)
    }

    public init(composeGraph: ComposeGraphSpec, nodeFeatures customFeatures: [[Double]]? = nil, directed: Bool = true) throws(BasaltError) {
        let count = composeGraph.steps.count
        guard (1 ... Graph1200Limits.maxNodes).contains(count) else { throw .invalidRequestStructure(details: "composeGraph steps count out of range") }
        let indexByID = Dictionary(uniqueKeysWithValues: composeGraph.steps.enumerated().map { ($1.id, $0) })
        var builtEdges: [GraphEdge1200] = [], inDeg = Array(repeating: 0, count: count), outDeg = Array(repeating: 0, count: count)
        for (targetIdx, step) in composeGraph.steps.enumerated() {
            for dep in step.needs {
                guard let srcIdx = indexByID[dep] else { continue }
                builtEdges.append(GraphEdge1200(source: srcIdx, target: targetIdx, weight: 1.0)); outDeg[srcIdx] += 1; inDeg[targetIdx] += 1
            }
        }
        let features = customFeatures ?? composeGraph.steps.enumerated().map { idx, step in
            [Double(GraphStepType.allCases.firstIndex(of: step.type) ?? 0) + 1.0, Double(inDeg[idx]), Double(outDeg[idx]), step.retry != nil ? 1.0 : 0.0, step.epistemic != nil ? 1.0 : 0.0]
        }
        let autoLabels = customFeatures == nil ? ["step_type", "in_degree", "out_degree", "has_retry", "has_epistemic"] : nil
        self.init(nodeCount: count, nodeLabels: composeGraph.steps.map(\.id), edges: builtEdges, nodeFeatures: features, directed: directed)
        self.featureLabels = autoLabels
        try validate()
    }
}

public struct GraphKernelMatrix: Sendable, Equatable, Codable {
    public var weights: [[Double]]
    public var hopDistances: [[Int]]

    public init(weights: [[Double]], hopDistances: [[Int]]) { self.weights = weights; self.hopDistances = hopDistances }

    public func receptiveFields(hops: Int) -> [[Int]] {
        (0 ..< hopDistances.count).map { u in (0 ..< hopDistances.count).filter { hopDistances[u][$0] <= hops } }
    }
}

public enum GraphKernelComputer: Sendable {
    public static func compute(topology: GraphTopologyInput, config: GraphKernelConfig) throws(BasaltError) -> GraphKernelMatrix {
        try topology.validate()
        try config.validate()
        let incoming = incomingAdjacencyMatrix(topology: topology)
        let hops = computeHopDistances(incoming: incoming)
        var weights: [[Double]] = switch config.kind {
        case .shortestPath: computeShortestPathKernel(incoming: incoming, gamma: config.gamma)
        case .ppr: try computePPRKernel(incoming: incoming, alpha: config.alpha)
        case .diffusion: computeDiffusionKernel(directed: topology.directed, incoming: incoming, time: config.time)
        }
        if let maxHops = config.maxHops {
            for u in 0 ..< topology.nodeCount { for v in 0 ..< topology.nodeCount where hops[u][v] > maxHops { weights[u][v] = 0.0 } }
        }
        return GraphKernelMatrix(weights: weights, hopDistances: hops)
    }

    static func incomingAdjacencyMatrix(topology: GraphTopologyInput) -> [[Double]] {
        var adj = Array(repeating: Array(repeating: 0.0, count: topology.nodeCount), count: topology.nodeCount)
        for edge in topology.edges {
            adj[edge.target][edge.source] += edge.weight
            if !topology.directed, edge.source != edge.target { adj[edge.source][edge.target] += edge.weight }
        }
        return adj
    }

    static func computeHopDistances(incoming: [[Double]]) -> [[Int]] {
        let n = incoming.count
        var result = Array(repeating: Array(repeating: Int.max, count: n), count: n)
        for u in 0 ..< n {
            var queue = [u], head = 0
            result[u][u] = 0
            while head < queue.count {
                let curr = queue[head]; head += 1
                for v in 0 ..< n where incoming[curr][v] > 0.0 && result[u][v] == Int.max {
                    result[u][v] = result[u][curr] + 1; queue.append(v)
                }
            }
        }
        return result
    }

    private static func computeShortestPathKernel(incoming: [[Double]], gamma: Double) -> [[Double]] {
        let n = incoming.count
        var cost = Array(repeating: Array(repeating: Double.infinity, count: n), count: n)
        for u in 0 ..< n {
            cost[u][u] = 0.0
            for v in 0 ..< n where incoming[u][v] > 0.0 && u != v { cost[u][v] = incoming[u][v] }
        }
        return (0 ..< n).map { u in
            var dist = Array(repeating: Double.infinity, count: n), visited = Array(repeating: false, count: n)
            dist[u] = 0.0
            for _ in 0 ..< n {
                guard let best = (0 ..< n).filter({ !visited[$0] && dist[$0].isFinite }).min(by: { dist[$0] < dist[$1] }) else { break }
                visited[best] = true
                for nxt in 0 ..< n where cost[best][nxt].isFinite { dist[nxt] = min(dist[nxt], dist[best] + cost[best][nxt]) }
            }
            return dist.map { $0.isFinite ? Foundation.exp(-gamma * $0) : 0.0 }
        }
    }

    private static func computePPRKernel(incoming: [[Double]], alpha: Double) throws(BasaltError) -> [[Double]] {
        let n = incoming.count
        var lhs = Array(repeating: Array(repeating: 0.0, count: n), count: n)
        var rhs = Array(repeating: Array(repeating: 0.0, count: n), count: n)
        for u in 0 ..< n {
            let deg = incoming[u].reduce(0.0, +)
            lhs[u][u] = 1.0; rhs[u][u] = alpha
            for v in 0 ..< n { lhs[u][v] -= (1.0 - alpha) * (deg > 0.0 ? incoming[u][v] / deg : (u == v ? 1.0 : 0.0)) }
        }
        return try solveLinearMultiRHS(matrix: lhs, rhs: rhs)
    }

    private static func computeDiffusionKernel(directed: Bool, incoming: [[Double]], time: Double) -> [[Double]] {
        let n = incoming.count, degs = incoming.map { $0.reduce(0.0, +) }
        var laplacian = Array(repeating: Array(repeating: 0.0, count: n), count: n)
        for u in 0 ..< n where degs[u] > 0.0 {
            laplacian[u][u] = 1.0
            for v in 0 ..< n where incoming[u][v] > 0.0 {
                let denom = directed ? degs[u] : Foundation.sqrt(degs[u] * degs[v])
                if denom > 0.0 { laplacian[u][v] -= incoming[u][v] / denom }
            }
        }
        return matrixExponential(laplacian.map { $0.map { -time * $0 } })
    }

    private static func solveLinearMultiRHS(matrix: [[Double]], rhs: [[Double]]) throws(BasaltError) -> [[Double]] {
        let n = matrix.count
        var a = matrix, b = rhs
        for col in 0 ..< n {
            let pivot = (col ..< n).max { abs(a[$0][col]) < abs(a[$1][col]) } ?? col
            guard abs(a[pivot][col]) > 1e-14 else { throw .inferenceError("PPR linear system is singular") }
            if pivot != col { a.swapAt(col, pivot); b.swapAt(col, pivot) }
            let inv = 1.0 / a[col][col]
            for j in col ..< n { a[col][j] *= inv }
            for j in 0 ..< n { b[col][j] *= inv }
            for row in 0 ..< n where row != col && a[row][col] != 0.0 {
                let f = a[row][col]
                for j in col ..< n { a[row][j] -= f * a[col][j] }
                for j in 0 ..< n { b[row][j] -= f * b[col][j] }
            }
        }
        return b
    }

    private static func matrixExponential(_ mat: [[Double]]) -> [[Double]] {
        let n = mat.count, normInf = mat.map { $0.reduce(0.0) { $0 + abs($1) } }.max() ?? 0.0
        let s = normInf > 0.25 ? min(16, max(1, Int(Foundation.ceil(Foundation.log2(normInf / 0.25))))) : 0
        let scale = Foundation.pow(0.5, Double(s))
        let scaled = mat.map { $0.map { $0 * scale } }
        var acc = (0 ..< n).map { i in (0 ..< n).map { $0 == i ? 1.0 : 0.0 } }, term = acc
        for k in 1 ... 12 {
            term = matMul(term, scaled)
            let invK = 1.0 / Double(k)
            for i in 0 ..< n { for j in 0 ..< n { term[i][j] *= invK; acc[i][j] += term[i][j] } }
        }
        for _ in 0 ..< s { acc = matMul(acc, acc) }
        return acc
    }

    private static func matMul(_ a: [[Double]], _ b: [[Double]]) -> [[Double]] {
        let n = a.count
        var out = Array(repeating: Array(repeating: 0.0, count: n), count: n)
        for i in 0 ..< n { for k in 0 ..< n where a[i][k] != 0.0 { for j in 0 ..< n { out[i][j] += a[i][k] * b[k][j] } } }
        return out
    }
}

public struct GNANShapeMLP: Sendable, Equatable, Codable {
    public var w1: [Double], b1: [Double], w2: [Double], b2: Double

    public init(w1: [Double], b1: [Double], w2: [Double], b2: Double) { self.w1 = w1; self.b1 = b1; self.w2 = w2; self.b2 = b2 }

    public func evaluate(_ z: Double) -> Double { w1.indices.reduce(b2) { $0 + w2[$1] * Foundation.tanh(w1[$1] * z + b1[$1]) } }

    public static func deterministic(rng: inout SplitMix64, hiddenWidth: Int = 6, scale: Double = 0.5) -> GNANShapeMLP {
        GNANShapeMLP(
            w1: (0 ..< hiddenWidth).map { _ in uniformSigned(&rng) * scale },
            b1: (0 ..< hiddenWidth).map { _ in uniformSigned(&rng) * 0.25 },
            w2: (0 ..< hiddenWidth).map { _ in uniformSigned(&rng) * scale },
            b2: uniformSigned(&rng) * 0.1
        )
    }

    static func uniformSigned(_ rng: inout SplitMix64) -> Double { (Double(rng.next() >> 11) / Double(1 << 53)) * 2.0 - 1.0 }
}

public struct GNANParameters: Sendable, Equatable, Codable {
    public var bias: Double, featureShapes: [GNANShapeMLP], distanceShape: GNANShapeMLP

    public init(bias: Double, featureShapes: [GNANShapeMLP], distanceShape: GNANShapeMLP) {
        self.bias = bias; self.featureShapes = featureShapes; self.distanceShape = distanceShape
    }

    public static func deterministic(featureDim: Int, seed: UInt64 = 42, hiddenWidth: Int = 6) -> GNANParameters {
        var rng = SplitMix64(seed: seed)
        let features = (0 ..< featureDim).map { _ in GNANShapeMLP.deterministic(rng: &rng, hiddenWidth: hiddenWidth, scale: 0.6) }
        return GNANParameters(bias: GNANShapeMLP.uniformSigned(&rng) * 0.2, featureShapes: features, distanceShape: GNANShapeMLP.deterministic(rng: &rng, hiddenWidth: hiddenWidth, scale: 0.7))
    }
}

public struct GNANExplanation: Sendable, Equatable, Codable {
    public var nodePredictions: [Double], graphPrediction: Double, graphBias: Double
    public var nodeAttributions: [Double], nodeFeatureAttributions: [[Double]], pairwiseNodeMatrix: [[Double]]
    public var additivityError: Double = 0.0, nodeAdditivityError: Double = 0.0

    public init(nodePredictions: [Double], graphPrediction: Double, graphBias: Double, nodeAttributions: [Double], nodeFeatureAttributions: [[Double]], pairwiseNodeMatrix: [[Double]]) {
        self.nodePredictions = nodePredictions; self.graphPrediction = graphPrediction; self.graphBias = graphBias
        self.nodeAttributions = nodeAttributions; self.nodeFeatureAttributions = nodeFeatureAttributions; self.pairwiseNodeMatrix = pairwiseNodeMatrix
    }

    public func withErrors(additivityError: Double, nodeAdditivityError: Double) -> GNANExplanation {
        var copy = self; copy.additivityError = additivityError; copy.nodeAdditivityError = nodeAdditivityError; return copy
    }
}

public struct GNANModel: Sendable, Equatable, Codable {
    public var parameters: GNANParameters
    public init(parameters: GNANParameters) { self.parameters = parameters }

    public func explain(topology: GraphTopologyInput, kernel: GraphKernelMatrix) throws(BasaltError) -> GNANExplanation {
        try topology.validate()
        let n = topology.nodeCount, p = topology.featureDim
        guard parameters.featureShapes.count == p else { throw .invalidRequestStructure(details: "GNAN featureShapes count mismatch") }
        let phi = (0 ..< n).map { v in (0 ..< p).map { k in parameters.featureShapes[k].evaluate(topology.nodeFeatures[v][k]) } }
        let phiSum = phi.map { $0.reduce(0.0, +) }
        let rho = (0 ..< n).map { u in (0 ..< n).map { v in parameters.distanceShape.evaluate(kernel.weights[u][v]) } }
        let pairwise = (0 ..< n).map { u in (0 ..< n).map { v in rho[u][v] * phiSum[v] } }
        let nodePreds = (0 ..< n).map { u in parameters.bias + pairwise[u].reduce(0.0, +) }
        let nodeFeatureAttr = (0 ..< n).map { v in let c = (0 ..< n).reduce(0.0) { $0 + rho[$1][v] }; return (0 ..< p).map { c * phi[v][$0] } }
        let nodeAttr = nodeFeatureAttr.map { $0.reduce(0.0, +) }, graphPred = nodePreds.reduce(0.0, +), graphBias = Double(n) * parameters.bias
        let nodeErr = (0 ..< n).map { abs(nodePreds[$0] - (parameters.bias + pairwise[$0].reduce(0.0, +))) }.max() ?? 0.0
        return GNANExplanation(nodePredictions: nodePreds, graphPrediction: graphPred, graphBias: graphBias, nodeAttributions: nodeAttr, nodeFeatureAttributions: nodeFeatureAttr, pairwiseNodeMatrix: pairwise)
            .withErrors(additivityError: abs(graphPred - (graphBias + nodeAttr.reduce(0.0, +))), nodeAdditivityError: nodeErr)
    }
}

public protocol MessagePassingGraphGame: Sendable {
    var nodeCount: Int { get }
    func receptiveField(for node: Int) -> [Int]
    func evaluateNode(_ node: Int, coalition: CoalitionMask) throws(BasaltError) -> Double
}

public struct MPNNLayerWeights: Sendable, Equatable, Codable {
    public var wSelf: [[Double]], wMsg: [[Double]], bias: [Double]
    public init(wSelf: [[Double]], wMsg: [[Double]], bias: [Double]) { self.wSelf = wSelf; self.wMsg = wMsg; self.bias = bias }
}

public struct DeterministicMPNNGame: MessagePassingGraphGame, Sendable {
    public let nodeCount: Int, hiddenDim: Int, layers: [MPNNLayerWeights]
    public let inputProj: [[Double]], outputHead: [Double], outputBias: Double
    public let normIncoming: [[Double]], nodeFeatures: [[Double]]
    private let fields: [[Int]]

    public init(topology: GraphTopologyInput, hops: Int, seed: UInt64 = 42) throws(BasaltError) {
        try topology.validate()
        guard (1 ... Graph1200Limits.maxHops).contains(hops) else { throw .invalidRequestStructure(details: "MPNN hops out of range") }
        let n = topology.nodeCount, p = topology.featureDim, h = max(2, min(8, p))
        var rng = SplitMix64(seed: seed ^ 0xA5A5_5A5A_1200)
        self.nodeCount = n; self.hiddenDim = h; self.nodeFeatures = topology.nodeFeatures
        let incoming = GraphKernelComputer.incomingAdjacencyMatrix(topology: topology)
        self.normIncoming = incoming.map { row in let s = row.reduce(0.0, +); return s > 0.0 ? row.map { $0 / s } : row }
        self.fields = GraphKernelMatrix(weights: [], hopDistances: GraphKernelComputer.computeHopDistances(incoming: incoming)).receptiveFields(hops: hops)
        self.inputProj = (0 ..< h).map { _ in (0 ..< p).map { _ in GNANShapeMLP.uniformSigned(&rng) * 0.6 } }
        self.layers = (0 ..< hops).map { _ in
            MPNNLayerWeights(
                wSelf: (0 ..< h).map { _ in (0 ..< h).map { _ in GNANShapeMLP.uniformSigned(&rng) * 0.5 } },
                wMsg: (0 ..< h).map { _ in (0 ..< h).map { _ in GNANShapeMLP.uniformSigned(&rng) * 0.7 } },
                bias: (0 ..< h).map { _ in GNANShapeMLP.uniformSigned(&rng) * 0.15 }
            )
        }
        self.outputHead = (0 ..< h).map { _ in GNANShapeMLP.uniformSigned(&rng) * 0.8 }
        self.outputBias = GNANShapeMLP.uniformSigned(&rng) * 0.1
    }

    public func receptiveField(for node: Int) -> [Int] { fields[node] }

    public func evaluateNode(_ node: Int, coalition: CoalitionMask) throws(BasaltError) -> Double {
        var state: [[Double]] = (0 ..< nodeCount).map { v in
            guard coalition.contains(v) else { return Array(repeating: 0.0, count: hiddenDim) }
            return (0 ..< hiddenDim).map { i in zip(inputProj[i], nodeFeatures[v]).reduce(0.0) { $0 + $1.0 * $1.1 } }
        }
        for layer in layers { state = stepLayer(layer, prev: state) }
        return zip(outputHead, state[node]).reduce(outputBias) { $0 + $1.0 * $1.1 }
    }

    private func stepLayer(_ layer: MPNNLayerWeights, prev: [[Double]]) -> [[Double]] {
        (0 ..< nodeCount).map { u in
            var agg = Array(repeating: 0.0, count: hiddenDim)
            for v in 0 ..< nodeCount where normIncoming[u][v] != 0.0 {
                let w = normIncoming[u][v]; for d in 0 ..< hiddenDim { agg[d] += w * prev[v][d] }
            }
            return (0 ..< hiddenDim).map { d in
                var pre = layer.bias[d]
                for k in 0 ..< hiddenDim { pre += layer.wSelf[d][k] * prev[u][k] + layer.wMsg[d][k] * agg[k] }
                return Foundation.tanh(pre)
            }
        }
    }
}

public struct GraphMobiusSummary: Sendable {
    public var nodeCount: Int, globalMobius: [InteractionSubset: Double], activeSubsets: Set<InteractionSubset>
    public var baseline: Double, grand: Double, evaluationsUsed: Int, maxReceptiveFieldSize: Int = 0
    public init(nodeCount: Int, globalMobius: [InteractionSubset: Double], activeSubsets: Set<InteractionSubset>, baseline: Double, grand: Double, evaluationsUsed: Int) {
        self.nodeCount = nodeCount; self.globalMobius = globalMobius; self.activeSubsets = activeSubsets
        self.baseline = baseline; self.grand = grand; self.evaluationsUsed = evaluationsUsed
    }
    public func withMaxReceptiveFieldSize(_ size: Int) -> GraphMobiusSummary { var c = self; c.maxReceptiveFieldSize = size; return c }
}

public struct GraphSHAPIQResult: Sendable, Equatable, Codable {
    public var explanation: InteractionExplanation
    public var evaluationsUsed: Int, naiveEvaluations: Int, mobiusTermCount: Int, maxReceptiveFieldSize: Int
    public init(explanation: InteractionExplanation, evaluationsUsed: Int, naiveEvaluations: Int, mobiusTermCount: Int, maxReceptiveFieldSize: Int) {
        self.explanation = explanation; self.evaluationsUsed = evaluationsUsed
        self.naiveEvaluations = naiveEvaluations; self.mobiusTermCount = mobiusTermCount; self.maxReceptiveFieldSize = maxReceptiveFieldSize
    }
}

public enum GraphSHAPIQ: Sendable {
    public static func solve(game: some MessagePassingGraphGame, index: InteractionIndexKind, maxOrder: Int, banzhafP: Double = 0.5) throws(BasaltError) -> GraphSHAPIQResult {
        try validateOptions(maxOrder: maxOrder, banzhafP: banzhafP)
        let n = game.nodeCount
        var globalMobius: [InteractionSubset: Double] = [:], active = Set((0 ..< n).map { InteractionSubset(validatedSortedUnique: [$0]) })
        var baseline = 0.0, grand = 0.0, evals = 0, maxR = 0
        for u in 0 ..< n {
            let field = game.receptiveField(for: u).sorted()
            guard field.count <= Graph1200Limits.maxExactReceptiveField else { throw .invalidRequestStructure(details: "receptive field exceeds limit") }
            maxR = max(maxR, field.count)
            var vals: [Double] = []
            vals.reserveCapacity(1 << field.count)
            for bits in 0 ..< (1 << field.count) {
                var mask = CoalitionMask(featureCount: n)
                for pos in 0 ..< field.count where (bits & (1 << pos)) != 0 { mask.insert(field[pos]) }
                vals.append(try game.evaluateNode(u, coalition: mask))
            }
            let local = fastMobiusTransform(vals, field: field)
            evals += vals.count; baseline += local.empty; grand += local.full
            for (subset, val) in local.terms { globalMobius[subset, default: 0.0] += val }
            for sub in subsets(of: field, maxOrder: index == .shapley ? 1 : maxOrder) { active.insert(sub) }
        }
        let summary = GraphMobiusSummary(nodeCount: n, globalMobius: globalMobius, activeSubsets: active, baseline: baseline, grand: grand, evaluationsUsed: evals).withMaxReceptiveFieldSize(maxR)
        return try buildExplanation(summary: summary, index: index, maxOrder: maxOrder, banzhafP: banzhafP)
    }

    public static func validateOptions(maxOrder: Int, banzhafP: Double) throws(BasaltError) {
        guard (1 ... Graph1200Limits.maxOrder).contains(maxOrder), banzhafP.isFinite, banzhafP > 0.0, banzhafP < 1.0 else {
            throw .invalidRequestStructure(details: "GraphSHAP-IQ maxOrder must be in 1...\(Graph1200Limits.maxOrder) and banzhafP in (0, 1)")
        }
    }

    public static func fastMobiusTransform(_ values: [Double], field: [Int]) -> (empty: Double, full: Double, terms: [(InteractionSubset, Double)]) {
        let r = field.count, total = values.count
        var mobius = values
        for bit in 0 ..< r { let step = 1 << bit; for bits in 0 ..< total where (bits & step) != 0 { mobius[bits] -= mobius[bits ^ step] } }
        let terms: [(InteractionSubset, Double)] = (1 ..< total).compactMap { bits in
            guard abs(mobius[bits]) > 0.0 else { return nil }
            return (InteractionSubset(validatedSortedUnique: (0 ..< r).compactMap { (bits & (1 << $0)) != 0 ? field[$0] : nil }), mobius[bits])
        }
        return (values[0], values[total - 1], terms)
    }

    public static func subsets(of sortedIndices: [Int], maxOrder: Int) -> [InteractionSubset] {
        var out: [InteractionSubset] = []
        for i in 0 ..< sortedIndices.count {
            out.append(InteractionSubset(validatedSortedUnique: [sortedIndices[i]]))
            guard maxOrder >= 2 else { continue }
            for j in (i + 1) ..< sortedIndices.count {
                out.append(InteractionSubset(validatedSortedUnique: [sortedIndices[i], sortedIndices[j]]))
                guard maxOrder >= 3 else { continue }
                for k in (j + 1) ..< sortedIndices.count { out.append(InteractionSubset(validatedSortedUnique: [sortedIndices[i], sortedIndices[j], sortedIndices[k]])) }
            }
        }
        return out
    }

    public static func buildExplanation(summary: GraphMobiusSummary, index: InteractionIndexKind, maxOrder: Int, banzhafP: Double) throws(BasaltError) -> GraphSHAPIQResult {
        try validateOptions(maxOrder: maxOrder, banzhafP: banzhafP)
        let n = summary.nodeCount, effectiveOrder = index == .shapley ? 1 : maxOrder
        let targets = n <= 12 ? try InteractionFrontier.full(order: min(effectiveOrder, n)).subsets(featureCount: n) : summary.activeSubsets.sorted()
        let entries = convertMobius(summary.globalMobius, targets: targets, index: index, maxOrder: maxOrder, banzhafP: banzhafP)
        let effErr = (index == .sii || index == .banzhaf) ? 0.0 : abs(entries.reduce(0.0) { $0 + $1.value } - (summary.grand - summary.baseline))
        let explanation = InteractionExplanation(featureCount: n, baselineValue: summary.baseline, grandCoalitionValue: summary.grand, index: index, maxOrder: effectiveOrder, entries: entries)
            .withDiagnostics(efficiencyError: effErr, evaluationsUsed: summary.evaluationsUsed, isExact: true, conditionNumberEstimate: 1.0)
        return GraphSHAPIQResult(explanation: explanation, evaluationsUsed: summary.evaluationsUsed, naiveEvaluations: n <= 50 ? n * (1 << n) : Int.max, mobiusTermCount: summary.globalMobius.count, maxReceptiveFieldSize: summary.maxReceptiveFieldSize)
    }

    private static func convertMobius(_ mobius: [InteractionSubset: Double], targets: [InteractionSubset], index: InteractionIndexKind, maxOrder: Int, banzhafP: Double) -> [InteractionEntry] {
        if index == .kSII {
            var siiMap: [InteractionSubset: Double] = [:]
            for (t, m) in mobius { for sub in subsets(of: t.indices, maxOrder: maxOrder) { siiMap[sub, default: 0.0] += m / Double(t.order - sub.order + 1) } }
            return PolySHAPCore.siiToKSII(sii: siiMap, subsets: targets, maxOrder: maxOrder)
        }
        var acc: [InteractionSubset: Double] = [:]
        let cap = index == .shapley ? 1 : maxOrder
        for (t, m) in mobius {
            for sub in subsets(of: t.indices, maxOrder: cap) {
                let w: Double = switch index {
                case .shapley: 1.0 / Double(t.order)
                case .sii: 1.0 / Double(t.order - sub.order + 1)
                case .faithSHAP: LogCombinatorics.faithSHAPUnanimityWeight(unanimitySize: t.order, subsetSize: sub.order, maxOrder: maxOrder)
                case .banzhaf: Foundation.pow(banzhafP, Double(t.order - sub.order))
                case .kSII: 0.0
                }
                acc[sub, default: 0.0] += m * w
            }
        }
        return targets.map { InteractionEntry(subset: $0, value: acc[$0] ?? 0.0) }
    }
}

public struct GraphExplainRequest: Sendable, Equatable, Codable {
    public var topology: GraphTopologyInput
    public var method: GraphExplainMethod = .graphShapIQ
    public var kernel: GraphKernelConfig = GraphKernelConfig()
    public var index: InteractionIndexKind = .faithSHAP
    public var order: Int = 2, hops: Int = 2, banzhafP: Double = 0.5, topK: Int = 16, seed: UInt64 = 42
    public var gnanParameters: GNANParameters?, mpnnLayers: Int?

    public init(topology: GraphTopologyInput, method: GraphExplainMethod = .graphShapIQ) { self.topology = topology; self.method = method }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        topology = try c.decode(GraphTopologyInput.self, forKey: .topology)
        method = try c.decodeIfPresent(GraphExplainMethod.self, forKey: .method) ?? .graphShapIQ
        kernel = try c.decodeIfPresent(GraphKernelConfig.self, forKey: .kernel) ?? GraphKernelConfig()
        index = try c.decodeIfPresent(InteractionIndexKind.self, forKey: .index) ?? .faithSHAP
        order = try c.decodeIfPresent(Int.self, forKey: .order) ?? 2; hops = try c.decodeIfPresent(Int.self, forKey: .hops) ?? 2
        banzhafP = try c.decodeIfPresent(Double.self, forKey: .banzhafP) ?? 0.5; topK = try c.decodeIfPresent(Int.self, forKey: .topK) ?? 16
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42
        gnanParameters = try c.decodeIfPresent(GNANParameters.self, forKey: .gnanParameters); mpnnLayers = try c.decodeIfPresent(Int.self, forKey: .mpnnLayers)
    }

    public func validate() throws(BasaltError) {
        try topology.validate()
        try kernel.validate()
        guard (1 ... Graph1200Limits.maxOrder).contains(order), (1 ... Graph1200Limits.maxHops).contains(hops),
              banzhafP.isFinite, banzhafP > 0.0, banzhafP < 1.0, (1 ... ExplainabilityLimits.maxTopK).contains(topK) else {
            throw .invalidRequestStructure(details: "invalid graph explain order, hops, banzhafP, or topK")
        }
        if let mpnnLayers, !(1 ... Graph1200Limits.maxHops).contains(mpnnLayers) { throw .invalidRequestStructure(details: "mpnnLayers out of range") }
        if let gnanParameters, gnanParameters.featureShapes.count != topology.featureDim { throw .invalidRequestStructure(details: "gnanParameters featureDim mismatch") }
    }
}

public struct GraphExplainReport: Sendable, Equatable, Codable {
    public var method: GraphExplainMethod, kernelKind: GraphDistanceKernelKind
    public var nodeCount: Int, nodeLabels: [String], gnan: GNANExplanation
    public var interactions: InteractionExplainReport?
    public var evaluationsUsed: Int = 1, naiveEvaluations: Int = 1, mobiusTermCount: Int = 0, maxReceptiveFieldSize: Int = 1

    public init(method: GraphExplainMethod, kernelKind: GraphDistanceKernelKind, nodeCount: Int, nodeLabels: [String], gnan: GNANExplanation) {
        self.method = method; self.kernelKind = kernelKind; self.nodeCount = nodeCount; self.nodeLabels = nodeLabels; self.gnan = gnan
    }

    public func withMetrics(interactions: InteractionExplainReport?, evaluationsUsed: Int, naiveEvaluations: Int, mobiusTermCount: Int, maxReceptiveFieldSize: Int) -> GraphExplainReport {
        var copy = self; copy.interactions = interactions; copy.evaluationsUsed = evaluationsUsed
        copy.naiveEvaluations = naiveEvaluations; copy.mobiusTermCount = mobiusTermCount; copy.maxReceptiveFieldSize = maxReceptiveFieldSize; return copy
    }
}

public enum GraphExplain1200Core: Sendable {
    public static func explain(_ request: GraphExplainRequest) throws(BasaltError) -> GraphExplainReport {
        try request.validate()
        let kernelMatrix = try GraphKernelComputer.compute(topology: request.topology, config: request.kernel)
        let params = request.gnanParameters ?? GNANParameters.deterministic(featureDim: request.topology.featureDim, seed: request.seed)
        let gnan = try GNANModel(parameters: params).explain(topology: request.topology, kernel: kernelMatrix)
        let labels = request.topology.resolvedNodeLabels()
        if request.method == .gnan {
            return GraphExplainReport(method: .gnan, kernelKind: request.kernel.kind, nodeCount: request.topology.nodeCount, nodeLabels: labels, gnan: gnan)
                .withMetrics(interactions: nil, evaluationsUsed: 1, naiveEvaluations: 1, mobiusTermCount: request.topology.nodeCount, maxReceptiveFieldSize: 1)
        }
        let game = try DeterministicMPNNGame(topology: request.topology, hops: request.mpnnLayers ?? request.hops, seed: request.seed)
        let iq = try GraphSHAPIQ.solve(game: game, index: request.index, maxOrder: request.order, banzhafP: request.banzhafP)
        let report = InteractionExplainReport(method: .polySHAP, featureLabels: labels, explanation: iq.explanation, topK: request.topK)
        return GraphExplainReport(method: .graphShapIQ, kernelKind: request.kernel.kind, nodeCount: request.topology.nodeCount, nodeLabels: labels, gnan: gnan)
            .withMetrics(interactions: report, evaluationsUsed: iq.evaluationsUsed, naiveEvaluations: iq.naiveEvaluations, mobiusTermCount: iq.mobiusTermCount, maxReceptiveFieldSize: iq.maxReceptiveFieldSize)
    }
}
