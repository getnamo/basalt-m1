import Foundation

extension ComputationalExplainability1199 {
    private struct BranchState: Sendable {
        var bounds: [(Double, Double)]; var point: [Double]; var worstScore: Double
        var witness: [Double]?; var matching: Double = 0.0; var visits: Int = 0
    }

    static func exactGeneralCSR(predictor: ExplainablePredictor1199, domains: [FeatureDomain1199], instance: [Double], fixed: Set<Int>) throws(BasaltError) -> CSRResult1199 {
        let d = domains.count, verdict = predictor.verdict(instance), free = (0 ..< d).filter { !fixed.contains($0) }
        let pieces = free.map { featurePieces(predictor: predictor, domain: domains[$0], feature: $0) }
        var state = BranchState(bounds: (0 ..< d).map { fixed.contains($0) ? (instance[$0], instance[$0]) : domains[$0].bounds }, point: instance, worstScore: predictor.evaluate(instance), witness: nil)
        try csrSearch(depth: 0, predictor: predictor, free: free, pieces: pieces, verdict: verdict, state: &state)
        return CSRResult1199(
            fixedFeatures: fixed.sorted(), isSufficient: state.witness == nil, predictedVerdict: verdict,
            instanceScore: predictor.evaluate(instance), worstCaseAdversarialScore: state.worstScore,
            worstCaseSignedMargin: verdict ? (state.worstScore - predictor.threshold) : (predictor.threshold - state.worstScore),
            witnessCounterexample: state.witness
        )
    }

    private static func csrSearch(depth: Int, predictor: ExplainablePredictor1199, free: [Int], pieces: [[BoxPiece]], verdict: Bool, state: inout BranchState) throws(BasaltError) {
        if state.witness != nil { return }
        state.visits += 1
        if state.visits > Explainability1199Limits.maxNodeVisits { throw .inferenceError("explain_verify: exceeded branch-and-bound budget") }
        let (lo, hi) = predictorBounds(predictor, bounds: state.bounds)
        if verdict ? predictor.passes(lo) : !predictor.passes(hi) { state.worstScore = verdict ? min(state.worstScore, lo) : max(state.worstScore, hi); return }
        if verdict ? !predictor.passes(hi) : predictor.passes(lo) {
            state.worstScore = verdict ? lo : hi
            for k in depth ..< free.count { state.point[free[k]] = pieces[k][0].rep }
            state.witness = state.point; return
        }
        if depth == free.count {
            let s = predictor.evaluate(state.point)
            state.worstScore = verdict ? min(state.worstScore, s) : max(state.worstScore, s)
            if predictor.passes(s) != verdict { state.witness = state.point }
            return
        }
        let f = free[depth], saved = state.bounds[f]
        for piece in pieces[depth] where state.witness == nil {
            state.point[f] = piece.rep; state.bounds[f] = (piece.lower, piece.upper)
            try csrSearch(depth: depth + 1, predictor: predictor, free: free, pieces: pieces, verdict: verdict, state: &state)
        }
        state.bounds[f] = saved
    }

    private struct CCContext {
        let predictor: ExplainablePredictor1199
        let free: [Int]
        let pieces: [[BoxPiece]]
        let suffixTotal: [Double]
        let verdict: Bool
    }

    static func exactGeneralCC(predictor: ExplainablePredictor1199, discreteDomains: [[Double]], instance: [Double], fixed: Set<Int>) throws(BasaltError) -> CCResult1199 {
        let d = discreteDomains.count, verdict = predictor.verdict(instance), free = (0 ..< d).filter { !fixed.contains($0) }
        let domains = discreteDomains.map { FeatureDomain1199.discrete($0) }, pieces = free.map { featurePieces(predictor: predictor, domain: domains[$0], feature: $0) }
        let total = free.reduce(1.0) { $0 * Double(discreteDomains[$1].count) }
        var suffixTotal = Array(repeating: 1.0, count: free.count + 1)
        for k in (0 ..< free.count).reversed() { suffixTotal[k] = suffixTotal[k + 1] * Double(discreteDomains[free[k]].count) }
        var state = BranchState(bounds: (0 ..< d).map { fixed.contains($0) ? (instance[$0], instance[$0]) : domains[$0].bounds }, point: instance, worstScore: 0.0, witness: nil)
        let ctx = CCContext(predictor: predictor, free: free, pieces: pieces, suffixTotal: suffixTotal, verdict: verdict)
        try ccSearch(depth: 0, weight: 1.0, context: ctx, state: &state)
        let isTree: Bool = switch predictor { case .decisionTree, .treeEnsemble: true; default: false }
        return CCResult1199(fixedFeatures: fixed.sorted(), predictedVerdict: verdict, matchingCompletions: state.matching, totalCompletions: total, completionFraction: total > 0 ? state.matching / total : 1.0, solverMode: isTree ? "decision_tree_branch_and_bound" : "branch_and_bound")
    }

    private static func ccSearch(depth: Int, weight: Double, context ctx: CCContext, state: inout BranchState) throws(BasaltError) {
        state.visits += 1
        if state.visits > Explainability1199Limits.maxNodeVisits { throw .inferenceError("explain_verify: exceeded CC branch-and-bound budget") }
        let (lo, hi) = predictorBounds(ctx.predictor, bounds: state.bounds)
        if ctx.verdict ? ctx.predictor.passes(lo) : !ctx.predictor.passes(hi) { state.matching += weight * ctx.suffixTotal[depth]; return }
        if ctx.verdict ? !ctx.predictor.passes(hi) : ctx.predictor.passes(lo) { return }
        if depth == ctx.free.count { if ctx.predictor.verdict(state.point) == ctx.verdict { state.matching += weight }; return }
        let f = ctx.free[depth], saved = state.bounds[f]
        for piece in ctx.pieces[depth] {
            state.point[f] = piece.rep; state.bounds[f] = (piece.lower, piece.upper)
            try ccSearch(depth: depth + 1, weight: weight * Double(piece.count), context: ctx, state: &state)
        }
        state.bounds[f] = saved
    }
}

extension ComputationalExplainability1199 {
    private static func featurePieces(predictor: ExplainablePredictor1199, domain: FeatureDomain1199, feature f: Int) -> [BoxPiece] {
        switch predictor {
        case .decisionTree(let t, _, _): return treePieces(trees: [t], domain: domain, feature: f)
        case .treeEnsemble(let e): return treePieces(trees: e.trees, domain: domain, feature: f)
        case .nam(let m):
            switch domain {
            case .discrete(let vals): return vals.map { BoxPiece(rep: $0, lower: $0, upper: $0, count: 1) }
            case .interval:
                let kinks = m.featureNets[f].units.compactMap { $0.inputWeight != 0.0 ? -$0.bias / $0.inputWeight : nil }
                let sorted = Array(Set(domainCandidates(domain, extra: kinks))).sorted()
                var out = sorted.map { BoxPiece(rep: $0, lower: $0, upper: $0, count: 1) }
                if m.interactions.contains(where: { $0.kind == .reluPair }) && sorted.count > 1 {
                    for k in 0 ..< (sorted.count - 1) {
                        let a = sorted[k], step = (sorted[k + 1] - a) / 4.0
                        for s in 0 ..< 4 { let p = a + Double(s) * step, q = a + Double(s + 1) * step; out.append(BoxPiece(rep: 0.5 * (p + q), lower: p, upper: q, count: 1)) }
                    }
                }
                return out
            }
        default: let b = domain.bounds; return [BoxPiece(rep: b.min, lower: b.min, upper: b.max, count: 1)]
        }
    }

    private static func treePieces(trees: [DecisionTree1199], domain: FeatureDomain1199, feature f: Int) -> [BoxPiece] {
        var thresholds: [Double] = []
        for tree in trees { for case .split(let sf, let thr, _, _) in tree.nodes where sf == f { thresholds.append(thr) } }
        let sortedThr = Array(Set(thresholds)).sorted()
        switch domain {
        case .discrete(let vals):
            var buckets: [Int: [Double]] = [:]
            for v in vals { buckets[sortedThr.count(where: { v <= $0 }), default: []].append(v) }
            return buckets.keys.sorted().compactMap { k in guard let g = buckets[k], let lo = g.min(), let hi = g.max() else { return nil }; return BoxPiece(rep: g[0], lower: lo, upper: hi, count: g.count) }
        case .interval(let l, let u):
            let pts = Array(Set([l, u] + sortedThr.filter { $0 >= l && $0 <= u })).sorted()
            if pts.count <= 1 { return [BoxPiece(rep: l, lower: l, upper: u, count: 1)] }
            var out: [BoxPiece] = sortedThr.contains(l) ? [BoxPiece(rep: l, lower: l, upper: l, count: 1)] : []
            for k in 0 ..< (pts.count - 1) { out.append(BoxPiece(rep: 0.5 * (pts[k] + pts[k + 1]), lower: pts[k], upper: pts[k + 1], count: 1)) }
            return out
        }
    }

    private static func predictorBounds(_ predictor: ExplainablePredictor1199, bounds: [(Double, Double)]) -> (Double, Double) {
        switch predictor {
        case .decisionTree(let t, _, _): return treeBounds(t, node: t.root, bounds: bounds)
        case .treeEnsemble(let e):
            var lo = e.bias, hi = e.bias
            for t in e.trees { let b = treeBounds(t, node: t.root, bounds: bounds); lo += b.0; hi += b.1 }
            return (lo, hi)
        case .nam(let m):
            var lo = m.bias, hi = m.bias
            for i in 0 ..< m.featureNets.count {
                let kinks = m.featureNets[i].units.compactMap { $0.inputWeight != 0.0 ? -$0.bias / $0.inputWeight : nil }
                let ext = minMaxOver(domainCandidates(.interval(lower: bounds[i].0, upper: bounds[i].1), extra: kinks)) { m.featureNets[i].evaluate($0) }
                lo += ext.0; hi += ext.2
            }
            for term in m.interactions { let b = interactionBounds(term, bounds: bounds); lo += b.0; hi += b.1 }
            return (lo, hi)
        default: return (-.infinity, .infinity)
        }
    }

    private static func treeBounds(_ tree: DecisionTree1199, node: Int, bounds: [(Double, Double)]) -> (Double, Double) {
        switch tree.nodes[node] {
        case .leaf(let v): return (v, v)
        case .split(let f, let thr, let left, let right):
            let canL = bounds[f].0 <= thr, canR = bounds[f].1 > thr
            if canL && canR {
                let a = treeBounds(tree, node: left, bounds: bounds), b = treeBounds(tree, node: right, bounds: bounds)
                return (min(a.0, b.0), max(a.1, b.1))
            }
            return canL ? treeBounds(tree, node: left, bounds: bounds) : treeBounds(tree, node: right, bounds: bounds)
        }
    }

    private static func interactionBounds(_ term: NAMInteractionTerm1199, bounds: [(Double, Double)]) -> (Double, Double) {
        switch term.kind {
        case .bilinear:
            var lo = term.outputWeight, hi = term.outputWeight
            for f in term.features { let (a, b) = bounds[f], c = [lo * a, lo * b, hi * a, hi * b]; lo = c.min() ?? lo; hi = c.max() ?? hi }
            return (lo, hi)
        case .reluPair:
            var lo = term.bias, hi = term.bias
            for (idx, f) in term.features.enumerated() {
                let w = idx < term.weights.count ? term.weights[idx] : 1.0, a = w * bounds[f].0, b = w * bounds[f].1
                lo += min(a, b); hi += max(a, b)
            }
            let x = term.outputWeight * max(0.0, lo), y = term.outputWeight * max(0.0, hi)
            return (min(x, y), max(x, y))
        }
    }
}

extension ComputationalExplainability1199 {
    static func shrinkToMinimalAXp(from candidate: Set<Int>, predictor: ExplainablePredictor1199, domains: [FeatureDomain1199], instance: [Double]) throws(BasaltError) -> [Int] {
        var cur = candidate
        for f in candidate.sorted() where try checkSufficientReason(predictor: predictor, domains: domains, instance: instance, fixedFeatures: cur.subtracting([f]).sorted()).isSufficient { cur.remove(f) }
        return cur.sorted()
    }

    static func shrinkToMinimalCXp(from candidate: Set<Int>, predictor: ExplainablePredictor1199, domains: [FeatureDomain1199], instance: [Double]) throws(BasaltError) -> [Int]? {
        if try checkSufficientReason(predictor: predictor, domains: domains, instance: instance, fixedFeatures: []).isSufficient { return nil }
        var cur = candidate; let all = Set(0 ..< domains.count)
        for f in candidate.sorted() {
            let next = cur.subtracting([f])
            if !(try checkSufficientReason(predictor: predictor, domains: domains, instance: instance, fixedFeatures: all.subtracting(next).sorted()).isSufficient) { cur = next }
        }
        return cur.sorted()
    }

    static func runMARCO(predictor: ExplainablePredictor1199, domains: [FeatureDomain1199], instance: [Double], maxExplanations: Int) throws(BasaltError) -> (axps: [[Int]], cxps: [[Int]], msr: [Int]?, mcr: [Int]?, complete: Bool) {
        let d = domains.count, all = Set(0 ..< d)
        if try checkSufficientReason(predictor: predictor, domains: domains, instance: instance, fixedFeatures: []).isSufficient { return ([[]], [], [], nil, true) }
        var axps: [Set<Int>] = [], cxps: [Set<Int>] = [], complete = false
        if let c0 = try shrinkToMinimalCXp(from: all, predictor: predictor, domains: domains, instance: instance) { cxps.append(Set(c0)) }
        while axps.count + cxps.count < maxExplanations {
            guard let h = nextMinimalHittingSet(setsToHit: cxps, blockedSupersets: axps, featureCount: d) else { complete = true; break }
            if try checkSufficientReason(predictor: predictor, domains: domains, instance: instance, fixedFeatures: h.sorted()).isSufficient {
                axps.append(Set(try shrinkToMinimalAXp(from: h, predictor: predictor, domains: domains, instance: instance)))
            } else if let cxp = try shrinkToMinimalCXp(from: all.subtracting(h), predictor: predictor, domains: domains, instance: instance) { cxps.append(Set(cxp)) }
        }
        let sA = axps.map { $0.sorted() }.sorted { $0.lexicographicallyPrecedes($1) }, sC = cxps.map { $0.sorted() }.sorted { $0.lexicographicallyPrecedes($1) }
        return (sA, sC, sA.min { $0.count != $1.count ? $0.count < $1.count : $0.lexicographicallyPrecedes($1) }, sC.min { $0.count != $1.count ? $0.count < $1.count : $0.lexicographicallyPrecedes($1) }, complete)
    }

    private static func nextMinimalHittingSet(setsToHit: [Set<Int>], blockedSupersets: [Set<Int>], featureCount d: Int) -> Set<Int>? {
        func search(_ current: Set<Int>, targetSize: Int) -> Set<Int>? {
            if blockedSupersets.contains(where: { $0.isSubset(of: current) }) { return nil }
            var uncovered: Set<Int>?
            for s in setsToHit where s.isDisjoint(with: current) { if uncovered == nil || s.count < uncovered!.count { uncovered = s } }
            guard let nextSet = uncovered else {
                for x in current where setsToHit.allSatisfy({ !$0.isDisjoint(with: current.subtracting([x])) }) { return nil }
                return current
            }
            if current.count >= targetSize { return nil }
            for elem in nextSet.sorted() { if let found = search(current.union([elem]), targetSize: targetSize) { return found } }
            return nil
        }
        for size in 1 ... d { if let found = search(Set(), targetSize: size) { return found } }
        return nil
    }

    public static func verifyHittingSetDuality(axps: [[Int]], cxps: [[Int]], featureCount d: Int) -> Bool {
        let aSets = axps.map(Set.init), cSets = cxps.map(Set.init)
        for (i, a1) in aSets.enumerated() {
            for (j, a2) in aSets.enumerated() where i != j && a1.isSubset(of: a2) { return false }
            for c in cSets where a1.isDisjoint(with: c) { return false }
        }
        for (i, c1) in cSets.enumerated() { for (j, c2) in cSets.enumerated() where i != j && c1.isSubset(of: c2) { return false } }
        if aSets == [Set()] { return cSets.isEmpty }
        return nextMinimalHittingSet(setsToHit: cSets, blockedSupersets: aSets, featureCount: d) == nil && nextMinimalHittingSet(setsToHit: aSets, blockedSupersets: cSets, featureCount: d) == nil
    }
}

public struct NoiseState1199: Sendable, Equatable, Codable {
    public var value: Double; public var probability: Double
    public init(value: Double, probability: Double) { self.value = value; self.probability = probability }
}

public struct PolynomialTerm1199: Sendable, Equatable, Codable {
    public var coefficient: Double; public var factors: [Int]
    public init(coefficient: Double, factors: [Int]) { self.coefficient = coefficient; self.factors = factors }
}

public struct DiscreteCPTRow1199: Sendable, Equatable, Codable {
    public var parentValues: [Double]; public var distribution: [NoiseState1199]
    public init(parentValues: [Double], distribution: [NoiseState1199]) { self.parentValues = parentValues; self.distribution = distribution }
}

public enum StructuralEquation1199: Sendable, Equatable, Codable {
    case linear(intercept: Double, weights: [Double], noiseScale: Double = 1.0)
    case logistic(intercept: Double, weights: [Double], noiseScale: Double = 1.0)
    case threshold(intercept: Double, weights: [Double], cutoff: Double, noiseScale: Double = 1.0)
    case polynomial(intercept: Double, terms: [PolynomialTerm1199], noiseScale: Double = 1.0)
    case discreteCPT(rows: [DiscreteCPTRow1199])
}

public struct SCMNodeSpec1199: Sendable, Equatable, Codable {
    public var id: String; public var parents: [Int]; public var equation: StructuralEquation1199; public var exogenousNoise: [NoiseState1199]
    public init(id: String, parents: [Int] = [], equation: StructuralEquation1199, exogenousNoise: [NoiseState1199] = [NoiseState1199(value: 0.0, probability: 1.0)]) {
        self.id = id; self.parents = parents; self.equation = equation; self.exogenousNoise = exogenousNoise
    }
}

public struct IrreducibleCoalition1199: Sendable, Equatable, Codable {
    public var features: [Int]; public var blockedFeatures: [Int]; public var activeOutsideFeatures: [Int]; public var interventionalExpectation: Double
}

public struct CausalDoShapleyRequest1199: Sendable, Equatable, Codable {
    public var scm: DirectedAcyclicSCM; public var instance: [Double]; public var includeObservationalComparison: Bool; public var maxIrreducibleSets: Int
    public init(scm: DirectedAcyclicSCM, instance: [Double], includeObservationalComparison: Bool = false, maxIrreducibleSets: Int = 65_536) {
        self.scm = scm; self.instance = instance; self.includeObservationalComparison = includeObservationalComparison; self.maxIrreducibleSets = maxIrreducibleSets
    }
}

public struct CausalDoShapleyReport1199: Sendable, Equatable, Codable {
    public var featureIDs: [String]; public var doShapleyValues: [Double]; public var baselineExpectation: Double; public var intervenedExpectation: Double
    public var efficiencyError: Double; public var irreducibleSetCount: Int; public var totalCoalitionCount: Double
    public var irreducibleCoalitions: [IrreducibleCoalition1199]; public var observationalShapleyValues: [Double]?; public var maxObservationalDivergence: Double?
}

public struct DirectedAcyclicSCM: Sendable, Equatable, Codable {
    public var nodes: [SCMNodeSpec1199]
    public var targetIndex: Int
    public var featureIndices: [Int]

    public init(nodes: [SCMNodeSpec1199], targetIndex: Int, featureIndices: [Int]? = nil) {
        self.nodes = nodes; self.targetIndex = targetIndex
        self.featureIndices = featureIndices ?? nodes.indices.filter { $0 != targetIndex }
    }

    public func topologicalOrder() throws(BasaltError) -> [Int] {
        let n = nodes.count; var indegree = Array(repeating: 0, count: n), adj = Array(repeating: [Int](), count: n)
        for u in 0 ..< n {
            for p in nodes[u].parents {
                guard (0 ..< n).contains(p), p != u else { throw .invalidRequestStructure(details: "causal_shap: invalid parent index \(p)") }
                adj[p].append(u); indegree[u] += 1
            }
        }
        var queue = (0 ..< n).filter { indegree[$0] == 0 }, order: [Int] = [], head = 0
        while head < queue.count {
            let u = queue[head]; head += 1; order.append(u)
            for v in adj[u] { indegree[v] -= 1; if indegree[v] == 0 { queue.append(v) } }
        }
        guard order.count == n else { throw .invalidRequestStructure(details: "causal_shap: SCM graph contains a directed cycle") }
        return order
    }

    public func validate() throws(BasaltError) {
        let n = nodes.count
        guard (2 ... 64).contains(n), (0 ..< n).contains(targetIndex) else { throw .invalidRequestStructure(details: "causal_shap: SCM requires 2...64 nodes and valid targetIndex") }
        guard !featureIndices.isEmpty, Set(featureIndices).count == featureIndices.count, featureIndices.allSatisfy({ (0 ..< n).contains($0) && $0 != targetIndex }) else {
            throw .invalidRequestStructure(details: "causal_shap: invalid featureIndices")
        }
        var seenIDs = Set<String>()
        for node in nodes {
            guard !node.id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, seenIDs.insert(node.id).inserted else { throw .invalidRequestStructure(details: "causal_shap: duplicate or empty node id '\(node.id)'") }
            guard Set(node.parents).count == node.parents.count else { throw .invalidRequestStructure(details: "causal_shap: duplicate parents in '\(node.id)'") }
            try validateDistribution(node.exogenousNoise, label: node.id)
            try validateEquation(node)
        }
        _ = try topologicalOrder()
    }
}

extension DirectedAcyclicSCM {
    private func validateDistribution(_ states: [NoiseState1199], label: String) throws(BasaltError) {
        guard !states.isEmpty else { throw .invalidRequestStructure(details: "causal_shap: empty distribution in '\(label)'") }
        var total = 0.0
        for s in states {
            guard s.value.isFinite, s.probability.isFinite, s.probability >= 0.0 else { throw .invalidRequestStructure(details: "causal_shap: invalid noise state in '\(label)'") }
            total += s.probability
        }
        guard abs(total - 1.0) <= 1e-6 else { throw .invalidRequestStructure(details: "causal_shap: probabilities in '\(label)' must sum to 1") }
    }

    private func validateEquation(_ node: SCMNodeSpec1199) throws(BasaltError) {
        switch node.equation {
        case .linear(let b, let w, let sc), .logistic(let b, let w, let sc):
            guard b.isFinite, sc.isFinite, w.count == node.parents.count, w.allSatisfy(\.isFinite) else { throw .invalidRequestStructure(details: "causal_shap: invalid weights in '\(node.id)'") }
        case .threshold(let b, let w, let cut, let sc):
            guard b.isFinite, cut.isFinite, sc.isFinite, w.count == node.parents.count, w.allSatisfy(\.isFinite) else { throw .invalidRequestStructure(details: "causal_shap: invalid threshold params in '\(node.id)'") }
        case .polynomial(let b, let terms, let sc):
            let pSet = Set(node.parents)
            guard b.isFinite, sc.isFinite else { throw .invalidRequestStructure(details: "causal_shap: non-finite polynomial params in '\(node.id)'") }
            for t in terms where !t.coefficient.isFinite || t.factors.contains(where: { !pSet.contains($0) }) { throw .invalidRequestStructure(details: "causal_shap: invalid polynomial term in '\(node.id)'") }
        case .discreteCPT(let rows):
            guard !rows.isEmpty else { throw .invalidRequestStructure(details: "causal_shap: empty CPT in '\(node.id)'") }
            for row in rows {
                guard row.parentValues.count == node.parents.count, row.parentValues.allSatisfy(\.isFinite) else { throw .invalidRequestStructure(details: "causal_shap: invalid CPT row in '\(node.id)'") }
                try validateDistribution(row.distribution, label: node.id)
            }
        }
    }

    public func doExpectation(interventions: [Int: Double]) throws(BasaltError) -> Double {
        let topo = try topologicalOrder()
        for (idx, val) in interventions { guard (0 ..< nodes.count).contains(idx), val.isFinite else { throw .invalidRequestStructure(details: "causal_shap: invalid intervention") } }
        if let v = interventions[targetIndex] { return v }
        let anc = ancestors(of: targetIndex, intervened: Set(interventions.keys)), activeTopo = topo.filter { anc.contains($0) }
        let isPureLinear = activeTopo.allSatisfy { u in if interventions[u] != nil { return true }; if case .linear = nodes[u].equation { return true }; return false }
        if isPureLinear { return linearExpectation(activeTopo: activeTopo, interventions: interventions) }
        var values = Array(repeating: 0.0, count: nodes.count), totalExp = 0.0, visits = 0
        let ctx = TraverseContext(activeTopo: activeTopo, interventions: interventions, maxStates: 1_000_000) { vals, p in
            totalExp += p * vals[targetIndex]
        }
        try traverseDistribution(pos: 0, prob: 1.0, context: ctx, values: &values, visits: &visits)
        return totalExp
    }

    public func doExpectation(featureCoalition: Set<Int>, instance: [Double]) throws(BasaltError) -> Double {
        guard instance.count == featureIndices.count else { throw .invalidRequestStructure(details: "causal_shap: instance length mismatch") }
        var interventions: [Int: Double] = [:]
        for pos in featureCoalition {
            guard (0 ..< featureIndices.count).contains(pos) else { throw .invalidRequestStructure(details: "causal_shap: feature index out of bounds") }
            interventions[featureIndices[pos]] = instance[pos]
        }
        return try doExpectation(interventions: interventions)
    }

    private func ancestors(of start: Int, intervened: Set<Int>) -> Set<Int> {
        var visited: Set<Int> = [start], stack = [start]
        while let u = stack.popLast() {
            if intervened.contains(u) { continue }
            for p in nodes[u].parents where visited.insert(p).inserted { stack.append(p) }
        }
        return visited
    }

    private func linearExpectation(activeTopo: [Int], interventions: [Int: Double]) -> Double {
        var expVal = Array(repeating: 0.0, count: nodes.count)
        for u in activeTopo {
            if let v = interventions[u] { expVal[u] = v; continue }
            if case .linear(let b, let w, let sc) = nodes[u].equation {
                let noiseMean = nodes[u].exogenousNoise.reduce(0.0) { $0 + $1.value * $1.probability }
                var s = b + sc * noiseMean
                for (k, p) in nodes[u].parents.enumerated() { s += w[k] * expVal[p] }
                expVal[u] = s
            }
        }
        return expVal[targetIndex]
    }

    private struct TraverseContext {
        let activeTopo: [Int]
        let interventions: [Int: Double]
        let maxStates: Int
        let onLeaf: ([Double], Double) -> Void
    }

    private func traverseDistribution(
        pos: Int, prob: Double, context ctx: TraverseContext,
        values: inout [Double], visits: inout Int
    ) throws(BasaltError) {
        if pos == ctx.activeTopo.count {
            visits += 1
            if visits > ctx.maxStates { throw .inferenceError("causal_shap: exceeded exact state budget \(ctx.maxStates)") }
            ctx.onLeaf(values, prob); return
        }
        let u = ctx.activeTopo[pos]
        if let v = ctx.interventions[u] {
            values[u] = v
            try traverseDistribution(pos: pos + 1, prob: prob, context: ctx, values: &values, visits: &visits)
            return
        }
        if case .discreteCPT(let rows) = nodes[u].equation {
            let pVals = nodes[u].parents.map { values[$0] }
            guard let row = rows.first(where: { zip($0.parentValues, pVals).allSatisfy { abs($0 - $1) <= 1e-12 } }) else {
                throw .invalidRequestStructure(details: "causal_shap: missing CPT row in '\(nodes[u].id)'")
            }
            for s in row.distribution where s.probability > 0.0 {
                values[u] = s.value
                try traverseDistribution(pos: pos + 1, prob: prob * s.probability, context: ctx, values: &values, visits: &visits)
            }
            return
        }
        for noise in nodes[u].exogenousNoise where noise.probability > 0.0 {
            values[u] = evalDeterministic(node: nodes[u], values: values, noise: noise.value)
            try traverseDistribution(pos: pos + 1, prob: prob * noise.probability, context: ctx, values: &values, visits: &visits)
        }
    }

    private func evalDeterministic(node: SCMNodeSpec1199, values: [Double], noise: Double) -> Double {
        switch node.equation {
        case .linear(let b, let w, let sc):
            var s = b + sc * noise; for (k, p) in node.parents.enumerated() { s += w[k] * values[p] }; return s
        case .logistic(let b, let w, let sc):
            var s = b + sc * noise; for (k, p) in node.parents.enumerated() { s += w[k] * values[p] }; return 1.0 / (1.0 + Foundation.exp(-s))
        case .threshold(let b, let w, let cut, let sc):
            var s = b + sc * noise; for (k, p) in node.parents.enumerated() { s += w[k] * values[p] }; return s >= cut ? 1.0 : 0.0
        case .polynomial(let b, let terms, let sc):
            var s = b + sc * noise
            for t in terms { var tv = t.coefficient; for f in t.factors { tv *= values[f] }; s += tv }
            return s
        case .discreteCPT: return 0.0
        }
    }
}

extension DirectedAcyclicSCM {
    public func reduceCoalition(_ featureSubset: Set<Int>) throws(BasaltError) -> Set<Int> {
        var intervenedNodes = Set<Int>()
        for fPos in featureSubset {
            guard (0 ..< featureIndices.count).contains(fPos) else { throw .invalidRequestStructure(details: "causal_shap: feature index \(fPos) out of bounds") }
            intervenedNodes.insert(featureIndices[fPos])
        }
        let anc = ancestors(of: targetIndex, intervened: intervenedNodes)
        return Set(featureSubset.filter { anc.contains(featureIndices[$0]) })
    }

    public func enumerateIrreducibleSpecs(maxCount: Int = 65_536) throws(BasaltError) -> [(features: [Int], blocked: [Int], activeOutside: [Int])] {
        let topo = try topologicalOrder(), ancAll = ancestors(of: targetIndex, intervened: [])
        let revAnc = topo.reversed().filter { $0 != targetIndex && ancAll.contains($0) }
        var children = Array(repeating: [Int](), count: nodes.count)
        for u in ancAll { for p in nodes[u].parents where ancAll.contains(p) { children[p].append(u) } }
        var nodeToFeature: [Int: Int] = [:]
        for (pos, nodeIdx) in featureIndices.enumerated() { nodeToFeature[nodeIdx] = pos }
        var chosen = Set<Int>(), canReach = Array(repeating: false, count: nodes.count), out: [(features: [Int], blocked: [Int], activeOutside: [Int])] = []
        func step(_ idx: Int) throws(BasaltError) {
            if out.count >= maxCount { throw .inferenceError("causal_shap: irreducible set count exceeds \(maxCount)") }
            if idx == revAnc.count {
                let feats = chosen.compactMap { nodeToFeature[$0] }.sorted()
                var blocked: [Int] = [], activeOut: [Int] = []
                for (pos, nodeIdx) in featureIndices.enumerated() where !chosen.contains(nodeIdx) {
                    if canReach[nodeIdx] { activeOut.append(pos) } else { blocked.append(pos) }
                }
                out.append((feats, blocked, activeOut)); return
            }
            let u = revAnc[idx], prev = canReach[u]
            let reaches = children[u].contains { $0 == targetIndex || (!chosen.contains($0) && canReach[$0]) }
            canReach[u] = reaches
            try step(idx + 1)
            if nodeToFeature[u] != nil && reaches { chosen.insert(u); try step(idx + 1); chosen.remove(u) }
            canReach[u] = prev
        }
        try step(0)
        return out
    }

    func sampleJointDistribution(maxStates: Int = 16_384) throws(BasaltError) -> [(features: [Double], target: Double, probability: Double)] {
        let topo = try topologicalOrder()
        var values = Array(repeating: 0.0, count: nodes.count), visits = 0
        var samples: [(features: [Double], target: Double, probability: Double)] = []
        let ctx = TraverseContext(activeTopo: topo, interventions: [:], maxStates: maxStates) { vals, p in
            samples.append((featureIndices.map { vals[$0] }, vals[targetIndex], p))
        }
        try traverseDistribution(pos: 0, prob: 1.0, context: ctx, values: &values, visits: &visits)
        return samples
    }
}

public struct DoInterventionGame1199: SyncCoalitionGame, Sendable {
    public let scm: DirectedAcyclicSCM
    public let instance: [Double]
    public var featureCount: Int { scm.featureIndices.count }

    public init(scm: DirectedAcyclicSCM, instance: [Double]) throws(BasaltError) {
        try scm.validate()
        guard instance.count == scm.featureIndices.count, instance.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "causal_shap: instance must match feature count and be finite")
        }
        self.scm = scm; self.instance = instance
    }

    public func evaluate(_ coalition: CoalitionMask) throws(BasaltError) -> Double {
        try scm.doExpectation(featureCoalition: Set(coalition.activeIndices), instance: instance)
    }
}

public enum CausalDoShapley1199: Sendable {
    public static func evaluate(_ request: CausalDoShapleyRequest1199) throws(BasaltError) -> CausalDoShapleyReport1199 {
        try request.scm.validate()
        let d = request.scm.featureIndices.count
        guard request.instance.count == d, request.instance.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "causal_shap: instance must have length \(d) and finite values")
        }
        let specs = try request.scm.enumerateIrreducibleSpecs(maxCount: request.maxIrreducibleSets)
        var phi = Array(repeating: 0.0, count: d), coalitions: [IrreducibleCoalition1199] = []
        coalitions.reserveCapacity(specs.count)
        for spec in specs {
            let v = try request.scm.doExpectation(featureCoalition: Set(spec.features), instance: request.instance)
            let r = spec.features.count, m = d - spec.blocked.count
            if r >= 1 {
                let wPos = Foundation.exp(LogCombinatorics.logFactorial(r - 1) + LogCombinatorics.logFactorial(m - r) - LogCombinatorics.logFactorial(m))
                for f in spec.features { phi[f] += wPos * v }
            }
            if m - r >= 1 {
                let wNeg = Foundation.exp(LogCombinatorics.logFactorial(r) + LogCombinatorics.logFactorial(m - r - 1) - LogCombinatorics.logFactorial(m))
                for f in spec.activeOutside { phi[f] -= wNeg * v }
            }
            coalitions.append(IrreducibleCoalition1199(features: spec.features, blockedFeatures: spec.blocked, activeOutsideFeatures: spec.activeOutside, interventionalExpectation: v))
        }
        let baseline = try request.scm.doExpectation(featureCoalition: Set(), instance: request.instance)
        let intervened = try request.scm.doExpectation(featureCoalition: Set(0 ..< d), instance: request.instance)
        var obsPhi: [Double]? = nil, maxDiv: Double? = nil
        if request.includeObservationalComparison {
            obsPhi = try observationalShapley(scm: request.scm, instance: request.instance, baseline: baseline)
            maxDiv = zip(phi, obsPhi ?? []).map { abs($0 - $1) }.max()
        }
        return CausalDoShapleyReport1199(
            featureIDs: request.scm.featureIndices.map { request.scm.nodes[$0].id }, doShapleyValues: phi,
            baselineExpectation: baseline, intervenedExpectation: intervened,
            efficiencyError: abs(phi.reduce(0.0, +) - (intervened - baseline)), irreducibleSetCount: coalitions.count,
            totalCoalitionCount: Foundation.pow(2.0, Double(d)), irreducibleCoalitions: coalitions,
            observationalShapleyValues: obsPhi, maxObservationalDivergence: maxDiv
        )
    }

    private static func observationalShapley(scm: DirectedAcyclicSCM, instance: [Double], baseline: Double) throws(BasaltError) -> [Double] {
        let d = scm.featureIndices.count
        guard d <= 12 else { throw .invalidRequestStructure(details: "causal_shap: observational comparison supports up to 12 features") }
        let samples = try scm.sampleJointDistribution(), total = 1 << d
        var values = Array(repeating: baseline, count: total)
        for bits in 0 ..< total {
            var probSum = 0.0, targetSum = 0.0
            for s in samples {
                var ok = true
                for i in 0 ..< d where (bits & (1 << i)) != 0 { if abs(s.features[i] - instance[i]) > 1e-12 { ok = false; break } }
                if ok { probSum += s.probability; targetSum += s.probability * s.target }
            }
            if probSum > 1e-15 { values[bits] = targetSum / probSum }
        }
        var phi = Array(repeating: 0.0, count: d)
        for i in 0 ..< d {
            let bit = 1 << i
            for bits in 0 ..< total where (bits & bit) == 0 {
                let s = bits.nonzeroBitCount
                phi[i] += Foundation.exp(LogCombinatorics.logFactorial(s) + LogCombinatorics.logFactorial(d - s - 1) - LogCombinatorics.logFactorial(d)) * (values[bits | bit] - values[bits])
            }
        }
        return phi
    }
}
