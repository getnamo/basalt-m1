import Foundation

public enum Explainability1199Limits: Sendable {
    public static let maxFeatures = 256
    public static let maxDiscreteValues = 4096
    public static let maxTrees = 128
    public static let maxTreeNodes = 4096
    public static let maxExplanations = 1024
    public static let maxMARCOFeatures = 16
    public static let maxNodeVisits = 500_000
}

public enum FeatureDomain1199: Sendable, Equatable, Codable {
    case discrete([Double])
    case interval(lower: Double, upper: Double)

    private enum CodingKeys: String, CodingKey { case kind, values, lower, upper }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        switch try c.decode(String.self, forKey: .kind) {
        case "discrete": self = .discrete(try c.decode([Double].self, forKey: .values))
        case "interval": self = .interval(lower: try c.decode(Double.self, forKey: .lower), upper: try c.decode(Double.self, forKey: .upper))
        case let k: throw DecodingError.dataCorruptedError(forKey: .kind, in: c, debugDescription: "unknown domain '\(k)'")
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .discrete(let values): try c.encode("discrete", forKey: .kind); try c.encode(values, forKey: .values)
        case .interval(let lower, let upper): try c.encode("interval", forKey: .kind); try c.encode(lower, forKey: .lower); try c.encode(upper, forKey: .upper)
        }
    }

    public var bounds: (min: Double, max: Double) {
        switch self {
        case .discrete(let values): (values.min() ?? 0.0, values.max() ?? 0.0)
        case .interval(let lower, let upper): (lower, upper)
        }
    }
}

public struct LinearPredictor1199: Sendable, Equatable, Codable {
    public var bias: Double; public var weights: [Double]; public var threshold: Double; public var strictInequality: Bool
    public init(bias: Double = 0.0, weights: [Double], threshold: Double = 0.0, strictInequality: Bool = false) {
        self.bias = bias; self.weights = weights; self.threshold = threshold; self.strictInequality = strictInequality
    }
    public func evaluate(_ x: [Double]) -> Double { var t = bias; for i in 0 ..< min(weights.count, x.count) { t += weights[i] * x[i] }; return t }
}

public struct PiecewiseLinearKnot1199: Sendable, Equatable, Codable {
    public var x: Double; public var y: Double
    public init(x: Double, y: Double) { self.x = x; self.y = y }
}

public struct PiecewiseLinearShape1199: Sendable, Equatable, Codable {
    public var knots: [PiecewiseLinearKnot1199]
    public init(knots: [PiecewiseLinearKnot1199]) { self.knots = knots }
    public func evaluate(_ value: Double) -> Double {
        guard let first = knots.first, let last = knots.last else { return 0.0 }
        if value <= first.x { return first.y }
        if value >= last.x { return last.y }
        for i in 0 ..< (knots.count - 1) where value <= knots[i + 1].x {
            let span = knots[i + 1].x - knots[i].x
            return span <= 0.0 ? knots[i].y : knots[i].y + ((value - knots[i].x) / span) * (knots[i + 1].y - knots[i].y)
        }
        return last.y
    }
}

public struct AdditiveGAMModel1199: Sendable, Equatable, Codable {
    public var bias: Double; public var shapes: [PiecewiseLinearShape1199]; public var threshold: Double; public var strictInequality: Bool
    public init(bias: Double = 0.0, shapes: [PiecewiseLinearShape1199], threshold: Double = 0.0, strictInequality: Bool = false) {
        self.bias = bias; self.shapes = shapes; self.threshold = threshold; self.strictInequality = strictInequality
    }
    public func evaluate(_ x: [Double]) -> Double { var t = bias; for i in 0 ..< min(shapes.count, x.count) { t += shapes[i].evaluate(x[i]) }; return t }
}

public struct ReLUUnit1199: Sendable, Equatable, Codable {
    public var inputWeight: Double; public var bias: Double; public var outputWeight: Double
    public init(inputWeight: Double, bias: Double, outputWeight: Double) { self.inputWeight = inputWeight; self.bias = bias; self.outputWeight = outputWeight }
    public func evaluate(_ x: Double) -> Double { outputWeight * max(0.0, inputWeight * x + bias) }
}

public struct AdditiveNAMFeature1199: Sendable, Equatable, Codable {
    public var bias: Double; public var units: [ReLUUnit1199]
    public init(bias: Double = 0.0, units: [ReLUUnit1199]) { self.bias = bias; self.units = units }
    public func evaluate(_ x: Double) -> Double { var t = bias; for u in units { t += u.evaluate(x) }; return t }
}

public struct NAMInteractionTerm1199: Sendable, Equatable, Codable {
    public enum Kind: String, Sendable, Equatable, Codable { case bilinear; case reluPair = "relu_pair" }
    public var kind: Kind; public var features: [Int]; public var weights: [Double]; public var bias: Double; public var outputWeight: Double
    public init(kind: Kind, features: [Int], weights: [Double] = [], bias: Double = 0.0, outputWeight: Double = 1.0) {
        self.kind = kind; self.features = features; self.weights = weights; self.bias = bias; self.outputWeight = outputWeight
    }
    public func evaluate(_ x: [Double]) -> Double {
        switch kind {
        case .bilinear: var p = outputWeight; for f in features { p *= x[f] }; return p
        case .reluPair:
            var acc = bias
            for (idx, f) in features.enumerated() { acc += (idx < weights.count ? weights[idx] : 1.0) * x[f] }
            return outputWeight * max(0.0, acc)
        }
    }
}

public struct AdditiveNAMModel1199: Sendable, Equatable, Codable {
    public var bias: Double; public var featureNets: [AdditiveNAMFeature1199]; public var interactions: [NAMInteractionTerm1199]
    public var threshold: Double; public var strictInequality: Bool
    public init(bias: Double = 0.0, featureNets: [AdditiveNAMFeature1199], interactions: [NAMInteractionTerm1199] = [], threshold: Double = 0.0, strictInequality: Bool = false) {
        self.bias = bias; self.featureNets = featureNets; self.interactions = interactions; self.threshold = threshold; self.strictInequality = strictInequality
    }
    public func evaluate(_ x: [Double]) -> Double {
        var t = bias
        for i in 0 ..< min(featureNets.count, x.count) { t += featureNets[i].evaluate(x[i]) }
        for term in interactions { t += term.evaluate(x) }
        return t
    }
}

public enum DecisionTreeNode1199: Sendable, Equatable, Codable {
    case leaf(value: Double)
    case split(feature: Int, threshold: Double, left: Int, right: Int)
}

public struct DecisionTree1199: Sendable, Equatable, Codable {
    public var nodes: [DecisionTreeNode1199]; public var root: Int
    public init(nodes: [DecisionTreeNode1199], root: Int = 0) { self.nodes = nodes; self.root = root }
    public func evaluate(_ x: [Double]) -> Double {
        var idx = root
        for _ in 0 ..< nodes.count {
            switch nodes[idx] { case .leaf(let v): return v; case .split(let f, let thr, let l, let r): idx = x[f] <= thr ? l : r }
        }
        return 0.0
    }
}

public struct DecisionTreeEnsemble1199: Sendable, Equatable, Codable {
    public var bias: Double; public var trees: [DecisionTree1199]; public var threshold: Double; public var strictInequality: Bool
    public init(bias: Double = 0.0, trees: [DecisionTree1199], threshold: Double = 0.0, strictInequality: Bool = false) {
        self.bias = bias; self.trees = trees; self.threshold = threshold; self.strictInequality = strictInequality
    }
    public func evaluate(_ x: [Double]) -> Double { var t = bias; for tree in trees { t += tree.evaluate(x) }; return t }
}

public enum ExplainablePredictor1199: Sendable, Equatable, Codable {
    case linear(LinearPredictor1199)
    case gam(AdditiveGAMModel1199)
    case nam(AdditiveNAMModel1199)
    case decisionTree(DecisionTree1199, threshold: Double, strictInequality: Bool = false)
    case treeEnsemble(DecisionTreeEnsemble1199)

    private enum CodingKeys: String, CodingKey { case kind, model, tree, threshold, strictInequality }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        switch try c.decode(String.self, forKey: .kind) {
        case "linear": self = .linear(try c.decode(LinearPredictor1199.self, forKey: .model))
        case "gam", "piecewise_linear": self = .gam(try c.decode(AdditiveGAMModel1199.self, forKey: .model))
        case "nam": self = .nam(try c.decode(AdditiveNAMModel1199.self, forKey: .model))
        case "decision_tree":
            self = .decisionTree(try c.decode(DecisionTree1199.self, forKey: .tree), threshold: try c.decodeIfPresent(Double.self, forKey: .threshold) ?? 0.0, strictInequality: try c.decodeIfPresent(Bool.self, forKey: .strictInequality) ?? false)
        case "tree_ensemble": self = .treeEnsemble(try c.decode(DecisionTreeEnsemble1199.self, forKey: .model))
        case let k: throw DecodingError.dataCorruptedError(forKey: .kind, in: c, debugDescription: "unknown predictor '\(k)'")
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .linear(let m): try c.encode("linear", forKey: .kind); try c.encode(m, forKey: .model)
        case .gam(let m): try c.encode("gam", forKey: .kind); try c.encode(m, forKey: .model)
        case .nam(let m): try c.encode("nam", forKey: .kind); try c.encode(m, forKey: .model)
        case .decisionTree(let t, let thr, let s): try c.encode("decision_tree", forKey: .kind); try c.encode(t, forKey: .tree); try c.encode(thr, forKey: .threshold); try c.encode(s, forKey: .strictInequality)
        case .treeEnsemble(let m): try c.encode("tree_ensemble", forKey: .kind); try c.encode(m, forKey: .model)
        }
    }

    public var threshold: Double {
        switch self {
        case .linear(let m): m.threshold; case .gam(let m): m.threshold; case .nam(let m): m.threshold
        case .decisionTree(_, let thr, _): thr; case .treeEnsemble(let m): m.threshold
        }
    }

    public var strictInequality: Bool {
        switch self {
        case .linear(let m): m.strictInequality; case .gam(let m): m.strictInequality; case .nam(let m): m.strictInequality
        case .decisionTree(_, _, let s): s; case .treeEnsemble(let m): m.strictInequality
        }
    }

    public func evaluate(_ x: [Double]) -> Double {
        switch self {
        case .linear(let m): m.evaluate(x); case .gam(let m): m.evaluate(x); case .nam(let m): m.evaluate(x)
        case .decisionTree(let t, _, _): t.evaluate(x); case .treeEnsemble(let m): m.evaluate(x)
        }
    }

    public func passes(_ score: Double) -> Bool { strictInequality ? (score > threshold) : (score >= threshold) }
    public func verdict(_ x: [Double]) -> Bool { passes(evaluate(x)) }
}

public enum ExplainabilityQuery1199: String, Sendable, Equatable, Codable, CaseIterable {
    case csr, msr, mcr, cxp, cc
    case enumerateAll = "enumerate_all"
}

public struct CSRResult1199: Sendable, Equatable, Codable {
    public var fixedFeatures: [Int]
    public var isSufficient: Bool
    public var predictedVerdict: Bool
    public var instanceScore: Double
    public var worstCaseAdversarialScore: Double
    public var worstCaseSignedMargin: Double
    public var witnessCounterexample: [Double]?
}

public struct CCResult1199: Sendable, Equatable, Codable {
    public var fixedFeatures: [Int]
    public var predictedVerdict: Bool
    public var matchingCompletions: Double
    public var totalCompletions: Double
    public var completionFraction: Double
    public var solverMode: String
}

public struct ExplainVerifyRequest1199: Sendable, Equatable, Codable {
    public var predictor: ExplainablePredictor1199
    public var domains: [FeatureDomain1199]
    public var instance: [Double]
    public var query: ExplainabilityQuery1199
    public var fixedFeatures: [Int]?
    public var maxExplanations: Int
    public init(predictor: ExplainablePredictor1199, domains: [FeatureDomain1199], instance: [Double], query: ExplainabilityQuery1199, fixedFeatures: [Int]? = nil, maxExplanations: Int = 64) {
        self.predictor = predictor; self.domains = domains; self.instance = instance
        self.query = query; self.fixedFeatures = fixedFeatures; self.maxExplanations = maxExplanations
    }
}

public struct ExplainVerifyReport1199: Sendable, Equatable, Codable {
    public var query: ExplainabilityQuery1199
    public var featureCount: Int
    public var predictedVerdict: Bool
    public var instanceScore: Double
    public var csr: CSRResult1199?
    public var msr: [Int]?
    public var subsetMinimalAXp: [Int]?
    public var mcr: [Int]?
    public var subsetMinimalCXp: [Int]?
    public var allAXps: [[Int]]?
    public var allCXps: [[Int]]?
    public var hittingSetDualityVerified: Bool?
    public var cc: CCResult1199?
    public var solverComplexityClass: String
}

public enum ComputationalExplainability1199: Sendable {
    struct AdditiveTerm: Sendable { let valAtX: Double; let advVal: Double; let advInput: Double; let slack: Double }
    struct BoxPiece: Sendable { let rep: Double; let lower: Double; let upper: Double; let count: Int }

    public static func evaluate(_ request: ExplainVerifyRequest1199) throws(BasaltError) -> ExplainVerifyReport1199 {
        try validate(request)
        let d = request.domains.count, score = request.predictor.evaluate(request.instance), verdict = request.predictor.passes(score)
        let fixed = Array(Set(request.fixedFeatures ?? Array(0 ..< d))).sorted()
        var report = ExplainVerifyReport1199(
            query: request.query, featureCount: d, predictedVerdict: verdict, instanceScore: score,
            csr: nil, msr: nil, subsetMinimalAXp: nil, mcr: nil, subsetMinimalCXp: nil,
            allAXps: nil, allCXps: nil, hittingSetDualityVerified: nil, cc: nil, solverComplexityClass: complexityLabel(for: request.predictor)
        )
        switch request.query {
        case .csr: report.csr = try checkSufficientReason(predictor: request.predictor, domains: request.domains, instance: request.instance, fixedFeatures: fixed)
        case .cc: report.cc = try countCompletions(predictor: request.predictor, domains: request.domains, instance: request.instance, fixedFeatures: fixed)
        case .msr, .mcr, .cxp, .enumerateAll: try populateExplanations(request, fixed: fixed, report: &report)
        }
        return report
    }

    public static func fromRubric(_ rubric: RubricDefinition) throws(BasaltError) -> (predictor: ExplainablePredictor1199, domains: [FeatureDomain1199]) {
        try rubric.validate(prefix: "explain_verify")
        let total = rubric.totalWeight
        let weights = rubric.criteria.map { max(0.0, $0.weight) / total }
        return (.linear(LinearPredictor1199(bias: 0.0, weights: weights, threshold: rubric.passThreshold)), Array(repeating: .discrete([0.0, 1.0]), count: weights.count))
    }

    public static func checkSufficientReason(predictor: ExplainablePredictor1199, domains: [FeatureDomain1199], instance: [Double], fixedFeatures: [Int]) throws(BasaltError) -> CSRResult1199 {
        try validateInputs(predictor: predictor, domains: domains, instance: instance, fixedFeatures: fixedFeatures)
        let fixedSet = Set(fixedFeatures)
        if let terms = additiveTerms(predictor: predictor, domains: domains, instance: instance) {
            return additiveCSR(predictor: predictor, terms: terms, instance: instance, fixed: fixedSet)
        }
        return try exactGeneralCSR(predictor: predictor, domains: domains, instance: instance, fixed: fixedSet)
    }

    public static func countCompletions(predictor: ExplainablePredictor1199, domains: [FeatureDomain1199], instance: [Double], fixedFeatures: [Int]) throws(BasaltError) -> CCResult1199 {
        try validateInputs(predictor: predictor, domains: domains, instance: instance, fixedFeatures: fixedFeatures)
        let discrete = try requireDiscreteDomains(domains), fixedSet = Set(fixedFeatures)
        if additiveTerms(predictor: predictor, domains: domains, instance: instance) != nil {
            return additiveCC(predictor: predictor, discreteDomains: discrete, instance: instance, fixed: fixedSet)
        }
        return try exactGeneralCC(predictor: predictor, discreteDomains: discrete, instance: instance, fixed: fixedSet)
    }
}

extension ComputationalExplainability1199 {
    private static func complexityLabel(for predictor: ExplainablePredictor1199) -> String {
        switch predictor {
        case .linear: "P (linear O(d log d))"
        case .gam: "P (additive GAM O(d log d))"
        case .nam(let m): m.interactions.isEmpty ? "P (1st-order NAM O(d log d))" : "NP/coNP (interacting NAM branch-and-bound)"
        case .decisionTree: "P (single decision tree)"
        case .treeEnsemble: "P/coNP (tree ensemble branch-and-bound)"
        }
    }

    private static func populateExplanations(_ request: ExplainVerifyRequest1199, fixed: [Int], report: inout ExplainVerifyReport1199) throws(BasaltError) {
        let d = request.domains.count
        if let terms = additiveTerms(predictor: request.predictor, domains: request.domains, instance: request.instance) {
            let msr = additiveMSR(predictor: request.predictor, terms: terms, instance: request.instance)
            let mcr = additiveMCR(predictor: request.predictor, terms: terms, instance: request.instance)
            report.msr = msr; report.subsetMinimalAXp = msr; report.mcr = mcr; report.subsetMinimalCXp = mcr
            if request.query != .enumerateAll {
                report.csr = additiveCSR(predictor: request.predictor, terms: terms, instance: request.instance, fixed: Set(fixed)); return
            }
        }
        if request.query != .enumerateAll && d > Explainability1199Limits.maxMARCOFeatures {
            report.subsetMinimalAXp = try shrinkToMinimalAXp(from: Set(0 ..< d), predictor: request.predictor, domains: request.domains, instance: request.instance)
            report.subsetMinimalCXp = try shrinkToMinimalCXp(from: Set(0 ..< d), predictor: request.predictor, domains: request.domains, instance: request.instance)
            return
        }
        guard d <= Explainability1199Limits.maxMARCOFeatures else {
            throw .invalidRequestStructure(details: "explain_verify: enumerate_all supports up to \(Explainability1199Limits.maxMARCOFeatures) features")
        }
        let marco = try runMARCO(predictor: request.predictor, domains: request.domains, instance: request.instance, maxExplanations: request.maxExplanations)
        report.msr = marco.msr ?? report.msr; report.mcr = marco.mcr ?? report.mcr
        report.subsetMinimalAXp = marco.axps.first; report.subsetMinimalCXp = marco.cxps.first
        if request.query == .enumerateAll {
            report.allAXps = marco.axps; report.allCXps = marco.cxps
            report.hittingSetDualityVerified = marco.complete ? verifyHittingSetDuality(axps: marco.axps, cxps: marco.cxps, featureCount: d) : false
        }
    }

    private static func additiveTerms(predictor: ExplainablePredictor1199, domains: [FeatureDomain1199], instance: [Double]) -> [AdditiveTerm]? {
        let verdict = predictor.verdict(instance)
        var out: [AdditiveTerm] = []
        for i in 0 ..< domains.count {
            let ext: (Double, Double, Double, Double), phiX: Double
            switch predictor {
            case .linear(let m): ext = minMaxOver(domainCandidates(domains[i])) { m.weights[i] * $0 }; phiX = m.weights[i] * instance[i]
            case .gam(let m): ext = minMaxOver(domainCandidates(domains[i], extra: m.shapes[i].knots.map(\.x))) { m.shapes[i].evaluate($0) }; phiX = m.shapes[i].evaluate(instance[i])
            case .nam(let m) where m.interactions.isEmpty:
                let kinks = m.featureNets[i].units.compactMap { $0.inputWeight != 0.0 ? -$0.bias / $0.inputWeight : nil }
                ext = minMaxOver(domainCandidates(domains[i], extra: kinks)) { m.featureNets[i].evaluate($0) }; phiX = m.featureNets[i].evaluate(instance[i])
            default: return nil
            }
            let advV = verdict ? ext.0 : ext.2, advX = verdict ? ext.1 : ext.3
            out.append(AdditiveTerm(valAtX: phiX, advVal: advV, advInput: advX, slack: max(0.0, verdict ? (phiX - advV) : (advV - phiX))))
        }
        return out
    }

    private static func additiveCSR(predictor: ExplainablePredictor1199, terms: [AdditiveTerm], instance: [Double], fixed: Set<Int>) -> CSRResult1199 {
        let verdict = predictor.verdict(instance)
        let witness = (0 ..< instance.count).map { fixed.contains($0) ? instance[$0] : terms[$0].advInput }
        let advScore = predictor.evaluate(witness), sufficient = predictor.passes(advScore) == verdict
        return CSRResult1199(
            fixedFeatures: fixed.sorted(), isSufficient: sufficient, predictedVerdict: verdict,
            instanceScore: predictor.evaluate(instance), worstCaseAdversarialScore: advScore,
            worstCaseSignedMargin: verdict ? (advScore - predictor.threshold) : (predictor.threshold - advScore),
            witnessCounterexample: sufficient ? nil : witness
        )
    }

    private static func additiveMSR(predictor: ExplainablePredictor1199, terms: [AdditiveTerm], instance: [Double]) -> [Int] {
        if additiveCSR(predictor: predictor, terms: terms, instance: instance, fixed: Set()).isSufficient { return [] }
        let order = (0 ..< terms.count).sorted { terms[$0].slack != terms[$1].slack ? terms[$0].slack > terms[$1].slack : $0 < $1 }
        var fixed = Set<Int>(), chosen: [Int] = []
        for idx in order where terms[idx].slack > 0.0 {
            fixed.insert(idx); chosen.append(idx)
            if additiveCSR(predictor: predictor, terms: terms, instance: instance, fixed: fixed).isSufficient { break }
        }
        for idx in chosen.reversed() where additiveCSR(predictor: predictor, terms: terms, instance: instance, fixed: fixed.subtracting([idx])).isSufficient {
            fixed.remove(idx)
        }
        return fixed.sorted()
    }

    private static func additiveMCR(predictor: ExplainablePredictor1199, terms: [AdditiveTerm], instance: [Double]) -> [Int]? {
        if additiveCSR(predictor: predictor, terms: terms, instance: instance, fixed: Set()).isSufficient { return nil }
        let order = (0 ..< terms.count).sorted { terms[$0].slack != terms[$1].slack ? terms[$0].slack > terms[$1].slack : $0 < $1 }
        var fixed = Set(0 ..< terms.count), changed: [Int] = []
        for idx in order where terms[idx].slack > 0.0 {
            fixed.remove(idx); changed.append(idx)
            if !additiveCSR(predictor: predictor, terms: terms, instance: instance, fixed: fixed).isSufficient { break }
        }
        for idx in changed.reversed() where !additiveCSR(predictor: predictor, terms: terms, instance: instance, fixed: fixed.union([idx])).isSufficient {
            fixed.insert(idx)
        }
        return Set(0 ..< terms.count).subtracting(fixed).sorted()
    }

    private static func additiveCC(predictor: ExplainablePredictor1199, discreteDomains: [[Double]], instance: [Double], fixed: Set<Int>) -> CCResult1199 {
        let d = discreteDomains.count, verdict = predictor.verdict(instance), free = (0 ..< d).filter { !fixed.contains($0) }
        let total = free.reduce(1.0) { $0 * Double(discreteDomains[$1].count) }
        var fixedBase = additiveBias(predictor)
        for i in fixed { fixedBase += additiveFeatureValue(predictor, feature: i, x: instance[i]) }
        let (minRem, maxRem, countRem) = additiveSuffixBounds(predictor: predictor, discreteDomains: discreteDomains, free: free)
        var dp: [Double: Double] = [fixedBase == 0.0 ? 0.0 : fixedBase: 1.0], matching = 0.0
        for (step, f) in free.enumerated() {
            var next: [Double: Double] = [:]
            for (sum, count) in dp {
                if verdict ? predictor.passes(sum + minRem[step]) : !predictor.passes(sum + maxRem[step]) { matching += count * countRem[step]; continue }
                if verdict ? !predictor.passes(sum + maxRem[step]) : predictor.passes(sum + minRem[step]) { continue }
                for v in discreteDomains[f] { let s = sum + additiveFeatureValue(predictor, feature: f, x: v); next[s == 0.0 ? 0.0 : s, default: 0.0] += count }
            }
            dp = next
        }
        for (sum, count) in dp where predictor.passes(sum) == verdict { matching += count }
        return CCResult1199(fixedFeatures: fixed.sorted(), predictedVerdict: verdict, matchingCompletions: matching, totalCompletions: total, completionFraction: total > 0 ? matching / total : 1.0, solverMode: "additive_dp")
    }

    private static func additiveSuffixBounds(predictor: ExplainablePredictor1199, discreteDomains: [[Double]], free: [Int]) -> ([Double], [Double], [Double]) {
        let k = free.count
        var minRem = Array(repeating: 0.0, count: max(1, k)), maxRem = minRem, countRem = Array(repeating: 1.0, count: max(1, k))
        if k == 0 { return (minRem, maxRem, countRem) }
        var accMin = 0.0, accMax = 0.0, accCnt = 1.0
        for idx in (0 ..< k).reversed() {
            let f = free[idx], vals = discreteDomains[f].map { additiveFeatureValue(predictor, feature: f, x: $0) }
            accMin += vals.min() ?? 0.0; accMax += vals.max() ?? 0.0; accCnt *= Double(vals.count)
            minRem[idx] = accMin; maxRem[idx] = accMax; countRem[idx] = accCnt
        }
        return (minRem, maxRem, countRem)
    }

    private static func additiveBias(_ predictor: ExplainablePredictor1199) -> Double {
        switch predictor { case .linear(let m): m.bias; case .gam(let m): m.bias; case .nam(let m): m.bias; default: 0.0 }
    }

    private static func additiveFeatureValue(_ predictor: ExplainablePredictor1199, feature i: Int, x: Double) -> Double {
        switch predictor { case .linear(let m): m.weights[i] * x; case .gam(let m): m.shapes[i].evaluate(x); case .nam(let m): m.featureNets[i].evaluate(x); default: 0.0 }
    }
}

extension ComputationalExplainability1199 {
    public static func validate(_ request: ExplainVerifyRequest1199) throws(BasaltError) {
        guard (1 ... Explainability1199Limits.maxExplanations).contains(request.maxExplanations) else {
            throw .invalidRequestStructure(details: "explain_verify: maxExplanations must be in 1...\(Explainability1199Limits.maxExplanations)")
        }
        try validateInputs(predictor: request.predictor, domains: request.domains, instance: request.instance, fixedFeatures: request.fixedFeatures ?? [])
    }

    static func validateInputs(predictor: ExplainablePredictor1199, domains: [FeatureDomain1199], instance: [Double], fixedFeatures: [Int]) throws(BasaltError) {
        let d = domains.count
        guard (1 ... Explainability1199Limits.maxFeatures).contains(d), instance.count == d else {
            throw .invalidRequestStructure(details: "explain_verify: featureCount must be in 1...\(Explainability1199Limits.maxFeatures) and match instance length")
        }
        for i in 0 ..< d { try validateDomain(domains[i], index: i, value: instance[i]) }
        for f in fixedFeatures where !(0 ..< d).contains(f) {
            throw .invalidRequestStructure(details: "explain_verify: fixed feature \(f) out of 0..<\(d)")
        }
        try validatePredictor(predictor, featureCount: d)
    }

    private static func validateDomain(_ domain: FeatureDomain1199, index: Int, value: Double) throws(BasaltError) {
        guard value.isFinite else { throw .invalidRequestStructure(details: "explain_verify: non-finite instance[\(index)]") }
        switch domain {
        case .discrete(let vals):
            guard !vals.isEmpty, vals.count <= Explainability1199Limits.maxDiscreteValues, vals.allSatisfy(\.isFinite), vals.contains(where: { abs($0 - value) <= 1e-12 }) else {
                throw .invalidRequestStructure(details: "explain_verify: invalid discrete domain or instance[\(index)]")
            }
        case .interval(let lower, let upper):
            guard lower.isFinite, upper.isFinite, lower <= upper, value >= lower - 1e-12, value <= upper + 1e-12 else {
                throw .invalidRequestStructure(details: "explain_verify: instance[\(index)] outside interval [\(lower), \(upper)]")
            }
        }
    }

    private static func requireDiscreteDomains(_ domains: [FeatureDomain1199]) throws(BasaltError) -> [[Double]] {
        var out: [[Double]] = []
        for d in domains {
            guard case .discrete(let vals) = d else { throw .invalidRequestStructure(details: "explain_verify: CC completion counting requires discrete domains") }
            out.append(vals)
        }
        return out
    }

    static func domainCandidates(_ domain: FeatureDomain1199, extra: [Double] = []) -> [Double] {
        switch domain {
        case .discrete(let vals): return vals
        case .interval(let l, let u):
            var pts = [l, u]
            for v in extra where v > l && v < u { pts.append(v) }
            return pts
        }
    }

    static func minMaxOver(_ pts: [Double], _ fn: (Double) -> Double) -> (Double, Double, Double, Double) {
        var minV = Double.infinity, minX = pts[0], maxV = -Double.infinity, maxX = pts[0]
        for x in pts { let y = fn(x); if y < minV { minV = y; minX = x }; if y > maxV { maxV = y; maxX = x } }
        return (minV, minX, maxV, maxX)
    }

    static func validatePredictor(_ predictor: ExplainablePredictor1199, featureCount d: Int) throws(BasaltError) {
        guard predictor.threshold.isFinite else { throw .invalidRequestStructure(details: "explain_verify: non-finite threshold") }
        switch predictor {
        case .linear(let m):
            guard m.weights.count == d, m.bias.isFinite, m.weights.allSatisfy(\.isFinite) else { throw .invalidRequestStructure(details: "explain_verify: invalid linear model") }
        case .gam(let m):
            guard m.shapes.count == d, m.bias.isFinite else { throw .invalidRequestStructure(details: "explain_verify: invalid GAM dimensions") }
            for s in m.shapes {
                guard !s.knots.isEmpty, s.knots.allSatisfy({ $0.x.isFinite && $0.y.isFinite }) else { throw .invalidRequestStructure(details: "explain_verify: invalid GAM knots") }
                for j in 0 ..< (s.knots.count - 1) where s.knots[j].x > s.knots[j + 1].x { throw .invalidRequestStructure(details: "explain_verify: unsorted GAM knots") }
            }
        case .nam(let m): try validateNAM(m, featureCount: d)
        case .decisionTree(let t, _, _): try validateTree(t, featureCount: d)
        case .treeEnsemble(let e):
            guard (1 ... Explainability1199Limits.maxTrees).contains(e.trees.count), e.bias.isFinite else { throw .invalidRequestStructure(details: "explain_verify: invalid tree ensemble") }
            for t in e.trees { try validateTree(t, featureCount: d) }
        }
    }

    private static func validateNAM(_ m: AdditiveNAMModel1199, featureCount d: Int) throws(BasaltError) {
        guard m.featureNets.count == d, m.bias.isFinite else { throw .invalidRequestStructure(details: "explain_verify: invalid NAM dimensions") }
        for net in m.featureNets where !net.bias.isFinite || net.units.contains(where: { !$0.inputWeight.isFinite || !$0.bias.isFinite || !$0.outputWeight.isFinite }) {
            throw .invalidRequestStructure(details: "explain_verify: non-finite NAM parameters")
        }
        for t in m.interactions where t.features.isEmpty || t.features.contains(where: { !(0 ..< d).contains($0) }) || !t.bias.isFinite || !t.outputWeight.isFinite || t.weights.contains(where: { !$0.isFinite }) {
            throw .invalidRequestStructure(details: "explain_verify: invalid NAM interaction term")
        }
    }

    private static func validateTree(_ tree: DecisionTree1199, featureCount d: Int) throws(BasaltError) {
        guard !tree.nodes.isEmpty, tree.nodes.count <= Explainability1199Limits.maxTreeNodes, (0 ..< tree.nodes.count).contains(tree.root) else {
            throw .invalidRequestStructure(details: "explain_verify: invalid decision tree")
        }
        var state = Array(repeating: 0, count: tree.nodes.count)
        func dfs(_ idx: Int) throws(BasaltError) {
            if state[idx] == 1 { throw .invalidRequestStructure(details: "explain_verify: cycle in decision tree") }
            if state[idx] == 2 { return }
            state[idx] = 1
            switch tree.nodes[idx] {
            case .leaf(let v): guard v.isFinite else { throw .invalidRequestStructure(details: "explain_verify: non-finite leaf") }
            case .split(let f, let thr, let l, let r):
                guard (0 ..< d).contains(f), thr.isFinite, (0 ..< tree.nodes.count).contains(l), (0 ..< tree.nodes.count).contains(r) else {
                    throw .invalidRequestStructure(details: "explain_verify: invalid split node")
                }
                try dfs(l); try dfs(r)
            }
            state[idx] = 2
        }
        try dfs(tree.root)
    }
}
