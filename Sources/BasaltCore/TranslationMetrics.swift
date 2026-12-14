import Foundation

public struct TranslationScore: Sendable, Equatable {
    public var chrfPP: Double
    public var comet: Double
    public var metricX24: Double
    public var techFidelity: Double

    public init(chrfPP: Double, comet: Double, metricX24: Double, techFidelity: Double) {
        self.chrfPP = chrfPP
        self.comet = comet
        self.metricX24 = metricX24
        self.techFidelity = techFidelity
    }
}

public enum TranslationMetrics {
    public static func chrfPP(
        hypothesis: String,
        reference: String,
        charOrder: Int = 6,
        wordOrder: Int = 2,
        beta: Double = 2.0
    ) -> Double {
        let hypNorm = collapseWhitespace(hypothesis)
        let refNorm = collapseWhitespace(reference)
        guard !hypNorm.isEmpty, !refNorm.isEmpty else { return 0.0 }
        let hypChars = Array(hypNorm)
        let refChars = Array(refNorm)
        let hypWords = tokenizeWords(hypNorm)
        let refWords = tokenizeWords(refNorm)

        var precisionSum = 0.0
        var recallSum = 0.0
        var orders = 0

        for n in 1 ... max(1, charOrder) {
            let (p, r) = ngramPR(hypChars, refChars, n: n)
            precisionSum += p
            recallSum += r
            orders += 1
        }
        if wordOrder > 0 {
            for n in 1 ... wordOrder {
                let (p, r) = ngramPR(hypWords, refWords, n: n)
                precisionSum += p
                recallSum += r
                orders += 1
            }
        }
        let avgP = precisionSum / Double(max(1, orders))
        let avgR = recallSum / Double(max(1, orders))
        guard avgP + avgR > 0 else { return 0.0 }
        let b2 = beta * beta
        return 100.0 * (1.0 + b2) * avgP * avgR / (b2 * avgP + avgR)
    }

    public static func techFidelity(source: String, hypothesis: String) -> Double {
        let tokens = protectedTokens(in: source)
        guard !tokens.isEmpty else { return 100.0 }
        let kept = tokens.filter { hypothesis.contains($0) }.count
        return 100.0 * Double(kept) / Double(tokens.count)
    }

    public static func scoreProxy(source: String, hypothesis: String, reference: String) -> TranslationScore {
        let chrf = chrfPP(hypothesis: hypothesis, reference: reference)
        let fidelity = techFidelity(source: source, hypothesis: hypothesis)
        let refLen = max(1, reference.count)
        let ratio = Double(hypothesis.count) / Double(refLen)
        let lenPenalty = ratio < 0.5 || ratio > 1.8 ? 0.85 : 1.0
        let cometRaw = (0.75 * (chrf / 100.0) + 0.25 * (fidelity / 100.0)) * lenPenalty
        let comet = min(1.0, max(0.0, cometRaw))
        let metricX24 = min(25.0, max(0.0, (1.0 - comet) * 25.0))
        return TranslationScore(chrfPP: chrf, comet: comet, metricX24: metricX24, techFidelity: fidelity)
    }

    public static func parseJudgeJSON(_ text: String) -> (comet: Double, metricX24: Double)? {
        guard let start = text.firstIndex(of: "{"), let end = text.lastIndex(of: "}"), start < end else { return nil }
        let slice = String(text[start ... end])
        guard let data = slice.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        let cometVal = (obj["comet"] as? Double) ?? (obj["comet"] as? Int).map(Double.init)
        let mxVal = (obj["metricx24"] as? Double) ?? (obj["metricx24"] as? Int).map(Double.init)
        guard let comet = cometVal, let mx = mxVal, comet.isFinite, mx.isFinite else { return nil }
        return (min(1.0, max(0.0, comet)), min(25.0, max(0.0, mx)))
    }

    private static func ngramPR<T: Hashable>(_ hyp: [T], _ ref: [T], n: Int) -> (Double, Double) {
        guard hyp.count >= n, ref.count >= n else { return (0.0, 0.0) }
        var hypCounts: [[T]: Int] = [:]
        var refCounts: [[T]: Int] = [:]
        for i in 0 ... (hyp.count - n) { hypCounts[Array(hyp[i ..< (i + n)]), default: 0] += 1 }
        for i in 0 ... (ref.count - n) { refCounts[Array(ref[i ..< (i + n)]), default: 0] += 1 }
        var overlap = 0
        for (gram, count) in hypCounts {
            if let refCount = refCounts[gram] { overlap += min(count, refCount) }
        }
        let p = Double(overlap) / Double(max(1, hyp.count - n + 1))
        let r = Double(overlap) / Double(max(1, ref.count - n + 1))
        return (p, r)
    }

    private static func collapseWhitespace(_ text: String) -> String {
        text.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
    }

    private static func tokenizeWords(_ text: String) -> [String] {
        text.lowercased().split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init)
    }

    private static func protectedTokens(in source: String) -> Set<String> {
        var tokens: Set<String> = []
        for pattern in ["`[^`\\n]+`", "https?://[^\\s)\\]>]+"] {
            guard let regex = try? NSRegularExpression(pattern: pattern) else { continue }
            let ns = source as NSString
            for match in regex.matches(in: source, range: NSRange(location: 0, length: ns.length)) {
                tokens.insert(ns.substring(with: match.range))
            }
        }
        return tokens
    }
}
