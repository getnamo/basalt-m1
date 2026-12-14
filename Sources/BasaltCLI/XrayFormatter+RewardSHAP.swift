import BasaltCore
import Foundation

extension XrayFormatter {
    static func formatRewardSHAP(_ report: RewardSHAPReport) -> String {
        var lines: [String] = []
        lines.append(
            "SHAP-RM Reward Attribution (source=\(report.source.rawValue) estimator=\(report.estimator.rawValue) granularity=\(report.granularity.rawValue) baseline=\(report.baseline.rawValue))"
        )
        lines.append(String(
            format: "  baseline=%.4f  full=%.4f  delta=%.4f  eff_err=%.2e  r2=%.4f  coalitions=%d  tokens=%d",
            report.baselineReward,
            report.fullReward,
            report.totalAttribution,
            report.efficiencyError,
            report.rSquared,
            report.evaluatedCoalitions,
            report.tokenSequenceLength
        ))
        lines.append("  rank | section  | label            |      phi | tokens   | preview")
        for seg in report.segments.sorted(by: { $0.rank < $1.rank }) {
            let preview = singleLinePreview(seg.text, limit: 48)
            let tokenSpan = padRight("\(seg.tokenStart)..\(seg.tokenEnd)", width: 8)
            let sec = padRight(seg.section.rawValue, width: 8)
            let label = padRight(String(seg.label.prefix(16)), width: 16)
            lines.append(String(format: "  %4d | %@ | %@ | %+8.4f | %@ | %@", seg.rank, sec, label, seg.shapleyValue, tokenSpan, preview))
        }
        appendInteractions(report.interactions, into: &lines)
        appendConcepts(report.topConcepts, into: &lines)
        return lines.joined(separator: "\n")
    }

    private static func appendInteractions(_ interactions: [RewardSHAPInteraction], into lines: inout [String]) {
        guard !interactions.isEmpty else { return }
        lines.append("  Top Pairwise Interactions (Faith-SHAP order 2):")
        for pair in interactions {
            lines.append(String(
                format: "    (%d:%@ , %d:%@) = %+.4f",
                pair.firstIndex, pair.firstLabel, pair.secondIndex, pair.secondLabel, pair.interactionValue
            ))
        }
    }

    private static func appendConcepts(_ concepts: [RewardConceptContribution]?, into lines: inout [String]) {
        guard let concepts, !concepts.isEmpty else { return }
        lines.append("  Top Monosemantic Concepts (SARM):")
        for concept in concepts {
            let tag = concept.label.map { " [\($0)]" } ?? ""
            lines.append(String(
                format: "    feature #%d%@  act=%.4f  w=%+.4f  contrib=%+.4f",
                concept.featureIndex, tag, concept.activation, concept.weight, concept.contribution
            ))
        }
    }

    private static func padRight(_ text: String, width: Int) -> String {
        if text.count >= width { return text }
        return text + String(repeating: " ", count: width - text.count)
    }

    private static func singleLinePreview(_ text: String, limit: Int) -> String {
        let collapsed = text.replacingOccurrences(of: "\n", with: " ")
            .replacingOccurrences(of: "\r", with: " ")
            .trimmingCharacters(in: .whitespaces)
        if collapsed.count <= limit { return collapsed }
        return String(collapsed.prefix(max(0, limit - 1))) + "…"
    }
}
