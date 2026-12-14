import Foundation

package enum LayerPathCandidates {
    private static let prefixes = [
        "model.language_model.",
        "language_model.model.",
        "language_model.",
        "model.",
    ]

    package static func candidates(for path: String) -> [String] {
        var tail = path
        for prefix in prefixes where path.hasPrefix(prefix) {
            tail = String(path.dropFirst(prefix.count))
            break
        }
        let orderedPrefixes: [String] =
            if path.hasPrefix("model.language_model.") {
                ["model.language_model.", "language_model.model.", "model.", "language_model.", ""]
            } else if path.hasPrefix("language_model.model.") {
                ["language_model.model.", "model.language_model.", "model.", "language_model.", ""]
            } else if path.hasPrefix("language_model.") {
                ["language_model.", "", "language_model.model.", "model.language_model.", "model."]
            } else if path.hasPrefix("model.") {
                ["model.", "language_model.model.", "model.language_model.", "language_model.", ""]
            } else {
                ["", "language_model.", "model.", "language_model.model.", "model.language_model."]
            }
        var out: [String] = []
        var seen: Set<String> = []
        for prefix in orderedPrefixes {
            let candidate = prefix + tail
            if seen.insert(candidate).inserted {
                out.append(candidate)
            }
        }
        return out
    }
}
