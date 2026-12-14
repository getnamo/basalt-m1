import Foundation
import MLXLMCommon

struct MetaspaceBoundaryRule: Sendable, Equatable {
    let replacement: String
    let addedTokenIds: Set<Int>

    static func fromTokenizerJSON(at directory: URL) -> MetaspaceBoundaryRule? {
        let url = directory.appending(component: "tokenizer.json")
        guard let data = try? Data(contentsOf: url),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        return fromJSONObject(root)
    }

    static func fromJSONObject(_ root: [String: Any]) -> MetaspaceBoundaryRule? {
        guard let replacement = alwaysPrependReplacement(in: root["pre_tokenizer"])
                ?? alwaysPrependReplacement(in: root["decoder"])
        else { return nil }
        let added = (root["added_tokens"] as? [[String: Any]] ?? []).compactMap { $0["id"] as? Int }
        return MetaspaceBoundaryRule(replacement: replacement, addedTokenIds: Set(added))
    }

    private static func alwaysPrependReplacement(in node: Any?) -> String? {
        guard let dict = node as? [String: Any], let type = dict["type"] as? String else { return nil }
        if type == "Metaspace" {
            guard (dict["prepend_scheme"] as? String) == "always" else { return nil }
            let replacement = dict["replacement"] as? String ?? "\u{2581}"
            return replacement.isEmpty ? nil : replacement
        }
        if type == "Sequence" {
            let children = (dict["pretokenizers"] as? [Any]) ?? (dict["decoders"] as? [Any]) ?? []
            for child in children {
                if let replacement = alwaysPrependReplacement(in: child) { return replacement }
            }
        }
        return nil
    }
}

struct MetaspaceBoundaryTokenizer: MLXLMCommon.Tokenizer {
    let base: any MLXLMCommon.Tokenizer
    let rule: MetaspaceBoundaryRule

    static func wrapping(_ base: any MLXLMCommon.Tokenizer, directory: URL) -> any MLXLMCommon.Tokenizer {
        guard let rule = MetaspaceBoundaryRule.fromTokenizerJSON(at: directory) else { return base }
        return MetaspaceBoundaryTokenizer(base: base, rule: rule)
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        base.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? { base.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { base.convertIdToToken(id) }
    var bosToken: String? { base.bosToken }
    var eosToken: String? { base.eosToken }
    var unknownToken: String? { base.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try base.applyChatTemplate(messages: messages, tools: tools, additionalContext: additionalContext)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        guard !tokenIds.isEmpty else { return "" }
        let splits = singleSpaceBoundaryIndices(in: tokenIds)
        if splits.isEmpty {
            return decodePreservingLeadingIndent(tokenIds, skipSpecialTokens: skipSpecialTokens)
        }
        var out = ""
        var cursor = 0
        for split in splits {
            if cursor < split {
                let piece = Array(tokenIds[cursor ..< split])
                out += cursor == 0
                    ? decodePreservingLeadingIndent(piece, skipSpecialTokens: skipSpecialTokens)
                    : decodeDroppingSinglePrefixSpace(piece, skipSpecialTokens: skipSpecialTokens)
            }
            cursor = split
        }
        if cursor < tokenIds.count {
            out += decodeDroppingSinglePrefixSpace(Array(tokenIds[cursor...]), skipSpecialTokens: skipSpecialTokens)
        }
        return out
    }

    private func singleSpaceBoundaryIndices(in tokenIds: [Int]) -> [Int] {
        var indices: [Int] = []
        for idx in 1 ..< tokenIds.count {
            guard rule.addedTokenIds.contains(tokenIds[idx - 1]),
                  !rule.addedTokenIds.contains(tokenIds[idx])
            else { continue }
            if leadingReplacementRun(in: tokenIds, from: idx) == 1 {
                indices.append(idx)
            }
        }
        return indices
    }

    private func leadingReplacementRun(in tokenIds: [Int], from start: Int) -> Int {
        var total = 0
        let marker = rule.replacement
        for idx in start ..< tokenIds.count {
            guard !rule.addedTokenIds.contains(tokenIds[idx]),
                  let piece = base.convertIdToToken(tokenIds[idx]),
                  !piece.isEmpty
            else { break }
            var remaining = piece[...]
            var matched = 0
            while remaining.hasPrefix(marker) {
                matched += 1
                remaining = remaining.dropFirst(marker.count)
            }
            total += matched
            if !remaining.isEmpty { break }
        }
        return total
    }

    private func decodeDroppingSinglePrefixSpace(_ slice: [Int], skipSpecialTokens: Bool) -> String {
        let decoded = base.decode(tokenIds: slice, skipSpecialTokens: skipSpecialTokens)
        return decoded.hasPrefix(" ") ? String(decoded.dropFirst()) : decoded
    }

    private func decodePreservingLeadingIndent(_ slice: [Int], skipSpecialTokens: Bool) -> String {
        let decoded = base.decode(tokenIds: slice, skipSpecialTokens: skipSpecialTokens)
        var startIndex = 0
        if skipSpecialTokens {
            while startIndex < slice.count,
                  rule.addedTokenIds.contains(slice[startIndex]),
                  base.decode(tokenIds: [slice[startIndex]], skipSpecialTokens: true).isEmpty {
                startIndex += 1
            }
        }
        guard startIndex < slice.count,
              !rule.addedTokenIds.contains(slice[startIndex]),
              leadingReplacementRun(in: slice, from: startIndex) > 1,
              let firstPiece = base.convertIdToToken(slice[startIndex])
        else { return decoded }
        let marker = rule.replacement
        var remaining = firstPiece[...]
        var firstLeading = 0
        while remaining.hasPrefix(marker) {
            firstLeading += 1
            remaining = remaining.dropFirst(marker.count)
        }
        guard firstLeading > 0 else { return decoded }
        let expectedLeadingSpaces = leadingReplacementRun(in: slice, from: startIndex)
        let actualLeadingSpaces = decoded.prefix { $0 == " " }.count
        guard actualLeadingSpaces < expectedLeadingSpaces else { return decoded }
        return String(repeating: " ", count: expectedLeadingSpaces - actualLeadingSpaces) + decoded
    }
}

extension MLXInferenceEngine {
    static func normalizedRawPrompt(_ prompt: String, stripTrailing: Bool) -> String {
        guard stripTrailing else { return prompt }
        var end = prompt.endIndex
        while end > prompt.startIndex {
            let prev = prompt.index(before: end)
            guard prompt[prev].isWhitespace else { break }
            end = prev
        }
        return String(prompt[..<end])
    }
}
