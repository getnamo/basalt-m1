import Foundation
import BasaltCore

package struct TokenizedPrompt: Sendable, Equatable {
    package let ids: [Int32]
    package let attentionMask: [Float]
    package let eosIndex: Int
}

package struct DiffusionPromptTokenizer: Sendable, Equatable {
    package struct SpecialTokens: Sendable, Equatable {
        package var bos: Int32?
        package var eos: Int32
        package var pad: Int32
        package var unk: Int32

        package init(bos: Int32? = 1, eos: Int32 = 2, pad: Int32 = 0, unk: Int32 = 3) {
            self.bos = bos
            self.eos = eos
            self.pad = pad
            self.unk = unk
        }
    }

    package let vocabSize: Int
    package let bosTokenID: Int32?
    package let eosTokenID: Int32
    package let padTokenID: Int32
    package let unkTokenID: Int32
    package let pieceToID: [String: Int32]
    package let maxPieceScalars: Int
    package let usesCLIPWordSuffix: Bool

    package var hasLoadedVocabulary: Bool { !pieceToID.isEmpty }

    package init(
        vocabSize: Int = 320,
        specials: SpecialTokens = SpecialTokens(),
        pieceToID: [String: Int32] = [:],
        usesCLIPWordSuffix: Bool = false
    ) {
        let clampedVocab = max(16, vocabSize)
        self.vocabSize = clampedVocab
        self.bosTokenID = specials.bos.map { min(Int32(clampedVocab - 1), max(0, $0)) }
        self.eosTokenID = min(Int32(clampedVocab - 1), max(0, specials.eos))
        self.padTokenID = min(Int32(clampedVocab - 1), max(0, specials.pad))
        self.unkTokenID = min(Int32(clampedVocab - 1), max(0, specials.unk))
        self.pieceToID = pieceToID
        self.maxPieceScalars = pieceToID.keys.reduce(1) { max($0, min(32, $1.unicodeScalars.count)) }
        self.usesCLIPWordSuffix = usesCLIPWordSuffix
    }

    package static func load(
        in directory: URL,
        subdirectories: [String],
        fallbackVocabSize: Int,
        defaults: SpecialTokens = SpecialTokens()
    ) -> DiffusionPromptTokenizer {
        let searchDirs = subdirectories.map { directory.appending(path: $0) } + [directory]
        for candidateDir in searchDirs {
            if let loaded = tryLoadFromSingleDirectory(
                candidateDir,
                fallbackVocabSize: fallbackVocabSize,
                defaults: defaults
            ) {
                return loaded
            }
        }
        return DiffusionPromptTokenizer(vocabSize: fallbackVocabSize, specials: defaults)
    }

    package func encode(_ text: String, maxLength: Int) -> TokenizedPrompt {
        let limit = max(2, maxLength)
        var rawIDs: [Int32] = []
        rawIDs.reserveCapacity(limit)
        if let bos = bosTokenID {
            rawIDs.append(bos)
        }
        let bodyBudget = max(0, limit - rawIDs.count - 1)
        let encodedBody = pieceToID.isEmpty ? encodeByteLevel(text, budget: bodyBudget) : encodeVocabPieces(text, budget: bodyBudget)
        rawIDs.append(contentsOf: encodedBody.prefix(bodyBudget))
        let eosPos = min(limit - 1, rawIDs.count)
        rawIDs.append(eosTokenID)
        var mask = [Float](repeating: 1.0, count: rawIDs.count)
        while rawIDs.count < limit {
            rawIDs.append(padTokenID)
            mask.append(0.0)
        }
        if rawIDs.count > limit {
            rawIDs = Array(rawIDs.prefix(limit))
            mask = Array(mask.prefix(limit))
            rawIDs[limit - 1] = eosTokenID
            mask[limit - 1] = 1.0
        }
        return TokenizedPrompt(ids: rawIDs, attentionMask: mask, eosIndex: eosPos)
    }
}

extension DiffusionPromptTokenizer {
    private func encodeByteLevel(_ text: String, budget: Int) -> [Int32] {
        guard budget > 0 else { return [] }
        let usable = max(1, vocabSize - 4)
        var out: [Int32] = []
        out.reserveCapacity(min(budget, text.utf8.count))
        for byte in text.utf8.prefix(budget) {
            let mapped = Int32(4 + (Int(byte) % usable))
            out.append(mapped)
        }
        return out
    }

    private func encodeVocabPieces(_ text: String, budget: Int) -> [Int32] {
        guard budget > 0 else { return [] }
        let normalized = usesCLIPWordSuffix ? text.lowercased() : text
        var out: [Int32] = []
        out.reserveCapacity(min(budget, normalized.utf8.count))
        let words = normalized.split(whereSeparator: \.isWhitespace)
        for (wordIdx, rawWord) in words.enumerated() where out.count < budget {
            let word = String(rawWord)
            if let direct = lookupWord(word, isFirst: wordIdx == 0) {
                out.append(direct)
                continue
            }
            let pieces = greedySubwordTokenize(word, isFirst: wordIdx == 0, remaining: budget - out.count)
            out.append(contentsOf: pieces)
        }
        return out
    }

    private func lookupWord(_ word: String, isFirst: Bool) -> Int32? {
        if usesCLIPWordSuffix, let id = pieceToID[word + "</w>"] {
            return id
        }
        if !isFirst {
            if let id = pieceToID["Ġ" + word] { return id }
            if let id = pieceToID["▁" + word] { return id }
        } else if let id = pieceToID["▁" + word] {
            return id
        }
        if let id = pieceToID[word] {
            return id
        }
        return nil
    }

    private func greedySubwordTokenize(_ word: String, isFirst: Bool, remaining: Int) -> [Int32] {
        let scalars = Array(word.unicodeScalars)
        var ids: [Int32] = []
        var cursor = 0
        while cursor < scalars.count && ids.count < remaining {
            let maxSpan = min(maxPieceScalars, scalars.count - cursor)
            var matchedID: Int32?
            var matchedLen = 1
            for span in stride(from: maxSpan, through: 1, by: -1) {
                let slice = String(String.UnicodeScalarView(scalars[cursor ..< (cursor + span)]))
                let isWordStart = cursor == 0
                let isWordEnd = (cursor + span) == scalars.count
                if let found = matchSlice(slice, isFirstWord: isFirst, isWordStart: isWordStart, isWordEnd: isWordEnd) {
                    matchedID = found
                    matchedLen = span
                    break
                }
            }
            if let matchedID {
                ids.append(matchedID)
                cursor += matchedLen
            } else {
                let fallback = resolveOOVScalar(scalars[cursor], remaining: remaining - ids.count)
                ids.append(contentsOf: fallback)
                cursor += 1
            }
        }
        return ids
    }

    private func resolveOOVScalar(_ scalar: UnicodeScalar, remaining: Int) -> [Int32] {
        guard remaining > 0 else { return [] }
        let scalarBytes = Array(String(scalar).utf8)
        var byteIDs: [Int32] = []
        byteIDs.reserveCapacity(scalarBytes.count)
        for byte in scalarBytes {
            let upperKey = String(format: "<0x%02X>", byte)
            let lowerKey = String(format: "<0x%02x>", byte)
            guard let id = pieceToID[upperKey] ?? pieceToID[lowerKey] else {
                return [unkTokenID]
            }
            byteIDs.append(id)
        }
        return Array(byteIDs.prefix(remaining))
    }

    private func matchSlice(_ slice: String, isFirstWord: Bool, isWordStart: Bool, isWordEnd: Bool) -> Int32? {
        if usesCLIPWordSuffix && isWordEnd, let id = pieceToID[slice + "</w>"] {
            return id
        }
        if isWordStart && !isFirstWord {
            if let id = pieceToID["Ġ" + slice] { return id }
            if let id = pieceToID["▁" + slice] { return id }
        }
        if isWordStart && isFirstWord, let id = pieceToID["▁" + slice] {
            return id
        }
        if !isWordStart, let id = pieceToID["##" + slice] {
            return id
        }
        return pieceToID[slice]
    }
}

extension DiffusionPromptTokenizer {
    private static func tryLoadFromSingleDirectory(
        _ directory: URL,
        fallbackVocabSize: Int,
        defaults: SpecialTokens
    ) -> DiffusionPromptTokenizer? {
        let tokJSON = directory.appending(component: "tokenizer.json")
        let vocabJSON = directory.appending(component: "vocab.json")
        var vocab: [String: Int32] = [:]
        if let parsed = readJSONObject(at: tokJSON) {
            extractVocabFromTokenizerJSON(parsed, into: &vocab)
        } else if let parsed = readJSONObject(at: vocabJSON) {
            for (piece, rawID) in parsed {
                if let intID = rawID as? Int, intID >= 0 {
                    vocab[piece] = Int32(intID)
                }
            }
        }
        guard !vocab.isEmpty else { return nil }
        let configJSON = readJSONObject(at: directory.appending(component: "tokenizer_config.json"))
        return buildLoadedTokenizer(
            vocab: vocab,
            configJSON: configJSON,
            fallbackVocabSize: fallbackVocabSize,
            defaults: defaults
        )
    }

    private static func buildLoadedTokenizer(
        vocab: [String: Int32],
        configJSON: [String: Any]?,
        fallbackVocabSize: Int,
        defaults: SpecialTokens
    ) -> DiffusionPromptTokenizer {
        let maxID = vocab.values.max().map { Int($0) + 1 } ?? fallbackVocabSize
        let resolvedVocabSize = max(fallbackVocabSize, maxID)
        let resolvedBOS: Int32?
        if let rawBOS = configJSON?["bos_token"] {
            resolvedBOS = rawBOS is NSNull ? nil : (resolveSpecialTokenID(rawBOS, vocab: vocab) ?? defaults.bos)
        } else {
            resolvedBOS = defaults.bos
        }
        let specials = SpecialTokens(
            bos: resolvedBOS,
            eos: resolveSpecialTokenID(configJSON?["eos_token"], vocab: vocab) ?? defaults.eos,
            pad: resolveSpecialTokenID(configJSON?["pad_token"], vocab: vocab) ?? defaults.pad,
            unk: resolveSpecialTokenID(configJSON?["unk_token"], vocab: vocab) ?? defaults.unk
        )
        let isCLIP = vocab.keys.contains { $0.hasSuffix("</w>") }
        return DiffusionPromptTokenizer(
            vocabSize: resolvedVocabSize,
            specials: specials,
            pieceToID: vocab,
            usesCLIPWordSuffix: isCLIP
        )
    }

    private static func extractVocabFromTokenizerJSON(_ root: [String: Any], into vocab: inout [String: Int32]) {
        if let model = root["model"] as? [String: Any] {
            if let map = model["vocab"] as? [String: Any] {
                for (piece, rawID) in map {
                    if let intID = rawID as? Int, intID >= 0 {
                        vocab[piece] = Int32(intID)
                    }
                }
            } else if let list = model["vocab"] as? [[Any]] {
                for (idx, entry) in list.enumerated() {
                    if let piece = entry.first as? String {
                        vocab[piece] = Int32(idx)
                    }
                }
            }
        }
        if let added = root["added_tokens"] as? [[String: Any]] {
            for entry in added {
                if let content = entry["content"] as? String,
                   let id = entry["id"] as? Int, id >= 0 {
                    vocab[content] = Int32(id)
                }
            }
        }
    }

    private static func resolveSpecialTokenID(_ raw: Any?, vocab: [String: Int32]) -> Int32? {
        if let str = raw as? String {
            return vocab[str]
        }
        if let dict = raw as? [String: Any], let content = dict["content"] as? String {
            return vocab[content]
        }
        return nil
    }

    private static func readJSONObject(at url: URL) -> [String: Any]? {
        let resolved = url.resolvingSymlinksInPath()
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: resolved.path, isDirectory: &isDir),
              !isDir.boolValue,
              let data = try? Data(contentsOf: resolved),
              let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            return nil
        }
        return obj
    }
}

extension DiffusionPromptTokenizer {
    package static func loadStrict(
        in directory: URL,
        subdirectories: [String],
        fallbackVocabSize: Int,
        defaults: SpecialTokens = SpecialTokens(),
        allowRootFallback: Bool = true
    ) throws(BasaltError) -> DiffusionPromptTokenizer {
        let searchDirs = subdirectories.map { directory.appending(path: $0) } + (allowRootFallback ? [directory] : [])
        for candidateDir in searchDirs {
            if let loaded = try tryLoadStrictFromSingleDirectory(
                candidateDir,
                fallbackVocabSize: fallbackVocabSize,
                defaults: defaults
            ) {
                return loaded
            }
        }
        let scope = subdirectories.isEmpty ? directory.path : subdirectories.joined(separator: ", ")
        throw .weightsCorrupted(
            path: directory.path,
            reason: "missing strict tokenizer vocabulary (tokenizer.json or vocab.json) in [\(scope)]"
        )
    }

    package static func loadForFlux(
        in directory: URL,
        clipVocabSize: Int,
        t5VocabSize: Int,
        strict: Bool
    ) throws(BasaltError) -> (clip: DiffusionPromptTokenizer, t5: DiffusionPromptTokenizer) {
        let t5Specials = SpecialTokens(bos: nil, eos: 1, pad: 0)
        if strict {
            let clip = try loadStrict(
                in: directory,
                subdirectories: ["tokenizer", "text_encoder"],
                fallbackVocabSize: clipVocabSize
            )
            let t5 = try loadStrict(
                in: directory,
                subdirectories: ["tokenizer_2", "text_encoder_2"],
                fallbackVocabSize: t5VocabSize,
                defaults: t5Specials,
                allowRootFallback: false
            )
            return (clip, t5)
        }
        let clip = load(
            in: directory,
            subdirectories: ["tokenizer", "text_encoder"],
            fallbackVocabSize: clipVocabSize
        )
        let t5 = load(
            in: directory,
            subdirectories: ["tokenizer_2", "text_encoder_2"],
            fallbackVocabSize: t5VocabSize,
            defaults: t5Specials
        )
        return (clip, t5)
    }

    private static func tryLoadStrictFromSingleDirectory(
        _ directory: URL,
        fallbackVocabSize: Int,
        defaults: SpecialTokens
    ) throws(BasaltError) -> DiffusionPromptTokenizer? {
        let tokJSON = directory.appending(component: "tokenizer.json")
        let vocabJSON = directory.appending(component: "vocab.json")
        let hasTok = ImageStrictWeightLoader.isRegularFile(tokJSON)
        let hasVocab = ImageStrictWeightLoader.isRegularFile(vocabJSON)
        guard hasTok || hasVocab else { return nil }
        var vocab: [String: Int32] = [:]
        if hasTok {
            let parsed = try readStrictJSONObject(at: tokJSON)
            extractVocabFromTokenizerJSON(parsed, into: &vocab)
        } else {
            let parsed = try readStrictJSONObject(at: vocabJSON)
            for (piece, rawID) in parsed {
                if let intID = rawID as? Int, intID >= 0 {
                    vocab[piece] = Int32(intID)
                }
            }
        }
        guard !vocab.isEmpty else {
            let source = hasTok ? tokJSON.path : vocabJSON.path
            throw .weightsCorrupted(path: source, reason: "tokenizer vocabulary is empty")
        }
        let cfgURL = directory.appending(component: "tokenizer_config.json")
        let configJSON: [String: Any]? = ImageStrictWeightLoader.isRegularFile(cfgURL)
            ? try readStrictJSONObject(at: cfgURL)
            : nil
        return buildLoadedTokenizer(
            vocab: vocab,
            configJSON: configJSON,
            fallbackVocabSize: fallbackVocabSize,
            defaults: defaults
        )
    }

    private static func readStrictJSONObject(at url: URL) throws(BasaltError) -> [String: Any] {
        let resolved = url.resolvingSymlinksInPath()
        let data: Data
        do {
            data = try Data(contentsOf: resolved)
        } catch {
            throw .weightsCorrupted(path: url.path, reason: "failed to read tokenizer file: \(error.localizedDescription)")
        }
        guard let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw .weightsCorrupted(path: url.path, reason: "corrupt tokenizer JSON object")
        }
        return obj
    }
}
