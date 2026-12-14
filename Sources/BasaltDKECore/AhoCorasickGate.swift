import BasaltCore
import Foundation

private enum AliasPatternExpander {
    static let maxPatternBytes = 1024
    private static let ruSuffixes = [
        "ями", "ами", "ого", "его", "ому", "ему", "ах", "ях", "ам", "ям",
        "ой", "ей", "ою", "ею", "ом", "ем", "ый", "ий", "ое", "ее",
        "ая", "яя", "ые", "ие", "ов", "ев", "ия", "ии", "ию",
        "а", "я", "о", "е", "ы", "и", "у", "ю", "ь", "й",
    ]
    private static let ruInteriorEndings = ["а", "ы", "е", "у", "ой", "ою", "ом", "ем", "ов", "ам", "ах", "ами"]
    private static let esSuffixes = ["iones", "idades", "es", "os", "as", "s", "a", "o"]
    private static let esFoldTable: [Character: Character] = [
        "á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ü": "u", "ñ": "n",
    ]

    static func expandedPatterns(for aliases: [String]) -> [[UInt8]] {
        var seen = Set<[UInt8]>()
        var out: [[UInt8]] = []
        func add(_ rawString: String) {
            let bytes = TextNormalization.normalizeToUTF8(rawString)
            guard !bytes.isEmpty, bytes.count <= maxPatternBytes, seen.insert(bytes).inserted else { return }
            out.append(bytes)
        }
        for alias in aliases {
            let trimmed = alias.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let nfc = trimmed.precomposedStringWithCanonicalMapping
            let nfd = trimmed.decomposedStringWithCanonicalMapping
            let forms = nfc.utf8.elementsEqual(nfd.utf8) ? [nfc] : [nfc, nfd]
            for form in forms {
                let normalized = String(decoding: TextNormalization.normalizeToUTF8(form), as: UTF8.self)
                add(normalized)
                let folded = foldSpanishAccents(normalized)
                add(folded)
                expandMorphology(normalized, add: add)
                if folded != normalized { expandMorphology(folded, add: add) }
            }
        }
        return out
    }

    private static func expandMorphology(_ phrase: String, add: (String) -> Void) {
        let normalized = String(decoding: TextNormalization.normalizeToUTF8(phrase), as: UTF8.self)
        var words = normalized.split(whereSeparator: \.isWhitespace).map(String.init)
        guard !words.isEmpty else { return }
        if words.count > 1, let firstStem = stemWord(words[0], minScalars: 3, isCyrillicOnly: true) {
            let tail = words.dropFirst().joined(separator: " ")
            add("\(firstStem) \(tail)")
            let lastStem = words.count == 2 ? stemWord(words[1], minScalars: 4, isCyrillicOnly: true) : nil
            for ending in ruInteriorEndings {
                add("\(firstStem)\(ending) \(tail)")
                if let lastStem {
                    add("\(firstStem)\(ending) \(lastStem)")
                }
            }
        }
        if words.count > 1, words[0].unicodeScalars.count >= 5, !containsCyrillic(words[0]) {
            if let esStem = stripSpanishSuffix(words[0], minScalars: 4) {
                let tail = words.dropFirst().joined(separator: " ")
                for ending in ["", "a", "o", "e", "s", "es", "as", "os"] {
                    add("\(esStem)\(ending) \(tail)")
                }
            }
        }
        let lastIndex = words.count - 1
        if let lastStem = stemWord(words[lastIndex], minScalars: 4, isCyrillicOnly: false) {
            words[lastIndex] = lastStem
            add(words.joined(separator: " "))
        }
    }

    private static func stemWord(_ word: String, minScalars: Int, isCyrillicOnly: Bool) -> String? {
        if containsCyrillic(word) {
            for suffix in ruSuffixes where word.hasSuffix(suffix) {
                let stem = String(word.dropLast(suffix.count))
                if stem.unicodeScalars.count >= minScalars { return stem }
            }
            return nil
        }
        guard !isCyrillicOnly else { return nil }
        return stripSpanishSuffix(word, minScalars: minScalars)
    }

    private static func stripSpanishSuffix(_ word: String, minScalars: Int) -> String? {
        guard word.unicodeScalars.count >= minScalars + 1 else { return nil }
        for suffix in esSuffixes where word.hasSuffix(suffix) {
            if suffix == "iones" {
                let base = String(word.dropLast(5))
                if base.unicodeScalars.count >= 3 { return base + "ion" }
            } else if suffix == "idades" {
                let base = String(word.dropLast(6))
                if base.unicodeScalars.count >= 3 { return base + "idad" }
            } else {
                let stem = String(word.dropLast(suffix.count))
                if stem.unicodeScalars.count >= minScalars { return stem }
            }
        }
        return nil
    }

    private static func containsCyrillic(_ text: String) -> Bool {
        text.unicodeScalars.contains { $0.value >= 0x0400 && $0.value <= 0x04FF }
    }

    private static func foldSpanishAccents(_ text: String) -> String {
        String(text.map { esFoldTable[$0] ?? $0 })
    }
}

public struct AhoCorasickStreamState: Sendable {
    var acNode: Int32 = 0
    var utf8 = UTF8AssemblyBuffer()
    var prevWasWord = false
    var normPos: UInt64 = 0
    var boundaryBits = InlineArray<32, UInt64>(repeating: 0)

    public init() {}

    public mutating func reset() {
        acNode = 0
        utf8.reset()
        prevWasWord = false
        normPos = 0
        for idx in 0 ..< 32 { boundaryBits[idx] = 0 }
    }

    @inline(__always)
    mutating func recordBoundary(isBoundary: Bool) {
        let bitPos = Int(normPos & 2047)
        let wordIndex = bitPos >> 6
        let bitMask = UInt64(1) << (bitPos & 63)
        if isBoundary {
            boundaryBits[wordIndex] |= bitMask
        } else {
            boundaryBits[wordIndex] &= ~bitMask
        }
    }

    @inline(__always)
    func hasBoundary(at pos: UInt64) -> Bool {
        let bitPos = Int(pos & 2047)
        return (boundaryBits[bitPos >> 6] & (UInt64(1) << (bitPos & 63))) != 0
    }
}

public struct AhoCorasickGate: Sendable {
    public struct PatternMatch: Sendable, Equatable {
        public let ruleIndex: UInt32
        public let patternByteLength: UInt16
    }

    struct ACNode: Sendable {
        var edgeStart: UInt32 = 0
        var edgeCount: UInt16 = 0
        var matchCount: UInt16 = 0
        var matchStart: UInt32 = 0
        var fail: Int32 = 0
        var dictLink: Int32 = -1
    }

    let ruleCount: Int
    let rootNext: [Int32]
    let nodes: [ACNode]
    let edgeBytes: [UInt8]
    let edgeTargets: [Int32]
    let matches: [PatternMatch]

    public init(ruleAliases: [[String]]) {
        self.ruleCount = ruleAliases.count
        var builder = ACTrieBuilder()
        for (ruleIndex, aliases) in ruleAliases.enumerated() {
            for pattern in AliasPatternExpander.expandedPatterns(for: aliases) {
                builder.insert(pattern: pattern, ruleIndex: UInt32(ruleIndex))
            }
        }
        let compiled = builder.compile()
        self.rootNext = compiled.rootNext
        self.nodes = compiled.nodes
        self.edgeBytes = compiled.edgeBytes
        self.edgeTargets = compiled.edgeTargets
        self.matches = compiled.matches
    }

    public func advance(
        tokenID: UInt32,
        vocab: VocabRawBytesTable,
        state: inout AhoCorasickStreamState,
        onHit: (UInt32) -> Void
    ) {
        let idx = Int(tokenID)
        guard idx >= 0, idx < vocab.slices.count else { return }
        let slice = vocab.slices[idx]
        let start = Int(slice.offset)
        let end = start + Int(slice.length)
        for bytePos in start ..< end {
            let rawByte = vocab.arena[bytePos]
            if state.utf8.isIdleASCII(rawByte) {
                let norm = (rawByte >= 0x41 && rawByte <= 0x5A) ? (rawByte &+ 32) : rawByte
                let isWord = (norm >= 0x30 && norm <= 0x39) || norm == 0x5F || (norm >= 0x61 && norm <= 0x7A)
                state.recordBoundary(isBoundary: !state.prevWasWord)
                state.prevWasWord = isWord
                stepByte(norm, state: &state, onHit: onHit)
            } else if let scalar = state.utf8.push(byte: rawByte) {
                emitScalar(scalar, state: &state, onHit: onHit)
            }
        }
    }

    public func ingestPrompt(
        tokens: Span<UInt32>,
        vocab: VocabRawBytesTable,
        state: inout AhoCorasickStreamState,
        onHit: (UInt32) -> Void
    ) {
        for index in tokens.indices {
            advance(tokenID: tokens[index], vocab: vocab, state: &state, onHit: onHit)
        }
    }

    public func advanceCollectingHits(
        tokenID: UInt32,
        vocab: VocabRawBytesTable,
        state: inout AhoCorasickStreamState
    ) -> [UInt32] {
        var hits: [UInt32] = []
        advance(tokenID: tokenID, vocab: vocab, state: &state) { hit in
            if !hits.contains(hit) { hits.append(hit) }
        }
        return hits
    }

    private func emitScalar(_ scalar: UInt32, state: inout AhoCorasickStreamState, onHit: (UInt32) -> Void) {
        var isFirst = true
        let preservesPrevWord = TextNormalization.isCombiningMarkScalar(scalar)
        let isWord = preservesPrevWord ? state.prevWasWord : TextNormalization.isWordScalar(scalar)
        let prevWord = state.prevWasWord
        TextNormalization.forEachNormalizedByte(ofScalar: scalar) { normByte in
            state.recordBoundary(isBoundary: isFirst ? !prevWord : false)
            isFirst = false
            stepByte(normByte, state: &state, onHit: onHit)
        }
        state.prevWasWord = isWord
    }

    @inline(__always)
    private func stepByte(_ byte: UInt8, state: inout AhoCorasickStreamState, onHit: (UInt32) -> Void) {
        state.normPos &+= 1
        var cur = state.acNode
        if cur == 0 {
            cur = rootNext[Int(byte)]
        } else {
            while cur != 0 {
                if let next = child(of: cur, byte: byte) {
                    cur = next
                    break
                }
                cur = nodes[Int(cur)].fail
            }
            if cur == 0 { cur = rootNext[Int(byte)] }
        }
        state.acNode = cur
        guard cur != 0 else { return }
        emitMatches(from: cur, state: &state, onHit: onHit)
    }

    @inline(__always)
    private func child(of nodeIndex: Int32, byte: UInt8) -> Int32? {
        let node = nodes[Int(nodeIndex)]
        let start = Int(node.edgeStart)
        let count = Int(node.edgeCount)
        if count <= 4 {
            for offset in 0 ..< count {
                if edgeBytes[start + offset] == byte { return edgeTargets[start + offset] }
            }
            return nil
        }
        var lo = start
        var hi = start + count - 1
        while lo <= hi {
            let mid = (lo + hi) &>> 1
            let midByte = edgeBytes[mid]
            if midByte == byte { return edgeTargets[mid] }
            if midByte < byte { lo = mid + 1 } else { hi = mid - 1 }
        }
        return nil
    }

    @inline(__always)
    private func emitMatches(from nodeIndex: Int32, state: inout AhoCorasickStreamState, onHit: (UInt32) -> Void) {
        var walk = nodeIndex
        while walk > 0 {
            let node = nodes[Int(walk)]
            let start = Int(node.matchStart)
            let count = Int(node.matchCount)
            for offset in 0 ..< count {
                let match = matches[start + offset]
                let len = UInt64(match.patternByteLength)
                if state.normPos >= len && state.hasBoundary(at: state.normPos - len) {
                    onHit(match.ruleIndex)
                }
            }
            walk = node.dictLink
        }
    }
}

private struct ACTrieBuilder {
    struct TempNode {
        var edges: [(UInt8, Int32)] = []
        var matches: [UInt32] = []
        var depth: UInt16 = 0
        var fail: Int32 = 0
        var dictLink: Int32 = -1
    }

    private var tempNodes = [TempNode()]

    mutating func insert(pattern: [UInt8], ruleIndex: UInt32) {
        var cur: Int32 = 0
        for byte in pattern {
            if let existing = tempNodes[Int(cur)].edges.first(where: { $0.0 == byte }) {
                cur = existing.1
            } else {
                let next = Int32(tempNodes.count)
                tempNodes.append(TempNode(depth: tempNodes[Int(cur)].depth + 1))
                tempNodes[Int(cur)].edges.append((byte, next))
                cur = next
            }
        }
        if !tempNodes[Int(cur)].matches.contains(ruleIndex) {
            tempNodes[Int(cur)].matches.append(ruleIndex)
        }
    }

    mutating func compile() -> (
        rootNext: [Int32],
        nodes: [AhoCorasickGate.ACNode],
        edgeBytes: [UInt8],
        edgeTargets: [Int32],
        matches: [AhoCorasickGate.PatternMatch]
    ) {
        let rootNext = buildFailureLinks()
        let flattened = flattenNodes()
        return (rootNext, flattened.nodes, flattened.edgeBytes, flattened.edgeTargets, flattened.matches)
    }

    private mutating func buildFailureLinks() -> [Int32] {
        var rootNext = [Int32](repeating: 0, count: 256)
        var queue: [Int32] = []
        queue.reserveCapacity(tempNodes.count)
        for (byte, child) in tempNodes[0].edges {
            rootNext[Int(byte)] = child
            tempNodes[Int(child)].fail = 0
            queue.append(child)
        }
        var head = 0
        while head < queue.count {
            let parent = queue[head]
            head += 1
            for (byte, child) in tempNodes[Int(parent)].edges {
                var fail = tempNodes[Int(parent)].fail
                while fail > 0 && tempNodes[Int(fail)].edges.first(where: { $0.0 == byte }) == nil {
                    fail = tempNodes[Int(fail)].fail
                }
                let matchedFail = fail == 0
                    ? rootNext[Int(byte)]
                    : (tempNodes[Int(fail)].edges.first(where: { $0.0 == byte })?.1 ?? 0)
                tempNodes[Int(child)].fail = matchedFail
                tempNodes[Int(child)].dictLink = !tempNodes[Int(matchedFail)].matches.isEmpty
                    ? matchedFail
                    : tempNodes[Int(matchedFail)].dictLink
                queue.append(child)
            }
        }
        return rootNext
    }

    private func flattenNodes() -> (
        nodes: [AhoCorasickGate.ACNode],
        edgeBytes: [UInt8],
        edgeTargets: [Int32],
        matches: [AhoCorasickGate.PatternMatch]
    ) {
        var flatNodes: [AhoCorasickGate.ACNode] = []
        flatNodes.reserveCapacity(tempNodes.count)
        var edgeBytes: [UInt8] = []
        var edgeTargets: [Int32] = []
        var flatMatches: [AhoCorasickGate.PatternMatch] = []
        for node in tempNodes {
            let sortedEdges = node.edges.sorted { $0.0 < $1.0 }
            let eStart = UInt32(edgeBytes.count)
            for (b, t) in sortedEdges {
                edgeBytes.append(b)
                edgeTargets.append(t)
            }
            let mStart = UInt32(flatMatches.count)
            for ruleIdx in node.matches {
                flatMatches.append(AhoCorasickGate.PatternMatch(ruleIndex: ruleIdx, patternByteLength: node.depth))
            }
            flatNodes.append(AhoCorasickGate.ACNode(
                edgeStart: eStart,
                edgeCount: UInt16(sortedEdges.count),
                matchCount: UInt16(node.matches.count),
                matchStart: mStart,
                fail: node.fail,
                dictLink: node.dictLink))
        }
        return (flatNodes, edgeBytes, edgeTargets, flatMatches)
    }
}

public struct AhoCorasickWindowState: Sendable {
    public struct HitStamp: Sendable, Equatable {
        var epoch: UInt32 = 0
        var step: Int32 = -1
    }

    public var stream = AhoCorasickStreamState()
    public let windowTokens: Int
    public private(set) var currentStep: Int32 = 0
    private var epoch: UInt32 = 1
    private var stamps: [HitStamp]

    public init(ruleCount: Int, windowTokens: Int = 256) {
        self.windowTokens = max(1, windowTokens)
        self.stamps = [HitStamp](repeating: HitStamp(), count: max(0, ruleCount))
    }

    public mutating func reset() {
        stream.reset()
        currentStep = 0
        if epoch == UInt32.max {
            for idx in stamps.indices { stamps[idx] = HitStamp() }
            epoch = 1
        } else {
            epoch &+= 1
        }
    }

    public mutating func advance(tokenID: UInt32, vocab: VocabRawBytesTable, gate: AhoCorasickGate) {
        let stepNow = currentStep
        let ep = epoch
        gate.advance(tokenID: tokenID, vocab: vocab, state: &stream) { ruleIndex in
            let idx = Int(ruleIndex)
            if idx >= 0, idx < stamps.count {
                stamps[idx] = HitStamp(epoch: ep, step: stepNow)
            }
        }
        currentStep &+= 1
    }

    public mutating func ingestPrompt(tokens: Span<UInt32>, vocab: VocabRawBytesTable, gate: AhoCorasickGate) {
        for index in tokens.indices {
            advance(tokenID: tokens[index], vocab: vocab, gate: gate)
        }
    }

    public func isRuleActive(_ ruleIndex: Int) -> Bool {
        guard ruleIndex >= 0, ruleIndex < stamps.count else { return false }
        let stamp = stamps[ruleIndex]
        guard stamp.epoch == epoch, stamp.step >= 0 else { return false }
        return Int(currentStep - 1 - stamp.step) < windowTokens
    }

    public func activeRuleIndices() -> [Int] {
        var active: [Int] = []
        for idx in stamps.indices where isRuleActive(idx) {
            active.append(idx)
        }
        return active
    }
}
